"""Time the training and inference workloads for the eleven forecasting models.

For neural models, one warm-up epoch precedes the timed epochs. For
LightGBM the training time measures the fit, including early stopping.
GPU memory fields do not measure host memory. Run one benchmark at a
time to avoid interference from other jobs.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from run_experiments import MAIN_MODELS
from train_eval import (
    GPUFeederWindowBatcher,
    GlobalPooledLightGBM,
    _autocast_ctx,
    _call_build_model,
    _call_compute_loss,
    _call_model_forward,
    _prepare_storage_tensors,
    build_valid_window_pairs,
    configure_cuda_speed,
    load_npz_bundle,
    recommend_batch_size,
    recommend_strides,
    select_amp_config,
    set_seed,
)


def benchmark_dataset(
    npz_path: str,
    horizons: Sequence[int] = (24, 168),
    models: Sequence[str] = MAIN_MODELS,
    batch_size: Optional[int] = None,
    train_stride: Optional[int] = None,
    eval_stride: Optional[int] = None,
    timed_epochs: int = 3,
    max_train_batches: int = 0,
    max_eval_batches: int = 0,
    device: Optional[str] = None,
) -> List[Dict[str, Any]]:
    configure_cuda_speed()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if is_cuda else "CPU"
    amp_enabled, amp_dtype, _ = select_amp_config(device, use_amp=True)
    amp_str = str(amp_dtype).replace("torch.", "")

    ds_name = Path(npz_path).stem
    b = load_npz_bundle(npz_path)
    step_min = int(b["step_minutes"])
    period = int(b["period"])
    e_cal_dim = int(b["e_cal_dim"])
    temp_idx = int(b["temp_idx"])
    c_s = int(b["S_feats"].shape[-1])
    c_e = int(b["E_feats"].shape[-1])
    seq_len = 192 if step_min <= 15 else 168
    patch_len = 16 if (seq_len % 16 == 0 and step_min <= 15) else (12 if seq_len % 12 == 0 else math.gcd(seq_len, 12))

    seen_idx = b["seen_feeder_idx"]
    split_bounds = b["split_bounds"]
    tr_stride, ev_stride = recommend_strides(ds_name, step_min, len(seen_idx), train_stride, eval_stride)

    y_t, m_t, s_t, e_t = _prepare_storage_tensors(b, device)
    rows: List[Dict[str, Any]] = []

    for h in horizons:
        h = int(h)
        eff_bs = recommend_batch_size(seq_len, h, requested_bs=batch_size, device=device)
        f_tr, t_tr, _ = build_valid_window_pairs(b["obs_mask"], seen_idx, "train", split_bounds, seq_len, h, tr_stride)
        f_va, t_va, _ = build_valid_window_pairs(b["obs_mask"], seen_idx, "val", split_bounds, seq_len, h, ev_stride)
        f_te, t_te, _ = build_valid_window_pairs(b["obs_mask"], seen_idx, "test", split_bounds, seq_len, h, ev_stride)

        tr_batcher = GPUFeederWindowBatcher(
            y_t, m_t, s_t, e_t, f_tr, t_tr, seq_len, h, eff_bs,
            shuffle=True, protocol="A", e_cal_dim=e_cal_dim, device=device,
        )
        te_batcher = GPUFeederWindowBatcher(
            y_t, m_t, s_t, e_t, f_te, t_te, seq_len, h, min(1024, eff_bs * 2),
            shuffle=False, protocol="A", e_cal_dim=e_cal_dim, device=device,
        )

        params_by_model: Dict[str, int] = {}

        for m in models:
            set_seed(42)
            if m.lower() == "lightgbm":
                lgbm = GlobalPooledLightGBM(
                    seq_len=seq_len, pred_len=h, period=period, e_cal_dim=e_cal_dim, protocol="A", seed=42
                )
                fit_info = lgbm.fit(b, f_tr, t_tr, f_va, t_va)
                _, inf_ms = lgbm.predict_windows(b, f_te, t_te)
                row = {
                    "gpu_name": f"CPU (host: {gpu_name})",
                    "amp_dtype": "float32_cpu",
                    "dataset": ds_name,
                    "seq_len": seq_len,
                    "pred_len": h,
                    "batch_size": 0,
                    "train_stride": tr_stride,
                    "eval_stride": ev_stride,
                    "model": "lightgbm",
                    "params": int(lgbm.n_params),
                    "train_s_per_epoch": round(float(fit_info["train_sec"]), 4),
                    "infer_ms_per_sample": round(float(inf_ms), 4),
                    "peak_train_vram_mb": 0.0,
                    "peak_infer_vram_mb": 0.0,
                }
                rows.append(row)
                print(
                    f"[EFF-1W] {ds_name:14s} H={h:3d} {'lightgbm':16s} | "
                    f"fit={row['train_s_per_epoch']:6.2f}s | {row['infer_ms_per_sample']:7.4f}ms/s | "
                    f"CPU | ~{row['params']:,} nodes",
                    flush=True,
                )
                continue

            if is_cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            model = _call_build_model(
                model_name=m, seq_len=seq_len, pred_len=h, c_s=c_s, c_e=c_e,
                period=period, patch_len=patch_len, e_cal_dim=e_cal_dim, temp_idx=temp_idx,
            ).to(device)
            n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
            params_by_model[m] = n_params

            try:
                opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4, fused=is_cuda)
            except (TypeError, RuntimeError):
                opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
            _, _, scaler = select_amp_config(device, use_amp=True)

            # --- Phase 1: Pure Inference Latency & Peak Inference VRAM (measured BEFORE training allocations!) ---
            model.eval()
            if is_cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            # 1 warmup pass on first 3 batches
            with torch.inference_mode():
                for bi, (y_h, s_h, s_f, e_h, e_f, _, m_h, _) in enumerate(te_batcher):
                    with _autocast_ctx(is_cuda, amp_enabled, amp_dtype):
                        _ = _call_model_forward(model, y_h, s_h, s_f, e_h, e_f, m_h, protocol="A")
                    if bi >= 2:
                        break
            if is_cuda:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

            n_inf = 0
            t_inf0 = time.perf_counter()
            with torch.inference_mode():
                for bi, (y_h, s_h, s_f, e_h, e_f, _, m_h, _) in enumerate(te_batcher):
                    with _autocast_ctx(is_cuda, amp_enabled, amp_dtype):
                        _ = _call_model_forward(model, y_h, s_h, s_f, e_h, e_f, m_h, protocol="A")
                    n_inf += int(y_h.size(0))
                    if max_eval_batches > 0 and (bi + 1) >= max_eval_batches:
                        break
            if is_cuda:
                torch.cuda.synchronize()
            infer_ms = (time.perf_counter() - t_inf0) * 1000.0 / max(1, n_inf)
            peak_infer_vram = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if is_cuda else 0.0

            # --- Phase 2: Training Time/Epoch (1 warmup + timed_epochs) & Peak Training VRAM ---
            if is_cuda:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            ep_times: List[float] = []
            total_batches_full = max(1, len(tr_batcher))
            for ep in range(timed_epochs + 1):
                model.train()
                if is_cuda:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                n_b = 0
                for y_h, s_h, s_f, e_h, e_f, y_f, m_h, m_f in tr_batcher:
                    opt.zero_grad(set_to_none=True)
                    with _autocast_ctx(is_cuda, amp_enabled, amp_dtype):
                        out = _call_model_forward(model, y_h, s_h, s_f, e_h, e_f, m_h, protocol="A")
                    with _autocast_ctx(is_cuda, False, torch.float32):
                        loss = _call_compute_loss(model, out, y_f, m_f, y_h, m_h, s_h, model_name=m)
                    if scaler is not None:
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        scaler.step(opt)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        opt.step()
                    n_b += 1
                    if max_train_batches > 0 and n_b >= max_train_batches:
                        break
                if is_cuda:
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                # If capped batches during smoke test, scale to equivalent full epoch time
                if max_train_batches > 0 and n_b > 0:
                    dt = dt * (total_batches_full / n_b)
                if ep >= 1:
                    ep_times.append(dt)

            peak_train_vram = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if is_cuda else 0.0

            row = {
                "gpu_name": gpu_name,
                "amp_dtype": amp_str,
                "dataset": ds_name,
                "seq_len": seq_len,
                "pred_len": h,
                "batch_size": eff_bs,
                "train_stride": tr_stride,
                "eval_stride": ev_stride,
                "model": m,
                "params": n_params,
                "train_s_per_epoch": round(float(np.mean(ep_times)), 4),
                "infer_ms_per_sample": round(float(infer_ms), 4),
                "peak_train_vram_mb": round(float(peak_train_vram), 1),
                "peak_infer_vram_mb": round(float(peak_infer_vram), 1),
            }
            rows.append(row)
            print(
                f"[EFF-1W] {ds_name:14s} H={h:3d} {m:16s} | "
                f"{row['train_s_per_epoch']:6.3f}s/ep | {row['infer_ms_per_sample']:7.4f}ms/s | "
                f"train={row['peak_train_vram_mb']:6.1f}MB infer={row['peak_infer_vram_mb']:6.1f}MB | "
                f"{n_params:,}p",
                flush=True,
            )

            del model, opt
            gc.collect()
            if is_cuda:
                torch.cuda.empty_cache()

        # Gate 4 Capacity Parity Check
        if "dag_large" in params_by_model and "desolar_dag" in params_by_model:
            ratio = params_by_model["dag_large"] / max(1, params_by_model["desolar_dag"])
            print(
                f"  [GATE-4 CAPACITY] H={h}: dag_large={params_by_model['dag_large']:,} vs "
                f"desolar_dag={params_by_model['desolar_dag']:,} (ratio={ratio:.4f}, excess={100*(ratio-1):+.2f}%)",
                flush=True,
            )

    return rows


def main():
    parser = argparse.ArgumentParser(description="DeSolar-DAG Single-Process Efficiency Benchmark")
    parser.add_argument("--npz", type=str, default="", help="Single .npz path to benchmark")
    parser.add_argument("--data_dir", type=str, default="data/processed")
    parser.add_argument("--out_dir", type=str, default="runs/default")
    parser.add_argument("--horizons", type=int, nargs="+", default=[24, 168])
    parser.add_argument("--models", type=str, nargs="*", default=None)
    parser.add_argument("--batch_size", type=int, default=0)
    parser.add_argument("--timed_epochs", type=int, default=3)
    parser.add_argument("--max_train_batches", type=int, default=0)
    parser.add_argument("--max_eval_batches", type=int, default=0)
    args = parser.parse_args()

    if args.npz:
        targets = [Path(args.npz)]
    else:
        ddir = Path(args.data_dir)
        cand = [ddir / "feederbw_1h.npz", ddir / "feederbw_15m.npz", ddir / "ptprosumer_1h.npz", ddir / "ausgrid_vf_1h.npz"]
        targets = [p for p in cand if p.exists()]
        if not targets:
            targets = sorted(ddir.glob("*.npz"))

    assert targets, f"No .npz datasets found (npz='{args.npz}', data_dir='{args.data_dir}')"

    all_rows: List[Dict[str, Any]] = []
    use_models = args.models if args.models else MAIN_MODELS
    for p in targets:
        h_list = [4, 96] if ("15m" in p.stem.lower() and args.horizons == [24, 168]) else args.horizons
        all_rows.extend(
            benchmark_dataset(
                npz_path=str(p),
                horizons=h_list,
                models=use_models,
                batch_size=args.batch_size if args.batch_size > 0 else None,
                timed_epochs=args.timed_epochs,
                max_train_batches=args.max_train_batches,
                max_eval_batches=args.max_eval_batches,
            )
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(all_rows)
    out_csv = out_dir / "efficiency_benchmark.csv"
    df.to_csv(out_csv, index=False)
    (out_dir / "efficiency_benchmark.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"[EFF-DONE] Saved {len(df)} zero-contention rows to {out_csv}", flush=True)


if __name__ == "__main__":
    main()

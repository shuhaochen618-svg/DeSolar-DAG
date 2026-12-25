"""Run the DeSolar-DAG benchmark and aggregate inference by test family.

Example from the repository root:
    python src/run_experiments.py --npz data/processed/ausgrid_vf_1h.npz --mode pilot --out_dir runs/pilot
    python src/run_experiments.py --aggregate_only --out_dir runs/pilot

Keep separate output directories for different training configurations.
The resume key contains dataset, protocol, horizon, model and seed.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from train_eval import (
    benjamini_hochberg_fdr,
    diebold_mariano_test,
    friedman_nemenyi_test,
    load_npz_bundle,
    train_and_evaluate,
)


# ---------------------------------------------------------------------------
# Eleven main models and six ablations
# ---------------------------------------------------------------------------
MAIN_MODELS: List[str] = [
    "lightgbm",
    "dlinear",
    "tide",
    "patchtst",
    "itransformer",
    "timexer",
    "timekan",
    "srsnet",
    "dag",
    "dag_large",
    "desolar_dag",
]

PILOT_MODELS: List[str] = [
    "lightgbm",
    "patchtst",
    "srsnet",
    "dag",
    "dag_large",
    "desolar_dag",
]

ABLATION_MODELS: List[str] = [
    "desolar_dag_wo_bottleneck",
    "desolar_dag_wo_history_desolarize",
    "desolar_dag_wo_identloss",
    "desolar_dag_wo_decorr",
    "desolar_dag_wo_nonneg",
    "desolar_dag_temp_derate",
]

PILOT_ABLATION_MODELS: List[str] = [
    "desolar_dag_wo_history_desolarize",
    "desolar_dag_wo_bottleneck",
]

PROTOCOL_B_MODELS_FULL = {
    "lightgbm", "tide", "timexer", "srsnet", "dag", "dag_large", "desolar_dag"
}
PROTOCOL_B_MODELS_PILOT = {
    "lightgbm", "srsnet", "dag", "dag_large", "desolar_dag"
}

PROTOCOL_C_MODELS_FULL: List[str] = [
    "lightgbm", "tide", "timexer", "srsnet", "dag", "dag_large", "desolar_dag"
]
PROTOCOL_C_MODELS_PILOT: List[str] = [
    "dag", "dag_large", "desolar_dag"
]


# ---------------------------------------------------------------------------
# Atomic Disk Persistence Helpers (Zero-Corruption Resume)
# ---------------------------------------------------------------------------
def _ckpt_paths(ckpt_dir: Path, ds_name: str, protocol: str, h: int, model: str, seed: int) -> Dict[str, Path]:
    stem = f"{ds_name}_P{protocol}_H{h}_{model}_s{seed}"
    return {
        "json": ckpt_dir / f"{stem}.json",
        "err_seen": ckpt_dir / f"{stem}_err_seen.npy",
        "err_unseen": ckpt_dir / f"{stem}_err_unseen.npy",
        "state": ckpt_dir / f"{stem}_state.pt",
    }


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.json")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp.{os.getpid()}.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def _atomic_save_state(path: Path, model: torch.nn.Module) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.tmp.{os.getpid()}.pt")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, tmp)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Single-Job Worker Entry Point (Resume-Safe)
# ---------------------------------------------------------------------------
def _worker_run_job(job: Dict[str, Any]) -> Dict[str, Any]:
    ckpt_dir = Path(job["ckpt_dir"])
    npz_path = job["npz_path"]
    ds_name = Path(npz_path).stem
    model_name = job["model_name"]
    protocol = job["protocol"]
    seq_len = job["seq_len"]
    pred_len = job["pred_len"]
    seed = job["seed"]
    epochs = job["epochs"]
    patience = job["patience"]
    batch_size = job["batch_size"]
    lr = job["lr"]
    train_stride = job["train_stride"]
    eval_stride = job["eval_stride"]
    device = job["device"]
    do_proto_b = bool(job["do_proto_b"])
    proto_b_seeds = tuple(job["proto_b_seeds"])
    save_state = bool(job["save_state"])
    force_rerun = bool(job.get("force_rerun", False))

    paths = _ckpt_paths(ckpt_dir, ds_name, protocol, pred_len, model_name, seed)

    # Check clean atomic resume (skipped when force_rerun=True via --models_filter!)
    if (not force_rerun) and paths["json"].exists() and paths["err_seen"].exists():
        try:
            res = json.loads(paths["json"].read_text(encoding="utf-8"))
            is_lgbm = (model_name.lower() == "lightgbm")
            ep_ok = is_lgbm or (int(res.get("epochs_configured", -1)) == int(epochs))
            pb_ok = (not do_proto_b) or (res.get("protocol_b") is not None)
            st_ok = (not save_state) or is_lgbm or paths["state"].exists()
            if ep_ok and pb_ok and st_ok:
                ms = res.get("metrics_seen", {})
                mu = res.get("metrics_unseen") or {}
                uns_s = f" | Unseen={mu.get('MAE')}" if mu.get("MAE") is not None else ""
                log = (
                    f"[RESUME] {ds_name} | P{protocol} H={pred_len:3d} | {model_name:32s} | s={seed} | "
                    f"MAE={ms.get('MAE')} WAPE={ms.get('WAPE_pct')}% S2C={ms.get('Flip_MAE_S2C')}{uns_s}"
                )
                return {
                    "res": res,
                    "err_seen_path": str(paths["err_seen"]),
                    "err_unseen_path": str(paths["err_unseen"]) if paths["err_unseen"].exists() else None,
                    "state_path": str(paths["state"]) if paths["state"].exists() else None,
                    "job": job,
                    "log": log,
                }
        except Exception:
            pass

    res, fitted, err_seen, err_unseen = train_and_evaluate(
        npz_path=npz_path,
        model_name=model_name,
        seq_len=seq_len,
        pred_len=pred_len,
        protocol=protocol,
        batch_size=batch_size,
        epochs=epochs,
        patience=patience,
        lr=lr,
        seed=seed,
        train_stride=train_stride,
        eval_stride=eval_stride,
        device=device,
        use_amp=True,
        run_protocol_b=do_proto_b,
        protocol_b_seeds=proto_b_seeds,
    )
    res["group"] = job["group"]

    _atomic_save_npy(paths["err_seen"], err_seen)
    if err_unseen is not None and len(err_unseen) > 0:
        _atomic_save_npy(paths["err_unseen"], err_unseen)
    if save_state and isinstance(fitted, torch.nn.Module):
        _atomic_save_state(paths["state"], fitted)
    # Write JSON LAST so its existence atomically certifies all companion artifacts are complete!
    _atomic_write_json(paths["json"], res)

    ms = res["metrics_seen"]
    mu = res.get("metrics_unseen") or {}
    dis = ms.get("disaggregation") or {}
    uns_s = f" | UnsMAE={mu.get('MAE')} UnsS2C={mu.get('Flip_MAE_S2C')}" if mu.get("MAE") is not None else ""
    dis_s = f" | R2_l={dis.get('R2_l')} R2_p={dis.get('R2_p')}" if dis.get("R2_p") is not None else ""
    log = (
        f"[{ds_name} | P{protocol} H={pred_len:3d} | {model_name:32s} | s={seed}] "
        f"MAE={ms.get('MAE')} RMSE={ms.get('RMSE')} WAPE={ms.get('WAPE_pct')}% "
        f"S2C={ms.get('Flip_MAE_S2C')}{uns_s}{dis_s} "
        f"({res['sec_per_epoch']}s/ep, {res['epochs_run']}ep, {res['peak_vram_mb']}MB, {res['amp_dtype']})"
    )

    del fitted
    gc.collect()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "res": res,
        "err_seen_path": str(paths["err_seen"]),
        "err_unseen_path": str(paths["err_unseen"]) if paths["err_unseen"].exists() else None,
        "state_path": str(paths["state"]) if paths["state"].exists() else None,
        "job": job,
        "log": log,
    }


def _execute_jobs(jobs: List[Dict[str, Any]], workers: int) -> List[Dict[str, Any]]:
    """Run CPU LightGBM jobs serially (saturating CPU threads) and GPU PyTorch jobs with `workers`."""
    if not jobs:
        return []
    lgbm_jobs = [j for j in jobs if j["model_name"].lower() == "lightgbm"]
    gpu_jobs = [j for j in jobs if j["model_name"].lower() != "lightgbm"]

    results: List[Dict[str, Any]] = []
    for j in lgbm_jobs:
        item = _worker_run_job(j)
        print(item["log"], flush=True)
        results.append(item)

    if not gpu_jobs:
        return results

    if workers <= 1 or len(gpu_jobs) == 1:
        for j in gpu_jobs:
            item = _worker_run_job(j)
            print(item["log"], flush=True)
            results.append(item)
        return results

    src_dir = str(Path(__file__).resolve().parent)
    cur_pp = os.environ.get("PYTHONPATH", "")
    if src_dir not in cur_pp.split(os.pathsep):
        os.environ["PYTHONPATH"] = src_dir + (os.pathsep + cur_pp if cur_pp else "")

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futs = [ex.submit(_worker_run_job, j) for j in gpu_jobs]
        for fut in as_completed(futs):
            item = fut.result()
            print(item["log"], flush=True)
            results.append(item)
    return results


# ---------------------------------------------------------------------------
# Summary Table Builders & Statistical Significance Aggregation
# ---------------------------------------------------------------------------
def _flatten_result_row(r: Dict[str, Any]) -> Dict[str, Any]:
    ms = r.get("metrics_seen") or {}
    mu = r.get("metrics_unseen") or {}
    dis = ms.get("disaggregation") or {}
    dis_u = mu.get("disaggregation") or {}
    row: Dict[str, Any] = {
        "dataset": r["dataset"],
        "protocol": r["protocol"],
        "pred_len": r["pred_len"],
        "model": r["model"],
        "seed": r["seed"],
        "gpu_name": r.get("gpu_name"),
        "amp_dtype": r.get("amp_dtype"),
        "params": r.get("params"),
        "epochs_run": r.get("epochs_run"),
        "sec_per_epoch": r.get("sec_per_epoch"),
        "infer_ms_per_sample": r.get("infer_ms_per_sample"),
        "peak_vram_mb": r.get("peak_vram_mb"),
        # Seen Test
        "MAE": ms.get("MAE"),
        "RMSE": ms.get("RMSE"),
        "WAPE_pct": ms.get("WAPE_pct"),
        "NMAE": ms.get("NMAE"),
        "Flip_MAE_S2C": ms.get("Flip_MAE_S2C"),
        "Flip_RMSE_S2C": ms.get("Flip_RMSE_S2C"),
        "Flip_MAE_C2S": ms.get("Flip_MAE_C2S"),
        "Snow_MAE": ms.get("Snow_MAE"),
        "Holiday_DST_MAE": ms.get("Holiday_DST_MAE"),
        "MAE_C1_PureLoad": ms.get("MAE_C1_PureLoad"),
        "MAE_C2_MildPV": ms.get("MAE_C2_MildPV"),
        "MAE_C3_DeepPV": ms.get("MAE_C3_DeepPV"),
        "MAE_C4_HighVol": ms.get("MAE_C4_HighVol"),
        "Pure_FalsePV_pct": ms.get("Pure_FalsePV_pct"),
        "Night_PV_max": ms.get("Night_PV_max"),
        # Disaggregation (canonical Per-Feeder Mean + Per-Feeder Median + legacy Pooled)
        "r_l": dis.get("r_l"),
        "R2_l": dis.get("R2_l"),
        "MAE_l": dis.get("MAE_l"),
        "r_p": dis.get("r_p"),
        "R2_p": dis.get("R2_p"),
        "MAE_p": dis.get("MAE_p"),
        "r_p_day": dis.get("r_p_day"),
        "R2_p_day": dis.get("R2_p_day"),
        "r_l_median": dis.get("r_l_median"),
        "R2_l_median": dis.get("R2_l_median"),
        "r_p_median": dis.get("r_p_median"),
        "R2_p_median": dis.get("R2_p_median"),
        "r_p_day_median": dis.get("r_p_day_median"),
        "R2_p_day_median": dis.get("R2_p_day_median"),
        "R2_l_pooled": dis.get("R2_l_pooled"),
        "R2_p_pooled": dis.get("R2_p_pooled"),
        # Unseen Double-Unseen Lockbox
        "Unseen_MAE": mu.get("MAE"),
        "Unseen_RMSE": mu.get("RMSE"),
        "Unseen_WAPE_pct": mu.get("WAPE_pct"),
        "Unseen_NMAE": mu.get("NMAE"),
        "Unseen_Flip_MAE_S2C": mu.get("Flip_MAE_S2C"),
        "Unseen_Flip_MAE_C2S": mu.get("Flip_MAE_C2S"),
        "Unseen_Snow_MAE": mu.get("Snow_MAE"),
        "Unseen_Pure_FalsePV_pct": mu.get("Pure_FalsePV_pct"),
        "Unseen_R2_l": dis_u.get("R2_l"),
        "Unseen_R2_p": dis_u.get("R2_p"),
    }
    return row


def _aggregate_records(records: List[Dict[str, Any]], out: Path, prefix: str) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame([_flatten_result_row(r) for r in records])
    df.to_csv(out / f"{prefix}_per_seed.csv", index=False)

    num_cols = [
        "MAE", "RMSE", "WAPE_pct", "NMAE",
        "Flip_MAE_S2C", "Flip_RMSE_S2C", "Flip_MAE_C2S", "Snow_MAE", "Holiday_DST_MAE",
        "MAE_C1_PureLoad", "MAE_C2_MildPV", "MAE_C3_DeepPV", "MAE_C4_HighVol",
        "Pure_FalsePV_pct", "Night_PV_max",
        "r_l", "R2_l", "MAE_l", "r_p", "R2_p", "MAE_p", "r_p_day", "R2_p_day",
        "r_l_median", "R2_l_median", "r_p_median", "R2_p_median",
        "r_p_day_median", "R2_p_day_median", "R2_l_pooled", "R2_p_pooled",
        "Unseen_MAE", "Unseen_RMSE", "Unseen_WAPE_pct", "Unseen_Flip_MAE_S2C",
        "Unseen_Flip_MAE_C2S", "Unseen_Snow_MAE", "Unseen_Pure_FalsePV_pct",
        "Unseen_R2_l", "Unseen_R2_p",
    ]
    agg_spec: Dict[str, Tuple[str, str]] = {
        "n_seeds": ("seed", "count"),
        "params": ("params", "first"),
        "sec_per_ep": ("sec_per_epoch", "mean"),
        "infer_ms": ("infer_ms_per_sample", "mean"),
        "peak_vram_mb": ("peak_vram_mb", "max"),
    }
    for c in num_cols:
        if c in df.columns and df[c].notna().any():
            agg_spec[f"{c}_mean"] = (c, "mean")
            agg_spec[f"{c}_std"] = (c, "std")

    agg = df.groupby(["dataset", "protocol", "pred_len", "model"], as_index=False).agg(**agg_spec)
    if "MAE_mean" in agg.columns:
        agg = agg.sort_values(["protocol", "pred_len", "MAE_mean"])
    agg.to_csv(out / f"{prefix}_summary.csv", index=False)
    return agg


def _summarize_protocol_b(records: List[Dict[str, Any]], out: Path, ds_name: str) -> pd.DataFrame:
    rows = []
    for r in records:
        pb = r.get("protocol_b")
        if not pb:
            continue
        base_meta = {
            "dataset": r["dataset"],
            "pred_len": r["pred_len"],
            "model": r["model"],
            "seed": r["seed"],
        }
        for tier_name in ("tier_b1", "tier_b2", "tier_b3"):
            for cond_name, split_dict in pb.get(tier_name, {}).items():
                for sp_name, metrics in split_dict.items():
                    rows.append({
                        **base_meta,
                        "tier": tier_name,
                        "condition": cond_name,
                        "split": sp_name,
                        "MAE": metrics.get("MAE"),
                        "RMSE": metrics.get("RMSE"),
                        "WAPE_pct": metrics.get("WAPE_pct"),
                        "Flip_MAE_S2C": metrics.get("Flip_MAE_S2C"),
                        "Flip_MAE_C2S": metrics.get("Flip_MAE_C2S"),
                    })
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df.to_csv(out / f"{ds_name}_protocol_b_per_seed.csv", index=False)
    agg = df.groupby(["dataset", "pred_len", "tier", "condition", "split", "model"], as_index=False).agg(
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        RMSE_mean=("RMSE", "mean"),
        WAPE_mean=("WAPE_pct", "mean"),
        Flip_S2C_mean=("Flip_MAE_S2C", "mean"),
        Flip_C2S_mean=("Flip_MAE_C2S", "mean"),
    ).sort_values(["pred_len", "tier", "condition", "split", "MAE_mean"])
    agg.to_csv(out / f"{ds_name}_protocol_b_summary.csv", index=False)
    return agg


def _export_oracle_kappa_summary(records: List[Dict[str, Any]], out: Path, ds_name: str) -> None:
    """Aggregate per-feeder inferred `kappa_kw` and `gamma_pv` across seeds for DeSolar-DAG post-hoc Oracle audit."""
    grouped: Dict[Tuple[int, str], Dict[str, Dict[str, List[float]]]] = {}
    meta_map: Dict[str, Dict[str, Any]] = {}
    for r in records:
        if r.get("protocol") != "A":
            continue
        m = r["model"]
        if not m.startswith("desolar_dag"):
            continue
        pf = r.get("per_feeder_audit") or {}
        if not pf:
            continue
        key = (int(r["pred_len"]), m)
        bucket = grouped.setdefault(key, {})
        for fid, info in pf.items():
            if "kappa_kw" not in info:
                continue
            f_entry = bucket.setdefault(fid, {"kappa_kw": [], "gamma_pv": [], "MAE": []})
            if info.get("kappa_kw") is not None:
                f_entry["kappa_kw"].append(float(info["kappa_kw"]))
            if info.get("gamma_pv") is not None:
                f_entry["gamma_pv"].append(float(info["gamma_pv"]))
            if info.get("MAE") is not None:
                f_entry["MAE"].append(float(info["MAE"]))
            meta_map[fid] = {
                "feeder_idx": info.get("feeder_idx"),
                "archetype_id": info.get("archetype_id"),
                "is_unseen": info.get("is_unseen"),
            }

    if not grouped:
        return

    payload: Dict[str, Any] = {"dataset": ds_name, "models": {}}
    for (h, m), bucket in grouped.items():
        tag = f"{m}_H{h}"
        payload["models"][tag] = {}
        for fid, vals in bucket.items():
            payload["models"][tag][fid] = {
                **meta_map.get(fid, {}),
                "kappa_kw_mean": round(float(np.mean(vals["kappa_kw"])), 5) if vals["kappa_kw"] else None,
                "kappa_kw_std": round(float(np.std(vals["kappa_kw"])), 5) if len(vals["kappa_kw"]) > 1 else 0.0,
                "gamma_pv_mean": round(float(np.mean(vals["gamma_pv"])), 5) if vals["gamma_pv"] else None,
                "MAE_mean": round(float(np.mean(vals["MAE"])), 4) if vals["MAE"] else None,
            }
    _atomic_write_json(out / f"{ds_name}_oracle_kappa.json", payload)


def _classify_dm_family(protocol: str, baseline_model: str) -> str:
    """Partition HLN-DM tests into 3 strictly separate hypothesis families for BH-FDR."""
    proto = str(protocol).upper()
    bm = str(baseline_model).lower()
    if proto == "C":
        return "proto_c"
    if bm in ABLATION_MODELS or bm.startswith("desolar_dag_"):
        return "ablations"
    return "proto_a_main"


def _apply_family_bh_fdr(df_fam: pd.DataFrame) -> pd.DataFrame:
    out_df = df_fam.copy()
    if out_df.empty:
        return out_df
    fdr = benjamini_hochberg_fdr(out_df["p_value"].tolist())
    out_df["bh_q_value"] = fdr["q_values"]
    out_df["sig_q05"] = fdr["reject_05"]
    out_df["sig_q01"] = fdr["reject_01"]
    out_df["proposed_better_q05"] = out_df["sig_q05"] & (out_df["dm_stat"] < 0)
    return out_df


def compute_dm_and_friedman(
    out: Path,
    err_banks: Dict[Tuple[str, str, int, str, str], List[np.ndarray]],
    eval_stride_map: Dict[Tuple[str, int], int],
    main_df_summary: pd.DataFrame,
    prefix: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Compute:
      1. HLN-corrected two-sided Diebold-Mariano tests (exact /T PSD Bartlett variance,
         L_dm = max(1, ceil(H / eval_stride))) with BH-FDR STRICTLY SEPARATED by family:
           - `proto_a_main`: Protocol A Main 11 models only
           - `ablations`: Protocol A 6 ablations vs DeSolar-DAG only
           - `proto_c`: Protocol C (masked future weather) only
         Writes dedicated family CSVs AND combined `{prefix}_dm_tests_bh_fdr.csv` (with `family` col).
      2. Friedman + Iman-Davenport + Nemenyi CD rank test with `primary_mae` (N=20 benchmark
         settings) explicitly designated as PRIMARY and `all_key_slices` marked as secondary.
    """
    dm_rows = []
    settings = sorted(set((k[0], k[1], k[2], k[3]) for k in err_banks.keys()))
    for ds, proto, h, sp in settings:
        prop_list = err_banks.get((ds, proto, h, sp, "desolar_dag"))
        if not prop_list:
            continue
        prop_err = np.mean(np.stack(prop_list, axis=0), axis=0)
        ev_stride = eval_stride_map.get((ds, h), 24)
        baselines = sorted(k[4] for k in err_banks.keys() if k[:4] == (ds, proto, h, sp) and k[4] != "desolar_dag")
        for b_model in baselines:
            base_err = np.mean(np.stack(err_banks[(ds, proto, h, sp, b_model)], axis=0), axis=0)
            dm = diebold_mariano_test(prop_err, base_err, h=h, eval_stride=ev_stride)
            dm_rows.append({
                "family": _classify_dm_family(proto, b_model),
                "dataset": ds,
                "protocol": proto,
                "pred_len": h,
                "split": sp,
                "proposed": "desolar_dag",
                "baseline": b_model,
                "dm_stat": dm["dm_stat"],
                "p_value": dm["p_value"],
                "mean_mae_diff": dm["mean_diff"],
                "n_origins": dm["n_origins"],
                "l_dm": dm.get("l_dm"),
            })

    dm_raw = pd.DataFrame(dm_rows)
    dm_parts: List[pd.DataFrame] = []
    if not dm_raw.empty:
        for fam in ("proto_a_main", "ablations", "proto_c"):
            sub_fam = dm_raw[dm_raw["family"] == fam]
            if not sub_fam.empty:
                sub_adj = _apply_family_bh_fdr(sub_fam)
                sub_adj.to_csv(out / f"{prefix}_dm_tests_{fam}_bh_fdr.csv", index=False)
                dm_parts.append(sub_adj)
        dm_df = pd.concat(dm_parts, ignore_index=True) if dm_parts else dm_raw
        dm_df.to_csv(out / f"{prefix}_dm_tests_bh_fdr.csv", index=False)
    else:
        dm_df = dm_raw

    # Friedman / Nemenyi strictly on Protocol A MAIN_MODELS:
    # `primary_mae` (N=20 benchmark dataset x horizon settings) is PRIMARY;
    # `all_key_slices` is explicitly marked as SECONDARY sensitivity diagnostic.
    friedman_res: Dict[str, Any] = {"primary_key": "primary_mae"}
    if not main_df_summary.empty:
        df_a = main_df_summary[
            (main_df_summary["protocol"] == "A") & (main_df_summary["model"].isin(MAIN_MODELS))
        ].copy()
        if not df_a.empty:
            slice_cols = [
                c for c in ("MAE_mean", "Flip_MAE_S2C_mean", "Unseen_MAE_mean", "Unseen_Flip_MAE_S2C_mean")
                if c in df_a.columns and df_a[c].notna().any()
            ]
            for label, cols, is_prim, role_tag in [
                ("primary_mae", ["MAE_mean"], True, "primary"),
                ("all_key_slices", slice_cols, False, "secondary_sensitivity_correlated_slices"),
            ]:
                setting_rows = []
                setting_names = []
                models_cand = sorted(df_a["model"].unique().tolist())
                for (ds_k, h_k), sub in df_a.groupby(["dataset", "pred_len"]):
                    sub_map = sub.drop_duplicates(subset=["model"], keep="last").set_index("model")
                    if not all(m in sub_map.index for m in models_cand):
                        continue
                    for col in cols:
                        vals = [sub_map.loc[m, col] for m in models_cand]
                        if all(pd.notna(v) for v in vals):
                            setting_rows.append([float(v) for v in vals])
                            setting_names.append(f"{ds_k}_H{h_k}_{col}")
                if len(setting_rows) >= 2 and len(models_cand) >= 2:
                    fn = friedman_nemenyi_test(np.array(setting_rows, dtype=np.float64), models_cand)
                    fn["is_primary"] = bool(is_prim)
                    fn["role"] = role_tag
                    fn["settings"] = setting_names
                    if not is_prim:
                        fn["note"] = "Secondary diagnostic stacking correlated slices from identical runs; report primary_mae (N=20) as primary."
                    friedman_res[label] = fn
        _atomic_write_json(out / f"{prefix}_friedman_nemenyi.json", friedman_res)

    return dm_df, friedman_res


# ---------------------------------------------------------------------------
# Single-Dataset Experiment Suite Orchestrator
# ---------------------------------------------------------------------------
def _load_existing_ckpt_for_job(job: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Load an already-completed valid checkpoint without touching or retraining it (used under --models_filter)."""
    ckpt_dir = Path(job["ckpt_dir"])
    ds_name = Path(job["npz_path"]).stem
    paths = _ckpt_paths(ckpt_dir, ds_name, job["protocol"], job["pred_len"], job["model_name"], job["seed"])
    if not (paths["json"].exists() and paths["err_seen"].exists()):
        return None
    try:
        res = json.loads(paths["json"].read_text(encoding="utf-8"))
        return {
            "res": res,
            "err_seen_path": str(paths["err_seen"]),
            "err_unseen_path": str(paths["err_unseen"]) if paths["err_unseen"].exists() else None,
            "state_path": str(paths["state"]) if paths["state"].exists() else None,
            "job": job,
            "log": f"[PRESERVED] {ds_name} | P{job['protocol']} H={job['pred_len']:3d} | {job['model_name']:32s} | s={job['seed']}",
        }
    except Exception:
        return None


def run_suite(
    npz_path: str,
    mode: str = "pilot",
    horizons: Optional[Sequence[int]] = None,
    seeds: Optional[Sequence[int]] = None,
    epochs: int = 35,
    patience: int = 7,
    batch_size: Optional[int] = None,
    lr: float = 1.5e-3,
    train_stride: Optional[int] = None,
    eval_stride: Optional[int] = None,
    out_dir: str = "runs/default",
    workers: int = 1,
    run_ablations: bool = True,
    run_proto_b: bool = True,
    run_proto_c: bool = True,
    models_override: Optional[Sequence[str]] = None,
    models_filter: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    out = Path(out_dir)
    ckpt_dir = out / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    ds_name = Path(npz_path).stem
    bundle_meta = load_npz_bundle(npz_path)
    step_min = int(bundle_meta["step_minutes"])
    seq_len = 192 if step_min <= 15 else 168

    mode = mode.lower()
    assert mode in ("pilot", "full"), f"--mode must be 'pilot' or 'full', got {mode}"

    if horizons is None or len(horizons) == 0:
        if step_min <= 15:
            horizons = (4, 96) if mode == "pilot" else (4, 16, 32, 96)
        else:
            horizons = (24, 168) if mode == "pilot" else (24, 48, 96, 168)
    else:
        horizons = tuple(int(h) for h in horizons)

    if seeds is None or len(seeds) == 0:
        seeds = (42,) if mode == "pilot" else (42, 2024, 2025)
    else:
        seeds = tuple(int(s) for s in seeds)

    if models_override:
        main_models = list(models_override)
    else:
        main_models = PILOT_MODELS if mode == "pilot" else MAIN_MODELS

    ab_models = PILOT_ABLATION_MODELS if mode == "pilot" else ABLATION_MODELS
    pb_models = PROTOCOL_B_MODELS_PILOT if mode == "pilot" else PROTOCOL_B_MODELS_FULL
    pb_seeds = (42, 2024, 2025) if mode == "pilot" else (42, 2024, 2025, 2026, 777)
    pc_models = PROTOCOL_C_MODELS_PILOT if mode == "pilot" else PROTOCOL_C_MODELS_FULL

    device = "cuda" if torch.cuda.is_available() else "cpu"
    eff_workers = max(1, int(workers)) if device == "cuda" else 1
    anchor_h = horizons[0]

    print(
        f"\n================ DeSolar-DAG ({mode.upper()}) Suite on {ds_name} "
        f"(step={step_min}m, L={seq_len}, H={list(horizons)}, seeds={list(seeds)}, "
        f"device={device}, workers={eff_workers}) ================",
        flush=True,
    )

    jobs: List[Dict[str, Any]] = []
    seen_job_keys = set()

    def _add_job(group: str, model_name: str, protocol: str, h: int, sd: int, do_pb: bool, save_st: bool):
        key = (protocol, h, model_name, sd)
        if key in seen_job_keys:
            return
        seen_job_keys.add(key)
        jobs.append({
            "group": group,
            "ckpt_dir": str(ckpt_dir),
            "npz_path": str(npz_path),
            "model_name": model_name,
            "protocol": protocol,
            "seq_len": seq_len,
            "pred_len": int(h),
            "seed": int(sd),
            "epochs": int(epochs),
            "patience": int(patience),
            "batch_size": batch_size,
            "lr": float(lr),
            "train_stride": train_stride,
            "eval_stride": eval_stride,
            "device": device,
            "do_proto_b": bool(do_pb),
            "proto_b_seeds": list(pb_seeds),
            "save_state": bool(save_st),
        })

    # 1. Protocol A Main Benchmark (+ Protocol B stress test on anchor horizon)
    for h in horizons:
        for m in main_models:
            do_pb = bool(run_proto_b and h == anchor_h and m in pb_models)
            for sd in seeds:
                save_st = bool(h == anchor_h and sd == seeds[0] and m in ("desolar_dag", "dag", "dag_large"))
                _add_job("main", m, "A", h, sd, do_pb=do_pb, save_st=save_st)

    # 2. Orthogonal Ablations (anchor horizon in pilot; anchor + longest horizon in full)
    if run_ablations:
        ab_horizons = [anchor_h] if mode == "pilot" else sorted(set([horizons[0], horizons[-1]]))
        for ab_h in ab_horizons:
            for m in ab_models:
                for sd in seeds:
                    save_st_ab = bool(
                        ab_h == anchor_h
                        and sd == seeds[0]
                        and m in ("desolar_dag_wo_bottleneck", "desolar_dag_wo_history_desolarize")
                    )
                    _add_job("ablation", m, "A", ab_h, sd, do_pb=False, save_st=save_st_ab)

    # 3. Protocol C (masked future weather) on anchor horizon
    if run_proto_c:
        for m in pc_models:
            for sd in seeds:
                _add_job("protocol_c", m, "C", anchor_h, sd, do_pb=False, save_st=False)

    # Optional selective surgical re-run (--models_filter):
    # Replace only the requested models and retain the other checkpoints.
    if models_filter:
        filter_set = {str(m).strip().lower() for m in models_filter if str(m).strip()}
        jobs_to_run: List[Dict[str, Any]] = []
        preserved_done: List[Dict[str, Any]] = []
        for j in jobs:
            if j["model_name"].lower() in filter_set:
                j["force_rerun"] = True
                jobs_to_run.append(j)
            else:
                existing = _load_existing_ckpt_for_job(j)
                if existing is not None:
                    preserved_done.append(existing)
        print(
            f"[SURGICAL FILTER] Running {len(jobs_to_run)} filtered jobs for {sorted(filter_set)} "
            f"(force_rerun=True); preserving {len(preserved_done)} untouched existing checkpoints.",
            flush=True,
        )
        ran_done = _execute_jobs(jobs_to_run, workers=eff_workers)
        all_done = preserved_done + ran_done
    else:
        all_done = _execute_jobs(jobs, workers=eff_workers)

    main_records: List[Dict[str, Any]] = []
    ab_records: List[Dict[str, Any]] = []
    pc_records: List[Dict[str, Any]] = []
    err_banks: Dict[Tuple[str, str, int, str, str], List[np.ndarray]] = {}
    eval_stride_map: Dict[Tuple[str, int], int] = {}

    for item in all_done:
        r = item["res"]
        grp = item["job"]["group"]
        h = int(r["pred_len"])
        proto = str(r["protocol"])
        m = str(r["model"])
        eval_stride_map[(ds_name, h)] = int(r.get("eval_stride", 24))

        err_seen = np.load(item["err_seen_path"])
        err_banks.setdefault((ds_name, proto, h, "seen", m), []).append(err_seen)
        if item.get("err_unseen_path") and Path(item["err_unseen_path"]).exists():
            err_banks.setdefault((ds_name, proto, h, "unseen", m), []).append(np.load(item["err_unseen_path"]))

        if grp == "main":
            main_records.append(r)
            if m in ("desolar_dag", "dag", "dag_large") and (
                (mode == "pilot" and h == anchor_h)
                or (mode == "full" and h in (horizons[0], horizons[-1]))
            ):
                ab_records.append(r)
        elif grp == "ablation":
            ab_records.append(r)
        elif grp == "protocol_c":
            pc_records.append(r)

    agg_main = _aggregate_records(main_records, out, f"{ds_name}_main")
    agg_ab = _aggregate_records(ab_records, out, f"{ds_name}_ablation")
    agg_pc = _aggregate_records(pc_records, out, f"{ds_name}_protocol_c")
    agg_pb = _summarize_protocol_b(main_records, out, ds_name)

    # Deduplicated unique run records (avoid double-counting anchor models shared between main_records & ab_records!)
    all_unique_records = [item["res"] for item in all_done]
    _export_oracle_kappa_summary(all_unique_records, out, ds_name)

    dm_df, fn_res = compute_dm_and_friedman(out, err_banks, eval_stride_map, agg_main, prefix=ds_name)

    # Save compact raw index (strip huge per_feeder_audit duplication already in oracle_kappa.json)
    compact_all = []
    for r in all_unique_records:
        rc = {k: v for k, v in r.items() if k != "per_feeder_audit"}
        compact_all.append(rc)
    _atomic_write_json(out / f"{ds_name}_raw_results.json", {"dataset": ds_name, "mode": mode, "runs": compact_all})

    print(f"\n--- [{ds_name}] Protocol A Main Summary ---", flush=True)
    if not agg_main.empty:
        show_cols = [c for c in ["pred_len", "model", "MAE_mean", "WAPE_pct_mean", "Flip_MAE_S2C_mean", "Unseen_MAE_mean", "Unseen_Flip_MAE_S2C_mean", "R2_l_mean", "R2_p_mean", "params"] if c in agg_main.columns]
        print(agg_main[show_cols].to_string(index=False), flush=True)
    if not agg_ab.empty:
        print(f"\n--- [{ds_name}] Ablation Summary ---", flush=True)
        show_cols = [c for c in ["pred_len", "model", "MAE_mean", "Flip_MAE_S2C_mean", "Unseen_Flip_MAE_S2C_mean", "Pure_FalsePV_pct_mean", "R2_l_mean", "R2_p_mean"] if c in agg_ab.columns]
        print(agg_ab[show_cols].to_string(index=False), flush=True)
    if not agg_pc.empty:
        print(f"\n--- [{ds_name}] Protocol C (masked future weather) Summary ---", flush=True)
        show_cols = [c for c in ["pred_len", "model", "MAE_mean", "WAPE_pct_mean", "Flip_MAE_S2C_mean", "Unseen_MAE_mean"] if c in agg_pc.columns]
        print(agg_pc[show_cols].to_string(index=False), flush=True)

    return {
        "dataset": ds_name,
        "agg_main": agg_main,
        "agg_ab": agg_ab,
        "agg_pb": agg_pb,
        "agg_pc": agg_pc,
        "dm_df": dm_df,
        "friedman": fn_res,
    }


def aggregate_cross_dataset_stats(out_dir: str) -> None:
    """
    Scan all completed checkpoint JSONs & err_*.npy inside `out_dir/ckpt/` across all datasets
    and write global publication-ready:
      - `dm_tests_bh_fdr.csv` (BH-FDR pooled over datasets, horizons and splits within each family)
      - `friedman_nemenyi.json` (Friedman, Iman-Davenport and Nemenyi statistics across datasets)
      - `global_main_summary.csv`
    """
    out = Path(out_dir)
    ckpt_dir = out / "ckpt"
    if not ckpt_dir.exists():
        print(f"[AGG] No ckpt directory found at {ckpt_dir}", flush=True)
        return

    err_banks: Dict[Tuple[str, str, int, str, str], List[np.ndarray]] = {}
    eval_stride_map: Dict[Tuple[str, int], int] = {}
    main_summaries = []

    for p in sorted(out.glob("*_main_summary.csv")):
        if p.name == "global_main_summary.csv":
            continue
        try:
            main_summaries.append(pd.read_csv(p))
        except Exception:
            pass

    for jp in sorted(ckpt_dir.glob("*.json")):
        try:
            r = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        ds = str(r.get("dataset", ""))
        proto = str(r.get("protocol", "A"))
        h = int(r.get("pred_len", 24))
        m = str(r.get("model", ""))
        eval_stride_map[(ds, h)] = int(r.get("eval_stride", 24))

        stem = jp.stem
        es = ckpt_dir / f"{stem}_err_seen.npy"
        eu = ckpt_dir / f"{stem}_err_unseen.npy"
        if es.exists():
            err_banks.setdefault((ds, proto, h, "seen", m), []).append(np.load(es))
        if eu.exists():
            err_banks.setdefault((ds, proto, h, "unseen", m), []).append(np.load(eu))

    global_main = pd.concat(main_summaries, ignore_index=True) if main_summaries else pd.DataFrame()
    if not global_main.empty:
        global_main = global_main.drop_duplicates(subset=["dataset", "protocol", "pred_len", "model"], keep="last")
        global_main.to_csv(out / "global_main_summary.csv", index=False)

    dm_df, fn_res = compute_dm_and_friedman(out, err_banks, eval_stride_map, global_main, prefix="global")
    # Also write canonical root filenames (including strictly family-separated BH-FDR CSVs!)
    if not dm_df.empty:
        dm_df.to_csv(out / "dm_tests_bh_fdr.csv", index=False)
        for fam in ("proto_a_main", "ablations", "proto_c"):
            src_fam = out / f"global_dm_tests_{fam}_bh_fdr.csv"
            if src_fam.exists():
                (out / f"dm_tests_{fam}_bh_fdr.csv").write_text(src_fam.read_text(encoding="utf-8"), encoding="utf-8")
    _atomic_write_json(out / "friedman_nemenyi.json", fn_res)
    print(
        f"[AGG-DONE] Wrote separated BH-FDR CSVs (proto_a_main, ablations, proto_c) + "
        f"dm_tests_bh_fdr.csv ({len(dm_df)} pairs) and friedman_nemenyi.json to {out}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DeSolar-DAG Experiment Runner")
    parser.add_argument("--npz", type=str, default="", help="Path to standardized .npz dataset bundle")
    parser.add_argument("--mode", type=str, choices=["pilot", "full"], default="pilot")
    parser.add_argument("--horizons", type=int, nargs="*", default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--models", type=str, nargs="*", default=None)
    parser.add_argument(
        "--models_filter",
        type=str,
        nargs="*",
        default=None,
        help="Surgical re-run: force-overwrite ONLY these models across Main/Ablation/ProtoC while preserving all other existing checkpoints",
    )
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch_size", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--train_stride", type=int, default=0)
    parser.add_argument("--eval_stride", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out_dir", type=str, default="runs/default")
    parser.add_argument("--skip_ablations", action="store_true")
    parser.add_argument("--skip_proto_b", action="store_true")
    parser.add_argument("--skip_proto_c", action="store_true")
    parser.add_argument("--aggregate_only", action="store_true")
    args = parser.parse_args()

    if args.aggregate_only:
        aggregate_cross_dataset_stats(args.out_dir)
    else:
        assert args.npz, "--npz is required unless --aggregate_only is set"
        run_suite(
            npz_path=args.npz,
            mode=args.mode,
            horizons=args.horizons,
            seeds=args.seeds,
            epochs=args.epochs,
            patience=args.patience,
            batch_size=args.batch_size if args.batch_size > 0 else None,
            lr=args.lr,
            train_stride=args.train_stride if args.train_stride > 0 else None,
            eval_stride=args.eval_stride if args.eval_stride > 0 else None,
            out_dir=args.out_dir,
            workers=args.workers,
            run_ablations=(not args.skip_ablations),
            run_proto_b=(not args.skip_proto_b),
            run_proto_c=(not args.skip_proto_c),
            models_override=args.models,
            models_filter=args.models_filter,
        )

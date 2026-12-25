"""Build the four DeSolar-DAG diagnostic tables from local experiment runs.

Layer 1 evaluates disaggregation on Ausgrid and PTProsumer. Layer 2 compares
capacity estimates with held-out metadata. Layers 3 and 4 explain selected
FeederBW cases and compute integrated gradients. See docs/FIGURES.md.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats as scipy_stats

SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_eval import (
    ARCHETYPE_DISPLAY_LABELS,
    GPUFeederWindowBatcher,
    _call_build_model,
    _call_model_forward,
    _prepare_storage_tensors,
    build_valid_window_pairs,
    compute_pure_weather_regime_masks,
    load_npz_bundle,
    pearson_r_and_r2,
    recommend_strides,
)


# ---------------------------------------------------------------------------
# Human-Readable Feature Names & Physical Groups (Zero Raw Code Tokens)
# ---------------------------------------------------------------------------
S_DISPLAY_NAMES = {
    "DirR": "Direct Irradiance (DirR)",
    "DifR": "Diffuse Irradiance (DifR)",
    "GHI": "Global Horizontal Irrad. (GHI)",
    "G_cs": "Clear-Sky GHI (G_cs)",
    "k_t": "Clearness Index (k_t)",
    "k_d": "Diffuse Fraction (k_d)",
    "sin_el": "Solar Elevation (sin α)",
    "sin_az": "Solar Azimuth (sin ψ)",
    "cos_az": "Solar Azimuth (cos ψ)",
    "SH_x10": "Snow Depth (SH)",
    "has_snow": "Snow-Cover Flag (SH > 1 cm)",
    "m_sun": "Daylight Mask (m_sun)",
}

E_DISPLAY_NAMES = {
    "hour_sin": "Hour of Day (sin)",
    "hour_cos": "Hour of Day (cos)",
    "hour2_sin": "Diurnal 2nd Harmonic (sin)",
    "hour2_cos": "Diurnal 2nd Harmonic (cos)",
    "dow_sin": "Day of Week (sin)",
    "dow_cos": "Day of Week (cos)",
    "doy_sin": "Day of Year (sin)",
    "doy_cos": "Day of Year (cos)",
    "is_weekend": "Weekend Indicator",
    "is_holiday": "Public Holiday Flag",
    "T_std": "Ambient Temperature (T)",
    "T_EMA_24h_std": "24h EMA Temperature",
    "RH_std": "Relative Humidity (RH)",
    "Prec_log1p_std": "Precipitation (log1p)",
    "W_std": "Wind Speed (W)",
    "WG_std": "Wind Gust (WG)",
    "CDH_std": "Cooling Degree-Hours (CDH)",
    "HDH_std": "Heating Degree-Hours (HDH)",
}

FEATURE_GROUPS = {
    "DirR": "Solar Irradiance & Sky",
    "DifR": "Solar Irradiance & Sky",
    "GHI": "Solar Irradiance & Sky",
    "G_cs": "Solar Irradiance & Sky",
    "k_t": "Solar Irradiance & Sky",
    "k_d": "Solar Irradiance & Sky",
    "sin_el": "Solar Geometry",
    "sin_az": "Solar Geometry",
    "cos_az": "Solar Geometry",
    "m_sun": "Solar Geometry",
    "SH_x10": "Snow Cover",
    "has_snow": "Snow Cover",
    "hour_sin": "Calendar & Diurnal",
    "hour_cos": "Calendar & Diurnal",
    "hour2_sin": "Calendar & Diurnal",
    "hour2_cos": "Calendar & Diurnal",
    "dow_sin": "Calendar & Diurnal",
    "dow_cos": "Calendar & Diurnal",
    "doy_sin": "Calendar & Diurnal",
    "doy_cos": "Calendar & Diurnal",
    "is_weekend": "Calendar & Diurnal",
    "is_holiday": "Calendar & Diurnal",
    "T_std": "Thermal & Weather",
    "T_EMA_24h_std": "Thermal & Weather",
    "RH_std": "Thermal & Weather",
    "Prec_log1p_std": "Thermal & Weather",
    "W_std": "Thermal & Weather",
    "WG_std": "Thermal & Weather",
    "CDH_std": "Thermal & Weather",
    "HDH_std": "Thermal & Weather",
}

GROUP_ORDER = [
    "Solar Irradiance & Sky",
    "Solar Geometry",
    "Snow Cover",
    "Calendar & Diurnal",
    "Thermal & Weather",
]


def _load_ckpt_model(
    npz_path: Path,
    out_dir: Path,
    ds_name: str,
    model_name: str,
    pred_len: int = 24,
    seed: int = 42,
    device: str = "cuda",
) -> Tuple[torch.nn.Module, Dict[str, Any], Path]:
    ckpt_path = out_dir / "ckpt" / f"{ds_name}_PA_H{pred_len}_{model_name}_s{seed}_state.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing required checkpoint: {ckpt_path}")
    b = load_npz_bundle(str(npz_path))
    step_min = int(b["step_minutes"])
    period = int(b["period"])
    seq_len = 192 if step_min <= 15 else 168
    patch_len = 16 if (seq_len % 16 == 0 and step_min <= 15) else (12 if seq_len % 12 == 0 else math.gcd(seq_len, 12))
    model = _call_build_model(
        model_name=model_name,
        seq_len=seq_len,
        pred_len=pred_len,
        c_s=int(b["S_feats"].shape[-1]),
        c_e=int(b["E_feats"].shape[-1]),
        period=period,
        patch_len=patch_len,
        e_cal_dim=int(b["e_cal_dim"]),
        temp_idx=int(b["temp_idx"]),
    ).to(device)
    sd = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    return model, b, ckpt_path


def _ols_fit(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    if len(x) < 2 or np.std(x) < 1e-10:
        return float("nan"), float("nan")
    slope, intercept = np.polyfit(x.astype(np.float64), y.astype(np.float64), 1)
    return float(slope), float(intercept)


def _compute_local_hod(b: Dict[str, Any]) -> np.ndarray:
    E = b["E_feats"]
    e2d = E[:, 0, :] if E.ndim == 3 else E
    ang = np.arctan2(e2d[:, 0], e2d[:, 1])
    return np.floor(((ang % (2.0 * np.pi)) / (2.0 * np.pi) * 24.0) + 0.25).astype(int) % 24


# ===========================================================================
# LAYER 1: Full-Test Per-Feeder Ground-Truth Blind Disaggregation Audit
# ===========================================================================
def run_layer1_disagg_audit(
    data_dir: Path,
    out_dir: Path,
    xai_dir: Path,
    device: str,
) -> Dict[str, Any]:
    print("\n=== [LAYER 1] Full-Test Per-Feeder Blind Disaggregation Audit ===", flush=True)
    models_to_audit = [
        "desolar_dag",
        "desolar_dag_wo_bottleneck",
        "desolar_dag_wo_history_desolarize",
    ]
    datasets = [
        ("ausgrid_vf_1h", "ausgrid"),
        ("ptprosumer_1h", "ptprosumer"),
    ]
    layer1_summary: Dict[str, Any] = {}

    for ds_name, short_tag in datasets:
        npz_path = data_dir / f"{ds_name}.npz"
        b = load_npz_bundle(str(npz_path))
        seq_len = 168
        pred_len = 24
        s_0 = float(b["s_0"])
        _, eval_stride = recommend_strides(ds_name, int(b["step_minutes"]), len(b["seen_feeder_idx"]))
        regime = compute_pure_weather_regime_masks(b)
        y_t, m_t, s_t, e_t = _prepare_storage_tensors(b, device)

        # Use the same evaluation stride as train_eval.py.
        f_idx_arr, t0_arr, _ = build_valid_window_pairs(
            b["obs_mask"], b["seen_feeder_idx"], "test", b["split_bounds"],
            seq_len, pred_len, stride=eval_stride,
        )
        n_win = len(f_idx_arr)
        per_feeder_rows: List[Dict[str, Any]] = []
        model_agg_summary: Dict[str, Any] = {}

        for mname in models_to_audit:
            model, _, ckpt_path = _load_ckpt_model(npz_path, out_dir, ds_name, mname, pred_len=pred_len, seed=42, device=device)
            batcher = GPUFeederWindowBatcher(
                y_t, m_t, s_t, e_t, f_idx_arr, t0_arr, seq_len, pred_len,
                batch_size=512, shuffle=False, protocol="A",
                e_cal_dim=b["e_cal_dim"], device=device,
            )
            yh_all = np.empty((n_win, pred_len), dtype=np.float32)
            lh_all = np.empty((n_win, pred_len), dtype=np.float32)
            ph_all = np.empty((n_win, pred_len), dtype=np.float32)
            kap_all = np.empty(n_win, dtype=np.float32)
            gam_all = np.empty(n_win, dtype=np.float32)

            pos = 0
            with torch.inference_mode():
                for y_h, s_h, s_f, e_h, e_f, _, m_h, _ in batcher:
                    bsz = y_h.shape[0]
                    out = _call_model_forward(model, y_h, s_h, s_f, e_h, e_f, m_h, protocol="A")
                    yh_all[pos : pos + bsz] = (out["y_hat"].float() * s_0).cpu().numpy()
                    lh_all[pos : pos + bsz] = (out["l_hat_fut"].float() * s_0).cpu().numpy()
                    ph_all[pos : pos + bsz] = (out["p_hat_fut"].float() * s_0).cpu().numpy()
                    kap_all[pos : pos + bsz] = (out["kappa_hat"].float() * s_0).cpu().numpy()
                    gam_all[pos : pos + bsz] = out["gamma_pv"].float().cpu().numpy()
                    pos += bsz

            # Evaluate per-feeder exact metrics across full test split
            h_offs = np.arange(pred_len, dtype=np.int64)[None, :]
            fut_t_all = t0_arr[:, None] + h_offs
            fb_col_all = f_idx_arr[:, None]

            y_gt_all = b["y_eval_kW"][fut_t_all, fb_col_all].astype(np.float64)
            l_gt_all = b["true_load_kW"][fut_t_all, fb_col_all].astype(np.float64)
            p_gt_all = b["true_pv_kW"][fut_t_all, fb_col_all].astype(np.float64)
            obs_all = b["obs_mask"][fut_t_all, fb_col_all] & np.isfinite(l_gt_all) & np.isfinite(p_gt_all)
            msun_all = regime["m_sun"][fut_t_all, fb_col_all]

            m_rows = []
            for f in b["seen_feeder_idx"].tolist():
                sel = (f_idx_arr == f)
                mk = obs_all[sel]
                if not mk.any():
                    continue
                yg = y_gt_all[sel][mk]
                yp = yh_all[sel][mk].astype(np.float64)
                lg = l_gt_all[sel][mk]
                lp = lh_all[sel][mk].astype(np.float64)
                pg = p_gt_all[sel][mk]
                pp = ph_all[sel][mk].astype(np.float64)
                ms = msun_all[sel][mk]

                rl, r2l = pearson_r_and_r2(lg, lp)
                rp, r2p = pearson_r_and_r2(pg, pp)
                rp_d, r2p_d = pearson_r_and_r2(pg[ms], pp[ms]) if ms.any() else (float("nan"), float("nan"))
                slope_all, icpt_all = _ols_fit(pg, pp)
                slope_day, icpt_day = _ols_fit(pg[ms], pp[ms]) if ms.any() else (float("nan"), float("nan"))
                energy_ratio = float(pp.sum() / max(pg.sum(), 1e-8))
                # Peak top-10% daytime shrinkage ratio
                pg_day = pg[ms]
                pp_day = pp[ms]
                if len(pg_day) > 10:
                    q90 = np.percentile(pg_day, 90)
                    pk_m = pg_day >= q90
                    peak_ratio = float(pp_day[pk_m].mean() / max(pg_day[pk_m].mean(), 1e-8))
                else:
                    peak_ratio = float("nan")
                night_m = ~ms
                night_pv_max = float(np.max(np.abs(pp[night_m]))) if night_m.any() else 0.0
                night_pv_mean = float(np.mean(np.abs(pp[night_m]))) if night_m.any() else 0.0

                row = {
                    "dataset": ds_name,
                    "model": mname,
                    "feeder_idx": int(f),
                    "feeder_id": str(b["feeder_ids"][f]),
                    "n_obs_cells": int(mk.sum()),
                    "MAE_y_kW": round(float(np.mean(np.abs(yg - yp))), 4),
                    "RMSE_y_kW": round(float(np.sqrt(np.mean((yg - yp) ** 2))), 4),
                    "r_l": round(float(rl), 5),
                    "R2_l": round(float(r2l), 5),
                    "MAE_l_kW": round(float(np.mean(np.abs(lg - lp))), 4),
                    "r_p": round(float(rp), 5),
                    "R2_p": round(float(r2p), 5),
                    "MAE_p_kW": round(float(np.mean(np.abs(pg - pp))), 4),
                    "r_p_day": round(float(rp_d), 5),
                    "R2_p_day": round(float(r2p_d), 5),
                    "pv_ols_slope_all": round(slope_all, 4),
                    "pv_ols_intercept_all": round(icpt_all, 4),
                    "pv_ols_slope_day": round(slope_day, 4),
                    "pv_energy_ratio": round(energy_ratio, 4),
                    "pv_peak_p90_ratio": round(peak_ratio, 4),
                    "night_pv_max_kW": round(night_pv_max, 8),
                    "night_pv_mean_kW": round(night_pv_mean, 8),
                    "kappa_kw_mean": round(float(kap_all[sel].mean()), 4),
                    "gamma_pv_mean": round(float(gam_all[sel].mean()), 4),
                }
                per_feeder_rows.append(row)
                m_rows.append(row)

            # Pooled metrics across all observed test cells
            mk_all = obs_all
            rl_pool, r2l_pool = pearson_r_and_r2(l_gt_all[mk_all], lh_all[mk_all].astype(np.float64))
            rp_pool, r2p_pool = pearson_r_and_r2(p_gt_all[mk_all], ph_all[mk_all].astype(np.float64))
            sl_pool, ic_pool = _ols_fit(p_gt_all[mk_all], ph_all[mk_all].astype(np.float64))
            en_pool = float(ph_all[mk_all].sum() / max(p_gt_all[mk_all].sum(), 1e-8))
            night_all_m = mk_all & (~msun_all)
            night_max_all = float(np.max(np.abs(ph_all[night_all_m]))) if night_all_m.any() else 0.0

            df_m = pd.DataFrame(m_rows)
            model_agg_summary[mname] = {
                "ckpt": str(ckpt_path.name),
                "n_feeders": int(len(df_m)),
                "eval_stride": int(eval_stride),
                "MAE_y_mean": round(float(df_m["MAE_y_kW"].mean()), 4),
                "r_l_mean": round(float(df_m["r_l"].mean()), 5),
                "r_l_median": round(float(df_m["r_l"].median()), 5),
                "R2_l_mean": round(float(df_m["R2_l"].mean()), 5),
                "R2_l_median": round(float(df_m["R2_l"].median()), 5),
                "R2_l_pooled": round(float(r2l_pool), 5),
                "r_l_pooled": round(float(rl_pool), 5),
                "r_p_mean": round(float(df_m["r_p"].mean()), 5),
                "r_p_median": round(float(df_m["r_p"].median()), 5),
                "R2_p_mean": round(float(df_m["R2_p"].mean()), 5),
                "R2_p_median": round(float(df_m["R2_p"].median()), 5),
                "R2_p_pooled": round(float(r2p_pool), 5),
                "r_p_pooled": round(float(rp_pool), 5),
                "R2_p_day_mean": round(float(df_m["R2_p_day"].mean()), 5),
                "pv_ols_slope_mean": round(float(df_m["pv_ols_slope_all"].mean()), 4),
                "pv_ols_slope_pooled": round(sl_pool, 4),
                "pv_ols_intercept_pooled": round(ic_pool, 4),
                "pv_energy_ratio_pooled": round(en_pool, 4),
                "pv_peak_p90_ratio_mean": round(float(df_m["pv_peak_p90_ratio"].mean()), 4),
                "night_pv_max_kW": round(night_max_all, 8),
            }
            print(
                f"  [{ds_name} | {mname:34s}] "
                f"R2_p={model_agg_summary[mname]['R2_p_mean']:.4f} (med {model_agg_summary[mname]['R2_p_median']:.4f}), "
                f"R2_l={model_agg_summary[mname]['R2_l_mean']:.4f} (pool {model_agg_summary[mname]['R2_l_pooled']:.4f}), "
                f"PV_slope={model_agg_summary[mname]['pv_ols_slope_pooled']:.3f}, "
                f"NightMax={night_max_all:.6f} kW",
                flush=True,
            )

            # For primary desolar_dag, export non-overlapping full-test scatter + clean 7-day waveform
            if mname == "desolar_dag":
                f_no, t_no, _ = build_valid_window_pairs(
                    b["obs_mask"], b["seen_feeder_idx"], "test", b["split_bounds"],
                    seq_len, pred_len, stride=pred_len,
                )
                b_no = GPUFeederWindowBatcher(
                    y_t, m_t, s_t, e_t, f_no, t_no, seq_len, pred_len,
                    batch_size=512, shuffle=False, protocol="A",
                    e_cal_dim=b["e_cal_dim"], device=device,
                )
                yh_no, lh_no, ph_no = [], [], []
                with torch.inference_mode():
                    for y_h, s_h, s_f, e_h, e_f, _, m_h, _ in b_no:
                        out = _call_model_forward(model, y_h, s_h, s_f, e_h, e_f, m_h, protocol="A")
                        yh_no.append((out["y_hat"].float() * s_0).cpu().numpy())
                        lh_no.append((out["l_hat_fut"].float() * s_0).cpu().numpy())
                        ph_no.append((out["p_hat_fut"].float() * s_0).cpu().numpy())
                yh_no = np.concatenate(yh_no, axis=0)
                lh_no = np.concatenate(lh_no, axis=0)
                ph_no = np.concatenate(ph_no, axis=0)

                fut_t_no = t_no[:, None] + h_offs
                fb_col_no = f_no[:, None]
                yg_no = b["y_eval_kW"][fut_t_no, fb_col_no]
                lg_no = b["true_load_kW"][fut_t_no, fb_col_no]
                pg_no = b["true_pv_kW"][fut_t_no, fb_col_no]
                ob_no = b["obs_mask"][fut_t_no, fb_col_no] & np.isfinite(lg_no) & np.isfinite(pg_no)
                ms_no = regime["m_sun"][fut_t_no, fb_col_no]

                # Full-test scatter DataFrame (every single observed non-overlapping test hour)
                fid_lookup = np.array([str(x) for x in b["feeder_ids"]])
                fid_grid = np.broadcast_to(fid_lookup[fb_col_no], fut_t_no.shape)
                df_scat = pd.DataFrame({
                    "feeder_id": fid_grid[ob_no],
                    "t_idx": fut_t_no[ob_no].astype(np.int64),
                    "y_gt_kW": np.round(yg_no[ob_no], 4),
                    "y_hat_kW": np.round(yh_no[ob_no], 4),
                    "l_gt_kW": np.round(lg_no[ob_no], 4),
                    "l_hat_kW": np.round(lh_no[ob_no], 4),
                    "p_gt_kW": np.round(pg_no[ob_no], 4),
                    "p_hat_kW": np.round(ph_no[ob_no], 4),
                    "is_daylight": ms_no[ob_no].astype(np.int8),
                })
                scat_path = xai_dir / f"layer1_scatter_{short_tag}.csv"
                df_scat.to_csv(scat_path, index=False)

                # Select a clean, physically representative 7-day contiguous window with sunny+cloudy contrast
                best_wf = None
                best_wf_score = -1e9
                pg_global_max = float(np.nanmax(np.where(ob_no, pg_no, np.nan)))
                for f in b["seen_feeder_idx"].tolist():
                    f_sel = np.where(f_no == f)[0]
                    if len(f_sel) < 7:
                        continue
                    t_f = t_no[f_sel]
                    ord_i = np.argsort(t_f)
                    f_sel = f_sel[ord_i]
                    f_rows_m = df_m[df_m["feeder_idx"] == f]
                    if f_rows_m.empty:
                        continue
                    frow = f_rows_m.iloc[0]
                    pg_f_max = float(np.nanmax(np.where(ob_no[f_sel], pg_no[f_sel], np.nan)))
                    if not (math.isfinite(pg_f_max) and pg_f_max > 0.05):
                        continue
                    for start_d in range(0, len(f_sel) - 7 + 1, 1):
                        win_idx = f_sel[start_d : start_d + 7]
                        if not np.all(np.diff(t_no[win_idx]) == pred_len):
                            continue
                        ob_w = ob_no[win_idx].reshape(-1)
                        if ob_w.mean() < 0.99:
                            continue
                        lg_w = lg_no[win_idx].reshape(-1).astype(np.float64)
                        lh_w = lh_no[win_idx].reshape(-1).astype(np.float64)
                        pg_w = pg_no[win_idx].reshape(-1).astype(np.float64)
                        ph_w = ph_no[win_idx].reshape(-1).astype(np.float64)
                        daily_pv_max = np.nanmax(np.where(ob_w, pg_w, np.nan).reshape(7, 24), axis=1)
                        if not np.all(np.isfinite(daily_pv_max)):
                            continue
                        if daily_pv_max.max() < (0.35 * pg_f_max):
                            continue
                        contrast = float(daily_pv_max.max() / max(daily_pv_max.min(), 0.05))
                        if contrast < 1.5 or daily_pv_max.min() < 0.01:
                            continue
                        rl_w, r2l_w = pearson_r_and_r2(lg_w[ob_w], lh_w[ob_w])
                        rp_w, r2p_w = pearson_r_and_r2(pg_w[ob_w], ph_w[ob_w])
                        if not (math.isfinite(r2l_w) and math.isfinite(r2p_w)):
                            continue
                        pv_strength = float(daily_pv_max.mean() / max(pg_global_max, 1e-6))
                        score = (
                            1.5 * r2p_w
                            + 1.0 * max(-0.2, min(r2l_w, 0.90))
                            + 0.35 * min(contrast, 4.0)
                            + 0.5 * pv_strength
                            + 0.4 * float(frow["R2_p"])
                        )
                        if score > best_wf_score:
                            best_wf_score = score
                            best_wf = {
                                "feeder_idx": int(f),
                                "feeder_id": str(b["feeder_ids"][f]),
                                "t_start": int(t_no[win_idx[0]]),
                                "r_l_7d": round(float(rl_w), 4),
                                "R2_l_7d": round(float(r2l_w), 4),
                                "r_p_7d": round(float(rp_w), 4),
                                "R2_p_7d": round(float(r2p_w), 4),
                                "pv_contrast": round(contrast, 2),
                                "win_idx": win_idx,
                            }

                if best_wf is None:
                    raise ValueError(f"No seven-day waveform met the selection criteria for {ds_name}.")
                w_idx = best_wf.pop("win_idx")
                t_span = fut_t_no[w_idx].reshape(-1)
                df_wf = pd.DataFrame({
                    "hour": np.arange(len(t_span), dtype=np.int32),
                    "t_idx": t_span.astype(np.int64),
                    "feeder_id": best_wf["feeder_id"],
                    "y_gt_kW": np.round(yg_no[w_idx].reshape(-1), 4),
                    "y_hat_kW": np.round(yh_no[w_idx].reshape(-1), 4),
                    "l_gt_kW": np.round(lg_no[w_idx].reshape(-1), 4),
                    "l_hat_kW": np.round(lh_no[w_idx].reshape(-1), 4),
                    "p_gt_kW": np.round(pg_no[w_idx].reshape(-1), 4),
                    "p_hat_kW": np.round(ph_no[w_idx].reshape(-1), 4),
                    "is_daylight": ms_no[w_idx].reshape(-1).astype(np.int8),
                })
                wf_path = xai_dir / f"layer1_waveform_{short_tag}.csv"
                df_wf.to_csv(wf_path, index=False)
                best_wf["csv"] = wf_path.name
                print(
                    f"  [Selected 7-day waveform {short_tag}] {best_wf['feeder_id']} "
                    f"(t0={best_wf['t_start']}, R2_p_7d={best_wf['R2_p_7d']}, R2_l_7d={best_wf['R2_l_7d']}, "
                    f"contrast={best_wf['pv_contrast']}x)",
                    flush=True,
                )
        pf_path = xai_dir / f"layer1_per_feeder_disagg_{short_tag}.csv"
        pd.DataFrame(per_feeder_rows).to_csv(pf_path, index=False)
        layer1_summary[ds_name] = {
            "models": model_agg_summary,
            "representative_7day_waveform": best_wf,
            "per_feeder_csv": pf_path.name,
            "full_test_scatter_csv": f"layer1_scatter_{short_tag}.csv",
        }

    return layer1_summary


# ===========================================================================
# LAYER 2: Zero-Label Blind Oracle Capacity Audit (FeederBW 1h, N=200)
# ===========================================================================
def _horizon_stability(
    out_dir: Path,
    oracle: Dict[str, Any],
    h24: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Compute capacity correlations from each run and the per-feeder seed mean."""
    ids = sorted(h24)
    capacity = np.array([oracle[fid]["PV_systems_kW"] for fid in ids], dtype=float)
    unseen = np.array([h24[fid]["is_unseen"] for fid in ids], dtype=bool)
    if not np.isfinite(capacity).all() or len(ids) != 200 or unseen.sum() != 32:
        raise ValueError("The paper audit requires 200 capacity labels and the 32-feeder holdout.")

    def metrics(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        rho = scipy_stats.spearmanr(x, y)[0]
        r = scipy_stats.pearsonr(x, y)[0]
        return np.asarray([rho, r, r ** 2])

    rows = []
    splits = {"all": np.ones(len(ids), dtype=bool), "seen": ~unseen, "unseen": unseen}
    for horizon in (24, 48, 96, 168):
        estimates = []
        for seed in (42, 2024, 2025):
            path = out_dir / "ckpt" / f"feederbw_1h_PA_H{horizon}_desolar_dag_s{seed}.json"
            record = json.loads(path.read_text(encoding="utf-8"))
            audit = record["per_feeder_audit"]
            if sorted(audit) != ids or any(audit[f]["is_unseen"] != h24[f]["is_unseen"] for f in ids):
                raise ValueError(f"Feeder IDs or split assignments differ in {path.name}.")
            estimates.append([audit[fid]["kappa_kw"] for fid in ids])
        values = np.asarray(estimates, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Incomplete capacity estimates at H={horizon}.")
        if horizon == 24:
            published = [h24[fid]["kappa_kw_mean"] for fid in ids]
            if not np.allclose(values.mean(axis=0), published, atol=5.01e-6, rtol=0.0):
                raise ValueError("The H24 summary and seed records differ. Reaggregate the same run.")
        for split, keep in splits.items():
            x = capacity[keep]
            y = values[:, keep]
            ensemble = metrics(x, y.mean(axis=0))
            per_seed = np.stack([metrics(x, seed_values) for seed_values in y])
            row = {"horizon_H": horizon, "split": split, "n_feeders": int(keep.sum())}
            for idx, name in enumerate(("spearman", "pearson", "r2")):
                row[f"{name}_mean3_ens"] = round(float(ensemble[idx]), 4)
                row[f"{name}_seed_mean"] = round(float(per_seed[:, idx].mean()), 4)
                row[f"{name}_seed_std"] = round(float(per_seed[:, idx].std(ddof=1)), 4)
            rows.append(row)
    return rows


def run_layer2_oracle_audit(
    data_dir: Path,
    out_dir: Path,
    xai_dir: Path,
) -> Dict[str, Any]:
    print("\n=== [LAYER 2] Zero-Label Blind Oracle Capacity Audit (FeederBW 1h) ===", flush=True)
    kappa_path = out_dir / "feederbw_1h_oracle_kappa.json"
    oracle_path = data_dir / "oracle_metadata.json"
    fbw_path = data_dir / "feederbw_1h.npz"

    k_data = json.loads(kappa_path.read_text(encoding="utf-8"))
    o_data = json.loads(oracle_path.read_text(encoding="utf-8"))
    h24 = k_data["models"]["desolar_dag_H24"]
    stab_rows = _horizon_stability(out_dir, o_data, h24)
    b = load_npz_bundle(str(fbw_path))

    # Extract empirical E/W asymmetry rho_ew & Yr2-vs-Yr1 PV slope ratio per feeder directly from data!
    y = b["y_eval_kW"].astype(np.float64)
    obs = b["obs_mask"]
    S = b["S_feats"].astype(np.float64)
    T_len, N_f = y.shape
    mid_t = b["split_bounds"][0]  # Year 1 (Train, ~1 yr) vs Year 2 (Val+Test, ~1 yr)

    ew_map: Dict[str, float] = {}
    drift_map: Dict[str, float] = {}
    for f in range(N_f):
        fid = str(b["feeder_ids"][f])
        sf = S[:, f, :] if S.ndim == 3 else S
        I_tot = np.maximum(sf[:, 0], 0.0) + np.maximum(sf[:, 1], 0.0)
        sin_az = sf[:, 7]
        m_eff = obs[:, f] & (sf[:, 11] > 0.5) & (I_tot > 1e-3) & (sf[:, 10] < 0.5)
        dy = np.diff(y[:, f])
        dI = np.diff(I_tot)
        m_pair = m_eff[1:] & m_eff[:-1]
        m_am = m_pair & (sin_az[1:] < 0.0)
        m_pm = m_pair & (sin_az[1:] >= 0.0)
        k_am = max(0.0, float(-(dy[m_am] * dI[m_am]).sum() / ((dI[m_am] ** 2).sum() + 0.02))) if m_am.any() else 0.0
        k_pm = max(0.0, float(-(dy[m_pm] * dI[m_pm]).sum() / ((dI[m_pm] ** 2).sum() + 0.02))) if m_pm.any() else 0.0
        ew_map[fid] = round((k_am - k_pm) / (k_am + k_pm + 0.05), 4)

        # Year 2 vs Year 1 empirical PV sensitivity ratio (detects mid-study PV installations!)
        m_y1 = m_pair.copy(); m_y1[mid_t - 1:] = False
        m_y2 = m_pair.copy(); m_y2[:mid_t - 1] = False
        k_y1 = max(0.0, float(-(dy[m_y1] * dI[m_y1]).sum() / ((dI[m_y1] ** 2).sum() + 0.02))) if m_y1.any() else 0.0
        k_y2 = max(0.0, float(-(dy[m_y2] * dI[m_y2]).sum() / ((dI[m_y2] ** 2).sum() + 0.02))) if m_y2.any() else 0.0
        drift_map[fid] = round(float((k_y2 + 0.5) / (k_y1 + 0.5)), 3)

    # The run aggregator already reports the mean and dispersion across seeds.
    rows = []
    for fid in sorted(h24):
        meta = o_data[fid]
        info0 = h24[fid]
        aid = int(info0["archetype_id"])
        rows.append({
            "feeder_id": fid,
            "substation_id": str(meta.get("substation_id", meta.get("Substation_ID", "unknown"))),
            "is_unseen": bool(info0["is_unseen"]),
            "archetype_id": aid,
            "archetype_label": ARCHETYPE_DISPLAY_LABELS.get(aid, f"C{aid+1}"),
            "PV_systems_kW": float(meta["PV_systems_kW"]),
            "kappa_kw_mean": float(info0["kappa_kw_mean"]),
            "kappa_kw_std": float(info0["kappa_kw_std"]),
            "gamma_pv_mean": float(info0["gamma_pv_mean"]),
            "rho_ew_hist": ew_map[fid],
            "yr2_vs_yr1_pv_ratio": drift_map[fid],
        })

    df = pd.DataFrame(rows)
    x_all = df["PV_systems_kW"].values.astype(np.float64)
    y_all = df["kappa_kw_mean"].values.astype(np.float64)
    slope, intercept = _ols_fit(x_all, y_all)
    df["ols_pred_kw"] = slope * df["PV_systems_kW"] + intercept
    df["residual_kw"] = df["kappa_kw_mean"] - df["ols_pred_kw"]

    # Bootstrap 95% CI for OLS slope & intercept (deterministic seed=42)
    rng = np.random.default_rng(42)
    n_boot = 2000
    b_slopes = np.empty(n_boot, dtype=np.float64)
    b_icpts = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        idx = rng.integers(0, len(x_all), size=len(x_all))
        b_slopes[bi], b_icpts[bi] = _ols_fit(x_all[idx], y_all[idx])

    def _stats_block(sub: pd.DataFrame) -> Dict[str, Any]:
        xv = sub["PV_systems_kW"].values.astype(np.float64)
        yv = sub["kappa_kw_mean"].values.astype(np.float64)
        sp_r, sp_p = scipy_stats.spearmanr(xv, yv)
        pe_r, pe_p = scipy_stats.pearsonr(xv, yv)
        sl, ic = _ols_fit(xv, yv)
        return {
            "n": int(len(sub)),
            "spearman_rho": round(float(sp_r), 4),
            "spearman_p": float(sp_p),
            "pearson_r": round(float(pe_r), 4),
            "pearson_p": float(pe_p),
            "r2_linear": round(float(pe_r ** 2), 4),
            "ols_slope": round(sl, 4),
            "ols_intercept_kw": round(ic, 4),
        }

    st_all = _stats_block(df)
    st_seen = _stats_block(df[~df["is_unseen"]])
    st_uns = _stats_block(df[df["is_unseen"]])

    # C1 and the zero-capacity subset are evaluated separately.
    df_c1 = df[df["archetype_id"] == 0]
    df_pv0 = df[df["PV_systems_kW"] <= 1e-6]
    df_c3 = df[df["archetype_id"] == 2]

    c1_stats = {
        "display_label": "C1: Load-Dominated (Low-PV)",
        "n_total": int(len(df_c1)),
        "n_seen": int((~df_c1["is_unseen"]).sum()),
        "n_unseen": int(df_c1["is_unseen"].sum()),
        "n_true_pv_zero": int((df_c1["PV_systems_kW"] <= 1e-6).sum()),
        "n_positive_pv": int((df_c1["PV_systems_kW"] > 1e-6).sum()),
        "oracle_pv_kw_median": round(float(df_c1["PV_systems_kW"].median()), 3),
        "oracle_pv_kw_mean": round(float(df_c1["PV_systems_kW"].mean()), 3),
        "oracle_pv_kw_max": round(float(df_c1["PV_systems_kW"].max()), 3),
        "kappa_kw_median": round(float(df_c1["kappa_kw_mean"].median()), 3),
        "kappa_kw_mean": round(float(df_c1["kappa_kw_mean"].mean()), 3),
    }
    pv0_stats = {
        "n_total": int(len(df_pv0)),
        "n_seen": int((~df_pv0["is_unseen"]).sum()),
        "n_unseen": int(df_pv0["is_unseen"].sum()),
        "kappa_kw_mean": round(float(df_pv0["kappa_kw_mean"].mean()), 3),
        "kappa_kw_median": round(float(df_pv0["kappa_kw_mean"].median()), 3),
        "kappa_kw_std": round(float(df_pv0["kappa_kw_mean"].std(ddof=1)), 3),
        "kappa_kw_p90": round(float(np.percentile(df_pv0["kappa_kw_mean"], 90)), 3),
        "kappa_kw_max": round(float(df_pv0["kappa_kw_mean"].max()), 3),
        "c3_deep_pv_kappa_mean": round(float(df_c3["kappa_kw_mean"].mean()), 3),
        "specificity_ratio_c3_to_pv0": round(float(df_c3["kappa_kw_mean"].mean() / max(df_pv0["kappa_kw_mean"].mean(), 1e-6)), 2),
    }

    # Top-5 under-inferred and Top-5 over-inferred outlier residual diagnostics
    top5_under = df.nsmallest(5, "residual_kw").copy()
    top5_under["outlier_type"] = "under_inferred"
    top5_over = df.nlargest(5, "residual_kw").copy()
    top5_over["outlier_type"] = "over_inferred"
    df_out = pd.concat([top5_under, top5_over], ignore_index=True)

    # Physical diagnosis tag per outlier
    diags = []
    for _, r in df_out.iterrows():
        notes = []
        if abs(r["rho_ew_hist"]) >= 0.15:
            ori = "East-leaning" if r["rho_ew_hist"] > 0 else "West-leaning"
            notes.append(f"{ori} azimuth (rho_ew={r['rho_ew_hist']:+.2f})")
        if r["yr2_vs_yr1_pv_ratio"] >= 1.25:
            notes.append(f"Mid-period PV expansion (Yr2/Yr1={r['yr2_vs_yr1_pv_ratio']:.2f}x)")
        elif r["yr2_vs_yr1_pv_ratio"] <= 0.80:
            notes.append(f"Yr2 attenuation/curtailment (Yr2/Yr1={r['yr2_vs_yr1_pv_ratio']:.2f}x)")
        if not notes:
            notes.append("Tilt/shading/export-curtailment or registry lag" if r["residual_kw"] < 0 else "Unregistered PV / optimal South tilt")
        diags.append("; ".join(notes))
    df_out["physical_diagnostic"] = diags

    # Save CSVs
    p_200 = xai_dir / "layer2_oracle_200_feeders.csv"
    p_stab = xai_dir / "layer2_oracle_horizon_stability.csv"
    p_out = xai_dir / "layer2_oracle_outliers.csv"
    df.to_csv(p_200, index=False)
    pd.DataFrame(stab_rows).to_csv(p_stab, index=False)
    df_out.to_csv(p_out, index=False)

    f157 = df[df["feeder_id"] == "feeder_157"]
    f157_info = None
    if not f157.empty:
        r0 = f157.iloc[0]
        f157_info = {
            "feeder_id": "feeder_157",
            "archetype_label": str(r0["archetype_label"]),
            "PV_systems_kW": round(float(r0["PV_systems_kW"]), 2),
            "kappa_kw_mean": round(float(r0["kappa_kw_mean"]), 2),
        }

    print(
        f"  [Oracle H=24 N=200] All rho={st_all['spearman_rho']}, r={st_all['pearson_r']}, R2={st_all['r2_linear']} "
        f"| Unseen(32) rho={st_uns['spearman_rho']}, r={st_uns['pearson_r']}, R2={st_uns['r2_linear']} "
        f"| slope={slope:.4f} (95% CI [{np.percentile(b_slopes, 2.5):.4f}, {np.percentile(b_slopes, 97.5):.4f}]) "
        f"| PV=0(n={pv0_stats['n_total']}): med={pv0_stats['kappa_kw_median']} kW",
        flush=True,
    )

    return {
        "h24_keys_used": ["desolar_dag_H24"],
        "all_feeders": st_all,
        "seen_feeders": st_seen,
        "unseen_lockbox_feeders": st_uns,
        "bootstrap_95ci": {
            "slope_ci95": [round(float(np.percentile(b_slopes, 2.5)), 4), round(float(np.percentile(b_slopes, 97.5)), 4)],
            "intercept_ci95": [round(float(np.percentile(b_icpts, 2.5)), 4), round(float(np.percentile(b_icpts, 97.5)), 4)],
        },
        "c1_load_dominated_audit": c1_stats,
        "true_zero_pv_audit": pv0_stats,
        "feeder_157_highlight": f157_info,
        "multi_horizon_stability": stab_rows,
        "top5_under_inferred": df_out[df_out["outlier_type"] == "under_inferred"][
            ["feeder_id", "is_unseen", "PV_systems_kW", "kappa_kw_mean", "residual_kw", "rho_ew_hist", "yr2_vs_yr1_pv_ratio", "physical_diagnostic"]
        ].to_dict(orient="records"),
        "top5_over_inferred": df_out[df_out["outlier_type"] == "over_inferred"][
            ["feeder_id", "is_unseen", "PV_systems_kW", "kappa_kw_mean", "residual_kw", "rho_ew_hist", "yr2_vs_yr1_pv_ratio", "physical_diagnostic"]
        ].to_dict(orient="records"),
        "csvs": {
            "feeders_200": p_200.name,
            "horizon_stability": p_stab.name,
            "outliers": p_out.name,
        },
    }


# ===========================================================================
# LAYER 3: Mechanism & Counterfactual XAI on FeederBW 1h
# ===========================================================================
def run_layer3_mechanism_xai(
    data_dir: Path,
    out_dir: Path,
    xai_dir: Path,
    device: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("\n=== [LAYER 3] Mechanism & Counterfactual XAI on FeederBW 1h ===", flush=True)
    fbw_path = data_dir / "feederbw_1h.npz"
    des_model, b, _ = _load_ckpt_model(fbw_path, out_dir, "feederbw_1h", "desolar_dag", pred_len=24, seed=42, device=device)
    dag_model, _, _ = _load_ckpt_model(fbw_path, out_dir, "feederbw_1h", "dag", pred_len=24, seed=42, device=device)
    dagl_model, _, _ = _load_ckpt_model(fbw_path, out_dir, "feederbw_1h", "dag_large", pred_len=24, seed=42, device=device)

    seq_len = 168
    pred_len = 24
    period = 24
    s_0 = float(b["s_0"])
    n_val, T = b["split_bounds"][1], b["split_bounds"][2]
    hod = _compute_local_hod(b)
    regime = compute_pure_weather_regime_masks(b)
    y_t, m_t, s_t, e_t = _prepare_storage_tensors(b, device)

    # --- 3A: Scan ALL Test S2C flip days on C3_DeepPV Seen feeders for clean counterfactual ---
    arch = b["archetype_id"]
    c3_seen = [int(f) for f in b["seen_feeder_idx"].tolist() if arch[f] == 2]
    s2c_m = regime["s2c_midday"]

    cand_f, cand_t = [], []
    t_lo = max(n_val, seq_len)
    for f in c3_seen:
        s2c_ts = np.where(s2c_m[t_lo : T - pred_len, f])[0] + t_lo
        seen_t0 = set()
        for ts in s2c_ts:
            # Align t0 to local hour 00:00 of the cloudy flip day
            shift_h = int(hod[ts])
            t0 = int(ts - shift_h)
            if t0 < t_lo or t0 + pred_len > T or t0 in seen_t0:
                continue
            seen_t0.add(t0)
            # Require complete observation in [-48, +24)
            if not b["obs_mask"][t0 - 48 : t0 + pred_len, f].all():
                continue
            # Require genuine sunny yesterday with reverse flow (< -12 kW)
            y_prev24 = b["y_eval_kW"][t0 - 24 : t0, f]
            if float(y_prev24.min()) > -12.0:
                continue
            cand_f.append(f)
            cand_t.append(t0)

    if not cand_f:
        raise ValueError("No FeederBW S2C windows met the candidate criteria.")
    cand_f_arr = np.array(cand_f, dtype=np.int64)
    cand_t_arr = np.array(cand_t, dtype=np.int64)
    print(f"  Scanning {len(cand_f_arr)} C3_DeepPV S2C flip-day candidates...", flush=True)

    b_cand = GPUFeederWindowBatcher(
        y_t, m_t, s_t, e_t, cand_f_arr, cand_t_arr, seq_len, pred_len,
        batch_size=256, shuffle=False, protocol="A", e_cal_dim=b["e_cal_dim"], device=device,
    )
    des_y, des_lf, des_pf, des_lh, des_ph, dag_y, dagl_y, gt_y, hist_y = [], [], [], [], [], [], [], [], []
    with torch.inference_mode():
        for y_h, s_h, s_f, e_h, e_f, y_f, m_h, _ in b_cand:
            od = _call_model_forward(des_model, y_h, s_h, s_f, e_h, e_f, m_h, protocol="A")
            og = _call_model_forward(dag_model, y_h, s_h, s_f, e_h, e_f, m_h, protocol="A")
            ogl = _call_model_forward(dagl_model, y_h, s_h, s_f, e_h, e_f, m_h, protocol="A")
            des_y.append((od["y_hat"].float() * s_0).cpu().numpy())
            des_lf.append((od["l_hat_fut"].float() * s_0).cpu().numpy())
            des_pf.append((od["p_hat_fut"].float() * s_0).cpu().numpy())
            des_lh.append((od["l_hat_hist"].float()[:, -48:] * s_0).cpu().numpy())
            des_ph.append((od["p_hat_hist"].float()[:, -48:] * s_0).cpu().numpy())
            dag_y.append((og["y_hat"].float() * s_0).cpu().numpy())
            dagl_y.append((ogl["y_hat"].float() * s_0).cpu().numpy())
            gt_y.append((y_f.float() * s_0).cpu().numpy())
            hist_y.append((y_h.float()[:, -48:] * s_0).cpu().numpy())

    des_y = np.concatenate(des_y, axis=0)
    des_lf = np.concatenate(des_lf, axis=0)
    des_pf = np.concatenate(des_pf, axis=0)
    des_lh = np.concatenate(des_lh, axis=0)
    des_ph = np.concatenate(des_ph, axis=0)
    dag_y = np.concatenate(dag_y, axis=0)
    dagl_y = np.concatenate(dagl_y, axis=0)
    gt_y = np.concatenate(gt_y, axis=0)
    hist_y = np.concatenate(hist_y, axis=0)

    mid_slice = slice(10, 15)  # Local hours 10:00..14:00 (midday peak PV window)
    scored_cands = []
    for i in range(len(cand_f_arr)):
        f = int(cand_f_arr[i])
        t0 = int(cand_t_arr[i])
        fid = str(b["feeder_ids"][f])
        # Check the historical gross-load estimate for spikes.
        lh48 = des_lh[i]
        yh48 = hist_y[i]
        lf24 = des_lf[i]
        yg24 = gt_y[i]
        yd24 = des_y[i]
        yg_dag24 = dag_y[i]

        # Physical smoothness checks on l_hat_hist
        l_max = float(lh48.max())
        l_min = float(lh48.min())
        l_step_max = float(np.max(np.abs(np.diff(lh48))))
        # Compare midday l_hat_hist peak vs nighttime/evening baseline of same feeder
        night_y_p95 = float(np.percentile(yh48[yh48 > 0.0], 95)) if (yh48 > 0.0).any() else 20.0
        if l_min < -2.0:
            continue
        if l_max > max(1.65 * night_y_p95, 42.0):
            continue
        if l_step_max > 14.0:
            continue
        # Require clean cloudy target day (positive midday net load, strong swing from sunny yesterday)
        y_prev_min = float(yh48[-24:].min())
        y_fut_mid_mean = float(yg24[mid_slice].mean())
        if y_prev_min > -15.0 or y_fut_mid_mean < 4.0:
            continue

        des_mae24 = float(np.mean(np.abs(yg24 - yd24)))
        dag_mae24 = float(np.mean(np.abs(yg24 - yg_dag24)))
        des_maemid = float(np.mean(np.abs(yg24[mid_slice] - yd24[mid_slice])))
        dag_maemid = float(np.mean(np.abs(yg24[mid_slice] - yg_dag24[mid_slice])))
        # Choose an illustrative case with lower 24 h and midday MAE than DAG.
        gain_24 = dag_mae24 - des_mae24
        gain_mid = dag_maemid - des_maemid
        if gain_24 <= 0.8 or gain_mid <= 2.0 or des_mae24 > 3.6:
            continue

        # Also check clear-sky vs cloudy contrast (k_t yesterday midday vs target midday)
        sf_all = b["S_feats"][:, f, :] if b["S_feats"].ndim == 3 else b["S_feats"]
        kt_prev = float(sf_all[t0 - 24 + 10 : t0 - 24 + 15, 4].mean())
        kt_fut = float(sf_all[t0 + 10 : t0 + 15, 4].mean())
        if kt_prev < 0.58 or kt_fut > 0.36:
            continue

        # Smoothness & visual clarity composite score
        # Penalize noisy jagged l_hat_hist and reward large clean gain on BOTH 24h & midday
        smooth_pen = 0.15 * l_step_max + 0.05 * max(0.0, l_max - night_y_p95)
        score = (
            1.6 * gain_24
            + 1.0 * gain_mid
            + 0.06 * (y_fut_mid_mean - y_prev_min)
            - 0.6 * des_mae24
            - smooth_pen
        )
        scored_cands.append({
            "idx": i,
            "feeder_idx": f,
            "feeder_id": fid,
            "t0": t0,
            "score": round(score, 4),
            "des_mae_24h": round(des_mae24, 3),
            "dag_mae_24h": round(dag_mae24, 3),
            "des_mae_midday": round(des_maemid, 3),
            "dag_mae_midday": round(dag_maemid, 3),
            "gain_24h_pct": round(100.0 * gain_24 / max(dag_mae24, 1e-6), 1),
            "gain_midday_pct": round(100.0 * gain_mid / max(dag_maemid, 1e-6), 1),
            "y_prev_min_kW": round(y_prev_min, 2),
            "y_fut_mid_mean_kW": round(y_fut_mid_mean, 2),
            "l_hist_max_kW": round(l_max, 2),
            "l_hist_step_max_kW": round(l_step_max, 2),
            "kt_prev_mid": round(kt_prev, 3),
            "kt_fut_mid": round(kt_fut, 3),
        })

    scored_cands.sort(key=lambda d: -d["score"])
    if not scored_cands:
        raise RuntimeError("No clean S2C counterfactual candidate passed strict physical smoothness filters!")
    best_s2c = scored_cands[0]
    bi = best_s2c["idx"]
    f_pick = best_s2c["feeder_idx"]
    t_pick = best_s2c["t0"]
    print(
        f"  [Clean S2C Case] {best_s2c['feeder_id']} (t0={t_pick}): "
        f"24h MAE DeSolar={best_s2c['des_mae_24h']} vs DAG={best_s2c['dag_mae_24h']} (-{best_s2c['gain_24h_pct']}%), "
        f"Midday MAE DeSolar={best_s2c['des_mae_midday']} vs DAG={best_s2c['dag_mae_midday']} (-{best_s2c['gain_midday_pct']}%), "
        f"l_hist_max={best_s2c['l_hist_max_kW']} kW, step_max={best_s2c['l_hist_step_max_kW']} kW",
        flush=True,
    )

    # Save Layer 3A counterfactual waveform CSV (48h hist + 24h fut)
    sf_pick = b["S_feats"][:, f_pick, :] if b["S_feats"].ndim == 3 else b["S_feats"]
    t_rel = np.arange(-48, 24, dtype=np.int32)
    t_abs = t_pick + t_rel
    wf_df = pd.DataFrame({
        "rel_hour": t_rel,
        "t_idx": t_abs,
        "local_hour": hod[t_abs],
        "segment": ["hist"] * 48 + ["fut"] * 24,
        "y_true_kW": np.round(np.concatenate([hist_y[bi], gt_y[bi]]), 4),
        "l_hat_kW": np.round(np.concatenate([des_lh[bi], des_lf[bi]]), 4),
        "p_hat_kW": np.round(np.concatenate([des_ph[bi], des_pf[bi]]), 4),
        "desolar_y_hat_kW": np.round(np.concatenate([hist_y[bi], des_y[bi]]), 4),
        "dag_y_hat_kW": np.round(np.concatenate([hist_y[bi], dag_y[bi]]), 4),
        "dag_large_y_hat_kW": np.round(np.concatenate([hist_y[bi], dagl_y[bi]]), 4),
        "GHI_norm": np.round(sf_pick[t_abs, 2], 4),
        "k_t": np.round(sf_pick[t_abs, 4], 4),
    })
    p_wf = xai_dir / "layer3_s2c_counterfactual_waveform.csv"
    wf_df.to_csv(p_wf, index=False)

    # --- 3B: Learned Snow Transmittance Curve eta_snow(SH) across SH = 0..15 cm ---
    sh_cm = np.linspace(0.0, 15.0, 151, dtype=np.float32)
    sh_m = sh_cm / 100.0
    sh_x10 = sh_m * 10.0  # Channel 9 unit: decimeters (m * 10)
    has_snow_flag = (sh_m > 0.01).astype(np.float32)
    with torch.inference_mode():
        sh_in = torch.stack([torch.from_numpy(sh_x10), torch.from_numpy(has_snow_flag)], dim=-1).to(device)
        raw = des_model.solar_net.snow_net(sh_in).squeeze(-1)
        rate = F.softplus(raw + 1.0)
        eta_snow = (1.0 / (1.0 + rate * torch.from_numpy(sh_x10).to(device))).cpu().numpy()
        # Also evaluate smooth hypothetical curve with has_snow=0 and has_snow=1 for diagnostics
        sh_in_0 = torch.stack([torch.from_numpy(sh_x10), torch.zeros_like(torch.from_numpy(sh_x10))], dim=-1).to(device)
        sh_in_1 = torch.stack([torch.from_numpy(sh_x10), torch.ones_like(torch.from_numpy(sh_x10))], dim=-1).to(device)
        eta_flag0 = (1.0 / (1.0 + F.softplus(des_model.solar_net.snow_net(sh_in_0).squeeze(-1) + 1.0) * torch.from_numpy(sh_x10).to(device))).cpu().numpy()
        eta_flag1 = (1.0 / (1.0 + F.softplus(des_model.solar_net.snow_net(sh_in_1).squeeze(-1) + 1.0) * torch.from_numpy(sh_x10).to(device))).cpu().numpy()

    snow_df = pd.DataFrame({
        "SH_cm": np.round(sh_cm, 3),
        "SH_m": np.round(sh_m, 4),
        "has_snow_flag": has_snow_flag.astype(int),
        "eta_snow": np.round(eta_snow, 5),
        "eta_snow_branch_flag0": np.round(eta_flag0, 5),
        "eta_snow_branch_flag1": np.round(eta_flag1, 5),
    })
    p_snow = xai_dir / "layer3_snow_transmittance.csv"
    snow_df.to_csv(p_snow, index=False)
    print(
        f"  [Snow Transmittance] eta(0cm)={eta_snow[0]:.4f}, eta(1cm)={eta_snow[10]:.4f}, "
        f"eta(1.1cm)={eta_snow[11]:.4f}, eta(5cm)={eta_snow[50]:.4f}, eta(15cm)={eta_snow[150]:.4f}",
        flush=True,
    )

    # --- 3C: Learned Diurnal East/West Azimuth Efficiency 2*sigmoid(h_dir(az | z_pv)) ---
    # Compute z_pv and empirical rho_ew for every C3_DeepPV feeder over Test summer clear windows
    # Find a sunny summer stretch in Test split (around high G_cs, low snow)
    s_ref_2d = b["S_feats"][:, 0, :] if b["S_feats"].ndim == 3 else b["S_feats"]
    # Pick best clear-sky summer test day (highest sum(GHI) & high G_cs)
    n_test_days = (T - t_lo - 24) // 24
    best_cs_t0 = t_lo
    best_cs_ghi = -1.0
    for d in range(n_test_days):
        t_cand = t_lo + d * 24
        # Align to local hour 0
        t_cand = t_cand - int(hod[t_cand])
        if t_cand < t_lo or t_cand + 24 > T:
            continue
        ghi_day = float(s_ref_2d[t_cand : t_cand + 24, 2].sum())
        kt_day = float(s_ref_2d[t_cand + 10 : t_cand + 15, 4].mean())
        if ghi_day > best_cs_ghi and kt_day > 0.72:
            best_cs_ghi = ghi_day
            best_cs_t0 = t_cand

    # Extract z_pv and rho_ew across 12 summer origins for all C3 feeders
    c3_all = np.where(arch == 2)[0]
    sample_t0s = np.linspace(max(t_lo, best_cs_t0 - 15 * 24), min(T - 24, best_cs_t0 + 15 * 24), 12).astype(np.int64)
    f_grid = np.repeat(c3_all, len(sample_t0s))
    t_grid = np.tile(sample_t0s, len(c3_all))
    b_az = GPUFeederWindowBatcher(
        y_t, m_t, s_t, e_t, f_grid, t_grid, seq_len, pred_len,
        batch_size=256, shuffle=False, protocol="A", e_cal_dim=b["e_cal_dim"], device=device,
    )
    z_list, rho_list = [], []
    with torch.inference_mode():
        for y_h, s_h, _, _, _, _, m_h, _ in b_az:
            _, dimless = des_model.solar_net.stat_extractor(y_h, s_h, obs_hist=m_h)
            _, _, z_pv = des_model.solar_net.infer_feeder_state(y_h, s_h, obs_hist=m_h)
            z_list.append(z_pv.cpu().numpy())
            rho_list.append(dimless[:, 2].cpu().numpy())  # index 2 = rho_ew
    z_all = np.concatenate(z_list, axis=0).reshape(len(c3_all), len(sample_t0s), -1).mean(axis=1)
    rho_all = np.concatenate(rho_list, axis=0).reshape(len(c3_all), len(sample_t0s)).mean(axis=1)

    # Top-8 East-leaning (highest positive rho_ew) vs Top-8 West-leaning (most negative rho_ew) vs Mid-8 South
    ord_ew = np.argsort(rho_all)
    west_idx = ord_ew[:8]
    east_idx = ord_ew[-8:]
    mid_start = max(0, len(ord_ew) // 2 - 4)
    south_idx = ord_ew[mid_start : mid_start + 8]

    # Evaluate eff_dir & eff_dif along the clear-sky summer day trajectory
    sky_day = torch.from_numpy(s_ref_2d[best_cs_t0 : best_cs_t0 + 24, :9].astype(np.float32)).to(device)
    day_hours = hod[best_cs_t0 : best_cs_t0 + 24]
    day_mask = s_ref_2d[best_cs_t0 : best_cs_t0 + 24, 11] > 0.5
    sin_az_day = s_ref_2d[best_cs_t0 : best_cs_t0 + 24, 7]
    cos_az_day = s_ref_2d[best_cs_t0 : best_cs_t0 + 24, 8]
    # Azimuth in degrees from North (0=N, 90=E, 180=S, 270=W)
    az_deg = (np.degrees(np.arctan2(sin_az_day, cos_az_day)) + 360.0) % 360.0

    def _eval_group_eff(idxs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        z_g = torch.from_numpy(z_all[idxs].astype(np.float32)).to(device)  # [G, d_z]
        G = z_g.shape[0]
        sky_exp = sky_day.unsqueeze(0).expand(G, 24, 9)
        z_exp = z_g.unsqueeze(1).expand(G, 24, -1)
        with torch.inference_mode():
            logits = des_model.solar_net.eff_net(torch.cat([sky_exp, z_exp], dim=-1))
            eff_dir = (2.0 * torch.sigmoid(logits[..., 0])).cpu().numpy()
            eff_dif = (2.0 * torch.sigmoid(logits[..., 1])).cpu().numpy()
        return eff_dir.mean(axis=0), eff_dir.std(axis=0, ddof=1), eff_dif.mean(axis=0)

    e_mean, e_std, e_dif = _eval_group_eff(east_idx)
    w_mean, w_std, w_dif = _eval_group_eff(west_idx)
    s_mean, s_std, s_dif = _eval_group_eff(south_idx)

    az_df = pd.DataFrame({
        "local_hour": day_hours,
        "is_daylight": day_mask.astype(int),
        "azimuth_deg": np.round(az_deg, 2),
        "sin_az": np.round(sin_az_day, 4),
        "east_eff_dir_mean": np.round(e_mean, 4),
        "east_eff_dir_std": np.round(e_std, 4),
        "west_eff_dir_mean": np.round(w_mean, 4),
        "west_eff_dir_std": np.round(w_std, 4),
        "south_eff_dir_mean": np.round(s_mean, 4),
        "south_eff_dir_std": np.round(s_std, 4),
        "east_eff_dif_mean": np.round(e_dif, 4),
        "west_eff_dif_mean": np.round(w_dif, 4),
    })
    p_az = xai_dir / "layer3_azimuth_efficiency.csv"
    az_df.to_csv(p_az, index=False)
    # Morning (h=8..10) vs Afternoon (h=14..16) contrast
    am_m = (day_hours >= 8) & (day_hours <= 10)
    pm_m = (day_hours >= 14) & (day_hours <= 16)
    print(
        f"  [Azimuth Gain] East-group(rho_ew={rho_all[east_idx].mean():+.3f}): AM={e_mean[am_m].mean():.3f} vs PM={e_mean[pm_m].mean():.3f} | "
        f"West-group(rho_ew={rho_all[west_idx].mean():+.3f}): AM={w_mean[am_m].mean():.3f} vs PM={w_mean[pm_m].mean():.3f}",
        flush=True,
    )

    # --- 3D: Module 3 DAG TCM/CCM Dual-Fusion Gate g_fus(h) across h=1..24 ---
    # Capture g_fus via forward hook on model.dag.fusion_gate over Test S2C windows & All Test windows
    def _collect_gfus(mdl: torch.nn.Module, f_arr: np.ndarray, t_arr: np.ndarray) -> np.ndarray:
        captured = []
        handle = mdl.dag.fusion_gate.register_forward_hook(lambda mod, inp, out: captured.append(out.detach().float().cpu().numpy()))
        try:
            bt = GPUFeederWindowBatcher(
                y_t, m_t, s_t, e_t, f_arr, t_arr, seq_len, pred_len,
                batch_size=256, shuffle=False, protocol="A", e_cal_dim=b["e_cal_dim"], device=device,
            )
            with torch.inference_mode():
                for y_h, s_h, s_f, e_h, e_f, _, m_h, _ in bt:
                    _call_model_forward(mdl, y_h, s_h, s_f, e_h, e_f, m_h, protocol="A")
        finally:
            handle.remove()
        return np.concatenate(captured, axis=0)

    # Select 256 strided S2C windows (same pool used in Layer 4!) + 512 general Test windows
    n_s2c_use = min(256, len(cand_f_arr))
    s2c_pick_idx = np.linspace(0, len(cand_f_arr) - 1, n_s2c_use).astype(np.int64)
    s2c_f_256 = cand_f_arr[s2c_pick_idx]
    s2c_t_256 = cand_t_arr[s2c_pick_idx]

    f_gen, t_gen, _ = build_valid_window_pairs(
        b["obs_mask"], b["seen_feeder_idx"], "test", b["split_bounds"], seq_len, pred_len, stride=24
    )
    gen_pick = np.linspace(0, len(f_gen) - 1, min(512, len(f_gen))).astype(np.int64)

    gf_des_s2c = _collect_gfus(des_model, s2c_f_256, s2c_t_256)
    gf_des_all = _collect_gfus(des_model, f_gen[gen_pick], t_gen[gen_pick])
    gf_dag_s2c = _collect_gfus(dag_model, s2c_f_256, s2c_t_256)

    gf_df = pd.DataFrame({
        "horizon_h": np.arange(1, pred_len + 1, dtype=np.int32),
        "desolar_s2c_g_tcm_mean": np.round(gf_des_s2c.mean(axis=0), 4),
        "desolar_s2c_g_tcm_std": np.round(gf_des_s2c.std(axis=0, ddof=1), 4),
        "desolar_all_g_tcm_mean": np.round(gf_des_all.mean(axis=0), 4),
        "desolar_all_g_tcm_std": np.round(gf_des_all.std(axis=0, ddof=1), 4),
        "dag_s2c_g_tcm_mean": np.round(gf_dag_s2c.mean(axis=0), 4),
        "dag_s2c_g_tcm_std": np.round(gf_dag_s2c.std(axis=0, ddof=1), 4),
    })
    p_gf = xai_dir / "layer3_fusion_gate.csv"
    gf_df.to_csv(p_gf, index=False)
    print(
        f"  [Fusion Gate g_fus] DeSolar-DAG S2C: mean={gf_des_s2c.mean():.3f} (h=1:{gf_des_s2c[:,0].mean():.3f}, "
        f"h=12:{gf_des_s2c[:,11].mean():.3f}, h=24:{gf_des_s2c[:,23].mean():.3f}) | "
        f"DAG S2C mean={gf_dag_s2c.mean():.3f}",
        flush=True,
    )

    layer3_summary = {
        "selected_s2c_case": best_s2c,
        "top5_clean_s2c_candidates": scored_cands[:5],
        "snow_transmittance": {
            "eta_0cm": round(float(eta_snow[0]), 4),
            "eta_1cm": round(float(eta_snow[10]), 4),
            "eta_1p1cm": round(float(eta_snow[11]), 4),
            "eta_5cm": round(float(eta_snow[50]), 4),
            "eta_10cm": round(float(eta_snow[100]), 4),
            "eta_15cm": round(float(eta_snow[150]), 4),
            "binary_step_threshold_cm": 1.0,
        },
        "azimuth_efficiency": {
            "clear_sky_ref_t0": int(best_cs_t0),
            "east_group_n": int(len(east_idx)),
            "east_group_rho_ew_mean": round(float(rho_all[east_idx].mean()), 4),
            "east_group_am_eff": round(float(e_mean[am_m].mean()), 4),
            "east_group_pm_eff": round(float(e_mean[pm_m].mean()), 4),
            "west_group_n": int(len(west_idx)),
            "west_group_rho_ew_mean": round(float(rho_all[west_idx].mean()), 4),
            "west_group_am_eff": round(float(w_mean[am_m].mean()), 4),
            "west_group_pm_eff": round(float(w_mean[pm_m].mean()), 4),
            "east_feeders": [str(b["feeder_ids"][c3_all[i]]) for i in east_idx],
            "west_feeders": [str(b["feeder_ids"][c3_all[i]]) for i in west_idx],
        },
        "fusion_gate": {
            "n_s2c_windows": int(n_s2c_use),
            "desolar_s2c_mean": round(float(gf_des_s2c.mean()), 4),
            "desolar_s2c_h1": round(float(gf_des_s2c[:, 0].mean()), 4),
            "desolar_s2c_h12": round(float(gf_des_s2c[:, 11].mean()), 4),
            "desolar_s2c_h24": round(float(gf_des_s2c[:, 23].mean()), 4),
            "desolar_all_mean": round(float(gf_des_all.mean()), 4),
            "dag_s2c_mean": round(float(gf_dag_s2c.mean()), 4),
        },
        "csvs": {
            "s2c_waveform": p_wf.name,
            "snow_transmittance": p_snow.name,
            "azimuth_efficiency": p_az.name,
            "fusion_gate": p_gf.name,
        },
    }
    handoff = {
        "des_model": des_model,
        "dag_model": dag_model,
        "bundle": b,
        "tensors": (y_t, m_t, s_t, e_t),
        "s2c_f_256": s2c_f_256,
        "s2c_t_256": s2c_t_256,
        "best_s2c": best_s2c,
    }
    return layer3_summary, handoff


# ===========================================================================
# LAYER 4: Dual-Branch Integrated Gradients + S2C Single-Sample Waterfall
# ===========================================================================
def _compute_dual_branch_ig(
    model: torch.nn.Module,
    y_h: torch.Tensor,
    s_h: torch.Tensor,
    s_f: torch.Tensor,
    e_h: torch.Tensor,
    e_f: torch.Tensor,
    m_h: torch.Tensor,
    m_steps: int = 20,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """
    Approximate integrated gradients with 20 midpoint steps over future exogenous
    inputs for the following horizon averages.
      - Load Branch output: l_hat_fut (mean over horizon)
      - PV Branch output:   p_hat_fut (mean over horizon)
      - Net-Load output:    y_hat     (mean over horizon)
    Baseline: zero for all continuous weather/solar/calendar channels, preserving
    the binary astronomical daylight indicator m_sun (idx 11) so piecewise gating
    is exact along the interpolation path.
    """
    N = y_h.shape[0]
    C_s = s_f.shape[-1]
    C_e = e_f.shape[-1]

    ig_load_s = torch.zeros(N, s_f.shape[1], C_s, device=s_f.device, dtype=torch.float32)
    ig_load_e = torch.zeros(N, e_f.shape[1], C_e, device=e_f.device, dtype=torch.float32)
    ig_pv_s = torch.zeros(N, s_f.shape[1], C_s, device=s_f.device, dtype=torch.float32)
    ig_pv_e = torch.zeros(N, e_f.shape[1], C_e, device=e_f.device, dtype=torch.float32)

    delta_l_total = []
    delta_p_total = []

    alphas = [(k + 0.5) / float(m_steps) for k in range(m_steps)]

    for st in range(0, N, batch_size):
        ed = min(N, st + batch_size)
        yb = y_h[st:ed]
        shb = s_h[st:ed]
        sfb = s_f[st:ed]
        ehb = e_h[st:ed]
        efb = e_f[st:ed]
        mhb = m_h[st:ed]

        # Baseline: zeros except deterministic daylight flag m_sun (channel 11)
        s_base = torch.zeros_like(sfb)
        s_base[..., 11] = sfb[..., 11]
        e_base = torch.zeros_like(efb)

        ds_b = sfb - s_base
        de_b = efb - e_base

        # Endpoint check for IG Completeness Axiom
        with torch.inference_mode():
            out_1 = _call_model_forward(model, yb, shb, sfb, ehb, efb, mhb, protocol="A")
            out_0 = _call_model_forward(model, yb, shb, s_base, ehb, e_base, mhb, protocol="A")
            delta_l_total.append((out_1["l_hat_fut"].mean(dim=1) - out_0["l_hat_fut"].mean(dim=1)).cpu().numpy())
            delta_p_total.append((out_1["p_hat_fut"].mean(dim=1) - out_0["p_hat_fut"].mean(dim=1)).cpu().numpy())

        g_ls = torch.zeros_like(sfb)
        g_le = torch.zeros_like(efb)
        g_ps = torch.zeros_like(sfb)
        g_pe = torch.zeros_like(efb)

        for alpha in alphas:
            s_in = (s_base + alpha * ds_b).detach().requires_grad_(True)
            e_in = (e_base + alpha * de_b).detach().requires_grad_(True)

            # 1) Load branch gradient
            model.zero_grad(set_to_none=True)
            out_l = _call_model_forward(model, yb, shb, s_in, ehb, e_in, mhb, protocol="A")
            loss_l = out_l["l_hat_fut"].mean(dim=1).sum()
            gl_s, gl_e = torch.autograd.grad(loss_l, (s_in, e_in), retain_graph=False, allow_unused=True)
            if gl_s is not None:
                g_ls += gl_s.detach()
            if gl_e is not None:
                g_le += gl_e.detach()

            # 2) PV branch gradient
            s_in2 = (s_base + alpha * ds_b).detach().requires_grad_(True)
            e_in2 = (e_base + alpha * de_b).detach().requires_grad_(True)
            model.zero_grad(set_to_none=True)
            out_p = _call_model_forward(model, yb, shb, s_in2, ehb, e_in2, mhb, protocol="A")
            loss_p = out_p["p_hat_fut"].mean(dim=1).sum()
            gp_s, gp_e = torch.autograd.grad(loss_p, (s_in2, e_in2), retain_graph=False, allow_unused=True)
            if gp_s is not None:
                g_ps += gp_s.detach()
            if gp_e is not None:
                g_pe += gp_e.detach()

        ig_load_s[st:ed] = ds_b * (g_ls / float(m_steps))
        ig_load_e[st:ed] = de_b * (g_le / float(m_steps))
        ig_pv_s[st:ed] = ds_b * (g_ps / float(m_steps))
        ig_pv_e[st:ed] = de_b * (g_pe / float(m_steps))

    model.zero_grad(set_to_none=True)

    # Check completeness error (|sum(IG) - (f(x) - f(x_0))| / mean(|f(x)-f(x_0)|))
    dl_true = np.concatenate(delta_l_total)
    dp_true = np.concatenate(delta_p_total)
    dl_ig = (ig_load_s.sum(dim=(1, 2)) + ig_load_e.sum(dim=(1, 2))).cpu().numpy()
    dp_ig = (ig_pv_s.sum(dim=(1, 2)) + ig_pv_e.sum(dim=(1, 2))).cpu().numpy()

    comp_err_l = float(np.mean(np.abs(dl_ig - dl_true)) / max(np.mean(np.abs(dl_true)), 1e-6))
    comp_err_p = float(np.mean(np.abs(dp_ig - dp_true)) / max(np.mean(np.abs(dp_true)), 1e-6))

    # Feature-level mean |IG| (averaged across windows, summed over horizon to match output unit!)
    return {
        "load_s_abs": ig_load_s.sum(dim=1).abs().mean(dim=0).cpu().numpy(),
        "load_e_abs": ig_load_e.sum(dim=1).abs().mean(dim=0).cpu().numpy(),
        "pv_s_abs": ig_pv_s.sum(dim=1).abs().mean(dim=0).cpu().numpy(),
        "pv_e_abs": ig_pv_e.sum(dim=1).abs().mean(dim=0).cpu().numpy(),
        "load_s_signed": ig_load_s.sum(dim=1).mean(dim=0).cpu().numpy(),
        "load_e_signed": ig_load_e.sum(dim=1).mean(dim=0).cpu().numpy(),
        "pv_s_signed": ig_pv_s.sum(dim=1).mean(dim=0).cpu().numpy(),
        "pv_e_signed": ig_pv_e.sum(dim=1).mean(dim=0).cpu().numpy(),
        "completeness_rel_err_load": round(comp_err_l, 5),
        "completeness_rel_err_pv": round(comp_err_p, 5),
    }


def run_layer4_ig_and_waterfall(
    data_dir: Path,
    out_dir: Path,
    xai_dir: Path,
    handoff: Dict[str, Any],
    device: str,
) -> Dict[str, Any]:
    print("\n=== [LAYER 4] Dual-Branch Integrated Gradients + S2C Single-Sample Waterfall ===", flush=True)
    des_model = handoff["des_model"]
    dag_model = handoff["dag_model"]
    b = handoff["bundle"]
    y_t, m_t, s_t, e_t = handoff["tensors"]
    s2c_f_256 = handoff["s2c_f_256"]
    s2c_t_256 = handoff["s2c_t_256"]
    best_s2c = handoff["best_s2c"]
    seq_len, pred_len = 168, 24
    s_0 = float(b["s_0"])

    # Load all 256 S2C flip windows onto GPU
    bt256 = GPUFeederWindowBatcher(
        y_t, m_t, s_t, e_t, s2c_f_256, s2c_t_256, seq_len, pred_len,
        batch_size=len(s2c_f_256), shuffle=False, protocol="A",
        e_cal_dim=b["e_cal_dim"], device=device,
    )
    y_h, s_h, s_f, e_h, e_f, _, m_h, _ = next(iter(bt256))

    t_ig0 = time.time()
    ig_des = _compute_dual_branch_ig(des_model, y_h, s_h, s_f, e_h, e_f, m_h, m_steps=20, batch_size=64)
    # Repeat on the bottleneck ablation using the same windows and baseline.
    wob_model, _, _ = _load_ckpt_model(
        data_dir / "feederbw_1h.npz", out_dir, "feederbw_1h",
        "desolar_dag_wo_bottleneck", pred_len=24, seed=42, device=device,
    )
    ig_wob = _compute_dual_branch_ig(wob_model, y_h, s_h, s_f, e_h, e_f, m_h, m_steps=20, batch_size=64)
    print(
        f"  [Dual-Branch IG m=20, N={len(s2c_f_256)}] done in {time.time() - t_ig0:.2f}s | "
        f"Completeness err: Load={ig_des['completeness_rel_err_load']*100:.2f}%, PV={ig_des['completeness_rel_err_pv']*100:.2f}%",
        flush=True,
    )

    s_names = [str(x) for x in b["s_feat_names"]]
    e_names = [str(x) for x in b["e_feat_names"]]

    def _pack_ig_tables(ig_res: Dict[str, Any], model_tag: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
        load_abs = np.concatenate([ig_res["load_s_abs"], ig_res["load_e_abs"]]) * s_0
        pv_abs = np.concatenate([ig_res["pv_s_abs"], ig_res["pv_e_abs"]]) * s_0
        load_sgn = np.concatenate([ig_res["load_s_signed"], ig_res["load_e_signed"]]) * s_0
        pv_sgn = np.concatenate([ig_res["pv_s_signed"], ig_res["pv_e_signed"]]) * s_0
        f_raw = s_names + e_names
        f_branch_src = ["Solar S(t)"] * len(s_names) + ["Load E(t)"] * len(e_names)
        f_disp = [S_DISPLAY_NAMES.get(n, n) for n in s_names] + [E_DISPLAY_NAMES.get(n, n) for n in e_names]
        f_grp = [FEATURE_GROUPS.get(n, "Other") for n in f_raw]

        load_tot = max(float(load_abs.sum()), 1e-12)
        pv_tot = max(float(pv_abs.sum()), 1e-12)
        df_feat = pd.DataFrame({
            "model": model_tag,
            "raw_feature": f_raw,
            "display_name": f_disp,
            "input_branch": f_branch_src,
            "feature_group": f_grp,
            "load_branch_abs_ig_kW": np.round(load_abs, 6),
            "load_branch_pct": np.round(100.0 * load_abs / load_tot, 4),
            "load_branch_signed_ig_kW": np.round(load_sgn, 6),
            "pv_branch_abs_ig_kW": np.round(pv_abs, 6),
            "pv_branch_pct": np.round(100.0 * pv_abs / pv_tot, 4),
            "pv_branch_signed_ig_kW": np.round(pv_sgn, 6),
        })
        grp_rows = []
        for g in GROUP_ORDER:
            sub = df_feat[df_feat["feature_group"] == g]
            grp_rows.append({
                "model": model_tag,
                "feature_group": g,
                "load_branch_pct": round(float(sub["load_branch_pct"].sum()), 4),
                "pv_branch_pct": round(float(sub["pv_branch_pct"].sum()), 4),
                "load_branch_abs_ig_kW": round(float(sub["load_branch_abs_ig_kW"].sum()), 6),
                "pv_branch_abs_ig_kW": round(float(sub["pv_branch_abs_ig_kW"].sum()), 6),
            })
        return df_feat, pd.DataFrame(grp_rows)

    df_ig_des, df_grp_des = _pack_ig_tables(ig_des, "desolar_dag")
    df_ig_wob, df_grp_wob = _pack_ig_tables(ig_wob, "desolar_dag_wo_bottleneck")
    df_ig_all = pd.concat([df_ig_des, df_ig_wob], ignore_index=True)
    df_grp_all = pd.concat([df_grp_des, df_grp_wob], ignore_index=True)

    p_ig_f = xai_dir / "layer4_ig_attributions.csv"
    p_ig_g = xai_dir / "layer4_ig_group_summary.csv"
    df_ig_all.to_csv(p_ig_f, index=False)
    df_grp_all.to_csv(p_ig_g, index=False)

    # Summarize attribution to future inputs from the other branch.
    des_load_solar_pct = float(df_grp_des[df_grp_des["feature_group"].isin(["Solar Irradiance & Sky", "Solar Geometry", "Snow Cover"])]["load_branch_pct"].sum())
    des_pv_load_pct = float(df_grp_des[df_grp_des["feature_group"].isin(["Calendar & Diurnal", "Thermal & Weather"])]["pv_branch_pct"].sum())
    wob_load_solar_pct = float(df_grp_wob[df_grp_wob["feature_group"].isin(["Solar Irradiance & Sky", "Solar Geometry", "Snow Cover"])]["load_branch_pct"].sum())
    wob_pv_load_pct = float(df_grp_wob[df_grp_wob["feature_group"].isin(["Calendar & Diurnal", "Thermal & Weather"])]["pv_branch_pct"].sum())
    print(
        f"  [Cross-branch attribution] DeSolar-DAG: Load->Solar={des_load_solar_pct:.4f}%, PV->Cal/Therm={des_pv_load_pct:.4f}% | "
        f"w/o-Bottleneck: Load->Solar={wob_load_solar_pct:.2f}%, PV->Cal/Therm={wob_pv_load_pct:.2f}%",
        flush=True,
    )

    # --- 4B: Exact Additive Single-Sample S2C Flip-Day Waterfall Breakdown ---
    f_pick = int(best_s2c["feeder_idx"])
    t_pick = int(best_s2c["t0"])
    b_one = GPUFeederWindowBatcher(
        y_t, m_t, s_t, e_t, np.array([f_pick]), np.array([t_pick]), seq_len, pred_len,
        batch_size=1, shuffle=False, protocol="A", e_cal_dim=b["e_cal_dim"], device=device,
    )
    yh1, sh1, sf1, eh1, ef1, yf1, mh1, _ = next(iter(b_one))

    with torch.inference_mode():
        # Full DeSolar-DAG forward
        out_full = _call_model_forward(des_model, yh1, sh1, sf1, eh1, ef1, mh1, protocol="A")
        # Neutral-thermal counterfactual (zero out standardized thermal/weather channels [e_cal_dim:] in e_fut & e_hist)
        e_cal_dim = int(b["e_cal_dim"])
        eh_cal_only = eh1.clone(); eh_cal_only[..., e_cal_dim:] = 0.0
        ef_cal_only = ef1.clone(); ef_cal_only[..., e_cal_dim:] = 0.0
        out_cal = _call_model_forward(des_model, yh1, sh1, sf1, eh_cal_only, ef_cal_only, mh1, protocol="A")

        # Hypothetical clear-sky PV counterfactual (what PV would have been if target day stayed sunny, k_t=0.80, k_d=0.18!)
        sf_cs = sf1.clone()
        g_cs_f = sf_cs[..., 3].clamp(min=0.0)
        ms_f = (sf_cs[..., 11] > 0.5).float()
        ghi_cs_sim = 0.80 * g_cs_f * ms_f
        sf_cs[..., 0] = 0.82 * ghi_cs_sim  # DirR
        sf_cs[..., 1] = 0.18 * ghi_cs_sim  # DifR
        sf_cs[..., 2] = ghi_cs_sim
        sf_cs[..., 4] = 0.80 * ms_f
        sf_cs[..., 5] = 0.18 * ms_f
        out_cs = _call_model_forward(des_model, yh1, sh1, sf_cs, eh1, ef1, mh1, protocol="A")

        # Vanilla DAG forecast on exact same sample
        out_dag = _call_model_forward(dag_model, yh1, sh1, sf1, eh1, ef1, mh1, protocol="A")

    # Midday S2C window average (local hours 10:00..14:00, indices 10..15)
    mid_sl = slice(10, 15)
    base_gross_kw = float(out_full["l_hat_hist"][0].mean().item() * s_0)  # Exact DeSolar-RevIN mu_l anchor!
    l_cal_mid_kw = float(out_cal["l_hat_fut"][0, mid_sl].mean().item() * s_0)
    l_full_mid_kw = float(out_full["l_hat_fut"][0, mid_sl].mean().item() * s_0)
    p_full_mid_kw = float(out_full["p_hat_fut"][0, mid_sl].mean().item() * s_0)
    p_cs_mid_kw = float(out_cs["p_hat_fut"][0, mid_sl].mean().item() * s_0)
    y_des_mid_kw = float(out_full["y_hat"][0, mid_sl].mean().item() * s_0)
    y_dag_mid_kw = float(out_dag["y_hat"][0, mid_sl].mean().item() * s_0)
    y_gt_mid_kw = float(yf1[0, mid_sl].mean().item() * s_0)

    cal_shift_kw = l_cal_mid_kw - base_gross_kw
    therm_shift_kw = l_full_mid_kw - l_cal_mid_kw
    cal_therm_total_kw = l_full_mid_kw - base_gross_kw
    pv_offset_kw = -p_full_mid_kw
    closure_err_kw = abs((base_gross_kw + cal_shift_kw + therm_shift_kw + pv_offset_kw) - y_des_mid_kw)

    wf_steps = [
        {"step_order": 1, "step_key": "baseline_gross", "label": "Baseline Gross\nLoad (μ_l)", "value_kW": round(base_gross_kw, 4), "cum_start_kW": 0.0, "cum_end_kW": round(base_gross_kw, 4), "bar_type": "base"},
        {"step_order": 2, "step_key": "calendar_shift", "label": "Diurnal/Cal.\nShift", "value_kW": round(cal_shift_kw, 4), "cum_start_kW": round(base_gross_kw, 4), "cum_end_kW": round(l_cal_mid_kw, 4), "bar_type": "delta"},
        {"step_order": 3, "step_key": "thermal_shift", "label": "Thermal/Wx\nShift", "value_kW": round(therm_shift_kw, 4), "cum_start_kW": round(l_cal_mid_kw, 4), "cum_end_kW": round(l_full_mid_kw, 4), "bar_type": "delta"},
        {"step_order": 4, "step_key": "desolar_gross", "label": "De-Solarized\nGross (l̂_fut)", "value_kW": round(l_full_mid_kw, 4), "cum_start_kW": 0.0, "cum_end_kW": round(l_full_mid_kw, 4), "bar_type": "subtotal"},
        {"step_order": 5, "step_key": "cloud_pv_offset", "label": "Cloud-Damped\nPV (−p̂_fut)", "value_kW": round(pv_offset_kw, 4), "cum_start_kW": round(l_full_mid_kw, 4), "cum_end_kW": round(y_des_mid_kw, 4), "bar_type": "pv_sub"},
        {"step_order": 6, "step_key": "desolar_net", "label": "DeSolar-DAG\nNet (ŷ_fut)", "value_kW": round(y_des_mid_kw, 4), "cum_start_kW": 0.0, "cum_end_kW": round(y_des_mid_kw, 4), "bar_type": "final"},
        {"step_order": 7, "step_key": "actual_net", "label": "Actual Cloudy\nNet Load", "value_kW": round(y_gt_mid_kw, 4), "cum_start_kW": 0.0, "cum_end_kW": round(y_gt_mid_kw, 4), "bar_type": "ref_gt"},
        {"step_order": 8, "step_key": "dag_net", "label": "Vanilla DAG\nForecast", "value_kW": round(y_dag_mid_kw, 4), "cum_start_kW": 0.0, "cum_end_kW": round(y_dag_mid_kw, 4), "bar_type": "ref_dag"},
    ]
    p_wf4 = xai_dir / "layer4_s2c_waterfall.csv"
    pd.DataFrame(wf_steps).to_csv(p_wf4, index=False)
    print(
        f"  [S2C Waterfall ({best_s2c['feeder_id']}, midday 10-14h)] "
        f"Base={base_gross_kw:.2f} + Cal={cal_shift_kw:+.2f} + Therm={therm_shift_kw:+.2f} "
        f"= Gross({l_full_mid_kw:.2f}) - PV({p_full_mid_kw:.2f} vs ClearSky {p_cs_mid_kw:.2f}) "
        f"= Net({y_des_mid_kw:.2f}) vs Actual({y_gt_mid_kw:.2f}) & DAG({y_dag_mid_kw:.2f}) "
        f"[closure err={closure_err_kw:.2e} kW]",
        flush=True,
    )

    return {
        "integrated_gradients": {
            "n_s2c_windows": int(len(s2c_f_256)),
            "m_steps": 20,
            "desolar_dag_completeness_err": {
                "load_branch": ig_des["completeness_rel_err_load"],
                "pv_branch": ig_des["completeness_rel_err_pv"],
            },
            "desolar_dag_orthogonality": {
                "load_branch_solar_snow_pct": round(des_load_solar_pct, 6),
                "pv_branch_calendar_thermal_pct": round(des_pv_load_pct, 6),
                "group_summary": df_grp_des.to_dict(orient="records"),
            },
            "wo_bottleneck_leakage": {
                "load_branch_solar_snow_pct": round(wob_load_solar_pct, 4),
                "pv_branch_calendar_thermal_pct": round(wob_pv_load_pct, 4),
                "group_summary": df_grp_wob.to_dict(orient="records"),
            },
            "top5_load_branch_features": df_ig_des.nlargest(5, "load_branch_pct")[
                ["display_name", "feature_group", "load_branch_pct", "load_branch_abs_ig_kW"]
            ].to_dict(orient="records"),
            "top5_pv_branch_features": df_ig_des.nlargest(5, "pv_branch_pct")[
                ["display_name", "feature_group", "pv_branch_pct", "pv_branch_abs_ig_kW"]
            ].to_dict(orient="records"),
        },
        "s2c_waterfall": {
            "feeder_id": best_s2c["feeder_id"],
            "t0": int(t_pick),
            "midday_hours": "10:00-14:00 local",
            "baseline_gross_kW": round(base_gross_kw, 4),
            "calendar_shift_kW": round(cal_shift_kw, 4),
            "thermal_shift_kW": round(therm_shift_kw, 4),
            "cal_plus_therm_shift_kW": round(cal_therm_total_kw, 4),
            "desolarized_gross_kW": round(l_full_mid_kw, 4),
            "cloud_damped_pv_kW": round(p_full_mid_kw, 4),
            "counterfactual_clearsky_pv_kW": round(p_cs_mid_kw, 4),
            "cloud_pv_suppression_kW": round(p_cs_mid_kw - p_full_mid_kw, 4),
            "desolar_net_kW": round(y_des_mid_kw, 4),
            "actual_cloudy_net_kW": round(y_gt_mid_kw, 4),
            "dag_net_kW": round(y_dag_mid_kw, 4),
            "additive_closure_err_kW": float(closure_err_kw),
            "steps": wf_steps,
        },
        "csvs": {
            "ig_features": p_ig_f.name,
            "ig_groups": p_ig_g.name,
            "s2c_waterfall": p_wf4.name,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute DeSolar-DAG diagnostics from trained models.")
    parser.add_argument("--data_dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "results" / "outputs",
                        help="Experiment outputs including the ckpt subdirectory.")
    parser.add_argument("--xai_dir", type=Path, help="Default is <out_dir>/xai.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    only = parser.add_mutually_exclusive_group()
    only.add_argument("--only_layer1", action="store_true", help="Refresh the two disaggregation examples.")
    only.add_argument("--only_layer2", action="store_true", help="Refresh the capacity audit using seed records.")
    args = parser.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu.")
    data_dir = args.data_dir
    out_dir = args.out_dir
    xai_dir = args.xai_dir or out_dir / "xai"
    summary_path = xai_dir / "xai_engineering_summary.json"
    if not args.only_layer2:
        required = out_dir / "ckpt" / "ausgrid_vf_1h_PA_H24_desolar_dag_s42_state.pt"
    else:
        required = out_dir / "ckpt" / "feederbw_1h_PA_H24_desolar_dag_s42.json"
    if not required.is_file():
        parser.error(f"Missing {required}. Run the full experiments first. See docs/FIGURES.md.")
    xai_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"Computing DeSolar-DAG diagnostics on {device}.", flush=True)
    if args.only_layer1 or args.only_layer2:
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        if args.only_layer1:
            summary["layer1_ground_truth_disaggregation"] = run_layer1_disagg_audit(data_dir, out_dir, xai_dir, device)
        else:
            summary["layer2_blind_oracle_capacity"] = run_layer2_oracle_audit(data_dir, out_dir, xai_dir)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Updated {summary_path}", flush=True)
        return

    l1 = run_layer1_disagg_audit(data_dir, out_dir, xai_dir, device)
    l2 = run_layer2_oracle_audit(data_dir, out_dir, xai_dir)
    l3, handoff = run_layer3_mechanism_xai(data_dir, out_dir, xai_dir, device)
    l4 = run_layer4_ig_and_waterfall(data_dir, out_dir, xai_dir, handoff, device)

    summary = {
        "generated_device": torch.cuda.get_device_name(0) if device.startswith("cuda") else "CPU",
        "elapsed_seconds": round(time.time() - t0, 2),
        "layer1_ground_truth_disaggregation": l1,
        "layer2_blind_oracle_capacity": l2,
        "layer3_mechanism_counterfactual": l3,
        "layer4_integrated_gradients_and_waterfall": l4,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] 4-Layer XAI Engine finished in {summary['elapsed_seconds']}s -> {summary_path}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        raise SystemExit(f"{exc}. See docs/FIGURES.md for data and training prerequisites.") from exc

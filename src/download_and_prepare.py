"""Build the five DeSolar-DAG benchmarks from FeederBW, Ausgrid and PTProsumer.

See docs/DATA.md for sources, raw files, caching and train/validation/test splits.
All timestamps use UTC for alignment and local time for calendar features.
The PV and load references in the output are used for component evaluation.
Feeder metadata used for the capacity audit is written to a separate file.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
try:
    import resource
except ImportError:
    resource = None
import sys
import tempfile
import shutil
from contextlib import contextmanager
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import holidays
import numpy as np
import pandas as pd
import polars as pl
import pvlib
import requests
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Canonical feature schema
# ---------------------------------------------------------------------------
S_FEAT_NAMES: List[str] = [
    "DirR", "DifR", "GHI", "G_cs", "k_t", "k_d",
    "sin_el", "sin_az", "cos_az", "SH_x10", "has_snow", "m_sun",
]
E_CAL_NAMES: List[str] = [
    "hour_sin", "hour_cos", "hour2_sin", "hour2_cos",
    "dow_sin", "dow_cos", "doy_sin", "doy_cos",
    "is_weekend", "is_holiday",
]
E_THERM_NAMES: List[str] = [
    "T_std", "T_EMA_24h_std", "RH_std", "Prec_log1p_std",
    "W_std", "WG_std", "CDH_std", "HDH_std",
]
E_FEAT_NAMES: List[str] = E_CAL_NAMES + E_THERM_NAMES
E_CAL_DIM: int = len(E_CAL_NAMES)   # 10
TEMP_IDX: int = E_CAL_DIM           # 10 ("T_std")
ARCHETYPE_LABELS: List[str] = ["C1_PureLoad", "C2_MildPV", "C3_DeepPV", "C4_HighVol"]
ARCHETYPE_DISPLAY_LABELS: List[str] = [
    "C1: Load-Dominated (Low-PV)",
    "C2: Mild PV",
    "C3: Deep Duck PV",
    "C4: High-Vol HP/EV",
]
PTPROSUMER_PR07_FAULT_START_UTC: str = "2020-05-29 00:00:00"  # Dead 0.000 kW PV meter (Q2/Q3) + anomalous 8x jump (Q4)

ZENODO_FEEDERBW_RECORD = "https://zenodo.org/api/records/19550073"
AUSGRID_ZIP_URL = "https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip"
OSF_PTPROSUMER_ROOTS = {
    "Net-load": "https://api.osf.io/v2/nodes/9xs3a/files/osfstorage/686e36485791fd1c61a6c57a/?page[size]=100",
    "Production": "https://api.osf.io/v2/nodes/9xs3a/files/osfstorage/686e3650278bf9321cf6d700/?page[size]=100",
    "Irradiation": "https://api.osf.io/v2/nodes/9xs3a/files/osfstorage/686e365546d078c5e0933687/?page[size]=100",
}
PTPROSUMER_COHORT = ["PR_02", "PR_03", "PR_05", "PR_06", "PR_07", "PR_09", "PR_12"]
PTPROSUMER_YEARS = [2019, 2020]


# ---------------------------------------------------------------------------
# Generic Utilities (Download, Astronomy, Calendar, Causal Imputation, Flip Days)
# ---------------------------------------------------------------------------
def get_peak_rss_gb() -> float:
    try:
        if resource is None:
            return 0.0
        # ru_maxrss is measured in bytes on macOS and KiB on Linux.
        units = 1024.0 ** (3 if sys.platform == "darwin" else 2)
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / units
    except Exception:
        return 0.0


@contextmanager
def staged_file(dst: Path):
    """Use a private temporary file on the same volume as the destination."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
        path = Path(temp) / dst.name
        yield path
        path.replace(dst)


def write_json(dst: Path, data: Dict[str, Any]) -> None:
    with staged_file(dst) as tmp:
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")


def download_file(url: str, dst: Path, expected_size: Optional[int] = None, desc: str = "") -> Path:
    """Reuse local files and publish a new download only after size validation."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if dst.is_file() and dst.stat().st_size > 0 and (
            expected_size is None or dst.stat().st_size == expected_size
        ):
            return dst
        raise FileExistsError(f"Invalid cached file at {dst}. Inspect it or use a fresh --raw_dir.")
    if not url:
        raise FileNotFoundError(f"Missing staged input {dst}. Rerun to refresh the file list.")
    t0 = time.time()
    with staged_file(dst) as tmp:
        with requests.get(url, stream=True, timeout=300) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        f.write(chunk)
        size = tmp.stat().st_size
        if size == 0 or (expected_size is not None and size != expected_size):
            raise RuntimeError(f"Size mismatch for {dst}: got {size}, expected {expected_size}")
    dt = time.time() - t0
    mb = dst.stat().st_size / 1e6
    print(f"  [DL OK] {desc or dst.name}: {mb:.2f} MB in {dt:.1f}s ({mb/max(dt, 0.1):.1f} MB/s)", flush=True)
    return dst


def compute_solar_geometry(
    ts_utc_index: pd.DatetimeIndex,
    lat: float,
    lon: float,
    step_minutes: int,
    altitude: float = 250.0,
) -> Dict[str, np.ndarray]:
    """
    Evaluate solar geometry at the UTC midpoint of each
    left-labeled interval [t, t + step_minutes).
    Negating sin(azimuth) gives a negative morning value and a positive
    afternoon value in either hemisphere.
    """
    mid_utc = ts_utc_index + pd.Timedelta(minutes=step_minutes / 2.0)
    loc = pvlib.location.Location(latitude=lat, longitude=lon, tz="UTC", altitude=altitude)
    sp = loc.get_solarposition(mid_utc)
    cs = loc.get_clearsky(mid_utc, model="ineichen")

    elev_deg = sp["apparent_elevation"].to_numpy(dtype=np.float64)
    az_deg = sp["azimuth"].to_numpy(dtype=np.float64)
    sin_el = np.maximum(np.sin(np.deg2rad(elev_deg)), 0.0).astype(np.float32)
    sin_az = (-np.sin(np.deg2rad(az_deg))).astype(np.float32)
    cos_az = np.cos(np.deg2rad(az_deg)).astype(np.float32)
    g_cs = np.clip(cs["ghi"].to_numpy(dtype=np.float64) / 1000.0, 0.0, 1.5).astype(np.float32)
    m_sun = ((sin_el > 0.01) & (g_cs > 1e-3)).astype(np.float32)

    return {
        "sin_el": sin_el,
        "sin_az": sin_az,
        "cos_az": cos_az,
        "G_cs": g_cs,
        "m_sun": m_sun,
    }


def build_local_calendar_features(
    ts_utc_index: pd.DatetimeIndex,
    local_tz: str,
    country_code: str,
    subdiv: Optional[str] = None,
) -> Dict[str, np.ndarray]:
    """
    Dual-clock human calendar extraction: converts strictly monotonic UTC timestamps
    to local timezone ONLY for human schedule features (hour, dow, doy, weekend, holiday, DST).
    """
    tz = ZoneInfo(local_tz)
    local_dt = ts_utc_index.tz_convert(tz)

    frac_hour = local_dt.hour.to_numpy(dtype=np.float64) + local_dt.minute.to_numpy(dtype=np.float64) / 60.0
    dow = local_dt.dayofweek.to_numpy(dtype=np.float64)
    doy = local_dt.dayofyear.to_numpy(dtype=np.float64)

    hod_rad = 2.0 * np.pi * frac_hour / 24.0
    dow_rad = 2.0 * np.pi * dow / 7.0
    doy_rad = 2.0 * np.pi * (doy - 1.0) / 365.25

    is_weekend = (dow >= 5).astype(np.float32)

    years = sorted(set(int(y) for y in local_dt.year.unique()))
    hol_cal = holidays.country_holidays(country_code, subdiv=subdiv, years=years)
    local_dates = local_dt.date
    is_holiday = np.array([1.0 if d in hol_cal else 0.0 for d in local_dates], dtype=np.float32)

    # Detect local DST transition days strictly from UTC offset changes
    offsets = np.array([dt.utcoffset().total_seconds() for dt in local_dt], dtype=np.float64)
    offset_change_idx = np.where(np.diff(offsets) != 0)[0]
    dst_dates = set()
    for idx in offset_change_idx:
        dst_dates.add(local_dates[idx + 1])
    is_dst_day = np.array([d in dst_dates for d in local_dates], dtype=bool)

    local_hour_int = local_dt.hour.to_numpy(dtype=np.int32)
    is_midday_local = (local_hour_int >= 9) & (local_hour_int <= 15)
    is_midday_10_14 = (local_hour_int >= 10) & (local_hour_int <= 14)

    cal = np.stack([
        np.sin(hod_rad),
        np.cos(hod_rad),
        np.sin(2.0 * hod_rad),
        np.cos(2.0 * hod_rad),
        np.sin(dow_rad),
        np.cos(dow_rad),
        np.sin(doy_rad),
        np.cos(doy_rad),
        is_weekend,
        is_holiday,
    ], axis=-1).astype(np.float32)

    return {
        "cal": cal,                                 # [T, 10]
        "is_holiday": is_holiday > 0.5,             # [T] bool
        "is_dst_day": is_dst_day,                   # [T] bool
        "is_midday_local": is_midday_local,         # [T] bool (09:00..15:59 local)
        "is_midday_10_14": is_midday_10_14,         # [T] bool (10:00..14:59 local)
        "local_hour": local_hour_int,               # [T] int32
        "local_dates": local_dates,                 # [T] datetime.date array
        "local_quarter": ((local_dt.month.to_numpy(dtype=np.int32) - 1) // 3),
        "is_weekend_bool": is_weekend > 0.5,
        "local_slot": (local_dt.hour.to_numpy(dtype=np.int32) * 60 + local_dt.minute.to_numpy(dtype=np.int32)),
    }


def compute_causal_ema(x: np.ndarray, span_steps: int) -> np.ndarray:
    """Strictly causal exponential moving average along axis 0 for [T, N] array."""
    alpha = 2.0 / (float(span_steps) + 1.0)
    out = np.empty_like(x, dtype=np.float32)
    out[0] = x[0]
    for t in range(1, x.shape[0]):
        out[t] = alpha * x[t] + (1.0 - alpha) * out[t - 1]
    return out


def causal_hampel_glitch_mask(
    y_raw: np.ndarray,
    obs_mask: np.ndarray,
    window_steps: int,
    n_sigma: float = 8.0,
    min_scale_floor: float = 0.5,
) -> np.ndarray:
    """
    Past-only rolling Hampel/MAD filter strictly using [t - W, t - 1] observed points.
    100% causal (ZERO future/test/global statistics used!). Protects genuine deep negative
    PV reverse-flow dips while flagging extreme single-step hardware telemetry glitches
    (> 8 * 1.4826 * MAD).
    """
    T, N = y_raw.shape
    spike_mask = np.zeros((T, N), dtype=bool)
    for j in range(N):
        y_col = np.where(obs_mask[:, j], y_raw[:, j], np.nan)
        s = pd.Series(y_col)
        # Exclude the current sample from its rolling reference window.
        s_past = s.shift(1)
        min_p = max(12, window_steps // 8)
        med = s_past.rolling(window=window_steps, min_periods=min_p).median()
        mad = (s_past - med).abs().rolling(window=window_steps, min_periods=min_p).median()
        # Limit false positives on feeders with little variation.
        q75 = s_past.rolling(window=window_steps, min_periods=min_p).quantile(0.75)
        q25 = s_past.rolling(window=window_steps, min_periods=min_p).quantile(0.25)
        past_iqr = (q75 - q25).to_numpy(dtype=np.float64)
        floor = np.maximum(min_scale_floor, 0.08 * np.nan_to_num(past_iqr, nan=0.0))
        scale = np.maximum(1.4826 * mad.to_numpy(dtype=np.float64), floor)
        med_arr = med.to_numpy(dtype=np.float64)
        valid = obs_mask[:, j] & np.isfinite(med_arr) & np.isfinite(y_col)
        # Only flag extreme single-step spikes where previous step also jumped sharply
        dev = np.abs(y_col - med_arr)
        is_far = valid & (dev > n_sigma * scale)
        if is_far.any():
            prev_val = np.concatenate([[np.nan], y_col[:-1]])
            jump_from_prev = np.abs(y_col - prev_val)
            spike_mask[:, j] = is_far & np.isfinite(jump_from_prev) & (jump_from_prev > 0.75 * n_sigma * scale)
    return spike_mask


def causal_impute_net_load(
    y_raw: np.ndarray,
    obs_mask: np.ndarray,
    t_train_end: int,
    seen_idx: np.ndarray,
    unseen_idx: np.ndarray,
    quarter: np.ndarray,
    is_weekend: np.ndarray,
    local_slot: np.ndarray,
    ffill_limit: int,
) -> np.ndarray:
    """
    Forward-fill short gaps up to ffill_limit.
    For longer gaps on seen feeders, use training medians stratified by
    quarter, weekend status and local time slot. For an unseen feeder, use
    its observed history through t-1. Fall back to the pooled training
    medians if its history is empty.
    """
    T, N = y_raw.shape
    y_clean = np.where(obs_mask & np.isfinite(y_raw), y_raw, np.nan).astype(np.float32)

    # Pool the training samples of seen feeders by calendar stratum.
    seen_set = set(int(i) for i in seen_idx)
    strata_key = (quarter.astype(np.int64) * 2 + is_weekend.astype(np.int64)) * 2000 + local_slot.astype(np.int64)
    tr_keys = strata_key[:t_train_end]

    y_tr_seen = y_clean[:t_train_end, seen_idx]
    global_train_med = float(np.nanmedian(y_tr_seen)) if np.isfinite(y_tr_seen).any() else 0.0
    global_strata_med: Dict[int, float] = {}
    for k in np.unique(tr_keys):
        vals = y_tr_seen[tr_keys == k]
        vals = vals[np.isfinite(vals)]
        if vals.size > 0:
            global_strata_med[int(k)] = float(np.median(vals))

    y_filled = np.empty((T, N), dtype=np.float32)

    for j in range(N):
        col = y_clean[:, j].copy()
        # Step 1: Strictly causal short-gap ffill
        s = pd.Series(col)
        col_ff = s.ffill(limit=ffill_limit).to_numpy(dtype=np.float32)

        missing_pos = np.where(~np.isfinite(col_ff))[0]
        if missing_pos.size > 0:
            if j in seen_set:
                # Seen feeder: fit stratified median STRICTLY on [:t_train_end]
                tr_col = col[:t_train_end]
                f_med = float(np.nanmedian(tr_col)) if np.isfinite(tr_col).any() else global_train_med
                f_strata: Dict[int, float] = {}
                for k in np.unique(tr_keys):
                    vals = tr_col[tr_keys == k]
                    vals = vals[np.isfinite(vals)]
                    if vals.size >= 3:
                        f_strata[int(k)] = float(np.median(vals))
                for t in missing_pos:
                    sk = int(strata_key[t])
                    col_ff[t] = f_strata.get(sk, f_med)
            else:
                # Use only observations that precede each gap.
                obs_vals_so_far: List[float] = []
                last_t = 0
                for t in missing_pos:
                    if t > last_t:
                        seg = col[last_t:t]
                        seg_ok = seg[np.isfinite(seg)]
                        if seg_ok.size > 0:
                            obs_vals_so_far.extend(seg_ok.tolist())
                        last_t = t
                    if len(obs_vals_so_far) >= 24:
                        # Use recent causal window (last 336 obs) for speed & local stationarity
                        col_ff[t] = float(np.median(obs_vals_so_far[-336:]))
                    else:
                        sk = int(strata_key[t])
                        col_ff[t] = global_strata_med.get(sk, global_train_med)

        y_filled[:, j] = col_ff

    assert np.isfinite(y_filled).all(), "causal_impute_net_load produced non-finite values!"
    return y_filled


def compute_pure_weather_flip_days(
    k_t: np.ndarray,              # [T, N]
    m_sun: np.ndarray,            # [T, N] float32/bool
    local_dates: np.ndarray,      # [T] datetime.date
    is_midday_10_14: np.ndarray,  # [T] bool
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pure-weather objective Sunny-to-Cloudy (S2C) and Cloudy-to-Sunny (C2S) flip-day masks
    (Section 3.2 Step 3, ZERO target y coupling!):
      - S2C: prev_day midday mean k_t >= 0.65 AND curr_day midday mean k_t <= 0.35 AND delta <= -0.35
      - C2S: prev_day midday mean k_t <= 0.35 AND curr_day midday mean k_t >= 0.65 AND delta >= +0.35
    """
    T, N = k_t.shape
    ms = m_sun > 0.5
    unique_dates, inv_idx = np.unique(local_dates, return_inverse=True)
    D = len(unique_dates)

    kt_mid = np.full((D, N), np.nan, dtype=np.float32)
    for d in range(D):
        sel = (inv_idx == d) & is_midday_10_14
        if not sel.any():
            continue
        m_sub = ms[sel]
        k_sub = k_t[sel]
        cnt = m_sub.sum(axis=0)
        valid = cnt >= 1
        if valid.any():
            kt_mid[d, valid] = (k_sub[:, valid] * m_sub[:, valid]).sum(axis=0) / cnt[valid]

    s2c_d = np.zeros((D, N), dtype=bool)
    c2s_d = np.zeros((D, N), dtype=bool)
    for d in range(1, D):
        prev = kt_mid[d - 1]
        curr = kt_mid[d]
        ok = np.isfinite(prev) & np.isfinite(curr)
        diff = curr - prev
        s2c_d[d] = ok & (prev >= 0.65) & (curr <= 0.35) & (diff <= -0.35)
        c2s_d[d] = ok & (prev <= 0.35) & (curr >= 0.65) & (diff >= 0.35)

    return s2c_d[inv_idx], c2s_d[inv_idx]


def standardize_thermal_e_feats_seen_train(
    e_cal: np.ndarray,         # [T, N, 10]
    e_therm_raw: np.ndarray,   # [T, N, 8]
    t_train_end: int,
    seen_idx: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Fit StandardScaler strictly on Seen-Substations x Train split [:t_train_end, seen_idx]
    and transform full [T, N, 8]. Returns [T, N, 18] E_feats and audit stats.
    """
    tr_slice = e_therm_raw[:t_train_end, seen_idx, :].reshape(-1, e_therm_raw.shape[-1]).astype(np.float64)
    mean = np.nanmean(tr_slice, axis=0)
    std = np.nanstd(tr_slice, axis=0)
    std = np.where(std < 1e-6, 1.0, std)

    e_therm_std = ((e_therm_raw.astype(np.float64) - mean[None, None, :]) / std[None, None, :]).astype(np.float32)
    e_therm_std = np.nan_to_num(e_therm_std, nan=0.0, posinf=0.0, neginf=0.0)
    e_full = np.concatenate([e_cal.astype(np.float32), e_therm_std], axis=-1)

    stats = {
        "mean": [round(float(m), 6) for m in mean],
        "std": [round(float(s), 6) for s in std],
        "names": E_THERM_NAMES,
    }
    return e_full, stats


def build_solar_tensor(
    dir_w: np.ndarray,       # [T, N] W/m^2
    dif_w: np.ndarray,       # [T, N] W/m^2
    ghi_w: np.ndarray,       # [T, N] W/m^2
    g_cs_kw: np.ndarray,     # [T, N] kW/m^2 (dimensionless, scaled by 1/1000)
    sin_el: np.ndarray,      # [T, N]
    sin_az: np.ndarray,      # [T, N]
    cos_az: np.ndarray,      # [T, N]
    snow_m: np.ndarray,      # [T, N] meters
    m_sun: np.ndarray,       # [T, N] float32 (0/1)
) -> np.ndarray:
    """
    Construct the 12-channel S_feats [T, N, 12] matching models.py:
      [0:DirR, 1:DifR, 2:GHI, 3:G_cs, 4:k_t, 5:k_d, 6:sin_el, 7:sin_az, 8:cos_az, 9:SH_x10, 10:has_snow, 11:m_sun]
    """
    ms = (m_sun > 0.5).astype(np.float32)
    dir_kw = np.clip(dir_w / 1000.0, 0.0, 1.5).astype(np.float32) * ms
    dif_kw = np.clip(dif_w / 1000.0, 0.0, 1.0).astype(np.float32) * ms
    ghi_kw = np.clip(ghi_w / 1000.0, 0.0, 1.5).astype(np.float32) * ms
    # Enforce GHI >= DirR + DifR consistency when both components exist
    ghi_kw = np.maximum(ghi_kw, dir_kw + dif_kw)
    g_cs = np.clip(g_cs_kw, 0.0, 1.5).astype(np.float32) * ms

    k_t = (np.clip(ghi_kw / (g_cs + 0.05), 0.0, 1.2) * ms).astype(np.float32)
    k_d = (np.clip(dif_kw / (ghi_kw + 0.02), 0.0, 1.0) * ms).astype(np.float32)
    sh_m = np.clip(np.nan_to_num(snow_m, nan=0.0), 0.0, 5.0).astype(np.float32)
    sh_x10 = (sh_m * 10.0).astype(np.float32)
    has_snow = (sh_m > 0.01).astype(np.float32)

    S = np.stack([
        dir_kw, dif_kw, ghi_kw, g_cs, k_t, k_d,
        sin_el.astype(np.float32), sin_az.astype(np.float32), cos_az.astype(np.float32),
        sh_x10, has_snow, ms,
    ], axis=-1).astype(np.float32)
    assert S.shape[-1] == 12 and np.isfinite(S).all()
    return S


def compute_zero_preserving_scales(
    y_raw: np.ndarray,
    obs_mask: np.ndarray,
    t_train_end: int,
    seen_idx: np.ndarray,
) -> Tuple[float, float, np.ndarray]:
    """
    Zero-preserving positive scale-only target normalization strictly on Seen-Train obs_mask==1:
      - s_0: global RMS across Seen-Train observed entries (ZERO mean subtraction!)
      - train_iqr: global IQR across Seen-Train observed entries
      - feeder_train_iqr [N]: per-feeder Train IQR for seen_idx, fallback to train_iqr for unseen_idx
    """
    N = y_raw.shape[1]
    y_tr = y_raw[:t_train_end, seen_idx]
    m_tr = obs_mask[:t_train_end, seen_idx] & np.isfinite(y_tr)
    vals = y_tr[m_tr].astype(np.float64)
    assert vals.size > 100, "Too few Seen-Train observed points for scaling!"
    s_0 = float(np.sqrt(np.mean(vals ** 2) + 1e-8))
    train_iqr = float(max(1e-4, np.percentile(vals, 75) - np.percentile(vals, 25)))

    feeder_iqr = np.full(N, train_iqr, dtype=np.float32)
    for fi in seen_idx:
        vf = y_raw[:t_train_end, fi][obs_mask[:t_train_end, fi] & np.isfinite(y_raw[:t_train_end, fi])]
        if vf.size >= 48:
            feeder_iqr[fi] = float(max(1e-4, np.percentile(vf, 75) - np.percentile(vf, 25)))
    return s_0, train_iqr, feeder_iqr


def verify_ib_and_bundle_gates(bundle: Dict[str, Any], name: str, has_gt: bool) -> Dict[str, Any]:
    """Validate feature sets, split boundaries, timestamps and component accounting."""
    y_kw = bundle["y_kW"]
    y_fill = bundle["y_filled_kW"]
    obs = bundle["obs_mask"]
    S = bundle["S_feats"]
    E = bundle["E_feats"]
    T, N = y_kw.shape
    n_tr, n_va, n_tot = [int(x) for x in bundle["split_bounds"]]

    # Check for overlapping feature names.
    s_names = [str(x).lower() for x in bundle["s_feat_names"]]
    e_names = [str(x).lower() for x in bundle["e_feat_names"]]
    assert len(s_names) == 12 and S.shape == (T, N, 12), f"{name}: S_feats shape mismatch {S.shape}"
    assert len(e_names) == 18 and E.shape == (T, N, 18), f"{name}: E_feats shape mismatch {E.shape}"
    for sn in s_names:
        assert not any(bad in sn for bad in ("temp", "t_std", "t_ema", "hdh", "cdh", "week", "holiday", "hour", "dow")), \
            f"{name}: IB violation in S_feats: {sn}"
    for en in e_names:
        assert not any(bad in en for bad in ("dirr", "difr", "ghi", "g_cs", "k_t", "k_d", "snow", "m_sun", "sin_el")), \
            f"{name}: IB violation in E_feats: {en}"

    # Check missing data, split boundaries and feeder membership.
    assert np.isfinite(y_fill).all(), f"{name}: NaN/Inf in y_filled_kW"
    assert np.isfinite(S).all(), f"{name}: NaN/Inf in S_feats"
    assert np.isfinite(E).all(), f"{name}: NaN/Inf in E_feats"
    assert np.isfinite(y_kw[obs]).all(), f"{name}: NaN in y_kW where obs_mask==True"
    assert 0 < n_tr < n_va < n_tot == T, f"{name}: invalid split_bounds {bundle['split_bounds']}"
    seen = set(int(i) for i in bundle["seen_feeder_idx"])
    unseen = set(int(i) for i in bundle["unseen_feeder_idx"])
    assert len(seen & unseen) == 0, f"{name}: seen/unseen overlap!"
    assert len(seen | unseen) == N, f"{name}: seen/unseen do not partition N={N}"
    assert float(bundle["s_0"]) > 0.0 and float(bundle["train_iqr"]) > 0.0

    # UTC timestamps must be strictly increasing and evenly spaced.
    ts = bundle["timestamps_utc"]
    diffs = np.diff(ts)
    expected_step = int(bundle["step_minutes"]) * 60
    assert (diffs == expected_step).all(), f"{name}: non-uniform UTC step! unique diffs={np.unique(diffs)[:5]}"

    # Ground-truth isolation & strict accounting identity check
    gt_acct_max_err = None
    if has_gt:
        assert "true_load_kW" in bundle and "true_pv_kW" in bundle
        assert bundle["true_load_kW"].shape == (T, N) and bundle["true_pv_kW"].shape == (T, N)
        if obs.any():
            gt_acct_err = np.abs(y_kw[obs] - (bundle["true_load_kW"][obs] - bundle["true_pv_kW"][obs]))
            gt_acct_max_err = float(np.max(gt_acct_err))
            assert gt_acct_max_err <= 0.05 + 1e-4, (
                f"{name}: GT accounting violation max|y - (l - p)| = {gt_acct_max_err:.5f} kW > 0.05 kW!"
            )
    else:
        assert "true_load_kW" not in bundle and "true_pv_kW" not in bundle

    # Compute audit summary metrics
    s2c_te = bundle["is_s2c_flip_day"][n_va:]
    c2s_te = bundle["is_c2s_flip_day"][n_va:]
    step_per_day = max(1, 1440 // int(bundle["step_minutes"]))
    s2c_feeder_days_te = int(s2c_te.sum() // step_per_day)
    c2s_feeder_days_te = int(c2s_te.sum() // step_per_day)
    # Count unique calendar days in Test where >=10% of feeders experienced S2C flip
    s2c_any_days_te = int((s2c_te.mean(axis=1) >= 0.10).sum() // step_per_day)
    c2s_any_days_te = int((c2s_te.mean(axis=1) >= 0.10).sum() // step_per_day)

    summary = {
        "T": int(T),
        "N": int(N),
        "step_minutes": int(bundle["step_minutes"]),
        "split_bounds": [n_tr, n_va, n_tot],
        "n_seen": int(len(seen)),
        "n_unseen": int(len(unseen)),
        "s_0_kW": round(float(bundle["s_0"]), 4),
        "train_iqr_kW": round(float(bundle["train_iqr"]), 4),
        "obs_rate_overall": round(float(obs.mean()), 5),
        "obs_rate_train": round(float(obs[:n_tr].mean()), 5),
        "obs_rate_test": round(float(obs[n_va:].mean()), 5),
        "y_min_kW": round(float(np.nanmin(y_kw[obs])), 3),
        "y_median_kW": round(float(np.nanmedian(y_kw[obs])), 3),
        "y_max_kW": round(float(np.nanmax(y_kw[obs])), 3),
        "reverse_flow_day_frac": round(float(((y_kw < 0) & obs & (S[..., 11] > 0.5)).sum() / max(1, (obs & (S[..., 11] > 0.5)).sum())), 4),
        "test_s2c_flip_feeder_days": s2c_feeder_days_te,
        "test_c2s_flip_feeder_days": c2s_feeder_days_te,
        "test_s2c_flip_days_ge10pct": s2c_any_days_te,
        "test_c2s_flip_days_ge10pct": c2s_any_days_te,
        "test_snow_steps": int(bundle["is_snow_step"][n_va:].sum()),
        "test_holiday_or_dst_steps": int((bundle["is_holiday"][n_va:] | bundle["is_dst_day"][n_va:]).sum()),
        "archetype_counts_all": {ARCHETYPE_LABELS[k]: int((bundle["archetype_id"] == k).sum()) for k in range(4)},
        "archetype_counts_seen": {ARCHETYPE_LABELS[k]: int((bundle["archetype_id"][bundle["seen_feeder_idx"]] == k).sum()) for k in range(4)},
        "archetype_counts_unseen": {ARCHETYPE_LABELS[k]: int((bundle["archetype_id"][bundle["unseen_feeder_idx"]] == k).sum()) for k in range(4)} if len(unseen) > 0 else {},
        "has_ground_truth_disagg": bool(has_gt),
        "gt_accounting_max_abs_err_kW": round(gt_acct_max_err, 6) if gt_acct_max_err is not None else None,
        "ib_gate_passed": True,
        "utc_monotonic_gate_passed": True,
    }
    return summary


# ---------------------------------------------------------------------------
# 1. FEEDERBW v1.1 (Zenodo 19550073) — Polars Out-of-Core Streaming + Mining
# ---------------------------------------------------------------------------
def ensure_feederbw_raw(raw_dir: Path) -> Path:
    fbw_dir = raw_dir / "feederbw"
    feeders_dir = fbw_dir / "feeders"
    feeders_dir.mkdir(parents=True, exist_ok=True)

    meta_p = fbw_dir / "feeder_metadata.csv"
    weather_p = fbw_dir / "weather_data.parquet"
    existing_parquets = list(feeders_dir.glob("feeder_*.parquet"))
    if meta_p.exists() and weather_p.exists() and len(existing_parquets) == 200:
        print(f"[FeederBW] All 200 feeder parquets + metadata + weather already present.", flush=True)
        return fbw_dir

    response = requests.get(ZENODO_FEEDERBW_RECORD, timeout=60)
    response.raise_for_status()
    files = response.json()["files"]
    expected = {meta_p.name, weather_p.name}
    expected.update(f"feeder_measurement_data_{i:03d}-{i+39:03d}.zip" for i in range(1, 201, 40))
    files = [f for f in files if f["key"] in expected]
    if {f["key"] for f in files} != expected:
        raise RuntimeError("Unexpected Zenodo file list. Check the FeederBW v1.1 record.")
    small_files = [f for f in files if not f["key"].endswith(".zip")]
    zip_files = sorted([f for f in files if f["key"].endswith(".zip")], key=lambda x: x["key"])

    for f in small_files:
        download_file(f["links"]["self"], fbw_dir / f["key"], f["size"], f["key"])

    if len(existing_parquets) < 200:
        with ThreadPoolExecutor(max_workers=3) as ex:
            futs = [
                ex.submit(download_file, f["links"]["self"], fbw_dir / f["key"], f["size"], f["key"])
                for f in zip_files
            ]
            for fut in futs:
                fut.result()
        for f in zip_files:
            with zipfile.ZipFile(fbw_dir / f["key"], "r") as zf:
                for n in zf.namelist():
                    if n.endswith(".parquet"):
                        out_p = feeders_dir / Path(n).name
                        if not out_p.exists():
                            with staged_file(out_p) as tmp, zf.open(n) as src, tmp.open("wb") as dst:
                                shutil.copyfileobj(src, dst)
    return fbw_dir


def polars_mine_and_aggregate_feederbw(fbw_dir: Path) -> Tuple[pl.DataFrame, pl.DataFrame, Dict[int, float], Dict[str, Any]]:
    """
    Scan one feeder at a time and retain its ID, timestamp and active power.
    Aggregate left-labeled hourly and quarter-hourly bins using at least
    48 of 60 or 12 of 15 samples. Estimate the 95th percentile of absolute
    one-minute ramps from the training period. Record cumulative processing
    costs after each group of 50 feeders.
    """
    feeders_dir = fbw_dir / "feeders"
    all_parquets = sorted(feeders_dir.glob("feeder_*.parquet"))
    assert len(all_parquets) == 200, f"Expected 200 feeder parquets, found {len(all_parquets)}"

    # Train cutoff in UTC: 2024-03-31 22:00:00 UTC (= 2024-04-01 00:00:00 CEST)
    train_end_utc = datetime(2024, 3, 31, 22, 0, 0, tzinfo=timezone.utc)

    print("[FeederBW] Aggregating feeder measurements and recording throughput...", flush=True)
    agg_1h_list: List[pl.DataFrame] = []
    agg_15m_list: List[pl.DataFrame] = []
    hfv_train_map: Dict[int, float] = {}
    scalability_rows: List[Dict[str, Any]] = []
    total_raw_rows = 0
    t_start = time.time()

    milestones = {50: "25%", 100: "50%", 150: "75%", 200: "100%"}

    for idx, pq_path in enumerate(all_parquets, start=1):
        # Restrict the scan to the meter fields used in the benchmark.
        lf = (
            pl.scan_parquet(pq_path)
            .select(["feeder", "timestamp_UTC", "active_power_kW"])
            .with_columns(
                pl.col("timestamp_UTC")
                .str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone="UTC")
                .alias("ts_utc")
            )
            .drop("timestamp_UTC")
            .sort("ts_utc")
        )

        # Single streaming pass per feeder: compute raw count, 1-min train HFV, 15m, and 1h
        df_f = lf.collect(engine="streaming")
        total_raw_rows += df_f.height
        fid = int(df_f["feeder"][0])

        # Measure one-minute ramp volatility over the training period.
        df_tr = df_f.filter(pl.col("ts_utc") < train_end_utc)
        hfv_val = (
            df_tr.select(
                (pl.col("active_power_kW") - pl.col("active_power_kW").shift(1))
                .abs()
                .quantile(0.95)
                .alias("hfv")
            )["hfv"][0]
        )
        hfv_train_map[fid] = float(hfv_val) if hfv_val is not None and math.isfinite(float(hfv_val)) else 0.0

        # Hourly intervals include the left endpoint.
        df_1h = (
            df_f.group_by_dynamic("ts_utc", every="1h", closed="left", label="left")
            .agg([
                pl.col("active_power_kW").mean().alias("y_kW"),
                pl.col("active_power_kW").is_not_null().sum().alias("n_pts"),
            ])
            .with_columns(pl.lit(fid, dtype=pl.Int32).alias("feeder"))
        )
        agg_1h_list.append(df_1h)

        # 15-Min aggregation (closed="left", label="left", >=12/15 pts)
        df_15m = (
            df_f.group_by_dynamic("ts_utc", every="15m", closed="left", label="left")
            .agg([
                pl.col("active_power_kW").mean().alias("y_kW"),
                pl.col("active_power_kW").is_not_null().sum().alias("n_pts"),
            ])
            .with_columns(pl.lit(fid, dtype=pl.Int32).alias("feeder"))
        )
        agg_15m_list.append(df_15m)

        del df_f, df_tr
        if idx in milestones:
            elapsed = time.time() - t_start
            rss_gb = get_peak_rss_gb()
            tput = (total_raw_rows / 1e6) / max(elapsed, 1e-3)
            rec_m = {
                "scale_pct": milestones[idx],
                "n_feeders": idx,
                "raw_1min_rows": int(total_raw_rows),
                "elapsed_s": round(elapsed, 2),
                "peak_rss_gb": round(rss_gb, 3),
                "throughput_m_rows_per_s": round(tput, 2),
            }
            scalability_rows.append(rec_m)
            print(
                f"  [Polars {milestones[idx]}] {idx}/200 feeders | {total_raw_rows/1e6:.2f}M rows | "
                f"{elapsed:.1f}s | {tput:.2f}M rows/s | Peak RSS {rss_gb:.2f} GB",
                flush=True,
            )

    all_1h = pl.concat(agg_1h_list, rechunk=True)
    all_15m = pl.concat(agg_15m_list, rechunk=True)
    del agg_1h_list, agg_15m_list
    gc.collect()

    bench = {
        "total_raw_1min_rows": int(total_raw_rows),
        "expected_full_rows": 200 * 1052640,
        "completeness_pct": round(100.0 * total_raw_rows / (200 * 1052640), 4),
        "scalability_curve": scalability_rows,
    }
    return all_1h, all_15m, hfv_train_map, bench


def extract_behavior_features_train_only(
    y_raw: np.ndarray,           # [T, N]
    obs_mask: np.ndarray,        # [T, N]
    S_feats: np.ndarray,         # [T, N, 12]
    hdh_raw: np.ndarray,         # [T, N]
    local_hour: np.ndarray,      # [T]
    hfv_1m: np.ndarray,          # [N]
    t_train_end: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute six descriptors from observed training samples.
    Return the [N, 6] matrix of RFR, DCI, SCFI, solar sensitivity, nighttime
    heating response and normalized one-minute ramp volatility, together
    with the [N, 24] difference between sunny and cloudy daily profiles.
      - diff_24h [N, 24]: Sunny minus Cloudy 24h normalized diurnal profile shape
    """
    N = y_raw.shape[1]
    y_tr = y_raw[:t_train_end]
    ob_tr = obs_mask[:t_train_end] & np.isfinite(y_tr)
    ghi_tr = S_feats[:t_train_end, :, 2]     # kW/m^2
    kt_tr = S_feats[:t_train_end, :, 4]
    sin_el_tr = S_feats[:t_train_end, :, 6]
    ms_tr = S_feats[:t_train_end, :, 11] > 0.5
    hdh_tr = hdh_raw[:t_train_end]
    hr_tr = local_hour[:t_train_end]

    feats = np.zeros((N, 6), dtype=np.float64)
    diff_24h = np.zeros((N, 24), dtype=np.float64)

    for j in range(N):
        ob = ob_tr[:, j]
        yj = y_tr[:, j]
        if ob.sum() < 200:
            continue
        iqr_y = max(1e-3, float(np.percentile(yj[ob], 75) - np.percentile(yj[ob], 25)))

        # 1. RFR: Reverse-Flow Ratio during daylight (elev > 5 deg => sin_el > 0.087)
        day_m = ob & (sin_el_tr[:, j] > 0.087)
        rfr = float((yj[day_m] < 0.0).mean()) if day_m.sum() > 20 else 0.0

        # 2. DCI: Duck-Curve Index = (median(18..21) - median(11..14, k_t>=0.65)) / IQR
        eve_m = ob & (hr_tr >= 18) & (hr_tr <= 21)
        sun_mid_m = ob & (hr_tr >= 11) & (hr_tr <= 14) & (kt_tr[:, j] >= 0.65)
        if eve_m.sum() >= 20 and sun_mid_m.sum() >= 20:
            dci = float((np.median(yj[eve_m]) - np.median(yj[sun_mid_m])) / iqr_y)
        else:
            dci = 0.0

        # 3. SCFI: Sunny-vs-Cloudy Flip Index = (median(10..14, k_t<=0.35) - median(10..14, k_t>=0.65)) / IQR
        cld_m = ob & (hr_tr >= 10) & (hr_tr <= 14) & (kt_tr[:, j] <= 0.35) & ms_tr[:, j]
        sun_m = ob & (hr_tr >= 10) & (hr_tr <= 14) & (kt_tr[:, j] >= 0.65) & ms_tr[:, j]
        if cld_m.sum() >= 20 and sun_m.sum() >= 20:
            scfi = float((np.median(yj[cld_m]) - np.median(yj[sun_m])) / iqr_y)
        else:
            scfi = 0.0

        # 4. beta_sol: Cross-day same-hour 24h diff OLS slope (-beta_sol normalized by IQR_y / IQR_GHI)
        dy24 = yj[24:] - yj[:-24]
        dg24 = ghi_tr[24:, j] - ghi_tr[:-24, j]
        m24 = ob[24:] & ob[:-24] & ms_tr[24:, j] & ms_tr[:-24, j]
        if m24.sum() >= 100:
            dx = dg24[m24].astype(np.float64)
            dy = dy24[m24].astype(np.float64)
            var_x = float(np.mean(dx * dx))
            iqr_g = max(1e-3, float(np.percentile(ghi_tr[day_m, j], 75) - np.percentile(ghi_tr[day_m, j], 25))) if day_m.sum() > 20 else 0.5
            beta = -float(np.mean(dx * dy)) / (var_x + 1e-4)
            beta_norm = float(np.clip(beta / (iqr_y / iqr_g + 1e-4), -2.0, 5.0))
        else:
            beta_norm = 0.0

        # 5a. night_hdh: Pure-nighttime (m_sun == 0) regression slope of y on HDH / IQR
        night_m = ob & (~ms_tr[:, j])
        if night_m.sum() >= 100:
            xn = hdh_tr[night_m, j].astype(np.float64)
            yn = yj[night_m].astype(np.float64)
            xc = xn - xn.mean()
            yc = yn - yn.mean()
            slope_hdh = float(np.mean(xc * yc) / (np.mean(xc * xc) + 1e-4))
            night_hdh = float(np.clip(slope_hdh / (iqr_y / 10.0 + 1e-4), -2.0, 5.0))
        else:
            night_hdh = 0.0

        # 5b. HFV_1m normalized by 1h IQR
        hfv_norm = float(np.clip(hfv_1m[j] / iqr_y, 0.0, 10.0))

        feats[j] = [rfr, dci, scfi, beta_norm, night_hdh, hfv_norm]

        # 24h sunny vs cloudy normalized diurnal shape difference (for K-Shape/joint clustering)
        for h in range(24):
            hm = ob & (hr_tr == h)
            # Tag days by midday clarity via simple daytime kt proxy
            sun_h = hm & (kt_tr[:, j] >= 0.55)
            cld_h = hm & (kt_tr[:, j] <= 0.35)
            if sun_h.sum() >= 5 and cld_h.sum() >= 5:
                diff_24h[j, h] = float((np.median(yj[cld_h]) - np.median(yj[sun_h])) / iqr_y)

    return feats, diff_24h


def fit_feeder_archetypes_seen_train(
    feats_6d: np.ndarray,     # [N, 6] computed strictly on Train period [0:t_train_end]
    seen_idx: np.ndarray,
    unseen_idx: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Fit StandardScaler + KMeans(K=4) EXCLUSIVELY on Seen-Substations x Train descriptors,
    evaluate K in 2..8 (Silhouette, DBI, CH), semantically map clusters to C1..C4,
    and assign unseen feeders using ONLY the frozen Seen-Train scaler & centroids.
    """
    scaler = StandardScaler()
    X_seen = scaler.fit_transform(feats_6d[seen_idx])
    X_all = scaler.transform(feats_6d)

    k_sweep: List[Dict[str, Any]] = []
    for k in range(2, 9):
        km_k = KMeans(n_clusters=k, n_init=30, random_state=42)
        lbl_k = km_k.fit_predict(X_seen)
        k_sweep.append({
            "K": k,
            "silhouette": round(float(silhouette_score(X_seen, lbl_k)), 4),
            "dbi": round(float(davies_bouldin_score(X_seen, lbl_k)), 4),
            "ch": round(float(calinski_harabasz_score(X_seen, lbl_k)), 2),
        })

    km4 = KMeans(n_clusters=4, n_init=50, random_state=42)
    raw_seen_lbl = km4.fit_predict(X_seen)
    raw_all_lbl = km4.predict(X_all)

    # Semantically map raw cluster IDs -> canonical 0=C1_PureLoad, 1=C2_MildPV, 2=C3_DeepPV, 3=C4_HighVol
    # using the cluster centers fitted on the seen feeders.
    c_means = np.array([feats_6d[seen_idx][raw_seen_lbl == c].mean(axis=0) for c in range(4)])
    # Standardized z-scores of centroids on Seen-Train
    c_z = km4.cluster_centers_  # [4, 6]: [0:RFR, 1:DCI, 2:SCFI, 3:beta_sol, 4:night_hdh, 5:HFV_1m]
    rem = set(range(4))
    # C3 (Deep Duck PV): highest RFR + SCFI + beta_sol
    c3_raw = max(rem, key=lambda c: c_z[c, 0] + c_z[c, 2] + 0.5 * c_z[c, 3])
    rem.remove(c3_raw)
    # C4 (High-Vol Heating/EV): highest night_hdh + HFV_1m among remaining
    c4_raw = max(rem, key=lambda c: c_z[c, 4] + c_z[c, 5])
    rem.remove(c4_raw)
    # C1 (Pure Load / Minimal PV): lowest RFR + SCFI + DCI among remaining 2
    c1_raw = min(rem, key=lambda c: c_z[c, 0] + c_z[c, 1] + c_z[c, 2] + c_z[c, 3])
    rem.remove(c1_raw)
    # C2 (Mild PV Peak-Shaving): remaining cluster
    c2_raw = rem.pop()

    remap = {c1_raw: 0, c2_raw: 1, c3_raw: 2, c4_raw: 3}
    archetype_id = np.array([remap[int(c)] for c in raw_all_lbl], dtype=np.int64)

    centroid_table = {}
    for raw_c, canon_c in remap.items():
        m = c_means[raw_c]
        centroid_table[ARCHETYPE_LABELS[canon_c]] = {
            "n_seen": int((archetype_id[seen_idx] == canon_c).sum()),
            "n_unseen": int((archetype_id[unseen_idx] == canon_c).sum()) if len(unseen_idx) > 0 else 0,
            "RFR": round(float(m[0]), 4),
            "DCI": round(float(m[1]), 4),
            "SCFI": round(float(m[2]), 4),
            "beta_sol": round(float(m[3]), 4),
            "night_hdh": round(float(m[4]), 4),
            "HFV_1m_norm": round(float(m[5]), 4),
        }

    audit = {
        "k_sweep_seen_train": k_sweep,
        "selected_K": 4,
        "centroids_seen_train": centroid_table,
    }
    return archetype_id, audit


def prepare_feederbw(raw_dir: Path, out_dir: Path) -> Dict[str, Any]:
    fbw_dir = ensure_feederbw_raw(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read metadata for substation grouping and the separate capacity audit.
    meta_df = pd.read_csv(fbw_dir / "feeder_metadata.csv")
    # Assert 1-to-1 feeder -> substation mapping
    sub_per_feeder = meta_df.groupby("feeder")["substation"].nunique()
    assert (sub_per_feeder == 1).all(), "Feeder maps to multiple substations!"
    feeder_to_sub = meta_df.groupby("feeder")["substation"].first().to_dict()

    # 2. Polars streaming aggregation over all 200 feeders (209.2M 1-min rows)
    df_1h_all, df_15m_all, hfv_train_map, polars_bench = polars_mine_and_aggregate_feederbw(fbw_dir)

    # 3. Build exact master UTC time grids (zero DST duplicates, exact 731 days = 17,544h / 70,176 15m)
    # Local 2023-04-01 00:00 CEST = 2023-03-31 22:00 UTC
    # Local 2024-04-01 00:00 CEST = 2024-03-31 22:00 UTC -> 366d = 8,784h
    # Local 2024-06-01 00:00 CEST = 2024-05-31 22:00 UTC -> 61d = 1,464h (cum 10,248h)
    # Local 2025-03-31 23:59 CEST = 2025-03-31 21:59 UTC -> 304d = 7,296h (cum 17,544h)
    ts_1h = pd.date_range("2023-03-31 22:00:00", periods=17544, freq="1h", tz="UTC")
    ts_15m = pd.date_range("2023-03-31 22:00:00", periods=70176, freq="15min", tz="UTC")
    n_train_1h, n_val_1h = 8784, 8784 + 1464
    n_train_15m, n_val_15m = n_train_1h * 4, n_val_1h * 4

    # 4. Pivot 1-Hour active power into [17544, 200] & run Train-only quality admission audit
    ts_1h_sec = (ts_1h.as_unit("ns").asi8 // 10**9).astype(np.int64)
    ts_1h_map = {int(t): idx for idx, t in enumerate(ts_1h_sec)}

    y_1h_200 = np.full((len(ts_1h), 200), np.nan, dtype=np.float32)
    obs_1h_200 = np.zeros((len(ts_1h), 200), dtype=bool)

    df_1h_sec = df_1h_all.with_columns((pl.col("ts_utc").dt.epoch("s")).alias("epoch_s"))
    f_arr = df_1h_sec["feeder"].to_numpy()
    t_arr = df_1h_sec["epoch_s"].to_numpy()
    y_arr = df_1h_sec["y_kW"].to_numpy()
    n_arr = df_1h_sec["n_pts"].to_numpy()

    t_idx = np.array([ts_1h_map.get(int(t), -1) for t in t_arr], dtype=np.int64)
    valid_rows = (t_idx >= 0) & (f_arr >= 1) & (f_arr <= 200)
    f_col = f_arr[valid_rows] - 1
    ti_ok = t_idx[valid_rows]
    yk_ok = y_arr[valid_rows].astype(np.float32)
    ok_obs = (n_arr[valid_rows] >= 48) & np.isfinite(yk_ok)
    y_1h_200[ti_ok[ok_obs], f_col[ok_obs]] = yk_ok[ok_obs]
    obs_1h_200[ti_ok[ok_obs], f_col[ok_obs]] = True

    # STRICTLY TRAIN-ONLY ADMISSION FILTER (missing > 15% OR flatline > 72h in Train [:8784])
    kept_fids: List[int] = []
    dropped_info: List[Dict[str, Any]] = []
    for fid in range(1, 201):
        j = fid - 1
        ob_tr = obs_1h_200[:n_train_1h, j]
        miss_rate = float(1.0 - ob_tr.mean())
        # Compute longest consecutive flatline (|diff(y)| < 1e-6 while observed) in Train
        y_tr = y_1h_200[:n_train_1h, j]
        same_step = ob_tr[1:] & ob_tr[:-1] & (np.abs(y_tr[1:] - y_tr[:-1]) < 1e-6)
        max_flat = 0
        cur_flat = 0
        for v in same_step:
            if v:
                cur_flat += 1
                if cur_flat > max_flat:
                    max_flat = cur_flat
            else:
                cur_flat = 0
        if miss_rate > 0.15 or max_flat > 72:
            dropped_info.append({
                "feeder": f"feeder_{fid:03d}",
                "train_missing_rate": round(miss_rate, 4),
                "train_max_flatline_h": int(max_flat),
            })
        else:
            kept_fids.append(fid)

    N_kept = len(kept_fids)
    kept_cols = np.array([f - 1 for f in kept_fids], dtype=np.int64)
    print(f"[FeederBW] Train-only admission kept {N_kept}/200 feeders (dropped {len(dropped_info)}: {dropped_info})", flush=True)

    y_1h_raw = y_1h_200[:, kept_cols]
    obs_1h = obs_1h_200[:, kept_cols]
    del y_1h_200, obs_1h_200

    # Apply a trailing Hampel filter that preserves midday export.
    spikes_1h = causal_hampel_glitch_mask(y_1h_raw, obs_1h, window_steps=168, n_sigma=8.0)
    obs_1h = obs_1h & (~spikes_1h)
    y_1h_raw = np.where(obs_1h, y_1h_raw, np.nan).astype(np.float32)

    # 5. Load and align the hourly DWD ICON-D2 weather series.
    w_df = pl.read_parquet(fbw_dir / "weather_data.parquet")
    w_schema = dict(w_df.schema)
    # Defensive alias map
    hum_col = "humidity_kg/kg" if "humidity_kg/kg" in w_schema else ("RH" if "RH" in w_schema else "Hum")
    wg_col = "max_wind_gust_m/s" if "max_wind_gust_m/s" in w_schema else "maximum_wind_gust_m/s"
    dir_col = "direct_radiation_W/m2" if "direct_radiation_W/m2" in w_schema else "direct_solar_radiation_W/m2"
    dif_col = "diffuse_radiation_W/m2" if "diffuse_radiation_W/m2" in w_schema else "diffuse_solar_radiation_W/m2"

    w_df = w_df.with_columns(
        pl.col("timestamp_UTC").str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone="UTC").dt.epoch("s").alias("epoch_s")
    )
    fid_to_idx = {fid: i for i, fid in enumerate(kept_fids)}

    w_fields = {
        "dir_w": dir_col,
        "dif_w": dif_col,
        "temp": "air_temperature_C",
        "prec": "precipitation_kg/m2",
        "snow": "snow_height_m",
        "hum": hum_col,
        "wg": wg_col,
        "mw": "meridional_wind_m/s",
        "zw": "zonal_wind_m/s",
    }
    W_arr = {k: np.full((len(ts_1h), N_kept), np.nan, dtype=np.float32) for k in w_fields}

    wf_arr = w_df["feeder"].to_numpy()
    wt_arr = w_df["epoch_s"].to_numpy()
    w_fidx = np.array([fid_to_idx.get(int(f), -1) for f in wf_arr], dtype=np.int64)
    w_tidx = np.array([ts_1h_map.get(int(t), -1) for t in wt_arr], dtype=np.int64)
    w_ok = (w_fidx >= 0) & (w_tidx >= 0)
    w_fi_ok, w_ti_ok = w_fidx[w_ok], w_tidx[w_ok]
    for k, col_name in w_fields.items():
        W_arr[k][w_ti_ok, w_fi_ok] = w_df[col_name].to_numpy()[w_ok].astype(np.float32)

    # Fill short snow-height gaps near freezing and use zero during warmer hours.
    snow_raw = W_arr["snow"]
    temp_raw = W_arr["temp"]
    for j in range(N_kept):
        sc = pd.Series(snow_raw[:, j])
        sc_ff = sc.ffill(limit=2).to_numpy(dtype=np.float32)
        snow_raw[:, j] = np.where(np.isfinite(snow_raw[:, j]), snow_raw[:, j],
                                  np.where((temp_raw[:, j] <= 2.0) & np.isfinite(sc_ff), sc_ff, 0.0))
    W_arr["snow"] = np.clip(np.nan_to_num(snow_raw, nan=0.0), 0.0, 5.0).astype(np.float32)

    # Guard any stray NaNs in other weather channels strictly causally (ffill(limit=2) then 0)
    for k in W_arr:
        if k == "snow":
            continue
        if not np.isfinite(W_arr[k]).all():
            for j in range(N_kept):
                W_arr[k][:, j] = pd.Series(W_arr[k][:, j]).ffill(limit=2).fillna(0.0).to_numpy(dtype=np.float32)

    # 6. Solar astronomy & local Berlin calendar (1-Hour)
    # Baden-Wuerttemberg service territory centroid: Stuttgart (48.7758 N, 9.1829 E, 250m)
    geom_1h = compute_solar_geometry(ts_1h, lat=48.7758, lon=9.1829, step_minutes=60, altitude=250.0)
    cal_1h = build_local_calendar_features(ts_1h, local_tz="Europe/Berlin", country_code="DE", subdiv="BW")

    ghi_1h = W_arr["dir_w"] + W_arr["dif_w"]
    S_1h = build_solar_tensor(
        dir_w=W_arr["dir_w"],
        dif_w=W_arr["dif_w"],
        ghi_w=ghi_1h,
        g_cs_kw=np.broadcast_to(geom_1h["G_cs"][:, None], (len(ts_1h), N_kept)),
        sin_el=np.broadcast_to(geom_1h["sin_el"][:, None], (len(ts_1h), N_kept)),
        sin_az=np.broadcast_to(geom_1h["sin_az"][:, None], (len(ts_1h), N_kept)),
        cos_az=np.broadcast_to(geom_1h["cos_az"][:, None], (len(ts_1h), N_kept)),
        snow_m=W_arr["snow"],
        m_sun=np.broadcast_to(geom_1h["m_sun"][:, None], (len(ts_1h), N_kept)),
    )

    # 7. Hold out whole substations.
    # Compute Train-only RFR per kept feeder solely to stratify substation assignment across PV spectrum
    day_m_tr = obs_1h[:n_train_1h] & (S_1h[:n_train_1h, :, 6] > 0.087)
    rfr_tr = np.array([
        float((y_1h_raw[:n_train_1h, j][day_m_tr[:, j]] < 0.0).mean()) if day_m_tr[:, j].sum() > 20 else 0.0
        for j in range(N_kept)
    ])
    sub_ids_kept = [int(feeder_to_sub[fid]) for fid in kept_fids]
    unique_subs = sorted(set(sub_ids_kept))
    sub_to_fidxs: Dict[int, List[int]] = {s: [] for s in unique_subs}
    for j, s in enumerate(sub_ids_kept):
        sub_to_fidxs[s].append(j)
    # Sort substations by Train-only mean RFR and pick every 5th substation (deterministic stratified ~20%)
    subs_sorted = sorted(unique_subs, key=lambda s: (float(np.mean(rfr_tr[sub_to_fidxs[s]])), s))
    unseen_subs = set(subs_sorted[2::5])  # deterministic 20% evenly across all PV strata
    seen_subs = set(unique_subs) - unseen_subs
    assert len(seen_subs & unseen_subs) == 0

    seen_idx = np.array([j for j, s in enumerate(sub_ids_kept) if s in seen_subs], dtype=np.int64)
    unseen_idx = np.array([j for j, s in enumerate(sub_ids_kept) if s in unseen_subs], dtype=np.int64)
    print(
        f"[FeederBW] Substation Group Split: Seen={len(seen_subs)} subs ({len(seen_idx)} feeders) | "
        f"Lockbox Unseen={len(unseen_subs)} subs ({len(unseen_idx)} feeders)",
        flush=True,
    )

    # 8. Fit the thermal feature scaler on seen feeders during training.
    T_raw = W_arr["temp"]
    T_ema_1h = compute_causal_ema(T_raw, span_steps=24)
    W_spd = np.sqrt(W_arr["mw"] ** 2 + W_arr["zw"] ** 2).astype(np.float32)
    CDH_1h = np.maximum(T_raw - 24.0, 0.0).astype(np.float32)
    HDH_1h = np.maximum(18.0 - T_raw, 0.0).astype(np.float32)
    prec_log = np.log1p(np.maximum(W_arr["prec"], 0.0)).astype(np.float32)
    e_therm_raw_1h = np.stack([T_raw, T_ema_1h, W_arr["hum"], prec_log, W_spd, W_arr["wg"], CDH_1h, HDH_1h], axis=-1)
    e_cal_1h_3d = np.broadcast_to(cal_1h["cal"][:, None, :], (len(ts_1h), N_kept, E_CAL_DIM)).copy()
    E_1h, e_scaler_1h = standardize_thermal_e_feats_seen_train(e_cal_1h_3d, e_therm_raw_1h, n_train_1h, seen_idx)

    # 9. Cluster six training-period descriptors into four archetypes.
    hfv_kept = np.array([hfv_train_map[fid] for fid in kept_fids], dtype=np.float64)
    feats_6d, _ = extract_behavior_features_train_only(
        y_raw=y_1h_raw, obs_mask=obs_1h, S_feats=S_1h, hdh_raw=HDH_1h,
        local_hour=cal_1h["local_hour"], hfv_1m=hfv_kept, t_train_end=n_train_1h,
    )
    archetype_id, cluster_audit = fit_feeder_archetypes_seen_train(feats_6d, seen_idx, unseen_idx)

    # 10. Strictly causal imputation + zero-preserving Seen-Train scaling (1-Hour)
    y_1h_filled = causal_impute_net_load(
        y_raw=y_1h_raw, obs_mask=obs_1h, t_train_end=n_train_1h,
        seen_idx=seen_idx, unseen_idx=unseen_idx,
        quarter=cal_1h["local_quarter"], is_weekend=cal_1h["is_weekend_bool"],
        local_slot=cal_1h["local_slot"], ffill_limit=3,
    )
    s0_1h, iqr_1h, feeder_iqr_1h = compute_zero_preserving_scales(y_1h_raw, obs_1h, n_train_1h, seen_idx)

    # Pure-weather flip days (1-Hour)
    s2c_1h, c2s_1h = compute_pure_weather_flip_days(
        k_t=S_1h[..., 4], m_sun=S_1h[..., 11],
        local_dates=cal_1h["local_dates"], is_midday_10_14=cal_1h["is_midday_10_14"],
    )

    feeder_ids_str = np.array([f"feeder_{fid:03d}" for fid in kept_fids])
    sub_ids_str = np.array([f"sub_{s:03d}" for s in sub_ids_kept])

    bundle_1h: Dict[str, Any] = {
        "y_kW": y_1h_raw,
        "y_filled_kW": y_1h_filled,
        "obs_mask": obs_1h,
        "S_feats": S_1h,
        "E_feats": E_1h,
        "s_feat_names": np.array(S_FEAT_NAMES),
        "e_feat_names": np.array(E_FEAT_NAMES),
        "e_cal_dim": np.int64(E_CAL_DIM),
        "temp_idx": np.int64(TEMP_IDX),
        "step_minutes": np.int64(60),
        "s_0": np.float32(s0_1h),
        "train_iqr": np.float32(iqr_1h),
        "feeder_train_iqr": feeder_iqr_1h,
        "split_bounds": np.array([n_train_1h, n_val_1h, len(ts_1h)], dtype=np.int64),
        "seen_feeder_idx": seen_idx,
        "unseen_feeder_idx": unseen_idx,
        "archetype_id": archetype_id,
        "feeder_ids": feeder_ids_str,
        "substation_ids": sub_ids_str,
        "timestamps_utc": ts_1h_sec,
        "is_holiday": cal_1h["is_holiday"],
        "is_dst_day": cal_1h["is_dst_day"],
        "is_snow_step": (S_1h[..., 10] > 0.5),
        "is_s2c_flip_day": s2c_1h,
        "is_c2s_flip_day": c2s_1h,
        "is_midday_local": cal_1h["is_midday_local"],
    }
    audit_1h = verify_ib_and_bundle_gates(bundle_1h, "feederbw_1h", has_gt=False)
    p_1h = out_dir / "feederbw_1h.npz"
    with staged_file(p_1h) as tmp:
        np.savez_compressed(tmp, **bundle_1h)
    audit_1h["file_mb"] = round(p_1h.stat().st_size / 1e6, 2)
    audit_1h["spikes_flagged"] = int(spikes_1h.sum())
    audit_1h["e_therm_scaler_seen_train"] = e_scaler_1h
    print(f"[FeederBW 1h] Saved {p_1h} ({audit_1h['file_mb']} MB) | s_0={s0_1h:.2f} kW | Test S2C days={audit_1h['test_s2c_flip_days_ge10pct']}", flush=True)

    # 11. Save capacity data separately for post-hoc evaluation.
    meta_df["date_dt"] = pd.to_datetime(meta_df["date"])
    oracle_dict: Dict[str, Any] = {}
    for fid in kept_fids:
        sub_m = meta_df[meta_df["feeder"] == fid].sort_values("date_dt")
        # Latest snapshot during Test period (and initial snapshot)
        latest = sub_m.iloc[-1]
        test_m = sub_m[sub_m["date_dt"] >= "2024-06-01"]
        pv_test = float(test_m["PV_systems_kW"].mean()) if len(test_m) > 0 else float(latest["PV_systems_kW"])
        oracle_dict[f"feeder_{fid:03d}"] = {
            "feeder_num": int(fid),
            "substation_id": f"sub_{int(latest['substation']):03d}",
            "PV_systems_kW": round(pv_test, 4),
            "PV_systems_kW_latest": round(float(latest["PV_systems_kW"]), 4),
            "PV_systems_kW_initial": round(float(sub_m.iloc[0]["PV_systems_kW"]), 4),
            "heat_pumps_kW": round(float(latest["heat_pumps_kW"]), 4),
            "storage_heaters_kW": round(float(latest["storage_heaters_kW"]), 4),
            "EV_chargers_kW": round(float(latest["EV_chargers_kW"]), 4),
            "batteries_kW": round(float(latest["batteries_kW"]), 4),
            "chp_kW": round(float(latest["chp_kW"]), 4),
            "housing_units_count": int(latest["housing_units_count"]),
            "industry_and_commerce_count": int(latest["industry_and_commerce_count"]),
        }
    oracle_path = out_dir / "oracle_metadata.json"
    write_json(oracle_path, oracle_dict)
    print(f"[FeederBW] Saved held-out post-hoc XAI oracle metadata to {oracle_path} ({len(oracle_dict)} feeders)", flush=True)

    # 12. Build 15-Min Cloud-Transient Benchmark (feederbw_15m.npz)
    # Hold hourly weather constant and recompute solar geometry and calendar features.
    ts_15m_sec = (ts_15m.as_unit("ns").asi8 // 10**9).astype(np.int64)
    ts_15m_map = {int(t): idx for idx, t in enumerate(ts_15m_sec)}

    y_15m_raw = np.full((len(ts_15m), N_kept), np.nan, dtype=np.float32)
    obs_15m = np.zeros((len(ts_15m), N_kept), dtype=bool)

    df_15m_sec = df_15m_all.with_columns((pl.col("ts_utc").dt.epoch("s")).alias("epoch_s"))
    f15 = df_15m_sec["feeder"].to_numpy()
    t15 = df_15m_sec["epoch_s"].to_numpy()
    y15 = df_15m_sec["y_kW"].to_numpy()
    n15 = df_15m_sec["n_pts"].to_numpy()

    f15_idx = np.array([fid_to_idx.get(int(f), -1) for f in f15], dtype=np.int64)
    t15_idx = np.array([ts_15m_map.get(int(t), -1) for t in t15], dtype=np.int64)
    ok15 = (f15_idx >= 0) & (t15_idx >= 0) & (n15 >= 12) & np.isfinite(y15)
    y_15m_raw[t15_idx[ok15], f15_idx[ok15]] = y15[ok15].astype(np.float32)
    obs_15m[t15_idx[ok15], f15_idx[ok15]] = True
    del df_15m_all, df_15m_sec, df_1h_all, df_1h_sec
    gc.collect()

    spikes_15m = causal_hampel_glitch_mask(y_15m_raw, obs_15m, window_steps=672, n_sigma=8.0)
    obs_15m = obs_15m & (~spikes_15m)
    y_15m_raw = np.where(obs_15m, y_15m_raw, np.nan).astype(np.float32)

    geom_15m = compute_solar_geometry(ts_15m, lat=48.7758, lon=9.1829, step_minutes=15, altitude=250.0)
    cal_15m = build_local_calendar_features(ts_15m, local_tz="Europe/Berlin", country_code="DE", subdiv="BW")

    # Repeat each hourly ICON-D2 value for four consecutive intervals.
    dir_15m = np.repeat(W_arr["dir_w"], 4, axis=0)
    dif_15m = np.repeat(W_arr["dif_w"], 4, axis=0)
    snow_15m = np.repeat(W_arr["snow"], 4, axis=0)
    S_15m = build_solar_tensor(
        dir_w=dir_15m,
        dif_w=dif_15m,
        ghi_w=dir_15m + dif_15m,
        g_cs_kw=np.broadcast_to(geom_15m["G_cs"][:, None], (len(ts_15m), N_kept)),
        sin_el=np.broadcast_to(geom_15m["sin_el"][:, None], (len(ts_15m), N_kept)),
        sin_az=np.broadcast_to(geom_15m["sin_az"][:, None], (len(ts_15m), N_kept)),
        cos_az=np.broadcast_to(geom_15m["cos_az"][:, None], (len(ts_15m), N_kept)),
        snow_m=snow_15m,
        m_sun=np.broadcast_to(geom_15m["m_sun"][:, None], (len(ts_15m), N_kept)),
    )
    del dir_15m, dif_15m, snow_15m

    T_15m = np.repeat(T_raw, 4, axis=0)
    T_ema_15m = compute_causal_ema(T_15m, span_steps=96)
    e_therm_raw_15m = np.stack([
        T_15m,
        T_ema_15m,
        np.repeat(W_arr["hum"], 4, axis=0),
        np.repeat(prec_log, 4, axis=0),
        np.repeat(W_spd, 4, axis=0),
        np.repeat(W_arr["wg"], 4, axis=0),
        np.maximum(T_15m - 24.0, 0.0).astype(np.float32),
        np.maximum(18.0 - T_15m, 0.0).astype(np.float32),
    ], axis=-1)
    del T_15m, T_ema_15m
    e_cal_15m_3d = np.broadcast_to(cal_15m["cal"][:, None, :], (len(ts_15m), N_kept, E_CAL_DIM)).copy()
    E_15m, e_scaler_15m = standardize_thermal_e_feats_seen_train(e_cal_15m_3d, e_therm_raw_15m, n_train_15m, seen_idx)
    del e_cal_15m_3d, e_therm_raw_15m

    y_15m_filled = causal_impute_net_load(
        y_raw=y_15m_raw, obs_mask=obs_15m, t_train_end=n_train_15m,
        seen_idx=seen_idx, unseen_idx=unseen_idx,
        quarter=cal_15m["local_quarter"], is_weekend=cal_15m["is_weekend_bool"],
        local_slot=cal_15m["local_slot"], ffill_limit=4,
    )
    s0_15m, iqr_15m, feeder_iqr_15m = compute_zero_preserving_scales(y_15m_raw, obs_15m, n_train_15m, seen_idx)

    s2c_15m = np.repeat(s2c_1h, 4, axis=0)
    c2s_15m = np.repeat(c2s_1h, 4, axis=0)

    bundle_15m: Dict[str, Any] = {
        "y_kW": y_15m_raw,
        "y_filled_kW": y_15m_filled,
        "obs_mask": obs_15m,
        "S_feats": S_15m,
        "E_feats": E_15m,
        "s_feat_names": np.array(S_FEAT_NAMES),
        "e_feat_names": np.array(E_FEAT_NAMES),
        "e_cal_dim": np.int64(E_CAL_DIM),
        "temp_idx": np.int64(TEMP_IDX),
        "step_minutes": np.int64(15),
        "s_0": np.float32(s0_15m),
        "train_iqr": np.float32(iqr_15m),
        "feeder_train_iqr": feeder_iqr_15m,
        "split_bounds": np.array([n_train_15m, n_val_15m, len(ts_15m)], dtype=np.int64),
        "seen_feeder_idx": seen_idx,
        "unseen_feeder_idx": unseen_idx,
        "archetype_id": archetype_id,
        "feeder_ids": feeder_ids_str,
        "substation_ids": sub_ids_str,
        "timestamps_utc": ts_15m_sec,
        "is_holiday": cal_15m["is_holiday"],
        "is_dst_day": cal_15m["is_dst_day"],
        "is_snow_step": (S_15m[..., 10] > 0.5),
        "is_s2c_flip_day": s2c_15m,
        "is_c2s_flip_day": c2s_15m,
        "is_midday_local": cal_15m["is_midday_local"],
    }
    audit_15m = verify_ib_and_bundle_gates(bundle_15m, "feederbw_15m", has_gt=False)
    p_15m = out_dir / "feederbw_15m.npz"
    with staged_file(p_15m) as tmp:
        np.savez_compressed(tmp, **bundle_15m)
    audit_15m["file_mb"] = round(p_15m.stat().st_size / 1e6, 2)
    audit_15m["spikes_flagged"] = int(spikes_15m.sum())
    audit_15m["weather_upsampling"] = "strict_causal_step_hold_1h_to_15m"
    print(f"[FeederBW 15m] Saved {p_15m} ({audit_15m['file_mb']} MB) | s_0={s0_15m:.2f} kW", flush=True)

    del bundle_1h, bundle_15m, S_1h, E_1h, S_15m, E_15m
    gc.collect()

    return {
        "polars_scalability": polars_bench,
        "admission_dropped_feeders": dropped_info,
        "substation_split": {
            "total_substations": len(unique_subs),
            "seen_substations": len(seen_subs),
            "unseen_substations": len(unseen_subs),
            "zero_substation_overlap": True,
        },
        "clustering_seen_train": cluster_audit,
        "feederbw_1h": audit_1h,
        "feederbw_15m": audit_15m,
    }


# ---------------------------------------------------------------------------
# 2. AUSGRID SOLAR HOME 2010-2013 (Sydney NSW Virtual LV Feeders)
# ---------------------------------------------------------------------------
def ensure_open_meteo_archive(lat: float, lon: float, start_date: str, end_date: str, dst: Path) -> pd.DataFrame:
    """Use the historical archive defaults. The legacy cache names do not pin an ERA5 model."""
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        om_vars = (
            "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,"
            "wind_gusts_10m,direct_radiation,diffuse_radiation,shortwave_radiation,snow_depth"
        )
        url = (
            f"https://archive-api.open-meteo.com/v1/archive?"
            f"latitude={lat}&longitude={lon}&start_date={start_date}&end_date={end_date}"
            f"&hourly={om_vars}&timezone=UTC"
        )
        r = requests.get(url, timeout=90)
        r.raise_for_status()
        if "hourly" not in r.json():
            raise ValueError("Open-Meteo response did not include hourly weather.")
        with staged_file(dst) as tmp:
            tmp.write_text(r.text, encoding="utf-8")
    d = json.loads(dst.read_text(encoding="utf-8"))
    h = d["hourly"]
    df = pd.DataFrame(h)
    df["ts_utc"] = pd.to_datetime(df["time"], utc=True)
    return df.set_index("ts_utc").sort_index()


def build_ausgrid_local_to_utc_index(
    start_date_str: str,
    n_days: int,
    ts_utc_sec: np.ndarray,
    local_tz: str = "Australia/Sydney",
) -> Tuple[np.ndarray, int, int]:
    """
    Map Ausgrid CSV local wall-clock (day_idx, hour 0..23) in true Australia/Sydney time
    (AEDT UTC+11 in summer, AEST UTC+10 in winter) onto the continuous hourly UTC grid.
      - Nonexistent spring-forward 02:00 local hours (3 transitions in 2010-2013): skipped cleanly (-1).
      - Ambiguous fall-back 02:00 local hours (3 transitions in 2010-2013): deterministically mapped
        to fold=0 (first occurrence, AEDT), leaving the duplicate second 02:00 UTC hour unobserved
        (obs_mask=False, causally forward-filled in y_filled_kW).
    """
    tz = ZoneInfo(local_tz)
    base_date = datetime.strptime(start_date_str, "%Y-%m-%d")
    T = len(ts_utc_sec)
    t0_sec = int(ts_utc_sec[0])
    local_to_utc = np.full((n_days, 24), -1, dtype=np.int64)
    n_nonexistent = 0
    n_ambiguous = 0

    for d in range(n_days):
        cur = base_date + timedelta(days=d)
        for h in range(24):
            dt0 = datetime(cur.year, cur.month, cur.day, h, 0, tzinfo=tz, fold=0)
            dt1 = datetime(cur.year, cur.month, cur.day, h, 0, tzinfo=tz, fold=1)
            u0 = dt0.astimezone(timezone.utc)
            u1 = dt1.astimezone(timezone.utc)
            rt0 = u0.astimezone(tz)
            if (rt0.year, rt0.month, rt0.day, rt0.hour) != (cur.year, cur.month, cur.day, h):
                # Nonexistent spring-forward hour (e.g. 02:00 on NSW DST start) -> skip cleanly
                n_nonexistent += 1
                continue
            if u0 != u1:
                # Ambiguous fall-back hour (e.g. 02:00 on NSW DST end) -> deterministically map to fold=0
                n_ambiguous += 1
            idx = (int(u0.timestamp()) - t0_sec) // 3600
            if 0 <= idx < T:
                local_to_utc[d, h] = idx

    valid_u = local_to_utc[local_to_utc >= 0]
    assert len(np.unique(valid_u)) == len(valid_u), "Duplicate UTC index collision in Ausgrid DST mapping!"
    return local_to_utc, n_nonexistent, n_ambiguous


def _lag_corr_dict(a: np.ndarray, b: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Compute Pearson correlation corr(a[t], b[t + lag]) for lag in (-1, 0, +1)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    T = min(len(a), len(b))
    m_base = np.isfinite(a[:T]) & np.isfinite(b[:T])
    if mask is not None:
        m_base = m_base & np.asarray(mask[:T], dtype=bool).reshape(-1)
    out: Dict[str, float] = {}
    for lag in (-1, 0, 1):
        if lag == 0:
            xa, xb, mk = a[:T], b[:T], m_base
        elif lag > 0:
            xa, xb, mk = a[:T - lag], b[lag:T], m_base[:T - lag] & np.isfinite(b[lag:T])
        else:
            k = -lag
            xa, xb, mk = a[k:T], b[:T - k], m_base[k:T] & np.isfinite(b[:T - k])
        if mk.sum() < 24 or np.std(xa[mk]) < 1e-9 or np.std(xb[mk]) < 1e-9:
            out[str(lag)] = 0.0
        else:
            out[str(lag)] = round(float(np.corrcoef(xa[mk], xb[mk])[0, 1]), 5)
    return out


def prepare_ausgrid_vf(raw_dir: Path, out_dir: Path) -> Dict[str, Any]:
    aus_dir = raw_dir / "ausgrid"
    aus_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    zp = aus_dir / "Ausgrid_solar_home_data.zip"
    csv_files = sorted(aus_dir.rglob("Solar home 20*.csv"))
    if len(csv_files) < 3:
        download_file(AUSGRID_ZIP_URL, zp, desc=zp.name)
        old_names = {p.name for p in csv_files}
        with zipfile.ZipFile(zp, "r") as zf:
            for item in zf.infolist():
                name = Path(item.filename).name
                if item.is_dir() or not Path(name).match("Solar home 20*.csv") or name in old_names:
                    continue
                out_p = aus_dir / name
                if not out_p.exists():
                    with staged_file(out_p) as tmp, zf.open(item) as src, tmp.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        csv_files = sorted(aus_dir.rglob("Solar home 20*.csv"))
    assert len(csv_files) == 3, f"Expected 3 Ausgrid yearly CSVs, found {len(csv_files)}"

    print("[Ausgrid] Parsing 3 yearly CSVs with true Australia/Sydney DST (AEDT UTC+11 / AEST UTC+10)...", flush=True)
    # Master UTC grid: 2010-07-01 00:00 Australia/Sydney (14:00 UTC prev day) .. 2013-06-30 23:00 Australia/Sydney (13:00 UTC)
    # Both endpoints fall in winter, giving a total of 26,304 UTC hours.
    start_local = pd.Timestamp("2010-07-01 00:00:00")
    n_days = 1096
    T = n_days * 24  # 26,304
    ts_utc = pd.date_range("2010-06-30 14:00:00", periods=T, freq="1h", tz="UTC")
    ts_utc_sec = (ts_utc.as_unit("ns").asi8 // 10**9).astype(np.int64)
    local_to_utc, n_dst_nonexistent, n_dst_ambiguous = build_ausgrid_local_to_utc_index(
        "2010-07-01", n_days, ts_utc_sec, local_tz="Australia/Sydney"
    )
    assert n_dst_nonexistent == 3 and n_dst_ambiguous == 3, (
        f"Expected 3 spring-forward & 3 fall-back NSW DST hours in 2010-2013, got {n_dst_nonexistent}/{n_dst_ambiguous}"
    )

    # Chronological split of 767 training, 110 validation and 219 test days.
    n_train = 767 * 24    # 18,408
    n_val = (767 + 110) * 24  # 21,048

    # Load all 3 CSVs into dense [300, 1096, 24] arrays for GC, CL, GG (kWh/h = average kW!)
    # Exact Ausgrid 48 columns order is 0:30, 1:00, 1:30, ..., 23:30, 0:00.
    slot_cols = []
    for h in range(24):
        slot_cols.append(f"{h}:30")
        slot_cols.append(f"{(h + 1) % 24}:00")
    assert len(slot_cols) == 48 and slot_cols[0] == "0:30" and slot_cols[-1] == "0:00"

    gc_arr = np.full((300, n_days, 24), np.nan, dtype=np.float32)
    cl_arr = np.zeros((300, n_days, 24), dtype=np.float32)
    gg_arr = np.full((300, n_days, 24), np.nan, dtype=np.float32)
    cust_postcode: Dict[int, int] = {}
    cust_gen_cap: Dict[int, float] = {}

    for csv_p in csv_files:
        df = pd.read_csv(csv_p, skiprows=1, low_memory=False)
        # Parse heterogeneous Ausgrid date strings: "1-Jul-10" vs "1/07/2011"
        date_str = df["date"].astype(str).str.strip()
        if "-" in date_str.iloc[0]:
            dates = pd.to_datetime(date_str, format="%d-%b-%y")
        else:
            dates = pd.to_datetime(date_str, format="%d/%m/%Y")
        day_idx = (dates - start_local).dt.days.to_numpy(dtype=np.int64)
        cust_id = df["Customer"].to_numpy(dtype=np.int64) - 1
        cat = df["Consumption Category"].astype(str).str.strip().to_numpy()
        pc = df["Postcode"].to_numpy(dtype=np.int64)
        gcap = df["Generator Capacity"].to_numpy(dtype=np.float64)

        for c_i, p_i, g_i in zip(cust_id, pc, gcap):
            if 0 <= c_i < 300 and c_i not in cust_postcode:
                cust_postcode[int(c_i)] = int(p_i)
                cust_gen_cap[int(c_i)] = float(g_i)

        # Read 48 half-hour kWh values and sum pairs (h:30 + (h+1):00) -> exact hourly mean kW.
        vals_48 = df[slot_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)
        vals_24 = vals_48[:, 0::2] + vals_48[:, 1::2]  # [rows, 24] kWh/h == kW

        valid = (day_idx >= 0) & (day_idx < n_days) & (cust_id >= 0) & (cust_id < 300)
        m_gc = valid & (cat == "GC")
        m_cl = valid & (cat == "CL")
        m_gg = valid & (cat == "GG")

        gc_arr[cust_id[m_gc], day_idx[m_gc]] = vals_24[m_gc]
        cl_arr[cust_id[m_cl], day_idx[m_cl]] = np.nan_to_num(vals_24[m_cl], nan=0.0)
        gg_arr[cust_id[m_gg], day_idx[m_gg]] = vals_24[m_gg]

    # Project local [300, n_days, 24] onto continuous UTC grid [T, 300] via exact NSW DST map
    flat_u = local_to_utc.reshape(-1)
    keep_u = flat_u >= 0
    u_dst = flat_u[keep_u]
    load_300 = np.full((T, 300), np.nan, dtype=np.float32)
    pv_300 = np.full((T, 300), np.nan, dtype=np.float32)
    load_300[u_dst, :] = (gc_arr + cl_arr).reshape(300, -1)[:, keep_u].T
    pv_300[u_dst, :] = gg_arr.reshape(300, -1)[:, keep_u].T
    obs_300 = np.isfinite(load_300) & np.isfinite(pv_300)

    # Deterministic astronomy & local NSW calendar on the true UTC grid
    geom_syd = compute_solar_geometry(ts_utc, lat=-33.8688, lon=151.2093, step_minutes=60, altitude=40.0)
    cal_syd = build_local_calendar_features(ts_utc, local_tz="Australia/Sydney", country_code="AU", subdiv="NSW")

    # Fetch Sydney archive hourly UTC weather
    weather_syd = ensure_open_meteo_archive(-33.8688, 151.2093, "2010-06-30", "2013-07-02", aus_dir / "sydney_era5_utc.json")

    # Open-Meteo labels mean irradiance by the end of the averaging period.
    # Read the value at t + 1 h for the interval starting at t.
    rad_lookup_offset = pd.Timedelta(hours=1)
    ts_rad = ts_utc + rad_lookup_offset
    dir_syd = weather_syd["direct_radiation"].reindex(ts_rad).ffill().fillna(0.0).to_numpy(dtype=np.float32)
    dif_syd = weather_syd["diffuse_radiation"].reindex(ts_rad).ffill().fillna(0.0).to_numpy(dtype=np.float32)
    ghi_syd = weather_syd["shortwave_radiation"].reindex(ts_rad).ffill().fillna(0.0).to_numpy(dtype=np.float32)
    snow_syd = weather_syd["snow_depth"].reindex(ts_utc).ffill().fillna(0.0).to_numpy(dtype=np.float32)

    # Compare radiation alignment for the full period, July and January.
    obs_any_row = np.isfinite(pv_300).any(axis=1)
    mean_gg_all = np.full(T, np.nan, dtype=np.float64)
    mean_gg_all[obs_any_row] = np.nanmean(pv_300[obs_any_row], axis=1)
    syd_months = ts_utc.tz_convert(ZoneInfo("Australia/Sydney")).month.to_numpy()
    lags_gcs_ghi = _lag_corr_dict(geom_syd["G_cs"], ghi_syd / 1000.0)
    lags_pv_ghi_tr = _lag_corr_dict(mean_gg_all[:n_train], ghi_syd[:n_train])
    lags_pv_ghi_jul = _lag_corr_dict(mean_gg_all, ghi_syd, mask=(syd_months == 7))
    lags_pv_ghi_jan = _lag_corr_dict(mean_gg_all, ghi_syd, mask=(syd_months == 1))
    print(
        f"[Ausgrid] Lag-0 check (archive rad shift=-1h / lookup=+1h):\n"
        f"  corr(G_cs, GHI)          : {lags_gcs_ghi}\n"
        f"  corr(PV, GHI) Train      : {lags_pv_ghi_tr}\n"
        f"  corr(PV, GHI) Winter Jul : {lags_pv_ghi_jul}\n"
        f"  corr(PV, GHI) Summer Jan : {lags_pv_ghi_jan}",
        flush=True,
    )
    assert lags_gcs_ghi["0"] > lags_gcs_ghi["-1"] and lags_gcs_ghi["0"] > lags_gcs_ghi["1"], (
        f"Ausgrid G_cs vs GHI did not peak at lag 0: {lags_gcs_ghi}"
    )
    assert lags_pv_ghi_tr["0"] > lags_pv_ghi_tr["-1"] and lags_pv_ghi_tr["0"] > lags_pv_ghi_tr["1"], (
        f"Ausgrid Train PV vs GHI did not peak at lag 0: {lags_pv_ghi_tr}"
    )
    assert lags_pv_ghi_jul["0"] > lags_pv_ghi_jul["-1"] and lags_pv_ghi_jul["0"] > lags_pv_ghi_jul["1"], (
        f"Ausgrid Winter (Jul) PV vs GHI did not peak at lag 0: {lags_pv_ghi_jul}"
    )
    assert lags_pv_ghi_jan["0"] > lags_pv_ghi_jan["-1"] and lags_pv_ghi_jan["0"] > lags_pv_ghi_jan["1"], (
        f"Ausgrid Summer (Jan) PV vs GHI did not peak at lag 0: {lags_pv_ghi_jan}"
    )

    temp_syd = weather_syd["temperature_2m"].reindex(ts_utc).ffill().fillna(18.0).to_numpy(dtype=np.float32)
    rh_syd = weather_syd["relative_humidity_2m"].reindex(ts_utc).ffill().fillna(60.0).to_numpy(dtype=np.float32)
    prec_syd = weather_syd["precipitation"].reindex(ts_utc).ffill().fillna(0.0).to_numpy(dtype=np.float32)
    ws_syd = (weather_syd["wind_speed_10m"].reindex(ts_utc).ffill().fillna(3.0).to_numpy(dtype=np.float32)) / 3.6  # km/h -> m/s
    wg_syd = (weather_syd["wind_gusts_10m"].reindex(ts_utc).ffill().fillna(5.0).to_numpy(dtype=np.float32)) / 3.6

    # Screen household measurements over the training period.
    clean_custs: List[int] = []
    ms_tr = geom_syd["m_sun"][:n_train] > 0.5
    ghi_tr_syd = ghi_syd[:n_train]
    for c in range(300):
        ob_c = obs_300[:n_train, c]
        if ob_c.mean() < 0.95:
            continue
        l_c = load_300[:n_train, c][ob_c]
        p_c = pv_300[:n_train, c][ob_c]
        if (l_c < -0.05).any() or (p_c < -0.05).any():
            continue
        # Nighttime PV leakage check (miswired meter)
        night_ob = ob_c & (~ms_tr)
        if night_ob.any() and (pv_300[:n_train, c][night_ob] > 0.05).mean() > 0.02:
            continue
        # Daytime correlation with Sydney archive GHI in Train
        day_ob = ob_c & ms_tr
        if day_ob.sum() < 500:
            continue
        r_pv = float(np.corrcoef(pv_300[:n_train, c][day_ob], ghi_tr_syd[day_ob])[0, 1])
        if not math.isfinite(r_pv) or r_pv < 0.60:
            continue
        clean_custs.append(c)

    print(f"[Ausgrid] Train-only QA kept {len(clean_custs)}/300 clean customers", flush=True)
    # Sort by postcode and split into between 8 and 12 virtual feeders.
    clean_custs_sorted = sorted(clean_custs, key=lambda c: (cust_postcode.get(c, 9999), c))
    n_vf = min(12, max(8, len(clean_custs_sorted) // 18))
    groups = np.array_split(clean_custs_sorted, n_vf)

    vf_load = np.full((T, n_vf), np.nan, dtype=np.float32)
    vf_pv = np.full((T, n_vf), np.nan, dtype=np.float32)
    vf_obs = np.zeros((T, n_vf), dtype=bool)
    vf_ids: List[str] = []
    vf_postcodes: List[str] = []
    vf_meta: List[Dict[str, Any]] = []

    for gi, grp in enumerate(groups):
        grp_list = [int(c) for c in grp]
        obs_g = obs_300[:, grp_list]
        # Require >=80% of homes in the virtual feeder to have real readings at step t
        frac_ok = obs_g.mean(axis=1)
        valid_t = frac_ok >= 0.80
        # Use the same observation mask for consumption and generation.
        l_masked = np.where(obs_g, load_300[:, grp_list], np.nan)
        p_masked = np.where(obs_g, np.maximum(pv_300[:, grp_list], 0.0), np.nan)
        l_sum = np.nanmean(l_masked, axis=1) * len(grp_list)
        p_sum = np.nanmean(p_masked, axis=1) * len(grp_list)
        vf_load[valid_t, gi] = l_sum[valid_t].astype(np.float32)
        vf_pv[valid_t, gi] = p_sum[valid_t].astype(np.float32)
        vf_obs[:, gi] = valid_t & np.isfinite(vf_load[:, gi]) & np.isfinite(vf_pv[:, gi])
        pcs = sorted(set(cust_postcode.get(c, 0) for c in grp_list))
        vf_ids.append(f"ausgrid_vf_{gi+1:02d}")
        vf_postcodes.append(f"NSW_{pcs[0]}_{pcs[-1]}")
        vf_meta.append({
            "vf_id": vf_ids[-1],
            "n_homes": len(grp_list),
            "postcode_range": f"{pcs[0]}-{pcs[-1]}",
            "total_pv_cap_kW": round(sum(cust_gen_cap.get(c, 0.0) for c in grp_list), 2),
        })

    vf_y_raw = np.where(vf_obs, vf_load - vf_pv, np.nan).astype(np.float32)
    seen_idx = np.arange(n_vf, dtype=np.int64)
    unseen_idx = np.array([], dtype=np.int64)

    # Build S_feats [T, n_vf, 12] & E_feats [T, n_vf, 18]
    S_aus = build_solar_tensor(
        dir_w=np.broadcast_to(dir_syd[:, None], (T, n_vf)),
        dif_w=np.broadcast_to(dif_syd[:, None], (T, n_vf)),
        ghi_w=np.broadcast_to(ghi_syd[:, None], (T, n_vf)),
        g_cs_kw=np.broadcast_to(geom_syd["G_cs"][:, None], (T, n_vf)),
        sin_el=np.broadcast_to(geom_syd["sin_el"][:, None], (T, n_vf)),
        sin_az=np.broadcast_to(geom_syd["sin_az"][:, None], (T, n_vf)),
        cos_az=np.broadcast_to(geom_syd["cos_az"][:, None], (T, n_vf)),
        snow_m=np.broadcast_to(snow_syd[:, None], (T, n_vf)),
        m_sun=np.broadcast_to(geom_syd["m_sun"][:, None], (T, n_vf)),
    )

    T_aus_2d = np.broadcast_to(temp_syd[:, None], (T, n_vf)).copy()
    T_ema_aus = compute_causal_ema(T_aus_2d, span_steps=24)
    CDH_aus = np.maximum(T_aus_2d - 24.0, 0.0).astype(np.float32)
    HDH_aus = np.maximum(18.0 - T_aus_2d, 0.0).astype(np.float32)
    e_therm_raw_aus = np.stack([
        T_aus_2d,
        T_ema_aus,
        np.broadcast_to(rh_syd[:, None], (T, n_vf)),
        np.broadcast_to(np.log1p(np.maximum(prec_syd, 0.0))[:, None], (T, n_vf)),
        np.broadcast_to(ws_syd[:, None], (T, n_vf)),
        np.broadcast_to(wg_syd[:, None], (T, n_vf)),
        CDH_aus,
        HDH_aus,
    ], axis=-1).astype(np.float32)
    e_cal_aus_3d = np.broadcast_to(cal_syd["cal"][:, None, :], (T, n_vf, E_CAL_DIM)).copy()
    E_aus, e_scaler_aus = standardize_thermal_e_feats_seen_train(e_cal_aus_3d, e_therm_raw_aus, n_train, seen_idx)

    y_aus_filled = causal_impute_net_load(
        y_raw=vf_y_raw, obs_mask=vf_obs, t_train_end=n_train,
        seen_idx=seen_idx, unseen_idx=unseen_idx,
        quarter=cal_syd["local_quarter"], is_weekend=cal_syd["is_weekend_bool"],
        local_slot=cal_syd["local_slot"], ffill_limit=3,
    )
    s0_aus, iqr_aus, feeder_iqr_aus = compute_zero_preserving_scales(vf_y_raw, vf_obs, n_train, seen_idx)
    s2c_aus, c2s_aus = compute_pure_weather_flip_days(
        k_t=S_aus[..., 4], m_sun=S_aus[..., 11],
        local_dates=cal_syd["local_dates"], is_midday_10_14=cal_syd["is_midday_10_14"],
    )

    # All Ausgrid VFs have substantial rooftop PV (classify by Train RFR into C2/C3 cleanly)
    day_m_tr = vf_obs[:n_train] & (S_aus[:n_train, :, 6] > 0.087)
    arch_aus = np.array([
        2 if (day_m_tr[:, j].any() and (vf_y_raw[:n_train, j][day_m_tr[:, j]] < 0.0).mean() >= 0.15) else 1
        for j in range(n_vf)
    ], dtype=np.int64)

    bundle_aus: Dict[str, Any] = {
        "y_kW": vf_y_raw,
        "y_filled_kW": y_aus_filled,
        "obs_mask": vf_obs,
        "S_feats": S_aus,
        "E_feats": E_aus,
        "s_feat_names": np.array(S_FEAT_NAMES),
        "e_feat_names": np.array(E_FEAT_NAMES),
        "e_cal_dim": np.int64(E_CAL_DIM),
        "temp_idx": np.int64(TEMP_IDX),
        "step_minutes": np.int64(60),
        "s_0": np.float32(s0_aus),
        "train_iqr": np.float32(iqr_aus),
        "feeder_train_iqr": feeder_iqr_aus,
        "split_bounds": np.array([n_train, n_val, T], dtype=np.int64),
        "seen_feeder_idx": seen_idx,
        "unseen_feeder_idx": unseen_idx,
        "archetype_id": arch_aus,
        "feeder_ids": np.array(vf_ids),
        "substation_ids": np.array(vf_postcodes),
        "timestamps_utc": ts_utc_sec,
        "is_holiday": cal_syd["is_holiday"],
        "is_dst_day": cal_syd["is_dst_day"],
        "is_snow_step": (S_aus[..., 10] > 0.5),
        "is_s2c_flip_day": s2c_aus,
        "is_c2s_flip_day": c2s_aus,
        "is_midday_local": cal_syd["is_midday_local"],
        # Reference components for post-hoc evaluation.
        "true_load_kW": np.where(vf_obs, vf_load, np.nan).astype(np.float32),
        "true_pv_kW": np.where(vf_obs, vf_pv, np.nan).astype(np.float32),
    }
    audit_aus = verify_ib_and_bundle_gates(bundle_aus, "ausgrid_vf_1h", has_gt=True)
    p_aus = out_dir / "ausgrid_vf_1h.npz"
    with staged_file(p_aus) as tmp:
        np.savez_compressed(tmp, **bundle_aus)
    te_night_m = vf_obs[n_val:] & (S_aus[n_val:, :, 11] < 0.5)
    te_night_pv_gt05_frac = float((vf_pv[n_val:][te_night_m] > 0.5).mean()) if te_night_m.any() else 0.0
    day_m_all = S_aus[..., 11] > 0.5
    kt_clipped_frac = float((S_aus[..., 4][day_m_all] >= 1.199).mean()) if day_m_all.any() else 0.0
    audit_aus["file_mb"] = round(p_aus.stat().st_size / 1e6, 2)
    audit_aus["clean_customers_kept"] = len(clean_custs)
    audit_aus["ausgrid_dst_timezone"] = "Australia/Sydney"
    audit_aus["dst_nonexistent_hours_skipped"] = int(n_dst_nonexistent)
    audit_aus["dst_ambiguous_hours_mapped_fold0"] = int(n_dst_ambiguous)
    audit_aus["era5_rad_shift_hours"] = -1
    audit_aus["era5_rad_lookup_offset_hours"] = 1
    audit_aus["corr_gcs_ghi_lags"] = lags_gcs_ghi
    audit_aus["corr_pv_ghi_train_lags"] = lags_pv_ghi_tr
    audit_aus["corr_pv_ghi_winter_jul_lags"] = lags_pv_ghi_jul
    audit_aus["corr_pv_ghi_summer_jan_lags"] = lags_pv_ghi_jan
    audit_aus["era5_pv_corr_train"] = lags_pv_ghi_tr["0"]
    audit_aus["test_night_pv_gt05_frac"] = round(te_night_pv_gt05_frac, 6)
    audit_aus["daylight_kt_clipped_frac"] = round(kt_clipped_frac, 6)
    audit_aus["virtual_feeders"] = vf_meta
    audit_aus["e_therm_scaler_seen_train"] = e_scaler_aus
    print(
        f"[Ausgrid VF 1h] Saved {p_aus} ({audit_aus['file_mb']} MB) | N={n_vf} VFs ({len(clean_custs)} homes) | "
        f"s_0={s0_aus:.2f} kW | r_lag0(G_cs,GHI)={lags_gcs_ghi['0']:.4f} | "
        f"night_PV>0.5={100*te_night_pv_gt05_frac:.3f}% | kt_clip={100*kt_clipped_frac:.2f}%",
        flush=True,
    )
    return audit_aus


# ---------------------------------------------------------------------------
# 3. PTPROSUMER (OSF 9xs3a, Nature Sci. Data 2025) — 1-Hour & 15-Min Dual Granularity
# ---------------------------------------------------------------------------
def _list_osf_paginated(url: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    while url:
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        j = r.json()
        items.extend(j.get("data", []))
        url = j.get("links", {}).get("next")
    return items


def _stream_aggregate_ptp_power_gz(
    dl_url: str,
    cache_gz: Path,
    cache_1h_pq: Path,
    cache_15m_pq: Path,
    expected_size: Optional[int],
    desc: str,
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """
    Sum measured active power across phases, convert watts to kilowatts
    and cache hourly and quarter-hourly means.
    """
    if cache_1h_pq.exists() and cache_15m_pq.exists():
        return pl.read_parquet(cache_1h_pq), pl.read_parquet(cache_15m_pq)

    already_staged = cache_gz.exists()
    download_file(dl_url, cache_gz, expected_size=expected_size, desc=desc)

    # Read the header to identify the available active power phases.
    with gzip.open(cache_gz, "rt", encoding="utf-8", errors="replace") as f:
        header = [c.strip() for c in f.readline().strip().split(",")]
    p_cols = [c for c in header if c.lower().startswith("active_power")]
    assert len(p_cols) >= 1, f"No active_power column found in {desc}: {header}"

    # Project only the timestamp and active power columns.
    df = pl.read_csv(
        cache_gz,
        columns=["timestamp"] + p_cols,
        schema_overrides={c: pl.Float64 for c in p_cols},
        ignore_errors=True,
    )
    # Sum active power phases and convert W -> kW.
    p_expr = sum(pl.col(c).fill_null(0.0) for c in p_cols) / 1000.0
    all_null_expr = pl.all_horizontal([pl.col(c).is_null() for c in p_cols])

    df = (
        df.with_columns([
            pl.col("timestamp").str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone="UTC", strict=False).alias("ts_utc"),
            pl.when(all_null_expr).then(None).otherwise(p_expr).alias("p_kW"),
        ])
        .filter(pl.col("ts_utc").is_not_null() & pl.col("p_kW").is_not_null())
        .select(["ts_utc", "p_kW"])
        .sort("ts_utc")
    )

    df_1h = df.group_by_dynamic("ts_utc", every="1h", closed="left", label="left").agg([
        pl.col("p_kW").mean().alias("p_kW"),
        pl.len().alias("n_pts"),
    ])
    df_15m = df.group_by_dynamic("ts_utc", every="15m", closed="left", label="left").agg([
        pl.col("p_kW").mean().alias("p_kW"),
        pl.len().alias("n_pts"),
    ])

    cache_1h_pq.parent.mkdir(parents=True, exist_ok=True)
    with staged_file(cache_1h_pq) as tmp:
        df_1h.write_parquet(tmp)
    with staged_file(cache_15m_pq) as tmp:
        df_15m.write_parquet(tmp)
    del df
    # Only remove downloads created by this call. Preserve user-supplied files.
    if not already_staged:
        cache_gz.unlink(missing_ok=True)
    gc.collect()
    return df_1h, df_15m


def _stream_aggregate_ptp_irrad_gz(
    dl_url: str,
    cache_gz: Path,
    cache_1h_pq: Path,
    cache_15m_pq: Path,
    expected_size: Optional[int],
    desc: str,
) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """
    Convert one-minute CAMS records to mean irradiance in W/m^2
    and cache hourly and quarter-hourly means.
    """
    if cache_1h_pq.exists() and cache_15m_pq.exists():
        return pl.read_parquet(cache_1h_pq), pl.read_parquet(cache_15m_pq)

    already_staged = cache_gz.exists()
    download_file(dl_url, cache_gz, expected_size=expected_size, desc=desc)
    df = pl.read_csv(cache_gz, ignore_errors=True)
    # CAMS 1-min energy (Wh/m^2 per min) * 60.0 -> mean irradiance W/m^2.
    # Verify unit dynamically (max Clear sky GHI ~ 17.4 Wh/m^2/min -> scale=60; if already ~1000 W/m^2 -> scale=1)
    max_cs = float(df["Clear sky GHI"].max() or 0.0)
    unit_scale = 60.0 if max_cs < 50.0 else 1.0

    df = (
        df.with_columns([
            pl.col("timestamp").str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone="UTC", strict=False).alias("ts_utc"),
            (pl.col("BHI").cast(pl.Float64) * unit_scale).alias("dir_w"),
            (pl.col("DHI").cast(pl.Float64) * unit_scale).alias("dif_w"),
            (pl.col("GHI").cast(pl.Float64) * unit_scale).alias("ghi_w"),
            (pl.col("Clear sky GHI").cast(pl.Float64) * unit_scale).alias("gcs_w"),
        ])
        .filter(pl.col("ts_utc").is_not_null())
        .select(["ts_utc", "dir_w", "dif_w", "ghi_w", "gcs_w"])
        .sort("ts_utc")
    )

    df_1h = df.group_by_dynamic("ts_utc", every="1h", closed="left", label="left").agg([
        pl.col("dir_w").mean(), pl.col("dif_w").mean(), pl.col("ghi_w").mean(), pl.col("gcs_w").mean(),
    ])
    df_15m = df.group_by_dynamic("ts_utc", every="15m", closed="left", label="left").agg([
        pl.col("dir_w").mean(), pl.col("dif_w").mean(), pl.col("ghi_w").mean(), pl.col("gcs_w").mean(),
    ])
    cache_1h_pq.parent.mkdir(parents=True, exist_ok=True)
    with staged_file(cache_1h_pq) as tmp:
        df_1h.write_parquet(tmp)
    with staged_file(cache_15m_pq) as tmp:
        df_15m.write_parquet(tmp)
    # Only remove downloads created by this call. Preserve user-supplied files.
    if not already_staged:
        cache_gz.unlink(missing_ok=True)
    return df_1h, df_15m


def enforce_ptprosumer_gt_accounting_and_faults(
    nl_raw: np.ndarray,
    pv_raw: np.ndarray,
    obs_raw: np.ndarray,
    ts_utc: pd.DatetimeIndex,
    cohort: Sequence[str],
    acct_tol_kw: float = 0.05,
    pr07_fault_start_utc: str = PTPROSUMER_PR07_FAULT_START_UTC,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Mask PR_07 from the start of its recorded PV meter fault.
    Gross load is derived as max(net load + PV, 0). Mask samples where
    clamping causes the net-load balance error to exceed acct_tol_kw.
    """
    obs = obs_raw.astype(bool).copy()
    nl = nl_raw.astype(np.float32).copy()
    pv = np.where(np.isfinite(pv_raw), np.maximum(pv_raw, 0.0), np.nan).astype(np.float32)

    # 1. Mask PR_07 faulty 2020-Q2/Q3/Q4 period (2020-05-29 .. 2020-12-31 UTC)
    pr07_masked_steps = 0
    if "PR_07" in cohort:
        i7 = list(cohort).index("PR_07")
        fault_ts = pd.Timestamp(pr07_fault_start_utc, tz="UTC")
        m_fault = np.asarray(ts_utc >= fault_ts, dtype=bool)
        pr07_masked_steps = int((obs[:, i7] & m_fault).sum())
        obs[m_fault, i7] = False

    # 2. Strict GT accounting mask: |y - (max(y + p, 0) - p)| > acct_tol_kw => obs_mask = False
    raw_load = np.where(obs, nl + pv, np.nan).astype(np.float32)
    clamped_load = np.where(obs, np.maximum(raw_load, 0.0), np.nan).astype(np.float32)
    acct_err = np.where(obs, np.abs(nl - (clamped_load - pv)), 0.0)
    bad_acct = obs & (acct_err > acct_tol_kw)
    acct_masked_steps = int(bad_acct.sum())
    raw_neg_frac = float((raw_load[obs] < -acct_tol_kw).mean()) if obs.any() else 0.0

    obs[bad_acct] = False
    nl_clean = np.where(obs, nl, np.nan).astype(np.float32)
    pv_clean = np.where(obs, pv, np.nan).astype(np.float32)
    load_clean = np.where(obs, clamped_load, np.nan).astype(np.float32)

    max_err_after = float(np.max(np.abs(nl_clean[obs] - (load_clean[obs] - pv_clean[obs])))) if obs.any() else 0.0
    assert max_err_after <= acct_tol_kw + 1e-5, (
        f"PTProsumer accounting max error {max_err_after:.6f} kW still exceeds {acct_tol_kw} kW!"
    )
    info = {
        "pr07_fault_start_utc": pr07_fault_start_utc,
        "pr07_fault_masked_steps": pr07_masked_steps,
        "gt_accounting_tol_kW": float(acct_tol_kw),
        "gt_accounting_masked_steps": acct_masked_steps,
        "neg_gross_load_raw_frac": round(raw_neg_frac, 6),
        "gt_accounting_max_abs_err_kW": round(max_err_after, 6),
    }
    return nl_clean, load_clean, pv_clean, obs, info


def prepare_ptprosumer(
    raw_dir: Path,
    out_dir: Path,
    build_1h: bool = True,
    build_15m: bool = True,
) -> Dict[str, Any]:
    ptp_dir = raw_dir / "ptprosumer"
    cache_dir = ptp_dir / "agg_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Resolve only missing files. Fully staged inputs can be processed offline.
    osf_index = {}
    suffixes = {"Net-load": "nl", "Production": "prod", "Irradiation": "irrad"}
    for cat, root_url in OSF_PTPROSUMER_ROOTS.items():
        category = osf_index[cat] = {}
        suffix = suffixes[cat]
        folders = None
        for pname in PTPROSUMER_COHORT:
            records = category[pname] = {}
            files = None
            for yr in PTPROSUMER_YEARS:
                fname = f"{pname.lower().replace('_', '')}_{suffix}_{yr}.csv.gz"
                cached = all(
                    (cache_dir / f"{pname}_{suffix}_{yr}_{step}.parquet").is_file()
                    for step in ("1h", "15m")
                )
                if cached or (ptp_dir / fname).is_file():
                    records[yr] = ("", None, fname)
                    continue
                if folders is None:
                    folders = {fd["attributes"]["name"]: fd for fd in _list_osf_paginated(root_url)}
                if files is None:
                    url = folders[pname]["relationships"]["files"]["links"]["related"]["href"]
                    files = {sf["attributes"]["name"]: sf for sf in _list_osf_paginated(url)}
                if fname not in files:
                    raise FileNotFoundError(f"OSF project 9xs3a is missing {cat}/{pname}/{fname}.")
                item = files[fname]
                records[yr] = (item["links"]["download"], int(item["attributes"].get("size") or 0) or None, fname)

    # Master UTC grids: exact 2 full calendar years 2019-01-01 00:00 UTC .. 2020-12-31 23:59 UTC (731 days)
    ts_1h = pd.date_range("2019-01-01 00:00:00", periods=731 * 24, freq="1h", tz="UTC")
    ts_15m = pd.date_range("2019-01-01 00:00:00", periods=731 * 96, freq="15min", tz="UTC")
    ts_1h_sec = (ts_1h.as_unit("ns").asi8 // 10**9).astype(np.int64)
    ts_15m_sec = (ts_15m.as_unit("ns").asi8 // 10**9).astype(np.int64)
    map_1h = {int(t): i for i, t in enumerate(ts_1h_sec)}
    map_15m = {int(t): i for i, t in enumerate(ts_15m_sec)}

    # Strict 70% / 10% / 20% chronological split (511d / 73d / 147d = 731d)
    n_tr_1h, n_va_1h = 511 * 24, (511 + 73) * 24
    n_tr_15m, n_va_15m = n_tr_1h * 4, n_va_1h * 4

    # Exclude the aggregate PR_COMMUNITY series.
    n_ind = len(PTPROSUMER_COHORT)
    N_tot = n_ind

    # Arrays for 1h and 15m
    nl_1h = np.full((len(ts_1h), N_tot), np.nan, dtype=np.float32)
    pv_1h = np.full((len(ts_1h), N_tot), np.nan, dtype=np.float32)
    obs_1h = np.zeros((len(ts_1h), N_tot), dtype=bool)
    irrad_1h = {k: np.full((len(ts_1h), N_tot), np.nan, dtype=np.float32) for k in ("dir_w", "dif_w", "ghi_w", "gcs_w")}

    nl_15m = np.full((len(ts_15m), N_tot), np.nan, dtype=np.float32)
    pv_15m = np.full((len(ts_15m), N_tot), np.nan, dtype=np.float32)
    obs_15m = np.zeros((len(ts_15m), N_tot), dtype=bool)
    irrad_15m = {k: np.full((len(ts_15m), N_tot), np.nan, dtype=np.float32) for k in ("dir_w", "dif_w", "ghi_w", "gcs_w")}

    # Process sites and years sequentially, with three streams per site and year.
    for pi, pname in enumerate(PTPROSUMER_COHORT):
        print(f"[PTProsumer] Processing {pname} ({pi+1}/{n_ind})...", flush=True)
        for yr in PTPROSUMER_YEARS:
            nl_url, nl_sz, nl_fn = osf_index["Net-load"][pname][yr]
            pr_url, pr_sz, pr_fn = osf_index["Production"][pname][yr]
            ir_url, ir_sz, ir_fn = osf_index["Irradiation"][pname][yr]

            with ThreadPoolExecutor(max_workers=3) as ex:
                f_nl = ex.submit(
                    _stream_aggregate_ptp_power_gz, nl_url, ptp_dir / nl_fn,
                    cache_dir / f"{pname}_nl_{yr}_1h.parquet", cache_dir / f"{pname}_nl_{yr}_15m.parquet",
                    nl_sz, f"{pname} nl {yr}",
                )
                f_pr = ex.submit(
                    _stream_aggregate_ptp_power_gz, pr_url, ptp_dir / pr_fn,
                    cache_dir / f"{pname}_prod_{yr}_1h.parquet", cache_dir / f"{pname}_prod_{yr}_15m.parquet",
                    pr_sz, f"{pname} prod {yr}",
                )
                f_ir = ex.submit(
                    _stream_aggregate_ptp_irrad_gz, ir_url, ptp_dir / ir_fn,
                    cache_dir / f"{pname}_irrad_{yr}_1h.parquet", cache_dir / f"{pname}_irrad_{yr}_15m.parquet",
                    ir_sz, f"{pname} irrad {yr}",
                )
                nl1, nl15 = f_nl.result()
                pr1, pr15 = f_pr.result()
                ir1, ir15 = f_ir.result()

            # Require 80% coverage for each interval.
            for df_p, df_target, min_pts, tmap, arr_out in [
                (nl1, None, 2880, map_1h, nl_1h),
                (pr1, None, 2880, map_1h, pv_1h),
                (nl15, None, 720, map_15m, nl_15m),
                (pr15, None, 720, map_15m, pv_15m),
            ]:
                sec = df_p["ts_utc"].dt.epoch("s").to_numpy()
                val = df_p["p_kW"].to_numpy().astype(np.float32)
                cnt = df_p["n_pts"].to_numpy()
                idx = np.array([tmap.get(int(s), -1) for s in sec], dtype=np.int64)
                ok = (idx >= 0) & (cnt >= min_pts) & np.isfinite(val)
                arr_out[idx[ok], pi] = val[ok]

            # Fill Irradiation 1h & 15m
            for df_ir, tmap, ir_dict in [(ir1, map_1h, irrad_1h), (ir15, map_15m, irrad_15m)]:
                sec = df_ir["ts_utc"].dt.epoch("s").to_numpy()
                idx = np.array([tmap.get(int(s), -1) for s in sec], dtype=np.int64)
                ok = idx >= 0
                for k in ("dir_w", "dif_w", "ghi_w", "gcs_w"):
                    ir_dict[k][idx[ok], pi] = df_ir[k].to_numpy()[ok].astype(np.float32)

        # Net demand is signed. Clip negative PV readings to zero.
        pv_1h[:, pi] = np.where(np.isfinite(pv_1h[:, pi]), np.maximum(pv_1h[:, pi], 0.0), np.nan)
        pv_15m[:, pi] = np.where(np.isfinite(pv_15m[:, pi]), np.maximum(pv_15m[:, pi], 0.0), np.nan)
        obs_1h[:, pi] = np.isfinite(nl_1h[:, pi]) & np.isfinite(pv_1h[:, pi])
        obs_15m[:, pi] = np.isfinite(nl_15m[:, pi]) & np.isfinite(pv_15m[:, pi])

    # Causally fill any tiny CAMS irradiance gaps across the 7 independent prosumers
    for ir_d in (irrad_1h, irrad_15m):
        for k in ir_d:
            for j in range(N_tot):
                if not np.isfinite(ir_d[k][:, j]).all():
                    ir_d[k][:, j] = pd.Series(ir_d[k][:, j]).ffill(limit=2).fillna(0.0).to_numpy(dtype=np.float32)

    # Enforce strict GT accounting identity (<= 0.05 kW) and mask PR_07's faulty 2020-Q2/Q3/Q4 period
    nl_1h, load_1h, pv_1h, obs_1h, hy_1h = enforce_ptprosumer_gt_accounting_and_faults(
        nl_1h, pv_1h, obs_1h, ts_1h, PTPROSUMER_COHORT
    )
    nl_15m, load_15m, pv_15m, obs_15m, hy_15m = enforce_ptprosumer_gt_accounting_and_faults(
        nl_15m, pv_15m, obs_15m, ts_15m, PTPROSUMER_COHORT
    )
    print(
        f"[PTProsumer] Hygiene (7 independent prosumers, PR_COMMUNITY dropped): "
        f"1h acct_masked={hy_1h['gt_accounting_masked_steps']} (max_err={hy_1h['gt_accounting_max_abs_err_kW']:.5f} kW), "
        f"PR_07_fault_masked={hy_1h['pr07_fault_masked_steps']} | "
        f"15m acct_masked={hy_15m['gt_accounting_masked_steps']} (max_err={hy_15m['gt_accounting_max_abs_err_kW']:.5f} kW), "
        f"PR_07_fault_masked={hy_15m['pr07_fault_masked_steps']}",
        flush=True,
    )

    # Fetch Madeira Funchal Open-Meteo archive thermal weather (strictly UTC aligned)
    weather_mad = ensure_open_meteo_archive(32.6500, -16.9083, "2018-12-30", "2021-01-02", ptp_dir / "madeira_era5_utc.json")
    temp_m = weather_mad["temperature_2m"].reindex(ts_1h).ffill().fillna(19.0).to_numpy(dtype=np.float32)
    rh_m = weather_mad["relative_humidity_2m"].reindex(ts_1h).ffill().fillna(70.0).to_numpy(dtype=np.float32)
    prec_m = weather_mad["precipitation"].reindex(ts_1h).ffill().fillna(0.0).to_numpy(dtype=np.float32)
    ws_m = (weather_mad["wind_speed_10m"].reindex(ts_1h).ffill().fillna(4.0).to_numpy(dtype=np.float32)) / 3.6
    wg_m = (weather_mad["wind_gusts_10m"].reindex(ts_1h).ffill().fillna(6.0).to_numpy(dtype=np.float32)) / 3.6

    feeder_ids = np.array(PTPROSUMER_COHORT)
    sub_ids = np.array([f"madeira_{p}" for p in feeder_ids])
    seen_idx = np.arange(N_tot, dtype=np.int64)
    unseen_idx = np.array([], dtype=np.int64)

    audits: Dict[str, Any] = {}
    targets = []
    if build_1h:
        targets.append(("ptprosumer_1h", ts_1h, ts_1h_sec, 60, n_tr_1h, n_va_1h, nl_1h, load_1h, pv_1h, obs_1h, irrad_1h, 3, 24, hy_1h))
    if build_15m:
        targets.append(("ptprosumer_15m", ts_15m, ts_15m_sec, 15, n_tr_15m, n_va_15m, nl_15m, load_15m, pv_15m, obs_15m, irrad_15m, 4, 96, hy_15m))

    for tag, ts_grid, ts_sec, step_min, n_tr, n_va, nl_raw, load_gt, pv_gt, ob, ir_d, ff_lim, ema_span, hy_info in targets:
        T_len = len(ts_grid)
        geom = compute_solar_geometry(ts_grid, lat=32.6500, lon=-16.9083, step_minutes=step_min, altitude=50.0)
        cal = build_local_calendar_features(ts_grid, local_tz="Atlantic/Madeira", country_code="PT")

        # Use CAMS native Clear sky GHI (kW/m^2) when available, gated by pvlib m_sun
        g_cs_cams = np.clip(ir_d["gcs_w"] / 1000.0, 0.0, 1.5).astype(np.float32)
        S_arr = build_solar_tensor(
            dir_w=ir_d["dir_w"],
            dif_w=ir_d["dif_w"],
            ghi_w=ir_d["ghi_w"],
            g_cs_kw=g_cs_cams,
            sin_el=np.broadcast_to(geom["sin_el"][:, None], (T_len, N_tot)),
            sin_az=np.broadcast_to(geom["sin_az"][:, None], (T_len, N_tot)),
            cos_az=np.broadcast_to(geom["cos_az"][:, None], (T_len, N_tot)),
            snow_m=np.zeros((T_len, N_tot), dtype=np.float32),
            m_sun=np.broadcast_to(geom["m_sun"][:, None], (T_len, N_tot)),
        )

        # Thermal E_feats (for 15m, strictly causal step-hold of hourly archived weather)
        rep = 1 if step_min == 60 else 4
        T_2d = np.broadcast_to(np.repeat(temp_m, rep)[:, None], (T_len, N_tot)).copy()
        T_ema = compute_causal_ema(T_2d, span_steps=ema_span)
        e_therm_raw = np.stack([
            T_2d,
            T_ema,
            np.broadcast_to(np.repeat(rh_m, rep)[:, None], (T_len, N_tot)),
            np.broadcast_to(np.log1p(np.maximum(np.repeat(prec_m, rep), 0.0))[:, None], (T_len, N_tot)),
            np.broadcast_to(np.repeat(ws_m, rep)[:, None], (T_len, N_tot)),
            np.broadcast_to(np.repeat(wg_m, rep)[:, None], (T_len, N_tot)),
            np.maximum(T_2d - 24.0, 0.0).astype(np.float32),
            np.maximum(18.0 - T_2d, 0.0).astype(np.float32),
        ], axis=-1).astype(np.float32)
        e_cal_3d = np.broadcast_to(cal["cal"][:, None, :], (T_len, N_tot, E_CAL_DIM)).copy()
        E_arr, e_scaler = standardize_thermal_e_feats_seen_train(e_cal_3d, e_therm_raw, n_tr, seen_idx)

        y_fill = causal_impute_net_load(
            y_raw=nl_raw, obs_mask=ob, t_train_end=n_tr,
            seen_idx=seen_idx, unseen_idx=unseen_idx,
            quarter=cal["local_quarter"], is_weekend=cal["is_weekend_bool"],
            local_slot=cal["local_slot"], ffill_limit=ff_lim,
        )
        s0, iqr, f_iqr = compute_zero_preserving_scales(nl_raw, ob, n_tr, seen_idx)
        s2c, c2s = compute_pure_weather_flip_days(
            k_t=S_arr[..., 4], m_sun=S_arr[..., 11],
            local_dates=cal["local_dates"], is_midday_10_14=cal["is_midday_10_14"],
        )

        # Assign archetype C2 (Mild PV) vs C3 (Deep Duck PV) strictly from Train RFR
        day_m = ob[:n_tr] & (S_arr[:n_tr, :, 6] > 0.087)
        arch = np.array([
            2 if (day_m[:, j].any() and (nl_raw[:n_tr, j][day_m[:, j]] < 0.0).mean() >= 0.15) else 1
            for j in range(N_tot)
        ], dtype=np.int64)

        bundle: Dict[str, Any] = {
            "y_kW": np.where(ob, nl_raw, np.nan).astype(np.float32),
            "y_filled_kW": y_fill,
            "obs_mask": ob,
            "S_feats": S_arr,
            "E_feats": E_arr,
            "s_feat_names": np.array(S_FEAT_NAMES),
            "e_feat_names": np.array(E_FEAT_NAMES),
            "e_cal_dim": np.int64(E_CAL_DIM),
            "temp_idx": np.int64(TEMP_IDX),
            "step_minutes": np.int64(step_min),
            "s_0": np.float32(s0),
            "train_iqr": np.float32(iqr),
            "feeder_train_iqr": f_iqr,
            "split_bounds": np.array([n_tr, n_va, T_len], dtype=np.int64),
            "seen_feeder_idx": seen_idx,
            "unseen_feeder_idx": unseen_idx,
            "archetype_id": arch,
            "feeder_ids": feeder_ids,
            "substation_ids": sub_ids,
            "timestamps_utc": ts_sec,
            "is_holiday": cal["is_holiday"],
            "is_dst_day": cal["is_dst_day"],
            "is_snow_step": (S_arr[..., 10] > 0.5),
            "is_s2c_flip_day": s2c,
            "is_c2s_flip_day": c2s,
            "is_midday_local": cal["is_midday_local"],
            # Reference components for post-hoc evaluation.
            "true_load_kW": load_gt,
            "true_pv_kW": pv_gt,
        }
        aud = verify_ib_and_bundle_gates(bundle, tag, has_gt=True)
        p_out = out_dir / f"{tag}.npz"
        with staged_file(p_out) as tmp:
            np.savez_compressed(tmp, **bundle)
        aud["file_mb"] = round(p_out.stat().st_size / 1e6, 2)
        aud["pr_community_dropped"] = True
        aud.update(hy_info)
        # Compare CAMS irradiance and PV over daylight hours in the training period.
        per_f_corr: Dict[str, float] = {}
        for j, fid in enumerate(PTPROSUMER_COHORT):
            mj = ob[:n_tr, j] & (S_arr[:n_tr, j, 11] > 0.5) & np.isfinite(pv_gt[:n_tr, j])
            if mj.sum() > 100 and np.std(pv_gt[:n_tr, j][mj]) > 1e-8 and np.std(S_arr[:n_tr, j, 2][mj]) > 1e-8:
                per_f_corr[fid] = round(float(np.corrcoef(pv_gt[:n_tr, j][mj], S_arr[:n_tr, j, 2][mj])[0, 1]), 4)
        med_r_pv_ghi = float(np.median(list(per_f_corr.values()))) if per_f_corr else 0.0
        aud["cams_pv_ghi_corr_train_median"] = round(med_r_pv_ghi, 4)
        aud["cams_pv_ghi_corr_train_per_feeder"] = per_f_corr
        aud["e_therm_scaler_seen_train"] = e_scaler
        audits[tag] = aud
        print(
            f"[{tag}] Saved {p_out} ({aud['file_mb']} MB) | N={N_tot} (7 independent) | "
            f"s_0={s0:.3f} kW | median r(PV,GHI)={med_r_pv_ghi:.4f} | "
            f"gt_max_err={aud['gt_accounting_max_abs_err_kW']:.5f} kW | Test S2C days={aud['test_s2c_flip_days_ge10pct']}",
            flush=True,
        )

    return audits


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and prepare DeSolar-DAG benchmark data (see docs/DATA.md).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw"), help="Raw inputs and local caches")
    parser.add_argument("--out_dir", type=Path, default=Path("data/processed"), help="Processed data directory")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing selected processed outputs")
    parser.add_argument(
        "--datasets",
        nargs="+",
        help="Choose benchmarks. FeederBW always builds both resolutions.",
        default=["feederbw", "ausgrid", "ptprosumer"],
        choices=[
            "feederbw", "feederbw_1h", "feederbw_15m",
            "ausgrid", "ausgrid_vf_1h",
            "ptprosumer", "ptprosumer_1h", "ptprosumer_15m",
        ],
    )
    args = parser.parse_args()
    raw_dir = args.raw_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "data_audit_report.json"

    report: Dict[str, Any] = {}
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            parser.error(f"Expected a JSON object at {report_path}.")

    report["generated_utc"] = datetime.now(timezone.utc).isoformat()
    report["schema_contract"] = {
        "S_feats_names": S_FEAT_NAMES,
        "E_feats_names": E_FEAT_NAMES,
        "e_cal_dim": E_CAL_DIM,
        "temp_idx": TEMP_IDX,
        "zero_circuit_physics_whitelist": True,
        "zero_mean_subtraction_target_scaling": True,
    }

    req = set(args.datasets)
    want_fbw = bool(req & {"feederbw", "feederbw_1h", "feederbw_15m"})
    want_aus = bool(req & {"ausgrid", "ausgrid_vf_1h"})
    want_ptp_1h = bool(req & {"ptprosumer", "ptprosumer_1h"})
    want_ptp_15m = bool(req & {"ptprosumer", "ptprosumer_15m"})

    outputs = []
    if want_fbw:
        outputs += ["feederbw_1h.npz", "feederbw_15m.npz", "oracle_metadata.json"]
    if want_aus:
        outputs.append("ausgrid_vf_1h.npz")
    if want_ptp_1h:
        outputs.append("ptprosumer_1h.npz")
    if want_ptp_15m:
        outputs.append("ptprosumer_15m.npz")
    existing = [name for name in outputs if (out_dir / name).exists()]
    if existing and not args.overwrite:
        parser.error(
            f"Existing outputs in {out_dir}: {', '.join(existing)}. "
            "Use another --out_dir or add --overwrite to rebuild them."
        )

    t0 = time.time()
    if want_fbw:
        report["feederbw"] = prepare_feederbw(raw_dir, out_dir)
        write_json(report_path, report)

    if want_aus:
        report["ausgrid_vf_1h"] = prepare_ausgrid_vf(raw_dir, out_dir)
        write_json(report_path, report)

    if want_ptp_1h or want_ptp_15m:
        ptp_audits = prepare_ptprosumer(raw_dir, out_dir, build_1h=want_ptp_1h, build_15m=want_ptp_15m)
        report.update(ptp_audits)
        write_json(report_path, report)

    report["total_pipeline_seconds"] = round(time.time() - t0, 2)
    write_json(report_path, report)
    print(f"\n=== ALL REQUESTED DATASETS BUILT & AUDITED in {report['total_pipeline_seconds']:.1f}s ===", flush=True)
    print(f"Audit report saved to {report_path}", flush=True)


if __name__ == "__main__":
    main()

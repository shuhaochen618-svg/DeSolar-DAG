"""Training, masked scoring, LightGBM and forecast comparisons.

Component references are used to assess disaggregation on the test split.
Protocol A uses weather aligned to target times. Protocol B perturbs these
inputs. Protocol C masks selected future channels during training and
evaluation, retaining calendar, solar geometry and clear-sky irradiance.
The per-origin errors used in paired tests refer to overall MAE.
"""

from __future__ import annotations

import inspect
import math
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

try:
    from scipy import stats as scipy_stats
except Exception:
    scipy_stats = None


# ---------------------------------------------------------------------------
# Constants: Strict Information-Bottleneck Channel Contracts
# ---------------------------------------------------------------------------
# Standard 12-channel S_feats layout:
#   0:DirR, 1:DifR, 2:GHI, 3:G_cs, 4:k_t, 5:k_d,
#   6:sin_el, 7:sin_az, 8:cos_az, 9:SH, 10:has_snow, 11:m_sun
S_WEATHER_IDX = (0, 1, 2, 4, 5, 9, 10)  # Zeroed strictly under Protocol C
S_DET_ASTRO_IDX = (3, 6, 7, 8, 11)      # Deterministic astronomy kept under Protocol C

ARCHETYPE_NAMES = {
    0: "C1_PureLoad",
    1: "C2_MildPV",
    2: "C3_DeepPV",
    3: "C4_HighVol",
}
ARCHETYPE_DISPLAY_LABELS = {
    0: "C1: Load-Dominated (Low-PV)",
    1: "C2: Mild PV",
    2: "C3: Deep Duck PV",
    3: "C4: High-Vol HP/EV",
}

# EU CET/CEST DST transition dates overlapping FeederBW (2023-04-01 .. 2025-03-31)
EU_DST_DATES = {
    "2023-10-29",
    "2024-03-31",
    "2024-10-27",
    "2025-03-30",
}

# Exact Nemenyi q_alpha = q_{alpha, K, inf} / sqrt(2) fallback table (Demšar 2006)
_NEMENYI_Q05 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
    8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313,
    14: 3.354, 15: 3.391,
}
_NEMENYI_Q10 = {
    2: 1.645, 3: 2.052, 4: 2.291, 5: 2.459, 6: 2.589, 7: 2.693,
    8: 2.780, 9: 2.855, 10: 2.920, 11: 2.978, 12: 3.030, 13: 3.077,
    14: 3.120, 15: 3.159,
}


# ---------------------------------------------------------------------------
# Hardware, Precision, Seeding & Compatibility Helpers
# ---------------------------------------------------------------------------
def configure_cuda_speed() -> None:
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_grad_scaler(enabled: bool):
    if not enabled:
        return None
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        try:
            return torch.amp.GradScaler("cuda", enabled=True)
        except TypeError:
            return torch.amp.GradScaler(enabled=True)
    return torch.cuda.amp.GradScaler(enabled=True)


def _autocast_ctx(is_cuda: bool, enabled: bool, dtype: torch.dtype):
    if not (is_cuda and enabled):
        return torch.amp.autocast("cuda", enabled=False) if is_cuda else _NullContext()
    return torch.amp.autocast("cuda", enabled=True, dtype=dtype)


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def select_amp_config(device: str, use_amp: bool = True) -> Tuple[bool, torch.dtype, Any]:
    """
    Homogeneous AMP selection:
      - SM >= 8.0 (L4/A100/RTX30xx/40xx) with native BF16 -> torch.bfloat16 (no GradScaler)
      - SM < 8.0 CUDA (Tesla T4 SM 7.5) -> torch.float16 + GradScaler
      - CPU -> torch.float32
    """
    is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if not (is_cuda and use_amp):
        return False, torch.float32, None
    major = torch.cuda.get_device_capability(0)[0]
    has_hw_bf16 = (major >= 8) and torch.cuda.is_bf16_supported()
    if has_hw_bf16:
        return True, torch.bfloat16, None
    return True, torch.float16, _make_grad_scaler(enabled=True)


def recommend_batch_size(
    seq_len: int,
    pred_len: int,
    requested_bs: Optional[int] = None,
    device: str = "cuda",
) -> int:
    """
    GPU-saturating uniform batch size across all 11 models (measured FP16 peak VRAM <= 1.6 GB
    at B=512 across all models including timekan/dag_large on both 1-Hour H=168 and 15-Min H=96):
      - >= 12 GB CUDA (Tesla T4 15.6 GB, L4 24 GB, A100 40/80 GB): 512
      - < 12 GB CUDA (e.g., 8 GB laptop GPU): 256 (128 for L>=192)
      - CPU: 64
    """
    if requested_bs is not None and requested_bs > 0:
        return int(requested_bs)
    is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if not is_cuda:
        return 64
    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if total_vram_gb >= 12.0:
        return 512
    return 128 if seq_len >= 192 else 256


def recommend_strides(
    dataset_name: str,
    step_minutes: int,
    n_seen_feeders: int,
    train_stride: Optional[int] = None,
    eval_stride: Optional[int] = None,
) -> Tuple[int, int]:
    """
    Deterministic default strides for each dataset and horizon:
      - FeederBW 1-Hour (N~168): train_stride=6 (~240k windows = ~468 steps/ep at B=512), eval_stride=24
      - FeederBW 15-Min (N~168): train_stride=12 (~480k windows), eval_stride=24
      - PTProsumer 1-Hour & Ausgrid 1-Hour: train_stride=1, eval_stride=6
      - PTProsumer 15-Min: train_stride=4, eval_stride=24
    """
    ds_low = dataset_name.lower()
    if train_stride is None or train_stride <= 0:
        if "feederbw" in ds_low or n_seen_feeders >= 50:
            train_stride = 12 if step_minutes <= 15 else 6
        else:
            train_stride = 4 if step_minutes <= 15 else 1
    if eval_stride is None or eval_stride <= 0:
        if "feederbw" in ds_low or n_seen_feeders >= 50:
            eval_stride = 24
        else:
            eval_stride = 24 if step_minutes <= 15 else 6
    return int(train_stride), int(eval_stride)


# ---------------------------------------------------------------------------
# Standardized .npz Bundle Loading & Schema Introspection
# ---------------------------------------------------------------------------
def _to_scalar_float(val: Any, default: float = 1.0) -> float:
    if val is None:
        return default
    arr = np.asarray(val)
    if arr.size == 0:
        return default
    return float(arr.reshape(-1)[0])


def _to_scalar_int(val: Any, default: int = 60) -> int:
    if val is None:
        return default
    arr = np.asarray(val)
    if arr.size == 0:
        return default
    return int(arr.reshape(-1)[0])


def _to_str_list(arr: Any) -> List[str]:
    if arr is None:
        return []
    out = []
    for x in np.asarray(arr).tolist():
        if isinstance(x, bytes):
            out.append(x.decode("utf-8"))
        else:
            out.append(str(x))
    return out


def infer_e_cal_dim(bundle: Dict[str, Any]) -> int:
    """
    Determine exact number of leading deterministic calendar channels in E_feats
    (all remaining channels [e_cal_dim:] are thermal/weather and strictly zeroed in Protocol C).
    """
    if "e_cal_dim" in bundle:
        c_cal = _to_scalar_int(bundle["e_cal_dim"], 0)
        if c_cal > 0:
            return c_cal
    e_names = [s.lower() for s in _to_str_list(bundle.get("e_feat_names"))]
    c_e = int(bundle["E_feats"].shape[-1])
    if len(e_names) == c_e:
        weather_kw = (
            "temp", "t_ema", "rh", "hum", "prec", "wind", "wg", "mw", "zw",
            "cdh", "hdh", "dirr", "difr", "ghi", "snow", "sh", "k_t", "k_d",
        )
        cal_kw = ("hour", "hod", "dow", "doy", "week", "holiday", "bridge", "month", "cal", "day")
        n_lead = 0
        for name in e_names:
            is_weather = (name in ("t", "w", "rh", "wg", "sh")) or any(k in name for k in weather_kw)
            is_cal = any(k in name for k in cal_kw)
            if is_cal and not is_weather:
                n_lead += 1
            else:
                break
        if n_lead > 0:
            return n_lead
    # Default FeederBW schema: 8 calendar channels (hour sin/cos, dow sin/cos, doy sin/cos, is_weekend, is_holiday)
    return min(8, c_e)


def infer_temp_idx_in_e(bundle: Dict[str, Any], e_cal_dim: int) -> int:
    """Locate ambient temperature channel index inside E_feats (for +TempDerate ablation & SHAP)."""
    if "temp_idx" in bundle:
        ti = _to_scalar_int(bundle["temp_idx"], -1)
        if 0 <= ti < int(bundle["E_feats"].shape[-1]):
            return ti
    e_names = [s.lower() for s in _to_str_list(bundle.get("e_feat_names"))]
    for i, name in enumerate(e_names):
        if name in ("t", "t_std", "temp", "temperature", "air_temperature_c", "t_c") or (
            ("temp" in name or name.startswith("t_")) and "ema" not in name
        ):
            return i
    c_e = int(bundle["E_feats"].shape[-1])
    return min(e_cal_dim, max(0, c_e - 1))


def infer_holiday_idx_in_e(bundle: Dict[str, Any], e_cal_dim: int) -> Optional[int]:
    """Locate binary is_holiday channel index inside E_feats."""
    e_names = [s.lower() for s in _to_str_list(bundle.get("e_feat_names"))]
    for i, name in enumerate(e_names):
        if "holiday" in name:
            return i
    if e_cal_dim >= 8:
        return e_cal_dim - 1
    return None


def load_npz_bundle(npz_path: str) -> Dict[str, Any]:
    """Load and normalize standardized DeSolar-DAG .npz bundle and check its schema."""
    raw = np.load(npz_path, allow_pickle=False)
    b: Dict[str, Any] = {k: raw[k] for k in raw.files}

    # Normalize essential array dtypes & shapes
    b["y_filled_kW"] = np.asarray(b["y_filled_kW"], dtype=np.float32)
    b["y_kW"] = np.asarray(b["y_kW"], dtype=np.float32) if "y_kW" in b else b["y_filled_kW"].copy()
    if b["y_filled_kW"].ndim == 1:
        b["y_filled_kW"] = b["y_filled_kW"][:, None]
        b["y_kW"] = b["y_kW"][:, None]
    T, N = b["y_filled_kW"].shape

    if "obs_mask" in b:
        b["obs_mask"] = np.asarray(b["obs_mask"], dtype=bool)
        if b["obs_mask"].ndim == 1:
            b["obs_mask"] = b["obs_mask"][:, None]
    else:
        b["obs_mask"] = np.isfinite(b["y_kW"])

    # Replace any NaN in y_kW with y_filled_kW ONLY for safe arithmetic (obs_mask prevents scoring!)
    b["y_eval_kW"] = np.where(b["obs_mask"] & np.isfinite(b["y_kW"]), b["y_kW"], b["y_filled_kW"]).astype(np.float32)
    # Guard y_filled_kW against stray NaN/Inf
    if not np.isfinite(b["y_filled_kW"]).all():
        b["y_filled_kW"] = np.nan_to_num(b["y_filled_kW"], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    b["S_feats"] = np.nan_to_num(np.asarray(b["S_feats"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    b["E_feats"] = np.nan_to_num(np.asarray(b["E_feats"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    b["split_bounds"] = [int(x) for x in np.asarray(b["split_bounds"]).reshape(-1).tolist()]
    assert len(b["split_bounds"]) == 3, f"split_bounds must be [n_train, n_val, T], got {b['split_bounds']}"

    if "seen_feeder_idx" in b:
        b["seen_feeder_idx"] = np.asarray(b["seen_feeder_idx"], dtype=np.int64).reshape(-1)
    else:
        b["seen_feeder_idx"] = np.arange(N, dtype=np.int64)
    if "unseen_feeder_idx" in b:
        b["unseen_feeder_idx"] = np.asarray(b["unseen_feeder_idx"], dtype=np.int64).reshape(-1)
    else:
        b["unseen_feeder_idx"] = np.array([], dtype=np.int64)

    # Zero-leakage fallback s_0 / train_iqr: strictly Seen-Substations x Train split where obs_mask == True
    n_tr_b = max(1, min(int(b["split_bounds"][0]), T))
    seen_b = b["seen_feeder_idx"] if len(b["seen_feeder_idx"]) > 0 else np.arange(N, dtype=np.int64)
    tr_obs_m = b["obs_mask"][:n_tr_b, seen_b]
    y_tr_only = b["y_eval_kW"][:n_tr_b, seen_b][tr_obs_m] if tr_obs_m.any() else b["y_filled_kW"][:n_tr_b, seen_b].reshape(-1)
    b["s_0"] = _to_scalar_float(b.get("s_0"), default=float(np.sqrt(np.mean(y_tr_only ** 2) + 1e-6)))
    b["train_iqr"] = _to_scalar_float(
        b.get("train_iqr"),
        default=float(max(1e-4, np.percentile(y_tr_only, 75) - np.percentile(y_tr_only, 25))),
    )

    # Preserve canonical 0-indexed archetype_id (0=C1_PureLoad..3=C4_HighVol);
    # only shift if explicitly 1-indexed containing value 4 (never shift all-PV [1, 2] cohorts!).
    if "archetype_id" in b and np.asarray(b["archetype_id"]).size == N:
        arch = np.asarray(b["archetype_id"], dtype=np.int64).reshape(-1)
        if arch.size > 0 and arch.max() == 4 and arch.min() >= 1:
            arch = arch - 1
        b["archetype_id"] = arch
    else:
        b["archetype_id"] = np.full(N, -1, dtype=np.int64)

    if "feeder_ids" in b and len(b["feeder_ids"]) == N:
        b["feeder_ids"] = _to_str_list(b["feeder_ids"])
    else:
        b["feeder_ids"] = [f"feeder_{i:03d}" for i in range(N)]

    # Infer step_minutes & daily period
    if "step_minutes" in b:
        step_min = _to_scalar_int(b["step_minutes"], 60)
    else:
        stem = Path(npz_path).stem.lower()
        step_min = 15 if ("15m" in stem or "15min" in stem) else 60
    b["step_minutes"] = step_min
    b["period"] = max(1, 1440 // step_min)
    b["e_cal_dim"] = infer_e_cal_dim(b)
    b["temp_idx"] = infer_temp_idx_in_e(b, b["e_cal_dim"])
    b["holiday_idx"] = infer_holiday_idx_in_e(b, b["e_cal_dim"])

    # Normalize optional ground-truth disaggregation arrays (POST-HOC TEST ONLY!)
    for k in ("true_load_kW", "true_pv_kW"):
        if k in b and b[k] is not None and np.asarray(b[k]).size > 0:
            arr = np.asarray(b[k], dtype=np.float32)
            if arr.ndim == 1:
                arr = arr[:, None]
            b[k] = arr
        else:
            b[k] = None

    return b


# ---------------------------------------------------------------------------
# Protocol C Symmetric Masking & Protocol B Perturbation Generators
# ---------------------------------------------------------------------------
def apply_protocol_c_mask_torch(
    s_fut: torch.Tensor,
    e_fut: torch.Tensor,
    e_cal_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Strictly zero ALL future weather channels in Protocol C (Zero-Future-Weather):
      - S_fut: zeroes DirR(0), DifR(1), GHI(2), k_t(4), k_d(5), SH(9), has_snow(10);
               retains ONLY deterministic astronomy G_cs(3), sin_el(6), sin_az(7), cos_az(8), m_sun(11).
      - E_fut: retains ONLY deterministic local calendar [:e_cal_dim];
               zeroes ALL future thermal/weather channels [e_cal_dim:].
    """
    s_masked = s_fut.clone()
    s_masked[..., list(S_WEATHER_IDX)] = 0.0
    e_masked = e_fut.clone()
    if e_cal_dim < e_masked.shape[-1]:
        e_masked[..., e_cal_dim:] = 0.0
    return s_masked, e_masked


def apply_protocol_c_mask_numpy(
    s_fut: np.ndarray,
    e_fut: np.ndarray,
    e_cal_dim: int,
) -> Tuple[np.ndarray, np.ndarray]:
    s_masked = s_fut.copy()
    s_masked[..., list(S_WEATHER_IDX)] = 0.0
    e_masked = e_fut.copy()
    if e_cal_dim < e_masked.shape[-1]:
        e_masked[..., e_cal_dim:] = 0.0
    return s_masked, e_masked


def make_protocol_b_ar1_solar(
    s_feats: np.ndarray,
    sigma_rad: float = 0.30,
    rho: float = 0.70,
    seed: int = 42,
) -> np.ndarray:
    """
    Protocol B Tier B1: Temporally correlated AR(1) multiplicative radiation error
    applied to future NWP radiation channels with exact nighttime zero preservation.
    Works on both [T, 12] and [T, N, 12].
    """
    rng = np.random.default_rng(seed)
    sf = s_feats.astype(np.float32, copy=True)
    T = sf.shape[0]
    shape_tail = sf.shape[1:-1]  # () or (N,)
    eps = np.zeros((T,) + shape_tail, dtype=np.float32)
    innov_scale = math.sqrt(max(1e-6, 1.0 - rho * rho)) * sigma_rad
    eps[0] = rng.normal(0.0, sigma_rad, size=shape_tail).astype(np.float32)
    for t in range(1, T):
        eps[t] = rho * eps[t - 1] + rng.normal(0.0, innov_scale, size=shape_tail).astype(np.float32)

    m_sun = (sf[..., 11] > 0.5).astype(np.float32)
    G_cs = np.maximum(sf[..., 3], 0.0)
    dir_p = np.clip(np.maximum(sf[..., 0], 0.0) * (1.0 + eps), 0.0, 1.15 * G_cs) * m_sun
    dif_p = np.clip(np.maximum(sf[..., 1], 0.0) * (1.0 + 0.5 * eps), 0.0, 0.65 * G_cs) * m_sun
    ghi_p = dir_p + dif_p
    kt_p = np.clip(ghi_p / (G_cs + 0.05), 0.0, 1.2) * m_sun
    kd_p = np.clip(dif_p / (ghi_p + 0.02), 0.0, 1.0) * m_sun

    sf[..., 0] = dir_p
    sf[..., 1] = dif_p
    sf[..., 2] = ghi_p
    sf[..., 4] = kt_p
    sf[..., 5] = kd_p
    return sf


def make_protocol_b_timing_shift_solar(
    s_feats: np.ndarray,
    shift_steps: int,
) -> np.ndarray:
    """
    Protocol B Tier B2: Cloud-arrival timing shift (delta_tau in {-2h, -1h, +1h, +2h}).
    Preserves deterministic astronomy (G_cs, sin_el, sin_az, cos_az, m_sun) and snow (SH),
    shifts clearness index k_t(t) and diffuse fraction k_d(t) by `shift_steps`, and
    reconstructs physically consistent GHI, DirR, DifR.
    """
    sf = s_feats.astype(np.float32, copy=True)
    T = sf.shape[0]
    src_idx = np.clip(np.arange(T) + int(shift_steps), 0, T - 1)

    kt_shift = np.clip(sf[src_idx, ..., 4], 0.0, 1.2)
    kd_shift = np.clip(sf[src_idx, ..., 5], 0.0, 1.0)
    G_cs = np.maximum(sf[..., 3], 0.0)
    m_sun = (sf[..., 11] > 0.5).astype(np.float32)

    ghi_p = kt_shift * G_cs * m_sun
    dif_p = ghi_p * kd_shift
    dir_p = ghi_p - dif_p

    sf[..., 0] = dir_p
    sf[..., 1] = dif_p
    sf[..., 2] = ghi_p
    sf[..., 4] = kt_shift * m_sun
    sf[..., 5] = kd_shift * m_sun
    return sf


def make_protocol_b_flip_miss_solar(
    s_feats: np.ndarray,
    s2c_day_mask: np.ndarray,
    period: int = 24,
) -> np.ndarray:
    """
    Protocol B Tier B3: Extreme Flip-Day Forecast Miss.
    On S2C Flip Days, replaces target day's cloudy k_t & k_d with yesterday's sunny
    k_t(t - period) & k_d(t - period), keeping deterministic G_cs(t) & m_sun(t) exact.
    """
    sf = s_feats.astype(np.float32, copy=True)
    T = sf.shape[0]
    prev_idx = np.clip(np.arange(T) - period, 0, T - 1)
    kt_prev = sf[prev_idx, ..., 4]
    kd_prev = sf[prev_idx, ..., 5]

    # Align s2c_day_mask ([T, N] or [T]) with sf leading dims
    mask = s2c_day_mask.astype(bool)
    if sf.ndim == 2 and mask.ndim == 2:
        mask = mask[:, 0]
    elif sf.ndim == 3 and mask.ndim == 1:
        mask = mask[:, None]

    kt_new = np.where(mask, kt_prev, sf[..., 4])
    kd_new = np.where(mask, kd_prev, sf[..., 5])
    G_cs = np.maximum(sf[..., 3], 0.0)
    m_sun = (sf[..., 11] > 0.5).astype(np.float32)

    ghi_p = kt_new * G_cs * m_sun
    dif_p = ghi_p * kd_new
    dir_p = ghi_p - dif_p

    sf[..., 0] = dir_p
    sf[..., 1] = dif_p
    sf[..., 2] = ghi_p
    sf[..., 4] = kt_new * m_sun
    sf[..., 5] = kd_new * m_sun
    return sf


# ---------------------------------------------------------------------------
# Identify weather regimes from covariates
# ---------------------------------------------------------------------------
def _extract_utc_dates(timestamps_utc: Any, T: int, step_minutes: int) -> Optional[np.ndarray]:
    """Convert timestamps_utc (ISO strings, datetime64, or epoch seconds) to YYYY-MM-DD strings."""
    if timestamps_utc is None:
        return None
    arr = np.asarray(timestamps_utc)
    if arr.shape[0] != T:
        return None
    try:
        if np.issubdtype(arr.dtype, np.datetime64):
            return arr.astype("datetime64[D]").astype(str)
        if np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating):
            dt = arr.astype("int64").astype("datetime64[s]")
            return dt.astype("datetime64[D]").astype(str)
        s_list = _to_str_list(arr)
        return np.array([s[:10] for s in s_list])
    except Exception:
        return None


def compute_pure_weather_regime_masks(bundle: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """
    Compute step-level boolean regime masks [T, N] strictly from weather/astronomy/calendar
    without reading target net load:
      - `s2c_midday`: midday (09:00-15:00 local / high-sun) steps on Sunny-to-Cloudy Flip Days
      - `s2c_allday`: all steps on S2C Flip Days (used for Protocol B Tier B3)
      - `c2s_midday`: midday steps on Cloudy-to-Sunny Flip Days
      - `snow`:       steps where roof snow depth SH > 0.01 m (S_feats[..., 10] > 0.5)
      - `hol_dst`:    steps on regional holidays OR EU DST transition dates
    """
    S = bundle["S_feats"]
    E = bundle["E_feats"]
    T, N = bundle["y_filled_kW"].shape
    period = int(bundle["period"])
    step_minutes = int(bundle["step_minutes"])

    # Determine local hour-of-day in [0, 24) from E_feats hour_sin(0), hour_cos(1) if present
    e_2d = E[:, 0, :] if E.ndim == 3 else E
    if e_2d.shape[-1] >= 2:
        ang = np.arctan2(e_2d[:, 0], e_2d[:, 1])  # [-pi, pi]
        local_hour = ((ang % (2.0 * np.pi)) / (2.0 * np.pi) * 24.0).astype(np.float32)
    else:
        local_hour = ((np.arange(T) % period) * (step_minutes / 60.0)).astype(np.float32)

    midday_10_14 = (local_hour >= 9.75) & (local_hour <= 14.25)
    midday_09_15 = (local_hour >= 8.75) & (local_hour <= 15.25)

    # Extract k_t [T, N], m_sun [T, N], and snow [T, N]
    if S.ndim == 3:
        kt_all = S[:, :, 4]
        msun_all = S[:, :, 11] > 0.5
        snow_mask = S[:, :, 10] > 0.5
    else:
        kt_all = np.broadcast_to(S[:, 4:5], (T, N))
        msun_all = np.broadcast_to((S[:, 11:12] > 0.5), (T, N))
        snow_mask = np.broadcast_to((S[:, 10:11] > 0.5), (T, N)).copy()

    if "is_snow_step" in bundle and np.asarray(bundle["is_snow_step"]).shape[:1] == (T,):
        sm = np.asarray(bundle["is_snow_step"], dtype=bool)
        snow_mask = sm if sm.ndim == 2 else np.broadcast_to(sm[:, None], (T, N)).copy()

    if "is_midday_local" in bundle and np.asarray(bundle["is_midday_local"]).shape == (T,):
        midday_local_1d = np.asarray(bundle["is_midday_local"], dtype=bool)
    else:
        midday_local_1d = midday_09_15

    # Prefer exact pre-computed pure-weather flip masks from download_and_prepare.py (#32)
    if (
        "is_s2c_flip_day" in bundle
        and "is_c2s_flip_day" in bundle
        and np.asarray(bundle["is_s2c_flip_day"]).shape[:1] == (T,)
    ):
        s2c_raw = np.asarray(bundle["is_s2c_flip_day"], dtype=bool)
        c2s_raw = np.asarray(bundle["is_c2s_flip_day"], dtype=bool)
        s2c_allday = s2c_raw if s2c_raw.ndim == 2 else np.broadcast_to(s2c_raw[:, None], (T, N)).copy()
        c2s_allday = c2s_raw if c2s_raw.ndim == 2 else np.broadcast_to(c2s_raw[:, None], (T, N)).copy()
    else:
        # Daily midday mean k_t per feeder
        n_days = T // period
        s2c_allday = np.zeros((T, N), dtype=bool)
        c2s_allday = np.zeros((T, N), dtype=bool)
        if n_days >= 2:
            T_use = n_days * period
            kt_d = kt_all[:T_use].reshape(n_days, period, N)
            ms_d = msun_all[:T_use].reshape(n_days, period, N)
            mid_d = midday_10_14[:T_use].reshape(n_days, period, 1)
            valid_mid = ms_d & mid_d

            if valid_mid.sum() < 10:
                valid_mid = ms_d

            denom = np.maximum(valid_mid.sum(axis=1), 1).astype(np.float32)
            kt_mid_day = (kt_d * valid_mid).sum(axis=1) / denom  # [n_days, N]
            has_day = valid_mid.sum(axis=1) >= 1

            prev_kt = kt_mid_day[:-1]
            curr_kt = kt_mid_day[1:]
            valid_pair = has_day[:-1] & has_day[1:]

            s2c_d = np.zeros((n_days, N), dtype=bool)
            c2s_d = np.zeros((n_days, N), dtype=bool)
            s2c_d[1:] = valid_pair & (prev_kt >= 0.65) & (curr_kt <= 0.35) & ((curr_kt - prev_kt) <= -0.35)
            c2s_d[1:] = valid_pair & (prev_kt <= 0.35) & (curr_kt >= 0.65) & ((curr_kt - prev_kt) >= 0.35)

            n_val = bundle["split_bounds"][1]
            test_d0 = min(n_days - 1, n_val // period)
            if int(s2c_d[test_d0:].sum()) == 0:
                s2c_d[1:] = valid_pair & (prev_kt >= 0.58) & (curr_kt <= 0.42) & ((curr_kt - prev_kt) <= -0.22)
            if int(c2s_d[test_d0:].sum()) == 0:
                c2s_d[1:] = valid_pair & (prev_kt <= 0.42) & (curr_kt >= 0.58) & ((curr_kt - prev_kt) >= 0.22)

            s2c_allday[:T_use] = np.repeat(s2c_d, period, axis=0)
            c2s_allday[:T_use] = np.repeat(c2s_d, period, axis=0)

    mid_eval = midday_local_1d[:, None] & msun_all
    if mid_eval.sum() < 10:
        mid_eval = msun_all
    s2c_midday = s2c_allday & mid_eval
    c2s_midday = c2s_allday & mid_eval

    # Holiday + DST mask
    hol_mask_1d = np.zeros(T, dtype=bool)
    hol_idx = bundle.get("holiday_idx")
    if hol_idx is not None and hol_idx < e_2d.shape[-1]:
        hol_mask_1d |= (e_2d[:, hol_idx] > 0.5)
    if "is_holiday" in bundle and np.asarray(bundle["is_holiday"]).shape[0] == T:
        hol_mask_1d |= (np.asarray(bundle["is_holiday"]) > 0.5)
    if "is_dst_day" in bundle and np.asarray(bundle["is_dst_day"]).shape[0] == T:
        hol_mask_1d |= (np.asarray(bundle["is_dst_day"]) > 0.5)
    else:
        utc_dates = _extract_utc_dates(bundle.get("timestamps_utc"), T, step_minutes)
        if utc_dates is not None:
            hol_mask_1d |= np.isin(utc_dates, list(EU_DST_DATES))
    hol_dst_mask = np.broadcast_to(hol_mask_1d[:, None], (T, N)).copy()

    return {
        "s2c_midday": s2c_midday,
        "s2c_allday": s2c_allday,
        "c2s_midday": c2s_midday,
        "snow": snow_mask.astype(bool),
        "hol_dst": hol_dst_mask,
        "m_sun": msun_all.astype(bool),
    }


# ---------------------------------------------------------------------------
# Fast Zero-Copy GPU Feeder-Window Batcher (Strict Disjoint Target Windows)
# ---------------------------------------------------------------------------
def build_valid_window_pairs(
    obs_mask: np.ndarray,       # [T, N] bool
    feeder_indices: np.ndarray, # [N_sub] int64
    split: str,                 # "train" | "val" | "test"
    split_bounds: Sequence[int],
    seq_len: int,
    pred_len: int,
    stride: int,
    min_obs_frac: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Deterministically enumerate valid (feeder_idx, origin_t) pairs for ALL 11 models.
    `origin_t` is the FIRST target timestamp:
      - History: [origin_t - seq_len, origin_t)
      - Target:  [origin_t, origin_t + pred_len)
    Zero Target-Window Overlap Proof:
      - train: seq_len <= origin_t <= n_train - pred_len  (both hist & target inside [0, n_train))
      - val:   max(seq_len, n_train) <= origin_t <= n_val - pred_len  (target strictly inside [n_train, n_val))
      - test:  max(seq_len, n_val)   <= origin_t <= T - pred_len      (target strictly inside [n_val, T))
    Filter: target window must contain >= min_obs_frac observed points (Section 3.2 Step 1).
    Returns: (f_arr [M], t_arr [M], unique_origins [N_t])
    """
    n_train, n_val, T = int(split_bounds[0]), int(split_bounds[1]), int(split_bounds[2])
    if split == "train":
        t_first = seq_len
        t_last = n_train - pred_len
    elif split == "val":
        t_first = max(seq_len, n_train)
        t_last = n_val - pred_len
    elif split == "test":
        t_first = max(seq_len, n_val)
        t_last = T - pred_len
    else:
        raise ValueError(f"Unknown split: {split}")

    if t_last < t_first or len(feeder_indices) == 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    origins = np.arange(t_first, t_last + 1, max(1, int(stride)), dtype=np.int64)
    # Vectorized future obs_mask sum using prefix sums along time axis (O(T*N) -> <2 ms!)
    cs = np.zeros((T + 1, obs_mask.shape[1]), dtype=np.int32)
    cs[1:] = np.cumsum(obs_mask.astype(np.int32), axis=0)
    obs_counts = cs[origins[:, None] + pred_len, feeder_indices[None, :]] - cs[origins[:, None], feeder_indices[None, :]]
    min_needed = max(1, int(math.ceil(min_obs_frac * pred_len)))
    valid_grid = obs_counts >= min_needed  # [len(origins), len(feeder_indices)]

    # Order by (origin_idx, feeder_pos) for chronological evaluation clarity
    oi, fi_pos = np.where(valid_grid)
    t_arr = origins[oi].astype(np.int64)
    f_arr = feeder_indices[fi_pos].astype(np.int64)
    return f_arr, t_arr, origins


class GPUFeederWindowBatcher:
    """
    Memory-efficient GPU-resident (or pinned-CPU fallback if base arrays > 2.8 GB)
    on-the-fly sliding-window batcher for [T, N] multi-feeder bundles.
    Never exposes `true_load_kW` or `true_pv_kW`.
    Supports optional `s_fut_override` for Protocol B inference without copying base arrays.
    """

    def __init__(
        self,
        y_scaled_t: torch.Tensor,    # [T, N] float32 on device (or CPU)
        obs_mask_t: torch.Tensor,    # [T, N] float32 (1.0 or 0.0)
        s_feats_t: torch.Tensor,     # [T, N, C_S] or [T, C_S] float32
        e_feats_t: torch.Tensor,     # [T, N, C_E] or [T, C_E] float32
        f_arr: np.ndarray,           # [M] int64
        t_arr: np.ndarray,           # [M] int64
        seq_len: int,
        pred_len: int,
        batch_size: int,
        shuffle: bool = False,
        protocol: str = "A",
        e_cal_dim: int = 8,
        device: Union[str, torch.device] = "cuda",
        s_fut_override_t: Optional[torch.Tensor] = None,
    ):
        self.y_scaled = y_scaled_t
        self.obs_mask = obs_mask_t
        self.s_feats = s_feats_t
        self.s_fut_source = s_feats_t if s_fut_override_t is None else s_fut_override_t
        self.e_feats = e_feats_t
        self.s_is_3d = (s_feats_t.ndim == 3)
        self.e_is_3d = (e_feats_t.ndim == 3)

        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.protocol = str(protocol).upper()
        self.e_cal_dim = int(e_cal_dim)
        self.device = torch.device(device)
        self.storage_device = y_scaled_t.device

        self.f_idx = torch.from_numpy(f_arr.astype(np.int64)).to(self.storage_device)
        self.t_idx = torch.from_numpy(t_arr.astype(np.int64)).to(self.storage_device)
        self.n_samples = int(len(f_arr))

        self.hist_offsets = torch.arange(-self.seq_len, 0, dtype=torch.long, device=self.storage_device)
        self.fut_offsets = torch.arange(0, self.pred_len, dtype=torch.long, device=self.storage_device)

    def __len__(self) -> int:
        return (self.n_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if self.n_samples == 0:
            return
        if self.shuffle:
            perm = torch.randperm(self.n_samples, device=self.storage_device)
            f_all = self.f_idx[perm]
            t_all = self.t_idx[perm]
        else:
            f_all = self.f_idx
            t_all = self.t_idx

        need_move = (self.storage_device != self.device)
        for st in range(0, self.n_samples, self.batch_size):
            ed = min(self.n_samples, st + self.batch_size)
            fb = f_all[st:ed]
            tb = t_all[st:ed]
            hist_t = tb.unsqueeze(1) + self.hist_offsets.unsqueeze(0)  # [B, L]
            fut_t = tb.unsqueeze(1) + self.fut_offsets.unsqueeze(0)    # [B, H]
            fb_col = fb.unsqueeze(1)                                   # [B, 1]

            y_h = self.y_scaled[hist_t, fb_col]
            y_f = self.y_scaled[fut_t, fb_col]
            m_h = self.obs_mask[hist_t, fb_col]
            m_f = self.obs_mask[fut_t, fb_col]

            if self.s_is_3d:
                s_h = self.s_feats[hist_t, fb_col]
                s_f = self.s_fut_source[fut_t, fb_col]
            else:
                s_h = self.s_feats[hist_t]
                s_f = self.s_fut_source[fut_t]

            if self.e_is_3d:
                e_h = self.e_feats[hist_t, fb_col]
                e_f = self.e_feats[fut_t, fb_col]
            else:
                e_h = self.e_feats[hist_t]
                e_f = self.e_feats[fut_t]

            if need_move:
                y_h = y_h.to(self.device, non_blocking=True)
                y_f = y_f.to(self.device, non_blocking=True)
                m_h = m_h.to(self.device, non_blocking=True)
                m_f = m_f.to(self.device, non_blocking=True)
                s_h = s_h.to(self.device, non_blocking=True)
                s_f = s_f.to(self.device, non_blocking=True)
                e_h = e_h.to(self.device, non_blocking=True)
                e_f = e_f.to(self.device, non_blocking=True)

            if self.protocol == "C":
                s_f, e_f = apply_protocol_c_mask_torch(s_f, e_f, self.e_cal_dim)

            yield y_h, s_h, s_f, e_h, e_f, y_f, m_h, m_f


def _prepare_storage_tensors(
    bundle: Dict[str, Any],
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Place base [T, N, C] tensors on GPU if total size <= 2.8 GB (else pinned CPU)."""
    y_scaled_np = (bundle["y_filled_kW"] / bundle["s_0"]).astype(np.float32)
    obs_np = bundle["obs_mask"].astype(np.float32)
    s_np = bundle["S_feats"].astype(np.float32)
    e_np = bundle["E_feats"].astype(np.float32)

    total_bytes = y_scaled_np.nbytes + obs_np.nbytes + s_np.nbytes + e_np.nbytes
    is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    max_gpu_bytes = int(3.2 * (1024 ** 3))
    if is_cuda:
        vram = torch.cuda.get_device_properties(0).total_memory
        max_gpu_bytes = int(min(max_gpu_bytes, 0.22 * vram))

    target_dev = torch.device(device) if (is_cuda and total_bytes <= max_gpu_bytes) else torch.device("cpu")
    y_t = torch.from_numpy(y_scaled_np).to(target_dev)
    m_t = torch.from_numpy(obs_np).to(target_dev)
    s_t = torch.from_numpy(s_np).to(target_dev)
    e_t = torch.from_numpy(e_np).to(target_dev)
    return y_t, m_t, s_t, e_t


# ---------------------------------------------------------------------------
# Adaptive Model Builder & Loss Caller (Clean Contract with models.py)
# ---------------------------------------------------------------------------
def _call_build_model(
    model_name: str,
    seq_len: int,
    pred_len: int,
    c_s: int,
    c_e: int,
    period: int,
    patch_len: int,
    e_cal_dim: int,
    temp_idx: int,
    d_model: int = 80,
) -> nn.Module:
    from models import build_model

    sig = inspect.signature(build_model)
    kwargs: Dict[str, Any] = {
        "model_name": model_name,
        "seq_len": seq_len,
        "pred_len": pred_len,
        "c_s": c_s,
        "c_e": c_e,
        "period": period,
        "patch_len": patch_len,
        "d_model": d_model,
    }
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    if has_var_kw or "e_cal_dim" in sig.parameters:
        kwargs["e_cal_dim"] = e_cal_dim
    if has_var_kw or "temp_idx" in sig.parameters:
        kwargs["temp_idx"] = temp_idx
    return build_model(**kwargs)


def _call_compute_loss(
    model: nn.Module,
    out: Dict[str, Any],
    y_fut: torch.Tensor,
    obs_fut: torch.Tensor,
    y_hist: torch.Tensor,
    obs_hist: torch.Tensor,
    s_hist: torch.Tensor,
    model_name: str,
) -> torch.Tensor:
    from models import compute_model_loss

    sig = inspect.signature(compute_model_loss)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    kwargs: Dict[str, Any] = {}
    if "out" in params:
        kwargs["out"] = out
    if "y_fut" in params:
        kwargs["y_fut"] = y_fut
    if "obs_fut" in params:
        kwargs["obs_fut"] = obs_fut
    if "y_hist" in params or has_var_kw:
        kwargs["y_hist"] = y_hist
    if "obs_hist" in params or has_var_kw:
        kwargs["obs_hist"] = obs_hist
    if "s_hist" in params or has_var_kw:
        kwargs["s_hist"] = s_hist
    if "model" in params:
        kwargs["model"] = model
    if "model_name" in params:
        kwargs["model_name"] = model_name

    # Leave lam_t / lam_c / lam_nonneg / lam_decorr as None so compute_model_loss
    # auto-reads each model/ablation's exact canonical weights from out["aux_losses"].
    loss_res = compute_model_loss(**kwargs)
    if isinstance(loss_res, dict):
        return loss_res.get("total", next(iter(loss_res.values())))
    return loss_res


def _call_model_forward(
    model: nn.Module,
    y_h: torch.Tensor,
    s_h: torch.Tensor,
    s_f: torch.Tensor,
    e_h: torch.Tensor,
    e_f: torch.Tensor,
    obs_h: torch.Tensor,
    protocol: str,
) -> Dict[str, Any]:
    out = model(y_h, s_h, s_f, e_h, e_f, obs_hist=obs_h, protocol=protocol)
    if isinstance(out, dict):
        return out
    return {
        "y_hat": out,
        "l_hat_fut": None,
        "p_hat_fut": None,
        "l_hat_hist": None,
        "p_hat_hist": None,
        "kappa_hat": None,
        "gamma_pv": None,
        "aux_losses": {},
    }


# ---------------------------------------------------------------------------
# Zero-Crossing-Safe Metrics, Regime Slicing, Disaggregation & Oracle Stats
# ---------------------------------------------------------------------------
def pearson_r_and_r2(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.size < 2:
        return float("nan"), float("nan")
    yt_c = yt - yt.mean()
    yp_c = yp - yp.mean()
    var_t = float((yt_c * yt_c).sum())
    var_p = float((yp_c * yp_c).sum())
    if var_t <= 1e-12:
        return float("nan"), float("nan")
    r = float((yt_c * yp_c).sum() / (math.sqrt(var_t * max(var_p, 1e-12)) + 1e-12)) if var_p > 1e-12 else 0.0
    r2 = 1.0 - float(((yt - yp) ** 2).sum()) / (var_t + 1e-12)
    return r, r2


def _safe_round(val: float, ndigits: int = 4) -> Optional[float]:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), ndigits)


def evaluate_predictions_on_split(
    y_hat_kW: np.ndarray,             # [M, H] float32 in physical kW
    bundle: Dict[str, Any],
    regime_masks: Dict[str, np.ndarray],
    f_arr: np.ndarray,                # [M] int64 feeder indices
    t_arr: np.ndarray,                # [M] int64 origin timestamps
    origins: np.ndarray,              # [N_origins] unique chronological origins
    pred_len: int,
    l_hat_kW: Optional[np.ndarray] = None,     # [M, H] or None
    p_hat_kW: Optional[np.ndarray] = None,     # [M, H] or None
    kappa_kW: Optional[np.ndarray] = None,     # [M] or None
    gamma_pv: Optional[np.ndarray] = None,     # [M] or None
    is_unseen_split: bool = False,
) -> Tuple[Dict[str, Any], np.ndarray, Dict[str, Dict[str, Any]]]:
    """
    Compute zero-crossing-safe metrics strictly on `obs_mask == 1` in physical kW:
      - Overall: MAE, RMSE, WAPE_pct, NMAE (ZERO raw MAPE!)
      - Regime slices: Flip_MAE_S2C, Flip_RMSE_S2C, Flip_MAE_C2S, Snow_MAE, Holiday_DST_MAE
      - Per-archetype C1-C4 MAE: MAE_C1_PureLoad .. MAE_C4_HighVol
      - Blind Disaggregation metrics (when true_load_kW / true_pv_kW exist and l_hat/p_hat provided):
        r_l, R2_l, MAE_l, r_p, R2_p, MAE_p, r_p_day, R2_p_day, Pure_FalsePV_pct, Night_PV_max
      - Chronological per-origin observed MAE vector `err_per_origin` [N_valid_origins] for HLN-DM
      - Per-feeder inferred physical `kappa_kw` & `gamma_pv` for post-hoc `feeder_metadata` Oracle audit
    """
    M, H = y_hat_kW.shape
    assert H == pred_len and M == len(f_arr)
    if M == 0:
        return {}, np.array([], dtype=np.float32), {}

    y_eval_src = bundle["y_eval_kW"]
    obs_src = bundle["obs_mask"]
    arch_all = bundle["archetype_id"]
    feeder_ids = bundle["feeder_ids"]
    train_iqr = float(bundle["train_iqr"])
    true_load_src = bundle.get("true_load_kW")
    true_pv_src = bundle.get("true_pv_kW")

    fut_offsets = np.arange(H, dtype=np.int64)[None, :]  # [1, H]
    origin_to_pos = {int(t): idx for idx, t in enumerate(origins.tolist())}
    origin_abs_sum = np.zeros(len(origins), dtype=np.float64)
    origin_obs_cnt = np.zeros(len(origins), dtype=np.float64)

    # Accumulators (stream in chunks of 4096 windows to keep host RAM tiny even on 15-min!)
    sum_abs = 0.0
    sum_sq = 0.0
    sum_y_abs = 0.0
    cnt_all = 0

    slice_abs = {"s2c": 0.0, "s2c_sq": 0.0, "c2s": 0.0, "snow": 0.0, "hol_dst": 0.0}
    slice_cnt = {"s2c": 0, "c2s": 0, "snow": 0, "hol_dst": 0}
    arch_abs = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
    arch_cnt = {0: 0, 1: 0, 2: 0, 3: 0}

    # Pure-load false PV & nighttime max PV (works even WITHOUT ground-truth PV labels on FeederBW!)
    pure_fpv_num = 0.0
    pure_fpv_den = 0.0
    pure_fpv_cnt = 0
    night_pv_max = 0.0
    has_night_obs = False

    # Disaggregation streaming buffers (only populated when true_load_kW & true_pv_kW exist!)
    has_gt_disagg = (
        true_load_src is not None
        and true_pv_src is not None
        and l_hat_kW is not None
        and p_hat_kW is not None
    )
    gt_l_chunks, pr_l_chunks = [], []
    gt_p_chunks, pr_p_chunks = [], []
    gt_p_day_chunks, pr_p_day_chunks = [], []

    # Per-feeder MAE, kappa & blind disaggregation accumulators
    uniq_f = np.unique(f_arr)
    f_to_pos = {int(f): i for i, f in enumerate(uniq_f.tolist())}
    f_abs_sum = np.zeros(len(uniq_f), dtype=np.float64)
    f_obs_cnt = np.zeros(len(uniq_f), dtype=np.float64)
    f_kappa_sum = np.zeros(len(uniq_f), dtype=np.float64)
    f_gamma_sum = np.zeros(len(uniq_f), dtype=np.float64)
    f_win_cnt = np.zeros(len(uniq_f), dtype=np.int64)
    pf_gt_l: List[List[np.ndarray]] = [[] for _ in range(len(uniq_f))]
    pf_pr_l: List[List[np.ndarray]] = [[] for _ in range(len(uniq_f))]
    pf_gt_p: List[List[np.ndarray]] = [[] for _ in range(len(uniq_f))]
    pf_pr_p: List[List[np.ndarray]] = [[] for _ in range(len(uniq_f))]
    pf_gt_p_day: List[List[np.ndarray]] = [[] for _ in range(len(uniq_f))]
    pf_pr_p_day: List[List[np.ndarray]] = [[] for _ in range(len(uniq_f))]

    # Identify ground-truth pure-load feeders if true_pv_kW exists
    gt_pure_feeder = None
    if true_pv_src is not None:
        gt_pure_feeder = (np.nanmax(np.abs(true_pv_src), axis=0) < 1e-3)

    chunk_sz = 4096
    for st in range(0, M, chunk_sz):
        ed = min(M, st + chunk_sz)
        fb = f_arr[st:ed]
        tb = t_arr[st:ed]
        fut_t = tb[:, None] + fut_offsets  # [B, H]
        fb_col = fb[:, None]               # [B, 1]

        yt = y_eval_src[fut_t, fb_col].astype(np.float64)
        yp = y_hat_kW[st:ed].astype(np.float64)
        mk = obs_src[fut_t, fb_col].astype(bool)

        err = np.abs(yp - yt)
        err_m = np.where(mk, err, 0.0)
        sq_m = np.where(mk, (yp - yt) ** 2, 0.0)
        yabs_m = np.where(mk, np.abs(yt), 0.0)

        sum_abs += float(err_m.sum())
        sum_sq += float(sq_m.sum())
        sum_y_abs += float(yabs_m.sum())
        cnt_all += int(mk.sum())

        # Per-origin chronological error aggregation (for HLN-DM)
        win_abs = err_m.sum(axis=1)
        win_cnt = mk.sum(axis=1).astype(np.float64)
        o_pos = np.array([origin_to_pos[int(t)] for t in tb], dtype=np.int64)
        np.add.at(origin_abs_sum, o_pos, win_abs)
        np.add.at(origin_obs_cnt, o_pos, win_cnt)

        # Per-feeder stats
        fp = np.array([f_to_pos[int(f)] for f in fb], dtype=np.int64)
        np.add.at(f_abs_sum, fp, win_abs)
        np.add.at(f_obs_cnt, fp, win_cnt)
        np.add.at(f_win_cnt, fp, 1)
        if kappa_kW is not None:
            np.add.at(f_kappa_sum, fp, kappa_kW[st:ed].astype(np.float64))
        if gamma_pv is not None:
            np.add.at(f_gamma_sum, fp, gamma_pv[st:ed].astype(np.float64))

        # Regime slices (strictly masked by obs_mask == 1!)
        m_s2c = mk & regime_masks["s2c_midday"][fut_t, fb_col]
        if m_s2c.any():
            slice_abs["s2c"] += float(err[m_s2c].sum())
            slice_abs["s2c_sq"] += float(((yp[m_s2c] - yt[m_s2c]) ** 2).sum())
            slice_cnt["s2c"] += int(m_s2c.sum())

        m_c2s = mk & regime_masks["c2s_midday"][fut_t, fb_col]
        if m_c2s.any():
            slice_abs["c2s"] += float(err[m_c2s].sum())
            slice_cnt["c2s"] += int(m_c2s.sum())

        m_snow = mk & regime_masks["snow"][fut_t, fb_col]
        if m_snow.any():
            slice_abs["snow"] += float(err[m_snow].sum())
            slice_cnt["snow"] += int(m_snow.sum())

        m_hol = mk & regime_masks["hol_dst"][fut_t, fb_col]
        if m_hol.any():
            slice_abs["hol_dst"] += float(err[m_hol].sum())
            slice_cnt["hol_dst"] += int(m_hol.sum())

        # Per-archetype C1-C4
        fb_arch = arch_all[fb]
        for aid in (0, 1, 2, 3):
            sel = (fb_arch == aid)
            if sel.any():
                arch_abs[aid] += float(err_m[sel].sum())
                arch_cnt[aid] += int(mk[sel].sum())

        # Nighttime PV leakage & pure-load false PV
        if p_hat_kW is not None:
            pp = p_hat_kW[st:ed].astype(np.float64)
            m_sun_b = regime_masks["m_sun"][fut_t, fb_col]
            m_night = mk & (~m_sun_b)
            if m_night.any():
                has_night_obs = True
                night_pv_max = max(night_pv_max, float(np.max(np.abs(pp[m_night]))))

            if gt_pure_feeder is not None:
                is_pure_row = gt_pure_feeder[fb]
            else:
                is_pure_row = (fb_arch == 0)
            if is_pure_row.any():
                mk_p = mk[is_pure_row]
                if mk_p.any():
                    pure_fpv_num += float(np.abs(pp[is_pure_row][mk_p]).sum())
                    if true_load_src is not None:
                        lt_p = true_load_src[fut_t[is_pure_row], fb_col[is_pure_row]].astype(np.float64)
                        pure_fpv_den += float(np.abs(lt_p[mk_p]).sum())
                    else:
                        pure_fpv_den += float(np.abs(yt[is_pure_row][mk_p]).sum())
                    pure_fpv_cnt += int(mk_p.sum())

        # Ground-truth blind disaggregation (POST-HOC TEST ONLY — per-feeder & legacy pooled!)
        if has_gt_disagg:
            lt = true_load_src[fut_t, fb_col].astype(np.float64)
            pt = true_pv_src[fut_t, fb_col].astype(np.float64)
            lp = l_hat_kW[st:ed].astype(np.float64)
            pp = p_hat_kW[st:ed].astype(np.float64)
            mk_g = mk & np.isfinite(lt) & np.isfinite(pt)
            if mk_g.any():
                gt_l_chunks.append(lt[mk_g])
                pr_l_chunks.append(lp[mk_g])
                gt_p_chunks.append(pt[mk_g])
                pr_p_chunks.append(pp[mk_g])
                m_day_g = mk_g & regime_masks["m_sun"][fut_t, fb_col]
                if m_day_g.any():
                    gt_p_day_chunks.append(pt[m_day_g])
                    pr_p_day_chunks.append(pp[m_day_g])
                for pos_i in np.unique(fp).tolist():
                    sel_r = (fp == pos_i)
                    mk_f = mk_g[sel_r]
                    if mk_f.any():
                        pf_gt_l[pos_i].append(lt[sel_r][mk_f])
                        pf_pr_l[pos_i].append(lp[sel_r][mk_f])
                        pf_gt_p[pos_i].append(pt[sel_r][mk_f])
                        pf_pr_p[pos_i].append(pp[sel_r][mk_f])
                        mk_fd = m_day_g[sel_r]
                        if mk_fd.any():
                            pf_gt_p_day[pos_i].append(pt[sel_r][mk_fd])
                            pf_pr_p_day[pos_i].append(pp[sel_r][mk_fd])

    n_obs = max(1, cnt_all)
    mae = sum_abs / n_obs
    rmse = math.sqrt(sum_sq / n_obs)
    wape = 100.0 * sum_abs / (sum_y_abs + 1e-8)
    nmae = mae / (train_iqr + 1e-8)

    metrics: Dict[str, Any] = {
        "MAE": _safe_round(mae, 4),
        "RMSE": _safe_round(rmse, 4),
        "WAPE_pct": _safe_round(wape, 4),
        "NMAE": _safe_round(nmae, 5),
        "Flip_MAE_S2C": _safe_round(slice_abs["s2c"] / slice_cnt["s2c"], 4) if slice_cnt["s2c"] > 0 else None,
        "Flip_RMSE_S2C": _safe_round(math.sqrt(slice_abs["s2c_sq"] / slice_cnt["s2c"]), 4) if slice_cnt["s2c"] > 0 else None,
        "Flip_MAE_C2S": _safe_round(slice_abs["c2s"] / slice_cnt["c2s"], 4) if slice_cnt["c2s"] > 0 else None,
        "Snow_MAE": _safe_round(slice_abs["snow"] / slice_cnt["snow"], 4) if slice_cnt["snow"] > 0 else None,
        "Holiday_DST_MAE": _safe_round(slice_abs["hol_dst"] / slice_cnt["hol_dst"], 4) if slice_cnt["hol_dst"] > 0 else None,
        "n_obs_eval_cells": int(cnt_all),
        "n_s2c_cells": int(slice_cnt["s2c"]),
        "n_c2s_cells": int(slice_cnt["c2s"]),
        "n_snow_cells": int(slice_cnt["snow"]),
        "n_hol_dst_cells": int(slice_cnt["hol_dst"]),
    }

    for aid, aname in ARCHETYPE_NAMES.items():
        metrics[f"MAE_{aname}"] = _safe_round(arch_abs[aid] / arch_cnt[aid], 4) if arch_cnt[aid] > 0 else None

    if p_hat_kW is not None:
        metrics["Night_PV_max"] = _safe_round(night_pv_max, 6) if has_night_obs else None
        metrics["Pure_FalsePV_pct"] = (
            _safe_round(100.0 * pure_fpv_num / (pure_fpv_den + 1e-8), 4)
            if pure_fpv_cnt > 0 and pure_fpv_den > 1e-8
            else None
        )
    else:
        metrics["Night_PV_max"] = None
        metrics["Pure_FalsePV_pct"] = None

    pf_disagg_stats: Dict[int, Dict[str, Any]] = {}
    if has_gt_disagg and gt_l_chunks:
        # 1. Per-feeder blind disaggregation (eliminates between-feeder variance inflation!)
        per_vals: Dict[str, List[float]] = {
            "r_l": [], "R2_l": [], "MAE_l": [],
            "r_p": [], "R2_p": [], "MAE_p": [],
            "r_p_day": [], "R2_p_day": [],
        }
        for pos_i in range(len(uniq_f)):
            if not pf_gt_l[pos_i]:
                continue
            gl_f = np.concatenate(pf_gt_l[pos_i])
            pl_f = np.concatenate(pf_pr_l[pos_i])
            gp_f = np.concatenate(pf_gt_p[pos_i])
            pp_f = np.concatenate(pf_pr_p[pos_i])
            rl_f, r2l_f = pearson_r_and_r2(gl_f, pl_f)
            rp_f, r2p_f = pearson_r_and_r2(gp_f, pp_f)
            mael_f = float(np.mean(np.abs(gl_f - pl_f)))
            maep_f = float(np.mean(np.abs(gp_f - pp_f)))
            if pf_gt_p_day[pos_i]:
                rp_df, r2p_df = pearson_r_and_r2(
                    np.concatenate(pf_gt_p_day[pos_i]),
                    np.concatenate(pf_pr_p_day[pos_i]),
                )
            else:
                rp_df, r2p_df = float("nan"), float("nan")
            pf_disagg_stats[pos_i] = {
                "r_l": _safe_round(rl_f, 5),
                "R2_l": _safe_round(r2l_f, 5),
                "MAE_l": _safe_round(mael_f, 4),
                "r_p": _safe_round(rp_f, 5),
                "R2_p": _safe_round(r2p_f, 5),
                "MAE_p": _safe_round(maep_f, 4),
                "r_p_day": _safe_round(rp_df, 5),
                "R2_p_day": _safe_round(r2p_df, 5),
                "n_obs_disagg": int(gl_f.size),
            }
            for k_m, v_m in [
                ("r_l", rl_f), ("R2_l", r2l_f), ("MAE_l", mael_f),
                ("r_p", rp_f), ("R2_p", r2p_f), ("MAE_p", maep_f),
                ("r_p_day", rp_df), ("R2_p_day", r2p_df),
            ]:
                if math.isfinite(v_m):
                    per_vals[k_m].append(float(v_m))

        def _agg_stat(vals: List[float], fn, nd: int = 5) -> Optional[float]:
            if not vals:
                return None
            return _safe_round(float(fn(vals)), nd)

        # 2. Legacy pooled metrics (clearly suffixed `_pooled`, NOT canonical!)
        gt_l = np.concatenate(gt_l_chunks)
        pr_l = np.concatenate(pr_l_chunks)
        gt_p = np.concatenate(gt_p_chunks)
        pr_p = np.concatenate(pr_p_chunks)
        r_l_pool, r2_l_pool = pearson_r_and_r2(gt_l, pr_l)
        r_p_pool, r2_p_pool = pearson_r_and_r2(gt_p, pr_p)
        mae_l_pool = float(np.mean(np.abs(gt_l - pr_l)))
        mae_p_pool = float(np.mean(np.abs(gt_p - pr_p)))
        if gt_p_day_chunks:
            r_p_day_pool, r2_p_day_pool = pearson_r_and_r2(
                np.concatenate(gt_p_day_chunks), np.concatenate(pr_p_day_chunks)
            )
        else:
            r_p_day_pool, r2_p_day_pool = float("nan"), float("nan")

        metrics["disaggregation"] = {
            "aggregation": "per_feeder_mean",
            "n_disagg_feeders": int(len(pf_disagg_stats)),
            # Canonical Per-Feeder Mean
            "r_l": _agg_stat(per_vals["r_l"], np.mean, 5),
            "R2_l": _agg_stat(per_vals["R2_l"], np.mean, 5),
            "MAE_l": _agg_stat(per_vals["MAE_l"], np.mean, 4),
            "r_p": _agg_stat(per_vals["r_p"], np.mean, 5),
            "R2_p": _agg_stat(per_vals["R2_p"], np.mean, 5),
            "MAE_p": _agg_stat(per_vals["MAE_p"], np.mean, 4),
            "r_p_day": _agg_stat(per_vals["r_p_day"], np.mean, 5),
            "R2_p_day": _agg_stat(per_vals["R2_p_day"], np.mean, 5),
            # Per-Feeder Median & Std
            "r_l_median": _agg_stat(per_vals["r_l"], np.median, 5),
            "R2_l_median": _agg_stat(per_vals["R2_l"], np.median, 5),
            "MAE_l_median": _agg_stat(per_vals["MAE_l"], np.median, 4),
            "r_p_median": _agg_stat(per_vals["r_p"], np.median, 5),
            "R2_p_median": _agg_stat(per_vals["R2_p"], np.median, 5),
            "MAE_p_median": _agg_stat(per_vals["MAE_p"], np.median, 4),
            "r_p_day_median": _agg_stat(per_vals["r_p_day"], np.median, 5),
            "R2_p_day_median": _agg_stat(per_vals["R2_p_day"], np.median, 5),
            "R2_l_std": _agg_stat(per_vals["R2_l"], np.std, 5) if len(per_vals["R2_l"]) > 1 else 0.0,
            "R2_p_std": _agg_stat(per_vals["R2_p"], np.std, 5) if len(per_vals["R2_p"]) > 1 else 0.0,
            # Legacy Pooled (strictly distinguished; subject to between-feeder variance if scales differ!)
            "r_l_pooled": _safe_round(r_l_pool, 5),
            "R2_l_pooled": _safe_round(r2_l_pool, 5),
            "MAE_l_pooled": _safe_round(mae_l_pool, 4),
            "r_p_pooled": _safe_round(r_p_pool, 5),
            "R2_p_pooled": _safe_round(r2_p_pool, 5),
            "MAE_p_pooled": _safe_round(mae_p_pool, 4),
            "r_p_day_pooled": _safe_round(r_p_day_pool, 5),
            "R2_p_day_pooled": _safe_round(r2_p_day_pool, 5),
            "Pure_FalsePV_pct": metrics["Pure_FalsePV_pct"],
            "Night_PV_max": metrics["Night_PV_max"],
        }
    else:
        metrics["disaggregation"] = None

    # Chronological per-origin MAE vector (NaN-free: keep only origins with >= 1 observed cell)
    valid_o = origin_obs_cnt > 0
    err_per_origin = (origin_abs_sum[valid_o] / origin_obs_cnt[valid_o]).astype(np.float32)

    # Per-feeder oracle & disaggregation audit dict
    per_feeder_info: Dict[str, Dict[str, Any]] = {}
    for i, f in enumerate(uniq_f.tolist()):
        fid = feeder_ids[f]
        entry: Dict[str, Any] = {
            "feeder_idx": int(f),
            "archetype_id": int(arch_all[f]),
            "archetype_label": ARCHETYPE_DISPLAY_LABELS.get(int(arch_all[f]), str(arch_all[f])),
            "is_unseen": bool(is_unseen_split),
            "MAE": _safe_round(f_abs_sum[i] / max(1.0, f_obs_cnt[i]), 4),
        }
        if kappa_kW is not None and f_win_cnt[i] > 0:
            entry["kappa_kw"] = _safe_round(f_kappa_sum[i] / f_win_cnt[i], 5)
        if gamma_pv is not None and f_win_cnt[i] > 0:
            entry["gamma_pv"] = _safe_round(f_gamma_sum[i] / f_win_cnt[i], 5)
        if i in pf_disagg_stats:
            entry["disaggregation"] = pf_disagg_stats[i]
        per_feeder_info[fid] = entry

    return metrics, err_per_origin, per_feeder_info


# ---------------------------------------------------------------------------
# PyTorch Inference Helper
# ---------------------------------------------------------------------------
def predict_pytorch_batcher(
    model: nn.Module,
    batcher: GPUFeederWindowBatcher,
    s_0: float,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    is_cuda: bool,
    protocol: str = "A",
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], float]:
    """Run deterministic inference over a GPUFeederWindowBatcher; returns physical kW arrays & ms/sample."""
    model.eval()
    if batcher.n_samples == 0:
        return np.empty((0, batcher.pred_len), dtype=np.float32), None, None, None, None, 0.0

    y_list, l_list, p_list, k_list, g_list = [], [], [], [], []
    has_l = has_p = has_k = has_g = True

    if is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.inference_mode():
        for y_h, s_h, s_f, e_h, e_f, _, m_h, _ in batcher:
            with _autocast_ctx(is_cuda, amp_enabled, amp_dtype):
                out = _call_model_forward(model, y_h, s_h, s_f, e_h, e_f, m_h, protocol=protocol)
            y_list.append((out["y_hat"].float() * s_0).cpu().numpy())
            if has_l and out.get("l_hat_fut") is not None:
                l_list.append((out["l_hat_fut"].float() * s_0).cpu().numpy())
            else:
                has_l = False
            if has_p and out.get("p_hat_fut") is not None:
                p_list.append((out["p_hat_fut"].float() * s_0).cpu().numpy())
            else:
                has_p = False
            if has_k and out.get("kappa_hat") is not None:
                k_list.append((out["kappa_hat"].float() * s_0).cpu().numpy())
            else:
                has_k = False
            if has_g and out.get("gamma_pv") is not None:
                g_list.append(out["gamma_pv"].float().cpu().numpy())
            else:
                has_g = False

    if is_cuda:
        torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t0) * 1000.0 / max(1, batcher.n_samples)

    y_hat = np.concatenate(y_list, axis=0).astype(np.float32)
    l_hat = np.concatenate(l_list, axis=0).astype(np.float32) if (has_l and l_list) else None
    p_hat = np.concatenate(p_list, axis=0).astype(np.float32) if (has_p and p_list) else None
    k_hat = np.concatenate(k_list, axis=0).astype(np.float32) if (has_k and k_list) else None
    g_hat = np.concatenate(g_list, axis=0).astype(np.float32) if (has_g and g_list) else None
    return y_hat, l_hat, p_hat, k_hat, g_hat, float(infer_ms)


# ---------------------------------------------------------------------------
# Global Pooled Inductive LightGBM Baseline (Zero Leakage, Scale-Equivariant)
# ---------------------------------------------------------------------------
class GlobalPooledLightGBM:
    """
    Pooled LightGBM baseline using normalized inputs without feeder identifiers.
    - Uses causal per-window RMS scaling `r_w = sqrt(mean(y_hist^2) + 1e-4)` so the GBDT
      generalizes zero-shot to Unseen Substations of arbitrary kW magnitude.
    - Step-indexed direct multi-horizon architecture: predicts normalized target at step h
      from historical net-load lags, same-slot historical values, causal daylight solar-slope
      & reverse-flow statistics, recent weather context, future S_fut[h] + E_fut[h] (strictly
      masked under Protocol C and perturbed under Protocol B!), and normalized horizon h/H.
    - Trained strictly on Seen-Train `obs_mask == 1` rows with early stopping on Seen-Val `obs_mask == 1`.
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        period: int = 24,
        e_cal_dim: int = 10,
        protocol: str = "A",
        seed: int = 42,
        n_estimators: int = 1200,
        max_train_rows: int = 500_000,
        max_val_rows: int = 100_000,
    ):
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.period = int(period)
        self.e_cal_dim = int(e_cal_dim)
        self.protocol = str(protocol).upper()
        self.seed = int(seed)
        self.n_estimators = int(n_estimators)
        self.max_train_rows = int(max_train_rows)
        self.max_val_rows = int(max_val_rows)
        self.model = None
        self.n_params = 0
        self.train_sec = 0.0
        self.uses_sample_weight = True
        self.has_hist_weather_snow = True

    def _compute_window_summaries(
        self,
        y_kW: np.ndarray,      # [T, N]
        S_feats: np.ndarray,   # [T, N, 12] or [T, 12]
        E_feats: np.ndarray,   # [T, N, C_E] or [T, C_E]
        f_arr: np.ndarray,     # [M]
        t_arr: np.ndarray,     # [M]
        temp_idx: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Extract causal per-window RMS scale `r_w [M]` and rich historical summary features `[M, D_hist]`."""
        M = len(f_arr)
        L = self.seq_len
        P = self.period
        s3d = (S_feats.ndim == 3)
        e3d = (E_feats.ndim == 3)
        c_e = int(E_feats.shape[-1])

        # Standard lags relative to origin t (strictly <= t-1!)
        base_lags = sorted(set(
            lag for lag in [1, 2, 3, 6, 12, P, 2 * P, 3 * P, 7 * P] if lag <= L
        ))
        self.base_lags = base_lags

        # All historical thermal weather channels (T_std, T_EMA_24h, RH, Prec, W, WG, CDH, HDH)
        therm_idxs = list(range(min(self.e_cal_dim, c_e), c_e))
        t_idx_clamped = min(max(0, int(temp_idx)), max(0, c_e - 1))
        if t_idx_clamped not in therm_idxs:
            therm_idxs = [t_idx_clamped] + therm_idxs

        hist_offsets = np.arange(-L, 0, dtype=np.int64)[None, :]
        r_w = np.empty(M, dtype=np.float32)
        # 8 target stats + 9 solar/snow stats + 2 * len(therm_idxs) historical weather stats
        D_sum = len(base_lags) + 17 + 2 * len(therm_idxs)
        w_feats = np.empty((M, D_sum), dtype=np.float32)

        chunk = 4096
        for st in range(0, M, chunk):
            ed = min(M, st + chunk)
            fb = f_arr[st:ed]
            tb = t_arr[st:ed]
            ht = tb[:, None] + hist_offsets  # [B, L]
            fc = fb[:, None]

            yh = y_kW[ht, fc].astype(np.float32)
            rw = np.sqrt(np.mean(yh * yh, axis=1) + 1e-4).astype(np.float32)
            r_w[st:ed] = rw
            yn = yh / rw[:, None]

            sh = S_feats[ht, fc] if s3d else S_feats[ht]
            eh = E_feats[ht, fc] if e3d else E_feats[ht]

            dir_h = sh[..., 0]
            dif_h = sh[..., 1]
            ghi_h = sh[..., 2]
            kt_h = sh[..., 4]
            kd_h = sh[..., 5]
            snow_h = sh[..., 9]
            hsnow_h = sh[..., 10]
            ms_h = (sh[..., 11] > 0.5)

            # Lag features
            lag_cols = [yn[:, -lag] for lag in base_lags]

            # Causal solar-sensitivity slope cov(yn, ghi) / (var(ghi) + 1e-3) on daylight steps
            day_cnt = np.maximum(ms_h.sum(axis=1, keepdims=True), 1.0)
            y_dmean = (yn * ms_h).sum(axis=1, keepdims=True) / day_cnt
            g_dmean = (ghi_h * ms_h).sum(axis=1, keepdims=True) / day_cnt
            yc = (yn - y_dmean) * ms_h
            gc_ = (ghi_h - g_dmean) * ms_h
            sol_slope = -(yc * gc_).sum(axis=1) / ((gc_ * gc_).sum(axis=1) + 1e-3)

            night_m = ~ms_h
            y_nmean = (yn * night_m).sum(axis=1) / np.maximum(night_m.sum(axis=1), 1.0)
            rev_frac = ((yh < 0.0) & ms_h).sum(axis=1) / day_cnt.squeeze(1)

            recent = min(P, L)
            stats_cols = [
                yn.mean(axis=1),
                yn.std(axis=1),
                yn.min(axis=1),
                yn.max(axis=1),
                y_dmean.squeeze(1),
                y_nmean,
                rev_frac,
                np.clip(sol_slope, -5.0, 5.0),
                # Historical solar & snow summaries (strictly causal <= t-1, matching neural baselines!)
                dir_h[:, -recent:].mean(axis=1),
                dif_h[:, -recent:].mean(axis=1),
                ghi_h[:, -recent:].mean(axis=1),
                kt_h[:, -recent:].mean(axis=1),
                kd_h[:, -recent:].mean(axis=1),
                snow_h[:, -1],
                snow_h[:, -recent:].mean(axis=1),
                hsnow_h[:, -1],
                hsnow_h[:, -recent:].mean(axis=1),
            ]
            # Historical thermal/weather summaries (last step + recent period mean across all thermal channels)
            for ci in therm_idxs:
                ch = eh[..., ci]
                stats_cols.append(ch[:, -1])
                stats_cols.append(ch[:, -recent:].mean(axis=1))
            w_feats[st:ed] = np.stack(lag_cols + stats_cols, axis=1).astype(np.float32)

        return r_w, w_feats

    def _build_step_features(
        self,
        bundle: Dict[str, Any],
        f_idx: np.ndarray,     # [K]
        t_idx: np.ndarray,     # [K] origin
        h_idx: np.ndarray,     # [K] horizon step in [0, H-1]
        r_w: np.ndarray,       # [K] causal window RMS
        w_feats: np.ndarray,   # [K, D_sum]
        s_fut_source: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        y_kW = bundle["y_filled_kW"]
        S_hist = bundle["S_feats"]
        S_fut = S_hist if s_fut_source is None else s_fut_source
        E_feats = bundle["E_feats"]
        P = self.period
        L = self.seq_len
        H = self.pred_len
        s3d = (S_fut.ndim == 3)
        e3d = (E_feats.ndim == 3)

        target_t = t_idx + h_idx
        # Strictly causal same-slot-of-day lookback: shift back by multiples of P until < origin t_idx!
        k_back1 = (h_idx // P) + 1
        same_slot_1 = np.maximum(t_idx - L, target_t - k_back1 * P)
        same_slot_2 = np.maximum(t_idx - L, target_t - (k_back1 + 1) * P)

        y_ss1 = y_kW[same_slot_1, f_idx] / r_w
        y_ss2 = y_kW[same_slot_2, f_idx] / r_w
        ghi_ss1 = S_hist[same_slot_1, f_idx, 2] if s3d else S_hist[same_slot_1, 2]
        kt_ss1 = S_hist[same_slot_1, f_idx, 4] if s3d else S_hist[same_slot_1, 4]
        sh_ss1 = S_hist[same_slot_1, f_idx, 9] if s3d else S_hist[same_slot_1, 9]

        sf_row = S_fut[target_t, f_idx] if s3d else S_fut[target_t]
        ef_row = E_feats[target_t, f_idx] if e3d else E_feats[target_t]
        if self.protocol == "C":
            sf_row, ef_row = apply_protocol_c_mask_numpy(sf_row, ef_row, self.e_cal_dim)

        h_feats = np.stack([
            h_idx.astype(np.float32),
            (h_idx.astype(np.float32) / max(1, H)),
            y_ss1.astype(np.float32),
            y_ss2.astype(np.float32),
            ghi_ss1.astype(np.float32),
            kt_ss1.astype(np.float32),
            sh_ss1.astype(np.float32),
        ], axis=1)

        return np.concatenate([w_feats, h_feats, sf_row.astype(np.float32), ef_row.astype(np.float32)], axis=1)

    def fit(
        self,
        bundle: Dict[str, Any],
        f_tr: np.ndarray,
        t_tr: np.ndarray,
        f_va: np.ndarray,
        t_va: np.ndarray,
    ) -> Dict[str, Any]:
        import lightgbm as lgb

        rng = np.random.default_rng(self.seed)
        obs = bundle["obs_mask"]
        y_eval = bundle["y_eval_kW"]
        y_fill = bundle["y_filled_kW"]
        S = bundle["S_feats"]
        E = bundle["E_feats"]
        temp_idx = int(bundle["temp_idx"])
        H = self.pred_len

        t0 = time.perf_counter()

        def sample_observed_triples(f_arr, t_arr, max_rows):
            M = len(f_arr)
            if M == 0:
                empty = np.array([], dtype=np.int64)
                return empty, empty, empty, empty
            # Sample candidate (win_idx, h) pairs and filter strictly by obs_mask[t + h, f] == 1
            total_cells = M * H
            if total_cells <= max_rows:
                w_idx = np.repeat(np.arange(M, dtype=np.int64), H)
                h_idx = np.tile(np.arange(H, dtype=np.int64), M)
            else:
                draw = min(total_cells, int(max_rows * 1.15))
                w_idx = rng.integers(0, M, size=draw, dtype=np.int64)
                h_idx = rng.integers(0, H, size=draw, dtype=np.int64)
            f_sel = f_arr[w_idx]
            t_sel = t_arr[w_idx]
            ok = obs[t_sel + h_idx, f_sel]
            w_idx, h_idx = w_idx[ok], h_idx[ok]
            if len(w_idx) > max_rows:
                w_idx = w_idx[:max_rows]
                h_idx = h_idx[:max_rows]
            return w_idx, h_idx, f_arr[w_idx], t_arr[w_idx]

        # Precompute summaries only for unique sampled windows (blazingly fast!)
        w_tr, h_tr, f_tr_s, t_tr_s = sample_observed_triples(f_tr, t_tr, self.max_train_rows)
        uniq_tr_w, inv_tr = np.unique(w_tr, return_inverse=True)
        r_tr_u, wf_tr_u = self._compute_window_summaries(y_fill, S, E, f_tr[uniq_tr_w], t_tr[uniq_tr_w], temp_idx)
        r_tr = r_tr_u[inv_tr]
        X_tr = self._build_step_features(bundle, f_tr_s, t_tr_s, h_tr, r_tr, wf_tr_u[inv_tr])
        y_tr = (y_eval[t_tr_s + h_tr, f_tr_s] / r_tr).astype(np.float32)

        w_va, h_va, f_va_s, t_va_s = sample_observed_triples(f_va, t_va, self.max_val_rows)
        uniq_va_w, inv_va = np.unique(w_va, return_inverse=True)
        r_va_u, wf_va_u = self._compute_window_summaries(y_fill, S, E, f_va[uniq_va_w], t_va[uniq_va_w], temp_idx)
        r_va = r_va_u[inv_va]
        X_va = self._build_step_features(bundle, f_va_s, t_va_s, h_va, r_va, wf_va_u[inv_va])
        y_va = (y_eval[t_va_s + h_va, f_va_s] / r_va).astype(np.float32)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reg = lgb.LGBMRegressor(
                objective="regression_l1",
                n_estimators=self.n_estimators,
                learning_rate=0.05,
                num_leaves=63,
                min_child_samples=40,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=self.seed,
                n_jobs=-1,
                verbose=-1,
            )
            # sample_weight=r_w makes L1 on y/r_w mathematically identical to physical kW MAE:
            #   sum_i r_w[i] * |y[i]/r_w[i] - y_hat[i]/r_w[i]| == sum_i |y[i] - y_hat[i]|
            callbacks = [lgb.early_stopping(stopping_rounds=50, verbose=False)]
            reg.fit(
                X_tr, y_tr,
                sample_weight=r_tr.astype(np.float64),
                eval_set=[(X_va, y_va)],
                eval_sample_weight=[r_va.astype(np.float64)],
                eval_metric="l1",
                callbacks=callbacks,
            )
        self.model = reg
        self.train_sec = float(time.perf_counter() - t0)
        best_iter = int(getattr(reg, "best_iteration_", self.n_estimators) or self.n_estimators)
        # Approximate tree-node complexity count for table reporting
        self.n_params = int(best_iter * 63 * 2)
        return {
            "train_sec": self.train_sec,
            "best_iteration": best_iter,
            "n_train_rows": int(len(y_tr)),
            "n_features": int(X_tr.shape[1]),
            "used_sample_weight": True,
        }

    def predict_windows(
        self,
        bundle: Dict[str, Any],
        f_arr: np.ndarray,
        t_arr: np.ndarray,
        s_fut_override: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        """Predict [M, H] in physical kW for exact (f_arr, t_arr) windows."""
        M = len(f_arr)
        H = self.pred_len
        if M == 0:
            return np.empty((0, H), dtype=np.float32), 0.0

        y_fill = bundle["y_filled_kW"]
        S = bundle["S_feats"]
        E = bundle["E_feats"]
        temp_idx = int(bundle["temp_idx"])

        t0 = time.perf_counter()
        r_w, w_feats = self._compute_window_summaries(y_fill, S, E, f_arr, t_arr, temp_idx)
        preds = np.empty((M, H), dtype=np.float32)

        # Predict in batches of windows to bound host RAM
        win_chunk = max(1, 200_000 // max(1, H))
        for st in range(0, M, win_chunk):
            ed = min(M, st + win_chunk)
            B = ed - st
            f_rep = np.repeat(f_arr[st:ed], H)
            t_rep = np.repeat(t_arr[st:ed], H)
            h_rep = np.tile(np.arange(H, dtype=np.int64), B)
            r_rep = np.repeat(r_w[st:ed], H)
            wf_rep = np.repeat(w_feats[st:ed], H, axis=0)
            X_b = self._build_step_features(bundle, f_rep, t_rep, h_rep, r_rep, wf_rep, s_fut_source=s_fut_override)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p_norm = self.model.predict(X_b).astype(np.float32)
            preds[st:ed] = (p_norm * r_rep).reshape(B, H)

        infer_ms = (time.perf_counter() - t0) * 1000.0 / max(1, M)
        return preds, float(infer_ms)


# ---------------------------------------------------------------------------
# Protocol B Evaluator on Frozen Protocol A Checkpoints (Zero Re-Training!)
# ---------------------------------------------------------------------------
def evaluate_protocol_b(
    model_or_lgbm: Union[nn.Module, GlobalPooledLightGBM],
    bundle: Dict[str, Any],
    regime_masks: Dict[str, np.ndarray],
    seq_len: int,
    pred_len: int,
    eval_stride: int,
    batch_size: int,
    device: str = "cuda",
    use_amp: bool = True,
    seeds: Sequence[int] = (42, 2024, 2025, 2026, 777),
    sigmas: Sequence[float] = (0.15, 0.30, 0.50),
    rho: float = 0.70,
    eval_unseen: bool = True,
) -> Dict[str, Any]:
    """
    Protocol B (NWP Error Stress Test) on a frozen Protocol A checkpoint (ZERO retraining!):
      - Tier B1: AR(1) (rho=0.7) multiplicative radiation error at sigma in {15%, 30%, 50%}
                 averaged over shared deterministic `seeds`.
      - Tier B2: Cloud-arrival timing shift at delta_tau in {-2h, -1h, +1h, +2h}
                 (or {-4, -2, +2, +4} 15-min steps = ±30m, ±60m).
      - Tier B3: Extreme S2C Flip-Day forecast miss (yesterday sunny k_t replaces cloudy target day).
    """
    is_lgbm = isinstance(model_or_lgbm, GlobalPooledLightGBM)
    is_cuda = (not is_lgbm) and str(device).startswith("cuda") and torch.cuda.is_available()
    amp_enabled, amp_dtype, _ = select_amp_config(device, use_amp=use_amp) if not is_lgbm else (False, torch.float32, None)

    seen_idx = bundle["seen_feeder_idx"]
    unseen_idx = bundle["unseen_feeder_idx"] if eval_unseen else np.array([], dtype=np.int64)
    split_bounds = bundle["split_bounds"]
    s_0 = float(bundle["s_0"])
    step_min = int(bundle["step_minutes"])
    period = int(bundle["period"])
    e_cal_dim = int(bundle["e_cal_dim"])

    f_seen, t_seen, o_seen = build_valid_window_pairs(
        bundle["obs_mask"], seen_idx, "test", split_bounds, seq_len, pred_len, eval_stride
    )
    f_uns, t_uns, o_uns = build_valid_window_pairs(
        bundle["obs_mask"], unseen_idx, "test", split_bounds, seq_len, pred_len, eval_stride
    )

    if not is_lgbm:
        y_t, m_t, s_t, e_t = _prepare_storage_tensors(bundle, device)
        storage_dev = y_t.device
    else:
        y_t = m_t = s_t = e_t = storage_dev = None

    def _eval_perturbed(s_pert_np: np.ndarray) -> Dict[str, Any]:
        out_pair: Dict[str, Any] = {}
        if is_lgbm:
            yh_s, _ = model_or_lgbm.predict_windows(bundle, f_seen, t_seen, s_fut_override=s_pert_np)
            ms, _, _ = evaluate_predictions_on_split(yh_s, bundle, regime_masks, f_seen, t_seen, o_seen, pred_len)
            out_pair["seen"] = {k: ms.get(k) for k in ("MAE", "RMSE", "WAPE_pct", "Flip_MAE_S2C", "Flip_MAE_C2S")}
            if len(f_uns) > 0:
                yh_u, _ = model_or_lgbm.predict_windows(bundle, f_uns, t_uns, s_fut_override=s_pert_np)
                mu, _, _ = evaluate_predictions_on_split(yh_u, bundle, regime_masks, f_uns, t_uns, o_uns, pred_len, is_unseen_split=True)
                out_pair["unseen"] = {k: mu.get(k) for k in ("MAE", "RMSE", "WAPE_pct", "Flip_MAE_S2C", "Flip_MAE_C2S")}
            return out_pair

        eval_bs_b = min(1024, batch_size * 2)
        s_pert_t = torch.from_numpy(s_pert_np.astype(np.float32)).to(storage_dev)
        b_seen = GPUFeederWindowBatcher(
            y_t, m_t, s_t, e_t, f_seen, t_seen, seq_len, pred_len, eval_bs_b,
            shuffle=False, protocol="A", e_cal_dim=e_cal_dim, device=device, s_fut_override_t=s_pert_t,
        )
        yh_s, lh_s, ph_s, _, _, _ = predict_pytorch_batcher(
            model_or_lgbm, b_seen, s_0, amp_enabled, amp_dtype, is_cuda, protocol="A"
        )
        ms, _, _ = evaluate_predictions_on_split(
            yh_s, bundle, regime_masks, f_seen, t_seen, o_seen, pred_len, l_hat_kW=lh_s, p_hat_kW=ph_s
        )
        out_pair["seen"] = {k: ms.get(k) for k in ("MAE", "RMSE", "WAPE_pct", "Flip_MAE_S2C", "Flip_MAE_C2S")}

        if len(f_uns) > 0:
            b_uns = GPUFeederWindowBatcher(
                y_t, m_t, s_t, e_t, f_uns, t_uns, seq_len, pred_len, eval_bs_b,
                shuffle=False, protocol="A", e_cal_dim=e_cal_dim, device=device, s_fut_override_t=s_pert_t,
            )
            yh_u, lh_u, ph_u, _, _, _ = predict_pytorch_batcher(
                model_or_lgbm, b_uns, s_0, amp_enabled, amp_dtype, is_cuda, protocol="A"
            )
            mu, _, _ = evaluate_predictions_on_split(
                yh_u, bundle, regime_masks, f_uns, t_uns, o_uns, pred_len, l_hat_kW=lh_u, p_hat_kW=ph_u, is_unseen_split=True
            )
            out_pair["unseen"] = {k: mu.get(k) for k in ("MAE", "RMSE", "WAPE_pct", "Flip_MAE_S2C", "Flip_MAE_C2S")}
        del s_pert_t
        return out_pair

    def _avg_seed_results(list_res: List[Dict[str, Any]]) -> Dict[str, Any]:
        agg: Dict[str, Any] = {}
        for split_k in list_res[0].keys():
            agg[split_k] = {}
            for m_k in list_res[0][split_k].keys():
                vals = [r[split_k][m_k] for r in list_res if r[split_k].get(m_k) is not None]
                agg[split_k][m_k] = _safe_round(float(np.mean(vals)), 4) if vals else None
                if len(vals) > 1:
                    agg[split_k][f"{m_k}_std"] = _safe_round(float(np.std(vals, ddof=1)), 4)
        return agg

    pb_results: Dict[str, Any] = {"rho": rho, "seeds": list(seeds), "tier_b1": {}, "tier_b2": {}, "tier_b3": {}}

    # Tier B1: AR(1) multiplicative radiation error
    for sigma in sigmas:
        seed_runs = []
        for sd in seeds:
            s_pert = make_protocol_b_ar1_solar(bundle["S_feats"], sigma_rad=float(sigma), rho=float(rho), seed=int(sd))
            seed_runs.append(_eval_perturbed(s_pert))
        pb_results["tier_b1"][f"sigma_{int(round(sigma * 100))}pct"] = _avg_seed_results(seed_runs)

    # Tier B2: Cloud-arrival timing shift
    if step_min <= 15:
        shifts = [(-4, "m60m"), (-2, "m30m"), (2, "p30m"), (4, "p60m")]
    else:
        shifts = [(-2, "m2h"), (-1, "m1h"), (1, "p1h"), (2, "p2h")]
    for sh_steps, label in shifts:
        s_pert = make_protocol_b_timing_shift_solar(bundle["S_feats"], shift_steps=sh_steps)
        pb_results["tier_b2"][f"shift_{label}"] = _eval_perturbed(s_pert)

    # Tier B3: Extreme S2C Flip-Day Forecast Miss
    s_miss = make_protocol_b_flip_miss_solar(bundle["S_feats"], regime_masks["s2c_allday"], period=period)
    pb_results["tier_b3"]["s2c_forecast_miss"] = _eval_perturbed(s_miss)

    return pb_results


# ---------------------------------------------------------------------------
# Main Unified Train & Evaluate Entry Point
# ---------------------------------------------------------------------------
def train_and_evaluate(
    npz_path: str,
    model_name: str,
    seq_len: Optional[int] = None,
    pred_len: int = 24,
    protocol: str = "A",
    batch_size: Optional[int] = None,
    epochs: int = 35,
    patience: int = 7,
    lr: float = 1.5e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    train_stride: Optional[int] = None,
    eval_stride: Optional[int] = None,
    device: Optional[str] = None,
    use_amp: bool = True,
    run_protocol_b: bool = False,
    protocol_b_seeds: Sequence[int] = (42, 2024, 2025, 2026, 777),
    d_model: int = 80,
) -> Tuple[Dict[str, Any], Any, np.ndarray, Optional[np.ndarray]]:
    """
    Train and evaluate a single (dataset, model_name, pred_len, protocol, seed) configuration.
    Returns:
      - result_dict: complete JSON-serializable metrics, regime slices, unseen lockbox metrics,
                     blind disaggregation metrics, per-feeder kappa/MAE, Protocol B results,
                     and hardware stamp (`gpu_name`, `amp_dtype`).
      - trained_model: PyTorch nn.Module or GlobalPooledLightGBM instance.
      - err_seen: chronological per-origin observed MAE [N_origins] on Seen Test (for HLN-DM).
      - err_unseen: chronological per-origin observed MAE [N_origins] on Unseen Lockbox (or None).
    """
    configure_cuda_speed()
    set_seed(seed)
    protocol = str(protocol).upper()
    assert protocol in ("A", "C"), f"Training protocol must be 'A' or 'C' (Protocol B runs on trained 'A' ckpt!), got {protocol}"

    ds_name = Path(npz_path).stem
    bundle = load_npz_bundle(npz_path)
    step_min = int(bundle["step_minutes"])
    period = int(bundle["period"])
    s_0 = float(bundle["s_0"])
    e_cal_dim = int(bundle["e_cal_dim"])
    temp_idx = int(bundle["temp_idx"])
    c_s = int(bundle["S_feats"].shape[-1])
    c_e = int(bundle["E_feats"].shape[-1])

    if seq_len is None or seq_len <= 0:
        seq_len = 192 if step_min <= 15 else 168
    patch_len = 16 if (seq_len % 16 == 0 and step_min <= 15) else (12 if seq_len % 12 == 0 else math.gcd(seq_len, 12))

    seen_idx = bundle["seen_feeder_idx"]
    unseen_idx = bundle["unseen_feeder_idx"]
    split_bounds = bundle["split_bounds"]
    tr_stride, ev_stride = recommend_strides(ds_name, step_min, len(seen_idx), train_stride, eval_stride)

    regime_masks = compute_pure_weather_regime_masks(bundle)

    # Enumerate strictly disjoint valid windows (identical across ALL 11 models!)
    f_tr, t_tr, _ = build_valid_window_pairs(bundle["obs_mask"], seen_idx, "train", split_bounds, seq_len, pred_len, tr_stride)
    f_va, t_va, _ = build_valid_window_pairs(bundle["obs_mask"], seen_idx, "val", split_bounds, seq_len, pred_len, ev_stride)
    f_te_s, t_te_s, o_te_s = build_valid_window_pairs(bundle["obs_mask"], seen_idx, "test", split_bounds, seq_len, pred_len, ev_stride)
    f_te_u, t_te_u, o_te_u = build_valid_window_pairs(bundle["obs_mask"], unseen_idx, "test", split_bounds, seq_len, pred_len, ev_stride)

    assert len(f_tr) > 0 and len(f_va) > 0 and len(f_te_s) > 0, (
        f"Empty split windows on {ds_name} (L={seq_len}, H={pred_len}): "
        f"train={len(f_tr)}, val={len(f_va)}, test={len(f_te_s)}"
    )

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if is_cuda else "CPU"

    # ---- Branch 1: Global Pooled LightGBM Baseline ----
    if model_name.lower() == "lightgbm":
        lgbm = GlobalPooledLightGBM(
            seq_len=seq_len,
            pred_len=pred_len,
            period=period,
            e_cal_dim=e_cal_dim,
            protocol=protocol,
            seed=seed,
        )
        fit_info = lgbm.fit(bundle, f_tr, t_tr, f_va, t_va)

        yh_s, infer_ms = lgbm.predict_windows(bundle, f_te_s, t_te_s)
        metrics_seen, err_seen, pf_seen = evaluate_predictions_on_split(
            yh_s, bundle, regime_masks, f_te_s, t_te_s, o_te_s, pred_len, is_unseen_split=False
        )

        metrics_unseen, err_unseen, pf_unseen = None, None, {}
        if len(f_te_u) > 0:
            yh_u, _ = lgbm.predict_windows(bundle, f_te_u, t_te_u)
            metrics_unseen, err_unseen, pf_unseen = evaluate_predictions_on_split(
                yh_u, bundle, regime_masks, f_te_u, t_te_u, o_te_u, pred_len, is_unseen_split=True
            )

        proto_b = None
        if run_protocol_b and protocol == "A":
            proto_b = evaluate_protocol_b(
                lgbm, bundle, regime_masks, seq_len, pred_len, ev_stride,
                batch_size=256, device="cpu", use_amp=False, seeds=protocol_b_seeds,
            )

        result = {
            "dataset": ds_name,
            "model": "lightgbm",
            "protocol": protocol,
            "gpu_name": f"CPU (host GPU: {gpu_name})",
            "amp_dtype": "float32_cpu",
            "torch_version": torch.__version__,
            "seq_len": seq_len,
            "pred_len": pred_len,
            "step_minutes": step_min,
            "train_stride": tr_stride,
            "eval_stride": ev_stride,
            "batch_size": 0,
            "seed": seed,
            "params": lgbm.n_params,
            "epochs_configured": fit_info["best_iteration"],
            "epochs_run": fit_info["best_iteration"],
            "train_total_sec": round(fit_info["train_sec"], 3),
            "sec_per_epoch": round(fit_info["train_sec"], 3),
            "infer_ms_per_sample": round(infer_ms, 4),
            "peak_vram_mb": 0.0,
            "n_train_windows": int(len(f_tr)),
            "n_val_windows": int(len(f_va)),
            "n_test_seen_windows": int(len(f_te_s)),
            "n_test_unseen_windows": int(len(f_te_u)),
            "metrics_seen": metrics_seen,
            "metrics_unseen": metrics_unseen,
            "protocol_b": proto_b,
            "per_feeder_audit": {**pf_seen, **pf_unseen},
        }
        return result, lgbm, err_seen, err_unseen

    # ---- Branch 2: PyTorch Neural Models (10 Main Models + 6 Ablations) ----
    eff_bs = recommend_batch_size(seq_len, pred_len, requested_bs=batch_size, device=device)
    amp_enabled, amp_dtype, scaler = select_amp_config(device, use_amp=use_amp)

    y_t, m_t, s_t, e_t = _prepare_storage_tensors(bundle, device)

    eval_bs = min(1024, eff_bs * 2)
    train_batcher = GPUFeederWindowBatcher(
        y_t, m_t, s_t, e_t, f_tr, t_tr, seq_len, pred_len, eff_bs,
        shuffle=True, protocol=protocol, e_cal_dim=e_cal_dim, device=device,
    )
    val_batcher = GPUFeederWindowBatcher(
        y_t, m_t, s_t, e_t, f_va, t_va, seq_len, pred_len, eval_bs,
        shuffle=False, protocol=protocol, e_cal_dim=e_cal_dim, device=device,
    )
    test_seen_batcher = GPUFeederWindowBatcher(
        y_t, m_t, s_t, e_t, f_te_s, t_te_s, seq_len, pred_len, eval_bs,
        shuffle=False, protocol=protocol, e_cal_dim=e_cal_dim, device=device,
    )
    test_unseen_batcher = GPUFeederWindowBatcher(
        y_t, m_t, s_t, e_t, f_te_u, t_te_u, seq_len, pred_len, eval_bs,
        shuffle=False, protocol=protocol, e_cal_dim=e_cal_dim, device=device,
    ) if len(f_te_u) > 0 else None

    model = _call_build_model(
        model_name=model_name,
        seq_len=seq_len,
        pred_len=pred_len,
        c_s=c_s,
        c_e=c_e,
        period=period,
        patch_len=patch_len,
        e_cal_dim=e_cal_dim,
        temp_idx=temp_idx,
        d_model=d_model,
    ).to(device)
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    try:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=is_cuda)
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)

    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    best_val_mae = float("inf")
    best_state = None
    no_improve = 0
    epoch_times: List[float] = []
    t_train_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.train()
        for y_h, s_h, s_f, e_h, e_f, y_f, m_h, m_f in train_batcher:
            optimizer.zero_grad(set_to_none=True)
            with _autocast_ctx(is_cuda, amp_enabled, amp_dtype):
                out = _call_model_forward(model, y_h, s_h, s_f, e_h, e_f, m_h, protocol=protocol)
            # All losses forced strictly in FP32 on obs_mask == 1!
            with _autocast_ctx(is_cuda, False, torch.float32):
                loss = _call_compute_loss(model, out, y_f, m_f, y_h, m_h, s_h, model_name=model_name)

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss ({loss.item()}) in {model_name} at epoch {ep}")

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

        scheduler.step()
        if is_cuda:
            torch.cuda.synchronize()
        epoch_times.append(time.perf_counter() - t0)

        # Validation early stopping STRICTLY on observable net-load y MAE (obs_mask == 1, ZERO PV labels!)
        model.eval()
        val_err_sum = torch.zeros((), device=device, dtype=torch.float64)
        val_obs_sum = torch.zeros((), device=device, dtype=torch.float64)
        with torch.inference_mode():
            for y_h, s_h, s_f, e_h, e_f, y_f, m_h, m_f in val_batcher:
                with _autocast_ctx(is_cuda, amp_enabled, amp_dtype):
                    out = _call_model_forward(model, y_h, s_h, s_f, e_h, e_f, m_h, protocol=protocol)
                err_b = torch.abs(out["y_hat"].float() - y_f.float()) * m_f.float()
                val_err_sum = val_err_sum + err_b.double().sum()
                val_obs_sum = val_obs_sum + m_f.double().sum()
        val_mae = float((val_err_sum / val_obs_sum.clamp_min(1.0)).item()) * s_0

        if val_mae < best_val_mae - 1e-5:
            best_val_mae = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_total_sec = time.perf_counter() - t_train_start
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if is_cuda else 0.0

    # Clean Seen Test evaluation (obs_mask == 1, physical kW)
    yh_s, lh_s, ph_s, kh_s, gh_s, infer_ms = predict_pytorch_batcher(
        model, test_seen_batcher, s_0, amp_enabled, amp_dtype, is_cuda, protocol=protocol
    )
    metrics_seen, err_seen, pf_seen = evaluate_predictions_on_split(
        yh_s, bundle, regime_masks, f_te_s, t_te_s, o_te_s, pred_len,
        l_hat_kW=lh_s, p_hat_kW=ph_s, kappa_kW=kh_s, gamma_pv=gh_s, is_unseen_split=False,
    )

    # Zero-Shot Double-Unseen Lockbox evaluation (frozen checkpoint, zero fine-tuning!)
    metrics_unseen, err_unseen, pf_unseen = None, None, {}
    if test_unseen_batcher is not None:
        yh_u, lh_u, ph_u, kh_u, gh_u, _ = predict_pytorch_batcher(
            model, test_unseen_batcher, s_0, amp_enabled, amp_dtype, is_cuda, protocol=protocol
        )
        metrics_unseen, err_unseen, pf_unseen = evaluate_predictions_on_split(
            yh_u, bundle, regime_masks, f_te_u, t_te_u, o_te_u, pred_len,
            l_hat_kW=lh_u, p_hat_kW=ph_u, kappa_kW=kh_u, gamma_pv=gh_u, is_unseen_split=True,
        )

    # Optional Protocol B Stress Test on the frozen Protocol A checkpoint
    proto_b = None
    if run_protocol_b and protocol == "A":
        proto_b = evaluate_protocol_b(
            model, bundle, regime_masks, seq_len, pred_len, ev_stride,
            batch_size=eff_bs, device=device, use_amp=use_amp, seeds=protocol_b_seeds,
        )

    result = {
        "dataset": ds_name,
        "model": model_name,
        "protocol": protocol,
        "gpu_name": gpu_name,
        "amp_dtype": str(amp_dtype).replace("torch.", ""),
        "torch_version": torch.__version__,
        "seq_len": seq_len,
        "pred_len": pred_len,
        "step_minutes": step_min,
        "train_stride": tr_stride,
        "eval_stride": ev_stride,
        "batch_size": eff_bs,
        "seed": seed,
        "params": n_params,
        "epochs_configured": epochs,
        "epochs_run": len(epoch_times),
        "best_val_mae_kW": _safe_round(best_val_mae, 4),
        "train_total_sec": round(float(train_total_sec), 3),
        "sec_per_epoch": round(float(np.mean(epoch_times)), 3),
        "infer_ms_per_sample": round(float(infer_ms), 4),
        "peak_vram_mb": peak_vram_mb,
        "n_train_windows": int(len(f_tr)),
        "n_val_windows": int(len(f_va)),
        "n_test_seen_windows": int(len(f_te_s)),
        "n_test_unseen_windows": int(len(f_te_u)),
        "metrics_seen": metrics_seen,
        "metrics_unseen": metrics_unseen,
        "protocol_b": proto_b,
        "per_feeder_audit": {**pf_seen, **pf_unseen},
    }
    return result, model, err_seen, err_unseen


# ---------------------------------------------------------------------------
# Statistical Significance Testing Suite (HLN-DM + BH-FDR + Friedman/Nemenyi)
# ---------------------------------------------------------------------------
def diebold_mariano_test(
    err_proposed: np.ndarray,
    err_baseline: np.ndarray,
    h: int = 1,
    eval_stride: int = 24,
) -> Dict[str, float]:
    """
    Two-sided Harvey-Leybourne-Newbold (1997) corrected Diebold-Mariano test
    on chronologically ordered per-origin observed forecast MAE vectors.
    `dm_stat < 0` indicates proposed model has strictly lower error than baseline.
    """
    ep = np.asarray(err_proposed, dtype=np.float64).reshape(-1)
    eb = np.asarray(err_baseline, dtype=np.float64).reshape(-1)
    T = min(len(ep), len(eb))
    if T < 5:
        return {"dm_stat": 0.0, "p_value": 1.0, "n_origins": int(T), "mean_diff": 0.0}
    d = ep[:T] - eb[:T]
    d_mean = float(np.mean(d))
    dc = d - d_mean

    # Effective forecast overlap lag along the origin sequence: L_dm = max(1, ceil(pred_len / eval_stride))
    L_dm = max(1, int(math.ceil(h / max(1, eval_stride))))
    max_lag = min(L_dm, max(1, T // 5))

    # Exact /T autocovariances with Bartlett / Newey-West kernel -> guaranteed PSD long-run variance!
    gamma0 = float(np.dot(dc, dc) / T)
    var_d = gamma0
    for k in range(1, max_lag + 1):
        w = 1.0 - k / (max_lag + 1.0)
        cov_k = float(np.dot(dc[k:], dc[:-k]) / T)
        var_d += 2.0 * w * cov_k
    if var_d <= 1e-12:
        var_d = max(gamma0, 1e-12)

    se = math.sqrt(var_d / T)
    if se <= 1e-12:
        return {"dm_stat": 0.0, "p_value": 1.0, "n_origins": int(T), "mean_diff": round(d_mean, 5), "l_dm": int(max_lag)}

    dm_raw = d_mean / se
    h_eff = min(L_dm, max(1, T // 10))
    hln_factor = math.sqrt(max(1e-6, (T + 1.0 - 2.0 * h_eff + h_eff * (h_eff - 1.0) / T) / T))
    dm_stat = float(dm_raw * hln_factor)

    if scipy_stats is not None:
        p_val = float(2.0 * scipy_stats.t.sf(abs(dm_stat), df=max(1, T - 1)))
    else:
        p_val = float(math.erfc(abs(dm_stat) / math.sqrt(2.0)))

    return {
        "dm_stat": round(dm_stat, 4),
        "p_value": float(p_val),
        "n_origins": int(T),
        "mean_diff": round(d_mean, 5),
        "l_dm": int(max_lag),
    }


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> Dict[str, List[Any]]:
    """Global Benjamini-Hochberg FDR multiple-testing adjustment."""
    m = len(p_values)
    if m == 0:
        return {"q_values": [], "reject_05": [], "reject_01": []}
    p = np.asarray(p_values, dtype=np.float64)
    p = np.where(np.isfinite(p), np.clip(p, 0.0, 1.0), 1.0)
    order = np.argsort(p)
    ranks = np.arange(1, m + 1, dtype=np.float64)
    q_sorted = p[order] * (m / ranks)
    # Enforce monotonicity from right to left
    q_sorted = np.minimum.accumulate(q_sorted[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    q_vals = np.empty(m, dtype=np.float64)
    q_vals[order] = q_sorted
    return {
        "q_values": [float(x) for x in q_vals],
        "reject_05": [bool(x < 0.05) for x in q_vals],
        "reject_01": [bool(x < 0.01) for x in q_vals],
    }


def friedman_nemenyi_test(
    score_matrix: np.ndarray,
    model_names: Sequence[str],
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """
    Friedman + Iman-Davenport rank test and Nemenyi post-hoc Critical Difference (CD).
    `score_matrix`: [N_settings, K_models] error table (lower is better!).
    """
    mat = np.asarray(score_matrix, dtype=np.float64)
    N, K = mat.shape
    if N < 2 or K < 2:
        return {
            "n_settings": int(N),
            "n_models": int(K),
            "avg_ranks": {m: 1.0 for m in model_names},
            "friedman_chi2": None,
            "iman_davenport_F": None,
            "p_value": None,
            "nemenyi_cd_05": None,
            "nemenyi_cd_10": None,
        }

    # Tie-averaged per-setting ranks (1 = lowest error / best)
    ranks = np.zeros_like(mat)
    for i in range(N):
        if scipy_stats is not None:
            ranks[i] = scipy_stats.rankdata(mat[i], method="average")
        else:
            order = np.argsort(mat[i])
            r = np.empty(K, dtype=np.float64)
            r[order] = np.arange(1, K + 1, dtype=np.float64)
            ranks[i] = r

    avg_ranks = ranks.mean(axis=0)
    chi2_f = (12.0 * N / (K * (K + 1.0))) * float(np.sum(avg_ranks ** 2) - (K * (K + 1.0) ** 2) / 4.0)
    denom_ff = N * (K - 1.0) - chi2_f
    perfect_conc = bool(denom_ff <= 1e-12)
    iman_f = None if perfect_conc else (((N - 1.0) * chi2_f) / denom_ff)

    if scipy_stats is not None:
        p_chi2 = float(scipy_stats.chi2.sf(chi2_f, df=K - 1))
        p_iman = 0.0 if perfect_conc else float(scipy_stats.f.sf(iman_f, dfn=K - 1, dfd=(K - 1) * (N - 1)))
        try:
            q05 = float(scipy_stats.studentized_range.ppf(1.0 - 0.05, K, np.inf) / math.sqrt(2.0))
            q10 = float(scipy_stats.studentized_range.ppf(1.0 - 0.10, K, np.inf) / math.sqrt(2.0))
        except Exception:
            q05 = _NEMENYI_Q05.get(K, 3.219)
            q10 = _NEMENYI_Q10.get(K, 2.978)
    else:
        p_chi2 = None
        p_iman = None
        q05 = _NEMENYI_Q05.get(K, 3.219)
        q10 = _NEMENYI_Q10.get(K, 2.978)

    cd05 = q05 * math.sqrt(K * (K + 1.0) / (6.0 * N))
    cd10 = q10 * math.sqrt(K * (K + 1.0) / (6.0 * N))

    rank_dict = {str(m): round(float(r), 4) for m, r in zip(model_names, avg_ranks)}
    sorted_ranks = sorted(rank_dict.items(), key=lambda kv: kv[1])

    return {
        "n_settings": int(N),
        "n_models": int(K),
        "avg_ranks": rank_dict,
        "ranked_models": [{"model": m, "avg_rank": r} for m, r in sorted_ranks],
        "friedman_chi2": round(float(chi2_f), 4),
        "friedman_p_value": p_chi2,
        "iman_davenport_F": round(float(iman_f), 4) if iman_f is not None else None,
        "iman_davenport_p_value": p_iman,
        "perfect_concordance": perfect_conc,
        "nemenyi_cd_05": round(float(cd05), 4),
        "nemenyi_cd_10": round(float(cd10), 4),
        "alpha": alpha,
    }

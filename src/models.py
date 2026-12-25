"""DeSolar-DAG, neural baselines and ablations.

The model learns from historical net load and two covariate groups. The PV
network uses solar features, snow and a state inferred from history. The
load network receives calendar and weather variables plus a corrected
history, so the two branches can share information indirectly. The historical
and future PV networks share weights. Training uses metered net load as
the only prediction target. See docs/REPRODUCE.md for the model registry.

Typical interface:
    model = build_model("desolar_dag", seq_len=168, pred_len=24)
    out = model(y_hist, s_hist, s_fut, e_hist, e_fut, obs_hist=mask, protocol="A")
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 0. Canonical Registry, Channel Constants & AMP Utilities
# =============================================================================

NEURAL_MODELS: List[str] = [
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

ABLATION_MODELS: List[str] = [
    "desolar_dag_wo_bottleneck",
    "desolar_dag_wo_identloss",
    "desolar_dag_wo_decorr",
    "desolar_dag_wo_nonneg",
    "desolar_dag_wo_history_desolarize",
    "desolar_dag_temp_derate",
]

ALL_MODELS: List[str] = NEURAL_MODELS + ABLATION_MODELS

# Canonical 12-channel S_feats layout (matches download_and_prepare.py)
SOLAR_IDX: Dict[str, int] = {
    "DirR": 0,
    "DifR": 1,
    "GHI": 2,
    "G_cs": 3,
    "k_t": 4,
    "k_d": 5,
    "sin_el": 6,
    "sin_az": 7,
    "cos_az": 8,
    "SH_x10": 9,
    "SH": 9,
    "has_snow": 10,
    "m_sun": 11,
}
SOLAR_WEATHER_IDX: Tuple[int, ...] = (0, 1, 2, 4, 5, 9, 10)
SOLAR_ASTRO_IDX: Tuple[int, ...] = (3, 6, 7, 8, 11)


def _disable_autocast(device: torch.device):
    """Force exact FP32 execution regardless of outer BF16/FP16 autocast context."""
    dev_type = "cuda" if device.type == "cuda" else "cpu"
    return torch.amp.autocast(dev_type, enabled=False)


def _mask_future_protocol_c(
    s_fut: torch.Tensor,
    e_fut: torch.Tensor,
    e_cal_dim: int,
    protocol: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Defensive Protocol C zero-leakage guard:
    When protocol == 'C', zero all future weather channels in s_fut (indices 0,1,2,4,5,9,10)
    and all future thermal/weather channels in e_fut (indices >= e_cal_dim), leaving ONLY
    deterministic future astronomy (G_cs, sin_el, sin_az, cos_az, m_sun) and local calendar.
    """
    if protocol.upper() != "C":
        return s_fut, e_fut

    s_masked = s_fut.clone()
    c_s = s_masked.shape[-1]
    for idx in SOLAR_WEATHER_IDX:
        if idx < c_s:
            s_masked[..., idx] = 0.0

    e_masked = e_fut
    if e_cal_dim is not None and 0 <= e_cal_dim < e_fut.shape[-1]:
        e_masked = e_fut.clone()
        e_masked[..., e_cal_dim:] = 0.0

    return s_masked, e_masked


def _make_output_dict(
    y_hat: torch.Tensor,
    l_hat_fut: Optional[torch.Tensor] = None,
    p_hat_fut: Optional[torch.Tensor] = None,
    l_hat_hist: Optional[torch.Tensor] = None,
    p_hat_hist: Optional[torch.Tensor] = None,
    kappa_hat: Optional[torch.Tensor] = None,
    gamma_pv: Optional[torch.Tensor] = None,
    aux_losses: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "y_hat": y_hat.float(),
        "l_hat_fut": None if l_hat_fut is None else l_hat_fut.float(),
        "p_hat_fut": None if p_hat_fut is None else p_hat_fut.float(),
        "l_hat_hist": None if l_hat_hist is None else l_hat_hist.float(),
        "p_hat_hist": None if p_hat_hist is None else p_hat_hist.float(),
        "kappa_hat": None if kappa_hat is None else kappa_hat.float(),
        "gamma_pv": None if gamma_pv is None else gamma_pv.float(),
        "aux_losses": {} if aux_losses is None else aux_losses,
    }


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# 1. Shared FP32 RevIN & Feeder-Context-Aware SharedFutureExogHead (Fairness)
# =============================================================================

class FP32RevIN1D(nn.Module):
    """
    Numerically hardened FP32 Reversible Instance Normalization for 1D target series [B, L].
    Places eps_norm^2 inside sqrt so backward gradient stays strictly bounded even on
    constant/frozen zero-variance windows under FP16/BF16 AMP.
    """

    def __init__(self, eps_norm: float = 1e-2, affine: bool = False):
        super().__init__()
        self.eps_norm = eps_norm
        self.affine = affine
        if affine:
            self.gamma = nn.Parameter(torch.ones(1, 1))
            self.beta = nn.Parameter(torch.zeros(1, 1))

    def normalize(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        with _disable_autocast(x.device):
            xf = x.float()
            mu = xf.mean(dim=1, keepdim=True)
            sigma = torch.sqrt(xf.var(dim=1, unbiased=False, keepdim=True) + self.eps_norm ** 2)
            x_norm = (xf - mu) / sigma
            if self.affine:
                x_norm = x_norm * self.gamma.float() + self.beta.float()
        return x_norm, (mu, sigma)

    def denormalize(self, y: torch.Tensor, stats: Tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        mu, sigma = stats
        with _disable_autocast(y.device):
            yf = y.float()
            if self.affine:
                g = self.gamma.float()
                g_safe = torch.where(g.abs() < 1e-4, torch.full_like(g, 1e-4), g)
                yf = (yf - self.beta.float()) / g_safe
            out = yf * sigma + mu
        return out


class SharedFutureExogHead(nn.Module):
    """
    Standardized Feeder-Context-Aware Future Exogenous Residual Head (~12K params).
    Applied identically to all 6 pure-history baselines (DLinear, PatchTST, iTransformer,
    TimeXer, TimeKAN, SRSNet) so every baseline receives the same access to future
    weather/calendar covariates modulated by per-feeder historical context h_i^ctx:
        Delta y_hat_{i, t+h} = y_std_i * MLP_exog([h_i^ctx || x_ex_{t+h}])
    Zero-initialized final layer ensures clean residual optimization and scale covariance
    on unseen lockbox substations.
    """

    def __init__(
        self,
        exog_dim: int,
        d_ctx: int = 48,
        d_hidden: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ctx_proj = nn.Linear(1 + exog_dim, d_ctx)
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_ctx + exog_dim),
            nn.Linear(d_ctx + exog_dim, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, 1),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        y_hist: torch.Tensor,
        x_ex_hist: torch.Tensor,
        x_ex_fut: torch.Tensor,
    ) -> torch.Tensor:
        B, H, _ = x_ex_fut.shape
        with _disable_autocast(y_hist.device):
            yf = y_hist.float()
            mu = yf.mean(dim=1, keepdim=True)
            std = torch.sqrt(yf.var(dim=1, unbiased=False, keepdim=True) + 1e-4)
            y_norm = ((yf - mu) / std).clamp(-6.0, 6.0)

        hist_in = torch.cat([y_norm.to(x_ex_hist.dtype).unsqueeze(-1), x_ex_hist], dim=-1)
        h_seq = F.gelu(self.ctx_proj(hist_in))  # [B, L, d_ctx]
        h_ctx = 0.5 * h_seq.mean(dim=1) + 0.5 * h_seq.amax(dim=1)  # [B, d_ctx]

        fut_in = torch.cat([h_ctx.unsqueeze(1).expand(B, H, -1), x_ex_fut], dim=-1)
        delta_norm = self.mlp(fut_in).squeeze(-1)  # [B, H]

        with _disable_autocast(y_hist.device):
            delta_y = delta_norm.float() * std
        return delta_y


# =============================================================================
# 2. DeSolar-DAG Modules 1-4
# =============================================================================

class InductiveSolarStatExtractor(nn.Module):
    """
    Module 1A: causal, scale-covariant, zero-feeder-ID inductive solar fingerprint
    computed strictly inside the historical lookback window in FP32.
    Canonical S_feats indices:
      0:DirR, 1:DifR, 2:GHI, 3:G_cs, 4:k_t, 5:k_d, 6:sin_el, 7:sin_az, 8:cos_az,
      9:SH (m), 10:has_snow I(SH>0.01), 11:m_sun
    """

    def __init__(self, period: int = 24, ridge: float = 1e-3, eps: float = 1e-5):
        super().__init__()
        self.period = period
        self.ridge = ridge
        self.eps = eps

    @torch.no_grad()
    def forward(
        self,
        y_hist: torch.Tensor,
        solar_hist: torch.Tensor,
        obs_hist: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with _disable_autocast(y_hist.device):
            y = y_hist.float()
            s = solar_hist.float()
            B, L = y.shape

            I_tot = s[..., 0].clamp(min=0.0) + s[..., 1].clamp(min=0.0)
            sin_az = s[..., 7]
            has_snow = (s[..., 10] > 0.5).float()
            m_sun = (s[..., 11] > 0.5).float()
            m_irr = m_sun * (I_tot > 1e-3).float()

            if obs_hist is not None:
                m_obs = (obs_hist.float() > 0.5).float()
                has_obs_irr = ((m_irr * m_obs).sum(dim=1, keepdim=True) >= 4.0).float()
                m_irr_use = has_obs_irr * (m_irr * m_obs) + (1.0 - has_obs_irr) * m_irr
            else:
                m_irr_use = m_irr

            # Prefer snow-free active-irradiance daylight steps when estimating PV capacity
            m_nosnow_day = m_irr_use * (1.0 - has_snow)
            has_nosnow = (m_nosnow_day.sum(dim=1, keepdim=True) >= 4.0).float()
            m_eff = has_nosnow * m_nosnow_day + (1.0 - has_nosnow) * m_irr_use
            n_eff = m_eff.sum(dim=1).clamp(min=1.0)

            # 1. Cross-day same-slot centered regression (cancels diurnal load profile)
            P = self.period
            n_days = L // P
            if n_days >= 2:
                L_use = n_days * P
                y_d = y[:, -L_use:].view(B, n_days, P)
                I_d = I_tot[:, -L_use:].view(B, n_days, P)
                m_d = m_eff[:, -L_use:].view(B, n_days, P)
                cnt_h = m_d.sum(dim=1, keepdim=True).clamp(min=1.0)
                y_til = ((y_d - (y_d * m_d).sum(dim=1, keepdim=True) / cnt_h) * m_d).reshape(B, L_use)
                I_til = ((I_d - (I_d * m_d).sum(dim=1, keepdim=True) / cnt_h) * m_d).reshape(B, L_use)
                n_c = m_d.reshape(B, L_use).sum(dim=1).clamp(min=1.0)
            else:
                y_bar = (y * m_eff).sum(dim=1, keepdim=True) / n_eff.unsqueeze(1)
                I_bar = (I_tot * m_eff).sum(dim=1, keepdim=True) / n_eff.unsqueeze(1)
                y_til = (y - y_bar) * m_eff
                I_til = (I_tot - I_bar) * m_eff
                n_c = n_eff

            cov_cross = (y_til * I_til).sum(dim=1) / n_c
            var_I_cross = (I_til * I_til).sum(dim=1) / n_c
            var_y_cross = (y_til * y_til).sum(dim=1) / n_c
            kappa_cross = F.relu(-cov_cross / (var_I_cross + self.ridge))
            r_cross = -cov_cross / torch.sqrt((var_y_cross + 1e-4) * (var_I_cross + 1e-4))

            # 2. Intraday daylight first-difference regression (active even on clear stretches)
            dy = y[:, 1:] - y[:, :-1]
            dI = I_tot[:, 1:] - I_tot[:, :-1]
            m_pair = m_eff[:, 1:] * m_eff[:, :-1]
            n_pair = m_pair.sum(dim=1).clamp(min=1.0)
            cov_diff = (dy * dI * m_pair).sum(dim=1) / n_pair
            var_dI = (dI * dI * m_pair).sum(dim=1) / n_pair
            var_dy = (dy * dy * m_pair).sum(dim=1) / n_pair
            kappa_diff = F.relu(-cov_diff / (var_dI + self.ridge))
            r_diff = -cov_diff / torch.sqrt((var_dy + 1e-4) * (var_dI + 1e-4))

            # 3. Morning vs Afternoon azimuthal asymmetry (East/West orientation fingerprint)
            m_am = m_pair * (sin_az[:, 1:] < 0.0).float()
            m_pm = m_pair * (sin_az[:, 1:] >= 0.0).float()
            k_am = F.relu(-(dy * dI * m_am).sum(dim=1) / ((dI * dI * m_am).sum(dim=1) + 0.02))
            k_pm = F.relu(-(dy * dI * m_pm).sum(dim=1) / ((dI * dI * m_pm).sum(dim=1) + 0.02))
            rho_ew = (k_am - k_pm) / (k_am + k_pm + 0.05)

            # 4. Reverse-flow physical lower bound (Top-3 mean resists +8sigma single-step spikes)
            rev_ratio = F.relu(-y) * (I_tot / (I_tot * I_tot + 0.05 * 0.05)) * m_eff
            kappa_rev = torch.topk(rev_ratio, k=min(3, L), dim=1).values.mean(dim=1)
            q_rev = ((y < 0.0).float() * m_eff).sum(dim=1) / n_eff

            # 5. Night-safe scale-covariant RMS anchor (identically 0 on all-night batches)
            rms_y = torch.sqrt((y * y).mean(dim=1) + self.eps)
            rms_I = torch.sqrt((I_tot * I_tot).mean(dim=1))
            kappa_scale = rms_y * (rms_I / (rms_I * rms_I + 0.05 * 0.05))

            # 6. Night-minus-midday contrast (dimensionless)
            m_night = 1.0 - m_sun
            y_night = (y * m_night).sum(dim=1) / m_night.sum(dim=1).clamp(min=1.0)
            m_peak = (I_tot > 0.35).float() * m_eff
            y_peak = (y * m_peak).sum(dim=1) / m_peak.sum(dim=1).clamp(min=1.0)
            has_peak = (m_peak.sum(dim=1) >= 1.0).float()
            nd_drop = has_peak * F.relu(y_night - y_peak) / (rms_y + 0.05)

            anchors = torch.stack([kappa_cross, kappa_diff, kappa_rev, kappa_scale], dim=-1)  # [B, 4]
            k_ref = kappa_scale.clamp(min=0.05)
            dimless = torch.stack([
                r_cross.clamp(-1.0, 1.0),
                r_diff.clamp(-1.0, 1.0),
                rho_ew.clamp(-1.0, 1.0),
                q_rev.clamp(0.0, 1.0),
                nd_drop.clamp(0.0, 5.0),
                (kappa_cross / k_ref).clamp(0.0, 5.0),
                (kappa_diff / k_ref).clamp(0.0, 5.0),
                (kappa_rev / k_ref).clamp(0.0, 5.0),
                torch.log1p(var_I_cross * 20.0),
                m_sun.mean(dim=1),
            ], dim=-1)  # [B, 10]
            return anchors, dimless


class CausalClearnessHead(nn.Module):
    """
    Protocol C strictly causal sky-clearness AR/persistence head.
    Reads ONLY historical solar features s_hist and deterministic future astronomy
    [G_cs, sin_el, sin_az, cos_az, m_sun] from s_fut, splitting predicted (k_t, k_d)
    into (DirR, DifR) and persisting last-observed snow depth SH_{t0}.
    Zero-initialized output layer starts at exact recency-weighted persistence.
    """

    def __init__(self, period: int = 24, d_hid: int = 16):
        super().__init__()
        self.period = period
        self.mlp = nn.Sequential(
            nn.Linear(10, d_hid),
            nn.GELU(),
            nn.Linear(d_hid, 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, s_hist: torch.Tensor, s_fut_astro: torch.Tensor) -> torch.Tensor:
        orig_dtype = s_hist.dtype
        B, L, _ = s_hist.shape
        H = s_fut_astro.shape[1]
        with _disable_autocast(s_hist.device):
            sh = s_hist.float()
            sf = s_fut_astro.float()

            m_sun_h = (sh[..., 11] > 0.5).float()
            k_t_h = sh[..., 4].clamp(0.02, 0.98)
            k_d_h = sh[..., 5].clamp(0.02, 0.98)
            snow_h = sh[..., 9].clamp(min=0.0)

            age = torch.arange(L - 1, -1, -1, device=sh.device, dtype=torch.float32).unsqueeze(0)
            w_rec = torch.exp(-age / float(max(self.period, 1))) * m_sun_h
            w_rec_sum = w_rec.sum(dim=1)
            has_day = (w_rec_sum > 1e-4).float()

            k_t_rec = has_day * ((k_t_h * w_rec).sum(dim=1) / w_rec_sum.clamp(min=1e-4)) + (1.0 - has_day) * 0.55
            k_d_rec = has_day * ((k_d_h * w_rec).sum(dim=1) / w_rec_sum.clamp(min=1e-4)) + (1.0 - has_day) * 0.45

            w_all_sum = m_sun_h.sum(dim=1)
            k_t_mean = has_day * ((k_t_h * m_sun_h).sum(dim=1) / w_all_sum.clamp(min=1e-4)) + (1.0 - has_day) * 0.55
            k_d_mean = has_day * ((k_d_h * m_sun_h).sum(dim=1) / w_all_sum.clamp(min=1e-4)) + (1.0 - has_day) * 0.45

            k_t_var = has_day * ((((k_t_h - k_t_mean.unsqueeze(1)) ** 2) * m_sun_h).sum(dim=1) / w_all_sum.clamp(min=1e-4))
            k_t_std = torch.sqrt(k_t_var + 1e-4)
            k_t_trend = k_t_rec - k_t_mean
            k_d_trend = k_d_rec - k_d_mean
            sh_last = snow_h[:, -1]
            has_snow_last = (sh[:, -1, 10] > 0.5).float()

            # Deterministic future astronomy ONLY (indices 3, 6, 7, 8, 11)
            G_cs_f = sf[..., 3].clamp(min=0.0)
            sin_el_f = sf[..., 6]
            sin_az_f = sf[..., 7]
            cos_az_f = sf[..., 8]
            m_sun_f = (sf[..., 11] > 0.5).float()

            h_frac = torch.linspace(0.0, 1.0, steps=H, device=sh.device, dtype=torch.float32).view(1, H, 1).expand(B, H, 1)
            h_log = torch.log1p(
                torch.arange(1, H + 1, device=sh.device, dtype=torch.float32) / float(max(self.period, 1))
            ).view(1, H, 1).expand(B, H, 1)

            stats = torch.stack([
                k_t_rec, k_d_rec, k_t_mean, k_d_mean,
                k_t_trend, k_d_trend, k_t_std, torch.log1p(sh_last),
            ], dim=-1).unsqueeze(1).expand(B, H, 8)

            feat = torch.cat([stats, h_frac, h_log], dim=-1)  # [B, H, 10]
            delta = self.mlp(feat)  # [B, H, 2]

            kt_anc = k_t_rec.clamp(0.05, 0.95).unsqueeze(1)
            kd_anc = k_d_rec.clamp(0.05, 0.95).unsqueeze(1)
            logit_kt = torch.log(kt_anc / (1.0 - kt_anc))
            logit_kd = torch.log(kd_anc / (1.0 - kd_anc))

            k_t_hat = torch.sigmoid(logit_kt + delta[..., 0])
            k_d_hat = torch.sigmoid(logit_kd + delta[..., 1])

            ghi_hat = k_t_hat * G_cs_f * m_sun_f
            dir_hat = (1.0 - k_d_hat) * ghi_hat
            dif_hat = k_d_hat * ghi_hat
            sh_hat = sh_last.unsqueeze(1).expand(B, H)
            has_snow_hat = has_snow_last.unsqueeze(1).expand(B, H)

            s_fut_pred = torch.stack([
                dir_hat, dif_hat, ghi_hat, G_cs_f,
                k_t_hat * m_sun_f, k_d_hat * m_sun_f,
                sin_el_f, sin_az_f, cos_az_f,
                sh_hat, has_snow_hat, m_sun_f,
            ], dim=-1)
        return s_fut_pred.to(orig_dtype)


class SharedSolarOffsetNet(nn.Module):
    """
    Modules 1B & 2A: Weight-tied Irradiance-Anchored Solar Offset Estimator g_PV(S, kappa_hat, z_pv) >= 0.
    - Strictly disjoint from E_load (calendar-blind & temperature-blind) when use_bottleneck=True.
    - Exact nighttime astronomical zero-gating (m_sun == 0 => p_hat == 0.0 identically).
    - Exact-unity snow transmittance (SH == 0 => eta_snow == 1.0 identically).
    - Optional bounded temperature derating ablation (use_temp_derate=True): 1 + 0.25*tanh(h_temp(T)).
    """

    def __init__(
        self,
        c_e: int = 18,
        d_pv: int = 48,
        d_z: int = 16,
        period: int = 24,
        use_bottleneck: bool = True,
        use_temp_derate: bool = False,
        temp_idx: int = 10,
    ):
        super().__init__()
        self.use_bottleneck = use_bottleneck
        self.use_temp_derate = use_temp_derate
        self.temp_idx = min(max(0, temp_idx), max(0, c_e - 1))
        self.stat_extractor = InductiveSolarStatExtractor(period=period)

        self.hist_conv = nn.Sequential(
            nn.Conv1d(6, 24, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(24, 24, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.ind_mlp = nn.Sequential(
            nn.Linear(10 + 24, d_pv),
            nn.LayerNorm(d_pv),
            nn.GELU(),
            nn.Linear(d_pv, d_pv),
            nn.GELU(),
        )
        self.head_gate = nn.Linear(d_pv, 1)
        self.head_alpha = nn.Linear(d_pv, 4)
        self.head_mult = nn.Linear(d_pv, 1)
        self.head_z = nn.Linear(d_pv, d_z)

        # Sky/geometry features [0..8] (9 channels) + z_pv (+ E_load only if w/o-Bottleneck)
        in_eff = 9 + d_z + (c_e if not use_bottleneck else 0)
        self.eff_net = nn.Sequential(
            nn.Linear(in_eff, d_pv),
            nn.LayerNorm(d_pv),
            nn.GELU(),
            nn.Linear(d_pv, d_pv),
            nn.GELU(),
            nn.Linear(d_pv, 2),
        )
        # Snow transmittance gate: 1 / (1 + softplus(h_snow(SH, has_snow) + 1) * max(SH, 0))
        self.snow_net = nn.Sequential(nn.Linear(2, 16), nn.GELU(), nn.Linear(16, 1))

        if use_temp_derate:
            self.temp_net = nn.Sequential(nn.Linear(1, 16), nn.GELU(), nn.Linear(16, 1))
            nn.init.zeros_(self.temp_net[-1].weight)
            nn.init.zeros_(self.temp_net[-1].bias)

    def infer_feeder_state(
        self,
        y_hist: torch.Tensor,
        solar_hist: torch.Tensor,
        obs_hist: Optional[torch.Tensor] = None,
        force_zero_pv: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        anchors, dimless = self.stat_extractor(y_hist, solar_hist, obs_hist=obs_hist)

        with _disable_autocast(y_hist.device):
            yf = y_hist.float()
            sf = solar_hist.float()
            rms_y = torch.sqrt((yf * yf).mean(dim=1, keepdim=True) + 1e-4)
            y_norm = (yf / rms_y).clamp(-6.0, 6.0)
            conv_in = torch.stack([
                y_norm, sf[..., 0], sf[..., 1], sf[..., 7], sf[..., 8], sf[..., 9]
            ], dim=1)

        conv_feat = self.hist_conv(conv_in.to(self.hist_conv[0].weight.dtype))
        m_sun = (solar_hist[..., 11] > 0.5).to(conv_feat.dtype).unsqueeze(1)
        denom = m_sun.sum(dim=-1)
        pooled_day = (conv_feat * m_sun).sum(dim=-1) / denom.clamp(min=1.0)
        pooled_all = conv_feat.mean(dim=-1)
        has_day = (denom > 0.5).to(conv_feat.dtype)
        pooled = has_day * pooled_day + (1.0 - has_day) * pooled_all

        h_ind = self.ind_mlp(torch.cat([dimless.to(pooled.dtype), pooled], dim=-1))

        with _disable_autocast(y_hist.device):
            h_f = h_ind.float()
            if force_zero_pv:
                gamma_pv = torch.zeros(y_hist.shape[0], device=y_hist.device, dtype=torch.float32)
            else:
                gamma_pv = torch.sigmoid(self.head_gate(h_f)).squeeze(-1)
            alpha = F.softmax(self.head_alpha(h_f), dim=-1)
            mult = 2.5 * torch.sigmoid(self.head_mult(h_f)).squeeze(-1)
            base_kappa = (alpha * anchors.float()).sum(dim=-1)
            kappa_i = gamma_pv * mult * base_kappa
            z_pv = self.head_z(h_f)
        return kappa_i, gamma_pv, z_pv

    def eval_solar(
        self,
        solar_seq: torch.Tensor,
        kappa_i: torch.Tensor,
        z_pv: torch.Tensor,
        e_seq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T_seg, _ = solar_seq.shape
        z_exp = z_pv.unsqueeze(1).expand(B, T_seg, -1).to(solar_seq.dtype)
        sky_geom = solar_seq[..., :9]

        if self.use_bottleneck:
            eff_in = torch.cat([sky_geom, z_exp], dim=-1)
        else:
            if e_seq is None:
                raise ValueError("e_seq must be provided when use_bottleneck=False")
            eff_in = torch.cat([sky_geom, z_exp, e_seq.to(solar_seq.dtype)], dim=-1)

        eff_logits = self.eff_net(eff_in)
        snow_raw = self.snow_net(solar_seq[..., 9:11])

        temp_raw = None
        if self.use_temp_derate and (e_seq is not None):
            t_ch = e_seq[..., self.temp_idx : self.temp_idx + 1].to(solar_seq.dtype)
            temp_raw = self.temp_net(t_ch)

        with _disable_autocast(solar_seq.device):
            sf = solar_seq.float()
            dir_r = sf[..., 0].clamp(min=0.0)
            dif_r = sf[..., 1].clamp(min=0.0)
            sh = sf[..., 9].clamp(min=0.0)
            m_sun = (sf[..., 11] > 0.5).float()

            eff_f = eff_logits.float()
            eff_dir = 2.0 * torch.sigmoid(eff_f[..., 0])
            eff_dif = 2.0 * torch.sigmoid(eff_f[..., 1])
            phi_irr = dir_r * eff_dir + dif_r * eff_dif

            snow_rate = F.softplus(snow_raw.float().squeeze(-1) + 1.0)
            eta_snow = 1.0 / (1.0 + snow_rate * sh)

            p_hat = m_sun * kappa_i.unsqueeze(1) * phi_irr * eta_snow
            if temp_raw is not None:
                eta_temp = 1.0 + 0.25 * torch.tanh(temp_raw.float().squeeze(-1))
                p_hat = p_hat * eta_temp
            return p_hat.clamp(min=0.0)


# =============================================================================
# 3. Module 3 and the DAG baseline (TCM + CCM + fusion)
# =============================================================================

class SharedQKAttention(nn.Module):
    """Dual Correlation Discovery & Injection Attention with shared (W_q, W_k)."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v_disc = nn.Linear(d_model, d_model)
        self.w_o_disc = nn.Linear(d_model, d_model)
        self.w_v_inj = nn.Linear(d_model, d_model)
        self.w_o_inj = nn.Linear(d_model, d_model)
        self.inj_gate = nn.Parameter(torch.tensor(0.5))
        self.w_q_endo = nn.Linear(d_model, d_model)
        self.w_k_endo = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

    def _scaled_attn(self, Q: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
        logits = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = F.softmax(logits.float(), dim=-1).to(Q.dtype)
        return self.drop(attn)

    def forward_discover(self, q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor):
        B, Nq, D = q_in.shape
        Nk = k_in.shape[1]
        Q = self.w_q(q_in).view(B, Nq, self.n_heads, self.d_head).transpose(1, 2)
        K = self.w_k(k_in).view(B, Nk, self.n_heads, self.d_head).transpose(1, 2)
        V = self.w_v_disc(v_in).view(B, Nk, self.n_heads, self.d_head).transpose(1, 2)
        attn = self._scaled_attn(Q, K)
        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, Nq, D)
        return self.w_o_disc(out), attn

    def forward_inject(self, q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor):
        B, Nq, D = q_in.shape
        Nk = k_in.shape[1]
        g = torch.sigmoid(self.inj_gate).to(q_in.dtype)
        Q = (g * self.w_q(q_in) + (1.0 - g) * self.w_q_endo(q_in)).view(B, Nq, self.n_heads, self.d_head).transpose(1, 2)
        K = (g * self.w_k(k_in) + (1.0 - g) * self.w_k_endo(k_in)).view(B, Nk, self.n_heads, self.d_head).transpose(1, 2)
        V = self.w_v_inj(v_in).view(B, Nk, self.n_heads, self.d_head).transpose(1, 2)
        attn = self._scaled_attn(Q, K)
        out = torch.matmul(attn, V).transpose(1, 2).contiguous().view(B, Nq, D)
        return self.w_o_inj(out), attn


class DAGBackbone(nn.Module):
    """
    Faithful ICML 2026 DAG (Dual Correlation Network for Time Series Forecasting
    with Exogenous Variables, Qiu et al., arXiv:2509.14933):
    - TCM: Temporal Correlation Discovery (E_hist -> E_fut) + Injection onto x_hist
    - CCM: Channel Correlation Discovery (E_hist -> x_hist rec) + Injection onto E_fut
    - Gated Dual-Correlation Fusion
    """

    def __init__(
        self,
        seq_len: int = 168,
        pred_len: int = 24,
        exog_dim: int = 16,
        d_model: int = 80,
        d_ff: Optional[int] = None,
        patch_len: int = 12,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.exog_dim = exog_dim
        self.patch_len = patch_len
        self.pad_len = (patch_len - (seq_len % patch_len)) % patch_len
        self.padded_len = seq_len + self.pad_len
        self.n_patches = self.padded_len // patch_len
        self.d_model = d_model
        self.d_ff = (d_model * 2) if d_ff is None else d_ff

        # TCM
        self.tcm_patch_embed = nn.Linear(patch_len, d_model)
        self.tcm_pos = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        self.tcm_norm1 = nn.LayerNorm(d_model)
        self.tcm_attn = SharedQKAttention(d_model, n_heads=n_heads, dropout=dropout)
        self.tcm_norm2 = nn.LayerNorm(d_model)
        self.tcm_ffn_disc = nn.Sequential(
            nn.Linear(d_model, self.d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(self.d_ff, d_model)
        )
        self.tcm_ffn_inj = nn.Sequential(
            nn.Linear(d_model, self.d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(self.d_ff, d_model)
        )
        self.tcm_disc_head = nn.Linear(self.n_patches * d_model, pred_len)
        self.tcm_inj_head = nn.Linear(self.n_patches * d_model, pred_len)
        self.tcm_linear_skip = nn.Linear(seq_len, pred_len)

        # CCM
        self.ccm_exo_hist_enc = nn.Linear(seq_len, d_model)
        self.ccm_endo_hist_enc = nn.Linear(seq_len, d_model)
        self.ccm_exo_fut_enc = nn.Linear(pred_len, d_model)
        self.ccm_norm_e = nn.LayerNorm(d_model)
        self.ccm_norm_x = nn.LayerNorm(d_model)
        self.ccm_attn = SharedQKAttention(d_model, n_heads=n_heads, dropout=dropout)
        self.ccm_ffn_disc = nn.Sequential(
            nn.Linear(d_model, self.d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(self.d_ff, d_model)
        )
        self.ccm_ffn_inj = nn.Sequential(
            nn.Linear(d_model, self.d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(self.d_ff, d_model)
        )
        self.ccm_step_proj = nn.Linear(exog_dim, d_model)
        self.ccm_step_mlp = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.ccm_disc_seq_head = nn.Linear(d_model, seq_len)
        self.ccm_inj_seq_head = nn.Linear(d_model, pred_len)

        # Gated Dual-Correlation Fusion
        self.fusion_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, pred_len),
            nn.Sigmoid(),
        )

    def _pad_left(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_len == 0:
            return x
        return F.pad(x, (self.pad_len, 0), mode="replicate")

    def forward(
        self,
        x_hist_norm: torch.Tensor,
        E_hist: torch.Tensor,
        E_fut: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        B, L = x_hist_norm.shape
        D_e = E_hist.shape[-1]

        # 1. TCM: TCD (E_hist -> E_fut) + TCI (shared Q/K onto x_hist -> x_fut_tcm)
        e_t = self._pad_left(E_hist.transpose(1, 2).contiguous())  # [B, D_e, L_pad]
        e_patches = e_t.reshape(B * D_e, self.n_patches, self.patch_len)
        # Turing SM 7.5 (Tesla T4) gridDim safety: chunk B*D_e when B*D_e*n_heads > 32768 (bit-identical!)
        max_bd = max(1, 32768 // max(1, self.tcm_attn.n_heads))
        if e_patches.shape[0] <= max_bd:
            S_exo = self.tcm_patch_embed(e_patches) + self.tcm_pos
            S_n = self.tcm_norm1(S_exo)
            S_att, _ = self.tcm_attn.forward_discover(S_n, S_n, S_n)
            S_h = S_exo + S_att
            S_h = S_h + self.tcm_ffn_disc(self.tcm_norm2(S_h))
            E_fut_hat = self.tcm_disc_head(S_h.reshape(B * D_e, -1)).view(B, D_e, self.pred_len).transpose(1, 2)
        else:
            e_out_chunks = []
            for start in range(0, e_patches.shape[0], max_bd):
                ep = e_patches[start : start + max_bd]
                S_exo = self.tcm_patch_embed(ep) + self.tcm_pos
                S_n = self.tcm_norm1(S_exo)
                S_att, _ = self.tcm_attn.forward_discover(S_n, S_n, S_n)
                S_h = S_exo + S_att
                S_h = S_h + self.tcm_ffn_disc(self.tcm_norm2(S_h))
                e_out_chunks.append(self.tcm_disc_head(S_h.reshape(ep.shape[0], -1)))
            E_fut_hat = torch.cat(e_out_chunks, dim=0).view(B, D_e, self.pred_len).transpose(1, 2)

        x_p = self._pad_left(x_hist_norm.unsqueeze(1)).squeeze(1)
        x_patches = x_p.reshape(B, self.n_patches, self.patch_len)
        P_endo = self.tcm_patch_embed(x_patches) + self.tcm_pos
        P_n = self.tcm_norm1(P_endo)
        P_att, _ = self.tcm_attn.forward_inject(P_n, P_n, P_n)
        P_h = P_endo + P_att
        P_h = P_h + self.tcm_ffn_inj(self.tcm_norm2(P_h))
        x_fut_tcm = self.tcm_inj_head(P_h.reshape(B, -1)) + self.tcm_linear_skip(x_hist_norm)

        # 2. CCM: CCD (E_hist -> rec x_hist) + CCI (shared Q/K onto E_fut -> x_fut_ccm)
        U_exo_hist = self.ccm_norm_e(self.ccm_exo_hist_enc(E_hist.transpose(1, 2)))
        u_endo_hist = self.ccm_norm_x(self.ccm_endo_hist_enc(x_hist_norm.unsqueeze(1)))
        u_disc, attn_c_hist = self.ccm_attn.forward_discover(u_endo_hist, U_exo_hist, U_exo_hist)
        u_disc = u_disc + self.ccm_ffn_disc(u_disc)

        ch_weights = attn_c_hist.mean(dim=1).squeeze(1)  # [B, D_e]
        e_hist_step = self.ccm_step_proj(E_hist * (1.0 + ch_weights.unsqueeze(1))) + u_disc
        x_hist_rec = self.ccm_step_mlp(e_hist_step).squeeze(-1) + self.ccm_disc_seq_head(u_disc.squeeze(1))

        U_exo_fut = self.ccm_norm_e(self.ccm_exo_fut_enc(E_fut.transpose(1, 2)))
        u_inj, attn_c_fut = self.ccm_attn.forward_inject(u_endo_hist, U_exo_fut, U_exo_fut)
        u_inj = u_inj + self.ccm_ffn_inj(u_inj)
        ch_weights_fut = 0.5 * (ch_weights + attn_c_fut.mean(dim=1).squeeze(1))
        e_fut_step = self.ccm_step_proj(E_fut * (1.0 + ch_weights_fut.unsqueeze(1))) + u_inj
        x_fut_ccm = self.ccm_step_mlp(e_fut_step).squeeze(-1) + self.ccm_inj_seq_head(u_inj.squeeze(1))

        # 3. Gated Dual-Correlation Fusion
        g_fus = self.fusion_gate(torch.cat([P_h.mean(dim=1), u_inj.squeeze(1)], dim=-1))
        x_fut_hat = g_fus * x_fut_tcm + (1.0 - g_fus) * x_fut_ccm

        return {
            "x_fut_hat": x_fut_hat,
            "E_fut_hat": E_fut_hat,
            "x_hist_rec": x_hist_rec,
            "g_fus": g_fus,
        }


class DAGModel(nn.Module):
    """
    ICML 2026 DAG (and widened DAG-Large) operating on raw y_hist + ALL mixed covariates [E, S].
    """

    def __init__(
        self,
        seq_len: int = 168,
        pred_len: int = 24,
        c_s: int = 12,
        c_e: int = 18,
        d_model: int = 80,
        d_ff: Optional[int] = None,
        patch_len: int = 12,
        n_heads: int = 4,
        dropout: float = 0.1,
        e_cal_dim: int = 10,
        lam_t: float = 0.05,
        lam_c: float = 0.05,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.e_cal_dim = e_cal_dim
        self.revin = FP32RevIN1D(eps_norm=1e-2, affine=False)
        self.dag = DAGBackbone(
            seq_len=seq_len,
            pred_len=pred_len,
            exog_dim=c_e + c_s,
            d_model=d_model,
            d_ff=d_ff,
            patch_len=patch_len,
            n_heads=n_heads,
            dropout=dropout,
        )
        self.loss_weights = {
            "lam_t": lam_t,
            "lam_c": lam_c,
            "lam_nonneg": 0.0,
            "lam_decorr": 0.0,
        }

    def forward(
        self,
        y_hist: torch.Tensor,
        s_hist: torch.Tensor,
        s_fut: torch.Tensor,
        e_hist: torch.Tensor,
        e_fut: torch.Tensor,
        obs_hist: Optional[torch.Tensor] = None,
        protocol: str = "A",
        **kwargs,
    ) -> Dict[str, Any]:
        s_fut_use, e_fut_use = _mask_future_protocol_c(s_fut, e_fut, self.e_cal_dim, protocol)
        y_norm, stats = self.revin.normalize(y_hist)

        E_hist = torch.cat([e_hist, s_hist], dim=-1)
        E_fut = torch.cat([e_fut_use, s_fut_use], dim=-1)
        dag_out = self.dag(y_norm.to(E_hist.dtype), E_hist, E_fut)
        y_hat = self.revin.denormalize(dag_out["x_fut_hat"], stats)

        return _make_output_dict(
            y_hat=y_hat,
            aux_losses={
                "E_fut_hat": dag_out["E_fut_hat"],
                "E_fut_gt": E_fut,
                "x_hist_rec": dag_out["x_hist_rec"],
                "x_hist_norm_gt": y_norm,
                **self.loss_weights,
            },
        )


class DeSolarDAGModel(nn.Module):
    """
    Proposed DeSolar-DAG & all 6 strict single-variable orthogonal ablations:
      - desolar_dag (full)
      - desolar_dag_wo_bottleneck
      - desolar_dag_wo_identloss
      - desolar_dag_wo_decorr
      - desolar_dag_wo_nonneg
      - desolar_dag_wo_history_desolarize
      - desolar_dag_temp_derate
    Guarantees:
      - Exact mathematical degeneracy max|DeSolar-DAG(gamma_pv=0) - DAG_on_E| == 0.0
      - Seamless Protocol A / B / C operation (causal clearness persistence/AR head in Protocol C)
      - FP32-guarded RevIN, solar stats, g_PV gating, and recombination
    """

    def __init__(
        self,
        seq_len: int = 168,
        pred_len: int = 24,
        c_s: int = 12,
        c_e: int = 18,
        period: int = 24,
        patch_len: int = 12,
        d_model: int = 80,
        d_pv: int = 48,
        d_z: int = 16,
        n_heads: int = 4,
        dropout: float = 0.1,
        e_cal_dim: int = 10,
        temp_idx: Optional[int] = None,
        use_bottleneck: bool = True,
        history_desolarize: bool = True,
        use_temp_derate: bool = False,
        lam_t: float = 0.05,
        lam_c: float = 0.05,
        lam_nonneg: float = 0.10,
        lam_decorr: float = 0.02,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.c_s = c_s
        self.c_e = c_e
        self.period = period
        self.e_cal_dim = e_cal_dim
        self.use_bottleneck = use_bottleneck
        self.history_desolarize = history_desolarize
        self.use_temp_derate = use_temp_derate
        resolved_temp_idx = (e_cal_dim if e_cal_dim < c_e else max(0, c_e - 1)) if temp_idx is None else temp_idx

        self.revin = FP32RevIN1D(eps_norm=1e-2, affine=False)
        self.solar_net = SharedSolarOffsetNet(
            c_e=c_e,
            d_pv=d_pv,
            d_z=d_z,
            period=period,
            use_bottleneck=use_bottleneck,
            use_temp_derate=use_temp_derate,
            temp_idx=resolved_temp_idx,
        )
        self.clearness_head = CausalClearnessHead(period=period, d_hid=16)

        dag_exog_dim = c_e if use_bottleneck else (c_e + c_s)
        self.dag = DAGBackbone(
            seq_len=seq_len,
            pred_len=pred_len,
            exog_dim=dag_exog_dim,
            d_model=d_model,
            patch_len=patch_len,
            n_heads=n_heads,
            dropout=dropout,
        )
        self.loss_weights = {
            "lam_t": lam_t,
            "lam_c": lam_c,
            "lam_nonneg": lam_nonneg,
            "lam_decorr": lam_decorr,
        }

    def forward(
        self,
        y_hist: torch.Tensor,
        s_hist: torch.Tensor,
        s_fut: torch.Tensor,
        e_hist: torch.Tensor,
        e_fut: torch.Tensor,
        obs_hist: Optional[torch.Tensor] = None,
        protocol: str = "A",
        force_zero_pv: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        is_proto_c = protocol.upper() == "C"
        s_fut_masked, e_fut_use = _mask_future_protocol_c(s_fut, e_fut, self.e_cal_dim, protocol)

        # Module 1: Causal scale-covariant inductive feeder solar state
        kappa_hat, gamma_pv, z_pv = self.solar_net.infer_feeder_state(
            y_hist, s_hist, obs_hist=obs_hist, force_zero_pv=force_zero_pv
        )

        # Protocol C causal future sky reconstruction strictly from s_hist + deterministic astronomy
        if is_proto_c:
            s_fut_solar = self.clearness_head(s_hist, s_fut_masked)
        else:
            s_fut_solar = s_fut_masked

        # Module 2A: Weight-tied shared g_PV on history and future
        need_e_in_pv = (not self.use_bottleneck) or self.use_temp_derate
        p_hat_hist = self.solar_net.eval_solar(
            s_hist, kappa_hat, z_pv, e_seq=(e_hist if need_e_in_pv else None)
        )
        p_hat_fut = self.solar_net.eval_solar(
            s_fut_solar, kappa_hat, z_pv, e_seq=(e_fut_use if need_e_in_pv else None)
        )

        # Module 2B: History De-Solarization -> FP32 DeSolar-RevIN
        with _disable_autocast(y_hist.device):
            yf = y_hist.float()
            l_hat_hist = yf + p_hat_hist
            backbone_in = l_hat_hist if self.history_desolarize else yf
        l_hist_norm, stats = self.revin.normalize(backbone_in)

        # Module 3: Solar-blind ICML 2026 DAG load backbone (or mixed if w/o-Bottleneck)
        if self.use_bottleneck:
            E_hist = e_hist
            E_fut = e_fut_use
        else:
            E_hist = torch.cat([e_hist, s_hist], dim=-1)
            E_fut = torch.cat([e_fut_use, s_fut_masked], dim=-1)

        dag_out = self.dag(l_hist_norm.to(E_hist.dtype), E_hist, E_fut)

        # Inverse DeSolar-RevIN in physical scale-only space -> subtract p_hat_fut
        with _disable_autocast(y_hist.device):
            l_hat_fut = self.revin.denormalize(dag_out["x_fut_hat"], stats)
            y_hat_fut = l_hat_fut - p_hat_fut

        return _make_output_dict(
            y_hat=y_hat_fut,
            l_hat_fut=l_hat_fut,
            p_hat_fut=p_hat_fut,
            l_hat_hist=l_hat_hist,
            p_hat_hist=p_hat_hist,
            kappa_hat=kappa_hat,
            gamma_pv=gamma_pv,
            aux_losses={
                "E_fut_hat": dag_out["E_fut_hat"],
                "E_fut_gt": E_fut,
                "x_hist_rec": dag_out["x_hist_rec"],
                "x_hist_norm_gt": l_hist_norm,
                **self.loss_weights,
            },
        )


# =============================================================================
# 4. Neural baselines
# =============================================================================

# --- 4.1 DLinear (AAAI 2023) + SharedFutureExogHead ---

class DLinearModel(nn.Module):
    """AAAI 2023 DLinear (moving-average seasonal/trend linear decomposition) + SharedFutureExogHead."""

    def __init__(
        self,
        seq_len: int = 168,
        pred_len: int = 24,
        c_s: int = 12,
        c_e: int = 18,
        e_cal_dim: int = 10,
        kernel_size: int = 25,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.e_cal_dim = e_cal_dim
        k = min(kernel_size, seq_len if seq_len % 2 == 1 else seq_len - 1)
        k = max(3, k | 1)
        self.pad = (k - 1) // 2
        self.revin = FP32RevIN1D(eps_norm=1e-2, affine=False)
        self.avg = nn.AvgPool1d(kernel_size=k, stride=1, padding=0)
        self.lin_seasonal = nn.Linear(seq_len, pred_len)
        self.lin_trend = nn.Linear(seq_len, pred_len)
        self.future_head = SharedFutureExogHead(exog_dim=c_e + c_s, dropout=dropout)

    def forward(
        self,
        y_hist: torch.Tensor,
        s_hist: torch.Tensor,
        s_fut: torch.Tensor,
        e_hist: torch.Tensor,
        e_fut: torch.Tensor,
        obs_hist: Optional[torch.Tensor] = None,
        protocol: str = "A",
        **kwargs,
    ) -> Dict[str, Any]:
        s_fut_use, e_fut_use = _mask_future_protocol_c(s_fut, e_fut, self.e_cal_dim, protocol)
        y_norm, stats = self.revin.normalize(y_hist)

        x = y_norm.to(self.lin_seasonal.weight.dtype).unsqueeze(1)  # [B, 1, L]
        trend = self.avg(F.pad(x, (self.pad, self.pad), mode="replicate")).squeeze(1)
        seasonal = x.squeeze(1) - trend
        y_base_norm = self.lin_seasonal(seasonal) + self.lin_trend(trend)
        y_base = self.revin.denormalize(y_base_norm, stats)

        X_hist = torch.cat([e_hist, s_hist], dim=-1)
        X_fut = torch.cat([e_fut_use, s_fut_use], dim=-1)
        y_hat = y_base + self.future_head(y_hist, X_hist, X_fut)
        return _make_output_dict(y_hat=y_hat)


# --- 4.2 TiDE (TMLR 2023 — Native Future Covariate Dense Encoder-Decoder) ---

class TiDEResBlock(nn.Module):
    """Residual dense block from Das et al., TMLR 2023 (TiDE)."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        dropout: float = 0.1,
        use_norm: bool = True,
    ):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        # Only apply LayerNorm when out_dim > 1; LayerNorm(1) collapses scalar output to a constant bias!
        self.norm = nn.LayerNorm(out_dim) if (use_norm and out_dim > 1) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.fc2(F.relu(self.fc1(x))))
        return self.norm(h + self.skip(x))


class TiDEModel(nn.Module):
    """TMLR 2023 TiDE: Dense Residual Encoder-Decoder natively fusing historical & future covariates."""

    def __init__(
        self,
        seq_len: int = 168,
        pred_len: int = 24,
        c_s: int = 12,
        c_e: int = 18,
        e_cal_dim: int = 10,
        hidden_dim: int = 128,
        r_hat: int = 8,
        p_dec: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.e_cal_dim = e_cal_dim
        self.p_dec = p_dec
        exog_dim = c_e + c_s

        self.revin = FP32RevIN1D(eps_norm=1e-2, affine=False)
        self.feat_proj = TiDEResBlock(exog_dim, max(32, r_hat * 4), r_hat, dropout=dropout)

        enc_in_dim = seq_len + (seq_len + pred_len) * r_hat
        self.encoder = nn.Sequential(
            TiDEResBlock(enc_in_dim, hidden_dim, hidden_dim, dropout=dropout),
            TiDEResBlock(hidden_dim, hidden_dim, hidden_dim, dropout=dropout),
        )
        self.dense_decoder = TiDEResBlock(hidden_dim, hidden_dim, pred_len * p_dec, dropout=dropout)
        self.temporal_decoder = TiDEResBlock(p_dec + r_hat, max(32, p_dec * 2), 1, dropout=dropout, use_norm=False)
        self.global_skip = nn.Linear(seq_len, pred_len)

    def forward(
        self,
        y_hist: torch.Tensor,
        s_hist: torch.Tensor,
        s_fut: torch.Tensor,
        e_hist: torch.Tensor,
        e_fut: torch.Tensor,
        obs_hist: Optional[torch.Tensor] = None,
        protocol: str = "A",
        **kwargs,
    ) -> Dict[str, Any]:
        s_fut_use, e_fut_use = _mask_future_protocol_c(s_fut, e_fut, self.e_cal_dim, protocol)
        y_norm, stats = self.revin.normalize(y_hist)

        X_hist = torch.cat([e_hist, s_hist], dim=-1)
        X_fut = torch.cat([e_fut_use, s_fut_use], dim=-1)
        proj_h = self.feat_proj(X_hist)  # [B, L, r_hat]
        proj_f = self.feat_proj(X_fut)   # [B, H, r_hat]

        B = y_hist.shape[0]
        y_in = y_norm.to(proj_h.dtype)
        enc_in = torch.cat([y_in, proj_h.reshape(B, -1), proj_f.reshape(B, -1)], dim=-1)
        enc_out = self.encoder(enc_in)
        dec_feat = self.dense_decoder(enc_out).view(B, self.pred_len, self.p_dec)
        y_dec = self.temporal_decoder(torch.cat([dec_feat, proj_f], dim=-1)).squeeze(-1)
        y_out_norm = y_dec + self.global_skip(y_in)

        y_hat = self.revin.denormalize(y_out_norm, stats)
        return _make_output_dict(y_hat=y_hat)


# --- 4.3 PatchTST (ICLR 2023) + SharedFutureExogHead ---

class PatchTSTModel(nn.Module):
    """ICLR 2023 PatchTST (channel-independent overlapping patched Transformer) + SharedFutureExogHead."""

    def __init__(
        self,
        seq_len: int = 168,
        pred_len: int = 24,
        c_s: int = 12,
        c_e: int = 18,
        e_cal_dim: int = 10,
        patch_len: int = 24,
        stride: int = 12,
        d_model: int = 96,
        n_heads: int = 4,
        e_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.e_cal_dim = e_cal_dim
        self.patch_len = min(patch_len, seq_len)
        self.stride = max(1, min(stride, self.patch_len))
        rem = (seq_len - self.patch_len) % self.stride
        self.pad_len = (self.stride - rem) % self.stride
        self.n_patches = (seq_len + self.pad_len - self.patch_len) // self.stride + 1

        self.revin = FP32RevIN1D(eps_norm=1e-2, affine=False)
        self.patch_emb = nn.Linear(self.patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=e_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(self.n_patches * d_model, pred_len)
        self.future_head = SharedFutureExogHead(exog_dim=c_e + c_s, dropout=dropout)

    def forward(
        self,
        y_hist: torch.Tensor,
        s_hist: torch.Tensor,
        s_fut: torch.Tensor,
        e_hist: torch.Tensor,
        e_fut: torch.Tensor,
        obs_hist: Optional[torch.Tensor] = None,
        protocol: str = "A",
        **kwargs,
    ) -> Dict[str, Any]:
        s_fut_use, e_fut_use = _mask_future_protocol_c(s_fut, e_fut, self.e_cal_dim, protocol)
        y_norm, stats = self.revin.normalize(y_hist)

        x = y_norm.to(self.patch_emb.weight.dtype)
        if self.pad_len > 0:
            x = F.pad(x.unsqueeze(1), (self.pad_len, 0), mode="replicate").squeeze(1)
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # [B, P, patch_len]
        z = self.patch_emb(patches) + self.pos_emb
        z = self.final_norm(self.encoder(z)).reshape(y_hist.shape[0], -1)
        y_base = self.revin.denormalize(self.head(z), stats)

        X_hist = torch.cat([e_hist, s_hist], dim=-1)
        X_fut = torch.cat([e_fut_use, s_fut_use], dim=-1)
        y_hat = y_base + self.future_head(y_hist, X_hist, X_fut)
        return _make_output_dict(y_hat=y_hat)


# --- 4.4 iTransformer (ICLR 2024 Spotlight) + SharedFutureExogHead ---

class iTransformerModel(nn.Module):
    """
    ICLR 2024 Spotlight iTransformer: per-feeder variate tokenization over [y_hist, X_hist]
    + inverted variate self-attention (inductive across unseen substations) + SharedFutureExogHead.
    """

    def __init__(
        self,
        seq_len: int = 168,
        pred_len: int = 24,
        c_s: int = 12,
        c_e: int = 18,
        e_cal_dim: int = 10,
        d_model: int = 128,
        n_heads: int = 4,
        e_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.e_cal_dim = e_cal_dim
        self.revin = FP32RevIN1D(eps_norm=1e-2, affine=False)
        self.var_emb = nn.Linear(seq_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=e_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, pred_len)
        self.future_head = SharedFutureExogHead(exog_dim=c_e + c_s, dropout=dropout)

    def forward(
        self,
        y_hist: torch.Tensor,
        s_hist: torch.Tensor,
        s_fut: torch.Tensor,
        e_hist: torch.Tensor,
        e_fut: torch.Tensor,
        obs_hist: Optional[torch.Tensor] = None,
        protocol: str = "A",
        **kwargs,
    ) -> Dict[str, Any]:
        s_fut_use, e_fut_use = _mask_future_protocol_c(s_fut, e_fut, self.e_cal_dim, protocol)
        y_norm, stats = self.revin.normalize(y_hist)

        X_hist = torch.cat([e_hist, s_hist], dim=-1)  # [B, L, D_ex]
        X_fut = torch.cat([e_fut_use, s_fut_use], dim=-1)
        # Variate tokens: token 0 is normalized target y_hist, tokens 1..D_ex are historical covariates
        var_series = torch.cat([y_norm.to(X_hist.dtype).unsqueeze(1), X_hist.transpose(1, 2)], dim=1)
        z = self.final_norm(self.encoder(self.var_emb(var_series)))  # [B, 1 + D_ex, d_model]
        y_base = self.revin.denormalize(self.head(z[:, 0, :]), stats)

        y_hat = y_base + self.future_head(y_hist, X_hist, X_fut)
        return _make_output_dict(y_hat=y_hat)


# --- 4.5 TimeXer (NeurIPS 2024) + SharedFutureExogHead ---

class TimeXerEncoderLayer(nn.Module):
    """
    NeurIPS 2024 TimeXer layer:
    1) Self-attention across [endogenous patches, global bridge token]
    2) Cross-attention where ONLY the global bridge token queries historical exogenous variate tokens
    3) Position-wise FFN
    """

    def __init__(self, d_model: int = 96, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_glb = nn.LayerNorm(d_model)
        self.norm_exo = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, endo_tokens: torch.Tensor, exo_tokens: torch.Tensor) -> torch.Tensor:
        # endo_tokens: [B, M + 1, d_model] where last token is global bridge token
        en = self.norm1(endo_tokens)
        sa_out, _ = self.self_attn(en, en, en, need_weights=False)
        x = endo_tokens + self.drop(sa_out)

        glb = x[:, -1:, :]  # [B, 1, d_model]
        exo_n = self.norm_exo(exo_tokens)
        ca_out, _ = self.cross_attn(self.norm_glb(glb), exo_n, exo_n, need_weights=False)
        glb_updated = glb + self.drop(ca_out)

        x = torch.cat([x[:, :-1, :], glb_updated], dim=1)
        x = x + self.ffn(self.norm2(x))
        return x


class TimeXerModel(nn.Module):
    """NeurIPS 2024 TimeXer (endogenous patching + global bridge token cross-attention) + SharedFutureExogHead."""

    def __init__(
        self,
        seq_len: int = 168,
        pred_len: int = 24,
        c_s: int = 12,
        c_e: int = 18,
        e_cal_dim: int = 10,
        patch_len: int = 12,
        d_model: int = 96,
        n_heads: int = 4,
        e_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.e_cal_dim = e_cal_dim
        self.patch_len = patch_len
        self.pad_len = (patch_len - (seq_len % patch_len)) % patch_len
        self.n_patches = (seq_len + self.pad_len) // patch_len

        self.revin = FP32RevIN1D(eps_norm=1e-2, affine=False)
        self.patch_emb = nn.Linear(patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        self.glb_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.exo_emb = nn.Linear(seq_len, d_model)

        self.layers = nn.ModuleList([
            TimeXerEncoderLayer(d_model=d_model, n_heads=n_heads, dropout=dropout)
            for _ in range(e_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear((self.n_patches + 1) * d_model, pred_len)
        self.future_head = SharedFutureExogHead(exog_dim=c_e + c_s, dropout=dropout)

    def forward(
        self,
        y_hist: torch.Tensor,
        s_hist: torch.Tensor,
        s_fut: torch.Tensor,
        e_hist: torch.Tensor,
        e_fut: torch.Tensor,
        obs_hist: Optional[torch.Tensor] = None,
        protocol: str = "A",
        **kwargs,
    ) -> Dict[str, Any]:
        s_fut_use, e_fut_use = _mask_future_protocol_c(s_fut, e_fut, self.e_cal_dim, protocol)
        y_norm, stats = self.revin.normalize(y_hist)

        B = y_hist.shape[0]
        X_hist = torch.cat([e_hist, s_hist], dim=-1)
        X_fut = torch.cat([e_fut_use, s_fut_use], dim=-1)

        y_p = y_norm.to(X_hist.dtype)
        if self.pad_len > 0:
            y_p = F.pad(y_p.unsqueeze(1), (self.pad_len, 0), mode="replicate").squeeze(1)
        patches = y_p.reshape(B, self.n_patches, self.patch_len)
        endo = self.patch_emb(patches) + self.pos_emb
        glb = self.glb_token.expand(B, 1, -1)
        endo_tokens = torch.cat([endo, glb], dim=1)  # [B, M + 1, d_model]
        exo_tokens = self.exo_emb(X_hist.transpose(1, 2))  # [B, D_ex, d_model]

        for lyr in self.layers:
            endo_tokens = lyr(endo_tokens, exo_tokens)
        z = self.final_norm(endo_tokens).reshape(B, -1)
        y_base = self.revin.denormalize(self.head(z), stats)

        y_hat = y_base + self.future_head(y_hist, X_hist, X_fut)
        return _make_output_dict(y_hat=y_hat)


# --- 4.6 TimeKAN (ICLR 2025) + SharedFutureExogHead ---

def _freq_upsample_fp32(x: torch.Tensor, target_len: int) -> torch.Tensor:
    """Parseval-consistent FP32 FFT zero-padded frequency interpolation (ICLR 2025 TimeKAN)."""
    src_len = x.shape[-1]
    if src_len == target_len:
        return x
    xf = torch.fft.rfft(x, dim=-1)
    target_freq = target_len // 2 + 1
    out_f = torch.zeros(x.shape[0], x.shape[1], target_freq, dtype=xf.dtype, device=x.device)
    copy_k = min(xf.shape[-1], target_freq)
    out_f[..., :copy_k] = xf[..., :copy_k]
    return torch.fft.irfft(out_f, n=target_len, dim=-1) * (float(target_len) / float(src_len))


class ChebyKANLinear(nn.Module):
    """
    AMP-safe Multi-order Chebyshev KAN linear layer (ICLR 2025 TimeKAN).
    Uses tanh clamping + explicit FP32 recurrence T_k = 2*x*T_{k-1} - T_{k-2} (NO acos!)
    so gradients remain smooth and finite everywhere under FP16/BF16 AMP.
    """

    def __init__(self, in_features: int, out_features: int, degree: int = 3):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.degree = degree
        self.cheby_coeffs = nn.Parameter(torch.empty(in_features, out_features, degree + 1))
        nn.init.normal_(self.cheby_coeffs, mean=0.0, std=1.0 / math.sqrt(in_features * (degree + 1)))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        with _disable_autocast(x.device):
            x32 = torch.tanh(x.float())
            t_list = [torch.ones_like(x32), x32]
            for _ in range(2, self.degree + 1):
                t_list.append(2.0 * x32 * t_list[-1] - t_list[-2])
            T = torch.stack(t_list, dim=-1)  # [..., in_features, degree + 1]
            y = torch.einsum("...id,iod->...o", T, self.cheby_coeffs.float()) + self.bias.float()
        return y.to(orig_dtype)


class MKANBlock(nn.Module):
    """Multi-order Chebyshev KAN block (depthwise temporal conv + ChebyKAN channel mixing)."""

    def __init__(self, d_model: int, degree: int = 3, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.dw_conv = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2, groups=d_model)
        self.kan1 = ChebyKANLinear(d_model, d_model, degree=degree)
        self.norm2 = nn.LayerNorm(d_model)
        self.kan2 = ChebyKANLinear(d_model, d_model, degree=degree)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, d_model, L_s]
        h = self.norm1(x.transpose(1, 2)).transpose(1, 2)
        h = self.dw_conv(h)
        h = self.kan1(h.transpose(1, 2)).transpose(1, 2)
        x = x + self.drop(h)
        h2 = self.kan2(self.norm2(x.transpose(1, 2))).transpose(1, 2)
        return x + self.drop(h2)


class TimeKANModel(nn.Module):
    """
    ICLR 2025 TimeKAN: Cascaded Frequency Decomposition (CFD) + Multi-order Chebyshev KAN
    (M-KAN) + Bottom-Up Frequency Mixing + SharedFutureExogHead.
    """

    def __init__(
        self,
        seq_len: int = 168,
        pred_len: int = 24,
        c_s: int = 12,
        c_e: int = 18,
        e_cal_dim: int = 10,
        d_model: int = 48,
        e_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.e_cal_dim = e_cal_dim
        self.scale_lens = [seq_len, max(4, seq_len // 2), max(4, seq_len // 4)]
        self.degrees = [4, 3, 2]  # Higher Chebyshev order for finer high-frequency bands
        self.revin = FP32RevIN1D(eps_norm=1e-2, affine=False)

        self.in_projs = nn.ModuleList([nn.Conv1d(1, d_model, kernel_size=1) for _ in self.scale_lens])
        self.layers = nn.ModuleList([
            nn.ModuleList([
                MKANBlock(d_model=d_model, degree=deg, dropout=dropout)
                for deg in self.degrees
            ])
            for _ in range(e_layers)
        ])
        self.out_projs = nn.ModuleList([nn.Conv1d(d_model, 1, kernel_size=1) for _ in self.scale_lens])
        self.pred_heads = nn.ModuleList([nn.Linear(sl, pred_len) for sl in self.scale_lens])
        self.future_head = SharedFutureExogHead(exog_dim=c_e + c_s, dropout=dropout)

    def forward(
        self,
        y_hist: torch.Tensor,
        s_hist: torch.Tensor,
        s_fut: torch.Tensor,
        e_hist: torch.Tensor,
        e_fut: torch.Tensor,
        obs_hist: Optional[torch.Tensor] = None,
        protocol: str = "A",
        **kwargs,
    ) -> Dict[str, Any]:
        s_fut_use, e_fut_use = _mask_future_protocol_c(s_fut, e_fut, self.e_cal_dim, protocol)
        y_norm, stats = self.revin.normalize(y_hist)

        # Cascaded multi-scale downsampling + FP32 FFT Cascaded Frequency Decomposition (CFD)
        with _disable_autocast(y_hist.device):
            x0 = y_norm.float().unsqueeze(1)  # [B, 1, L]
            x1 = F.avg_pool1d(x0, kernel_size=2, stride=2)
            x2 = F.avg_pool1d(x1, kernel_size=2, stride=2)
            raw_levels = [x0, x1, x2]

            # High-frequency residuals + lowest frequency base
            bands = [
                raw_levels[0] - _freq_upsample_fp32(raw_levels[1], self.scale_lens[0]),
                raw_levels[1] - _freq_upsample_fp32(raw_levels[2], self.scale_lens[1]),
                raw_levels[2],
            ]

        work_dtype = self.in_projs[0].weight.dtype
        hs = [proj(b.to(work_dtype)) for proj, b in zip(self.in_projs, bands)]

        # Multi-order Chebyshev KAN blocks + bottom-up FP32 frequency mixing
        for layer_blocks in self.layers:
            hs = [blk(h) for blk, h in zip(layer_blocks, hs)]
            with _disable_autocast(y_hist.device):
                h2_f = hs[2].float()
                h1_f = hs[1].float() + _freq_upsample_fp32(h2_f, self.scale_lens[1])
                h0_f = hs[0].float() + _freq_upsample_fp32(h1_f, self.scale_lens[0])
            hs = [h0_f.to(work_dtype), h1_f.to(work_dtype), h2_f.to(work_dtype)]

        preds = [
            head(out_p(h).squeeze(1))
            for head, out_p, h in zip(self.pred_heads, self.out_projs, hs)
        ]
        y_base = self.revin.denormalize(sum(preds) / float(len(preds)), stats)

        X_hist = torch.cat([e_hist, s_hist], dim=-1)
        X_fut = torch.cat([e_fut_use, s_fut_use], dim=-1)
        y_hat = y_base + self.future_head(y_hist, X_hist, X_fut)
        return _make_output_dict(y_hat=y_hat)


# --- 4.7 SRSNet (NeurIPS 2025 Spotlight) + SharedFutureExogHead ---

class SRSNetModel(nn.Module):
    """
    NeurIPS 2025 Spotlight SRSNet (Selective Representation Space):
    - Stride-1 candidate patch extraction + learnable candidate scorer & differentiable top-K selection
    - Chronological dynamic reassembly with position embeddings
    - Token + Channel MLP-Mixer representation blocks + adaptive fusion with raw linear branch
    - SharedFutureExogHead for shared access to future covariates
    """

    def __init__(
        self,
        seq_len: int = 168,
        pred_len: int = 24,
        c_s: int = 12,
        c_e: int = 18,
        e_cal_dim: int = 10,
        patch_len: int = 12,
        d_model: int = 96,
        e_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.e_cal_dim = e_cal_dim
        self.patch_len = min(patch_len, seq_len)
        self.n_cand = seq_len - self.patch_len + 1
        self.k_sel = max(4, min(self.n_cand, seq_len // self.patch_len))

        self.revin = FP32RevIN1D(eps_norm=1e-2, affine=False)

        # Learnable selective patching scorer
        self.cand_pos = nn.Parameter(torch.randn(1, self.n_cand, 1) * 0.02)
        self.scorer = nn.Sequential(
            nn.Linear(self.patch_len, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.patch_emb = nn.Linear(self.patch_len, d_model)
        self.reasm_pos = nn.Parameter(torch.randn(1, self.n_cand, d_model) * 0.02)

        # Lightweight MLP-Mixer blocks over dynamically reassembled tokens (no quadratic attention)
        self.token_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(e_layers)])
        self.token_mixers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.k_sel, self.k_sel * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.k_sel * 2, self.k_sel),
                nn.Dropout(dropout),
            )
            for _ in range(e_layers)
        ])
        self.chan_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(e_layers)])
        self.chan_mixers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model),
                nn.Dropout(dropout),
            )
            for _ in range(e_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model)
        self.sel_head = nn.Linear(self.k_sel * d_model, pred_len)
        self.raw_head = nn.Linear(seq_len, pred_len)
        self.fusion_gate = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, pred_len),
            nn.Sigmoid(),
        )
        self.future_head = SharedFutureExogHead(exog_dim=c_e + c_s, dropout=dropout)

    def forward(
        self,
        y_hist: torch.Tensor,
        s_hist: torch.Tensor,
        s_fut: torch.Tensor,
        e_hist: torch.Tensor,
        e_fut: torch.Tensor,
        obs_hist: Optional[torch.Tensor] = None,
        protocol: str = "A",
        **kwargs,
    ) -> Dict[str, Any]:
        s_fut_use, e_fut_use = _mask_future_protocol_c(s_fut, e_fut, self.e_cal_dim, protocol)
        y_norm, stats = self.revin.normalize(y_hist)

        B = y_hist.shape[0]
        x = y_norm.to(self.patch_emb.weight.dtype)
        # 1. Stride-1 candidate patches [B, N_cand, P]
        cands = x.unfold(dimension=-1, size=self.patch_len, step=1)
        scores = (self.scorer(cands) + self.cand_pos).squeeze(-1)  # [B, N_cand]

        # 2. Top-K selective patching + chronological dynamic reassembly
        top_scores, top_idx = torch.topk(scores, k=self.k_sel, dim=-1)  # [B, K]
        order = torch.argsort(top_idx, dim=-1)
        sel_idx = torch.gather(top_idx, dim=-1, index=order)            # chronological [B, K]
        sel_scores = torch.gather(top_scores, dim=-1, index=order)      # [B, K]
        sel_weights = F.softmax(sel_scores.float(), dim=-1).to(x.dtype) # smooth grad to scorer

        idx_p = sel_idx.unsqueeze(-1).expand(B, self.k_sel, self.patch_len)
        sel_patches = torch.gather(cands, dim=1, index=idx_p)           # [B, K, P]

        pos_bank = self.reasm_pos.expand(B, -1, -1)
        idx_d = sel_idx.unsqueeze(-1).expand(B, self.k_sel, pos_bank.shape[-1])
        sel_pos = torch.gather(pos_bank, dim=1, index=idx_d)            # [B, K, d_model]

        z = (self.patch_emb(sel_patches) + sel_pos) * (1.0 + sel_weights.unsqueeze(-1))

        # 3. Selective Representation Space mixing + Adaptive Fusion
        for tn, tm, cn, cm in zip(self.token_norms, self.token_mixers, self.chan_norms, self.chan_mixers):
            z = z + tm(tn(z).transpose(1, 2)).transpose(1, 2)
            z = z + cm(cn(z))
        z = self.final_norm(z)

        y_sel = self.sel_head(z.reshape(B, -1))
        y_raw = self.raw_head(x)
        gate = self.fusion_gate(z.mean(dim=1))
        y_base = self.revin.denormalize(gate * y_sel + (1.0 - gate) * y_raw, stats)

        X_hist = torch.cat([e_hist, s_hist], dim=-1)
        X_fut = torch.cat([e_fut_use, s_fut_use], dim=-1)
        y_hat = y_base + self.future_head(y_hist, X_hist, X_fut)
        return _make_output_dict(y_hat=y_hat)


# =============================================================================
# 5. Unified FP32 Masked Loss Function (Module 4)
# =============================================================================

def compute_model_loss(
    out: Dict[str, Any],
    y_fut: torch.Tensor,
    obs_fut: Optional[torch.Tensor] = None,
    y_hist: Optional[torch.Tensor] = None,
    obs_hist: Optional[torch.Tensor] = None,
    s_hist: Optional[torch.Tensor] = None,
    lam_t: Optional[float] = None,
    lam_c: Optional[float] = None,
    lam_nonneg: Optional[float] = None,
    lam_decorr: Optional[float] = None,
    eps_var: float = 1e-3,
    **kwargs,
) -> Dict[str, torch.Tensor]:
    """
    Unified FP32-forced, obs_mask-guarded loss computation for ALL 10 neural models & 6 ablations.
    - Reads canonical model/ablation weights from out["aux_losses"] when lam_* arguments are None.
    - Strictly enforces obs_fut == 1 and obs_hist == 1 masking (0% imputed points scored!).
    - Computes:
        1) Masked Smooth Charbonnier-L1 net-load loss (L_pred)
        2) ICML 2026 DAG temporal discovery loss (L_t)
        3) ICML 2026 DAG stop-gradient masked channel reconstruction loss (L_c)
        4) Masked soft gross-load non-negativity loss (L_nonneg)
        5) Thermally-orthogonal stop-gradient variance-normalized clearness-index
           cloud-shock decorrelation loss (L_decorr)
    """
    y_hat_raw = out["y_hat"]
    device = y_hat_raw.device
    aux = out.get("aux_losses") or {}

    w_t = float(aux.get("lam_t", 0.0) if lam_t is None else lam_t)
    w_c = float(aux.get("lam_c", 0.0) if lam_c is None else lam_c)
    w_nn = float(aux.get("lam_nonneg", 0.0) if lam_nonneg is None else lam_nonneg)
    w_dc = float(aux.get("lam_decorr", 0.0) if lam_decorr is None else lam_decorr)

    with _disable_autocast(device):
        y_hat = y_hat_raw.float()
        y_gt = y_fut.float()
        zero = torch.zeros((), device=device, dtype=torch.float32)

        m_fut = torch.ones_like(y_gt) if obs_fut is None else (obs_fut.float() > 0.5).float()
        m_fut = m_fut * torch.isfinite(y_gt).float()
        y_gt = torch.nan_to_num(y_gt, nan=0.0, posinf=0.0, neginf=0.0)

        # 1. Masked Smooth Charbonnier-L1 net-load loss
        err = y_hat - y_gt
        charb = torch.sqrt(err * err + 1e-4) - 1e-2
        l_pred = (charb * m_fut).sum() / (m_fut.sum() + 1e-4)

        # 2. DAG Temporal Correlation Discovery loss L_t
        if w_t > 0.0 and ("E_fut_hat" in aux) and ("E_fut_gt" in aux):
            l_t = F.l1_loss(aux["E_fut_hat"].float(), aux["E_fut_gt"].float())
        else:
            l_t = zero

        # 3. DAG Channel Correlation Discovery loss L_c (strictly stop-grad + obs_hist masked)
        if w_c > 0.0 and ("x_hist_rec" in aux) and ("x_hist_norm_gt" in aux):
            x_rec = aux["x_hist_rec"].float()
            x_gt = aux["x_hist_norm_gt"].float().detach()
            m_hist_c = torch.ones_like(x_gt) if obs_hist is None else (obs_hist.float() > 0.5).float()
            l_c = (torch.abs(x_rec - x_gt) * m_hist_c).sum() / (m_hist_c.sum() + 1e-4)
        else:
            l_c = zero

        # 4. Soft Gross-Load Non-Negativity Loss L_nonneg (bidirectional hist + fut, obs-masked)
        l_hat_hist = out.get("l_hat_hist")
        l_hat_fut = out.get("l_hat_fut")
        if w_nn > 0.0 and (l_hat_hist is not None) and (l_hat_fut is not None):
            lh = l_hat_hist.float()
            lf = l_hat_fut.float()
            m_hist = torch.ones_like(lh) if obs_hist is None else (obs_hist.float() > 0.5).float()
            nn_hist = (F.relu(-lh) * m_hist).sum() / (m_hist.sum() + 1e-4)
            nn_fut = (F.relu(-lf) * m_fut).sum() / (m_fut.sum() + 1e-4)
            l_nonneg = nn_hist + nn_fut
        else:
            l_nonneg = zero

        # 5. Thermally-Orthogonal Clearness-Index Cloud-Shock Decorrelation Loss L_decorr
        if w_dc > 0.0 and (l_hat_hist is not None) and (s_hist is not None):
            lh = l_hat_hist.float()
            sf = s_hist.float()
            m_hist = torch.ones_like(lh) if obs_hist is None else (obs_hist.float() > 0.5).float()

            I_tot = sf[..., 0].clamp(min=0.0) + sf[..., 1].clamp(min=0.0)
            G_cs = sf[..., 3].clamp(min=0.0)
            m_sun = (sf[..., 11] > 0.5).float()
            m_day = m_hist * m_sun

            k_est = (I_tot / (G_cs + 0.05)).clamp(0.0, 1.2)
            dk = k_est[:, 1:] - k_est[:, :-1]
            dI_cld = dk * (0.5 * (G_cs[:, 1:] + G_cs[:, :-1]))
            dl = lh[:, 1:] - lh[:, :-1]
            m_pair = m_day[:, 1:] * m_day[:, :-1]
            n_p = m_pair.sum(dim=1) + 1e-4

            dl_c = (dl - (dl * m_pair).sum(dim=1, keepdim=True) / n_p.unsqueeze(1)) * m_pair
            dI_c = (dI_cld - (dI_cld * m_pair).sum(dim=1, keepdim=True) / n_p.unsqueeze(1)) * m_pair
            cov_c = (dl_c * dI_c).sum(dim=1) / n_p
            v_dl = (dl_c * dl_c).sum(dim=1) / n_p
            v_dI = (dI_c * dI_c).sum(dim=1) / n_p
            gate_dI = v_dI / (v_dI + eps_var)
            l_decorr = (((cov_c * cov_c) / ((v_dl.detach() + eps_var) * (v_dI + eps_var))) * gate_dI).mean()
        else:
            l_decorr = zero

        total = l_pred + w_t * l_t + w_c * l_c + w_nn * l_nonneg + w_dc * l_decorr
        return {
            "total": total,
            "pred": l_pred,
            "l_t": l_t,
            "l_c": l_c,
            "nonneg": l_nonneg,
            "decorr": l_decorr,
        }


# =============================================================================
# 6. Standardized Model Factory Registry
# =============================================================================

def build_model(
    model_name: str,
    seq_len: int,
    pred_len: int,
    c_s: int = 12,
    c_e: int = 18,
    period: int = 24,
    patch_len: int = 12,
    d_model: int = 80,
    **kwargs,
) -> nn.Module:
    """
    Build any of the 10 neural models or 6 DeSolar-DAG orthogonal ablations.

    Optional kwargs:
      - e_cal_dim (int, default 10; alias cal_dim): leading deterministic calendar channels in E_feats
      - temp_idx (int, optional): temperature channel index in E_feats (defaults to e_cal_dim=10)
      - dropout (float, default 0.1)
      - n_heads (int, default 4)
      - d_pv (int, default 48)
    """
    name = model_name.strip().lower()
    e_cal_dim = int(kwargs.get("e_cal_dim", kwargs.get("cal_dim", 10)))
    temp_idx = kwargs.get("temp_idx", None)
    dropout = float(kwargs.get("dropout", 0.1))
    n_heads = int(kwargs.get("n_heads", 4))
    d_pv = int(kwargs.get("d_pv", 48))

    if name == "dlinear":
        return DLinearModel(
            seq_len=seq_len, pred_len=pred_len, c_s=c_s, c_e=c_e,
            e_cal_dim=e_cal_dim, dropout=dropout,
        )

    if name == "tide":
        return TiDEModel(
            seq_len=seq_len, pred_len=pred_len, c_s=c_s, c_e=c_e,
            e_cal_dim=e_cal_dim, dropout=dropout,
        )

    if name == "patchtst":
        return PatchTSTModel(
            seq_len=seq_len, pred_len=pred_len, c_s=c_s, c_e=c_e,
            e_cal_dim=e_cal_dim, patch_len=max(12, patch_len * 2 if patch_len <= 12 else patch_len),
            stride=patch_len, d_model=96, n_heads=n_heads, e_layers=2, dropout=dropout,
        )

    if name == "itransformer":
        return iTransformerModel(
            seq_len=seq_len, pred_len=pred_len, c_s=c_s, c_e=c_e,
            e_cal_dim=e_cal_dim, d_model=128, n_heads=n_heads, e_layers=2, dropout=dropout,
        )

    if name == "timexer":
        return TimeXerModel(
            seq_len=seq_len, pred_len=pred_len, c_s=c_s, c_e=c_e,
            e_cal_dim=e_cal_dim, patch_len=patch_len, d_model=96, n_heads=n_heads,
            e_layers=2, dropout=dropout,
        )

    if name == "timekan":
        return TimeKANModel(
            seq_len=seq_len, pred_len=pred_len, c_s=c_s, c_e=c_e,
            e_cal_dim=e_cal_dim, d_model=48, e_layers=2, dropout=dropout,
        )

    if name == "srsnet":
        return SRSNetModel(
            seq_len=seq_len, pred_len=pred_len, c_s=c_s, c_e=c_e,
            e_cal_dim=e_cal_dim, patch_len=patch_len, d_model=96, e_layers=2, dropout=dropout,
        )

    if name == "dag":
        return DAGModel(
            seq_len=seq_len, pred_len=pred_len, c_s=c_s, c_e=c_e,
            d_model=d_model, patch_len=patch_len, n_heads=n_heads,
            dropout=dropout, e_cal_dim=e_cal_dim,
        )

    if name == "dag_large":
        # Widened ICML'26 DAG strictly +12% to +22% MORE trainable params than desolar_dag
        # across EVERY horizon H in {4, 16, 24, 32, 48, 96, 168} (both 1-Hour and 15-Min)!
        d_large = max(d_model + n_heads, int(round((d_model * 1.15) / n_heads)) * n_heads)
        d_ff_large = int(round(d_model * 2.0))
        return DAGModel(
            seq_len=seq_len, pred_len=pred_len, c_s=c_s, c_e=c_e,
            d_model=d_large, d_ff=d_ff_large, patch_len=patch_len, n_heads=n_heads,
            dropout=dropout, e_cal_dim=e_cal_dim,
        )

    desolar_common = dict(
        seq_len=seq_len, pred_len=pred_len, c_s=c_s, c_e=c_e,
        period=period, patch_len=patch_len, d_model=d_model, d_pv=d_pv,
        n_heads=n_heads, dropout=dropout, e_cal_dim=e_cal_dim, temp_idx=temp_idx,
    )

    if name == "desolar_dag":
        return DeSolarDAGModel(**desolar_common)

    if name == "desolar_dag_wo_bottleneck":
        return DeSolarDAGModel(**desolar_common, use_bottleneck=False)

    if name == "desolar_dag_wo_identloss":
        return DeSolarDAGModel(**desolar_common, lam_nonneg=0.0, lam_decorr=0.0)

    if name == "desolar_dag_wo_decorr":
        return DeSolarDAGModel(**desolar_common, lam_nonneg=0.10, lam_decorr=0.0)

    if name == "desolar_dag_wo_nonneg":
        return DeSolarDAGModel(**desolar_common, lam_nonneg=0.0, lam_decorr=0.02)

    if name == "desolar_dag_wo_history_desolarize":
        return DeSolarDAGModel(**desolar_common, history_desolarize=False)

    if name == "desolar_dag_temp_derate":
        return DeSolarDAGModel(**desolar_common, use_temp_derate=True)

    raise ValueError(f"Unknown model_name='{model_name}'. Valid models: {ALL_MODELS}")


# =============================================================================
# 7. Comprehensive Local Self-Test (Forward/Backward, AMP, Degeneracy, Params)
# =============================================================================

def _make_synthetic_batch(
    B: int, L: int, H: int, c_s: int, c_e: int, device: torch.device, seed: int = 0
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    y_hist = (torch.randn(B, L, generator=gen) * 0.6 + 0.5).to(device)
    y_fut = (torch.randn(B, H, generator=gen) * 0.6 + 0.5).to(device)

    def make_solar(T_len: int):
        t = torch.arange(T_len, dtype=torch.float32)
        el = torch.sin(2.0 * math.pi * (t - 6.0) / 24.0).clamp(min=0.0)
        az = (t % 24 - 12.0) * (math.pi / 12.0)
        g_cs = 0.95 * (el ** 1.15)
        m_sun = (el > 0.02).float()
        k_t = (0.3 + 0.6 * torch.rand(B, T_len, generator=gen)) * m_sun
        ghi = g_cs.unsqueeze(0) * k_t
        k_d = (0.2 + 0.5 * torch.rand(B, T_len, generator=gen)) * m_sun
        dif_r = ghi * k_d
        dir_r = ghi - dif_r
        sh = torch.where(torch.rand(B, T_len, generator=gen) < 0.1, torch.rand(B, T_len, generator=gen) * 0.15, torch.zeros(B, T_len))
        has_snow = (sh > 0.01).float()
        S = torch.stack([
            dir_r, dif_r, ghi, g_cs.unsqueeze(0).expand(B, -1), k_t, k_d,
            el.unsqueeze(0).expand(B, -1),
            torch.sin(az).unsqueeze(0).expand(B, -1),
            torch.cos(az).unsqueeze(0).expand(B, -1),
            sh, has_snow, m_sun.unsqueeze(0).expand(B, -1),
        ], dim=-1)
        return S.to(device)

    s_hist = make_solar(L)
    s_fut = make_solar(H)
    e_hist = torch.randn(B, L, c_e, generator=gen).to(device)
    e_fut = torch.randn(B, H, c_e, generator=gen).to(device)
    obs_hist = (torch.rand(B, L, generator=gen) > 0.05).float().to(device)
    obs_fut = (torch.rand(B, H, generator=gen) > 0.05).float().to(device)
    return y_hist, y_fut, s_hist, s_fut, e_hist, e_fut, obs_hist, obs_fut


def run_self_test():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_modes = []
    if device.type == "cuda":
        amp_modes.append(("fp16", torch.float16, True))
        if torch.cuda.is_bf16_supported():
            amp_modes.append(("bf16", torch.bfloat16, False))
    else:
        amp_modes.append(("fp32_cpu", torch.float32, False))

    print(f"=== DeSolar-DAG models.py Self-Test | device={device} | amp_modes={[m[0] for m in amp_modes]} ===")

    # 1. Exact Parameter Count Table & Hard Assertion for dag_large across ALL horizons
    c_s, c_e, e_cal_dim = 12, 18, 10
    configs = [
        ("1-Hour", 168, 24, 12, [24, 48, 96, 168]),
        ("15-Min", 192, 96, 16, [4, 16, 32, 96]),
    ]
    print(f"\n--- Parameter Count Table (c_s={c_s}, c_e={c_e}, e_cal_dim={e_cal_dim}, d_model=80) ---")
    header_cols = [(tag, L, H) for tag, L, _, _, Hs in configs for H in Hs]
    hdr = f"{'model_name':34s} | " + " | ".join(f"{tag[:2]}:H={H:<3d}" for tag, _, H in header_cols)
    print(hdr)
    print("-" * len(hdr))

    param_table: Dict[str, Dict[Tuple[str, int], int]] = {m: {} for m in ALL_MODELS}
    for m_name in ALL_MODELS:
        row_vals = []
        for tag, L, period, patch_len, Hs in configs:
            for H in Hs:
                m = build_model(
                    m_name, seq_len=L, pred_len=H, c_s=c_s, c_e=c_e,
                    period=period, patch_len=patch_len, e_cal_dim=e_cal_dim,
                )
                n_p = count_trainable_parameters(m)
                param_table[m_name][(tag, H)] = n_p
                row_vals.append(f"{n_p:>8,d}")
        print(f"{m_name:34s} | " + " | ".join(row_vals))

    print("\n--- Hard Assertion: Params(dag_large) in [1.12, 1.22] * Params(desolar_dag) ---")
    for tag, L, period, patch_len, Hs in configs:
        for H in Hs:
            p_ds = param_table["desolar_dag"][(tag, H)]
            p_dl = param_table["dag_large"][(tag, H)]
            ratio = p_dl / float(p_ds)
            pct = (ratio - 1.0) * 100.0
            print(f"  {tag:6s} L={L:3d} H={H:3d}: desolar_dag={p_ds:,d} | dag_large={p_dl:,d} | excess=+{pct:.2f}%")
            assert 1.12 <= ratio <= 1.22, (
                f"FAILED dag_large parity at {tag} L={L} H={H}: ratio={ratio:.4f} not in [1.12, 1.22]"
            )
    print("PASS: dag_large strictly +12% to +22% larger than desolar_dag at EVERY horizon!")

    # 2. Exact Theoretical Degeneracy Check: max |DeSolar-DAG(gamma_pv=0) - DAG| == 0.0
    print("\n--- Exact Mathematical Degeneracy & Exact-Unity Snow Transmittance Check ---")
    for tag, L, period, patch_len, H in [("1-Hour", 168, 24, 12, 24), ("15-Min", 192, 96, 16, 16)]:
        desolar = build_model(
            "desolar_dag", seq_len=L, pred_len=H, c_s=c_s, c_e=c_e,
            period=period, patch_len=patch_len, e_cal_dim=e_cal_dim,
        ).to(device).eval()
        y_h, _, s_h, s_f, e_h, e_f, obs_h, _ = _make_synthetic_batch(4, L, H, c_s, c_e, device)
        with torch.no_grad():
            # Direct pure DAG pass on E_load only
            y_norm, stats = desolar.revin.normalize(y_h)
            dag_ref = desolar.revin.denormalize(desolar.dag(y_norm, e_h, e_f)["x_fut_hat"], stats)

            out_zpv = desolar(y_h, s_h, s_f, e_h, e_f, obs_hist=obs_h, protocol="A", force_zero_pv=True)
            err_zpv = float((out_zpv["y_hat"] - dag_ref).abs().max().item())

            out_night = desolar(y_h, torch.zeros_like(s_h), torch.zeros_like(s_f), e_h, e_f, obs_hist=obs_h, protocol="A")
            err_night = float((out_night["y_hat"] - dag_ref).abs().max().item())

            out_zpv_c = desolar(y_h, s_h, s_f, e_h, e_f, obs_hist=obs_h, protocol="C", force_zero_pv=True)
            _, e_f_c = _mask_future_protocol_c(s_f, e_f, desolar.e_cal_dim, "C")
            dag_ref_c = desolar.revin.denormalize(desolar.dag(y_norm, e_h, e_f_c)["x_fut_hat"], stats)
            err_zpv_c = float((out_zpv_c["y_hat"] - dag_ref_c).abs().max().item())

            # Verify exact-unity snow transmittance when SH == 0
            s_nosnow = s_f.clone()
            s_nosnow[..., 9] = 0.0
            s_nosnow[..., 10] = 0.0
            snow_rate = F.softplus(desolar.solar_net.snow_net(s_nosnow[..., 9:11]).float().squeeze(-1) + 1.0)
            eta_snow_zero = 1.0 / (1.0 + snow_rate * s_nosnow[..., 9].float())
            snow_unity_err = float((eta_snow_zero - 1.0).abs().max().item())

        print(
            f"  {tag:6s} (L={L}, H={H}): max|gamma_pv=0 - DAG|={err_zpv:.1e}, "
            f"max|night - DAG|={err_night:.1e}, max|ProtoC gamma_pv=0 - DAG|={err_zpv_c:.1e}, "
            f"max|eta_snow(0)-1|={snow_unity_err:.1e}"
        )
        assert err_zpv == 0.0 and err_night == 0.0 and err_zpv_c == 0.0 and snow_unity_err == 0.0

    # 3. Forward/Backward Finite Check for ALL 16 models x ALL horizons x Protocols A & C x AMP
    print("\n--- Forward/Backward Finite & AMP Check (ALL 16 models x 8 horizons x Proto A & C) ---")
    required_keys = {"y_hat", "l_hat_fut", "p_hat_fut", "l_hat_hist", "p_hat_hist", "kappa_hat", "gamma_pv", "aux_losses"}
    total_checks = 0

    for amp_name, amp_dtype, use_scaler in amp_modes:
        if hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and use_scaler))
        else:
            scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and use_scaler))
        for tag, L, period, patch_len, Hs in configs:
            for H in Hs:
                y_h, y_f, s_h, s_f, e_h, e_f, obs_h, obs_f = _make_synthetic_batch(4, L, H, c_s, c_e, device, seed=H)
                obs_h_bool = obs_h > 0.5
                obs_f_bool = obs_f > 0.5
                # Test every model in Protocol A (all 8 horizons) and Protocol C (all models on H=24 & H=16)
                protos = ["A", "C"] if H in (24, 16) else ["A"]
                for proto in protos:
                    for m_name in ALL_MODELS:
                        model = build_model(
                            m_name, seq_len=L, pred_len=H, c_s=c_s, c_e=c_e,
                            period=period, patch_len=patch_len, e_cal_dim=e_cal_dim,
                        ).to(device)
                        model.train()
                        model.zero_grad(set_to_none=True)

                        use_ac = (device.type == "cuda" and amp_dtype != torch.float32)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_ac):
                            out = model(y_h, s_h, s_f, e_h, e_f, obs_hist=obs_h_bool, protocol=proto)
                            losses = compute_model_loss(out, y_f, obs_f_bool, y_hist=y_h, obs_hist=obs_h_bool, s_hist=s_h)

                        assert set(out.keys()) == required_keys, f"{m_name} output keys mismatch: {out.keys()}"
                        assert out["y_hat"].shape == (4, H), f"{m_name} y_hat shape {out['y_hat'].shape}"
                        assert torch.isfinite(out["y_hat"]).all().item(), f"Non-finite y_hat in {m_name} ({amp_name}, {tag}, H={H}, proto={proto})"
                        for lk, lv in losses.items():
                            assert torch.isfinite(lv).all().item(), f"Non-finite loss {lk} in {m_name}"

                        # Verify Protocol C zero-leakage invariance (corrupting future weather MUST NOT change output!)
                        if proto == "C" and amp_name == amp_modes[0][0]:
                            model.eval()
                            with torch.no_grad():
                                s_f_corrupt = s_f.clone()
                                for idx in SOLAR_WEATHER_IDX:
                                    s_f_corrupt[..., idx] = 999.0
                                e_f_corrupt = e_f.clone()
                                e_f_corrupt[..., e_cal_dim:] = -999.0
                                out_clean = model(y_h, s_h, s_f, e_h, e_f, obs_hist=obs_h_bool, protocol="C")["y_hat"]
                                out_corrupt = model(y_h, s_h, s_f_corrupt, e_h, e_f_corrupt, obs_hist=obs_h_bool, protocol="C")["y_hat"]
                                leak_diff = float((out_clean - out_corrupt).abs().max().item())
                                assert leak_diff == 0.0, f"Protocol C future-weather leak in {m_name}: diff={leak_diff}"
                            model.train()

                        scaler.scale(losses["total"]).backward()
                        if use_scaler:
                            inv_scale = 1.0 / scaler.get_scale()
                            for p in model.parameters():
                                if p.grad is not None:
                                    assert torch.isfinite(p.grad * inv_scale).all().item(), f"Non-finite grad in {m_name} ({amp_name})"
                        else:
                            for p in model.parameters():
                                if p.grad is not None:
                                    assert torch.isfinite(p.grad).all().item(), f"Non-finite grad in {m_name} ({amp_name})"
                        total_checks += 1
        print(f"  AMP mode '{amp_name}': PASS (cumulative {total_checks} forward/backward + Protocol C leak checks, 0 NaN/Inf)")

    # 4. Pathological Edge-Case Audit on DeSolar-DAG (all-night, frozen constant, +8sigma spikes, deep snow, all-missing)
    print("\n--- Pathological Edge-Case Audit (DeSolar-DAG) ---")
    model = build_model("desolar_dag", seq_len=168, pred_len=24, c_s=12, c_e=18, period=24, patch_len=12, e_cal_dim=10).to(device).train()
    y_h, y_f, s_h, s_f, e_h, e_f, obs_h, obs_f = _make_synthetic_batch(4, 168, 24, 12, 18, device)
    y_f_nan = y_f.clone()
    y_f_nan[:, ::4] = float("nan")
    obs_f_nan = torch.ones_like(obs_f)
    obs_f_nan[:, ::4] = 0.0
    edge_cases = {
        "all_night": (y_h, y_f, torch.zeros_like(s_h), torch.zeros_like(s_f), e_h, e_f, obs_h, obs_f),
        "constant_frozen": (torch.ones_like(y_h) * 1.23, torch.ones_like(y_f) * 1.23, s_h, s_f, torch.zeros_like(e_h), torch.zeros_like(e_f), obs_h, obs_f),
        "plus8sigma_spikes": (y_h.clone().index_fill_(1, torch.tensor([10, 50], device=device), 8.0), y_f, s_h, s_f, e_h, e_f, obs_h, obs_f),
        "deep_snow": (y_h, y_f, s_h.clone().index_fill_(2, torch.tensor([9], device=device), 0.5), s_f.clone().index_fill_(2, torch.tensor([9], device=device), 0.5), e_h, e_f, obs_h, obs_f),
        "all_missing_obs": (y_h, y_f, s_h, s_f, e_h, e_f, torch.zeros_like(obs_h), torch.zeros_like(obs_f)),
        "nan_unobs_y_fut": (y_h, y_f_nan, s_h, s_f, e_h, e_f, obs_h, obs_f_nan),
    }
    for cname, (cyh, cyf, csh, csf, ceh, cef, oh, of) in edge_cases.items():
        model.zero_grad(set_to_none=True)
        out = model(cyh, csh, csf, ceh, cef, obs_hist=oh, protocol="A")
        losses = compute_model_loss(out, cyf, of, y_hist=cyh, obs_hist=oh, s_hist=csh)
        losses["total"].backward()
        assert torch.isfinite(out["y_hat"]).all().item()
        assert all(torch.isfinite(v).all().item() for v in losses.values())
        assert all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
        if cname == "all_night":
            assert float(out["p_hat_hist"].abs().max().item()) == 0.0
            assert float(out["p_hat_fut"].abs().max().item()) == 0.0
        print(f"  Edge case '{cname:18s}': PASS (loss={losses['total'].item():.4f})")

    print(f"\nALL SELF-TESTS PASSED ({total_checks} model checks + degeneracy + edge cases, 0 NaN/Inf)!")


if __name__ == "__main__":
    run_self_test()

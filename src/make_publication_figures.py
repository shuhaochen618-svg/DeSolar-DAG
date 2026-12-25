"""Render DeSolar-DAG figures from experiment outputs.

Use --only 2,3,4,5 to work with the bundled summary tables. The file keys
differ from manuscript numbering. See docs/FIGURES.md for the mapping.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[1]


def load_npz_bundle(npz_path: str) -> Dict[str, Any]:
    """Read a processed data bundle without importing PyTorch."""
    with np.load(npz_path, allow_pickle=False) as raw:
        b: Dict[str, Any] = {k: raw[k] for k in raw.files}
    b["y_filled_kW"] = np.asarray(b["y_filled_kW"], dtype=np.float32)
    b["y_kW"] = np.asarray(b["y_kW"], dtype=np.float32) if "y_kW" in b else b["y_filled_kW"].copy()
    if b["y_filled_kW"].ndim == 1:
        b["y_filled_kW"] = b["y_filled_kW"][:, None]
        b["y_kW"] = b["y_kW"][:, None]
    if "obs_mask" in b:
        b["obs_mask"] = np.asarray(b["obs_mask"], dtype=bool)
        if b["obs_mask"].ndim == 1:
            b["obs_mask"] = b["obs_mask"][:, None]
    else:
        b["obs_mask"] = np.isfinite(b["y_kW"])
    b["y_eval_kW"] = np.where(b["obs_mask"] & np.isfinite(b["y_kW"]), b["y_kW"], b["y_filled_kW"]).astype(np.float32)
    b["S_feats"] = np.nan_to_num(np.asarray(b["S_feats"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    b["E_feats"] = np.nan_to_num(np.asarray(b["E_feats"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    b["split_bounds"] = [int(x) for x in np.asarray(b["split_bounds"]).reshape(-1).tolist()]
    if "seen_feeder_idx" in b:
        b["seen_feeder_idx"] = np.asarray(b["seen_feeder_idx"], dtype=np.int64).reshape(-1)
    else:
        b["seen_feeder_idx"] = np.arange(b["y_filled_kW"].shape[1], dtype=np.int64)
    return b


# ===========================================================================
# Double-column publication style
# ===========================================================================
FIG_W = 7.08  # Approx. 180 mm


def apply_pub_rc() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.0,
        "axes.titlesize": 7.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.60,
        "ytick.major.width": 0.60,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.pad": 2.2,
        "ytick.major.pad": 2.2,
        "grid.color": "#DCE1E8",
        "grid.linestyle": ":",
        "grid.linewidth": 0.45,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "mathtext.default": "regular",
    })


# Unified Semantic Model Styling (Solid deep navy for DeSolar-DAG, hollow white-filled baselines)
MODEL_STYLE: Dict[str, Dict[str, Any]] = {
    "desolar_dag":  {"label": "DeSolar-DAG (Ours)", "short": "DeSolar-DAG",  "color": "#0F4D92", "ls": "-",  "mk": "o", "lw": 1.85, "ms": 4.8, "z": 10, "filled": True},
    "timexer":      {"label": "TimeXer",            "short": "TimeXer",      "color": "#009E73", "ls": "-.", "mk": "D", "lw": 1.25, "ms": 3.8, "z": 8,  "filled": False},
    "itransformer": {"label": "iTransformer",       "short": "iTransformer", "color": "#B64342", "ls": "-",  "mk": "v", "lw": 1.20, "ms": 4.0, "z": 7,  "filled": False},
    "patchtst":     {"label": "PatchTST",           "short": "PatchTST",     "color": "#56B4E9", "ls": "--", "mk": "P", "lw": 1.15, "ms": 4.0, "z": 6,  "filled": False},
    "dag":          {"label": "DAG (ICML'26)",      "short": "DAG",          "color": "#E69F00", "ls": "--", "mk": "^", "lw": 1.30, "ms": 4.2, "z": 7,  "filled": False},
    "dag_large":    {"label": "DAG-Large (+15–17%)", "short": "DAG-Large",    "color": "#D55E00", "ls": ":",  "mk": "s", "lw": 1.25, "ms": 3.8, "z": 6,  "filled": False},
    "tide":         {"label": "TiDE",               "short": "TiDE",         "color": "#7B5EA7", "ls": ":",  "mk": "h", "lw": 1.15, "ms": 4.0, "z": 5,  "filled": False},
    "timekan":      {"label": "TimeKAN",            "short": "TimeKAN",      "color": "#CC79A7", "ls": "-.", "mk": "X", "lw": 1.10, "ms": 3.8, "z": 4,  "filled": False},
    "srsnet":       {"label": "SRSNet",             "short": "SRSNet",       "color": "#5C768D", "ls": "-",  "mk": ">", "lw": 1.15, "ms": 3.8, "z": 5,  "filled": False},
    "dlinear":      {"label": "DLinear",            "short": "DLinear",      "color": "#8C96A0", "ls": ":",  "mk": "<", "lw": 1.05, "ms": 3.6, "z": 3,  "filled": False},
    "lightgbm":     {"label": "LightGBM (CPU)",     "short": "LightGBM",     "color": "#8C564B", "ls": "--", "mk": "*", "lw": 1.15, "ms": 4.8, "z": 4,  "filled": False},
}

ARCH_COLORS = ["#4C78A8", "#E69F00", "#D55E00", "#009E73"]
ARCH_SHORT = ["C1: Load-Dom.\n(Low-PV)", "C2: Mild PV", "C3: Deep Duck\nPV", "C4: High-Vol\nHP/EV"]
ARCH_LEGEND = [
    "C1: Load-Dominated (Low-PV)",
    "C2: Mild PV",
    "C3: Deep Duck PV",
    "C4: High-Vol HP/EV",
]


def _panel_tag(ax: plt.Axes, letter: str, x: float = -0.14, y: float = 1.05) -> None:
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=9.5, fontweight="bold", color="#111111",
        ha="left", va="bottom",
    )


def _plot_model_line(ax: plt.Axes, x, y, m: str, y_std=None, show_label: bool = True, lw_scale: float = 1.0):
    st = MODEL_STYLE[m]
    mfc = st["color"] if st["filled"] else "white"
    mec = "white" if st["filled"] else st["color"]
    mew = 0.65 if st["filled"] else 1.05
    ax.plot(
        x, y,
        color=st["color"], linestyle=st["ls"], marker=st["mk"],
        linewidth=st["lw"] * lw_scale, markersize=st["ms"],
        markerfacecolor=mfc, markeredgecolor=mec, markeredgewidth=mew,
        zorder=st["z"], label=(st["short"] if show_label else None),
    )
    if y_std is not None:
        ys = np.asarray(y, dtype=float)
        es = np.nan_to_num(np.asarray(y_std, dtype=float), nan=0.0)
        ax.fill_between(x, ys - es, ys + es, color=st["color"], alpha=0.12 if st["filled"] else 0.08, lw=0, zorder=st["z"] - 1)


def _save_all(fig: plt.Figure, fig_dir: Path, src_dir: Path, stem: str, src_df: Optional[pd.DataFrame] = None) -> Dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    src_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, str] = {}
    for ext, kw in [("png", {"dpi": 300}), ("pdf", {}), ("svg", {})]:
        p = fig_dir / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.04, **kw)
        paths[ext] = p.name
    plt.close(fig)
    if src_df is not None:
        sp = src_dir / f"{stem}_source_data.csv"
        src_df.to_csv(sp, index=False)
        paths["source_data"] = sp.relative_to(fig_dir).as_posix()
    print(f"  [SAVED] {stem} (.png@300dpi, .pdf, .svg{', source_data.csv' if src_df is not None else ''})", flush=True)
    return paths


# ===========================================================================
# FIGURE 1: FeederBW 209.19M-Row Mining, 4 Archetypes, S2C Shift & Polars Scaling
# ===========================================================================
def make_fig1(data_dir: Path, out_dir: Path, fig_dir: Path, src_dir: Path) -> Dict[str, str]:
    fbw = load_npz_bundle(str(data_dir / "feederbw_1h.npz"))
    oracle = json.loads((data_dir / "oracle_metadata.json").read_text(encoding="utf-8"))
    audit = json.loads((data_dir / "data_audit_report.json").read_text(encoding="utf-8"))

    y = fbw["y_eval_kW"]
    obs = fbw["obs_mask"]
    S = fbw["S_feats"]
    E = fbw["E_feats"]
    arch = fbw["archetype_id"]
    n_train = fbw["split_bounds"][0]
    seen_idx = fbw["seen_feeder_idx"]
    T, N = y.shape

    e2d = E[:, 0, :] if E.ndim == 3 else E
    ang = np.arctan2(e2d[:n_train, 0], e2d[:n_train, 1])
    hod = np.floor(((ang % (2.0 * np.pi)) / (2.0 * np.pi) * 24.0) + 0.25).astype(int) % 24

    kt_tr = S[:n_train, :, 4] if S.ndim == 3 else np.broadcast_to(S[:n_train, 4:5], (n_train, N))
    ms_tr = (S[:n_train, :, 11] > 0.5) if S.ndim == 3 else np.broadcast_to(S[:n_train, 11:12] > 0.5, (n_train, N))
    period = 24
    n_days = n_train // period
    T_u = n_days * period
    kt_d = kt_tr[:T_u].reshape(n_days, period, N)
    ms_d = ms_tr[:T_u].reshape(n_days, period, N)
    mid_m = ((hod[:T_u] >= 10) & (hod[:T_u] <= 14)).reshape(n_days, period, 1) & ms_d
    kt_mid = (kt_d * mid_m).sum(axis=1) / np.maximum(mid_m.sum(axis=1), 1)
    sunny_step = np.repeat(kt_mid >= 0.60, period, axis=0)
    cloudy_step = np.repeat(kt_mid <= 0.35, period, axis=0)

    fig = plt.figure(figsize=(FIG_W, 4.95))
    gs = GridSpec(2, 2, figure=fig, hspace=0.44, wspace=0.33, left=0.08, right=0.93, top=0.93, bottom=0.10)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    src_rows = []
    hours = np.arange(24)

    # Panel a: 4 Archetypes Diurnal Profiles (Sunny solid + IQR ribbon vs Cloudy dashed)
    for aid in range(4):
        f_sel = seen_idx[arch[seen_idx] == aid]
        ys = y[:T_u, f_sel]
        ob = obs[:T_u, f_sel]
        scale_f = np.maximum(np.nanmedian(np.abs(np.where(ob, ys, np.nan)), axis=0), 1.0)
        ys_n = ys / scale_f[None, :]
        sun_med, sun_q25, sun_q75, cld_med = [], [], [], []
        for h in hours:
            hm = (hod[:T_u] == h)[:, None]
            ms_s = ob & hm & sunny_step[:, f_sel]
            ms_c = ob & hm & cloudy_step[:, f_sel]
            # Per-feeder hourly mean first so IQR is across feeders
            pf_s, pf_c = [], []
            for j in range(len(f_sel)):
                if ms_s[:, j].any():
                    pf_s.append(float(ys_n[ms_s[:, j], j].mean()))
                if ms_c[:, j].any():
                    pf_c.append(float(ys_n[ms_c[:, j], j].mean()))
            sun_med.append(float(np.mean(pf_s)))
            sun_q25.append(float(np.percentile(pf_s, 25)))
            sun_q75.append(float(np.percentile(pf_s, 75)))
            cld_med.append(float(np.mean(pf_c)))
            src_rows.append({
                "panel": "a_diurnal", "archetype": ARCH_LEGEND[aid], "hour": int(h),
                "sunny_mean": round(sun_med[-1], 4), "sunny_q25": round(sun_q25[-1], 4),
                "sunny_q75": round(sun_q75[-1], 4), "cloudy_mean": round(cld_med[-1], 4),
            })
        ax_a.fill_between(hours, sun_q25, sun_q75, color=ARCH_COLORS[aid], alpha=0.14, lw=0)
        ax_a.plot(hours, sun_med, color=ARCH_COLORS[aid], lw=1.55, label=ARCH_LEGEND[aid])
        ax_a.plot(hours, cld_med, color=ARCH_COLORS[aid], lw=1.05, ls="--", alpha=0.82)

    ax_a.axhline(0.0, color="#333333", lw=0.75, ls=":")
    ax_a.set_xlim(0, 23)
    ax_a.set_xticks([0, 4, 8, 12, 16, 20, 23])
    ax_a.set_ylim(-1.75, 2.22)
    ax_a.set_xlabel("Local Hour of Day (CET/CEST)")
    ax_a.set_ylabel(r"Normalized Net Load ($y\,/\,\mathrm{med}|y|$)")
    ax_a.set_title("Mined Archetypes: Sunny vs. Cloudy Profiles", pad=5)
    ax_a.grid(True, axis="both")
    # Clean compact legend in lower-left + linestyle key in upper-right clear whitespace
    leg_a = ax_a.legend(loc="lower left", fontsize=5.5, handlelength=1.4, labelspacing=0.22, borderpad=0.2)
    ax_a.add_artist(leg_a)
    style_handles = [
        Line2D([0], [0], color="#333333", lw=1.4, ls="-", label=r"Sunny ($k_t\geq0.60$)"),
        Line2D([0], [0], color="#333333", lw=1.0, ls="--", label=r"Cloudy ($k_t\leq0.35$)"),
    ]
    ax_a.legend(handles=style_handles, loc="upper right", fontsize=5.4, handlelength=1.4, labelspacing=0.18,
                frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0")
    _panel_tag(ax_a, "a", x=-0.16, y=1.05)

    # Panel b: RevIN Window Mean Shift (Cloudy - Sunny, x IQR) — labels cleanly ABOVE error bars!
    shift_means, shift_stds, shift_counts = [], [], []
    for aid in range(4):
        f_sel = seen_idx[arch[seen_idx] == aid]
        vals = []
        for f in f_sel:
            m_s = obs[:T_u, f] & sunny_step[:, f]
            m_c = obs[:T_u, f] & cloudy_step[:, f]
            iqr_f = max(1e-3, float(np.percentile(y[:T_u, f][obs[:T_u, f]], 75) - np.percentile(y[:T_u, f][obs[:T_u, f]], 25)))
            mu_sh = float((y[:T_u, f][m_c].mean() - y[:T_u, f][m_s].mean()) / iqr_f) if (m_s.any() and m_c.any()) else 0.0
            vals.append(mu_sh)
            src_rows.append({"panel": "b_revin_shift", "archetype": ARCH_LEGEND[aid], "feeder_id": str(fbw["feeder_ids"][f]), "shift_iqr": round(mu_sh, 4)})
        shift_means.append(float(np.mean(vals)))
        shift_stds.append(float(np.std(vals, ddof=1)))
        shift_counts.append(len(f_sel))

    xp = np.arange(4)
    bars = ax_b.bar(xp, shift_means, yerr=shift_stds, capsize=3.0, width=0.54,
                    color=ARCH_COLORS, alpha=0.88, edgecolor="#222222", linewidth=0.5,
                    error_kw=dict(ecolor="#222222", lw=0.85, capthick=0.85))
    ax_b.axhline(0.0, color="#333333", lw=0.7)
    max_top = max(m + s for m, s in zip(shift_means, shift_stds))
    ax_b.set_ylim(0.0, max_top + 0.34)
    for x_i, m_v, s_v in zip(xp, shift_means, shift_stds):
        ax_b.text(x_i, m_v + s_v + 0.05, f"+{m_v:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#111111")
    ax_b.set_xticks(xp)
    ax_b.set_xticklabels([f"C{i+1}\n(n={c})" for i, c in enumerate(shift_counts)])
    ax_b.set_ylabel(r"Cloudy $-$ Sunny Mean Shift ($\times\,\mathrm{IQR}$)")
    ax_b.set_title("S2C RevIN Window Mean Pollution (Seen Train)", pad=5)
    ax_b.grid(True, axis="y")
    ax_b.annotate("Severe RevIN bias\nin Deep-PV feeders", xy=(2.0, shift_means[2] + shift_stds[2] + 0.16),
                  xytext=(0.55, max_top + 0.14), fontsize=6.0, color="#B64342", fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color="#B64342", lw=0.8, connectionstyle="arc3,rad=-0.12"))
    _panel_tag(ax_b, "b", x=-0.16, y=1.05)

    # Panel c: Unsupervised Archetypes vs Held-Out Oracle PV Capacity (all 200 feeders + KW test)
    rng = np.random.default_rng(42)
    pv_groups = []
    arch_all_counts = []
    f157_pv = None
    for aid in range(4):
        f_sel = np.where(arch == aid)[0]
        pvs = []
        for f in f_sel:
            fid = str(fbw["feeder_ids"][f])
            meta = oracle.get(fid)
            if meta and meta.get("PV_systems_kW") is not None:
                v = float(meta["PV_systems_kW"])
                pvs.append(v)
                if fid == "feeder_157":
                    f157_pv = v
                src_rows.append({"panel": "c_oracle_pv", "archetype": ARCH_LEGEND[aid], "feeder_id": fid, "PV_systems_kW": v})
        pv_groups.append(pvs)
        arch_all_counts.append(len(pvs))

    kw_stat, kw_p = scipy_stats.kruskal(*pv_groups)
    bp = ax_c.boxplot(
        pv_groups, positions=np.arange(1, 5), widths=0.46, patch_artist=True,
        showfliers=False, medianprops=dict(color="#111111", lw=1.2),
        boxprops=dict(lw=0.7, edgecolor="#222222"), whiskerprops=dict(lw=0.7, color="#333333"),
        capprops=dict(lw=0.7, color="#333333"),
    )
    for idx_g, (patch, col, vals) in enumerate(zip(bp["boxes"], ARCH_COLORS, pv_groups)):
        patch.set_facecolor(col)
        patch.set_alpha(0.42)
        jit = rng.uniform(-0.14, 0.14, size=len(vals))
        ax_c.scatter(np.full(len(vals), idx_g + 1) + jit, vals, s=7, color=col, alpha=0.65, edgecolors="none", zorder=3)

    if f157_pv is not None:
        ax_c.annotate(
            f"feeder_157 ({f157_pv:.0f} kW)\nhigh baseload masks PV",
            xy=(1.0, f157_pv), xytext=(1.35, 138.0),
            fontsize=5.6, color="#333333",
            arrowprops=dict(arrowstyle="->", color="#444444", lw=0.7),
        )
    ax_c.text(
        0.97, 0.94, f"Kruskal–Wallis\nH = {kw_stat:.1f}\np = {kw_p:.1e}",
        transform=ax_c.transAxes, ha="right", va="top", fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92),
    )
    ax_c.set_xticks([1, 2, 3, 4])
    ax_c.set_xticklabels([f"C1: Low-PV\n(n={arch_all_counts[0]})", f"C2: Mild\n(n={arch_all_counts[1]})",
                          f"C3: Deep PV\n(n={arch_all_counts[2]})", f"C4: High-Vol\n(n={arch_all_counts[3]})"], fontsize=6.0)
    ax_c.set_ylabel("Held-Out Oracle PV Capacity (kW)")
    ax_c.set_ylim(-6, 178)
    ax_c.set_title("Unsupervised Archetypes vs. Held-Out PV Registry", pad=5)
    ax_c.grid(True, axis="y")
    _panel_tag(ax_c, "c", x=-0.16, y=1.05)

    # Panel d: Polars 209.19M-Row Linear Scaling & Constant Memory Footprint
    sc = audit["feederbw"]["polars_scalability"]["scalability_curve"]
    rows_m = np.array([d["raw_1min_rows"] / 1e6 for d in sc])
    elap_s = np.array([d["elapsed_s"] for d in sc])
    rss_gb = np.array([d["peak_rss_gb"] for d in sc])
    thru = np.array([d["throughput_m_rows_per_s"] for d in sc])
    for d in sc:
        src_rows.append({"panel": "d_polars_scaling", **d})

    sl_p, ic_p = np.polyfit(rows_m, elap_s, 1)
    r2_lin = float(np.corrcoef(rows_m, elap_s)[0, 1] ** 2)
    x_fit = np.linspace(45, 215, 50)

    l1 = ax_d.plot(x_fit, sl_p * x_fit + ic_p, color="#0F4D92", lw=0.9, ls="--", alpha=0.55)
    l2 = ax_d.plot(rows_m, elap_s, color="#0F4D92", marker="o", ms=5.0, lw=1.7,
                   markerfacecolor="#0F4D92", markeredgecolor="white", markeredgewidth=0.6,
                   label="Wall Time (s)")
    ax_d.set_xlabel("Raw 1-Min Metering Volume (Million Rows)")
    ax_d.set_ylabel("Polars Streaming Elapsed Time (s)", color="#0F4D92")
    ax_d.tick_params(axis="y", colors="#0F4D92")
    ax_d.set_xlim(42, 222)
    ax_d.set_ylim(0, max(30, 1.18 * elap_s.max()))
    ax_d.grid(True, axis="both")

    for idx_pt, (xm, ts_v) in enumerate(zip(rows_m, elap_s)):
        if idx_pt == 2:
            # Place 18.6s cleanly BELOW blue dot so it never touches the orange RSS square!
            ax_d.text(xm + 2.0, ts_v - 1.35, f"{ts_v:.1f}s", ha="left", va="top", fontsize=6.0, color="#0F4D92", fontweight="bold")
        else:
            ax_d.text(xm, ts_v + 1.15, f"{ts_v:.1f}s", ha="center", va="bottom", fontsize=6.0, color="#0F4D92", fontweight="bold")

    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(True)
    ax_d2.spines["right"].set_color("#D55E00")
    ax_d2.spines["right"].set_linewidth(0.65)
    l3 = ax_d2.plot(rows_m, rss_gb, color="#D55E00", marker="s", ms=4.2, lw=1.35, ls="-.",
                    markerfacecolor="white", markeredgecolor="#D55E00", markeredgewidth=1.0,
                    label="Peak RSS (GB)")
    ax_d2.set_ylabel("Peak Memory RSS (GB)", color="#D55E00")
    ax_d2.tick_params(axis="y", colors="#D55E00")
    ax_d2.set_ylim(0.0, max(4.2, 1.15 * rss_gb.max()))

    total_m = float(audit["feederbw"]["polars_scalability"]["total_raw_1min_rows"]) / 1e6
    comp_pct = float(audit["feederbw"]["polars_scalability"]["completeness_pct"])
    lines = l2 + l3
    ax_d.legend(lines, [ln.get_label() for ln in lines], loc="upper left", fontsize=6.0)
    ax_d.text(
        0.97, 0.08,
        f"{total_m:.2f}M rows | {comp_pct:.2f}% obs\n{thru[-1]:.2f}M rows/s  ($R^2$={r2_lin:.4f})",
        transform=ax_d.transAxes, ha="right", va="bottom", fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CCCCCC", alpha=0.92),
    )
    ax_d.set_title("Polars Streaming Ingestion Scaling (200 Feeders)", pad=5)
    _panel_tag(ax_d, "d", x=-0.16, y=1.05)

    return _save_all(fig, fig_dir, src_dir, "Fig1_feederbw_mining_archetypes", pd.DataFrame(src_rows))


# ===========================================================================
# FIGURE 2: Architecture schematic
# ===========================================================================
def make_fig2(fig_dir: Path, src_dir: Path) -> Dict[str, str]:
    fig, ax = plt.subplots(figsize=(FIG_W, 4.25))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.set_xlim(0.0, 15.1)
    ax.set_ylim(0.0, 8.65)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc, ec, title_col="#111111", title_fs=5.85, body_fs=5.15):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            fc=fc, ec=ec, lw=1.0, zorder=3,
        )
        ax.add_patch(rect)
        ty = y + h - 0.25
        ax.text(x + w / 2.0, ty, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_col, zorder=4)
        ax.plot([x + 0.12, x + w - 0.12], [y + h - 0.45, y + h - 0.45], color=ec, lw=0.45, alpha=0.45, zorder=4)
        ax.text(x + w / 2.0, y + (h - 0.45) / 2.0, body, ha="center", va="center",
                fontsize=body_fs, color="#1F2937", linespacing=1.30, zorder=4)

    def ortho_arrow(pts: List[Tuple[float, float]], color="#334155", lw=1.0, ls="-", lbl="", lbl_xy=None, lbl_col=None, lbl_fs=5.15):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if len(pts) > 2:
            ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=2)
        ax.annotate(
            "", xy=pts[-1], xytext=pts[-2],
            arrowprops=dict(arrowstyle="-|>,head_length=0.38,head_width=0.20", color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0),
            zorder=5,
        )
        if lbl and lbl_xy is not None:
            ax.text(
                lbl_xy[0], lbl_xy[1], lbl, ha="center", va="center",
                fontsize=lbl_fs, fontweight="bold", color=(lbl_col or color),
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.94),
                zorder=6,
            )

    # Top title banner
    ax.text(
        7.55, 8.42,
        "DeSolar-DAG: History-De-Solarized Dual-Correlation Architecture  (Pure DL · Zero PV Labels · Zero Feeder IDs)",
        ha="center", va="center", fontsize=7.3, fontweight="bold", color="#0F172A",
    )

    # ---- Column 1: Inputs (x = 0.12 .. 2.92, w = 2.80) ----
    draw_box(
        0.12, 6.10, 2.80, 1.42,
        "Raw Net Load History",
        r"Zero-preserving scale:" + "\n" + r"$\tilde{y}_{\mathrm{hist}} = y_{\mathrm{hist}} / s_0$" + "\n(no mean shift)",
        "#EDF4FC", "#0F4D92", "#0F4D92",
    )
    draw_box(
        0.12, 4.00, 2.80, 1.62,
        r"IB Solar Branch $\mathbf{S}(t)$",
        r"$\mathrm{DirR},\mathrm{DifR},G_{\mathrm{cs}},k_t,k_d$" + "\n" + r"$\sin\alpha,\sin\psi,\cos\psi,\mathrm{SH},m_{\mathrm{sun}}$" + "\n(0 Temp, 0 Calendar)",
        "#FFF6E8", "#D55E00", "#B44B00",
    )
    draw_box(
        0.12, 1.85, 2.80, 1.58,
        r"IB Load Branch $\mathbf{E}_{\mathrm{load}}(t)$",
        r"Local Calendar (10 ch)" + "\n" + r"$T, T_{\mathrm{EMA}}, \mathrm{RH}, W, \mathrm{CDH}, \mathrm{HDH}$" + "\n(0 Irrad., 0 Snow)",
        "#EAF7F0", "#009E73", "#007354",
    )

    # ---- Column 2: Module 1 Inductive Estimator (x = 3.42 .. 6.28, w = 2.86, y = 4.48 .. 6.50) ----
    draw_box(
        3.42, 4.48, 2.86, 2.02,
        "Module 1: Inductive Solar",
        "Scale-covariant anchors\n+ Daylight 1D-Conv\n" + r"$\rightarrow\;\hat{\kappa}_i \geq 0,\;\gamma_{\mathrm{pv}},\;\mathbf{z}_{\mathrm{pv}}$" + "\n[Thm 2: Zero-Shot Scale]",
        "#FDEFD9", "#D55E00", "#9E3E00",
    )

    # ---- Column 3 Top: Module 2A Shared g_PV (Hist) (x = 7.18 .. 9.96, w = 2.78, y = 5.20 .. 7.05) ----
    draw_box(
        7.18, 5.20, 2.78, 1.85,
        r"Module 2A: $g_{\mathrm{PV}}$ (Hist)",
        r"$m_{\mathrm{sun}}\cdot\hat{\kappa}_i\cdot\phi_{\mathrm{irr}}(\mathbf{S}_{\mathrm{hist}},\mathbf{z}_{\mathrm{pv}})\cdot\eta$" + "\n" + r"Exact $\eta(0)\equiv1,\;p_{\mathrm{night}}\equiv0$" + "\n" + r"$\rightarrow\;\hat{p}_{\mathrm{hist}} \geq 0$",
        "#FDECEB", "#B64342", "#922B21",
    )

    # ---- Column 4 Top: Weight-Tied g_PV (Future) (x = 10.68 .. 13.22, w = 2.54, y = 5.20 .. 7.05) ----
    draw_box(
        10.68, 5.20, 2.54, 1.85,
        r"Weight-Tied $g_{\mathrm{PV}}$ (Fut)",
        r"$g_{\mathrm{PV}}(\mathbf{S}_{\mathrm{fut}},\,\hat{\kappa}_i,\,\mathbf{z}_{\mathrm{pv}})$" + "\n" + r"(Prot. C: Causal $\hat{k}_t$)" + "\n" + r"$\rightarrow\;\hat{p}_{\mathrm{fut}} \geq 0$",
        "#FDECEB", "#B64342", "#922B21",
    )

    # ---- Horizontal Crimson Dashed IB Partition Wall (y = 4.34, x = 7.05 .. 13.22 — strictly left of Recombine!) ----
    ax.plot([7.05, 13.22], [4.34, 4.34], color="#B64342", lw=1.15, ls="--", zorder=3)
    ax.text(
        11.20, 4.34,
        r"Strict IB Wall: $\mathbf{S} \cap \mathbf{E}_{\mathrm{load}} = \emptyset$ [Thm 1]",
        ha="center", va="center", fontsize=5.2, fontweight="bold", color="#922B21",
        bbox=dict(boxstyle="round,pad=0.16", fc="#FFF5F5", ec="#B64342", lw=0.70),
        zorder=6,
    )

    # ---- Column 3 Bottom: Module 2B History De-Solarize (x = 7.18 .. 9.96, w = 2.78, y = 1.88 .. 3.60) ----
    draw_box(
        7.18, 1.88, 2.78, 1.72,
        "Module 2B: De-Solarize",
        r"$\hat{l}_{\mathrm{hist}} = \tilde{y}_{\mathrm{hist}} + \hat{p}_{\mathrm{hist}}$" + "\n" + r"FP32 DeSolar-RevIN $(\mu_l,\sigma_l)$" + "\n" + r"$\rightarrow\;\bar{l}_{\mathrm{hist}}$ (solar-free)",
        "#E5F0FA", "#0F4D92", "#0F4D92",
    )

    # ---- Column 4 Bottom: Module 3 Solar-Blind DAG (x = 10.68 .. 13.22, w = 2.54, y = 1.82 .. 3.66) ----
    draw_box(
        10.68, 1.82, 2.54, 1.84,
        r"Module 3: Solar-Blind $f_{\mathrm{DAG}}$",
        "ICML'26 DAG Backbone:\n• TCM (TCD → TCI)\n• CCM (CCD → CCI)\n" + r"• Gate $g_{\mathrm{fus}}$ + InvRevIN $\rightarrow\hat{l}$",
        "#E6F5EC", "#009E73", "#006B4E",
        title_fs=5.35, body_fs=4.90,
    )

    # ---- Column 5: Physical Recombination (x = 13.68 .. 14.98, w = 1.30, y = 3.45 .. 5.45) ----
    draw_box(
        13.68, 3.45, 1.30, 2.00,
        "Recombine",
        r"$\hat{y}_{\mathrm{fut}} =$" + "\n" + r"$\hat{l}_{\mathrm{fut}} - \hat{p}_{\mathrm{fut}}$" + "\n\n" + r"$(\times\, s_0\;\mathrm{kW})$" + "\nZero-Label!",
        "#F2ECF9", "#6C3483", "#5B2C6F",
        title_fs=5.7, body_fs=5.05,
    )

    # ---- Bottom Full-Width Module 4 Loss Container (x = 0.12 .. 14.98, y = 0.12 .. 1.16) ----
    rect_m4 = mpatches.FancyBboxPatch(
        (0.12, 0.12), 14.86, 1.04,
        boxstyle="round,pad=0.04,rounding_size=0.14",
        fc="#F4F6F8", ec="#475569", lw=0.90, zorder=3,
    )
    ax.add_patch(rect_m4)
    ax.text(
        7.55, 0.89,
        "Module 4: FP32 Self-Supervised Identifiability Loss  (strictly masked on observed targets obs_mask = 1)",
        ha="center", va="center", fontsize=6.1, fontweight="bold", color="#1E293B", zorder=4,
    )
    ax.text(
        7.55, 0.42,
        r"$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{pred}}(\mathrm{Charb}\!-\!\mathrm{L1}) + \lambda_t \mathcal{L}_{\mathrm{TCD}} + \lambda_c \mathcal{L}_{\mathrm{CCD}}(\mathrm{sg}) + \lambda_{\mathrm{nn}}\,\mathrm{ReLU}(-\hat{l}) + \lambda_{\mathrm{dc}}\,\mathrm{Decorr}(\Delta\hat{l},\,\delta I_{\mathrm{cld}})$",
        ha="center", va="center", fontsize=5.9, color="#0F172A", zorder=4,
    )

    # ---- STRICTLY ORTHOGONAL ZERO-COLLISION ARROWS ----
    # 1. y_tilde -> Module 1
    ortho_arrow([(2.92, 6.50), (3.17, 6.50), (3.17, 5.88), (3.42, 5.88)], color="#0F4D92")
    # 2. y_tilde TOP BYPASS -> over Module 1 -> down corridor x=6.62 -> Module 2B
    ortho_arrow(
        [(1.52, 7.52), (1.52, 7.94), (6.62, 7.94), (6.62, 2.74), (7.18, 2.74)],
        color="#0F4D92", lw=1.10, lbl=r"$\tilde{y}_{\mathrm{hist}}$ (top bypass)", lbl_xy=(4.15, 7.94),
    )
    # 3. S(t) -> Module 1
    ortho_arrow([(2.92, 5.05), (3.42, 5.05)], color="#D55E00")
    # 4. S(t) lower bus (below M1 at y=4.18) -> rises at x=6.92 -> Module 2A
    ortho_arrow(
        [(2.92, 4.18), (6.92, 4.18), (6.92, 5.55), (7.18, 5.55)],
        color="#D55E00", lw=0.95, lbl=r"$\mathbf{S}_{\mathrm{hist}}$", lbl_xy=(4.85, 4.18),
    )
    # 4b. S_fut dashed bus from x=6.92 -> strictly above M2A at y=7.44 -> Future g_PV top
    ortho_arrow(
        [(6.92, 5.55), (6.92, 7.44), (11.95, 7.44), (11.95, 7.05)],
        color="#D55E00", lw=0.95, ls="--", lbl=r"$\mathbf{S}_{\mathrm{fut}}$", lbl_xy=(9.65, 7.44),
    )
    # 5. Module 1 -> Module 2A (kappa_hat, z_pv) — clean gap above arrow, zero box touch!
    ortho_arrow(
        [(6.28, 6.12), (7.18, 6.12)],
        color="#B64342", lw=1.05, lbl=r"$\hat{\kappa}_i,\mathbf{z}_{\mathrm{pv}}$", lbl_xy=(6.73, 6.46), lbl_fs=4.95,
    )
    # 6. Module 2A -> Future g_PV (tied weights) — clean corridor x=9.96..10.68!
    ortho_arrow(
        [(9.96, 6.12), (10.68, 6.12)],
        color="#B64342", lw=1.00, ls=":", lbl="tied\nwt.", lbl_xy=(10.32, 6.54), lbl_fs=4.85,
    )
    # 7. Module 2A -> Module 2B (+p_hat_hist drops vertically at x=8.57 through open gap)
    ortho_arrow(
        [(8.57, 5.20), (8.57, 3.60)],
        color="#B64342", lw=1.10, lbl=r"$+\hat{p}_{\mathrm{hist}}$", lbl_xy=(8.57, 4.65),
    )
    # 8. Module 2B -> Module 3 (l_bar_hist)
    ortho_arrow(
        [(9.96, 2.74), (10.68, 2.74)],
        color="#0F4D92", lw=1.10, lbl=r"$\bar{l}_{\mathrm{hist}}$", lbl_xy=(10.32, 3.08),
    )
    # 9. E_load(t) -> Module 3 along clean bottom rail y=1.50 (between M4 top=1.16 & M2B bottom=1.88!)
    ortho_arrow(
        [(2.92, 2.45), (3.24, 2.45), (3.24, 1.50), (11.95, 1.50), (11.95, 1.82)],
        color="#009E73", lw=1.10, lbl=r"$\mathbf{E}_{\mathrm{load}}(\mathrm{hist},\,\mathrm{fut})$  (0 Solar)", lbl_xy=(7.55, 1.50),
    )
    # 10. Future g_PV -> Recombine (-p_hat_fut)
    ortho_arrow(
        [(13.22, 6.12), (13.45, 6.12), (13.45, 4.92), (13.68, 4.92)],
        color="#B64342", lw=1.10, lbl=r"$-\hat{p}_{\mathrm{fut}}$", lbl_xy=(13.45, 6.48), lbl_fs=5.0,
    )
    # 11. Module 3 -> Recombine (+l_hat_fut)
    ortho_arrow(
        [(13.22, 2.74), (13.45, 2.74), (13.45, 4.00), (13.68, 4.00)],
        color="#009E73", lw=1.10, lbl=r"$+\hat{l}_{\mathrm{fut}}$", lbl_xy=(13.45, 2.38), lbl_fs=5.0,
    )

    manifest_df = pd.DataFrame([
        {"component": "Module 1", "role": "Causal Scale-Covariant Inductive Solar State", "theorem": "Thm 2"},
        {"component": "Module 2A", "role": "Weight-Tied Irradiance-Anchored Solar Net g_PV", "theorem": "Thm 1"},
        {"component": "Module 2B", "role": "History De-Solarization & FP32 DeSolar-RevIN", "theorem": "Thm 1"},
        {"component": "Module 3", "role": "Solar-Blind ICML 2026 DAG Load Backbone (TCM+CCM+Fusion)", "theorem": "Thm 1, 3"},
        {"component": "Module 4", "role": "FP32 Masked Self-Supervised Identifiability Loss", "theorem": "Thm 1"},
    ])
    return _save_all(fig, fig_dir, src_dir, "Fig2_desolardag_architecture", manifest_df)


# ===========================================================================
# FIGURE 3: Primary N=20 Friedman CD + FeederBW S2C Flip Scaling + 6-Ablation Heatmap
# ===========================================================================
def _draw_clean_cd(ax: plt.Axes, fn_dict: Dict[str, Any]) -> None:
    avg_ranks = fn_dict["avg_ranks"]
    cd = float(fn_dict["nemenyi_cd_05"])
    sorted_items = sorted(avg_ranks.items(), key=lambda kv: kv[1])
    K = len(sorted_items)
    models = [m for m, _ in sorted_items]
    ranks = [float(r) for _, r in sorted_items]

    # Generous internal horizontal margins so NO label ever bleeds into neighboring Panel b!
    ax.set_xlim(-5.8, K + 5.2)
    ax.set_ylim(-0.04, 1.04)
    ax.invert_xaxis()  # Rank 1 (best) on right, Rank 11 on left
    ax.axis("off")

    axis_y = 0.76
    ax.plot([1, K], [axis_y, axis_y], color="#111111", lw=1.05)
    for r in range(1, K + 1):
        ax.plot([r, r], [axis_y, axis_y + 0.032], color="#111111", lw=0.85)
        ax.text(r, axis_y + 0.048, str(r), ha="center", va="bottom", fontsize=6.0, color="#222222")

    # CD bar above right (Rank 1 -> 1 + CD)
    x_cd_end = min(K, 1.0 + cd)
    ax.plot([1.0, x_cd_end], [0.93, 0.93], color="#B64342", lw=1.55)
    ax.plot([1.0, 1.0], [0.91, 0.95], color="#B64342", lw=1.15)
    ax.plot([x_cd_end, x_cd_end], [0.91, 0.95], color="#B64342", lw=1.15)
    ax.text((1.0 + x_cd_end) / 2.0, 0.96, f"CD = {cd:.2f} (α = 0.05)",
            ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#B64342")

    # Non-significant maximal cliques (thick dark bars below axis)
    cliques = []
    for i in range(K):
        j = i
        while j + 1 < K and (ranks[j + 1] - ranks[i]) < cd:
            j += 1
        if j > i:
            cliques.append((i, j))
    maximal = [c for c in cliques if not any(o[0] <= c[0] and o[1] >= c[1] and o != c for o in cliques)]
    for ci, (i, j) in enumerate(maximal[:4]):
        yb = axis_y - 0.052 - ci * 0.032
        ax.plot([ranks[i], ranks[j]], [yb, yb], color="#333333", lw=2.0, solid_capstyle="round")

    # Right side (top 6 models) and Left side (bottom 5 models) — fully contained inside xlim!
    n_right = 6
    right_m = list(zip(models[:n_right], ranks[:n_right]))
    left_m = list(zip(models[n_right:], ranks[n_right:]))
    y_top_line = 0.54
    y_step = 0.095

    for idx, (m, r) in enumerate(right_m):
        yl = y_top_line - idx * y_step
        is_prop = (m == "desolar_dag")
        col = "#0F4D92" if is_prop else "#222222"
        lw = 1.30 if is_prop else 0.72
        ax.plot([r, r, 0.55], [axis_y, yl, yl], color=col, lw=lw)
        lbl = f"{MODEL_STYLE[m]['short']} ({r:.2f})"
        ax.text(0.40, yl, lbl, ha="left", va="center", fontsize=5.6 if not is_prop else 5.9,
                color=col, fontweight=("bold" if is_prop else "normal"))

    for idx, (m, r) in enumerate(reversed(left_m)):
        yl = y_top_line - idx * y_step
        ax.plot([r, r, K + 0.45], [axis_y, yl, yl], color="#444444", lw=0.72)
        lbl = f"({r:.2f}) {MODEL_STYLE[m]['short']}"
        ax.text(K + 0.60, yl, lbl, ha="right", va="center", fontsize=5.6, color="#333333")

    f_id = fn_dict["iman_davenport_F"]
    p_id = fn_dict["iman_davenport_p_value"]
    ax.set_title(f"Friedman–Nemenyi Rank (N=20, K=11; F={f_id:.1f}, p={p_id:.1e})", pad=8, fontsize=6.7)


def make_fig3(out_dir: Path, fig_dir: Path, src_dir: Path) -> Dict[str, str]:
    fn_all = json.loads((out_dir / "friedman_nemenyi.json").read_text(encoding="utf-8"))
    fn_prim = fn_all["primary_mae"]
    df_fbw = pd.read_csv(out_dir / "feederbw_1h_main_summary.csv")
    df_dm_main = pd.read_csv(out_dir / "feederbw_1h_dm_tests_proto_a_main_bh_fdr.csv")
    df_dm_abl = pd.read_csv(out_dir / "dm_tests_ablations_bh_fdr.csv")

    fig = plt.figure(figsize=(FIG_W, 6.05))
    gs_top = GridSpec(2, 1, figure=fig, height_ratios=[1.12, 1.06], hspace=0.40, left=0.14, right=0.97, top=0.88, bottom=0.08)
    gs_r0 = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_top[0], width_ratios=[1.14, 1.0], wspace=0.22)
    ax_a = fig.add_subplot(gs_r0[0, 0])
    gs_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_r0[0, 1], wspace=0.20)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    gs_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_top[1], width_ratios=[2.35, 1.0], wspace=0.14)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1])

    src_rows = []

    # Panel a: Primary N=20 Friedman-Nemenyi CD diagram (11 clean v2 models)
    _draw_clean_cd(ax_a, fn_prim)
    for m, r in fn_prim["avg_ranks"].items():
        src_rows.append({"panel": "a_friedman_primary_N20", "model": m, "avg_rank": r, "cd_05": fn_prim["nemenyi_cd_05"]})
    ax_a.text(-0.08, 1.12, "a", transform=ax_a.transAxes, fontsize=9.5, fontweight="bold", color="#111111")

    # Panel b: FeederBW 1h Seen & Unseen S2C Flip-MAE across H=24/48/96/168
    df_a = df_fbw[df_fbw["protocol"] == "A"]
    plot_ms = ["desolar_dag", "timexer", "itransformer", "patchtst", "tide", "dag", "dag_large", "lightgbm"]
    hs = [24, 48, 96, 168]
    x_idx = np.arange(len(hs))

    for ax_sub, col_m, col_s, split_lbl, split_key in [
        (ax_b1, "Flip_MAE_S2C_mean", "Flip_MAE_S2C_std", "Seen (168 Feeders)", "seen"),
        (ax_b2, "Unseen_Flip_MAE_S2C_mean", "Unseen_Flip_MAE_S2C_std", "Unseen Lockbox (32)", "unseen"),
    ]:
        for m in plot_ms:
            sub = df_a[df_a["model"] == m].set_index("pred_len").loc[hs]
            _plot_model_line(ax_sub, x_idx, sub[col_m].values, m, y_std=sub[col_s].values, show_label=(split_key == "seen"), lw_scale=0.92)
            for h_v, mv, sv in zip(hs, sub[col_m].values, sub[col_s].values):
                src_rows.append({"panel": f"b_s2c_{split_key}", "model": m, "H": int(h_v), "s2c_mae": round(float(mv), 4), "s2c_std": round(float(sv), 4)})
        # Stars refer to the overall Protocol A MAE test versus DAG. Lines show S2C MAE.
        sub_des = df_a[df_a["model"] == "desolar_dag"].set_index("pred_len").loc[hs]
        for hi, h_v in enumerate(hs):
            dm_row = df_dm_main[(df_dm_main["pred_len"] == h_v) & (df_dm_main["split"] == split_key) & (df_dm_main["baseline"] == "dag")]
            if len(dm_row) != 1:
                raise ValueError(f"Expected one overall MAE test against DAG for H={h_v}, {split_key}.")
            if bool(dm_row["proposed_better_q05"].iloc[0]):
                q_v = float(dm_row["bh_q_value"].iloc[0])
                star = "***" if q_v < 1e-3 else ("**" if q_v < 1e-2 else "*")
                ax_sub.text(hi, float(sub_des.loc[h_v, col_m]) - 0.045, star, ha="center", va="top",
                            fontsize=6.2, fontweight="bold", color="#0F4D92")
        ax_sub.set_xticks(x_idx)
        ax_sub.set_xticklabels([f"H={h}" for h in hs], fontsize=6.0)
        ax_sub.set_title(split_lbl, pad=4, fontsize=6.7)
        ax_sub.grid(True, axis="both")
    ax_b1.set_ylabel("S2C Flip-Day MAE (kW)")
    ax_b1.set_ylim(4.12, 4.82)
    ax_b2.set_ylim(3.58, 4.22)
    # Shared legend in dedicated top margin cleanly ABOVE b1+b2 titles!
    handles, labels = ax_b1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.76, 0.992),
               ncol=4, fontsize=5.35, columnspacing=0.65, handlelength=1.25, frameon=False)
    ax_b1.text(-0.30, 1.12, "b", transform=ax_b1.transAxes, fontsize=9.5, fontweight="bold", color="#111111")

    # Panel c: Six-ablation heatmap (Left: ΔMAE% across 10 settings; Right: Blind Disagg ΔR2_p across 6 GT settings!)
    abl_models = [
        ("desolar_dag_wo_bottleneck", "w/o IB Bottleneck"),
        ("desolar_dag_wo_history_desolarize", "w/o History De-Sol."),
        ("desolar_dag_wo_nonneg", r"w/o $\mathcal{L}_{\mathrm{nonneg}}$"),
        ("desolar_dag_wo_decorr", r"w/o $\mathcal{L}_{\mathrm{decorr}}$"),
        ("desolar_dag_wo_identloss", r"w/o $\mathcal{L}_{\mathrm{ident}}$"),
        ("desolar_dag_temp_derate", r"+TempDerate ($T\in g_{\mathrm{PV}}$)"),
    ]
    ds_settings = [
        ("feederbw_1h", 24, "FBW-1h\nH24"), ("feederbw_1h", 168, "FBW-1h\nH168"),
        ("feederbw_15m", 4, "FBW-15m\nH4"), ("feederbw_15m", 96, "FBW-15m\nH96"),
        ("ausgrid_vf_1h", 24, "Aus-1h\nH24"), ("ausgrid_vf_1h", 168, "Aus-1h\nH168"),
        ("ptprosumer_1h", 24, "PT-1h\nH24"), ("ptprosumer_1h", 168, "PT-1h\nH168"),
        ("ptprosumer_15m", 4, "PT-15m\nH4"), ("ptprosumer_15m", 96, "PT-15m\nH96"),
    ]
    gt_settings = [
        ("ausgrid_vf_1h", 24, "Aus\nH24"), ("ausgrid_vf_1h", 168, "Aus\nH168"),
        ("ptprosumer_1h", 24, "PT-1h\nH24"), ("ptprosumer_1h", 168, "PT-1h\nH168"),
        ("ptprosumer_15m", 4, "PT-15m\nH4"), ("ptprosumer_15m", 96, "PT-15m\nH96"),
    ]

    abl_dfs = {ds: pd.read_csv(out_dir / f"{ds}_ablation_summary.csv") for ds in ["feederbw_1h", "feederbw_15m", "ausgrid_vf_1h", "ptprosumer_1h", "ptprosumer_15m"]}

    mat_mae = np.zeros((len(abl_models), len(ds_settings)), dtype=float)
    mat_star = [["" for _ in ds_settings] for _ in abl_models]
    for ci, (ds, H, _) in enumerate(ds_settings):
        sub_h = abl_dfs[ds][abl_dfs[ds]["pred_len"] == H].set_index("model")
        base_mae = float(sub_h.loc["desolar_dag", "MAE_mean"])
        for ri, (am, _) in enumerate(abl_models):
            val_mae = float(sub_h.loc[am, "MAE_mean"])
            delta_pct = 100.0 * (val_mae - base_mae) / base_mae  # +ve = ablated WORSE (component helps!)
            mat_mae[ri, ci] = delta_pct
            dm_r = df_dm_abl[(df_dm_abl["dataset"] == ds) & (df_dm_abl["pred_len"] == H) & (df_dm_abl["split"] == "seen") & (df_dm_abl["baseline"] == am)]
            star = ""
            if not dm_r.empty and bool(dm_r["sig_q05"].iloc[0]):
                star = "*" if float(dm_r["bh_q_value"].iloc[0]) >= 0.01 else "**"
            mat_star[ri][ci] = star
            src_rows.append({"panel": "c_abl_mae", "ablation": am, "dataset": ds, "H": H, "delta_mae_pct": round(delta_pct, 3), "sig": star})

    mat_r2p = np.zeros((len(abl_models), len(gt_settings)), dtype=float)
    for ci, (ds, H, _) in enumerate(gt_settings):
        sub_h = abl_dfs[ds][abl_dfs[ds]["pred_len"] == H].set_index("model")
        base_r2 = float(sub_h.loc["desolar_dag", "R2_p_mean"])
        for ri, (am, _) in enumerate(abl_models):
            val_r2 = float(sub_h.loc[am, "R2_p_mean"])
            delta_r2 = (val_r2 - base_r2) * 100.0  # -ve = ablated WORSE R2_p (in percentage points!)
            mat_r2p[ri, ci] = delta_r2
            src_rows.append({"panel": "c_abl_r2p", "ablation": am, "dataset": ds, "H": H, "delta_r2p_pp": round(delta_r2, 2)})

    # Left heatmap: ΔMAE% (+red = removing component hurts MAE, -blue = slightly lowers MAE)
    im1 = ax_c1.imshow(mat_mae, cmap="RdBu_r", vmin=-2.2, vmax=2.2, aspect="auto")
    ax_c1.set_xticks(np.arange(len(ds_settings)))
    ax_c1.set_xticklabels([s[2] for s in ds_settings], fontsize=5.8)
    ax_c1.set_yticks(np.arange(len(abl_models)))
    ax_c1.set_yticklabels([a[1] for a in abl_models], fontsize=6.4)
    ax_c1.set_title(r"Ablation Impact on Net-Load MAE ($\Delta\mathrm{MAE}\%$: red = removal hurts; * $q<0.05$)", pad=4, fontsize=6.8)
    for sp in ("top", "right", "bottom", "left"):
        ax_c1.spines[sp].set_visible(True)
        ax_c1.spines[sp].set_color("#94A3B8")
        ax_c1.spines[sp].set_linewidth(0.5)
    for ri in range(mat_mae.shape[0]):
        for ci in range(mat_mae.shape[1]):
            v = mat_mae[ri, ci]
            txt = f"{v:+.1f}{mat_star[ri][ci]}"
            tcol = "white" if abs(v) > 1.35 else "#111111"
            ax_c1.text(ci, ri, txt, ha="center", va="center", fontsize=5.2, color=tcol, fontweight=("bold" if mat_star[ri][ci] else "normal"))

    # Right heatmap: ΔR2_p (pp) (-red = removing component degrades blind PV R2_p!)
    im2 = ax_c2.imshow(-mat_r2p, cmap="RdBu_r", vmin=-8.0, vmax=8.0, aspect="auto")  # sign flipped so red = removal hurts!
    ax_c2.set_xticks(np.arange(len(gt_settings)))
    ax_c2.set_xticklabels([s[2] for s in gt_settings], fontsize=5.6)
    ax_c2.set_yticks(np.arange(len(abl_models)))
    ax_c2.set_yticklabels([])
    ax_c2.set_title(r"Blind PV $\Delta R^2_p$ (pp; red = hurts)", pad=4, fontsize=6.8)
    for sp in ("top", "right", "bottom", "left"):
        ax_c2.spines[sp].set_visible(True)
        ax_c2.spines[sp].set_color("#94A3B8")
        ax_c2.spines[sp].set_linewidth(0.5)
    for ri in range(mat_r2p.shape[0]):
        for ci in range(mat_r2p.shape[1]):
            v = mat_r2p[ri, ci]
            tcol = "white" if abs(v) > 5.2 else "#111111"
            ax_c2.text(ci, ri, f"{v:+.1f}", ha="center", va="center", fontsize=5.1, color=tcol)

    ax_c1.text(-0.22, 1.07, "c", transform=ax_c1.transAxes, fontsize=9.5, fontweight="bold", color="#111111")

    return _save_all(fig, fig_dir, src_dir, "Fig3_global_accuracy_and_friedman", pd.DataFrame(src_rows))


# ===========================================================================
# FIGURE 4: Protocol B NWP Stress (Noise + Shift/Flip-Miss) & Protocol C Comparison
# ===========================================================================
def make_fig4(out_dir: Path, fig_dir: Path, src_dir: Path) -> Dict[str, str]:
    df_pb = pd.read_csv(out_dir / "feederbw_1h_protocol_b_summary.csv")
    df_fbw = pd.read_csv(out_dir / "feederbw_1h_main_summary.csv")
    df_fbw_a24 = df_fbw[(df_fbw["protocol"] == "A") & (df_fbw["pred_len"] == 24)].set_index("model")

    fig = plt.figure(figsize=(FIG_W, 3.35))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.15, 1.15], wspace=0.30, left=0.07, right=0.98, top=0.80, bottom=0.16)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    src_rows = []
    pb_models = ["desolar_dag", "timexer", "tide", "srsnet", "dag", "dag_large", "lightgbm"]
    df_seen = df_pb[df_pb["split"] == "seen"]

    # Panel a: Protocol B1 AR(1) NWP Irradiance Noise (0 / 15 / 30 / 50%)
    ax_a.axvspan(0, 25, color="#EAF4EC", alpha=0.55, zorder=0)
    ax_a.text(12.5, 3.87, "Operational NWP\nRange (σ ≤ 25%)", ha="center", va="top", fontsize=5.4, color="#1B6B46", fontweight="bold")
    b1 = df_seen[df_seen["tier"] == "tier_b1"]
    sig_map = [("0%", 0), ("sigma_15pct", 15), ("sigma_30pct", 30), ("sigma_50pct", 50)]
    for m in pb_models:
        xs, ys, es = [0], [float(df_fbw_a24.loc[m, "MAE_mean"])], [float(df_fbw_a24.loc[m, "MAE_std"])]
        sub_m = b1[b1["model"] == m]
        for cname, sv in sig_map[1:]:
            r = sub_m[sub_m["condition"] == cname]
            xs.append(sv); ys.append(float(r["MAE_mean"].iloc[0])); es.append(float(r["MAE_std"].iloc[0]))
        _plot_model_line(ax_a, xs, ys, m, y_std=es, show_label=True, lw_scale=0.95)
        for xv, yv, ev in zip(xs, ys, es):
            src_rows.append({"panel": "a_proto_b1", "model": m, "sigma_pct": xv, "MAE": round(yv, 4), "std": round(ev, 4)})
    # Also mark iTransformer clean Protocol A anchor at x=0 transparently!
    if "itransformer" in df_fbw_a24.index:
        it_y = float(df_fbw_a24.loc["itransformer", "MAE_mean"])
        ax_a.scatter([0], [it_y], marker="v", s=24, facecolors="white", edgecolors=MODEL_STYLE["itransformer"]["color"],
                     linewidths=1.1, zorder=9, label="iTransformer (0% anchor)")
        src_rows.append({"panel": "a_proto_b1_anchor", "model": "itransformer", "sigma_pct": 0, "MAE": round(it_y, 4)})

    des_s50 = float(b1[(b1["model"] == "desolar_dag") & (b1["condition"] == "sigma_50pct")]["MAE_mean"].iloc[0])
    ax_a.annotate(
        "Physical Jacobian\n" + r"($|\partial\hat{y}/\partial S|=\hat{\kappa}_i$)",
        xy=(50, des_s50), xytext=(15.5, 3.74),
        fontsize=5.2, color="#0F4D92", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color="#0F4D92", lw=0.75, connectionstyle="arc3,rad=-0.12"),
    )
    ax_a.set_xticks([0, 15, 30, 50])
    ax_a.set_xticklabels(["0%", "15%", "30%", "50%"])
    ax_a.set_xlim(-3, 54)
    ax_a.set_ylim(3.25, 3.90)
    ax_a.set_xlabel("AR(1) NWP Irradiance Noise σ")
    ax_a.set_ylabel("FeederBW 1h Test MAE (kW)")
    ax_a.set_title("Protocol B1: NWP Noise", pad=4)
    ax_a.grid(True, axis="both")
    _panel_tag(ax_a, "a", x=-0.20, y=1.06)

    # Panel b: Protocol B2 Cloud Timing Shift (-2h..+2h) + B3 S2C Flip-Miss (cleanly separated at x=3.2)
    b2 = df_seen[df_seen["tier"] == "tier_b2"]
    b3 = df_seen[df_seen["tier"] == "tier_b3"]
    sh_order = [("shift_m2h", -2), ("shift_m1h", -1), ("0h", 0), ("shift_p1h", 1), ("shift_p2h", 2)]
    for m in pb_models:
        xs, ys, es = [], [], []
        sub2 = b2[b2["model"] == m]
        for cname, sv in sh_order:
            if sv == 0:
                xs.append(0); ys.append(float(df_fbw_a24.loc[m, "MAE_mean"])); es.append(float(df_fbw_a24.loc[m, "MAE_std"]))
            else:
                r = sub2[sub2["condition"] == cname]
                xs.append(sv); ys.append(float(r["MAE_mean"].iloc[0])); es.append(float(r["MAE_std"].iloc[0]))
        _plot_model_line(ax_b, xs, ys, m, y_std=es, show_label=False, lw_scale=0.95)
        for xv, yv, ev in zip(xs, ys, es):
            src_rows.append({"panel": "b_proto_b2", "model": m, "shift_h": xv, "MAE": round(yv, 4), "std": round(ev, 4)})
        # B3 Flip-Miss marker cleanly plotted at x = 3.25
        r3 = b3[b3["model"] == m]
        if not r3.empty:
            v3 = float(r3["MAE_mean"].iloc[0])
            st = MODEL_STYLE[m]
            ax_b.scatter([3.25], [v3], marker=st["mk"], s=24 if st["filled"] else 20,
                         facecolors=(st["color"] if st["filled"] else "white"),
                         edgecolors=("white" if st["filled"] else st["color"]),
                         linewidths=0.7 if st["filled"] else 1.0, zorder=st["z"])
            src_rows.append({"panel": "b_proto_b3_flipmiss", "model": m, "MAE": round(v3, 4)})
    if "itransformer" in df_fbw_a24.index:
        ax_b.scatter([0], [float(df_fbw_a24.loc["itransformer", "MAE_mean"])], marker="v", s=24,
                     facecolors="white", edgecolors=MODEL_STYLE["itransformer"]["color"], linewidths=1.1, zorder=9)

    ax_b.axvline(2.58, color="#64748B", lw=0.8, ls="--")
    ax_b.axvspan(2.58, 3.85, color="#FDF3EB", alpha=0.55, zorder=0)
    ax_b.set_xticks([-2, -1, 0, 1, 2, 3.25])
    ax_b.set_xticklabels(["−2h", "−1h", "0h", "+1h", "+2h", "S2C\nMiss"], fontsize=6.0)
    ax_b.set_xlim(-2.35, 3.80)
    ax_b.set_ylim(3.25, 3.90)
    ax_b.set_xlabel("Cloud Timing Shift Δτ / Flip Miss")
    ax_b.set_title("Protocol B2/B3: Shift & Flip Miss", pad=4)
    ax_b.grid(True, axis="both")
    _panel_tag(ax_b, "b", x=-0.16, y=1.06)

    # Panel c: Protocol C (Zero Future Weather) Across All 5 Datasets (Relative MAE vs DAG = 100%)
    pc_datasets = [
        ("feederbw_1h", "FBW\n1h"),
        ("feederbw_15m", "FBW\n15m"),
        ("ausgrid_vf_1h", "Aus\n1h"),
        ("ptprosumer_1h", "PT\n1h"),
        ("ptprosumer_15m", "PT\n15m"),
    ]
    pc_models = ["desolar_dag", "dag", "timexer", "tide", "srsnet", "lightgbm"]
    x_ds = np.arange(len(pc_datasets))
    w_bar = 0.13
    for mi, m in enumerate(pc_models):
        rel_vals = []
        for ds, _ in pc_datasets:
            df_pc = pd.read_csv(out_dir / f"{ds}_protocol_c_summary.csv").set_index("model")
            dag_v = float(df_pc.loc["dag", "MAE_mean"])
            mv = float(df_pc.loc[m, "MAE_mean"])
            rel = 100.0 * (mv - dag_v) / dag_v  # % diff vs DAG (negative = better than DAG!)
            rel_vals.append(rel)
            src_rows.append({"panel": "c_proto_c", "dataset": ds, "model": m, "MAE_kW": round(mv, 4), "rel_vs_dag_pct": round(rel, 3)})
        st = MODEL_STYLE[m]
        offset = (mi - (len(pc_models) - 1) / 2.0) * w_bar
        ax_c.bar(
            x_ds + offset, rel_vals, width=w_bar * 0.92,
            color=st["color"], alpha=0.95 if m == "desolar_dag" else 0.72,
            edgecolor=("#111111" if m == "desolar_dag" else "none"), linewidth=0.55,
            zorder=4 if m == "desolar_dag" else 3,
        )
    ax_c.axhline(0.0, color="#222222", lw=0.85)
    ax_c.set_xticks(x_ds)
    ax_c.set_xticklabels([d[1] for d in pc_datasets], fontsize=6.1)
    ax_c.set_ylabel("MAE Δ vs. DAG in Prot. C (%)")
    ax_c.set_ylim(-2.2, 12.6)
    ax_c.set_title("Protocol C: Zero Future Weather", pad=4)
    df_pc_aus = pd.read_csv(out_dir / "ausgrid_vf_1h_protocol_c_summary.csv").set_index("model")
    aus_pc_r2p = float(df_pc_aus.loc["desolar_dag", "R2_p_mean"])
    ax_c.text(
        0.96, 0.94, f"Baseline: DAG = 0%\nLower = better\n(blind $R^2_p$={aus_pc_r2p:.3f} Aus)",
        transform=ax_c.transAxes, ha="right", va="top", fontsize=5.2, color="#0F4D92",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#CBD5E1", alpha=0.94),
    )
    ax_c.grid(True, axis="y")
    _panel_tag(ax_c, "c", x=-0.18, y=1.06)

    # Clean shared horizontal legend across top of all 3 panels!
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.99),
               ncol=4, fontsize=6.0, columnspacing=1.0, handlelength=1.6, frameon=False)

    return _save_all(fig, fig_dir, src_dir, "Fig4_protocol_b_c_stress", pd.DataFrame(src_rows))


# ===========================================================================
# FIGURE 5: Accuracy-Latency Pareto (Log-X, Zero Clump) + Single-HW A100 Efficiency
# ===========================================================================
def make_fig5(out_dir: Path, fig_dir: Path, src_dir: Path) -> Dict[str, str]:
    df_eff = pd.read_csv(out_dir / "efficiency_benchmark.csv")
    df_fbw = pd.read_csv(out_dir / "feederbw_1h_main_summary.csv")

    sub_m = df_fbw[(df_fbw["protocol"] == "A") & (df_fbw["pred_len"] == 24)].copy()
    sub_e = df_eff[(df_eff["dataset"] == "feederbw_1h") & (df_eff["pred_len"] == 24)].copy()
    df = sub_m.merge(
        sub_e[["model", "train_s_per_epoch", "infer_ms_per_sample", "peak_train_vram_mb", "peak_infer_vram_mb", "gpu_name", "amp_dtype"]],
        on="model", how="inner",
    )

    fig = plt.figure(figsize=(FIG_W, 3.60))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.12, 1.0], wspace=0.38, left=0.08, right=0.97, top=0.84, bottom=0.14)
    ax_a = fig.add_subplot(gs[0, 0])
    gs_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 1], wspace=0.10)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])

    src_rows = []

    # Panel a: Log-Scale Latency vs Test MAE Pareto Frontier (ZERO clumping, ZERO label collision!)
    offsets = {
        "desolar_dag":  (6,  -12, "left"),
        "timexer":      (8,  -11, "left"),
        "itransformer": (-9, -11, "right"),
        "patchtst":     (-9,   2, "right"),
        "timekan":      (6,    8, "left"),
        "srsnet":       (9,    9, "left"),
        "tide":         (-6,  11, "right"),
        "dlinear":      (7,    6, "left"),
        "dag":          (-9,  -9, "right"),
        "dag_large":    (8,    6, "left"),
        "lightgbm":     (-10, -8, "right"),
    }

    pts = []
    for _, r in df.iterrows():
        m = str(r["model"])
        lat = float(r["infer_ms_per_sample"])
        mae = float(r["MAE_mean"])
        prm = float(r["params"])
        st = MODEL_STYLE[m]
        sz = max(26.0, min(210.0, (prm / 1000.0) * 0.34))
        is_prop = (m == "desolar_dag")
        ax_a.scatter(
            lat, mae, s=sz,
            facecolors=(st["color"] if is_prop else "white"),
            edgecolors=("#111111" if is_prop else st["color"]),
            linewidths=(1.25 if is_prop else 1.25),
            alpha=0.95, zorder=(10 if is_prop else 5),
        )
        dx, dy, ha = offsets.get(m, (6, 4, "left"))
        ax_a.annotate(
            st["short"], xy=(lat, mae), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va="center", fontsize=(6.2 if is_prop else 5.7),
            fontweight=("bold" if is_prop else "normal"),
            color=("#0F4D92" if is_prop else "#222222"),
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.55, shrinkA=0, shrinkB=2.5),
            zorder=11,
        )
        pts.append((lat, mae))
        src_rows.append({
            "model": m, "MAE_kW": round(mae, 4), "infer_ms_per_sample": lat,
            "params": int(prm), "train_s_per_epoch": float(r["train_s_per_epoch"]),
            "peak_train_vram_mb": float(r["peak_train_vram_mb"]),
            "hardware": str(r["gpu_name"]),
        })

    # Pareto frontier line
    pts.sort(key=lambda p: p[0])
    front = []
    best_y = 1e9
    for xv, yv in pts:
        if yv < best_y:
            front.append((xv, yv))
            best_y = yv
    ax_a.plot([p[0] for p in front], [p[1] for p in front], ls="--", color="#334155", lw=1.0, zorder=3, label="Pareto Frontier")

    # Bubble size reference legend cleanly in totally empty UPPER-LEFT quadrant!
    sz_handles = [
        plt.scatter([], [], s=max(26.0, 50 * 0.34), facecolors="white", edgecolors="#666666", lw=0.9, label="50k params"),
        plt.scatter([], [], s=350 * 0.34, facecolors="white", edgecolors="#666666", lw=0.9, label="350k"),
        plt.scatter([], [], s=600 * 0.34, facecolors="white", edgecolors="#666666", lw=0.9, label="600k"),
    ]
    ax_a.legend(handles=[Line2D([0], [0], ls="--", color="#334155", lw=1.0, label="Pareto front")] + sz_handles,
                loc="upper left", fontsize=5.3, labelspacing=0.45, handletextpad=0.4, borderpad=0.3, frameon=True, facecolor="white", edgecolor="#E2E8F0")

    ax_a.set_xscale("log")
    ax_a.set_xlim(min(0.00065, 0.6 * min(x for x, _ in pts)), max(0.45, 1.5 * max(x for x, _ in pts)))
    ax_a.set_ylim(min(3.265, min(y for _, y in pts) - 0.02), max(3.655, max(y for _, y in pts) + 0.02))
    ax_a.set_xlabel("Inference Latency (ms / sample, log scale)")
    ax_a.set_ylabel("FeederBW 1h H=24 Test MAE (kW)")
    ax_a.set_title("Accuracy–Latency–Parameter Pareto Frontier", pad=5)
    ax_a.grid(True, which="major", axis="both")
    _panel_tag(ax_a, "a", x=-0.16, y=1.08)

    # Keep the CPU fit time separate from GPU timings.
    gpu_df = df[df["model"] != "lightgbm"].sort_values("MAE_mean", ascending=True).reset_index(drop=True)
    lgb_row = df[df["model"] == "lightgbm"].iloc[0]

    if len(df) != len(sub_m) or df["model"].duplicated().any():
        raise ValueError("Match each H24 main model to one efficiency measurement.")
    if gpu_df[["gpu_name", "amp_dtype"]].drop_duplicates().shape[0] != 1:
        raise ValueError("Figure 5 requires one GPU type and precision across neural models.")
    hw_gpu_name = str(gpu_df["gpu_name"].iloc[0])
    if hw_gpu_name.lower() == "cpu" or (gpu_df["peak_train_vram_mb"] <= 0).any():
        raise ValueError("Figure 5 needs GPU training measurements. The bundled tables include these.")
    gpu_label = "A100" if "A100" in hw_gpu_name else "GPU"
    precision = str(gpu_df["amp_dtype"].iloc[0]).replace("bfloat16", "BF16")
    n_gpu = len(gpu_df)
    y_gpu = np.arange(n_gpu)
    y_lgb = n_gpu + 0.55  # Separated below dashed divider!

    # b1: Training s/epoch (GPU) + CPU total fit note
    cols_gpu = [MODEL_STYLE[m]["color"] for m in gpu_df["model"]]
    ax_b1.barh(y_gpu, gpu_df["train_s_per_epoch"], height=0.62, color=cols_gpu, alpha=0.88, edgecolor="#222222", lw=0.4)
    ax_b1.axhline(n_gpu - 0.15, color="#64748B", lw=0.75, ls="--")
    # The CPU measurement is a total fit time, so only label it on the GPU per-epoch chart.
    ax_b1.text(1.0, y_lgb, f"{float(lgb_row['train_s_per_epoch']):.1f}s (1-shot CPU fit)", va="center", ha="left",
               fontsize=5.3, fontweight="bold", color="#5C3A21",
               bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88))

    for i, r in gpu_df.iterrows():
        v = float(r["train_s_per_epoch"])
        ax_b1.text(v + 0.5, i, f"{v:.1f}s", va="center", ha="left", fontsize=5.5,
                   fontweight=("bold" if r["model"] == "desolar_dag" else "normal"),
                   color=("#0F4D92" if r["model"] == "desolar_dag" else "#222222"))

    all_yticks = list(y_gpu) + [y_lgb]
    all_ylbls = [MODEL_STYLE[m]["short"] for m in gpu_df["model"]] + ["LightGBM\n(CPU)"]
    ax_b1.set_yticks(all_yticks)
    ax_b1.set_yticklabels(all_ylbls, fontsize=5.8)
    ax_b1.set_ylim(y_lgb + 0.65, -0.65)
    ax_b1.set_xlim(0, max(30.5, 1.25 * gpu_df["train_s_per_epoch"].max()))
    ax_b1.set_xlabel("Train Time (s/ep)")
    ax_b1.set_title(f"{gpu_label} Train Speed", pad=4, fontsize=6.7)
    ax_b1.grid(True, axis="x")

    # b2: Peak Train VRAM (MB) on A100-SXM4-40GB
    ax_b2.barh(y_gpu, gpu_df["peak_train_vram_mb"], height=0.62, color=cols_gpu, alpha=0.88, edgecolor="#222222", lw=0.4)
    ax_b2.axhline(n_gpu - 0.15, color="#64748B", lw=0.75, ls="--")
    ax_b2.text(120, y_lgb, "No GPU use", va="center", ha="left", fontsize=5.4, fontweight="bold", color="#5C3A21")
    dag_vram_ref = float(gpu_df.loc[gpu_df["model"] == "dag", "peak_train_vram_mb"].iloc[0])
    for i, r in gpu_df.iterrows():
        v = float(r["peak_train_vram_mb"])
        if r["model"] == "desolar_dag":
            vram_delta_pct = 100.0 * (v - dag_vram_ref) / dag_vram_ref
            extra = f" ({vram_delta_pct:.0f}%)".replace("-", "−")
        else:
            extra = ""
        ax_b2.text(v + 40, i, f"{v:.0f}{extra}", va="center", ha="left", fontsize=5.35,
                   fontweight=("bold" if r["model"] == "desolar_dag" else "normal"),
                   color=("#0F4D92" if r["model"] == "desolar_dag" else "#222222"))

    ax_b2.set_yticks(all_yticks)
    ax_b2.set_yticklabels([])
    ax_b2.set_ylim(y_lgb + 0.65, -0.65)
    upper_vram = max(2650, 1.25 * gpu_df["peak_train_vram_mb"].max())
    ax_b2.set_xlim(0, upper_vram)
    if upper_vram == 2650:
        ax_b2.set_xticks([0, 800, 1600, 2400])
    ax_b2.set_xlabel("Peak VRAM (MB)")
    ax_b2.set_title(f"{gpu_label} Peak VRAM", pad=4, fontsize=6.7)
    ax_b2.grid(True, axis="x")

    ax_b1.text(-0.46, 1.08, "b", transform=ax_b1.transAxes, fontsize=9.5, fontweight="bold", color="#111111")
    fig.text(0.755, 0.965, f"Neural models on {hw_gpu_name} ({precision})", ha="center", va="top", fontsize=6.3, color="#475569")

    return _save_all(fig, fig_dir, src_dir, "Fig5_efficiency_pareto", pd.DataFrame(src_rows))


# ===========================================================================
# FIGURE 6A & 6B: External Ground-Truth Blind Disaggregation (Ausgrid & PTProsumer)
# ===========================================================================
def _make_fig6_common(
    short_tag: str,
    stem: str,
    ds_title: str,
    xai_dir: Path,
    out_dir: Path,
    fig_dir: Path,
    src_dir: Path,
    is_ptprosumer: bool = False,
) -> Dict[str, str]:
    xai_sum = json.loads((xai_dir / "xai_engineering_summary.json").read_text(encoding="utf-8"))
    ds_key = "ptprosumer_1h" if is_ptprosumer else "ausgrid_vf_1h"
    main_df = pd.read_csv(out_dir / f"{ds_key}_main_summary.csv")
    row_3s = main_df[(main_df["protocol"] == "A") & (main_df["pred_len"] == 24) & (main_df["model"] == "desolar_dag")].iloc[0]

    df_wf = pd.read_csv(xai_dir / f"layer1_waveform_{short_tag}.csv")
    df_sc = pd.read_csv(xai_dir / f"layer1_scatter_{short_tag}.csv")
    df_pf = pd.read_csv(xai_dir / f"layer1_per_feeder_disagg_{short_tag}.csv")

    fig = plt.figure(figsize=(FIG_W, 5.25))
    gs_outer = GridSpec(1, 2, figure=fig, width_ratios=[1.52, 1.0], wspace=0.30, left=0.08, right=0.97, top=0.91, bottom=0.09)
    gs_left = GridSpecFromSubplotSpec(3, 1, subplot_spec=gs_outer[0, 0], hspace=0.46)
    gs_right = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_outer[0, 1], hspace=0.50)

    ax_y = fig.add_subplot(gs_left[0, 0])
    ax_l = fig.add_subplot(gs_left[1, 0], sharex=ax_y)
    ax_p = fig.add_subplot(gs_left[2, 0], sharex=ax_y)
    ax_b = fig.add_subplot(gs_right[0, 0])
    ax_c = fig.add_subplot(gs_right[1, 0])

    hrs = df_wf["hour"].values
    fid_show = str(df_wf["feeder_id"].iloc[0])

    # Left Column (Panel a): 7-Day Multi-Trace Waveform with legends ABOVE axes (ZERO peak occlusion!)
    ax_y.plot(hrs, df_wf["y_gt_kW"], color="#1F2937", lw=1.15, label="Metered Net Load $y_{\\mathrm{GT}}$")
    ax_y.plot(hrs, df_wf["y_hat_kW"], color="#0F4D92", lw=1.20, ls="--", label="DeSolar-DAG $\\hat{y}=\\hat{l}-\\hat{p}$")
    ax_y.axhline(0.0, color="#64748B", lw=0.65, ls=":")
    ax_y.set_ylabel("Net Load (kW)")
    ax_y.set_xlim(0, hrs[-1])
    ax_y.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=6.0, handlelength=1.6, columnspacing=1.0)
    ax_y.grid(True, axis="both")
    plt.setp(ax_y.get_xticklabels(), visible=False)
    ax_y.text(-0.14, 1.24, "a", transform=ax_y.transAxes, fontsize=9.5, fontweight="bold", color="#111111")
    ax_y.text(1.0, 1.24, f"{ds_title} — Selected 7-Day Example ({fid_show})",
              transform=ax_y.transAxes, ha="right", va="bottom", fontsize=7.0, fontweight="bold", color="#111111")

    ax_l.plot(hrs, df_wf["l_gt_kW"], color="#009E73", lw=1.15, label="True Gross Load $l_{\\mathrm{GT}}$ (HIDDEN)")
    ax_l.plot(hrs, df_wf["l_hat_kW"], color="#0F4D92", lw=1.15, ls="--", label="Blind Recovered $\\hat{l}$")
    ax_l.set_ylabel("Gross Load (kW)")
    ax_l.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=6.0, handlelength=1.6, columnspacing=1.0)
    ax_l.grid(True, axis="both")
    plt.setp(ax_l.get_xticklabels(), visible=False)

    ax_p.fill_between(hrs, 0.0, df_wf["p_gt_kW"], color="#F5B041", alpha=0.35, lw=0)
    ax_p.plot(hrs, df_wf["p_gt_kW"], color="#D55E00", lw=1.05, label="True BTM PV $p_{\\mathrm{GT}}$ (HIDDEN)")
    ax_p.plot(hrs, df_wf["p_hat_kW"], color="#0F4D92", lw=1.20, ls="--", label="Blind Recovered $\\hat{p}$ (Night ≡ 0)")
    ax_p.set_ylabel("BTM PV (kW)")
    ax_p.set_xlabel("Elapsed Test Hours (7 Consecutive Days)")
    ax_p.set_xticks(np.arange(0, 169, 24))
    ax_p.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=6.0, handlelength=1.6, columnspacing=1.0)
    ax_p.grid(True, axis="both")

    # Right Top (Panel b): Full-Test BTM PV Scatter (Hexbin + 1:1 + OLS slope!)
    pg_all = df_sc["p_gt_kW"].values.astype(float)
    ph_all = df_sc["p_hat_kW"].values.astype(float)
    p_lim = max(float(np.percentile(pg_all, 99.8)), float(np.percentile(ph_all, 99.8)), 0.5) * 1.06

    hb = ax_b.hexbin(pg_all, ph_all, gridsize=34, cmap="YlOrBr", mincnt=1, bins="log", linewidths=0.1, extent=[0, p_lim, 0, p_lim])
    ax_b.plot([0, p_lim], [0, p_lim], color="#111111", lw=0.95, ls="--", label="1:1 Identity")
    m_des_s42 = xai_sum["layer1_ground_truth_disaggregation"][ds_key]["models"]["desolar_dag"]
    sl_p = float(m_des_s42["pv_ols_slope_pooled"])
    ic_p = float(m_des_s42["pv_ols_intercept_pooled"])
    xg = np.linspace(0, p_lim, 60)
    ax_b.plot(xg, np.clip(sl_p * xg + ic_p, 0, p_lim), color="#0F4D92", lw=1.25, label=f"OLS (slope={sl_p:.2f})")

    r2p_3s = float(row_3s["R2_p_mean"])
    r2p_med_3s = float(row_3s["R2_p_median_mean"])
    rp_3s = float(row_3s["r_p_mean"])
    night_pv_3s = float(row_3s["Night_PV_max_mean"])
    ax_b.text(
        0.04, 0.95,
        f"Full Test (N={len(pg_all):,} h)\n"
        f"$r_p$ = {rp_3s:.3f}, $R^2_p$ = {r2p_3s:.3f}\n"
        f"Med $R^2_p$ = {r2p_med_3s:.3f}\n"
        f"Night PV = {night_pv_3s:.3f} kW",
        transform=ax_b.transAxes, ha="left", va="top", fontsize=5.7,
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CBD5E1", alpha=0.93),
    )
    ax_b.set_xlim(0, p_lim)
    ax_b.set_ylim(0, p_lim)
    ax_b.set_xlabel(r"True Sub-Metered PV $p_{\mathrm{GT}}$ (kW)")
    ax_b.set_ylabel(r"Blind Recovered $\hat{p}$ (kW)")
    ax_b.set_title("Full-Test Blind BTM PV Recovery", pad=5)
    ax_b.legend(loc="lower right", fontsize=5.6, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax_b.grid(True, axis="both")
    _panel_tag(ax_b, "b", x=-0.22, y=1.06)

    # Right Bottom (Panel c):
    # - For Ausgrid (Fig6A): Full-Test Gross Load Scatter + Per-Feeder R2 ablation strip inset OR clean paired display!
    # - For PTProsumer (Fig6B): Per-Feeder R2_p & R2_l across active test homes + Aggregation-Scale Contrast vs Ausgrid!
    if not is_ptprosumer:
        lg_all = df_sc["l_gt_kW"].values.astype(float)
        lh_all = df_sc["l_hat_kW"].values.astype(float)
        l_max = max(float(np.percentile(lg_all, 99.6)), float(np.percentile(lh_all, 99.6))) * 1.05
        ax_c.hexbin(lg_all, lh_all, gridsize=34, cmap="BuGn", mincnt=1, bins="log", linewidths=0.1, extent=[0, l_max, 0, l_max])
        ax_c.plot([0, l_max], [0, l_max], color="#111111", lw=0.95, ls="--")
        r2l_3s = float(row_3s["R2_l_mean"])
        rl_3s = float(row_3s["r_l_mean"])
        pf_des = df_pf[df_pf["model"] == "desolar_dag"]
        pf_woh = df_pf[df_pf["model"] == "desolar_dag_wo_history_desolarize"]
        ax_c.text(
            0.04, 0.95,
            f"{len(pf_des)} Virtual LV Feeders (24–25 homes/VF)\n"
            f"$r_l$ = {rl_3s:.3f}, $R^2_l$ = {r2l_3s:.3f}\n"
            f"Per-VF $R^2_p$ IQR: [{pf_des['R2_p'].quantile(0.25):.3f}, {pf_des['R2_p'].quantile(0.75):.3f}]\n"
            f"w/o HistDeSol: $R^2_l\\!\\rightarrow\\!{pf_woh['R2_l'].mean():.3f}$",
            transform=ax_c.transAxes, ha="left", va="top", fontsize=5.5,
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CBD5E1", alpha=0.93),
        )
        ax_c.set_xlim(0, l_max)
        ax_c.set_ylim(0, l_max)
        ax_c.set_xlabel(r"True Gross Load $l_{\mathrm{GT}}$ (kW)")
        ax_c.set_ylabel(r"Blind Recovered $\hat{l}$ (kW)")
        ax_c.set_title("Full-Test Blind Gross Load Recovery", pad=5)
        ax_c.grid(True, axis="both")
    else:
        # PTProsumer 1h: Per-Prosumer R2_p & R2_l horizontal grouped bars + aggregation scale comparison vs Ausgrid!
        pf_des = df_pf[df_pf["model"] == "desolar_dag"].sort_values("R2_p", ascending=False).reset_index(drop=True)
        yp = np.arange(len(pf_des))
        h = 0.36
        ax_c.barh(yp - h / 2, pf_des["R2_p"], height=h, color="#D55E00", alpha=0.88, label=r"Blind PV $R^2_p$")
        ax_c.barh(yp + h / 2, pf_des["R2_l"], height=h, color="#009E73", alpha=0.85, label=r"Blind Load $R^2_l$")
        ax_c.axvline(0.0, color="#333333", lw=0.7)
        for i, r in pf_des.iterrows():
            ax_c.text(max(0.02, float(r["R2_p"]) + 0.02), i - h / 2, f"{r['R2_p']:.2f}", va="center", ha="left", fontsize=5.5, color="#9E3E00", fontweight="bold")
            lv = float(r["R2_l"])
            ax_c.text(max(0.02, lv + 0.02) if lv >= 0 else lv - 0.02, i + h / 2, f"{lv:.2f}", va="center",
                      ha=("left" if lv >= 0 else "right"), fontsize=5.3, color="#006B4E")
        ax_c.set_yticks(yp)
        ax_c.set_yticklabels(pf_des["feeder_id"].tolist(), fontsize=6.0)
        ax_c.invert_yaxis()
        ax_c.set_xlim(-0.24, 1.15)
        ax_c.set_xlabel(r"Full-Test Per-Home Blind $R^2$")
        ax_c.set_title("Per-Home Disagg. & Scale Contrast", pad=20)
        ax_c.legend(loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=2, fontsize=5.4,
                    handlelength=1.4, columnspacing=0.9, frameon=False)
        pt_r2l_3s = float(row_3s["R2_l_mean"])
        aus_main_df = pd.read_csv(out_dir / "ausgrid_vf_1h_main_summary.csv")
        aus_r2l_3s = float(aus_main_df[(aus_main_df["protocol"] == "A") & (aus_main_df["pred_len"] == 24) & (aus_main_df["model"] == "desolar_dag")]["R2_l_mean"].iloc[0])
        ax_c.text(
            0.98, 0.04,
            f"Scale contrast:\n1-home $R^2_l$={pt_r2l_3s:.3f}\nvs 24–25-home VF\nAusgrid $R^2_l$={aus_r2l_3s:.3f}\n(PR_07 fault-masked)",
            transform=ax_c.transAxes, ha="right", va="bottom", fontsize=5.15, color="#334155",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#CBD5E1", alpha=0.95),
        )
        ax_c.grid(True, axis="x")

    _panel_tag(ax_c, "c", x=-0.22, y=(1.13 if is_ptprosumer else 1.06))

    # Combine compact source data (7-day waveform + per-feeder summary)
    src_out = pd.concat([df_wf.assign(table="7day_waveform"), df_pf.assign(table="per_feeder_full_test")], ignore_index=True)
    return _save_all(fig, fig_dir, src_dir, stem, src_out)


# ===========================================================================
# FIGURE 7: Model diagnostics (Counterfactual + Mechanisms + Dual IG + Waterfall)
# ===========================================================================
def make_fig7(xai_dir: Path, fig_dir: Path, src_dir: Path) -> Dict[str, str]:
    xai = json.loads((xai_dir / "xai_engineering_summary.json").read_text(encoding="utf-8"))
    df_wf = pd.read_csv(xai_dir / "layer3_s2c_counterfactual_waveform.csv")
    df_snow = pd.read_csv(xai_dir / "layer3_snow_transmittance.csv")
    df_az = pd.read_csv(xai_dir / "layer3_azimuth_efficiency.csv")
    df_gf = pd.read_csv(xai_dir / "layer3_fusion_gate.csv")
    df_ig = pd.read_csv(xai_dir / "layer4_ig_group_summary.csv")
    df_wat = pd.read_csv(xai_dir / "layer4_s2c_waterfall.csv")

    fig = plt.figure(figsize=(FIG_W, 7.15))
    gs_main = GridSpec(3, 1, figure=fig, height_ratios=[1.22, 0.92, 1.15], hspace=0.44, left=0.08, right=0.97, top=0.92, bottom=0.07)

    # Row 1: Panel a (Full-Width Clean S2C Flip-Day Counterfactual)
    ax_a = fig.add_subplot(gs_main[0, 0])
    # Row 2: Panel b (3 Crisp Sub-Axes: Snow Attenuation | Diurnal E/W Azimuth | DAG Fusion Gate)
    gs_b = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_main[1, 0], wspace=0.33)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[0, 1])
    ax_b3 = fig.add_subplot(gs_b[0, 2])
    # Row 3: Panel c (Dual-Branch IG Orthogonal Attribution) & Panel d (S2C Single-Sample Waterfall)
    gs_cd = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_main[2, 0], width_ratios=[1.0, 1.12], wspace=0.30)
    ax_c = fig.add_subplot(gs_cd[0, 0])
    ax_d = fig.add_subplot(gs_cd[0, 1])

    # ---- Panel a: Clean S2C Counterfactual (feeder_150) ----
    s2c_meta = xai["layer3_mechanism_counterfactual"]["selected_s2c_case"]
    df_h = df_wf[df_wf["segment"] == "hist"]
    df_f = df_wf[df_wf["segment"] == "fut"]

    ax_a.axvspan(10, 14, color="#DBEAFE", alpha=0.55, zorder=0, label="S2C Midday Window")
    ax_a.axvline(0.0, color="#111111", lw=1.0, ls=":")
    ax_a.axhline(0.0, color="#64748B", lw=0.65, ls="--")

    ax_a.fill_between(df_h["rel_hour"], df_h["y_true_kW"], df_h["l_hat_kW"], color="#F5B041", alpha=0.32, lw=0, label=r"Stripped PV $\hat{p}_{\mathrm{hist}}$")
    ax_a.plot(df_h["rel_hour"], df_h["y_true_kW"], color="#475569", lw=1.25, label=r"Raw History $y_{\mathrm{hist}}$ (Sunny Dips)")
    ax_a.plot(df_h["rel_hour"], df_h["l_hat_kW"], color="#009E73", lw=1.35, ls="-.", label=r"De-Solarized $\hat{l}_{\mathrm{hist}}=y_{\mathrm{hist}}+\hat{p}_{\mathrm{hist}}$")

    ax_a.plot(df_f["rel_hour"], df_f["y_true_kW"], color="#111111", lw=1.65, label=r"Cloudy Actual $y_{\mathrm{fut}}$")
    ax_a.plot(df_f["rel_hour"], df_f["desolar_y_hat_kW"], color="#0F4D92", lw=1.75, label=r"DeSolar-DAG $\hat{y}_{\mathrm{fut}}$")
    ax_a.plot(df_f["rel_hour"], df_f["l_hat_kW"], color="#009E73", lw=1.05, ls=":", label=r"Predicted Gross $\hat{l}_{\mathrm{fut}}$")
    ax_a.plot(df_f["rel_hour"], df_f["dag_y_hat_kW"], color="#D55E00", lw=1.45, ls="--", label="Vanilla DAG (Polluted)")

    ax_a.text(
        0.015, 0.08,
        f"Feeder {s2c_meta['feeder_id']} (C3 Deep PV | $k_t$: {s2c_meta['kt_prev_mid']:.2f}→{s2c_meta['kt_fut_mid']:.2f})\n"
        f"Full-24h MAE: DeSolar {s2c_meta['des_mae_24h']:.2f} vs DAG {s2c_meta['dag_mae_24h']:.2f} kW (−{s2c_meta['gain_24h_pct']:.1f}%)\n"
        f"Midday MAE:  DeSolar {s2c_meta['des_mae_midday']:.2f} vs DAG {s2c_meta['dag_mae_midday']:.2f} kW (−{s2c_meta['gain_midday_pct']:.1f}%)",
        transform=ax_a.transAxes, ha="left", va="bottom", fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", alpha=0.94),
    )
    ax_a.set_xlim(-48, 23)
    ax_a.set_xticks(np.arange(-48, 25, 12))
    ax_a.set_ylim(-41, 29)
    ax_a.set_xlabel("Hours Relative to S2C Forecast Origin $t_0$  ($t<0$: Sunny History,  $t\\geq0$: Overcast Target)")
    ax_a.set_ylabel("Active Power (kW)")
    ax_a.legend(loc="lower center", bbox_to_anchor=(0.50, 1.02), ncol=4, fontsize=5.6, columnspacing=0.85, handlelength=1.5)
    ax_a.grid(True, axis="both")
    ax_a.text(-0.08, 1.18, "a", transform=ax_a.transAxes, fontsize=9.5, fontweight="bold", color="#111111")

    # ---- Panel b1: Learned Snow Transmittance eta_snow(SH) (0..15 cm) ----
    ax_b1.plot(df_snow["SH_cm"], df_snow["eta_snow"], color="#0F4D92", lw=1.65)
    ax_b1.fill_between(df_snow["SH_cm"], 0, df_snow["eta_snow"], color="#56B4E9", alpha=0.20, lw=0)
    ax_b1.axvline(1.0, color="#B64342", lw=0.85, ls=":")
    kink_row = df_snow[df_snow["has_snow_flag"] == 1].iloc[0]
    ax_b1.annotate(
        "Snow flag\nthresh. 1 cm",
        xy=(float(kink_row["SH_cm"]), float(kink_row["eta_snow"])), xytext=(4.2, 0.90),
        fontsize=5.3, color="#B64342",
        arrowprops=dict(arrowstyle="->", color="#B64342", lw=0.65),
    )
    ax_b1.set_xlim(0, 15)
    ax_b1.set_ylim(0.0, 1.08)
    ax_b1.set_xlabel("Snow Depth SH (cm)")
    ax_b1.set_ylabel(r"Transmittance $\eta_{\mathrm{snow}}$")
    ax_b1.set_title(r"Snow Gate ($\eta(0)\equiv1$)", pad=4, fontsize=6.9)
    ax_b1.grid(True, axis="both")
    ax_b1.text(-0.27, 1.08, "b", transform=ax_b1.transAxes, fontsize=9.5, fontweight="bold", color="#111111")

    # ---- Panel b2: Learned Diurnal E/W Azimuth Gain 2*sigmoid(h_dir) ----
    az_meta = xai["layer3_mechanism_counterfactual"]["azimuth_efficiency"]
    n_east_az = int(az_meta["east_group_n"])
    n_west_az = int(az_meta["west_group_n"])
    df_azd = df_az[(df_az["local_hour"] >= 6) & (df_az["local_hour"] <= 18)].sort_values("local_hour")
    hrs_az = df_azd["local_hour"].values
    ax_b2.plot(hrs_az, df_azd["east_eff_dir_mean"], color="#D55E00", lw=1.5, marker="o", ms=2.8, label=f"East-leaning (n={n_east_az})")
    ax_b2.fill_between(hrs_az, df_azd["east_eff_dir_mean"] - df_azd["east_eff_dir_std"],
                       df_azd["east_eff_dir_mean"] + df_azd["east_eff_dir_std"], color="#D55E00", alpha=0.14, lw=0)
    ax_b2.plot(hrs_az, df_azd["west_eff_dir_mean"], color="#0F4D92", lw=1.5, ls="--", marker="s", ms=2.6, mfc="white", label=f"West-leaning (n={n_west_az})")
    ax_b2.fill_between(hrs_az, df_azd["west_eff_dir_mean"] - df_azd["west_eff_dir_std"],
                       df_azd["west_eff_dir_mean"] + df_azd["west_eff_dir_std"], color="#0F4D92", alpha=0.14, lw=0)
    ax_b2.axvline(12.0, color="#64748B", lw=0.65, ls=":")
    ax_b2.set_xlim(6, 18)
    ax_b2.set_xticks([6, 9, 12, 15, 18])
    ax_b2.set_ylim(0.74, 1.05)
    ax_b2.set_xlabel("Local Solar Hour")
    ax_b2.set_ylabel(r"Dir. Gain $2\sigma(h_{\mathrm{dir}})$")
    ax_b2.set_title("Learned E/W Azimuth Gain", pad=4, fontsize=6.9)
    ax_b2.legend(loc="lower center", fontsize=5.3, handlelength=1.4, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax_b2.grid(True, axis="both")

    # ---- Panel b3: Module 3 DAG TCM/CCM Fusion Gate g_fus(h) across h=1..24 ----
    h_gf = df_gf["horizon_h"].values
    ax_b3.plot(h_gf, df_gf["desolar_s2c_g_tcm_mean"], color="#0F4D92", lw=1.55, label="DeSolar-DAG (S2C)")
    ax_b3.fill_between(h_gf, df_gf["desolar_s2c_g_tcm_mean"] - df_gf["desolar_s2c_g_tcm_std"],
                       df_gf["desolar_s2c_g_tcm_mean"] + df_gf["desolar_s2c_g_tcm_std"], color="#0F4D92", alpha=0.16, lw=0)
    ax_b3.plot(h_gf, df_gf["dag_s2c_g_tcm_mean"], color="#E69F00", lw=1.25, ls="--", label="Vanilla DAG (S2C)")
    ax_b3.set_xlim(1, 24)
    ax_b3.set_xticks([1, 6, 12, 18, 24])
    ax_b3.set_ylim(0.0, 0.42)
    ax_b3.set_xlabel("Forecast Horizon Step $h$")
    ax_b3.set_ylabel(r"TCM Gate $g_{\mathrm{fus}}(h)$")
    ax_b3.set_title("DAG Dual-Fusion Gate", pad=4, fontsize=6.9)
    ax_b3.legend(loc="upper right", fontsize=5.3, handlelength=1.4, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ccm_pct = 100.0 * (1.0 - float(df_gf["desolar_s2c_g_tcm_mean"].mean()))
    ax_b3.text(0.96, 0.14, rf"CCM weight $1-g_{{\mathrm{{fus}}}}\approx{ccm_pct:.0f}\%$", transform=ax_b3.transAxes,
               ha="right", va="bottom", fontsize=5.2, color="#334155")
    ax_b3.grid(True, axis="both")

    # ---- Panel c: Dual-Branch Integrated Gradients Orthogonal Attribution (Load vs PV + w/o-IB leakage) ----
    grp_short = [
        ("Solar Irradiance & Sky", "Solar Irrad.\n& Sky"),
        ("Solar Geometry", "Solar\nGeometry"),
        ("Snow Cover", "Snow\nCover"),
        ("Calendar & Diurnal", "Calendar &\nDiurnal"),
        ("Thermal & Weather", "Thermal &\nWeather"),
    ]
    ig_des = df_ig[df_ig["model"] == "desolar_dag"].set_index("feature_group")
    ig_wob = df_ig[df_ig["model"] == "desolar_dag_wo_bottleneck"].set_index("feature_group")

    yg = np.arange(len(grp_short))
    bh = 0.34
    load_des = [float(ig_des.loc[g, "load_branch_pct"]) for g, _ in grp_short]
    pv_des = [float(ig_des.loc[g, "pv_branch_pct"]) for g, _ in grp_short]
    load_wob = [float(ig_wob.loc[g, "load_branch_pct"]) for g, _ in grp_short]
    pv_wob = [float(ig_wob.loc[g, "pv_branch_pct"]) for g, _ in grp_short]

    ax_c.barh(yg - bh / 2, load_des, height=bh, color="#009E73", alpha=0.90, edgecolor="#111111", lw=0.4, label=r"Load Branch $\hat{l}_{\mathrm{fut}}$ (IB)")
    ax_c.barh(yg + bh / 2, pv_des, height=bh, color="#D55E00", alpha=0.90, edgecolor="#111111", lw=0.4, label=r"PV Branch $\hat{p}_{\mathrm{fut}}$ (IB)")
    # Overlay hollow diamond markers showing w/o-Bottleneck cross-branch leakage!
    ax_c.scatter(load_wob, yg - bh / 2, marker="D", s=16, facecolors="white", edgecolors="#006B4E", lw=0.95, zorder=6, label="w/o-IB (Load leak)")
    ax_c.scatter(pv_wob, yg + bh / 2, marker="s", s=16, facecolors="white", edgecolors="#9E3E00", lw=0.95, zorder=6, label="w/o-IB (PV leak)")

    for i, (lv, pv, lw_v, pw_v) in enumerate(zip(load_des, pv_des, load_wob, pv_wob)):
        # Load branch label: put wide bars INSIDE in crisp white bold (clears w/o-IB diamonds & legend!)
        if lv >= 25.0:
            ax_c.text(lv - 2.0, i - bh / 2, f"{lv:.1f}%", va="center", ha="right",
                      fontsize=5.4, fontweight="bold", color="white", zorder=5)
        else:
            x_l = 3.6 if lw_v < 4.0 else 1.0
            ax_c.text(x_l, i - bh / 2, f"{lv:.1f}%" if lv > 0.01 else "0%", va="center", ha="left",
                      fontsize=5.2, fontweight="bold", color=("#006B4E" if lv > 0 else "#64748B"))
        # PV branch label: put 81.5% INSIDE in white bold, keep 18.4% cleanly outside!
        if pv >= 25.0:
            ax_c.text(pv - 2.0, i + bh / 2, f"{pv:.1f}%", va="center", ha="right",
                      fontsize=5.4, fontweight="bold", color="white", zorder=5)
        elif pv > 0.01:
            ax_c.text(pv + 1.5, i + bh / 2, f"{pv:.1f}%", va="center", ha="left",
                      fontsize=5.3, color="#9E3E00", fontweight="bold")
        else:
            x_p = 3.6 if pw_v < 4.0 else 1.0
            ax_c.text(x_p, i + bh / 2, "0%", va="center", ha="left",
                      fontsize=5.2, fontweight="bold", color="#64748B")

    ig_meta = xai["layer4_integrated_gradients_and_waterfall"]["integrated_gradients"]
    n_ig_win = int(ig_meta["n_s2c_windows"])
    m_ig_steps = int(ig_meta["m_steps"])
    ib_leak_max = max(
        float(ig_meta["desolar_dag_orthogonality"]["load_branch_solar_snow_pct"]),
        float(ig_meta["desolar_dag_orthogonality"]["pv_branch_calendar_thermal_pct"]),
    )
    wob_sol_load = float(ig_meta["wo_bottleneck_leakage"]["load_branch_solar_snow_pct"])
    wob_cal_pv = float(ig_meta["wo_bottleneck_leakage"]["pv_branch_calendar_thermal_pct"])
    ax_c.axhline(2.5, color="#B64342", lw=0.9, ls="--")
    ax_c.set_yticks(yg)
    ax_c.set_yticklabels([lbl for _, lbl in grp_short], fontsize=5.9)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0, 108)
    ax_c.set_xlabel("Normalized Integrated Gradients Attribution (%)")
    ax_c.set_title(f"Branch Attribution by Future Input (N={n_ig_win}, m={m_ig_steps})", pad=4, fontsize=7.0)
    ax_c.legend(loc="lower right", fontsize=5.0, handletextpad=0.35, borderpad=0.25,
                frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.95)
    ax_c.text(
        0.98, 0.72,
        f"Strict IB: {ib_leak_max:.2f}% leak\nw/o-IB leaks:\n{wob_sol_load:.1f}% Solar→Load\n{wob_cal_pv:.1f}% Cal/T→PV",
        transform=ax_c.transAxes, ha="right", va="top", fontsize=5.1, color="#922B21",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FFF5F5", ec="#E5A0A0", alpha=0.95),
    )
    ax_c.grid(True, axis="x")
    ax_c.text(-0.24, 1.07, "c", transform=ax_c.transAxes, fontsize=9.5, fontweight="bold", color="#111111")

    # ---- Panel d: Exact Additive Single-Sample S2C Flip-Day Waterfall Breakdown ----
    # Plot 6 additive waterfall bars + 2 clean side-by-side reference bars (Actual & Vanilla DAG)
    wf_main = df_wat[df_wat["step_order"] <= 6].reset_index(drop=True)
    ref_gt = float(df_wat[df_wat["step_key"] == "actual_net"]["value_kW"].iloc[0])
    ref_dag = float(df_wat[df_wat["step_key"] == "dag_net"]["value_kW"].iloc[0])

    # Merge tiny Thermal (+0.08) + Calendar (+2.90) OR keep all 6 clean bars! Keeping 5 core bars + 2 refs = 7 super spacious bars!
    base_v = float(wf_main[wf_main["step_key"] == "baseline_gross"]["value_kW"].iloc[0])
    cal_th = float(wf_main[wf_main["step_key"] == "calendar_shift"]["value_kW"].iloc[0]) + float(wf_main[wf_main["step_key"] == "thermal_shift"]["value_kW"].iloc[0])
    gross_v = float(wf_main[wf_main["step_key"] == "desolar_gross"]["value_kW"].iloc[0])
    pv_sub = float(wf_main[wf_main["step_key"] == "cloud_pv_offset"]["value_kW"].iloc[0])
    net_v = float(wf_main[wf_main["step_key"] == "desolar_net"]["value_kW"].iloc[0])

    bars_spec = [
        ("Base\nGross\n($\\mu_l$)", 0.0, base_v, "#64748B", f"{base_v:.2f}"),
        ("Cal.+Wx\nShift", base_v, gross_v, "#009E73", f"{cal_th:+.2f}"),
        ("De-Sol.\nGross\n($\\hat{l}_{\\mathrm{fut}}$)", 0.0, gross_v, "#2E8B8A", f"{gross_v:.2f}"),
        ("Cloud PV\nOffset\n($-\\hat{p}_{\\mathrm{fut}}$)", gross_v, net_v, "#D55E00", f"{pv_sub:+.2f}"),
        ("DeSolar\nNet\n($\\hat{y}_{\\mathrm{fut}}$)", 0.0, net_v, "#0F4D92", f"{net_v:.2f}"),
        ("Actual\nCloudy\n($y_{\\mathrm{GT}}$)", 0.0, ref_gt, "#1F2937", f"{ref_gt:.2f}"),
        ("Vanilla\nDAG\n(Polluted)", 0.0, ref_dag, "#E69F00", f"{ref_dag:.2f}"),
    ]

    xw = np.arange(len(bars_spec))
    for i, (lbl, y0, y1, col, txt) in enumerate(bars_spec):
        bot = min(y0, y1)
        ht = abs(y1 - y0)
        hatch = "///" if i == 6 else None
        ax_d.bar(i, ht, bottom=bot, width=0.58, color=col, alpha=0.88 if i != 6 else 0.78,
                 edgecolor="#111111", lw=0.55, hatch=hatch, zorder=3)
        # Value label cleanly outside bar top or bottom
        if y1 >= 0:
            yt = max(y0, y1) + 0.55
            va = "bottom"
        else:
            yt = min(y0, y1) - 0.55
            va = "top"
        ax_d.text(i, yt, txt, ha="center", va=va, fontsize=5.6, fontweight="bold", color="#111111")

    # Connector dashed lines for waterfall flow (steps 0->1->2->3->4)
    ax_d.plot([0.29, 0.71], [base_v, base_v], color="#475569", lw=0.7, ls=":")
    ax_d.plot([1.29, 1.71], [gross_v, gross_v], color="#475569", lw=0.7, ls=":")
    ax_d.plot([2.29, 2.71], [gross_v, gross_v], color="#475569", lw=0.7, ls=":")
    ax_d.plot([3.29, 3.71], [net_v, net_v], color="#475569", lw=0.7, ls=":")
    ax_d.axvline(4.5, color="#64748B", lw=0.85, ls="--")
    ax_d.axhline(0.0, color="#111111", lw=0.75)

    ax_d.set_xticks(xw)
    ax_d.set_xticklabels([b[0] for b in bars_spec], fontsize=5.4)
    ax_d.set_ylim(-11.2, 13.8)
    ax_d.set_ylabel("Midday 10–14h Power (kW)")
    ax_d.set_title(f"Single-Sample S2C Additive Waterfall ({s2c_meta['feeder_id']})", pad=4, fontsize=6.9)
    wf_meta = xai["layer4_integrated_gradients_and_waterfall"]["s2c_waterfall"]
    p_cs = float(wf_meta["counterfactual_clearsky_pv_kW"])
    cl_err = float(wf_meta["additive_closure_err_kW"])
    ax_d.text(
        0.03, 0.06,
        f"Cloud damps PV: {p_cs:.1f}→{abs(pv_sub):.1f} kW\nClosure err = {cl_err:.2e} kW",
        transform=ax_d.transAxes, ha="left", va="bottom", fontsize=5.2, color="#0F4D92",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#CBD5E1", alpha=0.93),
    )
    ax_d.grid(True, axis="y")
    ax_d.text(-0.18, 1.07, "d", transform=ax_d.transAxes, fontsize=9.5, fontweight="bold", color="#111111")

    src_out = pd.concat([
        df_wf.assign(table="a_s2c_waveform"),
        df_snow.assign(table="b1_snow"),
        df_az.assign(table="b2_azimuth"),
        df_gf.assign(table="b3_fusion_gate"),
        df_ig.assign(table="c_dual_ig"),
        df_wat.assign(table="d_waterfall"),
    ], ignore_index=True)
    return _save_all(fig, fig_dir, src_dir, "Fig7_xai_counterfactual_and_attribution", src_out)


# ===========================================================================
# FIGURE 8: Blind Oracle Capacity Audit (200-Feeder Scatter + Multi-Horizon + PV=0)
# ===========================================================================
def make_fig8(xai_dir: Path, fig_dir: Path, src_dir: Path) -> Dict[str, str]:
    xai = json.loads((xai_dir / "xai_engineering_summary.json").read_text(encoding="utf-8"))
    l2 = xai["layer2_blind_oracle_capacity"]
    df_200 = pd.read_csv(xai_dir / "layer2_oracle_200_feeders.csv")
    df_stab = pd.read_csv(xai_dir / "layer2_oracle_horizon_stability.csv")

    fig = plt.figure(figsize=(FIG_W, 3.65))
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.22, 1.0], wspace=0.30, left=0.08, right=0.97, top=0.90, bottom=0.13)
    ax_a = fig.add_subplot(gs[0, 0])
    gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], height_ratios=[1.22, 1.0], hspace=0.52)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0])

    # ---- Panel a: Full 200-Feeder Blind Oracle Scatter (Seen 168 + Unseen Lockbox 32 + 95% Boot CI) ----
    df_s = df_200[~df_200["is_unseen"]]
    df_u = df_200[df_200["is_unseen"]]

    x_all = df_200["PV_systems_kW"].values.astype(float)
    y_all = df_200["kappa_kw_mean"].values.astype(float)
    sl = float(l2["all_feeders"]["ols_slope"])
    ic = float(l2["all_feeders"]["ols_intercept_kw"])
    xg = np.linspace(0, 175, 100)

    # Bootstrap 95% CI band on OLS line
    rng = np.random.default_rng(42)
    y_boot = np.empty((1000, len(xg)), dtype=float)
    for bi in range(1000):
        idx = rng.integers(0, len(x_all), size=len(x_all))
        sb, ib = np.polyfit(x_all[idx], y_all[idx], 1)
        y_boot[bi] = sb * xg + ib
    ax_a.fill_between(xg, np.percentile(y_boot, 2.5, axis=0), np.percentile(y_boot, 97.5, axis=0),
                      color="#94A3B8", alpha=0.25, lw=0, zorder=1)
    ax_a.plot(xg, sl * xg + ic, color="#111111", lw=1.25, ls="--", zorder=2,
              label=f"OLS: {sl:.2f}x + {ic:.1f} (95% CI)")

    ax_a.scatter(df_s["PV_systems_kW"], df_s["kappa_kw_mean"], s=18, color="#0F4D92",
                 alpha=0.72, edgecolors="white", lw=0.3, zorder=3,
                 label=f"Seen Substations (n={len(df_s)})")
    ax_a.scatter(df_u["PV_systems_kW"], df_u["kappa_kw_mean"], s=32, marker="^", color="#D55E00",
                 edgecolors="#111111", lw=0.45, alpha=0.95, zorder=5,
                 label=f"Unseen 24-Sub. Lockbox (n={len(df_u)})")

    # Clean non-overlapping physical callouts (feeder_157 well below stats box & feeder_187)
    r157 = df_200[df_200["feeder_id"] == "feeder_157"].iloc[0]
    ax_a.annotate(
        f"feeder_157 (C1)\n{float(r157['PV_systems_kW']):.0f} kW registered, "
        f"{float(r157['kappa_kw_mean']):.1f} inferred gain",
        xy=(float(r157["PV_systems_kW"]), float(r157["kappa_kw_mean"])),
        xytext=(12, 114), fontsize=5.3, color="#0F4D92", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#0F4D92", lw=0.72, connectionstyle="arc3,rad=-0.10"),
    )
    r187 = df_200[df_200["feeder_id"] == "feeder_187"].iloc[0]
    ax_a.annotate(
        f"feeder_187\nYr 2 / Yr 1 = {float(r187['yr2_vs_yr1_pv_ratio']):.3f}",
        xy=(float(r187["PV_systems_kW"]), float(r187["kappa_kw_mean"])),
        xytext=(124, 34), fontsize=5.2, color="#334155",
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.68),
    )

    st_a = l2["all_feeders"]
    st_u = l2["unseen_lockbox_feeders"]
    ax_a.text(
        0.03, 0.96,
        f"All (N=200): ρ={st_a['spearman_rho']:.4f}, r={st_a['pearson_r']:.4f}, $R^2$={st_a['r2_linear']:.4f}\n"
        f"Unseen (32): ρ={st_u['spearman_rho']:.4f}, r={st_u['pearson_r']:.4f}, $R^2$={st_u['r2_linear']:.4f}",
        transform=ax_a.transAxes, ha="left", va="top", fontsize=5.5,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", alpha=0.94),
    )
    ax_a.set_xlim(-6, 178)
    ax_a.set_ylim(-5, 162)
    ax_a.set_xlabel("Held-Out Installed PV Capacity (kW)")
    ax_a.set_ylabel(r"Blind Inferred Solar Gain $s_0\hat{\kappa}_i$ (kW / kW m$^{-2}$)")
    ax_a.set_title("Inferred gain and registered PV capacity (H = 24)", pad=5)
    ax_a.legend(loc="lower right", fontsize=5.4, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax_a.grid(True, axis="both")
    _panel_tag(ax_a, "a", x=-0.16, y=1.05)

    # ---- Panel b1 (Top Right): Multi-Horizon Stability (H=24/48/96/168, 3-seed mean ± std) ----
    hs = [24, 48, 96, 168]
    xh = np.arange(len(hs))
    for split, col, mk, ls, lbl, filled in [
        ("unseen", "#D55E00", "^", "-",  "Unseen Pearson r (n=32)", True),
        ("all",    "#0F4D92", "o", "-",  "All Spearman ρ (n=200)",  True),
        ("all_r",  "#009E73", "s", "--", "All Pearson r (n=200)",   False),
    ]:
        if split == "all_r":
            sub = df_stab[df_stab["split"] == "all"].set_index("horizon_H").loc[hs]
            yv, ev = sub["pearson_seed_mean"].values, sub["pearson_seed_std"].values
        elif split == "unseen":
            sub = df_stab[df_stab["split"] == "unseen"].set_index("horizon_H").loc[hs]
            yv, ev = sub["pearson_seed_mean"].values, sub["pearson_seed_std"].values
        else:
            sub = df_stab[df_stab["split"] == "all"].set_index("horizon_H").loc[hs]
            yv, ev = sub["spearman_seed_mean"].values, sub["spearman_seed_std"].values
        ax_b1.errorbar(
            xh, yv, yerr=ev, color=col, marker=mk, ls=ls, lw=1.35, ms=4.0, capsize=2.4,
            markerfacecolor=(col if filled else "white"),
            markeredgecolor=("white" if filled else col), markeredgewidth=(0.5 if filled else 0.9),
            label=lbl,
        )
    ax_b1.set_xticks(xh)
    ax_b1.set_xticklabels([f"H={h}" for h in hs], fontsize=6.0)
    ax_b1.set_ylim(0.885, 0.955)
    ax_b1.set_ylabel("Oracle Correlation")
    ax_b1.set_title("Multi-Horizon Stability (3-Seed Mean ± Std)", pad=4, fontsize=6.8)
    ax_b1.legend(loc="lower left", fontsize=5.2, handlelength=1.4, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax_b1.grid(True, axis="both")
    ax_b1.text(-0.20, 1.08, "b", transform=ax_b1.transAxes, fontsize=9.5, fontweight="bold", color="#111111")

    # ---- Panel b2 (Bottom Right): True PV=0 (n=24) Specificity Calibration vs Archetypes ----
    df_pv0 = df_200[df_200["PV_systems_kW"] <= 1e-6]["kappa_kw_mean"].values
    df_c1p = df_200[(df_200["archetype_id"] == 0) & (df_200["PV_systems_kW"] > 1e-6)]["kappa_kw_mean"].values
    df_c2 = df_200[df_200["archetype_id"] == 1]["kappa_kw_mean"].values
    df_c3 = df_200[df_200["archetype_id"] == 2]["kappa_kw_mean"].values

    groups = [df_pv0, df_c1p, df_c2, df_c3]
    g_lbls = [f"True PV=0\n(n={len(df_pv0)})", f"C1 PV>0\n(n={len(df_c1p)})", f"C2 Mild\n(n={len(df_c2)})", f"C3 Deep\n(n={len(df_c3)})"]
    g_cols = ["#64748B", "#4C78A8", "#E69F00", "#D55E00"]

    bp = ax_b2.boxplot(
        groups, positions=np.arange(1, 5), widths=0.50, patch_artist=True, showfliers=False,
        medianprops=dict(color="#111111", lw=1.1),
        boxprops=dict(lw=0.65, edgecolor="#222222"),
        whiskerprops=dict(lw=0.65, color="#333333"),
        capprops=dict(lw=0.65, color="#333333"),
    )
    for patch, col in zip(bp["boxes"], g_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.60)
    med0 = float(np.median(df_pv0))
    spec_ratio = float(l2["true_zero_pv_audit"]["specificity_ratio_c3_to_pv0"])
    ax_b2.annotate(
        f"PV=0 median {med0:.1f} kW\nMean ratio (C3 / PV=0) {spec_ratio:.1f}",
        xy=(1.0, med0 + 4.0), xytext=(1.55, 82.0),
        fontsize=5.3, color="#334155", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#475569", lw=0.65),
    )
    ax_b2.set_xticks([1, 2, 3, 4])
    ax_b2.set_xticklabels(g_lbls, fontsize=5.5)
    ax_b2.set_ylabel(r"Inferred $s_0\hat{\kappa}_i$ (kW)")
    ax_b2.set_ylim(-4, 132)
    ax_b2.set_title("Inferred gain by feeder group", pad=4, fontsize=6.8)
    ax_b2.grid(True, axis="y")

    src_out = pd.concat([df_200.assign(table="200_feeders"), df_stab.assign(table="horizon_stability")], ignore_index=True)
    return _save_all(fig, fig_dir, src_dir, "Fig8_blind_oracle_capacity_audit", src_out)


# ===========================================================================
# Master Entry Point
# ===========================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Render DeSolar-DAG publication figures.")
    parser.add_argument("--data_dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out_dir", type=Path, default=ROOT / "results" / "outputs",
                        help="Experiment output directory containing the summary tables.")
    parser.add_argument("--xai_dir", type=Path, help="Default is <out_dir>/xai.")
    parser.add_argument("--fig_dir", type=Path, default=ROOT / "results" / "publication_figures")
    parser.add_argument("--only", default="", help="Comma-separated file keys (1,2,3,4,5,6a,6b,7,8). "
                        "Use 2,3,4,5 with the bundled tables. Default renders the full set.")
    args = parser.parse_args()

    apply_pub_rc()
    data_dir = args.data_dir
    out_dir = args.out_dir
    xai_dir = args.xai_dir or out_dir / "xai"
    fig_dir = args.fig_dir
    src_dir = fig_dir / "source_data"

    only_set = set(x.strip().lower() for x in args.only.split(",") if x.strip())

    tasks = [
        ("1",  "Fig1_feederbw_mining_archetypes",     lambda: make_fig1(data_dir, out_dir, fig_dir, src_dir)),
        ("2",  "Fig2_desolardag_architecture",        lambda: make_fig2(fig_dir, src_dir)),
        ("3",  "Fig3_global_accuracy_and_friedman",   lambda: make_fig3(out_dir, fig_dir, src_dir)),
        ("4",  "Fig4_protocol_b_c_stress",            lambda: make_fig4(out_dir, fig_dir, src_dir)),
        ("5",  "Fig5_efficiency_pareto",              lambda: make_fig5(out_dir, fig_dir, src_dir)),
        ("6a", "Fig6A_blind_disaggregation_ausgrid",  lambda: _make_fig6_common("ausgrid", "Fig6A_blind_disaggregation_ausgrid", "Ausgrid VF 1h", xai_dir, out_dir, fig_dir, src_dir, is_ptprosumer=False)),
        ("6b", "Fig6B_blind_disaggregation_ptprosumer", lambda: _make_fig6_common("ptprosumer", "Fig6B_blind_disaggregation_ptprosumer", "PTProsumer 1h", xai_dir, out_dir, fig_dir, src_dir, is_ptprosumer=True)),
        ("7",  "Fig7_xai_counterfactual_and_attribution", lambda: make_fig7(xai_dir, fig_dir, src_dir)),
        ("8",  "Fig8_blind_oracle_capacity_audit",    lambda: make_fig8(xai_dir, fig_dir, src_dir)),
    ]

    valid = {token for key, stem, _ in tasks for token in (key, stem.lower())}
    unknown = only_set - valid
    if unknown or (args.only and not only_set):
        parser.error(f"Invalid --only selection {args.only!r}. Choose from 1,2,3,4,5,6a,6b,7,8.")

    manifest_path = fig_dir / "publication_figures_manifest.json"
    manifest: Dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8")) if (only_set and manifest_path.exists()) else {}

    print("Generating DeSolar-DAG Publication Figure Suite (300 DPI PNG + PDF + SVG + source_data)...", flush=True)
    for key, stem, fn in tasks:
        if only_set and key not in only_set and stem.lower() not in only_set:
            continue
        try:
            manifest[stem] = fn()
        except FileNotFoundError as exc:
            parser.error(f"{stem} needs {exc.filename}. See docs/FIGURES.md for prerequisites "
                         "or use --only 2,3,4,5 with the bundled tables.")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] All requested figures exported -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

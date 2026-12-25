"""Verify the released benchmark on CPU without meter data or model weights."""

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_experiments import compute_dm_and_friedman  # noqa: E402

OUTPUT = ROOT / "results" / "outputs"
STATS = ROOT / "results" / "statistics"
RUN = ["dataset", "protocol", "pred_len", "model"]
PAIR = ["family", "dataset", "protocol", "pred_len", "split", "proposed", "baseline"]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def load_losses():
    index = pd.read_csv(STATS / "index.csv")
    banks, strides = {}, {}
    with np.load(STATS / "origin_mae.npz", allow_pickle=False) as archive:
        check(len(index) == len(archive.files) == index["array"].nunique() == 441, "Loss count")
        for row in index.itertuples(index=False):
            key = (row.dataset, row.protocol, row.pred_len, row.split, row.model)
            values = archive[row.array]
            check(key not in banks and row.n_seeds == 3, f"Duplicate or incomplete record {key}")
            check(values.shape == (row.n_origins,) and np.isfinite(values).all()
                  and (values >= 0).all(), f"Invalid loss series {key}")
            banks[key] = [values]
            stride = strides.setdefault((row.dataset, row.pred_len), row.eval_stride)
            check(stride == row.eval_stride and stride > 0, f"Stride mismatch {key}")
    return banks, strides


def verify_main():
    main = pd.read_csv(OUTPUT / "global_main_summary.csv").set_index(RUN).sort_index()
    raw = pd.concat([pd.read_csv(p) for p in sorted(OUTPUT.glob("*_main_per_seed.csv"))])
    check(len(main) == 220 and len(raw) == 660, "Main benchmark size")
    grouped = raw.groupby(RUN)
    check(grouped.seed.apply(lambda s: sorted(s) == [42, 2024, 2025]).all(), "Seed coverage")
    check((main.n_seeds == 3).all(), "Seeds in summary")
    pd.testing.assert_index_equal(main.index, grouped.size().index)
    for metric in ["MAE", "RMSE", "Flip_MAE_S2C", "Flip_MAE_C2S", "Unseen_MAE"]:
        avg = grouped[metric].mean()
        np.testing.assert_allclose(avg, main[metric + "_mean"], atol=1e-10, rtol=1e-9,
                                   equal_nan=True, err_msg=metric)
    grid = main["MAE_mean"].unstack("model")
    check(grid.shape == (20, 11) and grid.notna().all().all(), "Rank grid")
    wins = int(grid["desolar_dag"].eq(grid.min(axis=1)).sum())
    rank = grid.rank(axis=1)["desolar_dag"].mean()
    check(wins == 12 and rank == 2.5, "Overall MAE ranks")
    print(f"Seen MAE: {wins}/20 settings with lowest error, mean rank {rank:.2f}")
    return main.reset_index()


def verify_tests(main):
    banks, strides = load_losses()
    with tempfile.TemporaryDirectory() as folder:
        dm, rankings = compute_dm_and_friedman(Path(folder), banks, strides, main, "check")
    reference = pd.read_csv(OUTPUT / "dm_tests_bh_fdr.csv")
    expected = {"proto_a_main": 280, "ablations": 84, "proto_c": 42}
    check(dm.groupby("family").size().to_dict() == expected, "Test family size")
    check(not dm.duplicated(PAIR).any(), "Duplicate comparison")
    for name in [None, *expected]:
        rows = dm if name is None else dm[dm.family == name]
        table = reference if name is None else pd.read_csv(OUTPUT / f"dm_tests_{name}_bh_fdr.csv")
        pd.testing.assert_frame_equal(rows.set_index(PAIR).sort_index(),
                                      table.set_index(PAIR).sort_index(),
                                      check_dtype=False, rtol=1e-7, atol=1e-10)
    for (family, split), group in dm.groupby(["family", "split"]):
        wins = int(group.proposed_better_q05.sum())
        losses = int(group.sig_q05.sum()) - wins
        print(f"{family} {split} at q < 0.05: {wins} lower, {losses} higher, "
              f"{len(group) - wins - losses} inconclusive")
    published = json.loads((OUTPUT / "friedman_nemenyi.json").read_text(encoding="utf-8"))
    for grid in ["primary_mae", "all_key_slices"]:
        actual, target = rankings[grid], published[grid]
        for key in ["n_models", "n_settings", "avg_ranks", "ranked_models"]:
            check(actual[key] == target[key], f"{grid} {key}")
        for key in ["friedman_chi2", "friedman_p_value", "iman_davenport_F",
                    "iman_davenport_p_value", "nemenyi_cd_05", "nemenyi_cd_10"]:
            np.testing.assert_allclose(actual[key], target[key], rtol=1e-7, atol=1e-25,
                                       err_msg=f"{grid} {key}")
    print("Verified 441 loss series, 406 paired tests, family-wise BH adjustments and ranks.")


if __name__ == "__main__":
    verify_tests(verify_main())
    n_b = sum(len(pd.read_csv(p)) for p in OUTPUT.glob("*_protocol_b_per_seed.csv"))
    n_eff = len(pd.read_csv(OUTPUT / "efficiency_benchmark.csv"))
    check(n_b == 1176 and n_eff == 88, "Protocol B or efficiency table coverage")
    print(f"Table coverage: {n_b} Protocol B rows and {n_eff} efficiency rows.")

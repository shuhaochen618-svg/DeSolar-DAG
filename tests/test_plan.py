"""Check the experiment grid without training or reading meter data."""

from collections import Counter
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import run_experiments as driver  # noqa: E402


class PlanReady(Exception):
    """Stop at the boundary between job planning and fitting."""


class TestExperimentPlan(unittest.TestCase):
    def test_full_grid_matches_archived_errors(self):
        with (ROOT / "results/statistics/index.csv").open(encoding="utf-8", newline="") as f:
            index = list(csv.DictReader(f))
        expected = {(r["dataset"], r["protocol"], int(r["pred_len"]), r["model"], seed)
                    for r in index if r["split"] == "seen" for seed in (42, 2024, 2025)}
        self.assertEqual(len(expected), 945)
        keys = []
        groups = Counter()
        n_stress = 0
        for ds in sorted({r["dataset"] for r in index}):
            meta = {"step_minutes": 15 if ds.endswith("15m") else 60}
            with TemporaryDirectory() as out, redirect_stdout(io.StringIO()), \
                    patch.object(driver, "load_npz_bundle", return_value=meta), \
                    patch.object(driver, "_execute_jobs", side_effect=PlanReady) as execute:
                with self.assertRaises(PlanReady):
                    driver.run_suite(ds + ".npz", mode="full", batch_size=512, out_dir=out)
            for job in execute.call_args.args[0]:
                keys.append((ds, job["protocol"], job["pred_len"], job["model_name"], job["seed"]))
                groups[job["group"]] += 1
                if job["do_proto_b"]:
                    self.assertEqual(job["protocol"], "A")
                    self.assertEqual(job["pred_len"], 4 if ds.endswith("15m") else 24)
                    n_stress += 1
        self.assertEqual(set(keys), expected)
        self.assertEqual(len(keys), len(expected))
        self.assertEqual(groups, {"main": 660, "ablation": 180, "protocol_c": 105})
        self.assertEqual(n_stress, 105)

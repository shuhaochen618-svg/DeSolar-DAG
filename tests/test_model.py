"""Offline CPU checks for DeSolar-DAG. Run from the repository root with
python -m unittest discover -s tests -v
"""

import unittest

import torch

from src.models import SOLAR_IDX, _make_synthetic_batch, build_model, compute_model_loss


class TestDeSolarDAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            cls.model = build_model("desolar_dag", seq_len=168, pred_len=24).cpu().eval()

    def setUp(self):
        # One week of hourly history and one forecast day for two sites.
        y, self.target, s, sf, e, ef, obs, self.valid = _make_synthetic_batch(
            2, 168, 24, 12, 18, torch.device("cpu"), seed=42
        )
        self.inputs = dict(y_hist=y, s_hist=s, s_fut=sf, e_hist=e, e_fut=ef, obs_hist=obs)

    @torch.no_grad()
    def test_disaggregation(self):
        # Nonzero irradiance at night makes the daylight gate test nontrivial.
        for key in ("s_hist", "s_fut"):
            solar = self.inputs[key]
            night = solar[..., SOLAR_IDX["m_sun"]] == 0
            solar[..., SOLAR_IDX["DirR"]][night] = 0.5

        out = self.model(**self.inputs)
        for key in ("y_hat", "l_hat_fut", "p_hat_fut", "l_hat_hist", "p_hat_hist"):
            self.assertEqual(out[key].shape, (2, 168 if key.endswith("hist") else 24))
            self.assertTrue(torch.isfinite(out[key]).all(), key)
        for part in ("hist", "fut"):
            pv = out["p_hat_" + part]
            night = self.inputs["s_" + part][..., SOLAR_IDX["m_sun"]] == 0
            self.assertTrue(night.any())
            self.assertTrue((pv[night] == 0).all())
            self.assertTrue((pv[~night] > 0).any())
            self.assertTrue((pv >= 0).all())
        torch.testing.assert_close(out["l_hat_hist"], self.inputs["y_hist"] + out["p_hat_hist"])
        torch.testing.assert_close(out["y_hat"], out["l_hat_fut"] - out["p_hat_fut"])

    @torch.no_grad()
    def test_future_inputs_are_partitioned_at_fixed_history(self):
        out = self.model(**self.inputs)
        dark = self.model(**{**self.inputs, "s_fut": torch.zeros_like(self.inputs["s_fut"])})
        warm = self.model(**{**self.inputs, "e_fut": self.inputs["e_fut"] + 1})
        self.assertTrue(torch.equal(out["l_hat_fut"], dark["l_hat_fut"]))
        self.assertTrue(torch.equal(out["p_hat_fut"], warm["p_hat_fut"]))
        self.assertFalse(torch.equal(out["y_hat"], dark["y_hat"]))

    @torch.no_grad()
    def test_protocol_c_masks_future_weather(self):
        baseline = self.model(**self.inputs, protocol="C")
        # Leave solar geometry, clear-sky irradiance and calendar inputs intact.
        self.inputs["s_fut"][..., [0, 1, 2, 4, 5, 9, 10]] += 1
        self.inputs["e_fut"][..., 10:] += 1
        changed = self.model(**self.inputs, protocol="C")
        for key in ("l_hat_fut", "p_hat_fut", "y_hat"):
            self.assertTrue(torch.equal(baseline[key], changed[key]), key)

    @torch.no_grad()
    def test_zero_pv_recovers_same_load_backbone(self):
        inputs = self.inputs
        norm, stats = self.model.revin.normalize(inputs["y_hist"])
        dag = self.model.dag(norm, inputs["e_hist"], inputs["e_fut"])
        expected = self.model.revin.denormalize(dag["x_fut_hat"], stats)
        out = self.model(**inputs, force_zero_pv=True)
        self.assertTrue(torch.equal(expected, out["y_hat"]))

    def test_net_load_loss_backpropagates_to_both_branches(self):
        self.model.zero_grad(set_to_none=True)
        loss = compute_model_loss(
            self.model(**self.inputs), self.target, obs_fut=self.valid,
            y_hist=self.inputs["y_hist"], obs_hist=self.inputs["obs_hist"],
            s_hist=self.inputs["s_hist"],
        )["total"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for branch in (self.model.dag, self.model.solar_net):
            grads = [p.grad for p in branch.parameters() if p.grad is not None]
            self.assertTrue(any(g.abs().sum() > 0 for g in grads))
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))

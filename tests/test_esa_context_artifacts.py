"""Integrity of all paired context runs, primary decisions and saved weights."""

import hashlib
import json
import pickle
import unittest

import numpy as np
import pandas as pd
import torch

from esa_context_experiment import OUT, MODES, SEEDS, SOURCE, valid_completion, group_mask
from esa_context_model import ContextMSTF
from esa_experiment import threshold_for_nominal_budget
from opssat import ROOT


class ContextArtifactTests(unittest.TestCase):
    def test_frozen_sources_all_runs_and_capacity(self):
        plan = json.loads((OUT / "plan.json").read_text(encoding="utf-8"))
        for name, expected in plan["source_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected, name)
        complete = list((OUT / "development").glob("*/*/complete.json"))+list((OUT / "replay").glob("*/*/complete.json"))
        self.assertEqual(len(complete), 98)
        self.assertEqual(len(list((OUT / "replay").glob("*/*/weights.pt"))), 72)
        capacities = []
        for path in complete:
            self.assertTrue(valid_completion(path.parent))
            rows = pd.read_csv(path.parent / "policy_metrics.csv")
            self.assertEqual(len(rows), 9)
            self.assertTrue(rows.calibration_fpr.le(rows.budget+1e-12).all())
            self.assertTrue(rows.alert_duty.between(0, 1).all())
            cost = json.loads((path.parent / "cost.json").read_text(encoding="utf-8"))
            if (path.parent / "weights.pt").exists():
                capacities.append(cost["parameters"])
        self.assertEqual(len(set(capacities)), 1)

    def test_exact_parent_membership_and_fixed_score_decisions(self):
        for stage, channels in (("development", [41]), ("replay", range(41, 47))):
            for number in channels:
                channel = f"channel_{number}"; base = OUT / stage / channel
                parent = SOURCE / stage / channel
                metadata = json.loads((base / "membership.json").read_text(encoding="utf-8"))
                self.assertTrue(metadata["context_target_value_excluded"])
                self.assertFalse(metadata["context_fitting_uses_labels"])
                self.assertEqual(metadata["source_manifest_sha256"], hashlib.sha256((parent / "complete.json").read_bytes()).hexdigest())
                cal = pd.read_parquet(parent / "calibration.parquet")
                test = pd.read_parquet(parent / "evaluation.parquet")
                fit = pd.read_parquet(parent / "fitting_examples.parquet")
                self.assertEqual(metadata["fit_count"], len(fit))
                self.assertTrue(fit.index.max() < cal.index.min() < test.index.min())
                for path in base.glob("*/complete.json"):
                    arrays = np.load(path.parent / "scores.npz")
                    self.assertTrue(np.isfinite(arrays["calibration"]).all())
                    self.assertTrue(np.isfinite(arrays["evaluation"]).all())
                    self.assertEqual(len(arrays["calibration"]), len(cal))
                    self.assertEqual(len(arrays["evaluation"]), len(test))
                    threshold = threshold_for_nominal_budget(arrays["calibration"][~cal.anomaly.to_numpy()], .001)
                    alerts = arrays["evaluation"] > threshold
                    rows = pd.read_csv(path.parent / "policy_metrics.csv")
                    primary = rows[rows.policy.eq("fixed") & rows.budget.eq(.001)].iloc[0]
                    self.assertEqual(int((alerts & ~test.anomaly.to_numpy()).sum()), primary.false_positive_windows)

    def test_unique_event_counts_and_seed_labels(self):
        mission = pd.read_csv(OUT / "mission_metrics.csv")
        self.assertEqual(len(mission), 126)
        self.assertTrue(mission.anomaly_events.eq(29).all())
        self.assertTrue(mission.rare_events.eq(36).all())
        diagnostic = mission[mission.budget.eq(.001)]
        self.assertTrue(diagnostic.anomaly_low_background_hit.le(diagnostic.anomaly_hit).all())
        self.assertEqual(set(mission[mission.model.eq("full")].seed), set(SEEDS))
        self.assertEqual(set(mission[mission.model.eq("linear_full")].seed), {42})
        events = pd.read_csv(OUT / "channel_event_predictions.csv")
        self.assertFalse(events.duplicated(["channel", "model", "seed", "policy", "budget", "category", "event_id"]).any())

    def test_saved_full_model_reproduces_calibration_scores(self):
        from esa_audit import ESA_DATA, load_events
        from esa_context_data import load_context_grid, make_context
        from esa_experiment import load_channel, window_features, window_tensors
        base = OUT / "replay/channel_41"
        pre = pickle.loads((base / "preprocessing.pkl").read_bytes())
        parent = SOURCE / "replay/channel_41"
        source = json.loads((parent / "complete.json").read_text(encoding="utf-8"))
        cal = pd.read_parquet(parent / "calibration.parquet").iloc[:4096]
        raw = load_channel(ESA_DATA, "channel_41")
        events = load_events(ESA_DATA); events = events[events.Channel.eq("channel_41")]
        _, bins = window_features(raw[(raw.index >= pd.Timestamp(source["fit_end"])) &
                                     (raw.index < pd.Timestamp(source["calibration_end"]))], events)
        sequence, stat = window_tensors(cal, bins, pre["scaling"], pre["statistics"])
        grid, _ = load_context_grid()
        context = make_context(grid, cal.index, "channel_41")[pre["context_columns"]].astype(np.float32)
        encoded = pre["context_transform"].transform(context.to_numpy())*group_mask(pre, "full")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = ContextMSTF(encoded.shape[1]).to(device).eval()
        model.load_state_dict(torch.load(base / "full_42/weights.pt", map_location="cpu"))
        previous = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
            with torch.no_grad():
                actual = model(sequence.to(device), stat.to(device), torch.from_numpy(encoded).to(device)).cpu().numpy()
        finally:
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = previous
        expected = np.load(base / "full_42/scores.npz")["calibration"][:4096]
        np.testing.assert_allclose(actual, expected, atol=3e-5 if device == "cuda" else 1e-4, rtol=1e-5 if device == "cuda" else 1e-4)


if __name__ == "__main__":
    unittest.main()

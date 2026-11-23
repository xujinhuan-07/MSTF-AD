"""Check feature-group isolation and completed factorial experiment integrity."""

import json
import unittest
import numpy as np
import pandas as pd

from opssat import ROOT, load_features
from quality_ablation import GROUPS, MODES, FULL, mask_features
from quality_features import QUALITY_FEATURES


class AblationMechanismTests(unittest.TestCase):
    def test_groups_partition_all_features(self):
        columns = [column for names in GROUPS.values() for column in names]
        self.assertEqual(columns, QUALITY_FEATURES)
        self.assertEqual(len(columns), len(set(columns)))
        self.assertEqual(len(MODES), 8)
        self.assertEqual(len(set(MODES.values())), 8)

    def test_disabled_groups_have_no_information(self):
        extra = np.arange(28, dtype=np.float32).reshape(2, 14) + 1
        for mode, flags in MODES.items():
            output = mask_features(extra, flags)
            for (name, columns), enabled in zip(GROUPS.items(), flags):
                indices = [QUALITY_FEATURES.index(column) for column in columns]
                expected = extra[:, indices] if enabled else np.zeros((2, len(indices)))
                np.testing.assert_array_equal(output[:, indices], expected)
            self.assertEqual(output.shape, extra.shape)
        np.testing.assert_array_equal(mask_features(extra, MODES[FULL]), extra)
        self.assertTrue(extra.min() > 0)


class AblationArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = ROOT / "outputs/quality_ablation"

    def test_all_cells_complete_with_equal_capacity(self):
        frame = pd.read_csv(self.out / "metrics.csv")
        self.assertEqual(len(frame), 432)
        self.assertEqual(len(list((self.out / "runs").glob("*/complete.json"))), 72)
        self.assertEqual(len(list((self.out / "runs").glob("*/weights.pt"))), 54)
        self.assertEqual(frame.parameters.nunique(), 1)
        self.assertTrue(frame.calibration_fpr.le(frame.budget + 1e-12).all())
        self.assertEqual(set(frame["mode"]), set(MODES))

    def test_original_folds_and_unseen_official_test(self):
        columns = ["fold", "segment"]
        a = pd.read_csv(self.out / "fold_assignments.csv").sort_values(columns).reset_index(drop=True)
        b = pd.read_csv(ROOT / "outputs/quality_pilot/fold_assignments.csv").sort_values(columns).reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)
        features = load_features(); train = set(features.index[features.train.eq(1)]); test = set(features.index[features.train.eq(0)])
        predictions = pd.read_csv(self.out / "predictions.csv")
        self.assertEqual(set(predictions.segment), train)
        self.assertFalse(set(predictions.segment) & test)
        self.assertTrue(predictions.groupby(["mode", "policy", "budget", "seed", "segment"]).size().eq(1).all())

    def test_reused_scores_match_and_manifest_remains_frozen(self):
        import hashlib
        plan = json.loads((self.out / "plan.json").read_text(encoding="utf-8"))
        for key in ("reused_artifacts", "source_sha256"):
            for name, expected in plan[key].items():
                self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), expected, name)
        for fold in range(3):
            for seed in (42, 43, 44):
                for mode, source_mode in (("none", "capacity_control"), (FULL, "quality")):
                    source = pd.read_csv(ROOT / "outputs/quality_pilot/runs" / f"fold{fold}_{source_mode}_{seed}" / "predictions.csv")
                    source = source[source.policy.eq("nominal_quantile") & source.budget.eq(.01)].sort_values("segment")
                    target = pd.read_csv(self.out / "runs" / f"fold{fold}_{mode}_{seed}" / "predictions.csv")
                    target = target[target.policy.eq("normal_rank") & target.budget.eq(.01)].sort_values("segment")
                    np.testing.assert_array_equal(source.segment, target.segment)
                    np.testing.assert_allclose(source.score, target.score, atol=1e-12, rtol=0)

    def test_balanced_group_effects_recompute_from_all_cells(self):
        frame = pd.read_csv(self.out / "metrics.csv")
        frame = frame[frame.policy.eq("normal_rank") & frame.budget.eq(.01)]
        effects = pd.read_csv(self.out / "factorial_paired_effects.csv")
        self.assertEqual(len(effects), 108)
        for position, group in enumerate(GROUPS):
            enabled = {name for name, flags in MODES.items() if flags[position]}
            for field in ["recall", "fpr", "average_precision", "pauc_01"]:
                expected = frame[frame["mode"].isin(enabled)][field].mean() - frame[~frame["mode"].isin(enabled)][field].mean()
                self.assertAlmostEqual(effects[effects.group.eq(group)][field].mean(), expected, places=12)

    def test_all_saved_decisions_recompute_from_archived_scores(self):
        from sklearn.metrics import average_precision_score, roc_auc_score
        frame = pd.read_csv(self.out / "metrics.csv")
        predictions = pd.read_csv(self.out / "predictions.csv")
        groups = predictions.groupby(["mode", "fold", "seed", "policy", "budget"])
        for row in frame.itertuples(index=False):
            current = groups.get_group((row.mode, row.fold, row.seed, row.policy, row.budget))
            np.testing.assert_array_equal(current.alert, current.score.gt(row.threshold).astype(int))
            self.assertEqual(int((current.alert.eq(1) & current.anomaly.eq(1)).sum()), row.tp)
            self.assertEqual(int((current.alert.eq(1) & current.anomaly.eq(0)).sum()), row.fp)
            if row.policy == "normal_rank" and row.budget == .01:
                self.assertAlmostEqual(average_precision_score(current.anomaly, current.score), row.average_precision, places=12)
                self.assertAlmostEqual(roc_auc_score(current.anomaly, current.score, max_fpr=.01), row.pauc_01, places=12)

    def test_newly_trained_weights_reproduce_masked_scores(self):
        import torch
        from sklearn.preprocessing import QuantileTransformer
        from sklearn.model_selection import StratifiedKFold, train_test_split
        from opssat import load_opssat
        from quality_features import extract_quality
        from preprocessing import SegmentPreprocessor
        from mstf import MSTF
        from improvement_pilot import scores
        features, raw = load_opssat(); features = features[features.train.eq(1)]
        raw = raw[raw.segment.isin(features.index)]
        fit_rows, val_rows = next(StratifiedKFold(3, shuffle=True, random_state=20261121).split(features, features.anomaly))
        fit, _ = train_test_split(features.iloc[fit_rows], test_size=.25,
                                  stratify=features.iloc[fit_rows].anomaly, random_state=900)
        sequence, statistics = SegmentPreprocessor(128).fit(fit, raw).transform(features, raw)
        quality = extract_quality(features, raw)
        transform = QuantileTransformer(n_quantiles=min(256, len(fit)), output_distribution="normal", random_state=42)
        transform.fit(quality.loc[fit.index].to_numpy())
        extra = transform.transform(quality.to_numpy()).astype(np.float32)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark = False
        model = MSTF(32, "mstf").to(device)
        model.load_state_dict(torch.load(self.out / "runs/fold0_dynamics_42/weights.pt", map_location="cpu"))
        model.eval(); torch.set_num_threads(3)
        actual = scores(model, (sequence, np.concatenate([statistics, mask_features(extra, MODES["dynamics"])], axis=1)), val_rows, device)
        expected = pd.read_csv(self.out / "runs/fold0_dynamics_42/predictions.csv")
        expected = expected[expected.policy.eq("normal_rank") & expected.budget.eq(.01)].set_index("segment").loc[features.iloc[val_rows].index]
        # Match the original inference device, row order and batch size. CUDA
        # TF32 convolution is not bitwise-equivalent to CPU float32 inference.
        np.testing.assert_allclose(actual, expected.score, atol=3e-5 if device == "cuda" else .01,
                                   rtol=1e-5 if device == "cuda" else .002)

    def test_cpu_candidate_is_recalibrated_without_validation_labels(self):
        from assess_improvements import rank_threshold
        frame = pd.read_csv(self.out / "cpu_candidate_metrics.csv")
        predictions = pd.read_csv(self.out / "cpu_candidate_predictions.csv")
        self.assertEqual(len(frame), 9)
        self.assertEqual(set(frame["mode"]), {"stability_gaps"})
        self.assertTrue(frame.calibration_fpr.le(.01 + 1e-12).all())
        self.assertEqual(int(frame.changed_validation_decisions.sum()), 0)
        for _, row in frame.iterrows():
            current = predictions[predictions.fold.eq(row.fold) & predictions.seed.eq(row.seed)]
            cal = current[current.split.eq("calibration")]
            val = current[current.split.eq("validation")]
            self.assertFalse(set(cal.segment) & set(val.segment))
            threshold = rank_threshold(cal.anomaly, cal.score, .01)
            self.assertAlmostEqual(threshold, row.threshold, places=10)
            np.testing.assert_array_equal(val.alert, val.score.gt(threshold).astype(int))
            self.assertEqual(int((val.alert.eq(1) & val.anomaly.eq(1)).sum()), row.tp)
            self.assertEqual(int((val.alert.eq(1) & val.anomaly.eq(0)).sum()), row.fp)


if __name__ == "__main__":
    unittest.main()

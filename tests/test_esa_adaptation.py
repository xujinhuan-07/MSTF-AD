"""Past-only reference behavior and alarm-budget mechanics."""

import unittest
import json
import hashlib
import numpy as np
import pandas as pd

from esa_adaptation import SETTINGS, OUT, past_reference, residual_scores
from esa_experiment import threshold_for_nominal_budget


class PastReferenceTests(unittest.TestCase):
    def setUp(self):
        self.index=pd.date_range("2020-01-01",periods=24*45,freq="h",tz="UTC")
        self.values=pd.Series(np.sin(np.arange(len(self.index))/5),index=self.index)
        self.target=pd.date_range("2020-02-01",periods=24*10,freq="h",tz="UTC")
        self.settings=dict(SETTINGS,min_history_windows=20)

    def test_future_telemetry_cannot_change_past_reference(self):
        cutoff=pd.Timestamp("2020-02-06",tz="UTC")
        first=past_reference(self.values,self.target,0.,1.,settings=self.settings)
        changed=self.values.copy(); changed.loc[cutoff:]=1e9
        second=past_reference(changed,self.target,0.,1.,settings=self.settings)
        pd.testing.assert_frame_equal(first.loc[:cutoff],second.loc[:cutoff])

    def test_current_and_previous_day_are_not_used(self):
        target=pd.DatetimeIndex([pd.Timestamp("2020-02-01",tz="UTC")])
        first=past_reference(self.values,target,0.,1.,settings=self.settings)
        changed=self.values.copy();changed.loc["2020-01-31":]=1e9
        second=past_reference(changed,target,0.,1.,settings=self.settings)
        pd.testing.assert_frame_equal(first,second)

    def test_guard_quarantines_extreme_history(self):
        values=pd.Series(1000.,index=self.index)
        ref=past_reference(values,self.target,0.,1.,settings=self.settings)
        self.assertTrue(ref.fallback.all())
        self.assertTrue(ref.center.eq(0).all())
        self.assertTrue(ref.scale.eq(1).all())

    def test_guarded_daily_update_is_bounded(self):
        values=pd.Series(2.,index=self.index)
        ref=past_reference(values,self.target,0.,1.,settings=self.settings)
        self.assertLessEqual(ref.center.iloc[0],.25+1e-12)
        self.assertAlmostEqual(ref.scale.iloc[0],.95)
        self.assertTrue(ref.scale.gt(0).all())

    def test_raw_peaks_survive_residual_scoring(self):
        frame=pd.DataFrame({"min":[-2.,-10.],"max":[3.,1.]},index=self.target[:2])
        ref=pd.DataFrame({"center":[0.],"scale":[2.]},index=self.target[:1].normalize())
        np.testing.assert_array_equal(residual_scores(frame,ref),[1.5,5.])

    def test_combined_system_is_recalibrated_at_same_budget(self):
        a=np.arange(1000,dtype=float);b=a[::-1]
        combined=np.maximum(a,b)
        for budget in (.001,.005,.01):
            threshold=threshold_for_nominal_budget(combined,budget)
            self.assertLessEqual(float((combined>threshold).mean()),budget)

    def test_out_of_order_reference_is_rejected(self):
        with self.assertRaises(ValueError):
            past_reference(self.values.iloc[::-1],self.target,0.,1.,settings=self.settings)


class AdaptationArtifactTests(unittest.TestCase):
    def test_all_seven_runs_and_complete_system_budgets(self):
        directories=[OUT/"development/channel_41"]+[OUT/f"replay/channel_{number}" for number in range(41,47)]
        for directory in directories:
            self.assertTrue((directory/"evaluation_complete.json").exists(),str(directory))
            metadata=json.loads((directory/"scores_complete.json").read_text(encoding="utf-8"))
            for filename,expected in metadata["artifacts_sha256"].items():
                self.assertEqual(hashlib.sha256((directory/filename).read_bytes()).hexdigest(),expected)
            metrics=pd.read_csv(directory/"policy_metrics.csv")
            self.assertEqual(len(metrics),54)
            self.assertTrue(metrics.calibration_fpr.le(metrics.budget+1e-12).all())
            self.assertTrue(metrics.alert_duty.between(0,1).all())
            self.assertTrue(np.isfinite(metrics[["window_fpr","alert_duty","ordinary_window_fpr",
                "ordinary_alert_hours","maximum_alert_episode_minutes"]].to_numpy()).all())
            arrays=np.load(directory/"scores.npz")
            self.assertEqual(len(arrays.files),8)
            self.assertTrue(all(np.isfinite(arrays[name]).all() for name in arrays.files))
            references=pd.read_parquet(directory/"daily_references.parquet")
            self.assertTrue((references.history_end_exclusive<references.index).all())
            self.assertTrue(references.scale.gt(0).all())

    def test_classical_controls_reproduce_previous_runs(self):
        for number in range(41,47):
            current=pd.read_csv(OUT/f"replay/channel_{number}/policy_metrics.csv")
            prior=pd.read_csv(OUT.parent/f"esa_rolling/channel_{number}/policy_metrics.csv")
            names=["global_std","logistic_regression","random_forest"]
            keys=["model","policy","budget"]
            fields=["window_fpr","false_episodes_per_valid_day","anomaly_hit","rare_hit"]
            left=current[current.model.isin(names)].set_index(keys).sort_index()
            right=prior[prior.model.isin(names)].set_index(keys).sort_index()
            np.testing.assert_allclose(left[fields].to_numpy(),right[fields].to_numpy(),atol=1e-12,rtol=1e-12)

    def test_unique_events_and_nonduplicated_matching(self):
        group=pd.read_csv(OUT/"group_metrics.csv")
        self.assertTrue(group.anomalyevents.eq(29).all())
        self.assertTrue(group.rareevents.eq(36).all())
        for number in range(41,47):
            rows=pd.read_csv(OUT/f"replay/channel_{number}/event_predictions.csv")
            self.assertFalse(rows.duplicated(["model","policy","budget","category","event_id"]).any())


if __name__=="__main__":unittest.main()

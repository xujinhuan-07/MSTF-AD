"""Observed-signal descriptor checks and capacity-matched CV integrity."""

import unittest

import numpy as np
import pandas as pd

from opssat import ROOT,load_features
from quality_features import QUALITY_FEATURES,describe_signal,extract_quality


class QualityDescriptorTests(unittest.TestCase):
    def test_zero_and_flat_runs_are_observed_signal_features(self):
        row=dict(zip(QUALITY_FEATURES,describe_signal([0,1,2,3],[0,0,1,1],1)))
        self.assertEqual(row["zero_fraction"],.5)
        self.assertEqual(row["zero_run_fraction"],.5)
        self.assertEqual(row["flat_run_fraction"],.5)
        self.assertAlmostEqual(row["flat_pair_fraction"],2/3)

    def test_long_gaps_break_constant_and_zero_runs(self):
        row=dict(zip(QUALITY_FEATURES,describe_signal([0,1,10,11],[0,0,0,0],1)))
        self.assertEqual(row["zero_fraction"],1.)
        self.assertEqual(row["zero_run_fraction"],.5)
        self.assertEqual(row["flat_run_fraction"],.5)
        self.assertAlmostEqual(row["gap_time_fraction"],8/11)
        self.assertTrue(np.isfinite(list(row.values())).all())

    def test_descriptor_extraction_does_not_use_labels(self):
        features=pd.DataFrame({"sampling":[1.],"anomaly":[0],"train":[1]},index=[11])
        points=pd.DataFrame({"segment":[11]*4,"value":[1.,2.,2.,0.],
                             "timestamp":pd.date_range("2020-01-01",periods=4,freq="s",tz="UTC")})
        first=extract_quality(features,points)
        second=extract_quality(features.assign(anomaly=1,train=0),points)
        pd.testing.assert_frame_equal(first,second)

    def test_duplicate_or_invalid_times_are_rejected(self):
        with self.assertRaises(ValueError):describe_signal([0,0],[1.,2.],1)
        with self.assertRaises(ValueError):describe_signal([0,1],[1.,float("nan")],1)


class QualityArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out=ROOT/"outputs/quality_pilot"

    def test_all_capacity_matched_runs_and_calibration(self):
        rows=pd.read_csv(self.out/"metrics.csv")
        self.assertEqual(len(list((self.out/"runs").glob("*/complete.json"))),27)
        self.assertEqual(len(rows),108)
        self.assertTrue(rows.calibration_fpr.le(rows.budget+1e-12).all())
        counts=rows.groupby("mode").parameters.unique()
        self.assertEqual(counts["capacity_control"].tolist(),counts["quality"].tolist())
        self.assertGreater(counts["quality"][0],counts["original"][0])

    def test_same_folds_and_exclusion_of_official_test(self):
        assignment=pd.read_csv(self.out/"fold_assignments.csv").sort_values(["fold","segment"]).reset_index(drop=True)
        original=pd.read_csv(ROOT/"outputs/improvement_pilot/fold_assignments.csv").sort_values(["fold","segment"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(assignment,original)
        features=load_features()
        train=set(features.index[features.train.eq(1)]);test=set(features.index[features.train.eq(0)])
        predictions=pd.read_csv(self.out/"predictions.csv")
        self.assertEqual(set(predictions.segment),train)
        self.assertFalse(set(predictions.segment)&test)
        descriptions=pd.read_csv(self.out/"observed_descriptors.csv")
        self.assertEqual(set(descriptions.segment),train)
        self.assertEqual(set(descriptions.columns)-{"segment"},set(QUALITY_FEATURES))
        self.assertTrue(np.isfinite(descriptions[QUALITY_FEATURES].to_numpy()).all())


if __name__=="__main__":unittest.main()

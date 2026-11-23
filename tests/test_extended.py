"""Independent checks of temporal models, calibration and completed run artifacts."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from comparison_models import CausalBlock, NEURAL_BASELINES, SequenceBaseline, masked_pool
from extended_experiments import settings, unconstrained_threshold
from extended_experiments import score_model
from opssat import ROOT, FEATURES, load_opssat
from preprocessing import SegmentPreprocessor
from baselines import split_development


class TemporalModelTests(unittest.TestCase):
    def test_masked_pool_excludes_gap_values(self):
        values = torch.tensor([[[1.,1000.,3.],[4.,-1000.,6.]]])
        mask = torch.tensor([[[True,False,True]]])
        torch.testing.assert_close(masked_pool(values,mask),torch.tensor([[2.,5.,3.,6.]]))

    def test_tcn_block_does_not_see_future_samples(self):
        torch.manual_seed(42)
        block = CausalBlock(4,32,4,.2).eval()
        first = torch.randn(2,4,40)
        second = first.clone(); second[:,:,20:] += 100
        with torch.no_grad():
            torch.testing.assert_close(block(first)[:,:,:20],block(second)[:,:,:20])

    def test_sequence_models_are_finite_with_gap_and_empty_masks(self):
        torch.set_num_threads(3)
        sequence = torch.randn(3,4,128); sequence[:,3]=1
        sequence[1,3,20:50]=0; sequence[2,3]=0
        for kind in NEURAL_BASELINES:
            model = SequenceBaseline(kind).eval()
            with torch.no_grad():
                result = model(sequence,torch.zeros(3,18))
                other = model(sequence,torch.ones(3,18)*1000)
            self.assertTrue(torch.isfinite(result).all(),kind)
            self.assertEqual(result.shape,(3,))
            torch.testing.assert_close(result,other)

    def test_unconstrained_calibration_uses_strict_threshold(self):
        labels=np.array([0,0,1,1]); scores=np.array([.1,.7,.8,.9])
        for beta in (.5,1.):
            threshold=unconstrained_threshold(labels,scores,beta)
            np.testing.assert_array_equal(scores > threshold,labels.astype(bool))

    def test_each_setting_changes_only_one_reference_parameter(self):
        configurations=settings()
        self.assertEqual(len(configurations),11)
        reference=configurations[0]
        fields=("length","learning_rate","dropout","positive_weight")
        for setting in configurations[1:]:
            self.assertEqual(sum(getattr(setting,key)!=getattr(reference,key) for key in fields),1)


class CompletedExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output=ROOT / "outputs/extended"
        cls.split=pd.read_csv(cls.output / "split.csv")

    def test_all_predeclared_runs_completed(self):
        plan=json.loads((self.output / "plan.json").read_text(encoding="utf-8"))
        runs=list((self.output / "runs").glob("*/complete.json"))
        self.assertEqual(len(runs),48)
        self.assertEqual(plan["seeds"],[42,43,44])
        self.assertEqual(plan["epochs"],30)
        self.assertEqual(self.split.groupby("split").size().to_dict(),
                         {"calibration":319,"fit":956,"test":529,"validation":319})
        self.assertEqual(self.split.segment.nunique(),2123)
        original=pd.read_csv(ROOT / "outputs/mstf_test/development_split.csv").set_index("segment")
        current=self.split[~self.split.split.eq("test")].set_index("segment")
        pd.testing.assert_frame_equal(original.sort_index(),current.sort_index())

    def test_sensitivity_predictions_never_use_official_test(self):
        validation=set(self.split[self.split.split.eq("validation")].segment)
        test=set(self.split[self.split.split.eq("test")].segment)
        files=list((self.output / "runs").glob("mstf_*/validation_predictions.csv"))
        self.assertEqual(len(files),33)
        for path in files:
            rows=pd.read_csv(path)
            self.assertEqual(set(rows.segment),validation)
            self.assertTrue(set(rows.segment).isdisjoint(test))
            self.assertFalse((path.parent / "test_predictions.csv").exists())

    def test_saved_metrics_recompute_from_all_baseline_predictions(self):
        for stage,n in (("validation",319),("test",529)):
            metrics=pd.read_csv(self.output / stage / "metrics.csv")
            predictions=pd.read_csv(self.output / stage / "predictions.csv")
            self.assertEqual(len(metrics),45)
            self.assertEqual(len(predictions),45*n)
            for _,row in metrics.iterrows():
                current=predictions[predictions.model.eq(row.model) & predictions.seed.eq(row.seed) & predictions.budget.eq(row.budget)]
                self.assertEqual(len(current),n)
                # Float32 CSV scores can round a tied boundary; the saved alert
                # records the decision made before serialization. Away from that
                # boundary, independently verify the strict score comparison.
                alert=current.alert.astype(bool)
                away=(current.score-row.threshold).abs()>1e-6
                np.testing.assert_array_equal(alert[away],current.loc[away,"score"].gt(row.threshold))
                self.assertEqual(int((alert & current.anomaly.eq(1)).sum()),row.tp)
                self.assertEqual(int((alert & current.anomaly.eq(0)).sum()),row.fp)
                self.assertLessEqual(row.calibration_fpr,row.budget + 1e-12)

    def test_saved_neural_weights_reproduce_validation_scores(self):
        features,raw=load_opssat()
        fitting,_,validation=split_development(features[features.train.eq(1)],42)
        inputs=SegmentPreprocessor(128).fit(fitting,raw).transform(validation,raw)
        device="cuda" if torch.cuda.is_available() else "cpu"
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        for kind in NEURAL_BASELINES:
            directory=self.output / "runs" / f"{kind}_reference_42"
            model=SequenceBaseline(kind).to(device).eval()
            model.load_state_dict(torch.load(directory / "weights.pt",map_location="cpu"))
            # Preserve the original device, row order and 128-sample inference
            # batches. CUDA TF32 convolution and CPU float32 are not bitwise equal.
            actual=score_model(model,inputs,np.arange(len(validation)),device)
            saved=pd.read_csv(directory / "validation_predictions.csv")
            expected=saved[saved.budget.eq(.05)].set_index("segment").loc[validation.index,"score"]
            np.testing.assert_allclose(actual,expected,atol=2e-5 if device=="cuda" else .003,
                                       rtol=1e-5 if device=="cuda" else .001,err_msg=kind)

    def test_xgboost_refit_reproduces_validation_predictions(self):
        from xgboost import XGBClassifier
        features,_=load_opssat()
        plan=json.loads((self.output / "plan.json").read_text(encoding="utf-8"))
        # Histogram subsampling also depends on fitting-row order. Reconstruct the
        # actual split operation rather than sorting membership IDs from the CSV.
        fitting,_,validation=split_development(features[features.train.eq(1)],plan["split_seed"])
        self.assertEqual(set(fitting.index),set(self.split[self.split.split.eq("fit")].segment))
        parameters=dict(plan["xgboost"],random_state=42,objective="binary:logistic",eval_metric="logloss",
                        scale_pos_weight=float(fitting.anomaly.eq(0).sum()/fitting.anomaly.eq(1).sum()))
        model=XGBClassifier(**parameters).fit(fitting[FEATURES],fitting.anomaly)
        saved=pd.read_csv(self.output / "runs/xgboost_reference_42/validation_predictions.csv")
        expected=saved[saved.budget.eq(.05)].set_index("segment").loc[validation.index,"score"]
        np.testing.assert_allclose(model.predict_proba(validation[FEATURES])[:,1],expected,atol=1e-7,rtol=1e-7)


if __name__ == "__main__": unittest.main()

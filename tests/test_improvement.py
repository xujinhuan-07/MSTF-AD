"""Check calibration, residual interventions and development-only CV artifacts."""

import json
import unittest

import numpy as np
import pandas as pd
import torch

from improvement_pilot import MODES, build_model, hard_normal_ranking, nominal_threshold
from opssat import ROOT, load_features


class ImprovementMechanismTests(unittest.TestCase):
    def test_normal_quantile_respects_budget_with_ties(self):
        rng = np.random.default_rng(42)
        for n in (3,10,211):
            negative = np.round(rng.normal(size=n),1)
            scores = np.r_[negative,[1.,2.]]
            labels = np.r_[np.zeros(n),[1,1]]
            for budget in (0.,.01,.05,.2):
                threshold = nominal_threshold(labels,scores,budget)
                self.assertLessEqual((negative > threshold).mean(),budget + 1e-12)
                # A pure normal calibration rule cannot use anomaly values.
                changed = scores.copy(); changed[-2:] = [-1000.,1000.]
                self.assertEqual(threshold,nominal_threshold(labels,changed,budget))

    def test_hard_normal_loss_pushes_scores_in_correct_directions(self):
        logits = torch.tensor([0.,2.,1.],requires_grad=True)
        loss = hard_normal_ranking(logits,torch.tensor([0.,0.,1.]),negatives=1)
        loss.backward()
        self.assertEqual(float(logits.grad[0]),0.)
        self.assertGreater(float(logits.grad[1]),0.)
        self.assertLess(float(logits.grad[2]),0.)

    def test_common_trunks_start_from_identical_weights(self):
        torch.manual_seed(42); gate = build_model("gate")
        torch.manual_seed(42); residual = build_model("residual")
        for name,value in gate.state_dict().items():
            torch.testing.assert_close(value,residual.state_dict()[name])

    def test_all_variants_produce_finite_logits(self):
        torch.set_num_threads(3)
        sequence=torch.randn(3,4,128);sequence[:,3]=1;sequence[1,3,20:40]=0
        for mode in MODES:
            model=build_model(mode).eval()
            result=model(sequence,torch.zeros(3,18))
            self.assertEqual(result.shape,(3,))
            self.assertTrue(torch.isfinite(result).all())
            if mode in {"auxiliary","ranked"}:
                values=model(sequence,torch.zeros(3,18),return_aux=True)
                self.assertEqual(len(values),3)


class ImprovementArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out=ROOT / "outputs/improvement_pilot"
        cls.assignment=pd.read_csv(cls.out / "fold_assignments.csv")

    def test_pilot_never_scores_official_test_segments(self):
        features=load_features()
        allowed=set(features.index[features.train.eq(1)])
        excluded=set(features.index[features.train.eq(0)])
        self.assertEqual(set(self.assignment.segment),allowed)
        for fold,rows in self.assignment.groupby("fold"):
            sets={name:set(part.segment) for name,part in rows.groupby("split")}
            self.assertFalse(sets["fit"] & sets["calibration"])
            self.assertFalse(sets["fit"] & sets["validation"])
            self.assertFalse(sets["calibration"] & sets["validation"])
            self.assertEqual(set.union(*sets.values()),allowed)
        validation=self.assignment[self.assignment.split.eq("validation")]
        self.assertTrue(validation.groupby("segment").size().eq(1).all())
        predictions=pd.read_csv(self.out / "predictions.csv")
        self.assertFalse(set(predictions.segment) & excluded)
        self.assertEqual(set(predictions.segment),allowed)

    def test_all_paired_comparisons_and_empirical_calibration(self):
        frame=pd.read_csv(self.out / "metrics.csv")
        self.assertEqual(len(list((self.out / "runs").glob("*/complete.json"))),45)
        self.assertEqual(len(frame),180)
        self.assertTrue(frame.groupby(["fold","seed","mode"]).size().eq(4).all())
        self.assertTrue(frame.calibration_fpr.le(frame.budget+1e-12).all())
        self.assertTrue(frame.pauc_01.between(0,1).all())
        for _,rows in frame.groupby(["fold","seed","mode"]):
            self.assertEqual(rows.average_precision.nunique(),1)
            self.assertEqual(rows.pauc_01.nunique(),1)
        assessment=json.loads((self.out / "assessment.json").read_text(encoding="utf-8"))
        self.assertFalse(assessment["deployed"])


if __name__=="__main__": unittest.main()

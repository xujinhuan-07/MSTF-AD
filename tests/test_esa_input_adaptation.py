"""Input affine consistency, midnight behavior and future-data isolation."""

import unittest
import hashlib
import json
import numpy as np
import pandas as pd
import torch

from esa_adaptation import past_reference,SETTINGS
from esa_input_adaptation import OUT,MODES,normalize_statistics,normalized_tensors
from opssat import ROOT
from esa_experiment import window_tensors
from mstf import MSTF


class IdentityStatistics:
    def transform(self,values):return np.asarray(values)


def make_frame(index,value=4.):
    return pd.DataFrame(dict(last=value,min=value,max=value,span=0.,change=0.,range_1h=0.,change_1h=0.,
                            count=np.log1p(1),coverage=1.,anomaly=False,rare=False),index=index)


class InputNormalizationTests(unittest.TestCase):
    def test_anchor_reference_matches_original_encoder(self):
        index=pd.date_range("2020-01-01",periods=36,freq="5min",tz="UTC")
        values=np.sin(np.arange(len(index)))
        bins=pd.DataFrame({"last":values,"min":values-.2,"max":values+.1},index=index)
        frame=make_frame(index[12:]);frame["last"]=values[12:]
        ref=pd.DataFrame({"center":[0.],"scale":[1.]},index=index[:1].normalize())
        adjusted=normalize_statistics(frame,ref,(0.,1.))
        a,b=window_tensors(frame,bins,(0.,1.),IdentityStatistics())
        c,d=normalized_tensors(adjusted,bins,(0.,1.),IdentityStatistics(),ref,(0.,1.))
        np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)

    def test_amplitudes_and_changes_use_the_same_affine_map(self):
        index=pd.date_range("2020-01-02",periods=1,tz="UTC")
        frame=make_frame(index);frame.loc[:,["last","min","max","span","change","range_1h","change_1h"]]=[4.,3.,8.,5.,-2.,6.,3.]
        ref=pd.DataFrame({"center":[2.],"scale":[4.]},index=index)
        result=normalize_statistics(frame,ref,(10.,2.))
        np.testing.assert_allclose(result[["last","min","max","span","change","range_1h","change_1h"]],[[11.,10.5,13.,2.5,-1.,3.,1.5]])
        pd.testing.assert_frame_equal(result[["count","coverage"]],frame[["count","coverage"]])

    def test_midnight_reference_jump_does_not_inject_shape_or_peak(self):
        index=pd.date_range("2020-01-01 23:00",periods=36,freq="5min",tz="UTC")
        bins=pd.DataFrame({"last":4.,"min":4.,"max":4.},index=index)
        frame=make_frame(index[11:15])
        days=pd.date_range("2020-01-01",periods=2,tz="UTC")
        ref=pd.DataFrame({"center":[0.,100.],"scale":[1.,2.]},index=days)
        adjusted=normalize_statistics(frame,ref,(0.,1.))
        signal,_=normalized_tensors(adjusted,bins,(0.,1.),IdentityStatistics(),ref,(0.,1.))
        np.testing.assert_array_equal(signal[:,1:3,:],np.zeros((4,2,12)))
        np.testing.assert_array_equal(signal[:,3,:],np.ones((4,12)))

    def test_future_observations_cannot_change_prior_logits(self):
        index=pd.date_range("2020-01-01",periods=24*12*4,freq="5min",tz="UTC")
        values=np.sin(np.arange(len(index))/20)
        bins=pd.DataFrame({"last":values,"min":values-.1,"max":values+.1},index=index)
        frame=make_frame(index[12:]);frame["last"]=values[12:]
        history_index=pd.date_range(pd.Timestamp("2019-12-01",tz="UTC"),end=index[-1],freq="5min")
        offset=history_index.get_loc(index[0])
        history=pd.Series(np.sin((np.arange(len(history_index))-offset)/20),index=history_index)
        cutoff=pd.Timestamp("2020-01-03",tz="UTC")
        changed=history.copy();changed.loc[cutoff:]=1e8
        changed_bins=bins.copy();changed_bins.loc[cutoff:,["last","min","max"]]=1e8
        settings=dict(SETTINGS,min_history_windows=20)
        first=past_reference(history,frame.index,0.,1.,mode="unfiltered",settings=settings)
        second=past_reference(changed,frame.index,0.,1.,mode="unfiltered",settings=settings)
        self.assertFalse(first.fallback.any())
        prior=frame[frame.index<cutoff]
        torch.manual_seed(42);model=MSTF(7,"mstf").eval();torch.set_num_threads(3)
        outputs=[]
        for ref,observations in ((first,bins),(second,changed_bins)):
            adjusted=normalize_statistics(prior,ref,(0.,1.))
            a,b=normalized_tensors(adjusted,observations,(0.,1.),IdentityStatistics(),ref,(0.,1.))
            with torch.no_grad():outputs.append(model(a,b).numpy())
        np.testing.assert_array_equal(*outputs)


class InputArtifactTests(unittest.TestCase):
    def test_seven_paired_runs_with_frozen_sources_and_finite_scores(self):
        plan=json.loads((OUT/"plan.json").read_text(encoding="utf-8"))
        for filename,expected in plan["source_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT/filename).read_bytes()).hexdigest(),expected)
        for directory in [OUT/"development/channel_41"]+[OUT/f"replay/channel_{number}" for number in range(41,47)]:
            manifest=json.loads((directory/"complete.json").read_text(encoding="utf-8"))
            for filename,expected in manifest["sha256"].items():
                self.assertEqual(hashlib.sha256((directory/filename).read_bytes()).hexdigest(),expected)
            metrics=pd.read_csv(directory/"policy_metrics.csv")
            self.assertEqual(len(metrics),18)
            self.assertTrue(metrics.calibration_fpr.le(metrics.budget+1e-12).all())
            arrays=np.load(directory/"scores.npz")
            self.assertEqual(len(arrays.files),4)
            self.assertTrue(all(np.isfinite(arrays[name]).all() for name in arrays.files))
            shapes=[]
            for mode in MODES:
                state=torch.load(directory/f"{mode}_weights.pt",map_location="cpu")
                shapes.append({key:tuple(value.shape) for key,value in state.items()})
            self.assertEqual(*shapes)

    def test_warmup_exclusion_and_past_only_reference(self):
        for directory in [OUT/"development/channel_41"]+[OUT/f"replay/channel_{number}" for number in range(41,47)]:
            manifest=json.loads((directory/"complete.json").read_text(encoding="utf-8"))
            fit=pd.read_parquet(directory/"fitting_examples.parquet")
            warmup=pd.Timestamp(manifest["warmup_end"])
            self.assertTrue((fit.index>=warmup+pd.Timedelta(hours=1)).all())
            self.assertTrue((fit.index<pd.Timestamp(manifest["fit_end"])).all())
            self.assertEqual(fit.anomaly.sum(),manifest["positive_examples"])
            reference=pd.read_parquet(directory/"daily_references.parquet")
            self.assertTrue((reference.history_end_exclusive<reference.index).all())
            self.assertTrue(reference.scale.gt(0).all())
            # Prefix anchors can be independently rebuilt from the previous
            # failure experiment's unnormalized fitting-period observations.
            stage="development" if manifest["development"] else "replay"
            prior=pd.read_parquet(OUT.parent/f"esa_adaptation/{stage}/{manifest['channel']}/fitting_history.parquet")
            prefix=prior.loc[prior.index<warmup,"last"]
            np.testing.assert_allclose(manifest["anchor"],[prefix.median(),prefix.quantile(.75)-prefix.quantile(.25)],rtol=0,atol=0)

    def test_unique_events_and_no_duplicate_verdicts(self):
        summary=pd.read_csv(OUT/"group_metrics.csv")
        self.assertTrue(summary.anomaly_events.eq(29).all())
        self.assertTrue(summary.rare_events.eq(36).all())
        for number in range(41,47):
            events=pd.read_csv(OUT/f"replay/channel_{number}/event_predictions.csv")
            self.assertFalse(events.duplicated(["model","policy","budget","category","event_id"]).any())
            current=events[events.model.eq("raw_matched")&events.policy.eq("fixed")&events.budget.eq(.001)].set_index(["category","event_id"]).has_valid_window.sort_index()
            old=pd.read_csv(OUT.parent/f"esa_adaptation/replay/channel_{number}/event_predictions.csv")
            previous=old[old.model.eq("mstf")&old.policy.eq("fixed")&old.budget.eq(.001)].set_index(["category","event_id"]).has_valid_window.sort_index()
            pd.testing.assert_series_equal(current,previous)


if __name__=="__main__":unittest.main()

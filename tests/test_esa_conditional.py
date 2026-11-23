"""Normal-only conditional prediction, physical peaks and verified artifacts."""

import json
import pickle
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from esa_conditional import (OUT,MODES,PARENT,REQUIRED,event_changes,fit_bundle,predict_bundle,
                             residual_score,valid_run,verify_parent)
from esa_context_data import CHANNELS,OUTPUT,feature_groups,make_context,sha256
from opssat import ROOT


def fixture():
    index=pd.date_range("2020-01-01",periods=40,freq="5min",tz="UTC")
    groups=feature_groups("channel_41");columns=groups["long_history"]+groups["cross_channel"]
    values=np.random.default_rng(123).normal(size=(40,len(columns)))
    context=pd.DataFrame(values,index=index,columns=columns)
    y=.8+.02*context["channel_42__current"].to_numpy()
    frame=pd.DataFrame(dict(last=y,min=y-.001,max=y+.001,anomaly=False,rare=False),index=index)
    frame.loc[index[3],"anomaly"]=True;frame.loc[index[4],"rare"]=True
    return context,frame


class ConditionalMechanismTests(unittest.TestCase):
    def test_fit_scalers_and_target_scale_use_only_ordinary_training_rows(self):
        context,frame=fixture();training=frame.iloc[:20]
        first,_=fit_bundle(context,training,"channel_41","ridge_full")
        changed=context.copy();changed.iloc[20:]=1e9
        changed.loc[training.index[[3,4]]]=1e9
        revised=training.copy();revised.loc[training.index[[3,4]],"last"]=1e12
        second,_=fit_bundle(changed,revised,"channel_41","ridge_full")
        np.testing.assert_array_equal(first["context_transform"].center,second["context_transform"].center)
        np.testing.assert_allclose(first["model"].coef_,second["model"].coef_,atol=1e-13,rtol=1e-12)
        self.assertEqual(first["target_center"],second["target_center"])
        self.assertEqual(first["target_scale"],second["target_scale"])
        self.assertEqual(first["normal_fit_count"],18)

    def test_target_current_excluded_and_future_data_cannot_change_prior_predictions(self):
        index=pd.date_range("2020-01-01",periods=2500,freq="5min",tz="UTC")
        grid=pd.DataFrame({channel:.8+.01*np.sin(np.arange(len(index))/50+number)
                           for number,channel in enumerate(CHANNELS)},index=index)
        for channel in CHANNELS:grid[channel+"__observed"]=True
        targets=index[2016:2400];context=make_context(grid,targets,"channel_41").astype(np.float32)
        y=grid.loc[targets,"channel_41"]
        frame=pd.DataFrame(dict(last=y,min=y-.001,max=y+.001,anomaly=False,rare=False),index=targets)
        bundle,_=fit_bundle(context,frame.iloc[:200],"channel_41","ridge_full")
        changed=grid.copy();changed.loc[index[2350]:,list(CHANNELS)]=1e9
        before=targets[targets<index[2350]]
        altered=make_context(changed,before,"channel_41").astype(np.float32)
        np.testing.assert_array_equal(predict_bundle(bundle,context.loc[before]),predict_bundle(bundle,altered))
        changed=grid.copy();changed.loc[index[2250],"channel_41"]=1e9
        single=make_context(changed,pd.DatetimeIndex([index[2250]]),"channel_41").astype(np.float32)
        np.testing.assert_allclose(predict_bundle(bundle,context.loc[index[[2250]]]),predict_bundle(bundle,single),atol=1e-12,rtol=0)

    def test_history_mode_removes_peer_values_and_missing_flags(self):
        context,frame=fixture();bundle,_=fit_bundle(context,frame.iloc[:20],"channel_41","ridge_history")
        columns=bundle["context_columns"];peers=set(bundle["feature_groups"]["cross_channel"])
        flags=np.array([column in peers for column in columns])
        self.assertTrue((bundle["mask"][np.tile(flags,2)]==0).all())
        self.assertEqual(int(bundle["mask"].sum()),28)
        changed=context.copy();changed.loc[:,list(peers)]=np.nan
        np.testing.assert_array_equal(predict_bundle(bundle,context),predict_bundle(bundle,changed))

    def test_peak_residual_is_not_replaced_by_last_value_error(self):
        frame=pd.DataFrame({"min":[-4.,0.],"max":[1.,6.],"last":[0.,0.]})
        np.testing.assert_array_equal(residual_score(frame,[0.,0.],2.),[2.,3.])

    def test_saved_bundle_predicts_identically(self):
        context,frame=fixture();bundle,_=fit_bundle(context,frame.iloc[:20],"channel_41","ridge_full")
        restored=pickle.loads(pickle.dumps(bundle))
        np.testing.assert_array_equal(predict_bundle(bundle,context),predict_bundle(restored,context))

    def test_equal_event_counts_do_not_hide_exchanged_ids(self):
        candidate=pd.DataFrame(dict(category=["Anomaly"]*2,event_id=["a","b"],detected=[True,False]))
        control=candidate.assign(detected=[False,True])
        changed=event_changes(candidate,control).set_index("event_id")
        self.assertEqual(changed.loc["a","transition"],"gained")
        self.assertEqual(changed.loc["b","transition"],"lost")

    def test_parent_checksum_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder)
            for filename in REQUIRED:(directory/filename).write_bytes(b"verified input")
            metadata=dict(channel="channel_41",sha256={name:sha256(directory/name) for name in REQUIRED})
            (directory/"complete.json").write_text(json.dumps(metadata),encoding="utf-8")
            verify_parent(directory,"channel_41")
            (directory/"evaluation.parquet").write_bytes(b"changed")
            with self.assertRaises(ValueError):verify_parent(directory,"channel_41")


class ConditionalArtifactTests(unittest.TestCase):
    def test_all_fourteen_fits_and_checksums(self):
        plan=json.loads((OUT/"plan.json").read_text(encoding="utf-8"))
        for filename,expected in plan["source_sha256"].items():self.assertEqual(sha256(ROOT/filename),expected)
        for stage,channel in [("development","channel_41")]+[("replay",f"channel_{number}") for number in range(41,47)]:
            source=PARENT/stage/channel;frame=pd.read_parquet(source/"fitting_examples.parquet")
            ordinary=frame[~frame.anomaly&~frame.rare]
            for mode in MODES:
                directory=OUT/stage/channel/mode;self.assertTrue(valid_run(directory))
                metrics=pd.read_csv(directory/"policy_metrics.csv")
                self.assertEqual(len(metrics),9)
                self.assertTrue(metrics.calibration_fpr.le(metrics.budget+1e-12).all())
                costs=json.loads((directory/"cost.json").read_text(encoding="utf-8"))
                self.assertEqual(costs["ordinary_normal_fit_count"],len(ordinary))
                values=ordinary["last"].to_numpy(dtype=float)
                self.assertAlmostEqual(costs["target_center"],float(np.median(values)))
                self.assertAlmostEqual(costs["target_scale"],float(np.quantile(values,.75)-np.quantile(values,.25)))
                scores=np.load(directory/"scores.npz")
                self.assertTrue(all(np.isfinite(scores[name]).all() for name in scores.files))

    def test_saved_model_reproduces_real_calibration_prediction_and_peak_scores(self):
        grid=pd.read_parquet(OUTPUT/"observations.parquet")
        source=PARENT/"replay/channel_41";cal=pd.read_parquet(source/"calibration.parquet")
        rows=np.unique(np.linspace(0,len(cal)-1,64,dtype=int));selected=cal.iloc[rows]
        context=make_context(grid,selected.index,"channel_41").astype(np.float32)
        for mode in MODES:
            directory=OUT/"replay/channel_41"/mode
            self.assertTrue(valid_run(directory))
            bundle=pickle.loads((directory/"bundle.pkl").read_bytes())
            scores=np.load(directory/"scores.npz")
            predicted=predict_bundle(bundle,context)
            np.testing.assert_allclose(predicted,scores["calibration_prediction"][rows],atol=1e-10,rtol=1e-10)
            np.testing.assert_allclose(residual_score(selected,predicted,bundle["target_scale"]),scores["calibration"][rows],atol=1e-8,rtol=1e-8)

    def test_task_event_denominators_and_all_policies(self):
        mission=pd.read_csv(OUT/"mission_metrics.csv")
        self.assertEqual(len(mission),18)
        self.assertTrue(mission.anomaly_events.eq(29).all())
        self.assertTrue(mission.rare_events.eq(36).all())
        unique=pd.read_csv(OUT/"unique_events.csv")
        self.assertFalse(unique.duplicated(["model","seed","policy","budget","category","event_id"]).any())

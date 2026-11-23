"""Independent retention-gate, seed-dispersion and incomplete-run guard checks."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from esa_context_review import (NEURAL,SEEDS,all_event_changes,candidate_checks,compare_event_sets,
    factorial_effects,main,summarize_costs,summarize_seeds)


def fixture(swapped=False):
    mission=[];events=[]
    for mode in NEURAL:
        for seed in SEEDS:
            hits={"a","b"}
            if swapped and mode=="full" and seed==42:hits={"a","c"}
            mission.append(dict(model=mode,seed=seed,policy="fixed",budget=.001,anomaly_hit=2,
                anomaly_events=3,rare_hit=0,rare_events=1,window_fpr=.1 if mode=="none" else .05,
                false_episodes_per_channel_day=1. if mode=="none" else .5,alert_duty=.1,
                anomaly_low_background_hit=0))
            for event_id in ("a","b","c"):
                events.append(dict(model=mode,seed=seed,policy="fixed",budget=.001,
                    category="Anomaly",event_id=event_id,detected=event_id in hits))
            events.append(dict(model=mode,seed=seed,policy="fixed",budget=.001,
                category="Rare Event",event_id="rare",detected=False))
    strong=pd.Series(dict(window_fpr=.2,false_episodes_per_channel_day=2.,rare_hit=0))
    reference=pd.DataFrame([dict(category="Anomaly",event_id=name,detected=name!="c") for name in ("a","b","c")]
        +[dict(category="Rare Event",event_id="rare",detected=False)])
    return pd.DataFrame(mission),pd.DataFrame(events),strong,reference


class ContextReviewTests(unittest.TestCase):
    def test_equal_hit_counts_cannot_hide_lost_original_event(self):
        mission,events,strong,reference=fixture(swapped=True)
        checked=candidate_checks(mission,events,strong,reference).set_index("model")
        self.assertEqual(checked.loc["full","paired_lost_events_seed42"],1)
        self.assertFalse(checked.loc["full","research_joint_gate"])
        self.assertFalse(checked.loc["full","engineering_joint_gate"])
        changes=all_event_changes(events,reference)
        current=changes[(changes.model=="full")&(changes.seed==42)&changes.control.eq("paired_none_fixed_same_seed")]
        self.assertEqual(current.loc[current.event_id.eq("b"),"transition"].iloc[0],"lost")
        self.assertEqual(current.loc[current.event_id.eq("c"),"transition"].iloc[0],"gained")

    def test_registered_primary_needs_retention_and_mean_burden_improvement(self):
        mission,events,strong,reference=fixture()
        checked=candidate_checks(mission,events,strong,reference).set_index("model")
        self.assertTrue(checked.loc["full","eligible_for_registered_followup"])
        self.assertFalse(checked.loc["long_history","eligible_for_registered_followup"])
        mission.loc[mission.model.eq("full")&mission.seed.eq(43),"window_fpr"]=1.
        checked=candidate_checks(mission,events,strong,reference).set_index("model")
        self.assertTrue(checked.loc["full","all_seeds_retain_paired_events"])
        self.assertFalse(checked.loc["full","research_joint_gate"])

    def test_missing_seed_cannot_vacuously_pass(self):
        mission,events,strong,reference=fixture()
        mission=mission[~(mission.model.eq("full")&mission.seed.eq(44))]
        with self.assertRaises(ValueError):candidate_checks(mission,events,strong,reference)

    def test_low_background_diagnostic_does_not_replace_standard_gate(self):
        mission,events,strong,reference=fixture(swapped=True)
        before=candidate_checks(mission,events,strong,reference)
        mission["anomaly_low_background_hit"]=3
        after=candidate_checks(mission,events,strong,reference)
        pd.testing.assert_frame_equal(before,after)

    def test_different_event_opportunities_are_rejected(self):
        _,_,_,reference=fixture()
        with self.assertRaises(ValueError):compare_event_sets(reference,reference.iloc[:-1])

    def test_false_string_is_not_truthy_detection(self):
        candidate=pd.DataFrame(dict(category=["Anomaly"],event_id=["a"],detected=["False"]))
        control=candidate.assign(detected="True")
        self.assertEqual(compare_event_sets(candidate,control).transition.iloc[0],"lost")

    def test_single_fit_controls_keep_missing_sd(self):
        mission,_,_,_=fixture()
        linear=mission[mission.model.eq("none")&mission.seed.eq(42)].copy();linear["model"]="linear_none"
        summary=summarize_seeds(pd.concat([mission,linear],ignore_index=True)).set_index("model")
        self.assertEqual(summary.loc["none","seed_count"],3)
        self.assertEqual(summary.loc["linear_none","seed_count"],1)
        self.assertTrue(np.isnan(summary.loc["linear_none","window_fpr_std"]))

    def test_factorial_main_effects_and_interaction(self):
        mission,_,_,_=fixture()
        mission["anomaly_hit"]=mission.model.map({"none":1,"long_history":3,"cross_channel":4,"full":8})
        result=factorial_effects(mission)
        current=result[result.metric.eq("anomaly_hit")&result.seed.eq(42)].set_index("effect")
        self.assertEqual(current.loc["long_history_main","value"],3.)
        self.assertEqual(current.loc["cross_channel_main","value"],4.)
        self.assertEqual(current.loc["interaction","value"],2.)

    def test_costs_aggregate_channel_work_before_seed_sd(self):
        costs=[];channels=[]
        for model,seeds in (("none",SEEDS),("linear_none",(42,))):
            for seed in seeds:
                for number in range(41,47):
                    tags=dict(model=model,seed=seed,channel=f"channel_{number}")
                    costs.append(dict(**tags,parameters=100,training_seconds=float(seed-41),
                        calibration_inference_seconds=1.,evaluation_inference_seconds=2.))
                    channels.append(dict(**tags,policy="fixed",budget=.001,valid_windows=100))
        per_seed,summary=summarize_costs(pd.DataFrame(costs),pd.DataFrame(channels))
        summary=summary.set_index("model")
        self.assertEqual(summary.loc["none","training_seconds_mean"],12.)
        self.assertEqual(summary.loc["none","training_seconds_std"],6.)
        self.assertTrue(np.isnan(summary.loc["linear_none","training_seconds_std"]))
        self.assertTrue(per_seed.evaluation_ms_per_window.eq(20.).all())

    def test_running_experiment_does_not_write_final_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            output=Path(folder)
            (output/"progress.json").write_text(json.dumps(dict(status="running",stage="all")),encoding="utf-8")
            with self.assertRaises(ValueError):main(output,output)
            self.assertFalse((output/"assessment.json").exists())
            self.assertFalse((output/"primary_summary.csv").exists())

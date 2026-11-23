"""Causal, label-free and checksum-verified multichannel context construction."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from esa_context_data import (CADENCE, CHANNELS, DEFAULT_CONTEXT, OUTPUT, SOURCE_FILES,
    _history, feature_groups, load_context_grid, make_context, sha256, verify_cache)


SMALL_CHANNELS = CHANNELS[:2]


def grid_fixture(periods=288*9):
    index = pd.date_range("2020-01-01", periods=periods, freq=CADENCE, tz="UTC")
    values = np.arange(periods, dtype=float)/12
    grid = pd.DataFrame({"channel_41":3+2*values,"channel_42":10-values}, index=index)
    for channel in SMALL_CHANNELS:
        grid[f"{channel}__observed"] = True
    return grid


def fake_cache(root,channel):
    directory = Path(root)/channel; directory.mkdir(parents=True)
    index = pd.date_range("2020-01-01",periods=8,freq=CADENCE,tz="UTC")
    selections = ([0,1],[3,4],[6,7])
    for filename, rows in zip(SOURCE_FILES,selections):
        frame = pd.DataFrame({"last":np.asarray(rows,dtype=float)},index=index[list(rows)])
        if filename != "fitting_history.parquet":
            frame["anomaly"] = [False,True]; frame["rare"] = [True,False]
        frame.to_parquet(directory/filename)
    manifest = dict(channel=channel,development=False,fit_end=index[3].isoformat(),
        calibration_end=index[6].isoformat(),artifacts_sha256={name:sha256(directory/name) for name in SOURCE_FILES})
    (directory/"scores_complete.json").write_text(json.dumps(manifest),encoding="utf-8")
    return directory


class CausalContextTests(unittest.TestCase):
    def test_expired_first_point_extreme_cannot_poison_later_window_scale(self):
        index = pd.date_range("2020-01-01",periods=3000,freq=CADENCE,tz="UTC")
        values = pd.Series(np.sin(np.arange(len(index))/50),index=index)
        changed = values.copy();changed.iloc[0] = 1e9
        for width in (288,2016):
            first = _history(values,width,.5,1e-8,1.,True)
            second = _history(changed,width,.5,1e-8,1.,True)
            np.testing.assert_allclose(first.iloc[-50:][["mean","std","slope_per_hour"]],
                second.iloc[-50:][["mean","std","slope_per_hour"]],atol=1e-10,rtol=1e-10)

    def test_float32_constant_regime_has_zero_scale_after_old_regime_expires(self):
        index = pd.date_range("2020-01-01",periods=2500,freq=CADENCE,tz="UTC")
        values = pd.Series(np.r_[np.repeat(np.float32(.8),100),np.repeat(np.float32(.9),2400)],index=index,dtype="float32")
        for width in (288,2016):
            result = _history(values,width,.5,1e-8,1.,True).iloc[-1]
            self.assertEqual(result["std"],0.)
            self.assertTrue(result["scale_fallback"])
            self.assertEqual(result["effective_scale"],1.)

    def test_target_current_and_deviation_are_absent_and_perturbation_has_no_effect(self):
        grid = grid_fixture(); targets = grid.index[[2020]]
        first = make_context(grid,targets,"channel_41",SMALL_CHANNELS)
        changed = grid.copy();changed.loc[targets,"channel_41"] = 1e12
        second = make_context(changed,targets,"channel_41",SMALL_CHANNELS)
        pd.testing.assert_frame_equal(first,second)
        self.assertNotIn("channel_41__current",first)
        self.assertFalse(any(name.startswith("channel_41") and name.endswith("deviation") for name in first))
        groups = feature_groups("channel_41",SMALL_CHANNELS)
        self.assertFalse(set(groups["long_history"]) & set(groups["cross_channel"]))
        self.assertEqual(first.columns.tolist(),groups["long_history"]+groups["cross_channel"])
        self.assertEqual(len(feature_groups("channel_41")["long_history"]),14)
        self.assertEqual(len(feature_groups("channel_41")["cross_channel"]),90)

    def test_future_observations_do_not_change_earlier_context(self):
        grid = grid_fixture(); cutoff = grid.index[2200]
        first = make_context(grid,grid.index[2016:2200],"channel_41",SMALL_CHANNELS)
        changed = grid.copy();changed.loc[cutoff:,list(SMALL_CHANNELS)] = -1e12
        second = make_context(changed,grid.index[2016:2200],"channel_41",SMALL_CHANNELS)
        pd.testing.assert_frame_equal(first,second)

    def test_strict_lookback_edges_and_no_current_in_history(self):
        grid = grid_fixture(); target = grid.index[2200]
        result = make_context(grid,pd.DatetimeIndex([target]),"channel_41",SMALL_CHANNELS)
        for window,width in (("24h",288),("7d",2016)):
            expected = grid.channel_41.iloc[2200-width:2200]
            self.assertAlmostEqual(result.iloc[0][f"channel_41__{window}__mean"],expected.mean())
            self.assertAlmostEqual(result.iloc[0][f"channel_41__{window}__std"],expected.std(ddof=0),places=8)
            self.assertAlmostEqual(result.iloc[0][f"channel_41__{window}__slope_per_hour"],2.,places=8)
            changed = grid.copy();changed.iloc[2200-width-1,changed.columns.get_loc("channel_41")] = 1e9
            unchanged = make_context(changed,pd.DatetimeIndex([target]),"channel_41",SMALL_CHANNELS)
            fields = [f"channel_41__{window}__{field}" for field in ("mean","std","slope_per_hour")]
            np.testing.assert_allclose(result[fields],unchanged[fields],atol=1e-7,rtol=1e-9)

    def test_full_calendar_boundary_coverage_and_constant_scale_fallback(self):
        grid = grid_fixture();grid.loc[:,list(SMALL_CHANNELS)] = 4.
        times = grid.index[[287,288,2015,2016]]
        result = make_context(grid,times,"channel_41",SMALL_CHANNELS,fallback_scale=2.)
        self.assertEqual(result["channel_41__24h__valid"].tolist(),[False,True,True,True])
        self.assertEqual(result["channel_41__7d__valid"].tolist(),[False,False,False,True])
        self.assertTrue(result.loc[times[1]:,"channel_41__24h__scale_fallback"].all())
        self.assertEqual(result.loc[times[-1],"channel_41__7d__std"],0.)
        self.assertEqual(result.loc[times[-1],"channel_41__7d__effective_scale"],2.)

    def test_long_gap_stays_missing_and_invalidates_low_coverage(self):
        grid = grid_fixture();grid.loc[grid.index[400]:grid.index[2400],"channel_42"] = np.nan
        grid["channel_42__observed"] = grid.channel_42.notna()
        result = make_context(grid,grid.index[[2300]],"channel_41",SMALL_CHANNELS)
        self.assertTrue(np.isnan(result.iloc[0]["channel_42__current"]))
        self.assertFalse(result.iloc[0]["channel_42__current_observed"])
        self.assertFalse(result.iloc[0]["channel_42__7d__valid"])
        self.assertTrue(np.isnan(result.iloc[0]["channel_42__7d__mean"]))
        self.assertTrue(np.isnan(result.iloc[0]["channel_42__7d__deviation"]))

    def test_label_columns_cannot_change_context(self):
        grid = grid_fixture();grid["anomaly"] = False;grid["rare"] = False
        first = make_context(grid,grid.index[2016:2020],"channel_41",SMALL_CHANNELS)
        grid["anomaly"] = True;grid["rare"] = True
        second = make_context(grid,grid.index[2016:2020],"channel_41",SMALL_CHANNELS)
        pd.testing.assert_frame_equal(first,second)

    def test_unsorted_duplicate_off_grid_targets_and_unfilled_grid_are_rejected(self):
        grid = grid_fixture()
        bad = [grid.index[[2017,2016]],grid.index[[2016,2016]],pd.DatetimeIndex([grid.index[-1]+CADENCE])]
        for targets in bad:
            with self.assertRaises(ValueError):make_context(grid,targets,"channel_41",SMALL_CHANNELS)
        with self.assertRaises(ValueError):make_context(grid.drop(grid.index[100]),grid.index[[2016]],"channel_41",SMALL_CHANNELS)


class CacheVerificationTests(unittest.TestCase):
    def test_cache_grid_restores_common_missing_slots_without_filling(self):
        with tempfile.TemporaryDirectory() as folder:
            for channel in SMALL_CHANNELS:fake_cache(folder,channel)
            grid,provenance = load_context_grid(folder,SMALL_CHANNELS)
            self.assertEqual(len(grid),8)
            self.assertTrue(grid.loc[grid.index[[2,5]],list(SMALL_CHANNELS)].isna().all().all())
            self.assertFalse(grid.loc[grid.index[[2,5]],[f"{channel}__observed" for channel in SMALL_CHANNELS]].any().any())
            self.assertEqual(len(provenance),2)
            self.assertNotIn("anomaly",grid)

    def test_tampered_cached_parquet_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = fake_cache(folder,"channel_41")
            verify_cache(directory,"channel_41")
            path = directory/"calibration.parquet"
            changed = pd.read_parquet(path);changed["last"] += 1;changed.to_parquet(path)
            with self.assertRaises(ValueError):verify_cache(directory,"channel_41")


class SavedContextArtifactTests(unittest.TestCase):
    def test_saved_grid_and_column_manifest_have_verified_provenance(self):
        manifest = json.loads((OUTPUT/"manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(sha256(OUTPUT/"observations.parquet"),manifest["grid_sha256"])
        self.assertEqual(sha256(OUTPUT/"context_columns.json"),manifest["context_columns_sha256"])
        self.assertEqual(sha256(Path(__file__).resolve().parents[1]/"esa_context_data.py"),manifest["source_sha256"])
        grid = pd.read_parquet(OUTPUT/"observations.parquet")
        self.assertEqual(len(grid),manifest["rows"])
        self.assertTrue(grid.index.equals(pd.date_range(grid.index[0],grid.index[-1],freq=CADENCE)))
        for channel in CHANNELS:
            np.testing.assert_array_equal(grid[channel].notna(),grid[f"{channel}__observed"])
        self.assertEqual(len(manifest["source_caches"]),6)
        self.assertTrue(all(len(cache["artifacts"])==3 for cache in manifest["source_caches"]))
        for cache in manifest["source_caches"]:
            self.assertEqual(sha256(cache["cache_manifest"]),cache["cache_manifest_sha256"])
            for artifact in cache["artifacts"]:self.assertEqual(sha256(artifact["path"]),artifact["sha256"])

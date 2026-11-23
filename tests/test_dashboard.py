"""Exercise the live HTTP contract against verified project data and weights."""

import csv
import io
import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np

from predict import predict_segments
from server import DashboardServer, ESA_BUDGETS, ESA_MODELS, SCOPES, TelemetryService


class DashboardIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = TelemetryService()
        cls.http = DashboardServer(("127.0.0.1", 0), cls.service)
        cls.thread = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.http.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()
        cls.thread.join(timeout=5)

    def get(self, route, **params):
        with urlopen(self.base + route + "?" + urlencode(params), timeout=30) as response:
            return json.load(response)

    def download(self, **params):
        with urlopen(self.base + "/api/download?" + urlencode(params), timeout=30) as response:
            self.assertIn("attachment;", response.headers["Content-Disposition"])
            return list(csv.DictReader(io.StringIO(response.read().decode("utf-8-sig"))))

    def test_bootstrap_uses_full_verified_dataset(self):
        data = self.get("/api/bootstrap")
        self.assertEqual(data["overview"]["segments"], 2123)
        self.assertEqual(sum(row["normal"] + row["anomaly"] for row in data["overview"]["coverage"]), 2123)
        self.assertEqual(data["metadata"]["test_count"], 529)
        self.assertEqual(data["overview"]["windows"], 4417956)

    def test_every_test_segment_matches_exported_predictions(self):
        # This checks the actual tensor pipeline across all 529 segments, not just the demo examples.
        raw = self.service.raw[self.service.raw.segment.isin(self.service.test.index)]
        result = predict_segments(self.service.bundle, self.service.test, raw, .05)
        expected = self.service.recorded.reindex(result.index)
        np.testing.assert_allclose(result.score, expected.score, atol=2e-5, rtol=1e-5)
        np.testing.assert_array_equal(result.alert, expected.score.gt(result.threshold).astype(int))

    def test_catalog_filters_normal_anomaly_and_errors(self):
        counts = {}
        for category in ("all", "normal", "anomaly", "fp", "fn"):
            data = self.get("/api/segments", category=category, budget=.05)
            counts[category] = data["count"]
            self.assertEqual(len(data["segments"]), data["count"])
        self.assertEqual(counts, {"all":529, "normal":416, "anomaly":113, "fp":1, "fn":13})
        channel = self.service.test.channel.iloc[0]
        self.assertTrue(all(row["channel"] == channel for row in self.get("/api/segments", channel=channel)["segments"]))

    def test_empty_channel_filter_is_a_valid_result(self):
        for channel in self.service.test.channel.unique():
            if self.service.test[self.service.test.channel.eq(channel)].anomaly.eq(1).sum() == 0:
                self.assertEqual(self.get("/api/segments", channel=channel, category="anomaly")["segments"], [])
                return
        self.fail("Expected a test channel without annotated anomalies")

    def test_live_diagnosis_and_download_preserve_raw_points(self):
        for segment in (5, 13, 81):
            data = self.get("/api/diagnosis", id=segment, budget=.01)
            self.assertEqual(data["alert"], int(data["score"] > data["threshold"]))
            self.assertEqual(len(data["features"]), 18)
            expected = self.service.raw[self.service.raw.segment.eq(segment)]
            self.assertEqual(len(data["points"]), len(expected))
            np.testing.assert_array_equal([p[1] for p in data["points"]], expected.value)
            rows = self.download(kind="segment", id=segment, budget=.01)
            self.assertEqual(len(rows), len(expected))
            self.assertAlmostEqual(float(rows[0]["model_score"]), data["score"], places=5)
            self.assertEqual(float(rows[0]["calibration_budget"]), .01)
        self.assertEqual(self.get("/api/diagnosis", id=81)["alert"], 0)

    def test_model_stages_budgets_selection_and_export(self):
        for stage, count in (("test",13), ("validation",15)):
            for budget in (.01, .05, .1):
                result = self.get("/api/models", stage=stage, budget=budget)
                self.assertEqual(len(result["models"]), count)
                self.assertEqual(len(result["runs"]), count * 3)
                self.assertEqual(result["independent_baselines"], 9)
                for model in result["models"]:
                    self.assertEqual(model["n_segments"], 529 if stage == "test" else 319)
        result = self.get("/api/models", models="mstf,random_forest")
        self.assertEqual({row["model"] for row in result["models"]}, {"mstf", "random_forest"})
        self.assertEqual(len(self.download(kind="models", models="mstf,random_forest")), 6)
        self.assertEqual(self.get("/api/models", models="")["runs"], [])

    def test_sensitivity_is_validation_only_and_downloads_match(self):
        for factor, settings in (("length",3), ("learning_rate",3), ("dropout",3), ("positive_weight",5)):
            data = self.get("/api/sensitivity", factor=factor, budget=.05)
            self.assertTrue(data["available"])
            self.assertEqual(len(data["settings"]), settings)
            self.assertTrue(all(row["runs"] == 3 for row in data["settings"]))
            self.assertTrue(all(row["n_segments"] == 319 for row in data["runs"]))
            self.assertEqual(len(self.download(kind="sensitivity",factor=factor,budget=.05)), settings * 3)
            self.assertEqual(len(data["thresholds"]), 6)
        self.assertEqual(len(self.download(kind="thresholds")), 18)

    def test_all_84_esa_scope_model_budget_combinations(self):
        for scope in SCOPES:
            for model in ESA_MODELS:
                for budget in ESA_BUDGETS:
                    result = self.get("/api/alerts", scope=scope, model=model, budget=budget)
                    self.assertEqual(len(result["policies"]), 3)
                    for policy in result["policies"]:
                        for category, column in (("Anomaly", "anomaly_hit_anywhere"), ("Rare Event", "rare_hit_anywhere")):
                            actual = sum(event[policy["policy"]] for event in result["events"] if event["category"] == category)
                            self.assertEqual(actual, policy[column], (scope, model, budget, category))

    def test_esa_exports_contain_only_selected_configuration(self):
        for kind, expected_count in (("alerts",3), ("events",195)):
            rows = self.download(kind=kind, scope="group", model="mstf", budget=.001)
            self.assertEqual(len(rows), expected_count)
            self.assertTrue(all(row["model"] == "mstf" and float(row["budget"]) == .001 for row in rows))

    def test_invalid_parameters_and_non_test_segments_return_400(self):
        paths = ["/api/diagnosis?id=-1", "/api/diagnosis?id=abc", "/api/diagnosis?budget=nan",
                 "/api/segments?channel=unknown", "/api/models?stage=other", "/api/models?models=unknown",
                 "/api/alerts?scope=../../data", "/api/alerts?model=unknown", "/api/download?kind=weights"]
        for path in paths:
            with self.assertRaises(HTTPError) as error:
                urlopen(self.base + path, timeout=10)
            self.assertEqual(error.exception.code, 400, path)

    def test_serves_ui_without_exposing_project_files(self):
        for path in ("/", "/theme.css", "/dashboard.js", "/assets/Geist.ttf"):
            with urlopen(self.base + path, timeout=10) as response:
                self.assertEqual(response.status, 200)
                self.assertGreater(len(response.read()), 100)
        for path in ("/outputs/demo_model/weights.pt", "/data/opssat/dataset.csv", "/../server.py"):
            with self.assertRaises(HTTPError) as error:
                urlopen(self.base + path, timeout=10)
            self.assertEqual(error.exception.code, 404)
        with self.assertRaises(HTTPError) as error:
            urlopen(Request(self.base + "/api/health", headers={"Host":"external.example"}), timeout=10)
        self.assertEqual(error.exception.code, 403)


if __name__ == "__main__":
    unittest.main()

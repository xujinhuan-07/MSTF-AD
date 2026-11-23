"""Analytical attribution checks and real deployed-model/API consistency."""

import csv
import io
import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch
from torch import nn

from explanations import integrated_gradients
from opssat import ROOT
from server import DashboardServer, TelemetryService


class LinearInputs(nn.Module):
    def forward(self, sequence, statistics):
        return 2*sequence[:, 0].sum(1)-sequence[:, 1].sum(1)+3*sequence[:, 3].sum(1)+4*statistics[:, 0]-2*statistics[:, 1]


class ExplanationMechanismTests(unittest.TestCase):
    def test_linear_attributions_signs_completeness_and_fixed_mask(self):
        model = LinearInputs().eval()
        x = np.array([[[1., 2.], [3., 4.], [0., 0.], [1., 1.]]], dtype=np.float32)
        base = np.zeros_like(x); base[:, 3] = x[:, 3]
        result = integrated_gradients(model, x, np.array([[2., 3.]], dtype=np.float32), base, np.zeros((1, 2), dtype=np.float32))
        np.testing.assert_allclose(result["sequence"][0, 0], [2., 4.], atol=1e-6)
        np.testing.assert_allclose(result["sequence"][0, 1], [-3., -4.], atol=1e-6)
        np.testing.assert_array_equal(result["sequence"][0, 3], [0., 0.])
        np.testing.assert_allclose(result["statistics"], [[8., -6.]], atol=1e-6)
        self.assertAlmostEqual(result["residual"], 0., places=6)
        self.assertTrue(result["converged"])

    def test_changed_mask_and_training_mode_are_rejected(self):
        x = np.ones((1, 4, 3), dtype=np.float32); base = x.copy(); base[:, 3] = 0.
        s = np.zeros((1, 2), dtype=np.float32)
        with self.assertRaises(ValueError): integrated_gradients(LinearInputs().eval(), x, s, base, s)
        with self.assertRaises(ValueError): integrated_gradients(LinearInputs().train(), x, s, x, s)

    def test_unconverged_integral_is_reported(self):
        class Oscillatory(nn.Module):
            def forward(self, sequence, statistics):
                return torch.sin(10000*statistics[:, 0])+sequence[:, 0].sum(1)*0
        x = np.ones((1, 4, 2), dtype=np.float32)
        result = integrated_gradients(Oscillatory().eval(), x, np.ones((1, 1), dtype=np.float32),
                                      x, np.zeros((1, 1), dtype=np.float32), steps=2, max_steps=2, atol=1e-9, rtol=0.)
        self.assertFalse(result["converged"])
        self.assertEqual(result["integration_steps"], 2)


class ExplanationIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = TelemetryService()
        cls.server = DashboardServer(("127.0.0.1", 0), cls.service)
        cls.worker = threading.Thread(target=cls.server.serve_forever, daemon=True); cls.worker.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown(); cls.server.server_close(); cls.worker.join(timeout=5)

    def test_references_use_only_normal_fitting_rows(self):
        split = pd.read_csv(ROOT / "outputs/demo_model/development_split.csv")
        fitting = set(split.loc[split.split.eq("fit"), "segment"])
        for channel, reference in self.service.explainer.references.items():
            self.assertIn(reference["segment"], fitting)
            row = self.service.features.loc[reference["segment"]]
            self.assertEqual(row.channel, channel)
            self.assertEqual(row.anomaly, 0)
            self.assertEqual(row.train, 1)

    def test_real_explanations_match_inference_and_leave_weights_unchanged(self):
        before = {name: value.clone() for name, value in self.service.bundle[0].state_dict().items()}
        for segment in (13, 5, 81):
            with urlopen(self.base+f"/api/explanation?id={segment}&budget=0.05", timeout=30) as response:
                result = json.load(response)
            diagnosis = self.service.diagnosis({"id": str(segment), "budget": ".05"})
            self.assertAlmostEqual(result["score"], diagnosis["score"], places=5)
            self.assertTrue(result["converged"], f"segment {segment}: {result['residual']}")
            self.assertLessEqual(abs(result["residual"]), result["tolerance"])
            self.assertEqual(len(result["features"]), 18)
            self.assertEqual(len(result["timeline"]), 128)
            self.assertAlmostEqual(sum(row["contribution"] for row in result["features"])+sum(row["contribution"] for row in result["timeline"]), result["attribution_sum"], places=6)
            self.assertTrue(all(row["magnitude"] == 0 for row in result["timeline"] if not row["observed"]))
        for name, value in self.service.bundle[0].state_dict().items():
            torch.testing.assert_close(value, before[name], atol=0, rtol=0)
        self.assertTrue(all(parameter.grad is None for parameter in self.service.bundle[0].parameters()))

    def test_csv_exports_include_both_attribution_tables_and_audit(self):
        for kind, expected in (("explanation_features", 18), ("explanation_timeline", 128)):
            with urlopen(self.base+f"/api/download?kind={kind}&id=13&budget=.01", timeout=30) as response:
                rows = list(csv.DictReader(io.StringIO(response.read().decode("utf-8-sig"))))
            self.assertEqual(len(rows), expected)
            self.assertEqual({row["segment"] for row in rows}, {"13"})
            self.assertEqual({row["method"] for row in rows}, {"integrated_gradients"})
            self.assertEqual({row["budget"] for row in rows}, {"0.01"})
            self.assertIn("reference_segment", rows[0])
            self.assertIn("residual", rows[0])

    def test_unknown_or_training_segments_are_rejected(self):
        for query in ("id=1", "id=999999", "id=13&budget=.4"):
            with self.assertRaises(HTTPError) as error:
                urlopen(self.base+"/api/explanation?"+query, timeout=30)
            self.assertEqual(error.exception.code, 400)


if __name__ == "__main__":
    unittest.main()

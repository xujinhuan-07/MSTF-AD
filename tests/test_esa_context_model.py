"""Context isolation, fitting-only transforms and preservation of the raw path."""

import unittest
import numpy as np
import torch

from esa_context_model import ContextMSTF, ContextTransform, context_mask


class ContextModelTests(unittest.TestCase):
    def test_context_transform_retains_missingness_and_is_not_refitted(self):
        fit = np.array([[1., np.nan, 2.], [2., np.nan, 2.], [3., np.nan, 2.]])
        transform = ContextTransform().fit(fit)
        before = transform.center.copy(), transform.scale.copy()
        result = transform.transform([[1e10, np.nan, 3.]])
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(result.shape, (1, 6))
        np.testing.assert_array_equal(result[:, 3:], [[0., 1., 0.]])
        self.assertEqual(result[0, 0], 20.)
        np.testing.assert_array_equal(before[0], transform.center)
        np.testing.assert_array_equal(before[1], transform.scale)

    def test_disabled_context_cannot_leak_missing_patterns(self):
        values = np.arange(24).reshape(3, 8).astype(np.float32)+1
        columns = ["a", "b", "c", "d"]
        groups = {"long_history": ["a"], "cross_channel": ["b", "c", "d"]}
        masked = context_mask(values, columns, groups, ["long_history"])
        np.testing.assert_array_equal(masked[:, [0, 4]], values[:, [0, 4]])
        self.assertFalse(masked[:, [1, 2, 3, 5, 6, 7]].any())
        self.assertFalse(context_mask(values, columns, groups, []).any())

    def test_new_context_path_initially_matches_raw_evidence(self):
        torch.manual_seed(42); torch.set_num_threads(3)
        model = ContextMSTF(16).eval()
        sequence = torch.randn(5, 4, 12); sequence[:, 3, :] = 1.
        statistics = torch.randn(5, 7); context = torch.randn(5, 16)
        with torch.no_grad():
            adjusted, raw = model(sequence, statistics, context, return_raw=True)
            original = model.raw(sequence, statistics)
        torch.testing.assert_close(adjusted, original, rtol=0, atol=0)
        torch.testing.assert_close(raw, original, rtol=0, atol=0)

    def test_raw_and_context_heads_receive_gradients(self):
        torch.manual_seed(42); torch.set_num_threads(3)
        model = ContextMSTF(16).train()
        sequence = torch.randn(5, 4, 12); sequence[:, 3, :] = 1.
        target = torch.tensor([0., 1., 0., 1., 0.])
        score, raw = model(sequence, torch.randn(5, 7), torch.randn(5, 16), return_raw=True)
        criterion = torch.nn.BCEWithLogitsLoss()
        (criterion(score, target)+.1*criterion(raw, target)).backward()
        self.assertGreater(float(model.raw.classifier[-1].weight.grad.abs().sum()), 0.)
        self.assertGreater(float(model.adjust[-1].weight.grad.abs().sum()), 0.)


if __name__ == "__main__":
    unittest.main()

"""Integrated-gradient explanations of the deployed CPU model, without retraining.

Attributions describe logit changes relative to a fitting-only normal reference.
They are model-input attributions, not physical fault causes or probabilities.
The telemetry validity mask stays fixed throughout the integration path.
"""

from collections import OrderedDict
from datetime import datetime, timezone
from functools import lru_cache
import time

import numpy as np
import torch

from opssat import FEATURES


FEATURE_LABELS = dict(zip(FEATURES, [
    "片段时长", "采样点数", "均值", "方差", "标准差", "峰度", "偏度", "峰值数量",
    "平滑10后峰数", "平滑20后峰数", "一阶差分峰数", "二阶差分峰数",
    "一阶差分方差", "二阶差分方差", "采样缺口平方和", "加权长度",
    "方差/时长", "方差/点数",
]))
METHOD_URL = "https://proceedings.mlr.press/v70/sundararajan17a.html"


@lru_cache(maxsize=6)
def quadrature(steps):
    nodes, weights = np.polynomial.legendre.leggauss(steps)
    return (nodes+1)/2, weights/2


def integrated_gradients(model, sequence, statistics, reference_sequence, reference_statistics,
                         steps=32, max_steps=512, batch_size=32, atol=.01, rtol=.005):
    inputs = [np.asarray(value, dtype=np.float32) for value in
              (sequence, statistics, reference_sequence, reference_statistics)]
    x, s, base_x, base_s = inputs
    if x.ndim != 3 or len(x) != 1 or x.shape[1] != 4 or s.ndim != 2 or len(s) != 1:
        raise ValueError("Explain exactly one four-channel encoded sequence and its statistics")
    if x.shape != base_x.shape or s.shape != base_s.shape or not all(np.isfinite(v).all() for v in inputs):
        raise ValueError("Reference inputs must match finite model inputs")
    if not np.array_equal(x[:, 3], base_x[:, 3]) or not np.isin(x[:, 3], [0., 1.]).all():
        raise ValueError("The original binary validity mask must remain fixed")
    if steps < 2 or max_steps < steps or batch_size < 1:
        raise ValueError("Invalid integration resolution")
    if model.training:
        raise ValueError("Explanation requires an evaluation-mode model")
    x, s, base_x, base_s = [torch.from_numpy(value.copy()) for value in inputs]
    dx, ds = x-base_x, s-base_s
    with torch.no_grad():
        score = float(model(x, s).item()); baseline_score = float(model(base_x, base_s).item())
    delta = score-baseline_score
    current_steps = steps
    while True:
        nodes, weights = quadrature(current_steps)
        sum_x = torch.zeros_like(x, dtype=torch.float64)
        sum_s = torch.zeros_like(s, dtype=torch.float64)
        for start in range(0, current_steps, batch_size):
            alpha = torch.tensor(nodes[start:start+batch_size], dtype=torch.float32)
            xx = (base_x+alpha[:, None, None]*dx).requires_grad_(True)
            ss = (base_s+alpha[:, None]*ds).requires_grad_(True)
            with torch.enable_grad():
                prediction = model(xx, ss)
                gradient_x, gradient_s = torch.autograd.grad(prediction.sum(), (xx, ss), allow_unused=True)
            weight = torch.tensor(weights[start:start+batch_size], dtype=torch.float64)
            if gradient_x is not None:
                sum_x += (gradient_x.double()*weight[:, None, None]).sum(0, keepdim=True)
            if gradient_s is not None:
                sum_s += (gradient_s.double()*weight[:, None]).sum(0, keepdim=True)
        contribution_x = dx.double()*sum_x
        contribution_s = ds.double()*sum_s
        total = float(contribution_x.sum()+contribution_s.sum())
        residual = delta-total
        tolerance = atol+rtol*abs(delta)
        converged = abs(residual) <= tolerance
        if converged or current_steps >= max_steps:
            break
        current_steps = min(current_steps*2, max_steps)
    if not np.isfinite(contribution_x.numpy()).all() or not np.isfinite(contribution_s.numpy()).all():
        raise ValueError("Non-finite model attribution")
    return dict(sequence=contribution_x.numpy(), statistics=contribution_s.numpy(),
                score=score, reference_score=baseline_score, score_difference=delta,
                attribution_sum=total, residual=residual, tolerance=tolerance,
                converged=bool(converged), integration_steps=current_steps)


class ExplanationEngine:
    def __init__(self, bundle, features, raw, fit_ids, cache_size=64):
        self.model, self.preprocessor, self.manifest = bundle
        self.features, self.raw = features, raw
        fitting = features.loc[list(fit_ids)]
        if not fitting.train.eq(1).all() or not fitting.index.is_unique:
            raise ValueError("References must come only from unique official training fitting rows")
        normal = fitting[fitting.anomaly.eq(0)].sort_index()
        if not len(normal):
            raise ValueError("Normal fitting references are required")
        transformed = self.preprocessor.statistics.transform(normal[FEATURES].to_numpy())
        self.references = {}
        for channel, group in normal.groupby("channel", sort=True):
            positions = normal.index.get_indexer(group.index)
            values = transformed[positions]
            # One fixed medoid per channel, selected without evaluation labels,
            # anomaly scores, or the currently explained sample.
            center = np.median(values, axis=0)
            selected = int(group.index[np.argmin(np.square(values-center).sum(axis=1))])
            row = normal.loc[[selected]]
            sequence, statistics = self.preprocessor.transform(row, raw[raw.segment.eq(selected)])
            self.references[channel] = dict(segment=selected, sequence=sequence, statistics=statistics,
                                             values=row[FEATURES].iloc[0].to_dict(), normal_count=len(group))
        self.cache, self.cache_size = OrderedDict(), cache_size

    def explain(self, segment):
        if segment in self.cache:
            self.cache.move_to_end(segment)
            return self.cache[segment]
        started = time.perf_counter()
        row = self.features.loc[[segment]]
        points = self.raw[self.raw.segment.eq(segment)]
        sequence, statistics = self.preprocessor.transform(row, points)
        reference = self.references[row.channel.iloc[0]]
        baseline = reference["sequence"].copy()
        valid = baseline[0, 3].astype(bool)
        locations = np.arange(sequence.shape[-1])
        for channel in range(3):
            baseline[0, channel] = np.interp(locations, locations[valid], baseline[0, channel, valid]) if valid.any() else 0.
        baseline[:, :3] *= sequence[:, 3:4]
        baseline[:, 3] = sequence[:, 3]
        result = integrated_gradients(self.model, sequence, statistics, baseline, reference["statistics"])
        temporal = result.pop("sequence")[0]
        statistical = result.pop("statistics")[0]
        duration = float((points.timestamp.iloc[-1]-points.timestamp.iloc[0]).total_seconds())
        timeline = [dict(position=i, time=float(t), contribution=float(temporal[:3, i].sum()),
                         magnitude=float(np.abs(temporal[:3, i]).sum()), observed=bool(sequence[0, 3, i]))
                    for i, t in enumerate(np.linspace(0., duration, sequence.shape[-1]))]
        feature_rows = [dict(feature=name, label=FEATURE_LABELS[name], value=float(row[name].iloc[0]),
                             reference_value=float(reference["values"][name]), contribution=float(statistical[i]))
                        for i, name in enumerate(FEATURES)]
        feature_rows.sort(key=lambda value: -abs(value["contribution"]))
        result.update(segment=int(segment), channel=str(row.channel.iloc[0]),
            method="integrated_gradients", method_reference=METHOD_URL,
            reference=dict(segment=reference["segment"], source="fitting_normal_medoid", fitting_normals=reference["normal_count"],
                alignment="Relative progress aligned to target; target observation mask fixed; reference-only gaps interpolated"),
            branches=dict(sequence=float(temporal.sum()), statistics=float(statistical.sum())),
            features=feature_rows, timeline=timeline,
            validity_mask_attributed=False, time_resolution=f"{sequence.shape[-1]} model positions, not original-point causal attribution",
            note="正贡献推动异常分数，负贡献降低异常分数。归因相对正常拟合参考，不代表物理故障原因；时序位置是模型编码网格。",
            computed_at=datetime.now(timezone.utc).isoformat(), elapsed_ms=round((time.perf_counter()-started)*1000, 2))
        self.cache[segment] = result
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return result

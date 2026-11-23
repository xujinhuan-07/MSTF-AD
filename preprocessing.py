"""Reuse the same fitted transforms during training and segment inference."""

import numpy as np
from sklearn.preprocessing import QuantileTransformer

from opssat import FEATURES
from sequences import channel_scales, encode_sequences


class SegmentPreprocessor:
    def __init__(self, length=128):
        self.length = length

    def fit(self, features, raw):
        self.scales = channel_scales(raw, features.index)
        self.statistics = QuantileTransformer(
            n_quantiles=min(256, len(features)), output_distribution="normal", random_state=42
        )
        self.statistics.fit(features[FEATURES].to_numpy())
        return self

    def transform(self, features, raw):
        if not features.index.is_unique or len(features) == 0:
            raise ValueError("Provide one metadata row per segment and at least one segment")
        if not set(features.index).issubset(set(raw["segment"])):
            raise ValueError("Each segment requires its telemetry points")
        if not np.isfinite(features[FEATURES].to_numpy()).all():
            raise ValueError("Statistical features must contain finite numeric values")
        unknown = set(features["channel"]) - set(self.scales)
        if unknown:
            raise ValueError(f"Channels without fitting data: {sorted(unknown)}")
        sequence = encode_sequences(features, raw, None, self.length, scales=self.scales)
        statistics = self.statistics.transform(features[FEATURES].to_numpy()).astype(np.float32)
        if not np.isfinite(sequence).all():
            raise ValueError("The telemetry representation contains non-finite values")
        return sequence, statistics

    def save(self, path):
        channels = sorted(self.scales)
        np.savez_compressed(
            path, length=np.array(self.length), channels=np.array(channels),
            centers=np.array([self.scales[c][0] for c in channels]),
            scales=np.array([self.scales[c][1] for c in channels]),
            quantiles=self.statistics.quantiles_, references=self.statistics.references_,
        )

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as arrays:
            fitted = cls(int(arrays["length"]))
            fitted.scales = {
                str(channel): (float(center), float(scale))
                for channel, center, scale in zip(arrays["channels"], arrays["centers"],
                                                   arrays["scales"])
            }
            fitted.statistics = QuantileTransformer(
                n_quantiles=len(arrays["references"]), output_distribution="normal", random_state=42
            )
            fitted.statistics.quantiles_ = arrays["quantiles"].copy()
            fitted.statistics.references_ = arrays["references"].copy()
            fitted.statistics.n_quantiles_ = len(arrays["references"])
            fitted.statistics.n_features_in_ = len(FEATURES)
        return fitted

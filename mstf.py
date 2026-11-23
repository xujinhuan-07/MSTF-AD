"""Multi-scale temporal and statistical feature fusion."""

import torch
from torch import nn


class TemporalEncoder(nn.Module):
    def __init__(self, kernels, width, embedding):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(4, width, kernel, padding=kernel // 2),
                          nn.GroupNorm(4, width), nn.GELU(),
                          nn.Conv1d(width, width, 5, padding=2),
                          nn.GroupNorm(4, width), nn.GELU())
            for kernel in kernels
        ])
        self.project = nn.Sequential(nn.Linear(2 * width * len(kernels), embedding),
                                     nn.LayerNorm(embedding), nn.GELU())

    def forward(self, sequence):
        valid = sequence[:, 3:4].bool()
        count = valid.sum(dim=-1).clamp_min(1)
        pooled = []
        for branch in self.branches:
            values = branch(sequence)
            average = (values * valid).sum(dim=-1) / count
            maximum = values.masked_fill(~valid, -torch.inf).amax(dim=-1)
            maximum = torch.where(valid.any(dim=-1), maximum, torch.zeros_like(maximum))
            pooled.extend([average, maximum])
        return self.project(torch.cat(pooled, dim=1))


class MSTF(nn.Module):
    def __init__(self, features, variant, embedding=48, dropout=.2):
        super().__init__()
        self.variant = variant
        if variant != "statistics":
            kernels = (9, 9, 9) if variant == "single_scale" else (3, 7, 17)
            self.temporal = TemporalEncoder(kernels, width=16, embedding=embedding)
        if variant != "temporal":
            self.statistics = nn.Sequential(
                nn.Linear(features, embedding), nn.LayerNorm(embedding), nn.GELU(),
                nn.Linear(embedding, embedding), nn.LayerNorm(embedding), nn.GELU(),
            )
        if variant == "concat":
            self.fusion = nn.Sequential(nn.Linear(2 * embedding, embedding), nn.GELU())
        elif variant in {"mstf", "single_scale", "mstf_unweighted"}:
            self.gate = nn.Sequential(nn.Linear(2 * embedding, embedding), nn.Sigmoid())
        self.classifier = nn.Sequential(nn.Linear(embedding, embedding), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(embedding, 1))

    def forward(self, sequence, statistics):
        if self.variant == "statistics":
            representation = self.statistics(statistics)
        elif self.variant == "temporal":
            representation = self.temporal(sequence)
        else:
            temporal = self.temporal(sequence)
            statistical = self.statistics(statistics)
            joined = torch.cat([temporal, statistical], dim=1)
            if self.variant == "concat":
                representation = self.fusion(joined)
            else:
                weight = self.gate(joined)
                representation = weight * temporal + (1 - weight) * statistical
        return self.classifier(representation).squeeze(dim=1)

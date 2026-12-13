"""Compact sequence baselines sharing MSTF's four-channel, gap-aware input."""
"""	定义 CNN、LSTM、TCN、Transformer 的具体网络结构"""
import math

import torch
from torch import nn


NEURAL_BASELINES = ("cnn", "lstm", "tcn", "transformer")


def masked_pool(values, mask):
    """Concatenate mean/max over observed positions; ignore encoded gaps."""
    count = mask.sum(-1).clamp_min(1)
    average = (values * mask).sum(-1) / count
    maximum = values.masked_fill(~mask, -torch.inf).amax(-1)
    maximum = torch.where(mask.any(-1), maximum, torch.zeros_like(maximum))
    return torch.cat([average, maximum], dim=1)


class CausalBlock(nn.Module):
    def __init__(self, inputs, width, dilation, dropout):
        super().__init__()
        self.padding = 2 * dilation
        self.first = nn.Conv1d(inputs, width, 3, dilation=dilation, padding=self.padding)
        self.second = nn.Conv1d(width, width, 3, dilation=dilation, padding=self.padding)
        self.skip = nn.Conv1d(inputs, width, 1) if inputs != width else nn.Identity()
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, values):
        hidden = self.dropout(self.activation(self.first(values)[..., :-self.padding]))
        hidden = self.dropout(self.activation(self.second(hidden)[..., :-self.padding]))
        return self.activation(hidden + self.skip(values))


class SequenceBaseline(nn.Module):
    def __init__(self, kind, dropout=.2):
        super().__init__()
        self.kind = kind
        width = 48
        if kind == "cnn":
            self.encoder = nn.Sequential(
                nn.Conv1d(4, 32, 7, padding=3), nn.GroupNorm(4, 32), nn.GELU(),
                nn.Conv1d(32, width, 5, padding=2), nn.GroupNorm(4, width), nn.GELU(),
                nn.Conv1d(width, width, 3, padding=1), nn.GELU(),
            )
        elif kind == "lstm":
            self.encoder = nn.LSTM(4, width, num_layers=2, dropout=dropout, batch_first=True)
        elif kind == "tcn":
            width = 32
            self.encoder = nn.Sequential(*[
                CausalBlock(4 if index == 0 else width, width, 2 ** index, dropout)
                for index in range(4)
            ])
        elif kind == "transformer":
            self.project = nn.Linear(4, width)
            layer = nn.TransformerEncoderLayer(width, 4, dim_feedforward=96, dropout=dropout,
                                               activation="gelu", batch_first=True)
            self.encoder = nn.TransformerEncoder(layer, num_layers=2)
            position = torch.arange(512).float().unsqueeze(1)
            frequency = torch.exp(torch.arange(0, width, 2).float() * (-math.log(10000) / width))
            encoding = torch.zeros(1, 512, width)
            encoding[0, :, 0::2] = torch.sin(position * frequency)
            encoding[0, :, 1::2] = torch.cos(position * frequency)
            self.register_buffer("position", encoding)
        else:
            raise ValueError(f"Unknown sequence baseline: {kind}")
        self.classifier = nn.Sequential(nn.Linear(2 * width, 48), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(48, 1))

    def forward(self, sequence, statistics):
        mask = sequence[:, 3:4].bool()
        if self.kind == "lstm":
            hidden, _ = self.encoder(sequence.transpose(1, 2))
            values = hidden.transpose(1, 2)
        elif self.kind == "transformer":
            hidden = self.project(sequence.transpose(1, 2)) + self.position[:, :sequence.shape[-1]]
            # A wholly empty segment has no tokens to attend to. Keep one zero token
            # for numerical safety; masked pooling still discards all positions.
            valid = mask[:, 0].clone()
            valid[~valid.any(dim=1), 0] = True
            values = self.encoder(hidden, src_key_padding_mask=~valid).transpose(1, 2)
        else:
            values = self.encoder(sequence)
        return self.classifier(masked_pool(values, mask)).squeeze(1)

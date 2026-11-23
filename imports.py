"""Strict local CSV ingestion; feature definitions follow the public generator."""

import csv
import io
import time
import uuid
import warnings
from collections import OrderedDict

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import kurtosis, skew

from opssat import FEATURES
from predict import predict_segments

MAX_BYTES = 1024 * 1024
MAX_POINTS = 1040


def describe(points, sampling):
    values = points.value.to_numpy(dtype=float)
    elapsed = (points.timestamp - points.timestamp.iloc[0]).dt.total_seconds().to_numpy()
    duration = float(elapsed[-1])
    def peaks(array):
        return len(find_peaks(array, prominence=.1 * np.ptp(array))[0])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        variance = float(np.var(values))
        result = dict(duration=duration, len=len(values), mean=float(np.mean(values)),
                      var=variance, std=float(np.std(values)), kurtosis=float(kurtosis(values)),
                      skew=float(skew(values)), n_peaks=peaks(values),
                      smooth10_n_peaks=peaks(np.convolve(values, np.ones(10)/10, mode='same')),
                      smooth20_n_peaks=peaks(np.convolve(values, np.ones(20)/20, mode='same')),
                      diff_peaks=peaks(np.diff(values)), diff2_peaks=peaks(np.diff(values, n=2)),
                      diff_var=float(np.var(np.diff(values))), diff2_var=float(np.var(np.diff(values, n=2))),
                      gaps_squared=float(np.square(np.diff(elapsed)).sum()),
                      len_weighted=float(sampling * len(values)), var_div_duration=variance/duration,
                      var_div_len=variance/len(values))
    if not np.isfinite([result[key] for key in FEATURES]).all():
        raise ValueError('该片段为常值或统计特征无法计算，当前模型不支持。请提供有变化的实测片段。')
    return result


def parse_csv(text, channel, sampling, supported):
    if not isinstance(text, str) or len(text.encode('utf-8')) > MAX_BYTES:
        raise ValueError('CSV 必须是 UTF-8 文本，大小不超过 1 MB。')
    if channel not in supported:
        raise ValueError('请选择模型已支持的 OPSSAT 通道；通道单位和物理含义必须与训练数据一致。')
    if isinstance(sampling, bool):
        raise ValueError('标称采样间隔必须是正数，单位为秒。')
    try:
        sampling = float(sampling)
    except (TypeError, ValueError) as error:
        raise ValueError('标称采样间隔必须是正数，单位为秒。') from error
    if not np.isfinite(sampling) or sampling <= 0 or sampling >= 86400:
        raise ValueError('标称采样间隔应大于 0 且小于 86400 秒。')
    reader = csv.reader(io.StringIO(text.lstrip('\ufeff')), strict=True)
    try:
        headers = next(reader, [])
        if headers != ['timestamp', 'value']:
            raise ValueError('CSV 表头必须依次为 timestamp,value；请下载格式示例。')
        rows = []
        for index, row in enumerate(reader, start=2):
            if len(rows) >= MAX_POINTS:
                raise ValueError('每次仅导入一个片段，最多 1040 个测点。')
            if len(row) != 2 or not all(cell.strip() for cell in row):
                raise ValueError(f'第 {index} 行需要完整的时间戳和数值。')
            try:
                # Explicit timezone prevents silently interpreting local time as UTC.
                stamp = pd.Timestamp(row[0])
                if stamp.tzinfo is None:
                    raise ValueError('timezone')
                value = float(row[1])
                if not np.isfinite(value):
                    raise ValueError('finite')
                rows.append((stamp.tz_convert('UTC'), value))
            except (ValueError, TypeError, OverflowError) as error:
                raise ValueError(f'第 {index} 行格式无效：时间戳需带 Z 或时区偏移，数值需为有限数。') from error
    except csv.Error as error:
        raise ValueError('CSV 引号或分隔格式不正确，请使用格式示例。') from error
    if len(rows) < 8:
        raise ValueError('至少需要 8 个实测点。')
    points = pd.DataFrame(rows, columns=['timestamp', 'value'])
    delta = points.timestamp.diff().dt.total_seconds().iloc[1:]
    if not delta.gt(0).all():
        raise ValueError('时间戳必须严格递增且不重复；请检查测点顺序。')
    duration = (points.timestamp.iloc[-1] - points.timestamp.iloc[0]).total_seconds()
    if not 0 < duration < 86400 or np.any(delta % 1 != 0) or sampling % 1 != 0:
        raise ValueError('当前模型支持整秒间隔、时长不足 24 小时的完整片段。')
    points['segment'] = -1
    points['channel'] = channel
    return points, sampling


class ImportEngine:
    """Bounded one-hour memory cache, never writes user CSV to disk."""
    def __init__(self, bundle, capacity=32, ttl=3600):
        self.bundle, self.capacity, self.ttl = bundle, capacity, ttl
        self.cache = OrderedDict()

    def predict(self, payload):
        if not isinstance(payload, dict):
            raise ValueError('请提供 CSV、通道、采样间隔与校准预算。')
        try:
            budget = float(payload.get('budget', .05))
        except (ValueError, TypeError) as error:
            raise ValueError('校准预算格式错误。') from error
        if str(budget) not in self.bundle[2]['thresholds']:
            raise ValueError('校准预算仅支持 1%、5% 和 10%。')
        channel = payload.get('channel')
        points, sampling = parse_csv(payload.get('csv'), channel, payload.get('sampling'), self.bundle[1].scales)
        features = describe(points, sampling)
        frame = pd.DataFrame([dict(channel=channel, sampling=sampling, **features)], index=pd.Index([-1], name='segment'))
        started = time.perf_counter()
        score = predict_segments(self.bundle, frame, points, budget).iloc[0]
        elapsed = (points.timestamp - points.timestamp.iloc[0]).dt.total_seconds()
        notes = ['仅适用于所选通道相同单位与物理含义的数据；新文件无人工标注，不计算准确率。']
        if len(points) < 20:
            notes.append('短片段的平滑特征受边缘影响较大，请谨慎解释。')
        if points.timestamp.diff().dt.total_seconds().gt(3*sampling).any():
            notes.append('检测到长采样缺口，模型编码保留有效掩码，曲线断开显示。')
        result = dict(id=uuid.uuid4().hex, channel=channel, sampling=sampling, budget=budget,
                      count=len(points), duration=float(elapsed.iloc[-1]),
                      points=[[float(t), float(v)] for t, v in zip(elapsed, points.value)],
                      score=float(score.score), threshold=float(score.threshold), alert=int(score.alert),
                      inference_ms=round((time.perf_counter()-started)*1000, 2), features=features,
                      inferred_at=pd.Timestamp.now(tz='UTC').isoformat(), notes=notes,
                      label_available=False, expires_in_seconds=self.ttl)
        self._purge()
        self.cache[result['id']] = (time.monotonic(), points, result)
        while len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return result

    def _purge(self):
        now = time.monotonic()
        for key in list(self.cache):
            if now - self.cache[key][0] >= self.ttl:
                del self.cache[key]

    def download(self, token):
        self._purge()
        if token not in self.cache:
            raise ValueError('检测记录已过期或不存在，请重新导入检测。')
        _, points, result = self.cache[token]
        frame = points[['timestamp', 'value', 'channel']].copy()
        for key in ['sampling', 'score', 'threshold', 'alert', 'budget', 'inferred_at']:
            frame[key] = result[key]
        return frame.to_csv(index=False).encode('utf-8-sig')

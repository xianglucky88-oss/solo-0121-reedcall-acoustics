"""按配置统一训练和检测的分析时基。

帧的采样位置始终对应原始录音索引；训练与检测共用同一时基。物理样本
先按校准去除零位并按增益缩放，再用于特征提取。明确不可用的采样区间
不会被分析，也不能用于底噪估计、安静桥接或训练。
"""

from dataclasses import dataclass
from .calibration import occupied_spans, overlaps, resolve
from .features import observe
from .framing import cut, starts_for


@dataclass(frozen=True)
class Grid:
    window_ms: int = 64
    hop_ms: int = 32

    def _sample_dimensions(self, rate):
        return round(rate * self.window_ms / 1000), round(rate * self.hop_ms / 1000)

    def physical(self, signal):
        """返回 (采样率, 校准后的物理样本, 原始索引不可用的半开区间)。"""
        calibration = resolve(signal)
        samples = calibration.apply(signal.samples)
        spans = occupied_spans(calibration, len(signal.samples))
        return signal.rate, samples, spans

    def observations(self, signal, start=0, stop=None):
        """逐帧观察；位置始终是原始录音的采样索引。

        帧仍按整段录音的固定步长网格切分，``start``/``stop`` 只是筛选
        完全落在该范围内的帧，因此无论从哪里开始分析，帧边界都一致。
        """
        rate, samples, _ = self.physical(signal)
        width, hop = self._sample_dimensions(rate)
        stop = len(samples) if stop is None else min(stop, len(samples))
        start = max(0, start)
        return tuple(observe(frame, rate)
                     for frame in cut(samples, width, hop)
                     if frame.start >= start and frame.start + width <= stop)

    def extract(self, signal):
        """提取全部落在有效采样区间内的训练观察。"""
        rate, samples, spans = self.physical(signal)
        width, hop = self._sample_dimensions(rate)
        return tuple(observe(frame, rate)
                     for frame in cut(samples, width, hop)
                     if not overlaps(frame.start, width, spans))

    def covered_samples(self, signal):
        """分析窗覆盖到的连续采样长度（与旧口径一致）。"""
        rate, samples, _ = self.physical(signal)
        width, hop = self._sample_dimensions(rate)
        starts = starts_for(len(samples), width, hop)
        return starts[-1] + width if starts else 0

    def coverage_spans(self, signal):
        """返回扣除不可用时段后的有效覆盖半开采样区间。

        不可用区间按实际采样位置精确扣除，不受帧步长影响；帧是否可用
        仍按整帧是否与不可用区间相交判定。
        """
        rate, samples, spans = self.physical(signal)
        width, hop = self._sample_dimensions(rate)
        starts = starts_for(len(samples), width, hop)
        end = starts[-1] + width if starts else 0
        result, cursor = [], 0
        for first, last in spans:
            first, last = max(0, first), min(last, end)
            if first >= last:
                continue
            if first > cursor:
                result.append((cursor, first))
            cursor = max(cursor, last)
        if cursor < end:
            result.append((cursor, end))
        return tuple(result)

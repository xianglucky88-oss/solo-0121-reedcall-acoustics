"""按持续时间与帧置信度汇总具备时基的声事件。"""

from dataclasses import dataclass
from math import isfinite
from statistics import mean
from .boundaries import samples_for
from .label_runs import runs

@dataclass(frozen=True)
class Event:
    label: str
    start: float
    end: float
    confidence: float = 1.0
    recording: object = None
    id: object = None

    def __post_init__(self):
        if not self.label or not all(isfinite(n) for n in (self.start, self.end, self.confidence)):
            raise ValueError('非法声事件')
        if not 0 <= self.start < self.end or not 0 <= self.confidence <= 1:
            raise ValueError('事件范围或置信度越界')

def assemble(frames, rate, min_frames):
    result = []
    for label, start, end in runs(frames):
        if label in {'quiet', 'unknown'} or end - start < min_frames:
            continue
        first, last = samples_for(frames, start, end)
        confidence = mean(frame.confidence for frame in frames[start:end])
        result.append(Event(label, first / rate, last / rate, confidence))
    return tuple(result)

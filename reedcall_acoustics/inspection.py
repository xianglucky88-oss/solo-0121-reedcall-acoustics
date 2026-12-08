"""按绝对时基合并多采集器告警和录音覆盖，并判定检修或补录。

告警与覆盖都使用统一的物理响度口径：录音先按设备校准去除零位并按
线性增益缩放，再进入特征与底噪估计；明确不可用的采样时段即使看似
安静，也不贡献覆盖、不桥接告警，并从有效覆盖中扣除。
"""

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite

from .calibration import Calibration, merge
from .detection import detect
from .signal import Signal


def _utc(stamp: datetime) -> datetime:
    if stamp.utcoffset() is None:
        raise ValueError('巡检时间须包含时区')
    return stamp.astimezone(timezone.utc)


@dataclass(frozen=True)
class Recording:
    recorder: str
    file_id: str
    asset_id: str
    captured_at: datetime
    signal: Signal
    calibration: object = None

    def __post_init__(self):
        if any(not value.strip() for value in (self.recorder, self.file_id, self.asset_id)):
            raise ValueError('录音需要采集器编号、文件编号和资产编号')
        _utc(self.captured_at)
        if self.calibration is not None:
            merge(self.calibration, self.signal.calibration)

    def prepared(self):
        """把录音自带的校准附加到信号上，保持原始采样索引。"""
        if self.calibration is None:
            return self.signal
        return self.signal.with_calibration(self.calibration)


@dataclass(frozen=True)
class AlarmRule:
    label: str
    confidence_floor: float
    repetitions: int
    dead_time_seconds: float

    def __post_init__(self):
        if (not self.label.strip() or self.label in {'quiet', 'unknown'}
                or not 0 <= self.confidence_floor <= 1
                or type(self.repetitions) is not int or self.repetitions < 1
                or not isfinite(self.dead_time_seconds) or self.dead_time_seconds < 0):
            raise ValueError('声学巡检判定规则无效')


@dataclass(frozen=True)
class Incident:
    started: datetime
    ended: datetime
    strongest_confidence: float
    sources: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Inspection:
    asset_id: str
    decision: str
    observed_seconds: float
    coverage: float
    incidents: dict[str, tuple[Incident, ...]]


def _merge_coverage(ranges):
    covered = timedelta()
    cutoff = None
    for start, stop in sorted(ranges):
        if cutoff is None or start >= cutoff:
            covered += stop - start
        elif stop > cutoff:
            covered += stop - cutoff
        cutoff = stop if cutoff is None else max(cutoff, stop)
    return covered.total_seconds()


def _coalesce(candidates, dead_time):
    incidents = []
    for start, stop, confidence, source in sorted(candidates):
        if incidents and (start - incidents[-1].ended).total_seconds() <= dead_time:
            previous = incidents.pop()
            sources = tuple(sorted(set(previous.sources) | {source}))
            incidents.append(Incident(previous.started, max(previous.ended, stop),
                                      max(previous.strongest_confidence, confidence), sources))
        else:
            incidents.append(Incident(start, stop, confidence, (source,)))
    return tuple(incidents)


def inspect_asset(asset_id, model, recordings, *, window, rules, coverage_floor=0.8,
                  default_calibration=None):
    start, stop = map(_utc, window)
    if stop <= start or not asset_id.strip() or not 0 < coverage_floor <= 1:
        raise ValueError('巡检资产、窗口或覆盖率无效')
    if default_calibration is not None and not isinstance(default_calibration, Calibration):
        raise TypeError('默认巡检校准须为 Calibration')
    rules_by_label = {}
    trained_labels = {prototype.label for prototype in model.prototypes}
    for rule in rules:
        if rule.label not in trained_labels:
            raise ValueError(f'模型不支持配置的告警类别 {rule.label}')
        if rule.label in rules_by_label:
            raise ValueError('同一告警类别只能配置一条规则')
        rules_by_label[rule.label] = rule
    if not rules_by_label:
        raise ValueError('巡检至少需要一个告警类别')

    coverage_ranges = []
    candidates = defaultdict(list)
    seen_recordings = {}
    for recording in recordings:
        if recording.asset_id != asset_id:
            continue
        key = recording.recorder, recording.file_id
        if key in seen_recordings:
            if seen_recordings[key] != recording:
                raise ValueError('同一录音标识对应多个时间或内容')
            continue
        seen_recordings[key] = recording
        signal = recording.prepared()
        if default_calibration is not None and signal.calibration is None:
            signal = signal.with_calibration(default_calibration)
        offset = _utc(recording.captured_at)
        spans = model.grid.coverage_spans(signal)
        if not spans:
            continue
        for first, last in spans:
            span_start = offset + timedelta(seconds=first / signal.rate)
            span_stop = offset + timedelta(seconds=last / signal.rate)
            if span_stop <= start or span_start >= stop:
                continue
            coverage_ranges.append((max(start, span_start), min(stop, span_stop)))
            for event in detect(signal, model, start=first, stop=last):
                rule = rules_by_label.get(event.label)
                if rule is None or event.confidence < rule.confidence_floor:
                    continue
                event_start = offset + timedelta(seconds=event.start)
                event_stop = offset + timedelta(seconds=event.end)
                onset = max(start, event_start)
                cutoff = min(stop, event_stop)
                if onset < cutoff:
                    candidates[event.label].append((onset, cutoff, event.confidence, key))

    observed = _merge_coverage(coverage_ranges)
    coverage = observed / (stop - start).total_seconds()
    incidents = {label: _coalesce(candidates[label], rule.dead_time_seconds)
                 for label, rule in rules_by_label.items()}
    if any(len(incidents[label]) >= rule.repetitions for label, rule in rules_by_label.items()):
        decision = 'inspect'
    elif coverage < coverage_floor:
        decision = 'record_again'
    else:
        decision = 'monitor'
    return Inspection(asset_id, decision, observed, coverage, incidents)

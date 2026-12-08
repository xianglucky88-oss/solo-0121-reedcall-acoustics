"""面向多机房的模型验收：逐机房命中/误报、共用门槛选择与复放。

口径（与任务要求一一对应）：

* 训练/留验按机房隔离；重叠、留验机房审阅不全、无共同达标门槛分别给出
  可区分的阻断原因。
* 每个候选门槛是一组 ``(最近原型距离上限 distance_limit,
  最近与次近原型距离差下限 margin)``，所有机房共用同一组。
* 检测一律走原有生产入口 :func:`reedcall_acoustics.detection.detect`，
  仅把候选门槛冻结进模型的副本；不另写分类或成段逻辑。
* 计数为录音级布尔量，每条录音的命中与误报各至多计一次：

  - 正常留验录音：出现任意已知异常事件即误报；
  - 单异常留验录音（真实类别 ``t``）：出现 ``t`` 类事件记命中；
    出现其他异常类别事件记误报；二者可同时发生。
* 机房命中率 = 命中异常录音数 / 该机房异常录音数；
  机房误报率 = 误报录音数 / 该机房**全部**留验录音数。
* 合格配置的字典序选择：先最大化各机房命中率的最小值（让命中率最低的
  机房拿到尽可能高的命中率），再最小化各机房误报率的算术平均，
  仍并列时依次取较小距离上限、较大距离差下限。
"""

from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
import json

from .centers import Prototype
from .detection import detect
from .analysis_grid import Grid
from .prototype_model import Model
from .room_dataset import (
    ANOMALY,
    NORMAL,
    BLOCK_INCOMPLETE_HOLDOUT,
    BLOCK_NO_COMMON_THRESHOLD,
    BLOCK_ROOM_OVERLAP,
    AcceptanceSpec,
    ThresholdCandidate,
    load_manifest,
)
from .room_training import train_multi_room

REPORT_SCHEMA = 'multi-room-acceptance-report/1'
MODEL_SCHEMA = 'reedcall-acoustics-room-model/1'


# ---------------------------------------------------------------------------
# 结果结构
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EventRecord:
    """报告中的逐事件记录（秒边界沿用 Event，样点边界由时基还原）。"""

    label: str
    start: float
    end: float
    confidence: float
    start_sample: int
    end_sample: int

    @classmethod
    def from_event(cls, event, rate):
        return cls(
            label=event.label,
            start=event.start,
            end=event.end,
            confidence=event.confidence,
            start_sample=round(event.start * rate),
            end_sample=round(event.end * rate),
        )

    def signature(self):
        return (self.label, self.start, self.end, self.start_sample, self.end_sample)

    def to_dict(self):
        return {
            'label': self.label,
            'start_seconds': self.start,
            'end_seconds': self.end,
            'confidence': self.confidence,
            'start_sample': self.start_sample,
            'end_sample': self.end_sample,
        }


@dataclass(frozen=True)
class RecordingVerdict:
    room_id: str
    recording_id: str
    review: str
    true_label: str | None
    hit: bool
    false_alarm: bool
    events: tuple[EventRecord, ...]

    def event_signature(self):
        return tuple(event.signature() for event in self.events)

    def to_dict(self):
        return {
            'room_id': self.room_id,
            'recording_id': self.recording_id,
            'review': self.review,
            'label': self.true_label,
            'hit': self.hit,
            'false_alarm': self.false_alarm,
            'events': [event.to_dict() for event in self.events],
        }


@dataclass(frozen=True)
class RoomScore:
    room_id: str
    normal_recordings: int
    anomaly_recordings: int
    hits: int
    false_alarms: int

    @property
    def total_recordings(self):
        return self.normal_recordings + self.anomaly_recordings

    @property
    def hit_rate_fraction(self):
        if self.anomaly_recordings == 0:
            raise ZeroDivisionError('机房没有异常留验录音，无法计算命中率')
        return Fraction(self.hits, self.anomaly_recordings)

    @property
    def false_alarm_rate_fraction(self):
        return Fraction(self.false_alarms, self.total_recordings)

    @property
    def hit_rate(self):
        return float(self.hit_rate_fraction)

    @property
    def false_alarm_rate(self):
        return float(self.false_alarm_rate_fraction)

    def to_dict(self, limit=None):
        payload = {
            'normal_recordings': self.normal_recordings,
            'anomaly_recordings': self.anomaly_recordings,
            'total_recordings': self.total_recordings,
            'hits': self.hits,
            'false_alarms': self.false_alarms,
            'hit_rate': self.hit_rate,
            'hit_rate_exact': f'{self.hits}/{self.anomaly_recordings}',
            'false_alarm_rate': self.false_alarm_rate,
            'false_alarm_rate_exact': f'{self.false_alarms}/{self.total_recordings}',
        }
        if limit is not None:
            payload['min_hit_floor'] = float(limit.min_hit_fraction)
            payload['max_far_cap'] = float(limit.max_far_fraction)
            payload['hit_requirement_met'] = self.hit_rate_fraction >= limit.min_hit_fraction
            payload['far_requirement_met'] = self.false_alarm_rate_fraction <= limit.max_far_fraction
        return payload


@dataclass(frozen=True)
class CandidateResult:
    candidate: ThresholdCandidate
    verdicts: tuple[RecordingVerdict, ...]
    rooms: tuple[RoomScore, ...]
    feasible: bool
    min_hit_rate: Fraction
    mean_false_alarm_rate: Fraction

    def room(self, room_id):
        for score in self.rooms:
            if score.room_id == room_id:
                return score
        raise KeyError(room_id)

    def ranking_key(self):
        # 字典序：最大最小命中率 → 最小平均误报率 → 较小距离上限 → 较大距离差下限
        return (
            -self.min_hit_rate,
            self.mean_false_alarm_rate,
            self.candidate.limit_fraction,
            -self.candidate.margin_fraction,
        )


@dataclass(frozen=True)
class Blocker:
    code: str
    details: dict

    def to_dict(self):
        return {'code': self.code, 'details': self.details}


@dataclass(frozen=True)
class AcceptanceReport:
    spec: AcceptanceSpec
    status: str                      # 'released' | 'blocked'
    blockers: tuple[Blocker, ...]
    training_info: dict
    candidate_results: tuple[CandidateResult, ...]
    selected: CandidateResult | None
    delivered_model: Model | None
    base_model: Model | None

    @property
    def block_reason(self):
        return self.blockers[0].code if self.blockers else None

    def to_dict(self):
        selected = None
        if self.selected is not None:
            selected = {
                'distance_limit': self.selected.candidate.distance_limit,
                'margin': self.selected.candidate.margin,
                'ranking': {
                    'min_room_hit_rate': float(self.selected.min_hit_rate),
                    'min_room_hit_rate_exact': str(self.selected.min_hit_rate),
                    'mean_room_false_alarm_rate': float(self.selected.mean_false_alarm_rate),
                    'mean_room_false_alarm_rate_exact': str(self.selected.mean_false_alarm_rate),
                },
                'rooms': {
                    score.room_id: score.to_dict(self.spec.limit_for(score.room_id))
                    for score in self.selected.rooms
                },
                'recordings': [verdict.to_dict() for verdict in self.selected.verdicts],
            }
        return {
            'schema': REPORT_SCHEMA,
            'dataset': self.spec.name,
            'status': self.status,
            'block_reason': self.block_reason,
            'block_reasons': [blocker.to_dict() for blocker in self.blockers],
            'rooms': list(self.spec.holdout_rooms),
            'requirements': {
                limit.room_id: {
                    'max_far': float(limit.max_far_fraction),
                    'min_hit': float(limit.min_hit_fraction),
                    'max_far_exact': str(limit.max_far_fraction),
                    'min_hit_exact': str(limit.min_hit_fraction),
                }
                for limit in self.spec.limits
            },
            'training': self.training_info,
            'candidate_results': [
                {
                    'distance_limit': result.candidate.distance_limit,
                    'margin': result.candidate.margin,
                    'feasible': result.feasible,
                    'min_room_hit_rate': float(result.min_hit_rate),
                    'min_room_hit_rate_exact': str(result.min_hit_rate),
                    'mean_room_false_alarm_rate': float(result.mean_false_alarm_rate),
                    'mean_room_false_alarm_rate_exact': str(result.mean_false_alarm_rate),
                    'rooms': {
                        score.room_id: score.to_dict(self.spec.limit_for(score.room_id))
                        for score in result.rooms
                    },
                }
                for result in self.candidate_results
            ],
            'selected': selected,
            'delivered_model': model_to_dict(self.delivered_model, self.training_info)
            if self.delivered_model is not None else None,
        }


# ---------------------------------------------------------------------------
# 结构校验与阻断原因
# ---------------------------------------------------------------------------

def find_split_blockers(spec):
    """返回训练/留验隔离与审阅完整性的阻断项（空元组表示结构合格）。"""
    blockers = []
    train_rooms = {clip.room_id for clip in spec.training}
    holdout_rooms = set(spec.holdout_rooms)
    overlap = sorted(train_rooms & holdout_rooms)
    if overlap:
        blockers.append(Blocker(BLOCK_ROOM_OVERLAP, {
            'overlapping_rooms': overlap,
            'training_rooms': sorted(train_rooms),
            'holdout_rooms': sorted(holdout_rooms),
        }))

    incomplete = {}
    for room_id in spec.holdout_rooms:
        reviews = {rec.review for rec in spec.holdout if rec.room_id == room_id}
        missing = []
        if NORMAL not in reviews:
            missing.append(NORMAL)
        if ANOMALY not in reviews:
            missing.append(ANOMALY)
        if missing:
            incomplete[room_id] = {'missing_reviews': missing}
    if incomplete:
        blockers.append(Blocker(BLOCK_INCOMPLETE_HOLDOUT, {'rooms': incomplete}))
    return tuple(blockers)


def training_info_for(spec):
    rooms_by_label = {}
    counts_by_room_label = {}
    for clip in spec.training:
        rooms_by_label.setdefault(clip.label, set()).add(clip.room_id)
        key = (clip.label, clip.room_id)
        counts_by_room_label[key] = counts_by_room_label.get(key, 0) + 1
    return {
        'training_recording_count': len(spec.training),
        'training_rooms': list(spec.training_rooms),
        'rooms_by_label': {label: sorted(rooms) for label, rooms in sorted(rooms_by_label.items())},
        'recording_counts_by_label_room': {
            f'{label}@{room}': count
            for (label, room), count in sorted(counts_by_room_label.items())
        },
        'holdout_recording_count': len(spec.holdout),
        'holdout_rooms': list(spec.holdout_rooms),
    }


# ---------------------------------------------------------------------------
# 逐候选评估
# ---------------------------------------------------------------------------

def score_recording(recording, model):
    """对一条留验录音走原有 detect 入口并按录音级规则计数。"""
    events = detect(recording.signal, model)
    records = tuple(EventRecord.from_event(event, recording.signal.rate) for event in events)
    labels = [event.label for event in events]
    if recording.review == NORMAL:
        hit = False
        false_alarm = bool(labels)
    else:
        true_label = recording.label
        hit = any(label == true_label for label in labels)
        false_alarm = any(label != true_label for label in labels)
    return RecordingVerdict(
        room_id=recording.room_id,
        recording_id=recording.recording_id,
        review=recording.review,
        true_label=recording.label,
        hit=hit,
        false_alarm=false_alarm,
        events=records,
    )


def evaluate_candidate(base_model, spec, candidate):
    """用候选门槛冻结模型副本，评估全部留验录音并汇总各机房计数。"""
    candidate_model = replace(
        base_model,
        distance_limit=candidate.distance_limit,
        margin=candidate.margin,
    )
    verdicts = tuple(score_recording(recording, candidate_model) for recording in spec.holdout)

    scores = []
    for room_id in spec.holdout_rooms:
        room_verdicts = [v for v in verdicts if v.room_id == room_id]
        normal = sum(v.review == NORMAL for v in room_verdicts)
        anomaly = sum(v.review == ANOMALY for v in room_verdicts)
        hits = sum(v.hit for v in room_verdicts)
        false_alarms = sum(v.false_alarm for v in room_verdicts)
        scores.append(RoomScore(room_id, normal, anomaly, hits, false_alarms))

    min_hit = min(score.hit_rate_fraction for score in scores)
    mean_far = sum((score.false_alarm_rate_fraction for score in scores), Fraction(0)) / len(scores)

    feasible = True
    for score in scores:
        limit = spec.limit_for(score.room_id)
        if score.hit_rate_fraction < limit.min_hit_fraction:
            feasible = False
        if score.false_alarm_rate_fraction > limit.max_far_fraction:
            feasible = False
    return CandidateResult(candidate, verdicts, tuple(scores), feasible, min_hit, mean_far)


def select_candidate(results):
    """按规定字典序从合格配置中选出唯一候选；无合格配置返回 None。"""
    feasible = [result for result in results if result.feasible]
    if not feasible:
        return None
    return min(feasible, key=CandidateResult.ranking_key)


# ---------------------------------------------------------------------------
# 验收主流程
# ---------------------------------------------------------------------------

def run_acceptance(spec, *, model=None):
    """执行完整多机房验收，返回 :class:`AcceptanceReport`。

    结构阻断（机房重叠 / 审阅不全）时不训练、不评估候选，报告给出对应
    原因；结构合格但无共同达标门槛时，仍输出全部候选的逐机房结果。
    """
    blockers = find_split_blockers(spec)
    info = training_info_for(spec)
    if blockers:
        return AcceptanceReport(
            spec=spec, status='blocked', blockers=blockers, training_info=info,
            candidate_results=(), selected=None, delivered_model=None, base_model=None,
        )

    if model is None:
        model = train_multi_room(
            spec.training, grid=spec.grid, energy_floor=spec.energy_floor,
            distance_limit=spec.candidates[0].distance_limit,
            margin=spec.candidates[0].margin,
        )

    trained_labels = {proto.label for proto in model.prototypes}
    unknown_labels = sorted({
        rec.label for rec in spec.holdout
        if rec.review == ANOMALY and rec.label not in trained_labels
    })
    if unknown_labels:
        raise ValueError(f'留验异常录音包含模型未训练的已知类别：{unknown_labels}')

    results = tuple(evaluate_candidate(model, spec, candidate) for candidate in spec.candidates)
    selected = select_candidate(results)
    if selected is None:
        blocker = Blocker(BLOCK_NO_COMMON_THRESHOLD, {
            'candidate_count': len(results),
            'feasible_count': 0,
            'per_candidate': [
                {
                    'distance_limit': r.candidate.distance_limit,
                    'margin': r.candidate.margin,
                    'rooms': {
                        s.room_id: {
                            'hit_rate': str(s.hit_rate_fraction),
                            'false_alarm_rate': str(s.false_alarm_rate_fraction),
                            'required_min_hit': str(spec.limit_for(s.room_id).min_hit_fraction),
                            'required_max_far': str(spec.limit_for(s.room_id).max_far_fraction),
                            'hit_shortfall': str(spec.limit_for(s.room_id).min_hit_fraction - s.hit_rate_fraction),
                            'far_excess': str(s.false_alarm_rate_fraction - spec.limit_for(s.room_id).max_far_fraction),
                        }
                        for s in r.rooms
                    },
                }
                for r in results
            ],
        })
        return AcceptanceReport(
            spec=spec, status='blocked', blockers=(blocker,), training_info=info,
            candidate_results=results, selected=None, delivered_model=None, base_model=model,
        )

    delivered = replace(
        model,
        distance_limit=selected.candidate.distance_limit,
        margin=selected.candidate.margin,
    )
    return AcceptanceReport(
        spec=spec, status='released', blockers=(), training_info=info,
        candidate_results=results, selected=selected,
        delivered_model=delivered, base_model=model,
    )


def run_manifest_acceptance(manifest_path):
    """从清单文件加载并运行验收，返回报告。"""
    return run_acceptance(load_manifest(manifest_path))


# ---------------------------------------------------------------------------
# 交付模型序列化与原入口复放
# ---------------------------------------------------------------------------

def model_to_dict(model, training_info=None):
    if model is None:
        return None
    return {
        'schema': MODEL_SCHEMA,
        'grid': {'window_ms': model.grid.window_ms, 'hop_ms': model.grid.hop_ms},
        'prototypes': [
            {'label': proto.label, 'vector': list(proto.vector), 'samples': proto.samples}
            for proto in model.prototypes
        ],
        'weights': list(model.weights),
        'energy_floor': model.energy_floor,
        'distance_limit': model.distance_limit,
        'margin': model.margin,
        'training': training_info or {},
    }


def model_from_dict(payload):
    if not isinstance(payload, dict) or payload.get('schema') != MODEL_SCHEMA:
        raise ValueError('不是受支持的交付模型文件')
    grid_data = payload['grid']
    grid = Grid(window_ms=grid_data['window_ms'], hop_ms=grid_data['hop_ms'])
    prototypes = tuple(
        Prototype(label=item['label'], vector=tuple(item['vector']), samples=int(item['samples']))
        for item in payload['prototypes']
    )
    return Model(
        grid=grid,
        prototypes=prototypes,
        weights=tuple(float(w) for w in payload['weights']),
        energy_floor=float(payload['energy_floor']),
        distance_limit=float(payload['distance_limit']),
        margin=float(payload['margin']),
    )


def replay_acceptance(spec, model):
    """用交付模型在原有 detect 入口复放全部留验录音，返回复算裁决。

    返回 ``(verdicts, room_scores)``，计数口径与验收时完全一致。
    """
    verdicts = tuple(score_recording(recording, model) for recording in spec.holdout)
    scores = []
    for room_id in spec.holdout_rooms:
        room_verdicts = [v for v in verdicts if v.room_id == room_id]
        normal = sum(v.review == NORMAL for v in room_verdicts)
        anomaly = sum(v.review == ANOMALY for v in room_verdicts)
        scores.append(RoomScore(
            room_id, normal, anomaly,
            sum(v.hit for v in room_verdicts),
            sum(v.false_alarm for v in room_verdicts),
        ))
    return verdicts, tuple(scores)


def compare_replay_to_report(report_dict, verdicts, scores, model=None):
    """把复放结果与报告 ``selected`` 段逐项比对，返回差异列表。"""
    differences = []
    selected = report_dict.get('selected')
    if selected is None:
        return [{'kind': 'no_selected', 'message': '报告没有选中门槛（本轮不可发布）'}]
    report_by_key = {
        (item['room_id'], item['recording_id']): item
        for item in selected['recordings']
    }
    for verdict in verdicts:
        recorded = report_by_key.get((verdict.room_id, verdict.recording_id))
        if recorded is None:
            differences.append({'kind': 'missing_recording',
                                'room_id': verdict.room_id, 'recording_id': verdict.recording_id})
            continue
        if recorded['hit'] != verdict.hit or recorded['false_alarm'] != verdict.false_alarm:
            differences.append({
                'kind': 'verdict_mismatch',
                'room_id': verdict.room_id, 'recording_id': verdict.recording_id,
                'report': {'hit': recorded['hit'], 'false_alarm': recorded['false_alarm']},
                'replay': {'hit': verdict.hit, 'false_alarm': verdict.false_alarm},
            })
        report_events = tuple(
            (e['label'], e['start_seconds'], e['end_seconds'],
             e['start_sample'], e['end_sample'])
            for e in recorded['events']
        )
        replay_events = verdict.event_signature()
        if report_events != replay_events:
            differences.append({
                'kind': 'event_mismatch',
                'room_id': verdict.room_id, 'recording_id': verdict.recording_id,
                'report_events': [list(e) for e in report_events],
                'replay_events': [list(e) for e in replay_events],
            })
    report_rooms = selected['rooms']
    for score in scores:
        recorded_room = report_rooms.get(score.room_id)
        if recorded_room is None:
            differences.append({'kind': 'missing_room', 'room_id': score.room_id})
            continue
        if (recorded_room['hits'] != score.hits
                or recorded_room['false_alarms'] != score.false_alarms
                or recorded_room['anomaly_recordings'] != score.anomaly_recordings
                or recorded_room['normal_recordings'] != score.normal_recordings):
            differences.append({
                'kind': 'room_count_mismatch', 'room_id': score.room_id,
                'report': {k: recorded_room[k] for k in
                           ('normal_recordings', 'anomaly_recordings', 'hits', 'false_alarms')},
                'replay': {'normal_recordings': score.normal_recordings,
                           'anomaly_recordings': score.anomaly_recordings,
                           'hits': score.hits, 'false_alarms': score.false_alarms},
            })
    if model is not None:
        reported_pair = (selected.get('distance_limit'), selected.get('margin'))
        replayed_pair = (model.distance_limit, model.margin)
        if reported_pair != replayed_pair:
            differences.append({
                'kind': 'threshold_mismatch',
                'report_threshold': list(reported_pair),
                'model_threshold': list(replayed_pair),
            })
    return differences


def verify_replay(manifest_path, model_path, report_path):
    """从清单、交付模型 JSON、报告 JSON 复放并核对，返回验证字典。"""
    spec = load_manifest(manifest_path)
    with open(model_path, 'r', encoding='utf-8') as stream:
        model_payload = json.load(stream)
    with open(report_path, 'r', encoding='utf-8') as stream:
        report_dict = json.load(stream)
    model = model_from_dict(model_payload)
    verdicts, scores = replay_acceptance(spec, model)
    differences = compare_replay_to_report(report_dict, verdicts, scores, model)
    return {
        'schema': 'multi-room-replay-verification/1',
        'manifest': str(Path(manifest_path).resolve()),
        'model': str(Path(model_path).resolve()),
        'report': str(Path(report_path).resolve()),
        'entry': 'reedcall_acoustics.detection.detect',
        'reproduced': not differences,
        'differences': differences,
        'threshold': {'distance_limit': model.distance_limit, 'margin': model.margin},
        'rooms': {
            score.room_id: {
                'normal_recordings': score.normal_recordings,
                'anomaly_recordings': score.anomaly_recordings,
                'hits': score.hits,
                'false_alarms': score.false_alarms,
                'hit_rate': score.hit_rate,
                'false_alarm_rate': score.false_alarm_rate,
            }
            for score in scores
        },
        'recordings': [verdict.to_dict() for verdict in verdicts],
    }


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    return path

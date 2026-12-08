"""多机房验收的数据结构与清单加载。

训练录音与留验录音都携带 ``room_id``（机房编号）和
``recording_id``（录音编号）。留验机房不得出现在训练材料中，
该约束由 :mod:`reedcall_acoustics.acceptance` 校验并区分原因。

清单为 UTF-8 JSON，WAV 路径相对清单所在目录解析；音频仍由原有
:func:`reedcall_acoustics.wave_input.read_wave` 解码为
:class:`~reedcall_acoustics.signal.Signal`。
"""

from dataclasses import dataclass
from fractions import Fraction
from json import load as json_load
from math import isfinite
from pathlib import Path

from .analysis_grid import Grid
from .signal import Signal
from .wave_input import read_wave

NORMAL = 'normal'
ANOMALY = 'anomaly'
REVIEW_KINDS = (NORMAL, ANOMALY)

SCHEMA = 'reedcall-multi-room-manifest/1'

#: 验收阻断原因码：训练与留验机房重叠。
BLOCK_ROOM_OVERLAP = 'training_holdout_room_overlap'
#: 验收阻断原因码：留验机房缺少完全审阅的正常或异常录音。
BLOCK_INCOMPLETE_HOLDOUT = 'holdout_room_incomplete'
#: 验收阻断原因码：有限候选门槛中没有共同达标配置。
BLOCK_NO_COMMON_THRESHOLD = 'no_common_threshold'


def require_identifier(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{field} 须为非空字符串')
    return value.strip()


def as_fraction(value):
    """把门槛/比率数值转为精确分数，优先采用十进制字面量语义。"""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise ValueError('比率或门槛不能是布尔值')
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, float):
        if not isfinite(value):
            raise ValueError('比率或门槛须为有限数')
        return Fraction(str(value))
    if isinstance(value, str):
        return Fraction(value.strip())
    raise ValueError(f'不支持的数值类型：{type(value)!r}')


@dataclass(frozen=True)
class RoomTrainingClip:
    """一条带机房与录音编号的训练录音及其有声信号。"""

    room_id: str
    recording_id: str
    label: str
    signal: Signal

    def __post_init__(self):
        require_identifier(self.room_id, '机房编号')
        require_identifier(self.recording_id, '录音编号')
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError('训练类别须为非空字符串')
        if self.label.strip() in {'quiet', 'unknown'}:
            raise ValueError('非法原型类别')
        if not isinstance(self.signal, Signal):
            raise ValueError('训练录音须为 Signal')


@dataclass(frozen=True)
class HoldoutRecording:
    """一条留验录音及其完全审阅结论。

    ``review="normal"`` 表示完全审阅的正常录音，``label`` 为 ``None``；
    ``review="anomaly"`` 表示只含一种已知异常的录音，``label`` 是该
    唯一异常类别。
    """

    room_id: str
    recording_id: str
    review: str
    signal: Signal
    label: str | None = None

    def __post_init__(self):
        require_identifier(self.room_id, '机房编号')
        require_identifier(self.recording_id, '录音编号')
        if self.review not in REVIEW_KINDS:
            raise ValueError(f'留验审阅类型须为 {REVIEW_KINDS} 之一')
        if not isinstance(self.signal, Signal):
            raise ValueError('留验录音须为 Signal')
        if self.review == ANOMALY:
            if not isinstance(self.label, str) or not self.label.strip():
                raise ValueError('异常留验录音必须给出唯一已知异常类别')
            if self.label.strip() in {'quiet', 'unknown'}:
                raise ValueError('非法异常类别')
        elif self.label is not None:
            raise ValueError('正常留验录音不得携带异常类别')


@dataclass(frozen=True)
class ThresholdCandidate:
    """一组候选门槛：最近原型距离上限与最近/次近距离差下限。"""

    distance_limit: float
    margin: float

    def __post_init__(self):
        for name, value in (('distance_limit', self.distance_limit), ('margin', self.margin)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f'候选门槛 {name} 须为数值')
            if not isfinite(value):
                raise ValueError(f'候选门槛 {name} 须为有限数')
        if self.distance_limit <= 0:
            raise ValueError('候选门槛 distance_limit 须为正数')
        if self.margin < 0:
            raise ValueError('候选门槛 margin 须为非负数（0 表示不设间距下限）')
        object.__setattr__(self, 'distance_limit', float(self.distance_limit))
        object.__setattr__(self, 'margin', float(self.margin))

    @property
    def limit_fraction(self):
        return as_fraction(self.distance_limit)

    @property
    def margin_fraction(self):
        return as_fraction(self.margin)

    def key(self):
        """确定性排序键（十进制精确语义）。"""
        return self.limit_fraction, self.margin_fraction


@dataclass(frozen=True)
class RoomLimit:
    """发布方对单个留验机房的验收上下限。"""

    room_id: str
    max_false_alarm_rate: float
    min_hit_rate: float

    def __post_init__(self):
        require_identifier(self.room_id, '机房编号')
        for name, value in (('max_false_alarm_rate', self.max_false_alarm_rate),
                           ('min_hit_rate', self.min_hit_rate)):
            fraction = as_fraction(value)
            if not 0 <= fraction <= 1:
                raise ValueError(f'{name} 须位于 [0, 1]')
            # 以十进制精确语义保存为 float（JSON 清单中的 0.25 等），
            # 比较时再经 as_fraction 的最短十进制表示还原为精确分数。
            object.__setattr__(self, name, float(fraction))

    @property
    def max_far_fraction(self):
        return as_fraction(self.max_false_alarm_rate)

    @property
    def min_hit_fraction(self):
        return as_fraction(self.min_hit_rate)


@dataclass(frozen=True)
class AcceptanceSpec:
    """一次多机房验收的完整输入包。"""

    training: tuple[RoomTrainingClip, ...]
    holdout: tuple[HoldoutRecording, ...]
    limits: tuple[RoomLimit, ...]
    candidates: tuple[ThresholdCandidate, ...]
    grid: Grid = Grid()
    energy_floor: float = 0.025
    name: str = 'multi-room-acceptance'

    def __post_init__(self):
        if not self.training:
            raise ValueError('训练材料不能为空')
        if not self.holdout:
            raise ValueError('留验录音不能为空')
        if not self.limits:
            raise ValueError('每个留验机房都须给出误报率上限与命中率下限')
        if not self.candidates:
            raise ValueError('发布方须给出有限组候选门槛')
        if not isinstance(self.grid, Grid):
            raise ValueError('grid 须为 Grid')
        if not (isinstance(self.energy_floor, (int, float))
                and isfinite(self.energy_floor) and self.energy_floor > 0):
            raise ValueError('energy_floor 须为正有限数')
        _assert_unique_keys(self.training, '训练录音')
        _assert_unique_keys(self.holdout, '留验录音')
        room_limits = {limit.room_id for limit in self.limits}
        holdout_rooms = {rec.room_id for rec in self.holdout}
        if room_limits != holdout_rooms:
            missing = sorted(holdout_rooms - room_limits)
            extra = sorted(room_limits - holdout_rooms)
            raise ValueError(f'机房验收上下限与留验机房不一致：缺少 {missing}，多余 {extra}')
        candidate_keys = [candidate.key() for candidate in self.candidates]
        if len(set(candidate_keys)) != len(candidate_keys):
            raise ValueError('候选门槛不得重复')

    @property
    def training_rooms(self):
        return tuple(sorted({clip.room_id for clip in self.training}))

    @property
    def holdout_rooms(self):
        return tuple(sorted({rec.room_id for rec in self.holdout}))

    def limit_for(self, room_id):
        for limit in self.limits:
            if limit.room_id == room_id:
                return limit
        raise KeyError(room_id)


def _assert_unique_keys(recordings, label):
    seen = set()
    for recording in recordings:
        key = (recording.room_id, recording.recording_id)
        if key in seen:
            raise ValueError(f'{label}存在重复的机房/录音编号：{key}')
        seen.add(key)


def duplicate_training_room(training, room_id, extra_copies=1, *, copy_id_prefix='dup'):
    """把指定训练机房的整套录音各补录相同份数。

    补录与原录音共享同一份采样内容（信号对象相同，特征观测逐帧一致），
    但每条补录获得独立录音编号；机房编号保持不变。返回包含原始录音与
    补录录音的新训练元组。``extra_copies`` 为每条原始录音额外补录的份数。
    """
    if not isinstance(extra_copies, int) or isinstance(extra_copies, bool) or extra_copies < 1:
        raise ValueError('补录份数须为正整数')
    room_clips = [clip for clip in training if clip.room_id == room_id]
    if not room_clips:
        raise ValueError(f'训练材料中没有机房 {room_id}')
    existing = {(clip.room_id, clip.recording_id) for clip in training}
    augmented = list(training)
    for copy_index in range(1, extra_copies + 1):
        for clip in room_clips:
            recording_id = f'{clip.recording_id}~{copy_id_prefix}{copy_index}'
            key = (room_id, recording_id)
            if key in existing:
                raise ValueError(f'补录录音编号冲突：{key}')
            existing.add(key)
            augmented.append(RoomTrainingClip(
                room_id=clip.room_id,
                recording_id=recording_id,
                label=clip.label,
                signal=clip.signal,
            ))
    return tuple(augmented)


def _read_wav(path):
    with open(path, 'rb') as stream:
        return read_wave(stream)


def load_manifest(path):
    """从清单 JSON 加载 :class:`AcceptanceSpec` 并解码全部 WAV。"""
    manifest_path = Path(path)
    with open(manifest_path, 'r', encoding='utf-8') as stream:
        data = json_load(stream)
    root = manifest_path.resolve().parent

    def resolve(relative):
        audio = Path(relative)
        return audio if audio.is_absolute() else root / audio

    grid_data = data.get('grid') or {}
    grid = Grid(window_ms=grid_data.get('window_ms', 64),
                hop_ms=grid_data.get('hop_ms', 32)) if grid_data else Grid()

    training = tuple(
        RoomTrainingClip(
            room_id=str(item['room_id']),
            recording_id=str(item['recording_id']),
            label=str(item['label']),
            signal=_read_wav(resolve(item['wav'])),
        )
        for item in data.get('training', ())
    )
    holdout = []
    for item in data.get('holdout', ()):
        review = str(item.get('review', ANOMALY if item.get('label') else NORMAL))
        label = item.get('label')
        holdout.append(HoldoutRecording(
            room_id=str(item['room_id']),
            recording_id=str(item['recording_id']),
            review=review,
            signal=_read_wav(resolve(item['wav'])),
            label=str(label) if label is not None else None,
        ))
    limits = tuple(
        RoomLimit(
            room_id=str(room_id),
            max_false_alarm_rate=entry['max_far'],
            min_hit_rate=entry['min_hit'],
        )
        for room_id, entry in data.get('requirements', {}).items()
    )
    candidates = tuple(
        ThresholdCandidate(item['distance_limit'], item['margin'])
        for item in data.get('candidates', ())
    )
    return AcceptanceSpec(
        training=training,
        holdout=tuple(holdout),
        limits=limits,
        candidates=candidates,
        grid=grid,
        energy_floor=float(data.get('energy_floor', 0.025)),
        name=str(data.get('dataset', manifest_path.stem)),
    )


def manifest_example_schema():
    """返回清单字段说明（供文档与自检使用）。"""
    return {
        'schema': SCHEMA,
        'dataset': '名称',
        'energy_floor': 0.025,
        'grid': {'window_ms': 64, 'hop_ms': 32},
        'requirements': {'ROOM-ID': {'max_far': 0.1, 'min_hit': 0.8}},
        'candidates': [{'distance_limit': 0.13, 'margin': 0.02}],
        'training': [{'room_id': 'T1', 'recording_id': 't1-01',
                      'label': 'bearing_alarm', 'wav': 'wav/t1-01.wav'}],
        'holdout': [
            {'room_id': 'H1', 'recording_id': 'h1-normal-01',
             'review': 'normal', 'wav': 'wav/h1-normal-01.wav'},
            {'room_id': 'H1', 'recording_id': 'h1-anom-01',
             'review': 'anomaly', 'label': 'bearing_alarm', 'wav': 'wav/h1-anom-01.wav'},
        ],
    }

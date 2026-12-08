"""机房均衡的类别原型与特征权重训练。

语义（面向多机房共用模型的验收要求）：

* 每个类别原型同等代表**有该类训练录音的各个机房**：先在机房内对该机房
  该类的全部有声训练帧求均值，再对各机房均值等权平均。
* 公开特征权重仍由训练观测相对**本类原型**的散布决定，沿用原有
  ``1 / (0.0125 + 维度散布)`` 后归一化的有界权重形式；散布做两级等权
  聚合——同一类别内各参与机房贡献相等，各个类别对特征可靠性的贡献相等。
* 沿用原有声学观测（:class:`~reedcall_acoustics.analysis_grid.Grid`
  提取的同一 7 维向量）、加权 RMS 原型距离和 :func:`~reedcall_acoustics.detection.detect`
  成段事件口径，不改变距离与事件组装代码。

数值性质：``statistics.mean`` 以精确分数求和后再转浮点，因此把同一机房
整套录音按相同份数补录（采样内容相同、录音编号独立、机房编号不变）时，
机房内观测多重集只是原样重复，原型坐标与权重逐项**位级一致**，远优于
十亿分之一（1e-9）的偏差要求。
"""

from dataclasses import dataclass
from math import isfinite
from statistics import mean

from .centers import Prototype
from .prototype_model import Model


def group_room_observations(clips, grid, minimum_energy):
    """按 ``类别 -> 机房 -> 有声帧特征向量列表`` 组织训练观测。"""
    grouped = {}
    for clip in clips:
        active = [obs.vector for obs in grid.extract(clip.signal)
                  if obs.energy >= minimum_energy]
        if not active:
            raise ValueError(
                f'标注类别缺少有声帧：{clip.label} 机房={clip.room_id} '
                f'录音={clip.recording_id}')
        by_room = grouped.setdefault(clip.label, {})
        by_room.setdefault(clip.room_id, []).extend(active)
    if len(grouped) < 2:
        raise ValueError('训练至少需要两个有声类别')
    return grouped


def room_order(grouped):
    """返回 ``{类别: 排序后的参与机房元组}``。"""
    return {label: tuple(sorted(rooms)) for label, rooms in sorted(grouped.items())}


def room_balanced_prototypes(grouped):
    """机房等权的类别原型。

    返回与原 :func:`~reedcall_acoustics.centers.centers` 相同的
    :class:`~reedcall_acoustics.centers.Prototype` 元组（按类别名排序），
    因而可直接交给原有分类与检测入口。``samples`` 仍记该类全部有声帧数。
    """
    prototypes = []
    for label in sorted(grouped):
        room_means = []
        total_rows = 0
        for room_id in sorted(grouped[label]):
            rows = grouped[label][room_id]
            total_rows += len(rows)
            room_means.append(tuple(mean(column) for column in zip(*rows, strict=True)))
        vector = tuple(mean(column) for column in zip(*room_means, strict=True))
        prototypes.append(Prototype(label, vector, total_rows))
    return tuple(prototypes)


def room_balanced_weights(grouped, prototypes):
    """两级等权散布导出的有界维度权重（和为 1）。"""
    dimension = len(prototypes[0].vector)
    class_scatters = []
    for proto in prototypes:
        room_scatters = []
        for room_id in sorted(grouped[proto.label]):
            rows = grouped[proto.label][room_id]
            squared = [[] for _ in range(dimension)]
            for row in rows:
                for index, (value, center) in enumerate(zip(row, proto.vector, strict=True)):
                    squared[index].append((value - center) ** 2)
            # 同一类别内每个参与机房对散布的贡献相等
            room_scatters.append(tuple(mean(column) for column in squared))
        class_scatters.append(tuple(
            mean(column) for column in zip(*room_scatters, strict=True)))
    # 各个类别对特征可靠性的贡献相等
    scatter = tuple(mean(column) for column in zip(*class_scatters, strict=True))
    inverse = [1.0 / (0.0125 + variance) for variance in scatter]
    total = sum(inverse)
    return tuple(weight / total for weight in inverse)


def train_multi_room(clips, *, grid=None, energy_floor=0.025,
                     distance_limit=0.13, margin=0.02):
    """用机房均衡语义训练并冻结一个可直接进入原检测入口的 :class:`Model`。"""
    from .analysis_grid import Grid
    if grid is None:
        grid = Grid()
    if not (isfinite(energy_floor) and energy_floor > 0):
        raise ValueError('energy_floor 须为正有限数')
    if not (isfinite(distance_limit) and distance_limit > 0):
        raise ValueError('distance_limit 须为正有限数')
    if not (isfinite(margin) and margin >= 0):
        raise ValueError('margin 须为非负有限数')
    grouped = group_room_observations(clips, grid, energy_floor)
    prototypes = room_balanced_prototypes(grouped)
    weights = room_balanced_weights(grouped, prototypes)
    return Model(grid, prototypes, weights, energy_floor, distance_limit, margin)


def public_outputs(model):
    """提取对外公开的类别原型坐标与特征权重。"""
    return (
        tuple((proto.label, tuple(proto.vector)) for proto in model.prototypes),
        tuple(model.weights),
    )


def max_abs_delta(left, right):
    """比较两份同构公开输出，返回原型坐标与权重的最大绝对偏差及明细。"""
    (left_protos, left_weights), (right_protos, right_weights) = left, right
    left_map = {label: vector for label, vector in left_protos}
    right_map = {label: vector for label, vector in right_protos}
    if set(left_map) != set(right_map):
        raise ValueError('两次训练的类别集合不一致')
    prototype_deltas = []
    max_proto = 0.0
    for label in sorted(left_map):
        for dimension, (a, b) in enumerate(zip(left_map[label], right_map[label], strict=True)):
            delta = abs(a - b)
            prototype_deltas.append((label, dimension, delta))
            if delta > max_proto:
                max_proto = delta
    weight_deltas = [abs(a - b) for a, b in zip(left_weights, right_weights, strict=True)]
    max_weight = max(weight_deltas, default=0.0)
    return max(max_proto, max_weight), max_proto, max_weight, tuple(prototype_deltas), tuple(weight_deltas)


@dataclass(frozen=True)
class InvarianceCheck:
    """补录不变性核验结果。"""

    max_absolute_deviation: float
    max_prototype_delta: float
    max_weight_delta: float
    tolerance: float
    within_tolerance: bool
    prototype_deltas: tuple
    weight_deltas: tuple
    event_signatures_identical: bool | None
    event_differences: tuple

    def to_dict(self):
        return {
            'max_absolute_deviation': self.max_absolute_deviation,
            'max_prototype_coordinate_delta': self.max_prototype_delta,
            'max_feature_weight_delta': self.max_weight_delta,
            'tolerance': self.tolerance,
            'within_tolerance': self.within_tolerance,
            'prototype_deltas': [
                {'label': label, 'dimension': dim, 'abs_delta': delta}
                for label, dim, delta in self.prototype_deltas
            ],
            'weight_deltas': list(self.weight_deltas),
            'event_signatures_identical': self.event_signatures_identical,
            'event_differences': [
                {'room_id': room, 'recording_id': rec, 'before': before, 'after': after}
                for room, rec, before, after in self.event_differences
            ],
        }


def event_signature(signal, model):
    """经原有 detect 入口得到的事件类别与秒边界签名（含样点边界还原）。"""
    from .detection import detect
    events = detect(signal, model)
    return tuple((event.label, event.start, event.end,
                  round(event.start * signal.rate), round(event.end * signal.rate))
                 for event in events)


def check_duplication_invariance(original_clips, augmented_clips, *,
                                  holdout=(), threshold=None, margin=None,
                                  grid=None, energy_floor=0.025,
                                  tolerance=1e-9):
    """核验整套录音同份数补录后公开输出与留验事件的不变性。

    若提供 ``holdout``（:class:`~reedcall_acoustics.room_dataset.HoldoutRecording`
    序列）且给出 ``threshold/margin``，则用同一组候选门槛分别训练两份模型，
    对同一批留验录音走原有 ``detect`` 入口，逐录音比较事件类别、样点边界。
    """
    from .analysis_grid import Grid
    grid = grid or Grid()
    if threshold is None:
        threshold = 0.13
    if margin is None:
        margin = 0.02
    model_before = train_multi_room(
        original_clips, grid=grid, energy_floor=energy_floor,
        distance_limit=threshold, margin=margin)
    model_after = train_multi_room(
        augmented_clips, grid=grid, energy_floor=energy_floor,
        distance_limit=threshold, margin=margin)
    overall, max_proto, max_weight, proto_deltas, weight_deltas = max_abs_delta(
        public_outputs(model_before), public_outputs(model_after))

    event_differences = []
    signatures_identical = None
    if holdout:
        signatures_identical = True
        for recording in holdout:
            before = event_signature(recording.signal, model_before)
            after = event_signature(recording.signal, model_after)
            if before != after:
                signatures_identical = False
                event_differences.append((recording.room_id, recording.recording_id,
                                          list(before), list(after)))
    within = overall <= tolerance and (signatures_identical is not False)
    return InvarianceCheck(
        max_absolute_deviation=overall,
        max_prototype_delta=max_proto,
        max_weight_delta=max_weight,
        tolerance=tolerance,
        within_tolerance=within,
        prototype_deltas=proto_deltas,
        weight_deltas=weight_deltas,
        event_signatures_identical=signatures_identical,
        event_differences=tuple(event_differences),
    )

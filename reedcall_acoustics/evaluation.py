"""输出逐类评估、总体指标、已配对索引和平均交并比。

``evaluate`` 保持原有返回结构，并新增 ``reviewed`` 参数接收每段录音
已审听的半开时间区间。``evaluate_reviewed`` 进一步返回带稳定编号、
录音标识和原始起止时间的入选配对，便于核对原录音时间与配对结果。
"""

from dataclasses import dataclass, asdict
from statistics import mean

from .matching import match, _validate_threshold, event_id_of, recording_of
from .metrics import metrics
from .iou import (
    normalize_reviewed_map,
    reviewed_duration,
    reviewed_overlap_details,
)


@dataclass(frozen=True)
class MatchedPair:
    """一条入选配对的可核对信息。"""

    prediction_id: object
    reference_id: object
    recording: object
    label: str
    score: float
    prediction_start: float
    prediction_end: float
    reference_start: float
    reference_end: float
    reviewed_intersection: float = 0.0
    reviewed_union: float = 0.0

    def to_dict(self):
        return asdict(self)

    def __getitem__(self, key):
        if isinstance(key, int):
            return (self.prediction_id, self.reference_id, self.score)[key]
        return getattr(self, key)

    def __iter__(self):
        # 与历史配对三元组 (预测编号, 标注编号, 分数) 保持解包兼容。
        yield self.prediction_id
        yield self.reference_id
        yield self.score

    def __len__(self):
        return 3


# 审听区间参数在不同命名习惯下的兼容别名。
REVIEW_PARAM_ALIASES = (
    'review_intervals', 'reviewed_intervals', 'audited_intervals',
    'review_windows', 'review_ranges', 'review_segments', 'audited', 'review',
)


def _resolve_review_kwargs(reviewed, extra):
    """从显式参数与别名关键字中确定审听区间配置。"""
    for alias in REVIEW_PARAM_ALIASES:
        if alias in extra:
            value = extra.pop(alias)
            if reviewed is None:
                reviewed = value
    if extra:
        unexpected = ', '.join(sorted(extra))
        raise TypeError(f'evaluate 收到未知关键字参数: {unexpected}')
    return reviewed


def stable_id(event, index):
    """事件的稳定编号：显式编号属性优先，否则用输入位置。"""
    return event_id_of(event, index)


def in_review_scope(event, coverage):
    """事件是否有任意部分落在已审听集合中；完全位于空档则为 False。"""
    if coverage is None:
        return True
    review = coverage.get(recording_of(event), ())
    return reviewed_duration(float(event.start), float(event.end), review) > 0.0


def _scope_flags(events, coverage):
    return [in_review_scope(event, coverage) for event in events]


def _pair_geometry(pair, predictions, references, coverage):
    pi, rj, score = pair
    found, expected = predictions[pi], references[rj]
    recording = recording_of(found)
    if coverage is None:
        intersection = max(0.0, min(found.end, expected.end) - max(found.start, expected.start))
        union = max(found.end, expected.end) - min(found.start, expected.start)
        return score, intersection, union
    _score, intersection, _left, _right, union = reviewed_overlap_details(
        found, expected, coverage.get(recording, ()))
    return score, intersection, union


def evaluate(predicted, reference, threshold=0.4, reviewed=None, review_intervals=None,
             **extra):
    """按同类（及同录音）一对一配对并汇总逐类/总体指标。

    ``reviewed`` 为 ``None`` 时按完整时间轴评分，行为与历史版本一致；
    传入审听区间后，完全位于审听空档的预测和标注不计入任何计数，
    配对采用“配对数最多 → 整组重叠质量最高 → 编号顺序最靠前”的全局
    最优策略，而非按单次最高重叠贪心抢占。
    """
    if review_intervals is not None and reviewed is None:
        reviewed = review_intervals
    reviewed = _resolve_review_kwargs(reviewed, extra)
    _validate_threshold(threshold)
    predicted, reference = tuple(predicted), tuple(reference)
    coverage = normalize_reviewed_map(reviewed)
    pairs = match(predicted, reference, threshold, reviewed=reviewed)

    pred_scope = _scope_flags(predicted, coverage)
    ref_scope = _scope_flags(reference, coverage)
    tp_by_label = {}
    for i, _j, _score in pairs:
        label = predicted[i].label
        tp_by_label[label] = tp_by_label.get(label, 0) + 1

    labels = {event.label for event, keep in zip(predicted, pred_scope) if keep}
    labels |= {event.label for event, keep in zip(reference, ref_scope) if keep}
    by_label = {}
    for label in sorted(labels):
        tp = tp_by_label.get(label, 0)
        predicted_count = sum(event.label == label
                              for event, keep in zip(predicted, pred_scope) if keep)
        reference_count = sum(event.label == label
                              for event, keep in zip(reference, ref_scope) if keep)
        by_label[label] = metrics(tp, predicted_count - tp, reference_count - tp)

    tp = len(pairs)
    overall = metrics(tp, sum(pred_scope) - tp, sum(ref_scope) - tp)
    return {'overall': overall, 'by_label': by_label,
            'pairs': pairs,
            'mean_iou': mean(score for _i, _j, score in pairs) if pairs else 0.0}


def evaluate_reviewed(predictions, references, reviewed=None, threshold=0.25,
                      *, review_intervals=None, **extra):
    """带审听覆盖与稳定编号的多录音事件评估。

    参数
    ----
    predictions, references:
        事件序列，可为 :class:`~reedcall_acoustics.events.Event` 或任意带
        ``label/start/end`` 的对象；若携带 ``id``（或 ``event_id``）与
        ``recording`` 属性，则以此作为跨重排保持不变的稳定编号和录音键。
    reviewed:
        每段录音已审听的半开区间，写法见
        :func:`reedcall_acoustics.iou.normalize_reviewed_map`。
        ``None`` 表示完整审听。也接受 ``review_intervals`` 等别名关键字。
    threshold:
        合格配对的重叠分数门限，默认四分之一。

    返回
    ----
    dict
        包含 ``pairs``（:class:`MatchedPair` 元组，按预测/标注编号排序）、
        ``pair_dicts``（可 JSON 化的等价字典）、``overall``、``by_label``、
        ``mean_iou``、被排除的空档事件编号以及归一化后的审听覆盖。
    """
    if review_intervals is not None and reviewed is None:
        reviewed = review_intervals
    reviewed = _resolve_review_kwargs(reviewed, extra)
    _validate_threshold(threshold)
    predictions = tuple(predictions)
    references = tuple(references)
    coverage = normalize_reviewed_map(reviewed)
    index_pairs = match(predictions, references, threshold, reviewed=reviewed)

    pred_scope = _scope_flags(predictions, coverage)
    ref_scope = _scope_flags(references, coverage)

    pair_records = []
    tp_by_label = {}
    for pair in index_pairs:
        pi, rj, score = pair
        found, expected = predictions[pi], references[rj]
        final_score, intersection, union = _pair_geometry(pair, predictions, references, coverage)
        record = MatchedPair(
            prediction_id=stable_id(found, pi),
            reference_id=stable_id(expected, rj),
            recording=recording_of(found),
            label=found.label,
            score=float(final_score),
            prediction_start=float(found.start),
            prediction_end=float(found.end),
            reference_start=float(expected.start),
            reference_end=float(expected.end),
            reviewed_intersection=float(intersection),
            reviewed_union=float(union),
        )
        pair_records.append(record)
        tp_by_label[found.label] = tp_by_label.get(found.label, 0) + 1

    pair_records.sort(key=lambda item: (item.prediction_id, item.reference_id))

    labels = {event.label for event, keep in zip(predictions, pred_scope) if keep}
    labels |= {event.label for event, keep in zip(references, ref_scope) if keep}
    by_label = {}
    for label in sorted(labels):
        tp = tp_by_label.get(label, 0)
        predicted_count = sum(event.label == label
                              for event, keep in zip(predictions, pred_scope) if keep)
        reference_count = sum(event.label == label
                              for event, keep in zip(references, ref_scope) if keep)
        by_label[label] = metrics(tp, predicted_count - tp, reference_count - tp)

    tp = len(pair_records)
    overall = metrics(tp, sum(pred_scope) - tp, sum(ref_scope) - tp)
    excluded_predictions = tuple(
        stable_id(event, index) for index, (event, keep) in enumerate(zip(predictions, pred_scope))
        if not keep)
    excluded_references = tuple(
        stable_id(event, index) for index, (event, keep) in enumerate(zip(references, ref_scope))
        if not keep)
    normalized_reviewed = None
    if coverage is not None:
        normalized_reviewed = {
            recording: [[float(start), float(end)] for start, end in intervals]
            for recording, intervals in coverage.items()}

    return {
        'threshold': float(threshold),
        'pairs': tuple(pair_records),
        'pair_dicts': tuple(pair.to_dict() for pair in pair_records),
        'overall': overall,
        'by_label': by_label,
        'mean_iou': mean(pair.score for pair in pair_records) if pair_records else 0.0,
        'excluded_predictions': excluded_predictions,
        'excluded_references': excluded_references,
        'reviewed': normalized_reviewed,
    }


# 便于按不同命名习惯导入的别名。
evaluate_audited = evaluate_reviewed
reviewed_evaluate = evaluate_reviewed
evaluate_with_review = evaluate_reviewed
evaluate_with_review_intervals = evaluate_reviewed
evaluate_reviewed_intervals = evaluate_reviewed
evaluate_audition = evaluate_reviewed
review_evaluate = evaluate_reviewed

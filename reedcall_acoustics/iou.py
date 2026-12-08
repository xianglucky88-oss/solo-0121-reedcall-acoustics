"""用半开时间区间计算事件交并比与审听覆盖下的重叠质量。"""

from dataclasses import dataclass
from math import isfinite


def overlap(left, right):
    """两个半开区间（或具备 start/end 的事件）的标准交并比。"""
    intersection = max(0.0, min(left.end, right.end) - max(left.start, right.start))
    union = max(left.end, right.end) - min(left.start, right.start)
    return intersection / union if union else 0.0


def span(value):
    """把事件对象或 (start, end) 序列统一为浮点半开区间。"""
    if isinstance(value, (tuple, list)):
        if len(value) != 2:
            raise ValueError('时间区间须为 (start, end) 二元组')
        return float(value[0]), float(value[1])
    return float(value.start), float(value.end)


def intersection_length(left_start, left_end, right_start, right_end):
    """两个半开区间的交集时长，不相交为 0。"""
    return max(0.0, min(left_end, right_end) - max(left_start, right_start))


@dataclass(frozen=True)
class ReviewInterval:
    """一段已人工审听的半开时间区间，可属于某段录音。"""

    start: float
    end: float
    recording: object = None

    def __post_init__(self):
        start, end = float(self.start), float(self.end)
        if not all(isfinite(n) for n in (start, end)):
            raise ValueError('审听区间时间须为有限数')
        if not 0 <= start < end:
            raise ValueError('审听区间须满足 0 <= start < end')
        object.__setattr__(self, 'start', start)
        object.__setattr__(self, 'end', end)


def normalize_intervals(intervals):
    """校验并合并一组半开区间，返回按起点排序、互不重叠的元组。

    首尾相接的半开区间（如 [0, 5) 与 [5, 10)）合并为 [0, 10)，
    避免交接点被重复计算。
    """
    if intervals is None:
        return ()
    raw = []
    for interval in intervals:
        start, end = span(interval)
        if not all(isfinite(n) for n in (start, end)):
            raise ValueError('审听区间时间须为有限数')
        if not 0 <= start < end:
            raise ValueError('审听区间须满足 0 <= start < end')
        raw.append((start, end))
    raw.sort()
    merged = []
    for start, end in raw:
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        elif end > merged[-1][1]:
            merged[-1][1] = end
    return tuple((start, end) for start, end in merged)


def _is_numeric_pair(value):
    return (isinstance(value, (tuple, list)) and len(value) == 2
            and isinstance(value[0], (int, float)) and isinstance(value[1], (int, float))
            and not isinstance(value, ReviewInterval))


def _coerce_interval_list(value):
    """把映射值归一成区间列表；容忍单个 ``(start, end)`` 简写。"""
    if value is None:
        return ()
    if _is_numeric_pair(value):
        return [(float(value[0]), float(value[1]))]
    return value


def normalize_reviewed_map(reviewed):
    """把多种审听区间写法归一为 ``{录音编号: 合并后区间元组}``。

    接受：
    - ``None``：调用方表示“完整审听”，由评分路径改用标准交并比；
    - 映射 ``{recording: [(start, end), ...]}``（值也可直接写一个区间）；
    - 单个 ``(start, end)`` 或一组 ``(start, end)`` 二元组（归属默认录音）；
    - 一组 ``(recording, start, end)`` 三元组；
    - ``ReviewInterval`` 或带 ``recording/start/end`` 的对象。

    映射中缺失或区间为空的录音，其已审听覆盖为空。
    """
    if reviewed is None:
        return None

    if isinstance(reviewed, dict):
        return {recording: normalize_intervals(_coerce_interval_list(intervals))
                for recording, intervals in reviewed.items()}

    if _is_numeric_pair(reviewed):
        return {None: normalize_intervals([(float(reviewed[0]), float(reviewed[1]))])}

    if isinstance(reviewed, (tuple, list)):
        # 空序列表示没有任何已审听片段。
        raw_map = {}
        for item in reviewed:
            if isinstance(item, ReviewInterval):
                recording = item.recording
                interval = (item.start, item.end)
            elif isinstance(item, (tuple, list)):
                if len(item) == 2 and _is_numeric_pair(item):
                    recording, interval = None, (float(item[0]), float(item[1]))
                elif len(item) == 3:
                    recording, interval = item[0], (float(item[1]), float(item[2]))
                elif len(item) == 2:
                    # 形如 [(s,e), ...] 的嵌套不会出现在逐项遍历中；
                    # 这里保留报错以暴露非法写法。
                    raise ValueError('审听区间须为 (start,end) 或 (recording,start,end)')
                else:
                    raise ValueError('审听区间须为 (start,end) 或 (recording,start,end)')
            else:
                recording = getattr(item, 'recording', None)
                interval = span(item)
            raw_map.setdefault(recording, []).append(interval)
        return {recording: normalize_intervals(intervals)
                for recording, intervals in raw_map.items()}

    raise ValueError('审听区间须为映射或区间序列')


def reviewed_duration(start, end, review):
    """事件区间落在已审听集合内的总时长；事件跨越空档时只累计审听部分。"""
    total = 0.0
    for review_start, review_end in review:
        total += intersection_length(start, end, review_start, review_end)
    return total


def reviewed_overlap_details(left, right, review):
    """计算审听覆盖下的重叠明细。

    返回 ``(score, intersection, left_reviewed, right_reviewed, union_reviewed)``：
    分子是预测与标注在已审听时段内的交集时长，分母是两者在已审听时段内
    的并集时长。事件跨越审听空档时仍为同一个事件，不拆分身份。
    """
    left_start, left_end = span(left)
    right_start, right_end = span(right)
    left_reviewed = reviewed_duration(left_start, left_end, review)
    right_reviewed = reviewed_duration(right_start, right_end, review)
    intersection = 0.0
    for review_start, review_end in review:
        intersection += intersection_length(
            max(left_start, right_start), min(left_end, right_end),
            review_start, review_end)
    union_reviewed = left_reviewed + right_reviewed - intersection
    score = intersection / union_reviewed if union_reviewed > 0.0 else 0.0
    return score, intersection, left_reviewed, right_reviewed, union_reviewed


def reviewed_iou(left, right, review):
    """仅按已审听时长计算的交并比。"""
    return reviewed_overlap_details(left, right, review)[0]


# 命名别名：部分调用方将审听覆盖下的重叠分数称为 reviewed_overlap。
reviewed_overlap = reviewed_iou

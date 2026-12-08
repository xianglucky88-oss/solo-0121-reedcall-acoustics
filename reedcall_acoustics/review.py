"""人工审听区间约束下的多录音冷凝风机事件评估。

本模块是审听评分能力的便捷入口，核心实现位于
:mod:`reedcall_acoustics.iou`（审听几何）、
:mod:`reedcall_acoustics.matching`（全局最优一对一配对）和
:mod:`reedcall_acoustics.evaluation`（逐类汇总与可核对结果）。
"""

from .iou import (
    ReviewInterval,
    normalize_intervals,
    normalize_reviewed_map,
    reviewed_duration,
    reviewed_iou,
    reviewed_overlap,
    reviewed_overlap_details,
)
from .matching import match, match_reviewed as match_indexed_reviewed, optimize_group
from .evaluation import (
    MatchedPair,
    evaluate,
    evaluate_reviewed,
    evaluate_audited,
    reviewed_evaluate,
    evaluate_with_review,
    evaluate_with_review_intervals,
)

# 面向“只取配对”调用习惯的别名：返回完整评估字典（含 pairs）。
match_reviewed = evaluate_reviewed
evaluate_audition = evaluate_reviewed

__all__ = [
    'ReviewInterval',
    'MatchedPair',
    'evaluate',
    'evaluate_reviewed',
    'evaluate_audited',
    'reviewed_evaluate',
    'evaluate_with_review',
    'evaluate_with_review_intervals',
    'evaluate_audition',
    'match_reviewed',
    'match_indexed_reviewed',
    'match',
    'optimize_group',
    'normalize_intervals',
    'normalize_reviewed_map',
    'reviewed_duration',
    'reviewed_iou',
    'reviewed_overlap',
    'reviewed_overlap_details',
]

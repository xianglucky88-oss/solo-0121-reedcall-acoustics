"""用相同类别桥接极短的安静缺口。

明确不可用的帧既不参与桥接，也不能被改写为告警类别。
"""

from dataclasses import replace
from .label_runs import runs

def bridge(frames, max_gap):
    """桥接同类别之间的短安静缺口；跨越不可用时段保持分离。"""
    result = list(frames)
    groups = runs(frames)
    for index in range(1, len(groups) - 1):
        label, start, end = groups[index]
        left, _, _ = groups[index - 1]
        right, _, _ = groups[index + 1]
        if (label == 'quiet' and end - start <= max_gap and left == right
                and left not in {'quiet', 'unknown'}
                and all(frame.usable for frame in frames[start:end])):
            result[start:end] = [replace(frame, label=left, reason='bridged')
                                 for frame in frames[start:end]]
    return tuple(result)

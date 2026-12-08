"""用相同类别桥接极短的安静缺口。"""

from dataclasses import replace
from .label_runs import runs

def bridge(frames, max_gap):
    result = list(frames)
    groups = runs(frames)
    for index in range(1, len(groups) - 1):
        label, start, end = groups[index]
        left, _, _ = groups[index - 1]
        right, _, _ = groups[index + 1]
        if label == 'quiet' and end - start <= max_gap and left == right and left not in {'quiet', 'unknown'}:
            result[start:end] = [replace(frame, label=left, reason='bridged') for frame in frames[start:end]]
    return tuple(result)

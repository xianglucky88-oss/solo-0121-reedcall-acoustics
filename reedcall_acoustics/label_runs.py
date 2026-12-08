"""将同类别连续帧折叠为半开索引段。"""

from itertools import groupby

def runs(frames):
    offset = 0
    result = []
    for label, group in groupby(frames, key=lambda item: item.label):
        count = len(tuple(group))
        result.append((label, offset, offset + count))
        offset += count
    return tuple(result)

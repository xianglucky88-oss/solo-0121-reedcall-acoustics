"""以固定窗和步长将音频切成保留位置的分析帧。"""

from dataclasses import dataclass

@dataclass(frozen=True)
class Frame:
    start: int
    values: tuple[float, ...]

def starts_for(sample_count, width, hop):
    if width < 2 or not 1 <= hop <= width:
        raise ValueError('分析窗或帧步长非法')
    return range(0, sample_count - width + 1, hop)


def cut(samples, width, hop):
    return tuple(Frame(start, samples[start:start + width])
                 for start in starts_for(len(samples), width, hop))

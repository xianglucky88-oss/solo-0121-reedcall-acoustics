"""读取每个类别的有声训练向量。"""

from dataclasses import dataclass

@dataclass(frozen=True)
class AnnotatedClip:
    label: str
    signal: object

    def __post_init__(self):
        if not self.label.strip() or self.label in {'quiet', 'unknown'}:
            raise ValueError('非法原型类别')

def group(cases, grid, minimum_energy):
    grouped = {}
    for case in cases:
        active = [obs.vector for obs in grid.extract(case.signal) if obs.energy >= minimum_energy]
        if not active:
            raise ValueError(f'标注类别缺少有声帧：{case.label}')
        grouped.setdefault(case.label, []).extend(active)
    if len(grouped) < 2:
        raise ValueError('训练至少需要两个有声类别')
    return grouped

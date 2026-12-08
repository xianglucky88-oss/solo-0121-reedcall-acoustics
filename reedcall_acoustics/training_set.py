"""读取每个类别的有声训练向量。"""

from dataclasses import dataclass

from .calibration import merge
from .signal import Signal

@dataclass(frozen=True)
class AnnotatedClip:
    label: str
    signal: object
    calibration: object = None

    def __post_init__(self):
        if not self.label.strip() or self.label in {'quiet', 'unknown'}:
            raise ValueError('非法原型类别')
        if self.calibration is not None and not isinstance(self.signal, Signal):
            raise TypeError('训练剪辑信号须为 Signal')
        if self.calibration is not None:
            # 合并失败即表示剪辑与信号携带的校准冲突。
            merge(self.calibration, getattr(self.signal, 'calibration', None))

    def prepared(self):
        """把剪辑自带的校准附加到信号上，保持原有采样索引。"""
        if self.calibration is None:
            return self.signal
        return self.signal.with_calibration(self.calibration)

def group(cases, grid, minimum_energy):
    """收集有声训练向量；明确不可用的帧不参与训练。"""
    grouped = {}
    for case in cases:
        active = [obs.vector for obs in grid.extract(case.prepared())
                  if obs.energy >= minimum_energy]
        if not active:
            raise ValueError(f'标注类别缺少有声帧：{case.label}')
        grouped.setdefault(case.label, []).extend(active)
    if len(grouped) < 2:
        raise ValueError('训练至少需要两个有声类别')
    return grouped

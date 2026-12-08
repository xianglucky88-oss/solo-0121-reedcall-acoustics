"""为每帧生成保留时间坐标的分类记录。"""

from dataclasses import dataclass
from .calibration import overlaps
from .decision import classify
from .noise_floor import estimate

@dataclass(frozen=True)
class LabelFrame:
    start: int
    width: int
    label: str
    confidence: float
    reason: str
    usable: bool = True

def label_frames(signal, model, *, start=0, stop=None):
    """逐帧分类；明确不可用的帧标为 unusable，不参与底噪或桥接。

    ``start``/``stop`` 可限制分析范围（采样索引），帧位置仍对应原始录音。
    """
    observations = model.grid.observations(signal, start, stop)
    _, _, spans = model.grid.physical(signal)
    floor = estimate([obs for obs in observations
                      if not overlaps(obs.start, obs.width, spans)], model.energy_floor)
    labels = []
    for observation in observations:
        if overlaps(observation.start, observation.width, spans):
            labels.append(LabelFrame(observation.start, observation.width, 'unknown', 0.0,
                                     'unavailable', False))
            continue
        decision = classify(observation, model.prototypes, model.weights, floor,
                            model.distance_limit, model.margin)
        labels.append(LabelFrame(observation.start, observation.width, decision.label,
                                 decision.confidence, decision.reason, True))
    return tuple(labels)

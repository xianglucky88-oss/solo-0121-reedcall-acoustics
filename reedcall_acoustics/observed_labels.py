"""为每帧生成保留时间坐标的分类记录。"""

from dataclasses import dataclass
from .decision import classify
from .noise_floor import estimate

@dataclass(frozen=True)
class LabelFrame:
    start: int
    width: int
    label: str
    confidence: float
    reason: str

def label_frames(signal, model):
    observations = model.grid.extract(signal)
    floor = estimate(observations, model.energy_floor)
    labels = []
    for observation in observations:
        decision = classify(observation, model.prototypes, model.weights, floor, model.distance_limit, model.margin)
        labels.append(LabelFrame(observation.start, observation.width, decision.label, decision.confidence, decision.reason))
    return tuple(labels)

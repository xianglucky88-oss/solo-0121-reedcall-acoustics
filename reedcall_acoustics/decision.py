"""区分安静、距离过远、模棱两可和具体类别。"""

from dataclasses import dataclass
from .distance import distance

@dataclass(frozen=True)
class Decision:
    label: str
    confidence: float
    reason: str

def classify(observation, prototypes, weights, energy_floor, limit, margin):
    if observation.energy < energy_floor:
        return Decision('quiet', 0.0, 'below_energy')
    ranks = sorted((distance(observation.vector, proto.vector, weights), proto.label) for proto in prototypes)
    (best, label), (second, _) = ranks[:2]
    if best > limit:
        return Decision('unknown', 0.0, 'distant')
    if second - best < margin:
        return Decision('unknown', 0.0, 'ambiguous')
    return Decision(label, 1 - best / limit, 'prototype')

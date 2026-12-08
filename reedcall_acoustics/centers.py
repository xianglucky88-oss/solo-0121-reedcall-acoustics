"""按类别估计原型中心及观察数量。"""

from dataclasses import dataclass
from statistics import mean

@dataclass(frozen=True)
class Prototype:
    label: str
    vector: tuple
    samples: int

def centers(grouped):
    return tuple(Prototype(label, tuple(mean(col) for col in zip(*rows, strict=True)), len(rows))
                 for label, rows in sorted(grouped.items()))

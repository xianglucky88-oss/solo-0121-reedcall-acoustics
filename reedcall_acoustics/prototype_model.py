"""训练并冻结分析参数、类别原型和拒判配置。"""

from dataclasses import dataclass
from math import isfinite
from .analysis_grid import Grid
from .centers import centers
from .feature_weights import weights
from .training_set import group

@dataclass(frozen=True)
class Model:
    grid: Grid
    prototypes: tuple
    weights: tuple
    energy_floor: float
    distance_limit: float
    margin: float

def train(cases, *, grid=Grid(), energy_floor=0.025, distance_limit=0.13, margin=0.02):
    if not all(isfinite(n) and n > 0 for n in (energy_floor, distance_limit, margin)):
        raise ValueError('训练门限须为正有限数')
    grouped = group(cases, grid, energy_floor)
    prototypes = centers(grouped)
    return Model(grid, prototypes, weights(grouped, prototypes), energy_floor, distance_limit, margin)

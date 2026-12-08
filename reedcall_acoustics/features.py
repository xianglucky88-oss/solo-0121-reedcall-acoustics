"""组合带时间戳的响度和多种音频识别特征。"""

from dataclasses import dataclass
from .crossing import crossing_rate
from .energy import rms
from .filterbank import FREQUENCIES, analyze
from .flatness import flatness
from .spectral_centroid import centroid
from .window import apply

@dataclass(frozen=True)
class Observation:
    start: int
    width: int
    energy: float
    vector: tuple[float, ...]

def observe(frame, rate):
    spectrum, ratios = analyze(apply(frame.values), rate)
    vector = (*ratios, crossing_rate(frame.values), centroid(spectrum, FREQUENCIES), flatness(spectrum))
    return Observation(frame.start, len(frame.values), rms(frame.values), vector)

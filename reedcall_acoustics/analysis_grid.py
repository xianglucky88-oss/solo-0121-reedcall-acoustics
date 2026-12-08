"""按配置统一训练和检测的分析时基。"""

from dataclasses import dataclass
from .features import observe
from .framing import cut, starts_for

@dataclass(frozen=True)
class Grid:
    window_ms: int = 64
    hop_ms: int = 32

    def _sample_dimensions(self, rate):
        return round(rate * self.window_ms / 1000), round(rate * self.hop_ms / 1000)

    def extract(self, signal):
        width, hop = self._sample_dimensions(signal.rate)
        return tuple(observe(frame, signal.rate) for frame in cut(signal.samples, width, hop))

    def covered_samples(self, signal):
        width, hop = self._sample_dimensions(signal.rate)
        starts = starts_for(len(signal.samples), width, hop)
        return starts[-1] + width if starts else 0

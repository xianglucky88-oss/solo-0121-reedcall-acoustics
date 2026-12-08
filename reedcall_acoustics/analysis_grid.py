"""按配置统一训练和检测的分析时基。"""

from dataclasses import dataclass
from .features import observe
from .framing import cut

@dataclass(frozen=True)
class Grid:
    window_ms: int = 64
    hop_ms: int = 32

    def extract(self, signal):
        width = round(signal.rate * self.window_ms / 1000)
        hop = round(signal.rate * self.hop_ms / 1000)
        return tuple(observe(frame, signal.rate) for frame in cut(signal.samples, width, hop))

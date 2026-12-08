"""验证单声道离散信号及采样时基。"""

from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class Signal:
    rate: int
    samples: tuple[float, ...]

    def __post_init__(self):
        if type(self.rate) is not int or self.rate < 2000:
            raise ValueError('采样率须为至少 2000 Hz 的整数')
        if not self.samples or any(not isfinite(x) or abs(x) > 1 for x in self.samples):
            raise ValueError('PCM 需包含有限的归一化样本')

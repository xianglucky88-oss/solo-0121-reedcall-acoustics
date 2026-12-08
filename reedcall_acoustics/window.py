"""使用 Hann 窗减少频域泄漏。"""

from functools import lru_cache
from math import cos, tau

@lru_cache(maxsize=32)
def hann(size):
    if size < 3:
        raise ValueError('Hann 窗至少需要 3 个样本')
    return tuple(0.5 - 0.5 * cos(tau * i / (size - 1)) for i in range(size))

def apply(values):
    return tuple(value * scale for value, scale in zip(values, hann(len(values)), strict=True))

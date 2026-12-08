"""测量一个指定频带中心的归一化频谱功率。"""

from functools import lru_cache
from math import cos, tau

@lru_cache(maxsize=128)
def coefficient(freq, rate):
    if not 0 < freq < rate / 2:
        raise ValueError('检测频率超出 Nyquist')
    return 2 * cos(tau * freq / rate)

def power(values, freq, rate):
    coeff = coefficient(freq, rate)
    before, previous = 0.0, 0.0
    for value in values:
        previous, before = value + coeff * previous - before, previous
    result = previous * previous + before * before - coeff * previous * before
    return max(0.0, result / len(values) ** 2)

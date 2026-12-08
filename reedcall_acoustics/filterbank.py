"""在多个预设区间提取相对频带能量。"""

from .goertzel import power

FREQUENCIES = (250, 375, 500, 625, 750, 875, 1000, 1125, 1250, 1500)
BANDS = ((0, 3), (3, 6), (6, 8), (8, 10))

def analyze(values, rate):
    if rate <= max(FREQUENCIES) * 2:
        raise ValueError('采样率无法覆盖声事件频带')
    spectrum = tuple(power(values, freq, rate) for freq in FREQUENCIES)
    total = sum(spectrum)
    ratios = tuple(sum(spectrum[start:end]) / total if total else 0.0 for start, end in BANDS)
    return spectrum, ratios

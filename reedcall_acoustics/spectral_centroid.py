"""把谱能量的频率质心归一化。"""

def centroid(spectrum, frequencies):
    total = sum(spectrum)
    if total == 0:
        return 0.0
    return sum(power * frequency for power, frequency in zip(spectrum, frequencies, strict=True)) / (total * max(frequencies))

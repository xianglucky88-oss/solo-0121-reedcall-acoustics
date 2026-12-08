"""计算波形的过零频率比例。"""

from statistics import mean

def crossing_rate(values):
    center = mean(values)
    signs = [value > center for value in values if value != center]
    if len(signs) < 2:
        return 0.0
    return sum(a != b for a, b in zip(signs, signs[1:])) / (len(signs) - 1)

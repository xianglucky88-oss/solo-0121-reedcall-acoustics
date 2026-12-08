"""衡量分析频点的一致程度和音调集中度。"""

from math import exp, log
from statistics import mean

def flatness(spectrum):
    average = mean(spectrum)
    if average == 0:
        return 0.0
    relative_floor = average * 1e-9
    return exp(mean(log(max(power, relative_floor)) for power in spectrum)) / average

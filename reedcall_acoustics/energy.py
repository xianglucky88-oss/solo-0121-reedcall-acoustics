"""从去直流后的波形计算帧均方根。"""

from math import sqrt
from statistics import mean

def rms(values):
    center = mean(values)
    return sqrt(mean((value - center) ** 2 for value in values))

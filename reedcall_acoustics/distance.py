"""计算原型和观察特征之间的加权均方根距离。"""

from math import sqrt

def distance(left, right, weights):
    return sqrt(sum(weight * (a - b) ** 2 for a, b, weight in zip(left, right, weights, strict=True)))

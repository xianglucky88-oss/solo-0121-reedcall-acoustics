"""按同类内散布给出有界维度权重。"""

from statistics import mean

def weights(grouped, prototypes):
    dimension = len(prototypes[0].vector)
    sums = [[] for _ in range(dimension)]
    for proto in prototypes:
        for row in grouped[proto.label]:
            for index, (value, center) in enumerate(zip(row, proto.vector, strict=True)):
                sums[index].append((value - center) ** 2)
    inverse = [1 / (0.0125 + mean(column)) for column in sums]
    total = sum(inverse)
    return tuple(weight / total for weight in inverse)

"""按类别和时间重叠做确定性一对一事件匹配。"""

from .iou import overlap

def match(predicted, reference, threshold):
    if not 0 < threshold <= 1:
        raise ValueError('交并比门限须在 (0, 1]')
    candidates = []
    for i, found in enumerate(predicted):
        for j, expected in enumerate(reference):
            if found.label == expected.label:
                score = overlap(found, expected)
                if score >= threshold:
                    candidates.append((-score, i, j))
    used_predictions, used_references, paired = set(), set(), []
    for score, i, j in sorted(candidates):
        if i not in used_predictions and j not in used_references:
            used_predictions.add(i)
            used_references.add(j)
            paired.append((i, j, -score))
    return tuple(paired)

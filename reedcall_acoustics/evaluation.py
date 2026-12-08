"""输出逐类评估、总体指标、已配对索引和平均交并比。"""

from statistics import mean
from .matching import match
from .metrics import metrics

def evaluate(predicted, reference, threshold=0.4):
    predicted, reference = tuple(predicted), tuple(reference)
    pairs = match(predicted, reference, threshold)
    labels = {event.label for event in predicted + reference}
    by_label = {}
    for label in sorted(labels):
        tp = sum(predicted[i].label == label for i, _, _ in pairs)
        by_label[label] = metrics(tp, sum(e.label == label for e in predicted) - tp,
                                  sum(e.label == label for e in reference) - tp)
    tp = len(pairs)
    return {'overall': metrics(tp, len(predicted) - tp, len(reference) - tp), 'by_label': by_label,
            'pairs': pairs, 'mean_iou': mean(score for _, _, score in pairs) if pairs else 0.0}

"""Dependency-free evaluation metrics, with fixed class order."""
from .schema import LABELS

def evaluate(y_true, y_pred, labels=LABELS):
    if not y_true or len(y_true) != len(y_pred) or len(set(labels)) != len(labels):
        raise ValueError("invalid predictions or class list")
    index = {k: i for i, k in enumerate(labels)}
    matrix = [[0] * len(labels) for _ in labels]
    for actual, predicted in zip(y_true, y_pred):
        if actual not in index or predicted not in index:
            raise ValueError("unknown class in evaluation")
        matrix[index[actual]][index[predicted]] += 1
    per_class = {}
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted_count = sum(row[i] for row in matrix)
        p = tp / predicted_count if predicted_count else 0.0
        r = tp / support if support else 0.0
        f1 = 2*p*r/(p+r) if p+r else 0.0
        per_class[label] = {"precision": p, "recall": r, "f1": f1, "support": support}
    return {
        "accuracy": sum(matrix[i][i] for i in range(len(labels))) / len(y_true),
        "macro_f1": sum(x["f1"] for x in per_class.values()) / len(labels),
        "balanced_accuracy": sum(x["recall"] for x in per_class.values()) / len(labels),
        "weighted_f1": sum(x["f1"] * x["support"] for x in per_class.values()) / len(y_true),
        "class_order": list(labels), "confusion_matrix": matrix, "per_class": per_class,
    }

"""Confusion counts. An uncertain verdict is not a correct decision."""

from __future__ import annotations


def confusion(rows: list[dict]) -> dict:
    tp = tn = fp = fn = uncertain = errors = 0
    for row in rows:
        label = row.get("label")
        verdict = row.get("verdict")
        if row.get("error") and verdict is None:
            errors += 1
            continue
        if verdict is True and label is True:
            tp += 1
        elif verdict is False and label is False:
            tn += 1
        elif verdict is True and label is False:
            fp += 1
        elif verdict is False and label is True:
            fn += 1
        else:
            uncertain += 1
    decided = tp + tn + fp + fn
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = None
    if precision is not None and recall is not None and precision + recall:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "examples": len(rows),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "uncertain": uncertain,
        "errors": errors,
        "accuracy_on_decisions": round((tp + tn) / decided, 4) if decided else None,
        "accuracy_counting_uncertain_wrong": round((tp + tn) / len(rows), 4) if rows else None,
        "precision": None if precision is None else round(precision, 4),
        "recall": None if recall is None else round(recall, 4),
        "f1": None if f1 is None else round(f1, 4),
    }

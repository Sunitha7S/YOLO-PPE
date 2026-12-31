"""Detection metrics computed from plain boxes, no framework needed.

A box is (class_id, x1, y1, x2, y2) in pixels or normalised units, as
long as predictions and ground truth use the same units. Predictions
carry a confidence score. Matching is greedy by confidence, the usual
way: highest confidence first, each ground-truth box matched once.
"""
from __future__ import annotations


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _average_precision(recalls, precisions) -> float:
    """Area under the precision-recall curve, precision made monotonic
    from the right (the standard interpolated AP)."""
    if not recalls:
        return 0.0
    mrec = [0.0] + list(recalls) + [1.0]
    mpre = [0.0] + list(precisions) + [0.0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    return sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]
               for i in range(len(mrec) - 1))


def evaluate(predictions, ground_truth, num_classes: int,
             iou_threshold: float = 0.5, confidence: float = 0.25) -> dict:
    """predictions: list per image of (class_id, score, x1,y1,x2,y2).
    ground_truth: list per image of (class_id, x1,y1,x2,y2).
    Returns per-class precision/recall/AP and mean AP at the IoU used."""
    per_class = {}
    for class_id in range(num_classes):
        gt_total = sum(1 for img in ground_truth for box in img if box[0] == class_id)
        preds = []
        for img_idx, img in enumerate(predictions):
            for box in img:
                if box[0] == class_id:
                    preds.append((box[1], img_idx, box[2:]))
        preds.sort(key=lambda p: -p[0])
        matched = [set() for _ in ground_truth]
        tp, fp = [], []
        for score, img_idx, box in preds:
            best_iou, best_j = 0.0, None
            for j, gt in enumerate(ground_truth[img_idx]):
                if gt[0] != class_id or j in matched[img_idx]:
                    continue
                value = iou(box, gt[1:])
                if value > best_iou:
                    best_iou, best_j = value, j
            if best_j is not None and best_iou >= iou_threshold:
                matched[img_idx].add(best_j)
                tp.append(1); fp.append(0)
            else:
                tp.append(0); fp.append(1)
        recalls, precisions = [], []
        run_tp = run_fp = 0
        for t, f in zip(tp, fp):
            run_tp += t; run_fp += f
            recalls.append(run_tp / gt_total if gt_total else 0.0)
            precisions.append(run_tp / (run_tp + run_fp))
        # Precision/recall at the working confidence threshold.
        kept = [(t, f) for (score, _, _), t, f in zip(preds, tp, fp)
                if score >= confidence]
        k_tp = sum(t for t, _ in kept); k_fp = sum(f for _, f in kept)
        per_class[class_id] = {
            "ground_truth": gt_total,
            "predictions": len(preds),
            "precision": k_tp / (k_tp + k_fp) if (k_tp + k_fp) else 0.0,
            "recall": k_tp / gt_total if gt_total else 0.0,
            "ap": _average_precision(recalls, precisions) if gt_total else None,
        }
    aps = [c["ap"] for c in per_class.values() if c["ap"] is not None]
    return {"per_class": per_class,
            "map": sum(aps) / len(aps) if aps else 0.0,
            "iou_threshold": iou_threshold, "confidence": confidence}

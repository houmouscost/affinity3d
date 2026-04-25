"""
Evaluation metrics for 3D segmentation.

Dice coefficient, instance F1, IoU — matching CellSeg3D's evaluation protocol.
"""

import torch
import numpy as np
from scipy.optimize import linear_sum_assignment


def dice_coefficient(pred, target, threshold=0.5):
    """
    Compute Dice-Sørensen coefficient.

    Args:
        pred: (D, H, W) predicted probabilities
        target: (D, H, W) binary ground truth
        threshold: binarization threshold
    Returns:
        dice: float
    """
    pred_binary = (pred > threshold).astype(np.float32)
    target_binary = target.astype(np.float32)

    intersection = (pred_binary * target_binary).sum()
    return (2.0 * intersection) / (pred_binary.sum() + target_binary.sum() + 1e-8)


def iou_score(pred_mask, target_mask):
    """
    Compute Intersection over Union between two binary masks.

    Args:
        pred_mask, target_mask: binary numpy arrays of same shape
    Returns:
        iou: float
    """
    intersection = (pred_mask & target_mask).sum()
    union = (pred_mask | target_mask).sum()
    return intersection / (union + 1e-8)


def match_instances(pred_labels, gt_labels, iou_threshold=0.5):
    """
    Match predicted instance labels to ground truth using Hungarian matching.

    Computes F1 score at given IoU threshold, matching CellSeg3D's protocol.

    Args:
        pred_labels: (D, H, W) integer instance labels from prediction
        gt_labels: (D, H, W) integer instance labels from ground truth
        iou_threshold: minimum IoU for a match

    Returns:
        dict with tp, fp, fn, precision, recall, f1
    """
    pred_ids = set(np.unique(pred_labels)) - {0}
    gt_ids = set(np.unique(gt_labels)) - {0}

    if len(pred_ids) == 0 and len(gt_ids) == 0:
        return {'tp': 0, 'fp': 0, 'fn': 0, 'precision': 1.0, 'recall': 1.0, 'f1': 1.0}
    if len(pred_ids) == 0:
        return {'tp': 0, 'fp': 0, 'fn': len(gt_ids), 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
    if len(gt_ids) == 0:
        return {'tp': 0, 'fp': len(pred_ids), 'fn': 0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

    # Compute IoU matrix
    pred_list = sorted(pred_ids)
    gt_list = sorted(gt_ids)

    iou_matrix = np.zeros((len(pred_list), len(gt_list)))
    for i, pid in enumerate(pred_list):
        pred_mask = (pred_labels == pid)
        for j, gid in enumerate(gt_list):
            gt_mask = (gt_labels == gid)
            iou_matrix[i, j] = iou_score(pred_mask, gt_mask)

    # Hungarian matching
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)

    tp = 0
    for r, c in zip(row_ind, col_ind):
        if iou_matrix[r, c] >= iou_threshold:
            tp += 1

    fp = len(pred_ids) - tp
    fn = len(gt_ids) - tp

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision, 'recall': recall, 'f1': f1}


def instance_f1(pred_labels, gt_labels, iou_thresholds=None):
    """
    Compute F1 score across multiple IoU thresholds (matching CellSeg3D's evaluation).

    Args:
        pred_labels: (D, H, W) integer instance labels
        gt_labels: (D, H, W) integer instance labels
        iou_thresholds: list of IoU thresholds (default 0.1 to 0.9 step 0.1)

    Returns:
        f1_scores: dict mapping threshold → F1 score
        mean_f1: average F1 across thresholds
    """
    if iou_thresholds is None:
        iou_thresholds = [round(i * 0.1, 1) for i in range(1, 10)]

    f1_scores = {}
    for t in iou_thresholds:
        result = match_instances(pred_labels, gt_labels, iou_threshold=t)
        f1_scores[t] = result['f1']

    mean_f1 = np.mean(list(f1_scores.values()))
    return f1_scores, mean_f1

"""
Instance matching utilities (wrapper around metrics for batch evaluation).
"""

from .metrics import match_instances, instance_f1, dice_coefficient
import numpy as np


def evaluate_volume(pred_semantic, gt_labels, threshold=0.5):
    """
    Full evaluation pipeline for a single volume.

    Args:
        pred_semantic: (D, H, W) predicted foreground probabilities
        gt_labels: (D, H, W) integer ground truth instance labels
        threshold: binarization threshold for semantic evaluation

    Returns:
        dict with dice, instance_f1, per_threshold_f1
    """
    from scipy import ndimage
    from skimage.segmentation import watershed

    # Semantic Dice
    gt_binary = (gt_labels > 0).astype(np.float32)
    dice = dice_coefficient(pred_semantic, gt_binary, threshold=threshold)

    # Instance segmentation via Voronoi-Otsu (simplified)
    pred_binary = (pred_semantic > threshold).astype(np.float32)
    pred_labels, _ = ndimage.label(pred_binary)

    # Instance F1
    f1_scores, mean_f1 = instance_f1(pred_labels, gt_labels)

    return {
        'dice': dice,
        'mean_f1': mean_f1,
        'f1_per_threshold': f1_scores,
    }

#!/usr/bin/env python3
"""
Evaluation script — runs trained models on test data.

Usage:
    python scripts/evaluate.py --checkpoint results/best_model.pt --data_dir data/
"""

import argparse
import sys
import torch
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import get_model
from src.data import MicroscopyVolumeDataset
from src.evaluation import dice_coefficient, instance_f1
from src.utils import set_seed, get_device


def evaluate(checkpoint_path, data_dir, config=None):
    device = get_device()

    # Load checkpoint
    ckpt = torch.load(checkpoint_path, weights_only=False)

    # Build model (would need config to reconstruct)
    model = get_model("affinity3d").to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # Dataset (no augmentation, no patching)
    dataset = MicroscopyVolumeDataset(data_dir, train=False, augment=False)

    results = []
    for i in range(len(dataset)):
        sample = dataset[i]
        volume = sample['volume'].unsqueeze(0).to(device)

        with torch.no_grad():
            pred = model.get_segmentation(volume)

        pred_np = pred.cpu().numpy()[0]

        if 'labels' in sample:
            gt = sample['labels'].numpy()
            dice = dice_coefficient(pred_np, (gt > 0).astype(np.float32))
            f1_scores, mean_f1 = instance_f1(
                _to_instance_labels(pred_np > 0.5),
                gt
            )
            results.append({
                'volume_idx': sample['volume_idx'],
                'dice': dice,
                'mean_f1': mean_f1,
            })
            print(f"Volume {sample['volume_idx']}: Dice={dice:.4f}, F1={mean_f1:.4f}")

    if results:
        avg_dice = np.mean([r['dice'] for r in results])
        avg_f1 = np.mean([r['mean_f1'] for r in results])
        print(f"\nAverage: Dice={avg_dice:.4f}, F1={avg_f1:.4f}")


def _to_instance_labels(binary_mask):
    from scipy import ndimage
    labels, _ = ndimage.label(binary_mask.astype(np.int32))
    return labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="data/")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.data_dir)

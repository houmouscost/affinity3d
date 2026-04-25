"""
Preprocessing utilities for 3D microscopy volumes.
"""

import numpy as np
from scipy import ndimage


def normalize_volume(vol, mode='percentile'):
    """Normalize volume intensities."""
    if mode == 'percentile':
        p1, p99 = np.percentile(vol, [1, 99])
        vol = np.clip(vol, p1, p99)
        return (vol - p1) / (p99 - p1 + 1e-8)
    elif mode == 'minmax':
        return (vol - vol.min()) / (vol.max() - vol.min() + 1e-8)
    elif mode == 'remap':
        # CellSeg3D-style [0, 100]
        vol = (vol - vol.min()) / (vol.max() - vol.min() + 1e-8)
        return vol * 100.0
    return vol


def remap_intensity(vol, low=0, high=100):
    """Linearly remap intensity to [low, high] range."""
    vmin, vmax = vol.min(), vol.max()
    return (vol - vmin) / (vmax - vmin + 1e-8) * (high - low) + low


def extract_patches(volume, patch_size=64, stride=None):
    """
    Extract overlapping cubic patches from a 3D volume.

    Args:
        volume: (D, H, W) numpy array
        patch_size: cubic patch edge length
        stride: stride between patches (default: patch_size // 2)

    Returns:
        patches: list of (patch_size, patch_size, patch_size) arrays
        positions: list of (z, y, x) top-left coordinates
    """
    if stride is None:
        stride = patch_size // 2

    D, H, W = volume.shape
    patches = []
    positions = []

    for z in range(0, D - patch_size + 1, stride):
        for y in range(0, H - patch_size + 1, stride):
            for x in range(0, W - patch_size + 1, stride):
                patches.append(volume[z:z+patch_size, y:y+patch_size, x:x+patch_size])
                positions.append((z, y, x))

    return patches, positions

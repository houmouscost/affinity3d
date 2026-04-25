"""
Dataset for 3D microscopy volumes.

Supports loading from CellSeg3D Zenodo dataset and custom volumes.
Extracts random patches during training, full volumes during eval.
"""

import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pathlib import Path


class MicroscopyVolumeDataset(Dataset):
    """
    3D microscopy volume dataset.

    Expects data directory with .npy or .tif files:
        - raw volumes in data/raw/
        - label volumes in data/processed/ (optional, for supervised evaluation)

    Args:
        data_dir: Root directory containing raw/ and processed/ subdirs.
        patch_size: Size of cubic patches for training (default 64).
        train: If True, extract random patches; if False, return full volumes.
        augment: If True, apply random flips and rotations.
        normalize: Normalization mode: 'percentile', 'minmax', or 'none'.
    """

    def __init__(
        self,
        data_dir,
        patch_size=64,
        train=True,
        augment=True,
        normalize='percentile',
    ):
        self.data_dir = Path(data_dir)
        self.patch_size = patch_size
        self.train = train
        self.augment = augment and train
        self.normalize = normalize

        self.raw_dir = self.data_dir / 'raw'
        self.label_dir = self.data_dir / 'processed'

        # Discover volumes
        self.raw_files = sorted(list(self.raw_dir.glob('*.npy')) + list(self.raw_dir.glob('*.tif')))
        self.label_files = []
        if self.label_dir.exists():
            for rf in self.raw_files:
                lf = self.label_dir / rf.name
                if lf.exists():
                    self.label_files.append(lf)
                else:
                    self.label_files.append(None)

        if len(self.raw_files) == 0:
            raise ValueError(f"No .npy or .tif files found in {self.raw_dir}")

    def __len__(self):
        if self.train:
            # Each volume contributes multiple patches
            return len(self.raw_files) * 10
        return len(self.raw_files)

    def __getitem__(self, idx):
        vol_idx = idx % len(self.raw_files)

        raw = self._load_volume(self.raw_files[vol_idx])
        label = None
        if self.label_files and self.label_files[vol_idx] is not None:
            label = self._load_volume(self.label_files[vol_idx])

        raw = self._normalize_volume(raw)

        if self.train:
            raw, label = self._extract_patch(raw, label)

        if self.augment:
            raw, label = self._augment(raw, label)

        # To tensor: (D, H, W) → (1, D, H, W)
        raw_tensor = torch.from_numpy(raw).float().unsqueeze(0)

        result = {'volume': raw_tensor, 'volume_idx': vol_idx}
        if label is not None:
            result['labels'] = torch.from_numpy(label).long()

        return result

    def _load_volume(self, path):
        """Load volume from .npy or .tif."""
        if path.suffix == '.npy':
            return np.load(str(path)).astype(np.float32)
        elif path.suffix == '.tif':
            import tifffile
            return tifffile.imread(str(path)).astype(np.float32)
        else:
            raise ValueError(f"Unsupported format: {path.suffix}")

    def _normalize_volume(self, vol):
        """Normalize volume intensities."""
        if self.normalize == 'percentile':
            p1 = np.percentile(vol, 1)
            p99 = np.percentile(vol, 99)
            vol = np.clip(vol, p1, p99)
            vol = (vol - p1) / (p99 - p1 + 1e-8)
        elif self.normalize == 'minmax':
            vol = (vol - vol.min()) / (vol.max() - vol.min() + 1e-8)
        elif self.normalize == 'remap':
            # CellSeg3D-style: remap to [0, 100]
            vol = (vol - vol.min()) / (vol.max() - vol.min() + 1e-8) * 100.0
        return vol

    def _extract_patch(self, vol, label=None):
        """Extract random cubic patch from volume."""
        ps = self.patch_size
        d, h, w = vol.shape

        # Pad if volume smaller than patch size
        pad_d = max(0, ps - d)
        pad_h = max(0, ps - h)
        pad_w = max(0, ps - w)
        if pad_d > 0 or pad_h > 0 or pad_w > 0:
            vol = np.pad(vol, ((pad_d//2, pad_d - pad_d//2),
                               (pad_h//2, pad_h - pad_h//2),
                               (pad_w//2, pad_w - pad_w//2)),
                         mode='reflect')
            if label is not None:
                label = np.pad(label, ((pad_d//2, pad_d - pad_d//2),
                                       (pad_h//2, pad_h - pad_h//2),
                                       (pad_w//2, pad_w - pad_w//2)),
                               mode='constant', constant_values=0)

        d, h, w = vol.shape
        zd = np.random.randint(0, d - ps + 1)
        yd = np.random.randint(0, h - ps + 1)
        xd = np.random.randint(0, w - ps + 1)

        vol_patch = vol[zd:zd+ps, yd:yd+ps, xd:xd+ps]
        label_patch = label[zd:zd+ps, yd:yd+ps, xd:xd+ps] if label is not None else None

        return vol_patch, label_patch

    def _augment(self, vol, label=None):
        """Random flips and 90-degree rotations."""
        # Random flips
        for axis in range(3):
            if np.random.random() > 0.5:
                vol = np.flip(vol, axis=axis).copy()
                if label is not None:
                    label = np.flip(label, axis=axis).copy()

        # Random 90-degree rotation in XY plane
        k = np.random.randint(0, 4)
        vol = np.rot90(vol, k, axes=(1, 2)).copy()
        if label is not None:
            label = np.rot90(label, k, axes=(1, 2)).copy()

        return vol, label


def get_dataloader(data_dir, patch_size=64, batch_size=2, train=True, num_workers=4):
    """Create DataLoader for microscopy volumes."""
    dataset = MicroscopyVolumeDataset(
        data_dir=data_dir,
        patch_size=patch_size,
        train=train,
        augment=train,
        normalize='remap',  # Match CellSeg3D's [0, 100] remapping for self-supervised
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=True,
    )

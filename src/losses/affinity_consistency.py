"""
Affinity Consistency Loss — novel contrastive objective.

Uses connected components on conservative intensity threshold as pseudo-labels
to train the affinity function. Key insight: pseudo-labels are used to train
the affinity predictor, NOT for direct segmentation (avoids circularity).

For each voxel, its embedding should produce higher affinity with voxels in the
same intensity-connected region than with voxels in different regions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy import ndimage


class AffinityConsistencyLoss(nn.Module):
    """
    Contrastive loss on learned affinities using intensity-based pseudo-labels.

    Steps:
    1. Threshold input volume at a conservative percentile to get binary mask
    2. Compute connected components on the binary mask (pseudo-instance labels)
    3. For each pair of neighboring voxels, affinity should be HIGH if same component,
       LOW if different components
    4. Binary cross-entropy between predicted affinities and pseudo-label matches

    Args:
        threshold_percentile: Percentile for initial thresholding (default 70).
        radius: Must match AffinityHead radius.
    """

    def __init__(self, threshold_percentile=70, radius=2):
        super().__init__()
        self.threshold_percentile = threshold_percentile
        self.radius = radius

    def compute_pseudo_labels(self, volume):
        """
        Compute connected component pseudo-labels from volume.

        Args:
            volume: (D, H, W) numpy array
        Returns:
            labels: (D, H, W) integer array where same int = same component, 0 = background
        """
        threshold = np.percentile(volume, self.threshold_percentile)
        binary = (volume > threshold).astype(np.int32)
        labels, _ = ndimage.label(binary)
        return labels

    def forward(self, affinity_maps, input_volume):
        """
        Args:
            affinity_maps: (B, K, Z, Y, X) predicted affinities at bottleneck resolution
            input_volume: (B, 1, D, H, W) original input at full resolution

        Returns:
            loss: scalar BCE loss on affinity predictions vs pseudo-label agreement

        Note:
            The input_volume is at full resolution but affinity_maps at bottleneck (D/8).
            We downsample pseudo-labels to match bottleneck resolution.
        """
        B, K, Z, Y, X = affinity_maps.shape
        device = affinity_maps.device

        offsets = self._get_offsets(device)
        assert len(offsets) == K

        total_loss = 0.0
        count = 0

        for b in range(B):
            # Get volume, downsample to bottleneck resolution
            vol = input_volume[b, 0].cpu().numpy()  # (D, H, W) full res

            # Downsample to match bottleneck
            from scipy.ndimage import zoom
            scale = (Z / vol.shape[0], Y / vol.shape[1], X / vol.shape[2])
            vol_small = zoom(vol, scale, order=1)

            # Compute pseudo-labels
            pseudo = self._compute_pseudo_labels(torch.from_numpy(vol_small))

            # For each offset, compute target affinity (1 if same component, 0 if not)
            for k, (dz, dy, dx) in enumerate(offsets):
                sz = slice(max(0, dz), min(Z, Z + dz))
                sy = slice(max(0, dy), min(Y, Y + dy))
                sx = slice(max(0, dx), min(X, X + dx))
                tz = slice(max(0, -dz), min(Z, Z - dz))
                ty = slice(max(0, -dy), min(Y, Y - dy))
                tx = slice(max(0, -dx), min(X, X - dx))

                src = pseudo[sz, sy, sx]
                tgt = pseudo[tz, ty, tx]

                # Target: 1 if same non-zero component, 0 otherwise
                same = ((src == tgt) & (src > 0)).float().to(device)

                # Predicted affinity for this offset
                pred = affinity_maps[b, k, sz, sy, sx]

                # BCE loss
                total_loss += F.binary_cross_entropy(pred, same, reduction='sum')
                count += same.numel()

        return total_loss / max(count, 1)

    def _get_offsets(self, device):
        offsets = []
        r = self.radius
        for dz in range(-r, r + 1):
            for dy in range(-r, r + 1):
                for dx in range(-r, r + 1):
                    if dz == 0 and dy == 0 and dx == 0:
                        continue
                    if dz * dz + dy * dy + dx * dx <= r * r:
                        offsets.append((dz, dy, dx))
        return offsets

    def _compute_pseudo_labels(self, volume):
        """Compute connected component labels. Returns torch tensor."""
        vol_np = volume.numpy()
        threshold = np.percentile(vol_np, self.threshold_percentile)
        binary = (vol_np > threshold).astype(np.int32)
        labels, _ = ndimage.label(binary)
        return torch.from_numpy(labels).long()

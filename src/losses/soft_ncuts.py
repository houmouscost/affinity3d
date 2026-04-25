"""
Learned Soft Normalized Cuts Loss.

Extends the standard SoftNCuts from brightness-based to learned-affinity-based.
Instead of computing edge weights from intensity differences, uses the
affinity maps predicted by the AffinityHead.

SoftNCuts loss:
    L_ncuts = sum_k (cut(A_k, V\A_k) / assoc(A_k, V))

where cut and assoc are computed using learned affinities instead of brightness.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnedSoftNCutsLoss(nn.Module):
    """
    Differentiable Soft Normalized Cuts using learned affinities.

    Args:
        num_classes: Number of segmentation classes.
        radius: Radius for neighbor computation (must match AffinityHead radius).
    """

    def __init__(self, num_classes=2, radius=2):
        super().__init__()
        self.num_classes = num_classes
        self.radius = radius

    def forward(self, logits, affinity_maps):
        """
        Args:
            logits: (B, num_classes, Z, Y, X) segmentation logits
            affinity_maps: (B, K, Z, Y, X) learned pairwise affinities

        Returns:
            loss: scalar, differentiable SoftNCuts loss
        """
        probs = torch.softmax(logits, dim=1)  # (B, C, Z, Y, X)
        B, C, Z, Y, X = probs.shape
        K = affinity_maps.shape[1]

        # Compute offsets matching AffinityHead
        offsets = self._get_offsets(Z, Y, X, affinity_maps.device)
        assert len(offsets) == K, f"Expected {len(offsets)} offsets, got {K} affinity maps"

        total_loss = 0.0

        for k in range(self.num_classes):
            p_k = probs[:, k]  # (B, Z, Y, X)
            numerator = 0.0
            denominator = 0.0

            for i, (dz, dy, dx) in enumerate(offsets):
                # Affinity for this offset
                W = affinity_maps[:, i]  # (B, Z, Y, X)

                # Compute cut(A_k, V\A_k) for this offset
                # = sum_{u in A_k, v in V\A_k} w(u,v)
                # Approximated as: p_k(u) * (1 - p_k(v)) * w(u,v)

                # Source and target slices
                sz = slice(max(0, dz), min(Z, Z + dz))
                sy = slice(max(0, dy), min(Y, Y + dy))
                sx = slice(max(0, dx), min(X, X + dx))
                tz = slice(max(0, -dz), min(Z, Z - dz))
                ty = slice(max(0, -dy), min(Y, Y - dy))
                tx = slice(max(0, -dx), min(X, X - dx))

                p_source = p_k[:, sz, sy, sx]
                p_target = p_k[:, tz, ty, tx]
                w_source = W[:, sz, sy, sx]

                # cut term
                cut = (p_source * (1 - p_target) * w_source).sum()
                numerator += cut

                # association term: sum_{u in A_k, v in V} w(u,v)
                assoc = (p_source * w_source).sum()
                denominator += assoc

            # Add small epsilon to prevent division by zero
            class_loss = numerator / (denominator + 1e-8)
            total_loss += class_loss

        return total_loss / self.num_classes

    def _get_offsets(self, Z, Y, X, device):
        """Generate neighbor offsets (must match AffinityHead)."""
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

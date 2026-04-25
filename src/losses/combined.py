"""
Combined loss for Affinity3D training.

Total = α * LearnedSoftNCuts + β * AffinityConsistency + γ * Reconstruction

Default weights are set to balance gradient contributions, following
CellSeg3D's approach of equalizing loss magnitudes.
"""

import torch
import torch.nn as nn

from .soft_ncuts import LearnedSoftNCutsLoss
from .reconstruction import ReconstructionLoss
from .affinity_consistency import AffinityConsistencyLoss


class CombinedLoss(nn.Module):
    """
    Weighted combination of all Affinity3D loss terms.

    Args:
        num_classes: Number of segmentation classes.
        radius: Neighbor radius (must match model).
        alpha: Weight for LearnedSoftNCuts loss.
        beta: Weight for AffinityConsistency loss.
        gamma: Weight for Reconstruction loss.
        recon_type: 'mse' or 'bce'.
        threshold_percentile: For affinity consistency pseudo-labels.
    """

    def __init__(
        self,
        num_classes=2,
        radius=2,
        alpha=1.0,
        beta=0.5,
        gamma=0.1,
        recon_type='mse',
        threshold_percentile=70,
    ):
        super().__init__()
        self.ncuts_loss = LearnedSoftNCutsLoss(num_classes=num_classes, radius=radius)
        self.consistency_loss = AffinityConsistencyLoss(
            threshold_percentile=threshold_percentile,
            radius=radius,
        )
        self.recon_loss = ReconstructionLoss(loss_type=recon_type)

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

    def forward(self, model_output, input_volume):
        """
        Args:
            model_output: dict from Affinity3DNet.forward()
                - 'logits': segmentation logits
                - 'reconstruction': reconstructed volume
                - 'affinity_maps': learned affinities
            input_volume: original input (B, C, D, H, W)

        Returns:
            total_loss: weighted sum
            loss_dict: dict of individual losses for logging
        """
        logits = model_output['bottleneck_logits']  # Use bottleneck-resolution logits for NCuts
        reconstruction = model_output['reconstruction']
        affinity_maps = model_output['affinity_maps']

        # Match spatial dims for reconstruction loss only
        if reconstruction.shape != input_volume.shape:
            target_shape = input_volume.shape
            reconstruction = self._match_spatial(reconstruction, target_shape)

        l_ncuts = self.ncuts_loss(logits, affinity_maps)
        l_consistency = self.consistency_loss(affinity_maps, input_volume)
        l_recon = self.recon_loss(reconstruction, input_volume)

        total = self.alpha * l_ncuts + self.beta * l_consistency + self.gamma * l_recon

        loss_dict = {
            'total': total.item(),
            'ncuts': l_ncuts.item(),
            'consistency': l_consistency.item(),
            'reconstruction': l_recon.item(),
        }

        return total, loss_dict

    @staticmethod
    def _match_spatial(tensor, target_shape):
        """Center-crop or pad tensor to match target spatial dimensions."""
        B, C, *spatial = tensor.shape
        _, _, *t_spatial = target_shape

        # Pad if smaller, crop if larger
        pad = []
        crop_slices = [slice(None), slice(None)]  # B, C
        for s, t in zip(reversed(spatial), reversed(t_spatial)):
            if s < t:
                diff = t - s
                pad.extend([diff // 2, diff - diff // 2])
                crop_slices.append(slice(None))
            elif s > t:
                start = (s - t) // 2
                crop_slices.append(slice(start, start + t))
                pad.extend([0, 0])
            else:
                crop_slices.append(slice(None))
                pad.extend([0, 0])

        if any(p > 0 for p in pad):
            tensor = nn.functional.pad(tensor, pad)

        return tensor[tuple(crop_slices)]

"""
Reconstruction loss — MSE or BCE for volume reconstruction.
Provides the self-supervision signal for the encoder.
"""

import torch
import torch.nn as nn


class ReconstructionLoss(nn.Module):
    """
    Reconstruction loss between original input and decoder output.

    Args:
        loss_type: 'mse' or 'bce'
    """

    def __init__(self, loss_type='mse'):
        super().__init__()
        if loss_type == 'mse':
            self.loss_fn = nn.MSELoss()
        elif loss_type == 'bce':
            self.loss_fn = nn.BCELoss()
        else:
            raise ValueError(f"Unknown loss_type: {loss_type}")

    def forward(self, reconstruction, original):
        """
        Args:
            reconstruction: (B, C, D, H, W) decoder output
            original: (B, C, D, H, W) original input volume
        Returns:
            loss: scalar
        """
        if isinstance(self.loss_fn, nn.BCELoss):
            reconstruction = torch.sigmoid(reconstruction)
        return self.loss_fn(reconstruction, original)

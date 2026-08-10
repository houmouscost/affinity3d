"""
Reconstruction decoder — mirrors encoder architecture.
Takes encoder bottleneck features and reconstructs the original volume.
Provides the self-supervision signal.
"""

import torch
import torch.nn as nn
from .encoder import ConvBlock3D


class Decoder3D(nn.Module):
    """
    3D U-Net decoder for volume reconstruction.

    Takes skip features from encoder + bottleneck embedding and
    reconstructs the original input volume.

    Args:
        embedding_dim: Dimension of input embedding from encoder.
        base_channels: Must match encoder's base_channels.
        out_channels: Number of output channels (1 for grayscale).
        num_groups: Groups for GroupNorm.
    """

    def __init__(self, embedding_dim=16, base_channels=32, out_channels=1, num_groups=8):
        super().__init__()

        c4 = base_channels * 8
        c3 = base_channels * 4
        c2 = base_channels * 2
        c1 = base_channels

        # Project embedding to bottleneck width
        self.from_embedding = nn.Conv3d(embedding_dim, c4, kernel_size=1)

        # Upsampling path with skip connections
        self.up3 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ConvBlock3D(c3 + c3, c3, num_groups)  # skip from enc3

        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(c2 + c2, c2, num_groups)  # skip from enc2

        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(c1 + c1, c1, num_groups)  # skip from enc1

        self.final = nn.Conv3d(c1, out_channels, kernel_size=1)

    def forward(self, embedding, skip_features):
        """
        Args:
            embedding: (B, emb_dim, D/8, H/8, W/8) from encoder
            skip_features: [s1, s2, s3] from encoder (s3 is D/4, s2 is D/2, s1 is D)
        Returns:
            reconstruction: (B, out_channels, D, H, W) reconstructed volume
        """
        s1, s2, s3 = skip_features

        x = self.from_embedding(embedding)

        x = self.up3(x)
        x = self._match_spatial(x, s3.shape[2:])
        x = torch.cat([x, s3], dim=1)
        x = self.dec3(x)

        x = self.up2(x)
        x = self._match_spatial(x, s2.shape[2:])
        x = torch.cat([x, s2], dim=1)
        x = self.dec2(x)

        x = self.up1(x)
        x = self._match_spatial(x, s1.shape[2:])
        x = torch.cat([x, s1], dim=1)
        x = self.dec1(x)

        reconstruction = self.final(x)
        return reconstruction

    @staticmethod
    def _match_spatial(x, target_shape):
        if x.shape[2:] != target_shape:
            return nn.functional.interpolate(x, size=target_shape, mode='trilinear', align_corners=False)
        return x

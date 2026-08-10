"""
3D U-Net Encoder for voxel-wise feature extraction.

Outputs D-dimensional embeddings at each voxel location.
Architecture mirrors WNet3D's trimmed design: 3 up/downsampling steps,
group normalization, skip connections.
"""

import torch
import torch.nn as nn


class ConvBlock3D(nn.Module):
    """Two 3x3x3 conv layers with GroupNorm and ReLU."""

    def __init__(self, in_ch, out_ch, num_groups=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(num_groups, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Encoder3D(nn.Module):
    """
    3D U-Net encoder producing per-voxel feature embeddings.

    Args:
        in_channels: Number of input channels (1 for grayscale).
        base_channels: Base feature map width. Doubled at each downsampling.
        embedding_dim: Dimensionality of output voxel embeddings.
        num_groups: Groups for GroupNorm.
    """

    def __init__(self, in_channels=1, base_channels=32, embedding_dim=16, num_groups=8):
        super().__init__()

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8

        # Downsampling path
        self.enc1 = ConvBlock3D(in_channels, c1, num_groups)
        self.enc2 = ConvBlock3D(c1, c2, num_groups)
        self.enc3 = ConvBlock3D(c2, c3, num_groups)
        self.bottleneck = ConvBlock3D(c3, c4, num_groups)

        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)

        # Projection to embedding space
        self.to_embedding = nn.Conv3d(c4, embedding_dim, kernel_size=1)

    def forward(self, x):
        """
        Args:
            x: (B, C, D, H, W) input volume
        Returns:
            embedding: (B, embedding_dim, D, H, W) per-voxel embeddings
            skip_features: list of skip connection tensors [enc1, enc2, enc3]
        """
        s1 = self.enc1(x)          # (B, c1, D, H, W)
        p1 = self.pool(s1)         # (B, c1, D/2, H/2, W/2)

        s2 = self.enc2(p1)         # (B, c2, D/2, H/2, W/2)
        p2 = self.pool(s2)         # (B, c2, D/4, H/4, W/4)

        s3 = self.enc3(p2)         # (B, c3, D/4, H/4, W/4)
        p3 = self.pool(s3)         # (B, c3, D/8, H/8, W/8)

        bn = self.bottleneck(p3)   # (B, c4, D/8, H/8, W/8)

        embedding = self.to_embedding(bn)  # (B, emb_dim, D/8, H/8, W/8)

        return embedding, [s1, s2, s3]


class SegmentationHead(nn.Module):
    """
    Projects embedding features to class logits for semantic segmentation.
    Uses transposed convolutions to upsample back to input resolution.
    """

    def __init__(self, embedding_dim, num_classes=2, base_channels=32, num_groups=8):
        super().__init__()

        c3 = base_channels * 4
        c2 = base_channels * 2
        c1 = base_channels

        self.up3 = nn.ConvTranspose3d(embedding_dim, c3, kernel_size=2, stride=2)
        self.dec3 = ConvBlock3D(c3, c3, num_groups)

        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(c2, c2, num_groups)

        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(c1, c1, num_groups)

        self.final = nn.Conv3d(c1, num_classes, kernel_size=1)

    def forward(self, embedding, target_size=None):
        """
        Args:
            embedding: (B, emb_dim, D/8, H/8, W/8) from encoder
            target_size: optional (D, H, W) target spatial shape
        Returns:
            logits: (B, num_classes, D, H, W) segmentation logits
        """
        x = self.up3(embedding)
        x = self.dec3(x)

        x = self.up2(x)
        x = self.dec2(x)

        x = self.up1(x)
        x = self.dec1(x)

        if target_size is not None and x.shape[2:] != target_size:
            x = nn.functional.interpolate(x, size=target_size, mode='trilinear', align_corners=False)

        logits = self.final(x)
        return logits

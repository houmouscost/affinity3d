"""
Affinity3DNet — Full self-supervised model combining encoder, affinity head,
segmentation head, and reconstruction decoder.

Training flow:
1. Encoder extracts voxel embeddings from raw volume
2. AffinityHead computes learned pairwise affinities from embeddings
3. SegmentationHead produces class probabilities (via NCuts on learned affinities)
4. Decoder reconstructs the original volume (self-supervision signal)

Loss = α * LearnedSoftNCuts + β * AffinityConsistency + γ * Reconstruction
"""

import torch
import torch.nn as nn

from .encoder import Encoder3D, SegmentationHead
from .decoder import Decoder3D
from .affinity_head import AffinityHead


class Affinity3DNet(nn.Module):
    """
    Full Affinity3D model for self-supervised 3D cell segmentation.

    Args:
        in_channels: Input volume channels (default 1 for grayscale).
        base_channels: Base width of U-Net features.
        embedding_dim: Dimensionality of learned voxel embeddings.
        num_classes: Number of segmentation classes (default 2: bg + cell).
        affinity_radius: Local radius for affinity computation.
        affinity_hidden: Hidden dim in affinity MLP.
        use_cosine_affinity: Use cosine similarity instead of MLP for affinities.
        num_groups: Groups for GroupNorm.
    """

    def __init__(
        self,
        in_channels=1,
        base_channels=32,
        embedding_dim=16,
        num_classes=2,
        affinity_radius=2,
        affinity_hidden=32,
        use_cosine_affinity=False,
        num_groups=8,
    ):
        super().__init__()

        self.encoder = Encoder3D(
            in_channels=in_channels,
            base_channels=base_channels,
            embedding_dim=embedding_dim,
            num_groups=num_groups,
        )

        self.affinity_head = AffinityHead(
            embedding_dim=embedding_dim,
            hidden_dim=affinity_hidden,
            radius=affinity_radius,
            use_cosine=use_cosine_affinity,
        )

        self.seg_head = SegmentationHead(
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            base_channels=base_channels,
            num_groups=num_groups,
        )

        self.decoder = Decoder3D(
            embedding_dim=embedding_dim,
            base_channels=base_channels,
            out_channels=in_channels,
            num_groups=num_groups,
        )

        # Bottleneck-resolution projection for NCuts (same resolution as affinity_maps)
        self.bottleneck_proj = nn.Conv3d(embedding_dim, num_classes, kernel_size=1)

    def forward(self, x, return_affinities=True):
        """
        Args:
            x: (B, C, D, H, W) raw input volume
            return_affinities: Whether to compute and return affinity maps

        Returns:
            dict with:
                'logits': (B, num_classes, D, H, W) segmentation logits (full resolution)
                'bottleneck_logits': (B, num_classes, D/8, H/8, W/8) at bottleneck (for NCuts)
                'reconstruction': (B, C, D, H, W) reconstructed volume
                'embeddings': (B, emb_dim, D/8, H/8, W/8) voxel embeddings
                'affinity_maps': (B, K, D/8, H/8, W/8) learned affinities (if requested)
        """
        # Encode
        embedding, skip_features = self.encoder(x)

        # Compute learned affinities at bottleneck resolution
        affinity_maps = None
        if return_affinities:
            affinity_maps = self.affinity_head(embedding)

        # Segmentation from embeddings — full resolution for inference
        logits = self.seg_head(embedding, target_size=x.shape[2:])

        # Bottleneck-resolution logits for NCuts loss (matches affinity_maps resolution)
        bottleneck_logits = self.bottleneck_proj(embedding)

        # Reconstruction from embeddings + skip connections
        reconstruction = self.decoder(embedding, skip_features)

        return {
            'logits': logits,
            'bottleneck_logits': bottleneck_logits,
            'reconstruction': reconstruction,
            'embeddings': embedding,
            'affinity_maps': affinity_maps,
        }

    def get_segmentation(self, x):
        """Inference-only: returns softmax probabilities."""
        self.eval()
        with torch.no_grad():
            out = self.forward(x, return_affinities=False)
            probs = torch.softmax(out['logits'], dim=1)
            return probs[:, 1]  # foreground probability

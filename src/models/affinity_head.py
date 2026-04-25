"""
Learned Affinity Head — the core novelty.

Instead of computing edge weights from brightness differences (as in CellSeg3D),
this module learns to predict affinity from voxel embeddings.

For each voxel, it considers neighbors within radius r and predicts
an edge weight in [0, 1] using a learned function over embedding pairs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AffinityHead(nn.Module):
    """
    Predicts pairwise affinity between voxels from their learned embeddings.

    For efficiency, computes affinities only within a local radius r.
    Uses a small MLP that takes concatenated embedding pairs.

    Args:
        embedding_dim: Dimension of voxel embeddings from encoder.
        hidden_dim: Hidden layer width of the affinity MLP.
        radius: Local radius for neighbor computation (in voxel units at bottleneck resolution).
        use_cosine: If True, use cosine similarity + learnable scale/bias instead of MLP.
    """

    def __init__(self, embedding_dim=16, hidden_dim=32, radius=2, use_cosine=False):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.radius = radius
        self.use_cosine = use_cosine

        if use_cosine:
            # Learnable scale and bias for cosine similarity
            self.scale = nn.Parameter(torch.tensor(10.0))
            self.bias = nn.Parameter(torch.tensor(-5.0))
        else:
            # MLP: concat of two embeddings → affinity score
            self.mlp = nn.Sequential(
                nn.Linear(embedding_dim * 2, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(inplace=True),
                nn.Linear(hidden_dim // 2, 1),
            )

    def compute_neighbor_offsets(self, device):
        """Generate all (dz, dy, dx) offsets within self.radius."""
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

    def forward(self, embeddings):
        """
        Compute learned affinity graph from voxel embeddings.

        Args:
            embeddings: (B, D_emb, Z, Y, X) voxel embeddings from encoder

        Returns:
            affinity_maps: (B, K, Z, Y, X) where K is number of neighbor offsets.
                           affinity_maps[:, k, z, y, x] = affinity between voxel (z,y,x)
                           and its neighbor at offset k. Values in [0, 1].
        """
        B, D, Z, Y, X = embeddings.shape
        device = embeddings.device
        offsets = self.compute_neighbor_offsets(device)
        K = len(offsets)

        # Normalize embeddings to [0, 1] spatial range for coordinate computation
        # Compute pairwise affinities
        affinity_list = []

        for dz, dy, dx in offsets:
            # Source region: valid region where (z+dz, y+dy, x+dx) is in bounds
            sz = slice(max(0, dz), min(Z, Z + dz))
            sy = slice(max(0, dy), min(Y, Y + dy))
            sx = slice(max(0, dx), min(X, X + dx))

            tz = slice(max(0, -dz), min(Z, Z - dz))
            ty = slice(max(0, -dy), min(Y, Y - dy))
            tx = slice(max(0, -dx), min(X, X - dx))

            emb_source = embeddings[:, :, sz, sy, sx]  # (B, D, Z', Y', X')
            emb_target = embeddings[:, :, tz, ty, tx]  # (B, D, Z', Y', X')

            if self.use_cosine:
                # Cosine similarity + learnable transform
                sim = F.cosine_similarity(emb_source, emb_target, dim=1)  # (B, Z', Y', X')
                affinity = torch.sigmoid(self.scale * sim + self.bias)
            else:
                # MLP over concatenated embeddings
                pair = torch.cat([emb_source, emb_target], dim=1)  # (B, 2D, Z', Y', X')
                B_p, D_p, Z_p, Y_p, X_p = pair.shape
                pair_flat = pair.permute(0, 2, 3, 4, 1).reshape(-1, D_p)
                aff_flat = self.mlp(pair_flat).squeeze(-1)
                affinity = aff_flat.reshape(B, Z_p, Y_p, X_p)
                affinity = torch.sigmoid(affinity)

            # Pad to full spatial dimensions
            full_affinity = torch.zeros(B, Z, Y, X, device=device)
            full_affinity[:, sz, sy, sx] = affinity
            affinity_list.append(full_affinity)

        affinity_maps = torch.stack(affinity_list, dim=1)  # (B, K, Z, Y, X)
        return affinity_maps

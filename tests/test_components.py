"""
Tests for Affinity3D components.
"""

import torch
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


class TestEncoder3D:
    def test_output_shape(self):
        from src.models.encoder import Encoder3D
        encoder = Encoder3D(in_channels=1, base_channels=16, embedding_dim=8)
        x = torch.randn(1, 1, 64, 64, 64)
        embedding, skips = encoder(x)
        assert embedding.shape == (1, 8, 8, 8, 8)
        assert len(skips) == 3

    def test_different_input_sizes(self):
        from src.models.encoder import Encoder3D
        encoder = Encoder3D(in_channels=1, base_channels=16, embedding_dim=8)
        x = torch.randn(1, 1, 32, 32, 32)
        embedding, skips = encoder(x)
        assert embedding.shape == (1, 8, 4, 4, 4)


class TestAffinityHead:
    def test_affinity_output_shape(self):
        from src.models.affinity_head import AffinityHead
        head = AffinityHead(embedding_dim=8, radius=2, use_cosine=True)
        emb = torch.randn(2, 8, 8, 8, 8)
        aff = head(emb)
        assert aff.shape[0] == 2
        assert aff.shape[1] == 32  # K offsets for radius 2
        assert aff.shape[2:] == (8, 8, 8)
        assert aff.min() >= 0 and aff.max() <= 1

    def test_mlp_mode(self):
        from src.models.affinity_head import AffinityHead
        head = AffinityHead(embedding_dim=8, hidden_dim=16, radius=1, use_cosine=False)
        emb = torch.randn(1, 8, 4, 4, 4)
        aff = head(emb)
        assert aff.min() >= 0 and aff.max() <= 1


class TestDecoder3D:
    def test_reconstruction_shape(self):
        from src.models.encoder import Encoder3D
        from src.models.decoder import Decoder3D
        encoder = Encoder3D(in_channels=1, base_channels=16, embedding_dim=8)
        decoder = Decoder3D(embedding_dim=8, base_channels=16, out_channels=1)

        x = torch.randn(1, 1, 64, 64, 64)
        embedding, skips = encoder(x)
        recon = decoder(embedding, skips)
        assert recon.shape == (1, 1, 64, 64, 64)


class TestFullModel:
    def test_forward_pass(self):
        from src.models import get_model
        model = get_model("affinity3d", base_channels=16, embedding_dim=8)
        x = torch.randn(1, 1, 64, 64, 64)
        out = model(x, return_affinities=True)

        assert 'logits' in out
        assert 'bottleneck_logits' in out
        assert 'reconstruction' in out
        assert 'embeddings' in out
        assert 'affinity_maps' in out
        assert out['bottleneck_logits'].shape[2:] == (8, 8, 8)

    def test_inference_mode(self):
        from src.models import get_model
        model = get_model("affinity3d", base_channels=16, embedding_dim=8)
        x = torch.randn(1, 1, 64, 64, 64)
        seg = model.get_segmentation(x)
        assert seg.shape == (1, 64, 64, 64)
        assert seg.min() >= 0 and seg.max() <= 1


class TestLosses:
    def test_combined_loss_runs(self):
        from src.models import get_model
        from src.losses import CombinedLoss
        model = get_model("affinity3d", base_channels=16, embedding_dim=8)
        criterion = CombinedLoss(num_classes=2, radius=2)

        x = torch.randn(1, 1, 64, 64, 64)
        out = model(x, return_affinities=True)
        loss, loss_dict = criterion(out, x)

        assert loss.item() > 0
        assert 'ncuts' in loss_dict
        assert 'consistency' in loss_dict
        assert 'reconstruction' in loss_dict


class TestEvaluation:
    def test_dice_coefficient(self):
        from src.evaluation.metrics import dice_coefficient
        import numpy as np
        pred = np.ones((10, 10, 10))
        target = np.ones((10, 10, 10))
        assert dice_coefficient(pred, target) == pytest.approx(1.0)

    def test_instance_f1(self):
        from src.evaluation.metrics import instance_f1
        import numpy as np
        pred = np.zeros((10, 10, 10), dtype=np.int32)
        pred[2:5, 2:5, 2:5] = 1
        gt = np.zeros((10, 10, 10), dtype=np.int32)
        gt[2:5, 2:5, 2:5] = 1
        _, mean_f1 = instance_f1(pred, gt)
        assert mean_f1 == pytest.approx(1.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

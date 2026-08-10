"""
Training loop for Affinity3D self-supervised segmentation.
"""

import os
import json
import time
import torch
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path

from src.models import get_model
from src.losses import CombinedLoss
from src.data import get_dataloader
from src.utils import set_seed, get_device, save_checkpoint


def train(config):
    """
    Main training loop.

    Args:
        config: dict with keys:
            - model: model name from MODEL_REGISTRY
            - data_dir: path to data
            - output_dir: path for checkpoints/logs
            - epochs: number of training epochs
            - batch_size: batch size
            - lr: learning rate
            - patch_size: cubic patch size
            - seed: random seed
            - loss weights: alpha, beta, gamma
            - affinity_radius: neighbor radius
            - num_classes: segmentation classes
    """
    set_seed(config.get('seed', 42))
    device = get_device()

    output_dir = Path(config['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / 'logs'
    log_dir.mkdir(exist_ok=True)

    # Save config
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)

    # Data
    train_loader = get_dataloader(
        data_dir=config['data_dir'],
        patch_size=config.get('patch_size', 64),
        batch_size=config.get('batch_size', 2),
        train=True,
        num_workers=config.get('num_workers', 4),
    )

    # Model
    model = get_model(
        config.get('model', 'affinity3d'),
        in_channels=config.get('in_channels', 1),
        base_channels=config.get('base_channels', 32),
        embedding_dim=config.get('embedding_dim', 16),
        num_classes=config.get('num_classes', 2),
        affinity_radius=config.get('affinity_radius', 2),
        affinity_hidden=config.get('affinity_hidden', 32),
        use_cosine_affinity=config.get('use_cosine_affinity', False),
    ).to(device)

    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Loss
    criterion = CombinedLoss(
        num_classes=config.get('num_classes', 2),
        radius=config.get('affinity_radius', 2),
        alpha=config.get('alpha', 1.0),
        beta=config.get('beta', 0.5),
        gamma=config.get('gamma', 0.1),
        recon_type=config.get('recon_type', 'mse'),
        threshold_percentile=config.get('threshold_percentile', 70),
    )

    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=config.get('lr', 2e-4),
        weight_decay=config.get('weight_decay', 1e-5),
    )

    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.get('epochs', 50),
        eta_min=config.get('lr', 2e-4) * 0.01,
    )

    # Logging
    writer = SummaryWriter(log_dir=str(log_dir))
    best_loss = float('inf')

    # Training
    for epoch in range(config.get('epochs', 50)):
        model.train()
        epoch_losses = {'total': 0, 'ncuts': 0, 'consistency': 0, 'reconstruction': 0}
        num_batches = 0
        start_time = time.time()

        for batch in train_loader:
            volume = batch['volume'].to(device)

            optimizer.zero_grad()

            output = model(volume, return_affinities=True)

            loss, loss_dict = criterion(output, volume)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            for k in epoch_losses:
                epoch_losses[k] += loss_dict.get(k, 0)
            num_batches += 1

        scheduler.step()

        # Epoch summary
        avg_losses = {k: v / max(num_batches, 1) for k, v in epoch_losses.items()}
        elapsed = time.time() - start_time

        print(f"Epoch {epoch+1}/{config['epochs']} | "
              f"Total: {avg_losses['total']:.4f} | "
              f"NCuts: {avg_losses['ncuts']:.4f} | "
              f"Consist: {avg_losses['consistency']:.4f} | "
              f"Recon: {avg_losses['reconstruction']:.4f} | "
              f"Time: {elapsed:.1f}s")

        # TensorBoard
        for k, v in avg_losses.items():
            writer.add_scalar(f'loss/{k}', v, epoch)
        writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)

        # Save best
        if avg_losses['total'] < best_loss:
            best_loss = avg_losses['total']
            save_checkpoint(model, optimizer, epoch, best_loss, output_dir / 'best_model.pt')
            print(f"  -> New best model (loss={best_loss:.4f})")

        # Save periodic
        if (epoch + 1) % 10 == 0:
            save_checkpoint(model, optimizer, epoch, avg_losses['total'],
                          output_dir / f'checkpoint_epoch{epoch+1}.pt')

    # Save final
    save_checkpoint(model, optimizer, config['epochs'] - 1, avg_losses['total'],
                   output_dir / 'final_model.pt')

    writer.close()
    print(f"Training complete. Best loss: {best_loss:.4f}")
    return output_dir

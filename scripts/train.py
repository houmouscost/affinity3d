#!/usr/bin/env python3
"""
Single experiment training script.

Usage:
    python scripts/train.py --config configs/config.yaml
    python scripts/train.py --config configs/config.yaml --lr 0.001 --epochs 100
"""

import argparse
import yaml
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.train import train


def parse_args():
    parser = argparse.ArgumentParser(description="Train Affinity3D")
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    # Allow overriding any config key via CLI
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--patch_size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--affinity_radius", type=int, default=None)
    parser.add_argument("--base_channels", type=int, default=None)
    parser.add_argument("--embedding_dim", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--data_dir", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    # Load config
    config_path = Path(args.config)
    if config_path.exists():
        with open(config_path) as f:
            config = yaml.safe_load(f)
    else:
        print(f"Config not found: {config_path}, using defaults")
        config = {}

    # Override with CLI args
    cli_overrides = {
        'model': args.model, 'epochs': args.epochs, 'batch_size': args.batch_size,
        'lr': args.lr, 'patch_size': args.patch_size, 'seed': args.seed,
        'alpha': args.alpha, 'beta': args.beta, 'gamma': args.gamma,
        'affinity_radius': args.affinity_radius, 'base_channels': args.base_channels,
        'embedding_dim': args.embedding_dim, 'output_dir': args.output_dir,
        'data_dir': args.data_dir,
    }
    for k, v in cli_overrides.items():
        if v is not None:
            config[k] = v

    print("Configuration:")
    for k, v in sorted(config.items()):
        print(f"  {k}: {v}")

    train(config)


if __name__ == "__main__":
    main()

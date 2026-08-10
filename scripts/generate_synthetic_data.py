#!/usr/bin/env python3
"""
Generate synthetic 3D microscopy data for testing Affinity3D.

Generates synthetic 3D volumes containing spherical cells with noise
and saves them to data/raw/ and data/processed/.

Usage:
    python scripts/generate_synthetic_data.py --num_volumes 5 --shape 64 64 64
"""

import argparse
import numpy as np
from pathlib import Path


def generate_synthetic_volume(shape=(64, 64, 64), num_cells=8, noise_std=0.1, seed=None):
    """
    Generate a synthetic 3D volume with spherical cell structures.

    Returns:
        raw_volume (float32): 3D numpy array with normalized intensities [0, 1].
        label_volume (int32): 3D numpy array with instance labels (0 = background).
    """
    if seed is not None:
        np.random.seed(seed)

    raw = np.random.normal(loc=0.1, scale=noise_std, size=shape).astype(np.float32)
    labels = np.zeros(shape, dtype=np.int32)

    d, h, w = shape
    z_coords, y_coords, x_coords = np.ogrid[:d, :h, :w]

    for cell_id in range(1, num_cells + 1):
        # Random center and radius
        cz = np.random.randint(8, d - 8)
        cy = np.random.randint(8, h - 8)
        cx = np.random.randint(8, w - 8)
        r = np.random.randint(4, 8)

        dist = np.sqrt((z_coords - cz) ** 2 + (y_coords - cy) ** 2 + (x_coords - cx) ** 2)
        mask = dist <= r

        # Add intensity to raw volume
        intensity = np.random.uniform(0.6, 1.0)
        raw[mask] += intensity
        labels[mask] = cell_id

    # Clip to [0, 1]
    raw = np.clip(raw, 0.0, 1.0)
    return raw, labels


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic 3D microscopy data.")
    parser.add_argument("--output_dir", type=str, default="data", help="Output root directory")
    parser.add_argument("--num_volumes", type=int, default=5, help="Number of volumes to generate")
    parser.add_argument("--shape", type=int, nargs=3, default=[64, 64, 64], help="Volume dimensions (D H W)")
    parser.add_argument("--num_cells", type=int, default=8, help="Cells per volume")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    raw_dir = Path(args.output_dir) / "raw"
    label_dir = Path(args.output_dir) / "processed"

    raw_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating {args.num_volumes} synthetic volumes of shape {tuple(args.shape)}...")

    for i in range(args.num_volumes):
        vol_seed = args.seed + i
        raw, label = generate_synthetic_volume(
            shape=tuple(args.shape),
            num_cells=args.num_cells,
            seed=vol_seed
        )

        raw_path = raw_dir / f"synthetic_vol_{i+1:02d}.npy"
        label_path = label_dir / f"synthetic_vol_{i+1:02d}.npy"

        np.save(raw_path, raw)
        np.save(label_path, label)

        print(f"  Created {raw_path} and {label_path}")

    print("Done!")


if __name__ == "__main__":
    main()

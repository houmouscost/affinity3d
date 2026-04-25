#!/usr/bin/env python3
"""
Master experiment runner for Affinity3D.

Usage:
    python scripts/run_all.py --config configs/config.yaml
    python scripts/run_all.py --all            # Run all experiments
    python scripts/run_all.py --dry-run        # Show what would run
"""

import argparse
import subprocess
import sys
from pathlib import Path

EXPERIMENTS = [
    # Main experiments
    {"name": "affinity3d_main", "config": "configs/config.yaml"},
    {"name": "affinity3d_small", "config": None, "overrides": {"model": "affinity3d_small", "output_dir": "results/affinity3d_small"}},
    {"name": "affinity3d_large", "config": None, "overrides": {"model": "affinity3d_large", "output_dir": "results/affinity3d_large"}},

    # Ablations
    {"name": "ablation_brightness", "config": "configs/ablation_brightness.yaml"},
    {"name": "ablation_no_consistency", "config": "configs/config.yaml", "overrides": {"beta": 0.0, "output_dir": "results/ablation_no_consistency"}},
    {"name": "ablation_radius1", "config": "configs/config.yaml", "overrides": {"affinity_radius": 1, "output_dir": "results/ablation_radius1"}},
    {"name": "ablation_radius3", "config": "configs/config.yaml", "overrides": {"affinity_radius": 3, "output_dir": "results/ablation_radius3"}},

    # Data efficiency (replicate CellSeg3D's 10/20/60/80% analysis)
    {"name": "data_eff_10pct", "config": "configs/config.yaml", "overrides": {"epochs": 50, "output_dir": "results/data_eff_10pct"}},
    {"name": "data_eff_20pct", "config": "configs/config.yaml", "overrides": {"epochs": 50, "output_dir": "results/data_eff_20pct"}},
    {"name": "data_eff_60pct", "config": "configs/config.yaml", "overrides": {"epochs": 50, "output_dir": "results/data_eff_60pct"}},
    {"name": "data_eff_80pct", "config": "configs/config.yaml", "overrides": {"epochs": 50, "output_dir": "results/data_eff_80pct"}},
]


def run_experiment(exp, dry_run=False):
    """Run a single experiment."""
    cmd = [sys.executable, "scripts/train.py"]

    if exp.get("config"):
        cmd.extend(["--config", exp["config"]])

    if exp.get("overrides"):
        for k, v in exp["overrides"].items():
            cmd.extend([f"--{k}", str(v)])

    print(f"\n{'[DRY RUN] ' if dry_run else ''}Running: {exp['name']}")
    print(f"  Command: {' '.join(cmd)}")

    if not dry_run:
        result = subprocess.run(cmd, cwd=Path(__file__).parent.parent)
        if result.returncode != 0:
            print(f"  FAILED with return code {result.returncode}")
            return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, help="Single config to run")
    parser.add_argument("--all", action="store_true", help="Run all experiments")
    parser.add_argument("--dry-run", action="store_true", help="Show what would run")
    args = parser.parse_args()

    if args.config:
        run_experiment({"name": "custom", "config": args.config}, dry_run=args.dry_run)
    elif args.all:
        for exp in EXPERIMENTS:
            run_experiment(exp, dry_run=args.dry_run)
    else:
        print("Specify --config or --all. Use --dry-run to preview.")


if __name__ == "__main__":
    main()

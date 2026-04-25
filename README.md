# Affinity3D: Learned Affinity Graphs for Self-Supervised 3D Microscopy Segmentation

Repository for the paper **"Affinity3D: Learned Affinity Graphs for Self-Supervised 3D Cell Segmentation in Fluorescence Microscopy"**.

## Core Idea

CellSeg3D (Achard et al., eLife 2024) proved self-supervised 3D segmentation works using brightness-based SoftNCuts. But brightness-based affinities cannot distinguish cells from artifacts, miss low-contrast cells, and require manual sigma tuning per modality.

**Affinity3D replaces hand-crafted brightness affinities with learned voxel affinities**, enabling:
- Artifact-aware segmentation without labels
- Low-contrast cell detection
- Cross-modality transfer without hyperparameter tuning

## Architecture

```
Input Volume → 3D U-Net Encoder → Voxel Embeddings
                                    ├→ AffinityHead (MLP) → Learned Affinity Graph
                                    │      └→ Differentiable SoftNCuts → Segmentation
                                    └→ Reconstruction Decoder → Self-Supervision Signal
```

**Three self-supervised losses (no labels required):**
1. **Learned SoftNCuts** — normalized cuts on learned affinity graph
2. **Affinity Consistency** — contrastive loss using intensity pseudo-labels
3. **Reconstruction** — volume reconstruction from bottleneck

## Quick Start

```bash
# Install
pip install torch torchvision monai scipy scikit-image tifffile pyyaml tensorboard

# Train
python scripts/train.py --config configs/config.yaml

# Evaluate
python scripts/evaluate.py --checkpoint results/best_model.pt --data_dir data/

# Run tests
pytest tests/ -v
```

## Project Structure

```
src/
  models/          # Encoder3D, Decoder3D, AffinityHead, Affinity3DNet
  losses/          # LearnedSoftNCuts, AffinityConsistency, Reconstruction, Combined
  data/            # Dataset loader, preprocessing
  evaluation/      # Dice, instance F1, IoU, matching
  utils/           # Seed, device, I/O
  train.py         # Main training loop
configs/           # YAML configs for experiments
scripts/           # Training, evaluation, experiment runner
tests/             # Unit tests
docs/              # Experiment design, manuscript prompt
```

## Datasets

- **CellSeg3D benchmark** (mesoSPIM, TPH2-tdTomato, 2632 cells) — primary comparison
- **c-FOS stained tissue** — low-contrast test
- **Platynereis nuclei** — cross-organism transfer
- **Mouse skull nuclei** — cross-modality transfer

## Target Venues

MICCAI 2026 / NeurIPS 2026 / ECCV 2026

## Citation

```bibtex
@article{affinity3d2026,
  title={Affinity3D: Learned Affinity Graphs for Self-Supervised 3D Cell Segmentation in Fluorescence Microscopy},
  author={[Authors]},
  journal={[Venue]},
  year={2026}
}
```

## License

MIT

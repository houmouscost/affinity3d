# Affinity3D: Experiment Design

## Claims → Experiments Mapping

| # | Claim | Experiment | Expected Evidence | Paper Section |
|---|-------|-----------|-------------------|---------------|
| 1 | Learned affinities outperform brightness affinities for 3D cell segmentation | Train Affinity3D vs CellSeg3D (WNet3D brightness baseline) on same data. Compare Dice + F1. | Dice improvement ≥0.05 on artifact-containing volumes. On-par or better on clean volumes. | §4.1 |
| 2 | Affinity3D handles artifacts without manual filtering | Evaluate on visual cortex volume (contains artifacts). Compare with/without artifact removal. | Affinity3D (no filtering) ≈ CellSeg3D (with filtering). CellSeg3D (no filtering) significantly worse. | §4.2 |
| 3 | Learned affinities enable zero-shot transfer without sigma tuning | Train on mesoSPIM TPH2 data. Test on Platynereis, mouse skull nuclei, c-FOS — no hyperparameter changes. | Affinity3D matches or exceeds CellSeg3D zero-shot on all datasets. No manual sigma adjustment needed. | §4.3 |
| 4 | Affinity consistency loss improves affinity quality | Ablation: train with/without consistency loss. Compare learned affinity maps to pseudo-labels. | With consistency: affinity precision ≥0.85. Without: ≤0.70. Segmentation Dice improves ≥0.03. | §4.4 |
| 5 | Affinity3D is competitive with supervised methods in low-data regime | Replicate CellSeg3D's 10/20/60/80% training data analysis. Add Affinity3D (uses 0 labels). | Affinity3D (0 labels) ≥ SwinUNetR (10% labels) in Dice. Gap narrows at 80%. | §4.5 |
| 6 | WNet3D-generated labels can train a supervised model to near-full-supervision quality | Use Affinity3D (not WNet3D) to generate labels → train SwinUNetR. Compare to fully supervised. | Affinity3D→SwinUNetR F1 not significantly different from supervised SwinUNetR. | §4.6 |

## Detailed Experiment Specifications

### Exp 1: Main Comparison (Claims 1, 2)

**Models:**
- Affinity3D (ours) — MLP affinity, radius=2, all losses
- Affinity3D (cosine) — cosine affinity variant
- CellSeg3D / WNet3D (reimplemented, brightness SoftNCuts)
- SwinUNetR (supervised upper bound)
- SegResNet (supervised)
- Cellpose3D (supervised)
- StarDist-3D (supervised)

**Protocol:**
- Train/test splits: 3 subsets matching CellSeg3D (S1 volumes for train, V1 held out, etc.)
- 3 random seeds per model
- 50 epochs, no early stopping
- Evaluate: Dice (semantic) + F1 vs IoU thresholds (instance)
- Statistical test: Kruskal-Wallis + Conover-Iman post-hoc (matching CellSeg3D's protocol)

**Metrics:**
- Dice coefficient (semantic segmentation)
- F1 at IoU thresholds 0.1–0.9
- Mean F1 across thresholds

**Expected compute:** ~50 GPU-hours (A100)

### Exp 2: Artifact Robustness (Claim 2)

**Data:** Visual cortex volume (V1) from CellSeg3D dataset, which contains clearing artifacts

**Conditions:**
1. Affinity3D — raw prediction, no artifact filtering
2. CellSeg3D — raw prediction, no filtering
3. CellSeg3D — with artifact slice removal (their recommended approach)

**Metrics:**
- Dice on full V1 volume (including artifact regions)
- Dice on V1 with artifact regions removed (fair comparison)
- Visual qualitative comparison

### Exp 3: Zero-Shot Transfer (Claim 3)

**Setup:** Pretrain Affinity3D on TPH2-tdTomato mesoSPIM data only. Apply to:
1. Platynereis nuclei (confocal, spherical cells)
2. Mouse skull bone nuclei (confocal)
3. c-FOS stained tissue (mesoSPIM, low SNR, antibody staining)

**No retraining, no hyperparameter changes.** Compare with CellSeg3D's reported zero-shot results.

**Metrics:** F1 vs IoU (same as CellSeg3D Figure 2b)

### Exp 4: Ablation Study (Claim 4)

**Ablation conditions:**
| ID | Affinity Type | Consistency Loss | Radius |
|----|--------------|-------------------|--------|
| A1 | MLP (learned) | Yes | 2 |
| A2 | MLP (learned) | No | 2 |
| A3 | Cosine | Yes | 2 |
| A4 | Cosine | No | 2 |
| A5 | Brightness (CellSeg3D) | N/A | 2 |
| A6 | MLP (learned) | Yes | 1 |
| A7 | MLP (learned) | Yes | 3 |

**Metrics:** Dice + F1, plus affinity precision/recall against pseudo-labels

### Exp 5: Data Efficiency (Claim 5)

**Protocol:** Match CellSeg3D exactly.
- Supervised models: train on 10%, 20%, 60%, 80% of labeled data
- Affinity3D: train on same % of raw data, 0 labels
- WNet3D: train on same % of raw data, 0 labels (CellSeg3D baseline)

**Plot:** Dice vs % training data (replicate CellSeg3D Figure 1f)

### Exp 6: Pseudo-Label Quality (Claim 6)

**Protocol:** Match CellSeg3D Figure 1g.
1. Train Affinity3D on raw data → generate 3D labels
2. Train SwinUNetR using Affinity3D labels
3. Compare to: supervised SwinUNetR, CellSeg3D→SwinUNetR

**Metrics:** F1 vs IoU (instance segmentation)

## Compute Budget Estimate

| Experiment | GPU-Hours (A100) |
|-----------|-----------------|
| Exp 1 (main comparison) | 30 |
| Exp 2 (artifacts) | 5 |
| Exp 3 (zero-shot) | 2 |
| Exp 4 (ablations) | 20 |
| Exp 5 (data efficiency) | 15 |
| Exp 6 (pseudo-labels) | 10 |
| **Total** | **~82 GPU-hours** |

## Timeline

- **Weeks 1-2:** Implement + debug Affinity3D. Verify training converges on small data.
- **Week 3:** Run Exp 1 + 2 (main results). Run baselines.
- **Week 4:** Run Exp 3 (zero-shot) + Exp 4 (ablations).
- **Week 5:** Run Exp 5 + 6 (data efficiency + pseudo-labels).
- **Week 6:** Write paper. Generate figures.
- **Week 7:** Revise. Submit.

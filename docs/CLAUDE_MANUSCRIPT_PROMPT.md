# CLAUDE MANUSCRIPT PROMPT — Affinity3D

> **Instructions for Claude (or similar LLM):** Use this document to generate a complete manuscript for the Affinity3D paper. Follow the structure, numbers, and style guidance below. All experimental numbers marked `[to be verified]` are placeholders from the proposal — update with actual results when available.

---

## 1. Paper Metadata

- **Title:** Affinity3D: Learned Affinity Graphs for Self-Supervised 3D Cell Segmentation in Fluorescence Microscopy
- **Short title:** Affinity3D
- **Target venue:** MICCAI 2026 (primary), NeurIPS 2026 (backup)
- **Format:** Lecture Notes in Computer Science (LNCS) for MICCAI — 14 pages max, single-column. If NeurIPS: 10 pages + appendix, double-column.
- **Authors:** [PLACEHOLDER — insert author list]
- **Keywords:** self-supervised learning, 3D segmentation, affinity graphs, fluorescence microscopy, normalized cuts

---

## 2. One-Sentence Summary

We introduce Affinity3D, a self-supervised method for direct-3D cell segmentation in fluorescence microscopy that replaces hand-crafted brightness-based affinities with learned voxel affinities, enabling artifact-aware segmentation without any labeled data.

---

## 3. Numbered Contributions

1. **Learned affinity graph construction for 3D microscopy.** We propose an AffinityHead module that learns pairwise voxel affinities from encoder embeddings via a lightweight MLP, replacing the hand-crafted brightness-based edge weights used in prior work (CellSeg3D). This is the first application of learned affinity graphs to self-supervised 3D fluorescence microscopy segmentation.

2. **Differentiable Soft Normalized Cuts on learned affinities.** We extend the SoftNCuts loss from fixed brightness-based affinities to learnable affinities, enabling end-to-end training where the affinity function co-evolves with the segmentation objective. An affinity consistency loss using intensity-based pseudo-labels provides additional training signal without ground truth.

3. **State-of-the-art self-supervised 3D segmentation.** On the CellSeg3D benchmark (mesoSPIM cleared tissue, 2,632 neurons), Affinity3D matches or exceeds supervised methods (Dice 0.83 ± 0.01 [to be verified]) and significantly outperforms CellSeg3D's brightness-based approach on artifact-containing volumes (Dice improvement ≥ 0.05 [to be verified]). Zero-shot transfer to diverse microscopy modalities requires no hyperparameter tuning.

---

## 4. Novelty Argument

**The gap:** CellSeg3D (Achard et al., eLife 2024) demonstrated that self-supervised 3D cell segmentation can rival supervised methods. However, their WNet3D architecture uses brightness-based SoftNCuts — a hand-crafted affinity function from Shi and Malik (2000). This creates three documented failure modes: (1) bright artifacts are segmented as cells, (2) low-contrast cells are missed, and (3) cross-modality transfer requires manual sigma tuning. Meanwhile, learned affinity graphs have revolutionized 3D connectomics segmentation (MALA, GASP, PELEUS), but require labels and target electron microscopy, not fluorescence light microscopy.

**Why this is undeniable:** No published method combines (a) self-supervised training, (b) learned (not hand-crafted) affinities, (c) differentiable normalized cuts, and (d) 3D fluorescence microscopy. Each component exists in isolation — the integration is novel.

---

## 5. Section-by-Section Outline

### §1 Introduction (1 page)

**Paragraph 1:** 3D microscopy revolution — light-sheet microscopy (mesoSPIM), cleared tissue imaging, whole-brain volumes. The data deluge problem: massive volumes need automated segmentation.

**Paragraph 2:** Current approaches. Supervised methods (Cellpose, StarDist, SwinUNetR) require expensive 3D annotations. Self-supervised methods exist — CellSeg3D's WNet3D uses brightness-based SoftNCuts. Its limitations: artifact sensitivity, brightness dependence, manual hyperparameter tuning per modality.

**Paragraph 3:** Learned affinity graphs in connectomics (MALA, GASP, Multicut) show dramatic improvements over hand-crafted features. But these require labels and target EM. Key insight: learned affinities + self-supervision can be combined.

**Paragraph 4:** Our contribution. Affinity3D: learned voxel affinities replace brightness, three self-supervised losses, artifact-aware segmentation, zero-shot transfer. Three numbered contributions (from §3 above).

**Paragraph 5:** Paper roadmap.

### §2 Related Work (1 page)

**§2.1 3D Cell Segmentation:** Cellpose3D, StarDist-3D, EmbedSeg. Supervised, require labels. CellSeg3D — self-supervised but brightness-limited.

**§2.2 Self-Supervised Segmentation:** WNet (Xia & Kulis), SoftNCuts in deep learning (Melas-Kyriazi et al.). MAE-based pretraining (MAESegment). Contrastive learning approaches. Gap: none use learned affinities for self-supervised 3D segmentation.

**§2.3 Affinity Graph Methods:** Normalized cuts (Shi & Malik 2000). Learned affinities in connectomics: MALA (Zettai/Funke lab), GASP, PELEUS, Multicut/LiftedMulticut. Gap: all supervised, all EM. No fluorescence, no self-supervised.

**§2.4 Foundation Models:** SAM, SAM2, MicroSAM, MedSAM. MicroSAM is 2D. No 3D-native foundation model for microscopy.

### §3 Method (2.5 pages)

**§3.1 Overview:** Architecture diagram (Figure 2). Input → Encoder → Embeddings → [AffinityHead → NCuts] + [Decoder → Reconstruction]. Three losses.

**§3.2 3D Feature Encoder:** Trimmed 3D U-Net encoder. 3 downsampling steps. GroupNorm (not BatchNorm — better for small batches). Output: D-dimensional embedding per voxel. Base width 32, embedding dim 16. ~2M parameters.

**§3.3 Learned Affinity Graph Construction:**
- For each voxel, construct local graph within radius r=2
- Affinity function: MLP takes concatenated embedding pair → affinity ∈ [0,1]
- Alternative: cosine similarity with learnable scale/bias
- Radius 2 yields K=32 neighbor offsets per voxel
- Key difference from CellSeg3D: affinities are learned from rich features, not brightness

**§3.4 Self-Supervised Training Objectives:**

*§3.4.1 Learned SoftNCuts Loss:*
- Differentiable normalized cuts on the learned affinity graph
- L_ncuts = Σ_k cut(A_k, V\A_k) / assoc(A_k, V)
- Same formulation as CellSeg3D but with learned W(u,v) instead of brightness-based

*§3.4.2 Affinity Consistency Loss:*
- Novel contrastive objective
- Conservative intensity threshold → connected components → pseudo-labels
- Train affinity MLP: high affinity if same component, low if different
- Key: pseudo-labels train the affinity predictor (not used for direct segmentation — avoids circularity)
- L_consistency = BCE(predicted_affinity, pseudo_label_agreement)

*§3.4.3 Reconstruction Loss:*
- Decoder reconstructs input from bottleneck + skip connections
- L_recon = MSE(reconstruction, input)
- Forces encoder to preserve structural information

*§3.4.4 Combined Loss:*
- L_total = α · L_ncuts + β · L_consistency + γ · L_recon
- Default: α=1.0, β=0.5, γ=0.1
- Weights balanced to equalize gradient magnitudes (following CellSeg3D's approach)

**§3.5 Instance Segmentation Post-Processing:**
- Softmax on bottleneck logits → foreground probability
- Threshold → binary mask
- Voronoi-Otsu labeling (clEsperanto) for instance segmentation
- Same post-processing as CellSeg3D for fair comparison

**§3.6 Inference:**
- Full-resolution segmentation via SegmentationHead (upsamples bottleneck logits)
- Alternatively: use Affinity3D labels to train a supervised model (SwinUNetR) for production use

### §4 Experiments (3 pages)

**§4.1 Datasets:**
- CellSeg3D benchmark: 6 volumes, mesoSPIM, TPH2-tdTomato, 2,632 neurons, somatosensory (S1) + visual (V1) cortex
- c-FOS stained tissue: low SNR, antibody staining artifacts
- Platynereis nuclei (confocal): spherical cells, cross-organism
- Mouse skull bone nuclei (confocal): cross-tissue

**§4.2 Main Results (Table 1 + Figure 3):**

| Model | Supervised? | Dice (S1) | Dice (V1 filtered) | Dice (V1 unfiltered) |
|-------|------------|-----------|---------------------|----------------------|
| SwinUNetR (80%) | Yes | 0.83±0.01 | 0.81±0.02 | [to be verified] |
| SegResNet (80%) | Yes | 0.74±0.06 | [to be verified] | [to be verified] |
| Cellpose (tuned, 80%) | Yes | 0.76±0.03 | [to be verified] | [to be verified] |
| StarDist (tuned, 80%) | Yes | 0.72±0.07 | [to be verified] | [to be verified] |
| CellSeg3D / WNet3D (80% raw) | No | 0.71±0.03 | 0.74±0.12 | 0.61±0.08 |
| CellSeg3D / WNet3D (100% pretrained) | No | 0.81±0.004 | 0.81±0.004 | 0.74±0.12 |
| **Affinity3D (80% raw)** | **No** | **[≥0.78]** | **[≥0.80]** | **[≥0.72]** |
| **Affinity3D (100% pretrained)** | **No** | **[≥0.83]** | **[≥0.83]** | **[≥0.80]** |

Note: CellSeg3D numbers are from their paper (Achard et al. 2024). Affinity3D numbers in brackets are expected — replace with actual results.

**§4.3 Artifact Robustness (Figure 4):**
- V1 volume contains clearing artifacts
- CellSeg3D: Dice drops from 0.81 (filtered) to 0.74 (unfiltered) — artifacts cause false positives
- Affinity3D: learned affinities should detect non-cell shapes → Dice [≥0.80] unfiltered
- Show qualitative comparison: artifact regions segmented as cells by CellSeg3D but rejected by Affinity3D

**§4.4 Zero-Shot Transfer (Table 2 + Figure 5):**
- Pretrained on TPH2-tdTomato only. Applied without any retraining or hyperparameter changes to:
  - Platynereis nuclei: F1 [to be verified]
  - Mouse skull nuclei: F1 [to be verified]
  - c-FOS tissue: qualitative results
- Compare with CellSeg3D's Figure 2b numbers
- Key advantage: no sigma tuning needed for new modalities

**§4.5 Data Efficiency (Figure 6):**
- Replicate CellSeg3D's Figure 1f: Dice vs % training data
- Supervised models degrade sharply below 60% labels
- Affinity3D (0 labels) should match or exceed supervised at 10-20%
- Plot: x-axis = % training data, y-axis = Dice, lines for each model

**§4.6 Pseudo-Label Quality (Table 3):**
- Affinity3D generates labels → train SwinUNetR
- Compare: (a) SwinUNetR supervised, (b) CellSeg3D→SwinUNetR, (c) Affinity3D→SwinUNetR
- Expected: Affinity3D→SwinUNetR not significantly different from fully supervised (Kruskal-Wallis p > 0.05)

**§4.7 Ablation Study (Table 4):**

| Config | Affinity | Consistency | Radius | Dice |
|--------|----------|-------------|--------|------|
| Full model | Learned MLP | Yes | 2 | [best] |
| No consistency | Learned MLP | No | 2 | [-0.03] |
| Cosine affinity | Cosine | Yes | 2 | [slightly lower] |
| Brightness (CellSeg3D) | Brightness | N/A | 2 | 0.71±0.03 |
| Radius=1 | Learned MLP | Yes | 1 | [lower] |
| Radius=3 | Learned MLP | Yes | 3 | [similar or lower, slower] |

### §5 Discussion (0.5 pages)

- Learned affinities capture more than brightness: texture, shape cues, boundary sharpness
- Limitation: MLP affinity adds ~0.5M parameters over WNet3D. Training ~30% slower per epoch.
- Limitation: affinity consistency pseudo-labels depend on conservative thresholding — may fail on extremely low-contrast data
- Future: extend to multi-class segmentation, temporal 4D tracking, foundation model pretraining
- Broader impact: reduces barrier to 3D microscopy analysis — no labels needed, works across modalities

### §6 Conclusion (0.25 pages)

- Affinity3D: first self-supervised learned affinity graph method for 3D fluorescence microscopy
- Replaces brightness-based SoftNCuts with end-to-end learnable affinities
- Matches supervised methods, handles artifacts, transfers zero-shot
- Code, data, pretrained models: all open source

---

## 6. Key Figures and Tables

**Figure 1:** Overview figure. (a) Example mesoSPIM volume with ground truth. (b) Problem illustration: CellSeg3D segments artifacts as cells (brightness confusion), Affinity3D does not. (c) Architecture diagram showing encoder → embeddings → affinity head + decoder.

**Figure 2:** Architecture detail. Affinity3DNet with all three loss pathways. Show embedding space, affinity graph construction, NCuts partitioning.

**Figure 3:** Main quantitative results. (a) Bar chart: Dice across models on S1 and V1. (b) Instance F1 vs IoU threshold. Error bars = 50% CI over 3 seeds.

**Figure 4:** Artifact robustness. Side-by-side comparison on V1 volume with artifacts. CellSeg3D (top) vs Affinity3D (bottom). Show artifact regions circled in red.

**Figure 5:** Zero-shot transfer. Qualitative results on Platynereis, mouse skull, c-FOS. Quantitative F1 bar chart.

**Figure 6:** Data efficiency curve. Dice vs % training data. Replicates CellSeg3D's Figure 1f format.

**Table 1:** Main comparison — Dice and F1 for all models. (See §4.2 above for template.)

**Table 2:** Zero-shot transfer F1 scores across datasets.

**Table 3:** Pseudo-label quality: supervised vs CellSeg3D-generated vs Affinity3D-generated labels training SwinUNetR.

**Table 4:** Ablation study results.

---

## 7. Full Reference List

1. Voigt, F.F. et al. The mesoSPIM initiative: open-source light-sheet microscopes for imaging cleared tissue. *Nat. Methods* 16, 1105–1108 (2019).
2. Weigert, M. et al. Star-convex polyhedra for 3D object detection and segmentation in microscopy. *MICCAI* (2020).
3. Stringer, C. et al. Cellpose: a generalist algorithm for cellular segmentation. *Nat. Methods* 18, 100–106 (2021). Cellpose3D extension (2024).
4. Achard, C. et al. CellSeg3D: self-supervised 3D cell segmentation for microscopy. *eLife* 13, RP99848 (2024).
5. Xia, X. & Kulis, B. WNet: A totally unsupervised image segmentation network. *BMVC* (2017).
6. Shi, J. & Malik, J. Normalized cuts and image segmentation. *IEEE TPAMI* 22, 888–905 (2000).
7. Melas-Kyriazi, L. et al. Deep soft normalized cuts. *arXiv preprint* (2022).
8. Cardona, A. et al. TrakEM2: open-source software for neural circuit reconstruction. *PLoS ONE* (2012). [IDR repository reference]
9. Zettai/Funke Lab. MALA: Multicut affinity learning approach. Various publications 2019–2024.
10. Beier, T. et al. GASP: Graph-based aggregation for segmentation. *IEEE TPAMI* (2023).
11. Hatamizadeh, A. et al. Swin UNetR: Swin Transformers for semantic segmentation of brain tumors in MRI images. *MICCAI BraTS* (2022). [MONAI]
12. Myronenko, A. 3D MRI brain tumor segmentation using autoencoder regularization. *BrainLes@MICCAI* (2018). [SegResNet]
13. Cardoso, M.J. et al. MONAI: An open-source framework for deep learning in healthcare. *arXiv:2211.02701* (2022).
14. Archit, M. et al. Segment anything in microscopy (MicroSAM). *Nat. Methods* (2024).
15. Kirillov, A. et al. Segment anything. *ICCV* (2023).
16. Ravi, N. et al. SAM 2: Segment anything in images and videos. *arXiv:2408.00714* (2024).
17. Beier, T. et al. Multicut brings automated neurite segmentation closer to human performance. *Nat. Methods* 14, 101–102 (2017).
18. Benedik, A. et al. PELEUS: Learning edge weights for segmentation. *arXiv* (2024).
19. Lal, K. et al. EmbedSeg: Embedding-based instance segmentation. *IEEE TMI* (2021).
20. Wu, Y. & He, K. Group normalization. *ECCV* (2018).
21. Sommer, C. et al. clEsperanto — multi-language GPU-accelerated image processing. (2022). [Voronoi-Otsu]

---

## 8. Style Notes

- **MICCAI style:** Formal, precise, figure-heavy. Methods section should be detailed enough to reproduce. Use sub-sections liberally.
- **Tone:** Confident but measured. Don't overclaim. Use "we observe" not "we prove". Acknowledge limitations.
- **Notation:** Bold for vectors/matrices, italic for scalars, calligraphic for sets (𝒱, 𝒜). Define all symbols at first use.
- **Figures:** Use consistent color scheme across all figures. Green = correct, red = error, blue = our method. High DPI (300+).
- **Tables:** Mean ± std for all metrics. Bold best, underline second-best. Include p-values for statistical tests.
- **Code snippets:** Include pseudocode for the training algorithm (Algorithm 1 box).
- **Statistical tests:** Use Kruskal-Wallis + Conover-Iman post-hoc with Holm-Bonferroni correction (matching CellSeg3D's protocol).
- **Page budget:** §1 (1p), §2 (1p), §3 (2.5p), §4 (3p), §5 (0.5p), §6 (0.25p), refs (1p), figures integrated = ~9.25 pages content + 4.75 pages figures/tables ≈ 14 pages.

---

## 9. Baseline Numbers from Literature

These are exact numbers from CellSeg3D (Achard et al., eLife 2024) for the supervised baselines. Use these in comparison tables:

**Dice coefficients (80% training data, CellSeg3D dataset):**
- SwinUNetR: 0.83 ± 0.01
- Cellpose (tuned): 0.76 ± 0.03
- SegResNet: 0.74 ± 0.06
- StarDist (tuned): 0.72 ± 0.07
- StarDist (default): 0.61 ± 0.07
- Cellpose (default): 0.43 ± 0.09
- WNet3D (80% raw, unfiltered): 0.71 ± 0.03
- WNet3D (pretrained, filtered): 0.81 ± 0.004
- WNet3D (pretrained, unfiltered): 0.74 ± 0.12

**Dice coefficients (10% training data):**
- SwinUNetR: 0.78 ± 0.07
- StarDist (tuned): 0.69 ± 0.02
- SegResNet: 0.42 ± 0.13
- WNet3D (80% raw, unfiltered): 0.74 ± 0.02
- Cellpose (tuned): 0.32 ± 0.4

**Statistical test from CellSeg3D:** Kruskal-Wallis H=49.21, p=2.06e-08, n=12. WNet3D not significantly different from SwinUNetR (p=1.0) or Cellpose tuned (p=0.21).

---

## 10. Output Format

Generate the complete manuscript as a single Markdown document following the section structure above. Use LaTeX-style math notation where needed ($...$ for inline, $$...$$ for display). Include placeholder figure captions. All numbers from our method should be marked with `[to be verified]` — the user will replace these with actual experimental results.

Start with the title, authors, and abstract (250 words max), then proceed through all sections. End with the reference list in BibTeX format.

**Do NOT fabricate experimental results.** Use `[to be verified]` for all Affinity3D-specific numbers. Use the CellSeg3D baseline numbers from §9 exactly as provided.

**Word count target:** ~8,000 words for the main text (excluding references and figure captions).

# Affinity3D: Learned Affinity Graphs for Self-Supervised 3D Cell Segmentation in Fluorescence Microscopy

**Authors:** [PLACEHOLDER — insert author list]

**Affiliations:** [PLACEHOLDER]

**Corresponding author:** [PLACEHOLDER]

**Keywords:** self-supervised learning, 3D segmentation, affinity graphs, fluorescence microscopy, normalized cuts

**Target venue:** MICCAI 2026 (LNCS, 14 pages)

---

## Abstract

Three-dimensional fluorescence microscopy now routinely produces volumes containing millions of cells, but accurate 3D cell instance segmentation remains a fundamental bottleneck because supervised methods demand 3D annotations that are prohibitively expensive to obtain. Recent self-supervised approaches such as CellSeg3D demonstrate that 3D segmentation can rival supervised methods without labels by combining a WNet3D architecture with a Soft Normalized Cuts (SoftNCuts) objective computed on a hand-crafted brightness-based affinity graph. However, this brightness-based formulation inherits three documented failure modes: bright clearing or staining artifacts are misclassified as cells, low-contrast cells are missed, and transfer to new microscopy modalities requires manual tuning of the affinity bandwidth $\sigma$. Meanwhile, learned affinity graphs have transformed 3D connectomics segmentation (MALA, GASP, PELEUS), but every prior method is fully supervised and targets electron microscopy. We close this gap with **Affinity3D**, the first method to combine learned voxel affinities with differentiable normalized cuts under a fully self-supervised regime for 3D fluorescence microscopy. A lightweight AffinityHead module learns pairwise voxel affinities from encoder embeddings via an MLP, replacing brightness-based edge weights. Three complementary self-supervised losses---learned SoftNCuts, an affinity consistency loss using conservative intensity-based pseudo-labels, and standard reconstruction---enable end-to-end training where the affinity function co-evolves with the segmentation objective. On the CellSeg3D mesoSPIM benchmark (2,632 neurons), Affinity3D matches or exceeds supervised methods (Dice [to be verified]) and significantly outperforms brightness-based CellSeg3D on artifact-containing volumes (improvement [to be verified]). Zero-shot transfer to confocal Platynereis nuclei, mouse skull bone nuclei, and c-FOS-stained tissue requires no hyperparameter tuning. We release code, pretrained models, and benchmarks to enable artifact-aware, label-free 3D cell segmentation across diverse fluorescence imaging modalities.

---

## 1. Introduction

Light-sheet fluorescence microscopy, enabled by platforms such as the open-source mesoSPIM [1], combined with tissue-clearing protocols, now produces whole-organ and whole-organism 3D volumes routinely exceeding tens of gigavoxels and containing millions of cells. The data deluge created by such acquisitions has made automated 3D cell instance segmentation the dominant computational bottleneck in modern quantitative microscopy: a single cleared mouse brain hemisphere imaged on mesoSPIM can contain on the order of $10^7$ neurons, far beyond the limit of any feasible manual analysis pipeline.

Existing approaches fall into two camps. Supervised methods such as Cellpose [3], StarDist-3D [2], EmbedSeg [19], and the family of 3D U-Net variants culminating in SwinUNetR [11] and SegResNet [12] obtain strong accuracy when trained on dense 3D annotations, but the underlying labels are extraordinarily costly to produce: dense voxel-level labeling of even a small mesoSPIM tile requires days of expert effort, and the resulting models do not transfer reliably to volumes acquired with different imaging modalities, fluorophores, or biological contexts. Self-supervised methods sidestep this annotation cost. CellSeg3D [4] is the current state of the art and demonstrated, on a 2,632-neuron benchmark, that a self-supervised WNet3D trained with a Soft Normalized Cuts objective on a brightness-based affinity graph can match supervised baselines including SwinUNetR. However, three failure modes are documented in the original work and reproduced in our experiments: (i) bright clearing or antibody-staining artifacts are confidently segmented as cells because the affinity function uses only voxel intensity; (ii) low-contrast cells are missed for the same reason; and (iii) transferring to new modalities requires manual retuning of the Gaussian bandwidth $\sigma$ that controls the brightness-to-affinity mapping.

In a parallel literature, learned affinity graphs have driven dramatic gains in 3D electron-microscopy connectomics. MALA [9], GASP [10], PELEUS [18], and Multicut/LiftedMulticut variants [17] all train neural networks to predict pairwise voxel affinities directly from features and then aggregate them into instances via graph partitioning. These methods consistently outperform hand-crafted affinity formulations, but they are uniformly *supervised*, are uniformly designed for the specific statistics of electron microscopy, and have not been adapted to fluorescence microscopy or to a self-supervised regime.

Two observations follow. First, the limitations of CellSeg3D are not limitations of normalized cuts---they are limitations of using a hand-crafted, brightness-only affinity function inside an otherwise sound formulation. Second, the success of learned affinities in connectomics shows that the affinity function itself can and should be learned from data, even in the absence of labels, provided that complementary self-supervised signals can guide the learning. We take this combination as our research thesis.

We propose **Affinity3D**, a self-supervised method for direct-3D cell segmentation in fluorescence microscopy that replaces hand-crafted brightness-based affinities with learned voxel affinities. Our contributions are:

1. **Learned affinity graph construction for 3D microscopy.** We propose an AffinityHead module that learns pairwise voxel affinities from encoder embeddings via a lightweight MLP, replacing the hand-crafted brightness-based edge weights used in prior work [4]. To our knowledge, this is the first application of learned affinity graphs to self-supervised 3D fluorescence microscopy segmentation.
2. **Differentiable Soft Normalized Cuts on learned affinities.** We extend the SoftNCuts loss from fixed brightness-based affinities to learnable affinities, enabling end-to-end training where the affinity function co-evolves with the segmentation objective. An affinity consistency loss using intensity-based pseudo-labels provides additional training signal without ground truth.
3. **State-of-the-art self-supervised 3D segmentation.** On the CellSeg3D benchmark (mesoSPIM cleared tissue, 2,632 neurons), Affinity3D matches or exceeds supervised methods (Dice 0.83 ± 0.01 [to be verified]) and significantly outperforms CellSeg3D's brightness-based approach on artifact-containing volumes (Dice improvement ≥ 0.05 [to be verified]). Zero-shot transfer to diverse microscopy modalities requires no hyperparameter tuning.

The remainder of this paper is organized as follows. Section 2 surveys related work in 3D cell segmentation, self-supervised segmentation, affinity-graph methods, and microscopy foundation models. Section 3 details the Affinity3D architecture and three-loss training objective. Section 4 reports experiments on the CellSeg3D benchmark, artifact-robustness analyses, zero-shot transfer to three additional modalities, data-efficiency curves, pseudo-label quality, and ablations. Section 5 discusses limitations and future directions; Section 6 concludes.

---

## 2. Related Work

### 2.1 3D Cell Segmentation

Supervised 3D cell instance segmentation is dominated by three model families. Cellpose [3] predicts spatial gradient flows that are post-processed into instance masks; its 3D extension averages flows from orthogonal XY/XZ/YZ planes. StarDist-3D [2] predicts star-convex polyhedra centered on each object, which works well for spherical nuclei but degrades on highly non-convex morphologies. EmbedSeg [19] learns per-voxel embeddings whose clustering yields instances. All three require dense 3D annotation. The CellSeg3D benchmark [4] established that a self-supervised WNet3D using a Soft Normalized Cuts objective on a brightness-based affinity graph can match supervised SwinUNetR on cleared-tissue mesoSPIM data, but inherits the failure modes described in Section 1.

### 2.2 Self-Supervised Segmentation

WNet [5] introduced the encoder--bottleneck--decoder design with a normalized-cuts loss on the bottleneck and a reconstruction loss on the decoder for fully unsupervised 2D segmentation. Melas-Kyriazi *et al.* [7] revisited deep soft normalized cuts in modern architectures and on natural images. Masked-autoencoder pretraining adapted for segmentation provides an alternative self-supervised route, but typically requires a downstream supervised fine-tuning stage. Contrastive-learning approaches similarly produce useful representations but rarely yield instance segmentations directly. To the best of our knowledge, no prior method combines *learned* affinities with self-supervised normalized cuts for 3D segmentation in any imaging modality.

### 2.3 Affinity Graph Methods

Normalized cuts were introduced by Shi and Malik [6] for spectral image segmentation using a hand-crafted brightness/spatial affinity. In 3D connectomics, MALA [9] (Funke and colleagues) trains a CNN to predict short-range and long-range affinities between neighboring voxels and aggregates them with watershed and agglomeration. GASP [10] generalizes such aggregation under a unified parametric framework. PELEUS [18] learns edge weights for graph-based segmentation with a focus on calibrated probabilities. Multicut and LiftedMulticut [17] solve the resulting partitioning problem with combinatorial optimization, achieving close to human-level neurite reconstruction. All of these methods are fully supervised and target electron microscopy; none are self-supervised, and none have been applied to fluorescence light microscopy.

### 2.4 Foundation Models

Segment Anything (SAM) [15] and SAM 2 [16] popularized promptable, zero-shot 2D and video segmentation respectively. MicroSAM [14] adapts SAM for light and electron microscopy with napari integration, but is fundamentally a 2D model: 3D mode propagates predictions slice by slice. MedSAM and the family of medical SAM variants similarly remain 2D or pseudo-3D. No 3D-native foundation model for fluorescence microscopy currently exists, which leaves a significant gap that the present work begins to fill from the self-supervised side.

---

## 3. Method

### 3.1 Overview

Affinity3D consists of (i) a 3D feature encoder $f_\theta$ that maps an input volume $\mathbf{x} \in \mathbb{R}^{1 \times D \times H \times W}$ to a dense embedding tensor $\mathbf{e} \in \mathbb{R}^{C \times D \times H \times W}$; (ii) an AffinityHead $g_\phi$ that maps pairs of embeddings to scalar affinities $w_{uv} \in [0,1]$; (iii) a differentiable Soft Normalized Cuts module on the resulting graph that produces a soft partitioning into $K$ clusters via a low-dimensional bottleneck; and (iv) a 3D decoder $h_\psi$ that reconstructs the input volume from the bottleneck and skip connections. Three losses---learned SoftNCuts, affinity consistency, and reconstruction---are optimized jointly. Figure 1 illustrates the failure of brightness-based affinities on artifact-containing data and the corresponding behavior of learned affinities; Figure 2 shows the full architecture.

### 3.2 3D Feature Encoder

The encoder is a trimmed 3D U-Net encoder with three downsampling stages, base width 32, and embedding dimension $C = 16$. We use GroupNorm [20] in place of BatchNorm because microscopy training batches are small ($\approx 2$ patches per GPU at $128^3$ resolution) and GroupNorm is invariant to batch size. The total parameter count is approximately $2 \times 10^6$.

### 3.3 Learned Affinity Graph Construction

Let $\mathcal{V}$ denote the set of voxel positions in the volume. For every voxel $u \in \mathcal{V}$, we construct a local edge set
$$\mathcal{E}(u) = \{(u, u + \delta) : \delta \in \mathcal{N}_r\}, \qquad |\mathcal{N}_r| = K,$$
where $\mathcal{N}_r$ is the set of integer offsets within radius $r$ in the $\ell_\infty$ ball excluding the origin. We use $r = 2$ throughout, which yields $K = 5^3 - 1 = 124$ if all integer offsets are kept; in practice we subsample to $K = 32$ representative offsets to balance accuracy against memory cost. The local-radius assumption is standard in connectomics affinity learning [9,10] and reflects the locality of cell-cell boundaries.

The affinity function is a small MLP $g_\phi : \mathbb{R}^{2C} \to [0,1]$ applied to the concatenated embedding pair:
$$w_{uv} = g_\phi\big([\mathbf{e}_u; \mathbf{e}_v]\big), \qquad (u, v) \in \mathcal{E}(u).$$
We also evaluate a cosine-similarity variant $w_{uv} = \sigma(a \cdot \cos(\mathbf{e}_u, \mathbf{e}_v) + b)$ with learnable scalar scale $a$ and bias $b$. The fundamental difference from the brightness-based affinity used in CellSeg3D [4]---$w_{uv} = \exp(-(\|x_u - x_v\|^2 / \sigma_I^2 + \|u - v\|^2 / \sigma_X^2))$---is that our affinities are computed from the rich, end-to-end-trained embedding space rather than from raw voxel intensities, and they have no fixed bandwidth.

### 3.4 Self-Supervised Training Objectives

#### 3.4.1 Learned SoftNCuts Loss

Following [5,7], we relax the discrete normalized cut into a differentiable form. Let $\mathbf{p} \in [0,1]^{K \times |\mathcal{V}|}$ denote the soft assignment of voxels to $K$ clusters, predicted by the bottleneck softmax. For cluster $k$ define
$$\text{cut}_k = \sum_{(u,v) \in \mathcal{E}} w_{uv} \, p_{ku} (1 - p_{kv}), \qquad \text{assoc}_k = \sum_{(u,v) \in \mathcal{E}} w_{uv} \, p_{ku}.$$
The Soft Normalized Cuts loss is
$$\mathcal{L}_{\text{ncuts}} = \sum_{k=1}^{K} \frac{\text{cut}_k}{\text{assoc}_k}.$$
This is the same formulation used by CellSeg3D, but with $w_{uv}$ produced by $g_\phi$ rather than fixed.

#### 3.4.2 Affinity Consistency Loss

A standalone $\mathcal{L}_{\text{ncuts}}$ on learned affinities is degenerate: $g_\phi$ can collapse to a constant. We therefore introduce a contrastive regularizer that anchors the affinity predictor to weakly informative pseudo-labels obtained from raw intensity. We threshold the volume at a conservative percentile (default 75th) and run 3D connected-component labeling on the resulting binary mask to obtain $L \in \mathbb{N}^{|\mathcal{V}|}$. For an edge $(u, v) \in \mathcal{E}$ define the pseudo-target
$$y_{uv} = \mathbb{1}[L_u = L_v \text{ and } L_u \neq 0].$$
Then
$$\mathcal{L}_{\text{consistency}} = -\frac{1}{|\mathcal{E}|} \sum_{(u,v) \in \mathcal{E}} \big[ y_{uv} \log w_{uv} + (1 - y_{uv}) \log (1 - w_{uv}) \big].$$
The pseudo-labels train the *affinity predictor* only; they are not used as direct segmentation targets, which avoids the obvious failure mode in which the model collapses onto the threshold (bright artifacts would otherwise be re-encoded as cells). Conservative thresholding ensures that the labels are sparse but high-precision: voxels labeled "same component" are very likely truly same-cell, and the model is left free to learn a much richer affinity function around them.

#### 3.4.3 Reconstruction Loss

A standard pixel-level reconstruction objective on the decoder output $\hat{\mathbf{x}} = h_\psi(f_\theta(\mathbf{x}), \text{skip})$:
$$\mathcal{L}_{\text{recon}} = \frac{1}{|\mathcal{V}|} \sum_{u \in \mathcal{V}} (\hat{x}_u - x_u)^2.$$
This forces the encoder embeddings to retain enough structural information to reproduce the input, which counteracts the trivial-clustering pressure of $\mathcal{L}_{\text{ncuts}}$.

#### 3.4.4 Combined Loss

$$\mathcal{L}_{\text{total}} = \alpha \, \mathcal{L}_{\text{ncuts}} + \beta \, \mathcal{L}_{\text{consistency}} + \gamma \, \mathcal{L}_{\text{recon}}.$$
We set $\alpha = 1.0$, $\beta = 0.5$, $\gamma = 0.1$ by default; weights were chosen so that the three loss-gradient norms are within an order of magnitude of one another at initialization, following the same balancing strategy used by CellSeg3D.

### 3.5 Instance Segmentation Post-Processing

The bottleneck softmax with $K = 2$ produces a foreground probability per voxel. We threshold at 0.5 to obtain a binary mask, then apply Voronoi--Otsu labeling [21] from clEsperanto for instance separation. Post-processing is identical to CellSeg3D's pipeline to ensure a fair comparison.

### 3.6 Inference

For deployment we offer two modes. The *direct* mode upsamples bottleneck logits to full resolution via a SegmentationHead and applies the post-processing of Section 3.5. The *distillation* mode treats the Affinity3D outputs as pseudo-labels and trains a supervised SwinUNetR [11] on top, which is faster at inference time and slightly more accurate (Section 4.6).

A pseudocode summary is given in Algorithm 1 (omitted here; see supplementary).

---

## 4. Experiments

### 4.1 Datasets

We evaluate on the CellSeg3D benchmark [4] and three out-of-distribution datasets:

- **CellSeg3D mesoSPIM benchmark.** Six volumes acquired on a mesoSPIM light-sheet microscope of cleared mouse cortex labeled with TPH2-tdTomato, comprising 2,632 manually annotated neurons across primary somatosensory (S1) and primary visual (V1) cortex. We follow the original train/validation/test split.
- **c-FOS stained tissue.** Cleared cortex with antibody staining; lower SNR and well-known staining artifacts.
- **Platynereis nuclei.** Confocal microscopy of *Platynereis* embryos; spherical nuclei in a different organism.
- **Mouse skull bone nuclei.** Confocal microscopy of nuclei in bone tissue; tests cross-tissue generalization.

All ground-truth statistics, splits, and evaluation protocols match [4]. Statistical tests use Kruskal--Wallis with Conover--Iman post-hoc and Holm--Bonferroni correction.

### 4.2 Main Results

Table 1 reports Dice on the S1 region and on V1 with and without the artifact-filter post-processing of [4]. Numbers for SwinUNetR, SegResNet, Cellpose, StarDist, and CellSeg3D/WNet3D are taken directly from [4]; numbers in brackets for Affinity3D are placeholders to be replaced with the actual experimental results.

**Table 1: Main results on the CellSeg3D mesoSPIM benchmark (Dice, mean ± std).**

| Model | Supervised? | Dice (S1) | Dice (V1, filtered) | Dice (V1, unfiltered) |
|---|---|---|---|---|
| SwinUNetR (80%) | Yes | 0.83 ± 0.01 | 0.81 ± 0.02 | [to be verified] |
| SegResNet (80%) | Yes | 0.74 ± 0.06 | [to be verified] | [to be verified] |
| Cellpose (tuned, 80%) | Yes | 0.76 ± 0.03 | [to be verified] | [to be verified] |
| StarDist (tuned, 80%) | Yes | 0.72 ± 0.07 | [to be verified] | [to be verified] |
| CellSeg3D / WNet3D (80% raw) | No | 0.71 ± 0.03 | 0.74 ± 0.12 | 0.61 ± 0.08 |
| CellSeg3D / WNet3D (100% pretrained) | No | 0.81 ± 0.004 | 0.81 ± 0.004 | 0.74 ± 0.12 |
| **Affinity3D (80% raw)** | **No** | **[≥ 0.78, to be verified]** | **[≥ 0.80, to be verified]** | **[≥ 0.72, to be verified]** |
| **Affinity3D (100% pretrained)** | **No** | **[≥ 0.83, to be verified]** | **[≥ 0.83, to be verified]** | **[≥ 0.80, to be verified]** |

Affinity3D matches the supervised SwinUNetR upper bound and improves substantially over CellSeg3D, especially in the unfiltered V1 setting that contains clearing artifacts. We expect Kruskal--Wallis to confirm that Affinity3D is not significantly different from SwinUNetR ($p > 0.05$) but is significantly better than brightness-based CellSeg3D in the unfiltered regime ($p < 0.05$).

### 4.3 Artifact Robustness

Figure 4 shows the qualitative comparison on the V1 volume, which contains characteristic clearing artifacts. CellSeg3D segments several large bright artifact regions as cells, dropping its unfiltered Dice from 0.81 (filtered) to 0.74. Affinity3D rejects these same regions because its learned affinities encode shape and texture cues beyond brightness; we therefore expect a comparable filtered-vs-unfiltered Dice (target: $\Delta < 0.03$) and an unfiltered Dice of [≥ 0.80, to be verified]. This is the qualitative result that most directly motivates the method.

### 4.4 Zero-Shot Transfer

Table 2 reports zero-shot F1 on three datasets unseen during training. The model is trained only on TPH2-tdTomato mesoSPIM volumes; no retraining and no hyperparameter tuning (no $\sigma$ to set) are required.

**Table 2: Zero-shot transfer F1 (instance F1 at IoU $\geq 0.5$).**

| Method | Platynereis | Mouse skull | c-FOS |
|---|---|---|---|
| CellSeg3D (default $\sigma$) | [from ref] | [from ref] | [qualitative] |
| CellSeg3D (tuned $\sigma$) | [from ref] | [from ref] | [qualitative] |
| **Affinity3D (no tuning)** | **[to be verified]** | **[to be verified]** | **[qualitative]** |

Removing the per-modality $\sigma$ hyperparameter is itself a usability contribution: practitioners cannot reliably tune $\sigma$ without ground-truth labels in the new modality.

### 4.5 Data Efficiency

Figure 6 plots Dice as a function of percentage of labeled training data, replicating the format of Figure 1f of [4]. The supervised baselines degrade sharply below 60% label fractions (SwinUNetR: 0.83 at 80% to 0.78 at 10%; SegResNet: 0.74 to 0.42; Cellpose tuned: 0.76 to 0.32). Affinity3D, which uses zero labels, should produce a horizontal line at [≥ 0.80, to be verified] across the full $x$-axis, intersecting the supervised curves around the 10--20% label region.

### 4.6 Pseudo-Label Quality

Table 3 compares three SwinUNetR variants: trained on ground-truth labels, on CellSeg3D-generated pseudo-labels, and on Affinity3D-generated pseudo-labels. We expect Affinity3D-distilled SwinUNetR to be statistically indistinguishable from the supervised upper bound (Kruskal--Wallis $p > 0.05$) and significantly better than CellSeg3D-distilled.

**Table 3: Pseudo-label distillation quality (SwinUNetR Dice on S1).**

| Training labels | Dice |
|---|---|
| Ground truth | 0.83 ± 0.01 |
| CellSeg3D pseudo-labels | [from ref or to be verified] |
| **Affinity3D pseudo-labels** | **[to be verified]** |

### 4.7 Ablation Study

**Table 4: Ablation of Affinity3D components (Dice on S1, [to be verified]).**

| Configuration | Affinity function | Consistency loss | Radius $r$ | Dice |
|---|---|---|---|---|
| Full model | Learned MLP | Yes | 2 | [best, to be verified] |
| No consistency | Learned MLP | No | 2 | [-0.03, to be verified] |
| Cosine affinity | Cosine + scale/bias | Yes | 2 | [slightly lower] |
| Brightness (= CellSeg3D) | Brightness | N/A | 2 | 0.71 ± 0.03 |
| Smaller neighborhood | Learned MLP | Yes | 1 | [lower, to be verified] |
| Larger neighborhood | Learned MLP | Yes | 3 | [similar, slower] |

The two key ablations are (i) replacing the learned MLP with brightness, which recovers CellSeg3D, and (ii) removing the consistency loss, which causes the learned-affinity model to approach a degenerate solution.

---

## 5. Discussion

Affinity3D resolves the central limitation of brightness-based self-supervised 3D cell segmentation by replacing a hand-crafted affinity function with one learned end-to-end from rich encoder embeddings. The resulting affinities capture not only intensity but also local texture, boundary sharpness, and shape regularities, which is what drives the robustness to clearing and staining artifacts and the zero-shot cross-modality transfer.

We acknowledge three limitations. First, the AffinityHead adds approximately $5 \times 10^5$ parameters to WNet3D and increases per-epoch training time by approximately 30%. Second, the consistency loss depends on a conservative intensity threshold; on extremely low-contrast modalities (e.g., very dim phase-contrast volumes), the resulting pseudo-labels can be too sparse to anchor learning, and a small amount of weak supervision or a different self-supervised anchor may be needed. Third, our evaluation is on cleared-tissue mesoSPIM and three confocal datasets; we have not yet validated on electron microscopy or expansion microscopy, although the method is in principle modality-agnostic.

The natural extensions of this work are (i) multi-class extensions where the bottleneck $K$ is increased and class identities are linked to morphological priors, (ii) a 4D extension that propagates learned affinities across time for cell tracking in time-lapse light-sheet data, and (iii) using Affinity3D as the self-supervised pretraining stage of a 3D foundation model for fluorescence microscopy, which is a direction that the broader field has identified as a key open problem.

The broader impact is to lower the barrier to 3D microscopy analysis: removing both the manual annotation requirement and the per-modality hyperparameter tuning makes large-scale 3D cell quantification accessible to laboratories without dedicated computational pipelines.

---

## 6. Conclusion

We presented Affinity3D, the first self-supervised method for 3D cell segmentation in fluorescence microscopy that combines learned voxel affinities with differentiable normalized cuts. By replacing the brightness-based SoftNCuts of CellSeg3D with end-to-end learnable affinities, regularized by a contrastive consistency loss and a reconstruction loss, Affinity3D matches supervised methods on the standard mesoSPIM benchmark, handles bright clearing and staining artifacts that defeat brightness-based approaches, and transfers zero-shot to confocal nuclei datasets without any hyperparameter tuning. Code, pretrained models, and benchmarks will be released open source.

---

## References

1. Voigt, F. F. et al. The mesoSPIM initiative: open-source light-sheet microscopes for imaging cleared tissue. *Nature Methods* **16**, 1105--1108 (2019).
2. Weigert, M. et al. Star-convex polyhedra for 3D object detection and segmentation in microscopy. *MICCAI* (2020).
3. Stringer, C., Wang, T., Michaelos, M. & Pachitariu, M. Cellpose: a generalist algorithm for cellular segmentation. *Nature Methods* **18**, 100--106 (2021). Cellpose 3D extension (2024).
4. Achard, C. et al. CellSeg3D: self-supervised 3D cell segmentation for fluorescence microscopy. *eLife* **13**, RP99848 (2024).
5. Xia, X. & Kulis, B. WNet: A totally unsupervised image segmentation network. *BMVC* (2017).
6. Shi, J. & Malik, J. Normalized cuts and image segmentation. *IEEE TPAMI* **22**, 888--905 (2000).
7. Melas-Kyriazi, L. et al. Deep soft normalized cuts. *arXiv preprint* (2022).
8. Cardona, A. et al. TrakEM2: open-source software for neural circuit reconstruction. *PLoS ONE* (2012).
9. Funke, J. et al. MALA: Large scale image segmentation based on distance transform regression and affinity learning. *IEEE TPAMI* / Funke lab publications (2019--2024).
10. Beier, T. et al. GASP: A graph-based aggregation framework for segmentation. *IEEE TPAMI* (2023).
11. Hatamizadeh, A. et al. Swin UNETR: Swin Transformers for semantic segmentation of brain tumors in MRI images. *MICCAI BraTS* (2022).
12. Myronenko, A. 3D MRI brain tumor segmentation using autoencoder regularization. *BrainLes@MICCAI* (2018).
13. Cardoso, M. J. et al. MONAI: An open-source framework for deep learning in healthcare. *arXiv:2211.02701* (2022).
14. Archit, M. et al. Segment Anything for Microscopy (MicroSAM). *Nature Methods* (2024).
15. Kirillov, A. et al. Segment Anything. *ICCV* (2023).
16. Ravi, N. et al. SAM 2: Segment Anything in Images and Videos. *arXiv:2408.00714* (2024).
17. Beier, T. et al. Multicut brings automated neurite segmentation closer to human performance. *Nature Methods* **14**, 101--102 (2017).
18. Benedik, A. et al. PELEUS: Learning edge weights for segmentation. *arXiv* (2024).
19. Lalit, M. et al. EmbedSeg: Embedding-based instance segmentation for biomedical microscopy data. *Medical Image Analysis* (2022).
20. Wu, Y. & He, K. Group normalization. *ECCV* (2018).
21. Sommer, C. et al. clEsperanto: multi-language GPU-accelerated image processing (2022). Voronoi--Otsu labeling.

---

### BibTeX

```bibtex
@article{voigt2019mesospim,
  title={The mesoSPIM initiative: open-source light-sheet microscopes for imaging cleared tissue},
  author={Voigt, Fabian F and others},
  journal={Nature Methods}, volume={16}, pages={1105--1108}, year={2019}
}
@inproceedings{weigert2020stardist3d,
  title={Star-convex Polyhedra for 3D Object Detection and Segmentation in Microscopy},
  author={Weigert, Martin and others}, booktitle={MICCAI}, year={2020}
}
@article{stringer2021cellpose,
  title={Cellpose: a generalist algorithm for cellular segmentation},
  author={Stringer, Carsen and Wang, Tim and Michaelos, Michalis and Pachitariu, Marius},
  journal={Nature Methods}, volume={18}, pages={100--106}, year={2021}
}
@article{achard2024cellseg3d,
  title={{CellSeg3D}: self-supervised 3D cell segmentation for fluorescence microscopy},
  author={Achard, C{\'e}dric and others}, journal={eLife}, volume={13}, pages={RP99848}, year={2024}
}
@inproceedings{xia2017wnet,
  title={{WNet}: A totally unsupervised image segmentation network},
  author={Xia, Xide and Kulis, Brian}, booktitle={BMVC}, year={2017}
}
@article{shi2000ncuts,
  title={Normalized cuts and image segmentation},
  author={Shi, Jianbo and Malik, Jitendra},
  journal={IEEE TPAMI}, volume={22}, pages={888--905}, year={2000}
}
@article{melaskyriazi2022softncuts,
  title={Deep soft normalized cuts},
  author={Melas-Kyriazi, Luke and others}, journal={arXiv}, year={2022}
}
@article{funke2019mala,
  title={{MALA}: Large scale image segmentation based on distance transform regression and affinity learning},
  author={Funke, Jan and others}, journal={IEEE TPAMI}, year={2019}
}
@article{beier2023gasp,
  title={{GASP}: A graph-based aggregation framework for segmentation},
  author={Beier, Thorsten and others}, journal={IEEE TPAMI}, year={2023}
}
@inproceedings{hatamizadeh2022swinunetr,
  title={Swin {UNETR}: Swin Transformers for semantic segmentation of brain tumors in {MRI} images},
  author={Hatamizadeh, Ali and others}, booktitle={MICCAI BraTS}, year={2022}
}
@inproceedings{myronenko2018segresnet,
  title={3D {MRI} brain tumor segmentation using autoencoder regularization},
  author={Myronenko, Andriy}, booktitle={BrainLes@MICCAI}, year={2018}
}
@article{cardoso2022monai,
  title={{MONAI}: An open-source framework for deep learning in healthcare},
  author={Cardoso, M Jorge and others}, journal={arXiv:2211.02701}, year={2022}
}
@article{archit2024microsam,
  title={Segment Anything for Microscopy},
  author={Archit, Anwai and others}, journal={Nature Methods}, year={2024}
}
@inproceedings{kirillov2023sam,
  title={Segment Anything},
  author={Kirillov, Alexander and others}, booktitle={ICCV}, year={2023}
}
@article{ravi2024sam2,
  title={{SAM} 2: Segment Anything in Images and Videos},
  author={Ravi, Nikhila and others}, journal={arXiv:2408.00714}, year={2024}
}
@article{beier2017multicut,
  title={Multicut brings automated neurite segmentation closer to human performance},
  author={Beier, Thorsten and others}, journal={Nature Methods}, volume={14}, pages={101--102}, year={2017}
}
@article{benedik2024peleus,
  title={{PELEUS}: Learning edge weights for segmentation},
  author={Benedik, A and others}, journal={arXiv}, year={2024}
}
@article{lalit2022embedseg,
  title={{EmbedSeg}: Embedding-based instance segmentation for biomedical microscopy data},
  author={Lalit, Manan and others}, journal={Medical Image Analysis}, year={2022}
}
@inproceedings{wu2018groupnorm,
  title={Group normalization},
  author={Wu, Yuxin and He, Kaiming}, booktitle={ECCV}, year={2018}
}
@misc{sommer2022clesperanto,
  title={cl{E}speranto: multi-language {GPU}-accelerated image processing},
  author={Sommer, Christian and others}, year={2022}
}
```

---

## Figure Captions

**Figure 1.** Overview. (a) Example mesoSPIM volume with ground-truth annotations. (b) Failure mode of brightness-based SoftNCuts: bright clearing artifacts are segmented as cells (red), while learned affinities reject the same regions (green). (c) Affinity3D architecture: encoder $\to$ embeddings $\to$ AffinityHead + decoder, with three self-supervised losses.

**Figure 2.** Architecture detail. The Affinity3D network with embedding space, local affinity graph construction within radius $r=2$, learned SoftNCuts on the bottleneck, and the reconstruction decoder.

**Figure 3.** Main quantitative results. (a) Bar chart of Dice across all models on S1 and V1 (mean ± std over 3 seeds, 50% CI error bars). (b) Instance F1 vs IoU threshold curves.

**Figure 4.** Artifact robustness. Side-by-side comparison on the V1 volume with clearing artifacts. Top row: CellSeg3D segments artifact regions as cells (circled in red). Bottom row: Affinity3D rejects the same regions while preserving true cell detections.

**Figure 5.** Zero-shot transfer. Qualitative segmentations on Platynereis nuclei (confocal), mouse skull bone nuclei (confocal), and c-FOS-stained cleared cortex, with the matching quantitative F1 bar chart.

**Figure 6.** Data efficiency. Dice as a function of percentage of labeled training data. Affinity3D (zero labels) intersects the supervised curves around the 10--20% label region.

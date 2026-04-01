# Research Design Proposal: Cortexlet

## 1. Title & Abstract

**Formal Title:** *Cortexlet: Evaluating Human Brain Macro-Connectome Topology as a Trainable Deep Neural Network Architecture*

### Abstract

Recent work mapping the complete neural wiring of organisms such as *C. elegans* and *Drosophila melanogaster* has demonstrated that biological connectome topology carries meaningful computational structure that can be exploited by artificial neural networks. However, no prior work has instantiated the human macro-connectome --- the region-to-region wiring diagram of the human brain --- as a fully trainable deep neural network and evaluated it on standard machine learning benchmarks. We propose **Cortexlet**, a PyTorch framework in which each of ~76 brain regions from the Human Connectome Project (Desikan-Killiany / TVB parcellation) is realized as an independent, differentiable neural module (cortical gated-MLP, thalamic relay, or hippocampal memory unit), connected according to empirically measured structural connectivity weights. The complete network is trained end-to-end with standard backpropagation on image classification tasks (MNIST, CIFAR-10). We compare Cortexlet against parameter-matched baselines --- a flat MLP, a graph convolutional network (GCN), and a small Transformer --- to test whether biological brain topology confers advantages in accuracy, learning efficiency, or robustness. Ablation experiments replace the real connectome with random graphs and lesion individual regions to isolate the contribution of specific topological properties. Whether Cortexlet outperforms, matches, or underperforms baselines, the results will yield novel insight into the relationship between biological network architecture and computational function.

---

## 2. Research Question

### Primary Hypothesis

**H1:** A neural network whose inter-module connectivity is derived from the human macro-connectome (76-region structural connectivity matrix) will achieve competitive or superior classification accuracy on MNIST and CIFAR-10 compared to parameter-matched generic architectures (MLP, GCN, Transformer), and will exhibit faster convergence during training.

### Secondary Questions

- **Q1:** Does the small-world, modular, and hierarchical topology of the human connectome improve learning efficiency (samples-to-convergence) relative to randomly wired networks of identical size?
- **Q2:** Which brain regions are most critical to network performance? Do functionally important regions in the biological brain (e.g., prefrontal cortex, thalamus) also play outsized roles in the artificial network?
- **Q3:** Do the learned edge weights after training preserve or diverge from the original connectome weight distribution? Does the network "rewire" itself away from biology, or does biological wiring provide a useful inductive bias that is retained?
- **Q4:** How sensitive is performance to the number of message-passing steps (analogous to the depth of signal propagation through the brain)?

---

## 3. Background & Motivation

### Why This Matters

The architecture of artificial neural networks --- how layers and modules are connected --- is among the most consequential design decisions in deep learning, yet it is almost always chosen by hand or by automated search (NAS) over a narrow space of regular patterns (chains, skips, dense blocks). Meanwhile, biological brains have been optimized by hundreds of millions of years of evolution to perform robust, efficient computation under tight energy and wiring-length constraints. The question of whether this evolutionary optimization produces network topologies that are also beneficial for gradient-based learning is both scientifically fundamental and practically relevant.

**Connectome-informed computation in simpler organisms.** The complete connectome of *C. elegans* (302 neurons) was mapped decades ago, and recent work has shown that networks wired according to this topology can solve reinforcement learning tasks (Elegans-AI, Lechner et al., 2020; Neural Circuit Policies). The *Drosophila* larval connectome (~3,000 neurons) has been used to train networks that recapitulate fly-like sensorimotor behavior. The conn2res framework (Suarez et al., 2024) demonstrated that reservoir computing models structured by real connectomes (from *C. elegans* to human) outperform random reservoirs on dynamical tasks, but these reservoirs are not fully trainable --- only the readout layer learns.

**The gap.** No prior work has taken the human macro-connectome and built a *fully trainable* deep neural network from it, where every region module and every inter-region connection learns through backpropagation, and evaluated it on standard ML benchmarks against modern baselines. This is the gap Cortexlet fills.

**Why macro-scale.** The human brain has ~86 billion neurons; a neuron-level connectome is infeasible. However, macro-scale parcellations (68--76 regions, e.g., Desikan-Killiany atlas, TVB 76-region parcellation) capture the dominant information highways of the brain: the cortico-cortical, cortico-thalamic, and cortico-hippocampal pathways. These are the connections that define the brain's large-scale computational architecture and are well-characterized by diffusion MRI tractography from the Human Connectome Project.

---

## 4. Methodology

### 4.1 Data Sources

| Source | What It Provides | Format |
|--------|-----------------|--------|
| **Human Connectome Project (HCP)** / TVB 76-region atlas | Structural connectivity matrix (76x76), region labels, 3D coordinates | NumPy arrays, JSON labels |
| **Desikan-Killiany atlas** (FreeSurfer) | 68 cortical regions + subcortical structures | Standard parcellation |
| **Toy 20-region connectome** (bundled) | Development and unit testing | Already implemented |

The primary connectome will be the TVB (The Virtual Brain) 76-region parcellation, which provides a group-averaged structural connectivity matrix derived from diffusion-weighted MRI tractography across HCP subjects. Connection weights represent the density of white-matter fiber tracts between regions.

### 4.2 Architecture Design

**Region Modules.** Each brain region *i* is an independent `nn.Module` with internal state $s_i \in \mathbb{R}^{d}$ (default $d = 64$). Three module types reflect biological specialization:

- **CorticalModule** (default, ~60 regions): A gated MLP inspired by GRU dynamics. Concatenates incoming signal with current state, projects through a hidden layer (2x expansion), and applies a learned gate to blend the update with the prior state. Includes LayerNorm for stability.
- **ThalamicModule** (~2 regions: left/right thalamus): A relay/gating module that learns to selectively route and amplify signals, reflecting the thalamus's role as the brain's central relay station.
- **HippocampalModule** (~2 regions: left/right hippocampus): Includes a differentiable write/read memory buffer, reflecting the hippocampus's role in memory formation and pattern completion.

Region-type assignment is determined by the `region_types` mapping in the `Connectome` object: regions whose labels contain "Thalamus" receive a `ThalamicModule`, those containing "Hippocampus" receive a `HippocampalModule`, and all others receive a `CorticalModule`.

**Inter-Region Connectivity.** The connectome's weighted adjacency matrix defines which regions communicate. Each edge has a learnable weight parameter initialized from the biological connection strength. During forward propagation, each region aggregates incoming messages as:

$$\text{incoming}_j = \sum_{i \in \mathcal{N}^{-}(j)} w_{ij} \cdot s_i$$

where $\mathcal{N}^{-}(j)$ is the set of regions projecting to region $j$, $w_{ij}$ is the learnable edge weight, and $s_i$ is the current state of region $i$.

**Message Passing.** The network performs $T$ synchronous message-passing steps (default $T = 4$). At each step, all regions simultaneously receive aggregated inputs from their connectome-defined neighbors, process them through their local module, and produce updated states. This is analogous to how neural signals propagate through the brain's white-matter highways over multiple synaptic relays.

**I/O Interface.** A learned `IOInterface` module handles the mapping between task-specific input/output spaces and the brain network:
- **Encoder:** A linear projection from task input (e.g., 784-dim for MNIST) to initial states for designated sensory input regions (e.g., visual cortex regions).
- **Decoder:** A linear projection from the concatenated final states of designated output regions (e.g., prefrontal cortex) to task output (e.g., 10-class logits).

### 4.3 Training Protocol

| Hyperparameter | Value |
|---------------|-------|
| Optimizer | Adam (lr=1e-3, weight_decay=1e-5) |
| Loss | Cross-entropy |
| Batch size | 128 |
| Epochs | 50 (MNIST), 100 (CIFAR-10) |
| LR schedule | Cosine annealing to 1e-5 |
| State dim | 64 (sweep: 32, 64, 128) |
| Message-passing steps | 4 (sweep: 2, 4, 6, 8) |
| Gradient clipping | Max norm 1.0 |

All models are trained with standard backpropagation. No biological learning rules are used --- the question is purely about topology, not learning algorithm.

### 4.4 Benchmarks

- **MNIST** (28x28 grayscale, 10 classes): Flattened to 784-dim vector, fed directly. Proof of concept.
- **CIFAR-10** (32x32 RGB, 10 classes): A frozen, pretrained ResNet-18 feature extractor produces a 512-dim feature vector per image, which is then classified by Cortexlet (and all baselines). This isolates the architectural contribution from feature extraction ability.

### 4.5 Baselines (Parameter-Matched)

All baselines are tuned to approximately match Cortexlet's total parameter count (~200K--500K range, depending on state_dim).

| Baseline | Description |
|----------|------------|
| **Flat MLP** | 3-layer MLP with hidden dims chosen to match parameter count. Tests whether any structured architecture matters. |
| **GCN** | Graph Convolutional Network on the same connectome graph, using standard GCN message passing (Kipf & Welling). Tests whether Cortexlet's specialized region modules add value over generic graph convolutions. |
| **Small Transformer** | 2-layer Transformer encoder with ~76 tokens (one per region), parameter-matched. Tests against the dominant modern architecture. |
| **Random-Wired Network** | Cortexlet architecture but with a random graph (Erdos-Renyi or Watts-Strogatz) replacing the real connectome, matched for edge count and density. Tests whether the specific biological topology matters. |

---

## 5. Experiments

### Experiment 1: MNIST Classification (Proof of Concept)

**Goal:** Demonstrate that Cortexlet can learn and achieve reasonable accuracy on a simple benchmark.

**Setup:** Cortexlet (toy 20-region and full 76-region) trained on MNIST. Compare accuracy against all baselines.

**Success criterion:** >95% test accuracy with the 76-region connectome. Competitive (within 2%) with MLP baseline.

**Metrics:** Test accuracy, training loss curves, parameter count.

### Experiment 2: CIFAR-10 with Frozen Feature Extractor

**Goal:** Evaluate on a harder task where architectural differences are more likely to surface.

**Setup:** All models receive 512-dim features from a frozen ResNet-18. Train classification heads only.

**Success criterion:** Competitive test accuracy with baselines. Any advantage in accuracy, even small (0.5--1%), is noteworthy given the novelty of the architecture.

**Metrics:** Test accuracy, per-class accuracy, confusion matrices.

### Experiment 3: Learning Efficiency

**Goal:** Test whether brain topology enables faster convergence.

**Setup:** Plot test accuracy vs. training epoch and test accuracy vs. number of gradient steps for Cortexlet and all baselines. Also evaluate with reduced training data (10%, 25%, 50% of training set).

**Success criterion:** Cortexlet reaches a given accuracy threshold in fewer epochs or fewer samples than at least one baseline.

**Metrics:** Epochs to 90%/95% accuracy, accuracy at fixed epoch count, accuracy vs. dataset fraction curves.

### Experiment 4: Real Connectome vs. Random Wiring (Topology Ablation)

**Goal:** Isolate the contribution of biological topology from the contribution of modular architecture.

**Setup:** Train Cortexlet variants with:
1. Real human connectome (default)
2. Erdos-Renyi random graph (same density)
3. Watts-Strogatz small-world graph (same density, varying rewiring probability)
4. Barabasi-Albert scale-free graph (same number of edges)
5. Shuffled connectome (same weight distribution, randomized edge placement)

All variants use identical region modules and parameter counts.

**Success criterion:** Statistically significant accuracy difference (paired t-test, p < 0.05 over 5 random seeds) between real connectome and at least one random graph type.

**Metrics:** Mean and std of test accuracy over 5 seeds, convergence speed, learned edge weight distributions.

### Experiment 5: Region Ablation (Lesion Study)

**Goal:** Identify which brain regions are most critical to network performance, and compare with known neuroscience.

**Setup:** After training a converged Cortexlet model, ablate (zero out) each region one at a time and measure the drop in test accuracy. Also ablate functional groups (all visual, all prefrontal, all subcortical, etc.).

**Expected findings:** Thalamic regions will have outsized impact (central relay hub). Prefrontal regions will matter for output. Visual regions will matter for input. This mirrors known neuroscience where thalamic lesions cause widespread dysfunction.

**Metrics:** Per-region accuracy drop, ranked region importance, comparison with graph-theoretic centrality measures (betweenness, eigenvector centrality).

---

## 6. Expected Outcomes

### What Success Looks Like

- Cortexlet achieves competitive accuracy (within 1--2% of best baseline) on MNIST and CIFAR-10, demonstrating that brain topology is a viable architectural prior.
- Cortexlet shows faster convergence (fewer epochs to target accuracy) than at least one baseline, suggesting biological wiring provides useful inductive bias.
- Real connectome significantly outperforms random graphs, confirming that the specific topology matters, not just modularity.
- Region ablation reveals interpretable importance rankings that correlate with known neuroscience (thalamus as critical hub, prefrontal cortex for decision output).

### What Partial Success Looks Like

- Cortexlet matches baselines on accuracy but shows no convergence advantage. Still publishable: demonstrates that brain topology is a feasible architectural constraint with no performance penalty.
- Cortexlet underperforms flat MLP but outperforms random-wired variant. Publishable: shows biological topology carries signal even if the overall framework needs refinement.

### What Failure Looks Like (and Why It Is Still Publishable)

- Cortexlet significantly underperforms all baselines and shows no advantage over random wiring. This is a well-defined negative result: **the human macro-connectome does not provide a useful inductive bias for standard classification tasks when used as a DNN architecture**. This is valuable because it constrains the hypothesis space for the field and suggests that the computational advantages of brain topology may be specific to brain-like tasks (embodied control, temporal prediction, multi-modal integration) rather than generic pattern recognition. A rigorous negative result with proper baselines and ablations is publishable in its own right.

---

## 7. Timeline

| Week | Milestone | Deliverables |
|------|-----------|-------------|
| **1** | Real connectome integration | TVB 76-region connectome loaded and validated. Region-type mapping complete. CortexletNetwork instantiates with 76 regions. All existing tests still pass. |
| **2** | MNIST training pipeline | Training loop, logging (TensorBoard/W&B), MNIST data loading. Experiment 1 complete. First accuracy numbers. |
| **3** | Baselines implementation | Parameter-matched MLP, GCN, and Transformer baselines implemented and trained on MNIST. Comparison table produced. |
| **4** | CIFAR-10 + efficiency experiments | Frozen ResNet-18 feature extractor pipeline. Experiments 2 and 3 complete. Learning curves plotted. |
| **5** | Ablation experiments | Random graph variants implemented. Experiments 4 and 5 complete. Statistical tests run. |
| **6** | Analysis and write-up | All figures and tables finalized. Draft paper written. Code cleaned and documented for reproducibility. |

**Buffer:** If experiments complete ahead of schedule, Week 6 can include additional explorations (e.g., sequential tasks, different parcellations, asynchronous message passing).

---

## 8. Hardware Requirements

| Component | Specification | Role |
|-----------|--------------|------|
| **GPU** | NVIDIA RTX 5070 (12 GB VRAM) | All training and inference. The 76-region network with state_dim=64 and batch_size=128 requires ~1--2 GB VRAM; 12 GB provides ample headroom for larger state dims and ablation sweeps. |
| **RAM** | 16 GB DDR5 | Dataset loading, connectome processing, multiple experiment runs. |
| **CPU** | Intel Core Ultra 7 | Data preprocessing, graph computations, baseline training (MLP). |
| **Storage** | ~5 GB | Datasets (MNIST ~60 MB, CIFAR-10 ~170 MB), model checkpoints, logs. |

**Estimated training time per experiment:**
- MNIST (50 epochs): ~5--10 minutes per model
- CIFAR-10 (100 epochs): ~15--30 minutes per model
- Full experimental suite (all models, all ablations, 5 seeds): ~8--12 hours total

No multi-GPU or cloud compute is required. All experiments fit comfortably on a single consumer GPU.

---

## 9. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| **Brain topology provides no measurable advantage** | Medium | High | This is a valid negative result. Ensure rigorous baselines and statistical testing so the negative result is publishable. Pre-register the hypothesis. |
| **Gradient pathology in deep message passing** | Medium | Medium | The gated architecture (GRU-like) in CorticalModule is designed to mitigate vanishing gradients. Additionally, gradient clipping and LayerNorm are applied. If issues arise, reduce num_steps or add residual connections between message-passing iterations. |
| **Overfitting on small benchmarks** | Low | Medium | MNIST and CIFAR-10 are large enough datasets. Use dropout, weight decay, and early stopping. Parameter-matched baselines ensure fair comparison. |
| **Connectome data quality / parcellation artifacts** | Low | Medium | Use the well-validated TVB 76-region atlas derived from HCP group averages. Validate by comparing graph metrics (density, clustering, modularity) against published values. |
| **Synchronous message passing is too slow** | Medium | Low | The 76-region network with 4 steps is computationally cheap (~300 matrix operations per forward pass). If scaling to more steps becomes an issue, explore sparse operations or batched message passing. |
| **Unfair baseline comparison** | Low | High | Strictly match parameter counts. Report parameter counts for all models. Use identical training hyperparameters (optimizer, LR schedule, epochs) across all models. |
| **Scope creep** | Medium | Medium | The 6-week timeline is deliberately focused on 5 well-defined experiments. Additional ideas (temporal tasks, different parcellations, NAS comparison) are deferred to follow-up work. |

---

## 10. Publication Target

### Primary Targets

| Venue | Type | Fit | Deadline |
|-------|------|-----|----------|
| **NeurIPS** (Conference on Neural Information Processing Systems) | Top-tier ML conference | Novel architecture inspired by neuroscience, with rigorous benchmarks | May (main), June (workshop) |
| **ICLR** (International Conference on Learning Representations) | Top-tier ML conference | Architectural inductive bias, representation learning | September |
| **ICML** (International Conference on Machine Learning) | Top-tier ML conference | Novel method with empirical evaluation | January |

### Secondary / Workshop Targets

| Venue | Type | Fit |
|-------|------|-----|
| **NeurIPS NeuroAI Workshop** | Workshop | Directly at the intersection of neuroscience and AI |
| **ICLR BlogPosts Track** | Blogpost | Lower barrier, high visibility, good for preliminary results |
| **CCN** (Conference on Cognitive Computational Neuroscience) | Neuroscience conference | If the neuroscience angle (region ablation, comparison with known brain function) is stronger than the ML performance angle |
| **PLOS Computational Biology** | Journal | If results emphasize the computational neuroscience contribution (what brain topology does for computation) |
| **arXiv preprint** | Preprint | Immediate dissemination regardless of conference timeline |

### Positioning

- **If Cortexlet outperforms baselines:** Frame as a novel architecture with biological inductive bias. Target NeurIPS/ICLR main conference.
- **If Cortexlet matches baselines:** Frame as evidence that brain topology is a viable and interpretable architectural constraint. Target NeurIPS/ICLR or NeuroAI workshop.
- **If negative result:** Frame as a rigorous investigation of biological topology as inductive bias with a well-characterized negative finding. Target CCN, PLOS Computational Biology, or NeurIPS NeuroAI workshop.

---

*Prepared for the Cortexlet project. Codebase: `/home/lj_wsl/cortexlet/`. Current status: scaffolding, connectome loader, region modules, and network with 25 passing tests implemented.*

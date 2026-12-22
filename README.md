# PASG-GAN: Phase-Aware Spatial-Geodesic Generative Adversarial Network

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0B5394?style=for-the-badge)](LICENSE)
[![Benchmark](https://img.shields.io/badge/Datasets-BCIC%20IV%202a%20%26%202b-117864?style=for-the-badge)](#datasets--hygiene)
[![Reproducibility](https://img.shields.io/badge/Reproducibility-3--Seed%20DDP-D35400?style=for-the-badge)](#quickstart--reproducibility-commands)
[![Status](https://img.shields.io/badge/Manuscript-Elsevier%20cas--dc-8E44AD?style=for-the-badge)](#citation)

Official reproducibility repository for **Phase-Aware Spatial-Geodesic Generative Adversarial Network (PASG-GAN) for Topology-Preserving and Low-Artifact Motor Imagery Electroencephalography Synthesis**.

---

## Table of Contents

- [Overview](#overview)
- [Why PASG-GAN Outperforms Existing Baselines](#why-pasg-gan-outperforms-existing-baselines)
- [Mathematical Formulation & Core Equations](#mathematical-formulation--core-equations)
- [Datasets & Hygiene](#datasets--hygiene)
- [Headline Results (BCIC IV-2a & 2b)](#headline-results-bcic-iv-2a--2b)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Quickstart & Reproducibility Commands](#quickstart--reproducibility-commands)
- [Statistical & Methodological Notes](#statistical--methodological-notes)
- [Citation](#citation)
- [Ethics & Data Availability](#ethics--data-availability)

---

## Overview

Data scarcity, day-to-day non-stationarity, and prolonged calibration sessions remain major barriers to clinical adoption of non-invasive motor imagery brain-computer interfaces (MI-BCIs). Most existing EEG generative models treat multi-channel scalp recordings as flat 1D sequences or 2D magnitude spectrograms, ignoring 3D cranial geometry, sensor-space phase synchronization, contralateral $\mu$-band event-related desynchronization (ERD), and ocular transients.

**PASG-GAN** addresses these gaps by integrating biophysical geometry and phase-lagged connectivity directly into adversarial synthesis:

1. **Geodesic-Prior Temporal-Graph Generator ($G_\theta$):** Biases multi-head spatial graph attention with normalized great-circle distances $\mathbf{D}_{\text{geo}}$ on the 10–20 unit sphere, modulates features via Feature-wise Linear Modulation (FiLM), and preserves intra-trial $\text{C3}/\text{C4}$ power ratios via global trial-level RMS scaling.
2. **Differentiable Sinc-Hilbert Connectivity Surrogate ($\Phi_{\text{conn}}$):** Computes multi-band single-epoch surrogate Weighted Phase Lag Index ($\text{wPLI}$) and Phase Locking Value ($\text{PLV}$) tensors in FP32 during backpropagation.
3. **Tri-Branch Projection Discriminator ($D_\psi$):** Jointly critiques temporal waveforms, log-STFT spectrograms, and 8-channel connectivity tensors under spectral normalization, projection conditioning, AC-GAN classification loss, and lazy $\text{R}_1$ regularization.
4. **Leakage-Controlled Calibration:** Pairs a Session-T EEGNet teacher ($6\times$ rejection sampling) with sample-weighted empirical risk minimization ($w_{\text{syn}} = 0.40$ full-session, $w_{\text{syn}} = 0.25$ for 15% LOSO).

---

## Why PASG-GAN Outperforms Existing Baselines

| Paradigm / Baseline | Primary Failure Mode on MI-EEG | How PASG-GAN Improves Upon It |
| :--- | :--- | :--- |
| **DCGAN-EEG** | Treats 22 channels as a flat 1D grid; lacks geodesic priors and phase-lag supervision, causing severe wPLI error (`0.3126`) and high clustering inflation (`+51.56%`). | Replaces flat 1D convolutions with spherical `Geo-GAT` layers and $\mathcal{L}_{\text{topo}}$, cutting EEG-FID by **56.92%** and $\mu$-wPLI error by **84.26%**. |
| **WGAN-GP** | Voltage-space Wasserstein penalties stabilize amplitudes but ignore cross-spectral phase lags and C3/C4 asymmetry (`EEG-FID = 297.831`). | Adds explicit $\mathcal{L}_{\text{ERD}}$ and $\mathcal{L}_{\text{PSD}}$ constraints, reducing EEG-FID by **73.37%** and ERD error by **44.01%**. |
| **SpectroGAN** | 2D STFT magnitude synthesis wraps phase modulo $2\pi$, degrading inter-electrode phase coherence (`PSD Cosine = 0.8176`). | Preserves phase-lagged quadrature relationships via FP32 FFT-Hilbert $\text{wPLI}$ supervision, lifting PSD cosine similarity to **0.9629**. |
| **cVAE-EEG** | $\ell_1/\ell_2$ reconstruction and KL smoothing blur oscillatory peaks (`Global Std = 0.8412`, `ERD Err = 5.4120`). | Uses adversarial multi-branch critics and global RMS scaling to retain sharp sensorimotor rhythms (**+4.79 pp** mean decoder gain). |
| **DDPM-EEG** | Slow reverse sampling (~38.5$\times$ slower than PASG-GAN) and unregularized multi-channel phase drift (`Mu wPLI Err = 0.1685`). | Delivers **~540 trials/s** single-T4 throughput with **70.80%** lower $\mu$-wPLI error and **+2.41 pp** higher mean decoder accuracy. |
| **Riemannian-Mixup** | Non-generative convex interpolation inside the Session T hull; cannot sample *de novo* trajectories from latent noise (`NN dist = 0.318`). | Generates *de novo* trials from $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_{128})$ with lower memorization (`NN dist = 0.842`) and superior ERD fidelity (**2.2920** vs. **3.3713**). |

---

## Mathematical Formulation & Core Equations

### 1. Euclidean Alignment & Session Standardization
$$\tilde{\mathbf{X}}^{(n)} = \bar{\mathbf{R}}_{s,\mathcal{D}}^{-1/2}\mathbf{X}^{(n)}, \qquad \hat{X}_{c,t}^{(n)} = \frac{\tilde{X}_{c,t}^{(n)} - \mu_{c,\mathcal{D}}}{\sigma_{c,\mathcal{D}} + \epsilon}$$

### 2. Spherical Geodesic Distance & Geo-GAT Attention
$$D_{\text{geo}}(i,j) = \frac{1}{\pi}\arccos\!\left(\operatorname{clip}(\hat{\mathbf{p}}_i^\top \hat{\mathbf{p}}_j, -1, 1)\right), \qquad \mathbf{A}^{(l,h)} = \operatorname{softmax}_j\!\left(\frac{\mathbf{Q}^{(l,h)}(\mathbf{K}^{(l,h)})^\top}{\sqrt{d_k}} - \gamma_l \mathbf{D}_{\text{geo}}\right)$$

### 3. FiLM Conditioning & Global Trial-Level RMS Scaling
$$\operatorname{FiLM}(\mathbf{H}, \mathbf{c})_{b,f,c,t} = H_{b,f,c,t}\cdot\big(1 + \gamma_{b,f}(\mathbf{c})\big) + \beta_{b,f}(\mathbf{c}), \qquad \hat{\mathbf{x}}_b = \alpha_{\text{out}}\frac{\mathbf{O}_b}{\sqrt{\frac{1}{CT}\sum_{c,t} O_{b,c,t}^2 + \epsilon}}$$

### 4. Sinc-Hilbert Surrogate wPLI
$$\mathbf{z}_b = \operatorname{IFFT}_t\!\big(\operatorname{FFT}_t(\mathbf{x}_{\text{bands}}[:,b]) \odot \mathbf{M}\big), \qquad \operatorname{wPLI}_b(i,j) = \operatorname{clip}\!\left(\frac{\left\vert{}\frac{1}{T}\sum_t \mathfrak{I}\{S_{ij,b}(t)\}\right\vert{}}{\frac{1}{T}\sum_t \vert{}\mathfrak{I}\{S_{ij,b}(t)\}\vert{} + 10^{-6}}, 0, 1\right)(1 - \delta_{ij})$$

### 5. Composite Generator & Sample-Weighted Augmentation Objectives
$$\mathcal{L}_G = \mathcal{L}_{\text{adv},G} + \lambda_{\text{cls}}\mathcal{L}_{\text{cls},G} + \lambda_{\text{topo}}\mathcal{L}_{\text{topo}} + \lambda_{\text{ERD}}\mathcal{L}_{\text{ERD}} + \lambda_{\text{PSD}}\mathcal{L}_{\text{PSD}}$$
$$\mathcal{L}_{\text{aug}}(\phi) = \frac{1}{\vert{}\mathcal{D}_{\text{real}}\vert{} + \vert{}\mathcal{D}_{\text{syn}}\vert{}}\left[\sum_{(\mathbf{x}_i,y_i)\in\mathcal{D}_{\text{real}}} \mathcal{L}_{\text{CE}}(h_\phi(\mathbf{x}_i), y_i) + w_{\text{syn}}\sum_{(\hat{\mathbf{x}}_j,y_j)\in\mathcal{D}_{\text{syn}}} \mathcal{L}_{\text{CE}}(h_\phi(\hat{\mathbf{x}}_j), y_j)\right]$$

---

## Datasets & Hygiene

| Dataset | Montage & Classes | Split / Protocol | Parity & Hygiene |
| :--- | :--- | :--- | :--- |
| **BCI Competition IV Dataset 2a** | 22 EEG + 3 EOG, 4 classes ($250\text{ Hz}$) | Session T ($2,592$) $\rightarrow$ Session E ($2,592$); 9-fold LOSO | 36/36 SHA-256 parity across dual Kaggle sources; transductive vs. strictly inductive EA separated |
| **BCI Competition IV Dataset 2b** | 3 bipolar (`C3, Cz, C4`) + 3 EOG, 2 classes ($250\text{ Hz}$) | Sessions `01T–03T` $\rightarrow$ `04E–05E` | Independent from-scratch training (zero weight/statistic transfer from Dataset 2a) |

---

## Headline Results (BCIC IV-2a & 2b)

### Signal Fidelity & Sensor Topology (Held-Out Session E, 3-Seed Mean $\pm$ SD)

| Model | Category | EEG-FID $\downarrow$ | RBF MMD $\downarrow$ | Mu wPLI Err $\downarrow$ | Beta wPLI Err $\downarrow$ | PSD Cosine $\uparrow$ | ERD Lat Err $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PASG-GAN** | Proposed *de novo* | **79.319 $\pm$ 1.84** | **0.1666 $\pm$ 0.009** | **0.0492 $\pm$ 0.002** | **0.0461 $\pm$ 0.002** | **0.9629 $\pm$ 0.004** | **2.2920 $\pm$ 0.114** |
| DDPM-EEG | *De novo* diffusion | 96.420 | 0.2314 | 0.1685 | 0.1742 | 0.8912 | 3.8410 |
| SpectroGAN | *De novo* GAN | 108.515 | 0.3454 | 0.2137 | 0.1886 | 0.8176 | 4.6056 |
| cVAE-EEG | *De novo* VAE | 142.680 | 0.3185 | 0.2412 | 0.2294 | 0.7945 | 5.4120 |
| DCGAN-EEG | *De novo* GAN | 184.103 | 0.3949 | 0.3126 | 0.3593 | 0.6467 | 6.1546 |
| WGAN-GP | *De novo* GAN | 297.831 | 0.5405 | 0.2167 | 0.3049 | 0.7323 | 4.0934 |
| Riemannian-Mixup | Non-generative interp. | 7.075 | 0.0216 | 0.0086 | 0.0058 | 0.9989 | 3.3713 |

### Downstream Decoding, Ocular Audit & External Validation

- **Full-Session Augmentation (Transductive):** Mean accuracy across EEGNet, ShallowConvNet, and FBCNet is **66.24% $\pm$ 0.58%** (vs. 68.02% Real-Only; +2.41 to +12.54 pp over neural baselines). Against DCGAN-EEG on FBCNet: **+2.39%** (6/9 wins, 1 tie, 2 losses; $r_{\text{rb}} = +0.72$, $W = 3.0$, $p_{\text{raw}} = 0.0781$, $p_{\text{Holm}} = 0.1563$, NS).
- **Strictly Inductive FBCNet:** **64.21%** vs. **62.93%** Real-Only (**+1.28%** without Session E statistics).
- **9-Fold LOSO (15% Calibration):** **53.82%** vs. **53.16%** (**+0.66 pp**, 6/9 improved; $p = 0.4766$, NS).
- **External BCIC IV-2b (FBCNet, $N = 9$ subjects, 3-seed averaged):** **77.84%** vs. **76.64%** (**+1.20 pp**, 95% CI: $[+0.32\%, +2.08\%]$, Wilcoxon $p = 0.0195$).
- **Graph & Ocular Audit:** Modularity $Q = 0.2569$ (vs. 0.2559), $E_{\text{glob}} = 0.5933$ (vs. 0.5851); validated blink/saccade incidence ($F_1 = 0.86$) drops from **28.4% $\pm$ 11.2%** to **2.1% $\pm$ 0.9%** ($p = 0.0039$); unpaired EOG $\vert{}r\vert{} = 0.0366 \pm 0.0112$ (negative control only).

---

## Repository Structure

```text
PASG-GAN/
├── configs/
│   ├── seed_42.yaml
│   ├── seed_102.yaml
│   ├── seed_202.yaml
│   └── bcic_iv_2b.yaml
├── revision_supplements/
│   └── config_inductive.yaml
├── src/
│   ├── preprocessing.py
│   ├── models.py
│   ├── losses.py
│   └── baselines.py
├── scripts/
│   ├── train_pasg_gan.py
│   ├── eval_surrogate_wpli.py
│   ├── eval_loso.sh
│   └── blink_detector_validation.ipynb
├── logs/
│   ├── training_run_{model}.csv
│   └── logs_wpli_bias.csv
├── checkpoints/
│   └── best_{model}.pth
├── Images/
└── README.md

```

---

## Installation

```bash
git clone [https://github.com/sourishdey2005/PASG-GAN.git](https://github.com/sourishdey2005/PASG-GAN.git)
cd PASG-GAN
pip install -r requirements.txt

```

---

## Quickstart & Reproducibility Commands

```bash
# 1. Train PASG-GAN across seeds [42, 102, 202] (DDP, FP16 + FP32 FFT/Hilbert)
torchrun --nproc_per_node=2 scripts/train_pasg_gan.py --config configs/seed_42.yaml

# 2. Validate single-epoch surrogate wPLI bias & multi-trial Welch correlation (Table 4)
python scripts/eval_surrogate_wpli.py --data_root /kaggle/input/datasets/sourish05/bci-competition-iv-2a-eeg-pasg-gan

# 3. Run 9-fold LOSO few-shot calibration (15% target trials, w_syn = 0.25)
bash scripts/eval_loso.sh

# 4. Run strictly inductive cross-session FBCNet evaluation
python scripts/eval_downstream_bci.py --config revision_supplements/config_inductive.yaml

# 5. Evaluate independent BCIC IV-2b external validation (Table 15 / Table 21)
python scripts/eval_downstream_bci.py --config configs/bcic_iv_2b.yaml

```

---

## Statistical & Methodological Notes

* **Significance vs. Trends:** Only endpoints passing the stated test are claimed as statistically significant; Holm–Bonferroni-adjusted comparisons on Dataset 2a FBCNet and the 15% LOSO trend are explicitly reported as non-significant.
* **Sample Unit:** Multi-seed runs are averaged within each subject before paired Wilcoxon tests across $N = 9$ participants ($\text{df} = 8$).
* **Scope:** Surrogate $\text{wPLI}$ and graph metrics measure sensor-space topology, not source-localized cortical connectivity. Unpaired EOG correlation is strictly a negative control.

---

## Citation

```bibtex
@article{dey2026pasggan,
  title   = {Phase-Aware Spatial-Geodesic Generative Adversarial Network (PASG-GAN) for Topology-Preserving and Low-Artifact Motor Imagery Electroencephalography Synthesis},
  author  = {Dey, Sourish and Dutta, Arunima and Sawant, Sunil Kumar and Parida, Ajaya Kumar},
  journal = {Computers in Biology and Medicine},
  year    = {2026}
}

```

---

## Ethics & Data Availability

Uses publicly available, anonymized Graz University of Technology BCI Competition IV Datasets 2a and 2b (`https://www.bbci.de/competition/iv/`). No new human or animal experiments were performed.

```

```

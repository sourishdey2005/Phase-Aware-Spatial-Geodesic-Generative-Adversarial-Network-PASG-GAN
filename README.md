# PASG-GAN: Phase-Aware Spatial-Geodesic Generative Adversarial Network

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![BCI Competition IV](https://img.shields.io/badge/Benchmark-BCIC%20IV%202a%20%26%202b-0B5394)](#datasets--hygiene)
[![Status](https://img.shields.io/badge/Manuscript-Elsevier%20cas--dc%20Ready-success)](#reproducibility-package)

Official reproducibility repository for **Phase-Aware Spatial-Geodesic Generative Adversarial Network (PASG-GAN) for Topology-Preserving and Low-Artifact Motor Imagery Electroencephalography Synthesis**.

---

## Table of Contents

- [Overview](#overview)
- [Key Architectural Contributions](#key-architectural-contributions)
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

Data scarcity, day-to-day non-stationarity, and lengthy calibration sessions limit the clinical deployment of non-invasive motor imagery brain-computer interfaces (MI-BCIs). Most existing EEG generative models treat multi-channel scalp recordings as Euclidean 1D sequences or magnitude spectrograms, overlooking cranial geometry, sensor-space phase synchronization, contralateral $\mu$-band ERD lateralization, and ocular transients.

**PASG-GAN** embeds 3D spherical scalp geodesic distance priors into multi-head spatial graph attention layers inside a FiLM-conditioned residual generator, pairs it with a differentiable Sinc-Hilbert single-epoch surrogate connectivity module ($\text{wPLI}$ and $\text{PLV}$), and trains against a Tri-Branch Projection Discriminator with auxiliary class conditioning and lazy $\text{R}_1$ regularization.

---

## Key Architectural Contributions

- **Geodesic-Prior Temporal-Graph Generator ($G_\theta$):** Combines dual-embedding FiLM conditioning (class $y$, subject $s$), multi-scale dilated `ResTemporalFiLM` blocks ($25 \rightarrow 125 \rightarrow 500 \rightarrow 1000$ samples at $250\text{ Hz}$), interleaved `Geo-GAT` layers biased by $-\gamma_l \mathbf{D}_{\text{geo}}$, and global trial-level RMS scaling to preserve intra-trial $\text{C3}/\text{C4}$ power ratios.
- **Differentiable Sinc-Hilbert Connectivity Surrogate ($\Phi_{\text{conn}}$):** Uses 65-tap Hamming-windowed Sinc filters across $\theta$ ($4\text{–}8\text{ Hz}$), $\mu$ ($8\text{–}13\text{ Hz}$), $\beta_{\text{low}}$ ($13\text{–}20\text{ Hz}$), and $\beta_{\text{high}}$ ($20\text{–}30\text{ Hz}$) with FP32 FFT-Hilbert quadrature to compute sensor-space $\text{wPLI}$ and $\text{PLV}$ tensors during backpropagation.
- **Tri-Branch Projection Discriminator ($D_\psi$):** Evaluates temporal waveforms, log-STFT spectrograms, and 8-channel connectivity tensors under spectral normalization, projection conditioning, AC-GAN cross-entropy supervision, and lazy $\text{R}_1$ penalty.
- **Leakage-Controlled Calibration Pipeline:** Uses a Session-T-trained EEGNet teacher for $6\times$ candidate rejection sampling and sample-weighted empirical risk minimization ($w_{\text{syn}} = 0.40$ full-session, $w_{\text{syn}} = 0.25$ for 15% LOSO).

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

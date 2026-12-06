# M3SR: Multi-Scale Multi-Perceptual Mamba for Efficient Spectral Reconstruction

[![AAAI 2026](https://img.shields.io/badge/AAAI-2026-b31b1b.svg)](https://doi.org/10.1609/aaai.v40i15.38297)
[![DOI](https://img.shields.io/badge/DOI-10.1609%2Faaai.v40i15.38297-007398.svg)](https://doi.org/10.1609/aaai.v40i15.38297)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C.svg)](https://pytorch.org/)

Official PyTorch implementation of **"M3SR: Multi-Scale Multi-Perceptual Mamba for Efficient Spectral Reconstruction"** (*Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-26)*, Vol. 40, No. 15, pp. 12979–12987, 2026).

**Authors:** Yuze Zhang¹, Lingjie Li²\*, Qiuzhen Lin¹\*, Zhong Ming¹, Fei Yu¹, and Victor C. M. Leung¹  
¹ College of Computer Science and Software Engineering, Shenzhen University, Shenzhen, China  
² School of Artificial Intelligence, Shenzhen Technology University, Shenzhen, China  
(\* Corresponding authors)

[Paper (AAAI-26 DOI)](https://doi.org/10.1609/aaai.v40i15.38297)

## Overview

Existing Mamba-based spectral reconstruction (SR) methods for recovering hyperspectral images (HSIs) from RGB inputs face two key bottlenecks: (1) **single spatial perception**, which limits holistic modeling across spatial, frequency, and spectral cues; and (2) **single-scale feature extraction**, which struggles to capture both global scene structures and fine local textures.

**M3SR** addresses both challenges by embedding a **Multi-Perceptual Fusion (MPF)** block into a symmetric three-scale U-Net encoder–decoder:

- **Spatial Perceptual Branch (`SS2D`)**: Applies 4-direction 2D Selective Scan (`cross2d`) to capture long-range spatial dependencies with linear complexity.
- **Frequency Perceptual Branch (`FreqMamba`)**: Decomposes features via 1-level 2D Haar Discrete Wavelet Transform (`DWTForward`) into low-frequency (`LL`) and high-frequency (`LH`, `HL`, `HH`) sub-bands, processes them jointly with `SS2D`, and reconstructs via `DWTInverse`.
- **Spectral Perceptual Branch (`SpeMamba`)**: Expands channels by group factor $G$ (default `d_group=4`) and models continuous cross-wavelength dependencies across spectral token groups using a 1D `Mamba` block.
- **Adaptive Multi-Perceptual Fusion (`SSFM`)**: Adaptively fuses the spatial, frequency, and spectral branches with learnable softmax-normalized weights ($\omega_a, \omega_f, \omega_e$) plus a residual connection.
- **Multi-Scale U-Net Integration (`MSM` & `M3SR`)**: Progressively extracts and fuses global, intermediate, and local features with skip connections and automatic reflect padding (to multiples of 8) for arbitrary spatial sizes.

<p align="center">
  <img src="assets/architecture.png" alt="Overview of M3SR architecture and the MPF block" width="100%">
</p>

## Repository Structure

This repository currently releases the standalone PyTorch architecture of **M3SR** together with its selective-scan and Mamba-2 SSD kernels.

```text
M3SR/
├── M3SR.py                          # M3SR model definition and complexity self-test
├── csm_triton.py                    # 2D cross-scan / cross-merge kernels (Triton + PyTorch fallback)
├── csms6s.py                        # Selective scan (S6) wrappers (CUDA / PyTorch)
├── mamba2/                          # Mamba-2 SSD chunk-scan Triton kernels & PyTorch fallback
│   ├── ssd_minimal.py               # selective_scan_chunk_fn entry point & pure-PyTorch fallback
│   ├── ssd_combined.py              # Combined SSD forward/backward Triton kernels
│   ├── ssd_chunk_scan.py            # Chunk-scan Triton kernels
│   ├── ssd_chunk_state.py           # Chunk-state Triton kernels
│   ├── ssd_bmm.py                   # Batched matrix-multiply Triton kernels
│   ├── ssd_state_passing.py         # Inter-chunk state-passing Triton kernels
│   ├── selective_state_update.py    # Selective state update kernels
│   ├── layer_norm.py                # LayerNorm / RMSNorm Triton kernels
│   ├── layernorm_gated.py           # Gated LayerNorm / RMSNorm Triton kernels
│   └── k_activations.py             # Activation helpers
├── assets/
│   └── architecture.png             # M3SR architecture and MPF block diagram (AAAI-26 Fig. 3)
└── README.md
```

### Paper-to-Code Module Map

| Paper Component | Implementation in `M3SR.py` | Role |
| --- | --- | --- |
| M3SR Network | `M3SR` | Reflect padding (`×8`), shallow/output `3×3` conv, residual U-Net wrapper |
| Multi-Scale U-Net Backbone | `MSM` | 3-scale symmetric encoder–decoder (`stage=2` down/upsampling + bottleneck) |
| Stacked MPF Stage | `SSFMB` | Residual stack of `num_blocks` MPF blocks at each scale |
| Multi-Perceptual Fusion (MPF) Block | `SSFM` | Parallel spatial/frequency/spectral branches + softmax adaptive fusion |
| Spatial Perceptual Branch (VSS) | `SS2D` | 4-direction 2D selective scan (`cross_scan_fn` + `selective_scan_chunk_fn`) |
| Frequency Perceptual Branch | `FreqMamba` | Haar 2D DWT → `LayerNorm` + `SS2D` → Haar 2D IDWT |
| Spectral Perceptual Branch | `SpeMamba` | Grouped spectral 1D `Mamba` (`d_group=4`) + `GroupNorm` + `SiLU` |

## Requirements & Installation

- **OS / Hardware**: Linux with an NVIDIA CUDA GPU (`mamba-ssm` and `FreqMamba`'s CUDA wavelet transforms require CUDA)
- **Python**: 3.8+
- **Core Packages**: PyTorch (CUDA), `mamba-ssm`, `timm`, `pytorch-wavelets`, `PyWavelets`, `einops`, `thop`
- **Optional (Recommended)**: `triton` (used automatically by `csm_triton.py` and `mamba2/ssd_minimal.py`; falls back to pure PyTorch if unavailable)

```bash
git clone https://github.com/zhangyuzecn/M3SR.git
cd M3SR

# Install PyTorch matching your CUDA toolkit first, then install dependencies:
pip install mamba-ssm timm einops thop PyWavelets pytorch-wavelets
```

> If `pytorch-wavelets` fails to resolve from PyPI on newer environments, install it directly from source:
> `pip install git+https://github.com/fbcotter/pytorch_wavelets.git`

## Quick Start

### Forward Pass in Python

```python
import torch
from M3SR import M3SR

device = torch.device("cuda")
model = M3SR(
    in_channels=3,
    out_channels=31,
    n_feat=31,
    stage=1,
    d_group=4,
    num_blocks=[1, 1, 1],
).to(device)
model.eval()

rgb = torch.rand(1, 3, 482, 512, device=device)
with torch.no_grad():
    hsi = model(rgb)  # shape: (1, 31, 482, 512)
```

### Model Arguments (`M3SR.__init__`)

| Argument | Default | Description |
| --- | --- | --- |
| `in_channels` | `3` | Number of input RGB channels |
| `out_channels` | `31` | Number of reconstructed HSI spectral bands |
| `n_feat` | `31` | Feature channel width entering/exiting the `MSM` U-Net body (`dim=31`) |
| `stage` | `1` | Number of stacked `MSM` U-Net stages in `self.body` |
| `d_group` | `4` | Spectral group count $G$ in `SpeMamba` (paper default: `4`) |
| `num_blocks` | `[1, 1, 1]` | Number of `SSFM` blocks per U-Net scale `[global, intermediate, local]` |

### Built-in Complexity Profiling Script

`M3SR.py` includes a `__main__` block that profiles parameter count and FLOPs for a `(1, 3, 482, 512)` input using `thop`:

```bash
python M3SR.py
```

> **Note:** The `__main__` block in `M3SR.py` defaults to `gpus = '5'` (`CUDA_VISIBLE_DEVICES = '5'`). On single-GPU machines or different GPU indices, update `gpus` in `M3SR.py` (e.g., `'0'`) before running it directly.

## Experimental Protocol & Main Results

### Training Setup (AAAI-26 Paper)

When integrating `M3SR` into a training pipeline to match the paper's setup:

- **Datasets (31 spectral bands, 400–700 nm)**:
  - **NTIRE2022** (`482 × 512`): 900 train / 20 val / 30 test pairs
  - **NTIRE2020-Clean** & **NTIRE2020-Realworld** (`482 × 512`): 400 train / 30 val / 30 test pairs
  - **CAVE** (`512 × 512`): 26 train / 3 val / 3 test pairs
- **Preprocessing & Augmentation**: RGB inputs rescaled linearly to `[0, 1]`, `128 × 128` paired crops, random rotation and flipping
- **Optimization**: MAE ($L_1$) loss, Adam ($\beta_1 = 0.9, \beta_2 = 0.999$), batch size `32`, initial learning rate `4e-4`, cosine annealing schedule for `100` epochs, spectral groups $G = 4$ (trained on a single NVIDIA RTX 4090)

### Quantitative Comparison (Tables 1 & 2, AAAI-26)

Parameters and FLOPs are measured on a `482 × 512 × 3` RGB input. Best values among the listed methods are shown in **bold**; see Tables 1–2 in the paper for the full 11-method comparison.

#### NTIRE2022 & CAVE

| Method | Params (M) | FLOPs (G) | NTIRE2022 RMSE ↓ | NTIRE2022 PSNR ↑ | NTIRE2022 SAM ↓ | NTIRE2022 MSSIM ↑ | CAVE RMSE ↓ | CAVE PSNR ↑ | CAVE SAM ↓ | CAVE MSSIM ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HSRNet (TNNLS 2021) | 0.683 | 321.078 | 0.0438 | 28.6688 | 6.4454 | 0.9111 | 0.0227 | 33.3828 | 7.8339 | 0.9775 |
| MST++ (CVPRW 2022) | 1.620 | 177.737 | 0.0350 | 30.1822 | **6.0892** | 0.9308 | 0.0205 | 34.6534 | **6.6725** | **0.9826** |
| RepCPSI (TGRS 2023) | 2.078 | 1023.235 | 0.0409 | 29.2083 | 6.4858 | 0.9181 | 0.0229 | 33.6155 | 7.4338 | 0.9772 |
| SSRNet (TNNLS 2023) | 0.388 | 190.479 | 0.0465 | 28.2843 | 6.1205 | 0.9118 | 0.0252 | 32.7655 | 7.4848 | 0.9767 |
| GMSR (arXiv 2024) | **0.019** | **7.988** | 0.0492 | 26.9156 | 8.2357 | 0.8798 | 0.0206 | 34.5797 | 7.4180 | 0.9769 |
| **M3SR (Ours)** | 2.166 | 100.924 | **0.0343** | **31.3995** | 6.6199 | **0.9351** | **0.0184** | **35.6063** | 6.7887 | 0.9814 |

#### NTIRE2020-Clean & NTIRE2020-Realworld

| Method | Params (M) | FLOPs (G) | Clean RMSE ↓ | Clean PSNR ↑ | Clean SAM ↓ | Clean MSSIM ↑ | Realworld RMSE ↓ | Realworld PSNR ↑ | Realworld SAM ↓ | Realworld MSSIM ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HSRNet (TNNLS 2021) | 0.683 | 321.078 | 0.0198 | 37.1743 | 3.6409 | **0.9841** | 0.0213 | 34.5468 | 4.6183 | 0.9592 |
| MST++ (CVPRW 2022) | 1.620 | 177.737 | 0.0198 | 36.3240 | 3.3886 | 0.9833 | 0.0185 | 35.6348 | 4.3617 | 0.9636 |
| RepCPSI (TGRS 2023) | 2.078 | 1023.235 | 0.0212 | 36.2077 | 3.6616 | 0.9802 | 0.0203 | 34.9522 | **4.0163** | 0.9625 |
| SSRNet (TNNLS 2023) | 0.388 | 190.479 | 0.0239 | 35.0742 | 3.6473 | 0.9757 | 0.0210 | 35.0337 | 4.2956 | 0.9591 |
| GMSR (arXiv 2024) | **0.019** | **7.988** | 0.0239 | 33.9653 | 3.9759 | 0.9644 | 0.0278 | 31.9018 | 4.5457 | 0.9456 |
| **M3SR (Ours)** | 2.166 | 100.924 | **0.0196** | **37.7088** | **3.2842** | **0.9841** | **0.0171** | **36.3524** | 4.2843 | **0.9640** |

*(See Tables 1–4 in the AAAI-26 paper for the complete 11-method comparison, branch ablations, and group-size sensitivity study.)*

## Citation

If you find this work helpful for your research, please consider citing our AAAI-26 paper:

> Yuze Zhang, Lingjie Li, Qiuzhen Lin, Zhong Ming, Fei Yu, and Victor C. M. Leung. "M3SR: Multi-Scale Multi-Perceptual Mamba for Efficient Spectral Reconstruction." *Proceedings of the AAAI Conference on Artificial Intelligence*, 40(15): 12979–12987, 2026. [https://doi.org/10.1609/aaai.v40i15.38297](https://doi.org/10.1609/aaai.v40i15.38297)

```bibtex
@inproceedings{Zhang2026M3SR,
  title     = {{M3SR}: Multi-Scale Multi-Perceptual Mamba for Efficient Spectral Reconstruction},
  author    = {Zhang, Yuze and Li, Lingjie and Lin, Qiuzhen and Ming, Zhong and Yu, Fei and Leung, Victor C. M.},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {40},
  number    = {15},
  pages     = {12979--12987},
  year      = {2026},
  doi       = {10.1609/aaai.v40i15.38297}
}
```

## Acknowledgements

This codebase builds upon open-source components from [Mamba / Mamba-2](https://github.com/state-spaces/mamba), [VMamba](https://github.com/MzeroMiko/VMamba), [MST++](https://github.com/caiyuanhao1998/MST-plus-plus), and [pytorch_wavelets](https://github.com/fbcotter/pytorch_wavelets). We thank the authors for making their implementations publicly available.

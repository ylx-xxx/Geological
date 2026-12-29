# Reliability-Aware Multimodal Landslide Semantic Segmentation (Landslide4Sense)

> **中文摘要**：本项目针对 **Landslide4Sense** 14 通道多源遥感影像（12 通道 Sentinel-2 多光谱 + Slope/DEM 地形）的滑坡语义分割任务，系统诊断了朴素早期融合中“跨分辨率粗糙光谱波段侵入 3 通道预训练主干首层”、“单图地形归一化抹平绝对坡度差异”以及“DEM 缺失导致误报崩塌”三大瓶颈；在严格零测试集泄漏协议下提出了两阶段解耦架构——**Stage-1 `Best-Dual (12+2)`** 与 **Stage-2 `Tri-Stream (3+9+2)`**。在 800 张盲测切片上，`Tri-Stream` 在全部多模态模型中取得最高泛化精度（Clean Test IoU `0.4905 ± 0.0086` / 3 种子集成 `0.4960`），并在 DEM 完全缺失（`topo_drop`）场景下较早期融合 `full14-S2-N2` 分别实现 **`+7.35%`（单模型）与 `+8.67%`（集成）IoU 提升**（AP 提升高达 **`+13.00%`**）。

---

## 1. Overview

Automated landslide mapping from multi-source satellite imagery is critical for rapid post-disaster assessment, yet naive 14-channel early fusion on the **Landslide4Sense** benchmark (12 Sentinel-2 multispectral bands + ALOS PALSAR Slope & DEM) suffers from three interrelated failure modes:
1. **Per-patch terrain normalization distortion (`N0`)**: Normalizing Slope and DEM independently per 128×128 patch flattens the physical distinction between flat plains and steep mountain scarps.
2. **Cross-resolution spectral injection shift**: Expanding a 3-channel RGB-pretrained Vision Transformer (`patch_embed`) directly to 12 or 14 channels injects 9 upsampled coarse-resolution (20 m / 60 m) Sentinel-2 bands into the first layer, perturbing pretrained RGB token representations across geographic domains.
3. **Catastrophic vulnerability to terrain missingness (`topo_drop`)**: Tightly coupled early-fusion layers suffer severe false-positive explosions when DEM/Slope channels are missing, voided, or corrupted in mountainous regions.

All experiments in this repository follow an **audited zero-test-leakage protocol**: architecture design, ablations, and checkpoint selection (`ema_best.pt`) are locked exclusively on `ValidData` (245 patches) with SHA-256 frozen manifests prior to a single blind `--confirm-test-once` pass on `TestData` (800 patches).

---

## 2. Two-Stage Architecture Evolution

### Stage 1: `Best-Dual (12+2)` — Dual-Stream Optical–Topographic Swin-UPerNet (`stage1_dual/`)
- **Decoupled Streams**: 12-channel Sentinel-2 Swin-T encoder (`in_chans=12`, LoveDA RGB weights mapped to `[3, 2, 1]`, remaining 9 bands zero-initialized) paired with a lightweight 2-channel depthwise-separable CNN terrain branch (`~1.24M` params) operating under fixed train-set terrain statistics (`N2`).
- **Four-Scale Spatial Reliability Gating**: Per-stage `LayerNorm2d`-balanced gating produces pixel-wise modality weights $(w_{\text{opt}}, w_{\text{topo}})$ initialized at `[2.0, -2.0]` to protect pretrained optical features, plus a zero-initialized discrepancy residual $\gamma \cdot \text{Proj}(|f_{\text{opt}} - f_{\text{topo}}|)$.
- **Training Stabilization**: Mutually exclusive modality perturbation (`20%` optical-only / `20%` terrain-only), cosine-annealed unimodal auxiliary supervision (`0.2 -> 0.0`) to prevent terrain-branch collapse, single-step bilinear decoding (`64×64 -> 128×128`), and `EMA (decay=0.992)` checkpoint selection cutting 3-seed validation variance by >50%.

### Stage 2: `Tri-Stream (3+9+2)` — Diagnostic Refinement (`stage2_tri/`)
- **Motivation**: Controlled Stage-1 external baselines (`ms12-S2-N0`: `0.4761` vs. `RGB-S2-N0`: `0.4990`) pinpointed the 9 coarse Sentinel-2 bands inside `patch_embed` as the primary cause of clean cross-region drop.
- **Lossless 3+9+2 Decoupling**: Keeps the Swin-T trunk strictly **3-channel physical RGB (`in_chans=3`, 100% bit-exact LoveDA `patch_embed` inheritance)**, while routing the **9 coarse spectral bands (`[0, 4..11]`)** and **2 terrain channels (`[12, 13]`)** into two separate lightweight CNN side streams fused via four-scale **Tri-Modal Spatial Reliability Gates** $(w_{\text{rgb}}, w_{\text{spec}}, w_{\text{topo}})$ initialized at `[2.0, -2.0, -2.0]`.

---

## 3. Key Results on `TestData` (800 Patches, 3-View TTA)

All new and historical models are evaluated under the identical `scale=2` (`128 -> 256`), 3-view TTA, and paired corruption (`corrupt_seed=2026`) protocol across 3 random seeds (`2026, 2027, 2028`):

| Model | Input & Norm | 3-Seed Clean Test IoU | 3-Seed Clean Test AP | 3-Seed `topo_drop` IoU | 3-Seed `topo_drop` AP | 3-Seed Ensemble Clean IoU | 3-Seed Ensemble `topo_drop` IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full14-S2-N0` *(Hist. Early)* | 14ch (`N0`) | `0.4710 ± 0.0030` | `0.6741 ± 0.0013` | — | — | — | — |
| `DeepLabV3+ (R50)` *(Ext. CNN)* | 14ch (`N2`) | `0.4721 ± 0.0093` | `0.6937 ± 0.0011` | — | — | — | — |
| `ms12-S2-N0` *(Ext. 12ch Opt)* | 12ch (`N0`) | `0.4761 ± 0.0084` | `0.6910 ± 0.0038` | — | — | — | — |
| `full14-S2-N2` *(Hist. Early)* | 14ch (`N2`) | `0.4864 ± 0.0147` | `0.6863 ± 0.0317` | `0.3800 ± 0.0260` | `0.5534` | `0.4914` | `0.3732` |
| **`Best-Dual (12+2)` *(Stage 1)*** | **12+2 (`N2`)** | `0.4793 ± 0.0122` | `0.6838 ± 0.0079` | `0.4419 ± 0.0133` | `0.6630` | `0.4861` | `0.4432` |
| **`Tri-Stream (3+9+2)` *(Stage 2)*** | **3+9+2 (`N2`)** | **`0.4905 ± 0.0086`** | **`0.6989 ± 0.0119`** | **`0.4535 ± 0.0080`** | **`0.6834`** | **`0.4960`** | **`0.4599`** |
| `RGB-S2-N0` *(Unimodal Ref.)* | 3ch RGB (`N0`) | `0.4990 ± 0.0110` | — | *(N/A)* | *(N/A)* | `0.5065` | *(N/A)* |

**Highlights**:
- **`Tri-Stream (3+9+2)` ranks #1 among all multimodal models** on Clean Test IoU (`0.4905`, single-seed peak `0.4993`), Test F1 (`0.6581`), Test AP (`0.6989`), and generalization gap (`-0.0244`, cutting the `Valid -> Test` drop by 51% vs. Stage 1 and 69% vs. `full14-S2-N0`).
- **Terrain-failure resilience (`topo_drop`)**: `Tri-Stream` outperforms early-fusion `full14-S2-N2` by **`+7.35%` IoU (`+13.00%` AP)** on 3-seed mean and **`+8.67%` IoU (`+10.81%` AP)** under 3-seed ensemble.
- **Honest unimodal reference**: On clean imagery without terrain corruption, the lightweight 3-channel `RGB-S2-N0` baseline (`0.4990` / Ensemble `0.5065`) remains a strong upper reference under the 3,799-patch small-sample regime; see `stage2_tri/REPORT_STAGE2.md` for detailed analysis.

---

## 4. Repository Structure & History Archive

```text
Geological/
├── stage1_dual/              # Stage 1: DualStreamSwinUPerNet (12+2), ablations, REPORT_ANTIGRAVITY.md, 300 DPI figures
├── stage2_tri/               # Stage 2: TriStreamSwinUPerNet (3+9+2), REPORT_STAGE2.md, frozen_manifest_s2.json, 300 DPI figures
├── stage3_ensemble/          # Stage 3: Post-hoc 3-seed logits ensemble & fair ValidData threshold calibration (SUMMARY.md)
├── archive/
│   ├── rsl_20261106/         # Complete archive of prior RSL empirical study root files (original commit 0b6a705e51da)
│   └── ...                   # Earlier historical archives (preserved untouched)
├── .gitignore                # Excludes *.pt, *.pth, *.onnx, *.h5, *.npz, *.ckpt, logs, __pycache__/
└── README.md
```

> **Weights & Dataset Note**: Due to GitHub file-size limits and dataset licensing, trained `.pt` checkpoints, `.npz` terrain statistics, and raw Landslide4Sense `.h5` patches are excluded from Git. Exact SHA-256 checksums for every frozen checkpoint are recorded in `stage1_dual/frozen_manifest.json` and `stage2_tri/frozen_manifest_s2.json`.

---

## 5. Author

**Lexin Yu**  
School of Computer Science and Technology, Harbin Normal University  
Research Interests: Multimodal Learning, Remote Sensing Semantic Segmentation, and Applied AI Systems Engineering  
GitHub: [https://github.com/ylx-xxx](https://github.com/ylx-xxx)

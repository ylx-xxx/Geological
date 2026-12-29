# Multi-Modal Landslide Semantic Segmentation: Dual-Stream (12+2), Tri-Stream (3+9+2) & Ensemble Verification

This directory (`dual_tri_202612/`) contains the complete, reproducible source code, audited experiment reports, frozen SHA-256 manifests, and 300 DPI publication figures from our three-stage Landslide4Sense study conducted under a strict zero-test-leakage protocol (`--confirm-test-once`).

> **Non-Destructive Guarantee**: All historical `master` assets (`archive/`, `code_versions/`, `results/`) remain completely untouched.

## Directory Structure

- **`stage1_dual/`** — **Stage 1 (`DualStreamSwinUPerNet`, 12+2)**:
  - `src/`: Isolated N2 codebase with `train_l4s_qz/dual_stream.py`, `train_l4s_qz/deeplabv3p.py`, `reproducibility/train.py` (`drop_last=True`, `avg_last5.pt`, `EMA`), and `reproducibility/eval_scale2.py` (`--corrupt-mode`).
  - `REPORT_ANTIGRAVITY.md`, `01_audit.md`, `frozen_manifest.json`.
  - `figures/`: 300 DPI PNG + Vector PDF (`fig3_ablation_and_generalization`, `fig4_reliability_heatmaps`, `fig5_robustness_comparison`).
- **`stage2_tri/`** — **Stage 2 Diagnostic Refinement (`TriStreamSwinUPerNet`, 3+9+2)**:
  - `src/`: Stage-2 codebase adding `train_l4s_qz/tri_stream.py` (lossless 3-ch LoveDA RGB trunk + 9-ch coarse spectral CNN + 2-ch terrain CNN + 4-scale tri-modal spatial reliability gates).
  - `REPORT_STAGE2.md`, `frozen_manifest_s2.json`.
  - `figures/`: 300 DPI PNG + Vector PDF (`fig_s2_tri_comparison`, `fig_s2_tri_heatmaps`, `fig_s2_tri_robustness`).
- **`stage3_ensemble/`** — **Stage 3 Post-hoc Verification (3-Seed Ensemble & Fair ValidData Threshold Calibration)**:
  - `run_posthoc_check.py`: Inference-only 3-seed logits ensemble & `ValidData` threshold sweep script.
  - `SUMMARY.md`, `results.json`.

## Summary of Key Results (3 Seeds: `2026 / 2027 / 2028`, `TestData` 800 Patches)

| Model | Clean Test IoU (Mean ± SD) | Clean Test AP | `topo_drop` Test IoU | `topo_drop` Test AP | 3-Seed Ensemble Clean IoU | 3-Seed Ensemble `topo_drop` IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `RGB-S2-N0` *(Hist. 3ch)* | `0.4990 ± 0.0110` | — | — | — | `0.5065` | — |
| `full14-S2-N2` *(Hist. Early)* | `0.4864 ± 0.0147` | `0.6863` | `0.3800 ± 0.0260` | `0.5534` | `0.4914` | `0.3732` |
| `Best-Dual (12+2)` *(Stage 1)* | `0.4793 ± 0.0122` | `0.6838` | `0.4419 ± 0.0133` | `0.6630` | `0.4861` | `0.4432` |
| **`Tri-Stream (3+9+2)` *(Stage 2)*** | **`0.4905 ± 0.0086`** | **`0.6989`** | **`0.4535 ± 0.0080`** | **`0.6834`** | **`0.4960`** | **`0.4599`** |

## Frozen Model Weights (Stored Locally — Excluded from Git)

To respect GitHub's 100 MB file-size limit, trained checkpoints (`.pt`) and `.npz` statistics are ignored via `.gitignore` and archived locally for ONNX deployment:

| Local Filename | Role | Size | SHA-256 |
| :--- | :--- | :---: | :--- |
| `stage1_dual_best_s2027.pt` | Stage 1 Best Single Model (`Best-Dual`, seed 2027 `ema_best.pt`) | 164.72 MB | `2f075a144abef98261555890475f86719478fbd2311cb842aa87ea9742848ed1` |
| `stage2_tri_best_s2028.pt` | Stage 2 Best Single Model (`Tri-Stream`, seed 2028 `ema_best.pt`) | 179.30 MB | `9a7724752bead6280170d0cae84270d8e453c87d954d9c30ced00cc4ac0dd2c8` |
| `stage3_ens_tri_s2026.pt` | Stage 3 Ensemble Member (`Tri-Stream`, seed 2026 `ema_best.pt`) | 179.30 MB | `b1f6ac234e0abdc18316f34ff6274a9364b80139fd475198a6abf0ca63a3fe38` |
| `stage3_ens_tri_s2027.pt` | Stage 3 Ensemble Member (`Tri-Stream`, seed 2027 `ema_best.pt`) | 179.30 MB | `3108adf30d6eec0e15d649cd9087c00b95eb569073ad81c1edded69f27e3f09b` |
| `terrain_n2_stats.npz` | Fixed Train-Only N2 Slope/DEM Normalization Stats | 1.57 KB | `e136b906b4dba8e4fecc52e5908ca374cc2b2e70f5e2184be7a73be06f6abe38` |

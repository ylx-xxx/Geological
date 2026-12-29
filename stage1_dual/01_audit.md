# Phase 1: Server Environment & Asset Audit (`01_audit.md`)

- **Audit Timestamp**: 2026-12-29 (UTC+8)
- **Workspace Root**: `~/l4s_dual_exp` (with `~/l4s_dual_exp/runs -> /autodl-fs/data/l4s_dual_exp_runs` for ample storage)

## 1. Hardware & System Resources
- **GPU**: 1 × NVIDIA GeForce RTX 5090 (32,607 MiB VRAM, Driver `620.73.04`)
- **CPU**: Dual-socket Intel(R) Xeon(R) Platinum 8470Q (208 logical cores)
- **System RAM**: 754 GiB total (~613 GiB available)
- **Disk Space**:
  - `/` (system overlay): 30G total, 15G available
  - `/root/autodl-tmp` (local NVMe RAID): 80G total, 12G available (hosts dataset & historical runs read-only)
  - `/autodl-fs/data` (persistent storage): 200G total, **188G available** (linked to `~/l4s_dual_exp/runs` for new checkpoints/outputs)

## 2. Software & Package Versions (`/root/miniconda3/bin/python`)
- **Python**: `3.12.3`
- **PyTorch**: `2.7.0+cu128` (`torch.cuda.is_available() == True`)
- **timm**: `1.0.27`
- **h5py**: `3.16.0`
- **numpy**: `2.4.6`
- **scipy**: `1.18.1`
- **scikit-learn**: `1.9.1`
- **matplotlib**: `3.10.3`
- **segmentation_models_pytorch**: not pre-installed (can be installed via pip if needed for external baseline)

## 3. Codebase & Version Verification (`s2_n2` Parity)
- **Verified N2 Source Directory**: `/root/autodl-tmp/grsl_work_20261103/code_q1_norm_v1` (server origin of `Geological/code_versions/s2_n2/`)
- **Core Integrity Checks**:
  - `reproducibility/core.py` SHA-256: `74c45765bd8a82c4534510ecbe5d156ee7bb2f727b7ea6b1d0f9d01ff3317734` (exact match with frozen `q1_norm_stage1_v1` report)
  - Contains `NORMALIZATION_N2 = 'finite_zero_p1_p99_patch_band_zscore_v1_terrain_train_fixed_v1'`
  - Contains `load_terrain_stats` and `apply_normalization`
  - `reproducibility/train.py` uses `TrainingDataset` + `core.py` (deprecated `train_l4s_qz/dataset.py` is strictly unused)
- **Isolated Copy Created**: `~/l4s_dual_exp/src/`

## 4. Dataset & Fixed Terrain Normalization Statistics
- **Landslide4Sense Root**: `/root/autodl-tmp/datasetss/landslide4Sense`
  - `TrainData/img`: **3,799** `.h5` patches (`TrainData/mask`: 3,804 files; `core.pairs('train')` pairs exact 3,799 `image_*.h5 -> mask_*.h5`, `train_list_sha256 = 8a6c4964...`)
  - `ValidData/img` & `ValidData/mask`: **245** `.h5` patches
  - `TestData/img` & `TestData/test`: **800** `.h5` patches (strictly untouched until Phase 5 single blind test)
- **Terrain N2 Statistics**:
  - NPZ (loaded by `load_terrain_stats`): `/root/autodl-tmp/grsl_work_20261103/q1_norm_stage1_v1/stats/terrain_n2_stats.npz` (SHA-256: `e136b906b4dba8e4fecc52e5908ca374cc2b2e70f5e2184be7a73be06f6abe38`)
  - JSON metadata: `/root/autodl-tmp/grsl_work_20261103/q1_norm_stage1_v1/stats/terrain_n2_stats.json`
  - `Slope (ch 12)`: `mean = 1.2504486902559857`, `std = 0.673978497358082` (`62,242,816` pixels)
  - `DEM (ch 13)`: `mean = 1.6496960918600854`, `std = 1.0725785466274196` (`62,242,816` pixels)

## 5. Pretrained & Historical Baseline Checkpoints (Read-Only)
- **LoveDA Swin-T + UPerNet Checkpoint**: `/root/autodl-tmp/checkpoints/train_la_qz/loveda_best.pth` (SHA-256: `42c8a2967afe258bc8cc5cabc774e3cc5caefa66e60d62fcc9b8751424eca319`)
- **ImageNet-1k Swin-T Checkpoint**: `/root/autodl-tmp/pre_model/model.safetensors`
- **Historical `full14-S2-N2` Checkpoints (3 seeds, for Phase 5.2 Robustness Comparison)**:
  - `/root/autodl-tmp/grsl_work_20261103/q1_norm_stage1_v1/runs/F14-L-S2-N2-2026/best.pt`
  - `/root/autodl-tmp/grsl_work_20261103/q1_norm_stage1_v1/runs/F14-L-S2-N2-2027/best.pt`
  - `/root/autodl-tmp/grsl_work_20261103/q1_norm_stage1_v1/runs/F14-L-S2-N2-2028/best.pt`

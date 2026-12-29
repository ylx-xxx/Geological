"""Post-hoc inference-only verification:
Exp A: 3-seed logits-averaged ensemble (3-view TTA, argmax / t=0.50) on TestData (none & topo_drop).
Exp B: Fair ValidData threshold calibration (t in 0.30..0.70, step 0.02) applied once to TestData (none).
Strictly read-only on all Stage-1, Stage-2, and historical checkpoints.
"""

import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

from train_l4s_qz.scaled_model import SwinUPerNetL4SScaled
from train_l4s_qz.dual_stream import DualStreamSwinUPerNet
from train_l4s_qz.tri_stream import TriStreamSwinUPerNet
from reproducibility.core import load_terrain_stats, metrics, write_json
from reproducibility.evaluate import EvaluationDataset, predict
from reproducibility.eval_scale2 import average_precision

DATA_ROOT = "/root/autodl-tmp/datasetss/landslide4Sense"
STATS_PATH = "/root/autodl-tmp/grsl_work_20261103/q1_norm_stage1_v1/stats/terrain_n2_stats.npz"
OUT_DIR = Path("/root/l4s_stage2_exp/posthoc_check")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_model(kind):
    if kind == "tri":
        return TriStreamSwinUPerNet(num_classes=2, base_size=128, scale=2, use_aux=True)
    if kind == "dual":
        return DualStreamSwinUPerNet(num_classes=2, opt_chans=12, topo_chans=2, base_size=128, scale=2, use_aux=True)
    if kind == "full14":
        return SwinUPerNetL4SScaled(scale=2, base_size=128, in_chans=14)
    if kind == "rgb":
        return SwinUPerNetL4SScaled(scale=2, base_size=128, in_chans=3)
    raise ValueError(kind)


def load_ensemble_models(kind, ckpt_paths, device):
    models = []
    for p in ckpt_paths:
        m = build_model(kind)
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        st = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        m.load_state_dict(st, strict=True)
        models.append(m.to(device).eval())
    return models


def infer_ensemble_probs(models, ds, device, batch_size=64, workers=4):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    probs_list, labels_list = [], []
    with torch.inference_mode():
        for x, y, _ in loader:
            x = x.to(device)
            logits_sum = None
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                for m in models:
                    l = predict(m, x, True).float()
                    logits_sum = l if logits_sum is None else (logits_sum + l)
            avg_logits = logits_sum / float(len(models))
            fg = torch.softmax(avg_logits, dim=1)[:, 1].cpu().numpy()
            y_np = y.numpy()
            valid = y_np != 255
            probs_list.append(fg[valid].astype(np.float32))
            labels_list.append((y_np[valid] == 1).astype(np.uint8))
    return np.concatenate(probs_list), np.concatenate(labels_list)


def eval_threshold(probs, labels, thr):
    pred = (probs >= thr).astype(np.int64)
    y = labels.astype(np.int64)
    cm = np.bincount(2 * y + pred, minlength=4).reshape(2, 2)
    return metrics(cm)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    terrain_stats = load_terrain_stats(STATS_PATH)

    groups = [
        {
            "name": "Tri-Stream (3+9+2)",
            "kind": "tri",
            "channels": "full14",
            "norm_mode": "n2",
            "has_topo": True,
            "ckpts": [
                f"/root/l4s_stage2_exp/runs/tri_stream_s{s}/ema_best.pt"
                for s in [2026, 2027, 2028]
            ],
        },
        {
            "name": "Best-Dual (12+2)",
            "kind": "dual",
            "channels": "full14",
            "norm_mode": "n2",
            "has_topo": True,
            "ckpts": [
                f"/root/l4s_dual_exp/runs/best_dual_s{s}/ema_best.pt"
                for s in [2026, 2027, 2028]
            ],
        },
        {
            "name": "full14-S2-N2 (Early)",
            "kind": "full14",
            "channels": "full14",
            "norm_mode": "n2",
            "has_topo": True,
            "ckpts": [
                f"/root/autodl-tmp/grsl_work_20261103/q1_norm_stage1_v1/runs/F14-L-S2-N2-{s}/best.pt"
                for s in [2026, 2027, 2028]
            ],
        },
        {
            "name": "RGB-S2-N0 (3ch)",
            "kind": "rgb",
            "channels": "rgb",
            "norm_mode": "n0",
            "has_topo": False,
            "ckpts": [
                f"/root/autodl-tmp/grsl_work_20261103/channel_scale_2x2_20261104/runs/RGB-L-S2-{s}/best.pt"
                for s in [2026, 2027, 2028]
            ],
        },
    ]

    thresholds = [round(0.30 + 0.02 * k, 2) for k in range(21)]
    results = {}

    for g in groups:
        name = g["name"]
        print(f"=== Evaluating 3-seed ensemble: {name} ===", flush=True)
        models = load_ensemble_models(g["kind"], g["ckpts"], device)
        ts = terrain_stats if g["norm_mode"] == "n2" else None

        # 1. ValidData (clean) -> lock best threshold t*
        ds_val = EvaluationDataset(DATA_ROOT, "val", g["channels"], g["norm_mode"], ts)
        val_probs, val_labels = infer_ensemble_probs(models, ds_val, device)
        val_ap = average_precision(val_probs, val_labels)
        val_m05 = eval_threshold(val_probs, val_labels, 0.50)

        best_thr, best_val_m = 0.50, None
        for t in thresholds:
            m = eval_threshold(val_probs, val_labels, t)
            if best_val_m is None or m["Landslide_IoU"] > best_val_m["Landslide_IoU"]:
                best_val_m = m
                best_thr = t
        del val_probs, val_labels

        # 2. TestData (clean / none) -> single pass for both t=0.50 and calibrated t*
        ds_test_clean = EvaluationDataset(DATA_ROOT, "test", g["channels"], g["norm_mode"], ts)
        tst_probs, tst_labels = infer_ensemble_probs(models, ds_test_clean, device)
        tst_ap = average_precision(tst_probs, tst_labels)
        tst_m05 = eval_threshold(tst_probs, tst_labels, 0.50)
        tst_mcal = eval_threshold(tst_probs, tst_labels, best_thr)
        del tst_probs, tst_labels

        # 3. TestData (topo_drop, corrupt_seed=2026) if multimodal
        tst_td = None
        if g["has_topo"]:
            ds_test_td = EvaluationDataset(
                DATA_ROOT, "test", g["channels"], g["norm_mode"], ts,
                corrupt_mode="topo_drop", corrupt_seed=2026
            )
            td_probs, td_labels = infer_ensemble_probs(models, ds_test_td, device)
            td_ap = average_precision(td_probs, td_labels)
            td_m05 = eval_threshold(td_probs, td_labels, 0.50)
            tst_td = {**td_m05, "Landslide_AP": td_ap}
            del td_probs, td_labels

        results[name] = {
            "ckpts": g["ckpts"],
            "val_t050": {**val_m05, "Landslide_AP": val_ap},
            "best_val_thr": best_thr,
            "val_calibrated": best_val_m,
            "test_clean_t050": {**tst_m05, "Landslide_AP": tst_ap},
            "test_clean_calibrated": tst_mcal,
            "test_topo_drop_t050": tst_td,
        }
        del models
        torch.cuda.empty_cache()

    write_json(OUT_DIR / "results.json", results)

    # Render clean Markdown SUMMARY.md
    lines = [
        "# Post-hoc 3 种子集成（Ensemble）与公平阈值校准核验汇总 (`SUMMARY.md`)",
        "",
        "> 纯推理后处理核验（零重训、零修改任何 Stage-1 / Stage-2 冻结产物；所有模型统一 3-View TTA + 3 种子 Logits 平均）。",
        "",
        "## 实验 A：3 种子 Logits 平均集成（默认阈值 `t = 0.50` / `argmax`，`TestData` 800 张）",
        "",
        "### A1. Clean (`none`) 模式",
        "| 模型家族 (3-Seed Ensemble) | Test IoU | Test F1 | Precision | Recall | Test AP |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, r in results.items():
        m = r["test_clean_t050"]
        lines.append(
            f"| **{name}** | `{m['Landslide_IoU']:.4f}` | `{m['Landslide_F1']:.4f}` | "
            f"`{m['Landslide_Precision']:.4f}` | `{m['Landslide_Recall']:.4f}` | `{m['Landslide_AP']:.4f}` |"
        )

    lines += [
        "",
        "### A2. DEM 缺失 (`topo_drop`, `corrupt_seed=2026`) 模式",
        "| 模型家族 (3-Seed Ensemble) | `topo_drop` IoU | `topo_drop` F1 | Precision | Recall | `topo_drop` AP |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, r in results.items():
        m = r["test_topo_drop_t050"]
        if m is None:
            lines.append(f"| {name} | *(N/A, 无地形通道)* | — | — | — | — |")
        else:
            lines.append(
                f"| **{name}** | `{m['Landslide_IoU']:.4f}` | `{m['Landslide_F1']:.4f}` | "
                f"`{m['Landslide_Precision']:.4f}` | `{m['Landslide_Recall']:.4f}` | `{m['Landslide_AP']:.4f}` |"
            )

    lines += [
        "",
        "## 实验 B：公平 `ValidData` 阈值校准（`0.30 ~ 0.70`, 步长 `0.02`，仅 Clean 模式）",
        "",
        "| 模型家族 (3-Seed Ensemble) | Valid IoU (`t=0.50`) | 锁定最优阈值 $t^*$ | Valid IoU ($t^*$) | 校准后 Test IoU ($t^*$) | 校准后 Test F1 | Precision | Recall | $\\Delta$Test IoU (vs `t=0.50`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, r in results.items():
        v0 = r["val_t050"]["Landslide_IoU"]
        thr = r["best_val_thr"]
        vc = r["val_calibrated"]["Landslide_IoU"]
        tc = r["test_clean_calibrated"]
        t0 = r["test_clean_t050"]["Landslide_IoU"]
        delta = tc["Landslide_IoU"] - t0
        lines.append(
            f"| **{name}** | `{v0:.4f}` | **`{thr:.2f}`** | `{vc:.4f}` | **`{tc['Landslide_IoU']:.4f}`** | "
            f"`{tc['Landslide_F1']:.4f}` | `{tc['Landslide_Precision']:.4f}` | `{tc['Landslide_Recall']:.4f}` | `{delta:+.4f}` |"
        )

    summary_md = "\n".join(lines) + "\n"
    (OUT_DIR / "SUMMARY.md").write_text(summary_md, encoding="utf-8")
    print("\n" + summary_md, flush=True)


if __name__ == "__main__":
    main()

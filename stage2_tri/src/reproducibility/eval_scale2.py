"""Unified evaluation entrypoint for scale-1/scale-2 baselines, DualStreamSwinUPerNet, and modality corruptions."""

import argparse
import csv
import importlib.metadata
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from train_l4s_qz.model import SwinUPerNetL4S
from train_l4s_qz.scaled_model import SwinUPerNetL4SScaled
from train_l4s_qz.dual_stream import DualStreamSwinUPerNet
from train_l4s_qz.tri_stream import TriStreamSwinUPerNet
from train_l4s_qz.deeplabv3p import DeepLabV3PlusResNet50
from .core import (
    CHANNELS,
    CORRUPT_MODES,
    NORMALIZATION,
    NORMALIZATION_N2,
    confusion,
    load_terrain_stats,
    metrics,
    sha256,
    write_json,
)
from .evaluate import EvaluationDataset, predict


def average_precision(prob, label):
    """Exact sklearn.average_precision_score equivalent."""
    prob = np.asarray(prob, dtype=np.float64)
    label = np.asarray(label, dtype=bool)
    if label.sum() == 0:
        return float("nan")
    order = np.argsort(-prob, kind="stable")
    p, y = prob[order], label[order]
    distinct = np.where(np.diff(p))[0]
    idx = np.r_[distinct, y.size - 1]
    tps = np.cumsum(y)[idx]
    fps = 1 + idx - tps
    precision = tps / (tps + fps)
    recall = tps / tps[-1]
    prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - prev) * precision))


def build_eval_model(n_in, scale, adapter="none", topo_chans=2, use_aux=0):
    if adapter == "dual":
        return DualStreamSwinUPerNet(
            num_classes=2,
            opt_chans=12,
            topo_chans=topo_chans,
            base_size=128,
            scale=scale,
            use_aux=bool(use_aux),
        )
    if adapter == "tri":
        return TriStreamSwinUPerNet(
            num_classes=2,
            base_size=128,
            scale=scale,
            use_aux=bool(use_aux),
        )
    if adapter == "deeplabv3p_r50":
        return DeepLabV3PlusResNet50(
            num_classes=2,
            in_chans=n_in,
            scale=scale,
            pretrained_imagenet=False,
        )
    if scale == 1:
        return SwinUPerNetL4S(in_chans=n_in, img_size=128)
    return SwinUPerNetL4SScaled(scale=scale, base_size=128, in_chans=n_in)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--expected-sha256", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--confirm-test-once", action="store_true")
    ap.add_argument("--input-scale", required=True, type=int, choices=[1, 2])
    ap.add_argument("--channels", choices=list(CHANNELS), default="full14")
    ap.add_argument("--adapter", choices=["none", "dual", "tri", "deeplabv3p_r50"], default="none")
    ap.add_argument("--topo-chans", type=int, choices=[2, 4], default=2)
    ap.add_argument("--use-aux", type=int, choices=[0, 1], default=0)
    ap.add_argument("--corrupt-mode", choices=list(CORRUPT_MODES), default="none")
    ap.add_argument("--corrupt-seed", type=int, default=2026)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tta", type=int, choices=[0, 1], default=1)
    ap.add_argument("--amp", type=int, choices=[0, 1], default=1)
    ap.add_argument("--norm-mode", choices=["n0", "n2"], default="n0")
    ap.add_argument("--terrain-stats", default="")
    args = ap.parse_args()
    if args.split == "test" and not args.confirm_test_once:
        raise ValueError("split=test 需要显式 --confirm-test-once（最终配置确定后只评一次）")
    if args.topo_chans != 2 and args.adapter != "dual":
        raise ValueError("--topo-chans 4 仅支持 --adapter dual")
    if args.norm_mode == "n2":
        if not args.terrain_stats:
            raise ValueError("n2 requires --terrain-stats")
        terrain_stats = load_terrain_stats(args.terrain_stats)
    else:
        if args.terrain_stats:
            raise ValueError("n0 不接受 --terrain-stats，避免误配")
        terrain_stats = None
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("Use a new output directory")
    actual = sha256(args.checkpoint)
    if actual != args.expected_sha256:
        raise ValueError("Checkpoint SHA256 differs from the frozen identity")

    ds = EvaluationDataset(
        args.data_root,
        args.split,
        args.channels,
        args.norm_mode,
        terrain_stats,
        topo_chans=args.topo_chans,
        corrupt_mode=args.corrupt_mode,
        corrupt_seed=args.corrupt_seed,
    )
    model = build_eval_model(
        len(CHANNELS[args.channels]),
        args.input_scale,
        adapter=args.adapter,
        topo_chans=args.topo_chans,
        use_aux=args.use_aux,
    )
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    out.mkdir(parents=True)
    root = Path(__file__).resolve().parents[1]
    files = [
        Path(__file__),
        Path(__file__).with_name("core.py"),
        Path(__file__).with_name("evaluate.py"),
        root / "train_l4s_qz/model.py",
        root / "train_l4s_qz/scaled_model.py",
        root / "train_l4s_qz/dual_stream.py",
        root / "train_l4s_qz/tri_stream.py",
    ]
    write_json(
        out / "protocol.json",
        {
            "checkpoint_sha256": actual,
            "split": args.split,
            "input_scale": args.input_scale,
            "channels": args.channels,
            "adapter": args.adapter,
            "topo_chans": args.topo_chans,
            "use_aux": bool(args.use_aux),
            "corrupt_mode": args.corrupt_mode,
            "corrupt_seed": args.corrupt_seed,
            "normalization": NORMALIZATION if args.norm_mode == "n0" else NORMALIZATION_N2,
            "normalization_mode": args.norm_mode,
            "terrain_stats_file": terrain_stats["path"] if terrain_stats else None,
            "terrain_stats_sha256": terrain_stats["sha256"] if terrain_stats else None,
            "terrain_stats_train_list_sha256": (
                terrain_stats["train_list_sha256"] if terrain_stats else None
            ),
            "tta_views": 3 if args.tta else 1,
            "amp": bool(args.amp),
            "checkpoint_load": "strict",
            "sample_count": len(ds),
            "single_inference_pass": True,
            "versions": {
                n: importlib.metadata.version(n)
                for n in ["torch", "timm", "numpy", "h5py"]
            },
            "source_sha256": {str(p.relative_to(root)): sha256(p) for p in files if p.exists()},
        },
    )
    loader = DataLoader(
        ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers
    )
    rows, probs, labels = [], [], []
    total = np.zeros((2, 2), dtype=np.int64)
    started = time.monotonic()
    with torch.inference_mode():
        for x, y, indices in loader:
            x = x.to(device)
            with torch.autocast(
                device_type=device.type,
                enabled=bool(args.amp) and device.type == "cuda",
            ):
                logits = predict(model, x, bool(args.tta)).float()
            pred = logits.argmax(1).cpu().numpy().astype(np.uint8)
            fg = torch.softmax(logits, 1)[:, 1].cpu().numpy()
            for p, g, f, i in zip(pred, y.numpy(), fg, indices.tolist()):
                cm = confusion(p, g)
                total += cm
                valid = g != 255
                probs.append(f[valid].astype(np.float32))
                labels.append(g[valid] == 1)
                row = {
                    "sample": ds.samples[i][0].name,
                    "positive_pixels": int((g == 1).sum()),
                    "valid_pixels": int(valid.sum()),
                    **metrics(cm),
                }
                row["foreground_patch_iou"] = (
                    row["Landslide_IoU"] if row["positive_pixels"] else ""
                )
                rows.append(row)
    ap_value = average_precision(np.concatenate(probs), np.concatenate(labels))
    summed = np.array(
        [
            [sum(r["TN"] for r in rows), sum(r["FP"] for r in rows)],
            [sum(r["FN"] for r in rows), sum(r["TP"] for r in rows)],
        ]
    )
    if not np.array_equal(summed, total):
        raise AssertionError("Sample/global counts differ")
    with (out / "per_sample.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {
        **metrics(total),
        "Landslide_AP": ap_value,
        "samples": len(rows),
        "confusion_matrix": total.tolist(),
        "seconds": time.monotonic() - started,
    }
    write_json(out / "metrics.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()

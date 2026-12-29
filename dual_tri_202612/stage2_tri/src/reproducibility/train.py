"""Audited training: validation selection, anti-jitter last-5 / EMA weight averaging, and dual-stream ablations."""

import argparse
from collections import deque
import copy
import csv
import hashlib
import math
import random
import time
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from train_l4s_qz.model import (
    RGB_TARGET_CHANNELS,
    SwinUPerNetL4S,
    adapt_patch_embed_weight,
)
from train_l4s_qz.stca import (
    L4S_EXTRA_CHANNELS,
    L4S_RGB_CHANNELS,
    STCA,
    STCA_EMBED_DIM,
    STCAPatchEmbed,
    adapter_parameter_count,
)
from train_l4s_qz.dual_stream import DualStreamSwinUPerNet
from train_l4s_qz.tri_stream import (
    TriStreamSwinUPerNet,
    TRI_RGB_CHANNELS,
    TRI_SPEC_CHANNELS,
    TRI_TOPO_CHANNELS,
)
from train_l4s_qz.deeplabv3p import DeepLabV3PlusResNet50
from train_l4s_qz.losses import CombinedLoss
from train_l4s_qz.scaled_model import build_swin
from train_l4s_qz.time_budget import time_limit_reached
from .core import (
    CHANNELS,
    NORMALIZATION,
    NORMALIZATION_N2,
    append_derived_topo,
    apply_normalization,
    load_terrain_stats,
    pairs,
    read_h5,
    sha256,
    confusion,
    metrics,
    write_json,
    verify_selection_split,
)
from .evaluate import predict


class TrainingDataset(Dataset):
    """Cache normalized input; supports mutually exclusive modality perturbation & derived terrain features."""

    def __init__(
        self,
        root,
        split,
        channels,
        norm_mode="n0",
        terrain_stats=None,
        topo_chans=2,
        modality_perturb="none",
    ):
        if split not in ["train", "val"]:
            raise ValueError("Training cannot access test data")
        self.split = split
        self.channels = channels
        self.norm_mode = norm_mode
        self.topo_chans = int(topo_chans)
        self.modality_perturb = modality_perturb
        if self.topo_chans == 4 and channels != "full14":
            raise ValueError("topo_chans=4 requires --channels full14")
        self.samples = pairs(root, split)
        self.cache = []
        for ip, mp in self.samples:
            x = apply_normalization(read_h5(ip, "img"), norm_mode, terrain_stats)[
                CHANNELS[channels]
            ]
            y = np.squeeze(read_h5(mp, "mask")).astype(np.int64)
            if not np.isin(y, [0, 1, 255]).all():
                raise ValueError(f"Invalid labels: {mp}")
            if x.shape[-2:] != (128, 128) or y.shape != (128, 128):
                raise ValueError("Expected native 128 x 128 patches")
            self.cache.append((x, y))

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, i):
        x, y = self.cache[i]
        if self.split == "train":
            if random.random() < 0.5:
                x = x[:, :, ::-1]
                y = y[:, ::-1]
            if random.random() < 0.5:
                x = x[:, ::-1, :]
                y = y[::-1, :]
            if random.random() < 0.5:
                k = random.choice([1, 2, 3])
                x = np.rot90(x, k, (1, 2))
                y = np.rot90(y, k)
            if self.topo_chans == 4:
                x = append_derived_topo(x)
            if self.modality_perturb == "none":
                if random.random() < 0.3:
                    x = x + np.random.normal(0, 0.02, x.shape).astype(np.float32)
            elif self.modality_perturb in {"mutual_0.2", "mutual_0.1"}:
                if x.shape[0] < 14:
                    raise ValueError("Mutually exclusive modality perturbation requires >=14 channels")
                p = 0.2 if self.modality_perturb == "mutual_0.2" else 0.1
                u = random.random()
                if u < p:
                    x = x.copy()
                    scale = np.float32(random.uniform(0.7, 1.3))
                    x[:12] = x[:12] * scale + np.random.normal(
                        0.0, 0.05, x[:12].shape
                    ).astype(np.float32)
                elif u < 2.0 * p:
                    x = x.copy()
                    shift = np.float32(random.uniform(-0.25, 0.25))
                    x[12:] = x[12:] + shift + np.random.normal(
                        0.0, 0.05, x[12:].shape
                    ).astype(np.float32)
            elif self.modality_perturb == "tri_mutual_0.4":
                if x.shape[0] < 14:
                    raise ValueError("tri_mutual_0.4 requires 14 channels")
                u = random.random()
                if u < 0.10:
                    x = x.copy()
                    idx = list(TRI_RGB_CHANNELS)
                    scale = np.float32(random.uniform(0.7, 1.3))
                    x[idx] = x[idx] * scale + np.random.normal(
                        0.0, 0.05, x[idx].shape
                    ).astype(np.float32)
                elif u < 0.20:
                    x = x.copy()
                    idx = list(TRI_SPEC_CHANNELS)
                    scale = np.float32(random.uniform(0.7, 1.3))
                    x[idx] = x[idx] * scale + np.random.normal(
                        0.0, 0.05, x[idx].shape
                    ).astype(np.float32)
                elif u < 0.40:
                    x = x.copy()
                    idx = list(TRI_TOPO_CHANNELS)
                    shift = np.float32(random.uniform(-0.25, 0.25))
                    x[idx] = x[idx] + shift + np.random.normal(
                        0.0, 0.05, x[idx].shape
                    ).astype(np.float32)
            else:
                raise ValueError(f"Unknown modality_perturb: {self.modality_perturb}")
        else:
            if self.topo_chans == 4:
                x = append_derived_topo(x)
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())


def resize_bias(source, target):
    """Bicubic interpolation of a square relative-position grid, per head."""
    old = int(source.shape[0] ** 0.5)
    new = int(target.shape[0] ** 0.5)
    if (
        source.ndim != 2
        or target.ndim != 2
        or old * old != source.shape[0]
        or new * new != target.shape[0]
        or source.shape[1] != target.shape[1]
    ):
        raise ValueError("Unsupported relative-position bias shape")
    grid = source.T.reshape(1, source.shape[1], old, old).float()
    grid = torch.nn.functional.interpolate(
        grid, size=(new, new), mode="bicubic", align_corners=False
    )
    return grid.reshape(source.shape[1], new * new).T.to(dtype=target.dtype)


def patch_transfer(source, target, extra="mean", target_channels=None):
    if extra not in {"mean", "random", "zero"}:
        raise ValueError("Unknown extra-channel initialization")
    converted = adapt_patch_embed_weight(
        source, target, extra=extra, target_channels=target_channels
    )
    if converted is None:
        raise ValueError("Unsupported patch embedding shape")
    return converted


def transfer(model, path, extra="mean", target_channels=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if "model" in ckpt else ckpt
    target = model.state_dict()
    converted = {}
    adapted = []
    for key, value in state.items():
        key = key.removeprefix("module.")
        if key not in target:
            continue
        if value.shape == target[key].shape:
            converted[key] = value
        elif key.endswith("patch_embed.proj.weight"):
            converted[key] = patch_transfer(value, target[key], extra, target_channels)
            adapted.append(key)
        elif key.endswith("relative_position_bias_table"):
            converted[key] = resize_bias(value, target[key])
            adapted.append(key)
    allowed = {"fuse.2.weight", "fuse.2.bias"}
    missing = set(target) - set(converted)
    adapter_random = sorted(
        k
        for k in missing
        if ".adapter." in k
        or k.startswith("spec_encoder.")
        or k.startswith("topo_encoder.")
        or k.startswith("gates.")
        or k.startswith("aux_")
    )
    if missing - allowed - set(adapter_random):
        raise RuntimeError(
            f"Incomplete LoveDA transfer: {sorted(missing - allowed - set(adapter_random))}"
        )
    model.load_state_dict(converted, strict=False)
    return {
        "direct_or_adapted_keys": len(converted),
        "adapted_keys": adapted,
        "new_classifier_keys": sorted(missing - set(adapter_random)),
        "adapter_random_keys": adapter_random,
        "source_sha256": sha256(path),
    }


def state_sha256(model):
    """对模型当前全部参数做确定性指纹，用于记录初始化状态。"""
    h = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        h.update(key.encode("utf-8"))
        h.update(np.ascontiguousarray(value.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


ENCODER_PREFIX = "encoder."


def _convert_imagenet_key(key):
    """把 timm 原始 ImageNet 键转换成 features_only encoder 的键名。"""
    key = key.removeprefix("module.").removeprefix("model.")
    if key.startswith("head.") or key.startswith("norm."):
        return None
    for i in range(4):
        key = key.replace(f"layers.{i}.", f"layers_{i}.")
    return ENCODER_PREFIX + key


def _read_pretrained(path):
    if str(path).endswith(".safetensors"):
        from safetensors.torch import load_file

        return load_file(path)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt


def encoder_only_transfer(model, path, extra="mean", imagenet=False, target_channels=None):
    """只加载 encoder 权重，解码器及双流地形/门控分支保持各自初始化。"""
    state = _read_pretrained(path)
    target = model.state_dict()
    converted, adapted = {}, []
    for key, value in state.items():
        if imagenet:
            key = _convert_imagenet_key(key)
            if key is None:
                continue
        else:
            key = key.removeprefix("module.")
            if not key.startswith(ENCODER_PREFIX):
                continue
        if key not in target:
            continue
        if value.shape == target[key].shape:
            converted[key] = value
        elif key.endswith("patch_embed.proj.weight"):
            converted[key] = patch_transfer(value, target[key], extra, target_channels)
            adapted.append(key)
        elif key.endswith("relative_position_bias_table"):
            converted[key] = resize_bias(value, target[key])
            adapted.append(key)
    encoder_target = {k for k in target if k.startswith(ENCODER_PREFIX)}
    adapter_random = sorted(k for k in encoder_target if ".adapter." in k)
    missing_encoder = sorted(encoder_target - set(converted) - set(adapter_random))
    if missing_encoder:
        raise RuntimeError(f"Incomplete encoder transfer: {missing_encoder}")
    decoder_random = sorted(k for k in target if not k.startswith(ENCODER_PREFIX))
    model.load_state_dict(converted, strict=False)
    return {
        "direct_or_adapted_keys": len(converted),
        "adapted_keys": adapted,
        "encoder_keys_loaded": len(converted),
        "random_decoder_keys": decoder_random,
        "random_decoder_key_count": len(decoder_random),
        "adapter_random_keys": adapter_random,
        "source_sha256": sha256(path),
    }


def expand_patch_embed(model, in_chans):
    """把 3 通道 patch_embed 扩展为多通道，权重先置零，随后由迁移填充。"""
    proj = model.encoder.patch_embed.proj
    new = torch.nn.Conv2d(
        in_chans,
        proj.out_channels,
        proj.kernel_size,
        stride=proj.stride,
        padding=proj.padding,
        bias=proj.bias is not None,
        device=proj.weight.device,
        dtype=proj.weight.dtype,
    )
    with torch.no_grad():
        new.weight.zero_()
        if proj.bias is not None:
            new.bias.copy_(proj.bias)
    model.encoder.patch_embed.proj = new


def build_l4s_model(in_chans, patch_channel_map="rgb", img_size=128, scale=1):
    if patch_channel_map == "rgb" and in_chans > 3:
        model = build_swin(3, img_size, scale)
        expand_patch_embed(model, in_chans)
        return model
    return build_swin(in_chans, img_size, scale)


def build_stca_model(in_chans=14, img_size=128, fusion="mul", adapter_seed=None):
    if in_chans != 3 + len(L4S_EXTRA_CHANNELS):
        raise ValueError("STCA 只接受 full14（3 个物理 RGB + 11 个额外通道）输入")
    model = SwinUPerNetL4S(in_chans=3, img_size=img_size)
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        if adapter_seed is not None:
            torch.manual_seed(adapter_seed)
        adapter = STCA(
            in_chans=len(L4S_EXTRA_CHANNELS),
            embed_dim=STCA_EMBED_DIM,
            fusion=fusion,
        )
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
    model.encoder.patch_embed = STCAPatchEmbed(model.encoder.patch_embed, adapter)
    return model


def build_dual_model(topo_chans=2, img_size=128, scale=2, use_aux=False):
    return DualStreamSwinUPerNet(
        num_classes=2,
        opt_chans=12,
        topo_chans=topo_chans,
        base_size=img_size,
        scale=scale,
        use_aux=use_aux,
    )


def build_tri_model(img_size=128, scale=2, use_aux=False):
    return TriStreamSwinUPerNet(
        num_classes=2,
        base_size=img_size,
        scale=scale,
        use_aux=use_aux,
    )


class ModelEMA:
    """Warmup-decayed Exponential Moving Average of model parameters and BN buffers."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, ema_v in self.module.state_dict().items():
            src_v = msd[k].detach()
            if ema_v.is_floating_point():
                ema_v.mul_(d).add_(src_v, alpha=1.0 - d)
            else:
                ema_v.copy_(src_v)


def average_state_dicts(snapshots):
    """Arithmetic average of floating-point tensors across the last K epoch checkpoints."""
    keys = list(snapshots[-1][1].keys())
    avg = {}
    n = float(len(snapshots))
    for k in keys:
        ref = snapshots[-1][1][k]
        if ref.is_floating_point():
            acc = torch.zeros_like(ref, dtype=torch.float64)
            for _, st in snapshots:
                acc += st[k].to(dtype=torch.float64)
            avg[k] = (acc / n).to(dtype=ref.dtype)
        else:
            avg[k] = ref.clone()
    return avg


def evaluate_on_loader(model, loader, device):
    model.eval()
    cm = np.zeros((2, 2), dtype=np.int64)
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device, memory_format=torch.channels_last)
            with torch.autocast(
                device_type=device.type, enabled=device.type == "cuda"
            ):
                p = predict(model, x, True).argmax(1).cpu().numpy()
            cm += confusion(p, y.numpy())
    return metrics(cm)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--loveda-checkpoint", default="")
    ap.add_argument("--imagenet-checkpoint", default="")
    ap.add_argument(
        "--initialization",
        choices=["loveda", "loveda_encoder", "imagenet", "imagenet_r50", "random"],
        default="loveda",
    )
    ap.add_argument("--patch-extra", choices=["mean", "random", "zero"], default="mean")
    ap.add_argument(
        "--patch-channel-map",
        choices=["first3", "rgb"],
        default="rgb",
        help="first3: 源 RGB 核原位复制到前 3 个通道（历史行为）；rgb: 映射到物理 RGB 位置",
    )
    ap.add_argument(
        "--protocol", choices=["train_only", "trainval_fixed"], default="train_only"
    )
    ap.add_argument("--channels", choices=list(CHANNELS), required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-seconds", type=int, default=0)
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--empty-penalty-weight", type=float, default=0.0)
    ap.add_argument("--adapter", choices=["none", "stca", "dual", "tri", "deeplabv3p_r50"], default="none")
    ap.add_argument("--adapter-fusion", choices=["mul", "add"], default="mul")
    ap.add_argument("--input-scale", type=int, choices=[1, 2], default=1)
    ap.add_argument("--norm-mode", choices=["n0", "n2"], default="n0")
    ap.add_argument("--terrain-stats", default="")
    ap.add_argument("--topo-chans", type=int, choices=[2, 4], default=2)
    ap.add_argument("--use-aux", type=int, choices=[0, 1], default=0)
    ap.add_argument("--aux-weight", type=float, default=0.2)
    ap.add_argument("--aux-schedule", choices=["constant", "cosine"], default="constant")
    ap.add_argument("--use-ema", type=int, choices=[0, 1], default=0)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument(
        "--modality-perturb",
        choices=["none", "mutual_0.2", "mutual_0.1", "tri_mutual_0.4"],
        default="none",
    )
    args = ap.parse_args()
    if args.input_scale != 1 and args.adapter == "stca":
        raise ValueError("--input-scale 不能与 --adapter stca 组合")
    if args.topo_chans != 2 and args.adapter != "dual":
        raise ValueError("--topo-chans 4 仅支持 --adapter dual")
    if args.use_aux and args.adapter not in {"dual", "tri"}:
        raise ValueError("--use-aux 仅支持 --adapter dual 或 tri")
    if args.norm_mode == "n2":
        if not args.terrain_stats:
            raise ValueError("n2 requires --terrain-stats")
        terrain_stats = load_terrain_stats(args.terrain_stats)
    else:
        if args.terrain_stats:
            raise ValueError("n0 不接受 --terrain-stats，避免误配")
        terrain_stats = None
    if args.initialization in {"loveda", "loveda_encoder"} and not args.loveda_checkpoint:
        raise ValueError("This initialization requires --loveda-checkpoint")
    if args.initialization == "imagenet" and not args.imagenet_checkpoint:
        raise ValueError("imagenet initialization requires --imagenet-checkpoint")
    n_input = len(CHANNELS[args.channels]) + (2 if args.topo_chans == 4 else 0)
    if args.patch_channel_map == "rgb":
        if n_input < 4:
            if args.channels == "rgb":
                args.patch_channel_map = "first3"
            else:
                raise ValueError("rgb 映射只适用于多通道输入（当前通道数 < 4）")
        if args.initialization == "random" and args.patch_channel_map == "rgb":
            raise ValueError("random 初始化没有源 RGB 核，不能使用 rgb 映射")
    if args.adapter == "stca":
        if args.channels != "full14":
            raise ValueError("STCA 只支持 --channels full14")
        if args.patch_channel_map != "rgb":
            raise ValueError("STCA 需要 --patch-channel-map rgb")
    if args.adapter == "dual":
        if args.channels != "full14":
            raise ValueError("DualStreamSwinUPerNet 只支持 --channels full14")
        if args.patch_channel_map != "rgb":
            raise ValueError("DualStreamSwinUPerNet 需要 --patch-channel-map rgb")
    if args.adapter == "tri":
        if args.channels != "full14":
            raise ValueError("TriStreamSwinUPerNet 只支持 --channels full14")
    patch_target_channels = (
        None if args.patch_channel_map == "first3" else RGB_TARGET_CHANNELS
    )
    transfer_target_channels = None if args.adapter in {"stca", "tri"} else patch_target_channels
    if args.protocol == "train_only":
        verify_selection_split("val")
    if args.epochs < 1 or args.batch_size < 2 or args.max_seconds < 0:
        raise ValueError("Invalid training limits")
    out = Path(args.out)
    if out.exists():
        raise FileExistsError("Use a new run directory")
    if "checkpoints" in out.parts:
        raise ValueError(
            "Use a new runs directory; original checkpoint directories are protected"
        )
    out.mkdir(parents=True)
    started = time.monotonic()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_float32_matmul_precision("high")
    source_root = Path(__file__).resolve().parents[1]
    source_files = list(Path(__file__).parent.glob("*.py")) + [
        source_root / "train_l4s_qz/model.py",
        source_root / "train_l4s_qz/losses.py",
        source_root / "train_l4s_qz/stca.py",
        source_root / "train_l4s_qz/scaled_model.py",
        source_root / "train_l4s_qz/dual_stream.py",
        source_root / "train_l4s_qz/tri_stream.py",
        source_root / "train_l4s_qz/deeplabv3p.py",
    ]
    patch_init = {
        "loveda": "positional_source_" + args.patch_extra + "_extra",
        "loveda_encoder": "encoder_only_" + args.patch_extra + "_extra",
        "imagenet": "imagenet_encoder_" + args.patch_extra + "_extra",
        "imagenet_r50": "imagenet_r50_encoder_" + args.patch_extra + "_extra",
        "random": "all_random",
    }[args.initialization]
    if patch_target_channels is not None:
        patch_init += "_rgbmap"
    if args.adapter == "stca":
        patch_init += "_stca_3ch_embed"
    elif args.adapter == "dual":
        patch_init += f"_dual_12opt_{args.topo_chans}topo"
    elif args.adapter == "tri":
        patch_init = "encoder_only_native_3ch_rgb_tri_3_9_2"
    config = vars(args) | {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "argv": sys.argv,
        "selection_split": "val" if args.protocol == "train_only" else None,
        "selection_metric": (
            "Landslide_IoU"
            if args.protocol == "train_only"
            else "prespecified_final_epoch"
        ),
        "normalization": NORMALIZATION if args.norm_mode == "n0" else NORMALIZATION_N2,
        "normalization_mode": args.norm_mode,
        "terrain_stats_file": terrain_stats["path"] if terrain_stats else None,
        "terrain_stats_sha256": terrain_stats["sha256"] if terrain_stats else None,
        "terrain_stats_train_list_sha256": (
            terrain_stats["train_list_sha256"] if terrain_stats else None
        ),
        "terrain_stats_channels": terrain_stats["channels"] if terrain_stats else None,
        "terrain_stats_n_pixels": terrain_stats["n_pixels"] if terrain_stats else None,
        "channel_indices": CHANNELS[args.channels],
        "lr": args.lr,
        "min_lr": args.min_lr,
        "weight_decay": 0.05,
        "label_smoothing": 0.02,
        "loss": (
            f"weighted_ce_plus_weighted_dice_plus_aux_{args.aux_schedule}"
            if (args.adapter in {"dual", "tri"} and args.use_aux)
            else (
                "weighted_ce_plus_weighted_dice"
                if args.empty_penalty_weight == 0.0
                else "weighted_ce_plus_weighted_dice_plus_empty_fp"
            )
        ),
        "empty_penalty_weight": args.empty_penalty_weight,
        "patch_init": patch_init,
        "patch_channel_map": args.patch_channel_map,
        "patch_target_channels": (
            list(patch_target_channels) if patch_target_channels is not None else None
        ),
        "input_channel_count": n_input,
        "model_build": (
            f"tri_stream_3rgb_9spec_2topo_scale{args.input_scale}"
            if args.adapter == "tri"
            else (
                f"dual_stream_12opt_{args.topo_chans}topo_scale{args.input_scale}"
                if args.adapter == "dual"
                else (
                    "rgb_first_then_expand"
                    if patch_target_channels is not None and n_input > 3
                    else "direct"
                )
            )
        ),
        "val_tta_views": 3,
        "initialization_source": {
            "loveda": args.loveda_checkpoint,
            "loveda_encoder": args.loveda_checkpoint,
            "imagenet": args.imagenet_checkpoint,
            "imagenet_r50": "torchvision://ResNet50_Weights.IMAGENET1K_V1",
            "random": None,
        }[args.initialization],
        "source_checkpoint_sha256": (
            sha256(
                args.imagenet_checkpoint
                if args.initialization == "imagenet"
                else args.loveda_checkpoint
            )
            if args.initialization not in {"random", "imagenet_r50"}
            else None
        ),
        "code_sha256": {
            str(p.relative_to(source_root)): sha256(p) for p in source_files if p.exists()
        },
        "torch": torch.__version__,
        "cudnn_benchmark": False,
        "note": "new prospective run, not a replacement for historical scores",
    }
    if args.adapter == "stca":
        config["adapter"] = "stca_v1"
        config["adapter_cli"] = args.adapter
        config["adapter_fusion"] = args.adapter_fusion
        config["adapter_expected_params"] = 11616
        config["patch_target_channels"] = None
        config["patch_extra_effective"] = None
        config["model_build"] = "stca_3ch_rgb_embed_plus_11ch_branch"
    elif args.adapter == "dual":
        config["adapter"] = "dual_stream_v1"
        config["adapter_cli"] = "dual"
        config["topo_chans"] = args.topo_chans
        config["use_aux"] = bool(args.use_aux)
        config["aux_weight"] = args.aux_weight if args.use_aux else 0.0
        config["aux_schedule"] = args.aux_schedule if args.use_aux else None
        config["modality_perturb"] = args.modality_perturb
    elif args.adapter == "tri":
        config["adapter"] = "tri_stream_v1"
        config["adapter_cli"] = "tri"
        config["use_aux"] = bool(args.use_aux)
        config["aux_weight"] = args.aux_weight if args.use_aux else 0.0
        config["aux_schedule"] = args.aux_schedule if args.use_aux else None
        config["modality_perturb"] = args.modality_perturb
    elif args.adapter == "deeplabv3p_r50":
        config["adapter"] = "deeplabv3p_r50"
        config["adapter_cli"] = "deeplabv3p_r50"
        config["model_build"] = f"deeplabv3p_resnet50_scale{args.input_scale}"
    else:
        config["adapter"] = None
    write_json(out / "config.json", config)
    train = TrainingDataset(
        args.data_root,
        "train",
        args.channels,
        args.norm_mode,
        terrain_stats,
        topo_chans=args.topo_chans,
        modality_perturb=args.modality_perturb,
    )
    val = (
        TrainingDataset(
            args.data_root,
            "val",
            args.channels,
            args.norm_mode,
            terrain_stats,
            topo_chans=args.topo_chans,
            modality_perturb="none",
        )
        if args.protocol == "train_only"
        else None
    )
    if args.protocol == "trainval_fixed":
        additional = TrainingDataset(
            args.data_root,
            "val",
            args.channels,
            args.norm_mode,
            terrain_stats,
            topo_chans=args.topo_chans,
            modality_perturb="none",
        )
        train.samples.extend(additional.samples)
        train.cache.extend(additional.cache)
        del additional
    config["train_list_sha256"] = hashlib.sha256(
        "\n".join(
            Path(ip).resolve().relative_to(Path(args.data_root).resolve()).as_posix()
            for ip, _ in train.samples
        ).encode("utf-8")
    ).hexdigest()
    counts = np.array(
        [sum(int((y == c).sum()) for _, y in train.cache) for c in [0, 1]],
        dtype=np.float64,
    )
    weights = 1 / np.sqrt(counts / counts.sum() + 1e-12)
    weights = np.clip(weights / weights.mean(), 0.5, 2.5)
    config["class_weights"] = weights.tolist()
    config["train_samples"] = len(train)
    config["val_samples"] = len(val) if val else 0
    write_json(out / "config.json", config)
    for name, ds in [("train", train), ("val", val)]:
        if ds is None:
            continue
        write_json(
            out / f"{name}_manifest.json",
            [
                {
                    "sample": ip.name,
                    "source_image": str(ip.relative_to(Path(args.data_root))),
                    "image_sha256": sha256(ip),
                    "mask_sha256": sha256(mp),
                }
                for ip, mp in ds.samples
            ],
        )
    gen = torch.Generator().manual_seed(args.seed)
    loaders = [
        DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=(ds is train),
            num_workers=args.workers,
            drop_last=(ds is train),
            pin_memory=True,
            worker_init_fn=seed_worker,
            generator=gen if ds is train else None,
            persistent_workers=args.workers > 0,
        )
        for ds in [train, val]
        if ds is not None
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.adapter == "stca":
        model = build_stca_model(
            len(CHANNELS[args.channels]),
            img_size=128,
            fusion=args.adapter_fusion,
            adapter_seed=args.seed,
        )
    elif args.adapter == "dual":
        model = build_dual_model(
            topo_chans=args.topo_chans,
            img_size=128,
            scale=args.input_scale,
            use_aux=bool(args.use_aux),
        )
    elif args.adapter == "tri":
        model = build_tri_model(
            img_size=128,
            scale=args.input_scale,
            use_aux=bool(args.use_aux),
        )
    elif args.adapter == "deeplabv3p_r50":
        if args.initialization not in {"imagenet_r50", "random"}:
            raise ValueError("deeplabv3p_r50 requires --initialization imagenet_r50 or random")
        model = DeepLabV3PlusResNet50(
            num_classes=2,
            in_chans=len(CHANNELS[args.channels]),
            scale=args.input_scale,
            pretrained_imagenet=(args.initialization == "imagenet_r50"),
            patch_extra=args.patch_extra,
            target_channels=transfer_target_channels,
        )
    else:
        model = build_l4s_model(
            len(CHANNELS[args.channels]),
            args.patch_channel_map,
            img_size=128,
            scale=args.input_scale,
        )
    if args.initialization == "imagenet_r50":
        transfer_info = {
            "initialization": "imagenet_r50",
            "source": "torchvision.models.ResNet50_Weights.IMAGENET1K_V1",
            "patch_extra": args.patch_extra,
            "target_channels": list(transfer_target_channels) if transfer_target_channels else None,
        }
    elif args.initialization == "loveda":
        transfer_info = transfer(
            model, args.loveda_checkpoint, args.patch_extra, transfer_target_channels
        )
    elif args.initialization == "loveda_encoder":
        transfer_info = encoder_only_transfer(
            model,
            args.loveda_checkpoint,
            args.patch_extra,
            imagenet=False,
            target_channels=transfer_target_channels,
        )
    elif args.initialization == "imagenet":
        transfer_info = encoder_only_transfer(
            model,
            args.imagenet_checkpoint,
            args.patch_extra,
            imagenet=True,
            target_channels=transfer_target_channels,
        )
    else:
        transfer_info = {
            "initialization": "all_random",
            "direct_or_adapted_keys": 0,
            "source_sha256": None,
            "note": (
                "timm create_model(pretrained=False)；未加载任何 checkpoint，"
                "encoder 与 decoder 均为随机初始化"
            ),
        }
    if args.adapter == "stca":
        adapter_params = adapter_parameter_count(model.encoder.patch_embed.adapter)
        if adapter_params != config["adapter_expected_params"]:
            raise RuntimeError(
                f"STCA 参数数量不符: {adapter_params} != {config['adapter_expected_params']}"
            )
        config["adapter_params"] = adapter_params
        transfer_info["adapter_params"] = adapter_params
    elif args.adapter == "dual":
        config["total_params"] = sum(p.numel() for p in model.parameters())
        config["topo_encoder_params"] = sum(p.numel() for p in model.topo_encoder.parameters())
        config["gates_params"] = sum(p.numel() for p in model.gates.parameters())
    elif args.adapter == "tri":
        config["total_params"] = sum(p.numel() for p in model.parameters())
        config["spec_encoder_params"] = sum(p.numel() for p in model.spec_encoder.parameters())
        config["topo_encoder_params"] = sum(p.numel() for p in model.topo_encoder.parameters())
        config["gates_params"] = sum(p.numel() for p in model.gates.parameters())
    transfer_info["init_parity"] = getattr(model, "init_parity", None)
    transfer_info["initial_state_sha256"] = state_sha256(model)
    config["initial_state_sha256"] = transfer_info["initial_state_sha256"]
    config["initialization_description"] = transfer_info.get("note", args.initialization)
    write_json(out / "config.json", config)
    write_json(out / "transfer.json", transfer_info)
    model = model.to(device, memory_format=torch.channels_last)
    ema = ModelEMA(model, decay=args.ema_decay) if args.use_ema else None
    criterion = CombinedLoss(
        class_weights=weights.tolist(),
        label_smoothing=0.02,
        empty_penalty_weight=args.empty_penalty_weight,
    ).to(device)
    if args.adapter in {"dual", "tri"}:
        decay_params, no_decay_params = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if (
                name.startswith("gates.")
                or name.startswith("spec_encoder.")
                or name.startswith("topo_encoder.")
            ) and param.ndim <= 1:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": 0.05},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=args.lr,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, args.epochs, eta_min=args.min_lr
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    best = -1.0
    best_epoch = 0
    ema_best = -1.0
    ema_best_epoch = 0
    ema_last_score = None
    done = 0
    reason = "completed"
    last5_snapshots = deque(maxlen=5)
    for epoch in range(1, args.epochs + 1):
        if time_limit_reached(args.max_seconds, time.monotonic() - started):
            reason = "time_limit"
            break
        if args.adapter in {"dual", "tri"} and args.use_aux:
            if args.aux_schedule == "cosine":
                cur_aux_w = args.aux_weight * 0.5 * (
                    1.0 + math.cos(math.pi * float(epoch - 1) / float(max(args.epochs, 1)))
                )
            else:
                cur_aux_w = args.aux_weight
        else:
            cur_aux_w = 0.0
        model.train()
        loss_sum = 0.0
        batches = 0
        timed_out = False
        for x, y in loaders[0]:
            if time_limit_reached(args.max_seconds, time.monotonic() - started):
                timed_out = True
                break
            x = x.to(device, memory_format=torch.channels_last)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                if args.adapter == "dual" and args.use_aux and cur_aux_w > 0.0:
                    logits, (aux_opt, aux_topo) = model(x, return_aux=True)
                    loss = criterion(logits, y) + cur_aux_w * (
                        criterion(aux_opt, y) + criterion(aux_topo, y)
                    )
                elif args.adapter == "tri" and args.use_aux and cur_aux_w > 0.0:
                    logits, (aux_rgb, aux_spec, aux_topo) = model(x, return_aux=True)
                    loss = criterion(logits, y) + (cur_aux_w / 3.0) * (
                        criterion(aux_rgb, y) + criterion(aux_spec, y) + criterion(aux_topo, y)
                    )
                else:
                    loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)
            loss_sum += loss.item()
            batches += 1
            if args.max_batches > 0 and batches >= args.max_batches:
                break
        if timed_out:
            reason = "time_limit_partial_epoch"
            break
        last5_snapshots.append(
            (epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        )
        if args.protocol == "trainval_fixed":
            scheduler.step()
            done = epoch
            row = {
                "epoch": epoch,
                "train_loss": loss_sum / max(batches, 1),
                "seconds": time.monotonic() - started,
            }
            with (out / "history.csv").open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if epoch == 1:
                    w.writeheader()
                w.writerow(row)
            if epoch == args.epochs:
                torch.save(
                    {
                        "model": model.state_dict(),
                        "epoch": epoch,
                        "config": config,
                        "selection_split": None,
                        "selection_metric": "prespecified_final_epoch",
                    },
                    out / "fixed_final.pt",
                )
                best_epoch = epoch
            print(row, flush=True)
            continue
        score = evaluate_on_loader(model, loaders[1], device)
        ema_iou_val = ""
        if ema is not None and (epoch >= 10 or epoch == args.epochs):
            ema_last_score = evaluate_on_loader(ema.module, loaders[1], device)
            ema_iou_val = ema_last_score["Landslide_IoU"]
            if ema_last_score["Landslide_IoU"] > ema_best:
                ema_best = ema_last_score["Landslide_IoU"]
                ema_best_epoch = epoch
                torch.save(
                    {
                        "model": {k: v.detach().cpu() for k, v in ema.module.state_dict().items()},
                        "epoch": epoch,
                        "config": config,
                        "selection_split": "val",
                        "selection_metric": "ema_best_Landslide_IoU",
                        "validation_metrics": ema_last_score,
                    },
                    out / "ema_best.pt",
                )
        scheduler.step()
        done = epoch
        row = {
            "epoch": epoch,
            "train_loss": loss_sum / max(batches, 1),
            "val_landslide_iou": score["Landslide_IoU"],
            "val_landslide_f1": score["Landslide_F1"],
            "val_precision": score["Landslide_Precision"],
            "val_recall": score["Landslide_Recall"],
            "ema_val_iou": ema_iou_val,
            "seconds": time.monotonic() - started,
        }
        with (out / "history.csv").open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if epoch == 1:
                w.writeheader()
            w.writerow(row)
        if score["Landslide_IoU"] > best:
            best = score["Landslide_IoU"]
            best_epoch = epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "config": config,
                    "selection_split": "val",
                    "selection_metric": "Landslide_IoU",
                    "validation_metrics": score,
                },
                out / "best.pt",
            )
        print(row, flush=True)

    if ema is not None and val is not None:
        ema_final_score = evaluate_on_loader(ema.module, loaders[1], device)
        torch.save(
            {
                "model": {k: v.detach().cpu() for k, v in ema.module.state_dict().items()},
                "epoch": done,
                "config": config,
                "selection_split": "val",
                "selection_metric": "ema_final",
                "validation_metrics": ema_final_score,
            },
            out / "ema_final.pt",
        )
    else:
        ema_final_score = None

    avg_last5_score = None
    avg_last5_epochs = []
    if len(last5_snapshots) > 0:
        avg_last5_epochs = [ep for ep, _ in last5_snapshots]
        avg_state = average_state_dicts(list(last5_snapshots))
        if val is not None:
            model.load_state_dict(avg_state, strict=True)
            avg_last5_score = evaluate_on_loader(model, loaders[1], device)
        torch.save(
            {
                "model": avg_state,
                "epoch": done,
                "epochs_averaged": avg_last5_epochs,
                "config": config,
                "selection_split": "val",
                "selection_metric": "avg_last5_weights",
                "validation_metrics": avg_last5_score,
            },
            out / "avg_last5.pt",
        )

    summary = {
        "completed_epochs": done,
        "planned_epochs": args.epochs,
        "status": reason,
        "best_validation_iou": best if val is not None else None,
        "best_epoch": best_epoch,
        "avg_last5_epochs": avg_last5_epochs,
        "avg_last5_validation_iou": (
            avg_last5_score["Landslide_IoU"] if avg_last5_score is not None else None
        ),
        "avg_last5_validation_f1": (
            avg_last5_score["Landslide_F1"] if avg_last5_score is not None else None
        ),
        "avg_last5_validation_metrics": avg_last5_score,
        "ema_best_validation_iou": ema_best if (ema is not None and ema_best >= 0) else None,
        "ema_best_epoch": ema_best_epoch if (ema is not None and ema_best >= 0) else None,
        "ema_final_validation_iou": (
            ema_final_score["Landslide_IoU"] if ema_final_score is not None else None
        ),
        "selection_split": "val" if val is not None else None,
        "seconds": time.monotonic() - started,
        "test_evaluated": False,
    }
    if (out / "best.pt").exists():
        summary["checkpoint_sha256"] = sha256(out / "best.pt")
    if (out / "avg_last5.pt").exists():
        summary["avg_last5_sha256"] = sha256(out / "avg_last5.pt")
    if (out / "ema_best.pt").exists():
        summary["ema_best_sha256"] = sha256(out / "ema_best.pt")
    if (out / "ema_final.pt").exists():
        summary["ema_final_sha256"] = sha256(out / "ema_final.pt")
    if (out / "fixed_final.pt").exists():
        summary["checkpoint_sha256"] = sha256(out / "fixed_final.pt")
    write_json(out / "summary.json", summary)
    print(summary, flush=True)


if __name__ == "__main__":
    main()

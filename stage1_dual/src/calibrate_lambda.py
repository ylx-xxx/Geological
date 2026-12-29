"""λ 标定：只做前向与一次反向求梯度范数，不更新任何参数、不训练。

判据（写定）：λ 取使新项在冻结基线状态下对 logits 的梯度范数
等于原损失梯度范数的 10%；两臂各测一次，取几何平均并保留 1 位有效数字。
"""
import sys, json
from pathlib import Path
import numpy as np
import torch

BASE = Path("/root/autodl-tmp/grsl_work_20261103")
sys.path.insert(0, str(BASE / "code_objective_v1"))
from train_l4s_qz.model import SwinUPerNetL4S                    # noqa: E402
from train_l4s_qz.losses import CombinedLoss, EmptyPatchBackgroundPenalty  # noqa: E402
from reproducibility.train import TrainingDataset, encoder_only_transfer     # noqa: E402

CKPT = {
    "imagenet": BASE / "imagenet_control_20261103/runs/imagenet_s2026/best.pt",
    "loveda_encoder": BASE / "lr_screening_20261103/runs/loveda_encoder_lr1e-4_s2026/best.pt",
}
SOURCE = {
    "imagenet": Path("/root/autodl-tmp/pre_model/model.safetensors"),
    "loveda_encoder": Path("/root/autodl-tmp/checkpoints/train_la_qz/loveda_best.pth"),
}

ds = TrainingDataset(str("/root/autodl-tmp/datasetss/landslide4Sense"), "train", "rgb")
print("train patches", len(ds), flush=True)
rng = np.random.default_rng(20261104)
idx = rng.choice(len(ds), size=128, replace=False)
xs = torch.stack([torch.from_numpy(ds.cache[i][0].copy()) for i in idx]).cuda()
ys = torch.stack([torch.from_numpy(ds.cache[i][1].copy()) for i in idx]).cuda()
print("empty in sample", int(((ys == 1).flatten(1).sum(1) == 0).sum()), flush=True)

pen = EmptyPatchBackgroundPenalty().cuda()
out = {}
for arm in ("imagenet", "loveda_encoder"):
    torch.manual_seed(2026)
    model = SwinUPerNetL4S(in_chans=3, img_size=128)
    info = encoder_only_transfer(model, str(SOURCE[arm]), "mean", imagenet=(arm == "imagenet"))
    ck = torch.load(CKPT[arm], map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model = model.cuda().eval()
    class_weights = [0.5, 1.7330335696184156]
    crit0 = CombinedLoss(class_weights=class_weights, label_smoothing=0.02, empty_penalty_weight=0.0).cuda()
    stats = []
    for b in range(2):
        x = xs[b*64:(b+1)*64].contiguous(memory_format=torch.channels_last)
        y = ys[b*64:(b+1)*64]
        with torch.no_grad():
            logits = model(x)
        logits = logits.detach().clone().requires_grad_(True)
        l0 = crit0(logits, y)
        le = pen(logits, y)
        g0 = torch.autograd.grad(l0, logits, retain_graph=True)[0]
        ge = torch.autograd.grad(le, logits)[0]
        p = torch.softmax(logits.detach(), 1)[:, 1]
        mask = (y == 0) & ((y == 1).flatten(1).sum(1) == 0)[:, None, None]
        stats.append(dict(L_orig=float(l0), L_emp=float(le), g_orig=float(g0.norm()),
                          g_emp=float(ge.norm()), p_empty=float(p[mask].mean()),
                          n_empty=int(mask.sum())))
    lam_grad = [0.10 * s["g_orig"] / s["g_emp"] for s in stats]
    lam_loss = [0.10 * s["L_orig"] / s["L_emp"] for s in stats]
    out[arm] = {"batches": stats, "lambda_grad10": lam_grad, "lambda_loss10": lam_loss}
    print(arm, json.dumps(out[arm], ensure_ascii=False), flush=True)

import math
geomean = math.exp(sum(math.log(v) for a in out for v in out[a]["lambda_grad10"]) / 6)
print("GEOMEAN_lambda_grad10", geomean, flush=True)
Path("/root/autodl-tmp/grsl_work_20261103/objective_v1_calibration.json").write_text(
    json.dumps({"result": out, "geomean_lambda_grad10": geomean}, indent=2, ensure_ascii=False))

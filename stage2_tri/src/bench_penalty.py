"""只测损失函数的额外耗时，不涉及模型训练或参数更新。"""
import sys, time
from pathlib import Path
import torch
BASE = Path("/root/autodl-tmp/grsl_work_20261103")
sys.path.insert(0, str(BASE / "code_objective_v1"))
from train_l4s_qz.losses import CombinedLoss

torch.manual_seed(0)
logits = torch.randn(64, 2, 128, 128, device="cuda", requires_grad=True)
y = torch.zeros(64, 128, 128, dtype=torch.long, device="cuda")
y[:38, 40:60, 40:60] = 1  # 模拟约 40% 空标注 patch

def bench(w, n=50):
    crit = CombinedLoss(class_weights=[0.5, 1.733], label_smoothing=0.02,
                        empty_penalty_weight=w).cuda()
    for _ in range(5):
        crit(logits, y).backward(); logits.grad = None
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n):
        crit(logits, y).backward(); logits.grad = None
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000

t0, t3 = bench(0.0), bench(3.0)
print(f"lambda=0: {t0:.3f} ms/step; lambda=3: {t3:.3f} ms/step; overhead {100*(t3-t0)/t0:.2f}%")

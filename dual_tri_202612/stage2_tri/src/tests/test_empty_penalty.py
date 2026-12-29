"""空标注前景惩罚项的单元测试（不训练、不读数据、不需要 GPU）。

运行：python -B -m unittest discover -s tests -p 'test_empty_penalty.py' -v
"""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train_l4s_qz.losses import CombinedLoss, EmptyPatchBackgroundPenalty  # noqa: E402


def make_case(batch=2, size=8, seed=0):
    torch.manual_seed(seed)
    logits = torch.randn(batch, 2, size, size, dtype=torch.float32)
    target = torch.zeros(batch, size, size, dtype=torch.long)
    return logits, target


def manual_penalty(logits, target, ignore_index=255):
    """独立实现，避免与被测代码共用同一段逻辑。"""
    p = torch.softmax(logits, dim=1)[:, 1]
    total, count = 0.0, 0
    for b in range(target.shape[0]):
        y = target[b]
        valid = y != ignore_index
        has_pos = bool(((y == 1) & valid).any())
        has_bg = bool(((y == 0) & valid).any())
        if has_pos or not has_bg:
            continue
        m = (y == 0) & valid
        total += float(p[b][m].sum())
        count += int(m.sum())
    return 0.0 if count == 0 else total / count


class TestLambdaZeroRegression(unittest.TestCase):
    def test_zero_weight_skips_module(self):
        crit = CombinedLoss(class_weights=[0.5, 1.7], label_smoothing=0.02,
                            empty_penalty_weight=0.0)
        self.assertIsNone(crit.empty_penalty)
        logits, target = make_case()
        got = float(crit(logits, target))
        want = float(crit.ce_weight * crit.ce(logits, target)
                     + crit.dice_weight * crit.dice(logits, target))
        self.assertEqual(got, want)  # 逐位相同，不是近似

    def test_zero_weight_gradients_identical(self):
        logits, target = make_case(seed=1)
        crit = CombinedLoss(class_weights=[0.5, 1.7], label_smoothing=0.02,
                            empty_penalty_weight=0.0)
        a = logits.clone().requires_grad_(True)
        crit(a, target).backward()
        b = logits.clone().requires_grad_(True)
        (crit.ce_weight * crit.ce(b, target)
         + crit.dice_weight * crit.dice(b, target)).backward()
        self.assertTrue(torch.equal(a.grad, b.grad))


class TestEmptyDefinition(unittest.TestCase):
    def setUp(self):
        self.pen = EmptyPatchBackgroundPenalty(ignore_index=255)

    def test_no_empty_patch_gives_zero(self):
        logits, target = make_case(batch=2)
        target[:, 2:4, 2:4] = 1  # 每个 patch 都有正类
        self.assertEqual(float(self.pen(logits, target)), 0.0)

    def test_all_empty_batch(self):
        logits, target = make_case(batch=3)
        got = float(self.pen(logits, target))
        self.assertAlmostEqual(got, manual_penalty(logits, target), places=6)

    def test_all_ignore_patch_is_not_empty(self):
        logits, target = make_case(batch=1)
        target[:] = 255
        self.assertEqual(float(self.pen(logits, target)), 0.0)

    def test_ignore_pixels_excluded_from_denominator(self):
        logits, target = make_case(batch=1)
        # 让被忽略区域的概率很大，若进入分母/分子就会明显改变结果
        with torch.no_grad():
            logits[0, 1, :2, :2] = 8.0
        target[0, :2, :2] = 255
        got = float(self.pen(logits, target))
        self.assertAlmostEqual(got, manual_penalty(logits, target), places=6)
        # 与“把该区域当背景计入”相比必须不同，证明确实排除了
        alt = target.clone()
        alt[0, :2, :2] = 0
        self.assertNotAlmostEqual(got, float(self.pen(logits, alt)), places=3)

    def test_only_empty_patch_contributes_in_mixed_batch(self):
        logits, target = make_case(batch=2, seed=3)
        target[1, 1:3, 1:3] = 1  # 第二个 patch 有正类
        with torch.no_grad():
            logits[1, 1] = 6.0  # 正类 patch 的背景概率很高
        got = float(self.pen(logits, target))
        self.assertAlmostEqual(got, manual_penalty(logits, target), places=6)


class TestDirectionAndNumerics(unittest.TestCase):
    def test_penalty_increases_with_foreground_probability(self):
        logits, target = make_case(batch=1)
        pen = EmptyPatchBackgroundPenalty()
        low = logits.clone()
        high = logits.clone()
        with torch.no_grad():
            low[0, 1] -= 4.0
            high[0, 1] += 4.0
        self.assertGreater(float(pen(high, target)), float(pen(low, target)))

    def test_gradient_pushes_empty_patch_foreground_down(self):
        logits, target = make_case(batch=1)
        x = logits.clone().requires_grad_(True)
        EmptyPatchBackgroundPenalty()(x, target).backward()
        # 对前景 logit 的梯度为正，梯度下降会降低该 logit → 降低误报概率
        self.assertTrue(torch.all(x.grad[:, 1] >= 0))
        self.assertGreater(float(x.grad[:, 1].mean()), 0.0)

    def test_no_nan_with_large_weight(self):
        logits, target = make_case(batch=2)
        crit = CombinedLoss(class_weights=[0.5, 1.7], label_smoothing=0.02,
                            empty_penalty_weight=50.0)
        value = crit(logits, target)
        self.assertTrue(torch.isfinite(value))

    def test_rng_state_unchanged(self):
        logits, target = make_case(batch=2)
        crit_zero = CombinedLoss(class_weights=[0.5, 1.7], empty_penalty_weight=0.0)
        crit_new = CombinedLoss(class_weights=[0.5, 1.7], empty_penalty_weight=2.0)
        torch.manual_seed(123)
        state = torch.get_rng_state()
        crit_zero(logits, target)
        after_zero = torch.get_rng_state()
        torch.set_rng_state(state)
        crit_new(logits, target)
        after_new = torch.get_rng_state()
        self.assertTrue(torch.equal(after_zero, state))
        self.assertTrue(torch.equal(after_new, state))

    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA 才能检查 AMP")
    def test_amp_gradients_finite(self):
        logits, target = make_case(batch=2)
        logits = logits.cuda()
        target = target.cuda()
        x = logits.clone().requires_grad_(True)
        crit = CombinedLoss(class_weights=[0.5, 1.7], label_smoothing=0.02,
                            empty_penalty_weight=5.0).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            loss = crit(x, target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(torch.isfinite(x.grad).all().item())

    def test_batch_order_invariance(self):
        logits, target = make_case(batch=3, seed=5)
        pen = EmptyPatchBackgroundPenalty()
        perm = torch.tensor([2, 0, 1])
        self.assertAlmostEqual(float(pen(logits, target)),
                               float(pen(logits[perm], target[perm])), places=6)


class TestAgainstReferenceFormula(unittest.TestCase):
    def test_matches_manual_on_many_random_cases(self):
        pen = EmptyPatchBackgroundPenalty()
        for seed in range(10):
            logits, target = make_case(batch=4, size=6, seed=seed)
            target[seed % 4, :2, :] = 1
            if seed % 3 == 0:
                target[1, 0, 0] = 255
            self.assertAlmostEqual(float(pen(logits, target)),
                                   manual_penalty(logits, target), places=6)


if __name__ == "__main__":
    unittest.main()

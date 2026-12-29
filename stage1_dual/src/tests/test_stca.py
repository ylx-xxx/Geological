"""STCA 单元测试：参数量、初始化等价、共享参数与两臂一致性。

运行（服务器快照根目录）：
    /root/miniconda3/bin/python -B -m unittest discover -s tests -p 'test_stca.py' -v
"""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reproducibility.train import build_l4s_model, build_stca_model  # noqa: E402
from train_l4s_qz.stca import (  # noqa: E402
    L4S_EXTRA_CHANNELS,
    L4S_RGB_CHANNELS,
    STCA,
    STCAPatchEmbed,
    adapter_parameter_count,
)

SEED = 2026


def adapter_keys(model):
    return {k for k in model.state_dict() if ".adapter." in k}


class STCATest(unittest.TestCase):
    def test_param_count_and_shape(self):
        torch.manual_seed(SEED)
        adapter = STCA()
        self.assertEqual(adapter_parameter_count(adapter), 11616)
        x = torch.randn(2, 11, 128, 128)
        h0 = torch.randn(2, 32, 32, 96)
        out = adapter(x, h0)
        self.assertEqual(tuple(out.shape), tuple(h0.shape))

    def test_zero_init_is_identity_for_both_fusions(self):
        for fusion in ("mul", "add"):
            torch.manual_seed(SEED)
            adapter = STCA(fusion=fusion)
            x = torch.randn(1, 11, 128, 128)
            h0 = torch.randn(1, 32, 32, 96)
            self.assertTrue(torch.allclose(adapter(x, h0), h0, atol=0, rtol=0))

    def test_two_arms_identical_initial_state(self):
        torch.manual_seed(SEED)
        m_mul = build_stca_model(14, fusion="mul", adapter_seed=SEED)
        torch.manual_seed(SEED)
        m_add = build_stca_model(14, fusion="add", adapter_seed=SEED)
        a, b = m_mul.state_dict(), m_add.state_dict()
        self.assertEqual(set(a), set(b))
        diff = [k for k in a if not torch.equal(a[k], b[k])]
        self.assertEqual(diff, [])

    def test_shared_params_match_rgb_model(self):
        torch.manual_seed(SEED)
        m3 = build_l4s_model(3, "first3", img_size=128)
        torch.manual_seed(SEED)
        m_stca = build_stca_model(14, fusion="mul", adapter_seed=SEED)
        a, b = m3.state_dict(), m_stca.state_dict()
        extra = adapter_keys(m_stca)
        missing = set(a) - set(b)
        self.assertEqual(missing, set())
        diff = [k for k in a if k not in extra and not torch.equal(a[k], b[k])]
        self.assertEqual(diff, [])

    def test_initial_logits_equal_rgb_with_zero_and_nonzero_extra(self):
        torch.manual_seed(SEED)
        m3 = build_l4s_model(3, "first3", img_size=128).eval()
        torch.manual_seed(SEED)
        m14 = build_stca_model(14, fusion="mul", adapter_seed=SEED).eval()
        x3 = torch.randn(1, 3, 128, 128)
        x14 = torch.randn(1, 14, 128, 128)
        x14[:, list(L4S_RGB_CHANNELS)] = x3
        with torch.inference_mode():
            ref = m3(x3)
            for extra_value in (0.0, 1.0):
                probe = x14.clone()
                probe[:, list(L4S_EXTRA_CHANNELS)] = extra_value
                got = m14(probe)
                self.assertLess(float((got - ref).abs().max()), 1e-5)

    def test_fusion_expressions_differ_after_zero_layer_is_filled(self):
        torch.manual_seed(SEED)
        m_mul = build_stca_model(14, fusion="mul", adapter_seed=SEED).eval()
        torch.manual_seed(SEED)
        m_add = build_stca_model(14, fusion="add", adapter_seed=SEED).eval()
        with torch.no_grad():
            for m in (m_mul, m_add):
                m.encoder.patch_embed.adapter.zero.weight.normal_(0, 0.05)
        x = torch.randn(1, 14, 128, 128)
        with torch.inference_mode():
            a = m_mul(x)
            b = m_add(x)
        self.assertGreater(float((a - b).abs().max()), 1e-4)

    def test_patch_embed_parameter_identity(self):
        torch.manual_seed(SEED)
        m = build_stca_model(14, fusion="mul", adapter_seed=SEED)
        wrapper = m.encoder.patch_embed
        self.assertIsInstance(wrapper, STCAPatchEmbed)
        src = wrapper._source_patch_embed
        self.assertIs(wrapper.proj, src.proj)
        self.assertIs(wrapper.norm, src.norm)
        # 键名保持不变，仅新增 adapter.*
        keys = set(m.state_dict())
        self.assertIn("encoder.patch_embed.proj.weight", keys)
        self.assertIn("encoder.patch_embed.norm.weight", keys)
        self.assertTrue(
            any(k == "encoder.patch_embed.adapter.zero.weight" for k in keys)
        )

    def test_rejects_wrong_input_channels(self):
        torch.manual_seed(SEED)
        adapter = STCA()
        with self.assertRaises(ValueError):
            adapter(torch.randn(1, 10, 128, 128), torch.randn(1, 32, 32, 96))


if __name__ == "__main__":
    unittest.main()

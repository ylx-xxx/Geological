"""Dual-Stream Optical-Topographic Swin-UPerNet with Spatial Reliability Gating."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from train_l4s_qz.model import ConvBNReLU


class LayerNorm2d(nn.Module):
    """Channel-wise LayerNorm for NCHW feature maps (stabilizes gate inputs across modalities)."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class DepthwiseSeparableStage(nn.Module):
    """Stride-2 depthwise-separable downsampling + stride-1 residual refinement."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=2, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.GELU(),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, groups=out_ch, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.down(x)
        return h + self.refine(h)


class LightweightTopoEncoder(nn.Module):
    """Lightweight CNN terrain encoder aligned in resolution and channels with 4 Swin-T stages."""

    def __init__(self, in_chans: int = 2, dims=(96, 192, 384, 768)):
        super().__init__()
        c1, c2, c3, c4 = dims
        stem_mid = 48
        # Stage 1: two stride=2 3x3 convolutions (4x downsampling) + linear BN projection
        self.stage1_down = nn.Sequential(
            nn.Conv2d(in_chans, stem_mid, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(stem_mid),
            nn.GELU(),
            nn.Conv2d(stem_mid, c1, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
        )
        self.stage1_refine = nn.Sequential(
            nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1, groups=c1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
            nn.Conv2d(c1, c1, kernel_size=1, bias=False),
            nn.BatchNorm2d(c1),
        )
        # Stages 2-4: stride=2 depthwise-separable conv + BN + GELU
        self.stage2 = DepthwiseSeparableStage(c1, c2)
        self.stage3 = DepthwiseSeparableStage(c2, c3)
        self.stage4 = DepthwiseSeparableStage(c3, c4)

    def forward(self, x: torch.Tensor):
        t1 = self.stage1_down(x)
        t1 = t1 + self.stage1_refine(t1)
        t2 = self.stage2(t1)
        t3 = self.stage3(t2)
        t4 = self.stage4(t3)
        return [t1, t2, t3, t4]


class SpatialReliabilityGate(nn.Module):
    """Pixel-wise modality reliability gate with zero-initialized conflict residual."""

    def __init__(self, dim: int):
        super().__init__()
        mid_ch = max(dim // 4, 32)
        self.norm_opt = LayerNorm2d(dim)
        self.norm_topo = LayerNorm2d(dim)
        self.gate_conv = nn.Sequential(
            nn.Conv2d(dim * 2, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.GELU(),
        )
        self.gate_out = nn.Conv2d(mid_ch, 2, kernel_size=1, bias=True)
        with torch.no_grad():
            self.gate_out.weight.zero_()
            self.gate_out.bias.copy_(torch.tensor([2.0, -2.0], dtype=self.gate_out.bias.dtype))

        self.diff_proj = nn.Sequential(
            nn.BatchNorm2d(dim),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, f_opt: torch.Tensor, f_topo: torch.Tensor):
        cat = torch.cat([self.norm_opt(f_opt), self.norm_topo(f_topo)], dim=1)
        logits = self.gate_out(self.gate_conv(cat))
        weights = torch.softmax(logits.float(), dim=1).to(dtype=f_opt.dtype)
        w_opt = weights[:, 0:1]
        w_topo = weights[:, 1:2]
        conflict = self.diff_proj(torch.abs(f_opt - f_topo))
        f_out = w_opt * f_opt + w_topo * f_topo + self.gamma * conflict
        return f_out, w_opt, w_topo


class DualStreamSwinUPerNet(nn.Module):
    """12-ch Optical Swin-T + K-ch Lightweight Terrain Stream + 4-Scale Spatial Reliability Gate."""

    def __init__(
        self,
        num_classes: int = 2,
        opt_chans: int = 12,
        topo_chans: int = 2,
        backbone: str = "swin_tiny_patch4_window7_224.ms_in1k",
        base_size: int = 128,
        scale: int = 2,
        fpn_dim: int = 256,
        use_aux: bool = False,
    ):
        super().__init__()
        if scale < 1:
            raise ValueError("scale must be >= 1")
        self.num_classes = num_classes
        self.opt_chans = int(opt_chans)
        self.topo_chans = int(topo_chans)
        self.base_size = int(base_size)
        self.scale = int(scale)
        self.img_size = self.base_size * self.scale
        self.use_aux = bool(use_aux)

        # Keep exact attribute name `self.encoder` for encoder_only_transfer compatibility
        self.encoder = timm.create_model(
            backbone,
            pretrained=False,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            img_size=self.img_size,
            in_chans=self.opt_chans,
        )
        self.channels = self.encoder.feature_info.channels()

        self.topo_encoder = LightweightTopoEncoder(
            in_chans=self.topo_chans,
            dims=self.channels,
        )
        self.gates = nn.ModuleList([SpatialReliabilityGate(c) for c in self.channels])

        if self.use_aux:
            aux_in = self.channels[2] + self.channels[3]
            self.aux_opt_head = nn.Conv2d(aux_in, num_classes, kernel_size=1)
            self.aux_topo_head = nn.Conv2d(aux_in, num_classes, kernel_size=1)
        else:
            self.aux_opt_head = None
            self.aux_topo_head = None

        # UPerNet multi-scale decoder
        self.lateral = nn.ModuleList([nn.Conv2d(c, fpn_dim, 1) for c in self.channels])
        self.smooth = nn.ModuleList([ConvBNReLU(fpn_dim, fpn_dim) for _ in self.channels])
        self.ppm = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(s),
                nn.Conv2d(self.channels[-1], fpn_dim, 1, bias=False),
                nn.BatchNorm2d(fpn_dim),
                nn.ReLU(inplace=True),
            )
            for s in [1, 2, 3, 6]
        ])
        self.ppm_bottleneck = ConvBNReLU(fpn_dim * 4 + self.channels[-1], fpn_dim)
        self.fuse = nn.Sequential(
            ConvBNReLU(fpn_dim * 4, fpn_dim),
            nn.Dropout2d(0.1),
            nn.Conv2d(fpn_dim, num_classes, 1),
        )

    def _to_nchw(self, feats):
        out = []
        for i, (f, c) in enumerate(zip(feats, self.channels)):
            if f.ndim != 4:
                raise RuntimeError(f"Feature {i} should be 4D, got {tuple(f.shape)}")
            if f.shape[1] == c:
                out.append(f.contiguous())
            elif f.shape[-1] == c:
                out.append(f.permute(0, 3, 1, 2).contiguous())
            else:
                raise RuntimeError(f"Cannot infer layout for feature {i}: shape={tuple(f.shape)}")
        return out

    def _compute_aux(self, head: nn.Module, f3: torch.Tensor, f4: torch.Tensor, orig_size):
        f4_up = F.interpolate(f4, size=f3.shape[-2:], mode="bilinear", align_corners=False)
        logits = head(torch.cat([f3, f4_up], dim=1))
        return F.interpolate(logits, size=orig_size, mode="bilinear", align_corners=False)

    def forward(self, x: torch.Tensor, return_reliability: bool = False, return_aux: bool = False):
        expected_c = self.opt_chans + self.topo_chans
        if x.ndim != 4 or x.shape[1] != expected_c:
            raise ValueError(f"Expected input (B, {expected_c}, H, W), got {tuple(x.shape)}")
        orig_size = x.shape[-2:]

        if self.scale != 1:
            x_in = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        else:
            x_in = x

        x_opt = x_in[:, :self.opt_chans]
        x_topo = x_in[:, self.opt_chans:self.opt_chans + self.topo_chans]

        opt_feats = self._to_nchw(self.encoder(x_opt))
        topo_feats = self.topo_encoder(x_topo)

        fused_feats = []
        w_opt_list, w_topo_list = [], []
        for gate, fo, ft in zip(self.gates, opt_feats, topo_feats):
            ff, wo, wt = gate(fo, ft)
            fused_feats.append(ff)
            if return_reliability:
                w_opt_list.append(wo)
                w_topo_list.append(wt)

        c1, c2, c3, c4 = fused_feats
        ppm_outs = [c4]
        for ppm in self.ppm:
            y = ppm(c4)
            y = F.interpolate(y, size=c4.shape[-2:], mode="bilinear", align_corners=False)
            ppm_outs.append(y)
        p4 = self.ppm_bottleneck(torch.cat(ppm_outs, dim=1))

        laterals = [
            self.lateral[0](c1),
            self.lateral[1](c2),
            self.lateral[2](c3),
            p4,
        ]
        for i in range(3, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[-2:], mode="bilinear", align_corners=False
            )
        outs = [self.smooth[i](laterals[i]) for i in range(4)]
        target_size = outs[0].shape[-2:]  # 64x64 when base_size=128, scale=2
        outs = [
            o if o.shape[-2:] == target_size
            else F.interpolate(o, size=target_size, mode="bilinear", align_corners=False)
            for o in outs
        ]
        logits_64 = self.fuse(torch.cat(outs, dim=1))
        # Direct single bilinear interpolation back to native 128x128 (eliminating double interpolation)
        out = F.interpolate(logits_64, size=orig_size, mode="bilinear", align_corners=False)

        if not return_aux and not return_reliability:
            return out

        aux_tuple = None
        if return_aux:
            if not self.use_aux or self.aux_opt_head is None or self.aux_topo_head is None:
                raise RuntimeError("return_aux=True requires model built with use_aux=True")
            aux_opt = self._compute_aux(self.aux_opt_head, opt_feats[2], opt_feats[3], orig_size)
            aux_topo = self._compute_aux(self.aux_topo_head, topo_feats[2], topo_feats[3], orig_size)
            aux_tuple = (aux_opt, aux_topo)

        rel_dict = None
        if return_reliability:
            w_opt_up = [
                F.interpolate(w.float(), size=orig_size, mode="bilinear", align_corners=False)
                for w in w_opt_list
            ]
            w_topo_up = [
                F.interpolate(w.float(), size=orig_size, mode="bilinear", align_corners=False)
                for w in w_topo_list
            ]
            rel_dict = {
                "stage_w_opt": w_opt_list,
                "stage_w_topo": w_topo_list,
                "R_opt": torch.stack(w_opt_up, dim=0).mean(dim=0),
                "R_topo": torch.stack(w_topo_up, dim=0).mean(dim=0),
            }

        if return_aux and return_reliability:
            return out, aux_tuple, rel_dict
        if return_aux:
            return out, aux_tuple
        return out, rel_dict

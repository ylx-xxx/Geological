"""Tri-Stream (3-ch Lossless RGB + 9-ch Coarse Spectral + 2-ch Terrain) Swin-UPerNet
with Four-Scale Tri-Modal Spatial Reliability Gating (Stage-2 Diagnostic Refinement).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from train_l4s_qz.model import ConvBNReLU
from train_l4s_qz.dual_stream import LayerNorm2d, LightweightTopoEncoder

# Landslide4Sense 14-band channel indices:
# 0..11: Sentinel-2 B1..B12 (B8A omitted); physical RGB = B4(3), B3(2), B2(1)
# 12: Slope, 13: DEM
TRI_RGB_CHANNELS = (3, 2, 1)
TRI_SPEC_CHANNELS = (0, 4, 5, 6, 7, 8, 9, 10, 11)
TRI_TOPO_CHANNELS = (12, 13)


class TriSpatialReliabilityGate(nn.Module):
    """Pixel-wise 3-way reliability gate (RGB / Coarse-Spectral / Terrain) with
    zero-initialized dual discrepancy residuals.
    """

    def __init__(self, dim: int):
        super().__init__()
        mid_ch = max(dim // 4, 32)
        self.norm_rgb = LayerNorm2d(dim)
        self.norm_spec = LayerNorm2d(dim)
        self.norm_topo = LayerNorm2d(dim)

        self.gate_conv = nn.Sequential(
            nn.Conv2d(dim * 3, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.GELU(),
        )
        self.gate_out = nn.Conv2d(mid_ch, 3, kernel_size=1, bias=True)
        with torch.no_grad():
            self.gate_out.weight.zero_()
            # Initial softmax([2.0, -2.0, -2.0]) ≈ [0.9647, 0.0177, 0.0177]
            self.gate_out.bias.copy_(
                torch.tensor([2.0, -2.0, -2.0], dtype=self.gate_out.bias.dtype)
            )

        self.diff_proj_s = nn.Sequential(
            nn.BatchNorm2d(dim),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        self.diff_proj_t = nn.Sequential(
            nn.BatchNorm2d(dim),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        self.gamma_s = nn.Parameter(torch.zeros(1))
        self.gamma_t = nn.Parameter(torch.zeros(1))

    def forward(self, f_rgb: torch.Tensor, f_spec: torch.Tensor, f_topo: torch.Tensor):
        cat = torch.cat(
            [self.norm_rgb(f_rgb), self.norm_spec(f_spec), self.norm_topo(f_topo)],
            dim=1,
        )
        logits = self.gate_out(self.gate_conv(cat))
        weights = torch.softmax(logits.float(), dim=1).to(dtype=f_rgb.dtype)
        w_rgb = weights[:, 0:1]
        w_spec = weights[:, 1:2]
        w_topo = weights[:, 2:3]

        diff_s = self.diff_proj_s(torch.abs(f_rgb - f_spec))
        diff_t = self.diff_proj_t(torch.abs(f_rgb - f_topo))
        f_out = (
            w_rgb * f_rgb
            + w_spec * f_spec
            + w_topo * f_topo
            + self.gamma_s * diff_s
            + self.gamma_t * diff_t
        )
        return f_out, w_rgb, w_spec, w_topo


class TriStreamSwinUPerNet(nn.Module):
    """3-ch Lossless LoveDA Swin-T RGB Trunk + 9-ch Coarse Spectral CNN + 2-ch Terrain CNN."""

    def __init__(
        self,
        num_classes: int = 2,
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
        self.base_size = int(base_size)
        self.scale = int(scale)
        self.img_size = self.base_size * self.scale
        self.use_aux = bool(use_aux)

        # 1. Lossless 3-ch RGB trunk (100% native LoveDA patch_embed inheritance)
        self.encoder = timm.create_model(
            backbone,
            pretrained=False,
            features_only=True,
            out_indices=(0, 1, 2, 3),
            img_size=self.img_size,
            in_chans=3,
        )
        self.channels = self.encoder.feature_info.channels()

        # 2. Lightweight 9-ch coarse spectral stream (~0.95M params)
        self.spec_encoder = LightweightTopoEncoder(
            in_chans=len(TRI_SPEC_CHANNELS),
            dims=self.channels,
        )
        # 3. Lightweight 2-ch terrain stream (~0.95M params)
        self.topo_encoder = LightweightTopoEncoder(
            in_chans=len(TRI_TOPO_CHANNELS),
            dims=self.channels,
        )

        # 4. Four-scale tri-modal spatial reliability gates
        self.gates = nn.ModuleList([TriSpatialReliabilityGate(c) for c in self.channels])

        # 5. Unimodal Stage 3+4 auxiliary heads (training only, zero inference overhead)
        if self.use_aux:
            aux_in = self.channels[2] + self.channels[3]
            self.aux_rgb_head = nn.Conv2d(aux_in, num_classes, kernel_size=1)
            self.aux_spec_head = nn.Conv2d(aux_in, num_classes, kernel_size=1)
            self.aux_topo_head = nn.Conv2d(aux_in, num_classes, kernel_size=1)
        else:
            self.aux_rgb_head = None
            self.aux_spec_head = None
            self.aux_topo_head = None

        # 6. UPerNet multi-scale decoder (identical to Stage-1)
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
        if x.ndim != 4 or x.shape[1] != 14:
            raise ValueError(f"TriStreamSwinUPerNet expects (B, 14, H, W), got {tuple(x.shape)}")
        orig_size = x.shape[-2:]

        if self.scale != 1:
            x_in = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        else:
            x_in = x

        x_rgb = x_in[:, list(TRI_RGB_CHANNELS)]
        x_spec = x_in[:, list(TRI_SPEC_CHANNELS)]
        x_topo = x_in[:, list(TRI_TOPO_CHANNELS)]

        rgb_feats = self._to_nchw(self.encoder(x_rgb))
        spec_feats = self.spec_encoder(x_spec)
        topo_feats = self.topo_encoder(x_topo)

        fused_feats = []
        w_rgb_list, w_spec_list, w_topo_list = [], [], []
        for gate, fr, fs, ft in zip(self.gates, rgb_feats, spec_feats, topo_feats):
            ff, wr, ws, wt = gate(fr, fs, ft)
            fused_feats.append(ff)
            if return_reliability:
                w_rgb_list.append(wr)
                w_spec_list.append(ws)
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
        target_size = outs[0].shape[-2:]
        outs = [
            o if o.shape[-2:] == target_size
            else F.interpolate(o, size=target_size, mode="bilinear", align_corners=False)
            for o in outs
        ]
        logits_64 = self.fuse(torch.cat(outs, dim=1))
        out = F.interpolate(logits_64, size=orig_size, mode="bilinear", align_corners=False)

        if not return_aux and not return_reliability:
            return out

        aux_tuple = None
        if return_aux:
            if not self.use_aux or self.aux_rgb_head is None:
                raise RuntimeError("return_aux=True requires model built with use_aux=True")
            aux_rgb = self._compute_aux(self.aux_rgb_head, rgb_feats[2], rgb_feats[3], orig_size)
            aux_spec = self._compute_aux(self.aux_spec_head, spec_feats[2], spec_feats[3], orig_size)
            aux_topo = self._compute_aux(self.aux_topo_head, topo_feats[2], topo_feats[3], orig_size)
            aux_tuple = (aux_rgb, aux_spec, aux_topo)

        rel_dict = None
        if return_reliability:
            def _agg(w_list):
                ups = [
                    F.interpolate(w.float(), size=orig_size, mode="bilinear", align_corners=False)
                    for w in w_list
                ]
                return torch.stack(ups, dim=0).mean(dim=0)

            rel_dict = {
                "stage_w_rgb": w_rgb_list,
                "stage_w_spec": w_spec_list,
                "stage_w_topo": w_topo_list,
                "R_rgb": _agg(w_rgb_list),
                "R_spec": _agg(w_spec_list),
                "R_topo": _agg(w_topo_list),
            }

        if return_aux and return_reliability:
            return out, aux_tuple, rel_dict
        if return_aux:
            return out, aux_tuple
        return out, rel_dict

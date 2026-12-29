"""DeepLabV3+ (ResNet-50, OS=16) baseline for Landslide4Sense multi-channel segmentation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

from train_l4s_qz.model import adapt_patch_embed_weight, RGB_TARGET_CHANNELS


class ASPPConv(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, dilation: int):
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class ASPPPooling(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        y = self.proj(self.pool(x))
        return F.interpolate(y, size=size, mode="bilinear", align_corners=False)


class ASPP(nn.Module):
    def __init__(self, in_channels: int, atrous_rates=(6, 12, 18), out_channels: int = 256):
        super().__init__()
        modules = [
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
        ]
        for rate in atrous_rates:
            modules.append(ASPPConv(in_channels, out_channels, rate))
        modules.append(ASPPPooling(in_channels, out_channels))
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(modules) * out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = [conv(x) for conv in self.convs]
        return self.project(torch.cat(res, dim=1))


class DeepLabV3PlusResNet50(nn.Module):
    """Standard DeepLabV3+ with ImageNet-1k ResNet-50 encoder and internal scale factor."""

    def __init__(
        self,
        num_classes: int = 2,
        in_chans: int = 14,
        scale: int = 2,
        pretrained_imagenet: bool = False,
        patch_extra: str = "zero",
        target_channels=RGB_TARGET_CHANNELS,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.in_chans = int(in_chans)
        self.scale = int(scale)

        backbone = resnet50(
            weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained_imagenet else None,
            replace_stride_with_dilation=[False, False, True],
        )
        old_conv1 = backbone.conv1
        if self.in_chans != 3:
            new_conv1 = nn.Conv2d(
                self.in_chans,
                old_conv1.out_channels,
                kernel_size=old_conv1.kernel_size,
                stride=old_conv1.stride,
                padding=old_conv1.padding,
                bias=False,
            )
            if pretrained_imagenet:
                with torch.no_grad():
                    adapted = adapt_patch_embed_weight(
                        old_conv1.weight.detach(),
                        new_conv1.weight.detach(),
                        extra=patch_extra,
                        target_channels=target_channels,
                    )
                    new_conv1.weight.copy_(adapted)
            backbone.conv1 = new_conv1

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1  # 256 ch, stride 4
        self.layer2 = backbone.layer2  # 512 ch, stride 8
        self.layer3 = backbone.layer3  # 1024 ch, stride 16
        self.layer4 = backbone.layer4  # 2048 ch, stride 16 (dilated)

        self.aspp = ASPP(2048, atrous_rates=(6, 12, 18), out_channels=256)
        self.low_proj = nn.Sequential(
            nn.Conv2d(256, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Conv2d(256 + 48, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1),
            nn.Conv2d(256, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_size = x.shape[-2:]
        if self.scale != 1:
            x = F.interpolate(x, scale_factor=self.scale, mode="bilinear", align_corners=False)
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        c1 = self.layer1(x)
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        c4 = self.layer4(c3)

        high = self.aspp(c4)
        low = self.low_proj(c1)
        high = F.interpolate(high, size=low.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.classifier(torch.cat([high, low], dim=1))
        return F.interpolate(logits, size=orig_size, mode="bilinear", align_corners=False)

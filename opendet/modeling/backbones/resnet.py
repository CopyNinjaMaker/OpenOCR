from __future__ import annotations

import torch
from torch import nn


class ResNet50_det(nn.Module):

    def __init__(
        self,
        in_channels=3,
        pretrained=True,
        weights=None,
        out_indices=None,
        **kwargs,
    ):
        super().__init__()
        try:
            from torchvision.models import ResNet50_Weights, resnet50
        except ImportError as exc:
            raise ImportError(
                "ResNet50_det requires torchvision. Please install torch and torchvision."
            ) from exc

        if weights is None and pretrained:
            weights = ResNet50_Weights.IMAGENET1K_V1
        elif not pretrained:
            weights = None

        backbone = resnet50(weights=weights)
        if in_channels != 3:
            conv1 = nn.Conv2d(
                in_channels,
                64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            )
            with torch.no_grad():
                if in_channels == 1:
                    conv1.weight.copy_(backbone.conv1.weight.mean(dim=1, keepdim=True))
                else:
                    nn.init.kaiming_normal_(
                        conv1.weight, mode="fan_out", nonlinearity="relu"
                    )
            backbone.conv1 = conv1

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.out_indices = out_indices if out_indices is not None else [0, 1, 2, 3]
        self._all_out_channels = [256, 512, 1024, 2048]
        self.out_channels = [self._all_out_channels[i] for i in self.out_indices]

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        feats = [c2, c3, c4, c5]
        return [feats[i] for i in self.out_indices]

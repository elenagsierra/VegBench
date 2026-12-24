"""Minimal, inference-only port of Deepbiosphere's joint TResNet-M model."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


DEEPBIOSPHERE_IMAGE_MEAN = [
    0.4859063923358917,
    0.4978790581226349,
    0.4434129297733307,
    0.5152429342269897,
]
DEEPBIOSPHERE_IMAGE_STD = [
    0.16339322924613953,
    0.1428724229335785,
    0.11196965724229813,
    0.15414316952228546,
]
DEEPBIOSPHERE_IMAGE_SIZE = 224
DEEPBIOSPHERE_CLIMATE_SIZE = 19
DEEPBIOSPHERE_EMBEDDING_SIZE = 2048


class ActivatedBatchNorm(nn.Module):
    """Pure-PyTorch equivalent of TresNet's inference-time InPlaceABN.
    https://github.com/mapillary/inplace_abn"""

    def __init__(
        self,
        num_features: int,
        *,
        activation: str = "leaky_relu",
        activation_param: float = 0.01,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.eps = 1e-5
        self.momentum = 0.1
        self.activation = activation
        self.activation_param = activation_param
        self.weight = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.register_buffer("running_mean", torch.zeros(num_features))
        self.register_buffer("running_var", torch.ones(num_features))
        self.register_buffer("num_batches_tracked", torch.tensor(0, dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.batch_norm(
            x,
            self.running_mean,
            self.running_var,
            self.weight,
            self.bias,
            self.training,
            self.momentum,
            self.eps,
        )
        if self.activation == "identity":
            return x
        if self.activation == "relu":
            return F.relu(x, inplace=True)
        if self.activation == "leaky_relu":
            return F.leaky_relu(
                x,
                negative_slope=self.activation_param,
                inplace=True,
            )
        if self.activation == "elu":
            return F.elu(x, alpha=self.activation_param, inplace=True)
        raise ValueError(f"Unsupported activation {self.activation!r}")


def conv2d_abn(
    in_channels: int,
    out_channels: int,
    stride: int,
    *,
    activation: str = "leaky_relu",
    kernel_size: int = 3,
    activation_param: float = 1e-2,
    groups: int = 1,
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            groups=groups,
            bias=False,
        ),
        ActivatedBatchNorm(
            out_channels,
            activation=activation,
            activation_param=activation_param,
        ),
    )


class SpaceToDepth(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        x = x.view(batch, channels, height // 4, 4, width // 4, 4)
        x = x.permute(0, 3, 5, 1, 2, 4).contiguous()
        return x.view(batch, channels * 16, height // 4, width // 4)


class AntiAliasDownsample(nn.Module):
    def __init__(self, channels: int, filt_size: int = 3, stride: int = 2) -> None:
        super().__init__()
        if filt_size != 3 or stride != 2:
            raise ValueError("Deepbiosphere TResNet expects a 3x3, stride-2 filter")
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = x.new_tensor([1.0, 2.0, 1.0])
        filt = base[:, None] * base[None, :]
        filt = (filt / filt.sum()).view(1, 1, 3, 3)
        filt = filt.repeat(self.channels, 1, 1, 1)
        return F.conv2d(
            F.pad(x, (1, 1, 1, 1), mode="reflect"),
            filt,
            stride=2,
            groups=x.shape[1],
        )


class FastAvgPool2d(nn.Module):
    def __init__(self, flatten: bool = False) -> None:
        super().__init__()
        self.flatten = flatten

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.view(x.shape[0], x.shape[1], -1).mean(dim=2)
        return pooled if self.flatten else pooled.view(x.shape[0], x.shape[1], 1, 1)


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction_channels: int) -> None:
        super().__init__()
        self.avg_pool = FastAvgPool2d()
        self.fc1 = nn.Conv2d(channels, reduction_channels, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(reduction_channels, channels, kernel_size=1)
        self.activation = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.avg_pool(x)
        scale = self.fc1(scale)
        scale = self.relu(scale)
        scale = self.fc2(scale)
        return x * self.activation(scale)

## copied from TresNet github repo https://github.com/Alibaba-MIIL/TResNet

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        first = conv2d_abn(
            inplanes,
            planes,
            1,
            activation_param=1e-3,
        )
        self.conv1 = (
            first
            if stride == 1
            else nn.Sequential(first, AntiAliasDownsample(planes))
        )
        self.conv2 = conv2d_abn(planes, planes, 1, activation="identity")
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        reduction = max(planes * self.expansion // 4, 64)
        self.se = SqueezeExcitation(planes * self.expansion, reduction) if use_se else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.downsample(x) if self.downsample is not None else x
        out = self.conv1(x)
        out = self.conv2(out)
        if self.se is not None:
            out = self.se(out)
        return self.relu(out + residual)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        self.conv1 = conv2d_abn(
            inplanes,
            planes,
            1,
            kernel_size=1,
            activation_param=1e-3,
        )
        second = conv2d_abn(
            planes,
            planes,
            1,
            activation_param=1e-3,
        )
        self.conv2 = (
            second
            if stride == 1
            else nn.Sequential(second, AntiAliasDownsample(planes))
        )
        self.conv3 = conv2d_abn(
            planes,
            planes * self.expansion,
            1,
            activation="identity",
            kernel_size=1,
        )
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        reduction = max(planes * self.expansion // 8, 64)
        self.se = SqueezeExcitation(planes, reduction) if use_se else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.downsample(x) if self.downsample is not None else x
        out = self.conv1(x)
        out = self.conv2(out)
        if self.se is not None:
            out = self.se(out)
        out = self.conv3(out)
        return self.relu(out + residual)

## Joint Deepbiosphere architecture

class DeepbiosphereEncoder(nn.Module):
    """Joint NAIP + Bioclim TResNet-M, returning the learned 2048-vector."""

    def __init__(
        self,
        num_species: int,
        num_genera: int,
        num_families: int,
        climate_size: int,
    ) -> None:
        super().__init__()
        self.inplanes = 64
        self.planes = 64

        self.body = nn.Sequential(
            OrderedDict(
                [
                    ("SpaceToDepth", SpaceToDepth()),
                    ("conv1", conv2d_abn(4 * 16, 64, 1)),
                    ("layer1", self._make_layer(BasicBlock, 64, 3, stride=1, use_se=True)),
                    ("layer2", self._make_layer(BasicBlock, 128, 4, stride=2, use_se=True)),
                    ("layer3", self._make_layer(Bottleneck, 256, 11, stride=2, use_se=True)),
                    ("layer4", self._make_layer(Bottleneck, 512, 3, stride=2, use_se=False)),
                ]
            )
        )
        self.global_pool = nn.Sequential(
            OrderedDict([("global_pool_layer", FastAvgPool2d(flatten=True))])
        )
        self.intermediate1 = nn.Sequential(
            nn.Linear(2048, DEEPBIOSPHERE_EMBEDDING_SIZE),
            nn.BatchNorm1d(DEEPBIOSPHERE_EMBEDDING_SIZE),
            nn.ReLU(),
        )

        elu = nn.ELU()
        self.mlp = nn.Sequential(
            nn.Linear(climate_size, 1000),
            elu,
            nn.Linear(1000, 1000),
            elu,
            nn.Linear(1000, 2000),
            elu,
            nn.Dropout(0.25),
            nn.Linear(2000, 2000),
            elu,
            nn.Linear(2000, DEEPBIOSPHERE_EMBEDDING_SIZE),
            nn.BatchNorm1d(DEEPBIOSPHERE_EMBEDDING_SIZE),
            elu,
        )
        self.intermediate2 = nn.Sequential(
            nn.Linear(DEEPBIOSPHERE_EMBEDDING_SIZE * 2, DEEPBIOSPHERE_EMBEDDING_SIZE),
            nn.ReLU(),
        )

        # These trained heads are loaded strictly even though embedding inference
        # returns the fused representation before them.
        self.spec = nn.Linear(DEEPBIOSPHERE_EMBEDDING_SIZE, num_species)
        if num_genera != -1:
            self.gen = nn.Linear(DEEPBIOSPHERE_EMBEDDING_SIZE, num_genera)
        if num_families != -1:
            self.fam = nn.Linear(DEEPBIOSPHERE_EMBEDDING_SIZE, num_families)

    def _make_layer(
        self,
        block: type[BasicBlock] | type[Bottleneck],
        planes: int,
        blocks: int,
        *,
        stride: int,
        use_se: bool,
    ) -> nn.Sequential:
        downsample: nn.Module | None = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample_layers: list[nn.Module] = []
            if stride == 2:
                downsample_layers.append(
                    nn.AvgPool2d(
                        kernel_size=2,
                        stride=2,
                        ceil_mode=True,
                        count_include_pad=False,
                    )
                )
            downsample_layers.append(
                conv2d_abn(
                    self.inplanes,
                    planes * block.expansion,
                    1,
                    activation="identity",
                    kernel_size=1,
                )
            )
            downsample = nn.Sequential(*downsample_layers)

        layers = [
            block(
                self.inplanes,
                planes,
                stride,
                downsample,
                use_se=use_se,
            )
        ]
        self.inplanes = planes * block.expansion
        layers.extend(
            block(self.inplanes, planes, use_se=use_se)
            for _ in range(1, blocks)
        )
        return nn.Sequential(*layers)

    def forward(
        self,
        inputs: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        images, climate = inputs
        image_features = self.global_pool(self.body(images))
        image_features = torch.flatten(image_features, 1)
        image_features = self.intermediate1(image_features)
        climate_features = self.mlp(climate)
        return self.intermediate2(
            torch.cat((image_features, climate_features), dim=1)
        )


def load_model(checkpoint_path: str | Path, config_path: str | Path) -> nn.Module:
    with Path(config_path).open(encoding="utf-8") as file:
        config = json.load(file)
    if str(config["model"]).lower() != "joint_tresnet_m":
        raise ValueError(f"Unsupported Deepbiosphere model {config['model']!r}")
    if str(config["pretrain"]).lower() != "none":
        raise ValueError("This port currently supports the trained four-band model only")
    if int(config["nrasters"]) != DEEPBIOSPHERE_CLIMATE_SIZE:
        raise ValueError(
            f"Expected {DEEPBIOSPHERE_CLIMATE_SIZE} climate inputs, "
            f"got {config['nrasters']}"
        )

    model = DeepbiosphereEncoder(
        num_species=int(config["nspecs"]),
        num_genera=int(config["ngens"]),
        num_families=int(config["nfams"]),
        climate_size=int(config["nrasters"]),
    )
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise TypeError("Deepbiosphere checkpoint has no model_state_dict")
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model

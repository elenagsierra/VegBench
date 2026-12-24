from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torchvision

CRISP_RS_IMG_MEAN = [0.4859063923358917, 0.4978790581226349, 0.4434129297733307, 0.5152429342269897]
CRISP_RS_IMG_STD = [0.16339322924613953, 0.1428724229335785, 0.11196965724229813, 0.15414316952228546]
CRISP_EMBEDDING_SIZE = 512
CRISP_CHANNEL_NUM = 4
CRISP_IMAGE_SIZE = 224


def load_state_dict(path: str | Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(
            f"Unsupported checkpoint payload type: {type(payload).__name__}"
        )
    for key in ("state_dict", "model_state_dict"):
        if key in payload:
            return dict(payload[key])
    return dict(payload)


def select_prefixed_state_dict(
    state_dict: dict[str, torch.Tensor], prefix: str
) -> dict[str, torch.Tensor]:
    return {
        key.removeprefix(prefix): value
        for key, value in state_dict.items()
        if key.startswith(prefix)
    }


class CrispRemoteSensingEncoder(nn.Module):
    def __init__(
        self,
        *,
        encoder_arch: str = "resnet50",
        in_channels: int = CRISP_CHANNEL_NUM,
        embedding_dim: int = CRISP_EMBEDDING_SIZE,
    ):
        super().__init__()
        if encoder_arch == "resnet50":
            model = torchvision.models.resnet50(weights=None)
            if in_channels != 3:
                model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
            model.fc = nn.Linear(model.fc.in_features, embedding_dim)
        elif encoder_arch == "vit_b_16":
            model = torchvision.models.vit_b_16(weights=None)
            if in_channels != 3:
                model.conv_proj = nn.Conv2d(in_channels, 768, kernel_size=(16, 16), stride=(16, 16))
            model.heads.head = nn.Linear(model.heads.head.in_features, embedding_dim)
        else:
            raise ValueError(f"Unsupported CRISP encoder_arch '{encoder_arch}'")
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def load_model(checkpoint_path: str | Path) -> nn.Module:
    model = CrispRemoteSensingEncoder()
    state_dict = load_state_dict(checkpoint_path)
    if any(key.startswith("remote_sensing_encoder.") for key in state_dict):
        state_dict = select_prefixed_state_dict(state_dict, "remote_sensing_encoder.")
    elif any(key.startswith("model.remote_sensing_encoder.") for key in state_dict):
        state_dict = select_prefixed_state_dict(state_dict, "model.remote_sensing_encoder.")
    if state_dict and not any(key.startswith("model.") for key in state_dict):
        state_dict = {f"model.{key}": value for key, value in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    return model

"""Prithvi-EO-2.0 model wrapper for VegBench."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn



PRITHVI_MODEL_VARIANT = "terratorch_prithvi_eo_v2_600_tl"
PRITHVI_IMAGE_SIZE = 224
PRITHVI_NUM_FRAMES = 4
PRITHVI_MEAN = (1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0)
PRITHVI_STD = (2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0)
PRITHVI_PATCH_SIZE = 14
PRITHVI_EMBEDDING_SIZE = 1280
PRITHVI_FINAL_BLOCK = 31



class PrithviV2Encoder(nn.Module):
    """Return a global embedding from final-layer Prithvi spatial tokens."""

    def __init__(self, backbone: nn.Module, *, image_size=PRITHVI_IMAGE_SIZE) -> None:
        super().__init__()
        self.backbone = backbone
        self.patch_tokens = PRITHVI_NUM_FRAMES * (image_size // PRITHVI_PATCH_SIZE) ** 2

    def forward(self, imagery: torch.Tensor, temporal_coords=None, location_coords=None) -> torch.Tensor:
        coords = {}
        if temporal_coords is not None:
            coords["temporal_coords"] = temporal_coords
        if location_coords is not None:
            coords["location_coords"] = location_coords
        output = self.backbone(imagery, **coords)
        if isinstance(output, (list, tuple)):
            if len(output) != 1:
                raise ValueError(
                    f"Expected one requested Prithvi layer, received {len(output)}"
                )
            output = output[0]
        if not isinstance(output, torch.Tensor) or output.ndim != 3:
            shape = getattr(output, "shape", None)
            raise ValueError(f"Unexpected Prithvi output shape: {shape}")
        expected = (self.patch_tokens + 1, PRITHVI_EMBEDDING_SIZE)
        if tuple(output.shape[1:]) != expected:
            raise ValueError(
                f"Expected Prithvi token shape [batch, {expected[0]}, "
                f"{expected[1]}], got {tuple(output.shape)}"
            )
        return output[:, 1:, :].mean(dim=1)


def load_hls_prithvi_model(checkpoint: Path, device: torch.device, *, image_size=PRITHVI_IMAGE_SIZE):
    """Strictly load the released four-frame 600M-TL encoder, without network access."""
    from terratorch.registry import BACKBONE_REGISTRY
    from terratorch.models.backbones.prithvi_vit import checkpoint_filter_fn_vit, PRETRAINED_BANDS

    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    backbone = BACKBONE_REGISTRY.build(
        PRITHVI_MODEL_VARIANT, pretrained=False, bands=PRETRAINED_BANDS,
        num_frames=PRITHVI_NUM_FRAMES, img_size=image_size, out_indices=[PRITHVI_FINAL_BLOCK],
    )
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    state = checkpoint_filter_fn_vit(state, backbone, PRETRAINED_BANDS, PRETRAINED_BANDS)
    backbone.load_state_dict(state, strict=True)
    model = PrithviV2Encoder(backbone, image_size=image_size)
    return model.eval().requires_grad_(False).to(device, dtype=torch.float32)

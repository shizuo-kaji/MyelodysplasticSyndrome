"""Pure-PyTorch Grad-CAM and Grad-CAM++ saliency maps for single-cell inspection."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

matplotlib.use("Agg")
import matplotlib.cm as cm

from .data import _center_crop_pil, load_background_image, paste_on_background, pil_to_normalized_tensor


def compute_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: nn.Module,
    target_index: int = 13,
    plusplus: bool = True,
) -> np.ndarray:
    """Compute Grad-CAM or Grad-CAM++ heatmap in [0, 1] resized to `input_tensor`'s HxW."""
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    def _fwd_hook(_mod: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
        activations.append(out)

    def _bwd_hook(_mod: nn.Module, _gin: tuple, gout: tuple) -> None:
        gradients.append(gout[0])

    h_fwd = target_layer.register_forward_hook(_fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(_bwd_hook)
    try:
        model.eval()
        model.zero_grad()
        x = input_tensor.clone().detach().requires_grad_(True)
        out = model(x)
        score = out[0, target_index]
        score.backward()

        act = activations[0]  # (1, C, H', W')
        grad = gradients[0]   # (1, C, H', W')
        if plusplus:
            grad2 = grad.pow(2)
            grad3 = grad.pow(3)
            denom = 2.0 * grad2 + (act * grad3).sum(dim=(2, 3), keepdim=True)
            denom = torch.where(denom != 0.0, denom, torch.ones_like(denom))
            alpha = grad2 / (denom + 1e-7)
            weights = (alpha * F.relu(grad)).sum(dim=(2, 3), keepdim=True)
        else:
            weights = grad.mean(dim=(2, 3), keepdim=True)

        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().detach().cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max > cam_min:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np
    finally:
        h_fwd.remove()
        h_bwd.remove()


def save_single_cell_gradcam(
    model: nn.Module,
    image_path: str | Path,
    output_path: str | Path,
    bg_image: str | Path | None = None,
    target_index: int = 13,
    scale_to: int = 232,
    crop_size: int = 224,
    alpha: float = 0.45,
    plusplus: bool = True,
    device: torch.device | str = "cpu",
) -> Path:
    """Render and save a side-by-side original + Grad-CAM(++) overlay for one cell image."""
    if getattr(model, "gradcam_layer", None) is None:
        raise ValueError("Model does not expose `gradcam_layer` for Grad-CAM visualization.")

    bg = load_background_image(bg_image)
    with Image.open(image_path) as im:
        cell = im.convert("RGB")
    pasted = paste_on_background(cell, bg, scale_to=scale_to, jitter_factor=1.0)
    cropped = _center_crop_pil(pasted, crop_size)

    x = pil_to_normalized_tensor(cropped).unsqueeze(0).to(device)
    heatmap = compute_gradcam(
        model=model,
        input_tensor=x,
        target_layer=model.gradcam_layer,
        target_index=target_index,
        plusplus=plusplus,
    )

    base_rgb = np.asarray(cropped, dtype=np.float32) / 255.0
    jet_rgb = matplotlib.colormaps["jet"](heatmap)[..., :3].astype(np.float32)
    blended = np.clip((1.0 - alpha) * base_rgb + alpha * jet_rgb, 0.0, 1.0)

    panel = np.concatenate(
        [(base_rgb * 255).astype(np.uint8), (blended * 255).astype(np.uint8)],
        axis=1,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(panel).save(out)
    return out

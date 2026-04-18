"""Utility functions: TV loss, alpha compositing, I/O helpers."""
import os
import torch
import numpy as np
from PIL import Image


def total_variation_loss(texture):
    """Total-variation regularization for texture tensor [1, H, W, 3]."""
    diff_h = texture[:, 1:, :, :] - texture[:, :-1, :, :]
    diff_w = texture[:, :, 1:, :] - texture[:, :, :-1, :]
    return (diff_h.abs().mean() + diff_w.abs().mean()) / 2.0


def save_texture(texture_tensor, path, rgba=True):
    """Save a [1, H, W, 3] float tensor (range [0,1]) as PNG.

    If rgba=True, adds a fully-opaque alpha channel (required by Blender overlay).
    """
    img = texture_tensor[0].detach().cpu().clamp(0, 1).numpy()
    img = (img * 255).astype(np.uint8)
    if rgba:
        alpha = np.full((*img.shape[:2], 1), 255, dtype=np.uint8)
        img = np.concatenate([img, alpha], axis=-1)
        Image.fromarray(img, "RGBA").save(path)
    else:
        Image.fromarray(img, "RGB").save(path)


def load_backgrounds(bg_dir, device="cuda"):
    """Load all background PNGs in *sorted* order → [N, 3, H, W]."""
    from torchvision import transforms

    to_tensor = transforms.ToTensor()
    files = sorted(f for f in os.listdir(bg_dir) if f.endswith(".png"))
    tensors = []
    for f in files:
        img = Image.open(os.path.join(bg_dir, f)).convert("RGB")
        tensors.append(to_tensor(img))
    if tensors:
        return torch.stack(tensors).to(device)
    return None

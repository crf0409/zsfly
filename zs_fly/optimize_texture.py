"""
Main optimisation loop — adversarial texture generation.

Usage:
    python optimize_texture.py
"""
import os
import sys
import time
import random

import torch
import torch.optim as optim

from config import (
    SCENES, YAW_ANGLES, TEXTURE_SIZE, RENDER_SIZE,
    LEARNING_RATE, TOTAL_STEPS, WARMUP_STEPS, VIEWS_PER_STEP,
    VAL_INTERVAL, EARLY_STOP_THRESHOLD,
    CKPT_DIR, RESULT_DIR, DEVICE, NUM_VIEWS,
)
from diff_renderer import DiffRenderer
from yolo_attack import YOLOAdversarialLoss
from utils import save_texture


def main():
    device = torch.device(DEVICE)
    print(f"Device: {device}")
    print(f"Texture: {TEXTURE_SIZE}x{TEXTURE_SIZE}  |  "
          f"Render: {RENDER_SIZE}x{RENDER_SIZE}")
    print(f"Steps: {TOTAL_STEPS}  |  LR: {LEARNING_RATE}  |  "
          f"Warmup: {WARMUP_STEPS}")

    # ── Renderer ──
    renderer = DiffRenderer(device=device)
    for s in SCENES:
        renderer.load_scene(s["name"], s["mesh"])
    renderer.load_backgrounds()

    # ── YOLO adversarial loss ──
    yolo_loss = YOLOAdversarialLoss(device=device)

    # ── Learnable texture ──
    texture = torch.rand(1, TEXTURE_SIZE, TEXTURE_SIZE, 3, device=device)
    texture.requires_grad_(True)

    optimizer  = optim.Adam([texture], lr=LEARNING_RATE)
    scheduler  = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=TOTAL_STEPS
    )

    all_view_idx = list(range(NUM_VIEWS))   # 0 … 11
    best_max_cls = 1.0

    print(f"\n{'=' * 60}")
    print("Starting optimisation …")
    print(f"{'=' * 60}\n")

    for step in range(1, TOTAL_STEPS + 1):
        t0 = time.time()
        optimizer.zero_grad()

        # ── View sampling ──
        if step <= WARMUP_STEPS:
            sample_idx = all_view_idx          # all 12 views
        else:
            sample_idx = random.sample(
                all_view_idx, min(VIEWS_PER_STEP, NUM_VIEWS)
            )

        # ── Render + YOLO loss (per scene, accumulate grads) ──
        step_losses = {}
        n_scenes = len(SCENES)
        for scene_cfg in SCENES:
            name   = scene_cfg["name"]
            radius = scene_cfg["radius"]

            images = renderer.render(
                texture, name, radius, sample_idx
            )                                              # [N, 3, H, W]

            loss, ld = yolo_loss.compute_loss(images, texture)
            (loss / n_scenes).backward()                   # accumulate

            for k, v in ld.items():
                step_losses[f"{name}_{k}"] = v

        # ── Optimiser step ──
        torch.nn.utils.clip_grad_norm_([texture], max_norm=1.0)
        optimizer.step()
        scheduler.step()

        with torch.no_grad():
            texture.clamp_(0.0, 1.0)

        dt = time.time() - t0

        # ── Logging ──
        if step % 10 == 0 or step == 1:
            mc = max(
                step_losses.get("airport_max_cls13", 0),
                step_losses.get("runway_max_cls13",  0),
            )
            avg_loss = (
                step_losses.get("airport_total", 0)
                + step_losses.get("runway_total", 0)
            ) / 2
            print(
                f"Step {step:5d}/{TOTAL_STEPS}  "
                f"loss={avg_loss:.4f}  max_cls13={mc:.4f}  "
                f"lr={scheduler.get_last_lr()[0]:.6f}  {dt:.1f}s"
            )

        # ── Validation & checkpoint ──
        if step % VAL_INTERVAL == 0 or step == 1:
            print(f"\n── Validation @ step {step} ──")
            with torch.no_grad():
                val_max = 0.0
                for sc in SCENES:
                    imgs = renderer.render(
                        texture, sc["name"], sc["radius"], all_view_idx
                    )
                    cp = yolo_loss.forward_raw_chunked(imgs)
                    c13 = cp[:, yolo_loss.target_class, :].max().item()
                    val_max = max(val_max, c13)
                    print(f"  {sc['name']}: max class-13 = {c13:.4f}")
                print(f"  Overall max class-13 = {val_max:.4f}")

            # Save checkpoint
            ckpt = os.path.join(CKPT_DIR, f"texture_step{step:05d}.png")
            save_texture(texture, ckpt)
            print(f"  Checkpoint → {ckpt}")

            if val_max < best_max_cls:
                best_max_cls = val_max
                best_path = os.path.join(RESULT_DIR, "best_texture.png")
                save_texture(texture, best_path)
                print(f"  ★ New best → {best_path}")

            if val_max < EARLY_STOP_THRESHOLD:
                print(
                    f"\nEarly stop: class-13 conf {val_max:.4f} "
                    f"< {EARLY_STOP_THRESHOLD}"
                )
                break

            print()

    # ── Save final ──
    final = os.path.join(RESULT_DIR, "final_texture.png")
    save_texture(texture, final)
    print(f"\nFinal texture → {final}")
    print(f"Best max class-13 conf = {best_max_cls:.4f}")
    return final


if __name__ == "__main__":
    main()

"""
YOLO adversarial loss — differentiable attack on frozen YOLOv8s.

Gets raw (pre-NMS) detection output and computes a loss that pushes
class-13 (airplane) confidence towards zero.
"""
import torch
import torch.nn as nn

from ultralytics import YOLO

from config import (
    YOLO_WEIGHTS, NUM_CLASSES, TARGET_CLASS,
    LAMBDA_CLS, LAMBDA_OBJ, LAMBDA_TV, TOPK_CLS, DEVICE, CHUNK_SIZE,
)
from utils import total_variation_loss


class YOLOAdversarialLoss(nn.Module):
    """Frozen YOLO + differentiable adversarial loss."""

    def __init__(self, device=DEVICE):
        super().__init__()
        self.device = torch.device(device)
        self.target_class = TARGET_CLASS
        self.num_classes  = NUM_CLASSES
        self.topk         = TOPK_CLS
        self.chunk_size   = CHUNK_SIZE

        # ── Load & freeze YOLO ──
        print(f"Loading YOLO from {YOLO_WEIGHTS}")
        yolo = YOLO(YOLO_WEIGHTS)
        self.model = yolo.model.to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        print(f"  {NUM_CLASSES} classes, target class {TARGET_CLASS}")

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _check_output_shape(self, pred):
        """Validate the raw YOLO output shape on first call."""
        if pred.ndim != 3:
            raise RuntimeError(
                f"Expected YOLO output [B, 4+nc, anchors], got {pred.shape}"
            )
        expected_ch = 4 + self.num_classes
        if pred.shape[1] != expected_ch:
            raise RuntimeError(
                f"YOLO output channel dim is {pred.shape[1]}, "
                f"expected {expected_ch} (4 bbox + {self.num_classes} cls)"
            )

    # ------------------------------------------------------------------ #
    def forward_raw(self, images):
        """
        Raw YOLO forward → class probabilities.

        Parameters
        ----------
        images : Tensor [B, 3, H, W]  float in [0, 1]

        Returns
        -------
        cls_probs : Tensor [B, num_classes, num_anchors]
            Already in [0, 1] — YOLOv8 Detect head applies sigmoid
            internally during inference (see head.py line ~70:
            ``y = torch.cat((dbox, cls.sigmoid()), 1)``).
        """
        output = self.model(images)
        pred = output[0] if isinstance(output, (list, tuple)) else output
        # pred: [B, 4+nc, num_anchors]
        # channels 0:4  = decoded XYWH bboxes
        # channels 4:   = sigmoid(class_logits), already probabilities

        cls_probs = pred[:, 4:, :]            # [B, nc, anchors]
        return cls_probs

    # ------------------------------------------------------------------ #
    def forward_raw_chunked(self, images):
        """Process images in chunks to save GPU memory."""
        B = images.shape[0]
        if B <= self.chunk_size:
            return self.forward_raw(images)

        parts = []
        for i in range(0, B, self.chunk_size):
            parts.append(self.forward_raw(images[i : i + self.chunk_size]))
        return torch.cat(parts, dim=0)

    # ------------------------------------------------------------------ #
    def compute_loss(self, images, texture_tensor):
        """
        Adversarial loss = λ_cls·L_cls + λ_obj·L_obj + λ_tv·L_tv.

        L_cls : suppress class-13 max confidence + top-K mean
        L_obj : suppress overall max detection score
        L_tv  : texture total-variation regularisation

        Parameters
        ----------
        images          : Tensor [B, 3, H, W]
        texture_tensor  : Tensor [1, H_tex, W_tex, 3]

        Returns
        -------
        total_loss, loss_dict
        """
        cls_probs = self.forward_raw_chunked(images)  # [B, nc, anchors]

        # ── L_cls: class-13 suppression ──
        cls13 = cls_probs[:, self.target_class, :]     # [B, anchors]
        max_cls13 = cls13.max()
        k = min(self.topk, cls13.numel())
        topk_vals, _ = cls13.reshape(-1).topk(k)
        l_cls = max_cls13 + topk_vals.mean()

        # ── L_obj: overall objectness suppression ──
        max_per_anchor = cls_probs.max(dim=1).values   # [B, anchors]
        l_obj = max_per_anchor.max()

        # ── L_tv: texture smoothness ──
        l_tv = total_variation_loss(texture_tensor)

        total = LAMBDA_CLS * l_cls + LAMBDA_OBJ * l_obj + LAMBDA_TV * l_tv

        loss_dict = {
            "total":     total.item(),
            "cls":       l_cls.item(),
            "obj":       l_obj.item(),
            "tv":        l_tv.item(),
            "max_cls13": max_cls13.item(),
            "topk_mean": topk_vals.mean().item(),
        }
        return total, loss_dict

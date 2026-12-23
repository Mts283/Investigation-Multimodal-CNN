from __future__ import annotations

import contextlib
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.text import TextLoRAClassifier
from src.models.vision import VisionBackboneClassifier

FUSION_TYPES = ("late_fusion", "concat_mlp", "gmu")


class MultimodalFusionClassifier(nn.Module):
    """Combines Stage-1 Vision and Text encoders via Late Fusion, Concat-MLP, or Gated Multimodal Unit."""

    def __init__(
        self,
        vision_model: VisionBackboneClassifier,
        text_model: TextLoRAClassifier,
        fusion_type: Literal["late_fusion", "concat_mlp", "gmu"] = "gmu",
        num_classes: int = 101,
        proj_dim: int = 256,
        freeze_backbones: bool = True,
        modality_dropout: float = 0.1,
        dropout: float = 0.2,
        use_stage1_shortcut: bool = False,
    ) -> None:
        super().__init__()
        if fusion_type not in FUSION_TYPES:
            raise ValueError(f"Unsupported fusion_type '{fusion_type}'. Choose from {FUSION_TYPES}.")

        self.vision_model = vision_model
        self.text_model = text_model
        self.fusion_type = fusion_type
        self.num_classes = int(num_classes)
        self.proj_dim = int(proj_dim)
        self.freeze_backbones = bool(freeze_backbones)
        self.modality_dropout = float(modality_dropout)
        self.use_stage1_shortcut = bool(use_stage1_shortcut)

        if self.freeze_backbones:
            for param in self.vision_model.parameters():
                param.requires_grad = False
            for param in self.text_model.parameters():
                param.requires_grad = False
            self.vision_model.eval()
            self.text_model.eval()

        if self.fusion_type == "late_fusion":
            self.modality_logits = nn.Parameter(torch.zeros(2))
            self.logit_bias = nn.Parameter(torch.zeros(self.num_classes))
            return

        self.vision_proj = nn.Sequential(
            nn.Linear(self.vision_model.out_dim, self.proj_dim),
            nn.LayerNorm(self.proj_dim),
            nn.GELU(),
        )
        self.text_proj = nn.Sequential(
            nn.Linear(self.text_model.out_dim, self.proj_dim),
            nn.LayerNorm(self.proj_dim),
            nn.GELU(),
        )
        self.vision_aux_head = nn.Linear(self.proj_dim, self.num_classes)
        self.text_aux_head = nn.Linear(self.proj_dim, self.num_classes)
        if self.use_stage1_shortcut:
            self.stage1_vis_scale = nn.Parameter(torch.tensor(0.5))
            self.stage1_txt_scale = nn.Parameter(torch.tensor(0.5))

        if self.fusion_type == "concat_mlp":
            self.classifier = nn.Sequential(
                nn.Linear(self.proj_dim * 2, self.proj_dim),
                nn.LayerNorm(self.proj_dim),
                nn.GELU(),
                nn.Dropout(p=dropout),
                nn.Linear(self.proj_dim, self.num_classes),
            )
        else:
            # Gated Multimodal Unit (Arevalo et al., 2017): z weights text vs. (1 - z) vision per channel.
            self.gmu_vision = nn.Linear(self.proj_dim, self.proj_dim)
            self.gmu_text = nn.Linear(self.proj_dim, self.proj_dim)
            self.gmu_gate = nn.Linear(self.proj_dim * 2, self.proj_dim)
            self.classifier = nn.Sequential(
                nn.LayerNorm(self.proj_dim),
                nn.Dropout(p=dropout),
                nn.Linear(self.proj_dim, self.num_classes),
            )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_backbones:
            # Keep BN/dropout inside frozen Stage-1 backbones deterministic while training the fusion head.
            self.vision_model.eval()
            self.text_model.eval()
        return self

    def _sample_modality_masks(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ones = torch.ones((batch_size, 1), device=device, dtype=dtype)
        if not self.training or self.modality_dropout <= 0.0:
            return ones, ones

        keep_vis = torch.rand(batch_size, 1, device=device) >= self.modality_dropout
        keep_txt = torch.rand(batch_size, 1, device=device) >= self.modality_dropout
        both_dropped = ~(keep_vis | keep_txt)
        if both_dropped.any():
            keep_first = torch.rand(batch_size, 1, device=device) >= 0.5
            keep_vis = keep_vis | (both_dropped & keep_first)
            keep_txt = keep_txt | (both_dropped & (~keep_first))

        return keep_vis.to(dtype=dtype), keep_txt.to(dtype=dtype)

    def _apply_modality_dropout(
        self,
        vis_tensor: torch.Tensor,
        txt_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        keep_vis, keep_txt = self._sample_modality_masks(
            vis_tensor.size(0),
            vis_tensor.device,
            vis_tensor.dtype,
        )
        return vis_tensor * keep_vis, txt_tensor * keep_txt

    def _backbone_grad_context(self):
        return torch.no_grad() if self.freeze_backbones else contextlib.nullcontext()

    def _extract_backbone_features(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        drop_text: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        with self._backbone_grad_context():
            if hasattr(self.vision_model, "extract_features_with_details"):
                vis_feat, vis_attr_logits = self.vision_model.extract_features_with_details(pixel_values)
            else:
                vis_feat = self.vision_model.extract_features(pixel_values)
                vis_attr_logits = None

            if drop_text or input_ids is None:
                txt_feat = None
                txt_attr_logits = None
            elif hasattr(self.text_model, "extract_features_with_details"):
                txt_feat, txt_attr_logits = self.text_model.extract_features_with_details(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
            else:
                txt_feat = self.text_model.extract_features(input_ids=input_ids, attention_mask=attention_mask)
                txt_attr_logits = None
        return vis_feat, txt_feat, vis_attr_logits, txt_attr_logits

    def _extract_backbone_logits(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        drop_text: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        with self._backbone_grad_context():
            vis_logits = self.vision_model(pixel_values)
            if isinstance(vis_logits, dict):
                vis_logits = vis_logits["logits"]
            txt_logits = (
                None
                if (drop_text or input_ids is None)
                else self.text_model(input_ids=input_ids, attention_mask=attention_mask)
            )
            if isinstance(txt_logits, dict):
                txt_logits = txt_logits["logits"]
        return vis_logits, txt_logits

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        return_details: bool = False,
        drop_text: bool = False,
    ) -> torch.Tensor | dict[str, Any]:
        if self.fusion_type == "late_fusion":
            vis_logits, txt_logits = self._extract_backbone_logits(
                pixel_values, input_ids, attention_mask, drop_text=drop_text
            )
            if txt_logits is None:
                vis_in, txt_in = vis_logits, torch.zeros_like(vis_logits)
            else:
                vis_in, txt_in = self._apply_modality_dropout(vis_logits, txt_logits)
            weights = torch.softmax(self.modality_logits, dim=0)
            logits = weights[0] * vis_in + weights[1] * txt_in + self.logit_bias
            if not return_details:
                return logits
            return {
                "logits": logits,
                "vision_logits": vis_logits,
                "text_logits": txt_logits,
                "modality_weights": weights,
            }

        vis_feat, txt_feat, vis_attr_logits, txt_attr_logits = self._extract_backbone_features(
            pixel_values, input_ids, attention_mask, drop_text=drop_text
        )
        z_v = F.normalize(self.vision_proj(vis_feat), p=2, dim=-1, eps=1e-6)
        vis_aux_logits = self.vision_aux_head(z_v)

        if txt_feat is None:
            z_t = torch.zeros_like(z_v)
            txt_aux_logits = None
            txt_attr_logits = None
            keep_vis = torch.ones((z_v.size(0), 1), device=z_v.device, dtype=z_v.dtype)
            keep_txt = torch.zeros((z_v.size(0), 1), device=z_v.device, dtype=z_v.dtype)
            z_v_mod, z_t_mod = z_v, z_t
        else:
            z_t = F.normalize(self.text_proj(txt_feat), p=2, dim=-1, eps=1e-6)
            txt_aux_logits = self.text_aux_head(z_t)
            keep_vis, keep_txt = self._sample_modality_masks(z_v.size(0), z_v.device, z_v.dtype)
            z_v_mod, z_t_mod = z_v * keep_vis, z_t * keep_txt

        gate: torch.Tensor | None = None
        if self.fusion_type == "concat_mlp":
            fused = torch.cat([z_v_mod, z_t_mod], dim=-1)
            logits = self.classifier(fused)
            extra: dict[str, Any] = {}
        else:
            h_v = torch.tanh(self.gmu_vision(z_v_mod))
            h_t = torch.tanh(self.gmu_text(z_t_mod))
            gate = torch.sigmoid(self.gmu_gate(torch.cat([z_v_mod, z_t_mod], dim=-1)))
            fused = gate * h_t + (1.0 - gate) * h_v
            logits = self.classifier(fused)
            extra = {"gate_weights": gate}

        if self.use_stage1_shortcut:
            with self._backbone_grad_context():
                vis_head = getattr(self.vision_model, "head", None)
                vis_stage1_logits = vis_head(vis_feat) if vis_head is not None else None
                txt_head = getattr(self.text_model, "head", None)
                txt_stage1_logits = (
                    txt_head(txt_feat) if (txt_feat is not None and txt_head is not None) else None
                )
            if vis_stage1_logits is not None:
                vis_stage1_logits = vis_stage1_logits.to(dtype=logits.dtype)
            if txt_stage1_logits is not None:
                txt_stage1_logits = txt_stage1_logits.to(dtype=logits.dtype)

            if txt_stage1_logits is None:
                if vis_stage1_logits is not None:
                    logits = logits + self.stage1_vis_scale.to(dtype=logits.dtype) * vis_stage1_logits
            elif vis_stage1_logits is not None:
                gate_scalar = (
                    gate.mean(dim=-1, keepdim=True).to(dtype=logits.dtype)
                    if gate is not None
                    else torch.full((logits.size(0), 1), 0.5, device=logits.device, dtype=logits.dtype)
                )
                w_v = (1.0 - gate_scalar) * keep_vis.to(dtype=logits.dtype)
                w_t = gate_scalar * keep_txt.to(dtype=logits.dtype)
                w_sum = (w_v + w_t).clamp(min=1e-6)
                logits = (
                    logits
                    + self.stage1_vis_scale.to(dtype=logits.dtype) * (w_v / w_sum) * vis_stage1_logits
                    + self.stage1_txt_scale.to(dtype=logits.dtype) * (w_t / w_sum) * txt_stage1_logits
                )
            else:
                logits = logits + self.stage1_txt_scale.to(dtype=logits.dtype) * txt_stage1_logits

        if not return_details:
            return logits

        details: dict[str, Any] = {
            "logits": logits,
            "vision_logits": vis_aux_logits,
            "text_logits": txt_aux_logits,
            "z_v": z_v,
            "z_t": z_t if txt_feat is not None else None,
            "vision_features": vis_feat,
            "text_features": txt_feat,
            **extra,
        }
        if vis_attr_logits is not None:
            details["vision_attr_logits"] = vis_attr_logits
        if txt_attr_logits is not None:
            details["text_attr_logits"] = txt_attr_logits
        return details

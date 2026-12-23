from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

VISION_BACKBONES = ("convnext_tiny", "efficientnet_b0")
VISION_ARCHS = ("legacy", "multiscale_attn")
TRANSFER_MODES = ("frozen", "finetune_top", "finetune_textures", "full")


def _attention_pool(tokens: torch.Tensor, scorer: nn.Linear) -> torch.Tensor:
    """Weighted spatial token pooling computed in float32 for AMP stability."""
    scores = scorer(tokens).float()
    weights = torch.softmax(scores, dim=1)
    pooled = torch.sum(tokens.float() * weights, dim=1)
    return pooled.to(dtype=tokens.dtype)


class MultiScaleSpatialHead(nn.Module):
    """Fuses mid-stage localized texture maps with top-stage spatial self-attention."""

    def __init__(
        self,
        mid_dim: int,
        top_dim: int,
        out_dim: int,
        attn_dim: int = 256,
        num_heads: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.mid_proj = nn.Conv2d(mid_dim, attn_dim, kernel_size=1)
        self.mid_norm = nn.LayerNorm(attn_dim)
        self.mid_score = nn.Linear(attn_dim, 1)
        self.mid_fuse = nn.Sequential(
            nn.Linear(attn_dim * 2, attn_dim),
            nn.LayerNorm(attn_dim),
            nn.GELU(),
        )

        self.top_proj = nn.Conv2d(top_dim, attn_dim, kernel_size=1)
        # Depthwise 3x3 conv injects resolution-agnostic 2D positional context at any input size.
        self.top_cpe = nn.Conv2d(attn_dim, attn_dim, kernel_size=3, padding=1, groups=attn_dim)
        self.top_norm = nn.LayerNorm(attn_dim)
        self.top_mha = nn.MultiheadAttention(
            embed_dim=attn_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.top_score = nn.Linear(attn_dim, 1)

        self.fuse = nn.Sequential(
            nn.Linear(attn_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.1))

    def forward(
        self,
        base_feat: torch.Tensor,
        f_mid: torch.Tensor,
        f_top: torch.Tensor,
    ) -> torch.Tensor:
        mid_tokens = self.mid_proj(f_mid).flatten(2).transpose(1, 2)
        mid_tokens = self.mid_norm(mid_tokens)
        mid_attn = _attention_pool(mid_tokens, self.mid_score)
        mid_max = mid_tokens.amax(dim=1)
        mid_vec = self.mid_fuse(torch.cat([mid_attn, mid_max], dim=-1))

        top_map = self.top_proj(f_top)
        top_map = top_map + self.top_cpe(top_map)
        top_tokens = top_map.flatten(2).transpose(1, 2)
        top_normed = self.top_norm(top_tokens)
        attn_out, _ = self.top_mha(top_normed, top_normed, top_normed, need_weights=False)
        top_tokens = top_tokens + attn_out
        top_vec = _attention_pool(top_tokens, self.top_score)

        delta = self.fuse(torch.cat([top_vec, mid_vec], dim=-1))
        return base_feat + self.res_scale * delta


class CompositionalAttributeModule(nn.Module):
    """Predicts visual attributes and feeds A+B+C conjunction interactions back to features."""

    def __init__(
        self,
        feat_dim: int,
        num_attributes: int,
        hidden_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        # Deliberately avoid '.head' in attribute layer names so head-expansion helpers never match them.
        self.attr_linear = nn.Linear(feat_dim, int(num_attributes))
        self.branch_a = nn.Linear(int(num_attributes), hidden_dim)
        self.branch_b = nn.Linear(int(num_attributes), hidden_dim)
        self.inter_norm = nn.LayerNorm(hidden_dim)
        self.inter_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, feat_dim),
        )
        self.res_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attr_logits = self.attr_linear(features)
        probs = torch.sigmoid(attr_logits.float()).to(dtype=features.dtype)
        conj = torch.sigmoid(self.branch_a(probs)) * F.gelu(self.branch_b(probs))
        refined = features + self.res_scale * self.inter_proj(self.inter_norm(conj))
        return refined, attr_logits


class VisionBackboneClassifier(nn.Module):
    """Image classifier supporting legacy pooling or multi-scale spatial attention + attributes."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        transfer_mode: str = "finetune_top",
        num_classes: int = 101,
        dropout: float = 0.2,
        pretrained: bool = True,
        vision_arch: str = "legacy",
        num_attributes: int = 0,
    ) -> None:
        super().__init__()
        if backbone_name not in VISION_BACKBONES:
            raise ValueError(f"Unsupported vision backbone '{backbone_name}'. Choose from {VISION_BACKBONES}.")
        if transfer_mode not in TRANSFER_MODES:
            raise ValueError(f"Unsupported transfer_mode '{transfer_mode}'. Choose from {TRANSFER_MODES}.")
        if vision_arch not in VISION_ARCHS:
            raise ValueError(f"Unsupported vision_arch '{vision_arch}'. Choose from {VISION_ARCHS}.")

        self.backbone_name = backbone_name
        self.transfer_mode = transfer_mode
        self.vision_arch = vision_arch
        self.num_classes = int(num_classes)
        self.num_attributes = max(0, int(num_attributes))

        if backbone_name == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            net = models.convnext_tiny(weights=weights)
            self.out_dim = int(net.classifier[2].in_features)
            self._mid_split_idx = 6
            mid_dim = 384
            top_dim = 768
            # Keep ConvNeXt's spatial LayerNorm2d + Flatten so extract_features emits a normalized 768-d vector.
            self.feature_extractor = nn.Sequential(
                net.features,
                net.avgpool,
                net.classifier[0],
                net.classifier[1],
            )
            top_modules = [net.features[-2:], net.classifier[0]]
            texture_modules = [net.features[-4:], net.classifier[0]]
        else:
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            net = models.efficientnet_b0(weights=weights)
            self.out_dim = int(net.classifier[1].in_features)
            self._mid_split_idx = 6
            mid_dim = 112
            top_dim = 1280
            self.feature_extractor = nn.Sequential(
                net.features,
                net.avgpool,
                nn.Flatten(1),
            )
            top_modules = [net.features[-2:]]
            texture_modules = [net.features[-4:]]

        self._apply_transfer_mode(transfer_mode, top_modules, texture_modules)
        self.spatial_head = (
            MultiScaleSpatialHead(
                mid_dim=mid_dim,
                top_dim=top_dim,
                out_dim=self.out_dim,
                dropout=dropout,
            )
            if self.vision_arch == "multiscale_attn"
            else None
        )
        self.attr_module = (
            CompositionalAttributeModule(
                feat_dim=self.out_dim,
                num_attributes=self.num_attributes,
                dropout=dropout,
            )
            if self.num_attributes > 0
            else None
        )
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.out_dim, self.num_classes),
        )

    def _apply_transfer_mode(
        self,
        transfer_mode: str,
        top_modules: list[nn.Module],
        texture_modules: list[nn.Module],
    ) -> None:
        if transfer_mode == "full":
            for param in self.feature_extractor.parameters():
                param.requires_grad = True
            return

        for param in self.feature_extractor.parameters():
            param.requires_grad = False

        active_modules = (
            top_modules
            if transfer_mode == "finetune_top"
            else texture_modules
            if transfer_mode == "finetune_textures"
            else []
        )
        for module in active_modules:
            for param in module.parameters():
                param.requires_grad = True

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.transfer_mode != "full":
            for mod in self.feature_extractor.modules():
                if mod is self.feature_extractor:
                    continue
                params = list(mod.parameters(recurse=True))
                if params and all(not p.requires_grad for p in params):
                    mod.eval()
        return self

    def _extract_pooled_backbone_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.spatial_head is None:
            return self.feature_extractor(pixel_values)

        features_seq = self.feature_extractor[0]
        x = pixel_values
        f_mid = x
        split_idx = self._mid_split_idx
        for idx, layer in enumerate(features_seq):
            if idx == split_idx:
                f_mid = x
            x = layer(x)
        f_top = x

        base_feat = f_top
        for idx in range(1, len(self.feature_extractor)):
            base_feat = self.feature_extractor[idx](base_feat)
        return self.spatial_head(base_feat, f_mid, f_top)

    def extract_features_with_details(
        self,
        pixel_values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        feat = self._extract_pooled_backbone_features(pixel_values)
        if self.attr_module is None:
            return feat, None
        return self.attr_module(feat)

    def extract_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        feat, _ = self.extract_features_with_details(pixel_values)
        return feat

    def forward(
        self,
        pixel_values: torch.Tensor,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        features, attr_logits = self.extract_features_with_details(pixel_values)
        logits = self.head(features)
        if not return_details:
            return logits
        details: dict[str, torch.Tensor] = {
            "logits": logits,
            "features": features,
        }
        if attr_logits is not None:
            details["attr_logits"] = attr_logits
        return details

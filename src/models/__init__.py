from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from src.config import MultimodalExperimentConfig, get_config_attr
from src.models.fusion import MultimodalFusionClassifier
from src.models.text import TextLoRAClassifier
from src.models.vision import VisionBackboneClassifier


_CLASS_HEAD_KEY_TOKENS = ("head.", "_aux_head.", "classifier.", "logit_bias")


def _is_expandable_head_key(key: str, src_tensor: torch.Tensor, dst_tensor: torch.Tensor) -> bool:
    lower_key = key.lower()
    if "lora" in lower_key or "attr_" in lower_key or "spatial_head." in lower_key:
        return False
    if src_tensor.ndim not in (1, 2) or src_tensor.ndim != dst_tensor.ndim:
        return False
    if not any(token in key for token in _CLASS_HEAD_KEY_TOKENS):
        return False
    if src_tensor.shape[1:] != dst_tensor.shape[1:] or src_tensor.shape[0] >= dst_tensor.shape[0]:
        return False
    if src_tensor.ndim == 1:
        return key.endswith(".bias") or key.endswith("logit_bias")
    return key.endswith(".weight")


def _transplant_head_tensor(src_tensor: torch.Tensor, dst_tensor: torch.Tensor) -> torch.Tensor:
    """Copy existing class rows [:old_c] and calibrate new rows [old_c:] to match logit scale."""
    old_c = int(src_tensor.shape[0])
    cloned = dst_tensor.detach().clone()
    src_cast = src_tensor.to(device=cloned.device, dtype=cloned.dtype)
    if old_c > 0:
        cloned[:old_c].copy_(src_cast)

    if cloned.ndim == 1:
        fill_val = src_cast.float().mean().to(dtype=cloned.dtype) if old_c > 0 else cloned.new_zeros(())
        cloned[old_c:].fill_(fill_val)
        return cloned

    target_norm = (
        src_cast.float().norm(dim=1).mean().clamp(min=1e-6)
        if old_c > 0
        else torch.tensor(1.0, device=cloned.device, dtype=torch.float32)
    )
    new_rows = cloned[old_c:].float()
    row_norms = new_rows.norm(dim=1, keepdim=True)
    zero_mask = row_norms.squeeze(1) <= 1e-12
    if zero_mask.any():
        new_rows[zero_mask] = torch.randn_like(new_rows[zero_mask])
        row_norms = new_rows.norm(dim=1, keepdim=True)
    scaled_rows = (new_rows / row_norms.clamp(min=1e-12)) * target_norm
    cloned[old_c:].copy_(scaled_rows.to(dtype=cloned.dtype))
    return cloned


def _load_partial_state_dict(
    module: nn.Module,
    checkpoint_path: Path | None,
    *,
    skip_prefixes: tuple[str, ...] = (),
) -> None:
    """Load compatible weights, transplanting expanded class heads and rejecting rank mismatches."""
    if checkpoint_path is None:
        return
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    if not isinstance(state_dict, dict):
        raise ValueError(f"Checkpoint '{checkpoint_path}' does not contain a valid state_dict mapping.")

    model_state = module.state_dict()
    adapted_state: dict[str, torch.Tensor] = {}

    for key, src_tensor in state_dict.items():
        if skip_prefixes and key.startswith(skip_prefixes):
            continue
        if key not in model_state:
            continue
        dst_tensor = model_state[key]
        if src_tensor.shape == dst_tensor.shape:
            adapted_state[key] = src_tensor
            continue
        if _is_expandable_head_key(key, src_tensor, dst_tensor):
            adapted_state[key] = _transplant_head_tensor(src_tensor, dst_tensor)
            continue
        if "lora" in key.lower():
            raise ValueError(
                f"Incompatible lora tensor shape for '{key}': "
                f"checkpoint has {tuple(src_tensor.shape)}, model expects {tuple(dst_tensor.shape)}."
            )
        raise ValueError(
            f"Incompatible checkpoint tensor shape for '{key}': "
            f"checkpoint has {tuple(src_tensor.shape)}, model expects {tuple(dst_tensor.shape)}."
        )

    module.load_state_dict(adapted_state, strict=False)


def _build_vision_model(
    cfg: MultimodalExperimentConfig,
    pretrained: bool,
    vision_ckpt_path: Path | None,
) -> VisionBackboneClassifier:
    vision_arch = str(
        get_config_attr(cfg, "vision_arch", "legacy", legacy_unpickled_default="legacy")
    )
    cfg_num_attrs = int(
        get_config_attr(cfg, "num_attributes", 0, legacy_unpickled_default=0)
    )
    vision_num_attrs = (
        cfg_num_attrs if (vision_arch == "multiscale_attn" or cfg.modality == "vision") else 0
    )
    vision_model = VisionBackboneClassifier(
        backbone_name=cfg.vision_backbone,
        transfer_mode=cfg.transfer_mode,
        num_classes=cfg.num_classes,
        dropout=cfg.dropout,
        pretrained=pretrained,
        vision_arch=vision_arch,
        num_attributes=vision_num_attrs,
    )
    _load_partial_state_dict(vision_model, vision_ckpt_path)
    return vision_model


def _build_text_model(
    cfg: MultimodalExperimentConfig,
    encoder: nn.Module | None,
    text_ckpt_path: Path | None,
) -> TextLoRAClassifier:
    lora_r = int(get_config_attr(cfg, "lora_r", 8, legacy_unpickled_default=8))
    lora_alpha = int(get_config_attr(cfg, "lora_alpha", 16, legacy_unpickled_default=16))
    text_arch = str(get_config_attr(cfg, "text_arch", "legacy", legacy_unpickled_default="legacy"))
    cfg_num_attrs = int(get_config_attr(cfg, "num_attributes", 0, legacy_unpickled_default=0))
    text_num_attrs = cfg_num_attrs if text_arch == "multilingual_pro" else 0
    use_gc = bool(
        get_config_attr(cfg, "gradient_checkpointing", False, legacy_unpickled_default=False)
    )
    text_model = TextLoRAClassifier(
        backbone_name=cfg.text_backbone,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=cfg.lora_dropout,
        num_classes=cfg.num_classes,
        dropout=cfg.dropout,
        text_arch=text_arch,
        num_attributes=text_num_attrs,
        encoder=encoder,
        gradient_checkpointing=use_gc,
    )
    _load_partial_state_dict(text_model, text_ckpt_path)
    return text_model


def build_model(
    cfg: MultimodalExperimentConfig,
    pretrained: bool = True,
    encoder: nn.Module | None = None,
    vision_ckpt_path: Path | None = None,
    text_ckpt_path: Path | None = None,
    fusion_ckpt_path: Path | None = None,
) -> nn.Module:
    """Instantiate unimodal or multimodal architecture matching MultimodalExperimentConfig."""
    if cfg.modality == "vision":
        return _build_vision_model(cfg, pretrained=pretrained, vision_ckpt_path=vision_ckpt_path)

    if cfg.modality == "text":
        return _build_text_model(cfg, encoder=encoder, text_ckpt_path=text_ckpt_path)

    if cfg.modality == "fusion":
        vision_model = _build_vision_model(cfg, pretrained=pretrained, vision_ckpt_path=vision_ckpt_path)
        text_model = _build_text_model(cfg, encoder=encoder, text_ckpt_path=text_ckpt_path)
        fusion_model = MultimodalFusionClassifier(
            vision_model=vision_model,
            text_model=text_model,
            fusion_type=cfg.fusion_type,  # type: ignore[arg-type]
            num_classes=cfg.num_classes,
            proj_dim=cfg.proj_dim,
            freeze_backbones=cfg.freeze_backbones,
            modality_dropout=cfg.modality_dropout,
            dropout=cfg.dropout,
            use_stage1_shortcut=bool(
                get_config_attr(cfg, "use_stage1_shortcut", False, legacy_unpickled_default=False)
            ),
        )
        skip_prefixes: list[str] = []
        if vision_ckpt_path is not None:
            skip_prefixes.append("vision_model.")
        if text_ckpt_path is not None:
            skip_prefixes.append("text_model.")
        _load_partial_state_dict(
            fusion_model,
            fusion_ckpt_path,
            skip_prefixes=tuple(skip_prefixes),
        )
        return fusion_model

    raise ValueError(f"Unsupported modality '{cfg.modality}'.")


__all__ = [
    "VisionBackboneClassifier",
    "TextLoRAClassifier",
    "MultimodalFusionClassifier",
    "build_model",
]

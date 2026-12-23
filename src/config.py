from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from src.visual_attributes import NUM_VISUAL_ATTRIBUTES

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ModalityType = Literal["vision", "text", "fusion"]
VisionBackboneType = Literal["convnext_tiny", "efficientnet_b0"]
VisionArchType = Literal["legacy", "multiscale_attn"]
TextArchType = Literal["legacy", "multilingual_pro"]
TEXT_ARCHS: tuple[str, ...] = ("legacy", "multilingual_pro")
TransferMode = Literal["frozen", "finetune_top", "finetune_textures", "full"]
FusionType = Literal["none", "late_fusion", "concat_mlp", "gmu"]

_UNSET = object()


def get_config_attr(
    cfg: Any,
    key: str,
    default: Any = None,
    *,
    legacy_unpickled_default: Any = _UNSET,
) -> Any:
    """Safely read a config field across dicts, dataclasses, and legacy unpickled instances."""
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        val = cfg.get(key, default)
        return default if val is None else val
    if hasattr(cfg, "__dict__"):
        inst_vars = vars(cfg)
        if key in inst_vars:
            val = inst_vars[key]
            return default if val is None else val
        if legacy_unpickled_default is not _UNSET:
            return legacy_unpickled_default
    val = getattr(cfg, key, default)
    return default if val is None else val


# ==============================================================================
# 1. PANEL DE CONTROL GLOBAL DEL LABORATORIO MULTIMODAL (RTX 4050 6GB VRAM)
# ==============================================================================
GLOBAL_CONFIG: dict[str, Any] = {
    "seed": 42,
    "subset": 1.0,  # Cambiar a 0.15 o 0.25 para pruebas rápidas estratificadas
    "val_size": 5000,  # Validación estratificada extraída del train oficial (test intacto)
    "hf_repo_id": "kkim0451/UPMC-Food101",
    "vision_backbone": "convnext_tiny",  # "convnext_tiny" (768d) o "efficientnet_b0" (1280d)
    "vision_arch": "multiscale_attn",
    "transfer_mode_vision": "finetune_textures",
    "text_backbone": "microsoft/mdeberta-v3-base",
    "text_arch": "multilingual_pro",
    "image_size": 288,
    "max_len": 160,
    "proj_dim": 256,
    "attr_loss_weight": 0.15,
    "text_attr_loss_weight": 0.15,
    "cross_modal_align_weight": 0.0,
    "text_word_dropout": 0.12,
    "confusable_margin_weight": 0.15,
    "hard_negative_weight": 0.25,
    "vision_mixup_alpha": 0.2,
    "vision_cutmix_alpha": 0.4,
    "vision_mixup_prob": 0.4,
    "backbone_lr_mult": 0.2,
    "fusion_backbone_lr_mult": 0.10,
    "freeze_backbones_warmup_epochs": 1,
    "feedback_target_train_per_class": 640,
    "epochs_unimodal": 5,
    "epochs_text": 5,
    "epochs_fusion": 5,
    "batch_size_vision": 16,
    "grad_accum_vision": 2,
    "batch_size_text": 16,
    "grad_accum_text": 2,
    "batch_size_fusion": 16,
    "grad_accum_fusion": 2,
    "gradient_checkpointing": True,
    "num_workers": 4,
    "save_checkpoints": True,
    "data_dir": PROJECT_ROOT / "data",
    "runs_dir": PROJECT_ROOT / "runs",
}


@dataclass
class MultimodalExperimentConfig:
    """Configuración de un experimento del estudio de ablación multimodal."""

    exp_id: str
    description: str
    modality: ModalityType
    vision_backbone: VisionBackboneType = "convnext_tiny"
    vision_arch: VisionArchType = "legacy"
    transfer_mode: TransferMode = "finetune_top"
    text_backbone: str = "microsoft/mdeberta-v3-base"
    text_arch: TextArchType = "legacy"
    fusion_type: FusionType = "none"
    num_classes: int = 101
    image_size: int = 224
    max_len: int = 160
    proj_dim: int = 256
    batch_size: int = 16
    grad_accum_steps: int = 2
    lr: float = 2e-4
    backbone_lr_mult: float = 1.0
    weight_decay: float = 0.01
    epochs: int = 4
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    dropout: float = 0.2
    modality_dropout: float = 0.1
    freeze_backbones: bool = True
    freeze_backbones_warmup_epochs: int = 0
    aux_loss_weight: float = 0.0
    num_attributes: int = 0
    attr_loss_weight: float = 0.0
    text_attr_loss_weight: float = 0.0
    cross_modal_align_weight: float = 0.0
    text_word_dropout: float = 0.0
    confusable_margin_weight: float = 0.0
    use_stage1_shortcut: bool = False
    hard_negative_weight: float = 0.0
    vision_mixup_alpha: float = 0.0
    vision_cutmix_alpha: float = 0.0
    vision_mixup_prob: float = 0.0
    gradient_checkpointing: bool = False
    label_smoothing: float = 0.05
    seed: int = 42
    subset: float = 1.0
    num_workers: int = 4


def get_ablation_presets(
    subset: float | None = None,
    vision_backbone: VisionBackboneType | None = None,
    text_backbone: str | None = None,
    epochs_unimodal: int | None = None,
    epochs_fusion: int | None = None,
    seed: int | None = None,
    num_workers: int | None = None,
    freeze_backbones: bool = True,
    num_classes: int = 101,
    max_len: int | None = None,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
    image_size: int | None = None,
    vision_arch: VisionArchType | None = None,
    transfer_mode: TransferMode | None = None,
    num_attributes: int | None = None,
    attr_loss_weight: float | None = None,
    confusable_margin_weight: float | None = None,
    backbone_lr_mult: float | None = None,
    text_arch: TextArchType | None = None,
    text_attr_loss_weight: float | None = None,
    cross_modal_align_weight: float | None = None,
    text_word_dropout: float | None = None,
    freeze_backbones_warmup_epochs: int | None = None,
    epochs_text: int | None = None,
    hard_negative_weight: float | None = None,
    use_stage1_shortcut: bool | None = None,
) -> dict[str, MultimodalExperimentConfig]:
    """Construye los 5 experimentos controlados (2 unimodales + 3 estrategias de fusión)."""
    sub = float(GLOBAL_CONFIG["subset"] if subset is None else subset)
    vis_bb: VisionBackboneType = (
        GLOBAL_CONFIG["vision_backbone"] if vision_backbone is None else vision_backbone
    )
    txt_bb = str(GLOBAL_CONFIG["text_backbone"] if text_backbone is None else text_backbone)
    ep_uni = int(GLOBAL_CONFIG["epochs_unimodal"] if epochs_unimodal is None else epochs_unimodal)
    ep_txt = (
        int(epochs_text)
        if epochs_text is not None
        else (int(GLOBAL_CONFIG["epochs_text"]) if epochs_unimodal is None else int(epochs_unimodal))
    )
    ep_fus = int(GLOBAL_CONFIG["epochs_fusion"] if epochs_fusion is None else epochs_fusion)
    sd = int(GLOBAL_CONFIG["seed"] if seed is None else seed)
    nw = int(GLOBAL_CONFIG["num_workers"] if num_workers is None else num_workers)
    img_sz = int(GLOBAL_CONFIG["image_size"] if image_size is None else image_size)
    max_l = int(GLOBAL_CONFIG["max_len"] if max_len is None else max_len)
    proj_d = int(GLOBAL_CONFIG["proj_dim"])
    n_cls = int(num_classes)
    l_r = 16 if lora_r is None else int(lora_r)
    l_alpha = 32 if lora_alpha is None else int(lora_alpha)

    v_arch: VisionArchType = GLOBAL_CONFIG["vision_arch"] if vision_arch is None else vision_arch
    t_arch: TextArchType = GLOBAL_CONFIG["text_arch"] if text_arch is None else text_arch
    default_t_mode: TransferMode = (
        GLOBAL_CONFIG["transfer_mode_vision"] if v_arch == "multiscale_attn" else "finetune_top"
    )
    t_mode: TransferMode = default_t_mode if transfer_mode is None else transfer_mode
    n_vis_attrs = (
        (NUM_VISUAL_ATTRIBUTES if v_arch == "multiscale_attn" else 0)
        if num_attributes is None
        else int(num_attributes)
    )
    n_txt_attrs = (
        (NUM_VISUAL_ATTRIBUTES if t_arch == "multilingual_pro" else 0)
        if num_attributes is None
        else int(num_attributes)
    )
    n_fus_attrs = max(n_vis_attrs, n_txt_attrs)
    attr_w = (
        (float(GLOBAL_CONFIG["attr_loss_weight"]) if n_vis_attrs > 0 else 0.0)
        if attr_loss_weight is None
        else float(attr_loss_weight)
    )
    txt_attr_w = (
        (float(GLOBAL_CONFIG["text_attr_loss_weight"]) if n_txt_attrs > 0 else 0.0)
        if text_attr_loss_weight is None
        else float(text_attr_loss_weight)
    )
    align_w = (
        float(GLOBAL_CONFIG["cross_modal_align_weight"])
        if cross_modal_align_weight is None
        else float(cross_modal_align_weight)
    )
    w_drop = (
        (float(GLOBAL_CONFIG["text_word_dropout"]) if t_arch == "multilingual_pro" else 0.0)
        if text_word_dropout is None
        else float(text_word_dropout)
    )
    warmup_ep = (
        (0 if freeze_backbones else int(GLOBAL_CONFIG["freeze_backbones_warmup_epochs"]))
        if freeze_backbones_warmup_epochs is None
        else int(freeze_backbones_warmup_epochs)
    )
    vis_margin_w = (
        (float(GLOBAL_CONFIG["confusable_margin_weight"]) if v_arch == "multiscale_attn" else 0.0)
        if confusable_margin_weight is None
        else float(confusable_margin_weight)
    )
    margin_w = (
        (float(GLOBAL_CONFIG["confusable_margin_weight"]) if (v_arch == "multiscale_attn" or t_arch == "multilingual_pro") else 0.0)
        if confusable_margin_weight is None
        else float(confusable_margin_weight)
    )
    bb_lr_mult = float(GLOBAL_CONFIG["backbone_lr_mult"] if backbone_lr_mult is None else backbone_lr_mult)
    fus_bb_lr_mult = float(GLOBAL_CONFIG["fusion_backbone_lr_mult"] if backbone_lr_mult is None else backbone_lr_mult)
    hard_neg_w = float(
        GLOBAL_CONFIG["hard_negative_weight"]
        if hard_negative_weight is None
        else hard_negative_weight
    )
    use_shortcut = True if use_stage1_shortcut is None else bool(use_stage1_shortcut)
    use_gc = bool(GLOBAL_CONFIG["gradient_checkpointing"]) and (t_arch == "multilingual_pro")
    vis_mixup_alpha = float(GLOBAL_CONFIG["vision_mixup_alpha"])
    vis_cutmix_alpha = float(GLOBAL_CONFIG["vision_cutmix_alpha"])
    vis_mixup_prob = float(GLOBAL_CONFIG["vision_mixup_prob"])

    return {
        "exp1_vision_only": MultimodalExperimentConfig(
            exp_id="exp1_vision_only",
            description=(
                f"Etapa 1 Unimodal Visión: {vis_bb} ({v_arch}, {t_mode}, "
                f"{img_sz}px, attrs={n_vis_attrs})"
            ),
            modality="vision",
            vision_backbone=vis_bb,
            vision_arch=v_arch,
            transfer_mode=t_mode,
            text_backbone="none",
            fusion_type="none",
            num_classes=n_cls,
            image_size=img_sz,
            max_len=max_l,
            proj_dim=proj_d,
            batch_size=int(GLOBAL_CONFIG["batch_size_vision"]),
            grad_accum_steps=int(GLOBAL_CONFIG["grad_accum_vision"]),
            lr=3e-4,
            backbone_lr_mult=bb_lr_mult,
            weight_decay=0.02,
            epochs=ep_uni,
            lora_r=l_r,
            lora_alpha=l_alpha,
            num_attributes=n_vis_attrs,
            attr_loss_weight=attr_w,
            confusable_margin_weight=vis_margin_w,
            hard_negative_weight=hard_neg_w,
            vision_mixup_alpha=vis_mixup_alpha,
            vision_cutmix_alpha=vis_cutmix_alpha,
            vision_mixup_prob=vis_mixup_prob,
            label_smoothing=0.10,
            seed=sd,
            subset=sub,
            num_workers=nw,
        ),
        "exp2_text_only": MultimodalExperimentConfig(
            exp_id="exp2_text_only",
            description=(
                f"Etapa 1 Unimodal PNL: {txt_bb} ({t_arch}, LoRA QKVO r={l_r}, "
                f"attrs={n_txt_attrs})"
            ),
            modality="text",
            vision_backbone=vis_bb,
            vision_arch="legacy",
            text_backbone=txt_bb,
            text_arch=t_arch,
            fusion_type="none",
            num_classes=n_cls,
            image_size=img_sz,
            max_len=max_l,
            proj_dim=proj_d,
            batch_size=int(GLOBAL_CONFIG["batch_size_text"]),
            grad_accum_steps=int(GLOBAL_CONFIG["grad_accum_text"]),
            lr=2.5e-4 if t_arch == "multilingual_pro" else 3e-4,
            backbone_lr_mult=1.0,
            weight_decay=0.01,
            epochs=ep_txt,
            lora_r=l_r,
            lora_alpha=l_alpha,
            num_attributes=n_txt_attrs,
            attr_loss_weight=0.0,
            text_attr_loss_weight=txt_attr_w,
            text_word_dropout=w_drop,
            confusable_margin_weight=margin_w,
            hard_negative_weight=hard_neg_w,
            gradient_checkpointing=use_gc,
            seed=sd,
            subset=sub,
            num_workers=nw,
        ),
        "exp3_late_fusion": MultimodalExperimentConfig(
            exp_id="exp3_late_fusion",
            description="Etapa 2 Fusión Tardía: Mezcla calibrada aprendida de logits (Visión + Texto)",
            modality="fusion",
            vision_backbone=vis_bb,
            vision_arch=v_arch,
            transfer_mode=t_mode,
            text_backbone=txt_bb,
            text_arch=t_arch,
            fusion_type="late_fusion",
            num_classes=n_cls,
            image_size=img_sz,
            max_len=max_l,
            proj_dim=proj_d,
            batch_size=int(GLOBAL_CONFIG["batch_size_fusion"]),
            grad_accum_steps=int(GLOBAL_CONFIG["grad_accum_fusion"]),
            lr=5e-3,
            backbone_lr_mult=1.0 if freeze_backbones else fus_bb_lr_mult,
            weight_decay=1e-4,
            epochs=ep_fus,
            lora_r=l_r,
            lora_alpha=l_alpha,
            modality_dropout=0.0,
            freeze_backbones=freeze_backbones,
            freeze_backbones_warmup_epochs=warmup_ep,
            num_attributes=n_fus_attrs,
            attr_loss_weight=0.0,
            seed=sd,
            subset=sub,
            num_workers=nw,
        ),
        "exp4_concat_mlp": MultimodalExperimentConfig(
            exp_id="exp4_concat_mlp",
            description="Etapa 2 Fusión Intermedia: Proyección L2 (256d+256d) + Concat + MLP + Modality Dropout",
            modality="fusion",
            vision_backbone=vis_bb,
            vision_arch=v_arch,
            transfer_mode=t_mode,
            text_backbone=txt_bb,
            text_arch=t_arch,
            fusion_type="concat_mlp",
            num_classes=n_cls,
            image_size=img_sz,
            max_len=max_l,
            proj_dim=proj_d,
            batch_size=int(GLOBAL_CONFIG["batch_size_fusion"]),
            grad_accum_steps=int(GLOBAL_CONFIG["grad_accum_fusion"]),
            lr=3e-4 if freeze_backbones else 2e-4,
            backbone_lr_mult=1.0 if freeze_backbones else fus_bb_lr_mult,
            weight_decay=0.01,
            epochs=ep_fus,
            lora_r=l_r,
            lora_alpha=l_alpha,
            modality_dropout=0.15,
            freeze_backbones=freeze_backbones,
            freeze_backbones_warmup_epochs=warmup_ep,
            aux_loss_weight=0.0 if freeze_backbones else 0.2,
            num_attributes=n_fus_attrs,
            attr_loss_weight=0.0 if (freeze_backbones or n_vis_attrs == 0) else attr_w,
            text_attr_loss_weight=0.0 if freeze_backbones else txt_attr_w,
            cross_modal_align_weight=align_w,
            text_word_dropout=0.0,
            use_stage1_shortcut=use_shortcut,
            hard_negative_weight=hard_neg_w,
            gradient_checkpointing=use_gc,
            seed=sd,
            subset=sub,
            num_workers=nw,
        ),
        "exp5_gmu_fusion": MultimodalExperimentConfig(
            exp_id="exp5_gmu_fusion",
            description="Etapa 2 Fusión Adaptativa: Gated Multimodal Unit (GMU) sobre embeddings proyectados",
            modality="fusion",
            vision_backbone=vis_bb,
            vision_arch=v_arch,
            transfer_mode=t_mode,
            text_backbone=txt_bb,
            text_arch=t_arch,
            fusion_type="gmu",
            num_classes=n_cls,
            image_size=img_sz,
            max_len=max_l,
            proj_dim=proj_d,
            batch_size=int(GLOBAL_CONFIG["batch_size_fusion"]),
            grad_accum_steps=int(GLOBAL_CONFIG["grad_accum_fusion"]),
            lr=3e-4 if freeze_backbones else 2e-4,
            backbone_lr_mult=1.0 if freeze_backbones else fus_bb_lr_mult,
            weight_decay=0.01,
            epochs=ep_fus,
            lora_r=l_r,
            lora_alpha=l_alpha,
            modality_dropout=0.15,
            freeze_backbones=freeze_backbones,
            freeze_backbones_warmup_epochs=warmup_ep,
            aux_loss_weight=0.0 if freeze_backbones else 0.2,
            num_attributes=n_fus_attrs,
            attr_loss_weight=0.0 if (freeze_backbones or n_vis_attrs == 0) else attr_w,
            text_attr_loss_weight=0.0 if freeze_backbones else txt_attr_w,
            cross_modal_align_weight=align_w,
            text_word_dropout=0.0,
            confusable_margin_weight=margin_w,
            use_stage1_shortcut=use_shortcut,
            hard_negative_weight=hard_neg_w,
            gradient_checkpointing=use_gc,
            seed=sd,
            subset=sub,
            num_workers=nw,
        ),
    }


EXPERIMENTS: list[str] = [
    "exp1_vision_only",
    "exp2_text_only",
    "exp3_late_fusion",
    "exp4_concat_mlp",
    "exp5_gmu_fusion",
]

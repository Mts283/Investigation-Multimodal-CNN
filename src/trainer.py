from __future__ import annotations

import contextlib
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from src.config import MultimodalExperimentConfig, get_config_attr
from src.data_pipeline import MultimodalSplits
from src.dataset import MultimodalCollator, UPMCMultimodalDataset
from src.disambiguation import CONFUSABLE_PAIRS
from src.labels import UPMC_FOOD101_LABELS, normalize_label_slug
from src.models import build_model
from src.visual_attributes import build_class_attribute_matrix


@dataclass
class ExperimentResult:
    exp_id: str
    description: str
    modality: str
    vision_backbone: str
    text_backbone: str
    fusion_type: str
    total_params: int
    trainable_params: int
    best_val_top1_acc: float
    test_top1_acc: float
    test_top5_acc: float
    test_f1_macro: float
    avg_epoch_time_sec: float
    peak_vram_mb: float
    test_preds: list[int] = field(default_factory=list)
    test_targets: list[int] = field(default_factory=list)
    test_sample_ids: list[str] = field(default_factory=list)
    epoch_history: list[dict[str, object]] = field(default_factory=list)
    checkpoint_path: Path | None = None
    gate_by_class: list[dict[str, object]] | None = None
    base_test_top1_acc: float | None = None
    base_test_f1_macro: float | None = None
    new_test_top1_acc: float | None = None
    new_test_f1_macro: float | None = None


def compute_split_subgroup_metrics(
    targets: list[int],
    preds: list[int],
    base_class_count: int = 101,
) -> dict[str, float | None]:
    """Compute Top-1 accuracy and macro F1 separately for base (< base_class_count) and new classes."""
    if len(targets) != len(preds):
        raise ValueError(f"targets and preds length mismatch: {len(targets)} vs {len(preds)}.")

    base_targets: list[int] = []
    base_preds: list[int] = []
    new_targets: list[int] = []
    new_preds: list[int] = []

    for target, pred in zip(targets, preds):
        t = int(target)
        p = int(pred)
        if t < base_class_count:
            base_targets.append(t)
            base_preds.append(p)
        else:
            new_targets.append(t)
            new_preds.append(p)

    def _subgroup_stats(
        sub_targets: list[int],
        sub_preds: list[int],
    ) -> tuple[float | None, float | None]:
        if not sub_targets:
            return None, None
        correct = sum(1 for t, p in zip(sub_targets, sub_preds) if t == p)
        acc = float(correct) / float(len(sub_targets))
        present_labels = sorted(set(sub_targets))
        macro_f1 = float(
            f1_score(
                sub_targets,
                sub_preds,
                labels=present_labels,
                average="macro",
                zero_division=0,
            )
        )
        return acc, macro_f1

    base_acc, base_f1 = _subgroup_stats(base_targets, base_preds)
    new_acc, new_f1 = _subgroup_stats(new_targets, new_preds)
    return {
        "base_test_top1_acc": base_acc,
        "base_test_f1_macro": base_f1,
        "new_test_top1_acc": new_acc,
        "new_test_f1_macro": new_f1,
    }


def _count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def _extract_trainable_and_buffer_state(
    model: nn.Module,
    extra_keys: set[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Keep checkpoints compact on disk by saving trainable tensors and normalization running stats."""
    trainable_keys = {name for name, param in model.named_parameters() if param.requires_grad}
    if extra_keys:
        trainable_keys |= extra_keys
    kept: dict[str, torch.Tensor] = {}
    for key, tensor in model.state_dict().items():
        if key in trainable_keys or key.endswith(("running_mean", "running_var", "num_batches_tracked")):
            kept[key] = tensor.detach().cpu().clone()
    return kept


def _move_model_for_device(model: nn.Module, cfg: MultimodalExperimentConfig, device: torch.device) -> nn.Module:
    model = model.to(device)
    if device.type != "cuda":
        return model

    if hasattr(model, "vision_model"):
        model.vision_model.to(memory_format=torch.channels_last)
    elif cfg.modality == "vision":
        model.to(memory_format=torch.channels_last)
    return model


def _amp_context(is_cuda: bool, amp_dtype: torch.dtype | None):
    if is_cuda and amp_dtype is not None:
        return torch.amp.autocast("cuda", dtype=amp_dtype)
    return contextlib.nullcontext()


def _build_optimizer(
    model: nn.Module,
    cfg: MultimodalExperimentConfig,
    is_cuda: bool,
    lr_scale: float = 1.0,
) -> tuple[torch.optim.Optimizer, list[nn.Parameter]]:
    backbone_lr_mult = float(
        get_config_attr(cfg, "backbone_lr_mult", 1.0, legacy_unpickled_default=1.0)
    )
    base_lr = float(cfg.lr) * float(lr_scale)
    backbone_params: list[nn.Parameter] = []
    head_params: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if cfg.modality == "fusion":
            is_backbone = name.startswith(("vision_model.", "text_model."))
        else:
            is_backbone = name.startswith(("feature_extractor.", "vision_model.feature_extractor."))
        if is_backbone:
            backbone_params.append(param)
        else:
            head_params.append(param)

    trainable_param_list = backbone_params + head_params
    if not trainable_param_list:
        raise ValueError(f"Experiment '{cfg.exp_id}' has no trainable parameters.")

    if backbone_params and head_params and 0.0 < backbone_lr_mult < 1.0:
        param_groups: Any = [
            {"params": backbone_params, "lr": base_lr * backbone_lr_mult},
            {"params": head_params, "lr": base_lr},
        ]
    else:
        param_groups = trainable_param_list

    try:
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=base_lr,
            weight_decay=cfg.weight_decay,
            fused=is_cuda,
        )
    except (RuntimeError, TypeError):
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=base_lr,
            weight_decay=cfg.weight_decay,
        )
    return optimizer, trainable_param_list


def _resolve_attr_target_matrix(
    model: nn.Module,
    cfg: MultimodalExperimentConfig,
    label_names: tuple[str, ...],
    device: torch.device,
) -> tuple[float, float, torch.Tensor | None]:
    vis_attr_w = (
        0.0
        if cfg.modality == "text"
        else float(get_config_attr(cfg, "attr_loss_weight", 0.0, legacy_unpickled_default=0.0))
    )
    txt_attr_w = (
        0.0
        if cfg.modality == "vision"
        else float(get_config_attr(cfg, "text_attr_loss_weight", 0.0, legacy_unpickled_default=0.0))
    )
    if (vis_attr_w <= 0.0 and txt_attr_w <= 0.0) or not label_names:
        return 0.0, 0.0, None

    matrix = build_class_attribute_matrix(label_names)
    num_attr_cols = int(matrix.shape[1])

    vis_mod = getattr(model, "vision_model", model) if cfg.modality != "text" else None
    vis_attr_mod = getattr(vis_mod, "attr_module", None) if vis_mod is not None else None
    vis_linear = getattr(vis_attr_mod, "attr_linear", vis_attr_mod)
    if vis_attr_w <= 0.0 or vis_linear is None or int(getattr(vis_linear, "out_features", -1)) != num_attr_cols:
        vis_attr_w = 0.0

    txt_mod = getattr(model, "text_model", model) if cfg.modality != "vision" else None
    txt_attr_mod = getattr(txt_mod, "attr_module", None) if txt_mod is not None else None
    txt_linear = getattr(txt_attr_mod, "attr_linear", txt_attr_mod)
    if txt_attr_w <= 0.0 or txt_linear is None or int(getattr(txt_linear, "out_features", -1)) != num_attr_cols:
        txt_attr_w = 0.0

    if vis_attr_w <= 0.0 and txt_attr_w <= 0.0:
        return 0.0, 0.0, None
    return vis_attr_w, txt_attr_w, matrix.to(device)


def _forward_model(
    model: nn.Module,
    cfg: MultimodalExperimentConfig,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    is_cuda: bool,
    return_details: bool = False,
) -> tuple[torch.Tensor | dict[str, Any], torch.Tensor]:
    labels = batch["labels"].to(device, non_blocking=is_cuda)

    if cfg.modality == "vision":
        pixels = batch["pixel_values"].to(
            device,
            memory_format=torch.channels_last if is_cuda else torch.contiguous_format,
            non_blocking=is_cuda,
        )
        out = model(pixels, return_details=True) if return_details else model(pixels)
        return out, labels

    input_ids = batch["input_ids"].to(device, non_blocking=is_cuda)
    attention_mask = batch["attention_mask"].to(device, non_blocking=is_cuda)

    if cfg.modality == "text":
        out = (
            model(input_ids=input_ids, attention_mask=attention_mask, return_details=True)
            if return_details
            else model(input_ids=input_ids, attention_mask=attention_mask)
        )
        return out, labels

    pixels = batch["pixel_values"].to(
        device,
        memory_format=torch.channels_last if is_cuda else torch.contiguous_format,
        non_blocking=is_cuda,
    )
    out = model(
        pixel_values=pixels,
        input_ids=input_ids,
        attention_mask=attention_mask,
        return_details=return_details,
    )
    return out, labels


def _resolve_confusable_partner_map(label_names: tuple[str, ...]) -> dict[int, tuple[int, ...]]:
    """Build bidirectional class-index adjacency map across known confusable dish pairs."""
    slug_to_id = {
        normalize_label_slug(name): idx
        for idx, name in enumerate(label_names)
        if normalize_label_slug(name)
    }
    adj: dict[int, set[int]] = defaultdict(set)
    for pair in CONFUSABLE_PAIRS:
        id_a = slug_to_id.get(normalize_label_slug(pair.classes[0]))
        id_b = slug_to_id.get(normalize_label_slug(pair.classes[1]))
        if id_a is not None and id_b is not None and id_a != id_b:
            adj[id_a].add(id_b)
            adj[id_b].add(id_a)
    return {k: tuple(sorted(v)) for k, v in adj.items() if v}


def _soft_multilabel_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    multi_labels: torch.Tensor | None,
    criterion: nn.Module,
) -> torch.Tensor:
    """Use standard CE on single-label batches and soft uniform multi-label CE on multi-dish rows."""
    if multi_labels is None or multi_labels.ndim != 2 or multi_labels.size(1) <= 1:
        return criterion(logits, labels)

    logits_f = logits.float()
    num_classes = logits_f.size(-1)
    eps = float(getattr(criterion, "label_smoothing", 0.0) or 0.0)
    soft_targets = torch.full(
        (logits_f.size(0), num_classes),
        eps / float(max(1, num_classes)),
        dtype=torch.float32,
        device=logits_f.device,
    )
    multi_rows = multi_labels.detach().cpu().tolist()
    fallback_rows = labels.detach().cpu().tolist()
    for row_idx, raw_ids in enumerate(multi_rows):
        valid = [cid for cid in raw_ids if 0 <= int(cid) < num_classes]
        if not valid:
            fb = int(fallback_rows[row_idx])
            if 0 <= fb < num_classes:
                valid = [fb]
        if valid:
            weight = (1.0 - eps) / float(len(valid))
            for cid in valid:
                soft_targets[row_idx, cid] += weight

    log_probs = F.log_softmax(logits_f, dim=-1)
    return -(soft_targets * log_probs).sum(dim=-1).mean()


def _build_attr_targets(
    labels: torch.Tensor,
    multi_labels: torch.Tensor | None,
    attr_target_matrix: torch.Tensor,
) -> torch.Tensor:
    """Build single-class visual attributes or union max attributes for multi-dish plates."""
    targets = attr_target_matrix[labels]
    if multi_labels is None or multi_labels.ndim != 2 or multi_labels.size(1) <= 1:
        return targets

    num_cls = attr_target_matrix.size(0)
    targets = targets.clone()
    multi_rows = multi_labels.detach().cpu().tolist()
    for row_idx, raw_ids in enumerate(multi_rows):
        valid = [int(cid) for cid in raw_ids if 0 <= int(cid) < num_cls]
        if len(valid) > 1:
            targets[row_idx] = torch.amax(attr_target_matrix[valid], dim=0)
    return targets


def _compute_confusable_margin_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    partner_map: dict[int, tuple[int, ...]] | None,
    multi_labels: torch.Tensor | None = None,
    margin: float = 2.0,
) -> torch.Tensor | None:
    """Penalize insufficient logit margin between confused dish partners unless both coexist."""
    if not partner_map:
        return None

    logits_f = logits.float()
    num_classes = logits_f.size(-1)
    label_rows = labels.detach().cpu().tolist()
    multi_rows = multi_labels.detach().cpu().tolist() if multi_labels is not None else None

    penalties: list[torch.Tensor] = []
    for row_idx, raw_y in enumerate(label_rows):
        y = int(raw_y)
        partners = partner_map.get(y)
        if not partners or not (0 <= y < num_classes):
            continue
        if multi_rows is not None and row_idx < len(multi_rows):
            active_set = {int(x) for x in multi_rows[row_idx] if int(x) >= 0}
        else:
            active_set = {y}
        for p in partners:
            if p in active_set or not (0 <= p < num_classes):
                continue
            penalties.append(F.relu(float(margin) - (logits_f[row_idx, y] - logits_f[row_idx, p])))

    if not penalties:
        return None
    return torch.stack(penalties).mean()


def _compute_hard_negative_margin_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    negative_labels: torch.Tensor | None,
    multi_labels: torch.Tensor | None = None,
    margin: float = 2.5,
) -> torch.Tensor | None:
    """Push down explicitly rejected companions or wrong manual predictions via hinge margin."""
    if negative_labels is None or negative_labels.ndim != 2 or negative_labels.size(1) == 0:
        return None

    logits_f = logits.float()
    num_classes = logits_f.size(-1)
    label_rows = labels.detach().cpu().tolist()
    neg_rows = negative_labels.detach().cpu().tolist()
    multi_rows = multi_labels.detach().cpu().tolist() if multi_labels is not None else None

    penalties: list[torch.Tensor] = []
    for row_idx, raw_y in enumerate(label_rows):
        y = int(raw_y)
        if not (0 <= y < num_classes) or row_idx >= len(neg_rows):
            continue
        if multi_rows is not None and row_idx < len(multi_rows):
            active_set = {int(x) for x in multi_rows[row_idx] if int(x) >= 0}
            active_set.add(y)
        else:
            active_set = {y}
        for raw_neg in neg_rows[row_idx]:
            neg = int(raw_neg)
            if neg < 0 or neg >= num_classes or neg in active_set:
                continue
            penalties.append(F.relu(float(margin) - (logits_f[row_idx, y] - logits_f[row_idx, neg])))

    if not penalties:
        return None
    return torch.stack(penalties).mean()


def _apply_vision_mixup_cutmix(
    pixels: torch.Tensor,
    labels: torch.Tensor,
    *,
    mixup_alpha: float = 0.0,
    cutmix_alpha: float = 0.0,
    prob: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, bool]:
    """Apply batch-level MixUp or CutMix regularization for single-label Vision training."""
    if pixels.size(0) < 2 or prob <= 0.0 or random.random() >= prob:
        return pixels, labels, labels, 1.0, False

    has_mixup = mixup_alpha > 0.0
    has_cutmix = cutmix_alpha > 0.0
    if not (has_mixup or has_cutmix):
        return pixels, labels, labels, 1.0, False

    use_cutmix = has_cutmix and (not has_mixup or random.random() < 0.5)
    alpha = cutmix_alpha if use_cutmix else mixup_alpha
    lam = float(random.betavariate(float(alpha), float(alpha)))
    perm = torch.randperm(pixels.size(0), device=pixels.device)

    if use_cutmix:
        height, width = int(pixels.shape[-2]), int(pixels.shape[-1])
        cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
        cut_w = max(1, int(round(width * cut_ratio)))
        cut_h = max(1, int(round(height * cut_ratio)))
        cx = random.randint(0, max(0, width - 1))
        cy = random.randint(0, max(0, height - 1))
        x1 = max(0, cx - cut_w // 2)
        x2 = min(width, x1 + cut_w)
        y1 = max(0, cy - cut_h // 2)
        y2 = min(height, y1 + cut_h)
        if x2 <= x1 or y2 <= y1:
            return pixels, labels, labels, 1.0, False
        mixed = pixels.clone()
        mixed[:, :, y1:y2, x1:x2] = pixels[perm, :, y1:y2, x1:x2]
        lam = 1.0 - float((x2 - x1) * (y2 - y1)) / float(max(1, height * width))
    else:
        mixed = pixels * lam + pixels[perm] * (1.0 - lam)

    return mixed, labels, labels[perm], float(lam), True


def _compute_loss(
    model_out: torch.Tensor | dict[str, Any],
    labels: torch.Tensor,
    criterion: nn.Module,
    aux_loss_weight: float,
    attr_loss_weight: float = 0.0,
    attr_target_matrix: torch.Tensor | None = None,
    multi_labels: torch.Tensor | None = None,
    confusable_margin_weight: float = 0.0,
    confusable_partner_map: dict[int, tuple[int, ...]] | None = None,
    text_attr_loss_weight: float = 0.0,
    cross_modal_align_weight: float = 0.0,
    has_text_mask: torch.Tensor | None = None,
    negative_labels: torch.Tensor | None = None,
    hard_negative_weight: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(model_out, dict):
        logits = model_out["logits"]
        loss = _soft_multilabel_cross_entropy(logits, labels, multi_labels, criterion)
        if (
            aux_loss_weight > 0.0
            and model_out.get("vision_logits") is not None
            and model_out.get("text_logits") is not None
        ):
            aux = 0.5 * (
                _soft_multilabel_cross_entropy(model_out["vision_logits"], labels, multi_labels, criterion)
                + _soft_multilabel_cross_entropy(model_out["text_logits"], labels, multi_labels, criterion)
            )
            loss = loss + aux_loss_weight * aux
        if attr_target_matrix is not None and (attr_loss_weight > 0.0 or text_attr_loss_weight > 0.0):
            attr_targets = _build_attr_targets(labels, multi_labels, attr_target_matrix)
            if attr_loss_weight > 0.0:
                vis_attr_logits = model_out.get("vision_attr_logits")
                if vis_attr_logits is None and text_attr_loss_weight <= 0.0:
                    vis_attr_logits = model_out.get("attr_logits")
                if vis_attr_logits is not None:
                    vis_attr_loss = F.binary_cross_entropy_with_logits(vis_attr_logits.float(), attr_targets)
                    loss = loss + attr_loss_weight * vis_attr_loss
            if text_attr_loss_weight > 0.0:
                txt_attr_logits = model_out.get("text_attr_logits")
                if txt_attr_logits is None and attr_loss_weight <= 0.0:
                    txt_attr_logits = model_out.get("attr_logits")
                if txt_attr_logits is not None:
                    txt_attr_loss = F.binary_cross_entropy_with_logits(txt_attr_logits.float(), attr_targets)
                    loss = loss + text_attr_loss_weight * txt_attr_loss
        if cross_modal_align_weight > 0.0:
            z_v = model_out.get("z_v")
            z_t = model_out.get("z_t")
            if z_v is not None and z_t is not None:
                cos_sim = (z_v.float() * z_t.float()).sum(dim=-1)
                if has_text_mask is not None:
                    valid_mask = has_text_mask.to(device=cos_sim.device, dtype=torch.bool)
                    if bool(valid_mask.any()):
                        align_loss = (1.0 - cos_sim[valid_mask]).mean()
                        loss = loss + cross_modal_align_weight * align_loss
                else:
                    align_loss = (1.0 - cos_sim).mean()
                    loss = loss + cross_modal_align_weight * align_loss
        if confusable_margin_weight > 0.0 and confusable_partner_map:
            margin_loss = _compute_confusable_margin_loss(
                logits,
                labels,
                confusable_partner_map,
                multi_labels=multi_labels,
            )
            if margin_loss is not None:
                loss = loss + confusable_margin_weight * margin_loss
            if aux_loss_weight > 0.0 and model_out.get("vision_logits") is not None:
                vis_margin = _compute_confusable_margin_loss(
                    model_out["vision_logits"],
                    labels,
                    confusable_partner_map,
                    multi_labels=multi_labels,
                )
                if vis_margin is not None:
                    loss = loss + (confusable_margin_weight * aux_loss_weight) * vis_margin
        if hard_negative_weight > 0.0 and negative_labels is not None:
            neg_loss = _compute_hard_negative_margin_loss(
                logits,
                labels,
                negative_labels,
                multi_labels=multi_labels,
            )
            if neg_loss is not None:
                loss = loss + hard_negative_weight * neg_loss
            if aux_loss_weight > 0.0 and model_out.get("vision_logits") is not None:
                vis_neg_loss = _compute_hard_negative_margin_loss(
                    model_out["vision_logits"],
                    labels,
                    negative_labels,
                    multi_labels=multi_labels,
                )
                if vis_neg_loss is not None:
                    loss = loss + (hard_negative_weight * max(aux_loss_weight, 0.5)) * vis_neg_loss
        return loss, logits

    loss = _soft_multilabel_cross_entropy(model_out, labels, multi_labels, criterion)
    if confusable_margin_weight > 0.0 and confusable_partner_map:
        margin_loss = _compute_confusable_margin_loss(
            model_out,
            labels,
            confusable_partner_map,
            multi_labels=multi_labels,
        )
        if margin_loss is not None:
            loss = loss + confusable_margin_weight * margin_loss
    if hard_negative_weight > 0.0 and negative_labels is not None:
        neg_loss = _compute_hard_negative_margin_loss(
            model_out,
            labels,
            negative_labels,
            multi_labels=multi_labels,
        )
        if neg_loss is not None:
            loss = loss + hard_negative_weight * neg_loss
    return loss, model_out


def _build_dataloader(
    df,
    data_root: Path,
    tokenizer: Any,
    cfg: MultimodalExperimentConfig,
    is_train: bool,
    is_cuda: bool,
    split_role: str = "train",
) -> DataLoader:
    load_images = cfg.modality != "text"
    if is_train and cfg.modality == "vision" and "sample_id" in df.columns and not df.empty:
        # Synthetic ingredient rows duplicate existing images with new text; Vision ignores text,
        # so including them artificially inflates epoch size and accelerates memorization.
        non_ingaug_mask = ~df["sample_id"].astype(str).str.startswith("ingaug_")
        if bool(non_ingaug_mask.any()):
            df = df.loc[non_ingaug_mask].reset_index(drop=True)
    if cfg.modality == "text" and "text" in df.columns:
        non_empty_mask = df["text"].map(lambda val: False if pd.isna(val) else bool(str(val).strip()))
        df = df.loc[non_empty_mask].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"No non-empty text rows remain for {cfg.exp_id} ({split_role} split).")

    word_dropout = (
        float(get_config_attr(cfg, "text_word_dropout", 0.0, legacy_unpickled_default=0.0))
        if is_train
        else 0.0
    )
    dataset = UPMCMultimodalDataset(
        df=df,
        data_root=data_root,
        tokenizer=tokenizer,
        max_len=cfg.max_len,
        image_size=cfg.image_size,
        is_train=is_train,
        load_images=load_images,
        text_word_dropout=word_dropout,
    )
    pad_id = getattr(tokenizer, "pad_token_id", 0)
    collator = MultimodalCollator(pad_token_id=0 if pad_id is None else int(pad_id))

    if not load_images or len(df) < 1000:
        num_workers = 0
    elif split_role == "train":
        num_workers = max(0, int(cfg.num_workers))
    else:
        num_workers = min(2, max(0, int(cfg.num_workers)))

    loader_kwargs: dict[str, Any] = {
        "batch_size": cfg.batch_size,
        "shuffle": is_train,
        "num_workers": num_workers,
        "pin_memory": is_cuda,
        "collate_fn": collator,
    }
    if num_workers > 0:
        keep_alive = (split_role in {"train", "val"}) and (int(cfg.epochs) > 1)
        loader_kwargs["persistent_workers"] = keep_alive
        loader_kwargs["prefetch_factor"] = 2
    return DataLoader(dataset, **loader_kwargs)


@torch.no_grad()
def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    cfg: MultimodalExperimentConfig,
    criterion: nn.Module,
    device: torch.device,
    is_cuda: bool,
    amp_dtype: torch.dtype | None,
    label_names: tuple[str, ...] = (),
    collect_gates: bool = False,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    top1_correct = 0
    top5_correct = 0
    preds: list[int] = []
    targets: list[int] = []

    gate_sum_by_cls: dict[int, float] = defaultdict(float)
    gate_cnt_by_cls: dict[int, int] = defaultdict(int)

    want_details = collect_gates and cfg.modality == "fusion" and cfg.fusion_type == "gmu"

    for batch in loader:
        with _amp_context(is_cuda=is_cuda, amp_dtype=amp_dtype):
            out, labels = _forward_model(
                model=model,
                cfg=cfg,
                batch=batch,
                device=device,
                is_cuda=is_cuda,
                return_details=want_details,
            )
            if isinstance(out, dict):
                logits = out["logits"]
            else:
                logits = out
            loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

        top1_preds = logits.argmax(dim=-1)
        top1_correct += int((top1_preds == labels).sum().item())

        k = min(5, logits.size(-1))
        topk = logits.topk(k=k, dim=-1).indices
        top5_correct += int((topk == labels.unsqueeze(1)).any(dim=1).sum().item())

        batch_preds = top1_preds.detach().cpu().tolist()
        batch_labels = labels.detach().cpu().tolist()
        preds.extend(batch_preds)
        targets.extend(batch_labels)

        if want_details and isinstance(out, dict) and "gate_weights" in out:
            sample_text_gate = out["gate_weights"].detach().float().mean(dim=-1).cpu().tolist()
            for lid, gate_val in zip(batch_labels, sample_text_gate):
                gate_sum_by_cls[int(lid)] += float(gate_val)
                gate_cnt_by_cls[int(lid)] += 1

    denom = max(1, total_samples)
    gate_by_class: list[dict[str, object]] | None = None
    if want_details and gate_cnt_by_cls:
        gate_by_class = []
        for lid in sorted(gate_cnt_by_cls.keys()):
            n_samples = gate_cnt_by_cls[lid]
            mean_text = gate_sum_by_cls[lid] / float(n_samples)
            cls_name = label_names[lid] if lid < len(label_names) else str(lid)
            gate_by_class.append(
                {
                    "label_id": lid,
                    "label_name": cls_name,
                    "mean_text_gate": mean_text,
                    "mean_vision_gate": 1.0 - mean_text,
                    "n_samples": n_samples,
                }
            )

    return {
        "loss": total_loss / float(denom),
        "top1_acc": float(top1_correct) / float(denom),
        "top5_acc": float(top5_correct) / float(denom),
        "preds": preds,
        "targets": targets,
        "gate_by_class": gate_by_class,
    }


def run_experiment(
    cfg: MultimodalExperimentConfig,
    splits: MultimodalSplits,
    data_root: Path,
    tokenizer: Any,
    model: nn.Module | None = None,
    device: torch.device | None = None,
    checkpoint_dir: Path | None = None,
    vision_ckpt_path: Path | None = None,
    text_ckpt_path: Path | None = None,
    fusion_ckpt_path: Path | None = None,
    verbose: bool = True,
) -> ExperimentResult:
    """Train one ablation configuration, checkpoint best validation state, and evaluate test split."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.type == "cuda"

    amp_dtype: torch.dtype | None = None
    use_scaler = False
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        use_bf16 = torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
        use_scaler = not use_bf16
        torch.cuda.reset_peak_memory_stats(device)

    model_was_built_internally = model is None
    if model_was_built_internally:
        model = build_model(
            cfg=cfg,
            pretrained=True,
            vision_ckpt_path=vision_ckpt_path,
            text_ckpt_path=text_ckpt_path,
            fusion_ckpt_path=fusion_ckpt_path,
        )
    model = _move_model_for_device(model, cfg=cfg, device=device)

    total_params, trainable_params = _count_parameters(model)
    checkpoint_param_keys = {name for name, param in model.named_parameters() if param.requires_grad}
    vis_warm_start_lr_scale = 0.5 if (cfg.modality == "vision" and vision_ckpt_path is not None) else 1.0
    optimizer, trainable_param_list = _build_optimizer(
        model,
        cfg=cfg,
        is_cuda=is_cuda,
        lr_scale=vis_warm_start_lr_scale,
    )

    train_loader = _build_dataloader(splits.train_df, data_root, tokenizer, cfg, is_train=True, is_cuda=is_cuda, split_role="train")
    val_loader = _build_dataloader(splits.val_df, data_root, tokenizer, cfg, is_train=False, is_cuda=is_cuda, split_role="val")
    test_loader = _build_dataloader(splits.test_df, data_root, tokenizer, cfg, is_train=False, is_cuda=is_cuda, split_role="test")

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    attr_loss_weight, text_attr_loss_weight, attr_target_matrix = _resolve_attr_target_matrix(
        model=model,
        cfg=cfg,
        label_names=splits.label_names,
        device=device,
    )
    cross_modal_align_weight = float(
        get_config_attr(cfg, "cross_modal_align_weight", 0.0, legacy_unpickled_default=0.0)
    )
    freeze_warmup_epochs = int(
        get_config_attr(cfg, "freeze_backbones_warmup_epochs", 0, legacy_unpickled_default=0)
    )
    warmup_backbone_params: list[nn.Parameter] = []
    if (
        cfg.modality == "fusion"
        and not cfg.freeze_backbones
        and freeze_warmup_epochs > 0
    ):
        for sub_name in ("vision_model", "text_model"):
            sub_mod = getattr(model, sub_name, None)
            if sub_mod is not None:
                for param in sub_mod.parameters():
                    if param.requires_grad:
                        warmup_backbone_params.append(param)
    confusable_margin_weight = float(
        get_config_attr(cfg, "confusable_margin_weight", 0.0, legacy_unpickled_default=0.0)
    )
    confusable_partner_map = (
        _resolve_confusable_partner_map(splits.label_names) if confusable_margin_weight > 0.0 else {}
    )
    hard_negative_weight = float(
        get_config_attr(cfg, "hard_negative_weight", 0.0, legacy_unpickled_default=0.0)
    )
    vis_mixup_alpha = float(get_config_attr(cfg, "vision_mixup_alpha", 0.0, legacy_unpickled_default=0.0))
    vis_cutmix_alpha = float(get_config_attr(cfg, "vision_cutmix_alpha", 0.0, legacy_unpickled_default=0.0))
    vis_mixup_prob = float(get_config_attr(cfg, "vision_mixup_prob", 0.0, legacy_unpickled_default=0.0))

    grad_accum = max(1, int(cfg.grad_accum_steps))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_optim_steps = max(1, steps_per_epoch * max(1, int(cfg.epochs)))
    warmup_steps = max(1, int(round(0.1 * total_optim_steps))) if total_optim_steps > 2 else 0
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optim_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_val_top1 = -1.0
    best_compact_state: dict[str, torch.Tensor] | None = None
    epoch_history: list[dict[str, object]] = []
    epoch_times: list[float] = []
    num_batches = len(train_loader)
    test_sample_ids = list(getattr(test_loader.dataset, "sample_ids", ()))

    try:
        for epoch in range(1, max(1, int(cfg.epochs)) + 1):
            epoch_start = time.perf_counter()
            model.train()
            if warmup_backbone_params:
                in_backbone_warmup = epoch <= freeze_warmup_epochs
                for param in warmup_backbone_params:
                    param.requires_grad = not in_backbone_warmup
                if in_backbone_warmup:
                    for sub_name in ("vision_model", "text_model"):
                        sub_mod = getattr(model, sub_name, None)
                        if sub_mod is not None:
                            sub_mod.eval()
            optimizer.zero_grad(set_to_none=True)

            running_loss = 0.0
            seen_samples = 0
            train_correct = 0
            current_accum = grad_accum

            for step, batch in enumerate(train_loader):
                if step % grad_accum == 0:
                    remaining = num_batches - step
                    current_accum = min(grad_accum, remaining)

                with _amp_context(is_cuda=is_cuda, amp_dtype=amp_dtype):
                    want_details = (
                        cfg.modality == "fusion"
                        and (cfg.aux_loss_weight > 0.0 or cross_modal_align_weight > 0.0 or hard_negative_weight > 0.0)
                    ) or (attr_target_matrix is not None)
                    multi_labels = batch.get("multi_labels")
                    negative_labels = batch.get("negative_labels")
                    has_multi_rows = bool(multi_labels is not None and multi_labels.ndim == 2 and multi_labels.size(1) > 1)
                    step_batch = batch
                    mixed_applied = False
                    mix_y_a = batch["labels"]
                    mix_y_b = batch["labels"]
                    mix_lam = 1.0
                    if (
                        cfg.modality == "vision"
                        and vis_mixup_prob > 0.0
                        and (vis_mixup_alpha > 0.0 or vis_cutmix_alpha > 0.0)
                        and not has_multi_rows
                        and negative_labels is None
                        and batch["pixel_values"].size(0) >= 2
                        and random.random() < vis_mixup_prob
                    ):
                        raw_pixels = batch["pixel_values"].to(
                            device,
                            memory_format=torch.channels_last if is_cuda else torch.contiguous_format,
                            non_blocking=is_cuda,
                        )
                        raw_labels = batch["labels"].to(device, non_blocking=is_cuda)
                        mixed_px, mix_y_a, mix_y_b, mix_lam, mixed_applied = _apply_vision_mixup_cutmix(
                            raw_pixels,
                            raw_labels,
                            mixup_alpha=vis_mixup_alpha,
                            cutmix_alpha=vis_cutmix_alpha,
                            prob=1.0,
                        )
                        if mixed_applied:
                            step_batch = dict(batch)
                            step_batch["pixel_values"] = mixed_px

                    model_out, labels = _forward_model(
                        model=model,
                        cfg=cfg,
                        batch=step_batch,
                        device=device,
                        is_cuda=is_cuda,
                        return_details=want_details,
                    )
                    if mixed_applied:
                        logits = model_out["logits"] if isinstance(model_out, dict) else model_out
                        raw_loss = mix_lam * criterion(logits, mix_y_a) + (1.0 - mix_lam) * criterion(logits, mix_y_b)
                        if attr_target_matrix is not None and attr_loss_weight > 0.0 and isinstance(model_out, dict):
                            vis_attr_logits = model_out.get("vision_attr_logits")
                            if vis_attr_logits is None:
                                vis_attr_logits = model_out.get("attr_logits")
                            if vis_attr_logits is not None:
                                mixed_attr_targets = (
                                    mix_lam * attr_target_matrix[mix_y_a]
                                    + (1.0 - mix_lam) * attr_target_matrix[mix_y_b]
                                )
                                raw_loss = raw_loss + attr_loss_weight * F.binary_cross_entropy_with_logits(
                                    vis_attr_logits.float(),
                                    mixed_attr_targets,
                                )
                    else:
                        has_text_mask = (
                            batch["attention_mask"].to(device, non_blocking=is_cuda).sum(dim=-1) > 2
                            if (cfg.modality == "fusion" and cross_modal_align_weight > 0.0 and "attention_mask" in batch)
                            else None
                        )
                        raw_loss, logits = _compute_loss(
                            model_out=model_out,
                            labels=labels,
                            criterion=criterion,
                            aux_loss_weight=cfg.aux_loss_weight,
                            attr_loss_weight=attr_loss_weight,
                            attr_target_matrix=attr_target_matrix,
                            multi_labels=multi_labels,
                            confusable_margin_weight=confusable_margin_weight,
                            confusable_partner_map=confusable_partner_map,
                            text_attr_loss_weight=text_attr_loss_weight,
                            cross_modal_align_weight=cross_modal_align_weight,
                            has_text_mask=has_text_mask,
                            negative_labels=negative_labels,
                            hard_negative_weight=hard_negative_weight,
                        )
                    loss_scaled = raw_loss / float(current_accum)

                if use_scaler:
                    scaler.scale(loss_scaled).backward()
                else:
                    loss_scaled.backward()

                batch_size = labels.size(0)
                running_loss += float(raw_loss.item()) * batch_size
                seen_samples += batch_size
                train_correct += int((logits.detach().argmax(dim=-1) == labels).sum().item())

                is_step_boundary = ((step + 1) % grad_accum == 0) or ((step + 1) == num_batches)
                if is_step_boundary:
                    if use_scaler:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_param_list, max_norm=1.0)
                    step_completed = True
                    if use_scaler:
                        prev_scale = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        step_completed = scaler.get_scale() >= prev_scale
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if step_completed:
                        scheduler.step()

            train_loss = running_loss / float(max(1, seen_samples))
            train_acc = float(train_correct) / float(max(1, seen_samples))

            val_metrics = _evaluate_loader(
                model=model,
                loader=val_loader,
                cfg=cfg,
                criterion=criterion,
                device=device,
                is_cuda=is_cuda,
                amp_dtype=amp_dtype,
            )
            epoch_elapsed = time.perf_counter() - epoch_start
            epoch_times.append(epoch_elapsed)

            if val_metrics["top1_acc"] >= best_val_top1:
                best_val_top1 = float(val_metrics["top1_acc"])
                best_compact_state = _extract_trainable_and_buffer_state(
                    model,
                    extra_keys=checkpoint_param_keys,
                )

            epoch_record: dict[str, object] = {
                "exp_id": cfg.exp_id,
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "train_top1_acc": round(train_acc, 6),
                "val_loss": round(float(val_metrics["loss"]), 6),
                "val_top1_acc": round(float(val_metrics["top1_acc"]), 6),
                "val_top5_acc": round(float(val_metrics["top5_acc"]), 6),
                "epoch_time_sec": round(epoch_elapsed, 3),
            }
            epoch_history.append(epoch_record)

            if verbose:
                print(
                    f"[{cfg.exp_id}] Epoch {epoch}/{cfg.epochs} | "
                    f"train_loss={train_loss:.4f} train_top1={train_acc * 100:.2f}% | "
                    f"val_loss={val_metrics['loss']:.4f} val_top1={val_metrics['top1_acc'] * 100:.2f}% "
                    f"val_top5={val_metrics['top5_acc'] * 100:.2f}% | {epoch_elapsed:.1f}s"
                )

        if warmup_backbone_params:
            for param in warmup_backbone_params:
                param.requires_grad = True

        if best_compact_state is not None:
            model.load_state_dict(best_compact_state, strict=False)

        checkpoint_path: Path | None = None
        if checkpoint_dir is not None and best_compact_state is not None:
            checkpoint_dir = Path(checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            checkpoint_path = checkpoint_dir / f"{cfg.exp_id}.pt"
            torch.save(
                {
                    "exp_id": cfg.exp_id,
                    "config": cfg,
                    "best_val_top1_acc": best_val_top1,
                    "label_names": list(splits.label_names),
                    "state_dict": best_compact_state,
                },
                checkpoint_path,
            )

        test_metrics = _evaluate_loader(
            model=model,
            loader=test_loader,
            cfg=cfg,
            criterion=criterion,
            device=device,
            is_cuda=is_cuda,
            amp_dtype=amp_dtype,
            label_names=splits.label_names,
            collect_gates=(cfg.modality == "fusion" and cfg.fusion_type == "gmu"),
        )
    finally:
        for loader in (train_loader, val_loader, test_loader):
            close_fn = getattr(loader.dataset, "close", None)
            if callable(close_fn):
                close_fn()

    test_f1_macro = float(
        f1_score(
            test_metrics["targets"],
            test_metrics["preds"],
            average="macro",
            zero_division=0,
        )
    )
    subgroup_metrics = compute_split_subgroup_metrics(
        targets=test_metrics["targets"],
        preds=test_metrics["preds"],
        base_class_count=len(UPMC_FOOD101_LABELS),
    )
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        if is_cuda
        else 0.0
    )
    avg_epoch_time = sum(epoch_times) / float(max(1, len(epoch_times)))

    del optimizer, scheduler, scaler, attr_target_matrix
    if model_was_built_internally:
        del model
    if is_cuda:
        torch.cuda.empty_cache()

    return ExperimentResult(
        exp_id=cfg.exp_id,
        description=cfg.description,
        modality=cfg.modality,
        vision_backbone=cfg.vision_backbone if cfg.modality in {"vision", "fusion"} else "none",
        text_backbone=cfg.text_backbone if cfg.modality in {"text", "fusion"} else "none",
        fusion_type=cfg.fusion_type,
        total_params=total_params,
        trainable_params=trainable_params,
        best_val_top1_acc=best_val_top1,
        test_top1_acc=float(test_metrics["top1_acc"]),
        test_top5_acc=float(test_metrics["top5_acc"]),
        test_f1_macro=test_f1_macro,
        avg_epoch_time_sec=avg_epoch_time,
        peak_vram_mb=peak_vram_mb,
        test_preds=list(test_metrics["preds"]),
        test_targets=list(test_metrics["targets"]),
        test_sample_ids=test_sample_ids,
        epoch_history=epoch_history,
        checkpoint_path=checkpoint_path,
        gate_by_class=test_metrics["gate_by_class"],
        base_test_top1_acc=subgroup_metrics["base_test_top1_acc"],
        base_test_f1_macro=subgroup_metrics["base_test_f1_macro"],
        new_test_top1_acc=subgroup_metrics["new_test_top1_acc"],
        new_test_f1_macro=subgroup_metrics["new_test_f1_macro"],
    )

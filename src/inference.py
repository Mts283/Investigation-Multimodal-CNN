from __future__ import annotations

import contextlib
import csv
import gc
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

from src.config import PROJECT_ROOT, MultimodalExperimentConfig, get_config_attr
from src.data_pipeline import clean_food_text
from src.dataset import build_image_transform, build_region_crop_transform
from src.labels import resolve_label_names
from src.models import build_model
from src.plate_composition import (
    analyze_plate_composition,
    build_plate_region_crops,
    serialize_plate_composition,
)
from src.visual_attributes import decode_top_visual_attributes


@dataclass
class RunCandidate:
    """Discovered GMU checkpoint run entry for the UI model selector."""

    run_id: str
    label: str
    fusion_ckpt_path: Path
    vision_ckpt_path: Path | None
    text_ckpt_path: Path | None
    is_self_contained: bool
    has_complete_stage1: bool
    metrics_summary: str = ""


@dataclass
class LoadedModelBundle:
    """In-memory loaded GMU model, tokenizer, device, and class metadata."""

    run_id: str
    cfg: MultimodalExperimentConfig
    model: nn.Module
    tokenizer: Any
    device: torch.device
    label_names: tuple[str, ...]
    has_vision_head: bool
    has_text_head: bool
    warning_message: str = ""


@dataclass
class PredictionResult:
    """Structured multimodal classification and audit breakdown."""

    run_id: str
    top5: list[tuple[str, float]]
    vision_top3: list[tuple[str, float]]
    text_top3: list[tuple[str, float]]
    gate_text_pct: float
    gate_vision_pct: float
    text_present: bool
    cleaned_text: str
    latency_ms: float
    device_str: str
    audit_source: str
    visual_attributes: list[tuple[str, float]] = field(default_factory=list)
    plate_composition: dict[str, Any] | None = None
    region_predictions: dict[str, list[tuple[str, float]]] = field(default_factory=dict)


_PEEK_META_CACHE: OrderedDict[tuple[str, int, int], dict[str, Any]] = OrderedDict()
_PEEK_CACHE_MAX_ENTRIES = 64


@lru_cache(maxsize=8)
def _get_image_transform(image_size: int) -> Any:
    return build_image_transform(image_size=image_size, is_train=False)


@lru_cache(maxsize=8)
def _get_region_crop_transform(image_size: int) -> Any:
    return build_region_crop_transform(image_size=image_size)


def _has_embedded_stage1(state_dict: dict[str, Any]) -> bool:
    has_vis = any(k.startswith("vision_model.feature_extractor.") for k in state_dict)
    has_txt = any("lora_" in k for k in state_dict)
    return has_vis and has_txt


def _load_checkpoint_cpu(ckpt_path: Path) -> dict[str, Any] | None:
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    except Exception:
        try:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except Exception:
            return None
    return payload if isinstance(payload, dict) else None


def _peek_checkpoint_payload(ckpt_path: Path) -> dict[str, Any] | None:
    return _load_checkpoint_cpu(ckpt_path)


def _is_gmu_checkpoint(payload: dict[str, Any] | None) -> bool:
    if not isinstance(payload, dict):
        return False
    cfg = payload.get("config")
    fusion_type = get_config_attr(cfg, "fusion_type", None)
    exp_id = payload.get("exp_id") or get_config_attr(cfg, "exp_id", None)
    return fusion_type == "gmu" or exp_id == "exp5_gmu_fusion"


def _peek_checkpoint_metadata(ckpt_path: Path) -> dict[str, Any] | None:
    try:
        resolved = str(ckpt_path.resolve())
        st = ckpt_path.stat()
        cache_key = (resolved, int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        return None

    cached = _PEEK_META_CACHE.get(cache_key)
    if cached is not None:
        _PEEK_META_CACHE.move_to_end(cache_key)
        return cached

    payload = _load_checkpoint_cpu(ckpt_path)
    if payload is None:
        return None

    sd = payload.get("state_dict") or {}
    meta = {
        "config": payload.get("config"),
        "exp_id": payload.get("exp_id"),
        "is_gmu": _is_gmu_checkpoint(payload),
        "self_contained": _has_embedded_stage1(sd) if isinstance(sd, dict) else False,
    }
    del payload, sd
    _PEEK_META_CACHE[cache_key] = meta
    if len(_PEEK_META_CACHE) > _PEEK_CACHE_MAX_ENTRIES:
        _PEEK_META_CACHE.popitem(last=False)
    return meta


def _read_run_metrics_summary(run_dir: Path) -> str:
    summary_csv = run_dir / "reports" / "ablation_summary.csv"
    if not summary_csv.is_file():
        return ""
    try:
        with summary_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("exp_id") != "exp5_gmu_fusion":
                    continue
                top1 = float(row["test_top1_acc_pct"])
                top5 = float(row["test_top5_acc_pct"])
                if not (math.isfinite(top1) and math.isfinite(top5)):
                    return ""
                return f"Test Top-1: {top1:.2f}% | Top-5: {top5:.2f}%"
        return ""
    except Exception:
        return ""


def _format_class_count_tag(payload: dict[str, Any]) -> str:
    num_classes = get_config_attr(payload.get("config"), "num_classes", None)
    if num_classes is None:
        return ""
    try:
        return f" · {int(num_classes)} cls"
    except (TypeError, ValueError):
        return ""


def discover_model_runs(
    runs_dir: Path | None = None,
    models_dir: Path | None = None,
) -> list[RunCandidate]:
    """Scan runs/*/checkpoints and models/*.pt for valid GMU fusion checkpoints."""
    runs_root = Path(runs_dir) if runs_dir is not None else (PROJECT_ROOT / "runs")
    models_root = Path(models_dir) if models_dir is not None else (PROJECT_ROOT / "models")

    candidates: list[RunCandidate] = []

    if runs_root.is_dir():
        run_dirs = sorted(
            (p for p in runs_root.iterdir() if p.is_dir()),
            key=lambda p: p.name,
            reverse=True,
        )
        for run_dir in run_dirs:
            ckpt_dir = run_dir / "checkpoints"
            fus_path = ckpt_dir / "exp5_gmu_fusion.pt"
            if not fus_path.is_file():
                continue
            meta = _peek_checkpoint_metadata(fus_path)
            if meta is None or not meta["is_gmu"]:
                continue

            self_contained = bool(meta["self_contained"])
            vis_p = ckpt_dir / "exp1_vision_only.pt"
            txt_p = ckpt_dir / "exp2_text_only.pt"
            has_siblings = vis_p.is_file() and txt_p.is_file()
            metrics = _read_run_metrics_summary(run_dir)
            cls_tag = _format_class_count_tag(meta)
            tag = "completo" if (self_contained or has_siblings) else "Stage-2 solo"
            label_parts = [run_dir.name, f"[{tag}{cls_tag}]"]
            if metrics:
                label_parts.append(f"({metrics})")

            candidates.append(
                RunCandidate(
                    run_id=run_dir.name,
                    label=" ".join(label_parts),
                    fusion_ckpt_path=fus_path,
                    vision_ckpt_path=vis_p if vis_p.is_file() else None,
                    text_ckpt_path=txt_p if txt_p.is_file() else None,
                    is_self_contained=self_contained,
                    has_complete_stage1=self_contained or has_siblings,
                    metrics_summary=metrics,
                )
            )

    if models_root.is_dir():
        pt_files = sorted(
            (p for p in models_root.glob("*.pt") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for pt_path in pt_files:
            meta = _peek_checkpoint_metadata(pt_path)
            if meta is None or not meta["is_gmu"]:
                continue
            self_contained = bool(meta["self_contained"])
            cls_tag = _format_class_count_tag(meta)
            run_id = f"models/{pt_path.name}"
            tag = "autocontenido" if self_contained else "Stage-2 solo"
            candidates.append(
                RunCandidate(
                    run_id=run_id,
                    label=f"{run_id} [{tag}{cls_tag}]",
                    fusion_ckpt_path=pt_path,
                    vision_ckpt_path=None,
                    text_ckpt_path=None,
                    is_self_contained=self_contained,
                    has_complete_stage1=self_contained,
                    metrics_summary="",
                )
            )

    # Prefer complete bundles at index 0 while preserving discovery order inside each tier.
    candidates.sort(key=lambda c: 0 if c.has_complete_stage1 else 1)
    return candidates


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        return device
    req = str(device).strip().lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(req)


def _load_tokenizer(model_name: str) -> Any:
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_name, use_fast=False)


def _find_fallback_stage1_paths(
    cfg: MultimodalExperimentConfig,
    runs_dir: Path,
    exclude_dir: Path,
) -> tuple[Path, Path, str] | None:
    if not runs_dir.is_dir():
        return None
    run_dirs = sorted(
        (p for p in runs_dir.iterdir() if p.is_dir()),
        key=lambda p: p.name,
        reverse=True,
    )
    cfg_num_classes = get_config_attr(cfg, "num_classes", None)
    cfg_vis_bb = get_config_attr(cfg, "vision_backbone", None)
    cfg_vis_arch = get_config_attr(cfg, "vision_arch", "legacy", legacy_unpickled_default="legacy")
    cfg_num_attrs = int(get_config_attr(cfg, "num_attributes", 0, legacy_unpickled_default=0))
    cfg_txt_bb = get_config_attr(cfg, "text_backbone", None)
    cfg_txt_arch = get_config_attr(cfg, "text_arch", "legacy", legacy_unpickled_default="legacy")
    cfg_lora_r = get_config_attr(cfg, "lora_r", 8, legacy_unpickled_default=8)
    cfg_lora_alpha = get_config_attr(cfg, "lora_alpha", None)

    fallback_match: tuple[Path, Path, str] | None = None
    for run_dir in run_dirs:
        ckpt_dir = run_dir / "checkpoints"
        if ckpt_dir.resolve() == exclude_dir.resolve():
            continue
        vis_p = ckpt_dir / "exp1_vision_only.pt"
        txt_p = ckpt_dir / "exp2_text_only.pt"
        if not (vis_p.is_file() and txt_p.is_file()):
            continue
        vis_meta = _peek_checkpoint_metadata(vis_p)
        txt_meta = _peek_checkpoint_metadata(txt_p)
        if vis_meta is None or txt_meta is None:
            continue
        vis_cfg = vis_meta.get("config")
        txt_cfg = txt_meta.get("config")
        vis_classes = get_config_attr(vis_cfg, "num_classes", None)
        txt_classes = get_config_attr(txt_cfg, "num_classes", None)
        vis_bb = get_config_attr(vis_cfg, "vision_backbone", None)
        vis_arch = get_config_attr(vis_cfg, "vision_arch", "legacy", legacy_unpickled_default="legacy")
        vis_num_attrs = int(get_config_attr(vis_cfg, "num_attributes", 0, legacy_unpickled_default=0))
        txt_bb = get_config_attr(txt_cfg, "text_backbone", None)
        txt_arch = get_config_attr(txt_cfg, "text_arch", "legacy", legacy_unpickled_default="legacy")
        txt_num_attrs = int(get_config_attr(txt_cfg, "num_attributes", 0, legacy_unpickled_default=0))
        txt_lora_r = get_config_attr(txt_cfg, "lora_r", 8, legacy_unpickled_default=8)
        txt_lora_alpha = get_config_attr(txt_cfg, "lora_alpha", None)

        classes_match = (
            (cfg_num_classes is None or vis_classes is None or int(vis_classes) == int(cfg_num_classes))
            and (cfg_num_classes is None or txt_classes is None or int(txt_classes) == int(cfg_num_classes))
        )
        vis_attr_match = cfg_vis_arch != "multiscale_attn" or vis_num_attrs == cfg_num_attrs
        txt_attr_match = cfg_txt_arch != "multilingual_pro" or txt_num_attrs == cfg_num_attrs
        lora_alpha_match = (
            cfg_lora_alpha is None or txt_lora_alpha is None or txt_lora_alpha == cfg_lora_alpha
        )

        if (
            vis_bb == cfg_vis_bb
            and vis_arch == cfg_vis_arch
            and vis_attr_match
            and txt_bb == cfg_txt_bb
            and txt_arch == cfg_txt_arch
            and txt_attr_match
            and txt_lora_r == cfg_lora_r
            and lora_alpha_match
        ):
            candidate = (vis_p, txt_p, run_dir.name)
            if classes_match:
                return candidate
            if fallback_match is None:
                fallback_match = candidate
    return fallback_match


def load_gmu_bundle(
    fusion_ckpt_path: Path,
    device: str | torch.device = "auto",
    vision_ckpt_path: Path | None = None,
    text_ckpt_path: Path | None = None,
    runs_dir: Path | None = None,
    tokenizer: Any | None = None,
    pretrained: bool = True,
) -> LoadedModelBundle:
    """Load exp5_gmu_fusion along with matching Stage-1 weights or embedded fine-tuned encoders."""
    fus_path = Path(fusion_ckpt_path)
    if not fus_path.is_file():
        raise FileNotFoundError(f"No existe el checkpoint GMU: {fus_path}")

    payload = torch.load(fus_path, map_location="cpu", weights_only=False)
    if not _is_gmu_checkpoint(payload):
        raise ValueError(f"El checkpoint '{fus_path}' no corresponde a un modelo GMU (exp5_gmu_fusion).")

    cfg = payload.get("config")
    state_dict = payload.get("state_dict")
    if cfg is None or not isinstance(state_dict, dict):
        raise ValueError(f"El checkpoint '{fus_path}' no contiene 'config' y 'state_dict' válidos.")
    self_contained = _has_embedded_stage1(state_dict)

    runs_root = Path(runs_dir) if runs_dir is not None else (PROJECT_ROOT / "runs")
    ckpt_parent = fus_path.parent
    run_root = ckpt_parent.parent if ckpt_parent.name == "checkpoints" else ckpt_parent
    run_id = run_root.name if ckpt_parent.name == "checkpoints" else f"{ckpt_parent.name}/{fus_path.name}"

    warning_message = ""
    resolved_vis: Path | None = Path(vision_ckpt_path) if vision_ckpt_path is not None else None
    resolved_txt: Path | None = Path(text_ckpt_path) if text_ckpt_path is not None else None

    if not self_contained:
        sibling_vis = ckpt_parent / "exp1_vision_only.pt"
        sibling_txt = ckpt_parent / "exp2_text_only.pt"
        if resolved_vis is None and sibling_vis.is_file():
            resolved_vis = sibling_vis
        if resolved_txt is None and sibling_txt.is_file():
            resolved_txt = sibling_txt

        if resolved_vis is None or resolved_txt is None:
            fallback = _find_fallback_stage1_paths(cfg, runs_dir=runs_root, exclude_dir=ckpt_parent)
            if fallback is not None:
                fb_vis, fb_txt, fb_run = fallback
                if resolved_vis is None:
                    resolved_vis = fb_vis
                if resolved_txt is None:
                    resolved_txt = fb_txt
                warning_message = (
                    f"Aviso: '{run_id}' es Stage-2 compacto sin Stage-1 propio; "
                    f"emparejado con Stage-1 de '{fb_run}'."
                )

        if resolved_vis is None or not resolved_vis.is_file():
            raise FileNotFoundError(
                f"Falta el checkpoint Stage-1 de visión (exp1_vision_only.pt) para cargar '{fus_path}'."
            )
        if resolved_txt is None or not resolved_txt.is_file():
            raise FileNotFoundError(
                f"Falta el checkpoint Stage-1 de texto (exp2_text_only.pt) para cargar '{fus_path}'."
            )

        model = build_model(
            cfg,
            pretrained=pretrained,
            vision_ckpt_path=resolved_vis,
            text_ckpt_path=resolved_txt,
        )
        model.load_state_dict(state_dict, strict=False)
        has_vision_head = True
        has_text_head = True
    else:
        model = build_model(cfg, pretrained=pretrained)
        model.load_state_dict(state_dict, strict=False)
        has_vision_head = any(k.startswith("vision_model.head.") for k in state_dict)
        has_text_head = any(k.startswith("text_model.head.") for k in state_dict)

    resolved_device = _resolve_device(device)
    model = model.to(resolved_device)
    if resolved_device.type == "cuda" and hasattr(model, "vision_model"):
        model.vision_model.to(memory_format=torch.channels_last)
    model.eval()

    text_backbone = str(get_config_attr(cfg, "text_backbone", "xlm-roberta-base"))
    tok = tokenizer if tokenizer is not None else _load_tokenizer(text_backbone)
    label_names = resolve_label_names(
        checkpoint_payload=payload,
        run_dir=run_root,
        manifest_path=PROJECT_ROOT / "data" / "manifest.csv",
    )
    num_classes = int(get_config_attr(cfg, "num_classes", len(label_names)))
    if num_classes > 0 and len(label_names) > num_classes:
        label_names = label_names[:num_classes]

    return LoadedModelBundle(
        run_id=run_id,
        cfg=cfg,
        model=model,
        tokenizer=tok,
        device=resolved_device,
        label_names=label_names,
        has_vision_head=has_vision_head,
        has_text_head=has_text_head,
        warning_message=warning_message,
    )


def unload_bundle(bundle: LoadedModelBundle | None) -> None:
    """Release loaded model weights and clear CUDA cache before hot-swapping checkpoints."""
    if bundle is None:
        return
    bundle.model = None  # type: ignore[assignment]
    bundle.tokenizer = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _topk_from_logits(
    logits: torch.Tensor | None,
    label_names: tuple[str, ...],
    k: int,
) -> list[tuple[str, float]]:
    if logits is None or int(k) <= 0:
        return []
    clean_logits = torch.nan_to_num(logits.float(), nan=-1e9, posinf=1e9, neginf=-1e9)
    probs = F.softmax(clean_logits, dim=-1).squeeze(0)
    if probs.ndim != 1 or probs.numel() == 0:
        return []
    top_k = min(int(k), probs.numel())
    values, indices = probs.topk(top_k)
    result: list[tuple[str, float]] = []
    for val, idx in zip(values.tolist(), indices.tolist()):
        name = label_names[idx] if idx < len(label_names) else f"class_{idx}"
        result.append((name, float(val)))
    return result


def _scan_plate_regions(
    bundle: LoadedModelBundle,
    rgb_img: Image.Image,
    image_size: int,
    is_cuda: bool,
) -> dict[str, list[tuple[str, float]]]:
    """Run one batched spatial-crop pass using calibrated image-only logits to detect side dishes."""
    model = bundle.model
    if not hasattr(model, "vision_model"):
        return {}

    crops = build_plate_region_crops(rgb_img)
    if not crops:
        return {}

    crop_transform = _get_region_crop_transform(image_size)
    batch_tensors = torch.stack([crop_transform(crop_img) for _, crop_img in crops], dim=0).to(
        bundle.device,
        memory_format=torch.channels_last if is_cuda else torch.contiguous_format,
    )
    if hasattr(model, "gmu_gate") or hasattr(model, "classifier"):
        region_logits = model(
            pixel_values=batch_tensors,
            input_ids=None,
            attention_mask=None,
            return_details=False,
            drop_text=True,
        )
    else:
        vision_model = model.vision_model
        if hasattr(vision_model, "extract_features_with_details"):
            feats, _ = vision_model.extract_features_with_details(batch_tensors)
        else:
            feats = vision_model.extract_features(batch_tensors)

        if bundle.has_vision_head and hasattr(vision_model, "head"):
            region_logits = vision_model.head(feats)
        elif hasattr(model, "vision_proj") and hasattr(model, "vision_aux_head"):
            z_v = F.normalize(model.vision_proj(feats), p=2, dim=-1)
            region_logits = model.vision_aux_head(z_v)
        else:
            return {}

    probs = F.softmax(region_logits.float(), dim=-1)
    top_k = min(5, int(probs.size(-1)))
    values, indices = probs.topk(top_k, dim=-1)
    region_preds: dict[str, list[tuple[str, float]]] = {}
    for row_idx, (region_name, _) in enumerate(crops):
        region_preds[region_name] = [
            (
                bundle.label_names[idx] if idx < len(bundle.label_names) else f"class_{idx}",
                float(val),
            )
            for val, idx in zip(values[row_idx].tolist(), indices[row_idx].tolist())
        ]
    return region_preds


def predict_food(
    bundle: LoadedModelBundle,
    image: Image.Image,
    text: str = "",
    force_drop_text: bool = False,
    detect_accompaniments: bool = True,
    use_tta: bool = True,
) -> PredictionResult:
    """Run GMU classification plus unimodal branch, gate, attribute, and A+B plate auditing."""
    t0 = time.perf_counter()
    cfg = bundle.cfg
    model = bundle.model
    device = bundle.device
    is_cuda = device.type == "cuda"

    image_size = int(get_config_attr(cfg, "image_size", 224, legacy_unpickled_default=224))
    max_len = int(get_config_attr(cfg, "max_len", 160, legacy_unpickled_default=160))

    try:
        rgb_img = ImageOps.exif_transpose(image).convert("RGB")
    except Exception:
        rgb_img = image.convert("RGB")
    transform = _get_image_transform(image_size)
    if use_tta:
        pixels_tensor = torch.stack(
            [transform(rgb_img), transform(ImageOps.mirror(rgb_img))],
            dim=0,
        )
    else:
        pixels_tensor = transform(rgb_img).unsqueeze(0)
    pixels = pixels_tensor.to(
        device,
        memory_format=torch.channels_last if is_cuda else torch.contiguous_format,
    )

    cleaned = clean_food_text(text)
    text_present = bool(cleaned) and (not force_drop_text)

    if not text_present:
        input_ids: torch.Tensor | None = None
        attention_mask: torch.Tensor | None = None
    else:
        encoded = bundle.tokenizer(
            cleaned,
            truncation=True,
            max_length=max_len,
            add_special_tokens=True,
        )
        ids = list(encoded["input_ids"])
        if not ids:
            pad_id = getattr(bundle.tokenizer, "pad_token_id", 0)
            ids = [0 if pad_id is None else int(pad_id)]
        input_ids = torch.tensor([ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
        if use_tta:
            input_ids = input_ids.repeat(2, 1)
            attention_mask = attention_mask.repeat(2, 1)

    amp_dtype = torch.bfloat16 if (is_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if is_cuda else contextlib.nullcontext()
    use_aux_heads = float(get_config_attr(cfg, "aux_loss_weight", 0.0, legacy_unpickled_default=0.0)) > 0.0
    audit_source = "aux_heads" if use_aux_heads else "stage1_heads"

    with torch.inference_mode():
        with amp_ctx:
            details = model(
                pixel_values=pixels,
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_details=True,
                drop_text=(not text_present),
            )
            logits = details["logits"].float().mean(dim=0, keepdim=True)
            gate = details["gate_weights"].float().mean(dim=0, keepdim=True)

            if use_aux_heads:
                raw_vis_logits = details["vision_logits"]
                raw_txt_logits = details["text_logits"] if text_present else None
            else:
                vis_feats = details.get("vision_features")
                txt_feats = details.get("text_features")
                raw_vis_logits = (
                    model.vision_model.head(vis_feats)
                    if (
                        bundle.has_vision_head
                        and vis_feats is not None
                        and hasattr(model, "vision_model")
                        and hasattr(model.vision_model, "head")
                    )
                    else None
                )
                raw_txt_logits = (
                    model.text_model.head(txt_feats)
                    if (
                        text_present
                        and bundle.has_text_head
                        and txt_feats is not None
                        and hasattr(model, "text_model")
                        and hasattr(model.text_model, "head")
                    )
                    else None
                )
            vis_logits = (
                raw_vis_logits.float().mean(dim=0, keepdim=True)
                if raw_vis_logits is not None
                else None
            )
            txt_logits = (
                raw_txt_logits.float().mean(dim=0, keepdim=True)
                if raw_txt_logits is not None
                else None
            )

            region_preds = (
                _scan_plate_regions(
                    bundle=bundle,
                    rgb_img=rgb_img,
                    image_size=image_size,
                    is_cuda=is_cuda,
                )
                if detect_accompaniments
                else {}
            )

    raw_vis_attr_logits = details.get("vision_attr_logits")
    vis_attr_logits = (
        raw_vis_attr_logits.float().mean(dim=0, keepdim=True)
        if raw_vis_attr_logits is not None
        else None
    )
    visual_attributes = (
        decode_top_visual_attributes(vis_attr_logits)
        if vis_attr_logits is not None
        else []
    )
    composition_attributes = (
        decode_top_visual_attributes(vis_attr_logits, top_k=12, threshold=0.45)
        if vis_attr_logits is not None
        else []
    )

    top5 = _topk_from_logits(logits, bundle.label_names, k=5)
    plate_composition = (
        serialize_plate_composition(
            analyze_plate_composition(
                full_top5=top5,
                region_predictions=region_preds,
                visual_attributes=composition_attributes,
                text_query=cleaned if text_present else "",
                available_labels=bundle.label_names,
            )
        )
        if detect_accompaniments
        else None
    )

    gate_text_mean = float(gate.detach().float().mean().item())
    gate_text_pct = max(0.0, min(100.0, gate_text_mean * 100.0))
    gate_vision_pct = 100.0 - gate_text_pct

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PredictionResult(
        run_id=bundle.run_id,
        top5=top5,
        vision_top3=_topk_from_logits(vis_logits, bundle.label_names, k=3),
        text_top3=_topk_from_logits(txt_logits, bundle.label_names, k=3),
        gate_text_pct=gate_text_pct,
        gate_vision_pct=gate_vision_pct,
        text_present=text_present,
        cleaned_text=cleaned if text_present else "",
        latency_ms=elapsed_ms,
        device_str=str(device),
        audit_source=audit_source,
        visual_attributes=visual_attributes,
        plate_composition=plate_composition,
        region_predictions=region_preds,
    )

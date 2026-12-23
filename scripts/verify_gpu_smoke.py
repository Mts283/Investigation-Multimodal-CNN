from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.config import GLOBAL_CONFIG, MultimodalExperimentConfig
from src.models.fusion import MultimodalFusionClassifier
from src.models.text import TextLoRAClassifier
from src.models.vision import VisionBackboneClassifier
from src.visual_attributes import NUM_VISUAL_ATTRIBUTES


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test CUDA para los 3 escenarios principales (Visión, Texto, GMU).")
    parser.add_argument("--num-classes", type=int, default=150)
    parser.add_argument("--batch-size-vision", type=int, default=int(GLOBAL_CONFIG["batch_size_vision"]))
    parser.add_argument("--batch-size-text", type=int, default=int(GLOBAL_CONFIG["batch_size_text"]))
    parser.add_argument("--batch-size-fusion", type=int, default=int(GLOBAL_CONFIG["batch_size_fusion"]))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA es requerido para ejecutar la verificación smoke en GPU.")

    args = parse_args(argv)
    num_classes = int(args.num_classes)
    defaults = MultimodalExperimentConfig(exp_id="smoke", description="smoke", modality="vision")
    vision_backbone = str(GLOBAL_CONFIG["vision_backbone"])
    vision_arch = str(GLOBAL_CONFIG["vision_arch"])
    transfer_mode = str(GLOBAL_CONFIG["transfer_mode_vision"])
    text_backbone = str(GLOBAL_CONFIG["text_backbone"])
    text_arch = str(GLOBAL_CONFIG["text_arch"])
    img_size = int(GLOBAL_CONFIG["image_size"])
    max_len = int(GLOBAL_CONFIG["max_len"])
    proj_dim = int(GLOBAL_CONFIG["proj_dim"])
    batch_size_vision = int(args.batch_size_vision)
    batch_size_text = int(args.batch_size_text)
    batch_size_fusion = int(args.batch_size_fusion)
    lora_r = int(defaults.lora_r)
    lora_alpha = int(defaults.lora_alpha)
    vis_num_attrs = NUM_VISUAL_ATTRIBUTES if vision_arch == "multiscale_attn" else 0
    txt_num_attrs = NUM_VISUAL_ATTRIBUTES if text_arch == "multilingual_pro" else 0

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    print(
        f"GPU: {torch.cuda.get_device_name(device)} | "
        f"dtype={amp_dtype} | total_vram={torch.cuda.get_device_properties(device).total_memory / 1048576:.0f} MB"
    )

    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(text_backbone, use_fast=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(text_backbone, use_fast=False)

    # 1. Stage-1 Vision (ConvNeXt-Tiny multiscale_attn + finetune_textures, img=288, bfloat16)
    torch.cuda.reset_peak_memory_stats(device)
    vis = VisionBackboneClassifier(
        vision_backbone,
        vision_arch=vision_arch,
        transfer_mode=transfer_mode,
        num_classes=num_classes,
        num_attributes=vis_num_attrs,
        pretrained=True,
    )
    vis = vis.to(device=device, memory_format=torch.channels_last)
    px_v = torch.randn(batch_size_vision, 3, img_size, img_size, device=device).to(memory_format=torch.channels_last)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        out_v = vis(px_v, return_details=True) if vision_arch == "multiscale_attn" else vis(px_v)
        logits_v = out_v["logits"] if isinstance(out_v, dict) else out_v
        loss_v = logits_v.sum()
    loss_v.backward()
    vis_vram = torch.cuda.max_memory_allocated(device) / 1048576.0
    print(
        f"[1/3] {vision_backbone} ({vision_arch}/{transfer_mode}, B={batch_size_vision}, {img_size}px): "
        f"logits={tuple(logits_v.shape)} | peak_vram={vis_vram:.1f} MB"
    )
    del px_v, logits_v, loss_v, out_v
    vis.zero_grad(set_to_none=True)
    vis_cpu = vis.cpu()
    del vis
    torch.cuda.empty_cache()

    # 2. Stage-1 Text (mDeBERTa-v3-base multilingual_pro + LoRA, batch=batch_size_text, len=max_len, bfloat16)
    torch.cuda.reset_peak_memory_stats(device)
    txt = TextLoRAClassifier(
        text_backbone,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        num_classes=num_classes,
        text_arch=text_arch,
        num_attributes=txt_num_attrs,
        gradient_checkpointing=bool(GLOBAL_CONFIG["gradient_checkpointing"] and text_arch == "multilingual_pro"),
    ).to(device)
    max_text_batch = max(batch_size_text, batch_size_fusion)
    enc = tok(
        ["Guiso de lentejas tradicional con chorizo colorado, panceta y papa en caldo espeso"] * max_text_batch,
        padding="max_length",
        truncation=True,
        max_length=max_len,
        return_tensors="pt",
    )
    ids = enc["input_ids"][:batch_size_text].to(device)
    mask = enc["attention_mask"][:batch_size_text].to(device)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        out_t = txt(ids, mask, return_details=True)
        logits_t = out_t["logits"]
        loss_t = logits_t.sum() + (out_t["attr_logits"].sum() if "attr_logits" in out_t else 0.0)
    loss_t.backward()
    txt_vram = torch.cuda.max_memory_allocated(device) / 1048576.0
    print(f"[2/3] {text_backbone} ({text_arch}, r={lora_r}, B={batch_size_text}, L={max_len}): logits={tuple(logits_t.shape)} | peak_vram={txt_vram:.1f} MB")
    del out_t, logits_t, loss_t
    txt.zero_grad(set_to_none=True)
    txt_cpu = txt.cpu()
    del txt
    torch.cuda.empty_cache()

    # 3. Stage-2 Joint GMU Fusion (unfrozen backbones worst-case VRAM, batch=batch_size_fusion, L=max_len, channels_last + bf16)
    torch.cuda.reset_peak_memory_stats(device)
    gmu = MultimodalFusionClassifier(
        vision_model=vis_cpu,
        text_model=txt_cpu,
        fusion_type="gmu",
        num_classes=num_classes,
        proj_dim=proj_dim,
        freeze_backbones=False,
        use_stage1_shortcut=True,
    ).to(device)
    gmu.vision_model.to(memory_format=torch.channels_last)
    px_f = torch.randn(batch_size_fusion, 3, img_size, img_size, device=device).to(memory_format=torch.channels_last)
    ids_f = enc["input_ids"][:batch_size_fusion].to(device)
    mask_f = enc["attention_mask"][:batch_size_fusion].to(device)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        out = gmu(px_f, ids_f, mask_f, return_details=True)
        align_term = (1.0 - (out["z_v"].float() * out["z_t"].float()).sum(dim=-1)).mean()
        loss_f = (
            out["logits"].sum()
            + out["vision_attr_logits"].sum()
            + out["text_attr_logits"].sum()
            + align_term
        )
    loss_f.backward()
    gmu_vram = torch.cuda.max_memory_allocated(device) / 1048576.0
    print(
        f"[3/3] GMU Fusion Stage-2 Joint (B={batch_size_fusion}, L={max_len}, {img_size}px): logits={tuple(out['logits'].shape)} | "
        f"gate={tuple(out['gate_weights'].shape)} | peak_vram={gmu_vram:.1f} MB"
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from tests.test_dataset import DummyTokenizer
from tests.test_models_unimodal import DummyTransformerEncoder


def _make_gmu_cfg(freeze_backbones: bool = True, aux_loss_weight: float = 0.0):
    from src.config import MultimodalExperimentConfig

    return MultimodalExperimentConfig(
        exp_id="exp5_gmu_fusion",
        description="GMU test",
        modality="fusion",
        vision_backbone="efficientnet_b0",
        transfer_mode="finetune_top",
        text_backbone="dummy",
        fusion_type="gmu",
        num_classes=4,
        image_size=64,
        max_len=16,
        proj_dim=32,
        freeze_backbones=freeze_backbones,
        aux_loss_weight=aux_loss_weight,
        modality_dropout=0.1,
    )


def _patch_dummy_text_build(monkeypatch):
    import src.models as models_pkg
    from src.models.fusion import MultimodalFusionClassifier
    from src.models.text import TextLoRAClassifier
    from src.models.vision import VisionBackboneClassifier

    def _fake_build_model(
        cfg,
        pretrained=True,
        encoder=None,
        vision_ckpt_path=None,
        text_ckpt_path=None,
        fusion_ckpt_path=None,
    ):
        vis = VisionBackboneClassifier(
            backbone_name=cfg.vision_backbone,
            transfer_mode=cfg.transfer_mode,
            num_classes=cfg.num_classes,
            pretrained=False,
        )
        models_pkg._load_partial_state_dict(vis, vision_ckpt_path)
        txt = TextLoRAClassifier(
            backbone_name=cfg.text_backbone,
            lora_r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            num_classes=cfg.num_classes,
            encoder=DummyTransformerEncoder(vocab_size=1024, hidden_size=32),
        )
        models_pkg._load_partial_state_dict(txt, text_ckpt_path)
        if cfg.modality == "vision":
            return vis
        if cfg.modality == "text":
            return txt
        return MultimodalFusionClassifier(
            vision_model=vis,
            text_model=txt,
            fusion_type=cfg.fusion_type,
            num_classes=cfg.num_classes,
            proj_dim=cfg.proj_dim,
            freeze_backbones=cfg.freeze_backbones,
            modality_dropout=cfg.modality_dropout,
        )

    monkeypatch.setattr("src.inference.build_model", _fake_build_model)


def test_discover_and_load_compact_fallback_or_error(tmp_path: Path, monkeypatch):
    import src.inference as inf_mod
    from src.config import MultimodalExperimentConfig
    from src.inference import discover_model_runs, load_gmu_bundle
    from src.trainer import _extract_trainable_and_buffer_state

    _patch_dummy_text_build(monkeypatch)
    runs_dir = tmp_path / "runs"
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    vis_cfg = MultimodalExperimentConfig(
        exp_id="exp1_vision_only",
        description="v",
        modality="vision",
        vision_backbone="efficientnet_b0",
        num_classes=4,
        image_size=64,
    )
    txt_cfg = MultimodalExperimentConfig(
        exp_id="exp2_text_only",
        description="t",
        modality="text",
        text_backbone="dummy",
        num_classes=4,
    )
    gmu_cfg = _make_gmu_cfg()

    vis_m = inf_mod.build_model(vis_cfg, pretrained=False)
    txt_m = inf_mod.build_model(txt_cfg, pretrained=False)
    gmu_m = inf_mod.build_model(gmu_cfg, pretrained=False)

    ckpt1 = runs_dir / "2026-11-10_00-00-00" / "checkpoints"
    ckpt1.mkdir(parents=True)
    torch.save(
        {"exp_id": "exp1_vision_only", "config": vis_cfg, "state_dict": _extract_trainable_and_buffer_state(vis_m)},
        ckpt1 / "exp1_vision_only.pt",
    )
    torch.save(
        {"exp_id": "exp2_text_only", "config": txt_cfg, "state_dict": _extract_trainable_and_buffer_state(txt_m)},
        ckpt1 / "exp2_text_only.pt",
    )
    torch.save(
        {"exp_id": "exp5_gmu_fusion", "config": gmu_cfg, "state_dict": _extract_trainable_and_buffer_state(gmu_m)},
        ckpt1 / "exp5_gmu_fusion.pt",
    )

    ckpt2 = runs_dir / "2026-11-15_00-00-00" / "checkpoints"
    ckpt2.mkdir(parents=True)
    torch.save(
        {"exp_id": "exp5_gmu_fusion", "config": gmu_cfg, "state_dict": _extract_trainable_and_buffer_state(gmu_m)},
        ckpt2 / "exp5_gmu_fusion.pt",
    )

    torch.save({"exp_id": "exp1_vision_only", "config": vis_cfg, "state_dict": {}}, models_dir / "ignored_vision.pt")
    torch.save(
        {"exp_id": "exp5_gmu_fusion", "config": gmu_cfg, "state_dict": _extract_trainable_and_buffer_state(gmu_m)},
        models_dir / "custom_gmu.pt",
    )

    candidates = discover_model_runs(runs_dir=runs_dir, models_dir=models_dir)
    ids = [c.run_id for c in candidates]
    assert "models/custom_gmu.pt" in ids
    assert "models/ignored_vision.pt" not in ids

    complete = [c for c in candidates if c.run_id == "2026-11-10_00-00-00"][0]
    incomplete = [c for c in candidates if c.run_id == "2026-11-15_00-00-00"][0]
    assert complete.has_complete_stage1 is True
    assert incomplete.has_complete_stage1 is False
    assert candidates[0].has_complete_stage1 is True

    bundle = load_gmu_bundle(
        fusion_ckpt_path=ckpt2 / "exp5_gmu_fusion.pt",
        device="cpu",
        runs_dir=runs_dir,
        tokenizer=DummyTokenizer(),
        pretrained=False,
    )
    assert bundle.warning_message
    assert "2026-11-10_00-00-00" in bundle.warning_message

    with pytest.raises(FileNotFoundError):
        load_gmu_bundle(
            fusion_ckpt_path=ckpt2 / "exp5_gmu_fusion.pt",
            device="cpu",
            runs_dir=tmp_path / "empty_runs",
            tokenizer=DummyTokenizer(),
            pretrained=False,
        )


def test_predict_zeros_text_projection_when_text_missing_or_dropped(tmp_path: Path, monkeypatch):
    import src.inference as inf_mod
    from src.inference import load_gmu_bundle, predict_food
    from src.trainer import _extract_trainable_and_buffer_state

    _patch_dummy_text_build(monkeypatch)
    gmu_cfg = _make_gmu_cfg(freeze_backbones=False, aux_loss_weight=0.2)
    gmu_m = inf_mod.build_model(gmu_cfg, pretrained=False)
    ckpt_path = tmp_path / "exp5_gmu_fusion.pt"
    torch.save(
        {
            "exp_id": "exp5_gmu_fusion",
            "config": gmu_cfg,
            "label_names": ["pizza", "sushi", "ramen", "tacos"],
            "state_dict": _extract_trainable_and_buffer_state(gmu_m),
        },
        ckpt_path,
    )

    bundle = load_gmu_bundle(ckpt_path, device="cpu", tokenizer=DummyTokenizer(), pretrained=False)
    img = Image.new("RGB", (64, 64), (120, 180, 90))

    res_empty = predict_food(bundle, img, text="")
    res_dropped = predict_food(bundle, img, text="fresh sushi platter", force_drop_text=True)
    res_with_text = predict_food(bundle, img, text="fresh sushi platter", force_drop_text=False)

    assert res_empty.text_present is False
    assert res_empty.text_top3 == []
    assert pytest.approx(res_empty.gate_text_pct + res_empty.gate_vision_pct, abs=1e-4) == 100.0
    assert res_empty.top5 == res_dropped.top5
    assert res_with_text.text_present is True
    assert len(res_with_text.text_top3) == 3
    assert len(res_with_text.top5) == 4


def test_predict_switches_unimodal_audit_heads_by_aux_loss_weight(tmp_path: Path, monkeypatch):
    import src.inference as inf_mod
    from src.config import MultimodalExperimentConfig
    from src.inference import load_gmu_bundle, predict_food
    from src.trainer import _extract_trainable_and_buffer_state

    _patch_dummy_text_build(monkeypatch)
    img = Image.new("RGB", (64, 64), (50, 90, 140))

    vis_cfg = MultimodalExperimentConfig(
        exp_id="exp1_vision_only",
        description="v",
        modality="vision",
        vision_backbone="efficientnet_b0",
        transfer_mode="finetune_top",
        num_classes=4,
        image_size=64,
    )
    txt_cfg = MultimodalExperimentConfig(
        exp_id="exp2_text_only",
        description="t",
        modality="text",
        text_backbone="dummy",
        num_classes=4,
    )
    cfg_frozen = _make_gmu_cfg(freeze_backbones=True, aux_loss_weight=0.0)
    vis_m = inf_mod.build_model(vis_cfg, pretrained=False)
    txt_m = inf_mod.build_model(txt_cfg, pretrained=False)
    gmu_m = inf_mod.build_model(cfg_frozen, pretrained=False)

    vis_p = tmp_path / "exp1_vision_only.pt"
    txt_p = tmp_path / "exp2_text_only.pt"
    fus_p = tmp_path / "exp5_gmu_fusion.pt"
    torch.save(
        {"exp_id": "exp1_vision_only", "config": vis_cfg, "state_dict": _extract_trainable_and_buffer_state(vis_m)},
        vis_p,
    )
    torch.save(
        {"exp_id": "exp2_text_only", "config": txt_cfg, "state_dict": _extract_trainable_and_buffer_state(txt_m)},
        txt_p,
    )
    torch.save(
        {
            "exp_id": "exp5_gmu_fusion",
            "config": cfg_frozen,
            "label_names": ["a", "b", "c", "d"],
            "state_dict": _extract_trainable_and_buffer_state(gmu_m),
        },
        fus_p,
    )

    b1 = load_gmu_bundle(
        fus_p,
        device="cpu",
        vision_ckpt_path=vis_p,
        text_ckpt_path=txt_p,
        tokenizer=DummyTokenizer(),
        pretrained=False,
    )
    assert predict_food(b1, img, "pizza").audit_source == "stage1_heads"

    cfg_joint = _make_gmu_cfg(freeze_backbones=False, aux_loss_weight=0.2)
    gmu_j = inf_mod.build_model(cfg_joint, pretrained=False)
    joint_p = tmp_path / "joint_exp5.pt"
    torch.save(
        {
            "exp_id": "exp5_gmu_fusion",
            "config": cfg_joint,
            "label_names": ["a", "b", "c", "d"],
            "state_dict": _extract_trainable_and_buffer_state(gmu_j),
        },
        joint_p,
    )

    b2 = load_gmu_bundle(joint_p, device="cpu", tokenizer=DummyTokenizer(), pretrained=False)
    assert predict_food(b2, img, "pizza").audit_source == "aux_heads"


def test_inference_matches_lora_rank_and_reports_class_count(tmp_path: Path, monkeypatch):
    import src.inference as inf_mod
    from src.config import MultimodalExperimentConfig
    from src.inference import discover_model_runs, load_gmu_bundle
    from src.trainer import _extract_trainable_and_buffer_state

    _patch_dummy_text_build(monkeypatch)
    runs_dir = tmp_path / "runs"

    # Old r=4 complete Stage-1 + Stage-2 run with 4 classes
    old_ckpt = runs_dir / "2026-11-10_00-00-00" / "checkpoints"
    old_ckpt.mkdir(parents=True)
    vis_cfg = MultimodalExperimentConfig(
        exp_id="exp1_vision_only",
        description="v",
        modality="vision",
        vision_backbone="efficientnet_b0",
        num_classes=4,
        image_size=64,
    )
    txt_cfg_r4 = MultimodalExperimentConfig(
        exp_id="exp2_text_only",
        description="t",
        modality="text",
        text_backbone="dummy",
        num_classes=4,
        lora_r=4,
        lora_alpha=8,
    )
    gmu_cfg_r4 = _make_gmu_cfg()
    gmu_cfg_r4.lora_r = 4
    gmu_cfg_r4.lora_alpha = 8
    torch.save(
        {
            "exp_id": "exp1_vision_only",
            "config": vis_cfg,
            "state_dict": _extract_trainable_and_buffer_state(inf_mod.build_model(vis_cfg, pretrained=False)),
        },
        old_ckpt / "exp1_vision_only.pt",
    )
    torch.save(
        {
            "exp_id": "exp2_text_only",
            "config": txt_cfg_r4,
            "state_dict": _extract_trainable_and_buffer_state(inf_mod.build_model(txt_cfg_r4, pretrained=False)),
        },
        old_ckpt / "exp2_text_only.pt",
    )
    torch.save(
        {
            "exp_id": "exp5_gmu_fusion",
            "config": gmu_cfg_r4,
            "state_dict": _extract_trainable_and_buffer_state(inf_mod.build_model(gmu_cfg_r4, pretrained=False)),
        },
        old_ckpt / "exp5_gmu_fusion.pt",
    )

    # Newer compact Stage-2 run with matching lora_r=4 CAN fall back to old Stage-1
    compact_r4 = runs_dir / "2026-11-16_00-00-00" / "checkpoints"
    compact_r4.mkdir(parents=True)
    torch.save(
        {
            "exp_id": "exp5_gmu_fusion",
            "config": gmu_cfg_r4,
            "state_dict": _extract_trainable_and_buffer_state(inf_mod.build_model(gmu_cfg_r4, pretrained=False)),
        },
        compact_r4 / "exp5_gmu_fusion.pt",
    )

    # Compact Stage-2 trained with lora_r=16 (6 classes) must NOT fall back to lora_r=4
    new_ckpt = runs_dir / "2026-11-17_00-00-00" / "checkpoints"
    new_ckpt.mkdir(parents=True)
    gmu_cfg_r16 = _make_gmu_cfg()
    gmu_cfg_r16.num_classes = 6
    gmu_cfg_r16.lora_r = 16
    gmu_cfg_r16.lora_alpha = 32
    torch.save(
        {"exp_id": "exp5_gmu_fusion", "config": gmu_cfg_r16, "state_dict": {}},
        new_ckpt / "exp5_gmu_fusion.pt",
    )

    candidates = discover_model_runs(runs_dir=runs_dir, models_dir=tmp_path / "models")
    assert [c.run_id for c in candidates] == [
        "2026-11-10_00-00-00",
        "2026-11-17_00-00-00",
        "2026-11-16_00-00-00",
    ]
    by_id = {c.run_id: c for c in candidates}
    assert "4 cls" in by_id["2026-11-10_00-00-00"].label
    assert "6 cls" in by_id["2026-11-17_00-00-00"].label

    matched_bundle = load_gmu_bundle(
        compact_r4 / "exp5_gmu_fusion.pt",
        device="cpu",
        runs_dir=runs_dir,
        tokenizer=DummyTokenizer(),
        pretrained=False,
    )
    assert "2026-11-10_00-00-00" in matched_bundle.warning_message

    with pytest.raises(FileNotFoundError):
        load_gmu_bundle(
            new_ckpt / "exp5_gmu_fusion.pt",
            device="cpu",
            runs_dir=runs_dir,
            tokenizer=DummyTokenizer(),
            pretrained=False,
        )


def test_inference_handles_legacy_unpickled_lora_r_and_invalid_num_classes(tmp_path: Path):
    from src.config import MultimodalExperimentConfig
    from src.inference import _find_fallback_stage1_paths, _format_class_count_tag

    assert _format_class_count_tag({"config": {"num_classes": None}}) == ""
    assert _format_class_count_tag({"config": {"num_classes": "invalid"}}) == ""
    assert _format_class_count_tag({"config": {"num_classes": 122}}) == " · 122 cls"

    runs_dir = tmp_path / "runs"
    legacy_ckpt_dir = runs_dir / "2026-11-10_00-00-00" / "checkpoints"
    legacy_ckpt_dir.mkdir(parents=True)

    vis_cfg = MultimodalExperimentConfig(
        exp_id="exp1_vision_only",
        description="v",
        modality="vision",
        vision_backbone="efficientnet_b0",
        num_classes=101,
    )
    # Simulate legacy unpickled dataclass instance whose __dict__ lacks lora_r
    legacy_txt_cfg = MultimodalExperimentConfig(
        exp_id="exp2_text_only",
        description="t",
        modality="text",
        text_backbone="dummy",
        num_classes=101,
    )
    del legacy_txt_cfg.__dict__["lora_r"]

    torch.save({"exp_id": "exp1_vision_only", "config": vis_cfg, "state_dict": {}}, legacy_ckpt_dir / "exp1_vision_only.pt")
    torch.save({"exp_id": "exp2_text_only", "config": legacy_txt_cfg, "state_dict": {}}, legacy_ckpt_dir / "exp2_text_only.pt")

    cfg_r16 = _make_gmu_cfg()
    cfg_r16.lora_r = 16
    assert _find_fallback_stage1_paths(cfg_r16, runs_dir=runs_dir, exclude_dir=tmp_path / "other") is None

    cfg_r8 = _make_gmu_cfg()
    cfg_r8.lora_r = 8
    matched = _find_fallback_stage1_paths(cfg_r8, runs_dir=runs_dir, exclude_dir=tmp_path / "other")
    assert matched is not None
    assert matched[2] == "2026-11-10_00-00-00"


def test_inference_legacy_unpickled_vision_arch_and_multiscale_visual_attributes(tmp_path: Path, monkeypatch):
    import src.inference as inf_mod
    import src.models as models_pkg
    from src.config import MultimodalExperimentConfig
    from src.inference import load_gmu_bundle, predict_food
    from src.models.fusion import MultimodalFusionClassifier
    from src.models.text import TextLoRAClassifier
    from src.models.vision import VisionBackboneClassifier
    from src.trainer import _extract_trainable_and_buffer_state
    from src.visual_attributes import NUM_VISUAL_ATTRIBUTES

    def _fake_build_with_arch(
        cfg,
        pretrained=True,
        encoder=None,
        vision_ckpt_path=None,
        text_ckpt_path=None,
        fusion_ckpt_path=None,
    ):
        vis = models_pkg._build_vision_model(cfg, pretrained=False, vision_ckpt_path=vision_ckpt_path)
        txt = TextLoRAClassifier(
            backbone_name=cfg.text_backbone,
            lora_r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            num_classes=cfg.num_classes,
            encoder=DummyTransformerEncoder(vocab_size=1024, hidden_size=32),
        )
        models_pkg._load_partial_state_dict(txt, text_ckpt_path)
        return MultimodalFusionClassifier(
            vision_model=vis,
            text_model=txt,
            fusion_type=cfg.fusion_type,
            num_classes=cfg.num_classes,
            proj_dim=cfg.proj_dim,
            freeze_backbones=cfg.freeze_backbones,
            modality_dropout=cfg.modality_dropout,
        )

    monkeypatch.setattr("src.inference.build_model", _fake_build_with_arch)

    # 1. Legacy unpickled config lacking vision_arch / num_attributes still loads & predicts cleanly
    legacy_cfg = _make_gmu_cfg(freeze_backbones=False, aux_loss_weight=0.0)
    legacy_model = _fake_build_with_arch(legacy_cfg, pretrained=False)
    for missing_attr in ("vision_arch", "num_attributes", "attr_loss_weight", "backbone_lr_mult"):
        legacy_cfg.__dict__.pop(missing_attr, None)
    legacy_ckpt = tmp_path / "legacy_exp5.pt"
    torch.save(
        {
            "exp_id": "exp5_gmu_fusion",
            "config": legacy_cfg,
            "label_names": ["french_fries", "poutine", "hot_dog", "completo"],
            "state_dict": _extract_trainable_and_buffer_state(legacy_model),
        },
        legacy_ckpt,
    )
    legacy_bundle = load_gmu_bundle(legacy_ckpt, device="cpu", tokenizer=DummyTokenizer(), pretrained=False)
    assert legacy_bundle.model.vision_model.spatial_head is None
    assert legacy_bundle.model.vision_model.attr_module is None

    # Ensure stage1_heads auditing does NOT run vision_model.forward / text_model.forward redundantly
    calls = {"vis": 0, "txt": 0}
    orig_vis_fwd = legacy_bundle.model.vision_model.forward
    orig_txt_fwd = legacy_bundle.model.text_model.forward

    def _spy_vis(*args, **kwargs):
        calls["vis"] += 1
        return orig_vis_fwd(*args, **kwargs)

    def _spy_txt(*args, **kwargs):
        calls["txt"] += 1
        return orig_txt_fwd(*args, **kwargs)

    legacy_bundle.model.vision_model.forward = _spy_vis  # type: ignore[method-assign]
    legacy_bundle.model.text_model.forward = _spy_txt  # type: ignore[method-assign]

    img = Image.new("RGB", (64, 64), (160, 120, 80))
    legacy_res = predict_food(legacy_bundle, img, text="crispy french fries")
    assert legacy_res.visual_attributes == []
    assert len(legacy_res.vision_top3) == 3
    assert len(legacy_res.text_top3) == 3
    assert calls["vis"] == 0 and calls["txt"] == 0

    # 2. Pack Recomendado (multiscale_attn + num_attributes) predicts & returns visual_attributes
    ms_cfg = MultimodalExperimentConfig(
        exp_id="exp5_gmu_fusion",
        description="Pack Recomendado GMU",
        modality="fusion",
        vision_backbone="efficientnet_b0",
        vision_arch="multiscale_attn",
        transfer_mode="finetune_textures",
        text_backbone="dummy",
        fusion_type="gmu",
        num_classes=4,
        image_size=64,
        max_len=16,
        proj_dim=32,
        freeze_backbones=False,
        aux_loss_weight=0.2,
        num_attributes=NUM_VISUAL_ATTRIBUTES,
        attr_loss_weight=0.15,
        backbone_lr_mult=0.2,
    )
    ms_model = _fake_build_with_arch(ms_cfg, pretrained=False)
    ms_ckpt = tmp_path / "ms_exp5.pt"
    torch.save(
        {
            "exp_id": "exp5_gmu_fusion",
            "config": ms_cfg,
            "label_names": ["french_fries", "poutine", "hot_dog", "completo"],
            "state_dict": _extract_trainable_and_buffer_state(ms_model),
        },
        ms_ckpt,
    )
    ms_bundle = load_gmu_bundle(ms_ckpt, device="cpu", tokenizer=DummyTokenizer(), pretrained=False)
    assert isinstance(ms_bundle.model.vision_model, VisionBackboneClassifier)
    assert ms_bundle.model.vision_model.spatial_head is not None
    assert ms_bundle.model.vision_model.attr_module is not None

    with torch.no_grad():
        ms_bundle.model.vision_model.attr_module.attr_linear.bias.fill_(2.0)

    res_text = predict_food(ms_bundle, img, text="poutine with brown gravy")
    res_img_only = predict_food(ms_bundle, img, text="poutine", force_drop_text=True)
    assert len(res_text.visual_attributes) == 5
    assert len(res_img_only.visual_attributes) == 5
    assert all(prob > 0.25 for _, prob in res_text.visual_attributes)
    assert isinstance(inf_mod.discover_model_runs(tmp_path, tmp_path), list)


def test_predict_food_scans_spatial_crops_for_a_plus_b_accompaniments():
    import torch.nn as nn
    from src.config import MultimodalExperimentConfig
    from src.inference import LoadedModelBundle, predict_food

    class _SpatialDummyVision(nn.Module):
        def extract_features_with_details(self, pixel_values: torch.Tensor):
            # Bright red-dominant region -> milanesa (idx 0); bright green/yellow-dominant -> french_fries (idx 1)
            feats = torch.zeros((pixel_values.size(0), 4), dtype=torch.float32)
            for idx in range(pixel_values.size(0)):
                r_mean = pixel_values[idx, 0].mean()
                g_mean = pixel_values[idx, 1].mean()
                if g_mean > r_mean + 0.15:
                    feats[idx, 1] = 8.0
                else:
                    feats[idx, 0] = 8.0
            return feats, None

        def head(self, feats: torch.Tensor) -> torch.Tensor:
            return feats

        def forward(self, *args, **kwargs):
            raise AssertionError("vision_model.forward must not be called")

    class _SpatialDummyGMU(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_model = _SpatialDummyVision()

        def forward(self, pixel_values, input_ids=None, attention_mask=None, return_details=True, drop_text=False):
            return {
                "logits": torch.tensor([[6.0, 2.0, -5.0, -5.0]]),
                "gate_weights": torch.full((1, 4), 0.35),
                "vision_logits": torch.tensor([[6.0, 2.0, -5.0, -5.0]]),
                "text_logits": None,
                "vision_features": torch.tensor([[6.0, 2.0, -5.0, -5.0]]),
                "text_features": None,
            }

    cfg = MultimodalExperimentConfig(
        exp_id="exp5_gmu_fusion",
        description="spatial scan test",
        modality="fusion",
        fusion_type="gmu",
        num_classes=4,
        image_size=64,
        aux_loss_weight=0.0,
    )
    bundle = LoadedModelBundle(
        run_id="spatial_test",
        cfg=cfg,
        model=_SpatialDummyGMU(),
        tokenizer=DummyTokenizer(),
        device=torch.device("cpu"),
        label_names=("milanesa", "french_fries", "poutine", "hot_dog"),
        has_vision_head=True,
        has_text_head=False,
    )

    # Composite photo: left half warm breaded brown/red tone, right half bright yellow-green fries tone
    composite = Image.new("RGB", (128, 96), (220, 60, 40))
    right_half = Image.new("RGB", (64, 96), (60, 225, 40))
    composite.paste(right_half, (64, 0))

    res = predict_food(bundle, composite, text="", detect_accompaniments=True)
    assert res.plate_composition is not None
    assert res.plate_composition["is_composed"] is True
    assert res.plate_composition["composed_slugs"] == ["milanesa", "french_fries"]
    assert res.plate_composition["display_es"] == "Milanesa + Papas fritas"


def test_scan_plate_regions_uses_calibrated_gmu_logits_over_flat_aux_head():
    import torch.nn as nn
    from src.config import MultimodalExperimentConfig
    from src.inference import LoadedModelBundle, predict_food
    from src.models.fusion import MultimodalFusionClassifier
    from src.models.text import TextLoRAClassifier

    class _ColorFeatureVision(nn.Module):
        out_dim = 4

        def extract_features_with_details(self, pixel_values: torch.Tensor):
            # Left (high R) -> idx 0 (hamburger); Right (high G) -> idx 1 (french_fries); full -> slight idx 0
            feats = torch.zeros((pixel_values.size(0), 4), dtype=torch.float32)
            for idx in range(pixel_values.size(0)):
                r_mean = pixel_values[idx, 0].mean()
                g_mean = pixel_values[idx, 1].mean()
                diff = g_mean - r_mean
                if diff > 0.25:
                    feats[idx, 1] = 10.0
                elif diff < -0.25:
                    feats[idx, 0] = 10.0
                else:
                    feats[idx, 0] = 4.0
                    feats[idx, 1] = 2.0
            return feats, None

        def extract_features(self, pixel_values: torch.Tensor) -> torch.Tensor:
            return self.extract_features_with_details(pixel_values)[0]

        def forward(self, *args, **kwargs):
            raise AssertionError("vision_model.forward must not be called")

    vis = _ColorFeatureVision()
    txt = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=4,
        lora_alpha=8,
        num_classes=4,
        encoder=DummyTransformerEncoder(vocab_size=128, hidden_size=8),
    )
    txt.forward = lambda *a, **k: (_ for _ in ()).throw(AssertionError("text_model.forward must not be called"))  # type: ignore[method-assign]

    gmu = MultimodalFusionClassifier(
        vision_model=vis,  # type: ignore[arg-type]
        text_model=txt,
        fusion_type="gmu",
        num_classes=4,
        proj_dim=4,
        freeze_backbones=False,
        modality_dropout=0.0,
        dropout=0.0,
    )
    with torch.no_grad():
        # Deliberately flatten vision_aux_head so relying on it would fail region detection
        gmu.vision_aux_head.weight.zero_()
        gmu.vision_aux_head.bias.zero_()

        gmu.vision_proj[0].weight.copy_(torch.eye(4))
        gmu.vision_proj[0].bias.zero_()
        gmu.vision_proj[1].weight.fill_(1.0)
        gmu.vision_proj[1].bias.zero_()

        gmu.gmu_gate.weight.zero_()
        gmu.gmu_gate.bias.fill_(-10.0)  # gate -> 0 (pure vision branch h_v)
        gmu.gmu_vision.weight.copy_(torch.eye(4) * 3.0)
        gmu.gmu_vision.bias.zero_()
        gmu.classifier[0].weight.fill_(1.0)
        gmu.classifier[0].bias.zero_()
        gmu.classifier[2].weight.copy_(torch.eye(4) * 6.0)
        gmu.classifier[2].bias.zero_()

    cfg = MultimodalExperimentConfig(
        exp_id="exp5_gmu_fusion",
        description="calibrated gmu scan",
        modality="fusion",
        fusion_type="gmu",
        num_classes=4,
        image_size=64,
        proj_dim=4,
        aux_loss_weight=0.2,
    )
    bundle = LoadedModelBundle(
        run_id="gmu_calib_test",
        cfg=cfg,
        model=gmu,
        tokenizer=DummyTokenizer(),
        device=torch.device("cpu"),
        label_names=("hamburger", "french_fries", "poutine", "hot_dog"),
        has_vision_head=False,
        has_text_head=False,
    )

    composite = Image.new("RGB", (128, 96), (235, 35, 35))
    right_half = Image.new("RGB", (64, 96), (35, 235, 35))
    composite.paste(right_half, (64, 0))

    res = predict_food(bundle, composite, text="", detect_accompaniments=True)
    assert res.plate_composition is not None
    assert res.plate_composition["composed_slugs"] == ["hamburger", "french_fries"]
    assert res.plate_composition["display_es"] == "Hamburguesa + Papas fritas"


def test_predict_food_tta_averages_original_and_mirrored_views():
    import torch.nn as nn
    from src.config import MultimodalExperimentConfig
    from src.inference import LoadedModelBundle, predict_food

    class _TTACheckModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_batch_sizes: list[int] = []

        def forward(self, pixel_values, input_ids=None, attention_mask=None, return_details=True, drop_text=False):
            bsz = int(pixel_values.size(0))
            self.seen_batch_sizes.append(bsz)
            if bsz == 2:
                # Simulate mirror-view consensus winning class 1 after averaging
                logits = torch.tensor([[3.0, 2.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0]])
                gate = torch.full((2, 4), 0.40)
            else:
                logits = torch.tensor([[3.0, 2.0, 0.0, 0.0]])
                gate = torch.full((1, 4), 0.40)
            return {
                "logits": logits,
                "gate_weights": gate,
                "vision_logits": logits,
                "text_logits": None,
            }

    model = _TTACheckModel()
    cfg = MultimodalExperimentConfig(
        exp_id="exp5_gmu_fusion",
        description="tta",
        modality="fusion",
        fusion_type="gmu",
        num_classes=4,
        image_size=64,
        aux_loss_weight=0.2,
    )
    bundle = LoadedModelBundle(
        run_id="tta_test",
        cfg=cfg,
        model=model,
        tokenizer=DummyTokenizer(),
        device=torch.device("cpu"),
        label_names=("fish_and_chips", "milanesa", "pizza", "ramen"),
        has_vision_head=False,
        has_text_head=False,
    )
    img = Image.new("RGB", (64, 64), (180, 120, 70))
    res_tta = predict_food(bundle, img, text="", detect_accompaniments=False, use_tta=True)
    res_single = predict_food(bundle, img, text="", detect_accompaniments=False, use_tta=False)
    assert model.seen_batch_sizes == [2, 1]
    assert res_tta.top5[0][0] == "milanesa"
    assert res_single.top5[0][0] == "fish_and_chips"


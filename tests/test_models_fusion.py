from __future__ import annotations

import pytest
import torch

from tests.test_models_unimodal import DummyTransformerEncoder


def _build_unimodals():
    from src.models.text import TextLoRAClassifier
    from src.models.vision import VisionBackboneClassifier

    vis = VisionBackboneClassifier(
        backbone_name="efficientnet_b0",
        transfer_mode="finetune_top",
        num_classes=101,
        pretrained=False,
    )
    txt = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=4,
        lora_alpha=8,
        num_classes=101,
        encoder=DummyTransformerEncoder(vocab_size=128, hidden_size=32),
    )
    return vis, txt


@pytest.mark.parametrize("fusion_type", ["late_fusion", "concat_mlp", "gmu"])
def test_fusion_forward_shapes_and_backbone_freezing(fusion_type: str):
    from src.models.fusion import MultimodalFusionClassifier

    vis, txt = _build_unimodals()
    model = MultimodalFusionClassifier(
        vision_model=vis,
        text_model=txt,
        fusion_type=fusion_type,
        num_classes=101,
        proj_dim=64,
        freeze_backbones=True,
        modality_dropout=0.0,
    )
    for p in model.vision_model.parameters():
        assert not p.requires_grad
    for p in model.text_model.parameters():
        assert not p.requires_grad
    assert any(p.requires_grad for p in model.parameters())

    pixels = torch.randn(2, 3, 224, 224)
    input_ids = torch.tensor([[1, 4, 8, 2], [1, 7, 0, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])

    logits = model(pixels, input_ids, attention_mask)
    assert logits.shape == (2, 101)


def test_gmu_fusion_returns_valid_logits_and_gate_weights():
    from src.models.fusion import MultimodalFusionClassifier

    vis, txt = _build_unimodals()
    model = MultimodalFusionClassifier(
        vision_model=vis,
        text_model=txt,
        fusion_type="gmu",
        num_classes=101,
        proj_dim=64,
        freeze_backbones=True,
        modality_dropout=0.0,
    )
    model.eval()
    pixels = torch.randn(3, 3, 224, 224)
    input_ids = torch.tensor([[1, 4, 8, 2], [1, 7, 9, 2], [1, 3, 2, 0]])
    attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 0]])

    details = model(pixels, input_ids, attention_mask, return_details=True)
    assert details["logits"].shape == (3, 101)
    gate = details["gate_weights"]
    assert gate.shape == (3, 64)
    assert (gate >= 0.0).all() and (gate <= 1.0).all()


def test_modality_dropout_is_deterministic_in_eval():
    from src.models.fusion import MultimodalFusionClassifier

    vis, txt = _build_unimodals()
    model = MultimodalFusionClassifier(
        vision_model=vis,
        text_model=txt,
        fusion_type="concat_mlp",
        num_classes=101,
        proj_dim=64,
        freeze_backbones=True,
        modality_dropout=0.5,
    )
    model.eval()
    pixels = torch.randn(2, 3, 224, 224)
    input_ids = torch.tensor([[1, 4, 8, 2], [1, 7, 9, 2]])
    attention_mask = torch.tensor([[1, 1, 1, 1], [1, 1, 1, 1]])

    with torch.no_grad():
        out1 = model(pixels, input_ids, attention_mask)
        out2 = model(pixels, input_ids, attention_mask)
    assert torch.allclose(out1, out2)


def test_partial_state_dict_transplants_expanded_heads_and_rejects_lora_mismatch(tmp_path):
    from src.config import MultimodalExperimentConfig
    from src.models import _load_partial_state_dict, build_model
    from src.models.fusion import MultimodalFusionClassifier
    from src.models.text import TextLoRAClassifier
    from src.models.vision import VisionBackboneClassifier

    # 1. Vision 4-class -> 6-class calibrated head transplant
    old_vis = VisionBackboneClassifier(
        backbone_name="efficientnet_b0",
        transfer_mode="finetune_top",
        num_classes=4,
        pretrained=False,
    )
    with torch.no_grad():
        old_vis.head[1].bias.copy_(torch.tensor([-4.0, -3.0, -2.0, -1.0]))
        old_vis_w = old_vis.head[1].weight.detach().clone()
    old_vis_mean_norm = old_vis_w.norm(dim=1).mean()
    vis_ckpt = tmp_path / "vis_4.pt"
    torch.save({"state_dict": old_vis.state_dict()}, vis_ckpt)

    new_vis = VisionBackboneClassifier(
        backbone_name="efficientnet_b0",
        transfer_mode="finetune_top",
        num_classes=6,
        pretrained=False,
    )
    _load_partial_state_dict(new_vis, vis_ckpt)
    assert torch.allclose(new_vis.head[1].weight[:4], old_vis_w)
    assert torch.allclose(new_vis.head[1].bias[:4], torch.tensor([-4.0, -3.0, -2.0, -1.0]))
    assert torch.allclose(new_vis.head[1].bias[4:], torch.full((2,), -2.5))
    assert torch.allclose(
        new_vis.head[1].weight[4:].norm(dim=1),
        torch.full((2,), float(old_vis_mean_norm)),
        atol=1e-5,
    )

    # 2. Fusion GMU 4-class -> 6-class via build_model(..., fusion_ckpt_path=...)
    old_txt_r4 = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=4,
        lora_alpha=8,
        num_classes=4,
        encoder=DummyTransformerEncoder(vocab_size=128, hidden_size=32),
    )
    old_gmu = MultimodalFusionClassifier(
        vision_model=old_vis,
        text_model=old_txt_r4,
        fusion_type="gmu",
        num_classes=4,
        proj_dim=32,
        freeze_backbones=True,
    )
    with torch.no_grad():
        old_gmu.classifier[2].bias.copy_(torch.tensor([-4.0, -3.0, -2.0, -1.0]))
        old_gmu.vision_aux_head.bias.copy_(torch.tensor([-4.0, -3.0, -2.0, -1.0]))
        old_gmu_w = old_gmu.classifier[2].weight.detach().clone()
    old_gmu_mean_norm = old_gmu_w.norm(dim=1).mean()
    gmu_ckpt = tmp_path / "gmu_4.pt"
    torch.save({"state_dict": old_gmu.state_dict()}, gmu_ckpt)

    cfg_gmu_6 = MultimodalExperimentConfig(
        exp_id="exp5_gmu_fusion",
        description="GMU 6",
        modality="fusion",
        vision_backbone="efficientnet_b0",
        text_backbone="dummy",
        fusion_type="gmu",
        num_classes=6,
        proj_dim=32,
        lora_r=4,
        lora_alpha=8,
        freeze_backbones=True,
    )
    new_gmu = build_model(
        cfg_gmu_6,
        pretrained=False,
        encoder=DummyTransformerEncoder(vocab_size=128, hidden_size=32),
        fusion_ckpt_path=gmu_ckpt,
    )
    assert torch.allclose(new_gmu.classifier[2].weight[:4], old_gmu_w)
    assert torch.allclose(new_gmu.classifier[2].bias[4:], torch.full((2,), -2.5))
    assert torch.allclose(new_gmu.vision_aux_head.bias[4:], torch.full((2,), -2.5))
    assert torch.allclose(
        new_gmu.classifier[2].weight[4:].norm(dim=1),
        torch.full((2,), float(old_gmu_mean_norm)),
        atol=1e-5,
    )

    # 3. Late-fusion logit_bias 4-class -> 6-class
    old_late = MultimodalFusionClassifier(
        vision_model=old_vis,
        text_model=old_txt_r4,
        fusion_type="late_fusion",
        num_classes=4,
        freeze_backbones=True,
    )
    with torch.no_grad():
        old_late.logit_bias.copy_(torch.tensor([-4.0, -3.0, -2.0, -1.0]))
    late_ckpt = tmp_path / "late_4.pt"
    torch.save({"state_dict": old_late.state_dict()}, late_ckpt)
    new_late = MultimodalFusionClassifier(
        vision_model=new_vis,
        text_model=TextLoRAClassifier(
            backbone_name="dummy",
            lora_r=4,
            lora_alpha=8,
            num_classes=6,
            encoder=DummyTransformerEncoder(vocab_size=128, hidden_size=32),
        ),
        fusion_type="late_fusion",
        num_classes=6,
        freeze_backbones=True,
    )
    _load_partial_state_dict(new_late, late_ckpt)
    assert torch.allclose(new_late.logit_bias[:4], torch.tensor([-4.0, -3.0, -2.0, -1.0]))
    assert torch.allclose(new_late.logit_bias[4:], torch.full((2,), -2.5))

    # 4. LoRA rank mismatch (r=8 -> r=16) raises ValueError mentioning "lora"
    txt_r8 = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=8,
        lora_alpha=16,
        num_classes=4,
        encoder=DummyTransformerEncoder(vocab_size=128, hidden_size=32),
    )
    txt_r8_ckpt = tmp_path / "txt_r8.pt"
    torch.save({"state_dict": txt_r8.state_dict()}, txt_r8_ckpt)

    txt_r16 = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=16,
        lora_alpha=32,
        num_classes=6,
        encoder=DummyTransformerEncoder(vocab_size=128, hidden_size=32),
    )
    with pytest.raises(ValueError, match="lora"):
        _load_partial_state_dict(txt_r16, txt_r8_ckpt)


def test_nlp_config_defaults_and_preset_overrides():
    from src.config import GLOBAL_CONFIG, MultimodalExperimentConfig, get_ablation_presets

    assert GLOBAL_CONFIG["max_len"] == 160
    default_cfg = MultimodalExperimentConfig(exp_id="exp2_text_only", description="NLP", modality="text")
    assert default_cfg.max_len == 160
    assert default_cfg.lora_r == 16
    assert default_cfg.lora_alpha == 32

    presets = get_ablation_presets()
    assert presets["exp2_text_only"].max_len == 160
    assert presets["exp2_text_only"].lora_r == 16
    assert presets["exp2_text_only"].lora_alpha == 32

    custom_presets = get_ablation_presets(max_len=192, lora_r=8, lora_alpha=16)
    assert custom_presets["exp2_text_only"].max_len == 192
    assert custom_presets["exp2_text_only"].lora_r == 8
    assert custom_presets["exp2_text_only"].lora_alpha == 16
    assert custom_presets["exp5_gmu_fusion"].lora_r == 8
    assert custom_presets["exp5_gmu_fusion"].lora_alpha == 16


def test_is_expandable_head_key_guards_ndim_and_lora():
    from src.models import _is_expandable_head_key

    assert _is_expandable_head_key("head.weight", torch.tensor(1.0), torch.tensor(1.0)) is False
    assert _is_expandable_head_key("head.weight", torch.randn(4, 8, 1), torch.randn(6, 8, 1)) is False
    assert _is_expandable_head_key("head.weight", torch.randn(4, 8), torch.randn(6)) is False
    assert _is_expandable_head_key("head.lora_A.weight", torch.randn(4, 32), torch.randn(6, 32)) is False
    assert _is_expandable_head_key("attr_module.attr_linear.weight", torch.randn(32, 768), torch.randn(40, 768)) is False
    assert _is_expandable_head_key("classifier.weight", torch.randn(4, 32), torch.randn(6, 32)) is True


def test_warm_start_legacy_vision_into_multiscale_and_drop_text_fusion(tmp_path):
    from src.config import MultimodalExperimentConfig, get_ablation_presets
    from src.models import _load_partial_state_dict
    from src.models.fusion import MultimodalFusionClassifier
    from src.models.text import TextLoRAClassifier
    from src.models.vision import VisionBackboneClassifier

    presets = get_ablation_presets()
    assert presets["exp1_vision_only"].vision_arch == "multiscale_attn"
    assert presets["exp1_vision_only"].transfer_mode == "finetune_textures"
    assert presets["exp1_vision_only"].image_size == 288
    assert presets["exp1_vision_only"].num_attributes == 32
    assert presets["exp1_vision_only"].attr_loss_weight == pytest.approx(0.15)
    assert presets["exp1_vision_only"].backbone_lr_mult == pytest.approx(0.2)

    legacy_presets = get_ablation_presets(vision_arch="legacy", image_size=224)
    assert legacy_presets["exp1_vision_only"].vision_arch == "legacy"
    assert legacy_presets["exp1_vision_only"].transfer_mode == "finetune_top"
    assert legacy_presets["exp1_vision_only"].num_attributes == 0
    assert legacy_presets["exp1_vision_only"].attr_loss_weight == 0.0

    # Warm-start a multiscale + attribute model from a legacy 4-class checkpoint
    legacy_vis = VisionBackboneClassifier(
        backbone_name="efficientnet_b0",
        transfer_mode="finetune_top",
        num_classes=4,
        pretrained=False,
        vision_arch="legacy",
        num_attributes=0,
    )
    with torch.no_grad():
        legacy_vis.head[1].bias.copy_(torch.tensor([-2.0, -1.0, 0.0, 1.0]))
    ckpt_p = tmp_path / "legacy_vis.pt"
    torch.save({"state_dict": legacy_vis.state_dict()}, ckpt_p)

    ms_vis = VisionBackboneClassifier(
        backbone_name="efficientnet_b0",
        transfer_mode="finetune_textures",
        num_classes=6,
        pretrained=False,
        vision_arch="multiscale_attn",
        num_attributes=32,
    )
    _load_partial_state_dict(ms_vis, ckpt_p)
    assert torch.allclose(ms_vis.head[1].bias[:4], torch.tensor([-2.0, -1.0, 0.0, 1.0]))
    assert torch.allclose(ms_vis.head[1].bias[4:], torch.full((2,), -0.5))

    txt = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=4,
        lora_alpha=8,
        num_classes=6,
        encoder=DummyTransformerEncoder(vocab_size=128, hidden_size=32),
    )
    txt_calls = {"n": 0}
    orig_extract = txt.extract_features

    def _counting_extract(*args, **kwargs):
        txt_calls["n"] += 1
        return orig_extract(*args, **kwargs)

    txt.extract_features = _counting_extract  # type: ignore[method-assign]
    gmu = MultimodalFusionClassifier(
        vision_model=ms_vis,
        text_model=txt,
        fusion_type="gmu",
        num_classes=6,
        proj_dim=32,
        freeze_backbones=False,
    )
    gmu.eval()
    pixels = torch.randn(2, 3, 288, 288)
    details = gmu(pixels, input_ids=None, attention_mask=None, return_details=True, drop_text=True)
    assert txt_calls["n"] == 0
    assert details["logits"].shape == (2, 6)
    assert details["vision_attr_logits"].shape == (2, 32)
    assert details["text_logits"] is None
    assert details["text_features"] is None
    assert MultimodalExperimentConfig(exp_id="x", description="x", modality="vision").vision_arch == "legacy"


def test_nlp_pro_and_gmu_stability_preset_and_fusion_details():
    from src.config import GLOBAL_CONFIG, get_ablation_presets
    from src.models.fusion import MultimodalFusionClassifier
    from src.models.text import TextLoRAClassifier
    from src.models.vision import VisionBackboneClassifier
    from src.visual_attributes import NUM_VISUAL_ATTRIBUTES

    assert GLOBAL_CONFIG["text_backbone"] == "microsoft/mdeberta-v3-base"
    assert GLOBAL_CONFIG["text_arch"] == "multilingual_pro"
    presets = get_ablation_presets(freeze_backbones=False)
    assert presets["exp2_text_only"].text_arch == "multilingual_pro"
    assert presets["exp2_text_only"].num_attributes == NUM_VISUAL_ATTRIBUTES
    assert presets["exp2_text_only"].text_attr_loss_weight == pytest.approx(0.15)
    assert presets["exp2_text_only"].text_word_dropout == pytest.approx(0.12)
    assert presets["exp5_gmu_fusion"].modality_dropout == pytest.approx(0.15)
    assert presets["exp5_gmu_fusion"].backbone_lr_mult == pytest.approx(0.10)
    assert presets["exp5_gmu_fusion"].freeze_backbones_warmup_epochs == 1
    assert presets["exp5_gmu_fusion"].cross_modal_align_weight == pytest.approx(0.0)
    assert presets["exp5_gmu_fusion"].lr == pytest.approx(2e-4)
    assert presets["exp5_gmu_fusion"].use_stage1_shortcut is True
    assert presets["exp1_vision_only"].weight_decay == pytest.approx(0.02)
    assert presets["exp1_vision_only"].vision_mixup_prob == pytest.approx(0.4)

    vis = VisionBackboneClassifier(
        backbone_name="efficientnet_b0",
        transfer_mode="finetune_top",
        num_classes=4,
        pretrained=False,
        vision_arch="multiscale_attn",
        num_attributes=NUM_VISUAL_ATTRIBUTES,
    )
    txt = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=4,
        lora_alpha=8,
        num_classes=4,
        text_arch="multilingual_pro",
        num_attributes=NUM_VISUAL_ATTRIBUTES,
        encoder=DummyTransformerEncoder(vocab_size=128, hidden_size=32),
    )
    gmu = MultimodalFusionClassifier(
        vision_model=vis,
        text_model=txt,
        fusion_type="gmu",
        num_classes=4,
        proj_dim=32,
        freeze_backbones=False,
    )
    gmu.eval()
    details = gmu(
        torch.randn(2, 3, 64, 64),
        torch.tensor([[1, 5, 9, 2], [1, 7, 11, 2]]),
        torch.ones((2, 4), dtype=torch.long),
        return_details=True,
    )
    assert details["z_v"].shape == (2, 32)
    assert details["z_t"].shape == (2, 32)
    assert details["text_attr_logits"].shape == (2, NUM_VISUAL_ATTRIBUTES)
    assert details["vision_attr_logits"].shape == (2, NUM_VISUAL_ATTRIBUTES)


def test_gmu_stage1_shortcut_preserves_head_guidance_without_calling_forward():
    from src.config import MultimodalExperimentConfig
    from src.models import build_model
    from src.models.fusion import MultimodalFusionClassifier
    from src.models.text import TextLoRAClassifier
    from src.models.vision import VisionBackboneClassifier

    vis = VisionBackboneClassifier(
        backbone_name="efficientnet_b0",
        transfer_mode="finetune_top",
        num_classes=4,
        pretrained=False,
    )
    txt = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=4,
        lora_alpha=8,
        num_classes=4,
        encoder=DummyTransformerEncoder(vocab_size=128, hidden_size=32),
    )
    vis.forward = lambda *a, **k: (_ for _ in ()).throw(AssertionError("vision_model.forward must not be called"))  # type: ignore[method-assign]
    txt.forward = lambda *a, **k: (_ for _ in ()).throw(AssertionError("text_model.forward must not be called"))  # type: ignore[method-assign]

    gmu = MultimodalFusionClassifier(
        vision_model=vis,
        text_model=txt,
        fusion_type="gmu",
        num_classes=4,
        proj_dim=32,
        freeze_backbones=False,
        use_stage1_shortcut=True,
    )
    assert hasattr(gmu, "stage1_vis_scale")
    assert hasattr(gmu, "stage1_txt_scale")
    with torch.no_grad():
        gmu.classifier[2].weight.zero_()
        gmu.classifier[2].bias.zero_()
        txt.head[1].weight.zero_()
        txt.head[1].bias.copy_(torch.tensor([0.0, 0.0, 6.0, 0.0]))
        vis.head[1].weight.zero_()
        vis.head[1].bias.copy_(torch.tensor([6.0, 0.0, 0.0, 0.0]))
        gmu.gmu_gate.weight.zero_()
        gmu.gmu_gate.bias.fill_(4.0)  # strong text gate

    gmu.eval()
    px = torch.randn(1, 3, 64, 64)
    ids = torch.tensor([[1, 5, 9, 2]])
    mask = torch.ones((1, 4), dtype=torch.long)

    mm_logits = gmu(px, ids, mask)
    assert mm_logits.argmax(dim=-1).item() == 2

    img_only_logits = gmu(px, None, None, drop_text=True)
    assert img_only_logits.argmax(dim=-1).item() == 0

    legacy_cfg = MultimodalExperimentConfig(
        exp_id="exp5_gmu_fusion",
        description="legacy",
        modality="fusion",
        vision_backbone="efficientnet_b0",
        text_backbone="dummy",
        fusion_type="gmu",
        num_classes=4,
    )
    del legacy_cfg.__dict__["use_stage1_shortcut"]
    built = build_model(
        legacy_cfg,
        pretrained=False,
        encoder=DummyTransformerEncoder(vocab_size=128, hidden_size=32),
    )
    assert built.use_stage1_shortcut is False


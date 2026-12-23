from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn


class DummyEncoderConfig:
    hidden_size = 32


class DummyTransformerEncoder(nn.Module):
    """Lightweight offline encoder mimicking DeBERTa-v3 attention projections & output."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 32) -> None:
        super().__init__()
        self.config = DummyEncoderConfig()
        self.config.hidden_size = hidden_size
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.query_proj = nn.Linear(hidden_size, hidden_size)
        self.value_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        x = self.emb(input_ids)
        q = self.query_proj(x)
        v = self.value_proj(x)
        h = torch.tanh(self.out_proj(q + v))
        return SimpleNamespace(last_hidden_state=h)


@pytest.mark.parametrize("backbone_name", ["convnext_tiny", "efficientnet_b0"])
def test_vision_backbone_extract_features_and_forward_shapes(backbone_name: str):
    from src.models.vision import VisionBackboneClassifier

    model = VisionBackboneClassifier(
        backbone_name=backbone_name,
        transfer_mode="finetune_top",
        num_classes=101,
        pretrained=False,
    )
    x = torch.randn(2, 3, 224, 224)
    feats = model.extract_features(x)
    logits = model(x)
    assert feats.shape == (2, model.out_dim)
    assert logits.shape == (2, 101)
    assert any(p.requires_grad for p in model.feature_extractor.parameters())
    assert any(not p.requires_grad for p in model.feature_extractor.parameters())


def test_text_masked_mean_pooling_ignores_padding_in_bf16():
    from src.models.text import TextLoRAClassifier

    dummy_enc = DummyTransformerEncoder(vocab_size=128, hidden_size=32)
    model = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=4,
        lora_alpha=8,
        num_classes=101,
        encoder=dummy_enc,
    )
    model.eval()

    input_ids_short = torch.tensor([[1, 5, 8, 2]])
    mask_short = torch.tensor([[1, 1, 1, 1]])

    input_ids_padded = torch.tensor([[1, 5, 8, 2, 99, 77, 55]])
    mask_padded = torch.tensor([[1, 1, 1, 1, 0, 0, 0]])

    with torch.no_grad(), torch.amp.autocast("cpu", dtype=torch.bfloat16):
        feat_short = model.extract_features(input_ids_short, mask_short)
        feat_padded = model.extract_features(input_ids_padded, mask_padded)
        logits = model(input_ids_padded, mask_padded)

    assert feat_short.shape == (1, 32)
    assert logits.shape == (1, 101)
    assert torch.isfinite(feat_padded).all()
    assert torch.allclose(feat_short.float(), feat_padded.float(), atol=1e-2)


@pytest.mark.parametrize("backbone_name", ["convnext_tiny", "efficientnet_b0"])
def test_vision_multiscale_attn_and_compositional_attributes_bf16_and_grad(backbone_name: str):
    from src.models.vision import VisionBackboneClassifier
    from src.visual_attributes import NUM_VISUAL_ATTRIBUTES

    model = VisionBackboneClassifier(
        backbone_name=backbone_name,
        transfer_mode="finetune_textures",
        num_classes=8,
        pretrained=False,
        vision_arch="multiscale_attn",
        num_attributes=NUM_VISUAL_ATTRIBUTES,
    )
    assert model.spatial_head is not None
    assert model.attr_module is not None

    # Early stem remains frozen while texture stage (features[-4]) and heads are trainable
    stem_params = list(model.feature_extractor[0][0].parameters())
    assert stem_params and all(not p.requires_grad for p in stem_params)
    texture_params = list(model.feature_extractor[0][-4].parameters())
    assert texture_params and all(p.requires_grad for p in texture_params)
    assert all(p.requires_grad for p in model.spatial_head.parameters())
    assert all(p.requires_grad for p in model.attr_module.parameters())

    x = torch.randn(2, 3, 288, 288)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        details = model(x, return_details=True)

    assert details["logits"].shape == (2, 8)
    assert details["features"].shape == (2, model.out_dim)
    assert details["attr_logits"].shape == (2, NUM_VISUAL_ATTRIBUTES)
    assert torch.isfinite(details["logits"]).all()
    assert torch.isfinite(details["attr_logits"]).all()

    loss = details["logits"].float().sum() + details["attr_logits"].float().sum()
    loss.backward()
    assert model.spatial_head.res_scale.grad is not None
    assert model.attr_module.res_scale.grad is not None
    assert model.head[1].weight.grad is not None


def test_text_multilingual_pro_attentive_pool_multisample_and_attrs(tmp_path):
    from src.models import _load_partial_state_dict
    from src.models.text import TextLoRAClassifier, _infer_lora_target_modules
    from src.visual_attributes import NUM_VISUAL_ATTRIBUTES

    dummy_enc = DummyTransformerEncoder(vocab_size=256, hidden_size=32)
    targets_legacy = _infer_lora_target_modules(dummy_enc, extended_qkvo=False)
    targets_pro = _infer_lora_target_modules(dummy_enc, extended_qkvo=True)
    assert targets_legacy == ["query_proj", "value_proj"]
    assert "query_proj" in targets_pro and "value_proj" in targets_pro

    model = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=4,
        lora_alpha=8,
        num_classes=5,
        text_arch="multilingual_pro",
        num_attributes=NUM_VISUAL_ATTRIBUTES,
        encoder=dummy_enc,
    )
    assert model.pooler is not None
    assert model.attr_module is not None
    assert hasattr(model.head, "linear")

    ids = torch.tensor([[1, 7, 19, 25, 2, 0], [1, 14, 9, 2, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]])
    model.train()
    details = model(ids, mask, return_details=True)
    assert details["logits"].shape == (2, 5)
    assert details["features"].shape == (2, 32)
    assert details["attr_logits"].shape == (2, NUM_VISUAL_ATTRIBUTES)

    loss = details["logits"].float().sum() + details["attr_logits"].float().sum()
    loss.backward()
    assert model.pooler.attn_score.weight.grad is not None
    assert model.head.linear.weight.grad is not None
    assert model.attr_module.weight.grad is not None

    # Head-expansion checkpoint load compatibility (5 classes -> 8 classes)
    ckpt_p = tmp_path / "txt_pro_5.pt"
    torch.save({"state_dict": model.state_dict()}, ckpt_p)
    expanded = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=4,
        lora_alpha=8,
        num_classes=8,
        text_arch="multilingual_pro",
        num_attributes=NUM_VISUAL_ATTRIBUTES,
        encoder=DummyTransformerEncoder(vocab_size=256, hidden_size=32),
    )
    _load_partial_state_dict(expanded, ckpt_p)
    assert torch.allclose(expanded.head.linear.weight[:5], model.head.linear.weight.detach())


def test_text_gradient_checkpointing_and_legacy_config_default():
    from src.config import get_ablation_presets, get_config_attr
    from src.models import build_model
    from src.models.text import TextLoRAClassifier
    from src.visual_attributes import NUM_VISUAL_ATTRIBUTES

    dummy_enc = DummyTransformerEncoder(vocab_size=128, hidden_size=32)
    model_gc = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=4,
        lora_alpha=8,
        num_classes=6,
        text_arch="multilingual_pro",
        num_attributes=NUM_VISUAL_ATTRIBUTES,
        encoder=dummy_enc,
        gradient_checkpointing=True,
    )
    assert model_gc.gradient_checkpointing is True

    # Simulate legacy unpickled config lacking `gradient_checkpointing`
    class LegacyConfig:
        pass

    assert get_config_attr(LegacyConfig(), "gradient_checkpointing", False, legacy_unpickled_default=False) is False
    presets = get_ablation_presets(num_classes=150)
    assert presets["exp5_gmu_fusion"].gradient_checkpointing is True
    assert presets["exp2_text_only"].gradient_checkpointing is True
    assert callable(build_model)


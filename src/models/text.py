from __future__ import annotations

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModel

TEXT_ARCHS: tuple[str, ...] = ("legacy", "multilingual_pro")


def _infer_lora_target_modules(
    encoder: nn.Module,
    *,
    extended_qkvo: bool = False,
) -> list[str]:
    """Select attention linear leaf names matching DeBERTa-v3/mDeBERTa or common backbones."""
    linear_leaf_names = {
        name.split(".")[-1]
        for name, module in encoder.named_modules()
        if isinstance(module, nn.Linear)
    }
    candidate_groups = (
        (
            # Note: "dense" matches attention.output.dense + FFN intermediate/output.dense on DeBERTa;
            # preserved intentionally to maintain exact checkpoint compatibility.
            ["query_proj", "key_proj", "value_proj", "dense"],
            ["q_proj", "k_proj", "v_proj", "o_proj"],
            ["query", "key", "value", "dense"],
            ["Wqkv"],
        )
        if extended_qkvo
        else (
            ["query_proj", "value_proj"],
            ["q_proj", "v_proj"],
            ["query", "value"],
            ["Wqkv"],
        )
    )
    for group in candidate_groups:
        if any(target in linear_leaf_names for target in group):
            return [target for target in group if target in linear_leaf_names]

    fallback = sorted(name for name in linear_leaf_names if "proj" in name or "qkv" in name.lower())
    if not fallback:
        fallback = sorted(linear_leaf_names)
    if not fallback:
        raise ValueError("Could not find any nn.Linear modules to attach LoRA adapters.")
    return fallback


def masked_mean_pool(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean-pool token hidden states in float32 while strictly zeroing padding positions."""
    if attention_mask is None:
        return last_hidden_state.mean(dim=1)

    mask = attention_mask.unsqueeze(-1).to(dtype=torch.float32)
    summed = (last_hidden_state.to(dtype=torch.float32) * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    return (summed / counts).to(dtype=last_hidden_state.dtype)


class AttentiveTextPooler(nn.Module):
    """Combines masked mean, learned token attention, and [CLS] pooling via gated residual."""

    def __init__(self, hidden_size: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.attn_score = nn.Linear(hidden_size, 1)
        self.fuse = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_size, hidden_size),
        )
        self.gate = nn.Sequential(
            nn.Linear(hidden_size * 3, hidden_size),
            nn.Sigmoid(),
        )

    def forward(
        self,
        last_hidden_state: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mean_vec = masked_mean_pool(last_hidden_state, attention_mask)
        cls_vec = last_hidden_state[:, 0, :]

        scores = self.attn_score(last_hidden_state).float().squeeze(-1)
        if attention_mask is not None:
            valid_tokens = attention_mask > 0
            has_any = valid_tokens.any(dim=-1, keepdim=True)
            scores = scores.masked_fill(~valid_tokens, -1e9)
            weights = torch.softmax(scores, dim=-1)
            weights = torch.where(has_any, weights, torch.zeros_like(weights)).unsqueeze(-1)
            cls_vec = torch.where(has_any, cls_vec, torch.zeros_like(cls_vec))
        else:
            weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        attn_vec = (last_hidden_state.float() * weights).sum(dim=1).to(dtype=last_hidden_state.dtype)

        combined = torch.cat([attn_vec, cls_vec, mean_vec], dim=-1)
        delta = self.fuse(combined)
        alpha = self.gate(combined)
        return mean_vec + alpha * delta


class MultiSampleDropoutHead(nn.Module):
    """Multi-sample dropout classification head preserving '.linear' under 'head.'."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        dropout: float = 0.2,
        num_samples: int = 5,
    ) -> None:
        super().__init__()
        self.dropouts = nn.ModuleList([nn.Dropout(p=dropout) for _ in range(max(1, int(num_samples)))])
        self.linear = nn.Linear(in_features, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if not self.training or len(self.dropouts) == 1:
            return self.linear(self.dropouts[0](features))
        logits = torch.stack([self.linear(drop(features)) for drop in self.dropouts], dim=0)
        return logits.mean(dim=0)


class TextLoRAClassifier(nn.Module):
    """Parameter-efficient transformer classifier with legacy or multilingual_pro pooling."""

    def __init__(
        self,
        backbone_name: str = "microsoft/deberta-v3-small",
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        num_classes: int = 101,
        dropout: float = 0.2,
        text_arch: str = "legacy",
        num_attributes: int = 0,
        encoder: nn.Module | None = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if text_arch not in TEXT_ARCHS:
            raise ValueError(f"Unsupported text_arch '{text_arch}'. Choose from {TEXT_ARCHS}.")
        self.backbone_name = backbone_name
        self.text_arch = text_arch
        self.num_classes = int(num_classes)
        self.num_attributes = max(0, int(num_attributes))
        self.gradient_checkpointing = bool(gradient_checkpointing)

        base_encoder = AutoModel.from_pretrained(backbone_name).float() if encoder is None else encoder
        self.out_dim = int(getattr(getattr(base_encoder, "config", None), "hidden_size", 768))

        if self.gradient_checkpointing:
            cfg_obj = getattr(base_encoder, "config", None)
            if cfg_obj is not None and hasattr(cfg_obj, "use_cache"):
                cfg_obj.use_cache = False
            if hasattr(base_encoder, "gradient_checkpointing_enable"):
                try:
                    base_encoder.gradient_checkpointing_enable(
                        gradient_checkpointing_kwargs={"use_reentrant": False}
                    )
                except TypeError:
                    base_encoder.gradient_checkpointing_enable()
            if hasattr(base_encoder, "enable_input_require_grads"):
                base_encoder.enable_input_require_grads()
            elif hasattr(base_encoder, "get_input_embeddings"):
                emb = base_encoder.get_input_embeddings()
                if emb is not None:
                    emb.register_forward_hook(lambda _mod, _inp, out: out.requires_grad_(True))

        if lora_r > 0:
            target_modules = _infer_lora_target_modules(
                base_encoder,
                extended_qkvo=(text_arch == "multilingual_pro"),
            )
            lora_cfg = LoraConfig(
                r=int(lora_r),
                lora_alpha=int(lora_alpha),
                lora_dropout=float(lora_dropout),
                bias="none",
                target_modules=target_modules,
            )
            self.encoder = get_peft_model(base_encoder, lora_cfg)
        else:
            self.encoder = base_encoder

        self.pooler = (
            AttentiveTextPooler(self.out_dim, dropout=dropout)
            if text_arch == "multilingual_pro"
            else None
        )
        self.attr_module = (
            nn.Linear(self.out_dim, self.num_attributes)
            if self.num_attributes > 0
            else None
        )
        if text_arch == "multilingual_pro":
            self.head: nn.Module = MultiSampleDropoutHead(
                in_features=self.out_dim,
                num_classes=self.num_classes,
                dropout=dropout,
                num_samples=5,
            )
        else:
            self.head = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(self.out_dim, self.num_classes),
            )

    def extract_features_with_details(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]
        features = (
            self.pooler(hidden, attention_mask)
            if self.pooler is not None
            else masked_mean_pool(hidden, attention_mask)
        )
        attr_logits = self.attr_module(features) if self.attr_module is not None else None
        return features, attr_logits

    def extract_features(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        features, _ = self.extract_features_with_details(input_ids, attention_mask)
        return features

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        features, attr_logits = self.extract_features_with_details(input_ids, attention_mask)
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

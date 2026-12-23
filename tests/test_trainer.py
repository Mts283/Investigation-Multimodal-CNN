from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

from tests.test_dataset import DummyTokenizer
from tests.test_models_unimodal import DummyTransformerEncoder


def _make_synthetic_splits(root: Path):
    from src.data_pipeline import MultimodalSplits

    rows = []
    for split in ("train", "val", "test"):
        count_per_cls = 4 if split == "train" else 2
        for label_id, label_name in enumerate(["apple_pie", "ramen", "sushi"]):
            for i in range(count_per_cls):
                rel = f"images/{split}/{label_name}/{i}.jpg"
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (32, 32), (label_id * 60 + 20, 100, 150)).save(p)
                rows.append(
                    {
                        "sample_id": f"{split}_{label_name}_{i}",
                        "split": split,
                        "label_id": label_id,
                        "label_name": label_name,
                        "image_rel_path": rel,
                        "text": f"Tasty {label_name} plate number {i}",
                    }
                )
    df = pd.DataFrame(rows)
    return MultimodalSplits(
        train_df=df[df["split"] == "train"].reset_index(drop=True),
        val_df=df[df["split"] == "val"].reset_index(drop=True),
        test_df=df[df["split"] == "test"].reset_index(drop=True),
        label_names=("apple_pie", "ramen", "sushi"),
    )


def test_trainer_runs_stage1_unimodal_and_stage2_gmu_with_checkpoints(tmp_path: Path):
    from src.config import MultimodalExperimentConfig
    from src.models.fusion import MultimodalFusionClassifier
    from src.models.text import TextLoRAClassifier
    from src.models.vision import VisionBackboneClassifier
    from src.trainer import run_experiment

    splits = _make_synthetic_splits(tmp_path)
    ckpt_dir = tmp_path / "checkpoints"
    tok = DummyTokenizer()

    vis_cfg = MultimodalExperimentConfig(
        exp_id="exp1_vision_only",
        description="Vision test",
        modality="vision",
        vision_backbone="efficientnet_b0",
        transfer_mode="finetune_top",
        num_classes=3,
        batch_size=4,
        epochs=1,
        num_workers=0,
    )
    vis_model = VisionBackboneClassifier(
        backbone_name="efficientnet_b0",
        transfer_mode="finetune_top",
        num_classes=3,
        pretrained=False,
    )
    vis_res = run_experiment(
        cfg=vis_cfg,
        splits=splits,
        data_root=tmp_path,
        tokenizer=tok,
        model=vis_model,
        device=torch.device("cpu"),
        checkpoint_dir=ckpt_dir,
        verbose=False,
    )
    assert vis_res.checkpoint_path is not None and vis_res.checkpoint_path.exists()
    assert 0.0 <= vis_res.test_top1_acc <= 1.0
    assert 0.0 <= vis_res.test_top5_acc <= 1.0

    txt_cfg = MultimodalExperimentConfig(
        exp_id="exp2_text_only",
        description="Text test",
        modality="text",
        text_backbone="dummy",
        num_classes=3,
        batch_size=4,
        epochs=1,
        num_workers=0,
    )
    txt_model = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=4,
        lora_alpha=8,
        num_classes=3,
        encoder=DummyTransformerEncoder(vocab_size=1024, hidden_size=32),
    )
    txt_res = run_experiment(
        cfg=txt_cfg,
        splits=splits,
        data_root=tmp_path,
        tokenizer=tok,
        model=txt_model,
        device=torch.device("cpu"),
        checkpoint_dir=ckpt_dir,
        verbose=False,
    )
    assert txt_res.checkpoint_path is not None and txt_res.checkpoint_path.exists()

    gmu_cfg = MultimodalExperimentConfig(
        exp_id="exp5_gmu_fusion",
        description="GMU test",
        modality="fusion",
        fusion_type="gmu",
        num_classes=3,
        proj_dim=32,
        batch_size=4,
        epochs=1,
        num_workers=0,
    )
    # Build fresh unimodal shells and load Stage-1 checkpoints via trainer or manual model
    vis_loaded = VisionBackboneClassifier(
        backbone_name="efficientnet_b0",
        transfer_mode="finetune_top",
        num_classes=3,
        pretrained=False,
    )
    vis_loaded.load_state_dict(
        torch.load(vis_res.checkpoint_path, map_location="cpu", weights_only=False)["state_dict"],
        strict=False,
    )
    txt_loaded = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=4,
        lora_alpha=8,
        num_classes=3,
        encoder=DummyTransformerEncoder(vocab_size=1024, hidden_size=32),
    )
    txt_loaded.load_state_dict(
        torch.load(txt_res.checkpoint_path, map_location="cpu", weights_only=False)["state_dict"],
        strict=False,
    )
    gmu_model = MultimodalFusionClassifier(
        vision_model=vis_loaded,
        text_model=txt_loaded,
        fusion_type="gmu",
        num_classes=3,
        proj_dim=32,
        freeze_backbones=True,
    )
    gmu_res = run_experiment(
        cfg=gmu_cfg,
        splits=splits,
        data_root=tmp_path,
        tokenizer=tok,
        model=gmu_model,
        device=torch.device("cpu"),
        checkpoint_dir=ckpt_dir,
        verbose=False,
    )
    assert gmu_res.checkpoint_path is not None and gmu_res.checkpoint_path.exists()
    assert gmu_res.gate_by_class is not None
    assert len(gmu_res.gate_by_class) == 3


def test_trainer_filters_empty_text_for_text_modality_and_saves_labels(tmp_path: Path):
    from src.config import MultimodalExperimentConfig
    from src.data_pipeline import MultimodalSplits
    from src.models.text import TextLoRAClassifier
    from src.trainer import _build_dataloader, run_experiment

    splits = _make_synthetic_splits(tmp_path)
    orig_train_len = len(splits.train_df)
    empty_row = pd.DataFrame(
        [
            {
                "sample_id": "train_empty_0",
                "split": "train",
                "label_id": 0,
                "label_name": "apple_pie",
                "image_rel_path": splits.train_df.loc[0, "image_rel_path"],
                "text": "   ",
            }
        ]
    )
    train_with_empty = pd.concat([splits.train_df, empty_row], ignore_index=True)
    modified_splits = MultimodalSplits(
        train_df=train_with_empty,
        val_df=splits.val_df,
        test_df=splits.test_df,
        label_names=splits.label_names,
    )

    tok = DummyTokenizer()
    txt_cfg = MultimodalExperimentConfig(
        exp_id="exp2_text_only",
        description="Text filter test",
        modality="text",
        text_backbone="dummy",
        num_classes=3,
        batch_size=4,
        epochs=1,
        num_workers=0,
    )
    fusion_cfg = MultimodalExperimentConfig(
        exp_id="exp5_gmu_fusion",
        description="Fusion keep empty test",
        modality="fusion",
        fusion_type="gmu",
        num_classes=3,
        batch_size=4,
        epochs=1,
        num_workers=0,
    )

    text_loader = _build_dataloader(
        modified_splits.train_df,
        tmp_path,
        tok,
        txt_cfg,
        is_train=True,
        is_cuda=False,
        split_role="train",
    )
    fusion_loader = _build_dataloader(
        modified_splits.train_df,
        tmp_path,
        tok,
        fusion_cfg,
        is_train=True,
        is_cuda=False,
        split_role="train",
    )
    assert len(text_loader.dataset) == orig_train_len
    assert len(fusion_loader.dataset) == orig_train_len + 1

    txt_model = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=4,
        lora_alpha=8,
        num_classes=3,
        encoder=DummyTransformerEncoder(vocab_size=1024, hidden_size=32),
    )
    ckpt_dir = tmp_path / "checkpoints"
    res = run_experiment(
        cfg=txt_cfg,
        splits=modified_splits,
        data_root=tmp_path,
        tokenizer=tok,
        model=txt_model,
        device=torch.device("cpu"),
        checkpoint_dir=ckpt_dir,
        verbose=False,
    )
    assert res.checkpoint_path is not None and res.checkpoint_path.exists()
    payload = torch.load(res.checkpoint_path, map_location="cpu", weights_only=False)
    assert tuple(payload["label_names"]) == ("apple_pie", "ramen", "sushi")


def test_build_dataloader_raises_when_all_text_rows_empty(tmp_path: Path):
    from src.config import MultimodalExperimentConfig
    from src.trainer import _build_dataloader

    df = pd.DataFrame(
        [
            {
                "sample_id": "empty_0",
                "split": "val",
                "label_id": 0,
                "label_name": "apple_pie",
                "image_rel_path": "images/val/apple_pie/0.jpg",
                "text": "   ",
            },
            {
                "sample_id": "empty_1",
                "split": "val",
                "label_id": 1,
                "label_name": "ramen",
                "image_rel_path": "images/val/ramen/0.jpg",
                "text": None,
            },
        ]
    )
    cfg = MultimodalExperimentConfig(
        exp_id="exp2_text_only",
        description="Empty text split test",
        modality="text",
        text_backbone="dummy",
        num_classes=2,
        batch_size=2,
        num_workers=0,
    )
    with pytest.raises(ValueError, match="No non-empty text rows remain"):
        _build_dataloader(
            df,
            tmp_path,
            DummyTokenizer(),
            cfg,
            is_train=False,
            is_cuda=False,
            split_role="val",
        )


def test_trainer_pack_recomendado_differential_lr_and_attr_loss(tmp_path: Path):
    from src.config import MultimodalExperimentConfig
    from src.data_pipeline import MultimodalSplits
    from src.models.fusion import MultimodalFusionClassifier
    from src.models.text import TextLoRAClassifier
    from src.models.vision import VisionBackboneClassifier
    from src.trainer import _build_optimizer, run_experiment
    from src.visual_attributes import NUM_VISUAL_ATTRIBUTES

    labels = ("french_fries", "poutine", "hot_dog", "completo")
    rows = []
    for split in ("train", "val", "test"):
        per_cls = 2 if split == "train" else 1
        for lid, lname in enumerate(labels):
            for idx in range(per_cls):
                rel = f"images/{split}/{lname}/{idx}.jpg"
                p = tmp_path / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 64), (40 + lid * 45, 90, 160)).save(p)
                rows.append(
                    {
                        "sample_id": f"{split}_{lname}_{idx}",
                        "split": split,
                        "label_id": lid,
                        "label_name": lname,
                        "image_rel_path": rel,
                        "text": f"sample dish {lname} {idx}",
                    }
                )
    df = pd.DataFrame(rows)
    splits = MultimodalSplits(
        train_df=df[df["split"] == "train"].reset_index(drop=True),
        val_df=df[df["split"] == "val"].reset_index(drop=True),
        test_df=df[df["split"] == "test"].reset_index(drop=True),
        label_names=labels,
    )

    vis_cfg = MultimodalExperimentConfig(
        exp_id="exp1_vision_only",
        description="Pack Recomendado Vision",
        modality="vision",
        vision_backbone="efficientnet_b0",
        vision_arch="multiscale_attn",
        transfer_mode="finetune_textures",
        num_classes=4,
        image_size=64,
        batch_size=4,
        grad_accum_steps=1,
        lr=3e-4,
        backbone_lr_mult=0.2,
        num_attributes=NUM_VISUAL_ATTRIBUTES,
        attr_loss_weight=0.15,
        epochs=1,
        num_workers=0,
    )
    vis_model = VisionBackboneClassifier(
        backbone_name="efficientnet_b0",
        transfer_mode="finetune_textures",
        num_classes=4,
        pretrained=False,
        vision_arch="multiscale_attn",
        num_attributes=NUM_VISUAL_ATTRIBUTES,
    )
    opt, _ = _build_optimizer(vis_model, vis_cfg, is_cuda=False)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["lr"] == pytest.approx(3e-4 * 0.2)
    assert opt.param_groups[1]["lr"] == pytest.approx(3e-4)

    ckpt_dir = tmp_path / "checkpoints"
    vis_res = run_experiment(
        cfg=vis_cfg,
        splits=splits,
        data_root=tmp_path,
        tokenizer=DummyTokenizer(),
        model=vis_model,
        device=torch.device("cpu"),
        checkpoint_dir=ckpt_dir,
        verbose=False,
    )
    assert vis_res.checkpoint_path is not None and vis_res.checkpoint_path.exists()

    # Joint-finetuned GMU fusion also uses differential LR + attr_loss cleanly
    gmu_cfg = MultimodalExperimentConfig(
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
        proj_dim=32,
        batch_size=4,
        grad_accum_steps=1,
        lr=1e-4,
        backbone_lr_mult=0.2,
        freeze_backbones=False,
        aux_loss_weight=0.2,
        num_attributes=NUM_VISUAL_ATTRIBUTES,
        attr_loss_weight=0.15,
        epochs=1,
        num_workers=0,
    )
    txt_model = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=4,
        lora_alpha=8,
        num_classes=4,
        encoder=DummyTransformerEncoder(vocab_size=1024, hidden_size=32),
    )
    gmu_model = MultimodalFusionClassifier(
        vision_model=vis_model,
        text_model=txt_model,
        fusion_type="gmu",
        num_classes=4,
        proj_dim=32,
        freeze_backbones=False,
    )
    gmu_res = run_experiment(
        cfg=gmu_cfg,
        splits=splits,
        data_root=tmp_path,
        tokenizer=DummyTokenizer(),
        model=gmu_model,
        device=torch.device("cpu"),
        checkpoint_dir=ckpt_dir,
        verbose=False,
    )
    assert gmu_res.checkpoint_path is not None and gmu_res.checkpoint_path.exists()
    assert gmu_res.gate_by_class is not None
    assert len(gmu_res.gate_by_class) == 4


def test_trainer_multilabel_soft_ce_union_attrs_and_confusable_margin_loss(tmp_path: Path):
    import torch.nn as nn
    from src.config import MultimodalExperimentConfig
    from src.data_pipeline import MultimodalSplits
    from src.models.vision import VisionBackboneClassifier
    from src.trainer import (
        _build_attr_targets,
        _compute_confusable_margin_loss,
        _compute_loss,
        _resolve_confusable_partner_map,
        _soft_multilabel_cross_entropy,
        run_experiment,
    )
    from src.visual_attributes import build_class_attribute_matrix

    labels = ("milanesa", "fish_and_chips", "french_fries", "caesar_salad")
    partner_map = _resolve_confusable_partner_map(labels)
    # milanesa (0) <-> fish_and_chips (1); fish_and_chips (1) <-> french_fries (2)
    assert partner_map[0] == (1,)
    assert set(partner_map[1]) == {0, 2}
    assert partner_map[2] == (1,)

    # 1. Soft multi-label CE matches exact CE on single-label rows and shares probability on multi-dish rows
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    logits = torch.tensor([[3.0, 2.8, 0.0, 0.0], [1.5, 1.5, 1.5, 0.0]], dtype=torch.float32)
    y = torch.tensor([0, 0], dtype=torch.long)
    multi = torch.tensor([[0, -1, -1], [0, 2, 3]], dtype=torch.long)

    ce_single_only = _soft_multilabel_cross_entropy(logits[:1], y[:1], None, crit)
    assert torch.allclose(ce_single_only, crit(logits[:1], y[:1]))

    multi_loss = _soft_multilabel_cross_entropy(logits, y, multi, crit)
    # Manually verify soft target for row 1 puts equal (1 - 0.05) / 3 on {0, 2, 3} + 0.05 / 4 elsewhere
    expected_targets = torch.full((2, 4), 0.05 / 4.0)
    expected_targets[0, 0] += 0.95
    expected_targets[1, [0, 2, 3]] += 0.95 / 3.0
    expected_loss = -(expected_targets * torch.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
    assert torch.allclose(multi_loss, expected_loss, atol=1e-5)

    # 2. Union visual attribute target ORs all active dishes on multi-dish plate
    attr_mat = build_class_attribute_matrix(labels)
    merged_attrs = _build_attr_targets(y, multi, attr_mat)
    assert torch.equal(merged_attrs[0], attr_mat[0])
    assert torch.equal(merged_attrs[1], torch.amax(attr_mat[[0, 2, 3]], dim=0))

    # 3. Confusable margin loss penalizes insufficient margin, vanishes at >= 2.0, and masks co-occurring partners
    logits_bad = torch.tensor([[2.0, 1.5, 0.0, 0.0]], dtype=torch.float32)  # diff = 0.5 < 2.0
    loss_bad = _compute_confusable_margin_loss(logits_bad, torch.tensor([0]), partner_map, margin=2.0)
    assert loss_bad is not None and torch.isclose(loss_bad, torch.tensor(1.5))

    logits_good = torch.tensor([[4.0, 1.5, 0.0, 0.0]], dtype=torch.float32)  # diff = 2.5 >= 2.0
    loss_good = _compute_confusable_margin_loss(logits_good, torch.tensor([0]), partner_map, margin=2.0)
    assert loss_good is not None and torch.isclose(loss_good, torch.tensor(0.0))

    # If both fish_and_chips (1) and french_fries (2) coexist in multi_labels, pair margin is masked out
    loss_coexist = _compute_confusable_margin_loss(
        torch.tensor([[0.0, 1.0, 1.0, 0.0]], dtype=torch.float32),
        torch.tensor([1]),
        {1: (2,)},
        multi_labels=torch.tensor([[1, 2]]),
        margin=2.0,
    )
    assert loss_coexist is None

    # Combined _compute_loss returns higher loss when confusable partner is too close
    l_with_margin, _ = _compute_loss(
        logits_bad,
        torch.tensor([0]),
        crit,
        aux_loss_weight=0.0,
        confusable_margin_weight=0.15,
        confusable_partner_map=partner_map,
    )
    l_no_margin, _ = _compute_loss(logits_bad, torch.tensor([0]), crit, aux_loss_weight=0.0)
    assert l_with_margin.item() > l_no_margin.item()

    # 4. End-to-end 1-epoch run_experiment with multi_label_ids + confusable_margin_weight
    rows = []
    for split in ("train", "val", "test"):
        count = 2 if split == "train" else 1
        for lid, lname in enumerate(labels):
            for idx in range(count):
                rel = f"images/{split}/{lname}/{idx}.jpg"
                p = tmp_path / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (64, 64), (50 + lid * 45, 110, 140)).save(p)
                multi_str = "0,2,3" if (split == "train" and lid == 0 and idx == 0) else ""
                rows.append(
                    {
                        "sample_id": f"{split}_{lname}_{idx}",
                        "split": split,
                        "label_id": lid,
                        "label_name": lname,
                        "image_rel_path": rel,
                        "text": f"dish {lname} {idx}",
                        "multi_label_ids": multi_str,
                    }
                )
    df = pd.DataFrame(rows)
    splits = MultimodalSplits(
        train_df=df[df["split"] == "train"].reset_index(drop=True),
        val_df=df[df["split"] == "val"].reset_index(drop=True),
        test_df=df[df["split"] == "test"].reset_index(drop=True),
        label_names=labels,
    )
    vis_cfg = MultimodalExperimentConfig(
        exp_id="exp1_vision_only",
        description="Multi-label + margin loss test",
        modality="vision",
        vision_backbone="efficientnet_b0",
        vision_arch="multiscale_attn",
        transfer_mode="finetune_textures",
        num_classes=4,
        image_size=64,
        batch_size=4,
        grad_accum_steps=1,
        num_attributes=attr_mat.size(1),
        attr_loss_weight=0.15,
        confusable_margin_weight=0.15,
        epochs=1,
        num_workers=0,
    )
    vis_model = VisionBackboneClassifier(
        backbone_name="efficientnet_b0",
        transfer_mode="finetune_textures",
        num_classes=4,
        pretrained=False,
        vision_arch="multiscale_attn",
        num_attributes=attr_mat.size(1),
    )
    res = run_experiment(
        cfg=vis_cfg,
        splits=splits,
        data_root=tmp_path,
        tokenizer=DummyTokenizer(),
        model=vis_model,
        device=torch.device("cpu"),
        checkpoint_dir=tmp_path / "ckpts",
        verbose=False,
    )
    assert res.checkpoint_path is not None and res.checkpoint_path.exists()


def test_fusion_differential_text_lr_align_loss_and_warmup_freeze(tmp_path: Path):
    import torch.nn as nn
    from src.config import MultimodalExperimentConfig
    from src.models.fusion import MultimodalFusionClassifier
    from src.models.text import TextLoRAClassifier
    from src.models.vision import VisionBackboneClassifier
    from src.trainer import _build_optimizer, _compute_loss, run_experiment
    from src.visual_attributes import build_class_attribute_matrix

    splits = _make_synthetic_splits(tmp_path)
    attr_mat = build_class_attribute_matrix(splits.label_names)

    txt_only = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=4,
        lora_alpha=8,
        num_classes=3,
        text_arch="multilingual_pro",
        num_attributes=attr_mat.size(1),
        encoder=DummyTransformerEncoder(vocab_size=1024, hidden_size=32),
    )
    opt_txt, _ = _build_optimizer(
        txt_only,
        MultimodalExperimentConfig(
            exp_id="exp2_text_only",
            description="t",
            modality="text",
            text_backbone="dummy",
            text_arch="multilingual_pro",
            backbone_lr_mult=0.02,
            lr=2e-4,
            num_classes=3,
        ),
        is_cuda=False,
    )
    assert len(opt_txt.param_groups) == 1

    vis = VisionBackboneClassifier(
        backbone_name="efficientnet_b0",
        transfer_mode="finetune_top",
        num_classes=3,
        pretrained=False,
        vision_arch="multiscale_attn",
        num_attributes=attr_mat.size(1),
    )
    gmu = MultimodalFusionClassifier(
        vision_model=vis,
        text_model=txt_only,
        fusion_type="gmu",
        num_classes=3,
        proj_dim=32,
        freeze_backbones=False,
    )
    gmu_cfg = MultimodalExperimentConfig(
        exp_id="exp5_gmu_fusion",
        description="GMU warmup & align",
        modality="fusion",
        vision_backbone="efficientnet_b0",
        vision_arch="multiscale_attn",
        text_backbone="dummy",
        text_arch="multilingual_pro",
        fusion_type="gmu",
        num_classes=3,
        proj_dim=32,
        image_size=64,
        batch_size=4,
        grad_accum_steps=1,
        lr=1e-3,
        backbone_lr_mult=0.02,
        epochs=2,
        freeze_backbones=False,
        freeze_backbones_warmup_epochs=1,
        aux_loss_weight=0.2,
        num_attributes=attr_mat.size(1),
        attr_loss_weight=0.15,
        text_attr_loss_weight=0.15,
        cross_modal_align_weight=0.10,
        text_word_dropout=0.1,
        num_workers=0,
    )
    opt_gmu, _ = _build_optimizer(gmu, gmu_cfg, is_cuda=False)
    assert len(opt_gmu.param_groups) == 2
    assert opt_gmu.param_groups[0]["lr"] == pytest.approx(1e-3 * 0.02)

    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    z_v = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    z_t_bad = torch.tensor([[-1.0, 0.0], [-1.0, 0.0]])
    out_align = {
        "logits": torch.randn(2, 3),
        "text_attr_logits": torch.zeros(2, attr_mat.size(1)),
        "z_v": z_v,
        "z_t": z_t_bad,
    }
    loss_a, _ = _compute_loss(
        out_align,
        torch.tensor([0, 1]),
        crit,
        aux_loss_weight=0.0,
        attr_target_matrix=attr_mat,
        text_attr_loss_weight=0.15,
        cross_modal_align_weight=0.10,
        has_text_mask=torch.tensor([True, True]),
    )
    loss_no_a, _ = _compute_loss(
        {"logits": out_align["logits"]},
        torch.tensor([0, 1]),
        crit,
        aux_loss_weight=0.0,
    )
    assert loss_a.item() > loss_no_a.item()

    res = run_experiment(
        cfg=gmu_cfg,
        splits=splits,
        data_root=tmp_path,
        tokenizer=DummyTokenizer(),
        model=gmu,
        device=torch.device("cpu"),
        checkpoint_dir=tmp_path / "ckpts",
        verbose=False,
    )
    assert res.checkpoint_path is not None and res.checkpoint_path.exists()
    assert len(res.epoch_history) == 2
    assert all(p.requires_grad for p in gmu.text_model.parameters() if "lora" in next((n for n, q in gmu.text_model.named_parameters() if q is p), ""))


def test_hard_negative_margin_ingaug_vision_filter_fusion_optimizer_and_mixup(tmp_path: Path):
    import torch.nn as nn
    from src.config import MultimodalExperimentConfig
    from src.models.fusion import MultimodalFusionClassifier
    from src.models.text import TextLoRAClassifier
    from src.models.vision import VisionBackboneClassifier
    from src.trainer import (
        _apply_vision_mixup_cutmix,
        _build_dataloader,
        _build_optimizer,
        _compute_hard_negative_margin_loss,
        _compute_loss,
    )
    from src.visual_attributes import NUM_VISUAL_ATTRIBUTES

    # 1. Hard-negative margin loss penalizes rejected companions on fused & vision_logits
    logits = torch.tensor([[2.0, 2.5, 0.0, 1.8]])
    vis_logits = torch.tensor([[1.0, 2.2, 0.0, 0.0]])
    labels = torch.tensor([0])
    negatives = torch.tensor([[1, 3]])  # 1 & 3 are rejected false companions
    pen = _compute_hard_negative_margin_loss(logits, labels, negatives, margin=2.5)
    assert pen is not None and pen.item() > 0.0

    # Protected if negative index matches an active multi-label
    pen_protected = _compute_hard_negative_margin_loss(
        logits, labels, torch.tensor([[1]]), multi_labels=torch.tensor([[0, 1]]), margin=2.5
    )
    assert pen_protected is None

    crit = nn.CrossEntropyLoss()
    base_l, _ = _compute_loss({"logits": logits, "vision_logits": vis_logits}, labels, crit, aux_loss_weight=0.0)
    neg_l, _ = _compute_loss(
        {"logits": logits, "vision_logits": vis_logits},
        labels,
        crit,
        aux_loss_weight=0.0,
        negative_labels=negatives,
        hard_negative_weight=0.25,
    )
    assert neg_l.item() > base_l.item()

    # 2. _build_dataloader filters out ingaug_* rows for vision train only
    img_p = tmp_path / "dish.jpg"
    Image.new("RGB", (64, 64), (150, 90, 50)).save(img_p)
    df = pd.DataFrame(
        [
            {"sample_id": "train_0", "split": "train", "label_id": 0, "label_name": "ramen", "image_rel_path": "dish.jpg", "text": "ramen"},
            {"sample_id": "ingaug_ramen_0", "split": "train", "label_id": 0, "label_name": "ramen", "image_rel_path": "dish.jpg", "text": "ramen soup"},
            {"sample_id": "ingaug_ramen_1", "split": "train", "label_id": 0, "label_name": "ramen", "image_rel_path": "dish.jpg", "text": "pork ramen"},
        ]
    )
    vis_cfg = MultimodalExperimentConfig(exp_id="v", description="v", modality="vision", num_classes=2, image_size=64, batch_size=4, num_workers=0)
    txt_cfg = MultimodalExperimentConfig(exp_id="t", description="t", modality="text", num_classes=2, batch_size=4, num_workers=0)
    vis_loader = _build_dataloader(df, tmp_path, DummyTokenizer(), vis_cfg, is_train=True, is_cuda=False)
    txt_loader = _build_dataloader(df, tmp_path, DummyTokenizer(), txt_cfg, is_train=True, is_cuda=False)
    assert len(vis_loader.dataset) == 1
    assert len(txt_loader.dataset) == 3

    # 3. Fusion optimizer keeps Stage-1 spatial_head/pooler/head in the low-LR group
    vis = VisionBackboneClassifier(
        backbone_name="efficientnet_b0",
        transfer_mode="finetune_textures",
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
        use_stage1_shortcut=True,
    )
    fus_cfg = MultimodalExperimentConfig(
        exp_id="exp5_gmu_fusion",
        description="fus",
        modality="fusion",
        lr=2e-4,
        backbone_lr_mult=0.10,
        freeze_backbones=False,
    )
    opt_fus, _ = _build_optimizer(gmu, fus_cfg, is_cuda=False)
    low_lr_ids = {id(p) for p in opt_fus.param_groups[0]["params"]}
    high_lr_ids = {id(p) for p in opt_fus.param_groups[1]["params"]}
    assert all(id(p) in low_lr_ids for p in vis.head.parameters())
    assert all(id(p) in low_lr_ids for p in vis.spatial_head.parameters())
    assert all(id(p) in low_lr_ids for p in txt.pooler.parameters())
    assert id(gmu.stage1_vis_scale) in high_lr_ids

    # 4. Vision MixUp/CutMix produces valid mixed batch and bounded lam
    px = torch.zeros(4, 3, 32, 32)
    px[1:] = 1.0
    mixed, ya, yb, lam, applied = _apply_vision_mixup_cutmix(
        px,
        torch.tensor([0, 1, 2, 3]),
        mixup_alpha=0.2,
        cutmix_alpha=0.4,
        prob=1.0,
    )
    assert applied is True
    assert mixed.shape == px.shape
    assert 0.0 <= lam <= 1.0
    assert yb.shape == (4,)


def test_warmup_unfrozen_checkpoint_cutmix_small_box_and_sample_ids(tmp_path: Path):
    from src.config import MultimodalExperimentConfig
    from src.models.fusion import MultimodalFusionClassifier
    from src.models.text import TextLoRAClassifier
    from src.models.vision import VisionBackboneClassifier
    from src.trainer import _apply_vision_mixup_cutmix, run_experiment

    # 1. CutMix bounding box on tiny 2x2 feature map avoids divide-by-zero / negative width
    px_small = torch.ones(2, 3, 2, 2)
    px_small[1] = 2.0
    for _ in range(10):
        mixed_s, _, _, lam_s, _ = _apply_vision_mixup_cutmix(
            px_small, torch.tensor([0, 1]), mixup_alpha=0.0, cutmix_alpha=1.0, prob=1.0
        )
        assert mixed_s.shape == px_small.shape and 0.0 <= lam_s <= 1.0

    # 2. Epoch-1 warmup unfreezes and persists backbone keys + restores requires_grad post-loop
    splits = _make_synthetic_splits(tmp_path)
    tok = DummyTokenizer()
    vis = VisionBackboneClassifier(
        backbone_name="efficientnet_b0",
        transfer_mode="finetune_top",
        num_classes=3,
        pretrained=False,
    )
    txt = TextLoRAClassifier(
        backbone_name="dummy",
        lora_r=4,
        lora_alpha=8,
        num_classes=3,
        encoder=DummyTransformerEncoder(vocab_size=1024, hidden_size=32),
    )
    gmu = MultimodalFusionClassifier(
        vision_model=vis,
        text_model=txt,
        fusion_type="gmu",
        num_classes=3,
        proj_dim=32,
        freeze_backbones=False,
    )
    cfg = MultimodalExperimentConfig(
        exp_id="exp5_gmu_fusion",
        description="warmup regression",
        modality="fusion",
        vision_backbone="efficientnet_b0",
        text_backbone="dummy",
        fusion_type="gmu",
        num_classes=3,
        batch_size=4,
        epochs=1,
        freeze_backbones=False,
        freeze_backbones_warmup_epochs=1,
        num_workers=0,
    )
    res = run_experiment(
        cfg=cfg,
        splits=splits,
        data_root=tmp_path,
        tokenizer=tok,
        model=gmu,
        device=torch.device("cpu"),
        checkpoint_dir=tmp_path / "ckpt_warmup",
        verbose=False,
    )
    assert len(res.test_sample_ids) == len(splits.test_df)
    assert any(p.requires_grad for p in gmu.vision_model.feature_extractor.parameters() if hasattr(p, "requires_grad"))
    assert res.checkpoint_path is not None and res.checkpoint_path.exists()
    payload = torch.load(res.checkpoint_path, map_location="cpu", weights_only=False)
    assert any(k.startswith("vision_model.") for k in payload["state_dict"])


from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image


def _make_dummy_splits(label_names: tuple[str, ...]):
    from src.data_pipeline import MultimodalSplits

    df = pd.DataFrame(
        [
            {
                "sample_id": "train_0",
                "split": "train",
                "label_id": 0,
                "label_name": label_names[0],
                "image_rel_path": "images/train/0.jpg",
                "text": "delicious dish",
            }
        ]
    )
    return MultimodalSplits(
        train_df=df.copy(),
        val_df=df.copy(),
        test_df=df.copy(),
        label_names=label_names,
    )


def _make_dummy_result(cfg, checkpoint_path: Path | None):
    from src.trainer import ExperimentResult

    return ExperimentResult(
        exp_id=cfg.exp_id,
        description=cfg.description,
        modality=cfg.modality,
        vision_backbone=cfg.vision_backbone if cfg.modality in {"vision", "fusion"} else "none",
        text_backbone=cfg.text_backbone if cfg.modality in {"text", "fusion"} else "none",
        fusion_type=cfg.fusion_type,
        total_params=100,
        trainable_params=50,
        best_val_top1_acc=0.8,
        test_top1_acc=0.8,
        test_top5_acc=0.95,
        test_f1_macro=0.78,
        avg_epoch_time_sec=1.0,
        peak_vram_mb=10.0,
        test_preds=[0],
        test_targets=[0],
        epoch_history=[{"exp_id": cfg.exp_id, "epoch": 1, "train_loss": 0.5}],
        checkpoint_path=checkpoint_path,
    )


def test_main_retrain_and_expanded_class_joint_finetune_guardrail(tmp_path: Path, monkeypatch):
    import main
    from src.config import MultimodalExperimentConfig
    from src.labels import UPMC_FOOD101_LABELS

    runs_dir = tmp_path / "runs"
    older_ckpt_dir = runs_dir / "2026-11-10_10-00-00" / "checkpoints"
    older_ckpt_dir.mkdir(parents=True)
    torch.save(
        {
            "exp_id": "exp1_vision_only",
            "config": MultimodalExperimentConfig(
                exp_id="exp1_vision_only",
                description="older convnext",
                modality="vision",
                vision_backbone="convnext_tiny",
            ),
            "state_dict": {},
        },
        older_ckpt_dir / "exp1_vision_only.pt",
    )

    old_ckpt_dir = runs_dir / "2026-11-13_14-20-31" / "checkpoints"
    old_ckpt_dir.mkdir(parents=True)
    old_vis_ckpt = old_ckpt_dir / "exp1_vision_only.pt"
    old_txt_ckpt = old_ckpt_dir / "exp2_text_only.pt"
    torch.save(
        {
            "exp_id": "exp1_vision_only",
            "config": MultimodalExperimentConfig(
                exp_id="exp1_vision_only",
                description="old convnext",
                modality="vision",
                vision_backbone="convnext_tiny",
            ),
            "state_dict": {},
        },
        old_vis_ckpt,
    )
    torch.save(
        {
            "exp_id": "exp2_text_only",
            "config": MultimodalExperimentConfig(
                exp_id="exp2_text_only",
                description="old r=8 text",
                modality="text",
                lora_r=8,
                lora_alpha=16,
            ),
            "state_dict": {},
        },
        old_txt_ckpt,
    )

    newer_other_bb = runs_dir / "2026-11-14_09-00-00" / "checkpoints"
    newer_other_bb.mkdir(parents=True)
    torch.save(
        {
            "exp_id": "exp1_vision_only",
            "config": MultimodalExperimentConfig(
                exp_id="exp1_vision_only",
                description="efficientnet",
                modality="vision",
                vision_backbone="efficientnet_b0",
            ),
            "state_dict": {},
        },
        newer_other_bb / "exp1_vision_only.pt",
    )

    label_names_103 = tuple(UPMC_FOOD101_LABELS) + ("cookies", "torta_de_milanesa")
    splits_103 = _make_dummy_splits(label_names_103)

    split_calls: list[dict[str, object]] = []
    run_calls: list[dict[str, object]] = []

    monkeypatch.setattr(
        "src.data_pipeline.ensure_upmc_food101_dataset",
        lambda data_dir, repo_id: (tmp_path / "upmc", tmp_path / "manifest.csv"),
    )

    def fake_load_and_split_manifest(**kwargs):
        split_calls.append(kwargs)
        return splits_103

    monkeypatch.setattr("src.data_pipeline.load_and_split_manifest", fake_load_and_split_manifest)
    monkeypatch.setattr(main, "_load_tokenizer", lambda model_name: object())
    monkeypatch.setattr(
        "src.reporting.save_ablation_reports",
        lambda results, output_dir: (
            Path(output_dir) / "ablation_summary.csv",
            Path(output_dir) / "epoch_history.csv",
            None,
        ),
    )
    monkeypatch.setattr("src.reporting.format_ablation_table", lambda summary_csv: "table")

    def fake_run_experiment(
        cfg,
        splits,
        data_root,
        tokenizer,
        model=None,
        device=None,
        checkpoint_dir=None,
        vision_ckpt_path=None,
        text_ckpt_path=None,
        fusion_ckpt_path=None,
        verbose=True,
    ):
        ckpt_path = None
        if checkpoint_dir is not None:
            checkpoint_dir = Path(checkpoint_dir)
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = checkpoint_dir / f"{cfg.exp_id}.pt"
            ckpt_path.write_bytes(b"mock")
        run_calls.append(
            {
                "exp_id": cfg.exp_id,
                "cfg": cfg,
                "checkpoint_dir": checkpoint_dir,
                "vision_ckpt_path": vision_ckpt_path,
                "text_ckpt_path": text_ckpt_path,
                "fusion_ckpt_path": fusion_ckpt_path,
                "produced_ckpt": ckpt_path,
            }
        )
        return _make_dummy_result(cfg, ckpt_path)

    monkeypatch.setattr("src.trainer.run_experiment", fake_run_experiment)

    fb_dir = tmp_path / "feedback"
    profiles_path = tmp_path / "ingredient_profiles.json"

    # Case 1: --retrain on 103 classes
    rc1 = main.main(
        [
            "--retrain",
            "--data-dir",
            str(tmp_path / "data"),
            "--runs-dir",
            str(runs_dir),
            "--feedback-dir",
            str(fb_dir),
            "--ingredient-profiles",
            str(profiles_path),
        ]
    )
    assert rc1 == 0
    assert [c["exp_id"] for c in run_calls] == [
        "exp1_vision_only",
        "exp2_text_only",
        "exp5_gmu_fusion",
    ]

    assert split_calls[-1]["feedback_jsonl_path"] == fb_dir / "feedback.jsonl"
    assert split_calls[-1]["include_feedback"] is True
    assert split_calls[-1]["min_feedback_samples"] == 10
    assert split_calls[-1]["feedback_oversample"] == 15
    assert split_calls[-1]["ingredient_profiles_path"] == profiles_path
    assert split_calls[-1]["ingredient_aug_per_class"] == 40

    vis_call, txt_call, gmu_call = run_calls
    assert vis_call["vision_ckpt_path"] == old_vis_ckpt
    assert vis_call["text_ckpt_path"] is None
    assert vis_call["fusion_ckpt_path"] is None

    assert txt_call["vision_ckpt_path"] is None
    assert txt_call["text_ckpt_path"] is None  # NEVER auto-loads old r=8 text ckpt!
    assert txt_call["fusion_ckpt_path"] is None
    assert txt_call["cfg"].lora_r == 16
    assert txt_call["cfg"].lora_alpha == 32
    assert txt_call["cfg"].max_len == 160

    assert gmu_call["vision_ckpt_path"] == vis_call["produced_ckpt"]
    assert gmu_call["text_ckpt_path"] == txt_call["produced_ckpt"]
    assert gmu_call["text_ckpt_path"] != old_txt_ckpt
    assert gmu_call["fusion_ckpt_path"] is None
    assert gmu_call["cfg"].freeze_backbones is False
    assert gmu_call["cfg"].aux_loss_weight == 0.2
    assert gmu_call["cfg"].num_classes == 103

    run_dir_1 = Path(gmu_call["checkpoint_dir"]).parent
    labels_file = run_dir_1 / "labels.json"
    assert labels_file.is_file()
    saved_labels = json.loads(labels_file.read_text(encoding="utf-8"))
    assert len(saved_labels) == 103
    assert saved_labels == list(label_names_103)

    # Case 2: --experiments exp2_text_only exp5_gmu_fusion without --joint-finetune on 103 classes
    run_calls.clear()
    runs_dir_2 = tmp_path / "runs_case2"
    rc2 = main.main(
        [
            "--experiments",
            "exp2_text_only",
            "exp5_gmu_fusion",
            "--data-dir",
            str(tmp_path / "data"),
            "--runs-dir",
            str(runs_dir_2),
            "--feedback-dir",
            str(tmp_path / "empty_feedback"),
        ]
    )
    assert rc2 == 0
    assert [c["exp_id"] for c in run_calls] == ["exp2_text_only", "exp5_gmu_fusion"]
    txt_call_2, gmu_call_2 = run_calls
    assert txt_call_2["text_ckpt_path"] is None
    assert gmu_call_2["text_ckpt_path"] == txt_call_2["produced_ckpt"]
    assert gmu_call_2["cfg"].freeze_backbones is False
    assert gmu_call_2["cfg"].aux_loss_weight == 0.2


def test_main_cli_flags_and_fusion_ckpt_forwarding(tmp_path: Path, monkeypatch):
    import main
    from src.config import PROJECT_ROOT
    from src.labels import UPMC_FOOD101_LABELS

    defaults = main.parse_args([])
    assert defaults.feedback_dir == PROJECT_ROOT / "data" / "real_world_feedback"
    assert defaults.no_feedback is False
    assert defaults.min_feedback_samples == 10
    assert defaults.feedback_oversample == 15
    assert defaults.ingredient_profiles == PROJECT_ROOT / "data" / "ingredient_profiles.json"
    assert defaults.no_ingredient_aug is False
    assert defaults.ingredient_aug_per_class == 40
    assert defaults.fusion_ckpt is None
    assert defaults.lora_r is None
    assert defaults.lora_alpha is None
    assert defaults.max_len is None
    assert defaults.retrain is False

    # _find_latest_vision_checkpoint skips missing dirs & corrupt files
    missing_runs = tmp_path / "no_such_runs"
    assert main._find_latest_vision_checkpoint(missing_runs, "convnext_tiny") is None

    corrupt_runs = tmp_path / "corrupt_runs"
    corrupt_ckpt = corrupt_runs / "2026-11-16_12-00-00" / "checkpoints" / "exp1_vision_only.pt"
    corrupt_ckpt.parent.mkdir(parents=True)
    corrupt_ckpt.write_bytes(b"corrupt")
    assert main._find_latest_vision_checkpoint(corrupt_runs, "convnext_tiny") is None

    splits_101 = _make_dummy_splits(UPMC_FOOD101_LABELS)
    split_calls: list[dict[str, object]] = []
    run_calls: list[dict[str, object]] = []

    monkeypatch.setattr(
        "src.data_pipeline.ensure_upmc_food101_dataset",
        lambda data_dir, repo_id: (tmp_path / "upmc", tmp_path / "manifest.csv"),
    )
    monkeypatch.setattr(
        "src.data_pipeline.load_and_split_manifest",
        lambda **kwargs: split_calls.append(kwargs) or splits_101,
    )
    monkeypatch.setattr(main, "_load_tokenizer", lambda model_name: object())
    monkeypatch.setattr(
        "src.reporting.save_ablation_reports",
        lambda results, output_dir: (
            Path(output_dir) / "ablation_summary.csv",
            Path(output_dir) / "epoch_history.csv",
            None,
        ),
    )
    monkeypatch.setattr("src.reporting.format_ablation_table", lambda summary_csv: "table")

    def fake_run_experiment(
        cfg,
        splits,
        data_root,
        tokenizer,
        model=None,
        device=None,
        checkpoint_dir=None,
        vision_ckpt_path=None,
        text_ckpt_path=None,
        fusion_ckpt_path=None,
        verbose=True,
    ):
        ckpt_path = Path(checkpoint_dir) / f"{cfg.exp_id}.pt" if checkpoint_dir else None
        run_calls.append(
            {
                "exp_id": cfg.exp_id,
                "cfg": cfg,
                "vision_ckpt_path": vision_ckpt_path,
                "text_ckpt_path": text_ckpt_path,
                "fusion_ckpt_path": fusion_ckpt_path,
                "produced_ckpt": ckpt_path,
            }
        )
        return _make_dummy_result(cfg, ckpt_path)

    monkeypatch.setattr("src.trainer.run_experiment", fake_run_experiment)

    vis_ckpt = tmp_path / "vis.pt"
    txt_ckpt = tmp_path / "txt.pt"
    fus_ckpt = tmp_path / "fus.pt"

    rc = main.main(
        [
            "--experiments",
            "exp2_text_only",
            "exp5_gmu_fusion",
            "--no-feedback",
            "--no-ingredient-aug",
            "--min-feedback-samples",
            "5",
            "--feedback-oversample",
            "3",
            "--lora-r",
            "8",
            "--lora-alpha",
            "16",
            "--max-len",
            "128",
            "--vision-ckpt",
            str(vis_ckpt),
            "--text-ckpt",
            str(txt_ckpt),
            "--fusion-ckpt",
            str(fus_ckpt),
            "--data-dir",
            str(tmp_path / "data"),
            "--runs-dir",
            str(tmp_path / "runs_out"),
        ]
    )
    assert rc == 0
    assert split_calls[0]["include_feedback"] is False
    assert split_calls[0]["feedback_jsonl_path"] is None
    assert split_calls[0]["min_feedback_samples"] == 5
    assert split_calls[0]["feedback_oversample"] == 3
    assert split_calls[0]["ingredient_profiles_path"] is None
    assert split_calls[0]["ingredient_aug_per_class"] == 0

    txt_call, gmu_call = run_calls
    assert txt_call["text_ckpt_path"] == txt_ckpt
    assert txt_call["fusion_ckpt_path"] is None
    assert txt_call["cfg"].lora_r == 8
    assert txt_call["cfg"].lora_alpha == 16
    assert txt_call["cfg"].max_len == 128

    assert gmu_call["vision_ckpt_path"] == vis_ckpt
    assert gmu_call["text_ckpt_path"] == txt_call["produced_ckpt"]
    assert gmu_call["fusion_ckpt_path"] == fus_ckpt
    # Base 101 classes without --joint-finetune or --retrain keeps backbones frozen
    assert gmu_call["cfg"].freeze_backbones is True
    assert gmu_call["cfg"].aux_loss_weight == 0.0


def test_trainer_run_experiment_forwards_fusion_ckpt_path(tmp_path: Path, monkeypatch):
    from src.config import MultimodalExperimentConfig
    from src.data_pipeline import MultimodalSplits
    from src.trainer import run_experiment
    from tests.test_dataset import DummyTokenizer

    rows = []
    for split in ("train", "val", "test"):
        for lid, lname in enumerate(["apple_pie", "ramen", "sushi"]):
            rel = f"images/{split}/{lname}.jpg"
            p = tmp_path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (16, 16), (50, 100, 150)).save(p)
            rows.append(
                {
                    "sample_id": f"{split}_{lname}",
                    "split": split,
                    "label_id": lid,
                    "label_name": lname,
                    "image_rel_path": rel,
                    "text": f"tasty {lname}",
                }
            )
    df = pd.DataFrame(rows)
    splits = MultimodalSplits(
        train_df=df[df["split"] == "train"].reset_index(drop=True),
        val_df=df[df["split"] == "val"].reset_index(drop=True),
        test_df=df[df["split"] == "test"].reset_index(drop=True),
        label_names=("apple_pie", "ramen", "sushi"),
    )

    class TinyFusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(3, 3)

        def forward(self, pixel_values, input_ids, attention_mask=None, return_details=False):
            logits = self.head(pixel_values.mean(dim=(2, 3)))
            if return_details:
                return {"logits": logits, "gate_weights": torch.full((logits.size(0), 4), 0.5)}
            return logits

    captured: dict[str, object] = {}

    def fake_build_model(
        cfg,
        pretrained=True,
        encoder=None,
        vision_ckpt_path=None,
        text_ckpt_path=None,
        fusion_ckpt_path=None,
    ):
        captured["vision_ckpt_path"] = vision_ckpt_path
        captured["text_ckpt_path"] = text_ckpt_path
        captured["fusion_ckpt_path"] = fusion_ckpt_path
        return TinyFusion()

    monkeypatch.setattr("src.trainer.build_model", fake_build_model)

    cfg = MultimodalExperimentConfig(
        exp_id="exp5_gmu_fusion",
        description="Fusion forward test",
        modality="fusion",
        fusion_type="gmu",
        num_classes=3,
        batch_size=2,
        epochs=1,
        num_workers=0,
    )
    vis_p = tmp_path / "vis.pt"
    txt_p = tmp_path / "txt.pt"
    fus_p = tmp_path / "fus.pt"

    res = run_experiment(
        cfg=cfg,
        splits=splits,
        data_root=tmp_path,
        tokenizer=DummyTokenizer(),
        device=torch.device("cpu"),
        vision_ckpt_path=vis_p,
        text_ckpt_path=txt_p,
        fusion_ckpt_path=fus_p,
        verbose=False,
    )
    assert captured["vision_ckpt_path"] == vis_p
    assert captured["text_ckpt_path"] == txt_p
    assert captured["fusion_ckpt_path"] == fus_p
    assert res.exp_id == "exp5_gmu_fusion"


def test_main_retrain_no_feedback_skips_larger_class_vision_checkpoint(tmp_path: Path, monkeypatch):
    import main
    from src.config import MultimodalExperimentConfig
    from src.labels import UPMC_FOOD101_LABELS

    runs_dir = tmp_path / "runs"
    ckpt_101_dir = runs_dir / "2026-11-15_10-00-00" / "checkpoints"
    ckpt_101_dir.mkdir(parents=True)
    ckpt_101 = ckpt_101_dir / "exp1_vision_only.pt"
    torch.save(
        {
            "exp_id": "exp1_vision_only",
            "config": MultimodalExperimentConfig(
                exp_id="exp1_vision_only",
                description="101 cls",
                modality="vision",
                vision_backbone="convnext_tiny",
                num_classes=101,
            ),
            "state_dict": {},
        },
        ckpt_101,
    )

    ckpt_122_dir = runs_dir / "2026-11-17_12-00-00" / "checkpoints"
    ckpt_122_dir.mkdir(parents=True)
    ckpt_122 = ckpt_122_dir / "exp1_vision_only.pt"
    torch.save(
        {
            "exp_id": "exp1_vision_only",
            "config": MultimodalExperimentConfig(
                exp_id="exp1_vision_only",
                description="122 cls",
                modality="vision",
                vision_backbone="convnext_tiny",
                num_classes=122,
            ),
            "state_dict": {},
        },
        ckpt_122,
    )

    assert main._find_latest_vision_checkpoint(runs_dir, "convnext_tiny", max_num_classes=101) == ckpt_101
    assert main._find_latest_vision_checkpoint(runs_dir, "convnext_tiny", max_num_classes=122) == ckpt_122

    splits_101 = _make_dummy_splits(UPMC_FOOD101_LABELS)
    run_calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        "src.data_pipeline.ensure_upmc_food101_dataset",
        lambda data_dir, repo_id: (tmp_path / "upmc", tmp_path / "manifest.csv"),
    )
    monkeypatch.setattr("src.data_pipeline.load_and_split_manifest", lambda **kwargs: splits_101)
    monkeypatch.setattr(main, "_load_tokenizer", lambda model_name: object())
    monkeypatch.setattr(
        "src.reporting.save_ablation_reports",
        lambda results, output_dir: (
            Path(output_dir) / "ablation_summary.csv",
            Path(output_dir) / "epoch_history.csv",
            None,
        ),
    )
    monkeypatch.setattr("src.reporting.format_ablation_table", lambda summary_csv: "table")

    def fake_run_experiment(
        cfg,
        splits,
        data_root,
        tokenizer,
        model=None,
        device=None,
        checkpoint_dir=None,
        vision_ckpt_path=None,
        text_ckpt_path=None,
        fusion_ckpt_path=None,
        verbose=True,
    ):
        ckpt_path = Path(checkpoint_dir) / f"{cfg.exp_id}.pt" if checkpoint_dir else None
        if ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            ckpt_path.write_bytes(b"mock")
        run_calls.append({"exp_id": cfg.exp_id, "vision_ckpt_path": vision_ckpt_path})
        return _make_dummy_result(cfg, ckpt_path)

    monkeypatch.setattr("src.trainer.run_experiment", fake_run_experiment)

    rc = main.main(
        [
            "--retrain",
            "--no-feedback",
            "--data-dir",
            str(tmp_path / "data"),
            "--runs-dir",
            str(runs_dir),
        ]
    )
    assert rc == 0
    assert run_calls[0]["exp_id"] == "exp1_vision_only"
    assert run_calls[0]["vision_ckpt_path"] == ckpt_101


def test_main_uses_blob_store_and_aborts_on_missing_blobs(tmp_path: Path, monkeypatch):
    import io
    import main
    from src.feedback_db import DEFAULT_BLOB_DB_FILENAME, init_db, upsert_feedback_record
    from src.labels import UPMC_FOOD101_LABELS

    fb_dir = tmp_path / "feedback"
    img_dir = fb_dir / "images"
    img_dir.mkdir(parents=True)
    db_path = init_db(fb_dir / "feedback.sqlite")

    local_img = img_dir / "local_01.jpg"
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 80, 40)).save(buf, format="JPEG")
    local_img.write_bytes(buf.getvalue())

    upsert_feedback_record(
        db_path,
        {
            "timestamp": "2026-11-19T10:00:00+00:00",
            "run_id": "2026-11-17_18-28-16",
            "image_rel_path": "images/local_01.jpg",
            "true_label": "pizza",
            "is_correct": True,
        },
        image_path=local_img,
        storage_mode="local_pending",
    )

    monkeypatch.setattr(
        "src.data_pipeline.ensure_upmc_food101_dataset",
        lambda data_dir, repo_id: (tmp_path / "upmc", tmp_path / "manifest.csv"),
    )
    split_calls: list[dict[str, object]] = []

    def _fake_split(**kwargs):
        split_calls.append(kwargs)
        return _make_dummy_splits(UPMC_FOOD101_LABELS)

    monkeypatch.setattr("src.data_pipeline.load_and_split_manifest", _fake_split)

    # 1. All blobs available -> auto-packs pending local image into feedback_blobs.sqlite and passes blob store
    rc_ok = main.main(
        [
            "--prepare-only",
            "--data-dir",
            str(tmp_path / "upmc_data"),
            "--feedback-dir",
            str(fb_dir),
        ]
    )
    assert rc_ok == 0
    assert (fb_dir / DEFAULT_BLOB_DB_FILENAME).is_file()
    assert split_calls[-1]["feedback_db_path"] == db_path
    assert split_calls[-1]["feedback_blob_db_path"] == fb_dir / DEFAULT_BLOB_DB_FILENAME
    assert split_calls[-1]["strict_feedback_images"] is True

    # 2. Missing synced image -> aborts BEFORE split/training instead of silently falling back to 101 classes
    upsert_feedback_record(
        db_path,
        {
            "timestamp": "2026-11-19T11:00:00+00:00",
            "run_id": "auto_collector",
            "image_rel_path": "images/missing_cloud.jpg",
            "true_label": "completo",
            "is_correct": False,
            "is_new_class": True,
        },
        storage_mode="drive_archive",
        drive_file_id="fid_missing",
        archive_name="auto_completo.zip",
        synced_at="2026-11-19T11:05:00+00:00",
    )
    split_count_before = len(split_calls)
    with pytest.raises(RuntimeError, match="Faltan 1 de 2"):
        main.main(
            [
                "--prepare-only",
                "--data-dir",
                str(tmp_path / "upmc_data"),
                "--feedback-dir",
                str(fb_dir),
            ]
        )
    assert len(split_calls) == split_count_before

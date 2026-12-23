from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest


def test_mcnemar_identical_predictions_returns_one():
    from src.reporting import compute_mcnemar_pvalue

    y_true = [0, 1, 2, 0, 1]
    preds = [0, 1, 0, 0, 1]
    assert compute_mcnemar_pvalue(y_true, preds, preds) == 1.0


def test_save_ablation_reports_exports_summary_history_and_gmu_csv(tmp_path: Path):
    from src.reporting import save_ablation_reports
    from src.trainer import ExperimentResult

    r1 = ExperimentResult(
        exp_id="exp1_vision_only",
        description="Vision",
        modality="vision",
        vision_backbone="convnext_tiny",
        text_backbone="none",
        fusion_type="none",
        total_params=1000,
        trainable_params=500,
        best_val_top1_acc=0.60,
        test_top1_acc=0.60,
        test_top5_acc=0.80,
        test_f1_macro=0.58,
        avg_epoch_time_sec=10.0,
        peak_vram_mb=1200.0,
        test_preds=[0, 1, 2, 0, 1],
        test_targets=[0, 1, 0, 1, 1],
        epoch_history=[{"exp_id": "exp1_vision_only", "epoch": 1, "train_loss": 1.2}],
    )
    r2 = ExperimentResult(
        exp_id="exp5_gmu_fusion",
        description="GMU",
        modality="fusion",
        vision_backbone="convnext_tiny",
        text_backbone="microsoft/deberta-v3-small",
        fusion_type="gmu",
        total_params=2000,
        trainable_params=300,
        best_val_top1_acc=0.90,
        test_top1_acc=0.90,
        test_top5_acc=1.0,
        test_f1_macro=0.90,
        avg_epoch_time_sec=8.0,
        peak_vram_mb=1800.0,
        test_preds=[0, 1, 0, 0, 1],
        test_targets=[0, 1, 0, 1, 1],
        epoch_history=[{"exp_id": "exp5_gmu_fusion", "epoch": 1, "train_loss": 0.4}],
        gate_by_class=[
            {"label_id": 0, "label_name": "apple_pie", "mean_text_gate": 0.72, "mean_vision_gate": 0.28, "n_samples": 2},
            {"label_id": 1, "label_name": "ramen", "mean_text_gate": 0.45, "mean_vision_gate": 0.55, "n_samples": 3},
        ],
    )

    summary_csv, history_csv, gmu_csv = save_ablation_reports([r1, r2], output_dir=tmp_path)
    assert summary_csv.exists()
    assert history_csv.exists()
    assert gmu_csv is not None and gmu_csv.exists()

    summary_df = pd.read_csv(summary_csv)
    assert len(summary_df) == 2
    assert "test_top1_acc_pct" in summary_df.columns
    assert "test_top5_acc_pct" in summary_df.columns
    assert "mcnemar_p_vs_best_unimodal" in summary_df.columns
    gmu_df = pd.read_csv(gmu_csv)
    assert len(gmu_df) == 2


def test_main_cli_parse_args_defaults():
    from main import parse_args
    from src.config import get_ablation_presets

    args = parse_args(["--prepare-only", "--subset", "0.2", "--joint-finetune"])
    assert args.prepare_only is True
    assert args.subset == 0.2
    presets = get_ablation_presets(
        vision_backbone=args.vision_backbone,
        text_backbone=args.text_backbone,
        epochs_unimodal=args.epochs_unimodal,
        epochs_fusion=args.epochs_fusion,
        num_workers=args.num_workers,
        subset=args.subset,
        seed=args.seed,
        freeze_backbones=(not args.joint_finetune),
        num_classes=101,
    )
    assert presets["exp5_gmu_fusion"].freeze_backbones is False


def test_reporting_splits_base_101_and_new_class_metrics(tmp_path: Path):
    from src.reporting import format_ablation_table, save_ablation_reports
    from src.trainer import ExperimentResult, compute_split_subgroup_metrics

    targets = [0, 0, 100, 101, 101, 102]
    preds = [0, 1, 100, 101, 102, 102]
    metrics = compute_split_subgroup_metrics(targets, preds, base_class_count=101)
    assert metrics["base_test_top1_acc"] == pytest.approx(2.0 / 3.0)
    assert metrics["base_test_f1_macro"] == pytest.approx((2.0 / 3.0 + 1.0) / 2.0)
    assert metrics["new_test_top1_acc"] == pytest.approx(2.0 / 3.0)
    assert metrics["new_test_f1_macro"] == pytest.approx(2.0 / 3.0)

    base_only_metrics = compute_split_subgroup_metrics([0, 1, 100], [0, 1, 100], base_class_count=101)
    assert base_only_metrics["base_test_top1_acc"] == pytest.approx(1.0)
    assert base_only_metrics["base_test_f1_macro"] == pytest.approx(1.0)
    assert base_only_metrics["new_test_top1_acc"] is None
    assert base_only_metrics["new_test_f1_macro"] is None

    res = ExperimentResult(
        exp_id="exp5_gmu_fusion",
        description="GMU",
        modality="fusion",
        vision_backbone="convnext_tiny",
        text_backbone="microsoft/deberta-v3-small",
        fusion_type="gmu",
        total_params=2000,
        trainable_params=300,
        best_val_top1_acc=0.75,
        test_top1_acc=2.0 / 3.0,
        test_top5_acc=1.0,
        test_f1_macro=0.75,
        avg_epoch_time_sec=5.0,
        peak_vram_mb=1500.0,
        test_preds=preds,
        test_targets=targets,
        base_test_top1_acc=metrics["base_test_top1_acc"],
        base_test_f1_macro=metrics["base_test_f1_macro"],
        new_test_top1_acc=metrics["new_test_top1_acc"],
        new_test_f1_macro=metrics["new_test_f1_macro"],
        epoch_history=[{"exp_id": "exp5_gmu_fusion", "epoch": 1, "train_loss": 0.5}],
    )
    summary_csv, _, _ = save_ablation_reports([res], output_dir=tmp_path)
    summary_df = pd.read_csv(summary_csv)
    assert "base_test_top1_acc" in summary_df.columns
    assert "base_test_f1_macro" in summary_df.columns
    assert "new_test_top1_acc" in summary_df.columns
    assert "new_test_f1_macro" in summary_df.columns
    assert summary_df.loc[0, "base_test_top1_acc"] == pytest.approx(round(2.0 / 3.0, 6))
    assert summary_df.loc[0, "new_test_f1_macro"] == pytest.approx(round(2.0 / 3.0, 6))
    table = format_ablation_table(summary_csv)
    assert "base_test_top1_acc" in table
    assert "new_test_f1_macro" in table


def test_mcnemar_clamp_sample_id_alignment_and_empty_summary(tmp_path: Path):
    from src.reporting import compute_mcnemar_pvalue, format_ablation_table, save_ablation_reports
    from src.trainer import ExperimentResult

    # 1. McNemar continuity correction clamps |b - c| - 1 at 0 when discordant sum is 1
    p_one = compute_mcnemar_pvalue([0, 1, 0], [0, 1, 0], [0, 0, 0])
    assert p_one == 1.0

    # 2. Sample-ID alignment computes valid p-value even when text model dropped empty-text test rows
    r_text = ExperimentResult(
        exp_id="exp2_text_only",
        description="Text",
        modality="text",
        vision_backbone="none",
        text_backbone="dummy",
        fusion_type="none",
        total_params=100,
        trainable_params=10,
        best_val_top1_acc=0.5,
        test_top1_acc=0.5,
        test_top5_acc=1.0,
        test_f1_macro=0.5,
        avg_epoch_time_sec=1.0,
        peak_vram_mb=0.0,
        test_preds=[0, 0, 0, 1],
        test_targets=[0, 1, 0, 1],
        test_sample_ids=["s0", "s1", "s2", "s3"],
    )
    r_gmu = ExperimentResult(
        exp_id="exp5_gmu_fusion",
        description="GMU",
        modality="fusion",
        vision_backbone="convnext_tiny",
        text_backbone="dummy",
        fusion_type="gmu",
        total_params=200,
        trainable_params=20,
        best_val_top1_acc=0.8,
        test_top1_acc=1.0,
        test_top5_acc=1.0,
        test_f1_macro=1.0,
        avg_epoch_time_sec=1.0,
        peak_vram_mb=0.0,
        test_preds=[0, 1, 0, 1, 0],
        test_targets=[0, 1, 0, 1, 0],
        test_sample_ids=["s0", "s1", "s2", "s3", "s_empty"],
    )
    sum_csv, _, _ = save_ablation_reports([r_text, r_gmu], output_dir=tmp_path / "aligned")
    df_a = pd.read_csv(sum_csv)
    assert df_a.loc[1, "mcnemar_p_vs_best_unimodal"] == pytest.approx(1.0)

    # 3. Empty ExperimentResult list still writes valid header & formats cleanly
    empty_csv, _, _ = save_ablation_reports([], output_dir=tmp_path / "empty_rep")
    assert "exp_id" in empty_csv.read_text(encoding="utf-8")
    assert "(no ablation results)" in format_ablation_table(empty_csv)

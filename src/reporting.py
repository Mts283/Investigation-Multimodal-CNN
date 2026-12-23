from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest, chi2

from src.trainer import ExperimentResult, compute_split_subgroup_metrics


def create_timestamped_run_dir(
    base_dir: Path,
    timestamp: str | None = None,
    create_checkpoints_subdir: bool = True,
) -> Path:
    """Create timestamped run folder with reports/ (and optionally checkpoints/) subdirectories."""
    stamp = timestamp or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path(base_dir) / stamp
    (run_dir / "reports").mkdir(parents=True, exist_ok=True)
    if create_checkpoints_subdir:
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    return run_dir


def compute_mcnemar_pvalue(
    y_true: list[int],
    preds_a: list[int],
    preds_b: list[int],
) -> float:
    """Paired McNemar two-sided p-value comparing two models on identical test samples."""
    if not y_true or len(y_true) != len(preds_a) or len(y_true) != len(preds_b):
        return 1.0

    b = 0
    c = 0
    for y, pa, pb in zip(y_true, preds_a, preds_b):
        a_right = pa == y
        b_right = pb == y
        if a_right and not b_right:
            b += 1
        elif b_right and not a_right:
            c += 1

    n_discordant = b + c
    if n_discordant == 0:
        return 1.0
    if n_discordant < 25:
        return float(binomtest(min(b, c), n=n_discordant, p=0.5).pvalue)

    diff = max(0.0, abs(b - c) - 1.0)
    statistic = (diff * diff) / float(n_discordant)
    return float(chi2.sf(statistic, df=1))


def _align_paired_predictions(
    res: ExperimentResult,
    baseline: ExperimentResult,
) -> tuple[list[int], list[int], list[int]]:
    """Align predictions between two runs by sample_id (or identical target sequence)."""
    res_ids = getattr(res, "test_sample_ids", [])
    base_ids = getattr(baseline, "test_sample_ids", [])
    if (
        res_ids
        and base_ids
        and len(res_ids) == len(res.test_targets) == len(res.test_preds)
        and len(base_ids) == len(baseline.test_targets) == len(baseline.test_preds)
    ):
        if res_ids == base_ids and res.test_targets == baseline.test_targets:
            return res.test_targets, baseline.test_preds, res.test_preds
        base_lookup = {
            sid: (tgt, pred)
            for sid, tgt, pred in zip(base_ids, baseline.test_targets, baseline.test_preds)
        }
        aligned_targets: list[int] = []
        aligned_base: list[int] = []
        aligned_res: list[int] = []
        for sid, tgt, pred in zip(res_ids, res.test_targets, res.test_preds):
            matched = base_lookup.get(sid)
            if matched is not None and matched[0] == tgt:
                aligned_targets.append(tgt)
                aligned_base.append(matched[1])
                aligned_res.append(pred)
        return aligned_targets, aligned_base, aligned_res

    if (
        len(res.test_targets) > 0
        and len(res.test_targets) == len(baseline.test_targets)
        and res.test_targets == baseline.test_targets
    ):
        return res.test_targets, baseline.test_preds, res.test_preds
    return [], [], []


def save_ablation_reports(
    results: list[ExperimentResult],
    output_dir: Path,
) -> tuple[Path, Path, Path | None]:
    """Export ablation summary, per-epoch training history, and GMU gate interpretability CSVs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    unimodal_candidates = [
        r for r in results if r.modality in {"vision", "text"} and len(r.test_preds) > 0
    ]
    baseline = (
        max(unimodal_candidates, key=lambda r: r.test_top1_acc)
        if unimodal_candidates
        else (max(results, key=lambda r: r.test_top1_acc) if results else None)
    )

    summary_rows: list[dict[str, object]] = []
    history_rows: list[dict[str, object]] = []
    gate_rows: list[dict[str, object]] = []

    for res in results:
        delta_pp = (
            (res.test_top1_acc - baseline.test_top1_acc) * 100.0
            if baseline is not None
            else 0.0
        )
        if baseline is not None and res.exp_id != baseline.exp_id:
            aligned_y, aligned_base_preds, aligned_res_preds = _align_paired_predictions(res, baseline)
            p_val = (
                compute_mcnemar_pvalue(aligned_y, aligned_base_preds, aligned_res_preds)
                if aligned_y
                else 1.0
            )
        else:
            p_val = 1.0

        all_subgroup_none = all(
            v is None
            for v in (
                res.base_test_top1_acc,
                res.base_test_f1_macro,
                res.new_test_top1_acc,
                res.new_test_f1_macro,
            )
        )
        subgroup = (
            compute_split_subgroup_metrics(res.test_targets, res.test_preds)
            if (all_subgroup_none and res.test_targets and len(res.test_targets) == len(res.test_preds))
            else {}
        )
        base_top1 = res.base_test_top1_acc if res.base_test_top1_acc is not None else subgroup.get("base_test_top1_acc")
        base_f1 = res.base_test_f1_macro if res.base_test_f1_macro is not None else subgroup.get("base_test_f1_macro")
        new_top1 = res.new_test_top1_acc if res.new_test_top1_acc is not None else subgroup.get("new_test_top1_acc")
        new_f1 = res.new_test_f1_macro if res.new_test_f1_macro is not None else subgroup.get("new_test_f1_macro")

        summary_rows.append(
            {
                "exp_id": res.exp_id,
                "description": res.description,
                "modality": res.modality,
                "vision_backbone": res.vision_backbone,
                "text_backbone": res.text_backbone,
                "fusion_type": res.fusion_type,
                "total_params": res.total_params,
                "trainable_params": res.trainable_params,
                "best_val_top1_acc": round(res.best_val_top1_acc, 6),
                "test_top1_acc": round(res.test_top1_acc, 6),
                "test_top1_acc_pct": round(res.test_top1_acc * 100.0, 3),
                "test_top5_acc": round(res.test_top5_acc, 6),
                "test_top5_acc_pct": round(res.test_top5_acc * 100.0, 3),
                "test_f1_macro": round(res.test_f1_macro, 6),
                "base_test_top1_acc": round(base_top1, 6) if base_top1 is not None else None,
                "base_test_f1_macro": round(base_f1, 6) if base_f1 is not None else None,
                "new_test_top1_acc": round(new_top1, 6) if new_top1 is not None else None,
                "new_test_f1_macro": round(new_f1, 6) if new_f1 is not None else None,
                "delta_vs_best_unimodal_pp": round(delta_pp, 3),
                "mcnemar_p_vs_best_unimodal": round(p_val, 8),
                "avg_epoch_time_sec": round(res.avg_epoch_time_sec, 3),
                "peak_vram_mb": round(res.peak_vram_mb, 2),
                "checkpoint_path": str(res.checkpoint_path) if res.checkpoint_path else "",
            }
        )

        history_rows.extend(res.epoch_history)
        if res.gate_by_class:
            for gate_row in res.gate_by_class:
                row_copy = dict(gate_row)
                row_copy.setdefault("exp_id", res.exp_id)
                gate_rows.append(row_copy)

    summary_cols = [
        "exp_id",
        "description",
        "modality",
        "vision_backbone",
        "text_backbone",
        "fusion_type",
        "total_params",
        "trainable_params",
        "best_val_top1_acc",
        "test_top1_acc",
        "test_top1_acc_pct",
        "test_top5_acc",
        "test_top5_acc_pct",
        "test_f1_macro",
        "base_test_top1_acc",
        "base_test_f1_macro",
        "new_test_top1_acc",
        "new_test_f1_macro",
        "delta_vs_best_unimodal_pp",
        "mcnemar_p_vs_best_unimodal",
        "avg_epoch_time_sec",
        "peak_vram_mb",
        "checkpoint_path",
    ]
    summary_csv = output_dir / "ablation_summary.csv"
    pd.DataFrame(summary_rows, columns=summary_cols).to_csv(summary_csv, index=False)

    history_csv = output_dir / "epoch_history.csv"
    pd.DataFrame(history_rows).to_csv(history_csv, index=False)

    gmu_csv: Path | None = None
    if gate_rows:
        gmu_csv = output_dir / "gmu_gate_by_class.csv"
        gmu_df = pd.DataFrame(gate_rows).sort_values(
            by=["exp_id", "mean_vision_gate"],
            ascending=[True, False],
        )
        gmu_df.to_csv(gmu_csv, index=False)

    return summary_csv, history_csv, gmu_csv


def format_ablation_table(summary_csv: Path) -> str:
    """Render readable summary table for terminal inspection."""
    df = pd.read_csv(summary_csv)
    if df.empty:
        return "(no ablation results)"
    cols = [
        "exp_id",
        "modality",
        "fusion_type",
        "test_top1_acc_pct",
        "test_top5_acc_pct",
        "test_f1_macro",
        "base_test_top1_acc",
        "base_test_f1_macro",
        "new_test_top1_acc",
        "new_test_f1_macro",
        "delta_vs_best_unimodal_pp",
        "mcnemar_p_vs_best_unimodal",
        "peak_vram_mb",
    ]
    present = [
        c
        for c in cols
        if c in df.columns and (not c.startswith("new_test_") or df[c].notna().any())
    ]
    return df[present].to_string(index=False)

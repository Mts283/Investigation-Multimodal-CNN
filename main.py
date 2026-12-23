from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import GLOBAL_CONFIG, PROJECT_ROOT, get_ablation_presets

ALL_EXPERIMENTS = (
    "exp1_vision_only",
    "exp2_text_only",
    "exp3_late_fusion",
    "exp4_concat_mlp",
    "exp5_gmu_fusion",
)
RETRAIN_EXPERIMENTS = (
    "exp1_vision_only",
    "exp2_text_only",
    "exp5_gmu_fusion",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="UPMC Food-101 Controlled Multimodal Ablation Pipeline (RTX 4050 optimized)"
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Verify/build UPMC Food-101 manifest.csv and stratified splits without training.",
    )
    parser.add_argument(
        "--subset",
        type=float,
        default=float(GLOBAL_CONFIG["subset"]),
        help="Fraction of dataset to use in (0, 1], e.g., 0.15 for fast smoke runs.",
    )
    parser.add_argument(
        "--val-size",
        type=float,
        default=float(GLOBAL_CONFIG["val_size"]),
        help="Validation size carved from official train split (int count >= 1 or fraction < 1).",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=list(ALL_EXPERIMENTS),
        default=None,
        help="Subset of experiments to run in order (default: all 5).",
    )
    parser.add_argument(
        "--vision-backbone",
        choices=["convnext_tiny", "efficientnet_b0"],
        default=str(GLOBAL_CONFIG["vision_backbone"]),
    )
    parser.add_argument(
        "--vision-arch",
        choices=["legacy", "multiscale_attn"],
        default=str(GLOBAL_CONFIG["vision_arch"]),
        help="Vision head architecture ('multiscale_attn' enables spatial attention + A+B+C attributes).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=int(GLOBAL_CONFIG["image_size"]),
        help="Input vision resolution (default config: 288).",
    )
    parser.add_argument(
        "--attr-loss-weight",
        type=float,
        default=None,
        help="Weight for auxiliary visual attribute BCE loss (default config: 0.15 for multiscale_attn).",
    )
    parser.add_argument(
        "--text-backbone",
        type=str,
        default=str(GLOBAL_CONFIG["text_backbone"]),
    )
    parser.add_argument(
        "--text-arch",
        choices=["legacy", "multilingual_pro"],
        default=str(GLOBAL_CONFIG["text_arch"]),
        help="Text head architecture ('multilingual_pro' enables QKVO LoRA + AttentivePool + MultiSampleDropout + attrs).",
    )
    parser.add_argument(
        "--epochs-unimodal",
        type=int,
        default=int(GLOBAL_CONFIG["epochs_unimodal"]),
    )
    parser.add_argument(
        "--epochs-text",
        type=int,
        default=None,
        help="Training epochs for Stage-1 text model (defaults to --epochs-unimodal / config).",
    )
    parser.add_argument(
        "--epochs-fusion",
        type=int,
        default=int(GLOBAL_CONFIG["epochs_fusion"]),
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=int(GLOBAL_CONFIG["num_workers"]),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=int(GLOBAL_CONFIG["seed"]),
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(GLOBAL_CONFIG["data_dir"]),
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path(GLOBAL_CONFIG["runs_dir"]),
    )
    parser.add_argument(
        "--save-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=bool(GLOBAL_CONFIG["save_checkpoints"]),
        help="Save compact best checkpoints into runs/<timestamp>/checkpoints.",
    )
    parser.add_argument(
        "--joint-finetune",
        action="store_true",
        help="Unfreeze Stage-1 vision/LoRA backbones during Stage-2 fusion training.",
    )
    parser.add_argument(
        "--vision-ckpt",
        type=Path,
        default=None,
        help="Optional pre-trained Stage-1 vision checkpoint when running Stage 2 alone.",
    )
    parser.add_argument(
        "--text-ckpt",
        type=Path,
        default=None,
        help="Optional pre-trained Stage-1 text checkpoint when running Stage 2 alone.",
    )
    parser.add_argument(
        "--fusion-ckpt",
        type=Path,
        default=None,
        help="Optional pre-trained Stage-2 fusion checkpoint for head-transplanted warm-start.",
    )
    parser.add_argument(
        "--feedback-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "real_world_feedback",
        help="Directory containing feedback.jsonl and images/ from real-world evaluation.",
    )
    parser.add_argument(
        "--no-feedback",
        action="store_true",
        help="Disable ingestion of real_world_feedback/feedback.jsonl during manifest splitting.",
    )
    parser.add_argument(
        "--min-feedback-samples",
        type=int,
        default=10,
        help="Minimum feedback rows required before activating a new dish class.",
    )
    parser.add_argument(
        "--feedback-oversample",
        type=int,
        default=15,
        help="Replication factor applied to train-split feedback rows.",
    )
    parser.add_argument(
        "--ingredient-profiles",
        type=Path,
        default=PROJECT_ROOT / "data" / "ingredient_profiles.json",
        help="Path to per-class ingredient profile JSON for train-only NLP augmentation.",
    )
    parser.add_argument(
        "--no-ingredient-aug",
        action="store_true",
        help="Disable synthetic ingredient/description augmentation on train_df.",
    )
    parser.add_argument(
        "--ingredient-aug-per-class",
        type=int,
        default=40,
        help="Number of synthetic ingredient/description rows added per class in train_df.",
    )
    parser.add_argument(
        "--lora-r",
        type=int,
        default=None,
        help="Optional LoRA rank override for text/fusion experiments (default config: 16).",
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=None,
        help="Optional LoRA alpha override for text/fusion experiments (default config: 32).",
    )
    parser.add_argument(
        "--max-len",
        type=int,
        default=None,
        help="Optional tokenizer max_len override (default config: 160).",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help=(
            "Automated post-training workflow: auto-discover latest exp1_vision_only.pt, "
            "retrain exp1_vision_only, train fresh exp2_text_only, and joint-finetune exp5_gmu_fusion."
        ),
    )
    parser.add_argument(
        "--fresh-vision",
        action="store_true",
        help="Ignore existing exp1_vision_only.pt during --retrain and train Vision fresh from ImageNet.",
    )
    return parser.parse_args(argv)


def _find_latest_vision_checkpoint(
    runs_dir: Path,
    vision_backbone: str,
    max_num_classes: int | None = None,
    expected_num_attributes: int | None = None,
) -> Path | None:
    """Scan runs_dir/*/checkpoints/exp1_vision_only.pt newest first for a matching vision_backbone."""
    runs_root = Path(runs_dir)
    if not runs_root.is_dir():
        return None

    import torch

    run_dirs = sorted(
        (p for p in runs_root.iterdir() if p.is_dir()),
        key=lambda p: p.name,
        reverse=True,
    )
    for run_dir in run_dirs:
        ckpt_path = run_dir / "checkpoints" / "exp1_vision_only.pt"
        if not ckpt_path.is_file():
            continue
        try:
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        cfg = payload.get("config")
        ckpt_backbone = cfg.get("vision_backbone") if isinstance(cfg, dict) else getattr(cfg, "vision_backbone", None)
        if ckpt_backbone != vision_backbone:
            continue
        ckpt_num_classes = cfg.get("num_classes") if isinstance(cfg, dict) else getattr(cfg, "num_classes", None)
        if ckpt_num_classes is not None and max_num_classes is not None:
            try:
                if int(ckpt_num_classes) > max_num_classes:
                    continue
            except (TypeError, ValueError):
                continue
        ckpt_attrs = cfg.get("num_attributes") if isinstance(cfg, dict) else getattr(cfg, "num_attributes", None)
        if (
            ckpt_attrs is not None
            and expected_num_attributes is not None
            and int(ckpt_attrs) > 0
            and int(expected_num_attributes) > 0
            and int(ckpt_attrs) != int(expected_num_attributes)
        ):
            continue
        return ckpt_path
    return None


def _load_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_name, use_fast=False)


def main(argv: list[str] | None = None) -> int:
    # Keep heavy ML imports inside main() so Windows spawned DataLoader workers start fast.
    import torch

    from src.data_pipeline import (
        ensure_upmc_food101_dataset,
        load_and_split_manifest,
        set_global_seed,
    )
    from src.labels import UPMC_FOOD101_LABELS
    from src.reporting import (
        create_timestamped_run_dir,
        format_ablation_table,
        save_ablation_reports,
    )
    from src.trainer import ExperimentResult, run_experiment

    args = parse_args(argv)
    if float(args.val_size) <= 0.0:
        raise ValueError(f"--val-size must be > 0, got {args.val_size}")
    set_global_seed(args.seed)

    upmc_root, manifest_path = ensure_upmc_food101_dataset(
        data_dir=args.data_dir,
        repo_id=str(GLOBAL_CONFIG["hf_repo_id"]),
    )
    val_size: int | float = int(round(args.val_size)) if args.val_size >= 1.0 else float(args.val_size)
    feedback_jsonl_path: Path | None = None if args.no_feedback else (Path(args.feedback_dir) / "feedback.jsonl")
    feedback_db_path: Path | None = None
    feedback_blob_db_path: Path | None = None
    strict_feedback_images = False
    if not args.no_feedback:
        fb_dir = Path(args.feedback_dir)
        db_file = fb_dir / "feedback.sqlite"
        if db_file.is_file():
            from src.feedback_db import (
                DEFAULT_BLOB_DB_FILENAME,
                get_feedback_stats,
                get_missing_blob_records,
                import_images_into_blob_db,
                import_jsonl_to_db,
            )

            blob_file = fb_dir / DEFAULT_BLOB_DB_FILENAME
            if (fb_dir / "feedback.jsonl").is_file():
                import_jsonl_to_db(fb_dir, db_path=db_file)
            pending_img_dir = fb_dir / "images"
            if pending_img_dir.is_dir() and any(p.is_file() for p in pending_img_dir.iterdir()):
                import_images_into_blob_db(blob_file, images_dirs=(pending_img_dir,))

            fb_stats = get_feedback_stats(fb_dir, db_path=db_file)
            missing = get_missing_blob_records(db_file, blob_file, local_images_dir=pending_img_dir)
            if not missing:
                feedback_db_path = db_file
                feedback_blob_db_path = blob_file
                strict_feedback_images = True
                feedback_jsonl_path = None
                print(
                    f"[Feedback Blob Store] {fb_stats.total} muestras listas desde {blob_file.name} "
                    "(0 faltantes, sin re-descargar de Drive)."
                )
            else:
                cache_jsonl = fb_dir / ".train_cache" / "feedback.jsonl"
                cache_complete = False
                if cache_jsonl.is_file():
                    try:
                        cache_rows = [
                            json.loads(ln)
                            for ln in cache_jsonl.read_text(encoding="utf-8").splitlines()
                            if ln.strip()
                        ]
                        cache_complete = (
                            bool(cache_rows)
                            and len(cache_rows) >= fb_stats.total
                            and all(
                                isinstance(r, dict)
                                and bool(str(r.get("image_rel_path") or "").strip())
                                and (fb_dir / ".train_cache" / str(r["image_rel_path"])).is_file()
                                for r in cache_rows
                            )
                        )
                    except (OSError, json.JSONDecodeError):
                        cache_complete = False
                if cache_complete:
                    print(f"[Feedback Drive DB] Usando caché hidratada para entrenamiento: {cache_jsonl}")
                    feedback_jsonl_path = cache_jsonl
                else:
                    raise RuntimeError(
                        f"Faltan {len(missing)} de {fb_stats.total} imágenes de feedback en '{blob_file}' y "
                        f"'{pending_img_dir}'. Restáuralas una sola vez desde Drive con `scripts/sync_drive_db.py "
                        "pack-blobs` (o ejecuta con `--no-feedback` para entrenar solo las 101 clases base)."
                    )
    ingredient_profiles_path = None if args.no_ingredient_aug else Path(args.ingredient_profiles)
    splits = load_and_split_manifest(
        manifest_path=manifest_path,
        val_size=val_size,
        subset=args.subset,
        seed=args.seed,
        feedback_jsonl_path=feedback_jsonl_path,
        include_feedback=(not args.no_feedback),
        min_feedback_samples=args.min_feedback_samples,
        feedback_oversample=args.feedback_oversample,
        ingredient_profiles_path=ingredient_profiles_path,
        ingredient_aug_per_class=0 if args.no_ingredient_aug else args.ingredient_aug_per_class,
        feedback_db_path=feedback_db_path,
        feedback_blob_db_path=feedback_blob_db_path,
        strict_feedback_images=strict_feedback_images,
        max_feedback_train_per_class=int(GLOBAL_CONFIG["feedback_target_train_per_class"]),
    )

    print(
        f"[Dataset Ready] root={upmc_root} | manifest={manifest_path}\n"
        f"  train={len(splits.train_df)} | val={len(splits.val_df)} | "
        f"test={len(splits.test_df)} | classes={len(splits.label_names)}"
    )
    if args.prepare_only:
        return 0

    if args.experiments:
        selected_ids = list(args.experiments)
    elif args.retrain:
        selected_ids = list(RETRAIN_EXPERIMENTS)
    else:
        selected_ids = list(ALL_EXPERIMENTS)

    has_stage2 = any(eid in {"exp3_late_fusion", "exp4_concat_mlp", "exp5_gmu_fusion"} for eid in selected_ids)
    need_stage1_checkpoints = args.save_checkpoints or has_stage2

    base_class_count = len(UPMC_FOOD101_LABELS)
    expanded_guardrail = (
        len(splits.label_names) > base_class_count
        and has_stage2
        and ("exp1_vision_only" not in selected_ids)
    )
    if expanded_guardrail and not args.joint_finetune and not args.retrain:
        print(
            "[Guardrail] Expanded classes detected (>101) without exp1_vision_only; "
            "enforcing --joint-finetune (freeze_backbones=False, aux_loss_weight=0.2)."
        )
    joint_finetune = bool(args.joint_finetune or args.retrain or expanded_guardrail)

    presets = get_ablation_presets(
        vision_backbone=args.vision_backbone,
        vision_arch=args.vision_arch,
        image_size=args.image_size,
        attr_loss_weight=args.attr_loss_weight,
        text_backbone=args.text_backbone,
        text_arch=args.text_arch,
        epochs_unimodal=args.epochs_unimodal,
        epochs_text=args.epochs_text,
        epochs_fusion=args.epochs_fusion,
        num_workers=args.num_workers,
        subset=args.subset,
        seed=args.seed,
        freeze_backbones=(not joint_finetune),
        num_classes=len(splits.label_names),
        max_len=args.max_len,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )

    run_dir = create_timestamped_run_dir(
        base_dir=args.runs_dir,
        create_checkpoints_subdir=need_stage1_checkpoints,
    )
    (run_dir / "labels.json").write_text(
        json.dumps(list(splits.label_names), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    ckpt_dir = (run_dir / "checkpoints") if need_stage1_checkpoints else None
    reports_dir = run_dir / "reports"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"[Runtime] device={gpu_name} | run_dir={run_dir}")

    need_text_tokenizer = any(presets[eid].modality in {"text", "fusion"} for eid in selected_ids)
    tokenizer = _load_tokenizer(args.text_backbone) if need_text_tokenizer else None
    vision_ckpt_path: Path | None = args.vision_ckpt
    if args.retrain and vision_ckpt_path is None:
        if args.fresh_vision:
            print("[Retrain] --fresh-vision enabled: training Vision fresh from ImageNet.")
        else:
            vision_ckpt_path = _find_latest_vision_checkpoint(
                args.runs_dir,
                args.vision_backbone,
                max_num_classes=len(splits.label_names),
                expected_num_attributes=presets["exp1_vision_only"].num_attributes,
            )
            if vision_ckpt_path is not None:
                print(f"[Retrain] Auto-discovered vision checkpoint: {vision_ckpt_path}")
            else:
                print(
                    f"[Retrain] No existing {args.vision_backbone} exp1_vision_only.pt found; "
                    "training vision from ImageNet."
                )
    text_ckpt_path: Path | None = args.text_ckpt
    fusion_ckpt_path: Path | None = args.fusion_ckpt

    results: list[ExperimentResult] = []
    for exp_id in selected_ids:
        cfg = presets[exp_id]
        if (
            cfg.modality == "fusion"
            and fusion_ckpt_path is None
            and (vision_ckpt_path is None or text_ckpt_path is None)
        ):
            print(
                f"[Warning] Running {exp_id} without both Stage-1 checkpoints "
                "(include exp1_vision_only and exp2_text_only or pass --vision-ckpt / --text-ckpt "
                "for domain-adapted Stage-1 encoders)."
            )

        exp_ckpt_dir = (
            ckpt_dir
            if (args.save_checkpoints or cfg.modality in {"vision", "text"})
            else None
        )
        res = run_experiment(
            cfg=cfg,
            splits=splits,
            data_root=upmc_root,
            tokenizer=tokenizer,
            device=device,
            checkpoint_dir=exp_ckpt_dir,
            vision_ckpt_path=vision_ckpt_path if cfg.modality in {"vision", "fusion"} else None,
            text_ckpt_path=text_ckpt_path if cfg.modality in {"text", "fusion"} else None,
            fusion_ckpt_path=fusion_ckpt_path if cfg.modality == "fusion" else None,
            verbose=True,
        )
        results.append(res)

        if exp_id == "exp1_vision_only" and res.checkpoint_path is not None:
            vision_ckpt_path = res.checkpoint_path
        elif exp_id == "exp2_text_only" and res.checkpoint_path is not None:
            text_ckpt_path = res.checkpoint_path

    summary_csv, history_csv, gmu_csv = save_ablation_reports(results, output_dir=reports_dir)
    print("\n=== Ablation Summary ===")
    print(format_ablation_table(summary_csv))
    print(
        f"\nSaved reports:\n"
        f"  summary: {summary_csv}\n"
        f"  history: {history_csv}\n"
        f"  gmu:     {gmu_csv if gmu_csv else 'N/A'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

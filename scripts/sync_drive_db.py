from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feedback_db import (  # noqa: E402
    DEFAULT_BLOB_DB_FILENAME,
    DEFAULT_DB_FILENAME,
    DEFAULT_DRIVE_CONFIG_PATH,
    build_summary_and_new_class_payloads,
    clean_train_cache,
    compute_file_sha1,
    drive_file_url,
    drive_folder_url,
    export_master_jsonl,
    export_sheets_csv,
    get_feedback_stats,
    get_missing_blob_records,
    hydrate_train_cache,
    import_images_into_blob_db,
    import_jsonl_to_db,
    list_all_records,
    list_unsynced_records,
    mark_records_synced,
    row_to_sheet_values,
    spreadsheet_url,
)
from src.labels import normalize_label_slug  # noqa: E402


def _resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    fb_dir = Path(args.feedback_dir)
    db_path = Path(args.db_path) if getattr(args, "db_path", None) else (fb_dir / DEFAULT_DB_FILENAME)
    staging_dir = Path(args.staging_dir) if getattr(args, "staging_dir", None) else (fb_dir / ".staging")
    return fb_dir, db_path, staging_dir


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    return data if isinstance(data, dict) else {}


def _save_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def cmd_ingest(args: argparse.Namespace) -> int:
    fb_dir, db_path, _ = _resolve_paths(args)
    summary = import_jsonl_to_db(fb_dir, db_path=db_path)
    stats = get_feedback_stats(fb_dir, db_path=db_path)

    rows = list_all_records(db_path)
    known_names = {str(r["image_filename"]) for r in rows}
    known_sha1s = {str(r["image_sha1"]) for r in rows if str(r.get("image_sha1") or "")}

    orphans: list[dict[str, Any]] = []
    images_dir = fb_dir / "images"
    if images_dir.is_dir():
        for img in sorted(images_dir.iterdir()):
            if not img.is_file():
                continue
            if img.name not in known_names:
                sha1 = compute_file_sha1(img)
                orphans.append(
                    {
                        "filename": img.name,
                        "bytes": int(img.stat().st_size),
                        "sha1": sha1,
                        "is_duplicate_of_db_record": sha1 in known_sha1s,
                    }
                )

    blob_pack = {"imported": 0, "already_present": 0, "total_blobs": 0}
    if images_dir.is_dir():
        blob_pack = import_images_into_blob_db(
            fb_dir / DEFAULT_BLOB_DB_FILENAME,
            images_dirs=(images_dir,),
        )

    result = {
        "db_path": str(db_path),
        "ingest": summary,
        "blob_pack": blob_pack,
        "stats": {
            "total": stats.total,
            "synced_drive": stats.synced_drive,
            "local_pending": stats.local_pending,
            "manual_total": stats.manual_total,
            "auto_total": stats.auto_total,
            "correct": stats.correct,
            "incorrect": stats.incorrect,
            "new_class_records": stats.new_class_records,
        },
        "orphans": orphans,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def cmd_prepare_upload(args: argparse.Namespace) -> int:
    fb_dir, db_path, staging_dir = _resolve_paths(args)
    if (fb_dir / "feedback.jsonl").is_file():
        import_jsonl_to_db(fb_dir, db_path=db_path)

    unsynced = list_unsynced_records(db_path)
    config = _load_json_dict(Path(args.config))
    existing_archives = config.get("archives", {}) if isinstance(config.get("archives"), dict) else {}

    manual_files: list[dict[str, Any]] = []
    auto_buckets: dict[str, list[dict[str, Any]]] = {}
    missing_local_files: list[str] = []

    for row in unsynced:
        fname = str(row["image_filename"])
        local_img = fb_dir / "images" / fname
        if not local_img.is_file():
            missing_local_files.append(fname)
            continue

        if row["source"] == "auto_collector":
            slug = normalize_label_slug(str(row["true_label"])) or "unknown"
            auto_buckets.setdefault(slug, []).append(row)
        else:
            manual_files.append(
                {
                    "record_id": str(row["record_id"]),
                    "image_filename": fname,
                    "true_label": str(row["true_label"]),
                    "image_sha1": str(row["image_sha1"]),
                    "image_bytes": int(row["image_bytes"] or local_img.stat().st_size),
                    "local_path": str(local_img.resolve()),
                }
            )

    archives_out_dir = staging_dir / "archives"
    archives_out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    archive_files: list[dict[str, Any]] = []

    for slug in sorted(auto_buckets):
        bucket = auto_buckets[slug]
        base_name = f"auto_{slug}.zip"
        archive_name = f"auto_{slug}_{stamp}.zip" if base_name in existing_archives else base_name
        zip_path = archives_out_dir / archive_name

        seen_in_zip: set[str] = set()
        record_ids: list[str] = []
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for row in sorted(bucket, key=lambda r: str(r["image_filename"])):
                fname = str(row["image_filename"])
                local_img = fb_dir / "images" / fname
                record_ids.append(str(row["record_id"]))
                if fname not in seen_in_zip and local_img.is_file():
                    zf.write(local_img, arcname=fname)
                    seen_in_zip.add(fname)

        archive_files.append(
            {
                "archive_name": archive_name,
                "slug": slug,
                "local_path": str(zip_path.resolve()),
                "image_count": len(seen_in_zip),
                "record_count": len(record_ids),
                "record_ids": record_ids,
                "bytes": int(zip_path.stat().st_size),
            }
        )

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "feedback_dir": str(fb_dir.resolve()),
        "db_path": str(db_path.resolve()),
        "total_unsynced": len(unsynced),
        "manual_count": len(manual_files),
        "archive_count": len(archive_files),
        "missing_local_files": missing_local_files,
        "manual_files": manual_files,
        "archive_files": archive_files,
    }
    manifest_path = _save_json(staging_dir / "upload_manifest.json", manifest)
    print(
        json.dumps(
            {
                "manifest_path": str(manifest_path),
                "total_unsynced": len(unsynced),
                "manual_count": len(manual_files),
                "archive_count": len(archive_files),
                "missing_local_files": missing_local_files,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_mark_synced(args: argparse.Namespace) -> int:
    fb_dir, db_path, staging_dir = _resolve_paths(args)
    results_path = Path(args.results) if args.results else (staging_dir / "upload_results.json")
    results = _load_json_dict(results_path)
    config_path = Path(args.config)
    config = _load_json_dict(config_path)

    id_fields = {
        "project_folder_id": args.project_folder_id,
        "db_folder_id": args.db_folder_id,
        "images_folder_id": args.images_folder_id,
        "manual_folder_id": args.manual_folder_id,
        "archives_folder_id": args.archives_folder_id,
        "spreadsheet_id": args.spreadsheet_id,
        "sqlite_file_id": args.sqlite_file_id or results.get("sqlite_file_id"),
        "master_jsonl_file_id": args.master_jsonl_file_id or results.get("master_jsonl_file_id"),
    }
    for key, val in id_fields.items():
        if val:
            config[key] = str(val).strip()

    if config.get("project_folder_id"):
        config["project_folder_url"] = drive_folder_url(config["project_folder_id"])
    if config.get("spreadsheet_id"):
        config["spreadsheet_url"] = spreadsheet_url(config["spreadsheet_id"])

    now_iso = datetime.now(timezone.utc).isoformat()
    updates: list[dict[str, Any]] = []
    synced_ids: set[str] = set()

    for item in results.get("manual_results", []) or []:
        rid = str(item.get("record_id", "") or "").strip()
        fid = str(item.get("file_id", "") or "").strip()
        if not rid or not fid:
            continue
        updates.append(
            {
                "record_id": rid,
                "drive_file_id": fid,
                "drive_url": drive_file_url(fid),
                "storage_mode": "drive_manual",
                "archive_name": "",
                "synced_at": now_iso,
            }
        )
        synced_ids.add(rid)

    archives_cfg = config.get("archives", {})
    if not isinstance(archives_cfg, dict):
        archives_cfg = {}

    for arch in results.get("archive_results", []) or []:
        arch_name = str(arch.get("archive_name", "") or "").strip()
        slug = str(arch.get("slug", "") or "").strip()
        fid = str(arch.get("file_id", "") or "").strip()
        rids = [str(x).strip() for x in (arch.get("record_ids") or []) if str(x).strip()]
        if not arch_name or not fid:
            continue
        arch_url = drive_file_url(fid)
        archives_cfg[arch_name] = {
            "slug": slug,
            "file_id": fid,
            "drive_url": arch_url,
            "record_count": len(rids),
            "updated_at": now_iso,
        }
        for rid in rids:
            updates.append(
                {
                    "record_id": rid,
                    "drive_file_id": fid,
                    "drive_url": arch_url,
                    "storage_mode": "drive_archive",
                    "archive_name": arch_name,
                    "synced_at": now_iso,
                }
            )
            synced_ids.add(rid)

    config["archives"] = archives_cfg
    config["last_synced_at"] = now_iso

    updated_count = mark_records_synced(db_path, updates, synced_at=now_iso)
    stats = get_feedback_stats(fb_dir, db_path=db_path)
    config["total_records"] = stats.total
    config["synced_records"] = stats.synced_drive
    _save_json(config_path, config)

    master_jsonl_path = staging_dir / "feedback_master.jsonl"
    registros_csv_path = staging_dir / "registros.csv"
    exported_jsonl = export_master_jsonl(db_path, master_jsonl_path)
    exported_csv = export_sheets_csv(db_path, registros_csv_path)

    all_rows = list_all_records(db_path)
    new_sheet_rows = [row_to_sheet_values(r) for r in all_rows if str(r["record_id"]) in synced_ids]
    new_rows_path = _save_json(staging_dir / "registros_new_rows.json", new_sheet_rows)

    resumen_batch, clases_batch = build_summary_and_new_class_payloads(db_path, config=config)
    resumen_path = _save_json(staging_dir / "resumen_batch.json", resumen_batch)
    clases_path = _save_json(staging_dir / "clases_nuevas_batch.json", clases_batch)

    print(
        json.dumps(
            {
                "updated_records": updated_count,
                "stats": {
                    "total": stats.total,
                    "synced_drive": stats.synced_drive,
                    "local_pending": stats.local_pending,
                },
                "config_path": str(config_path),
                "master_jsonl_path": str(master_jsonl_path),
                "exported_jsonl_rows": exported_jsonl,
                "registros_csv_path": str(registros_csv_path),
                "exported_csv_rows": exported_csv,
                "new_rows_path": str(new_rows_path),
                "new_rows_count": len(new_sheet_rows),
                "resumen_batch_path": str(resumen_path),
                "clases_nuevas_batch_path": str(clases_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_verify_and_clean(args: argparse.Namespace) -> int:
    fb_dir, db_path, staging_dir = _resolve_paths(args)
    if not db_path.is_file():
        print(f"Error: SQLite DB not found at {db_path}", file=sys.stderr)
        return 2

    rows = list_all_records(db_path)
    synced_rows = [
        r
        for r in rows
        if str(r.get("synced_at") or "").strip() and str(r.get("drive_file_id") or "").strip()
    ]
    synced_id_set = {str(r["record_id"]) for r in synced_rows}
    unsynced_rows = [r for r in rows if str(r["record_id"]) not in synced_id_set]

    synced_filenames = {str(r["image_filename"]) for r in synced_rows}
    synced_sha1s = {str(r["image_sha1"]) for r in synced_rows if str(r.get("image_sha1") or "")}
    unsynced_filenames = {str(r["image_filename"]) for r in unsynced_rows}

    images_dir = fb_dir / "images"
    before_bytes = 0
    synced_to_remove: list[Path] = []
    orphan_dups_to_remove: list[Path] = []
    orphan_unique_kept: list[dict[str, Any]] = []
    unsynced_kept: list[str] = []

    if images_dir.is_dir():
        for img in sorted(images_dir.iterdir()):
            if not img.is_file():
                continue
            size = int(img.stat().st_size)
            before_bytes += size
            if img.name in synced_filenames and img.name not in unsynced_filenames:
                synced_to_remove.append(img)
            elif img.name in unsynced_filenames:
                unsynced_kept.append(img.name)
            else:
                sha1 = compute_file_sha1(img)
                if sha1 and sha1 in synced_sha1s:
                    orphan_dups_to_remove.append(img)
                else:
                    orphan_unique_kept.append(
                        {"filename": img.name, "bytes": size, "sha1": sha1}
                    )

    removed_images = 0
    removed_orphan_dups = 0
    if args.confirm_clean:
        for p in orphan_dups_to_remove:
            p.unlink(missing_ok=True)
            removed_orphan_dups += 1
        if (not getattr(args, "no_pack_blobs", False)) and images_dir.is_dir():
            import_images_into_blob_db(
                fb_dir / DEFAULT_BLOB_DB_FILENAME,
                images_dirs=(images_dir,),
            )
        for p in synced_to_remove:
            p.unlink(missing_ok=True)
            removed_images += 1

        jsonl_path = fb_dir / "feedback.jsonl"
        if jsonl_path.is_file():
            kept_lines: list[str] = []
            for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    kept_lines.append(line)
                    continue
                if not isinstance(payload, dict):
                    kept_lines.append(line)
                    continue
                rel_clean = str(payload.get("image_rel_path", "") or "").replace("\\", "/")
                fname = Path(rel_clean).name
                if fname in unsynced_filenames or fname not in synced_filenames:
                    kept_lines.append(line)
            tmp_jsonl = jsonl_path.with_suffix(".jsonl.tmp")
            tmp_jsonl.write_text(
                ("\n".join(kept_lines) + "\n") if kept_lines else "",
                encoding="utf-8",
            )
            os.replace(tmp_jsonl, jsonl_path)

        if args.remove_staging and staging_dir.exists():
            shutil.rmtree(staging_dir)

        after_bytes = 0
        if images_dir.is_dir():
            after_bytes = sum(int(p.stat().st_size) for p in images_dir.iterdir() if p.is_file())
    else:
        after_bytes = before_bytes

    summary = {
        "dry_run": not bool(args.confirm_clean),
        "total_db_records": len(rows),
        "synced_db_records": len(synced_rows),
        "unsynced_db_records": len(unsynced_rows),
        "synced_images_matched": len(synced_to_remove),
        "orphan_duplicate_images_matched": len(orphan_dups_to_remove),
        "removed_synced_images": removed_images,
        "removed_orphan_duplicates": removed_orphan_dups,
        "unsynced_images_kept": unsynced_kept,
        "orphan_unique_kept": orphan_unique_kept,
        "images_mb_before": round(before_bytes / (1024 * 1024), 2),
        "images_mb_after": round(after_bytes / (1024 * 1024), 2),
        "freed_mb": round((before_bytes - after_bytes) / (1024 * 1024), 2),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_hydrate_cache(args: argparse.Namespace) -> int:
    fb_dir, db_path, staging_dir = _resolve_paths(args)
    archives_dir = Path(args.archives_dir) if args.archives_dir else (staging_dir / "drive_archives")
    manual_dir = Path(args.manual_dir) if args.manual_dir else (staging_dir / "drive_manual")
    cache_dir = Path(args.cache_dir) if args.cache_dir else (fb_dir / ".train_cache")

    summary = hydrate_train_cache(
        db_path=db_path,
        archives_dir=archives_dir,
        manual_images_dir=manual_dir,
        cache_dir=cache_dir,
        pending_feedback_dir=fb_dir,
    )
    print(json.dumps({"cache_dir": str(cache_dir), **summary}, indent=2, ensure_ascii=False))
    return 0


def cmd_clean_cache(args: argparse.Namespace) -> int:
    fb_dir, _, _ = _resolve_paths(args)
    cache_dir = Path(args.cache_dir) if args.cache_dir else (fb_dir / ".train_cache")
    removed = clean_train_cache(cache_dir)
    print(json.dumps({"cache_dir": str(cache_dir), "removed": removed}, indent=2))
    return 0


def cmd_pack_blobs(args: argparse.Namespace) -> int:
    fb_dir, db_path, staging_dir = _resolve_paths(args)
    archives_dir = Path(args.archives_dir) if args.archives_dir else (staging_dir / "drive_archives")
    manual_dir = Path(args.manual_dir) if args.manual_dir else (staging_dir / "drive_manual")
    blob_db_path = Path(args.blob_db) if args.blob_db else (fb_dir / DEFAULT_BLOB_DB_FILENAME)

    pack_summary = import_images_into_blob_db(
        blob_db_path,
        archives_dir=archives_dir,
        images_dirs=(manual_dir, fb_dir / "images"),
    )
    missing = (
        get_missing_blob_records(db_path, blob_db_path, local_images_dir=fb_dir / "images")
        if db_path.is_file()
        else []
    )

    if args.remove_staging and staging_dir.exists():
        shutil.rmtree(staging_dir)
    if args.clean_train_cache and (fb_dir / ".train_cache").exists():
        clean_train_cache(fb_dir / ".train_cache")

    blob_db_mb = round(blob_db_path.stat().st_size / (1024 * 1024), 2) if blob_db_path.is_file() else 0.0
    print(
        json.dumps(
            {
                "blob_db_path": str(blob_db_path),
                "imported": pack_summary["imported"],
                "already_present": pack_summary["already_present"],
                "total_blobs": pack_summary["total_blobs"],
                "missing_records": len(missing),
                "blob_db_mb": blob_db_mb,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_missing_blobs(args: argparse.Namespace) -> int:
    fb_dir, db_path, _ = _resolve_paths(args)
    blob_db_path = Path(args.blob_db) if args.blob_db else (fb_dir / DEFAULT_BLOB_DB_FILENAME)
    config = _load_json_dict(Path(args.config))
    archives_cfg = config.get("archives", {}) if isinstance(config.get("archives"), dict) else {}

    missing_rows = (
        get_missing_blob_records(db_path, blob_db_path, local_images_dir=fb_dir / "images")
        if db_path.is_file()
        else []
    )
    arch_map: dict[str, dict[str, Any]] = {}
    manual_files: list[dict[str, str]] = []

    for row in missing_rows:
        archive_name = str(row.get("archive_name") or "").strip()
        if archive_name:
            if archive_name not in arch_map:
                cfg_entry = archives_cfg.get(archive_name, {})
                cfg_fid = cfg_entry.get("file_id", "") if isinstance(cfg_entry, dict) else ""
                arch_map[archive_name] = {
                    "archive_name": archive_name,
                    "file_id": str(cfg_fid or row.get("drive_file_id") or "").strip(),
                    "missing_count": 0,
                }
            arch_map[archive_name]["missing_count"] += 1
        else:
            manual_files.append(
                {
                    "record_id": str(row.get("record_id") or ""),
                    "image_filename": str(row.get("image_filename") or ""),
                    "drive_file_id": str(row.get("drive_file_id") or ""),
                    "true_label": str(row.get("true_label") or ""),
                }
            )

    print(
        json.dumps(
            {
                "blob_db_path": str(blob_db_path),
                "total_missing": len(missing_rows),
                "missing_archives": list(arch_map.values()),
                "missing_manual_files": manual_files,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="SQLite + Google Drive/Sheets synchronization helper for real_world_feedback."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def _add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--feedback-dir",
            type=Path,
            default=PROJECT_ROOT / "data" / "real_world_feedback",
            help="Directorio raíz del dataset incremental de feedback.",
        )
        p.add_argument("--db-path", type=Path, default=None, help="Ruta opcional a feedback.sqlite.")
        p.add_argument("--staging-dir", type=Path, default=None, help="Directorio temporal para staging de Drive.")

    p_ingest = sub.add_parser("ingest", help="Import feedback.jsonl into feedback.sqlite idempotently.")
    _add_common(p_ingest)

    p_prep = sub.add_parser("prepare-upload", help="Stage unsynced manual photos and class ZIP archives.")
    _add_common(p_prep)
    p_prep.add_argument("--config", type=Path, default=DEFAULT_DRIVE_CONFIG_PATH, help="Ruta a drive_db_config.json.")

    p_mark = sub.add_parser("mark-synced", help="Record Drive file IDs into SQLite and export Sheets payloads.")
    _add_common(p_mark)
    p_mark.add_argument("--results", type=Path, default=None, help="JSON con IDs subidos a Drive.")
    p_mark.add_argument("--config", type=Path, default=DEFAULT_DRIVE_CONFIG_PATH, help="Ruta a drive_db_config.json.")
    p_mark.add_argument("--project-folder-id", type=str, default=None, help="ID de carpeta raíz en Google Drive.")
    p_mark.add_argument("--db-folder-id", type=str, default=None, help="ID de subcarpeta db/ en Drive.")
    p_mark.add_argument("--images-folder-id", type=str, default=None, help="ID de subcarpeta images/ en Drive.")
    p_mark.add_argument("--manual-folder-id", type=str, default=None, help="ID de subcarpeta manual/ en Drive.")
    p_mark.add_argument("--archives-folder-id", type=str, default=None, help="ID de subcarpeta archives/ en Drive.")
    p_mark.add_argument("--spreadsheet-id", type=str, default=None, help="ID de Google Sheets de tracking.")
    p_mark.add_argument("--sqlite-file-id", type=str, default=None, help="ID de feedback.sqlite en Drive.")
    p_mark.add_argument("--master-jsonl-file-id", type=str, default=None, help="ID de feedback_master.jsonl en Drive.")

    p_clean = sub.add_parser("verify-and-clean", help="Verify Drive sync and safely delete local synced images.")
    _add_common(p_clean)
    p_clean.add_argument("--confirm-clean", action="store_true", help="Aplica borrado físico de imágenes ya sincronizadas.")
    p_clean.add_argument("--remove-staging", action="store_true", help="Elimina también la carpeta de staging.")
    p_clean.add_argument("--no-pack-blobs", action="store_true", help="No empaquetar imágenes en feedback_blobs.sqlite antes de limpiar.")

    p_hyd = sub.add_parser("hydrate-cache", help="Build temporary .train_cache/ for main.py retraining.")
    _add_common(p_hyd)
    p_hyd.add_argument("--archives-dir", type=Path, default=None, help="Carpeta local con archivos ZIP de clases.")
    p_hyd.add_argument("--manual-dir", type=Path, default=None, help="Carpeta con fotos manuales descargadas.")
    p_hyd.add_argument("--cache-dir", type=Path, default=None, help="Destino de .train_cache/.")

    p_cc = sub.add_parser("clean-cache", help="Delete temporary .train_cache/ directory after training.")
    _add_common(p_cc)
    p_cc.add_argument("--cache-dir", type=Path, default=None, help="Ruta a .train_cache/ a eliminar.")

    p_pack = sub.add_parser("pack-blobs", help="Pack Drive archives/manual/local images into feedback_blobs.sqlite.")
    _add_common(p_pack)
    p_pack.add_argument("--archives-dir", type=Path, default=None, help="Carpeta con ZIPs descargados.")
    p_pack.add_argument("--manual-dir", type=Path, default=None, help="Carpeta con fotos manuales.")
    p_pack.add_argument("--blob-db", type=Path, default=None, help="Ruta a feedback_blobs.sqlite.")
    p_pack.add_argument("--remove-staging", action="store_true", help="Elimina carpeta de staging tras empaquetar.")
    p_pack.add_argument("--clean-train-cache", action="store_true", help="Elimina .train_cache/ tras empaquetar.")

    p_miss = sub.add_parser("missing-blobs", help="List SQLite records absent from feedback_blobs.sqlite and local images/.")
    _add_common(p_miss)
    p_miss.add_argument("--config", type=Path, default=DEFAULT_DRIVE_CONFIG_PATH, help="Ruta a drive_db_config.json.")
    p_miss.add_argument("--blob-db", type=Path, default=None, help="Ruta a feedback_blobs.sqlite.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "ingest": cmd_ingest,
        "prepare-upload": cmd_prepare_upload,
        "mark-synced": cmd_mark_synced,
        "verify-and-clean": cmd_verify_and_clean,
        "hydrate-cache": cmd_hydrate_cache,
        "clean-cache": cmd_clean_cache,
        "pack-blobs": cmd_pack_blobs,
        "missing-blobs": cmd_missing_blobs,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())

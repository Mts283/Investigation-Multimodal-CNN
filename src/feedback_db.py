from __future__ import annotations

import contextlib
import csv
import hashlib
import json
import shutil
import sqlite3
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT
from src.labels import UPMC_FOOD101_LABELS, normalize_label_slug

DEFAULT_DB_FILENAME = "feedback.sqlite"
DEFAULT_BLOB_DB_FILENAME = "feedback_blobs.sqlite"
SQLITE_BLOB_PREFIX = "sqlite_blob://"
DEFAULT_DRIVE_CONFIG_PATH = PROJECT_ROOT / "data" / "drive_db_config.json"

SHEETS_COLUMNS: tuple[str, ...] = (
    "record_id",
    "timestamp",
    "source",
    "run_id",
    "is_correct",
    "true_label",
    "is_new_class",
    "gmu_top1",
    "gmu_top1_conf",
    "vision_top1",
    "text_top1",
    "gate_text_pct",
    "raw_query",
    "translated_text",
    "notes",
    "image_filename",
    "image_sha1",
    "image_bytes",
    "storage_mode",
    "drive_file_id",
    "drive_url",
    "archive_name",
    "synced_at",
)

_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp"})
_KNOWN_BASE_LABELS: frozenset[str] = frozenset(normalize_label_slug(lbl) for lbl in UPMC_FOOD101_LABELS)


@dataclass(frozen=True)
class FeedbackStats:
    """Summary counts for local and Drive-synced feedback samples."""

    total: int
    synced_drive: int
    local_pending: int
    correct: int
    incorrect: int
    manual_total: int
    auto_total: int
    new_class_records: int


def compute_file_sha1(path: Path) -> str:
    """Compute SHA-1 hex digest for a file on disk, returning empty string on error."""
    try:
        h = hashlib.sha1()
        with Path(path).open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return ""


def infer_feedback_source(entry_dict: dict[str, Any], image_filename: str = "") -> str:
    """Classify a feedback row as 'auto_collector' or 'gradio_manual'."""
    run_id = str(entry_dict.get("run_id", "") or "").strip()
    notes = str(entry_dict.get("notes", "") or "").strip()
    rel_clean = str(entry_dict.get("image_rel_path", "") or "").replace("\\", "/")
    fname = image_filename or Path(rel_clean).name
    if run_id == "auto_collector" or fname.startswith("auto_") or notes == "auto_collected":
        return "auto_collector"
    return "gradio_manual"


def compute_record_id(
    timestamp: str,
    image_filename: str,
    true_label: str,
    image_sha1: str,
) -> str:
    """Generate a deterministic 16-char hex ID to guarantee idempotent imports."""
    key = f"{timestamp}|{image_filename}|{true_label}|{image_sha1}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def drive_file_url(file_id: str) -> str:
    """Build a direct Google Drive file URL from a Drive file ID."""
    fid = str(file_id or "").strip()
    return f"https://drive.google.com/file/d/{fid}/view" if fid else ""


def drive_folder_url(folder_id: str) -> str:
    """Build a direct Google Drive folder URL from a Drive folder ID."""
    fid = str(folder_id or "").strip()
    return f"https://drive.google.com/drive/folders/{fid}" if fid else ""


def spreadsheet_url(spreadsheet_id: str) -> str:
    """Build a Google Sheets URL from a spreadsheet ID."""
    sid = str(spreadsheet_id or "").strip()
    return f"https://docs.google.com/spreadsheets/d/{sid}/edit" if sid else ""


@contextlib.contextmanager
def _connect(db_path: Path):
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 30000;")
    try:
        yield conn
        if conn.in_transaction:
            conn.commit()
    except Exception:
        if conn.in_transaction:
            conn.rollback()
        raise
    finally:
        conn.close()


def parse_companion_labels(raw: Any, primary_label: str = "") -> list[str]:
    """Parse, normalize, deduplicate, and exclude primary_label from companion dish lists."""
    if raw is None:
        items: list[Any] = []
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            items = []
        elif text.startswith("["):
            try:
                decoded = json.loads(text)
                items = decoded if isinstance(decoded, list) else [decoded]
            except json.JSONDecodeError:
                items = [part for part in text.split(",")]
        else:
            items = [part for part in text.split(",")]
    elif isinstance(raw, (list, tuple, set)):
        items = list(raw)
    else:
        items = [raw]

    primary = normalize_label_slug(primary_label) if str(primary_label or "").strip() else ""
    cleaned: list[str] = []
    seen: set[str] = set()
    for val in items:
        slug = normalize_label_slug(str(val or ""))
        if not slug or slug == primary or slug in seen:
            continue
        seen.add(slug)
        cleaned.append(slug)
    return cleaned


def init_db(db_path: Path) -> Path:
    """Initialize SQLite schema, indexes, and analytical views if absent."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _connect(target) as conn:
        conn.executescript(
            """
            PRAGMA journal_mode=WAL;

            CREATE TABLE IF NOT EXISTS feedback_records (
                record_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                run_id TEXT NOT NULL DEFAULT '',
                is_correct INTEGER NOT NULL,
                true_label TEXT NOT NULL,
                companion_labels_json TEXT NOT NULL DEFAULT '[]',
                rejected_companions_json TEXT NOT NULL DEFAULT '[]',
                feedback_mode TEXT NOT NULL DEFAULT '',
                is_new_class INTEGER NOT NULL DEFAULT 0,
                gmu_top1 TEXT NOT NULL DEFAULT '',
                gmu_top1_conf REAL NOT NULL DEFAULT 0.0,
                gmu_top5_json TEXT NOT NULL DEFAULT '[]',
                vision_top1 TEXT NOT NULL DEFAULT '',
                text_top1 TEXT NOT NULL DEFAULT '',
                gate_text_pct REAL NOT NULL DEFAULT 0.0,
                raw_query TEXT NOT NULL DEFAULT '',
                translated_text TEXT NOT NULL DEFAULT '',
                notes TEXT NOT NULL DEFAULT '',
                image_rel_path TEXT NOT NULL DEFAULT '',
                image_filename TEXT NOT NULL,
                image_sha1 TEXT NOT NULL DEFAULT '',
                image_bytes INTEGER NOT NULL DEFAULT 0,
                storage_mode TEXT NOT NULL DEFAULT 'local_pending',
                drive_file_id TEXT NOT NULL DEFAULT '',
                drive_url TEXT NOT NULL DEFAULT '',
                archive_name TEXT NOT NULL DEFAULT '',
                synced_at TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_feedback_true_label
                ON feedback_records(true_label);
            CREATE INDEX IF NOT EXISTS idx_feedback_source
                ON feedback_records(source);
            CREATE INDEX IF NOT EXISTS idx_feedback_run_id
                ON feedback_records(run_id);
            CREATE INDEX IF NOT EXISTS idx_feedback_sha1
                ON feedback_records(image_sha1);
            CREATE INDEX IF NOT EXISTS idx_feedback_synced_at
                ON feedback_records(synced_at);

            CREATE VIEW IF NOT EXISTS v_summary_by_run AS
            SELECT
                run_id,
                COUNT(*) AS total_samples,
                SUM(CASE WHEN source = 'gradio_manual' THEN 1 ELSE 0 END) AS manual_samples,
                SUM(CASE WHEN is_correct = 1 THEN 1 ELSE 0 END) AS correct_count,
                SUM(CASE WHEN is_correct = 0 THEN 1 ELSE 0 END) AS incorrect_count,
                ROUND(AVG(gmu_top1_conf), 4) AS avg_top1_conf,
                ROUND(AVG(gate_text_pct), 2) AS avg_gate_text_pct
            FROM feedback_records
            GROUP BY run_id;

            CREATE VIEW IF NOT EXISTS v_new_classes_progress AS
            SELECT
                true_label,
                COUNT(*) AS total_samples,
                SUM(CASE WHEN source = 'gradio_manual' THEN 1 ELSE 0 END) AS manual_samples,
                SUM(CASE WHEN source = 'auto_collector' THEN 1 ELSE 0 END) AS auto_samples,
                MAX(archive_name) AS archive_name,
                MAX(drive_url) AS drive_url
            FROM feedback_records
            WHERE is_new_class = 1
            GROUP BY true_label
            ORDER BY true_label ASC;
            """
        )
        cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(feedback_records)").fetchall()}
        if "companion_labels_json" not in cols:
            conn.execute(
                "ALTER TABLE feedback_records ADD COLUMN companion_labels_json TEXT NOT NULL DEFAULT '[]'"
            )
        if "rejected_companions_json" not in cols:
            conn.execute(
                "ALTER TABLE feedback_records ADD COLUMN rejected_companions_json TEXT NOT NULL DEFAULT '[]'"
            )
        if "feedback_mode" not in cols:
            conn.execute(
                "ALTER TABLE feedback_records ADD COLUMN feedback_mode TEXT NOT NULL DEFAULT ''"
            )
    return target


_UPSERT_SQL = """
INSERT INTO feedback_records (
    record_id, timestamp, source, run_id, is_correct, true_label,
    companion_labels_json, rejected_companions_json, feedback_mode,
    is_new_class, gmu_top1, gmu_top1_conf, gmu_top5_json, vision_top1, text_top1, gate_text_pct,
    raw_query, translated_text, notes, image_rel_path, image_filename,
    image_sha1, image_bytes, storage_mode, drive_file_id, drive_url,
    archive_name, synced_at
) VALUES (
    ?, ?, ?, ?, ?, ?,
    ?, ?, ?,
    ?, ?, ?, ?, ?, ?, ?,
    ?, ?, ?, ?, ?,
    ?, ?, ?, ?, ?,
    ?, ?
)
ON CONFLICT(record_id) DO UPDATE SET
    timestamp = excluded.timestamp,
    source = excluded.source,
    run_id = excluded.run_id,
    is_correct = excluded.is_correct,
    true_label = excluded.true_label,
    companion_labels_json = excluded.companion_labels_json,
    rejected_companions_json = excluded.rejected_companions_json,
    feedback_mode = excluded.feedback_mode,
    is_new_class = excluded.is_new_class,
    gmu_top1 = excluded.gmu_top1,
    gmu_top1_conf = excluded.gmu_top1_conf,
    gmu_top5_json = excluded.gmu_top5_json,
    vision_top1 = excluded.vision_top1,
    text_top1 = excluded.text_top1,
    gate_text_pct = excluded.gate_text_pct,
    raw_query = excluded.raw_query,
    translated_text = excluded.translated_text,
    notes = excluded.notes,
    image_rel_path = excluded.image_rel_path,
    image_filename = excluded.image_filename,
    image_sha1 = CASE
        WHEN excluded.image_sha1 != '' THEN excluded.image_sha1
        ELSE feedback_records.image_sha1
    END,
    image_bytes = CASE
        WHEN excluded.image_bytes > 0 THEN excluded.image_bytes
        ELSE feedback_records.image_bytes
    END,
    storage_mode = CASE
        WHEN excluded.synced_at IS NOT NULL AND excluded.synced_at != ''
            THEN excluded.storage_mode
        WHEN feedback_records.synced_at IS NOT NULL AND feedback_records.synced_at != ''
            THEN feedback_records.storage_mode
        ELSE excluded.storage_mode
    END,
    drive_file_id = CASE
        WHEN excluded.drive_file_id != '' THEN excluded.drive_file_id
        ELSE feedback_records.drive_file_id
    END,
    drive_url = CASE
        WHEN excluded.drive_url != '' THEN excluded.drive_url
        ELSE feedback_records.drive_url
    END,
    archive_name = CASE
        WHEN excluded.archive_name != '' THEN excluded.archive_name
        ELSE feedback_records.archive_name
    END,
    synced_at = COALESCE(
        NULLIF(excluded.synced_at, ''),
        feedback_records.synced_at
    )
"""


def _prepare_upsert_params(
    entry_dict: dict[str, Any],
    *,
    image_path: Path | None = None,
    image_sha1: str = "",
    image_bytes: int = 0,
    source: str | None = None,
    storage_mode: str = "local_pending",
    drive_file_id: str = "",
    drive_url: str = "",
    archive_name: str = "",
    synced_at: str | None = None,
) -> tuple[str, tuple[Any, ...], str, int]:
    rel_str = str(entry_dict.get("image_rel_path", "") or "").strip().replace("\\", "/")
    image_filename = Path(rel_str).name if rel_str else (image_path.name if image_path else "")
    if not rel_str and image_filename:
        rel_str = f"images/{image_filename}"

    resolved_sha1 = str(image_sha1 or "").strip()
    resolved_bytes = int(image_bytes or 0)
    if image_path is not None:
        img_p = Path(image_path)
        if img_p.is_file():
            if not resolved_sha1:
                resolved_sha1 = compute_file_sha1(img_p)
            if resolved_bytes <= 0:
                resolved_bytes = int(img_p.stat().st_size)

    raw_label = str(entry_dict.get("true_label", "") or "").strip()
    true_label = normalize_label_slug(raw_label) or raw_label
    raw_companions = (
        entry_dict.get("companion_labels")
        if "companion_labels" in entry_dict
        else entry_dict.get("companion_labels_json")
    )
    companion_labels = parse_companion_labels(raw_companions, primary_label=true_label)
    companion_labels_json = json.dumps(companion_labels, ensure_ascii=False)

    raw_rejected = (
        entry_dict.get("rejected_companions")
        if "rejected_companions" in entry_dict
        else entry_dict.get("rejected_companions_json")
    )
    positive_set = {s for s in (true_label, *companion_labels) if s}
    rejected_companions = [
        slug
        for slug in parse_companion_labels(raw_rejected, primary_label=true_label)
        if slug not in positive_set
    ]
    rejected_companions_json = json.dumps(rejected_companions, ensure_ascii=False)
    feedback_mode = str(entry_dict.get("feedback_mode", "") or "").strip()

    if entry_dict.get("is_new_class") is not None:
        is_new_class = 1 if bool(entry_dict.get("is_new_class")) else 0
    else:
        all_targets = [s for s in (true_label, *companion_labels) if s]
        is_new_class = 1 if any(s not in _KNOWN_BASE_LABELS for s in all_targets) else 0

    timestamp = str(entry_dict.get("timestamp", "") or "").strip() or datetime.now(timezone.utc).isoformat()
    resolved_source = source or infer_feedback_source(entry_dict, image_filename=image_filename)
    record_id = str(entry_dict.get("record_id", "") or "").strip() or compute_record_id(
        timestamp=timestamp,
        image_filename=image_filename,
        true_label=true_label,
        image_sha1=resolved_sha1,
    )

    gmu_top5 = entry_dict.get("gmu_top5", [])
    if isinstance(gmu_top5, str):
        gmu_top5_json = gmu_top5
    else:
        gmu_top5_json = json.dumps(gmu_top5 or [], ensure_ascii=False)

    resolved_url = str(drive_url or "").strip() or drive_file_url(drive_file_id)
    resolved_synced = str(synced_at).strip() if synced_at else None

    params = (
        record_id,
        timestamp,
        resolved_source,
        str(entry_dict.get("run_id", "") or ""),
        1 if bool(entry_dict.get("is_correct")) else 0,
        true_label,
        companion_labels_json,
        rejected_companions_json,
        feedback_mode,
        is_new_class,
        str(entry_dict.get("gmu_top1", "") or ""),
        round(float(entry_dict.get("gmu_top1_conf", 0.0) or 0.0), 6),
        gmu_top5_json,
        str(entry_dict.get("vision_top1", "") or ""),
        str(entry_dict.get("text_top1", "") or ""),
        round(float(entry_dict.get("gate_text_pct", 0.0) or 0.0), 3),
        str(entry_dict.get("raw_query", "") or ""),
        str(entry_dict.get("translated_text", "") or ""),
        str(entry_dict.get("notes", "") or ""),
        rel_str,
        image_filename,
        resolved_sha1,
        resolved_bytes,
        storage_mode,
        str(drive_file_id or ""),
        resolved_url,
        str(archive_name or ""),
        resolved_synced,
    )
    return record_id, params, resolved_sha1, resolved_bytes


def upsert_feedback_record(
    db_path: Path,
    entry_dict: dict[str, Any],
    *,
    image_path: Path | None = None,
    image_sha1: str = "",
    image_bytes: int = 0,
    source: str | None = None,
    storage_mode: str = "local_pending",
    drive_file_id: str = "",
    drive_url: str = "",
    archive_name: str = "",
    synced_at: str | None = None,
) -> str:
    """Insert or update a feedback record in SQLite, preserving existing Drive sync metadata."""
    target_db = init_db(db_path)
    record_id, params, _, _ = _prepare_upsert_params(
        entry_dict,
        image_path=image_path,
        image_sha1=image_sha1,
        image_bytes=image_bytes,
        source=source,
        storage_mode=storage_mode,
        drive_file_id=drive_file_id,
        drive_url=drive_url,
        archive_name=archive_name,
        synced_at=synced_at,
    )
    with _connect(target_db) as conn:
        conn.execute(_UPSERT_SQL, params)
    return record_id


def import_jsonl_to_db(feedback_dir: Path, db_path: Path | None = None) -> dict[str, int]:
    """Import valid rows from feedback.jsonl into SQLite idempotently."""
    root = Path(feedback_dir)
    target_db = Path(db_path) if db_path is not None else (root / DEFAULT_DB_FILENAME)
    init_db(target_db)

    jsonl_path = root / "feedback.jsonl"
    if not jsonl_path.is_file():
        stats = get_feedback_stats(root, db_path=target_db)
        return {"imported": 0, "skipped": 0, "total_in_db": stats.total}

    imported = 0
    skipped = 0

    with _connect(target_db) as conn:
        existing_rows = {
            (str(r["timestamp"]), str(r["image_filename"]), str(r["true_label"])): (
                str(r["record_id"]),
                str(r["image_sha1"]),
                int(r["image_bytes"] or 0),
            )
            for r in conn.execute(
                "SELECT record_id, timestamp, image_filename, true_label, image_sha1, image_bytes FROM feedback_records"
            )
        }

        with jsonl_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                if not isinstance(payload, dict):
                    skipped += 1
                    continue

                raw_label = str(payload.get("true_label", "") or "").strip()
                true_label = normalize_label_slug(raw_label)
                if not true_label:
                    skipped += 1
                    continue

                rel_raw = str(payload.get("image_rel_path", "") or "").strip().replace("\\", "/")
                if not rel_raw:
                    skipped += 1
                    continue

                candidate = Path(rel_raw)
                img_path = candidate if candidate.is_absolute() else (root / candidate)
                timestamp = str(payload.get("timestamp", "") or "").strip()
                existing_match = existing_rows.get((timestamp, img_path.name, true_label))
                if not img_path.is_file() and existing_match is None:
                    skipped += 1
                    continue

                extra_kwargs: dict[str, Any] = {}
                payload_to_upsert = dict(payload)
                if existing_match is not None and not img_path.is_file():
                    payload_to_upsert["record_id"] = existing_match[0]
                    extra_kwargs["image_sha1"] = existing_match[1]
                    extra_kwargs["image_bytes"] = existing_match[2]

                rid, params, r_sha1, r_bytes = _prepare_upsert_params(
                    payload_to_upsert,
                    image_path=img_path if img_path.is_file() else None,
                    **extra_kwargs,
                )
                conn.execute(_UPSERT_SQL, params)
                existing_rows.setdefault((timestamp, img_path.name, true_label), (rid, r_sha1, r_bytes))
                imported += 1

    stats = get_feedback_stats(root, db_path=target_db)
    return {"imported": imported, "skipped": skipped, "total_in_db": stats.total}


def _stats_from_jsonl(jsonl_path: Path) -> FeedbackStats:
    if not jsonl_path.is_file():
        return FeedbackStats(0, 0, 0, 0, 0, 0, 0, 0)

    total = 0
    correct = 0
    incorrect = 0
    manual = 0
    auto = 0
    new_cls = 0
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue
            total += 1
            if payload.get("is_correct"):
                correct += 1
            else:
                incorrect += 1
            if infer_feedback_source(payload) == "auto_collector":
                auto += 1
            else:
                manual += 1
            if payload.get("is_new_class"):
                new_cls += 1

    return FeedbackStats(
        total=total,
        synced_drive=0,
        local_pending=total,
        correct=correct,
        incorrect=incorrect,
        manual_total=manual,
        auto_total=auto,
        new_class_records=new_cls,
    )


def get_feedback_stats(
    feedback_dir: Path,
    db_path: Path | None = None,
) -> FeedbackStats:
    """Return aggregate feedback counts from SQLite (or JSONL fallback when DB absent)."""
    root = Path(feedback_dir)
    target_db = Path(db_path) if db_path is not None else (root / DEFAULT_DB_FILENAME)
    if not target_db.is_file():
        return _stats_from_jsonl(root / "feedback.jsonl")

    try:
        with _connect(target_db) as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN synced_at IS NOT NULL AND synced_at != '' THEN 1 ELSE 0 END) AS synced_drive,
                    SUM(CASE WHEN synced_at IS NULL OR synced_at = '' THEN 1 ELSE 0 END) AS local_pending,
                    SUM(CASE WHEN is_correct = 1 THEN 1 ELSE 0 END) AS correct,
                    SUM(CASE WHEN is_correct = 0 THEN 1 ELSE 0 END) AS incorrect,
                    SUM(CASE WHEN source = 'gradio_manual' THEN 1 ELSE 0 END) AS manual_total,
                    SUM(CASE WHEN source = 'auto_collector' THEN 1 ELSE 0 END) AS auto_total,
                    SUM(CASE WHEN is_new_class = 1 THEN 1 ELSE 0 END) AS new_class_records
                FROM feedback_records
                """
            ).fetchone()
    except sqlite3.OperationalError:
        return FeedbackStats(0, 0, 0, 0, 0, 0, 0, 0)

    if row is None:
        return FeedbackStats(0, 0, 0, 0, 0, 0, 0, 0)

    return FeedbackStats(
        total=int(row["total"] or 0),
        synced_drive=int(row["synced_drive"] or 0),
        local_pending=int(row["local_pending"] or 0),
        correct=int(row["correct"] or 0),
        incorrect=int(row["incorrect"] or 0),
        manual_total=int(row["manual_total"] or 0),
        auto_total=int(row["auto_total"] or 0),
        new_class_records=int(row["new_class_records"] or 0),
    )


def get_known_hashes_and_texts(
    feedback_dir: Path,
    target_slug: str | None = None,
    db_path: Path | None = None,
) -> tuple[int, set[str], set[str]]:
    """Query SQLite for class sample count, used texts, and seen image SHA-1 hashes."""
    root = Path(feedback_dir)
    target_db = Path(db_path) if db_path is not None else (root / DEFAULT_DB_FILENAME)
    if not target_db.is_file():
        return 0, set(), set()

    slug_norm = normalize_label_slug(target_slug) if target_slug else ""
    count_for_slug = 0
    used_texts: set[str] = set()
    seen_hashes: set[str] = set()

    try:
        with _connect(target_db) as conn:
            for row in conn.execute(
                "SELECT true_label, raw_query, translated_text, image_sha1 FROM feedback_records"
            ):
                if slug_norm and normalize_label_slug(str(row["true_label"] or "")) == slug_norm:
                    count_for_slug += 1
                for col in ("translated_text", "raw_query"):
                    txt = str(row[col] or "").strip()
                    if txt:
                        used_texts.add(txt)
                sha1 = str(row["image_sha1"] or "").strip()
                if sha1:
                    seen_hashes.add(sha1)
    except sqlite3.OperationalError:
        return 0, set(), set()

    return count_for_slug, used_texts, seen_hashes


def list_unsynced_records(db_path: Path) -> list[dict[str, Any]]:
    """Return all SQLite rows that have not yet been synced to Google Drive."""
    target_db = Path(db_path)
    if not target_db.is_file():
        return []
    try:
        with _connect(target_db) as conn:
            rows = conn.execute(
                """
                SELECT * FROM feedback_records
                WHERE synced_at IS NULL OR synced_at = ''
                ORDER BY timestamp ASC, record_id ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.OperationalError:
        return []


def list_all_records(db_path: Path) -> list[dict[str, Any]]:
    """Return all SQLite feedback rows ordered chronologically."""
    target_db = Path(db_path)
    if not target_db.is_file():
        return []
    try:
        with _connect(target_db) as conn:
            rows = conn.execute(
                "SELECT * FROM feedback_records ORDER BY timestamp ASC, record_id ASC"
            ).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.OperationalError:
        return []


def mark_records_synced(
    db_path: Path,
    updates: list[dict[str, Any]],
    synced_at: str | None = None,
) -> int:
    """Update sync metadata (Drive file ID, URL, storage mode, archive) for uploaded rows."""
    target_db = Path(db_path)
    if not target_db.is_file() or not updates:
        return 0

    default_ts = synced_at or datetime.now(timezone.utc).isoformat()
    updated = 0
    with _connect(target_db) as conn:
        for upd in updates:
            rid = str(upd.get("record_id", "") or "").strip()
            fid = str(upd.get("drive_file_id", "") or "").strip()
            if not rid or not fid:
                continue
            url = str(upd.get("drive_url", "") or "").strip() or drive_file_url(fid)
            mode = str(upd.get("storage_mode", "") or "drive_manual").strip()
            archive = str(upd.get("archive_name", "") or "").strip()
            ts = str(upd.get("synced_at", "") or default_ts).strip()
            cur = conn.execute(
                """
                UPDATE feedback_records
                SET storage_mode = ?,
                    drive_file_id = ?,
                    drive_url = ?,
                    archive_name = ?,
                    synced_at = ?
                WHERE record_id = ?
                """,
                (mode, fid, url, archive, ts, rid),
            )
            updated += int(cur.rowcount or 0)
        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
    return updated


def export_master_jsonl(db_path: Path, out_jsonl: Path) -> int:
    """Export SQLite records to FeedbackEntry-compatible JSONL for main.py retraining."""
    rows = list_all_records(db_path)
    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            try:
                gmu_top5 = json.loads(row.get("gmu_top5_json") or "[]")
            except json.JSONDecodeError:
                gmu_top5 = []
            filename = str(row["image_filename"])
            true_lbl = str(row["true_label"])
            payload = {
                "timestamp": str(row["timestamp"]),
                "run_id": str(row["run_id"]),
                "image_rel_path": f"images/{filename}",
                "raw_query": str(row["raw_query"]),
                "translated_text": str(row["translated_text"]),
                "gmu_top1": str(row["gmu_top1"]),
                "gmu_top1_conf": float(row["gmu_top1_conf"] or 0.0),
                "gmu_top5": gmu_top5,
                "vision_top1": str(row["vision_top1"]),
                "text_top1": str(row["text_top1"]),
                "gate_text_pct": float(row["gate_text_pct"] or 0.0),
                "is_correct": bool(row["is_correct"]),
                "true_label": true_lbl,
                "companion_labels": parse_companion_labels(
                    row.get("companion_labels_json"),
                    primary_label=true_lbl,
                ),
                "rejected_companions": parse_companion_labels(
                    row.get("rejected_companions_json"),
                    primary_label=true_lbl,
                ),
                "feedback_mode": str(row.get("feedback_mode") or ""),
                "is_new_class": bool(row["is_new_class"]),
                "notes": str(row["notes"]),
            }
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            count += 1
    return count


def _sanitize_cell_text(val: object) -> str:
    cleaned = " ".join(str(val or "").replace("\r", " ").replace("\n", " ").split())
    if cleaned and cleaned[0] in ("=", "+", "-", "@"):
        return f"'{cleaned}"
    return cleaned


def row_to_sheet_values(row: dict[str, Any]) -> list[Any]:
    """Convert one SQLite feedback row into the 23-column Registros sheet row."""
    return [
        str(row["record_id"]),
        str(row["timestamp"]),
        str(row["source"]),
        str(row["run_id"]),
        "TRUE" if bool(row["is_correct"]) else "FALSE",
        str(row["true_label"]),
        "TRUE" if bool(row["is_new_class"]) else "FALSE",
        str(row["gmu_top1"]),
        round(float(row["gmu_top1_conf"] or 0.0), 6),
        str(row["vision_top1"]),
        str(row["text_top1"]),
        round(float(row["gate_text_pct"] or 0.0), 3),
        _sanitize_cell_text(row["raw_query"]),
        _sanitize_cell_text(row["translated_text"]),
        _sanitize_cell_text(row["notes"]),
        str(row["image_filename"]),
        str(row["image_sha1"]),
        int(row["image_bytes"] or 0),
        str(row["storage_mode"]),
        str(row["drive_file_id"]),
        str(row["drive_url"]),
        str(row["archive_name"]),
        str(row.get("synced_at") or ""),
    ]


def export_sheets_csv(db_path: Path, out_csv: Path) -> int:
    """Export all feedback rows as a clean UTF-8 CSV matching SHEETS_COLUMNS."""
    rows = list_all_records(db_path)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(list(SHEETS_COLUMNS))
        for row in rows:
            writer.writerow(row_to_sheet_values(row))
    return len(rows)


def build_summary_and_new_class_payloads(
    db_path: Path,
    config: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate gsheets mutate batch JSON payloads for Resumen_Metricas and Clases_Nuevas."""
    rows = list_all_records(db_path)
    cfg = config or {}
    archives_cfg = cfg.get("archives", {}) if isinstance(cfg, dict) else {}

    run_ids = sorted({str(r["run_id"]) for r in rows if str(r.get("run_id", "")).strip()})
    manual_labels = sorted(
        {
            str(r["true_label"])
            for r in rows
            if r.get("source") == "gradio_manual" and str(r.get("true_label", "")).strip()
        }
    )

    slug_archive_urls: dict[str, str] = {}
    if isinstance(archives_cfg, dict):
        for arch_info in archives_cfg.values():
            if isinstance(arch_info, dict):
                s = str(arch_info.get("slug") or "")
                u = str(arch_info.get("drive_url") or "")
                if s and u:
                    slug_archive_urls[s] = u

    new_class_urls: dict[str, str] = {}
    for r in rows:
        if bool(r.get("is_new_class")):
            slug = str(r["true_label"])
            if not slug:
                continue
            arch_name = str(r.get("archive_name") or "")
            arch_info = archives_cfg.get(arch_name, {}) if isinstance(archives_cfg, dict) else {}
            arch_url = (
                str(arch_info.get("drive_url") or "")
                or slug_archive_urls.get(slug, "")
                or (str(r.get("drive_url") or "") if arch_name else "")
            )
            if arch_url:
                new_class_urls[slug] = arch_url
            elif slug not in new_class_urls:
                new_class_urls[slug] = str(r.get("drive_url") or "")

    resumen_rows: list[list[Any]] = [
        ["Métrica", "Valor", "Detalle"],
        ["Total de registros", "=COUNTA(Registros!A2:A)", "Muestras totales en la base de datos"],
        ["Pruebas manuales (App)", '=COUNTIF(Registros!C2:C,"gradio_manual")', "Evaluaciones registradas desde Gradio"],
        ["Muestras auto-recolectadas", '=COUNTIF(Registros!C2:C,"auto_collector")', "Imágenes curadas para expandir clases"],
        ["Aciertos manuales", '=COUNTIFS(Registros!C2:C,"gradio_manual",Registros!E2:E,TRUE)', "Predicciones Top-1 marcadas como correctas"],
        ["Fallos manuales", '=COUNTIFS(Registros!C2:C,"gradio_manual",Registros!E2:E,FALSE)', "Predicciones Top-1 marcadas como incorrectas"],
        ["Tasa de acierto manual", "=IF(B3>0,B5/B3,0)", "Proporción de aciertos sobre pruebas manuales"],
        ["Confianza media en aciertos (manual)", '=IFERROR(AVERAGEIFS(Registros!I2:I,Registros!C2:C,"gradio_manual",Registros!E2:E,TRUE),0)', "Confianza GMU Top-1 promedio al acertar"],
        ["Confianza media en fallos (manual)", '=IFERROR(AVERAGEIFS(Registros!I2:I,Registros!C2:C,"gradio_manual",Registros!E2:E,FALSE),0)', "Confianza GMU Top-1 promedio al fallar"],
        ["Peso promedio Texto GMU (manual)", '=IFERROR(AVERAGEIFS(Registros!L2:L,Registros!C2:C,"gradio_manual"),0)', "Porcentaje promedio de compuerta z hacia Texto"],
        ["Registros de clases nuevas", "=COUNTIF(Registros!G2:G,TRUE)", "Muestras fuera de las 101 clases base de UPMC"],
        [],
        ["Resumen por Modelo / Origen (run_id)", "", "", "", "", "", ""],
        ["run_id", "Total", "Manuales", "Aciertos", "Fallos", "Tasa Acierto (Manual)", "Confianza Media"],
    ]

    for idx, rid in enumerate(run_ids):
        r = 15 + idx
        resumen_rows.append(
            [
                rid,
                f"=COUNTIF(Registros!D$2:D,A{r})",
                f'=COUNTIFS(Registros!D$2:D,A{r},Registros!C$2:C,"gradio_manual")',
                f'=COUNTIFS(Registros!D$2:D,A{r},Registros!C$2:C,"gradio_manual",Registros!E$2:E,TRUE)',
                f'=COUNTIFS(Registros!D$2:D,A{r},Registros!C$2:C,"gradio_manual",Registros!E$2:E,FALSE)',
                f"=IF(C{r}>0,D{r}/C{r},0)",
                f'=IFERROR(AVERAGEIFS(Registros!I$2:I,Registros!D$2:D,A{r},Registros!C$2:C,"gradio_manual"),0)',
            ]
        )

    resumen_rows.append([])
    resumen_rows.append(["Resumen por Plato Evaluado (Manual)", "", "", "", ""])
    resumen_rows.append(["Clase Real", "Total Manual", "Aciertos", "Fallos", "Tasa Acierto"])
    label_start_row = len(resumen_rows) + 1
    for idx, lbl in enumerate(manual_labels):
        r = label_start_row + idx
        resumen_rows.append(
            [
                lbl,
                f'=COUNTIFS(Registros!F$2:F,A{r},Registros!C$2:C,"gradio_manual")',
                f'=COUNTIFS(Registros!F$2:F,A{r},Registros!C$2:C,"gradio_manual",Registros!E$2:E,TRUE)',
                f'=COUNTIFS(Registros!F$2:F,A{r},Registros!C$2:C,"gradio_manual",Registros!E$2:E,FALSE)',
                f"=IF(B{r}>0,C{r}/B{r},0)",
            ]
        )

    resumen_batch = [
        {
            "op": "write",
            "range": "Resumen_Metricas!A1",
            "data": resumen_rows,
        }
    ]

    clases_rows: list[list[Any]] = [
        [
            "Clase Nueva",
            "Total Muestras",
            "Manuales",
            "Auto-recolectadas",
            "Umbral Mínimo",
            "Faltantes",
            "Estado",
            "Archivo en Drive",
        ]
    ]
    for idx, slug in enumerate(sorted(new_class_urls)):
        r = 2 + idx
        clases_rows.append(
            [
                slug,
                f"=COUNTIF(Registros!F$2:F,A{r})",
                f'=COUNTIFS(Registros!F$2:F,A{r},Registros!C$2:C,"gradio_manual")',
                f'=COUNTIFS(Registros!F$2:F,A{r},Registros!C$2:C,"auto_collector")',
                10,
                f"=MAX(0,E{r}-B{r})",
                f'=IF(B{r}>=E{r},"Lista para entrenar","Faltan "&F{r})',
                new_class_urls[slug],
            ]
        )

    clases_batch = [
        {
            "op": "write",
            "range": "Clases_Nuevas!A1",
            "data": clases_rows,
        }
    ]
    return resumen_batch, clases_batch


def hydrate_train_cache(
    db_path: Path,
    archives_dir: Path,
    manual_images_dir: Path,
    cache_dir: Path,
    pending_feedback_dir: Path | None = None,
) -> dict[str, int]:
    """Reconstruct a local training cache (.train_cache) from Drive archives, manual images, and SQLite."""
    cache_root = Path(cache_dir)
    cache_images = cache_root / "images"
    cache_images.mkdir(parents=True, exist_ok=True)

    arch_root = Path(archives_dir)
    if arch_root.is_dir():
        for zpath in sorted(arch_root.glob("*.zip")):
            try:
                with zipfile.ZipFile(zpath, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        fname = Path(info.filename.replace("\\", "/")).name
                        if not fname or Path(fname).suffix.lower() not in _IMAGE_EXTENSIONS:
                            continue
                        dest = cache_images / fname
                        if not dest.exists():
                            dest.write_bytes(zf.read(info.filename))
            except (OSError, zipfile.BadZipFile):
                continue

    for src_dir in (Path(manual_images_dir), Path(pending_feedback_dir) / "images" if pending_feedback_dir else None):
        if src_dir is not None and src_dir.is_dir():
            for img_file in src_dir.iterdir():
                if img_file.is_file() and img_file.suffix.lower() in _IMAGE_EXTENSIONS:
                    dest = cache_images / img_file.name
                    if not dest.exists():
                        shutil.copy2(img_file, dest)

    jsonl_dest = cache_root / "feedback.jsonl"
    exported = 0
    if Path(db_path).is_file():
        exported = export_master_jsonl(Path(db_path), jsonl_dest)
    elif pending_feedback_dir and (Path(pending_feedback_dir) / "feedback.jsonl").is_file():
        shutil.copy2(Path(pending_feedback_dir) / "feedback.jsonl", jsonl_dest)
        exported = sum(1 for line in jsonl_dest.read_text(encoding="utf-8").splitlines() if line.strip())

    images_ready = 0
    missing_images = 0
    if jsonl_dest.is_file():
        for raw_line in jsonl_dest.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            try:
                row = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            rel = str(row.get("image_rel_path", "") or "")
            if rel and (cache_root / rel).is_file():
                images_ready += 1
            else:
                missing_images += 1

    return {
        "records_exported": exported,
        "images_ready": images_ready,
        "missing_images": missing_images,
    }


def clean_train_cache(cache_dir: Path) -> bool:
    """Remove temporary training cache directory and return True if removed."""
    target = Path(cache_dir)
    if not target.exists():
        return False
    shutil.rmtree(target)
    return True


def make_blob_uri(blob_db_path: Path, image_filename: str) -> str:
    """Build a URI referencing an image stored inside feedback_blobs.sqlite."""
    fname = Path(str(image_filename or "").strip().replace("\\", "/")).name
    return f"{SQLITE_BLOB_PREFIX}{Path(blob_db_path).resolve().as_posix()}#{fname}"


def parse_blob_uri(uri: str) -> tuple[Path, str] | None:
    """Parse sqlite_blob://<db_path>#<image_filename> into (Path, filename)."""
    raw = str(uri or "").strip()
    if not raw.startswith(SQLITE_BLOB_PREFIX):
        return None
    body = raw[len(SQLITE_BLOB_PREFIX) :]
    if "#" not in body:
        return None
    db_part, fname = body.rsplit("#", 1)
    db_part = db_part.strip()
    fname = fname.strip()
    if not db_part or not fname:
        return None
    return Path(db_part), fname


def init_blob_db(blob_db_path: Path) -> Path:
    """Initialize SQLite blob store for permanent compact local image storage."""
    target = Path(blob_db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _connect(target) as conn:
        conn.executescript(
            """
            PRAGMA journal_mode=WAL;

            CREATE TABLE IF NOT EXISTS image_blobs (
                image_filename TEXT PRIMARY KEY,
                image_sha1 TEXT NOT NULL,
                image_bytes INTEGER NOT NULL,
                content BLOB NOT NULL,
                stored_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_image_blobs_sha1
                ON image_blobs(image_sha1);
            """
        )
    return target


def upsert_image_blob(
    blob_db_path: Path,
    image_filename: str,
    content: bytes,
    image_sha1: str = "",
    stored_at: str | None = None,
) -> str:
    """Insert or update a single image binary inside feedback_blobs.sqlite."""
    target = init_blob_db(Path(blob_db_path))
    fname = Path(str(image_filename or "").strip().replace("\\", "/")).name
    if not fname:
        raise ValueError("image_filename cannot be empty")
    raw_bytes = bytes(content)
    resolved_sha1 = str(image_sha1 or "").strip() or hashlib.sha1(raw_bytes).hexdigest()
    ts = str(stored_at or "").strip() or datetime.now(timezone.utc).isoformat()
    with _connect(target) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO image_blobs (
                image_filename, image_sha1, image_bytes, content, stored_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (fname, resolved_sha1, len(raw_bytes), raw_bytes, ts),
        )
    return resolved_sha1


def read_image_blob(blob_db_path: Path, image_filename: str) -> bytes | None:
    """Read raw image bytes for image_filename from feedback_blobs.sqlite."""
    target = Path(blob_db_path)
    if not target.is_file():
        return None
    fname = Path(str(image_filename or "").strip().replace("\\", "/")).name
    if not fname:
        return None
    try:
        with _connect(target) as conn:
            conn.execute("PRAGMA query_only = ON;")
            row = conn.execute(
                "SELECT content FROM image_blobs WHERE image_filename = ?",
                (fname,),
            ).fetchone()
    except sqlite3.OperationalError:
        return None
    if row is None:
        return None
    return bytes(row["content"])


def list_stored_blob_keys(blob_db_path: Path) -> dict[str, str]:
    """Return {image_filename: image_sha1} without reading image BLOB payloads."""
    target = Path(blob_db_path)
    if not target.is_file():
        return {}
    with _connect(target) as conn:
        try:
            rows = conn.execute("SELECT image_filename, image_sha1 FROM image_blobs").fetchall()
        except sqlite3.OperationalError:
            return {}
    return {str(r["image_filename"]): str(r["image_sha1"] or "") for r in rows}


def import_images_into_blob_db(
    blob_db_path: Path,
    archives_dir: Path | None = None,
    images_dirs: tuple[Path, ...] | list[Path] = (),
    skip_existing: bool = True,
) -> dict[str, int]:
    """Pack image files from Drive ZIP archives and local directories into feedback_blobs.sqlite."""
    target = init_blob_db(Path(blob_db_path))
    existing = list_stored_blob_keys(target)
    imported = 0
    already_present = 0
    now = datetime.now(timezone.utc).isoformat()

    with _connect(target) as conn:
        def _store_if_needed(fname: str, reader) -> None:
            nonlocal imported, already_present
            if skip_existing and fname in existing:
                already_present += 1
                return
            raw_bytes = bytes(reader())
            sha1 = hashlib.sha1(raw_bytes).hexdigest()
            conn.execute(
                """
                INSERT OR REPLACE INTO image_blobs (
                    image_filename, image_sha1, image_bytes, content, stored_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (fname, sha1, len(raw_bytes), raw_bytes, now),
            )
            existing[fname] = sha1
            imported += 1
            if imported % 200 == 0:
                conn.commit()

        if archives_dir is not None:
            arch_root = Path(archives_dir)
            if arch_root.is_dir():
                for zpath in sorted(arch_root.glob("*.zip")):
                    try:
                        with zipfile.ZipFile(zpath, "r") as zf:
                            for info in zf.infolist():
                                if info.is_dir():
                                    continue
                                fname = Path(info.filename.replace("\\", "/")).name
                                if not fname or Path(fname).suffix.lower() not in _IMAGE_EXTENSIONS:
                                    continue
                                _store_if_needed(fname, lambda z=zf, n=info.filename: z.read(n))
                    except (OSError, zipfile.BadZipFile):
                        continue

        for src in images_dirs:
            if src is None:
                continue
            src_dir = Path(src)
            if not src_dir.is_dir():
                continue
            for img_file in sorted(src_dir.iterdir()):
                if not img_file.is_file() or img_file.suffix.lower() not in _IMAGE_EXTENSIONS:
                    continue
                _store_if_needed(img_file.name, lambda p=img_file: p.read_bytes())

        conn.commit()
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

    return {
        "imported": imported,
        "already_present": already_present,
        "total_blobs": len(existing),
    }


def get_missing_blob_records(
    db_path: Path,
    blob_db_path: Path,
    local_images_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Return SQLite feedback records missing from both feedback_blobs.sqlite and local images/."""
    target_db = Path(db_path)
    if not target_db.is_file():
        return []
    rows = list_all_records(target_db)
    stored = list_stored_blob_keys(Path(blob_db_path))
    local_root = Path(local_images_dir) if local_images_dir is not None else None

    missing: list[dict[str, Any]] = []
    for row in rows:
        fname = str(row.get("image_filename") or "").strip()
        if fname and fname in stored:
            continue
        if local_root is not None and fname and (local_root / fname).is_file():
            continue
        missing.append(row)
    return missing

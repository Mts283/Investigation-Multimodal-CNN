from __future__ import annotations

import hashlib
import io
import json
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

from src.feedback_db import (
    DEFAULT_BLOB_DB_FILENAME,
    DEFAULT_DB_FILENAME,
    get_feedback_stats,
    import_jsonl_to_db,
    parse_companion_labels,
    upsert_feedback_record,
    upsert_image_blob,
)
from src.labels import UPMC_FOOD101_LABELS, normalize_label_slug


@dataclass
class FeedbackEntry:
    """Real-world evaluation sample saved for future post-training."""

    timestamp: str
    run_id: str
    image_rel_path: str
    raw_query: str
    translated_text: str
    gmu_top1: str
    gmu_top1_conf: float
    gmu_top5: list[list[Any]]
    vision_top1: str
    text_top1: str
    gate_text_pct: float
    is_correct: bool
    true_label: str
    is_new_class: bool
    notes: str = ""
    companion_labels: list[str] = field(default_factory=list)
    rejected_companions: list[str] = field(default_factory=list)
    feedback_mode: str = ""


def _read_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _top1_label(pairs: Any) -> str:
    if isinstance(pairs, (list, tuple)) and pairs:
        return str(pairs[0][0])
    return ""


def save_feedback(
    feedback_dir: Path,
    image: Image.Image,
    raw_query: str,
    translated_text: str,
    prediction: Any,
    is_correct: bool,
    true_label: str,
    known_labels: tuple[str, ...] = UPMC_FOOD101_LABELS,
    notes: str = "",
    companion_labels: Sequence[str] | None = None,
    rejected_companions: Sequence[str] | None = None,
    feedback_mode: str = "",
    *,
    max_side: int = 512,
    jpeg_quality: int = 88,
    sync_to_sqlite: bool = True,
) -> Path:
    """Persist RGB image, JSONL metadata, and SQLite tracking row for post-training."""
    root = Path(feedback_dir)
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:8]
    image_rel = Path("images") / f"{stamp}_{uid}.jpg"

    try:
        rgb_image = ImageOps.exif_transpose(image).convert("RGB")
    except Exception:
        rgb_image = image.convert("RGB")
    if max_side > 0 and max(rgb_image.size) > max_side:
        rgb_image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    img_buf = io.BytesIO()
    rgb_image.save(img_buf, format="JPEG", quality=int(jpeg_quality), optimize=True)
    jpeg_bytes = img_buf.getvalue()
    (root / image_rel).write_bytes(jpeg_bytes)
    jpeg_sha1 = hashlib.sha1(jpeg_bytes).hexdigest()

    top5_raw = list(_read_field(prediction, "top5", []) or [])
    gmu_top1 = str(top5_raw[0][0]) if top5_raw else ""
    gmu_top1_conf = float(top5_raw[0][1]) if top5_raw else 0.0

    norm_true = normalize_label_slug(true_label) if str(true_label or "").strip() else ""
    normalized_true = norm_true or gmu_top1
    normalized_companions = parse_companion_labels(companion_labels, primary_label=normalized_true)
    positive_set = {s for s in (normalized_true, *normalized_companions) if s}
    normalized_rejected = [
        slug
        for slug in parse_companion_labels(rejected_companions, primary_label=normalized_true)
        if slug not in positive_set
    ]
    resolved_mode = str(feedback_mode or "").strip()
    known_set = {normalize_label_slug(lbl) for lbl in known_labels}
    all_target_slugs = [s for s in (normalized_true, *normalized_companions) if s]
    is_new_class = any(s not in known_set for s in all_target_slugs)

    entry = FeedbackEntry(
        timestamp=now.isoformat(),
        run_id=str(_read_field(prediction, "run_id", "")),
        image_rel_path=image_rel.as_posix(),
        raw_query=str(raw_query),
        translated_text=str(translated_text),
        gmu_top1=gmu_top1,
        gmu_top1_conf=round(gmu_top1_conf, 6),
        gmu_top5=[[str(lbl), round(float(prob), 6)] for lbl, prob in top5_raw],
        vision_top1=_top1_label(_read_field(prediction, "vision_top3", [])),
        text_top1=_top1_label(_read_field(prediction, "text_top3", [])),
        gate_text_pct=round(float(_read_field(prediction, "gate_text_pct", 0.0)), 3),
        is_correct=bool(is_correct),
        true_label=normalized_true,
        is_new_class=is_new_class,
        notes=str(notes).strip(),
        companion_labels=normalized_companions,
        rejected_companions=normalized_rejected,
        feedback_mode=resolved_mode,
    )

    jsonl_path = root / "feedback.jsonl"
    db_path = root / DEFAULT_DB_FILENAME
    if sync_to_sqlite and (not db_path.is_file()) and jsonl_path.is_file():
        import_jsonl_to_db(root, db_path=db_path)

    with jsonl_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")

    if sync_to_sqlite:
        upsert_feedback_record(
            db_path,
            asdict(entry),
            image_path=root / image_rel,
            image_sha1=jpeg_sha1,
            image_bytes=len(jpeg_bytes),
            source="gradio_manual",
            storage_mode="local_pending",
        )
        upsert_image_blob(
            root / DEFAULT_BLOB_DB_FILENAME,
            image_filename=image_rel.name,
            content=jpeg_bytes,
            image_sha1=jpeg_sha1,
        )
    return jsonl_path


def count_feedback_entries(feedback_dir: Path) -> int:
    """Count total logged feedback rows across SQLite (if present) and feedback.jsonl."""
    root = Path(feedback_dir)
    if (root / DEFAULT_DB_FILENAME).is_file():
        return get_feedback_stats(root).total
    jsonl_path = root / "feedback.jsonl"
    if not jsonl_path.is_file():
        return 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def format_feedback_counter(feedback_dir: Path) -> str:
    """Format human-friendly feedback counter showing Drive vs. local pending counts."""
    stats = get_feedback_stats(Path(feedback_dir))
    if stats.synced_drive > 0:
        return (
            f"Muestras guardadas para post-training: **{stats.total}** "
            f"(☁️ En Drive: **{stats.synced_drive}** · 💻 Pendientes en PC: **{stats.local_pending}**)"
        )
    return f"Muestras guardadas para post-training: **{stats.total}**"

from __future__ import annotations

import html
import json
import os
import random
import re
import zipfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split

from src.config import GLOBAL_CONFIG
from src.feedback_db import compute_file_sha1, infer_feedback_source, parse_companion_labels
from src.labels import UPMC_FOOD101_LABELS, normalize_label_slug


_RT_PREFIX_RE = re.compile(r"^RT\s+@?\S+:?\s*", flags=re.IGNORECASE)
_MENTION_AT_START_RE = re.compile(r"^@\w+:?\s*")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_UNCLOSED_HTML_TAG_RE = re.compile(r"<[a-zA-Z][^>]*$")
_WHITESPACE_RE = re.compile(r"\s+")


class MultimodalSplits(NamedTuple):
    """Particiones estratificadas alineadas (Imagen + Texto + Etiqueta)."""

    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    label_names: tuple[str, ...]


def set_global_seed(seed: int = 42) -> None:
    """Fija las semillas de reproducibilidad en Python, NumPy y PyTorch (CPU y CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def clean_food_text(text: object) -> str:
    """Limpia ruido web (RT, URLs, etiquetas HTML, espacios extra) preservando palabras clave."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    if not isinstance(text, str):
        text = str(text)
    cleaned = _RT_PREFIX_RE.sub("", text.strip())
    cleaned = _MENTION_AT_START_RE.sub("", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _UNCLOSED_HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def _normalize_image_rel_path(raw_path: object, label_name: str) -> str:
    rel = str(raw_path).strip().replace("\\", "/").lstrip("./")
    if not rel:
        return ""
    if "/" not in rel:
        return f"{label_name}/{rel}"
    return rel


def parse_upmc_split_csv(csv_path: Path) -> pd.DataFrame:
    """Lee un CSV de UPMC Food-101 soportando variantes con o sin encabezado.

    Retorna DataFrame con columnas estandarizadas: ['image_rel_path', 'text', 'label_name'].
    """
    csv_path = Path(csv_path)
    df_probe = pd.read_csv(csv_path, nrows=1, header=None, dtype=str, encoding="utf-8-sig")
    if df_probe.empty:
        raise ValueError(f"CSV {csv_path} está vacío.")
    first_row = [str(v).strip().lstrip("\ufeff").lower() for v in df_probe.iloc[0].tolist()]

    known_headers = {"id", "image_path", "text", "annotation", "label", "food", "titles", "title", "class"}
    has_header = any(cell in known_headers for cell in first_row)

    if has_header:
        raw_df = pd.read_csv(csv_path, dtype=str, encoding="utf-8-sig")
        if raw_df.shape[1] < 3:
            raise ValueError(f"CSV {csv_path} debe tener al menos 3 columnas, tiene {raw_df.shape[1]}")
        col_map = {str(c).strip().lstrip("\ufeff").lower(): c for c in raw_df.columns}
        img_col = col_map.get("image_path") or col_map.get("image") or col_map.get("id") or raw_df.columns[0]
        txt_col = col_map.get("text") or col_map.get("title") or col_map.get("titles") or raw_df.columns[1]
        lbl_col = (
            col_map.get("annotation")
            or col_map.get("label")
            or col_map.get("food")
            or col_map.get("class")
            or raw_df.columns[-1]
        )
        out = pd.DataFrame(
            {
                "image_rel_path": raw_df[img_col],
                "text": raw_df[txt_col],
                "label_name": raw_df[lbl_col],
            }
        )
    else:
        raw_df = pd.read_csv(csv_path, header=None, dtype=str, encoding="utf-8-sig")
        if raw_df.shape[1] < 3:
            raise ValueError(f"CSV {csv_path} debe tener al menos 3 columnas, tiene {raw_df.shape[1]}")
        out = pd.DataFrame(
            {
                "image_rel_path": raw_df.iloc[:, 0],
                "text": raw_df.iloc[:, 1],
                "label_name": raw_df.iloc[:, 2],
            }
        )

    out = out.dropna(subset=["image_rel_path", "label_name"]).reset_index(drop=True)
    out["label_name"] = out["label_name"].astype(str).str.strip()
    out = out[out["label_name"] != ""].reset_index(drop=True)
    out["image_rel_path"] = [
        _normalize_image_rel_path(p, lbl)
        for p, lbl in zip(out["image_rel_path"], out["label_name"])
    ]
    return out


def _locate_upmc_root(extract_dir: Path) -> Path:
    """Encuentra la carpeta raíz que contiene 'images/' dentro del directorio extraído."""
    if (extract_dir / "images").is_dir():
        return extract_dir
    for child in extract_dir.iterdir():
        if child.is_dir() and (child / "images").is_dir():
            return child
    raise FileNotFoundError(f"No se encontró la carpeta 'images/' dentro de {extract_dir}")


def _find_split_csv(upmc_root: Path, split: str) -> Path:
    candidates = [
        upmc_root / "texts" / f"{split}_titles.csv",
        upmc_root / f"{split}.csv",
        upmc_root / "texts" / f"{split}.csv",
        upmc_root / f"{split}_titles.csv",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"No se encontró el CSV para split '{split}' en {upmc_root}")


def _resolve_image_path(upmc_root: Path, split: str, rel_subpath: str) -> Path | None:
    """Resuelve la ruta física real de la imagen soportando variantes de prefijo en CSV."""
    rel_clean = rel_subpath.replace("\\", "/").lstrip("/")
    candidates = [
        upmc_root / "images" / split / rel_clean,
        upmc_root / rel_clean,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def build_manifest_from_upmc_dir(
    upmc_root: Path,
    manifest_path: Path,
    verify_images: bool = True,
) -> pd.DataFrame:
    """Valida pares (imagen, texto) de train/test y construye manifest.csv reproducible."""
    upmc_root = _locate_upmc_root(Path(upmc_root))
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    split_frames: dict[str, pd.DataFrame] = {}
    all_labels: set[str] = set()
    for split in ("train", "test"):
        csv_p = _find_split_csv(upmc_root, split)
        df_s = parse_upmc_split_csv(csv_p)
        split_frames[split] = df_s
        all_labels.update(df_s["label_name"].unique().tolist())

    label_names = sorted(all_labels)
    label_to_id = {name: idx for idx, name in enumerate(label_names)}

    records: list[dict[str, object]] = []
    seen_paths: set[str] = set()
    dropped_missing = 0
    dropped_corrupt = 0
    dropped_empty_text = 0

    for split in ("train", "test"):
        df_s = split_frames[split]
        for idx, raw_txt, raw_img, raw_lbl in zip(
            df_s.index,
            df_s["text"],
            df_s["image_rel_path"],
            df_s["label_name"],
        ):
            cleaned_txt = clean_food_text(raw_txt)
            if not cleaned_txt:
                dropped_empty_text += 1
                continue

            img_file = _resolve_image_path(upmc_root, split, str(raw_img))
            if img_file is None:
                dropped_missing += 1
                continue

            rel_from_root = img_file.relative_to(upmc_root).as_posix()
            dedup_key = f"{split}:{rel_from_root}"
            if dedup_key in seen_paths:
                continue

            if verify_images:
                try:
                    with Image.open(img_file) as im:
                        im.verify()
                except Exception:
                    dropped_corrupt += 1
                    continue

            seen_paths.add(dedup_key)
            lbl_name = str(raw_lbl)
            records.append(
                {
                    "sample_id": f"{split}_{idx}",
                    "split": split,
                    "label_id": label_to_id[lbl_name],
                    "label_name": lbl_name,
                    "image_rel_path": rel_from_root,
                    "text": cleaned_txt,
                }
            )

    manifest_cols = ["sample_id", "split", "label_id", "label_name", "image_rel_path", "text"]
    manifest_df = pd.DataFrame(records, columns=manifest_cols)
    manifest_df.to_csv(manifest_path, index=False, encoding="utf-8")
    print(
        f"[Manifest] Guardado '{manifest_path}' con {len(manifest_df):,} pares válidos | "
        f"Descartados -> faltantes: {dropped_missing}, corruptos: {dropped_corrupt}, "
        f"texto vacío: {dropped_empty_text}"
    )
    return manifest_df


def _safe_extract_zip(zf: zipfile.ZipFile, dest_dir: Path) -> None:
    dest_resolved = Path(dest_dir).resolve()
    for info in zf.infolist():
        target = (dest_resolved / info.filename).resolve()
        if target != dest_resolved and dest_resolved not in target.parents:
            raise ValueError(f"Entrada ZIP fuera de destino bloqueada: {info.filename}")
    zf.extractall(dest_resolved)


def ensure_upmc_food101_dataset(
    data_dir: Path,
    repo_id: str = "kkim0451/UPMC-Food101",
    verify_images: bool = True,
) -> tuple[Path, Path]:
    """Garantiza que UPMC Food-101 esté descargado, extraído y compilado en manifest.csv.

    Retorna:
        (upmc_root, manifest_path)
    """
    data_dir = Path(data_dir)
    raw_dir = data_dir / "raw"
    extract_dir = data_dir / "upmc_food101"
    manifest_path = data_dir / "manifest.csv"

    raw_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)

    marker = extract_dir / ".extracted_ok"
    if not marker.exists():
        zip_path = raw_dir / "UPMC-Food-101.zip"
        if not zip_path.exists():
            from huggingface_hub import hf_hub_download

            print(f"[Descarga] Descargando UPMC-Food-101.zip desde {repo_id}...")
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename="UPMC-Food-101.zip",
                repo_type="dataset",
                local_dir=str(raw_dir),
            )
            zip_path = Path(downloaded)

        print(f"[Extracción] Descomprimiendo {zip_path} en {extract_dir} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            _safe_extract_zip(zf, extract_dir)
        marker.write_text("ok", encoding="utf-8")

    upmc_root = _locate_upmc_root(extract_dir)
    if not manifest_path.exists():
        build_manifest_from_upmc_dir(upmc_root, manifest_path=manifest_path, verify_images=verify_images)
    return upmc_root, manifest_path


def _stratified_subsample(df: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    if frac >= 1.0:
        return df.reset_index(drop=True)
    n_classes = df["label_id"].nunique()
    target_n = max(n_classes, int(round(len(df) * frac)))
    if target_n >= len(df):
        return df.reset_index(drop=True)
    sub_df, _ = train_test_split(
        df,
        train_size=target_n,
        stratify=df["label_id"],
        random_state=seed,
    )
    return sub_df.reset_index(drop=True)


def _compute_file_sha1(path: Path) -> str:
    """Compute SHA-1 hex digest from file bytes, returning empty string on read failure."""
    return compute_file_sha1(path)


def _append_rows(base_df: pd.DataFrame, rows: list[dict[str, object]]) -> pd.DataFrame:
    """Append row dicts onto a DataFrame while preserving exact column order and optional ID columns."""
    if not rows:
        return base_df.reset_index(drop=True)
    base_copy = base_df.reset_index(drop=True)
    extra_df = pd.DataFrame(rows)
    needs_copy = any(opt_col in extra_df.columns or opt_col in base_copy.columns for opt_col in ("multi_label_ids", "negative_label_ids"))
    if needs_copy:
        base_copy = base_copy.copy()
    for opt_col in ("multi_label_ids", "negative_label_ids"):
        if opt_col in extra_df.columns or opt_col in base_copy.columns:
            if opt_col not in base_copy.columns:
                base_copy[opt_col] = ""
            else:
                base_copy[opt_col] = base_copy[opt_col].fillna("").astype(str)
            if opt_col not in extra_df.columns:
                extra_df[opt_col] = ""
            else:
                extra_df[opt_col] = extra_df[opt_col].fillna("").astype(str)
    for col in base_copy.columns:
        if col not in extra_df.columns:
            extra_df[col] = None
    extra_df = extra_df[base_copy.columns]
    return pd.concat([base_copy, extra_df], ignore_index=True)


def _derive_negative_labels(
    raw_rejected: object,
    *,
    true_label: str,
    companion_labels: list[str],
    is_correct: bool,
    gmu_top1: object,
    source: object,
    feedback_mode: object = "",
) -> list[str]:
    """Build deduplicated hard-negative slugs from rejected companions and wrong manual predictions."""
    positive_set = {s for s in (true_label, *companion_labels) if s}
    negatives: list[str] = []
    seen: set[str] = set()
    for slug in parse_companion_labels(raw_rejected, primary_label=true_label):
        if slug not in positive_set and slug not in seen:
            seen.add(slug)
            negatives.append(slug)

    resolved_mode = str(feedback_mode or "").strip()
    if (not is_correct) and str(source or "") != "auto_collector" and resolved_mode != "partial_companions_wrong":
        wrong_pred = normalize_label_slug(str(gmu_top1 or ""))
        if wrong_pred and wrong_pred not in positive_set and wrong_pred not in seen:
            seen.add(wrong_pred)
            negatives.append(wrong_pred)
    return negatives


def load_feedback_records(
    feedback_jsonl_path: Path,
    known_labels: tuple[str, ...] = UPMC_FOOD101_LABELS,
) -> list[dict[str, object]]:
    """Load, validate, and normalize real-world feedback rows from feedback.jsonl."""
    jsonl_path = Path(feedback_jsonl_path)
    if not jsonl_path.is_file():
        return []

    known_set = {normalize_label_slug(lbl) for lbl in known_labels if normalize_label_slug(lbl)}
    feedback_root = jsonl_path.parent
    records: list[dict[str, object]] = []

    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line_idx, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"[Feedback] Skipping malformed JSON at {jsonl_path}:{line_idx}: {exc}")
                continue

            if not isinstance(payload, dict):
                print(f"[Feedback] Skipping non-object JSON at {jsonl_path}:{line_idx}")
                continue

            raw_true_label = payload.get("true_label", "")
            true_label = normalize_label_slug("" if raw_true_label is None else str(raw_true_label))
            if not true_label:
                print(f"[Feedback] Skipping blank true_label at {jsonl_path}:{line_idx}")
                continue

            raw_rel = str(payload.get("image_rel_path", "") or "").strip()
            if not raw_rel:
                print(f"[Feedback] Skipping missing image_rel_path at {jsonl_path}:{line_idx}")
                continue

            candidate_path = Path(raw_rel)
            img_path = candidate_path if candidate_path.is_absolute() else (feedback_root / candidate_path)
            if not img_path.is_file():
                print(f"[Feedback] Skipping missing image file '{img_path}' at {jsonl_path}:{line_idx}")
                continue

            resolved_path = img_path.resolve()
            translated = clean_food_text(payload.get("translated_text", ""))
            raw_query = clean_food_text(payload.get("raw_query", ""))
            text = translated or raw_query
            companion_labels = parse_companion_labels(
                payload.get("companion_labels"),
                primary_label=true_label,
            )
            is_correct = bool(payload.get("is_correct", True))
            feedback_mode = str(payload.get("feedback_mode", "") or "").strip()
            resolved_source = infer_feedback_source(payload, image_filename=Path(raw_rel).name)
            rejected_companions = parse_companion_labels(
                payload.get("rejected_companions"),
                primary_label=true_label,
            )
            negative_labels = _derive_negative_labels(
                rejected_companions,
                true_label=true_label,
                companion_labels=companion_labels,
                is_correct=is_correct,
                gmu_top1=payload.get("gmu_top1", ""),
                source=resolved_source,
                feedback_mode=feedback_mode,
            )

            records.append(
                {
                    "sample_id": f"feedback_{line_idx}",
                    "label_name": true_label,
                    "true_label": true_label,
                    "companion_labels": companion_labels,
                    "rejected_companions": rejected_companions,
                    "negative_labels": negative_labels,
                    "feedback_mode": feedback_mode,
                    "image_rel_path": str(resolved_path),
                    "text": text,
                    "image_sha1": _compute_file_sha1(resolved_path),
                    "is_new_class": true_label not in known_set,
                    "timestamp": str(payload.get("timestamp", "") or ""),
                    "run_id": str(payload.get("run_id", "") or ""),
                    "notes": str(payload.get("notes", "") or ""),
                }
            )

    return records


def _split_grouped_feedback_rows(
    records: list[dict[str, object]],
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
    """Split one class's feedback rows into train/val/test without splitting identical image files."""
    groups_map: dict[str, list[dict[str, object]]] = {}
    for rec in records:
        sha1 = str(rec.get("image_sha1", "") or "").strip()
        if sha1:
            group_key = f"sha1:{sha1}"
        else:
            norm_path = str(rec.get("image_rel_path", "")).strip().replace("\\", "/").lower()
            group_key = f"path:{norm_path}"
        groups_map.setdefault(group_key, []).append(rec)

    rng = random.Random(seed)
    # Place unique (size-1) image groups before duplicate clusters (randomized per size tier)
    # so val/test stay deduplicated with >=1 sample each and identical copies never split.
    ordered_keys = sorted(groups_map.keys())
    tagged = [(len(groups_map[key]), rng.random(), groups_map[key]) for key in ordered_keys]
    tagged.sort(key=lambda item: (item[0], item[1]))
    group_list = [item[2] for item in tagged]

    n_groups = len(group_list)
    if n_groups == 0:
        return [], [], []
    if n_groups == 1:
        return list(group_list[0]), [], []
    if n_groups == 2:
        return list(group_list[1]), list(group_list[0]), []

    total_rows = sum(len(g) for g in group_list)
    val_target = max(1, int(round(0.15 * total_rows)))
    test_target = max(1, int(round(0.15 * total_rows)))

    val_rows: list[dict[str, object]] = []
    test_rows: list[dict[str, object]] = []
    train_rows: list[dict[str, object]] = []

    idx = 0
    while idx < n_groups - 2 and (len(val_rows) == 0 or len(val_rows) + len(group_list[idx]) <= val_target):
        val_rows.extend(group_list[idx])
        idx += 1

    while idx < n_groups - 1 and (len(test_rows) == 0 or len(test_rows) + len(group_list[idx]) <= test_target):
        test_rows.extend(group_list[idx])
        idx += 1

    for rem_idx in range(idx, n_groups):
        train_rows.extend(group_list[rem_idx])

    return train_rows, val_rows, test_rows


def _feedback_record_to_row(
    rec: dict[str, object],
    split_name: str,
    label_id: int,
    sample_id: str | None = None,
    label_to_id: dict[str, int] | None = None,
) -> dict[str, object]:
    ids: list[int] = [int(label_id)]
    neg_ids: list[int] = []
    if label_to_id:
        raw_companions = rec.get("companion_labels") or ()
        if isinstance(raw_companions, (list, tuple)):
            for comp_slug in raw_companions:
                cid = label_to_id.get(str(comp_slug))
                if cid is not None and int(cid) not in ids:
                    ids.append(int(cid))
        raw_negatives = rec.get("negative_labels") or ()
        if isinstance(raw_negatives, (list, tuple)):
            for neg_slug in raw_negatives:
                nid = label_to_id.get(str(neg_slug))
                if nid is not None and int(nid) not in ids and int(nid) not in neg_ids:
                    neg_ids.append(int(nid))
    return {
        "sample_id": sample_id if sample_id is not None else str(rec["sample_id"]),
        "split": split_name,
        "label_id": int(label_id),
        "label_name": str(rec["label_name"]),
        "image_rel_path": str(rec["image_rel_path"]),
        "text": str(rec["text"]),
        "multi_label_ids": ",".join(str(x) for x in ids) if len(ids) > 1 else "",
        "negative_label_ids": ",".join(str(x) for x in neg_ids) if neg_ids else "",
    }


def load_feedback_records_from_sqlite(
    db_path: Path,
    blob_db_path: Path | None = None,
    local_images_dir: Path | None = None,
    known_labels: tuple[str, ...] = UPMC_FOOD101_LABELS,
    strict_missing: bool = False,
) -> tuple[list[dict[str, object]], int]:
    """Load validated feedback records from feedback.sqlite backed by feedback_blobs.sqlite / images/."""
    from src.feedback_db import (
        DEFAULT_BLOB_DB_FILENAME,
        list_all_records,
        list_stored_blob_keys,
        make_blob_uri,
    )

    target_db = Path(db_path)
    if not target_db.is_file():
        return [], 0

    blob_path = Path(blob_db_path) if blob_db_path is not None else (target_db.parent / DEFAULT_BLOB_DB_FILENAME)
    blob_keys = list_stored_blob_keys(blob_path)
    local_dir = Path(local_images_dir) if local_images_dir is not None else (target_db.parent / "images")
    known_set = {normalize_label_slug(lbl) for lbl in known_labels if normalize_label_slug(lbl)}

    records: list[dict[str, object]] = []
    missing_count = 0
    for idx, row in enumerate(list_all_records(target_db), start=1):
        true_label = normalize_label_slug(str(row.get("true_label", "") or ""))
        if not true_label:
            continue

        fname = str(row.get("image_filename") or "").strip()
        if not fname:
            rel_raw = str(row.get("image_rel_path") or "").strip()
            fname = Path(rel_raw).name if rel_raw else ""

        resolved_ref = ""
        resolved_sha1 = str(row.get("image_sha1") or "").strip()
        if fname and fname in blob_keys:
            resolved_ref = make_blob_uri(blob_path, fname)
            resolved_sha1 = resolved_sha1 or blob_keys[fname]
        elif fname and (local_dir / fname).is_file():
            resolved_path = (local_dir / fname).resolve()
            resolved_ref = str(resolved_path)
            resolved_sha1 = resolved_sha1 or _compute_file_sha1(resolved_path)
        else:
            missing_count += 1
            if not strict_missing:
                print(
                    f"[Feedback] Skipping missing image '{fname or row.get('record_id', idx)}' "
                    f"not found in '{blob_path}' or '{local_dir}'"
                )
            continue

        translated = clean_food_text(row.get("translated_text", ""))
        raw_query = clean_food_text(row.get("raw_query", ""))
        text = translated or raw_query
        companion_labels = parse_companion_labels(
            row.get("companion_labels_json"),
            primary_label=true_label,
        )
        is_correct = bool(row.get("is_correct", 1))
        feedback_mode = str(row.get("feedback_mode") or "").strip()
        rejected_companions = parse_companion_labels(
            row.get("rejected_companions_json"),
            primary_label=true_label,
        )
        negative_labels = _derive_negative_labels(
            rejected_companions,
            true_label=true_label,
            companion_labels=companion_labels,
            is_correct=is_correct,
            gmu_top1=row.get("gmu_top1", ""),
            source=row.get("source", ""),
            feedback_mode=feedback_mode,
        )

        records.append(
            {
                "sample_id": f"feedback_{idx}_{row.get('record_id', idx)}",
                "label_name": true_label,
                "true_label": true_label,
                "companion_labels": companion_labels,
                "rejected_companions": rejected_companions,
                "negative_labels": negative_labels,
                "feedback_mode": feedback_mode,
                "image_rel_path": resolved_ref,
                "text": text,
                "image_sha1": resolved_sha1,
                "is_new_class": true_label not in known_set,
                "timestamp": str(row.get("timestamp", "") or ""),
                "run_id": str(row.get("run_id", "") or ""),
                "notes": str(row.get("notes", "") or ""),
            }
        )

    if strict_missing and missing_count > 0:
        raise RuntimeError(
            f"Faltan {missing_count} imágenes de feedback en '{blob_path}' y '{local_dir}'. "
            "Ejecuta `scripts/sync_drive_db.py missing-blobs` y `pack-blobs` "
            "(o pasa `--no-feedback` para entrenar solo 101 clases)."
        )

    return records, missing_count


def _merge_feedback_into_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    base_label_names: tuple[str, ...],
    base_label_to_id: dict[str, int],
    feedback_jsonl_path: Path | None,
    min_feedback_samples: int,
    feedback_oversample: int,
    seed: int,
    feedback_db_path: Path | None = None,
    feedback_blob_db_path: Path | None = None,
    strict_feedback_images: bool = False,
    max_feedback_train_per_class: int | None = 640,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, tuple[str, ...]]:
    """Ingest feedback into splits from SQLite/blob store or JSONL, gating new classes and oversampling train."""
    if feedback_db_path is not None and Path(feedback_db_path).is_file():
        fb_path = Path(feedback_db_path)
        records, _ = load_feedback_records_from_sqlite(
            db_path=fb_path,
            blob_db_path=feedback_blob_db_path,
            local_images_dir=fb_path.parent / "images",
            known_labels=base_label_names,
            strict_missing=strict_feedback_images,
        )
    elif feedback_jsonl_path is not None:
        records = load_feedback_records(feedback_jsonl_path, known_labels=base_label_names)
    else:
        records = []
    if not records:
        return train_df, val_df, test_df, base_label_names

    known_train_records: list[dict[str, object]] = []
    new_class_buckets: dict[str, list[dict[str, object]]] = {}
    for rec in records:
        slug = str(rec["label_name"])
        if slug in base_label_to_id:
            known_train_records.append(rec)
        else:
            new_class_buckets.setdefault(slug, []).append(rec)

    threshold = max(1, int(min_feedback_samples))
    active_new_classes = sorted(
        slug for slug, rows in new_class_buckets.items() if len(rows) >= threshold
    )

    label_names = tuple(base_label_names) + tuple(active_new_classes)
    label_to_id = dict(base_label_to_id)
    next_id = (max(base_label_to_id.values()) + 1) if base_label_to_id else 0
    for offset, slug in enumerate(active_new_classes):
        label_to_id[slug] = next_id + offset

    fb_train_base: list[tuple[dict[str, object], int]] = [
        (rec, base_label_to_id[str(rec["label_name"])]) for rec in known_train_records
    ]
    fb_val_rows: list[dict[str, object]] = []
    fb_test_rows: list[dict[str, object]] = []

    for cls_idx, slug in enumerate(active_new_classes):
        cls_id = label_to_id[slug]
        cls_train, cls_val, cls_test = _split_grouped_feedback_rows(
            new_class_buckets[slug],
            seed=seed + cls_idx,
        )
        fb_train_base.extend((rec, cls_id) for rec in cls_train)
        fb_val_rows.extend(
            _feedback_record_to_row(rec, "val", cls_id, label_to_id=label_to_id) for rec in cls_val
        )
        fb_test_rows.extend(
            _feedback_record_to_row(rec, "test", cls_id, label_to_id=label_to_id) for rec in cls_test
        )

    repeat = max(1, int(feedback_oversample))
    class_base_counts: dict[int, int] = {}
    for _, lid in fb_train_base:
        class_base_counts[lid] = class_base_counts.get(lid, 0) + 1
    cap = (
        int(max_feedback_train_per_class)
        if max_feedback_train_per_class is not None and int(max_feedback_train_per_class) > 0
        else None
    )

    fb_train_rows: list[dict[str, object]] = []
    for rec, lid in fb_train_base:
        base_sid = str(rec["sample_id"])
        cls_repeat = repeat
        if cap is not None:
            cls_base = max(1, class_base_counts.get(lid, 1))
            cls_repeat = min(repeat, max(1, round(cap / float(cls_base))))
        for rep in range(cls_repeat):
            sid = base_sid if rep == 0 else f"{base_sid}_os{rep}"
            fb_train_rows.append(
                _feedback_record_to_row(rec, "train", lid, sample_id=sid, label_to_id=label_to_id)
            )

    return (
        _append_rows(train_df, fb_train_rows),
        _append_rows(val_df, fb_val_rows),
        _append_rows(test_df, fb_test_rows),
        label_names,
    )


def _synthesize_ingredient_text(
    mode: int,
    label_name: str,
    orig_text: str,
    ingredients: list[str],
    preparations: list[str],
    descriptions: list[str],
    rng: random.Random,
    sample_idx: int,
    spanish_name: str = "",
    spanish_desc: str = "",
) -> str:
    """Synthesize ingredient lists, EN/ES culinary descriptions, or bilingual hybrids."""
    if ingredients:
        if sample_idx == 0:
            picked_ings = list(ingredients)
        else:
            min_k = min(4, len(ingredients))
            k = rng.randint(min_k, len(ingredients))
            picked_ings = rng.sample(ingredients, k)
        ing_list_str = ", ".join(picked_ings)
    else:
        ing_list_str = ""

    dish_phrase = label_name.replace("_", " ")

    if mode == 0 and ing_list_str:
        if preparations and sample_idx % 2 == 1:
            candidate = f"{ing_list_str}; {rng.choice(preparations)}"
        else:
            candidate = ing_list_str
    elif mode == 1 and descriptions:
        desc = descriptions[0] if sample_idx == 1 else rng.choice(descriptions)
        if ing_list_str and sample_idx >= 3 and rng.random() < 0.4:
            sub_ings = ", ".join(rng.sample(ingredients, min(4, len(ingredients))))
            candidate = f"{desc} Ingredients: {sub_ings}."
        else:
            candidate = desc
    elif mode == 3 and (spanish_name or spanish_desc or ing_list_str):
        es_title = spanish_name or dish_phrase
        if spanish_desc and ing_list_str:
            sub_ings = ", ".join(rng.sample(ingredients, min(5, len(ingredients))))
            candidate = f"{es_title}: {spanish_desc} | {sub_ings}"
        elif spanish_desc:
            candidate = f"{es_title}: {spanish_desc}"
        elif ing_list_str:
            candidate = f"Plato de {es_title} con {ing_list_str}"
        else:
            candidate = f"{es_title} | {orig_text or dish_phrase}"
    else:
        hybrid_ings = ing_list_str or dish_phrase
        if orig_text:
            candidate = f"{orig_text} | {hybrid_ings}"
        elif descriptions:
            candidate = f"{rng.choice(descriptions)} | {hybrid_ings}"
        else:
            candidate = f"{dish_phrase} | {hybrid_ings}"

    cleaned = clean_food_text(candidate)
    return cleaned or ing_list_str or orig_text or dish_phrase


def apply_ingredient_augmentation(
    train_df: pd.DataFrame,
    profiles_path: Path,
    aug_per_class: int = 40,
    seed: int = 42,
    extra_profiles: dict[str, dict[str, list[str]]] | None = None,
) -> pd.DataFrame:
    """Augment train_df with varied ingredient lists, descriptions, and title|ingredients hybrids."""
    base_df = train_df.reset_index(drop=True)
    if aug_per_class <= 0 or base_df.empty:
        return base_df

    prof_file = Path(profiles_path)
    if prof_file.is_file():
        raw_profiles = json.loads(prof_file.read_text(encoding="utf-8"))
        if not isinstance(raw_profiles, dict):
            return base_df
    elif extra_profiles:
        raw_profiles = {}
    else:
        return base_df

    profiles_by_slug: dict[str, dict[str, object]] = {}
    for key, val in raw_profiles.items():
        slug = normalize_label_slug(str(key))
        if slug and isinstance(val, dict):
            profiles_by_slug[slug] = val
    if extra_profiles:
        for key, val in extra_profiles.items():
            slug = normalize_label_slug(str(key))
            if slug and slug not in profiles_by_slug and isinstance(val, dict):
                profiles_by_slug[slug] = val

    rng = random.Random(seed)
    aug_rows: list[dict[str, object]] = []
    try:
        from src.disambiguation import CULINARY_DESCRIPTIONS_ES
        from src.plate_composition import DISH_DISPLAY_ES
    except Exception:
        CULINARY_DESCRIPTIONS_ES = {}
        DISH_DISPLAY_ES = {}

    grouped_rows = {
        str(lbl): grp.reset_index(drop=True)
        for lbl, grp in base_df.groupby(base_df["label_name"].astype(str), sort=True)
    }
    for label_name, cls_rows in grouped_rows.items():
        slug = normalize_label_slug(label_name)
        profile = profiles_by_slug.get(slug)
        if not profile:
            continue
        es_name = str(DISH_DISPLAY_ES.get(slug, "") or "")
        es_desc = str(CULINARY_DESCRIPTIONS_ES.get(slug, "") or "")

        ingredients = [
            txt for txt in (clean_food_text(x) for x in (profile.get("ingredients") or [])) if txt
        ]
        preparations = [
            txt for txt in (clean_food_text(x) for x in (profile.get("preparations") or [])) if txt
        ]
        descriptions = [
            txt for txt in (clean_food_text(x) for x in (profile.get("descriptions") or [])) if txt
        ]
        if not (ingredients or preparations or descriptions) or cls_rows.empty:
            continue

        if "multi_label_ids" in cls_rows.columns:
            solo_mask = cls_rows["multi_label_ids"].fillna("").astype(str).str.strip() == ""
            if bool(solo_mask.any()):
                cls_rows = cls_rows.loc[solo_mask].reset_index(drop=True)

        has_multi_col = "multi_label_ids" in base_df.columns
        has_neg_col = "negative_label_ids" in base_df.columns
        cls_texts = cls_rows["text"].tolist()
        cls_lids = cls_rows["label_id"].tolist()
        cls_lnames = cls_rows["label_name"].tolist()
        cls_imgs = cls_rows["image_rel_path"].tolist()
        n_cls = len(cls_texts)
        for i in range(int(aug_per_class)):
            pick = rng.randrange(n_cls)
            orig_text = clean_food_text(cls_texts[pick])
            aug_text = _synthesize_ingredient_text(
                mode=i % 4,
                label_name=label_name,
                orig_text=orig_text,
                ingredients=ingredients,
                preparations=preparations,
                descriptions=descriptions,
                rng=rng,
                sample_idx=i,
                spanish_name=es_name,
                spanish_desc=es_desc,
            )
            aug_entry: dict[str, object] = {
                "sample_id": f"ingaug_{slug}_{i}",
                "split": "train",
                "label_id": int(cls_lids[pick]),
                "label_name": str(cls_lnames[pick]),
                "image_rel_path": str(cls_imgs[pick]),
                "text": aug_text,
            }
            if has_multi_col:
                aug_entry["multi_label_ids"] = ""
            if has_neg_col:
                aug_entry["negative_label_ids"] = ""
            aug_rows.append(aug_entry)

    return _append_rows(base_df, aug_rows)


def load_and_split_manifest(
    manifest_path: Path,
    val_size: int | float = 5000,
    subset: float = 1.0,
    seed: int = 42,
    feedback_jsonl_path: Path | None = None,
    include_feedback: bool = True,
    min_feedback_samples: int = 10,
    feedback_oversample: int = 15,
    ingredient_profiles_path: Path | None = None,
    ingredient_aug_per_class: int = 40,
    feedback_db_path: Path | None = None,
    feedback_blob_db_path: Path | None = None,
    strict_feedback_images: bool = False,
    max_feedback_train_per_class: int | None = int(GLOBAL_CONFIG["feedback_target_train_per_class"]),
) -> MultimodalSplits:
    """Carga manifest.csv, aplica subset estratificado, ingesta feedback y augmentación de ingredientes en train."""
    if not (0.0 < subset <= 1.0):
        raise ValueError(f"subset must be in (0.0, 1.0], got {subset}")
    if float(val_size) <= 0.0:
        raise ValueError(f"val_size must be > 0, got {val_size}")

    set_global_seed(seed)
    df = pd.read_csv(manifest_path)
    required = {"sample_id", "split", "label_id", "label_name", "image_rel_path", "text"}
    if not required.issubset(set(df.columns)):
        raise ValueError(f"manifest.csv debe contener {required}")

    df = df.dropna(subset=["image_rel_path", "text", "label_id", "label_name", "split"]).reset_index(drop=True)
    df["label_id"] = df["label_id"].astype(int)
    df["label_name"] = df["label_name"].astype(str).str.strip()

    id_name_pairs = (
        df[["label_id", "label_name"]]
        .drop_duplicates()
        .sort_values("label_id")
    )
    base_label_names = tuple(id_name_pairs["label_name"].astype(str).tolist())
    base_label_to_id: dict[str, int] = {}
    for lid, lname in zip(id_name_pairs["label_id"].tolist(), base_label_names):
        base_label_to_id[lname] = int(lid)
        base_label_to_id[normalize_label_slug(lname)] = int(lid)

    train_pool = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    if subset < 1.0:
        train_pool = _stratified_subsample(train_pool, frac=subset, seed=seed)
        test_df = _stratified_subsample(test_df, frac=subset, seed=seed)

    # Resolver tamaño de validación sin filtrar nunca el test oficial
    n_classes = int(train_pool["label_id"].nunique())
    if float(val_size) >= 1.0:
        val_int = int(round(float(val_size)))
        val_count = val_int if val_int <= len(train_pool) - n_classes else int(round(0.10 * len(train_pool)))
    else:
        val_count = max(1, int(round(float(val_size) * len(train_pool))))

    if len(train_pool) >= 2 * n_classes:
        val_count = min(max(val_count, n_classes), len(train_pool) - n_classes)

    min_class_count = int(train_pool["label_id"].value_counts().min())
    stratify_col = train_pool["label_id"] if (min_class_count >= 2 and val_count >= n_classes) else None

    train_df, val_df = train_test_split(
        train_pool,
        test_size=val_count,
        stratify=stratify_col,
        random_state=seed,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    label_names = base_label_names
    if include_feedback and (feedback_db_path is not None or feedback_jsonl_path is not None):
        train_df, val_df, test_df, label_names = _merge_feedback_into_splits(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            base_label_names=base_label_names,
            base_label_to_id=base_label_to_id,
            feedback_jsonl_path=Path(feedback_jsonl_path) if feedback_jsonl_path is not None else None,
            min_feedback_samples=min_feedback_samples,
            feedback_oversample=feedback_oversample,
            seed=seed,
            feedback_db_path=Path(feedback_db_path) if feedback_db_path is not None else None,
            feedback_blob_db_path=Path(feedback_blob_db_path) if feedback_blob_db_path is not None else None,
            strict_feedback_images=strict_feedback_images,
            max_feedback_train_per_class=max_feedback_train_per_class,
        )

    if ingredient_profiles_path is not None and int(ingredient_aug_per_class) > 0:
        from src.disambiguation import EXTRA_CLASS_INGREDIENT_PROFILES

        train_df = apply_ingredient_augmentation(
            train_df=train_df,
            profiles_path=Path(ingredient_profiles_path),
            aug_per_class=int(ingredient_aug_per_class),
            seed=seed,
            extra_profiles=EXTRA_CLASS_INGREDIENT_PROFILES,
        )

    return MultimodalSplits(
        train_df=train_df.reset_index(drop=True),
        val_df=val_df.reset_index(drop=True),
        test_df=test_df.reset_index(drop=True),
        label_names=label_names,
    )

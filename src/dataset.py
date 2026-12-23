from __future__ import annotations

import io
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from src.feedback_db import SQLITE_BLOB_PREFIX, parse_blob_uri

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_image_transform(image_size: int = 224, is_train: bool = False) -> transforms.Compose:
    """Create torchvision transforms with ImageNet normalization."""
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                transforms.RandomErasing(p=0.15, scale=(0.02, 0.20), ratio=(0.3, 3.3), value="random"),
            ]
        )

    resize_size = int(round(image_size * 256 / 224))
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def build_region_crop_transform(image_size: int = 224) -> transforms.Compose:
    """Direct square resize for spatial region crops without CenterCrop clipping outer edges."""
    return transforms.Compose(
        [
            transforms.Resize((int(image_size), int(image_size))),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class UPMCMultimodalDataset(Dataset):
    """Paired (image, text, label) dataset for UPMC Food-101."""

    def __init__(
        self,
        df: pd.DataFrame,
        data_root: Path,
        tokenizer: Any,
        max_len: int = 128,
        image_size: int = 224,
        is_train: bool = False,
        load_images: bool = True,
        text_word_dropout: float = 0.0,
    ) -> None:
        self.data_root = Path(data_root)
        self.max_len = int(max_len)
        self.is_train = bool(is_train)
        self.load_images = bool(load_images)
        self.text_word_dropout = float(max(0.0, min(0.5, text_word_dropout)))
        self.transform = build_image_transform(image_size=image_size, is_train=is_train) if self.load_images else None
        self._blob_conns: dict[str, sqlite3.Connection] = {}

        reset_df = df.reset_index(drop=True)
        self.sample_ids: list[str] = (
            [str(x) for x in reset_df["sample_id"].tolist()]
            if "sample_id" in reset_df.columns
            else [str(i) for i in range(len(reset_df))]
        )
        if self.load_images:
            resolved_paths: list[Path | str] = []
            for raw_rel in reset_df["image_rel_path"].tolist():
                rel_str = str(raw_rel)
                if rel_str.startswith(SQLITE_BLOB_PREFIX):
                    resolved_paths.append(rel_str)
                else:
                    p = Path(rel_str)
                    resolved_paths.append(p if p.is_absolute() else (self.data_root / p))
            self.image_paths: list[Path | str] = resolved_paths
        else:
            self.image_paths = []
        texts = ["" if pd.isna(txt) else str(txt) for txt in reset_df["text"].tolist()]
        self.labels = [int(y) for y in reset_df["label_id"].tolist()]

        self.multi_labels: list[list[int]] = []
        raw_multi_col = (
            reset_df["multi_label_ids"].tolist()
            if "multi_label_ids" in reset_df.columns
            else [None] * len(self.labels)
        )
        for row_idx, base_lid in enumerate(self.labels):
            ids: list[int] = [int(base_lid)]
            raw_val = raw_multi_col[row_idx]
            if raw_val is not None and not pd.isna(raw_val):
                for part in str(raw_val).split(","):
                    part_str = part.strip()
                    if not part_str:
                        continue
                    try:
                        cid = int(part_str)
                    except ValueError:
                        continue
                    if cid >= 0 and cid not in ids:
                        ids.append(cid)
            self.multi_labels.append(ids)

        self.negative_labels: list[list[int]] = []
        raw_neg_col = (
            reset_df["negative_label_ids"].tolist()
            if "negative_label_ids" in reset_df.columns
            else [None] * len(self.labels)
        )
        for row_idx, active_ids in enumerate(self.multi_labels):
            active_set = set(active_ids)
            neg_ids: list[int] = []
            raw_val = raw_neg_col[row_idx]
            if raw_val is not None and not pd.isna(raw_val):
                for part in str(raw_val).split(","):
                    part_str = part.strip()
                    if not part_str:
                        continue
                    try:
                        nid = int(part_str)
                    except ValueError:
                        continue
                    if nid >= 0 and nid not in active_set and nid not in neg_ids:
                        neg_ids.append(nid)
            self.negative_labels.append(neg_ids)

        pad_id = getattr(tokenizer, "pad_token_id", 0)
        fallback_id = 0 if pad_id is None else int(pad_id)
        special_ids: set[int] = {fallback_id}
        if tokenizer is not None:
            for attr_name in (
                "pad_token_id",
                "cls_token_id",
                "sep_token_id",
                "bos_token_id",
                "eos_token_id",
                "unk_token_id",
                "mask_token_id",
            ):
                val = getattr(tokenizer, attr_name, None)
                if val is not None:
                    special_ids.add(int(val))
            for sid in getattr(tokenizer, "all_special_ids", []) or []:
                special_ids.add(int(sid))
        self.special_token_ids = special_ids

        # Pre-tokenizing keeps Windows DataLoader worker processes fast and avoids HF tokenizer fork/spawn overhead.
        if tokenizer is not None:
            tokenized_ids: list[list[int]] = []
            use_batch = hasattr(tokenizer, "batch_encode_plus") and bool(texts)
            if use_batch:
                try:
                    chunk_size = 2048
                    for start in range(0, len(texts), chunk_size):
                        chunk = texts[start : start + chunk_size]
                        encoded_batch = tokenizer(
                            chunk,
                            truncation=True,
                            max_length=self.max_len,
                            add_special_tokens=True,
                        )
                        for ids in encoded_batch["input_ids"]:
                            id_list = list(ids)
                            tokenized_ids.append(id_list if id_list else [fallback_id])
                except (TypeError, AttributeError):
                    tokenized_ids.clear()
                    use_batch = False
            if not use_batch:
                for text in texts:
                    encoded = tokenizer(
                        text,
                        truncation=True,
                        max_length=self.max_len,
                        add_special_tokens=True,
                    )
                    ids = list(encoded["input_ids"])
                    tokenized_ids.append(ids if ids else [fallback_id])
            self.input_ids = tokenized_ids
        else:
            self.input_ids = [[fallback_id] for _ in texts]

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_blob_conns"] = {}
        return state

    def __len__(self) -> int:
        return len(self.labels)

    def _read_blob_bytes(self, blob_uri: str) -> bytes:
        parsed = parse_blob_uri(blob_uri)
        if parsed is None:
            raise FileNotFoundError(f"URI de blob SQLite inválido: {blob_uri}")
        db_path, image_filename = parsed
        db_key = str(db_path)
        conn = self._blob_conns.get(db_key)
        if conn is None:
            conn = sqlite3.connect(db_key, timeout=30.0)
            conn.execute("PRAGMA query_only = ON;")
            self._blob_conns[db_key] = conn
        row = conn.execute(
            "SELECT content FROM image_blobs WHERE image_filename = ?",
            (image_filename,),
        ).fetchone()
        if row is None:
            raise FileNotFoundError(f"Imagen '{image_filename}' no encontrada en '{db_path}'.")
        return bytes(row[0])

    def _open_rgb_image(self, img_ref: Path | str) -> Image.Image:
        if isinstance(img_ref, str) and img_ref.startswith(SQLITE_BLOB_PREFIX):
            source: Any = io.BytesIO(self._read_blob_bytes(img_ref))
        else:
            source = img_ref
        with Image.open(source) as img:
            try:
                img = ImageOps.exif_transpose(img)
            except Exception:
                pass
            return img.convert("RGB")

    def close(self) -> None:
        """Close any lazily opened read-only SQLite blob connections."""
        for conn in self._blob_conns.values():
            try:
                conn.close()
            except Exception:
                pass
        self._blob_conns.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _maybe_drop_words(self, ids: list[int]) -> list[int]:
        if not (self.is_train and self.text_word_dropout > 0.0) or len(ids) <= 4:
            return ids
        content_indices = [
            pos for pos, tid in enumerate(ids) if pos > 0 and tid not in self.special_token_ids
        ]
        if len(content_indices) < 4:
            return ids
        drop_positions = {
            pos for pos in content_indices if torch.rand(1).item() < self.text_word_dropout
        }
        # Always preserve at least 2 content tokens so semantics stay intact.
        if len(content_indices) - len(drop_positions) < 2:
            return ids
        if not drop_positions:
            return ids
        return [tid for pos, tid in enumerate(ids) if pos not in drop_positions]

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.load_images and self.transform is not None:
            rgb_img = self._open_rgb_image(self.image_paths[idx])
            pixel_values = self.transform(rgb_img)
        else:
            pixel_values = torch.zeros(1, dtype=torch.float32)

        return {
            "pixel_values": pixel_values,
            "input_ids": self._maybe_drop_words(self.input_ids[idx]),
            "label": self.labels[idx],
            "multi_labels": self.multi_labels[idx],
            "negative_labels": list(self.negative_labels[idx]),
        }


class MultimodalCollator:
    """Dynamic sequence padding collator minimizing wasted transformer tokens per batch."""

    def __init__(self, pad_token_id: int = 0) -> None:
        self.pad_token_id = 0 if pad_token_id is None else int(pad_token_id)

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        pixel_values = torch.stack([item["pixel_values"] for item in batch], dim=0)
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)

        multi_lists: list[list[int]] = []
        for item in batch:
            raw_multi = item.get("multi_labels")
            if raw_multi:
                row_ids = [int(x) for x in raw_multi if int(x) >= 0]
                multi_lists.append(row_ids if row_ids else [int(item["label"])])
            else:
                multi_lists.append([int(item["label"])])
        max_k = max(1, max(len(m) for m in multi_lists))
        multi_labels = torch.full((len(batch), max_k), -1, dtype=torch.long)
        for row_idx, m_ids in enumerate(multi_lists):
            multi_labels[row_idx, : len(m_ids)] = torch.tensor(m_ids, dtype=torch.long)

        sequences = [item["input_ids"] for item in batch]
        batch_size = len(sequences)
        max_seq_len = max(1, max(len(seq) for seq in sequences))

        input_ids = torch.full((batch_size, max_seq_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_seq_len), dtype=torch.long)

        for row_idx, seq in enumerate(sequences):
            seq_len = len(seq)
            if seq_len > 0:
                input_ids[row_idx, :seq_len] = torch.tensor(seq, dtype=torch.long)
                attention_mask[row_idx, :seq_len] = 1

        collated = {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "multi_labels": multi_labels,
        }
        max_neg = max((len(item.get("negative_labels", ())) for item in batch), default=0)
        if max_neg > 0:
            neg_tensor = torch.full((len(batch), max_neg), -1, dtype=torch.long)
            for row_idx, item in enumerate(batch):
                raw_neg = item.get("negative_labels") or ()
                n_ids = [int(x) for x in raw_neg if int(x) >= 0]
                if n_ids:
                    neg_tensor[row_idx, : len(n_ids)] = torch.tensor(n_ids, dtype=torch.long)
            collated["negative_labels"] = neg_tensor
        return collated

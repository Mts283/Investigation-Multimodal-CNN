from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image


class DummyTokenizer:
    """Minimal HuggingFace-like tokenizer for fast offline dataset tests."""

    pad_token_id = 0

    def __call__(self, text: str, truncation: bool = True, max_length: int = 128, add_special_tokens: bool = True):
        words = text.lower().split()
        ids = [101] + [((hash(w) % 900) + 10) for w in words[: max(1, max_length - 2)]] + [102]
        return {"input_ids": ids}


def test_multimodal_dataset_loads_rgba_and_grayscale_as_rgb(tmp_path: Path):
    from src.dataset import UPMCMultimodalDataset

    img1 = tmp_path / "images" / "train" / "pie" / "rgba.png"
    img2 = tmp_path / "images" / "train" / "ramen" / "gray.jpg"
    img1.parent.mkdir(parents=True, exist_ok=True)
    img2.parent.mkdir(parents=True, exist_ok=True)

    Image.new("RGBA", (64, 48), (255, 0, 0, 128)).save(img1)
    Image.new("L", (40, 80), 120).save(img2)

    df = pd.DataFrame(
        [
            {"image_rel_path": "images/train/pie/rgba.png", "text": "apple pie recipe", "label_id": 0},
            {"image_rel_path": "images/train/ramen/gray.jpg", "text": "ramen soup noodles", "label_id": 1},
        ]
    )
    ds = UPMCMultimodalDataset(
        df=df,
        data_root=tmp_path,
        tokenizer=DummyTokenizer(),
        max_len=32,
        image_size=224,
        is_train=False,
    )
    item0 = ds[0]
    item1 = ds[1]
    assert item0["pixel_values"].shape == (3, 224, 224)
    assert item1["pixel_values"].shape == (3, 224, 224)
    assert item0["pixel_values"].dtype == torch.float32
    assert item0["label"] == 0
    assert len(item1["input_ids"]) > len(item0["input_ids"]) - 1


def test_multimodal_collator_dynamic_pads_and_masks(tmp_path: Path):
    from src.dataset import MultimodalCollator

    collator = MultimodalCollator(pad_token_id=0)
    batch = [
        {
            "pixel_values": torch.randn(3, 224, 224),
            "input_ids": [101, 15, 22, 102],
            "label": 3,
        },
        {
            "pixel_values": torch.randn(3, 224, 224),
            "input_ids": [101, 11, 22, 33, 44, 55, 102],
            "label": 7,
        },
    ]
    out = collator(batch)
    assert out["pixel_values"].shape == (2, 3, 224, 224)
    assert out["input_ids"].shape == (2, 7)
    assert out["attention_mask"].shape == (2, 7)
    assert out["labels"].tolist() == [3, 7]
    assert out["input_ids"][0].tolist() == [101, 15, 22, 102, 0, 0, 0]
    assert out["attention_mask"][0].tolist() == [1, 1, 1, 1, 0, 0, 0]
    assert out["attention_mask"][1].tolist() == [1, 1, 1, 1, 1, 1, 1]


def test_multimodal_dataset_skips_image_io_when_load_images_false(tmp_path: Path):
    from src.dataset import MultimodalCollator, UPMCMultimodalDataset

    df = pd.DataFrame(
        [
            {"image_rel_path": "images/train/pie/does_not_exist.jpg", "text": "apple pie recipe", "label_id": 0},
            {"image_rel_path": "images/train/ramen/missing_too.jpg", "text": "ramen soup noodles", "label_id": 1},
        ]
    )
    ds = UPMCMultimodalDataset(
        df=df,
        data_root=tmp_path,
        tokenizer=DummyTokenizer(),
        max_len=32,
        image_size=224,
        is_train=False,
        load_images=False,
    )
    out = MultimodalCollator(pad_token_id=0)([ds[0], ds[1]])
    assert out["pixel_values"].shape == (2, 1)
    assert out["input_ids"].shape[0] == 2
    assert out["labels"].tolist() == [0, 1]


def test_multimodal_dataset_supports_absolute_feedback_image_paths(tmp_path: Path):
    from src.dataset import UPMCMultimodalDataset

    data_root = tmp_path / "upmc_root"
    data_root.mkdir(parents=True, exist_ok=True)
    fb_images = tmp_path / "feedback_store" / "images"
    fb_images.mkdir(parents=True, exist_ok=True)

    abs_img_1 = fb_images / "cookie_fb_1.jpg"
    abs_img_2 = fb_images / "cookie_fb_2.jpg"
    Image.new("RGB", (96, 80), (180, 110, 60)).save(abs_img_1)
    Image.new("RGB", (80, 96), (90, 150, 210)).save(abs_img_2)

    df = pd.DataFrame(
        [
            {"image_rel_path": str(abs_img_1.resolve()), "text": "chocolate chip cookie", "label_id": 101},
            {"image_rel_path": abs_img_2.resolve().as_posix(), "text": "", "label_id": 101},
        ]
    )
    ds = UPMCMultimodalDataset(
        df=df,
        data_root=data_root,
        tokenizer=DummyTokenizer(),
        max_len=32,
        image_size=64,
        is_train=False,
        load_images=True,
    )
    item0 = ds[0]
    item1 = ds[1]
    assert item0["pixel_values"].shape == (3, 64, 64)
    assert item0["label"] == 101
    assert item1["pixel_values"].shape == (3, 64, 64)
    assert item1["label"] == 101
    assert len(item1["input_ids"]) >= 1


def test_multimodal_dataset_reads_sqlite_blobs_and_is_pickle_safe(tmp_path: Path):
    import io
    import pickle
    from src.dataset import UPMCMultimodalDataset
    from src.feedback_db import make_blob_uri, upsert_image_blob

    blob_db = tmp_path / "feedback_blobs.sqlite"
    for name, color in (("blob_a.jpg", (210, 90, 40)), ("blob_b.png", (40, 140, 210))):
        buf = io.BytesIO()
        fmt = "PNG" if name.endswith(".png") else "JPEG"
        Image.new("RGB", (72, 64), color).save(buf, format=fmt)
        upsert_image_blob(blob_db, name, buf.getvalue())

    df = pd.DataFrame(
        [
            {"image_rel_path": make_blob_uri(blob_db, "blob_a.jpg"), "text": "completo italiano", "label_id": 101},
            {"image_rel_path": make_blob_uri(blob_db, "blob_b.png"), "text": "papas fritas", "label_id": 40},
        ]
    )
    ds = UPMCMultimodalDataset(
        df=df,
        data_root=tmp_path,
        tokenizer=DummyTokenizer(),
        max_len=32,
        image_size=64,
        is_train=False,
        load_images=True,
    )
    assert ds[0]["pixel_values"].shape == (3, 64, 64)
    assert ds[0]["label"] == 101

    # Simulate Windows DataLoader spawn worker pickling even after opening SQLite connection
    unpickled = pickle.loads(pickle.dumps(ds))
    item1 = unpickled[1]
    assert item1["pixel_values"].shape == (3, 64, 64)
    assert item1["label"] == 40
    ds.close()
    unpickled.close()


def test_dataset_and_collator_pad_multi_label_ids_with_minus_one(tmp_path: Path):
    from src.dataset import MultimodalCollator, UPMCMultimodalDataset

    img0 = tmp_path / "a.jpg"
    img1 = tmp_path / "b.jpg"
    Image.new("RGB", (64, 64), (200, 100, 50)).save(img0)
    Image.new("RGB", (64, 64), (50, 100, 200)).save(img1)

    df = pd.DataFrame(
        [
            {"image_rel_path": "a.jpg", "text": "milanesa with fries", "label_id": 10, "multi_label_ids": "10,4,10"},
            {"image_rel_path": "b.jpg", "text": "ramen bowl", "label_id": 2, "multi_label_ids": ""},
        ]
    )
    ds = UPMCMultimodalDataset(
        df=df,
        data_root=tmp_path,
        tokenizer=DummyTokenizer(),
        max_len=16,
        image_size=64,
        is_train=False,
    )
    assert ds[0]["multi_labels"] == [10, 4]
    assert ds[1]["multi_labels"] == [2]

    batch = MultimodalCollator(pad_token_id=0)([ds[0], ds[1]])
    assert batch["labels"].tolist() == [10, 2]
    assert batch["multi_labels"].shape == (2, 2)
    assert batch["multi_labels"].tolist() == [[10, 4], [2, -1]]


def test_dataset_word_dropout_is_train_only_and_non_mutating(tmp_path: Path):
    from src.dataset import UPMCMultimodalDataset

    df = pd.DataFrame(
        [
            {
                "image_rel_path": "missing.jpg",
                "text": "guiso de lentejas con chorizo colorado panceta papa zanahoria cebolla ajo laurel pimenton",
                "label_id": 0,
            }
        ]
    )
    tok = DummyTokenizer()
    ds_eval = UPMCMultimodalDataset(
        df=df,
        data_root=tmp_path,
        tokenizer=tok,
        max_len=32,
        is_train=False,
        load_images=False,
        text_word_dropout=0.45,
    )
    orig_ids = list(ds_eval.input_ids[0])
    assert ds_eval[0]["input_ids"] == orig_ids

    torch.manual_seed(7)
    ds_train = UPMCMultimodalDataset(
        df=df,
        data_root=tmp_path,
        tokenizer=tok,
        max_len=32,
        is_train=True,
        load_images=False,
        text_word_dropout=0.45,
    )
    stored_before = list(ds_train.input_ids[0])
    dropped_once = ds_train[0]["input_ids"]
    assert ds_train.input_ids[0] == stored_before  # never mutates underlying cache
    assert dropped_once[0] == stored_before[0]  # preserves leading token
    assert 3 <= len(dropped_once) <= len(stored_before)


def test_train_transform_includes_random_erasing_and_collator_pads_negative_labels(tmp_path: Path):
    from src.dataset import MultimodalCollator, UPMCMultimodalDataset, build_image_transform

    train_tf = build_image_transform(image_size=128, is_train=True)
    tf_names = [type(t).__name__ for t in train_tf.transforms]
    assert "Normalize" in tf_names and "RandomErasing" in tf_names
    assert tf_names.index("RandomErasing") > tf_names.index("Normalize")

    img0 = tmp_path / "a.jpg"
    img1 = tmp_path / "b.jpg"
    Image.new("RGB", (64, 64), (190, 90, 60)).save(img0)
    Image.new("RGB", (64, 64), (60, 90, 190)).save(img1)

    df = pd.DataFrame(
        [
            {"image_rel_path": "a.jpg", "text": "burger", "label_id": 0, "multi_label_ids": "0", "negative_label_ids": "0,2,5"},
            {"image_rel_path": "b.jpg", "text": "ramen", "label_id": 1, "multi_label_ids": "1", "negative_label_ids": ""},
        ]
    )
    ds = UPMCMultimodalDataset(
        df=df,
        data_root=tmp_path,
        tokenizer=DummyTokenizer(),
        max_len=16,
        image_size=64,
        is_train=False,
    )
    # Positive label 0 is filtered out of negative_labels automatically
    assert ds[0]["negative_labels"] == [2, 5]
    assert ds[1]["negative_labels"] == []

    batch = MultimodalCollator(pad_token_id=0)([ds[0], ds[1]])
    assert batch["negative_labels"].shape == (2, 2)
    assert batch["negative_labels"].tolist() == [[2, 5], [-1, -1]]

    # When no sample carries negative labels, collator omits the key cleanly
    batch_no_neg = MultimodalCollator(pad_token_id=0)([ds[1]])
    assert "negative_labels" not in batch_no_neg


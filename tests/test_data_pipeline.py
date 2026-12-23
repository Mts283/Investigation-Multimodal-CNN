from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from PIL import Image


def test_clean_food_text_strips_urls_html_and_handles_empty():
    from src.data_pipeline import clean_food_text

    raw = "RT @chef: Check <b>Best Apple Pie</b> recipe!! https://example.com/pie?id=1 <br />Yum!"
    assert clean_food_text(raw) == "Check Best Apple Pie recipe!! Yum!"
    assert clean_food_text('<p>Text <a rel="nofollow" href="https://example.com/a">link</a></p>') == "Text link"
    assert clean_food_text('Intro <a rel="nofollow" href="') == "Intro"
    assert clean_food_text('Intro <a rel="nofollow" href="https://example.com') == "Intro"
    assert clean_food_text("Cookin&#8217; Canuck &amp; Pie &raquo; Recipe") == "Cookin’ Canuck & Pie » Recipe"
    assert clean_food_text(None) == ""
    assert clean_food_text(float("nan")) == ""
    assert clean_food_text("   ") == ""


def test_ablation_presets_match_five_stage_spec():
    from src.config import get_ablation_presets

    presets = get_ablation_presets(subset=0.25)
    assert list(presets.keys()) == [
        "exp1_vision_only",
        "exp2_text_only",
        "exp3_late_fusion",
        "exp4_concat_mlp",
        "exp5_gmu_fusion",
    ]
    assert presets["exp1_vision_only"].modality == "vision"
    assert presets["exp2_text_only"].modality == "text"
    assert presets["exp3_late_fusion"].fusion_type == "late_fusion"
    assert presets["exp4_concat_mlp"].fusion_type == "concat_mlp"
    assert presets["exp5_gmu_fusion"].fusion_type == "gmu"
    assert all(cfg.num_classes == 101 for cfg in presets.values())
    assert presets["exp4_concat_mlp"].proj_dim == 256
    assert presets["exp5_gmu_fusion"].proj_dim == 256


def test_parse_upmc_csv_handles_header_variants_and_paths(tmp_path: Path):
    from src.data_pipeline import parse_upmc_split_csv

    # Headerless CSV variant (like raw texts/train_titles.csv)
    headerless = tmp_path / "train_titles.csv"
    headerless.write_text(
        "apple_pie/img_001.jpg,Classic Homemade Apple Pie Recipe,apple_pie\n"
        "sushi/img_002.jpg,Fresh Salmon Sushi Roll https://x.co/1,sushi\n",
        encoding="utf-8",
    )
    df1 = parse_upmc_split_csv(headerless)
    assert list(df1.columns) == ["image_rel_path", "text", "label_name"]
    assert len(df1) == 2
    assert df1.loc[0, "image_rel_path"] == "apple_pie/img_001.jpg"
    assert df1.loc[1, "label_name"] == "sushi"

    # Headered CSV variant (like UPMC id,text,annotation,label with UTF-8 BOM)
    headered = tmp_path / "train.csv"
    headered.write_text(
        "\ufeffid,text,annotation,label\n"
        "img_003.jpg,Spicy Ramen Bowl,ramen,77\n",
        encoding="utf-8",
    )
    df2 = parse_upmc_split_csv(headered)
    assert len(df2) == 1
    assert df2.loc[0, "image_rel_path"] == "ramen/img_003.jpg"
    assert df2.loc[0, "text"] == "Spicy Ramen Bowl"
    assert df2.loc[0, "label_name"] == "ramen"


def test_build_manifest_filters_missing_and_corrupt_images(tmp_path: Path):
    from src.data_pipeline import build_manifest_from_upmc_dir

    root = tmp_path / "upmc"
    for split in ("train", "test"):
        for cls in ("apple_pie", "ramen"):
            (root / "images" / split / cls).mkdir(parents=True, exist_ok=True)
    (root / "texts").mkdir(parents=True, exist_ok=True)

    # Valid images
    Image.new("RGB", (32, 32), color=(200, 100, 50)).save(
        root / "images" / "train" / "apple_pie" / "ok1.jpg"
    )
    Image.new("RGBA", (32, 32), color=(50, 100, 200, 255)).save(
        root / "images" / "train" / "ramen" / "ok2.png"
    )
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(
        root / "images" / "test" / "apple_pie" / "ok_test.jpg"
    )
    # Corrupt image
    (root / "images" / "train" / "apple_pie" / "corrupt.jpg").write_bytes(b"not_an_image")

    (root / "texts" / "train_titles.csv").write_text(
        "apple_pie/ok1.jpg,Great Apple Pie,apple_pie\n"
        "ramen/ok2.png,Hot Ramen Noodles,ramen\n"
        "apple_pie/corrupt.jpg,Corrupt Image Pie,apple_pie\n"
        "apple_pie/missing.jpg,Missing File Pie,apple_pie\n"
        "ramen/ok2.png,https://only-url.com,ramen\n",
        encoding="utf-8",
    )
    (root / "texts" / "test_titles.csv").write_text(
        "apple_pie/ok_test.jpg,Test Apple Pie,apple_pie\n",
        encoding="utf-8",
    )

    manifest_path = tmp_path / "manifest.csv"
    df = build_manifest_from_upmc_dir(root, manifest_path=manifest_path, verify_images=True)

    assert manifest_path.exists()
    assert len(df) == 3  # ok1, ok2, ok_test; corrupt, missing, and url-only empty text dropped
    assert set(df["split"]) == {"train", "test"}
    assert sorted(df["label_name"].unique().tolist()) == ["apple_pie", "ramen"]


def test_split_manifest_preserves_test_isolation_and_validates_subset(tmp_path: Path):
    from src.data_pipeline import load_and_split_manifest

    rows = []
    for label_id, label_name in enumerate(["apple_pie", "ramen", "sushi"]):
        for i in range(20):
            rows.append(
                {
                    "sample_id": f"train_{label_name}_{i}",
                    "split": "train",
                    "label_id": label_id,
                    "label_name": label_name,
                    "image_rel_path": f"images/train/{label_name}/{i}.jpg",
                    "text": f"Delicious {label_name} recipe {i}",
                }
            )
        for i in range(10):
            rows.append(
                {
                    "sample_id": f"test_{label_name}_{i}",
                    "split": "test",
                    "label_id": label_id,
                    "label_name": label_name,
                    "image_rel_path": f"images/test/{label_name}/{i}.jpg",
                    "text": f"Test {label_name} dish {i}",
                }
            )

    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)

    splits = load_and_split_manifest(manifest, val_size=0.2, subset=0.5, seed=42)
    assert len(splits.train_df) + len(splits.val_df) == 30  # 50% of 60 train
    assert len(splits.test_df) == 15  # 50% of 30 test
    assert set(splits.train_df["sample_id"]).isdisjoint(set(splits.val_df["sample_id"]))
    assert set(splits.train_df["sample_id"]).isdisjoint(set(splits.test_df["sample_id"]))
    assert set(splits.val_df["sample_id"]).isdisjoint(set(splits.test_df["sample_id"]))
    assert splits.label_names == ("apple_pie", "ramen", "sushi")

    with pytest.raises(ValueError, match="subset must be in"):
        load_and_split_manifest(manifest, subset=0.0)


def _write_rgb_file(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path, format="JPEG", quality=90)


def test_feedback_ingestion_skips_corrupt_entries_and_gates_small_classes(tmp_path: Path, capsys):
    import json

    from src.data_pipeline import load_and_split_manifest, load_feedback_records
    from src.labels import UPMC_FOOD101_LABELS

    manifest_rows = []
    for label_id, label_name in enumerate(UPMC_FOOD101_LABELS):
        for i in range(4):
            manifest_rows.append(
                {
                    "sample_id": f"train_{label_name}_{i}",
                    "split": "train",
                    "label_id": label_id,
                    "label_name": label_name,
                    "image_rel_path": f"images/train/{label_name}/{i}.jpg",
                    "text": f"Web title {label_name} {i}",
                }
            )
        for i in range(2):
            manifest_rows.append(
                {
                    "sample_id": f"test_{label_name}_{i}",
                    "split": "test",
                    "label_id": label_id,
                    "label_name": label_name,
                    "image_rel_path": f"images/test/{label_name}/{i}.jpg",
                    "text": f"Web title test {label_name} {i}",
                }
            )

    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest, index=False)

    fb_dir = tmp_path / "feedback"
    fb_img_dir = fb_dir / "images"
    fb_img_dir.mkdir(parents=True, exist_ok=True)
    fb_jsonl = fb_dir / "feedback.jsonl"

    lines: list[str] = ["{corrupt json line"]

    # Blank true_label (should be skipped with warning)
    blank_img = fb_img_dir / "blank_lbl.jpg"
    _write_rgb_file(blank_img, (15, 25, 35))
    lines.append(
        json.dumps(
            {
                "image_rel_path": "images/blank_lbl.jpg",
                "raw_query": "mystery plate",
                "translated_text": "mystery plate",
                "true_label": "   ",
            }
        )
    )

    # 12 Cookies rows: cookie_0 and cookie_1 share identical RGB bytes; 2 rows have empty text
    cookie_0 = fb_img_dir / "cookie_0.jpg"
    cookie_1 = fb_img_dir / "cookie_1.jpg"
    _write_rgb_file(cookie_0, (120, 80, 40))
    cookie_1.write_bytes(cookie_0.read_bytes())

    for idx in range(12):
        if idx >= 2:
            _write_rgb_file(fb_img_dir / f"cookie_{idx}.jpg", (30 + idx * 15, 60 + idx * 5, 100))
        is_empty = idx in (10, 11)
        lines.append(
            json.dumps(
                {
                    "image_rel_path": f"images/cookie_{idx}.jpg",
                    "raw_query": "" if is_empty else f"galleta {idx}",
                    "translated_text": "" if is_empty else f"baked chocolate chip cookie {idx}",
                    "true_label": "Cookies",
                }
            )
        )

    # 3 chorizo rows (< min_feedback_samples=10 -> gated out)
    for idx in range(3):
        _write_rgb_file(fb_img_dir / f"chorizo_{idx}.jpg", (180, 30 + idx * 20, 30))
        lines.append(
            json.dumps(
                {
                    "image_rel_path": f"images/chorizo_{idx}.jpg",
                    "raw_query": f"chorizo {idx}",
                    "translated_text": f"grilled chorizo sausage {idx}",
                    "true_label": "chorizo",
                }
            )
        )

    # 1 missing image row (should be skipped with warning)
    lines.append(
        json.dumps(
            {
                "image_rel_path": "images/missing_taco.jpg",
                "raw_query": "taco",
                "translated_text": "beef taco",
                "true_label": "tacos",
            }
        )
    )

    # 1 baklava row (known class, translated_text="" -> fallback to cleaned raw_query)
    _write_rgb_file(fb_img_dir / "bak_0.jpg", (210, 170, 90))
    lines.append(
        json.dumps(
            {
                "image_rel_path": "images/bak_0.jpg",
                "raw_query": "  phyllo dough honey  ",
                "translated_text": "",
                "true_label": "baklava",
            }
        )
    )

    fb_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

    records = load_feedback_records(fb_jsonl, known_labels=UPMC_FOOD101_LABELS)
    captured = capsys.readouterr().out
    assert "Skipping" in captured or "skipping" in captured.lower()
    assert len(records) == 16  # 12 cookies + 3 chorizo + 1 baklava
    assert records[0]["image_sha1"] == records[1]["image_sha1"]
    assert records[-1]["text"] == "phyllo dough honey"
    assert records[-1]["is_new_class"] is False

    splits = load_and_split_manifest(
        manifest_path=manifest,
        val_size=0.2,
        subset=1.0,
        seed=42,
        feedback_jsonl_path=fb_jsonl,
        include_feedback=True,
        min_feedback_samples=10,
        feedback_oversample=4,
    )

    assert len(splits.label_names) == 102
    assert splits.label_names[:101] == UPMC_FOOD101_LABELS
    assert splits.label_names[101] == "cookies"
    assert "chorizo" not in splits.label_names
    for df_s in (splits.train_df, splits.val_df, splits.test_df):
        assert "chorizo" not in set(df_s["label_name"])
        assert not any("missing_taco.jpg" in str(p) for p in df_s["image_rel_path"])

    assert (splits.val_df["label_name"] == "cookies").sum() >= 1
    assert (splits.test_df["label_name"] == "cookies").sum() >= 1
    assert (splits.train_df["label_name"] == "cookies").sum() >= 8 * 4

    # Base 101 test set stays strictly isolated
    assert len(splits.test_df[splits.test_df["label_id"] < 101]) == 202

    assert any("bak_0.jpg" in str(p) for p in splits.train_df["image_rel_path"])
    assert not any("bak_0.jpg" in str(p) for p in splits.val_df["image_rel_path"])
    assert not any("bak_0.jpg" in str(p) for p in splits.test_df["image_rel_path"])
    assert "phyllo dough honey" in splits.train_df["text"].tolist()

    # Photo-only empty-text rows are preserved in splits
    cookies_texts = (
        splits.train_df[splits.train_df["label_name"] == "cookies"]["text"].tolist()
        + splits.val_df[splits.val_df["label_name"] == "cookies"]["text"].tolist()
        + splits.test_df[splits.test_df["label_name"] == "cookies"]["text"].tolist()
    )
    assert "" in cookies_texts

    # Identical bytes (cookie_0 & cookie_1) must never split across train vs val/test
    def _splits_containing(needle: str) -> set[str]:
        found = set()
        for name, df_s in (("train", splits.train_df), ("val", splits.val_df), ("test", splits.test_df)):
            if any(needle in str(p) for p in df_s["image_rel_path"]):
                found.add(name)
        return found

    c0_splits = _splits_containing("cookie_0.jpg")
    c1_splits = _splits_containing("cookie_1.jpg")
    assert len(c0_splits) == 1
    assert c0_splits == c1_splits


def test_ingredient_augmentation_touches_only_train_df(tmp_path: Path):
    from src.config import PROJECT_ROOT
    from src.data_pipeline import apply_ingredient_augmentation, load_and_split_manifest

    rows = []
    for label_id, label_name in enumerate(["apple_pie", "baklava", "ramen"]):
        for i in range(4):
            rows.append(
                {
                    "sample_id": f"train_{label_name}_{i}",
                    "split": "train",
                    "label_id": label_id,
                    "label_name": label_name,
                    "image_rel_path": f"images/train/{label_name}/{i}.jpg",
                    "text": f"Web title {label_name} {i}",
                }
            )
        for i in range(2):
            rows.append(
                {
                    "sample_id": f"test_{label_name}_{i}",
                    "split": "test",
                    "label_id": label_id,
                    "label_name": label_name,
                    "image_rel_path": f"images/test/{label_name}/{i}.jpg",
                    "text": f"Web title test {label_name} {i}",
                }
            )

    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    profiles_path = PROJECT_ROOT / "data" / "ingredient_profiles.json"

    splits = load_and_split_manifest(
        manifest_path=manifest,
        val_size=0.25,
        subset=1.0,
        seed=42,
        ingredient_profiles_path=profiles_path,
        ingredient_aug_per_class=10,
    )

    train_baklava = splits.train_df[splits.train_df["label_name"] == "baklava"]
    val_baklava = splits.val_df[splits.val_df["label_name"] == "baklava"]
    test_baklava = splits.test_df[splits.test_df["label_name"] == "baklava"]

    assert len(train_baklava) == 3 + 10
    assert any("phyllo" in str(t).lower() for t in train_baklava["text"].tolist())
    assert any(" | " in str(t) for t in train_baklava["text"].tolist())

    assert all(str(t).startswith("Web title") for t in val_baklava["text"].tolist())
    assert all(str(t).startswith("Web title") for t in test_baklava["text"].tolist())
    assert not any("phyllo" in str(t).lower() for t in splits.val_df["text"].tolist())
    assert not any("phyllo" in str(t).lower() for t in splits.test_df["text"].tolist())

    # Direct helper check: non-mutating and exact aug_per_class rows per matched class
    base_train = splits.val_df.copy()
    aug_out = apply_ingredient_augmentation(base_train, profiles_path=profiles_path, aug_per_class=6, seed=42)
    assert len(base_train) == 3  # original df unchanged
    assert len(aug_out) == 3 + 6 * 3


def test_ingredient_augmentation_handles_json_null_fields(tmp_path: Path):
    import json
    from src.data_pipeline import apply_ingredient_augmentation

    base_df = pd.DataFrame(
        [
            {
                "sample_id": "train_apple_0",
                "split": "train",
                "label_id": 0,
                "label_name": "apple_pie",
                "image_rel_path": "images/train/apple_pie/0.jpg",
                "text": "Apple pie slice",
            },
            {
                "sample_id": "train_ramen_0",
                "split": "train",
                "label_id": 1,
                "label_name": "ramen",
                "image_rel_path": "images/train/ramen/0.jpg",
                "text": "Hot ramen bowl",
            },
        ]
    )
    null_profiles = tmp_path / "profiles_null.json"
    null_profiles.write_text(
        json.dumps(
            {
                "apple_pie": {
                    "ingredients": None,
                    "preparations": None,
                    "descriptions": ["Warm cinnamon apple pie"],
                },
                "ramen": {
                    "ingredients": None,
                    "preparations": None,
                    "descriptions": None,
                },
            }
        ),
        encoding="utf-8",
    )
    aug_df = apply_ingredient_augmentation(base_df, profiles_path=null_profiles, aug_per_class=2, seed=42)
    assert len(aug_df) == 2 + 2
    apple_aug = aug_df[aug_df["sample_id"].astype(str).str.startswith("ingaug_apple_pie_")]
    assert len(apple_aug) == 2
    assert all(bool(str(t).strip()) for t in apple_aug["text"].tolist())


def test_contrastive_profiles_and_completo_train_only_augmentation(tmp_path: Path):
    import json
    from src.config import PROJECT_ROOT
    from src.data_pipeline import load_and_split_manifest

    profiles_path = PROJECT_ROOT / "data" / "ingredient_profiles.json"
    profiles = json.loads(profiles_path.read_text(encoding="utf-8"))

    fries_text = " ".join(profiles["french_fries"]["ingredients"] + profiles["french_fries"]["descriptions"]).lower()
    poutine_text = " ".join(profiles["poutine"]["ingredients"] + profiles["poutine"]["descriptions"]).lower()
    hot_dog_text = " ".join(profiles["hot_dog"]["ingredients"] + profiles["hot_dog"]["descriptions"]).lower()

    assert "no gravy" in fries_text and "plain" in fries_text
    assert "cheese curds" in poutine_text and "brown beef gravy" in poutine_text
    assert "mustard" in hot_dog_text and "without mashed avocado" in hot_dog_text

    # Prepare tiny manifest + feedback with 12 unique completo photos
    rows = []
    for lid, lname in enumerate(("hot_dog", "french_fries", "poutine")):
        for i in range(4):
            rows.append(
                {
                    "sample_id": f"train_{lname}_{i}",
                    "split": "train",
                    "label_id": lid,
                    "label_name": lname,
                    "image_rel_path": f"images/train/{lname}/{i}.jpg",
                    "text": f"Web title {lname} {i}",
                }
            )
        for i in range(2):
            rows.append(
                {
                    "sample_id": f"test_{lname}_{i}",
                    "split": "test",
                    "label_id": lid,
                    "label_name": lname,
                    "image_rel_path": f"images/test/{lname}/{i}.jpg",
                    "text": f"Web test {lname} {i}",
                }
            )
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)

    fb_dir = tmp_path / "fb"
    img_dir = fb_dir / "images"
    img_dir.mkdir(parents=True)
    fb_lines = []
    for i in range(12):
        rel = f"images/comp_{i}.jpg"
        (fb_dir / rel).write_bytes(f"unique-completo-img-{i}".encode("utf-8"))
        fb_lines.append(
            json.dumps(
                {
                    "image_rel_path": rel,
                    "raw_query": f"completo {i}",
                    "translated_text": f"raw_completo_caption_{i}",
                    "is_correct": False,
                    "true_label": "completo",
                    "is_new_class": True,
                }
            )
        )
    fb_jsonl = fb_dir / "feedback.jsonl"
    fb_jsonl.write_text("\n".join(fb_lines) + "\n", encoding="utf-8")

    splits = load_and_split_manifest(
        manifest_path=manifest,
        val_size=0.25,
        subset=1.0,
        seed=42,
        feedback_jsonl_path=fb_jsonl,
        include_feedback=True,
        min_feedback_samples=10,
        feedback_oversample=2,
        ingredient_profiles_path=profiles_path,
        ingredient_aug_per_class=5,
    )

    train_completo = splits.train_df[splits.train_df["label_name"] == "completo"]
    val_completo = splits.val_df[splits.val_df["label_name"] == "completo"]
    test_completo = splits.test_df[splits.test_df["label_name"] == "completo"]

    assert any(str(sid).startswith("ingaug_completo_") for sid in train_completo["sample_id"].tolist())
    assert any(
        "palta" in t.lower() or "avocado" in t.lower()
        for t in train_completo["text"].astype(str).tolist()
    )
    assert all(str(t).startswith("raw_completo_caption_") for t in val_completo["text"].tolist())
    assert all(str(t).startswith("raw_completo_caption_") for t in test_completo["text"].tolist())


def test_load_and_split_manifest_from_sqlite_blob_store_and_strict_missing(tmp_path: Path):
    import io
    from PIL import Image
    from src.data_pipeline import load_and_split_manifest
    from src.feedback_db import SQLITE_BLOB_PREFIX, init_db, upsert_feedback_record, upsert_image_blob

    rows = []
    for lid, lname in enumerate(("apple_pie", "ramen")):
        for i in range(4):
            rows.append(
                {
                    "sample_id": f"train_{lname}_{i}",
                    "split": "train",
                    "label_id": lid,
                    "label_name": lname,
                    "image_rel_path": f"images/train/{lname}/{i}.jpg",
                    "text": f"Web {lname} {i}",
                }
            )
        for i in range(2):
            rows.append(
                {
                    "sample_id": f"test_{lname}_{i}",
                    "split": "test",
                    "label_id": lid,
                    "label_name": lname,
                    "image_rel_path": f"images/test/{lname}/{i}.jpg",
                    "text": f"Web test {lname} {i}",
                }
            )
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)

    fb_dir = tmp_path / "fb"
    db_path = init_db(fb_dir / "feedback.sqlite")
    blob_db = fb_dir / "feedback_blobs.sqlite"

    for i in range(12):
        fname = f"auto_milanesa_{i:02d}.jpg"
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (100 + i * 10, 80, 60)).save(buf, format="JPEG")
        sha1 = upsert_image_blob(blob_db, fname, buf.getvalue())
        upsert_feedback_record(
            db_path,
            {
                "timestamp": f"2026-11-18T00:{i:02d}:00+00:00",
                "run_id": "auto_collector",
                "image_rel_path": f"images/{fname}",
                "raw_query": f"milanesa crispy cutlet {i}",
                "translated_text": f"milanesa crispy cutlet {i}",
                "true_label": "milanesa",
                "is_correct": False,
                "is_new_class": True,
            },
            image_sha1=sha1,
            image_bytes=len(buf.getvalue()),
            storage_mode="drive_archive",
            drive_file_id="fid_1",
            synced_at="2026-11-18T01:00:00+00:00",
        )

    splits = load_and_split_manifest(
        manifest_path=manifest,
        val_size=0.25,
        subset=1.0,
        seed=42,
        include_feedback=True,
        min_feedback_samples=10,
        feedback_oversample=2,
        feedback_db_path=db_path,
        feedback_blob_db_path=blob_db,
        strict_feedback_images=True,
    )
    assert "milanesa" in splits.label_names
    for split_df in (splits.train_df, splits.val_df, splits.test_df):
        mil_rows = split_df[split_df["label_name"] == "milanesa"]
        assert not mil_rows.empty
        assert all(str(p).startswith(SQLITE_BLOB_PREFIX) for p in mil_rows["image_rel_path"])

    # Missing blob raises RuntimeError when strict_feedback_images=True
    upsert_feedback_record(
        db_path,
        {
            "timestamp": "2026-11-18T05:00:00+00:00",
            "run_id": "auto_collector",
            "image_rel_path": "images/missing_blob.jpg",
            "true_label": "milanesa",
            "is_correct": False,
            "is_new_class": True,
        },
        storage_mode="drive_archive",
        drive_file_id="fid_2",
        synced_at="2026-11-18T05:01:00+00:00",
    )
    with pytest.raises(RuntimeError, match="Faltan 1 imágenes"):
        load_and_split_manifest(
            manifest_path=manifest,
            val_size=0.25,
            subset=1.0,
            seed=42,
            include_feedback=True,
            min_feedback_samples=10,
            feedback_oversample=2,
            feedback_db_path=db_path,
            feedback_blob_db_path=blob_db,
            strict_feedback_images=True,
        )


def test_multidish_feedback_ingestion_preserves_multi_label_ids_without_synthetic_classes(tmp_path: Path):
    import io
    from src.data_pipeline import load_and_split_manifest
    from src.feedback_db import init_db, upsert_feedback_record, upsert_image_blob
    from src.labels import UPMC_FOOD101_LABELS

    manifest_rows = []
    for lid, lname in enumerate(UPMC_FOOD101_LABELS):
        for i in range(4):
            manifest_rows.append(
                {
                    "sample_id": f"train_{lname}_{i}",
                    "split": "train",
                    "label_id": lid,
                    "label_name": lname,
                    "image_rel_path": f"images/train/{lname}/{i}.jpg",
                    "text": f"Web {lname} {i}",
                }
            )
        for i in range(2):
            manifest_rows.append(
                {
                    "sample_id": f"test_{lname}_{i}",
                    "split": "test",
                    "label_id": lid,
                    "label_name": lname,
                    "image_rel_path": f"images/test/{lname}/{i}.jpg",
                    "text": f"Web test {lname} {i}",
                }
            )
    manifest = tmp_path / "manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest, index=False)

    fb_dir = tmp_path / "fb"
    db_path = init_db(fb_dir / "feedback.sqlite")
    blob_db = fb_dir / "feedback_blobs.sqlite"

    for i in range(11):
        fname = f"auto_milanesa_{i:02d}.jpg"
        buf = io.BytesIO()
        Image.new("RGB", (64, 64), (100 + i * 10, 80, 60)).save(buf, format="JPEG")
        sha1 = upsert_image_blob(blob_db, fname, buf.getvalue())
        # First sample is a combo plate: milanesa + french_fries + caesar_salad
        companions = ["french_fries", "caesar_salad"] if i == 0 else []
        upsert_feedback_record(
            db_path,
            {
                "timestamp": f"2026-11-20T00:{i:02d}:00+00:00",
                "run_id": "gradio_manual" if i == 0 else "auto_collector",
                "image_rel_path": f"images/{fname}",
                "raw_query": "milanesa con papas fritas y ensalada" if i == 0 else f"milanesa {i}",
                "translated_text": "milanesa with french fries and caesar salad" if i == 0 else f"milanesa {i}",
                "true_label": "milanesa",
                "companion_labels": companions,
                "is_correct": True,
                "is_new_class": True,
            },
            image_sha1=sha1,
            image_bytes=len(buf.getvalue()),
        )

    splits = load_and_split_manifest(
        manifest_path=manifest,
        val_size=0.25,
        subset=1.0,
        seed=42,
        include_feedback=True,
        min_feedback_samples=10,
        feedback_oversample=1,
        ingredient_aug_per_class=0,
        feedback_db_path=db_path,
        feedback_blob_db_path=blob_db,
        strict_feedback_images=True,
    )
    # Must NOT create a fake merged class like "milanesa_french_fries"
    assert list(splits.label_names) == list(UPMC_FOOD101_LABELS) + ["milanesa"]
    all_rows = pd.concat([splits.train_df, splits.val_df, splits.test_df], ignore_index=True)
    assert "multi_label_ids" in all_rows.columns
    multi_non_empty = all_rows[all_rows["multi_label_ids"].astype(str).str.strip() != ""]
    assert len(multi_non_empty) == 1
    expected_ids = {
        splits.label_names.index("milanesa"),
        splits.label_names.index("french_fries"),
        splits.label_names.index("caesar_salad"),
    }
    parsed_ids = {int(x) for x in str(multi_non_empty.iloc[0]["multi_label_ids"]).split(",")}
    assert parsed_ids == expected_ids


def test_adaptive_feedback_oversample_and_bilingual_mode3_synthesis(tmp_path: Path):
    import json
    from src.data_pipeline import _merge_feedback_into_splits, _synthesize_ingredient_text

    # Dense class (210 train rows -> rounded ratio 640/210 = 3 instead of 15x);
    # Rare class (10 train rows -> full 15x = 150 rows).
    base_train = pd.DataFrame(
        [{"sample_id": "base_0", "split": "train", "label_id": 0, "label_name": "apple_pie", "image_rel_path": "a.jpg", "text": "apple pie"}]
    )
    empty_df = pd.DataFrame(columns=base_train.columns)
    fb_jsonl = tmp_path / "fb.jsonl"
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for idx in range(300):
        fname = f"dense_{idx}.jpg"
        _write_rgb_file(img_dir / fname, (idx % 200 + 20, 80, 90))
        lines.append(json.dumps({"image_rel_path": f"images/{fname}", "raw_query": f"milanesa {idx}", "translated_text": f"milanesa {idx}", "true_label": "milanesa"}))
    for idx in range(15):
        fname = f"rare_{idx}.jpg"
        _write_rgb_file(img_dir / fname, (40, idx * 10 + 20, 120))
        lines.append(json.dumps({"image_rel_path": f"images/{fname}", "raw_query": f"humita {idx}", "translated_text": f"humita {idx}", "true_label": "humita"}))
    fb_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tr, _, _, labels = _merge_feedback_into_splits(
        train_df=base_train,
        val_df=empty_df,
        test_df=empty_df,
        base_label_names=("apple_pie",),
        base_label_to_id={"apple_pie": 0},
        feedback_jsonl_path=fb_jsonl,
        min_feedback_samples=10,
        feedback_oversample=15,
        seed=42,
        max_feedback_train_per_class=640,
    )
    assert set(labels) == {"apple_pie", "humita", "milanesa"}
    dense_count = int((tr["label_name"] == "milanesa").sum())
    rare_count = int((tr["label_name"] == "humita").sum())
    assert 500 <= dense_count <= 750
    assert rare_count >= 10 * 15

    import random
    es_text = _synthesize_ingredient_text(
        mode=3,
        label_name="guiso_de_lentejas",
        orig_text="lentil stew",
        ingredients=["lentils", "chorizo", "potato", "carrot"],
        preparations=["simmered slowly"],
        descriptions=["Argentine lentil stew"],
        rng=random.Random(42),
        sample_idx=3,
        spanish_name="Guiso de Lentejas",
        spanish_desc="Guiso espeso de lentejas con chorizo colorado.",
    )
    assert "Guiso de Lentejas" in es_text
    assert "lentils" in es_text or "chorizo" in es_text


def test_negative_label_ids_derived_from_rejected_companions_and_manual_errors(tmp_path: Path):
    import json
    from src.data_pipeline import (
        _merge_feedback_into_splits,
        apply_ingredient_augmentation,
        load_feedback_records,
    )
    from src.feedback_db import init_db, upsert_feedback_record

    img_dir = tmp_path / "fb" / "images"
    img_dir.mkdir(parents=True)
    img_a = img_dir / "burger.jpg"
    img_b = img_dir / "stew.jpg"
    _write_rgb_file(img_a, (180, 90, 50))
    _write_rgb_file(img_b, (90, 60, 40))

    jsonl_path = tmp_path / "fb" / "feedback.jsonl"
    jsonl_rows = [
        {
            "image_rel_path": "images/burger.jpg",
            "true_label": "hamburger",
            "companion_labels": [],
            "rejected_companions": ["shepherd_s_pie", "morcilla"],
            "is_correct": True,
            "feedback_mode": "partial_companions_wrong",
            "gmu_top1": "hamburger",
            "raw_query": "hamburguesa sola",
            "translated_text": "plain hamburger",
        },
        {
            "image_rel_path": "images/stew.jpg",
            "true_label": "locro",
            "companion_labels": [],
            "rejected_companions": [],
            "is_correct": False,
            "feedback_mode": "incorrect",
            "gmu_top1": "morcilla",
            "raw_query": "locro",
            "translated_text": "locro stew",
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in jsonl_rows) + "\n", encoding="utf-8")

    recs = load_feedback_records(jsonl_path, known_labels=("hamburger", "shepherd_s_pie", "morcilla"))
    assert recs[0]["negative_labels"] == ["shepherd_s_pie", "morcilla"]
    assert recs[1]["negative_labels"] == ["morcilla"]

    db_path = tmp_path / "fb" / "feedback.sqlite"
    init_db(db_path)
    for idx, rec in enumerate(jsonl_rows):
        upsert_feedback_record(
            db_path,
            rec,
            image_path=tmp_path / "fb" / rec["image_rel_path"],
            source="gradio_manual" if idx == 0 else "gradio_manual",
        )

    base_train = pd.DataFrame(
        [
            {"sample_id": "b0", "split": "train", "label_id": 0, "label_name": "hamburger", "image_rel_path": "a.jpg", "text": "burger"},
            {"sample_id": "b1", "split": "train", "label_id": 1, "label_name": "shepherd_s_pie", "image_rel_path": "b.jpg", "text": "shepherd pie"},
            {"sample_id": "b2", "split": "train", "label_id": 2, "label_name": "morcilla", "image_rel_path": "c.jpg", "text": "morcilla"},
        ]
    )
    empty_df = pd.DataFrame(columns=base_train.columns)
    tr, _, _, labels = _merge_feedback_into_splits(
        train_df=base_train,
        val_df=empty_df,
        test_df=empty_df,
        base_label_names=("hamburger", "shepherd_s_pie", "morcilla"),
        base_label_to_id={"hamburger": 0, "shepherd_s_pie": 1, "morcilla": 2},
        feedback_jsonl_path=None,
        feedback_db_path=db_path,
        min_feedback_samples=1,
        feedback_oversample=1,
        seed=42,
    )
    assert "negative_label_ids" in tr.columns
    burger_fb = tr[tr["sample_id"].astype(str).str.contains("feedback_1")]
    assert not burger_fb.empty
    assert str(burger_fb.iloc[0]["negative_label_ids"]) == "1,2"

    # Synthetic ingredient aug rows must always clear negative_label_ids
    fake_profiles = tmp_path / "profiles.json"
    fake_profiles.write_text(
        json.dumps({"hamburger": {"ingredients": ["beef patty", "bun"], "preparations": ["grilled"], "descriptions": ["burger"]}}),
        encoding="utf-8",
    )
    aug_tr = apply_ingredient_augmentation(tr, profiles_path=fake_profiles, aug_per_class=2, seed=42)
    ing_rows = aug_tr[aug_tr["sample_id"].astype(str).str.startswith("ingaug_")]
    assert not ing_rows.empty
    assert all(str(v) == "" for v in ing_rows["negative_label_ids"].tolist())


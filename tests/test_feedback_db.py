from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

from PIL import Image


def test_init_and_idempotent_jsonl_import(tmp_path: Path):
    from src.feedback_db import (
        DEFAULT_DB_FILENAME,
        get_feedback_stats,
        get_known_hashes_and_texts,
        import_jsonl_to_db,
        init_db,
        list_all_records,
    )

    fb_dir = tmp_path / "feedback"
    imgs_dir = fb_dir / "images"
    imgs_dir.mkdir(parents=True)

    manual_img = imgs_dir / "20261118_120000_abcd1234.jpg"
    auto_img = imgs_dir / "auto_milanesa_11223344.jpg"
    Image.new("RGB", (120, 90), (220, 80, 40)).save(manual_img, format="JPEG")
    Image.new("RGB", (120, 90), (40, 180, 90)).save(auto_img, format="JPEG")

    entries = [
        {
            "timestamp": "2026-11-18T12:00:00+00:00",
            "run_id": "2026-11-17_18-28-16",
            "image_rel_path": "images/20261118_120000_abcd1234.jpg",
            "raw_query": "pizza casera",
            "translated_text": "homemade pizza",
            "gmu_top1": "pizza",
            "gmu_top1_conf": 0.91,
            "gmu_top5": [["pizza", 0.91]],
            "vision_top1": "pizza",
            "text_top1": "pizza",
            "gate_text_pct": 48.0,
            "is_correct": True,
            "true_label": "pizza",
            "is_new_class": False,
            "notes": "",
        },
        {
            "timestamp": "2026-11-18T12:05:00+00:00",
            "run_id": "auto_collector",
            "image_rel_path": "images/auto_milanesa_11223344.jpg",
            "raw_query": "breaded beef cutlet",
            "translated_text": "breaded beef cutlet",
            "gmu_top1": "",
            "gmu_top1_conf": 0.0,
            "gmu_top5": [],
            "vision_top1": "",
            "text_top1": "",
            "gate_text_pct": 0.0,
            "is_correct": False,
            "true_label": "milanesa",
            "is_new_class": True,
            "notes": "auto_collected",
        },
        {
            "timestamp": "2026-11-18T12:06:00+00:00",
            "run_id": "2026-11-17_18-28-16",
            "image_rel_path": "images/missing_file.jpg",
            "true_label": "pizza",
        },
    ]
    jsonl_path = fb_dir / "feedback.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(e) for e in entries) + "\n{bad json line\n",
        encoding="utf-8",
    )

    db_path = init_db(fb_dir / DEFAULT_DB_FILENAME)
    assert db_path.is_file()

    res1 = import_jsonl_to_db(fb_dir, db_path=db_path)
    assert res1["imported"] == 2
    assert res1["skipped"] == 2
    assert res1["total_in_db"] == 2

    res2 = import_jsonl_to_db(fb_dir, db_path=db_path)
    assert res2["total_in_db"] == 2

    rows = list_all_records(db_path)
    assert len(rows) == 2
    by_name = {r["image_filename"]: r for r in rows}
    assert by_name["20261118_120000_abcd1234.jpg"]["source"] == "gradio_manual"
    assert by_name["auto_milanesa_11223344.jpg"]["source"] == "auto_collector"
    assert len(by_name["20261118_120000_abcd1234.jpg"]["image_sha1"]) == 40
    assert by_name["20261118_120000_abcd1234.jpg"]["image_bytes"] > 0

    stats = get_feedback_stats(fb_dir)
    assert stats.total == 2
    assert stats.manual_total == 1
    assert stats.auto_total == 1
    assert stats.correct == 1
    assert stats.incorrect == 1
    assert stats.local_pending == 2
    assert stats.synced_drive == 0

    cnt, texts, sha1s = get_known_hashes_and_texts(fb_dir, target_slug="milanesa")
    assert cnt == 1
    assert "breaded beef cutlet" in texts
    assert by_name["auto_milanesa_11223344.jpg"]["image_sha1"] in sha1s


def test_save_feedback_resizes_large_images_and_tracks_sqlite(tmp_path: Path):
    from src.feedback_db import DEFAULT_BLOB_DB_FILENAME, DEFAULT_DB_FILENAME, get_feedback_stats, read_image_blob
    from src.feedback_store import count_feedback_entries, format_feedback_counter, save_feedback
    from src.labels import UPMC_FOOD101_LABELS

    large_img = Image.new("RGB", (1280, 960), (200, 120, 60))
    small_img = Image.new("RGB", (320, 240), (60, 120, 200))
    pred = {
        "run_id": "2026-11-17_18-28-16",
        "top5": [("pizza", 0.88)],
        "vision_top3": [("pizza", 0.85)],
        "text_top3": [],
        "gate_text_pct": 50.0,
    }

    jsonl_path = save_feedback(
        feedback_dir=tmp_path,
        image=large_img,
        raw_query="pizza",
        translated_text="pizza",
        prediction=pred,
        is_correct=True,
        true_label="pizza",
        known_labels=UPMC_FOOD101_LABELS,
    )
    save_feedback(
        feedback_dir=tmp_path,
        image=small_img,
        raw_query="empanada",
        translated_text="baked empanada",
        prediction=pred,
        is_correct=False,
        true_label="empanadas",
        known_labels=UPMC_FOOD101_LABELS,
    )

    assert (tmp_path / DEFAULT_DB_FILENAME).is_file()
    assert (tmp_path / DEFAULT_BLOB_DB_FILENAME).is_file()
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    assert read_image_blob(tmp_path / DEFAULT_BLOB_DB_FILENAME, Path(rows[0]["image_rel_path"]).name) is not None

    with Image.open(tmp_path / rows[0]["image_rel_path"]) as im_large:
        assert max(im_large.size) <= 512
        assert im_large.size == (512, 384)
    with Image.open(tmp_path / rows[1]["image_rel_path"]) as im_small:
        assert im_small.size == (320, 240)

    assert count_feedback_entries(tmp_path) == 2
    stats = get_feedback_stats(tmp_path)
    assert stats.total == 2
    assert stats.local_pending == 2
    assert "2" in format_feedback_counter(tmp_path)


def test_sync_prepare_mark_export_and_verify_clean_cycle(tmp_path: Path):
    from scripts.sync_drive_db import main as sync_main
    from src.feedback_db import DEFAULT_BLOB_DB_FILENAME, DEFAULT_DB_FILENAME, SHEETS_COLUMNS, list_all_records, read_image_blob
    from src.feedback_store import count_feedback_entries, format_feedback_counter

    fb_dir = tmp_path / "fb"
    imgs_dir = fb_dir / "images"
    imgs_dir.mkdir(parents=True)

    manual_p = imgs_dir / "20261118_010000_1111aaaa.jpg"
    auto_p = imgs_dir / "auto_empanadas_2222bbbb.jpg"
    dup_orphan = imgs_dir / "orphan_dup.jpg"
    unique_orphan = imgs_dir / "orphan_unique.jpg"

    Image.new("RGB", (200, 200), (255, 0, 0)).save(manual_p, format="JPEG")
    Image.new("RGB", (200, 200), (0, 255, 0)).save(auto_p, format="JPEG")
    dup_orphan.write_bytes(manual_p.read_bytes())
    Image.new("RGB", (200, 200), (0, 0, 255)).save(unique_orphan, format="JPEG")

    jsonl_path = fb_dir / "feedback.jsonl"
    jsonl_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "timestamp": "2026-11-18T01:00:00+00:00",
                        "run_id": "2026-11-17_18-28-16",
                        "image_rel_path": "images/20261118_010000_1111aaaa.jpg",
                        "raw_query": "pizza\ncon queso",
                        "translated_text": "pizza with cheese",
                        "gmu_top1": "pizza",
                        "gmu_top1_conf": 0.92,
                        "gmu_top5": [["pizza", 0.92]],
                        "vision_top1": "pizza",
                        "text_top1": "pizza",
                        "gate_text_pct": 51.2,
                        "is_correct": True,
                        "true_label": "pizza",
                        "is_new_class": False,
                        "notes": "",
                    }
                ),
                json.dumps(
                    {
                        "timestamp": "2026-11-18T01:05:00+00:00",
                        "run_id": "auto_collector",
                        "image_rel_path": "images/auto_empanadas_2222bbbb.jpg",
                        "raw_query": "Empanadas de carne",
                        "translated_text": "Beef empanadas",
                        "gmu_top1": "",
                        "gmu_top1_conf": 0.0,
                        "gmu_top5": [],
                        "vision_top1": "",
                        "text_top1": "",
                        "gate_text_pct": 0.0,
                        "is_correct": False,
                        "true_label": "empanadas",
                        "is_new_class": True,
                        "notes": "auto_collected",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cfg_path = tmp_path / "drive_db_config.json"
    staging_dir = fb_dir / ".staging"

    assert sync_main(["ingest", "--feedback-dir", str(fb_dir)]) == 0
    assert (
        sync_main(
            [
                "prepare-upload",
                "--feedback-dir",
                str(fb_dir),
                "--config",
                str(cfg_path),
                "--staging-dir",
                str(staging_dir),
            ]
        )
        == 0
    )

    manifest = json.loads((staging_dir / "upload_manifest.json").read_text(encoding="utf-8"))
    assert manifest["total_unsynced"] == 2
    assert manifest["manual_count"] == 1
    assert manifest["archive_count"] == 1
    zip_path = Path(manifest["archive_files"][0]["local_path"])
    assert zip_path.is_file()
    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.namelist() == ["auto_empanadas_2222bbbb.jpg"]

    results_path = staging_dir / "upload_results.json"
    results_path.write_text(
        json.dumps(
            {
                "manual_results": [
                    {
                        "record_id": manifest["manual_files"][0]["record_id"],
                        "file_id": "drive_manual_id_1",
                    }
                ],
                "archive_results": [
                    {
                        "archive_name": manifest["archive_files"][0]["archive_name"],
                        "slug": "empanadas",
                        "file_id": "drive_archive_id_1",
                        "record_ids": manifest["archive_files"][0]["record_ids"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    assert (
        sync_main(
            [
                "mark-synced",
                "--feedback-dir",
                str(fb_dir),
                "--results",
                str(results_path),
                "--config",
                str(cfg_path),
                "--staging-dir",
                str(staging_dir),
                "--project-folder-id",
                "proj_folder_1",
                "--spreadsheet-id",
                "sheet_1",
            ]
        )
        == 0
    )

    db_rows = list_all_records(fb_dir / DEFAULT_DB_FILENAME)
    assert all(r["synced_at"] and r["drive_file_id"] for r in db_rows)

    with (staging_dir / "registros.csv").open("r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.reader(f))
    assert tuple(csv_rows[0]) == SHEETS_COLUMNS
    assert len(csv_rows) == 3
    # Sanitized newline in raw_query
    assert "\n" not in csv_rows[1][12]

    resumen_batch = json.loads((staging_dir / "resumen_batch.json").read_text(encoding="utf-8"))
    clases_batch = json.loads((staging_dir / "clases_nuevas_batch.json").read_text(encoding="utf-8"))
    assert resumen_batch[0]["range"] == "Resumen_Metricas!A1"
    assert "data" in resumen_batch[0] and "values" not in resumen_batch[0]
    assert clases_batch[0]["data"][1][0] == "empanadas"

    # Dry-run verify-and-clean keeps files
    assert (
        sync_main(
            [
                "verify-and-clean",
                "--feedback-dir",
                str(fb_dir),
                "--staging-dir",
                str(staging_dir),
            ]
        )
        == 0
    )
    assert manual_p.is_file() and auto_p.is_file()

    # Confirmed clean deletes synced + duplicate orphan, preserves unique orphan
    assert (
        sync_main(
            [
                "verify-and-clean",
                "--feedback-dir",
                str(fb_dir),
                "--staging-dir",
                str(staging_dir),
                "--confirm-clean",
                "--remove-staging",
            ]
        )
        == 0
    )
    assert not manual_p.exists()
    assert not auto_p.exists()
    assert not dup_orphan.exists()
    assert unique_orphan.is_file()
    assert not staging_dir.exists()
    assert jsonl_path.read_text(encoding="utf-8") == ""
    assert (fb_dir / DEFAULT_BLOB_DB_FILENAME).is_file()
    assert read_image_blob(fb_dir / DEFAULT_BLOB_DB_FILENAME, manual_p.name) is not None
    assert read_image_blob(fb_dir / DEFAULT_BLOB_DB_FILENAME, auto_p.name) is not None

    # Count in app still reflects SQLite total!
    assert count_feedback_entries(fb_dir) == 2
    counter_text = format_feedback_counter(fb_dir)
    assert "En Drive: **2**" in counter_text
    assert "Pendientes en PC: **0**" in counter_text


def test_hydrate_and_clean_train_cache_roundtrip(tmp_path: Path):
    from src.data_pipeline import load_feedback_records
    from src.feedback_db import (
        clean_train_cache,
        hydrate_train_cache,
        init_db,
        upsert_feedback_record,
    )

    fb_dir = tmp_path / "fb"
    db_path = init_db(fb_dir / "feedback.sqlite")
    archives_dir = tmp_path / "drive_archives"
    manual_dir = tmp_path / "drive_manual"
    cache_dir = fb_dir / ".train_cache"
    archives_dir.mkdir(parents=True)
    manual_dir.mkdir(parents=True)

    man_img = manual_dir / "20261118_020000_cafebabe.jpg"
    auto_img_tmp = tmp_path / "auto_asado_deadbeef.jpg"
    Image.new("RGB", (180, 180), (140, 80, 40)).save(man_img, format="JPEG")
    Image.new("RGB", (180, 180), (160, 70, 50)).save(auto_img_tmp, format="JPEG")

    zip_path = archives_dir / "auto_asado.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(auto_img_tmp, arcname="auto_asado_deadbeef.jpg")

    upsert_feedback_record(
        db_path,
        {
            "timestamp": "2026-11-18T02:00:00+00:00",
            "run_id": "2026-11-17_18-28-16",
            "image_rel_path": "images/20261118_020000_cafebabe.jpg",
            "raw_query": "pizza",
            "translated_text": "wood fired pizza",
            "is_correct": True,
            "true_label": "pizza",
            "is_new_class": False,
        },
        image_path=man_img,
        storage_mode="drive_manual",
        drive_file_id="fid_m",
        synced_at="2026-11-18T02:01:00+00:00",
    )
    upsert_feedback_record(
        db_path,
        {
            "timestamp": "2026-11-18T02:05:00+00:00",
            "run_id": "auto_collector",
            "image_rel_path": "images/auto_asado_deadbeef.jpg",
            "raw_query": "Argentine asado ribs",
            "translated_text": "Argentine asado ribs",
            "is_correct": False,
            "true_label": "asado",
            "is_new_class": True,
            "notes": "auto_collected",
        },
        image_path=auto_img_tmp,
        storage_mode="drive_archive",
        drive_file_id="fid_a",
        archive_name="auto_asado.zip",
        synced_at="2026-11-18T02:06:00+00:00",
    )

    summary = hydrate_train_cache(
        db_path=db_path,
        archives_dir=archives_dir,
        manual_images_dir=manual_dir,
        cache_dir=cache_dir,
        pending_feedback_dir=fb_dir,
    )
    assert summary["records_exported"] == 2
    assert summary["images_ready"] == 2
    assert summary["missing_images"] == 0

    records = load_feedback_records(cache_dir / "feedback.jsonl")
    assert len(records) == 2
    assert {r["label_name"] for r in records} == {"pizza", "asado"}

    assert clean_train_cache(cache_dir) is True
    assert not cache_dir.exists()
    assert clean_train_cache(cache_dir) is False


def test_gemma_bridge_dynamic_class_count(monkeypatch):
    from src.gemma_bridge import OllamaGemmaBridge

    captured = []

    class _Resp:
        def __init__(self, raw: bytes):
            self._lines = raw.splitlines(keepends=True)

        def __iter__(self):
            return iter(self._lines)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=None):
        captured.append(json.loads(req.data.decode("utf-8")))
        return _Resp(json.dumps({"message": {"content": "Es milanesa."}, "done": True}).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    bridge = OllamaGemmaBridge()
    pred = {
        "top5": [("milanesa", 0.90)],
        "vision_top3": [("milanesa", 0.85)],
        "text_top3": [],
        "gate_text_pct": 40.0,
        "gate_vision_pct": 60.0,
    }
    list(bridge.stream_food_explanation(None, "¿Qué es?", [], pred, "", num_classes=122))
    sys_prompt = captured[0]["messages"][0]["content"]
    assert "122 platos" in sys_prompt
    assert "fuera de las 122 clases" in sys_prompt


def test_blob_store_pack_missing_and_cli_commands(tmp_path: Path, capsys):
    import io
    from scripts.sync_drive_db import main as sync_main
    from src.feedback_db import (
        DEFAULT_BLOB_DB_FILENAME,
        get_missing_blob_records,
        import_images_into_blob_db,
        init_blob_db,
        init_db,
        list_stored_blob_keys,
        make_blob_uri,
        parse_blob_uri,
        read_image_blob,
        upsert_feedback_record,
        upsert_image_blob,
    )

    fb_dir = tmp_path / "fb"
    db_path = init_db(fb_dir / "feedback.sqlite")
    blob_db = init_blob_db(fb_dir / DEFAULT_BLOB_DB_FILENAME)
    assert blob_db.is_file()

    buf = io.BytesIO()
    Image.new("RGB", (90, 90), (210, 120, 30)).save(buf, format="JPEG")
    raw_jpg = buf.getvalue()
    upsert_image_blob(blob_db, "direct.jpg", raw_jpg)
    assert read_image_blob(blob_db, "direct.jpg") == raw_jpg
    assert read_image_blob(blob_db, "nope.jpg") is None

    uri = make_blob_uri(blob_db, "direct.jpg")
    parsed = parse_blob_uri(uri)
    assert parsed is not None
    assert parsed[1] == "direct.jpg"

    # Populate zip archive + manual dir + local dir for pack-blobs & missing-blobs
    staging_dir = fb_dir / ".staging"
    arch_dir = staging_dir / "drive_archives"
    man_dir = staging_dir / "drive_manual"
    local_dir = fb_dir / "images"
    arch_dir.mkdir(parents=True)
    man_dir.mkdir(parents=True)
    local_dir.mkdir(parents=True)

    auto_tmp = tmp_path / "auto_cookies_aa11bb22.jpg"
    man_img = man_dir / "20261118_030000_1122aabb.jpg"
    local_img = local_dir / "20261119_010000_ccddeeff.jpg"
    Image.new("RGB", (100, 100), (80, 140, 200)).save(auto_tmp, format="JPEG")
    Image.new("RGB", (100, 100), (200, 60, 90)).save(man_img, format="JPEG")
    Image.new("RGB", (100, 100), (30, 200, 100)).save(local_img, format="JPEG")

    with zipfile.ZipFile(arch_dir / "auto_cookies.zip", "w") as zf:
        zf.write(auto_tmp, arcname="auto_cookies_aa11bb22.jpg")

    upsert_feedback_record(
        db_path,
        {
            "timestamp": "2026-11-18T03:00:00+00:00",
            "run_id": "2026-11-17_18-28-16",
            "image_rel_path": "images/20261118_030000_1122aabb.jpg",
            "true_label": "pizza",
            "is_correct": True,
        },
        image_path=man_img,
        storage_mode="drive_manual",
        drive_file_id="fid_man_1",
        synced_at="2026-11-18T03:01:00+00:00",
    )
    upsert_feedback_record(
        db_path,
        {
            "timestamp": "2026-11-18T03:05:00+00:00",
            "run_id": "auto_collector",
            "image_rel_path": "images/auto_cookies_aa11bb22.jpg",
            "true_label": "cookies",
            "is_new_class": True,
            "is_correct": False,
        },
        image_path=auto_tmp,
        storage_mode="drive_archive",
        drive_file_id="fid_arch_1",
        archive_name="auto_cookies.zip",
        synced_at="2026-11-18T03:06:00+00:00",
    )

    # Initially missing from blob DB and local images/
    missing_before = get_missing_blob_records(db_path, blob_db, local_images_dir=local_dir)
    assert len(missing_before) == 2

    cfg_path = tmp_path / "drive_db_config.json"
    cfg_path.write_text(
        json.dumps({"archives": {"auto_cookies.zip": {"file_id": "fid_arch_1"}}}),
        encoding="utf-8",
    )
    capsys.readouterr()
    assert (
        sync_main(
            [
                "missing-blobs",
                "--feedback-dir",
                str(fb_dir),
                "--config",
                str(cfg_path),
            ]
        )
        == 0
    )
    miss_out = json.loads(capsys.readouterr().out)
    assert miss_out["total_missing"] == 2
    assert miss_out["missing_archives"][0]["archive_name"] == "auto_cookies.zip"
    assert miss_out["missing_manual_files"][0]["image_filename"] == "20261118_030000_1122aabb.jpg"

    # CLI pack-blobs packs archive + manual + local pending and cleans staging
    assert (
        sync_main(
            [
                "pack-blobs",
                "--feedback-dir",
                str(fb_dir),
                "--remove-staging",
            ]
        )
        == 0
    )
    pack_out = json.loads(capsys.readouterr().out)
    assert pack_out["total_blobs"] == 4
    assert pack_out["missing_records"] == 0
    assert not staging_dir.exists()
    assert set(list_stored_blob_keys(blob_db).keys()) == {
        "direct.jpg",
        "auto_cookies_aa11bb22.jpg",
        "20261118_030000_1122aabb.jpg",
        "20261119_010000_ccddeeff.jpg",
    }

    # Re-running import skips existing blobs idempotently
    again = import_images_into_blob_db(blob_db, images_dirs=(local_dir,))
    assert again["imported"] == 0
    assert again["already_present"] == 1


def test_legacy_sqlite_migration_and_companion_labels_roundtrip(tmp_path: Path):
    import sqlite3
    from src.feedback_db import (
        export_master_jsonl,
        import_jsonl_to_db,
        init_db,
        list_all_records,
        parse_companion_labels,
    )
    from src.feedback_store import save_feedback
    from src.labels import UPMC_FOOD101_LABELS

    # 1. Create a legacy feedback_records SQLite DB WITHOUT companion_labels_json
    legacy_db = tmp_path / "legacy_feedback" / "feedback.sqlite"
    legacy_db.parent.mkdir(parents=True)
    with sqlite3.connect(legacy_db) as conn:
        conn.execute(
            """
            CREATE TABLE feedback_records (
                record_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                source TEXT NOT NULL,
                run_id TEXT NOT NULL DEFAULT '',
                is_correct INTEGER NOT NULL,
                true_label TEXT NOT NULL,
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
            )
            """
        )

    init_db(legacy_db)
    with sqlite3.connect(legacy_db) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(feedback_records)").fetchall()}
    assert "companion_labels_json" in cols

    # 2. Save multi-dish entry via save_feedback, then verify SQLite + master JSONL export + re-import
    fb_dir = tmp_path / "modern_fb"
    img = Image.new("RGB", (64, 64), (190, 120, 70))
    pred = {
        "run_id": "2026-11-19_23-22-00",
        "top5": [("milanesa", 0.55), ("french_fries", 0.25)],
        "vision_top3": [("milanesa", 0.50)],
        "text_top3": [],
        "gate_text_pct": 0.0,
    }
    save_feedback(
        feedback_dir=fb_dir,
        image=img,
        raw_query="milanesa con papas fritas",
        translated_text="milanesa with french fries",
        prediction=pred,
        is_correct=True,
        true_label="milanesa",
        companion_labels=["French Fries", "Caesar Salad", "milanesa"],
        known_labels=UPMC_FOOD101_LABELS,
    )

    rows = list_all_records(fb_dir / "feedback.sqlite")
    assert len(rows) == 1
    assert parse_companion_labels(rows[0]["companion_labels_json"], "milanesa") == [
        "french_fries",
        "caesar_salad",
    ]

    master_jsonl = tmp_path / "exported" / "feedback.jsonl"
    assert export_master_jsonl(fb_dir / "feedback.sqlite", master_jsonl) == 1
    exported = [json.loads(line) for line in master_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert exported[0]["true_label"] == "milanesa"
    assert exported[0]["companion_labels"] == ["french_fries", "caesar_salad"]

    reimported_db = tmp_path / "reimported" / "feedback.sqlite"
    (tmp_path / "reimported").mkdir(parents=True)
    # Copy exported JSONL & images so import_jsonl_to_db validates files cleanly
    reimp_dir = fb_dir
    import_jsonl_to_db(reimp_dir, db_path=reimported_db)
    re_rows = list_all_records(reimported_db)
    assert len(re_rows) == 1
    assert parse_companion_labels(re_rows[0]["companion_labels_json"], "milanesa") == [
        "french_fries",
        "caesar_salad",
    ]


def test_rejected_companions_and_feedback_mode_roundtrip(tmp_path: Path):
    import sqlite3
    from src.feedback_db import export_master_jsonl, init_db, list_all_records, parse_companion_labels
    from src.feedback_store import save_feedback
    from src.labels import UPMC_FOOD101_LABELS

    fb_dir = tmp_path / "partial_fb"
    img = Image.new("RGB", (64, 64), (160, 110, 70))
    pred = {
        "run_id": "2026-11-27_17-48-21",
        "top5": [("hamburger", 0.80), ("pulled_pork_sandwich", 0.09)],
        "vision_top3": [("hamburger", 0.79)],
        "text_top3": [("milanesa", 0.42)],
        "gate_text_pct": 38.0,
    }
    save_feedback(
        feedback_dir=fb_dir,
        image=img,
        raw_query="hamburguesa con queso",
        translated_text="hamburger with cheese",
        prediction=pred,
        is_correct=True,
        true_label="hamburger",
        companion_labels=[],
        rejected_companions=["shepherd_s_pie", "morcilla", "hamburger", "alfajores"],
        feedback_mode="partial_companions_wrong",
        known_labels=UPMC_FOOD101_LABELS,
    )

    db_path = fb_dir / "feedback.sqlite"
    with sqlite3.connect(db_path) as conn:
        cols = {row[1] for row in conn.execute("PRAGMA table_info(feedback_records)").fetchall()}
    assert {"rejected_companions_json", "feedback_mode"}.issubset(cols)

    rows = list_all_records(db_path)
    assert len(rows) == 1
    assert rows[0]["feedback_mode"] == "partial_companions_wrong"
    assert parse_companion_labels(rows[0]["rejected_companions_json"], "hamburger") == [
        "shepherd_s_pie",
        "morcilla",
        "alfajores",
    ]

    master_jsonl = tmp_path / "exported_partial.jsonl"
    assert export_master_jsonl(db_path, master_jsonl) == 1
    exported = json.loads(master_jsonl.read_text(encoding="utf-8").strip())
    assert exported["feedback_mode"] == "partial_companions_wrong"
    assert exported["rejected_companions"] == ["shepherd_s_pie", "morcilla", "alfajores"]


def test_sanitize_formula_injection_batched_import_and_uninitialized_db(tmp_path: Path):
    from src.feedback_db import (
        _sanitize_cell_text,
        get_feedback_stats,
        import_jsonl_to_db,
        list_all_records,
    )

    # 1. Spreadsheet formula injection guard prefixes '=' / '+' / '-' / '@' with "'"
    assert _sanitize_cell_text("=CMD|'/C calc'!A0") == "'=CMD|'/C calc'!A0"
    assert _sanitize_cell_text("+1+1") == "'+1+1"
    assert _sanitize_cell_text("normal text\nline2") == "normal text line2"

    # 2. OperationalError on empty 0-byte sqlite file returns empty gracefully
    empty_db = tmp_path / "empty.sqlite"
    empty_db.write_bytes(b"")
    assert get_feedback_stats(tmp_path, db_path=empty_db).total == 0
    assert list_all_records(empty_db) == []

    # 3. Backslash paths normalize cleanly in single-transaction import_jsonl_to_db
    fb_dir = tmp_path / "fb_batch"
    img_dir = fb_dir / "images"
    img_dir.mkdir(parents=True)
    Image.new("RGB", (64, 64), (10, 120, 200)).save(img_dir / "sample1.jpg")
    (fb_dir / "feedback.jsonl").write_text(
        json.dumps(
            {
                "timestamp": "2026-12-01T00:00:00+00:00",
                "image_rel_path": r"images\sample1.jpg",
                "true_label": "empanadas",
                "is_correct": True,
                "is_new_class": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    summary = import_jsonl_to_db(fb_dir)
    assert summary == {"imported": 1, "skipped": 0, "total_in_db": 1}
    rows = list_all_records(fb_dir / "feedback.sqlite")
    assert rows[0]["image_filename"] == "sample1.jpg"
    assert rows[0]["is_new_class"] == 0



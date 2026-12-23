from __future__ import annotations

import json
from pathlib import Path

from PIL import Image


def test_labels_resolution_order_and_canonical_count(tmp_path: Path):
    from src.labels import UPMC_FOOD101_LABELS, resolve_label_names

    assert len(UPMC_FOOD101_LABELS) == 101
    assert UPMC_FOOD101_LABELS[0] == "apple_pie"
    assert UPMC_FOOD101_LABELS[-1] == "waffles"

    assert resolve_label_names({"label_names": ["a", "b"]}) == ("a", "b")

    run_dir = tmp_path / "run_1"
    run_dir.mkdir()
    (run_dir / "labels.json").write_text(json.dumps(["x", "y"]), encoding="utf-8")
    assert resolve_label_names({}, run_dir=run_dir) == ("x", "y")

    assert resolve_label_names({}, run_dir=tmp_path / "missing", manifest_path=tmp_path / "nope.csv") == UPMC_FOOD101_LABELS


def test_feedback_store_records_existing_and_new_food_classes(tmp_path: Path):
    from src.feedback_store import count_feedback_entries, normalize_label_slug, save_feedback
    from src.labels import UPMC_FOOD101_LABELS

    assert normalize_label_slug("Milanesa Napolitana!") == "milanesa_napolitana"
    assert count_feedback_entries(tmp_path) == 0

    img = Image.new("RGBA", (64, 64), (200, 100, 50, 255))
    pred = {
        "run_id": "2026-11-13_14-20-31",
        "top5": [("pizza", 0.85), ("lasagna", 0.05)],
        "vision_top3": [("pizza", 0.70)],
        "text_top3": [("pizza", 0.90)],
        "gate_text_pct": 55.0,
    }

    jsonl_path = save_feedback(
        feedback_dir=tmp_path,
        image=img,
        raw_query="pizza casera",
        translated_text="homemade pizza",
        prediction=pred,
        is_correct=True,
        true_label="pizza",
        known_labels=UPMC_FOOD101_LABELS,
    )
    save_feedback(
        feedback_dir=tmp_path,
        image=img,
        raw_query="milanesa con puré",
        translated_text="breaded beef cutlet",
        prediction=pred,
        is_correct=False,
        true_label="Milanesa Napolitana",
        known_labels=UPMC_FOOD101_LABELS,
        notes="Plato argentino fuera de 101",
    )

    assert count_feedback_entries(tmp_path) == 2
    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["is_correct"] is True
    assert lines[0]["is_new_class"] is False
    assert lines[0]["true_label"] == "pizza"
    assert (tmp_path / lines[0]["image_rel_path"]).is_file()

    assert lines[1]["is_correct"] is False
    assert lines[1]["true_label"] == "milanesa_napolitana"
    assert lines[1]["is_new_class"] is True
    assert lines[1]["companion_labels"] == []

    # Multi-dish set persistence (A + B + C)
    save_feedback(
        feedback_dir=tmp_path,
        image=img,
        raw_query="milanesa con papas fritas y ensalada cesar",
        translated_text="milanesa with french fries and caesar salad",
        prediction=pred,
        is_correct=False,
        true_label="Milanesa",
        companion_labels=["French Fries", "Caesar Salad", "milanesa"],
        known_labels=UPMC_FOOD101_LABELS,
    )
    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert lines[2]["true_label"] == "milanesa"
    assert lines[2]["companion_labels"] == ["french_fries", "caesar_salad"]

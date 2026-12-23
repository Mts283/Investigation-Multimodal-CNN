from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT

UPMC_FOOD101_LABELS: tuple[str, ...] = (
    "apple_pie",
    "baby_back_ribs",
    "baklava",
    "beef_carpaccio",
    "beef_tartare",
    "beet_salad",
    "beignets",
    "bibimbap",
    "bread_pudding",
    "breakfast_burrito",
    "bruschetta",
    "caesar_salad",
    "cannoli",
    "caprese_salad",
    "carrot_cake",
    "ceviche",
    "cheese_plate",
    "cheesecake",
    "chicken_curry",
    "chicken_quesadilla",
    "chicken_wings",
    "chocolate_cake",
    "chocolate_mousse",
    "churros",
    "clam_chowder",
    "club_sandwich",
    "crab_cakes",
    "creme_brulee",
    "croque_madame",
    "cup_cakes",
    "deviled_eggs",
    "donuts",
    "dumplings",
    "edamame",
    "eggs_benedict",
    "escargots",
    "falafel",
    "filet_mignon",
    "fish_and_chips",
    "foie_gras",
    "french_fries",
    "french_onion_soup",
    "french_toast",
    "fried_calamari",
    "fried_rice",
    "frozen_yogurt",
    "garlic_bread",
    "gnocchi",
    "greek_salad",
    "grilled_cheese_sandwich",
    "grilled_salmon",
    "guacamole",
    "gyoza",
    "hamburger",
    "hot_and_sour_soup",
    "hot_dog",
    "huevos_rancheros",
    "hummus",
    "ice_cream",
    "lasagna",
    "lobster_bisque",
    "lobster_roll_sandwich",
    "macaroni_and_cheese",
    "macarons",
    "miso_soup",
    "mussels",
    "nachos",
    "omelette",
    "onion_rings",
    "oysters",
    "pad_thai",
    "paella",
    "pancakes",
    "panna_cotta",
    "peking_duck",
    "pho",
    "pizza",
    "pork_chop",
    "poutine",
    "prime_rib",
    "pulled_pork_sandwich",
    "ramen",
    "ravioli",
    "red_velvet_cake",
    "risotto",
    "samosa",
    "sashimi",
    "scallops",
    "seaweed_salad",
    "shrimp_and_grits",
    "spaghetti_bolognese",
    "spaghetti_carbonara",
    "spring_rolls",
    "steak",
    "strawberry_shortcake",
    "sushi",
    "tacos",
    "takoyaki",
    "tiramisu",
    "tuna_tartare",
    "waffles",
)

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_label_slug(raw_label: str) -> str:
    """Normalize a dish name into an ASCII snake_case class slug."""
    if raw_label is None:
        return ""
    decomposed = unicodedata.normalize("NFKD", str(raw_label).strip().lower())
    ascii_text = decomposed.encode("ascii", "ignore").decode("ascii")
    return _NON_ALNUM_RE.sub("_", ascii_text).strip("_")


def _load_labels_json(json_path: Path) -> tuple[str, ...] | None:
    if not json_path.is_file():
        return None
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(data, list) and data and all(isinstance(item, str) for item in data):
            return tuple(data)
    except Exception:
        return None
    return None


def _load_labels_from_manifest(manifest_path: Path) -> tuple[str, ...] | None:
    if not manifest_path.is_file():
        return None
    try:
        import pandas as pd

        df = pd.read_csv(manifest_path, usecols=["label_id", "label_name"])
        df = df.dropna(subset=["label_id", "label_name"]).copy()
        df["label_id"] = pd.to_numeric(df["label_id"], errors="coerce")
        df = df.dropna(subset=["label_id"]).copy()
        df["label_id"] = df["label_id"].astype(int)
        df["label_name"] = df["label_name"].astype(str).str.strip()
        df = df[df["label_name"] != ""]
        pairs = df.drop_duplicates().sort_values("label_id")
        names = tuple(pairs["label_name"].tolist())
        return names if names else None
    except Exception:
        return None


def resolve_label_names(
    checkpoint_payload: dict[str, Any] | None = None,
    run_dir: Path | None = None,
    manifest_path: Path | None = None,
) -> tuple[str, ...]:
    """Resolve ordered class names from checkpoint metadata, cached JSON, manifest, or canonical list."""
    if isinstance(checkpoint_payload, dict):
        ckpt_labels = checkpoint_payload.get("label_names")
        if isinstance(ckpt_labels, (list, tuple)) and ckpt_labels:
            return tuple(str(name) for name in ckpt_labels)

    if run_dir is not None:
        run_path = Path(run_dir)
        for candidate in (run_path / "labels.json", run_path.parent / "labels.json"):
            loaded = _load_labels_json(candidate)
            if loaded is not None:
                return loaded

    if manifest_path is not None:
        from_manifest = _load_labels_from_manifest(Path(manifest_path))
        if from_manifest is not None:
            return from_manifest

    cached_default = _load_labels_json(PROJECT_ROOT / "data" / "labels.json")
    if cached_default is not None:
        return cached_default

    return UPMC_FOOD101_LABELS

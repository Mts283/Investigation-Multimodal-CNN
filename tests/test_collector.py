from __future__ import annotations

import io
import json
import urllib.error
import urllib.parse
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _FakeHTTPResponse:
    def __init__(self, body: bytes):
        self._buf = io.BytesIO(body)

    def read(self) -> bytes:
        return self._buf.getvalue()

    def __enter__(self):
        return self

    def __exit__(self, *args) -> bool:
        return False


def _make_image_bytes(size: tuple[int, int], color: tuple[int, int, int], fmt: str = "JPEG") -> bytes:
    im = Image.new("RGB", size, color)
    buf = io.BytesIO()
    im.save(buf, format=fmt)
    return buf.getvalue()


def test_ingredient_profiles_cover_all_101_upmc_classes():
    from src.labels import UPMC_FOOD101_LABELS

    profiles_path = PROJECT_ROOT / "data" / "ingredient_profiles.json"
    assert profiles_path.is_file(), f"Missing {profiles_path}"

    data = json.loads(profiles_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    assert set(data.keys()) == set(UPMC_FOOD101_LABELS)
    assert len(data) == 101

    for slug, profile in data.items():
        assert isinstance(profile, dict), f"Profile for {slug} must be a dict"
        assert {"ingredients", "preparations", "descriptions"}.issubset(profile.keys())

        ingredients = profile["ingredients"]
        preparations = profile["preparations"]
        descriptions = profile["descriptions"]

        assert isinstance(ingredients, list) and len(ingredients) >= 4, f"{slug} needs >=4 ingredients"
        assert all(isinstance(item, str) and item.strip() for item in ingredients)

        assert isinstance(preparations, list) and len(preparations) >= 2, f"{slug} needs >=2 preparations"
        assert all(isinstance(item, str) and item.strip() for item in preparations)

        assert isinstance(descriptions, list) and len(descriptions) >= 3, f"{slug} needs >=3 descriptions"
        assert all(isinstance(item, str) and item.strip() for item in descriptions)
        assert len({d.strip().lower() for d in descriptions}) == len(descriptions), (
            f"{slug} descriptions must be distinct"
        )

    baklava_ing = " ".join(data["baklava"]["ingredients"]).lower()
    for expected in ("phyllo", "butter", "cinnamon", "walnuts", "pistachios", "honey", "lemon"):
        assert expected in baklava_ing


def test_collector_fetches_deduplicates_resizes_and_writes_varied_feedback(tmp_path: Path, monkeypatch):
    from scripts.collect_feedback_samples import (
        NEW_DISH_CATALOG,
        USER_AGENT,
        DishSpec,
        collect_class_samples,
    )

    expected_slugs = {
        "cookies",
        "shepherd_s_pie",
        "milanesa",
        "milanesa_napolitana",
        "chorizo",
        "choripan",
        "morcilla",
        "empanadas",
        "asado",
        "locro",
        "alfajores",
        "completo",
        "pastel_de_choclo",
        "cazuela",
        "feijoada",
        "pao_de_queijo",
        "coxinha",
        "tortilla_de_patatas",
        "gazpacho",
        "croquetas",
        "pulpo_a_la_gallega",
        "guiso_de_lentejas",
        "guiso_de_fideos",
        "guiso_de_mondongo",
        "polenta_argentina",
        "papas_al_horno",
        "batatas_fritas",
        "canelones",
        "sorrentinos",
        "fettuccine_alfredo",
        "penne_arrabbiata",
        "spaghetti_pesto",
        "tortellini",
        "tagliatelle",
        "chocotorta",
        "lemon_pie",
        "pasta_frola",
        "torta_rogel",
        "selva_negra",
        "tres_leches",
        "apple",
        "banana",
        "orange",
        "strawberry",
        "grapes",
        "watermelon",
        "pineapple",
        "mango",
        "dragon_fruit",
    }
    assert set(NEW_DISH_CATALOG.keys()) == expected_slugs
    assert len(NEW_DISH_CATALOG) == 49
    for existing in ("paella", "churros", "ceviche"):
        assert existing not in NEW_DISH_CATALOG

    for slug, spec in NEW_DISH_CATALOG.items():
        assert isinstance(spec, DishSpec)
        assert spec.slug == slug
        assert spec.display_name
        assert spec.categories
        assert spec.search_queries
        assert len(spec.core_ingredients) >= 3
        assert spec.variant_ingredients
        assert spec.preparations
        assert spec.regional_context

    img_a_bytes = _make_image_bytes((520, 420), (195, 85, 45), fmt="JPEG")
    img_b_bytes = _make_image_bytes((640, 480), (45, 165, 210), fmt="PNG")
    img_tiny_bytes = _make_image_bytes((80, 80), (120, 120, 120), fmt="JPEG")
    svg_bytes = b"<svg xmlns='http://www.w3.org/2000/svg' width='400' height='400'></svg>"

    wm_requests: list[tuple[str, str | None]] = []

    def _fake_urlopen(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        ua = req.get_header("User-agent") if hasattr(req, "get_header") else None

        if "commons.wikimedia.org/w/api.php" in url:
            wm_requests.append((url, ua))
            parsed = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
            gen = parsed.get("generator", [""])[0]
            if gen == "categorymembers":
                payload = {
                    "query": {
                        "pages": {
                            "1": {
                                "title": "File:Milanesa napolitana.jpg",
                                "imageinfo": [
                                    {
                                        "url": "https://mock.wikimedia.org/full_a.jpg",
                                        "thumburl": "https://mock.wikimedia.org/thumb_a.jpg",
                                        "mime": "image/jpeg",
                                        "width": 520,
                                        "height": 420,
                                        "extmetadata": {
                                            "ImageDescription": {
                                                "value": "<p>Crispy <b>milanesa napolitana</b> with tomato sauce</p>"
                                            },
                                            "ObjectName": {"value": "Milanesa a la napolitana"},
                                        },
                                    }
                                ],
                            },
                            "2": {
                                "title": "File:Diagram.svg",
                                "imageinfo": [
                                    {
                                        "url": "https://mock.wikimedia.org/diagram.svg",
                                        "thumburl": "https://mock.wikimedia.org/diagram.svg",
                                        "mime": "image/svg+xml",
                                        "width": 500,
                                        "height": 500,
                                        "extmetadata": {},
                                    }
                                ],
                            },
                            "3": {
                                "title": "File:Tiny.jpg",
                                "imageinfo": [
                                    {
                                        "url": "https://mock.wikimedia.org/tiny_meta.jpg",
                                        "thumburl": "https://mock.wikimedia.org/tiny_meta.jpg",
                                        "mime": "image/jpeg",
                                        "width": 80,
                                        "height": 80,
                                        "extmetadata": {},
                                    }
                                ],
                            },
                            "4": {
                                "title": "File:Milanesa dup.jpg",
                                "imageinfo": [
                                    {
                                        "url": "https://mock.wikimedia.org/dup_a.jpg",
                                        "thumburl": "https://mock.wikimedia.org/dup_a_thumb.jpg",
                                        "mime": "image/jpeg",
                                        "width": 520,
                                        "height": 420,
                                        "extmetadata": {
                                            "ImageDescription": {"value": "Duplicate milanesa photo"}
                                        },
                                    }
                                ],
                            },
                        }
                    }
                }
                return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))
            return _FakeHTTPResponse(json.dumps({"query": {"pages": {}}}).encode("utf-8"))

        if "api.openverse.org/v1/images" in url:
            payload = {
                "results": [
                    {
                        "url": "https://mock.openverse.org/milanesa_b.png",
                        "thumbnail": "https://mock.openverse.org/milanesa_b_thumb.png",
                        "title": "Baked milanesa napolitana with mozzarella and oregano",
                        "width": 640,
                        "height": 480,
                    },
                    {
                        "url": "https://mock.openverse.org/tiny_actual.jpg",
                        "thumbnail": "https://mock.openverse.org/tiny_actual.jpg",
                        "title": "Tiny decoded image",
                        "width": 300,
                        "height": 300,
                    },
                    {
                        "url": "https://mock.openverse.org/dup_ov.jpg",
                        "thumbnail": "https://mock.openverse.org/dup_ov.jpg",
                        "title": "Duplicate bytes image",
                        "width": 520,
                        "height": 420,
                    },
                ]
            }
            return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

        if "www.flickr.com/services/feeds/photos_public.gne" in url:
            return _FakeHTTPResponse(json.dumps({"items": []}).encode("utf-8"))

        binary_map = {
            "https://mock.wikimedia.org/thumb_a.jpg": img_a_bytes,
            "https://mock.wikimedia.org/dup_a_thumb.jpg": img_a_bytes,
            "https://mock.wikimedia.org/diagram.svg": svg_bytes,
            "https://mock.wikimedia.org/tiny_meta.jpg": img_tiny_bytes,
            "https://mock.openverse.org/milanesa_b_thumb.png": img_b_bytes,
            "https://mock.openverse.org/milanesa_b.png": img_b_bytes,
            "https://mock.openverse.org/tiny_actual.jpg": img_tiny_bytes,
            "https://mock.openverse.org/dup_ov.jpg": img_a_bytes,
        }
        if url in binary_map:
            return _FakeHTTPResponse(binary_map[url])
        raise AssertionError(f"Unexpected URL requested: {url}")

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    spec = NEW_DISH_CATALOG["milanesa_napolitana"]
    added = collect_class_samples(
        slug="milanesa_napolitana",
        spec=spec,
        feedback_dir=tmp_path,
        target_count=5,
        use_ollama=False,
        seed=42,
    )
    assert added == 2
    assert wm_requests and all(ua == USER_AGENT for _, ua in wm_requests)

    jsonl_path = tmp_path / "feedback.jsonl"
    assert jsonl_path.is_file()
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2

    texts = [r["translated_text"] for r in rows]
    assert len(set(texts)) == 2
    assert all(isinstance(t, str) and t.strip() for t in texts)
    assert all("<" not in t and ">" not in t for t in texts)

    for row in rows:
        assert row["run_id"] == "auto_collector"
        assert row["is_correct"] is False
        assert row["true_label"] == "milanesa_napolitana"
        assert row["is_new_class"] is True
        assert row["notes"] == "auto_collected"
        img_path = tmp_path / row["image_rel_path"]
        assert img_path.is_file()
        assert row["image_rel_path"].startswith("images/auto_milanesa_napolitana_")
        assert row["image_rel_path"].endswith(".jpg")
        with Image.open(img_path) as im:
            assert im.format == "JPEG"
            assert max(im.size) <= 384
            assert min(im.size) >= 150

    # Re-running against same feedback_dir must skip existing image hashes and add 0 duplicates
    added_again = collect_class_samples(
        slug="milanesa_napolitana",
        spec=spec,
        feedback_dir=tmp_path,
        target_count=5,
        use_ollama=False,
        seed=42,
    )
    assert added_again == 0


def test_synthesize_varied_description_ollama_fallback_and_collision():
    from scripts.collect_feedback_samples import NEW_DISH_CATALOG, synthesize_varied_description

    spec = NEW_DISH_CATALOG["empanadas"]
    used: set[str] = set()

    # Deterministic varied templates without Ollama
    generated = []
    for idx in range(6):
        desc = synthesize_varied_description(
            spec=spec,
            image_meta={"description": "<p>Empanada saltena baked golden</p>", "title": "Empanadas"},
            index=idx,
            used_texts=used,
            use_ollama=False,
        )
        assert desc
        assert "<" not in desc and ">" not in desc
        assert desc not in used
        used.add(desc)
        generated.append(desc)

    assert len(set(generated)) == 6

    # Collision avoidance when caller passes an already-used text
    dup_check = synthesize_varied_description(
        spec=spec,
        image_meta={"description": "Baked empanadas", "title": "Empanadas"},
        index=0,
        used_texts=used,
        use_ollama=False,
    )
    assert dup_check not in used


def test_synthesize_varied_description_uses_ollama_and_handles_offline(monkeypatch):
    from scripts.collect_feedback_samples import NEW_DISH_CATALOG, synthesize_varied_description

    spec = NEW_DISH_CATALOG["pao_de_queijo"]
    captured_payloads = []

    def _fake_ollama(req, timeout=None):
        payload = json.loads(req.data.decode("utf-8"))
        captured_payloads.append((req.full_url, payload))
        return _FakeHTTPResponse(
            json.dumps(
                {"message": {"content": "Warm <b>Brazilian cheese bread</b> made with tapioca starch"}}
            ).encode("utf-8")
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_ollama)
    out = synthesize_varied_description(
        spec=spec,
        image_meta={"title": "Pao de queijo"},
        index=0,
        used_texts=set(),
        use_ollama=True,
        ollama_url="http://localhost:11434",
        ollama_model="gemma4:e4b",
    )
    assert out == "Warm Brazilian cheese bread made with tapioca starch"
    assert len(captured_payloads) == 1
    url, payload = captured_payloads[0]
    assert url == "http://localhost:11434/api/chat"
    assert payload["think"] is False
    assert all("images" not in msg for msg in payload["messages"])

    def _offline(*args, **kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", _offline)
    fallback = synthesize_varied_description(
        spec=spec,
        image_meta={"title": "Pao de queijo"},
        index=1,
        used_texts={out},
        use_ollama=True,
    )
    assert fallback and fallback != out


def test_fetch_openverse_handles_errors_and_cli_main(tmp_path: Path, monkeypatch):
    from scripts.collect_feedback_samples import fetch_openverse_candidates, main

    def _failing_opener(req, timeout=None):
        raise urllib.error.URLError("timeout")

    assert fetch_openverse_candidates(["cookies"], limit=5, opener=_failing_opener) == []

    # Minimal CLI check with mocked urlopen
    img_bytes = _make_image_bytes((400, 300), (210, 170, 120), fmt="JPEG")

    def _cli_opener(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "commons.wikimedia.org/w/api.php" in url:
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "query": {
                            "pages": {
                                "10": {
                                    "title": "File:Cookie.jpg",
                                    "imageinfo": [
                                        {
                                            "url": "https://mock.wm/cookie.jpg",
                                            "thumburl": "https://mock.wm/cookie_t.jpg",
                                            "mime": "image/jpeg",
                                            "width": 400,
                                            "height": 300,
                                            "extmetadata": {},
                                        }
                                    ],
                                }
                            }
                        }
                    }
                ).encode("utf-8")
            )
        if "api.openverse.org" in url:
            return _FakeHTTPResponse(json.dumps({"results": []}).encode("utf-8"))
        if "www.flickr.com/services/feeds/photos_public.gne" in url:
            return _FakeHTTPResponse(json.dumps({"items": []}).encode("utf-8"))
        if url == "https://mock.wm/cookie_t.jpg":
            return _FakeHTTPResponse(img_bytes)
        raise AssertionError(f"Unexpected CLI URL: {url}")

    monkeypatch.setattr("urllib.request.urlopen", _cli_opener)
    rc = main(
        [
            "--feedback-dir",
            str(tmp_path),
            "--classes",
            "cookies",
            "--target-per-class",
            "1",
            "--seed",
            "42",
        ]
    )

    assert rc == 0
    rows = [
        json.loads(line)
        for line in (tmp_path / "feedback.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["true_label"] == "cookies"


def test_collector_deduplicates_textured_photo_across_classes_and_runs(tmp_path: Path):
    from scripts.collect_feedback_samples import NEW_DISH_CATALOG, collect_class_samples

    # Build a >384px textured PNG photo whose decoded RGB changes under lossy JPEG compression
    r = Image.linear_gradient("L").resize((600, 450))
    g = Image.radial_gradient("L").resize((600, 450))
    b = Image.linear_gradient("L").rotate(90).resize((600, 450))
    textured = Image.merge("RGB", (r, g, b))
    draw = ImageDraw.Draw(textured)
    for step in range(0, 600, 23):
        draw.line([(step, 0), (600 - step, 450)], fill=(255, 30, 120), width=3)
    buf = io.BytesIO()
    textured.save(buf, format="PNG")
    png_bytes = buf.getvalue()

    def _shared_opener(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "commons.wikimedia.org/w/api.php" in url:
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "query": {
                            "pages": {
                                "1": {
                                    "title": "File:Cutlet.png",
                                    "imageinfo": [
                                        {
                                            "url": "https://mock.wm/cutlet.png",
                                            "thumburl": "https://mock.wm/cutlet.png",
                                            "mime": "image/png",
                                            "width": 600,
                                            "height": 450,
                                            "extmetadata": {},
                                        }
                                    ],
                                }
                            }
                        }
                    }
                ).encode("utf-8")
            )
        if "api.openverse.org" in url:
            return _FakeHTTPResponse(json.dumps({"results": []}).encode("utf-8"))
        if "www.flickr.com/services/feeds/photos_public.gne" in url:
            return _FakeHTTPResponse(json.dumps({"items": []}).encode("utf-8"))
        if url == "https://mock.wm/cutlet.png":
            return _FakeHTTPResponse(png_bytes)
        raise AssertionError(f"Unexpected URL: {url}")

    added_first = collect_class_samples(
        slug="milanesa",
        spec=NEW_DISH_CATALOG["milanesa"],
        feedback_dir=tmp_path,
        target_count=5,
        use_ollama=False,
        seed=42,
        opener=_shared_opener,
    )
    assert added_first == 1

    # Second run for the same class must also deduplicate the resized JPEG vs original PNG
    added_second = collect_class_samples(
        slug="milanesa",
        spec=NEW_DISH_CATALOG["milanesa"],
        feedback_dir=tmp_path,
        target_count=5,
        use_ollama=False,
        seed=42,
        opener=_shared_opener,
    )
    assert added_second == 0

    # Collecting a different class slug with the exact same >384px PNG photo must deduplicate it
    added_cross_class = collect_class_samples(
        slug="milanesa_napolitana",
        spec=NEW_DISH_CATALOG["milanesa_napolitana"],
        feedback_dir=tmp_path,
        target_count=5,
        use_ollama=False,
        seed=42,
        opener=_shared_opener,
    )
    assert added_cross_class == 0

    rows = [
        json.loads(line)
        for line in (tmp_path / "feedback.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["true_label"] == "milanesa"


def test_collector_filters_illustrations_bad_schemes_null_json_and_incomplete_read(tmp_path: Path):
    import http.client
    from scripts.collect_feedback_samples import (
        NEW_DISH_CATALOG,
        _download_candidate_bytes,
        _parse_pages,
        fetch_openverse_candidates,
        fetch_wikimedia_candidates,
        synthesize_varied_description,
    )

    # Updated catalog removes polluted categories
    assert "Cazuela" not in NEW_DISH_CATALOG["cazuela"].categories
    assert "Croquettes" not in NEW_DISH_CATALOG["coxinha"].categories
    assert "Black bean dishes" not in NEW_DISH_CATALOG["feijoada"].categories
    assert "Completos" not in NEW_DISH_CATALOG["completo"].categories
    assert "completos chile" not in NEW_DISH_CATALOG["completo"].search_queries
    assert any(
        "palta" in item.lower() or "avocado" in item.lower()
        for item in NEW_DISH_CATALOG["completo"].core_ingredients
    )
    assert "Corn dishes" not in NEW_DISH_CATALOG["pastel_de_choclo"].categories
    assert "pastel de choclo" in NEW_DISH_CATALOG["pastel_de_choclo"].search_queries

    # Null JSON query guard
    assert _parse_pages({"query": None}) == []
    assert _parse_pages({"query": {"pages": None}}) == []

    # file:// scheme rejected without invoking opener
    called_urls: list[str] = []

    def _recording_opener(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        called_urls.append(url)
        raise AssertionError(f"Should not open disallowed URL: {url}")

    assert _download_candidate_bytes({"url": "file:///etc/passwd", "thumburl": "ftp://example.com/a.jpg"}, opener=_recording_opener) is None
    assert called_urls == []

    # IncompleteRead handled gracefully in download, wikimedia, openverse, and ollama fallback
    def _incomplete_opener(req, timeout=None):
        raise http.client.IncompleteRead(b"partial")

    assert _download_candidate_bytes({"url": "https://example.com/a.jpg"}, opener=_incomplete_opener) is None
    assert fetch_wikimedia_candidates(["completo"], ["Hot dogs of Chile"], limit=5, opener=_incomplete_opener) == []
    assert fetch_openverse_candidates(["completo"], limit=5, opener=_incomplete_opener) == []

    # Illustration keywords filtered from Wikimedia and Openverse
    def _illustration_opener(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "commons.wikimedia.org" in url:
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "query": {
                            "pages": {
                                "1": {
                                    "title": "File:Trattato_completo_di_agricoltura_II_fig015.jpg",
                                    "imageinfo": [
                                        {
                                            "url": "https://mock.wm/trattato.jpg",
                                            "thumburl": "https://mock.wm/trattato_t.jpg",
                                            "mime": "image/jpeg",
                                            "width": 500,
                                            "height": 500,
                                            "extmetadata": {
                                                "ImageDescription": {
                                                    "value": 'Illustration from "Trattato completo di agricoltura, Volume II" by Gaetano Cantoni, 1855'
                                                }
                                            },
                                        }
                                    ],
                                },
                                "2": {
                                    "title": "File:Completo_italiano.jpg",
                                    "imageinfo": [
                                        {
                                            "url": "https://mock.wm/completo.jpg",
                                            "thumburl": "https://mock.wm/completo_t.jpg",
                                            "mime": "image/jpeg",
                                            "width": 500,
                                            "height": 400,
                                            "extmetadata": {
                                                "ImageDescription": {"value": "Chilean completo italiano hot dog"}
                                            },
                                        }
                                    ],
                                },
                            }
                        }
                    }
                ).encode("utf-8")
            )
        if "api.openverse.org" in url:
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "results": [
                            {
                                "url": "https://mock.ov/botanical.jpg",
                                "thumbnail": "https://mock.ov/botanical_t.jpg",
                                "title": "Botanical lithograph plate 4",
                                "width": 500,
                                "height": 500,
                            },
                            {
                                "url": "https://mock.ov/real.jpg",
                                "thumbnail": "https://mock.ov/real_t.jpg",
                                "title": "Completo chileno",
                                "width": 500,
                                "height": 400,
                            },
                        ]
                    }
                ).encode("utf-8")
            )
        raise AssertionError(f"Unexpected URL: {url}")

    wm_items = fetch_wikimedia_candidates(["completo"], ["Hot dogs of Chile"], limit=10, opener=_illustration_opener)
    assert [i["url"] for i in wm_items] == ["https://mock.wm/completo.jpg"]

    ov_items = fetch_openverse_candidates(["completo"], limit=10, opener=_illustration_opener)
    assert [i["url"] for i in ov_items] == ["https://mock.ov/real.jpg"]

    # Null content in Ollama JSON response must not produce "None"
    import scripts.collect_feedback_samples as mod

    old_urlopen = mod.urllib.request.urlopen
    try:
        mod.urllib.request.urlopen = lambda req, timeout=None: _FakeHTTPResponse(
            json.dumps({"message": {"content": None}}).encode("utf-8")
        )
        desc = synthesize_varied_description(
            spec=NEW_DISH_CATALOG["completo"],
            image_meta={"title": "Completo chileno"},
            index=0,
            used_texts=set(),
            use_ollama=True,
        )
        assert desc and desc != "None"
    finally:
        mod.urllib.request.urlopen = old_urlopen


def test_external_candidate_helpers_and_ingest_syncs_sqlite_and_blobs(tmp_path: Path):
    import sqlite3

    from scripts.collect_feedback_samples import (
        NEW_DISH_CATALOG,
        build_dish_spec_for_slug,
        ingest_external_candidates,
        is_allowed_image_url,
    )
    from src.feedback_db import DEFAULT_BLOB_DB_FILENAME, DEFAULT_DB_FILENAME, init_blob_db, init_db, list_stored_blob_keys

    # URL filtering rejects stock watermarks, social crawler redirects, SVGs, and logos
    assert is_allowed_image_url("https://www.clarin.com/2021/12/15/milanesa.jpg") is True
    assert is_allowed_image_url("https://dreamstime.com/stock/milanesa.jpg") is False
    assert is_allowed_image_url("https://lookaside.instagram.com/seo/google_widget/crawler/?media_id=123") is False
    assert is_allowed_image_url("https://www.tiktok.com/api/img/?itemId=123") is False
    assert is_allowed_image_url("https://example.org/assets/logo.png") is False
    assert is_allowed_image_url("https://example.org/diagram.svg") is False

    # Spec resolution works for both regional catalog dishes and 101 UPMC dishes
    assert build_dish_spec_for_slug("milanesa") is NEW_DISH_CATALOG["milanesa"]
    fish_spec = build_dish_spec_for_slug("fish_and_chips")
    assert fish_spec.slug == "fish_and_chips"
    assert len(fish_spec.core_ingredients) >= 3
    assert fish_spec.preparations

    # External ingestion resizes, deduplicates, records companion_labels, and syncs sqlite + blobs
    db_path = tmp_path / DEFAULT_DB_FILENAME
    blob_path = tmp_path / DEFAULT_BLOB_DB_FILENAME
    init_db(db_path)
    init_blob_db(blob_path)

    img_mila = _make_image_bytes((540, 400), (195, 130, 60), fmt="JPEG")
    img_tiny = _make_image_bytes((90, 90), (50, 50, 50), fmt="JPEG")
    raw_candidates = [
        {
            "url": "https://lookaside.instagram.com/seo/google_widget/crawler/?media_id=999",
            "title": "Blocked crawler",
            "description": "Should be filtered out before downloading",
        },
        {
            "url": "https://cdn.example.org/tiny.jpg",
            "title": "Too small",
            "description": "Under MIN_IMAGE_SIDE",
        },
        {
            "url": "https://cdn.example.org/milanesa_papas.jpg",
            "title": "Milanesa argentina con papas fritas",
            "description": "Golden breaded beef milanesa cutlet served with crispy french fries and lemon wedges",
            "companion_labels": ["french_fries"],
        },
        {
            "url": "https://cdn.example.org/milanesa_dup.jpg",
            "title": "Duplicate bytes",
            "description": "Duplicate photo should be skipped",
        },
    ]

    def _opener(req, timeout=None):
        u = req.full_url if hasattr(req, "full_url") else str(req)
        if u == "https://cdn.example.org/tiny.jpg":
            return _FakeHTTPResponse(img_tiny)
        if u in {"https://cdn.example.org/milanesa_papas.jpg", "https://cdn.example.org/milanesa_dup.jpg"}:
            return _FakeHTTPResponse(img_mila)
        raise AssertionError(f"Unexpected URL requested: {u}")

    added = ingest_external_candidates(
        "milanesa",
        raw_candidates,
        tmp_path,
        max_add=10,
        use_ollama=False,
        opener=_opener,
    )
    assert added == 1

    # Second run skips exact duplicate already recorded in feedback_blobs.sqlite / feedback.sqlite
    added_again = ingest_external_candidates(
        "milanesa",
        raw_candidates,
        tmp_path,
        max_add=10,
        use_ollama=False,
        opener=_opener,
    )
    assert added_again == 0

    rows = [json.loads(l) for l in (tmp_path / "feedback.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 1
    assert rows[0]["true_label"] == "milanesa"
    assert rows[0]["companion_labels"] == ["french_fries"]
    assert "french fries" in rows[0]["translated_text"].lower()

    with sqlite3.connect(db_path) as conn:
        db_rows = conn.execute(
            "SELECT true_label, image_filename, companion_labels_json FROM feedback_records"
        ).fetchall()
    assert len(db_rows) == 1
    assert db_rows[0][0] == "milanesa"
    assert json.loads(db_rows[0][2]) == ["french_fries"]
    assert db_rows[0][1] in list_stored_blob_keys(blob_path)


def test_collector_pagination_flickr_aspect_ratio_and_dhash_dedup(tmp_path: Path) -> None:
    from scripts.collect_feedback_samples import (
        _compute_dhash,
        _is_near_duplicate_dhash,
        _normalize_and_resize_rgb,
        fetch_flickr_public_candidates,
        fetch_openverse_candidates,
        fetch_wikimedia_candidates,
        ingest_external_candidates,
    )

    # 1. Wikimedia continuation pagination (page 1 -> continue gcmcontinue -> page 2)
    def _wm_paginated_opener(req, timeout=None):
        url = req.full_url
        if "gcmcontinue=PAGE2" in url:
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "query": {
                            "pages": {
                                "2": {
                                    "title": "File:Completo2.jpg",
                                    "imageinfo": [
                                        {
                                            "url": "https://wm/c2.jpg",
                                            "thumburl": "https://wm/c2_t.jpg",
                                            "mime": "image/jpeg",
                                            "width": 500,
                                            "height": 400,
                                        }
                                    ],
                                }
                            }
                        }
                    }
                ).encode("utf-8")
            )
        return _FakeHTTPResponse(
            json.dumps(
                {
                    "continue": {"gcmcontinue": "PAGE2", "continue": "||"},
                    "query": {
                        "pages": {
                            "1": {
                                "title": "File:Completo1.jpg",
                                "imageinfo": [
                                    {
                                        "url": "https://wm/c1.jpg",
                                        "thumburl": "https://wm/c1_t.jpg",
                                        "mime": "image/jpeg",
                                        "width": 500,
                                        "height": 400,
                                    }
                                ],
                            }
                        }
                    },
                }
            ).encode("utf-8")
        )

    wm_items = fetch_wikimedia_candidates([], ["Completos (Chile)"], limit=10, opener=_wm_paginated_opener)
    assert [it["url"] for it in wm_items] == ["https://wm/c1.jpg", "https://wm/c2.jpg"]

    # 2. Openverse pagination (page=1 -> page=2)
    def _ov_paginated_opener(req, timeout=None):
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(req.full_url).query)
        page = qs.get("page", ["1"])[0]
        if page == "1":
            items = [
                {"url": f"https://ov/img_{i}.jpg", "thumbnail": f"https://ov/t_{i}.jpg", "title": f"Locro {i}", "width": 400, "height": 300}
                for i in range(15)
            ]
            return _FakeHTTPResponse(json.dumps({"page_count": 2, "results": items}).encode("utf-8"))
        return _FakeHTTPResponse(
            json.dumps(
                {
                    "page_count": 2,
                    "results": [
                        {"url": "https://ov/img_15.jpg", "thumbnail": "https://ov/t_15.jpg", "title": "Locro 15", "width": 400, "height": 300}
                    ],
                }
            ).encode("utf-8")
        )

    ov_items = fetch_openverse_candidates(["locro argentino"], limit=16, opener=_ov_paginated_opener)
    assert len(ov_items) == 16
    assert ov_items[-1]["url"] == "https://ov/img_15.jpg"

    # 3. Flickr public feed parser
    def _flickr_opener(req, timeout=None):
        payload = {
            "items": [
                {
                    "title": "Completo italiano en Santiago",
                    "media": {"m": "https://live.staticflickr.com/65535/12345_abc_m.jpg"},
                    "tags": "completo chileno palta tomate",
                },
                {
                    "title": "Blocked watermark",
                    "media": {"m": "https://dreamstime.com/bad_m.jpg"},
                    "tags": "completo",
                },
            ]
        }
        return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))

    fl_items = fetch_flickr_public_candidates(["completo chileno"], limit=5, opener=_flickr_opener)
    assert len(fl_items) == 1
    assert fl_items[0]["url"].endswith("_b.jpg")
    assert fl_items[0]["thumburl"].endswith("_z.jpg")
    assert fl_items[0]["source"] == "flickr_public"

    # 4. Aspect-ratio guard rejects >3:1 banners while keeping 4:3 images
    banner = _make_image_bytes((720, 160), (200, 140, 80), fmt="JPEG")
    normal = _make_image_bytes((480, 360), (200, 140, 80), fmt="JPEG")
    assert _normalize_and_resize_rgb(banner) is None
    assert _normalize_and_resize_rgb(normal) is not None

    # 5. Perceptual dHash near-duplicate filtering rejects tweaked copies while allowing distinct photos
    base_img = Image.new("RGB", (320, 240))
    pix = base_img.load()
    for y in range(240):
        for x in range(320):
            pix[x, y] = ((x * 3 + y) % 256, (y * 5) % 256, ((x ^ y) * 2) % 256)
    near_copy = base_img.copy()
    ImageDraw.Draw(near_copy).rectangle([0, 0, 16, 16], fill=(255, 255, 255))

    distinct_img = Image.new("RGB", (320, 240))
    dpix = distinct_img.load()
    for y in range(240):
        for x in range(320):
            dpix[x, y] = ((255 - x) % 256, (x * 7) % 256, (y * 3) % 256)

    dh_base = _compute_dhash(base_img)
    dh_copy = _compute_dhash(near_copy)
    dh_distinct = _compute_dhash(distinct_img)
    assert dh_base not in (0, (1 << 64) - 1)
    assert _is_near_duplicate_dhash(dh_copy, [dh_base]) is True
    assert _is_near_duplicate_dhash(dh_distinct, [dh_base]) is False

    def _to_jpg(im: Image.Image) -> bytes:
        b = io.BytesIO()
        im.save(b, format="JPEG", quality=92)
        return b.getvalue()

    byte_map = {
        "https://ex.org/banner.jpg": banner,
        "https://ex.org/base.jpg": _to_jpg(base_img),
        "https://ex.org/near_copy.jpg": _to_jpg(near_copy),
        "https://ex.org/distinct.jpg": _to_jpg(distinct_img),
    }

    def _ingest_opener(req, timeout=None):
        return _FakeHTTPResponse(byte_map[req.full_url])

    added = ingest_external_candidates(
        "locro",
        [
            {"url": "https://ex.org/banner.jpg", "title": "Banner"},
            {"url": "https://ex.org/base.jpg", "title": "Locro 1"},
            {"url": "https://ex.org/near_copy.jpg", "title": "Locro copy"},
            {"url": "https://ex.org/distinct.jpg", "title": "Locro 2"},
        ],
        tmp_path,
        max_add=10,
        opener=_ingest_opener,
    )
    assert added == 2


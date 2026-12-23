from __future__ import annotations

import io
import json
import urllib.error

from PIL import Image


class _FakeHTTPResponse:
    def __init__(self, body_bytes: bytes):
        self._buf = io.BytesIO(body_bytes)

    def read(self):
        return self._buf.read()

    def __iter__(self):
        return iter(self._buf.getvalue().splitlines(keepends=True))

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_bridge_offline_and_thought_strip(monkeypatch):
    from src.gemma_bridge import OllamaGemmaBridge, strip_thought_blocks

    assert strip_thought_blocks("<|channel>thought\ninternal\n<channel|>  tacos al pastor ") == "tacos al pastor"

    def _offline(*args, **kwargs):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", _offline)
    bridge = OllamaGemmaBridge()
    status = bridge.check_health()
    assert status.reachable is False
    assert status.model_available is False


def test_blind_translation_has_no_images_and_maps_none(monkeypatch):
    from src.gemma_bridge import OllamaGemmaBridge

    captured_payloads = []

    def _fake_urlopen(req, timeout=None):
        payload = json.loads(req.data.decode("utf-8"))
        captured_payloads.append((req.full_url, payload))
        if "qué plato es" in payload["messages"][-1]["content"]:
            content = "NONE"
        else:
            content = "grilled beef steak with chimichurri"
        return _FakeHTTPResponse(json.dumps({"message": {"content": content}}).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    bridge = OllamaGemmaBridge(model="gemma4:e4b", keep_alive="2m")

    assert bridge.extract_food_query("¿qué plato es este?") == ""
    assert bridge.extract_food_query("bife a la parrilla con chimichurri") == "grilled beef steak with chimichurri"
    for url, p in captured_payloads:
        assert url.endswith("/api/chat")
        assert p["think"] is False
        assert p["stream"] is False
        assert p["options"]["num_ctx"] == 4096
        assert all("images" not in msg for msg in p["messages"])


def test_blind_translation_preserves_regional_dishes_and_ingredients(monkeypatch):
    from src.gemma_bridge import OllamaGemmaBridge

    captured_payloads = []

    def _fake_urlopen(req, timeout=None):
        payload = json.loads(req.data.decode("utf-8"))
        captured_payloads.append((req.full_url, payload))
        user_msg = payload["messages"][-1]["content"]
        if "calorías" in user_msg:
            content = "<|channel>thought\nno food clues<channel|>NONE"
        else:
            content = "milanesa napolitana breaded beef cutlet with tomato sauce, ham, melted mozzarella cheese"
        return _FakeHTTPResponse(json.dumps({"message": {"content": content}}).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    bridge = OllamaGemmaBridge(model="gemma4:e4b", keep_alive="2m")

    assert bridge.extract_food_query("   ") == ""
    assert len(captured_payloads) == 0

    assert bridge.extract_food_query("hola, ¿cuántas calorías tiene?") == ""
    res = bridge.extract_food_query("es una milanesa napolitana con salsa de tomate, jamón y queso mozzarella")
    assert "milanesa" in res
    assert "tomato sauce" in res and "mozzarella" in res

    for url, p in captured_payloads:
        assert url.endswith("/api/chat")
        assert p["think"] is False
        assert p["stream"] is False
        assert p["options"]["num_ctx"] == 4096
        assert all("images" not in msg for msg in p["messages"])
        sys_prompt = p["messages"][0]["content"]
        sys_lower = sys_prompt.lower()
        assert "30 words" in sys_lower
        assert "ingredients" in sys_lower
        assert "NONE" in sys_prompt
        for dish in ("milanesa", "shepherd's pie", "empanadas", "completo", "feijoada", "tortilla de patatas"):
            assert dish in sys_lower
        assert "french fries" in sys_lower and "poutine" in sys_lower
        assert "hot dog" in sys_lower and "palta" in sys_lower and "gravy" in sys_lower


def test_stream_explanation_and_unload(monkeypatch):
    from src.gemma_bridge import OllamaGemmaBridge

    captured = []

    def _fake_urlopen(req, timeout=None):
        payload = json.loads(req.data.decode("utf-8")) if req.data else {}
        captured.append((req.full_url, payload))
        if payload.get("keep_alive") == 0 and payload.get("messages") == []:
            return _FakeHTTPResponse(json.dumps({"done": True}).encode("utf-8"))

        chunks = [
            json.dumps({"message": {"content": "Parece "}, "done": False}).encode("utf-8") + b"\n",
            json.dumps({"message": {"content": "pizza casera."}, "done": True}).encode("utf-8") + b"\n",
        ]
        return _FakeHTTPResponse(b"".join(chunks))

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    bridge = OllamaGemmaBridge()
    img = Image.new("RGB", (1024, 1024), (255, 0, 0))
    pred = {
        "top5": [("pizza", 0.91), ("lasagna", 0.04)],
        "vision_top3": [("pizza", 0.88)],
        "text_top3": [],
        "gate_text_pct": 32.0,
        "gate_vision_pct": 68.0,
    }

    streamed = list(bridge.stream_food_explanation(img, "¿Qué es?", [], pred, ""))
    assert streamed[-1] == "Parece pizza casera."
    assert captured[0][1]["options"]["num_ctx"] == 4096
    assert len(captured[0][1]["messages"][-1]["images"]) == 1

    assert bridge.unload_model() is True
    assert captured[1][1]["keep_alive"] == 0


def test_null_content_in_ollama_response_returns_empty_not_none_string(monkeypatch):
    from src.gemma_bridge import OllamaGemmaBridge

    def _fake_urlopen(req, timeout=None):
        return _FakeHTTPResponse(json.dumps({"message": {"content": None}}).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    bridge = OllamaGemmaBridge()

    assert bridge.extract_food_query("milanesa con papas") == ""


def test_stream_food_explanation_injects_disambiguation_guidance_and_handles_null_message(monkeypatch):
    from src.gemma_bridge import OllamaGemmaBridge
    from src.labels import UPMC_FOOD101_LABELS

    captured_prompts: list[str] = []

    def _fake_urlopen(req, timeout=None):
        payload = json.loads(req.data.decode("utf-8"))
        captured_prompts.append(payload["messages"][0]["content"])
        chunks = [
            json.dumps({"message": None, "done": False}).encode("utf-8") + b"\n",
            json.dumps({"message": {"content": "Son papas fritas solas."}, "done": True}).encode("utf-8") + b"\n",
        ]
        return _FakeHTTPResponse(b"".join(chunks))

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    bridge = OllamaGemmaBridge()
    img = Image.new("RGB", (64, 64), (200, 180, 90))

    # 1. Ambiguous french_fries vs poutine + streaming {"message": null}
    pred_fries = {
        "top5": [("french_fries", 0.565), ("poutine", 0.332)],
        "vision_top3": [("french_fries", 0.565), ("poutine", 0.332)],
        "text_top3": [],
        "gate_text_pct": 49.6,
        "gate_vision_pct": 50.4,
    }
    out = list(
        bridge.stream_food_explanation(
            img,
            "¿Qué son?",
            [],
            pred_fries,
            "",
            num_classes=122,
            available_labels=UPMC_FOOD101_LABELS + ("completo",),
        )
    )
    assert out[-1] == "Son papas fritas solas."
    assert "Papas fritas vs. Poutine" in captured_prompts[-1]
    assert "cheese curds" in captured_prompts[-1].lower()

    # 2. hot_dog vs completo omitted on 101-class checkpoint, injected on 122-class checkpoint
    pred_hot_dog = {
        "top5": [("hot_dog", 0.70), ("completo", 0.12)],
        "vision_top3": [("hot_dog", 0.70)],
        "text_top3": [],
        "gate_text_pct": 50.0,
        "gate_vision_pct": 50.0,
    }
    list(
        bridge.stream_food_explanation(
            img,
            "¿Qué es?",
            [],
            pred_hot_dog,
            "",
            num_classes=101,
            available_labels=UPMC_FOOD101_LABELS,
        )
    )
    assert "Completo chileno" not in captured_prompts[-1]

    list(
        bridge.stream_food_explanation(
            img,
            "¿Qué es?",
            [],
            pred_hot_dog,
            "",
            num_classes=122,
            available_labels=UPMC_FOOD101_LABELS + ("completo",),
        )
    )
    assert "Completo chileno" in captured_prompts[-1]
    assert "palta" in captured_prompts[-1].lower()

    # 3. plate_composition (A + B), visual_attributes, culinary reference notes & translator prompt cues
    pred_mila_fries = {
        "top5": [("milanesa", 0.62), ("french_fries", 0.20), ("milanesa_napolitana", 0.05)],
        "vision_top3": [("milanesa", 0.64), ("french_fries", 0.19)],
        "text_top3": [],
        "gate_text_pct": 40.0,
        "gate_vision_pct": 60.0,
        "visual_attributes": [("breaded_crispy_crust", 0.91), ("fried_potato_sticks", 0.84)],
        "plate_composition": {
            "is_composed": True,
            "display_es": "Milanesa + Papas fritas",
            "composed_slugs": ["milanesa", "french_fries"],
            "primary": {
                "slug": "milanesa",
                "display_es": "Milanesa",
                "role": "main",
                "confidence": 0.62,
                "region": "left",
                "region_es": "mitad izquierda",
                "evidence": "full_plate",
            },
            "accompaniments": [
                {
                    "slug": "french_fries",
                    "display_es": "Papas fritas",
                    "role": "side",
                    "confidence": 0.74,
                    "region": "right",
                    "region_es": "mitad derecha",
                    "evidence": "spatial_crop",
                }
            ],
        },
    }
    list(
        bridge.stream_food_explanation(
            img,
            "¿Qué es este plato?",
            [],
            pred_mila_fries,
            "",
            num_classes=122,
            available_labels=UPMC_FOOD101_LABELS + ("milanesa", "milanesa_napolitana"),
        )
    )
    prompt_mila = captured_prompts[-1]
    assert "Milanesa + Papas fritas" in prompt_mila
    assert "Atributos visuales detectados" in prompt_mila
    assert "Empanado o rebozado crujiente" in prompt_mila
    assert "Referencia culinaria verificada" in prompt_mila
    assert "pan rallado" in prompt_mila.lower() and "mozzarella" in prompt_mila.lower()

    captured_trans_sys: list[str] = []

    def _fake_trans_urlopen(req, timeout=None):
        p = json.loads(req.data.decode("utf-8"))
        captured_trans_sys.append(p["messages"][0]["content"])
        return _FakeHTTPResponse(
            json.dumps({"message": {"content": "plain crispy breaded beef milanesa cutlet with french fries"}}).encode(
                "utf-8"
            )
        )

    monkeypatch.setattr("urllib.request.urlopen", _fake_trans_urlopen)
    q = bridge.extract_food_query("es una milanesa con papas fritas")
    assert "milanesa" in q and "french fries" in q
    sys_lower = captured_trans_sys[-1].lower()
    assert "milanesa a la napolitana" in sys_lower and "milanesa con papas fritas" in sys_lower


def test_sanitize_extracted_query_blocks_unmentioned_dish_hallucinations(monkeypatch):
    from src.gemma_bridge import OllamaGemmaBridge, _sanitize_extracted_query

    # Exact real-world failure: Gemma returned milanesa boilerplate for generic burger ingredients
    raw_query = "carne, pan, queso, comida rapida"
    hallucinated = (
        "plain crispy breaded beef or chicken milanesa cutlet coated in fine dry breadcrumbs, "
        "no tomato sauce, no white fish"
    )
    cleaned = _sanitize_extracted_query(hallucinated, raw_query)
    assert "milanesa" not in cleaned.lower()
    assert "beef" in cleaned.lower() and "bread" in cleaned.lower() and "cheese" in cleaned.lower()

    # Genuine mention of milanesa MUST still be preserved cleanly, minus negation noise
    kept = _sanitize_extracted_query(
        "crispy breaded milanesa cutlet with french fries, no white fish, not pizza",
        "milanesa con papas fritas",
    )
    assert "milanesa" in kept.lower() and "french fries" in kept.lower()
    assert "fish" not in kept.lower() and "pizza" not in kept.lower()

    # End-to-end extract_food_query applies sanitizer
    def _fake_urlopen(req, timeout=None):
        return _FakeHTTPResponse(json.dumps({"message": {"content": hallucinated}}).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    res = OllamaGemmaBridge().extract_food_query(raw_query)
    assert "milanesa" not in res.lower()
    assert "cheese" in res.lower()


def test_url_validation_and_history_sanitization():
    import pytest

    from src.gemma_bridge import (
        OllamaGemmaBridge,
        _literal_fallback_english,
        _sanitize_extracted_query,
        strip_thought_blocks,
    )

    # 1. OllamaGemmaBridge rejects non-HTTP(S) schemes
    with pytest.raises(ValueError):
        OllamaGemmaBridge(base_url="file:///etc/passwd")

    # 2. Leading negation and whole-word fallback avoid 'pan' inside 'empanadas'
    assert "pizza" not in _sanitize_extracted_query("not pizza, milanesa cutlet", "milanesa").lower()
    fallback_emp = _literal_fallback_english("empanadas caseras")
    assert "bread" not in fallback_emp.lower()

    # 3. strip_thought_blocks removes <details> reasoning wrapper from chat history
    cleaned_hist = strip_thought_blocks(
        "<details><summary>Razonamiento de Gemma 4</summary>\n\ninterno\n\n</details>\n\nMilanesa clásica."
    )
    assert cleaned_hist == "Milanesa clásica."


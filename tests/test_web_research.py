from __future__ import annotations

import io
import json
import urllib.error

from src.gemma_bridge import OllamaGemmaBridge
from src.web_research import (
    build_enriched_classifier_text,
    format_web_research_markdown,
    run_blind_web_research,
    search_culinary_web,
    should_trigger_web_research,
)


class _FakeHTTPResponse:
    def __init__(self, payload: bytes | str):
        raw = payload.encode("utf-8") if isinstance(payload, str) else payload
        self._buf = io.BytesIO(raw)

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_blind_gemma_web_methods_have_zero_images_in_payload(monkeypatch) -> None:
    captured_payloads: list[tuple[str, dict]] = []

    def _fake_urlopen(req, timeout=None):
        payload = json.loads(req.data.decode("utf-8"))
        captured_payloads.append((req.full_url, payload))
        sys_prompt = payload["messages"][0]["content"]
        if "search queries" in sys_prompt:
            reply = (
                "<|channel>thought\nthinking blindly<channel|>\n"
                "1. milanesa argentina pan rallado ingredients\n"
                "2. fish and chips batter vs milanesa\n"
                "- milanesa argentina pan rallado ingredients\n"
                "3. milanesa argentina carne vacuna\n"
            )
        else:
            reply = (
                "<|channel>thought\nchecking snippets<channel|>"
                "plain crispy breaded beef milanesa cutlet pan rallado, not beer-battered white fish fillet"
            )
        return _FakeHTTPResponse(json.dumps({"message": {"content": reply}}))

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)
    bridge = OllamaGemmaBridge(model="gemma4:e4b", keep_alive="2m")

    queries = bridge.plan_web_search_queries(
        top_candidates=[("milanesa", 0.49), ("fish_and_chips", 0.44)],
        visual_attributes=[("breaded_crispy_crust", 0.88)],
        user_query="carne empanada",
    )
    assert queries == [
        "milanesa argentina pan rallado ingredients",
        "fish and chips batter vs milanesa",
        "milanesa argentina carne vacuna",
    ]

    clue = bridge.synthesize_web_clues_for_classifier(
        top_candidates=[("milanesa", 0.49), ("fish_and_chips", 0.44)],
        visual_attributes=[("breaded_crispy_crust", 0.88)],
        user_query="carne empanada",
        snippets=[
            {
                "title": "Milanesa argentina",
                "snippet": "Filete fino de carne empanado en pan rallado fino.",
                "source": "wikipedia_es",
            }
        ],
    )
    assert "milanesa" in clue and "breaded beef" in clue
    assert len(captured_payloads) == 2
    for url, payload in captured_payloads:
        assert url.endswith("/api/chat")
        assert payload["think"] is False
        assert payload["stream"] is False
        assert all("images" not in msg for msg in payload["messages"])


def test_should_trigger_web_research_conditions() -> None:
    high_conf_pred = {
        "top5": [("pizza", 0.94), ("lasagna", 0.02)],
        "vision_top3": [("pizza", 0.93)],
        "text_top3": [("pizza", 0.91)],
        "text_present": True,
    }
    trig, _ = should_trigger_web_research(high_conf_pred)
    assert trig is False

    low_conf_pred = {
        "top5": [("milanesa", 0.58), ("pork_chop", 0.14)],
        "vision_top3": [("milanesa", 0.55)],
        "text_top3": [],
        "text_present": False,
    }
    trig_low, reason_low = should_trigger_web_research(low_conf_pred)
    assert trig_low is True
    assert "confianza" in reason_low.lower()

    close_margin_pred = {
        "top5": [("ramen", 0.73), ("pho", 0.59)],
        "vision_top3": [("ramen", 0.72)],
        "text_top3": [],
        "text_present": False,
    }
    trig_margin, _ = should_trigger_web_research(close_margin_pred)
    assert trig_margin is True

    conflict_pred = {
        "top5": [("poutine", 0.75), ("french_fries", 0.08)],
        "vision_top3": [("french_fries", 0.85)],
        "text_top3": [("poutine", 0.78)],
        "text_present": True,
    }
    trig_conflict, _ = should_trigger_web_research(conflict_pred)
    assert trig_conflict is True


def test_search_culinary_web_keyed_and_zero_key_backends(monkeypatch) -> None:
    # 1. Google CSE priority when env vars configured
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-google-key")
    monkeypatch.setenv("GOOGLE_CSE_ID", "fake-cse-id")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    def _google_opener(req, timeout=None):
        assert "googleapis.com/customsearch/v1" in req.full_url
        return _FakeHTTPResponse(
            json.dumps(
                {
                    "items": [
                        {
                            "title": "<b>Milanesa</b> vs Schnitzel",
                            "snippet": "Thin beef cutlet coated in pan rallado breadcrumbs.",
                            "link": "https://example.com/milanesa",
                        }
                    ]
                }
            )
        )

    google_snips = search_culinary_web(["milanesa argentina"], opener=_google_opener, max_results_per_query=2)
    assert len(google_snips) == 1
    assert google_snips[0].source == "google_cse"
    assert google_snips[0].title == "Milanesa vs Schnitzel"

    # 2. Zero-key Wikipedia + Google News RSS fallback
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CSE_ID", raising=False)

    def _public_opener(req, timeout=None):
        url = req.full_url
        if "es.wikipedia.org" in url:
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "query": {
                            "search": [
                                {
                                    "title": "Milanesa",
                                    "snippet": "La <span>milanesa</span> es un filete fino de carne empanado.",
                                }
                            ]
                        }
                    }
                )
            )
        if "news.google.com/rss" in url:
            rss = (
                "<?xml version='1.0' encoding='UTF-8'?>"
                "<rss><channel><item>"
                "<title>Milanesa a la napolitana historia</title>"
                "<link>https://news.example/napo</link>"
                "<description>&lt;b&gt;Salsa de tomate&lt;/b&gt; y queso mozzarella.</description>"
                "</item></channel></rss>"
            )
            return _FakeHTTPResponse(rss)
        if "themealdb.com" in url:
            return _FakeHTTPResponse(json.dumps({"meals": None}))
        return _FakeHTTPResponse(json.dumps({"query": {"search": []}}))

    pub_snips = search_culinary_web(["milanesa"], opener=_public_opener, max_results_per_query=3)
    sources = {s.source for s in pub_snips}
    assert "wikipedia_es" in sources
    assert "google_news_rss" in sources
    assert any("filete fino de carne" in s.snippet for s in pub_snips)


def test_run_blind_web_research_end_to_end_and_offline_fallback(monkeypatch) -> None:
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CSE_ID", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    pred_ambiguous = {
        "top5": [("milanesa", 0.52), ("fish_and_chips", 0.41)],
        "vision_top3": [("milanesa", 0.50), ("fish_and_chips", 0.45)],
        "text_top3": [],
        "text_present": False,
        "visual_attributes": [("breaded_crispy_crust", 0.90)],
    }

    def _fake_urlopen(req, timeout=None):
        if "api/chat" in req.full_url:
            raise urllib.error.URLError("ollama offline")
        raise urllib.error.URLError("unreachable")

    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen)

    def _public_opener(req, timeout=None):
        if "wikipedia.org" in req.full_url:
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "query": {
                            "search": [
                                {
                                    "title": "Milanesa",
                                    "snippet": "Thin beef cutlet covered in breadcrumbs and garlic parsley.",
                                }
                            ]
                        }
                    }
                )
            )
        return _FakeHTTPResponse(json.dumps({"meals": None}))

    bridge = OllamaGemmaBridge(model="gemma4:e4b")
    report = run_blind_web_research(
        pred_ambiguous,
        bridge=bridge,
        user_query="filete fino con pan rallado",
        translated_text="thin beef cutlet with breadcrumbs",
        opener=_public_opener,
    )
    assert report.triggered is True
    assert len(report.queries) >= 1
    assert len(report.snippets) == 2
    assert {s.source for s in report.snippets} == {"wikipedia_es", "wikipedia_en"}
    assert report.distilled_clue != ""

    merged = build_enriched_classifier_text("thin beef cutlet with breadcrumbs", "", report.distilled_clue)
    assert "thin beef cutlet" in merged and report.distilled_clue in merged
    md = format_web_research_markdown(report)
    assert "Investigación Web Ciega" in md
    assert "sin ver la imagen" in md


def test_live_web_streaming_and_anti_harm_refinement_guards() -> None:
    from src.web_research import (
        format_live_web_progress_markdown,
        iter_blind_web_research,
        sanitize_distilled_clue,
        should_accept_web_refinement,
    )

    assert sanitize_distilled_clue("breaded beef milanesa cutlet vs white cod fish, not pizza") == "breaded beef milanesa cutlet"
    assert sanitize_distilled_clue("NONE") == ""

    def _live_opener(req, timeout=None):
        if "es.wikipedia.org" in req.full_url:
            return _FakeHTTPResponse(
                json.dumps(
                    {
                        "query": {
                            "search": [
                                {
                                    "title": "Guiso de mondongo",
                                    "snippet": "Guiso con mondongo vacuno y garbanzos.",
                                }
                            ]
                        }
                    }
                )
            )
        return _FakeHTTPResponse(json.dumps({"query": {"search": []}, "meals": None}))

    events = list(
        iter_blind_web_research(
            {
                "top5": [("guiso_de_mondongo", 0.45), ("locro", 0.31)],
                "vision_top3": [("guiso_de_mondongo", 0.45)],
                "text_top3": [],
                "text_present": False,
                "visual_attributes": [("creamy_soup_broth", 0.85)],
            },
            bridge=None,
            user_query="",
            translated_text="",
            opener=_live_opener,
        )
    )
    stages = [e.stage for e in events]
    assert "planning" in stages
    assert "queries_ready" in stages
    assert "searching" in stages
    assert "synthesizing" in stages
    assert stages[-1] == "done"

    searching_with_hits = [e for e in events if e.stage == "searching" and e.snippets]
    assert searching_with_hits
    live_md = format_live_web_progress_markdown(searching_with_hits[-1])
    assert "https://es.wikipedia.org/wiki/Guiso_de_mondongo" in live_md

    # Photo-only noisy flip (guiso_de_mondongo 0.45 -> morcilla 0.33) MUST be rejected
    pred_before = {"top5": [("guiso_de_mondongo", 0.45), ("locro", 0.31)]}
    pred_noisy_flip = {"top5": [("morcilla", 0.33), ("guiso_de_mondongo", 0.28)]}
    accepted_flip, msg_flip = should_accept_web_refinement(pred_before, pred_noisy_flip, has_user_text=False)
    assert accepted_flip is False
    assert "protegi" in msg_flip.lower()

    # Valid confirmation or confidence boost (0.51 -> 0.91) MUST be accepted
    accepted_boost, _ = should_accept_web_refinement(
        {"top5": [("milanesa", 0.51), ("fish_and_chips", 0.42)]},
        {"top5": [("milanesa", 0.91), ("fish_and_chips", 0.04)]},
        has_user_text=False,
    )
    assert accepted_boost is True


def test_gemma_none_skips_offline_fallback_and_safe_markdown_link(monkeypatch) -> None:
    from src.web_research import (
        WebSearchProgress,
        _safe_markdown_link,
        format_live_web_progress_markdown,
        should_trigger_web_research,
    )

    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CSE_ID", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    # 1. Explicit NONE synthesis from Gemma should NOT fall back to noisy keyword guessing
    class _NoneBridge:
        def plan_web_search_queries(self, **kwargs):
            return ["tacos ingredientes"]

        def synthesize_web_clues_for_classifier(self, **kwargs):
            return ""

    def _wiki_opener(req, timeout=None):
        if "wikipedia.org" in req.full_url:
            return _FakeHTTPResponse(
                json.dumps({"query": {"search": [{"title": "Tacos", "snippet": "Mexican corn tortilla."}]}})
            )
        return _FakeHTTPResponse(json.dumps({"meals": None}))

    rep = run_blind_web_research(
        {"top5": [("tacos", 0.50), ("pizza", 0.30)], "vision_top3": [("tacos", 0.50)], "text_top3": []},
        bridge=_NoneBridge(),
        force=True,
        opener=_wiki_opener,
    )
    assert rep.distilled_clue == ""

    # 2. _safe_markdown_link blocks javascript:/data: links and escapes brackets
    assert _safe_markdown_link("[Xss]", "javascript:alert(1)") == "**\\[Xss\\]**"
    assert "(https://es.wikipedia.org/wiki/A%20B)" in _safe_markdown_link("A", "https://es.wikipedia.org/wiki/A B")

    md_live = format_live_web_progress_markdown(
        WebSearchProgress(stage="searching", message="ok")
    )
    assert "Investigación Web" in md_live

    # 3. text_present infers from translated_text when key omitted
    trig, reason = should_trigger_web_research(
        {
            "top5": [("pizza", 0.85), ("tacos", 0.05)],
            "vision_top3": [("pizza", 0.80)],
            "text_top3": [("tacos", 0.90)],
            "translated_text": "tacos",
            "label_names": ["pizza", "tacos"],
        }
    )
    assert trig is True and "Desacuerdo" in reason


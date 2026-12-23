from __future__ import annotations

import html
import http.client
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.disambiguation import EXTRA_CLASS_INGREDIENT_PROFILES, analyze_prediction_ambiguity
from src.labels import normalize_label_slug
from src.plate_composition import format_dish_name_es

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_VS_TAIL_RE = re.compile(r"\b(?:vs\.?|versus)\b.*$", flags=re.IGNORECASE)
_CLUE_NEGATION_RE = re.compile(
    r"(?:^|,\s*|\s+)\b(?:not|no|without|unlike|instead of|never)\b[^,.;]*",
    flags=re.IGNORECASE,
)
_USER_AGENT = "InvestigationMultimodalCNN/1.0 (https://github.com/Mts283/Investigation-Multimodal-CNN; educational research)"


ENGINE_LABELS_ES: dict[str, str] = {
    "google_cse": "Google Search",
    "tavily": "Tavily Web",
    "wikipedia_es": "Wikipedia ES",
    "wikipedia_en": "Wikipedia EN",
    "themealdb": "TheMealDB",
    "google_news_rss": "Google News RSS",
}


@dataclass(frozen=True)
class WebSearchSnippet:
    """Normalized search snippet returned by Google/Web culinary backends."""

    title: str
    snippet: str
    url: str
    source: str

    def to_dict(self) -> dict[str, str]:
        return {
            "title": self.title,
            "snippet": self.snippet,
            "url": self.url,
            "source": self.source,
        }


@dataclass(frozen=True)
class BlindWebResearchReport:
    """Result of blind (text-only) Gemma web research for uncertain food predictions."""

    triggered: bool
    reason: str
    queries: tuple[str, ...]
    snippets: tuple[WebSearchSnippet, ...]
    distilled_clue: str
    search_backend_used: str
    error: str = ""
    accepted: bool = True
    impact_summary: str = ""


@dataclass(frozen=True)
class WebSearchProgress:
    """Incremental live progress snapshot emitted during blind Gemma web research."""

    stage: str
    message: str
    queries: tuple[str, ...] = ()
    current_query: str = ""
    current_engine: str = ""
    snippets: tuple[WebSearchSnippet, ...] = ()
    report: BlindWebResearchReport | None = None


def sanitize_distilled_clue(clue: str, *, max_words: int = 22) -> str:
    """Remove 'vs'/negation noise that destabilizes mDeBERTa when appended to queries."""
    cleaned = _WS_RE.sub(" ", str(clue or "")).strip(" \t\n\r\"'`.,;")
    if not cleaned or cleaned.upper() == "NONE":
        return ""
    cleaned = _VS_TAIL_RE.sub("", cleaned)
    cleaned = _CLUE_NEGATION_RE.sub("", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip(" \t\n\r\"'`.,;-|")
    words = cleaned.split()
    if len(words) < 2:
        return ""
    if len(words) > max_words:
        cleaned = " ".join(words[:max_words]).rstrip(".,;-")
    return cleaned


def _extract_pred_top1_and_top5(pred: Any) -> tuple[str, float, set[str]]:
    top5 = pred.get("top5", []) if isinstance(pred, dict) else getattr(pred, "top5", [])
    if not top5:
        return "", 0.0, set()
    top1_slug = normalize_label_slug(str(top5[0][0])) or str(top5[0][0])
    top1_prob = float(top5[0][1])
    top5_slugs = {
        normalize_label_slug(str(lbl)) or str(lbl)
        for lbl, _ in top5[:5]
        if str(lbl).strip()
    }
    return top1_slug, top1_prob, top5_slugs


def should_accept_web_refinement(
    pred_before: Any,
    pred_after: Any,
    *,
    has_user_text: bool,
) -> tuple[bool, str]:
    """Guard against noisy web snippets flipping or diluting an otherwise stronger prediction."""
    slug_before, conf_before, before_top5 = _extract_pred_top1_and_top5(pred_before)
    slug_after, conf_after, _ = _extract_pred_top1_and_top5(pred_after)
    if not slug_before or not slug_after:
        return False, "Sin predicción comparable tras la búsqueda web."

    disp_before = format_dish_name_es(slug_before)
    disp_after = format_dish_name_es(slug_after)

    if slug_after == slug_before:
        if conf_after >= conf_before - 0.03:
            return True, (
                f"Confirmó **{disp_before}** ({conf_before * 100:.1f}% → {conf_after * 100:.1f}%)."
            )
        return False, (
            f"Las pistas web bajaron la confianza en **{disp_before}** "
            f"({conf_before * 100:.1f}% → {conf_after * 100:.1f}%); se conservó la predicción original."
        )

    if not has_user_text:
        if slug_after in before_top5 and conf_after >= max(conf_before + 0.08, 0.50):
            return True, (
                f"La evidencia web promovió un candidato Top-5 con respaldo sólido: "
                f"**{disp_before}** ({conf_before * 100:.1f}%) → **{disp_after}** ({conf_after * 100:.1f}%)."
            )
        return False, (
            f"Sin texto del usuario, las pistas web intentaron cambiar **{disp_before}** ({conf_before * 100:.1f}%) "
            f"a **{disp_after}** ({conf_after * 100:.1f}%) sin margen suficiente; se protegió la predicción original."
        )

    if (slug_after in before_top5 and conf_after >= conf_before + 0.03) or (
        conf_after >= max(conf_before + 0.12, 0.55)
    ):
        return True, (
            f"Refinamiento aceptado con texto + web: "
            f"**{disp_before}** ({conf_before * 100:.1f}%) → **{disp_after}** ({conf_after * 100:.1f}%)."
        )
    return False, (
        f"Las pistas web no superaron el umbral de mejora (**{disp_before}** {conf_before * 100:.1f}% vs. "
        f"**{disp_after}** {conf_after * 100:.1f}%); se conservó la predicción original."
    )


def _clean_html_text(raw: str, max_chars: int = 320) -> str:
    """Decode HTML entities, strip tags, collapse whitespace, and bound length."""
    unescaped = html.unescape(str(raw or ""))
    plain = _HTML_TAG_RE.sub(" ", unescaped)
    collapsed = _WS_RE.sub(" ", plain).strip()
    if len(collapsed) > max_chars:
        return collapsed[: max_chars - 3].rstrip() + "..."
    return collapsed


def _read_url_bytes(
    url: str,
    *,
    opener: Callable[..., Any] | None = None,
    timeout_sec: float = 6.0,
    headers: Mapping[str, str] | None = None,
    data: bytes | None = None,
    max_bytes: int = 2 * 1024 * 1024,
) -> bytes:
    req_headers = {"User-Agent": _USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST" if data is not None else "GET")
    open_fn = opener or urllib.request.urlopen
    with open_fn(req, timeout=timeout_sec) as resp:
        try:
            raw = resp.read(max_bytes)
        except TypeError:
            raw = resp.read()
        return bytes(raw)[:max_bytes]


def _search_google_cse(
    query: str,
    *,
    api_key: str,
    cse_id: str,
    opener: Callable[..., Any] | None,
    max_results: int,
    timeout_sec: float,
) -> list[WebSearchSnippet]:
    params = urllib.parse.urlencode(
        {"key": api_key, "cx": cse_id, "q": query, "num": max(1, min(10, int(max_results)))}
    )
    raw = _read_url_bytes(
        f"https://www.googleapis.com/customsearch/v1?{params}",
        opener=opener,
        timeout_sec=timeout_sec,
    )
    data = json.loads(raw.decode("utf-8"))
    results: list[WebSearchSnippet] = []
    for item in (data.get("items") or [])[:max_results]:
        title = _clean_html_text(str(item.get("title", "")), max_chars=140)
        snippet = _clean_html_text(str(item.get("snippet", "")), max_chars=300)
        link = str(item.get("link", "")).strip()
        if title or snippet:
            results.append(WebSearchSnippet(title=title, snippet=snippet, url=link, source="google_cse"))
    return results


def _search_tavily_api(
    query: str,
    *,
    api_key: str,
    opener: Callable[..., Any] | None,
    max_results: int,
    timeout_sec: float,
) -> list[WebSearchSnippet]:
    payload = json.dumps(
        {
            "api_key": api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": max(1, min(6, int(max_results))),
        }
    ).encode("utf-8")
    raw = _read_url_bytes(
        "https://api.tavily.com/search",
        opener=opener,
        timeout_sec=timeout_sec,
        headers={"Content-Type": "application/json"},
        data=payload,
    )
    data = json.loads(raw.decode("utf-8"))
    results: list[WebSearchSnippet] = []
    for item in (data.get("results") or [])[:max_results]:
        title = _clean_html_text(str(item.get("title", "")), max_chars=140)
        snippet = _clean_html_text(str(item.get("content", "")), max_chars=300)
        link = str(item.get("url", "")).strip()
        if title or snippet:
            results.append(WebSearchSnippet(title=title, snippet=snippet, url=link, source="tavily"))
    return results


def _search_google_news_rss(
    query: str,
    *,
    opener: Callable[..., Any] | None,
    max_results: int,
    timeout_sec: float,
) -> list[WebSearchSnippet]:
    params = urllib.parse.urlencode({"q": query, "hl": "es-419", "gl": "AR", "ceid": "AR:es-419"})
    raw = _read_url_bytes(
        f"https://news.google.com/rss/search?{params}",
        opener=opener,
        timeout_sec=timeout_sec,
    )
    root = ET.fromstring(raw)
    results: list[WebSearchSnippet] = []
    for item in root.findall("./channel/item"):
        title = _clean_html_text(item.findtext("title") or "", max_chars=150)
        desc = _clean_html_text(item.findtext("description") or "", max_chars=260)
        link = str(item.findtext("link") or "").strip()
        if title or desc:
            results.append(WebSearchSnippet(title=title, snippet=desc or title, url=link, source="google_news_rss"))
        if len(results) >= max_results:
            break
    return results


def _search_wikipedia_api(
    query: str,
    *,
    lang: str,
    opener: Callable[..., Any] | None,
    max_results: int,
    timeout_sec: float,
) -> list[WebSearchSnippet]:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "format": "json",
            "utf8": "1",
            "srlimit": str(max(1, min(5, int(max_results)))),
        }
    )
    raw = _read_url_bytes(
        f"https://{lang}.wikipedia.org/w/api.php?{params}",
        opener=opener,
        timeout_sec=timeout_sec,
    )
    data = json.loads(raw.decode("utf-8"))
    results: list[WebSearchSnippet] = []
    for entry in ((data.get("query") or {}).get("search") or [])[:max_results]:
        title = _clean_html_text(str(entry.get("title", "")), max_chars=120)
        snippet = _clean_html_text(str(entry.get("snippet", "")), max_chars=300)
        page_slug = urllib.parse.quote(title.replace(" ", "_"))
        link = f"https://{lang}.wikipedia.org/wiki/{page_slug}" if title else ""
        if title or snippet:
            results.append(
                WebSearchSnippet(title=title, snippet=snippet, url=link, source=f"wikipedia_{lang}")
            )
    return results


def _search_themealdb(
    query: str,
    *,
    opener: Callable[..., Any] | None,
    max_results: int,
    timeout_sec: float,
) -> list[WebSearchSnippet]:
    short_terms = [w for w in query.split() if len(w) >= 3][:2]
    if not short_terms:
        return []
    params = urllib.parse.urlencode({"s": " ".join(short_terms)})
    raw = _read_url_bytes(
        f"https://www.themealdb.com/api/json/v1/1/search.php?{params}",
        opener=opener,
        timeout_sec=timeout_sec,
    )
    data = json.loads(raw.decode("utf-8"))
    results: list[WebSearchSnippet] = []
    for meal in (data.get("meals") or [])[:max_results]:
        title = _clean_html_text(str(meal.get("strMeal", "")), max_chars=100)
        ingredients = [
            str(meal.get(f"strIngredient{i}", "") or "").strip()
            for i in range(1, 13)
            if str(meal.get(f"strIngredient{i}", "") or "").strip()
        ]
        area = str(meal.get("strArea", "") or "").strip()
        instr = _clean_html_text(str(meal.get("strInstructions", "")), max_chars=180)
        snippet_parts = []
        if area:
            snippet_parts.append(f"Origin: {area}")
        if ingredients:
            snippet_parts.append("Ingredients: " + ", ".join(ingredients[:8]))
        if instr:
            snippet_parts.append(instr)
        snippet = " | ".join(snippet_parts)
        url = str(meal.get("strSource") or f"https://www.themealdb.com/meal/{meal.get('idMeal', '')}").strip()
        if title and snippet:
            results.append(WebSearchSnippet(title=title, snippet=snippet, url=url, source="themealdb"))
    return results


def should_trigger_web_research(
    pred: Mapping[str, Any] | None,
    *,
    conf_threshold: float = 0.72,
    margin_threshold: float = 0.22,
) -> tuple[bool, str]:
    """Decide whether blind culinary web search should assist an ambiguous prediction."""
    if not pred:
        return False, "Sin predicción disponible"

    top5 = list(pred.get("top5") or ())
    if not top5:
        return False, "Sin predicción disponible"

    has_text = (
        bool(pred["text_present"])
        if "text_present" in pred
        else bool(str(pred.get("translated_text") or "").strip())
    )
    available_labels = pred.get("available_labels") or pred.get("label_names") or None
    ambiguity = analyze_prediction_ambiguity(
        top5=top5,
        vision_top3=pred.get("vision_top3") or (),
        text_top3=pred.get("text_top3") or (),
        text_present=has_text,
        available_labels=available_labels,
        region_predictions=pred.get("region_predictions") or None,
    )

    if ambiguity.top1_prob < float(conf_threshold):
        return (
            True,
            f"Baja confianza Top-1 ({ambiguity.top1_prob * 100:.1f}% < {float(conf_threshold) * 100:.0f}%)",
        )
    if ambiguity.is_close_margin or (
        len(top5) >= 2 and ambiguity.margin < float(margin_threshold) and ambiguity.top2_prob >= 0.12
    ):
        return (
            True,
            f"Margen estrecho entre {ambiguity.top1_label} y {ambiguity.top2_label} ({ambiguity.margin * 100:.1f} pp)",
        )
    if ambiguity.matched_pair is not None:
        return True, f"Par visualmente confuso: {ambiguity.matched_pair.title_es}"
    if ambiguity.modality_conflict:
        return True, "Desacuerdo entre visión y texto"
    return False, f"Confianza alta ({ambiguity.top1_prob * 100:.1f}%) sin ambigüedad"


def _iter_culinary_web_steps(
    queries: Sequence[str],
    *,
    opener: Callable[..., Any] | None = None,
    max_results_per_query: int = 3,
    timeout_sec: float = 6.0,
) -> Iterator[tuple[str, str, list[WebSearchSnippet]]]:
    """Yield `(engine_id, query, collected_so_far)` incrementally across keyed/public web backends."""
    clean_queries = [str(q or "").strip() for q in queries if str(q or "").strip()]
    if not clean_queries:
        return

    google_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    google_cse = os.environ.get("GOOGLE_CSE_ID", "").strip()
    tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()

    collected: list[WebSearchSnippet] = []
    seen_keys: set[tuple[str, str]] = set()
    total_cap = max(1, int(max_results_per_query)) * len(clean_queries)

    def _extend_unique(items: Sequence[WebSearchSnippet]) -> int:
        added = 0
        for item in items:
            dedup_key = (item.title.lower(), item.url.lower())
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            collected.append(item)
            added += 1
            if len(collected) >= total_cap:
                break
        return added

    for query in clean_queries:
        if len(collected) >= total_cap:
            break

        if google_key and google_cse:
            yield "google_cse", query, list(collected)
            try:
                added = _extend_unique(
                    _search_google_cse(
                        query,
                        api_key=google_key,
                        cse_id=google_cse,
                        opener=opener,
                        max_results=max_results_per_query,
                        timeout_sec=timeout_sec,
                    )
                )
                yield "google_cse", query, list(collected)
                if added > 0:
                    continue
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
                UnicodeDecodeError,
                AttributeError,
                json.JSONDecodeError,
                ValueError,
            ):
                pass

        if tavily_key:
            yield "tavily", query, list(collected)
            try:
                added = _extend_unique(
                    _search_tavily_api(
                        query,
                        api_key=tavily_key,
                        opener=opener,
                        max_results=max_results_per_query,
                        timeout_sec=timeout_sec,
                    )
                )
                yield "tavily", query, list(collected)
                if added > 0:
                    continue
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
                UnicodeDecodeError,
                AttributeError,
                json.JSONDecodeError,
                ValueError,
            ):
                pass

        # Encyclopedic & structured recipe sources first; Google News RSS only as fallback.
        backends: tuple[tuple[str, Callable[[], list[WebSearchSnippet]]], ...] = (
            (
                "wikipedia_es",
                lambda q=query: _search_wikipedia_api(
                    q, lang="es", opener=opener, max_results=2, timeout_sec=timeout_sec
                ),
            ),
            (
                "wikipedia_en",
                lambda q=query: _search_wikipedia_api(
                    q, lang="en", opener=opener, max_results=2, timeout_sec=timeout_sec
                ),
            ),
            (
                "themealdb",
                lambda q=query: _search_themealdb(
                    q, opener=opener, max_results=1, timeout_sec=timeout_sec
                ),
            ),
            (
                "google_news_rss",
                lambda q=query: _search_google_news_rss(
                    q, opener=opener, max_results=2, timeout_sec=timeout_sec
                ),
            ),
        )
        for engine_id, fetch_fn in backends:
            if len(collected) >= total_cap:
                break
            yield engine_id, query, list(collected)
            try:
                _extend_unique(fetch_fn())
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
                UnicodeDecodeError,
                AttributeError,
                json.JSONDecodeError,
                ET.ParseError,
                ValueError,
            ):
                continue
            yield engine_id, query, list(collected)


def search_culinary_web(
    queries: Sequence[str],
    *,
    opener: Callable[..., Any] | None = None,
    max_results_per_query: int = 3,
    timeout_sec: float = 6.0,
) -> list[WebSearchSnippet]:
    """Query configured (or zero-key public) search endpoints for culinary clues."""
    final_results: list[WebSearchSnippet] = []
    for _, _, collected in _iter_culinary_web_steps(
        queries,
        opener=opener,
        max_results_per_query=max_results_per_query,
        timeout_sec=timeout_sec,
    ):
        final_results = collected
    total_cap = max(1, int(max_results_per_query)) * max(1, len([q for q in queries if str(q or "").strip()]))
    return final_results[:total_cap]


def deterministic_fallback_queries(
    top_candidates: Sequence[tuple[str, float]],
    user_query: str = "",
    *,
    max_queries: int = 3,
) -> list[str]:
    """Generate deterministic English/Spanish culinary queries when Gemma is unavailable."""
    queries: list[str] = []
    if len(top_candidates) >= 2:
        c1 = normalize_label_slug(top_candidates[0][0]).replace("_", " ")
        c2 = normalize_label_slug(top_candidates[1][0]).replace("_", " ")
        if c1 and c2:
            queries.append(f"{c1} {c2} ingredients")
    if top_candidates:
        c1_slug = normalize_label_slug(top_candidates[0][0])
        c1_name = format_dish_name_es(c1_slug) if c1_slug else ""
        if c1_name:
            queries.append(f"{c1_name} ingredientes tradicionales")
    clean_user = str(user_query or "").strip()
    if clean_user and len(queries) < max_queries:
        queries.append(" ".join(clean_user.split()[:6]) + " comida ingredientes")
    return queries[: max(1, int(max_queries))]


def deterministic_fallback_clue(
    top_candidates: Sequence[tuple[str, float]],
    visual_attributes: Sequence[tuple[str, float]],
    snippets: Sequence[WebSearchSnippet],
) -> str:
    """Distill simple keyword clues offline if Ollama/Gemma fails during synthesis."""
    active_attrs = {slug for slug, prob in (visual_attributes or ()) if float(prob) >= 0.45}
    corpus = " ".join(f"{s.title} {s.snippet}" for s in snippets).lower()
    parts: list[str] = []
    for raw_slug, _ in top_candidates[:2]:
        slug = normalize_label_slug(raw_slug)
        profile = EXTRA_CLASS_INGREDIENT_PROFILES.get(slug)
        if profile:
            kws = [str(w) for w in profile.get("ingredients", ()) if str(w).lower() in corpus]
            if kws:
                parts.append(f"{slug.replace('_', ' ')}: " + ", ".join(kws[:4]))
    if not parts and active_attrs:
        parts.append("visual cues: " + ", ".join(sorted(a.replace("_", " ") for a in active_attrs)[:4]))
    if not parts and snippets:
        parts.append(snippets[0].title[:80])
    return "; ".join(parts)[:240]


def iter_blind_web_research(
    pred: Mapping[str, Any],
    bridge: Any | None = None,
    *,
    user_query: str = "",
    translated_text: str = "",
    force: bool = False,
    opener: Callable[..., Any] | None = None,
    max_queries: int = 3,
    max_results_per_query: int = 3,
) -> Iterator[WebSearchProgress]:
    """Stream real-time progress events while planning queries, fetching web pages, and synthesizing clues."""
    triggered, reason = should_trigger_web_research(pred)
    if not triggered and not force:
        report = BlindWebResearchReport(
            triggered=False,
            reason=reason,
            queries=(),
            snippets=(),
            distilled_clue="",
            search_backend_used="none",
        )
        yield WebSearchProgress(stage="done", message=reason, report=report)
        return

    effective_reason = "Búsqueda solicitada manualmente" if (force and not triggered) else reason
    top_candidates = [(str(s), float(p)) for s, p in (pred.get("top5") or ())[:3]]
    visual_attrs = [(str(s), float(p)) for s, p in (pred.get("visual_attributes") or ())[:6]]
    clue_text = str(translated_text or user_query or "").strip()

    yield WebSearchProgress(
        stage="planning",
        message="🧠 Gemma 4 está pensando consultas culinarias (sin ver la foto)...",
    )

    queries: list[str] = []
    errors: list[str] = []
    if bridge is not None and hasattr(bridge, "plan_web_search_queries"):
        try:
            queries = list(
                bridge.plan_web_search_queries(
                    top_candidates=top_candidates,
                    visual_attributes=visual_attrs,
                    user_query=clue_text,
                    max_queries=max_queries,
                )
            )
        except Exception as exc:
            errors.append(f"Gemma query error: {exc}")

    if not queries:
        queries = deterministic_fallback_queries(top_candidates, user_query=clue_text, max_queries=max_queries)

    query_tuple = tuple(queries)
    yield WebSearchProgress(
        stage="queries_ready",
        message=f"🔎 {len(query_tuple)} consultas listas para buscar en la web.",
        queries=query_tuple,
    )

    snippets: list[WebSearchSnippet] = []
    last_emitted_state: tuple[str, str, int] | None = None
    for engine_id, active_q, collected in _iter_culinary_web_steps(
        query_tuple,
        opener=opener,
        max_results_per_query=max_results_per_query,
    ):
        snippets = collected
        state_key = (engine_id, active_q, len(collected))
        if state_key == last_emitted_state:
            continue
        last_emitted_state = state_key
        engine_label = ENGINE_LABELS_ES.get(engine_id, engine_id)
        yield WebSearchProgress(
            stage="searching",
            message=f"🌐 Buscando en **{engine_label}**: `{active_q}` ({len(collected)} páginas encontradas)...",
            queries=query_tuple,
            current_query=active_q,
            current_engine=engine_id,
            snippets=tuple(collected),
        )

    if not snippets:
        report = BlindWebResearchReport(
            triggered=True,
            reason=effective_reason,
            queries=query_tuple,
            snippets=(),
            distilled_clue="",
            search_backend_used="none",
            error="; ".join(errors) if errors else "Sin resultados web disponibles (¿sin internet?).",
            accepted=False,
        )
        yield WebSearchProgress(
            stage="done",
            message="⚠️ No se encontraron páginas web relevantes.",
            queries=query_tuple,
            snippets=(),
            report=report,
        )
        return

    snip_tuple = tuple(snippets)
    yield WebSearchProgress(
        stage="synthesizing",
        message=f"🧠 Gemma 4 está leyendo {len(snip_tuple)} páginas para extraer ingredientes reales...",
        queries=query_tuple,
        snippets=snip_tuple,
    )

    backend_names = sorted({s.source for s in snippets if s.source})
    raw_distilled = ""
    gemma_synthesized = False
    if bridge is not None and hasattr(bridge, "synthesize_web_clues_for_classifier"):
        try:
            raw_distilled = str(
                bridge.synthesize_web_clues_for_classifier(
                    top_candidates=top_candidates,
                    visual_attributes=visual_attrs,
                    user_query=clue_text,
                    snippets=[s.to_dict() for s in snippets],
                )
                or ""
            ).strip()
            gemma_synthesized = True
        except Exception as exc:
            errors.append(f"Gemma synthesis error: {exc}")

    distilled_clue = sanitize_distilled_clue(raw_distilled)
    if not distilled_clue and not gemma_synthesized:
        distilled_clue = sanitize_distilled_clue(
            deterministic_fallback_clue(top_candidates, visual_attrs, snippets)
        )

    report = BlindWebResearchReport(
        triggered=True,
        reason=effective_reason,
        queries=query_tuple,
        snippets=snip_tuple,
        distilled_clue=distilled_clue,
        search_backend_used=", ".join(backend_names) if backend_names else "web",
        error="; ".join(errors),
    )
    yield WebSearchProgress(
        stage="done",
        message="✅ Investigación web completada.",
        queries=query_tuple,
        snippets=snip_tuple,
        report=report,
    )


def run_blind_web_research(
    pred: Mapping[str, Any],
    bridge: Any | None = None,
    *,
    user_query: str = "",
    translated_text: str = "",
    force: bool = False,
    opener: Callable[..., Any] | None = None,
    max_queries: int = 3,
    max_results_per_query: int = 3,
) -> BlindWebResearchReport:
    """Run blind (text-only) Gemma query formulation -> web search -> clue distillation."""
    final_report: BlindWebResearchReport | None = None
    for event in iter_blind_web_research(
        pred,
        bridge=bridge,
        user_query=user_query,
        translated_text=translated_text,
        force=force,
        opener=opener,
        max_queries=max_queries,
        max_results_per_query=max_results_per_query,
    ):
        if event.report is not None:
            final_report = event.report
    if final_report is None:
        return BlindWebResearchReport(
            triggered=False,
            reason="Sin resultados",
            queries=(),
            snippets=(),
            distilled_clue="",
            search_backend_used="none",
        )
    return final_report


def build_enriched_classifier_text(
    translated_text: str,
    user_query: str,
    distilled_clue: str,
    *,
    max_chars: int = 360,
) -> str:
    """Merge user/translated text and distilled blind web clue cleanly without duplicating phrases."""
    parts: list[str] = []
    seen_lower: set[str] = set()
    for raw in (translated_text or user_query, distilled_clue):
        clean = _WS_RE.sub(" ", str(raw or "")).strip(" ;,.")
        if not clean:
            continue
        low = clean.lower()
        if low in seen_lower:
            continue
        seen_lower.add(low)
        parts.append(clean)
    merged = "; ".join(parts)
    if len(merged) > max_chars:
        merged = merged[: max_chars - 3].rstrip() + "..."
    return merged


def _safe_markdown_link(title: str, url: str) -> str:
    safe_title = (
        str(title or "")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace("\r", " ")
        .replace("\n", " ")
        .strip()
        or "Fuente"
    )
    raw_url = str(url or "").strip()
    if raw_url:
        parsed = urllib.parse.urlparse(raw_url)
        if parsed.scheme.lower() in {"http", "https"} and parsed.netloc:
            safe_url = (
                raw_url.replace(" ", "%20")
                .replace("(", "%28")
                .replace(")", "%29")
                .replace("[", "%5B")
                .replace("]", "%5D")
            )
            return f"[{safe_title}]({safe_url})"
    return f"**{safe_title}**"


def format_live_web_progress_markdown(event: WebSearchProgress) -> str:
    """Render live streaming status, Gemma step indicator, and discovered web URLs in Gradio."""
    lines = [
        "### 🌐 Investigación Web Ciega en Vivo (Gemma 4 → Web → Modelo Comidas)",
        f"- **Estado actual:** {event.message}",
    ]
    if event.queries:
        lines.append("- **Consultas:** " + " · ".join(f"`{q}`" for q in event.queries))
    if event.snippets:
        lines.append(f"\n**Páginas consultadas hasta ahora ({len(event.snippets)}):**")
        for snip in event.snippets[-6:]:
            title_link = _safe_markdown_link(snip.title, snip.url)
            src_label = ENGINE_LABELS_ES.get(snip.source, snip.source)
            lines.append(f"- {title_link} *({src_label})*")
    return "\n".join(lines)


def format_web_research_markdown(report: BlindWebResearchReport | None) -> str:
    """Render concise Spanish status card for blind Gemma web research in Gradio."""
    if report is None:
        return "### 🌐 Investigación Web Ciega (Gemma 4)\n_Actívala para que Gemma consulte fuentes culinarias sin ver la imagen cuando el modelo tenga dudas._"
    if not report.triggered:
        return (
            f"### 🌐 Investigación Web Ciega\n"
            f"- **Estado:** No necesaria ({report.reason}).\n"
            f"- Usa el botón **«🌐 Investigar en Google/Web (sin ver imagen)»** si igual querés contrastar el resultado."
        )

    lines = [
        "### 🌐 Investigación Web Ciega (Gemma 4 → Web → Modelo Comidas)",
        f"- **Motivo:** {report.reason}",
        f"- **Modo privado:** Gemma formuló las búsquedas **sin ver la imagen** usando solo candidatos Top-3, atributos ConvNeXt y tu texto.",
    ]
    if report.queries:
        lines.append("- **Consultas generadas:** " + " · ".join(f"`{q}`" for q in report.queries))
    if report.search_backend_used and report.search_backend_used != "none":
        lines.append(f"- **Fuentes consultadas:** `{report.search_backend_used}` ({len(report.snippets)} páginas)")
    if report.distilled_clue:
        lines.append(f"- **Pista culinaria destilada al clasificador:** `{report.distilled_clue}`")
    if report.impact_summary:
        badge = "✅ **Pistas web aplicadas**" if report.accepted else "🛡️ **Predicción original protegida**"
        lines.append(f"- **Impacto en la predicción:** {badge} — {report.impact_summary}")
    if report.snippets:
        lines.append("\n**Páginas consultadas:**")
        for snip in report.snippets[:6]:
            title_link = _safe_markdown_link(snip.title, snip.url)
            src_label = ENGINE_LABELS_ES.get(snip.source, snip.source)
            lines.append(f"- {title_link} *({src_label})*: {snip.snippet[:180]}")
    if report.error:
        lines.append(f"\n> ⚠️ Aviso: {report.error}")

    return "\n".join(lines)

from __future__ import annotations

import base64
import http.client
import io
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from PIL import Image, ImageOps

from src.disambiguation import (
    analyze_prediction_ambiguity,
    format_culinary_reference_notes,
    format_gemma_disambiguation_guidance,
)
from src.labels import UPMC_FOOD101_LABELS
from src.plate_composition import format_gemma_composition_guidance
from src.visual_attributes import VISUAL_ATTRIBUTE_LABELS_ES

_THOUGHT_BLOCK_RE = re.compile(r"<\|channel>thought.*?<channel\|>", flags=re.DOTALL)
_DETAILS_THOUGHT_RE = re.compile(
    r"<details><summary>Razonamiento de Gemma 4</summary>.*?</details>",
    flags=re.DOTALL,
)
_DEFAULT_NUM_CTX = 4096


@dataclass
class OllamaStatus:
    """Health status of the local Ollama daemon and configured model."""

    reachable: bool
    model_available: bool
    installed_models: list[str]
    message: str


def strip_thought_blocks(text: str) -> str:
    """Remove Gemma 4 thought channel delimiters if emitted by the runtime."""
    cleaned = _THOUGHT_BLOCK_RE.sub("", str(text))
    cleaned = _DETAILS_THOUGHT_RE.sub("", cleaned)
    return cleaned.strip()


def encode_image_b64(image: Image.Image, max_side: int = 768) -> str:
    """Convert PIL image to EXIF-corrected RGB JPEG base64 bounded to max_side."""
    try:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
    except Exception:
        rgb = image.convert("RGB")
    w, h = rgb.size
    longest = max(w, h)
    if longest > max_side > 0:
        scale = float(max_side) / float(longest)
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _read_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _format_topk_line(pairs: list[tuple[str, float]] | None) -> str:
    if not pairs:
        return "N/A"
    return ", ".join(f"{name} ({prob * 100:.1f}%)" for name, prob in pairs)


def _extract_history_text(content: Any) -> str:
    if isinstance(content, str):
        return strip_thought_blocks(content)
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return strip_thought_blocks(" ".join(parts))
    return strip_thought_blocks(str(content or ""))


_ES_EN_LITERAL_TOKENS: tuple[tuple[str, str], ...] = (
    ("papas fritas", "french fries"),
    ("patatas fritas", "french fries"),
    ("papas al horno", "oven roasted baked potato wedges"),
    ("patatas al horno", "oven roasted baked potato wedges"),
    ("batatas fritas", "crispy sweet potato fries"),
    ("boniato frito", "crispy sweet potato fries"),
    ("polenta argentina", "Argentine polenta cornmeal with beef bolognese tuco"),
    ("polenta", "creamy cornmeal polenta with tomato meat sauce and cheese"),
    ("canelones", "baked stuffed pasta cannelloni tubes"),
    ("sorrentinos", "round stuffed pasta sorrentinos"),
    ("fettuccine alfredo", "fettuccine alfredo butter parmesan pasta"),
    ("penne arrabbiata", "penne arrabbiata spicy garlic tomato pasta"),
    ("spaghetti al pesto", "spaghetti basil pesto pasta"),
    ("pesto", "green basil pesto sauce"),
    ("tortellini", "ring-shaped stuffed pasta tortellini"),
    ("tagliatelle", "ribbon pasta tagliatelle"),
    ("chocotorta", "Argentine chocotorta chocolate cookie dulce de leche cake"),
    ("lemon pie", "lemon meringue pie tart"),
    ("pasta frola", "Argentine pasta frola quince lattice tart"),
    ("pastafrola", "Argentine pasta frola quince lattice tart"),
    ("torta rogel", "Argentine torta rogel crispy pastry dulce de leche meringue"),
    ("selva negra", "Black Forest chocolate cherry whipped cream cake"),
    ("tres leches", "tres leches sponge milk cake whipped cream"),
    ("manzana", "fresh apple"),
    ("banana", "fresh yellow banana"),
    ("platano", "fresh yellow banana"),
    ("plátano", "fresh yellow banana"),
    ("naranja", "fresh orange citrus fruit"),
    ("frutilla", "fresh red strawberries"),
    ("fresa", "fresh red strawberries"),
    ("uvas", "fresh grape cluster"),
    ("sandia", "fresh red watermelon"),
    ("sandía", "fresh red watermelon"),
    ("anana", "fresh golden pineapple"),
    ("ananá", "fresh golden pineapple"),
    ("pina", "fresh golden pineapple"),
    ("piña", "fresh golden pineapple"),
    ("mango", "fresh ripe mango"),
    ("pitaya", "fresh dragon fruit pitaya"),
    ("fruta del dragon", "fresh dragon fruit pitaya"),
    ("fruta del dragón", "fresh dragon fruit pitaya"),
    ("comida rapida", "fast food"),
    ("comida rápida", "fast food"),
    ("carne picada", "ground beef"),
    ("carne molida", "ground beef"),
    ("carne", "meat beef"),
    ("pollo", "chicken"),
    ("pescado", "fish"),
    ("cerdo", "pork"),
    ("pan rallado", "breadcrumbs"),
    ("pan", "bread bun"),
    ("queso", "cheese"),
    ("tomate", "tomato"),
    ("salsa", "sauce"),
    ("cebolla", "onion"),
    ("huevo", "egg"),
    ("palta", "avocado"),
    ("aguacate", "avocado"),
    ("jamon", "ham"),
    ("jamón", "ham"),
    ("lechuga", "lettuce"),
    ("fideos", "pasta noodles"),
    ("lentejas", "lentils"),
    ("mondongo", "beef tripe"),
    ("guiso", "stew"),
    ("arroz", "rice"),
    ("ensalada", "salad"),
    ("chocolate", "chocolate"),
    ("helado", "ice cream"),
)

_HALLUCINATED_DISH_GUARDS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (
        ("milanesa", "cutlet", "cotoletta", "escalope", "schnitzel", "breaded"),
        ("milanesa", "napolitana", "empanad", "rebozad", "escalope", "schnitzel", "breaded", "cutlet", "suprema"),
    ),
    (
        ("fish and chips", "beer-battered", "cod fish", "tartar sauce"),
        ("fish", "pescado", "merluza", "bacalao", "chips", "tartar"),
    ),
    (
        ("shepherd's pie", "shepherd pie", "cottage pie"),
        ("shepherd", "pastel de papa", "pastel de carne", "cottage pie"),
    ),
    (
        ("poutine", "cheese curds", "brown gravy"),
        ("poutine", "gravy", "curd", "requesón", "cuajada"),
    ),
    (
        ("feijoada",),
        ("feijoada", "poroto", "frijol", "black bean", "feijao", "feijão"),
    ),
    (
        ("guiso de mondongo", "beef tripe", "honeycomb tripe"),
        ("mondongo", "callos", "tripe", "menudo"),
    ),
    (
        ("guiso de lentejas", "lentil stew"),
        ("lenteja", "lentil"),
    ),
    (
        ("guiso de fideos", "macaroni stew"),
        ("fideo", "macaroni", "pasta", "tallarin", "moñito"),
    ),
    (
        ("tortilla de patatas",),
        ("tortilla", "patata", "papa", "espanol", "español"),
    ),
    (
        ("polenta",),
        ("polenta", "harina de maiz", "harina de maíz", "sémola", "semola", "cornmeal"),
    ),
    (
        ("canelones", "cannelloni"),
        ("canelones", "canelon", "cannelloni", "tubos de pasta"),
    ),
    (
        ("sorrentinos",),
        ("sorrentino",),
    ),
    (
        ("chocotorta",),
        ("chocotorta", "chocolinas"),
    ),
    (
        ("pasta frola", "pastafrola"),
        ("pasta frola", "pastafrola", "membrillo", "batata"),
    ),
    (
        ("dragon fruit", "pitaya"),
        ("dragon fruit", "pitaya", "fruta del dragon", "fruta del dragón"),
    ),
)

_NEGATION_CLAUSE_RE = re.compile(
    r"(?:^|,\s*|\s+)\b(?:no|not|without|unlike|instead of|never)\b[^,.;]*",
    flags=re.IGNORECASE,
)


def _literal_fallback_english(raw_user_text: str) -> str:
    """Build a literal non-hallucinated English fallback when the LLM invents an unmentioned dish."""
    low = str(raw_user_text or "").strip().lower()
    if not low:
        return ""
    matched: list[str] = []
    covered = low
    for es_tok, en_tok in _ES_EN_LITERAL_TOKENS:
        pat = re.compile(rf"(?<!\w){re.escape(es_tok)}(?!\w)")
        if pat.search(covered):
            if en_tok not in matched:
                matched.append(en_tok)
            covered = pat.sub(" ", covered)
    if matched:
        return ", ".join(matched)
    return " ".join(str(raw_user_text).split())[:120]


def _sanitize_extracted_query(extracted: str, raw_user_text: str) -> str:
    """Strip negation boilerplate and catch invented dishes absent from raw user text."""
    text = str(extracted or "").strip(" \t\n\r\"'`.,")
    if not text or text.upper() == "NONE":
        return ""

    text = _NEGATION_CLAUSE_RE.sub("", text)
    text = re.sub(r"\s{2,}", " ", text).strip(" \t\n\r\"'`.,;")
    if not text:
        return _literal_fallback_english(raw_user_text)

    raw_low = str(raw_user_text or "").lower()
    ext_low = text.lower()
    for out_markers, src_markers in _HALLUCINATED_DISH_GUARDS:
        if any(m in ext_low for m in out_markers) and not any(s in raw_low for s in src_markers):
            return _literal_fallback_english(raw_user_text)

    return text


class OllamaGemmaBridge:
    """Stdlib HTTP client for blind query translation, grounded explanation, and ASR via Ollama."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "gemma4:e4b",
        keep_alive: str | int = "2m",
        timeout_sec: float = 120.0,
    ) -> None:
        cleaned_url = str(base_url).strip().rstrip("/")
        parsed = urllib.parse.urlparse(cleaned_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"URL de Ollama inválida (solo http/https): {base_url!r}")
        self.base_url = cleaned_url
        self.model = model
        self.keep_alive = keep_alive
        self.timeout_sec = float(timeout_sec)

    def _post_json(self, path: str, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        effective_timeout = self.timeout_sec if timeout is None else float(timeout)
        with urllib.request.urlopen(req, timeout=effective_timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def check_health(self, timeout_sec: float = 1.5) -> OllamaStatus:
        """Check whether local Ollama daemon is up and has the configured model."""
        req = urllib.request.Request(f"{self.base_url}/api/tags", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
        ) as exc:
            return OllamaStatus(
                reachable=False,
                model_available=False,
                installed_models=[],
                message=f"Ollama no detectado en {self.base_url} ({exc}). Modo clasificador puro activo.",
            )

        models = [str(m.get("name", "")) for m in (data.get("models") or []) if m.get("name")]
        target = self.model.lower()
        found = any(m.lower() == target or m.lower().startswith(f"{target}:") for m in models)
        if found:
            msg = f"Ollama conectado — modelo '{self.model}' disponible."
        else:
            msg = (
                f"Ollama conectado, pero no se encontró '{self.model}'. "
                f"Modelos instalados: {', '.join(models) if models else 'ninguno'}."
            )
        return OllamaStatus(
            reachable=True,
            model_available=found,
            installed_models=models,
            message=msg,
        )

    def extract_food_query(
        self,
        spanish_text: str,
        *,
        keep_alive: str | int | None = None,
    ) -> str:
        """Translate/distill explicit culinary clues from user text into English WITHOUT seeing any image."""
        raw = str(spanish_text or "").strip()
        if not raw:
            return ""

        system_prompt = (
            "You are a faithful text-only culinary translator for a multimodal food classifier covering UPMC Food-101 "
            "and Argentine, Chilean, Brazilian, and Spanish regional dishes. "
            "Translate ONLY the dish names, ingredients, and cooking attributes the user explicitly wrote into one concise "
            "English phrase (up to 30 words). NEVER guess, substitute, or invent any dish name that the user did not mention "
            "(for example, never turn generic meat/bread/cheese ingredients into milanesa, shepherd's pie, empanadas, "
            "completo, feijoada, poutine, or tortilla de patatas unless the user actually named them or their specific defining cues). "
            "Preserve positive ingredients and authentic terms literally: 'papas fritas' -> 'french fries' (add 'gravy and cheese curds' ONLY if mentioned -> 'poutine'); "
            "'hot dog'/'pancho' vs 'completo' (only when palta/avocado+tomato+mayo are mentioned); "
            "'milanesa a la napolitana' vs plain 'milanesa' vs combined dishes like 'milanesa con papas fritas' (keep each mentioned dish cleanly, e.g. 'milanesa with french fries'). "
            "NEVER emit negative phrases like 'not ...', 'no ...', or 'without ...' because negative class names confuse the text encoder. "
            "Remove greetings and questions. If the user gave NO food names or ingredients at all, reply with the exact token NONE."
        )
        cleaned = self._blind_text_chat(
            system_prompt,
            raw,
            temperature=0.1,
            keep_alive=keep_alive,
        ).strip(" \t\n\r\"'`.,")
        if not cleaned or cleaned.upper() == "NONE":
            return ""
        return _sanitize_extracted_query(cleaned, raw)

    def _blind_text_chat(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.1,
        keep_alive: str | int | None = None,
    ) -> str:
        """Execute a strictly blind (no-image) single-turn text chat against Ollama."""
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive if keep_alive is None else keep_alive,
            "options": {
                "temperature": float(temperature),
                "top_p": 0.9,
                "num_ctx": _DEFAULT_NUM_CTX,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        data = self._post_json("/api/chat", payload)
        return strip_thought_blocks(((data.get("message") or {}).get("content") or ""))

    def stream_food_explanation(
        self,
        image: Image.Image | None,
        user_query: str,
        history: list[dict[str, Any]] | None,
        prediction: Any,
        translated_text: str,
        think: bool = False,
        num_classes: int | None = None,
        available_labels: tuple[str, ...] | list[str] | None = None,
        keep_alive: str | int | None = None,
    ) -> Iterator[str]:
        """Stream a Spanish explanation grounded in exp5_gmu_fusion audit metrics and optional image."""
        top5 = _read_field(prediction, "top5", []) or []
        vis_top3 = _read_field(prediction, "vision_top3", []) or []
        txt_top3 = _read_field(prediction, "text_top3", []) or []
        gate_txt = float(_read_field(prediction, "gate_text_pct", 0.0))
        gate_vis = float(_read_field(prediction, "gate_vision_pct", 100.0 - gate_txt))
        plate_composition = _read_field(prediction, "plate_composition", None)
        region_predictions = _read_field(prediction, "region_predictions", None)
        visual_attributes = _read_field(prediction, "visual_attributes", []) or []

        top1_conf = float(top5[0][1]) * 100.0 if top5 else 0.0
        total_cls_raw = num_classes if num_classes is not None else _read_field(prediction, "num_classes", None)
        total_cls = int(total_cls_raw) if total_cls_raw else 101
        if total_cls > 101:
            classes_desc = f"{total_cls} platos (101 de UPMC Food-101 + {total_cls - 101} clases regionales/nuevas)"
            outside_desc = f"fuera de las {total_cls} clases"
        else:
            classes_desc = "101 platos de UPMC Food-101"
            outside_desc = "fuera de las 101 clases"

        resolved_labels = available_labels or _read_field(prediction, "label_names", None)
        if resolved_labels is None and total_cls <= len(UPMC_FOOD101_LABELS):
            resolved_labels = UPMC_FOOD101_LABELS
        ambiguity = analyze_prediction_ambiguity(
            top5=top5,
            vision_top3=vis_top3,
            text_top3=txt_top3,
            text_present=bool(str(translated_text or "").strip()),
            available_labels=resolved_labels,
            region_predictions=region_predictions,
        )
        disambig_block = format_gemma_disambiguation_guidance(ambiguity)
        comp_block = format_gemma_composition_guidance(plate_composition)
        candidate_slugs = [lbl for lbl, _ in top5[:3]]
        if isinstance(plate_composition, dict):
            candidate_slugs.extend(plate_composition.get("composed_slugs") or [])
        culinary_ref = format_culinary_reference_notes(candidate_slugs, available_labels=resolved_labels)

        attr_summary = (
            ", ".join(
                f"{VISUAL_ATTRIBUTE_LABELS_ES.get(slug, slug)} ({float(prob) * 100:.0f}%)"
                for slug, prob in visual_attributes
            )
            if visual_attributes
            else ""
        )
        attr_line = f"- Atributos visuales detectados: {attr_summary}\n" if attr_summary else ""

        extra_sections: list[str] = []
        if comp_block:
            extra_sections.append(comp_block)
        if disambig_block:
            extra_sections.append(disambig_block)
        if culinary_ref:
            extra_sections.append(culinary_ref)
        extra_block = ("\n" + "\n\n".join(extra_sections) + "\n") if extra_sections else ""

        extra_instructions: list[str] = []
        step_num = 4
        if comp_block:
            extra_instructions.append(
                f"{step_num}. Como el detector espacial detectó un plato combinado (`A + B`, `A + B + C` o `A + B + C + D`), "
                "presenta la respuesta combinando todos los platos reales detectados de la base de datos (por ejemplo "
                "`Milanesa + Papas fritas + Ensalada César` o `Hamburguesa + Papas fritas`), sin tratarlos como una única clase especial nueva."
            )
            step_num += 1
        if disambig_block:
            extra_instructions.append(
                f"{step_num}. Verifica directamente en la imagen los ingredientes clave listados arriba y explica "
                "con claridad cuál de los dos platos parecidos corresponde."
            )
            step_num += 1
        extra_instr_text = ("\n" + "\n".join(extra_instructions)) if extra_instructions else ""

        low_conf_note = (
            "AVISO: La confianza Top-1 es baja (< 60%); analiza con honestidad si ves otro plato o ambigüedad visual."
            if top1_conf < 60.0
            else "Confianza Top-1 >= 60%."
        )
        system_prompt = (
            "Eres un asistente culinario y compañero de laboratorio de IA que responde en español claro y didáctico.\n"
            f"El usuario está probando su propio clasificador multimodal (exp5_gmu_fusion, {classes_desc}).\n"
            "Resultados reales del clasificador del usuario:\n"
            f"- Top-5 fusión GMU: {_format_topk_line(top5)}\n"
            f"- Solo Visión (exp1): {_format_topk_line(vis_top3)}\n"
            f"- Solo Texto (exp2): {_format_topk_line(txt_top3)}\n"
            f"{attr_line}"
            f"- Texto inglés enviado al modelo: {translated_text or '(vacío — solo imagen)'}\n"
            f"- Compuerta GMU: Visión {gate_vis:.1f}% vs. Texto {gate_txt:.1f}%\n"
            f"- {low_conf_note}"
            f"{extra_block}\n\n"
            "Instrucciones:\n"
            "1. Responde la consulta del usuario en español (qué plato es, ingredientes habituales o dudas culinarias).\n"
            "2. Comenta brevemente cómo coincidieron o discreparon Visión y Texto en exp5_gmu_fusion.\n"
            f"3. Si la foto muestra claramente otro plato {outside_desc}, un plato combinado A + B (+ C + D), o el modelo se equivocó, dilo con honestidad para ayudarle a mejorar."
            f"{extra_instr_text}"
        )

        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        for turn in history or []:
            role = str(turn.get("role", "user"))
            if role not in {"user", "assistant"}:
                continue
            txt = _extract_history_text(turn.get("content", ""))
            if txt:
                messages.append({"role": role, "content": txt})

        prompt_text = str(user_query or "").strip() or "Explica qué plato parece ser según la imagen y el veredicto del clasificador."
        user_msg: dict[str, Any] = {"role": "user", "content": prompt_text}
        if image is not None:
            user_msg["images"] = [encode_image_b64(image)]
        messages.append(user_msg)

        payload = {
            "model": self.model,
            "stream": True,
            "think": bool(think),
            "keep_alive": self.keep_alive if keep_alive is None else keep_alive,
            "options": {
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 64,
                "num_ctx": _DEFAULT_NUM_CTX,
            },
            "messages": messages,
        }

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        acc_text = ""
        acc_thought = ""
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise RuntimeError(str(chunk["error"]))
                msg = chunk.get("message") or {}
                delta_thought = str(msg.get("thinking", "") or "")
                delta_text = str(msg.get("content", "") or "")
                if delta_thought:
                    acc_thought += delta_thought
                if delta_text:
                    acc_text += delta_text

                visible = strip_thought_blocks(acc_text)
                if think and acc_thought.strip():
                    yield f"<details><summary>Razonamiento de Gemma 4</summary>\n\n{acc_thought.strip()}\n\n</details>\n\n{visible}"
                elif visible:
                    yield visible

        if not acc_text and not acc_thought:
            yield ""

    def unload_model(self) -> bool:
        """Ask Ollama to unload the model immediately from RAM/VRAM."""
        payload = {
            "model": self.model,
            "messages": [],
            "keep_alive": 0,
        }
        try:
            self._post_json("/api/chat", payload, timeout=10.0)
            return True
        except (
            urllib.error.URLError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
        ):
            return False

    def plan_web_search_queries(
        self,
        top_candidates: Sequence[tuple[str, float]],
        visual_attributes: Sequence[tuple[str, float]],
        user_query: str = "",
        *,
        max_queries: int = 3,
        keep_alive: str | int | None = None,
    ) -> list[str]:
        """Generate 1-3 concise culinary web search queries strictly WITHOUT seeing the image."""
        if not top_candidates:
            return []

        cand_summary = ", ".join(f"{slug} ({float(prob) * 100:.1f}%)" for slug, prob in top_candidates[:3])
        attr_summary = ", ".join(
            f"{VISUAL_ATTRIBUTE_LABELS_ES.get(slug, slug)} ({slug})"
            for slug, prob in (visual_attributes or ())[:5]
            if float(prob) >= 0.30
        )
        system_prompt = (
            "You are a strictly blind culinary research assistant. You NEVER see images. "
            "Given candidate dish labels from a visual food classifier, detected visual texture/sauce cues, "
            "and optional user notes, output 1 to 3 concise Google search queries (one per line) to verify "
            "authentic ingredients and regional names. "
            "Rules:\n"
            "- Output ONLY plain search queries, one per line, max 7 words per line.\n"
            "- No bullets, no numbering, no 'vs' comparisons, no explanations.\n"
            "- If the user wrote specific food words or regional terms, prioritize queries about those exact terms first.\n"
            "- Otherwise search authentic culinary recipes/Wikipedia entries matching the top candidate and visual attributes."
        )
        user_prompt = (
            f"Candidate dishes: {cand_summary}\n"
            f"Visual attributes detected by ConvNeXt: {attr_summary or 'none'}\n"
            f"User note: {str(user_query or '').strip() or 'none'}"
        )
        raw_reply = self._blind_text_chat(
            system_prompt,
            user_prompt,
            temperature=0.2,
            keep_alive=keep_alive,
        )
        queries: list[str] = []
        seen: set[str] = set()
        for line in raw_reply.splitlines():
            clean = re.sub(r"^\s*(?:[-*•]+|\d+[.)\]])\s*", "", line).strip(" \t\r\n\"'`.,;")
            key = clean.lower()
            if not clean or clean.upper() == "NONE" or key in seen:
                continue
            seen.add(key)
            queries.append(clean[:80])
            if len(queries) >= max(1, int(max_queries)):
                break
        return queries

    def synthesize_web_clues_for_classifier(
        self,
        top_candidates: Sequence[tuple[str, float]],
        visual_attributes: Sequence[tuple[str, float]],
        user_query: str,
        snippets: Sequence[Mapping[str, str]],
        *,
        keep_alive: str | int | None = None,
    ) -> str:
        """Distill retrieved culinary web snippets into concise English text cues WITHOUT seeing images."""
        if not snippets:
            return ""

        cand_summary = ", ".join(f"{slug} ({float(prob) * 100:.1f}%)" for slug, prob in top_candidates[:3])
        attr_summary = ", ".join(
            f"{slug} ({float(prob) * 100:.0f}%)" for slug, prob in (visual_attributes or ())[:6] if float(prob) >= 0.30
        )
        snippet_lines = []
        for idx, snip in enumerate(snippets[:6], start=1):
            title = str(snip.get("title", "")).strip()
            body = str(snip.get("snippet", "")).strip()
            src = str(snip.get("source", "")).strip()
            if title or body:
                snippet_lines.append(f"[{idx} | {src}] {title}: {body[:260]}")

        if not snippet_lines:
            return ""

        system_prompt = (
            "You are a strict blind culinary fact synthesizer. You NEVER see the image. "
            "Read the web search snippets and extract ONLY confirmed positive culinary ingredients, cooking methods, "
            "and regional synonyms that agree with the vision attributes and user text clue (if present). "
            "STRICT RULES:\n"
            "- Output ONE short English phrase (max 22 words), plain text only, no quotes or markdown.\n"
            "- NEVER use 'vs', 'versus', 'not', 'no', 'without', or 'unlike'.\n"
            "- NEVER mention competing dish names or copy irrelevant news/dish titles unless clearly confirmed by the user text or visual attributes.\n"
            "- If the snippets are news chatter, noisy, or do not clearly clarify the dish, output exact token NONE."
        )
        user_prompt = (
            f"Candidate dishes: {cand_summary}\n"
            f"Vision-detected attributes: {attr_summary or 'none'}\n"
            f"User text clue: {str(user_query or '').strip() or 'none'}\n\n"
            "Web snippets:\n" + "\n".join(snippet_lines)
        )
        raw_reply = self._blind_text_chat(
            system_prompt,
            user_prompt,
            temperature=0.1,
            keep_alive=keep_alive,
        )
        cleaned = " ".join(raw_reply.split()).strip(" \t\r\n\"'`.,")
        if not cleaned or cleaned.upper() == "NONE":
            return ""
        words = cleaned.split()
        if len(words) > 55:
            cleaned = " ".join(words[:55])
        return cleaned

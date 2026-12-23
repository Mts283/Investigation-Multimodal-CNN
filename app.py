from __future__ import annotations

import argparse
import contextlib
import json
import os
import sqlite3
import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image

from src.config import PROJECT_ROOT
from src.disambiguation import (
    EXTRA_CLASS_INGREDIENT_PROFILES,
    analyze_prediction_ambiguity,
    build_disambiguation_query,
    serialize_ambiguity_report,
)
from src.feedback_db import DEFAULT_DB_FILENAME, parse_companion_labels
from src.feedback_store import format_feedback_counter, save_feedback
from src.gemma_bridge import OllamaGemmaBridge
from src.inference import (
    LoadedModelBundle,
    PredictionResult,
    RunCandidate,
    _is_gmu_checkpoint,
    _peek_checkpoint_payload,
    discover_model_runs,
    load_gmu_bundle,
    predict_food,
    unload_bundle,
)
from src.labels import UPMC_FOOD101_LABELS, normalize_label_slug
from src.plate_composition import format_dish_name_es
from src.visual_attributes import VISUAL_ATTRIBUTE_LABELS_ES
from src.web_research import (
    BlindWebResearchReport,
    build_enriched_classifier_text,
    format_live_web_progress_markdown,
    format_web_research_markdown,
    iter_blind_web_research,
    should_accept_web_refinement,
    should_trigger_web_research,
)

APP_CSS = """
.status-banner {
    padding: 12px 16px;
    border-radius: 12px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary);
    margin-bottom: 10px;
}
.hero-verdict-card {
    padding: 14px 18px;
    border-radius: 14px;
    border: 1px solid var(--border-color-accent, var(--border-color-primary));
    background: linear-gradient(135deg, var(--background-fill-secondary), var(--background-fill-primary));
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
    margin-bottom: 10px;
}
.web-research-card {
    padding: 10px 14px;
    border-radius: 10px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary);
}
.dataset-card {
    padding: 12px 16px;
    border-radius: 12px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary);
    overflow-x: auto;
}
.dataset-card table td:last-child,
.dataset-card table th:last-child {
    white-space: nowrap;
}
.ckpt-dropdown input,
.ckpt-dropdown .wrap-inner {
    padding-right: 2.25rem !important;
    text-overflow: ellipsis;
}
.gate-bar-wrap {
    width: 100%;
    height: 14px;
    border-radius: 999px;
    overflow: hidden;
    display: flex;
    background: #e5e7eb;
    margin: 6px 0 10px 0;
}
.gate-bar-vision { background: #2563eb; height: 100%; }
.gate-bar-text { background: #16a34a; height: 100%; }
.disambig-box {
    padding: 12px 14px;
    border-radius: 12px;
    border: 1px solid var(--border-color-primary);
    background: var(--background-fill-secondary);
    margin: 6px 0 10px 0;
}
"""

DEFAULT_RUNS_DIR = PROJECT_ROOT / "runs"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_FEEDBACK_DIR = PROJECT_ROOT / "data" / "real_world_feedback"
DEFAULT_ACTIVE_CKPT_FILE = PROJECT_ROOT / "data" / "active_checkpoint.json"


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except (OSError, ValueError):
        return False


def _default_active_ckpt_path() -> Path:
    return (PROJECT_ROOT / "data" / "active_checkpoint.json").resolve()


def _should_persist_active_pref(pref_path: Path, ckpt_path: Path, runs_dir: Path | None = None) -> bool:
    """Avoid writing tmp_path checkpoints to the workspace's default active_checkpoint.json during tests."""
    if pref_path.resolve() != _default_active_ckpt_path():
        return True
    if _is_within(ckpt_path, PROJECT_ROOT):
        return True
    return runs_dir is not None and _is_within(runs_dir, PROJECT_ROOT)


def load_active_checkpoint_pref(pref_path: Path) -> Path | None:
    """Load the user-pinned GMU checkpoint path from JSON if it still exists on disk."""
    try:
        if not pref_path.is_file():
            return None
        payload = json.loads(pref_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            return None
        raw = payload.get("fusion_ckpt_path")
        if not isinstance(raw, str) or not raw.strip():
            return None
        candidate = Path(raw.strip())
        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate
        resolved = candidate.resolve()
        return resolved if resolved.is_file() else None
    except (OSError, ValueError, UnicodeDecodeError, json.JSONDecodeError):
        return None


def save_active_checkpoint_pref(pref_path: Path, ckpt_path: Path) -> None:
    """Persist the user-pinned GMU checkpoint path to JSON."""
    resolved = Path(ckpt_path).resolve()
    try:
        stored = resolved.relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        stored = resolved.as_posix()
    pref_path.parent.mkdir(parents=True, exist_ok=True)
    pref_path.write_text(
        json.dumps({"fusion_ckpt_path": stored}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


class ModelManager:
    """Thread-safe holder for the active LoadedModelBundle (never placed in gr.State)."""

    def __init__(
        self,
        initial_bundle: LoadedModelBundle | None = None,
        active_ckpt_path: Path | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._bundle = initial_bundle
        self._active_ckpt_path: Path | None = Path(active_ckpt_path) if active_ckpt_path is not None else None

    def get(self) -> LoadedModelBundle | None:
        with self._lock:
            return self._bundle

    def get_active_ckpt_path(self) -> Path | None:
        with self._lock:
            return self._active_ckpt_path

    def predict(
        self,
        image: Image.Image,
        text: str = "",
        force_drop_text: bool = False,
    ) -> PredictionResult:
        with self._lock:
            if self._bundle is None:
                raise RuntimeError("No hay ningún checkpoint GMU cargado actualmente.")
            return predict_food(self._bundle, image=image, text=text, force_drop_text=force_drop_text)

    def swap(
        self,
        fusion_ckpt_path: Path,
        device: str = "auto",
        vision_ckpt_path: Path | None = None,
        text_ckpt_path: Path | None = None,
        runs_dir: Path | None = None,
    ) -> LoadedModelBundle:
        fus_p = Path(fusion_ckpt_path)
        if not fus_p.is_file():
            raise FileNotFoundError(f"No existe el checkpoint GMU: {fus_p}")
        if vision_ckpt_path is not None and not Path(vision_ckpt_path).is_file():
            raise FileNotFoundError(f"No existe el checkpoint de visión: {vision_ckpt_path}")
        if text_ckpt_path is not None and not Path(text_ckpt_path).is_file():
            raise FileNotFoundError(f"No existe el checkpoint de texto: {text_ckpt_path}")
        if not _is_gmu_checkpoint(_peek_checkpoint_payload(fus_p)):
            raise ValueError(f"El checkpoint '{fus_p}' no corresponde a un modelo GMU (exp5_gmu_fusion).")

        with self._lock:
            old_bundle = self._bundle
            self._bundle = None
            self._active_ckpt_path = None
            unload_bundle(old_bundle)
            new_bundle = load_gmu_bundle(
                fusion_ckpt_path=fus_p,
                device=device,
                vision_ckpt_path=vision_ckpt_path,
                text_ckpt_path=text_ckpt_path,
                runs_dir=runs_dir,
            )
            self._bundle = new_bundle
            self._active_ckpt_path = fus_p
            return new_bundle


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Local Gradio 6.32.0 app for UPMC Food-101 exp5_gmu_fusion + Ollama Gemma 4"
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--run-dir", type=Path, default=None, help="Optional run folder containing checkpoints/exp5_gmu_fusion.pt")
    parser.add_argument("--ollama-model", type=str, default=os.environ.get("OLLAMA_MODEL", "gemma4:e4b"))
    parser.add_argument("--ollama-url", type=str, default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    parser.add_argument("--keep-alive", type=str, default="2m")
    parser.add_argument(
        "--share",
        action="store_true",
        help="Crea un enlace público temporal de Gradio (*.gradio.live) para compartir la app",
    )
    parser.add_argument(
        "--auth",
        type=str,
        default=None,
        help="Credenciales opcionales usuario:contraseña para proteger la UI al compartir",
    )
    return parser.parse_args(argv)


def _parse_auth_arg(raw_auth: str | None) -> tuple[str, str] | None:
    if raw_auth is None or not str(raw_auth).strip():
        return None
    if ":" not in raw_auth:
        raise SystemExit("Error: --auth debe tener el formato usuario:contraseña (ambos no vacíos).")
    user, password = raw_auth.split(":", 1)
    user = user.strip()
    if not user or not password:
        raise SystemExit("Error: --auth debe tener el formato usuario:contraseña (ambos no vacíos).")
    return (user, password)


def _format_branch(pairs: list[tuple[str, float]], *, empty_label: str = "`N/A`") -> str:
    if not pairs:
        return empty_label
    top = pairs[0]
    alts = ", ".join(f"`{name}` ({p * 100:.1f}%)" for name, p in pairs[1:])
    base = f"**`{top[0]}`** ({top[1] * 100:.1f}%)"
    return f"{base} · alts: {alts}" if alts else base


def format_audit_markdown(
    pred: PredictionResult,
    sent_text: str = "",
    num_classes: int | None = None,
    available_labels: tuple[str, ...] | list[str] | None = None,
) -> str:
    """Render live multimodal audit summary comparing Vision, Text, and GMU gate weights."""
    top1_name, top1_prob = pred.top5[0] if pred.top5 else ("N/A", 0.0)
    top1_pct = top1_prob * 100.0
    total_classes = int(num_classes) if num_classes else 101
    conf_banner = (
        f"\n> ⚠️ **Baja confianza (< 60%):** `{top1_name}` obtuvo {top1_pct:.1f}%. "
        f"Puede ser un plato ambiguo o una comida fuera de las {total_classes} clases.\n"
        if top1_pct < 60.0
        else ""
    )

    plate_comp = getattr(pred, "plate_composition", None)
    composed_slugs: set[str] = set()
    composition_banner = ""
    if isinstance(plate_comp, dict) and plate_comp.get("is_composed"):
        composed_slugs = {str(s) for s in (plate_comp.get("composed_slugs") or []) if str(s).strip()}
        primary = plate_comp.get("primary") or {}
        accomps = plate_comp.get("accompaniments") or []
        slot_tag = " + ".join(chr(ord("A") + idx) for idx in range(1 + len(accomps)))
        acc_lines = "\n".join(
            f"> - **{'Acompañamiento' if acc.get('role') == 'side' else 'Plato adicional'} ({chr(ord('B') + idx)}):** "
            f"{acc.get('display_es', '')} (`{acc.get('slug', '')}` · "
            f"{acc.get('region_es', '')}, {float(acc.get('confidence', 0.0)) * 100:.1f}%)"
            for idx, acc in enumerate(accomps)
        )
        slug_join = " + ".join(plate_comp.get("composed_slugs") or [])
        composition_banner = (
            f"\n> 🍽️ **Plato combinado detectado (`{slot_tag}`):** **{plate_comp.get('display_es', '')}** (`{slug_join}`)\n"
            f"> - **Plato principal (A):** {primary.get('display_es', '')} (`{primary.get('slug', '')}` · "
            f"{primary.get('region_es', 'plato completo')}, {float(primary.get('confidence', 0.0)) * 100:.1f}%)\n"
            f"{acc_lines}\n"
        )

    ambiguity = analyze_prediction_ambiguity(
        top5=pred.top5,
        vision_top3=pred.vision_top3,
        text_top3=pred.text_top3,
        text_present=pred.text_present,
        available_labels=available_labels,
        region_predictions=getattr(pred, "region_predictions", None),
    )
    disambig_banner = ""
    if ambiguity.matched_pair is not None:
        pair = ambiguity.matched_pair
        opt0, opt1 = pair.options
        disambig_banner = (
            f"\n> 🔍 **Platos muy parecidos ({pair.title_es}):** {pair.question_es}\n"
            f"> - **{opt0.button_label_es}:** {opt0.short_cue_es}\n"
            f"> - **{opt1.button_label_es}:** {opt1.short_cue_es}\n"
        )
    elif (
        ambiguity.is_close_margin
        and ambiguity.top1_label
        and ambiguity.top2_label
        and not ({ambiguity.top1_label, ambiguity.top2_label}.issubset(composed_slugs))
    ):
        disambig_banner = (
            f"\n> ⚖️ **Margen cerrado (Top-1 vs. Top-2):** `{ambiguity.top1_label}` "
            f"({ambiguity.top1_prob * 100:.1f}%) vs. `{ambiguity.top2_label}` "
            f"({ambiguity.top2_prob * 100:.1f}%). Agregar 2 o 3 ingredientes clave en el texto ayuda a desempatar.\n"
        )
    effective_text = (pred.cleaned_text or sent_text) if pred.text_present else ""
    safe_effective = effective_text.replace("`", "'")
    text_display = f"`{safe_effective}`" if safe_effective else "`(vacío — z_t = 0, modo solo imagen)`"
    audit_note = (
        "cabezas auxiliares `--joint-finetune`"
        if pred.audit_source == "aux_heads"
        else "cabezales Stage 1 (`exp1` / `exp2`)"
    )

    vis_attrs = getattr(pred, "visual_attributes", None) or []
    attr_line = (
        "- **Texturas / atributos visuales:** "
        + ", ".join(
            f"{VISUAL_ATTRIBUTE_LABELS_ES.get(slug, slug)} ({float(prob) * 100:.0f}%)"
            for slug, prob in vis_attrs
        )
        + "\n"
        if vis_attrs
        else ""
    )

    gate_bar = (
        '<div class="gate-bar-wrap" title="Balance de compuerta GMU">'
        f'<div class="gate-bar-vision" style="width:{pred.gate_vision_pct:.1f}%"></div>'
        f'<div class="gate-bar-text" style="width:{pred.gate_text_pct:.1f}%"></div>'
        "</div>"
    )
    return (
        f"### Auditoría Multimodal (`{pred.run_id}` · `{pred.latency_ms:.1f} ms` en `{pred.device_str}`)\n"
        f"{conf_banner}"
        f"{composition_banner}"
        f"{disambig_banner}"
        f"- **Texto exacto recibido por `DeBERTa`:** {text_display}\n"
        f"- **Solo Visión (`exp1`):** {_format_branch(pred.vision_top3, empty_label='`N/A`')}\n"
        f"- **Solo Texto (`exp2`):** {_format_branch(pred.text_top3, empty_label='`N/A` (sin texto)')}\n"
        f"- **Fusión GMU (`exp5`):** **`{top1_name}`** ({top1_pct:.1f}%) · *fuente unimodal: {audit_note}*\n"
        f"{attr_line}"
        f"- **Compuerta GMU (z):** 🔵 **Visión {pred.gate_vision_pct:.1f}%** vs. 🟢 **Texto {pred.gate_text_pct:.1f}%**\n"
        f"{gate_bar}"
    )


def _format_status_banner(bundle: LoadedModelBundle | None, bridge: OllamaGemmaBridge | None) -> str:
    if bundle is None:
        model_info = "🔴 **Modelo:** Ningún checkpoint cargado"
    else:
        warn = f" · ⚠️ {bundle.warning_message}" if bundle.warning_message else ""
        model_info = f"🟢 **Modelo activo:** `{bundle.run_id}` en `{bundle.device}` ({len(bundle.label_names)} clases){warn}"

    if bridge is None:
        ollama_info = "⚪ **Ollama:** Deshabilitado"
    else:
        status = bridge.check_health()
        icon = "🟢" if (status.reachable and status.model_available) else "🔴"
        ollama_info = f"{icon} **Ollama (`{bridge.model}`):** {status.message}"

    return f"{model_info}  \n{ollama_info}"


def _serialize_prediction(
    pred: PredictionResult,
    raw_query: str,
    sent_text: str,
    num_classes: int | None = None,
    label_names: tuple[str, ...] | list[str] | None = None,
    ambiguity_report: Any = None,
    web_report: BlindWebResearchReport | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "run_id": pred.run_id,
        "raw_query": raw_query,
        "translated_text": sent_text,
        "text_present": bool(pred.text_present),
        "top5": pred.top5,
        "vision_top3": pred.vision_top3,
        "text_top3": pred.text_top3,
        "gate_text_pct": pred.gate_text_pct,
        "gate_vision_pct": pred.gate_vision_pct,
        "gmu_top1": pred.top5[0][0] if pred.top5 else "",
    }
    if num_classes is not None:
        payload["num_classes"] = int(num_classes)
    if label_names:
        payload["label_names"] = list(label_names)
    if ambiguity_report is not None:
        payload["ambiguity"] = serialize_ambiguity_report(ambiguity_report)
    if getattr(pred, "plate_composition", None) is not None:
        payload["plate_composition"] = pred.plate_composition
    if getattr(pred, "visual_attributes", None):
        payload["visual_attributes"] = list(pred.visual_attributes)
    if getattr(pred, "region_predictions", None):
        payload["region_predictions"] = dict(pred.region_predictions)
    if web_report is not None:
        payload["web_research"] = {
            "triggered": bool(web_report.triggered),
            "reason": str(web_report.reason),
            "queries": list(web_report.queries),
            "distilled_clue": str(web_report.distilled_clue),
            "search_backend_used": str(web_report.search_backend_used),
            "snippet_count": len(web_report.snippets),
            "accepted": bool(getattr(web_report, "accepted", True)),
            "impact_summary": str(getattr(web_report, "impact_summary", "") or ""),
        }
    return payload


def format_verdict_markdown(state: Mapping[str, Any] | None) -> str:
    """Render an approachable Hero Verdict Card summarizing the top dish, confidence, and status."""
    if not state or not state.get("top5"):
        return (
            "### 🎯 Resultado Principal\n"
            "_Sube una foto de comida (y opcionalmente escribe una pista) y haz clic en "
            "**🔍 Analizar comida** para identificar el plato._"
        )

    top5 = list(state.get("top5") or [])
    top1_slug, top1_prob = str(top5[0][0]), float(top5[0][1])
    comp = state.get("plate_composition")
    is_composed = isinstance(comp, Mapping) and bool(comp.get("is_composed"))

    if is_composed:
        dish_title = str(comp.get("display_es") or format_dish_name_es(top1_slug))
        headline = f"## 🍽️ Plato combinado: **{dish_title}**"
        summary_line = str(comp.get("summary_es") or "").strip()
    else:
        dish_title = format_dish_name_es(top1_slug)
        headline = f"## 🍽️ **{dish_title}** (`{top1_slug}`)"
        summary_line = ""

    web_info = state.get("web_research") or {}
    amb = state.get("ambiguity") or {}
    has_ambig = bool(
        amb.get("is_low_confidence")
        or amb.get("is_close_margin")
        or amb.get("modality_conflict")
        or amb.get("options")
    )

    if web_info.get("triggered") and web_info.get("distilled_clue") and web_info.get("accepted", True):
        badge = f"🌐 **Refinado con búsqueda web ciega** · Confianza Top-1: **{top1_prob * 100:.1f}%**"
    elif has_ambig or top1_prob < 0.72:
        badge = (
            f"⚠️ **Predicción con dudas** · Confianza Top-1: **{top1_prob * 100:.1f}%** "
            "— puedes elegir una pista abajo o consultar Google/Web."
        )
    else:
        badge = f"✅ **Alta confianza** · Confianza Top-1: **{top1_prob * 100:.1f}%**"

    lines = [headline, badge]
    if summary_line:
        lines.append(f"_{summary_line}_")

    attrs = [
        VISUAL_ATTRIBUTE_LABELS_ES.get(str(s), str(s))
        for s, p in (state.get("visual_attributes") or [])[:4]
        if float(p) >= 0.45
    ]
    if attrs:
        lines.append(f"- **Rasgos detectados:** {', '.join(attrs)}")

    return "\n\n".join(lines)


def format_dataset_overview_markdown(feedback_dir: Path, target_per_class: int = 300) -> str:
    """Summarize live SQLite/JSONL feedback counts across the 24 regional classes."""
    root = Path(feedback_dir)
    upmc_set = {normalize_label_slug(lbl) for lbl in UPMC_FOOD101_LABELS}
    regional_slugs = sorted(k for k in EXTRA_CLASS_INGREDIENT_PROFILES if k not in upmc_set)
    counts: Counter[str] = Counter()
    total_rows = 0

    db_path = root / DEFAULT_DB_FILENAME
    if db_path.is_file():
        try:
            with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
                rows = conn.execute("SELECT true_label, COUNT(*) FROM feedback_records GROUP BY true_label").fetchall()
            for lbl, cnt in rows:
                slug = normalize_label_slug(str(lbl or ""))
                if slug:
                    counts[slug] += int(cnt)
                    total_rows += int(cnt)
        except sqlite3.Error:
            counts.clear()
            total_rows = 0

    if total_rows == 0:
        jsonl_path = root / "feedback.jsonl"
        if jsonl_path.is_file():
            try:
                for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        row = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(row, dict):
                        continue
                    slug = normalize_label_slug(str(row.get("true_label") or ""))
                    if slug:
                        counts[slug] += 1
                        total_rows += 1
            except OSError:
                pass

    for extra_slug in counts:
        if extra_slug not in upmc_set and extra_slug not in regional_slugs:
            regional_slugs.append(extra_slug)
    regional_slugs.sort(key=lambda s: (counts[s], s))

    regional_total = sum(counts[s] for s in regional_slugs)
    at_target = sum(1 for s in regional_slugs if counts[s] >= target_per_class)
    missing_total = sum(max(0, target_per_class - counts[s]) for s in regional_slugs)

    lines = [
        "### 📊 Estado del Dataset Regional (Meta: "
        f"{target_per_class} imágenes por plato)",
        f"- **Registros totales en feedback:** `{total_rows:,}` · **Clases regionales (`{len(regional_slugs)}`):** `{regional_total:,}` muestras",
        f"- **Progreso meta {target_per_class}/plato:** `{at_target}/{len(regional_slugs)}` platos completos (faltan `{missing_total:,}` muestras para completar todos).",
        "",
        "| Plato regional | Imágenes | Meta | Estado |",
        "| --- | ---: | ---: | --- |",
    ]
    for slug in regional_slugs:
        cnt = counts[slug]
        name = format_dish_name_es(slug)
        if cnt >= target_per_class:
            status = "✅ Completo"
        else:
            status = f"🔶 Faltan {target_per_class - cnt}"
        lines.append(f"| `{slug}` ({name}) | **{cnt}** | {target_per_class} | {status} |")
    return "\n".join(lines)


def resolve_feedback_labels(
    is_correct: bool,
    chosen_label: str | None,
    companion_labels: Sequence[str] | None,
    last_state: Mapping[str, Any] | None,
) -> tuple[str, list[str]]:
    """Resolve primary (A) and companion (B, C, D) slugs cleanly for multi-dish feedback."""
    state = last_state or {}
    comp = state.get("plate_composition")
    chosen_slug = normalize_label_slug(str(chosen_label or "")) if str(chosen_label or "").strip() else ""

    raw_companions: list[str] = []
    if isinstance(companion_labels, str):
        raw_companions = [s for s in companion_labels.split(",") if s.strip()]
    elif companion_labels is not None:
        raw_companions = [str(s) for s in companion_labels if str(s or "").strip()]

    if is_correct:
        if chosen_slug:
            primary_slug = chosen_slug
        elif isinstance(comp, Mapping) and comp.get("is_composed"):
            comp_primary = normalize_label_slug(str((comp.get("primary") or {}).get("slug") or ""))
            primary_slug = comp_primary or normalize_label_slug(str(state.get("gmu_top1", "") or ""))
        else:
            primary_slug = normalize_label_slug(str(state.get("gmu_top1", "") or ""))

        if raw_companions:
            candidate_companions = raw_companions
        elif isinstance(comp, Mapping) and comp.get("is_composed"):
            candidate_companions = [
                str(item.get("slug") or "")
                for item in (comp.get("accompaniments") or [])
                if isinstance(item, Mapping) and str(item.get("slug") or "").strip()
            ]
        else:
            candidate_companions = []
    else:
        primary_slug = chosen_slug
        if not primary_slug:
            return "", []
        candidate_companions = raw_companions

    cleaned_companions: list[str] = []
    seen: set[str] = set()
    for raw in candidate_companions:
        slug = normalize_label_slug(raw)
        if not slug or slug == primary_slug or slug in seen:
            continue
        seen.add(slug)
        cleaned_companions.append(slug)

    return primary_slug, cleaned_companions


def _extract_detected_companions(state: Mapping[str, Any] | None) -> list[str]:
    comp = (state or {}).get("plate_composition")
    if not isinstance(comp, Mapping) or not comp.get("is_composed"):
        return []
    vals: list[str] = []
    for item in comp.get("accompaniments") or []:
        if isinstance(item, Mapping):
            slug = normalize_label_slug(str(item.get("slug") or ""))
            if slug and slug not in vals:
                vals.append(slug)
    return vals


def resolve_feedback_submission(
    feedback_mode: str,
    chosen_label: str | None,
    companion_labels: Sequence[str] | str | None,
    last_state: Mapping[str, Any] | None,
) -> tuple[str, list[str], list[str], bool]:
    """Resolve `(primary, companion_labels, rejected_companions, is_correct)` across the 3 UI buttons."""
    state = last_state or {}
    comp = state.get("plate_composition")
    comp_primary = (
        normalize_label_slug(str((comp.get("primary") or {}).get("slug") or ""))
        if isinstance(comp, Mapping) and comp.get("is_composed")
        else ""
    )
    gmu_top1 = normalize_label_slug(str(state.get("gmu_top1", "") or ""))
    detected_primary = comp_primary or gmu_top1
    chosen_slug = normalize_label_slug(str(chosen_label or "")) if str(chosen_label or "").strip() else ""
    detected_companions = _extract_detected_companions(state)
    selected_companions = parse_companion_labels(companion_labels)

    mode = str(feedback_mode or "correct").strip()
    if mode == "partial_companions_wrong":
        is_correct = True
        primary_slug = chosen_slug or detected_primary
        clean_selected = [s for s in selected_companions if s != primary_slug]
        clean_detected = [s for s in detected_companions if s != primary_slug]
        if clean_detected and set(clean_selected) == set(clean_detected):
            # 1-click convenience: if user didn't clear the auto-filled bogus chips, reject all of them.
            final_companions: list[str] = []
            rejected_companions = clean_detected
        else:
            final_companions = clean_selected
            rejected_companions = [s for s in clean_detected if s not in final_companions]
        return primary_slug, final_companions, rejected_companions, is_correct

    if mode == "correct":
        is_correct = True
        primary_slug = chosen_slug or detected_primary
        final_companions = [s for s in selected_companions if s != primary_slug]
        rejected_companions = [
            s for s in detected_companions if s != primary_slug and s not in final_companions
        ]
        return primary_slug, final_companions, rejected_companions, is_correct

    # mode == "incorrect"
    is_correct = False
    primary_slug = chosen_slug
    if not primary_slug:
        return "", [], [], is_correct
    final_companions = [s for s in selected_companions if s != primary_slug]
    rejected_companions = [
        s for s in detected_companions if s != primary_slug and s not in final_companions
    ]
    if gmu_top1 and gmu_top1 != primary_slug and gmu_top1 not in final_companions and gmu_top1 not in rejected_companions:
        rejected_companions.append(gmu_top1)
    return primary_slug, final_companions, rejected_companions, is_correct


def _extract_bundle_meta(model_manager: ModelManager) -> tuple[tuple[str, ...] | None, int | None]:
    active_bundle = model_manager.get()
    if active_bundle is not None and getattr(active_bundle, "label_names", None):
        labels = tuple(active_bundle.label_names)
        return labels, len(labels)
    return None, None


def _bridge_keep_alive_kwargs(bridge: Any, keep_alive: str | int | None) -> dict[str, Any]:
    if keep_alive is not None and isinstance(bridge, OllamaGemmaBridge):
        return {"keep_alive": keep_alive}
    return {}


def _check_gemma_readiness(
    use_gemma: bool,
    keep_alive: str,
    bridge: OllamaGemmaBridge | None,
) -> tuple[bool, str]:
    if not (use_gemma and bridge is not None):
        return False, ""
    status = bridge.check_health()
    if status.reachable and status.model_available:
        return True, ""
    return False, status.message


def _iter_analysis_chat(
    *,
    user_turn_display: str,
    image: Image.Image,
    gemma_user_query: str,
    sent_text: str,
    pred: PredictionResult,
    num_classes: int | None,
    label_names: tuple[str, ...] | None,
    use_gemma: bool,
    gemma_ready: bool,
    gemma_notice: str,
    think_mode: bool,
    bridge: OllamaGemmaBridge | None,
    keep_alive: str | int | None = None,
):
    if not use_gemma:
        yield [
            {"role": "user", "content": user_turn_display},
            {
                "role": "assistant",
                "content": "Modo **Laboratorio Puro** activo (Gemma 4 desactivado). Revisa el Top-5 y la auditoría GMU arriba.",
            },
        ]
        return

    if not gemma_ready or bridge is None:
        yield [
            {"role": "user", "content": user_turn_display},
            {
                "role": "assistant",
                "content": f"ℹ️ {gemma_notice or 'Ollama no está disponible.'} El veredicto anterior proviene 100% de `exp5_gmu_fusion`.",
            },
        ]
        return

    base_chat = [{"role": "user", "content": user_turn_display}]
    yield base_chat + [{"role": "assistant", "content": "⏳ Consultando a Gemma 4..."}]

    try:
        for partial in bridge.stream_food_explanation(
            image=image,
            user_query=gemma_user_query,
            history=[],
            prediction=pred,
            translated_text=sent_text,
            think=think_mode,
            num_classes=num_classes,
            available_labels=label_names,
            **_bridge_keep_alive_kwargs(bridge, keep_alive),
        ):
            yield base_chat + [{"role": "assistant", "content": partial}]
    except Exception as exc:
        yield base_chat + [{"role": "assistant", "content": f"⚠️ Error al consultar Gemma 4: {exc}"}]


def handle_analyze(
    image: Image.Image | None,
    user_query: str,
    use_gemma: bool,
    keep_alive: str,
    think_mode: bool,
    model_manager: ModelManager,
    bridge: OllamaGemmaBridge | None = None,
    use_web_research: bool = False,
    web_opener: Any = None,
):
    """Run blind text translation (if enabled), optional blind web research, GMU prediction, and Gemma 4 explanation."""
    if image is None:
        raise gr.Error("Sube o captura primero una foto de comida.")
    if model_manager.get() is None:
        raise gr.Error("No hay ningún checkpoint GMU cargado actualmente.")

    raw_query = str(user_query or "").strip()
    sent_text = raw_query
    gemma_ready, gemma_notice = _check_gemma_readiness(use_gemma, keep_alive, bridge)

    if gemma_ready and bridge is not None and raw_query:
        try:
            sent_text = bridge.extract_food_query(
                raw_query,
                **_bridge_keep_alive_kwargs(bridge, keep_alive),
            )
        except Exception as exc:
            gemma_ready = False
            gemma_notice = f"Ollama falló al traducir ({exc}); se evaluó el texto sin Gemma."

    label_names, num_classes = _extract_bundle_meta(model_manager)
    pred = model_manager.predict(image=image, text=sent_text, force_drop_text=False)

    web_report: BlindWebResearchReport | None = None
    if use_web_research:
        probe_state = _serialize_prediction(
            pred,
            raw_query=raw_query,
            sent_text=sent_text,
            num_classes=num_classes,
            label_names=label_names,
        )
        probe_state["text_present"] = bool(pred.text_present)
        probe_state["available_labels"] = list(label_names) if label_names else []
        trig, reason = should_trigger_web_research(probe_state)
        if trig:
            base_scores = {name: float(prob) for name, prob in pred.top5}
            base_audit_md = format_audit_markdown(
                pred,
                sent_text,
                num_classes=num_classes,
                available_labels=label_names,
            )
            user_turn_display = raw_query or "(Solo foto, sin texto)"
            for event in iter_blind_web_research(
                probe_state,
                bridge=bridge if gemma_ready else None,
                user_query=raw_query,
                translated_text=sent_text,
                force=False,
                opener=web_opener,
            ):
                if event.report is None:
                    live_state = dict(probe_state)
                    live_state["web_research"] = {
                        "triggered": True,
                        "reason": reason,
                        "queries": list(event.queries),
                        "snippet_count": len(event.snippets),
                    }
                    live_state["web_research_md"] = format_live_web_progress_markdown(event)
                    live_chat = [
                        {"role": "user", "content": user_turn_display},
                        {"role": "assistant", "content": event.message},
                    ]
                    yield base_scores, base_audit_md, live_chat, live_state
                else:
                    web_report = event.report

            if web_report is not None and web_report.distilled_clue:
                candidate_text = build_enriched_classifier_text(sent_text, raw_query, web_report.distilled_clue)
                pred_after = model_manager.predict(image=image, text=candidate_text, force_drop_text=False)
                accepted, impact_summary = should_accept_web_refinement(
                    pred,
                    pred_after,
                    has_user_text=bool(str(sent_text or raw_query).strip()),
                )
                web_report = replace(web_report, accepted=accepted, impact_summary=impact_summary)
                if accepted:
                    pred = pred_after
                    sent_text = candidate_text
        else:
            web_report = BlindWebResearchReport(
                triggered=False,
                reason=reason,
                queries=(),
                snippets=(),
                distilled_clue="",
                search_backend_used="none",
            )

    label_scores = {name: float(prob) for name, prob in pred.top5}
    ambiguity = analyze_prediction_ambiguity(
        top5=pred.top5,
        vision_top3=pred.vision_top3,
        text_top3=pred.text_top3,
        text_present=pred.text_present,
        available_labels=label_names,
        region_predictions=getattr(pred, "region_predictions", None),
    )
    audit_md = format_audit_markdown(
        pred,
        sent_text,
        num_classes=num_classes,
        available_labels=label_names,
    )
    last_state = _serialize_prediction(
        pred,
        raw_query=raw_query,
        sent_text=sent_text,
        num_classes=num_classes,
        label_names=label_names,
        ambiguity_report=ambiguity,
        web_report=web_report,
    )
    if web_report is not None:
        last_state["web_research_md"] = format_web_research_markdown(web_report)

    gemma_explain_query = raw_query
    if web_report is not None and web_report.distilled_clue:
        extra = f"[Búsqueda web ciega: {web_report.distilled_clue}]"
        gemma_explain_query = f"{raw_query} {extra}".strip() if raw_query else extra

    user_turn_display = raw_query or "(Solo foto, sin texto)"
    for chat in _iter_analysis_chat(
        user_turn_display=user_turn_display,
        image=image,
        gemma_user_query=gemma_explain_query,
        sent_text=sent_text,
        pred=pred,
        num_classes=num_classes,
        label_names=label_names,
        use_gemma=use_gemma,
        gemma_ready=gemma_ready,
        gemma_notice=gemma_notice,
        think_mode=think_mode,
        bridge=bridge,
        keep_alive=keep_alive,
    ):
        yield label_scores, audit_md, chat, last_state


def handle_web_research_retry(
    image: Image.Image | None,
    use_gemma: bool,
    keep_alive: str,
    think_mode: bool,
    last_state: dict[str, Any] | None,
    model_manager: ModelManager,
    bridge: OllamaGemmaBridge | None = None,
    web_opener: Any = None,
):
    """Run on-demand blind Gemma web research without seeing the image and re-run classification."""
    if image is None or not last_state:
        empty_md = "*Sube y analiza una foto primero antes de investigar en la web.*"
        yield {}, empty_md, [{"role": "assistant", "content": empty_md}], last_state, format_web_research_markdown(None)
        return

    raw_query = str(last_state.get("raw_query", "") or "").strip()
    base_translated = str(last_state.get("translated_text", "") or "").strip()
    gemma_ready, gemma_notice = _check_gemma_readiness(use_gemma, keep_alive, bridge)

    label_names, num_classes = _extract_bundle_meta(model_manager)
    if label_names is None and last_state.get("label_names"):
        label_names = tuple(str(lbl) for lbl in last_state["label_names"])
        num_classes = len(label_names)

    base_scores = {str(lbl): float(prob) for lbl, prob in (last_state.get("top5") or [])}
    web_report: BlindWebResearchReport | None = None
    for event in iter_blind_web_research(
        last_state,
        bridge=bridge if gemma_ready else None,
        user_query=raw_query,
        translated_text=base_translated,
        force=True,
        opener=web_opener,
    ):
        if event.report is None:
            live_web_md = format_live_web_progress_markdown(event)
            live_state = dict(last_state)
            live_state["web_research"] = {
                "triggered": True,
                "reason": "Búsqueda solicitada manualmente",
                "queries": list(event.queries),
                "snippet_count": len(event.snippets),
            }
            live_state["web_research_md"] = live_web_md
            yield (
                base_scores,
                "*Ejecutando búsqueda web ciega en tiempo real...*",
                [
                    {"role": "user", "content": "🌐 Investigación Web Ciega (Gemma sin ver imagen)"},
                    {"role": "assistant", "content": event.message},
                ],
                live_state,
                live_web_md,
            )
        else:
            web_report = event.report

    if web_report is None:
        web_report = BlindWebResearchReport(
            triggered=True,
            reason="Búsqueda solicitada manualmente",
            queries=(),
            snippets=(),
            distilled_clue="",
            search_backend_used="none",
        )

    base_text = base_translated or raw_query
    if web_report.distilled_clue:
        candidate_text = build_enriched_classifier_text(base_translated, raw_query, web_report.distilled_clue)
        pred_after = model_manager.predict(image=image, text=candidate_text, force_drop_text=False)
        accepted, impact_summary = should_accept_web_refinement(
            last_state,
            pred_after,
            has_user_text=bool(base_text),
        )
        web_report = replace(web_report, accepted=accepted, impact_summary=impact_summary)
        if accepted:
            pred = pred_after
            sent_text = candidate_text
        else:
            sent_text = base_text
            pred = model_manager.predict(image=image, text=sent_text, force_drop_text=False)
    else:
        sent_text = base_text
        pred = model_manager.predict(image=image, text=sent_text, force_drop_text=False)
    label_scores = {name: float(prob) for name, prob in pred.top5}
    ambiguity = analyze_prediction_ambiguity(
        top5=pred.top5,
        vision_top3=pred.vision_top3,
        text_top3=pred.text_top3,
        text_present=pred.text_present,
        available_labels=label_names,
        region_predictions=getattr(pred, "region_predictions", None),
    )
    audit_md = format_audit_markdown(pred, sent_text, num_classes=num_classes, available_labels=label_names)
    web_md = format_web_research_markdown(web_report)
    new_state = _serialize_prediction(
        pred,
        raw_query=raw_query,
        sent_text=sent_text,
        num_classes=num_classes,
        label_names=label_names,
        ambiguity_report=ambiguity,
        web_report=web_report,
    )
    new_state["web_research_md"] = web_md

    gemma_explain_query = raw_query
    if web_report.distilled_clue:
        tag = f"[Investigación web ciega: {web_report.distilled_clue}]"
        gemma_explain_query = f"{raw_query} {tag}".strip() if raw_query else tag

    for chat in _iter_analysis_chat(
        user_turn_display="🌐 Investigación Web Ciega (Gemma sin ver imagen)",
        image=image,
        gemma_user_query=gemma_explain_query,
        sent_text=sent_text,
        pred=pred,
        num_classes=num_classes,
        label_names=label_names,
        use_gemma=use_gemma,
        gemma_ready=gemma_ready,
        gemma_notice=gemma_notice,
        think_mode=think_mode,
        bridge=bridge,
        keep_alive=keep_alive,
    ):
        yield label_scores, audit_md, chat, new_state, web_md


def handle_disambiguate(
    option_index: int,
    image: Image.Image | None,
    use_gemma: bool,
    keep_alive: str,
    think_mode: bool,
    last_state: dict[str, Any] | None,
    model_manager: ModelManager,
    bridge: OllamaGemmaBridge | None = None,
):
    """Apply a user-clicked ingredient clarification clue and re-evaluate GMU + Gemma 4."""
    options = ((last_state or {}).get("ambiguity") or {}).get("options") or []
    if image is None or option_index < 0 or option_index >= len(options):
        fallback_scores = {
            str(lbl): float(prob)
            for lbl, prob in ((last_state or {}).get("top5") or [])
        }
        yield (
            fallback_scores,
            "*Analiza primero una foto para usar las pistas rápidas de desambiguación.*",
            [{"role": "assistant", "content": "Sube una foto y presiona **Analizar comida** primero."}],
            last_state,
            "",
        )
        return

    chosen = options[option_index]
    chosen_slug = str(chosen.get("slug") or "").strip()
    button_label = str(chosen.get("button_label_es") or chosen_slug)
    prompt_en = str(chosen.get("prompt_en") or chosen_slug)

    orig_raw_query = str((last_state or {}).get("raw_query", "") or "").strip()
    base_translated = str((last_state or {}).get("translated_text", "") or "").strip()
    refined_text = build_disambiguation_query(base_translated, prompt_en)

    label_names, num_classes = _extract_bundle_meta(model_manager)
    if label_names is None and (last_state or {}).get("label_names"):
        label_names = tuple(str(lbl) for lbl in last_state["label_names"])
        num_classes = len(label_names)

    pred = model_manager.predict(image=image, text=refined_text, force_drop_text=False)
    label_scores = {name: float(prob) for name, prob in pred.top5}
    ambiguity = analyze_prediction_ambiguity(
        top5=pred.top5,
        vision_top3=pred.vision_top3,
        text_top3=pred.text_top3,
        text_present=pred.text_present,
        available_labels=label_names,
        region_predictions=getattr(pred, "region_predictions", None),
    )
    audit_md = format_audit_markdown(
        pred,
        refined_text,
        num_classes=num_classes,
        available_labels=label_names,
    )

    cue_tag = f"[Pista rápida: {button_label}]"
    annotated_raw = f"{orig_raw_query} {cue_tag}".strip() if orig_raw_query else cue_tag
    new_state = _serialize_prediction(
        pred,
        raw_query=annotated_raw,
        sent_text=refined_text,
        num_classes=num_classes,
        label_names=label_names,
        ambiguity_report=ambiguity,
    )

    gemma_ready, gemma_notice = _check_gemma_readiness(use_gemma, keep_alive, bridge)
    gemma_query = f"El usuario confirmó esta pista visual: {button_label}. {orig_raw_query}".strip()
    for chat in _iter_analysis_chat(
        user_turn_display=f"Pista rápida: {button_label}",
        image=image,
        gemma_user_query=gemma_query,
        sent_text=refined_text,
        pred=pred,
        num_classes=num_classes,
        label_names=label_names,
        use_gemma=use_gemma,
        gemma_ready=gemma_ready,
        gemma_notice=gemma_notice,
        think_mode=think_mode,
        bridge=bridge,
        keep_alive=keep_alive,
    ):
        yield label_scores, audit_md, chat, new_state, chosen_slug


def handle_followup(
    followup_text: str,
    image: Image.Image | None,
    chat_history: list[dict[str, Any]] | None,
    last_state: dict[str, Any] | None,
    keep_alive: str,
    think_mode: bool,
    bridge: OllamaGemmaBridge | None,
):
    """Continue multi-turn conversation in Spanish grounded in the current photo and GMU prediction."""
    question = str(followup_text or "").strip()
    history = list(chat_history or [])
    if not question:
        yield history, ""
        return
    if not last_state:
        gr.Warning("Primero analiza una foto con el botón 'Analizar comida'.")
        yield history, question
        return
    if bridge is None:
        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": "Ollama no está configurado en esta sesión."})
        yield history, ""
        return

    prev_history = list(history)
    updated = prev_history + [{"role": "user", "content": question}]
    yield updated + [{"role": "assistant", "content": "⏳ Pensando..."}], ""

    try:
        for partial in bridge.stream_food_explanation(
            image=image,
            user_query=question,
            history=prev_history,
            prediction=last_state,
            translated_text=str(last_state.get("translated_text", "")),
            think=think_mode,
            num_classes=last_state.get("num_classes"),
            available_labels=last_state.get("label_names"),
            **_bridge_keep_alive_kwargs(bridge, keep_alive),
        ):
            yield updated + [{"role": "assistant", "content": partial}], ""
    except Exception as exc:
        yield updated + [{"role": "assistant", "content": f"⚠️ Error al responder seguimiento: {exc}"}], ""


def _build_run_choices(candidates: list[RunCandidate]) -> list[tuple[str, str]]:
    return [(c.label, str(c.fusion_ckpt_path)) for c in candidates]


def _resolve_active_dropdown_value(
    candidates: list[RunCandidate],
    mgr: ModelManager,
) -> str | None:
    if not candidates:
        return None
    active_path = mgr.get_active_ckpt_path()
    if active_path is not None:
        active_resolved = active_path.resolve()
        for cand in candidates:
            if cand.fusion_ckpt_path.resolve() == active_resolved:
                return str(cand.fusion_ckpt_path)
    bundle = mgr.get()
    if bundle is not None and getattr(bundle, "run_id", None):
        for cand in candidates:
            if cand.run_id == bundle.run_id:
                return str(cand.fusion_ckpt_path)
    return str(candidates[0].fusion_ckpt_path)


def build_demo(
    model_manager: ModelManager | None = None,
    bridge: OllamaGemmaBridge | None = None,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    feedback_dir: Path = DEFAULT_FEEDBACK_DIR,
    active_ckpt_file: Path | None = None,
    device: str = "auto",
    initial_candidates: list[RunCandidate] | None = None,
) -> gr.Blocks:
    """Construct the Gradio 6.32.0 two-tab UI."""
    mgr = model_manager or ModelManager()
    runs_root = Path(runs_dir)
    models_root = Path(models_dir)
    fb_root = Path(feedback_dir)

    candidates = (
        list(initial_candidates)
        if initial_candidates is not None
        else discover_model_runs(runs_dir=runs_root, models_dir=models_root)
    )
    run_choices = _build_run_choices(candidates)
    bundle = mgr.get()
    default_ckpt_val = _resolve_active_dropdown_value(candidates, mgr)
    all_labels = list(bundle.label_names) if (bundle and bundle.label_names) else list(UPMC_FOOD101_LABELS)

    def _refresh_status() -> str:
        return _format_status_banner(mgr.get(), bridge)

    def _unload_gemma() -> str:
        if bridge is None:
            return _refresh_status()
        ok = bridge.unload_model()
        if ok:
            gr.Info(f"Modelo '{bridge.model}' descargado de memoria.")
        else:
            gr.Warning("No se pudo descargar Ollama (¿está desconectado?).")
        return _refresh_status()

    def _disambig_panel_updates(state: dict[str, Any] | None):
        ambiguity = (state or {}).get("ambiguity") or {}
        options = ambiguity.get("options") or []
        if len(options) >= 2:
            title_es = str(ambiguity.get("title_es") or "Platos parecidos detectados")
            question_es = str(ambiguity.get("question_es") or "¿Cuál describe mejor la foto?")
            md_val = (
                f"**🔍 {title_es}** — {question_es}\n\n"
                "*Elegí una pista rápida para re-evaluar al instante:*"
            )
            return (
                gr.Group(visible=True),
                gr.Markdown(value=md_val),
                gr.Button(value=str(options[0].get("button_label_es") or "Opción A")),
                gr.Button(value=str(options[1].get("button_label_es") or "Opción B")),
            )
        return (
            gr.Group(visible=False),
            gr.Markdown(value=""),
            gr.Button(value="Opción A"),
            gr.Button(value="Opción B"),
        )

    def _detected_primary_value(state: Mapping[str, Any] | None) -> str | None:
        if not state:
            return None
        comp = state.get("plate_composition")
        if isinstance(comp, Mapping) and comp.get("is_composed"):
            comp_primary = normalize_label_slug(str((comp.get("primary") or {}).get("slug") or ""))
            if comp_primary:
                return comp_primary
        gmu = normalize_label_slug(str(state.get("gmu_top1") or ""))
        if gmu:
            return gmu
        top5 = state.get("top5") or ()
        if top5:
            return normalize_label_slug(str(top5[0][0])) or None
        return None

    def _detected_companions_value(state: Mapping[str, Any] | None) -> list[str]:
        return _extract_detected_companions(state)

    def _reset_analysis_outputs():
        return (
            format_verdict_markdown(None),
            None,
            format_web_research_markdown(None),
            gr.update(open=False),
            "*Sube una foto y presiona **Analizar comida** para ver la auditoría técnica GMU.*",
            [],
            None,
            *_disambig_panel_updates(None),
            gr.update(value=None),
            gr.update(value=[]),
        )

    def _clear_all_inputs():
        return (None, "", *_reset_analysis_outputs(), "", "")

    def _analyze_wrapper(image, user_query, use_gemma, use_web_research, keep_alive, think_mode):
        for scores, audit_md, chat, state in handle_analyze(
            image=image,
            user_query=user_query,
            use_gemma=use_gemma,
            keep_alive=keep_alive,
            think_mode=think_mode,
            model_manager=mgr,
            bridge=bridge,
            use_web_research=bool(use_web_research),
        ):
            web_info = (state or {}).get("web_research") or {}
            web_md = str((state or {}).get("web_research_md") or format_web_research_markdown(None))
            yield (
                format_verdict_markdown(state),
                scores,
                web_md,
                gr.update(open=bool(web_info.get("triggered"))),
                audit_md,
                chat,
                state,
                *_disambig_panel_updates(state),
                gr.update(value=_detected_primary_value(state)),
                gr.update(value=_detected_companions_value(state)),
            )

    def _web_retry_wrapper(image, use_gemma, keep_alive, think_mode, last_state):
        for scores, audit_md, chat, new_state, web_md in handle_web_research_retry(
            image=image,
            use_gemma=use_gemma,
            keep_alive=keep_alive,
            think_mode=think_mode,
            last_state=last_state,
            model_manager=mgr,
            bridge=bridge,
        ):
            yield (
                format_verdict_markdown(new_state),
                scores,
                web_md,
                gr.update(open=True),
                audit_md,
                chat,
                new_state,
                *_disambig_panel_updates(new_state),
                gr.update(value=_detected_primary_value(new_state)),
                gr.update(value=_detected_companions_value(new_state)),
            )

    def _disambiguate_wrapper(option_index: int, image, use_gemma, keep_alive, think_mode, last_state):
        current_labels, _ = _extract_bundle_meta(mgr)
        valid_labels = set(current_labels) if current_labels else set(all_labels)
        for scores, audit_md, chat, new_state, chosen_slug in handle_disambiguate(
            option_index=option_index,
            image=image,
            use_gemma=use_gemma,
            keep_alive=keep_alive,
            think_mode=think_mode,
            last_state=last_state,
            model_manager=mgr,
            bridge=bridge,
        ):
            dd_val = chosen_slug if chosen_slug in valid_labels else _detected_primary_value(new_state)
            yield (
                format_verdict_markdown(new_state),
                scores,
                audit_md,
                chat,
                new_state,
                *_disambig_panel_updates(None),
                gr.update(value=dd_val),
                gr.update(value=_detected_companions_value(new_state)),
            )

    def _make_disambig_handler(idx: int):
        def _handler(image, use_gemma, keep_alive, think_mode, last_state):
            yield from _disambiguate_wrapper(idx, image, use_gemma, keep_alive, think_mode, last_state)

        return _handler

    def _followup_wrapper(followup_text, image, chat_history, last_state, keep_alive, think_mode):
        yield from handle_followup(
            followup_text=followup_text,
            image=image,
            chat_history=chat_history,
            last_state=last_state,
            keep_alive=keep_alive,
            think_mode=think_mode,
            bridge=bridge,
        )

    def _save_feedback_action(
        feedback_mode: str,
        chosen_label: str,
        companion_labels: list[str] | None,
        notes: str,
        image,
        last_state,
    ):
        if image is None or not last_state:
            gr.Warning("Analiza una foto antes de guardar feedback.")
            return format_feedback_counter(fb_root), gr.Dropdown()

        true_lbl, clean_companions, rejected_companions, resolved_is_correct = resolve_feedback_submission(
            feedback_mode=feedback_mode,
            chosen_label=chosen_label,
            companion_labels=companion_labels,
            last_state=last_state,
        )
        if not true_lbl:
            gr.Warning("Selecciona o escribe el nombre del plato principal antes de guardar.")
            return format_feedback_counter(fb_root), gr.Dropdown()

        gmu_slug = normalize_label_slug(str(last_state.get("gmu_top1", "") or ""))
        if feedback_mode == "incorrect" and gmu_slug and true_lbl == gmu_slug:
            gr.Warning(
                f"El plato principal sigue siendo '{true_lbl}' (lo que predijo la IA). "
                "Elegí el plato correcto en 'Plato principal A' o usá '🟡 Principal bien, adicionales mal'."
            )
            return format_feedback_counter(fb_root), gr.Dropdown()

        active_bundle = mgr.get()
        known = active_bundle.label_names if active_bundle is not None else UPMC_FOOD101_LABELS
        save_feedback(
            feedback_dir=fb_root,
            image=image,
            raw_query=str(last_state.get("raw_query", "")),
            translated_text=str(last_state.get("translated_text", "")),
            prediction=last_state,
            is_correct=resolved_is_correct,
            true_label=true_lbl,
            known_labels=known,
            notes=notes,
            companion_labels=clean_companions,
            rejected_companions=rejected_companions,
            feedback_mode=feedback_mode,
        )
        combo_label = " + ".join([true_lbl, *clean_companions]) if clean_companions else f"{true_lbl} (plato solo)"
        neg_note = (
            f" · Negativos penalizados: `{', '.join(rejected_companions)}`"
            if rejected_companions
            else ""
        )
        gr.Info(f"Feedback guardado: {combo_label}.{(' Negativos: ' + ', '.join(rejected_companions)) if rejected_companions else ''}")
        counter_line = format_feedback_counter(fb_root)
        return (
            f"{counter_line}\n\n✅ Último guardado: **`{combo_label}`**{neg_note}",
            gr.update(value=clean_companions),
        )

    def _lab_compare(image, raw_text: str, compare_no_text: bool):
        if image is None:
            raise gr.Error("Sube una foto en el Laboratorio Puro.")
        if mgr.get() is None:
            raise gr.Error("No hay ningún checkpoint GMU cargado actualmente.")
        label_names, num_classes = _extract_bundle_meta(mgr)
        pred_with = mgr.predict(image=image, text=str(raw_text or ""), force_drop_text=False)
        scores = {name: float(prob) for name, prob in pred_with.top5}
        parts = [
            format_audit_markdown(
                pred_with,
                pred_with.cleaned_text,
                num_classes=num_classes,
                available_labels=label_names,
            )
        ]
        if compare_no_text and pred_with.text_present:
            pred_no_txt = mgr.predict(image=image, text="", force_drop_text=True)
            parts.append(
                "---\n### Comparación con texto anulado (`z_t = 0`)\n"
                + format_audit_markdown(
                    pred_no_txt,
                    "",
                    num_classes=num_classes,
                    available_labels=label_names,
                )
            )
        return scores, "\n".join(parts)

    def _refresh_runs():
        found = discover_model_runs(runs_dir=runs_root, models_dir=models_root)
        choices = _build_run_choices(found)
        val = _resolve_active_dropdown_value(found, mgr)
        return gr.Dropdown(choices=choices, value=val)

    def _swap_model(selected_ckpt: str | None, manual_exp5: str, manual_exp1: str, manual_exp2: str):
        target_exp5 = str(manual_exp5 or "").strip() or str(selected_ckpt or "").strip()
        if not target_exp5:
            raise gr.Error("Selecciona un checkpoint o indica la ruta de exp5_gmu_fusion.pt.")
        target_path = Path(target_exp5)
        vis_p = Path(manual_exp1.strip()) if str(manual_exp1 or "").strip() else None
        txt_p = Path(manual_exp2.strip()) if str(manual_exp2 or "").strip() else None
        try:
            new_bundle = mgr.swap(
                fusion_ckpt_path=target_path,
                device=device,
                vision_ckpt_path=vis_p,
                text_ckpt_path=txt_p,
                runs_dir=runs_root,
            )
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            raise gr.Error(str(exc)) from exc
        pref_path = Path(active_ckpt_file) if active_ckpt_file is not None else DEFAULT_ACTIVE_CKPT_FILE
        if _should_persist_active_pref(pref_path, target_path, runs_root):
            save_active_checkpoint_pref(pref_path, target_path)
        gr.Info(f"Modelo cargado: {new_bundle.run_id}")
        n_cls = len(new_bundle.label_names)
        new_choices = list(new_bundle.label_names)
        return (
            _refresh_status(),
            gr.Dropdown(
                choices=new_choices,
                label=f"Plato principal A (elige entre {n_cls} o escribe un plato nuevo, ej. milanesa_napolitana)",
            ),
            gr.Dropdown(choices=new_choices),
        )

    with gr.Blocks(title="Food-101 Multimodal Lab — exp5_gmu_fusion + Gemma 4") as demo:
        last_analysis_state = gr.State(value=None)

        gr.Markdown(
            "# 🍽️ Food-101 Multimodal Lab\n"
            "*Clasificador visual-textual (`exp5_gmu_fusion`) asistido por Gemma 4 y búsqueda web ciega.*"
        )
        with gr.Row(elem_classes=["status-banner"]):
            status_md = gr.Markdown(value=_refresh_status)
            with gr.Column(scale=0, min_width=220):
                check_ollama_btn = gr.Button("🔄 Verificar Ollama", size="sm")
                unload_gemma_btn = gr.Button("🧹 Liberar Gemma de memoria", size="sm")

        check_ollama_btn.click(fn=_refresh_status, outputs=[status_md])
        unload_gemma_btn.click(fn=_unload_gemma, outputs=[status_md])

        with gr.Tabs():
            with gr.Tab("🍽️ Identificar Comida"):
                with gr.Row():
                    with gr.Column(scale=5):
                        img_input = gr.Image(type="pil", label="1. Foto de comida", height=320)
                        query_input = gr.Textbox(
                            label="2. Pista opcional (ingredientes o descripción)",
                            placeholder="Ej: filete fino empanado con pan rallado / completa con palta...",
                            lines=2,
                        )
                        use_gemma_chk = gr.Checkbox(
                            value=True,
                            label="Usar Gemma 4 (traducir pistas sin ver la foto + explicar en español)",
                        )
                        use_web_chk = gr.Checkbox(
                            value=True,
                            label="🌐 Si tiene dudas, consultar Google/Web (Gemma sin ver imagen)",
                        )
                        with gr.Row():
                            analyze_btn = gr.Button("🔍 Analizar comida", variant="primary", scale=3)
                            clear_btn = gr.Button("🧹 Limpiar", variant="secondary", scale=1)

                        with gr.Accordion("⚡ Ejemplos rápidos", open=False):
                            with gr.Row():
                                preset_no_text = gr.Button("📷 Solo foto", size="sm")
                                preset_rescue = gr.Button("🆘 Rescate por pista", size="sm")
                                preset_conflict = gr.Button("⚔️ Texto engañoso", size="sm")

                        with gr.Accordion("⚙️ Ajustes de Ollama / Memoria", open=False):
                            keep_alive_dd = gr.Dropdown(
                                choices=["0", "2m", "5m"],
                                value=bridge.keep_alive if bridge else "2m",
                                label="keep_alive de Gemma 4",
                            )
                            think_chk = gr.Checkbox(value=False, label="Activar thinking de Gemma 4 (más lento)")

                    with gr.Column(scale=6):
                        verdict_md = gr.Markdown(
                            value=format_verdict_markdown(None),
                            elem_classes=["hero-verdict-card"],
                        )
                        with gr.Group(visible=False, elem_classes=["disambig-box"]) as disambig_group:
                            disambig_md = gr.Markdown(value="")
                            with gr.Row():
                                disambig_btn_0 = gr.Button("Opción A", size="sm")
                                disambig_btn_1 = gr.Button("Opción B", size="sm")

                        web_retry_btn = gr.Button("🌐 Investigar en Google/Web (sin ver imagen)", size="sm")
                        with gr.Accordion("🌐 Investigación Web Ciega (Gemma → Web)", open=False) as web_acc:
                            web_md = gr.Markdown(
                                value=format_web_research_markdown(None),
                                elem_classes=["web-research-card"],
                            )

                        top5_label = gr.Label(num_top_classes=5, label="Probabilidades Top-5 (exp5_gmu_fusion)")
                        chatbot = gr.Chatbot(label="Explicación culinaria con Gemma 4", height=300)
                        with gr.Row():
                            followup_box = gr.Textbox(
                                placeholder="Pregunta más sobre este plato (ingredientes, origen, calorías...)",
                                show_label=False,
                                scale=5,
                            )
                            followup_btn = gr.Button("Preguntar", scale=1)

                        with gr.Accordion("🔬 Auditoría Técnica (GMU / Visión / Texto)", open=False):
                            audit_md = gr.Markdown(
                                value="*Sube una foto y presiona **Analizar comida** para ver la auditoría técnica GMU.*"
                            )

                        with gr.Accordion("📝 Guardar para Post-Training", open=False):
                            fb_count_md = gr.Markdown(
                                value=lambda: format_feedback_counter(fb_root)
                            )
                            true_label_dd = gr.Dropdown(
                                choices=all_labels,
                                value=None,
                                allow_custom_value=True,
                                label=f"Plato principal A (elige entre {len(all_labels)} o escribe un plato nuevo, ej. milanesa_napolitana)",
                            )
                            companion_labels_dd = gr.Dropdown(
                                choices=all_labels,
                                value=[],
                                multiselect=True,
                                allow_custom_value=True,
                                label="Comidas adicionales en la misma foto — B, C, D (opcional, se guarda como conjunto)",
                            )
                            fb_notes = gr.Textbox(label="Notas opcionales", lines=1)
                            with gr.Row():
                                fb_ok_btn = gr.Button("✅ Acertó")
                                fb_partial_btn = gr.Button("🟡 Principal bien, adicionales mal", variant="secondary")
                                fb_wrong_btn = gr.Button("❌ Falló (guardar etiqueta)")

                preset_no_text.click(fn=lambda: "¿Qué comida aparece en esta foto?", outputs=[query_input])
                preset_rescue.click(fn=lambda: "Es una sopa caliente vietnamita con fideos de arroz y carne", outputs=[query_input])
                preset_conflict.click(fn=lambda: "pizza pepperoni con mucho queso", outputs=[query_input])

                reset_targets = [
                    verdict_md,
                    top5_label,
                    web_md,
                    web_acc,
                    audit_md,
                    chatbot,
                    last_analysis_state,
                    disambig_group,
                    disambig_md,
                    disambig_btn_0,
                    disambig_btn_1,
                    true_label_dd,
                    companion_labels_dd,
                ]
                img_input.change(fn=_reset_analysis_outputs, outputs=reset_targets)
                clear_btn.click(
                    fn=_clear_all_inputs,
                    outputs=[img_input, query_input, *reset_targets, fb_notes, followup_box],
                )
                analyze_btn.click(
                    fn=_analyze_wrapper,
                    inputs=[img_input, query_input, use_gemma_chk, use_web_chk, keep_alive_dd, think_chk],
                    outputs=reset_targets,
                )
                web_retry_btn.click(
                    fn=_web_retry_wrapper,
                    inputs=[img_input, use_gemma_chk, keep_alive_dd, think_chk, last_analysis_state],
                    outputs=reset_targets,
                )
                for _btn, _idx in ((disambig_btn_0, 0), (disambig_btn_1, 1)):
                    _btn.click(
                        fn=_make_disambig_handler(_idx),
                        inputs=[img_input, use_gemma_chk, keep_alive_dd, think_chk, last_analysis_state],
                        outputs=[
                            verdict_md,
                            top5_label,
                            audit_md,
                            chatbot,
                            last_analysis_state,
                            disambig_group,
                            disambig_md,
                            disambig_btn_0,
                            disambig_btn_1,
                            true_label_dd,
                            companion_labels_dd,
                        ],
                    )
                followup_btn.click(
                    fn=_followup_wrapper,
                    inputs=[followup_box, img_input, chatbot, last_analysis_state, keep_alive_dd, think_chk],
                    outputs=[chatbot, followup_box],
                )
                followup_box.submit(
                    fn=_followup_wrapper,
                    inputs=[followup_box, img_input, chatbot, last_analysis_state, keep_alive_dd, think_chk],
                    outputs=[chatbot, followup_box],
                )
                fb_ok_btn.click(
                    fn=lambda lbl, comp_lbls, notes, img, st: _save_feedback_action(
                        "correct", lbl, comp_lbls, notes, img, st
                    ),
                    inputs=[true_label_dd, companion_labels_dd, fb_notes, img_input, last_analysis_state],
                    outputs=[fb_count_md, companion_labels_dd],
                )
                fb_partial_btn.click(
                    fn=lambda lbl, comp_lbls, notes, img, st: _save_feedback_action(
                        "partial_companions_wrong", lbl, comp_lbls, notes, img, st
                    ),
                    inputs=[true_label_dd, companion_labels_dd, fb_notes, img_input, last_analysis_state],
                    outputs=[fb_count_md, companion_labels_dd],
                )
                fb_wrong_btn.click(
                    fn=lambda lbl, comp_lbls, notes, img, st: _save_feedback_action(
                        "incorrect", lbl, comp_lbls, notes, img, st
                    ),
                    inputs=[true_label_dd, companion_labels_dd, fb_notes, img_input, last_analysis_state],
                    outputs=[fb_count_md, companion_labels_dd],
                )

            with gr.Tab("🧪 Laboratorio Puro"):
                with gr.Row():
                    with gr.Column(scale=5):
                        lab_img = gr.Image(type="pil", label="Foto de comida (sin Gemma)", height=300)
                        lab_text = gr.Textbox(
                            label="Texto crudo directo a DeBERTa (inglés recomendado)",
                            placeholder="Ej: homemade tonkotsu ramen noodles",
                            lines=2,
                        )
                        compare_zero_chk = gr.Checkbox(
                            value=True,
                            label="Comparar lado a lado con texto anulado (z_t = 0)",
                        )
                        lab_run_btn = gr.Button("🧪 Evaluar directo", variant="primary")
                    with gr.Column(scale=6):
                        lab_label = gr.Label(num_top_classes=5, label="Predicción directa exp5_gmu_fusion")
                        lab_audit_md = gr.Markdown(value="*Sin evaluación aún.*")

                lab_run_btn.click(
                    fn=_lab_compare,
                    inputs=[lab_img, lab_text, compare_zero_chk],
                    outputs=[lab_label, lab_audit_md],
                )

            with gr.Tab("⚙️ Modelos y Base de Datos"):
                gr.Markdown("### Gestor de Checkpoints (*Post-Training Hot-Swap*)")
                with gr.Row():
                    runs_dd = gr.Dropdown(
                        choices=run_choices,
                        value=default_ckpt_val,
                        label="Checkpoints GMU detectados en runs/ y models/",
                        elem_classes=["ckpt-dropdown"],
                        scale=4,
                    )
                    refresh_runs_btn = gr.Button("🔄 Refrescar lista", scale=1)

                with gr.Accordion("Rutas manuales opcionales (si emparejas un Stage 2 suelto)", open=False):
                    manual_exp5_tb = gr.Textbox(label="Ruta manual exp5_gmu_fusion.pt", placeholder="Opcional")
                    manual_exp1_tb = gr.Textbox(label="Ruta manual exp1_vision_only.pt", placeholder="Opcional")
                    manual_exp2_tb = gr.Textbox(label="Ruta manual exp2_text_only.pt", placeholder="Opcional")

                swap_btn = gr.Button("⚡ Cargar / Cambiar modelo en caliente", variant="primary")
                refresh_runs_btn.click(fn=_refresh_runs, outputs=[runs_dd])
                swap_btn.click(
                    fn=_swap_model,
                    inputs=[runs_dd, manual_exp5_tb, manual_exp1_tb, manual_exp2_tb],
                    outputs=[status_md, true_label_dd, companion_labels_dd],
                )

                gr.Markdown("---")
                with gr.Row():
                    dataset_overview_md = gr.Markdown(
                        value=lambda: format_dataset_overview_markdown(fb_root),
                        elem_classes=["dataset-card"],
                    )
                refresh_dataset_btn = gr.Button("🔄 Actualizar conteo del dataset", size="sm")
                refresh_dataset_btn.click(
                    fn=lambda: format_dataset_overview_markdown(fb_root),
                    outputs=[dataset_overview_md],
                )

    return demo


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    auth_creds = _parse_auth_arg(args.auth)

    initial_bundle: LoadedModelBundle | None = None
    target_ckpt: Path | None = None
    candidates: list[RunCandidate] | None = None
    if args.run_dir is not None:
        ckpt_path = args.run_dir / "checkpoints" / "exp5_gmu_fusion.pt"
        target_ckpt = ckpt_path if ckpt_path.is_file() else args.run_dir
    else:
        pinned = load_active_checkpoint_pref(DEFAULT_ACTIVE_CKPT_FILE)
        is_patched_pref = DEFAULT_ACTIVE_CKPT_FILE.resolve() != _default_active_ckpt_path()
        if pinned is not None and (
            is_patched_pref
            or _is_within(pinned, DEFAULT_RUNS_DIR)
            or _is_within(pinned, DEFAULT_MODELS_DIR)
        ):
            target_ckpt = pinned
        else:
            candidates = discover_model_runs(runs_dir=DEFAULT_RUNS_DIR, models_dir=DEFAULT_MODELS_DIR)
            if candidates:
                target_ckpt = candidates[0].fusion_ckpt_path

    if target_ckpt is not None:
        try:
            initial_bundle = load_gmu_bundle(target_ckpt, device=args.device, runs_dir=DEFAULT_RUNS_DIR)
        except Exception as exc:
            print(f"[Aviso] No se pudo cargar el checkpoint inicial '{target_ckpt}': {exc}")
            initial_bundle = None

    if (
        args.run_dir is None
        and initial_bundle is not None
        and target_ckpt is not None
        and not DEFAULT_ACTIVE_CKPT_FILE.exists()
        and _should_persist_active_pref(DEFAULT_ACTIVE_CKPT_FILE, target_ckpt, DEFAULT_RUNS_DIR)
    ):
        save_active_checkpoint_pref(DEFAULT_ACTIVE_CKPT_FILE, target_ckpt)

    mgr = ModelManager(
        initial_bundle,
        active_ckpt_path=target_ckpt if initial_bundle is not None else None,
    )
    bridge = OllamaGemmaBridge(
        base_url=args.ollama_url,
        model=args.ollama_model,
        keep_alive=args.keep_alive,
    )
    demo = build_demo(
        model_manager=mgr,
        bridge=bridge,
        runs_dir=DEFAULT_RUNS_DIR,
        models_dir=DEFAULT_MODELS_DIR,
        feedback_dir=DEFAULT_FEEDBACK_DIR,
        active_ckpt_file=DEFAULT_ACTIVE_CKPT_FILE,
        device=args.device,
        initial_candidates=candidates,
    )
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=bool(args.share),
        auth=auth_creds,
        theme=gr.themes.Soft(),
        css=APP_CSS,
        footer_links=["gradio", "settings"],
        show_error=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

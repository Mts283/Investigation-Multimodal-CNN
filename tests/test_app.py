from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from PIL import Image


def test_build_demo_uses_gradio6_blocks_and_avoids_model_in_state(tmp_path: Path):
    import gradio as gr
    from app import ModelManager, build_demo, parse_args
    from src.gemma_bridge import OllamaStatus

    args = parse_args(["--port", "7865", "--device", "cpu", "--ollama-model", "gemma4:e4b"])
    assert args.port == 7865
    assert args.device == "cpu"
    assert args.ollama_model == "gemma4:e4b"

    fake_bundle = SimpleNamespace(
        run_id="2026-11-13_14-20-31",
        device="cpu",
        label_names=("pizza", "sushi"),
        warning_message="",
    )
    mgr = ModelManager(fake_bundle)

    class _FakeBridge:
        model = "gemma4:e4b"
        keep_alive = "2m"

        def check_health(self):
            return OllamaStatus(reachable=False, model_available=False, installed_models=[], message="offline")

        def unload_model(self):
            return True

    demo = build_demo(
        model_manager=mgr,
        bridge=_FakeBridge(),
        runs_dir=tmp_path / "runs",
        models_dir=tmp_path / "models",
        feedback_dir=tmp_path / "feedback",
    )
    assert isinstance(demo, gr.Blocks)
    assert getattr(gr, "__version__", "").startswith("6.")

    for comp in demo.blocks.values():
        if isinstance(comp, gr.State):
            assert comp.value is not fake_bundle


def test_app_helpers_format_audit_and_run_analysis(monkeypatch):
    from app import ModelManager, format_audit_markdown, handle_analyze
    from src.inference import PredictionResult

    fake_pred = PredictionResult(
        run_id="2026-11-13_14-20-31",
        top5=[("pizza", 0.55), ("lasagna", 0.25)],
        vision_top3=[("pizza", 0.60)],
        text_top3=[("lasagna", 0.45)],
        gate_text_pct=42.5,
        gate_vision_pct=57.5,
        text_present=True,
        cleaned_text="pasta with tomato",
        latency_ms=18.2,
        device_str="cuda",
        audit_source="stage1_heads",
    )
    md = format_audit_markdown(fake_pred, "pasta with tomato")
    assert "42.5%" in md and "57.5%" in md
    assert "60%" in md or "Baja confianza" in md

    monkeypatch.setattr("app.predict_food", lambda bundle, image, text, force_drop_text=False: fake_pred)
    fake_bundle = SimpleNamespace(run_id="2026-11-13_14-20-31", label_names=("pizza", "lasagna"))
    mgr = ModelManager(fake_bundle)
    img = Image.new("RGB", (64, 64), (100, 100, 100))

    outputs = list(
        handle_analyze(
            image=img,
            user_query="pasta con tomate",
            use_gemma=False,
            keep_alive="2m",
            think_mode=False,
            model_manager=mgr,
            bridge=None,
        )
    )
    last = outputs[-1]
    assert last[0] == {"pizza": 0.55, "lasagna": 0.25}
    assert "pasta with tomato" in last[1]
    assert isinstance(last[3], dict) and last[3]["run_id"] == "2026-11-13_14-20-31"


def test_main_boots_gracefully_when_initial_checkpoint_is_incomplete(tmp_path: Path, monkeypatch):
    import gradio as gr
    import torch
    from app import main
    from src.config import MultimodalExperimentConfig

    bad_run = tmp_path / "runs" / "2026-11-16_00-00-00"
    ckpt_dir = bad_run / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    cfg = MultimodalExperimentConfig(
        exp_id="exp5_gmu_fusion",
        description="GMU incomplete",
        modality="fusion",
        fusion_type="gmu",
        num_classes=4,
    )
    torch.save({"exp_id": "exp5_gmu_fusion", "config": cfg, "state_dict": {}}, ckpt_dir / "exp5_gmu_fusion.pt")

    launched = {}

    def _fake_launch(self, **kwargs):
        launched.update(kwargs)
        return None, "http://127.0.0.1:7860", ""

    monkeypatch.setattr("app.DEFAULT_RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr("app.DEFAULT_MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr("app.DEFAULT_FEEDBACK_DIR", tmp_path / "feedback")
    monkeypatch.setattr(gr.Blocks, "launch", _fake_launch)

    exit_code = main(["--run-dir", str(bad_run), "--device", "cpu"])
    assert exit_code == 0
    assert launched["server_port"] == 7860


def test_app_preserves_pinned_checkpoint_across_restart_and_refresh(tmp_path: Path, monkeypatch):
    import gradio as gr
    import torch
    import app as app_mod
    from app import load_active_checkpoint_pref, main, save_active_checkpoint_pref
    from src.config import MultimodalExperimentConfig

    runs_dir = tmp_path / "runs"
    for ts in ("2026-11-13_00-00-00", "2026-11-17_00-00-00"):
        cdir = runs_dir / ts / "checkpoints"
        cdir.mkdir(parents=True)
        cfg = MultimodalExperimentConfig(
            exp_id="exp5_gmu_fusion",
            description=ts,
            modality="fusion",
            fusion_type="gmu",
            num_classes=4,
        )
        torch.save(
            {
                "exp_id": "exp5_gmu_fusion",
                "config": cfg,
                "label_names": ["a", "b", "c", "d"],
                "state_dict": {},
            },
            cdir / "exp5_gmu_fusion.pt",
        )

    pinned_file = tmp_path / "active_checkpoint.json"
    old_ckpt = runs_dir / "2026-11-13_00-00-00" / "checkpoints" / "exp5_gmu_fusion.pt"
    new_ckpt = runs_dir / "2026-11-17_00-00-00" / "checkpoints" / "exp5_gmu_fusion.pt"
    save_active_checkpoint_pref(pinned_file, old_ckpt)
    assert load_active_checkpoint_pref(pinned_file) == old_ckpt.resolve()

    loaded_paths: list[Path] = []
    launched_demos: list[gr.Blocks] = []

    def _fake_load(fusion_ckpt_path, **kwargs):
        p = Path(fusion_ckpt_path)
        loaded_paths.append(p)
        return SimpleNamespace(
            run_id=p.parent.parent.name,
            device="cpu",
            label_names=("a", "b", "c", "d"),
            warning_message="",
        )

    def _fake_launch(self, **kwargs):
        launched_demos.append(self)
        return None, "http://127.0.0.1:7860", ""

    monkeypatch.setattr(app_mod, "DEFAULT_RUNS_DIR", runs_dir)
    monkeypatch.setattr(app_mod, "DEFAULT_MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(app_mod, "DEFAULT_FEEDBACK_DIR", tmp_path / "feedback")
    monkeypatch.setattr(app_mod, "DEFAULT_ACTIVE_CKPT_FILE", pinned_file)
    monkeypatch.setattr(app_mod, "load_gmu_bundle", _fake_load)
    monkeypatch.setattr(gr.Blocks, "launch", _fake_launch)

    assert main(["--device", "cpu"]) == 0
    assert loaded_paths == [old_ckpt.resolve()]

    demo = launched_demos[-1]
    runs_dds = [
        comp
        for comp in demo.blocks.values()
        if isinstance(comp, gr.Dropdown) and comp.label == "Checkpoints GMU detectados en runs/ y models/"
    ]
    assert len(runs_dds) == 1
    assert Path(runs_dds[0].value).resolve() == old_ckpt.resolve()

    # Add an even newer complete run on disk, then trigger _refresh_runs
    even_newer_dir = runs_dir / "2026-11-18_00-00-00" / "checkpoints"
    even_newer_dir.mkdir(parents=True)
    even_newer_ckpt = even_newer_dir / "exp5_gmu_fusion.pt"
    torch.save(
        {
            "exp_id": "exp5_gmu_fusion",
            "config": MultimodalExperimentConfig(
                exp_id="exp5_gmu_fusion",
                description="newest",
                modality="fusion",
                fusion_type="gmu",
                num_classes=4,
            ),
            "label_names": ["a", "b", "c", "d"],
            "state_dict": {},
        },
        even_newer_ckpt,
    )

    refresh_fn = next(f.fn for f in demo.fns.values() if f.fn.__name__ == "_refresh_runs")
    refreshed_dd = refresh_fn()
    choice_values = [val for _, val in refreshed_dd.choices]
    assert str(even_newer_ckpt) in choice_values
    assert Path(refreshed_dd.value).resolve() == old_ckpt.resolve()
    assert load_active_checkpoint_pref(pinned_file) == old_ckpt.resolve()

    # Explicit user hot-swap updates active_checkpoint.json
    swap_fn = next(f.fn for f in demo.fns.values() if f.fn.__name__ == "_swap_model")
    swap_fn(str(new_ckpt), "", "", "")
    assert loaded_paths[-1].resolve() == new_ckpt.resolve()
    assert load_active_checkpoint_pref(pinned_file) == new_ckpt.resolve()

    # --run-dir overrides on CLI without overwriting active_checkpoint.json
    assert main(["--run-dir", str(runs_dir / "2026-11-13_00-00-00"), "--device", "cpu"]) == 0
    assert loaded_paths[-1].resolve() == old_ckpt.resolve()
    assert load_active_checkpoint_pref(pinned_file) == new_ckpt.resolve()


def test_app_initializes_pref_when_absent_and_isolates_real_pref(tmp_path: Path, monkeypatch):
    import gradio as gr
    import torch
    import app as app_mod
    from app import load_active_checkpoint_pref, main
    from src.config import MultimodalExperimentConfig

    proj_root = tmp_path / "proj"
    real_pref = proj_root / "data" / "active_checkpoint.json"
    real_pref.parent.mkdir(parents=True)
    unrelated_ckpt = tmp_path / "other_runs" / "2026-11-10_00-00-00" / "checkpoints" / "exp5_gmu_fusion.pt"
    unrelated_ckpt.parent.mkdir(parents=True)
    unrelated_ckpt.write_bytes(b"stub")
    real_pref.write_text(f'{{"fusion_ckpt_path": "{unrelated_ckpt.as_posix()}"}}', encoding="utf-8")

    runs_dir = tmp_path / "runs"
    cdir = runs_dir / "2026-11-17_00-00-00" / "checkpoints"
    cdir.mkdir(parents=True)
    expected_ckpt = cdir / "exp5_gmu_fusion.pt"
    torch.save(
        {
            "exp_id": "exp5_gmu_fusion",
            "config": MultimodalExperimentConfig(
                exp_id="exp5_gmu_fusion",
                description="first",
                modality="fusion",
                fusion_type="gmu",
                num_classes=4,
            ),
            "label_names": ["a", "b", "c", "d"],
            "state_dict": {},
        },
        expected_ckpt,
    )

    loaded_paths: list[Path] = []
    monkeypatch.setattr(app_mod, "PROJECT_ROOT", proj_root)
    monkeypatch.setattr(app_mod, "DEFAULT_RUNS_DIR", runs_dir)
    monkeypatch.setattr(app_mod, "DEFAULT_MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(app_mod, "DEFAULT_FEEDBACK_DIR", tmp_path / "feedback")
    monkeypatch.setattr(app_mod, "DEFAULT_ACTIVE_CKPT_FILE", real_pref)
    monkeypatch.setattr(
        app_mod,
        "load_gmu_bundle",
        lambda path, **kwargs: (
            loaded_paths.append(Path(path)),
            SimpleNamespace(run_id="2026-11-17_00-00-00", device="cpu", label_names=("a", "b", "c", "d"), warning_message=""),
        )[1],
    )
    monkeypatch.setattr(gr.Blocks, "launch", lambda self, **kwargs: (None, "http://127.0.0.1:7860", ""))

    # Unpatched pref pointing outside DEFAULT_RUNS_DIR/DEFAULT_MODELS_DIR must be ignored and untouched
    assert main(["--device", "cpu"]) == 0
    assert loaded_paths == [expected_ckpt]
    assert load_active_checkpoint_pref(real_pref) == unrelated_ckpt.resolve()

    # Absent patched pref initializes on first boot
    fresh_pref = tmp_path / "fresh_active_checkpoint.json"
    monkeypatch.setattr(app_mod, "DEFAULT_ACTIVE_CKPT_FILE", fresh_pref)
    assert main(["--device", "cpu"]) == 0
    assert load_active_checkpoint_pref(fresh_pref) == expected_ckpt.resolve()


def test_app_path_and_pref_guards_handle_bad_json_and_invalid_paths(tmp_path: Path):
    from app import _is_within, load_active_checkpoint_pref

    malformed = tmp_path / "malformed.json"
    malformed.write_text("{not valid json", encoding="utf-8")
    assert load_active_checkpoint_pref(malformed) is None

    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x00")
    assert load_active_checkpoint_pref(bad_utf8) is None

    null_byte_pref = tmp_path / "null_byte.json"
    null_byte_pref.write_text('{"fusion_ckpt_path": "runs/bad\\u0000ckpt.pt"}', encoding="utf-8")
    assert load_active_checkpoint_pref(null_byte_pref) is None

    assert _is_within(Path("bad\x00path"), tmp_path) is False


def test_app_disambiguation_ui_audit_and_handler(tmp_path: Path):
    import gradio as gr
    from app import ModelManager, build_demo, format_audit_markdown, handle_analyze, handle_disambiguate
    from src.inference import PredictionResult
    from src.labels import UPMC_FOOD101_LABELS

    labels_122 = UPMC_FOOD101_LABELS + ("completo",)

    # 1. Audit markdown formats dynamic class count & confusable pair guidance
    pred_fries = PredictionResult(
        run_id="2026-11-17_18-28-16",
        top5=[("french_fries", 0.565), ("poutine", 0.332)],
        vision_top3=[("french_fries", 0.565), ("poutine", 0.332)],
        text_top3=[],
        gate_text_pct=49.6,
        gate_vision_pct=50.4,
        text_present=False,
        cleaned_text="",
        latency_ms=12.0,
        device_str="cpu",
        audit_source="stage1_heads",
    )
    md_fries = format_audit_markdown(pred_fries, "", num_classes=122, available_labels=labels_122)
    assert "122 clases" in md_fries
    assert "Papas fritas vs. Poutine" in md_fries

    pred_hot_dog = PredictionResult(
        run_id="2026-11-17_18-28-16",
        top5=[("hot_dog", 0.72), ("completo", 0.14)],
        vision_top3=[("hot_dog", 0.72), ("completo", 0.14)],
        text_top3=[],
        gate_text_pct=50.0,
        gate_vision_pct=50.0,
        text_present=False,
        cleaned_text="",
        latency_ms=11.0,
        device_str="cpu",
        audit_source="stage1_heads",
    )
    md_hd = format_audit_markdown(pred_hot_dog, "", num_classes=122, available_labels=labels_122)
    assert "Hot Dog clásico vs. Completo chileno" in md_hd

    # 2. handle_analyze preserves 4-tuple contract & handle_disambiguate passes English clue to predict
    predict_calls: list[tuple[str, bool]] = []

    class _StubManager(ModelManager):
        def __init__(self, bundle):
            super().__init__(bundle)

        def predict(self, image: Image.Image, text: str = "", force_drop_text: bool = False) -> PredictionResult:
            predict_calls.append((text, force_drop_text))
            if "palta" in text.lower() or "avocado" in text.lower():
                return PredictionResult(
                    run_id="2026-11-17_18-28-16",
                    top5=[("completo", 0.94), ("hot_dog", 0.03)],
                    vision_top3=[("hot_dog", 0.72)],
                    text_top3=[("completo", 0.97)],
                    gate_text_pct=62.0,
                    gate_vision_pct=38.0,
                    text_present=True,
                    cleaned_text=text,
                    latency_ms=10.5,
                    device_str="cpu",
                    audit_source="stage1_heads",
                )
            return pred_hot_dog

    fake_bundle = SimpleNamespace(
        run_id="2026-11-17_18-28-16",
        device="cpu",
        label_names=labels_122,
        warning_message="",
    )
    mgr = _StubManager(fake_bundle)
    img = Image.new("RGB", (64, 64), (150, 120, 80))

    analyze_outputs = list(
        handle_analyze(
            image=img,
            user_query="",
            use_gemma=False,
            keep_alive="2m",
            think_mode=False,
            model_manager=mgr,
            bridge=None,
        )
    )
    scores, audit_md, chat, state = analyze_outputs[-1]
    assert len(analyze_outputs[-1]) == 4
    assert scores["hot_dog"] == 0.72
    assert state["ambiguity"]["pair_id"] == "hot_dog_vs_completo"
    assert len(state["ambiguity"]["options"]) == 2

    disambig_outputs = list(
        handle_disambiguate(
            option_index=1,
            image=img,
            use_gemma=False,
            keep_alive="2m",
            think_mode=False,
            last_state=state,
            model_manager=mgr,
            bridge=None,
        )
    )
    d_scores, d_audit, d_chat, d_state, chosen_slug = disambig_outputs[-1]
    assert chosen_slug == "completo"
    assert d_scores["completo"] == 0.94
    assert "palta" in predict_calls[-1][0].lower()
    assert d_state["translated_text"] == predict_calls[-1][0]
    assert "completo" in d_audit

    # 3. build_demo includes interactive disambiguation buttons & avoids model in State
    demo = build_demo(
        model_manager=mgr,
        bridge=None,
        runs_dir=tmp_path / "runs",
        models_dir=tmp_path / "models",
        feedback_dir=tmp_path / "feedback",
    )
    btn_labels = [comp.value for comp in demo.blocks.values() if isinstance(comp, gr.Button)]
    assert "Opción A" in btn_labels and "Opción B" in btn_labels
    for comp in demo.blocks.values():
        if isinstance(comp, gr.State):
            assert comp.value is not fake_bundle


def test_app_renders_composed_plate_a_plus_b_and_suppresses_redundant_close_margin():
    from app import _serialize_prediction, format_audit_markdown
    from src.inference import PredictionResult
    from src.labels import UPMC_FOOD101_LABELS

    comp_payload = {
        "is_composed": True,
        "display_es": "Milanesa + Papas fritas",
        "summary_es": "Plato combinado detectado: Milanesa + Papas fritas",
        "composed_slugs": ["milanesa", "french_fries"],
        "primary": {
            "slug": "milanesa",
            "display_es": "Milanesa",
            "role": "main",
            "confidence": 0.52,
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
    }
    pred = PredictionResult(
        run_id="2026-11-19_23-22-00",
        top5=[("milanesa", 0.52), ("french_fries", 0.34)],
        vision_top3=[("milanesa", 0.55), ("french_fries", 0.31)],
        text_top3=[],
        gate_text_pct=45.0,
        gate_vision_pct=55.0,
        text_present=False,
        cleaned_text="",
        latency_ms=25.0,
        device_str="cuda",
        audit_source="aux_heads",
        visual_attributes=[("breaded_crispy_crust", 0.88), ("fried_potato_sticks", 0.81)],
        plate_composition=comp_payload,
    )
    md = format_audit_markdown(
        pred,
        "",
        num_classes=122,
        available_labels=UPMC_FOOD101_LABELS + ("milanesa", "milanesa_napolitana"),
    )
    assert "Plato combinado detectado (`A + B`)" in md
    assert "Milanesa + Papas fritas" in md
    assert "Texturas / atributos visuales" in md
    assert "Empanado o rebozado crujiente" in md
    assert "Margen cerrado" not in md

    serialized = _serialize_prediction(pred, "que es", "", num_classes=122)
    assert serialized["plate_composition"] == comp_payload
    assert len(serialized["visual_attributes"]) == 2


def test_app_multidish_banner_abcd_region_ambiguity_and_feedback_set_resolution(tmp_path: Path):
    import gradio as gr
    from app import ModelManager, build_demo, format_audit_markdown, resolve_feedback_labels
    from src.inference import PredictionResult
    from src.labels import UPMC_FOOD101_LABELS

    labels_122 = UPMC_FOOD101_LABELS + ("milanesa", "empanadas")

    # 1. Dynamic A + B + C + D banner + region_predictions ambiguity check
    pred_abcd = PredictionResult(
        run_id="2026-11-19_23-22-00",
        top5=[("milanesa", 0.42), ("french_fries", 0.21), ("caesar_salad", 0.14), ("empanadas", 0.09)],
        vision_top3=[("milanesa", 0.45)],
        text_top3=[],
        gate_text_pct=0.0,
        gate_vision_pct=100.0,
        text_present=False,
        cleaned_text="",
        latency_ms=20.0,
        device_str="cuda",
        audit_source="aux_heads",
        plate_composition={
            "is_composed": True,
            "display_es": "Milanesa + Papas fritas + Ensalada César + Empanadas",
            "summary_es": "Plato combinado",
            "composed_slugs": ["milanesa", "french_fries", "caesar_salad", "empanadas"],
            "primary": {"slug": "milanesa", "display_es": "Milanesa", "role": "main", "confidence": 0.85, "region_es": "arriba a la izquierda"},
            "accompaniments": [
                {"slug": "french_fries", "display_es": "Papas fritas", "role": "side", "confidence": 0.82, "region_es": "arriba a la derecha"},
                {"slug": "caesar_salad", "display_es": "Ensalada César", "role": "side", "confidence": 0.77, "region_es": "abajo a la izquierda"},
                {"slug": "empanadas", "display_es": "Empanadas", "role": "shared", "confidence": 0.75, "region_es": "abajo a la derecha"},
            ],
        },
    )
    md_abcd = format_audit_markdown(pred_abcd, "", num_classes=122, available_labels=labels_122)
    assert "Plato combinado detectado (`A + B + C + D`)" in md_abcd
    assert "(C)" in md_abcd and "(D)" in md_abcd

    pred_mila_region = PredictionResult(
        run_id="2026-11-19_23-22-00",
        top5=[("fish_and_chips", 0.799), ("lobster_roll_sandwich", 0.028)],
        vision_top3=[("fish_and_chips", 0.799)],
        text_top3=[],
        gate_text_pct=0.0,
        gate_vision_pct=100.0,
        text_present=False,
        cleaned_text="",
        latency_ms=15.0,
        device_str="cuda",
        audit_source="aux_heads",
        region_predictions={"top_right": [("milanesa", 0.194), ("fish_and_chips", 0.262)]},
    )
    md_amb = format_audit_markdown(pred_mila_region, "", num_classes=122, available_labels=labels_122)
    assert "Milanesa vs. Fish and Chips" in md_amb

    # 2. resolve_feedback_labels auto-prefills set on Acertó and validates manual set on Falló
    composed_state = {
        "gmu_top1": "french_fries",
        "plate_composition": pred_abcd.plate_composition,
    }
    p_ok, c_ok = resolve_feedback_labels(True, None, [], composed_state)
    assert p_ok == "milanesa"
    assert c_ok == ["french_fries", "caesar_salad", "empanadas"]

    p_wrong_empty, c_wrong_empty = resolve_feedback_labels(False, "", ["french_fries"], composed_state)
    assert p_wrong_empty == "" and c_wrong_empty == []

    p_wrong, c_wrong = resolve_feedback_labels(False, "Milanesa", ["French Fries", "Caesar Salad", "milanesa"], composed_state)
    assert p_wrong == "milanesa"
    assert c_wrong == ["french_fries", "caesar_salad"]

    # 3. build_demo contains multiselect companion dropdown
    fake_bundle = SimpleNamespace(run_id="r1", device="cpu", label_names=labels_122, warning_message="")
    demo = build_demo(
        model_manager=ModelManager(fake_bundle),
        bridge=None,
        runs_dir=tmp_path / "runs",
        models_dir=tmp_path / "models",
        feedback_dir=tmp_path / "feedback",
    )
    multi_dds = [
        comp
        for comp in demo.blocks.values()
        if isinstance(comp, gr.Dropdown) and getattr(comp, "multiselect", False)
    ]
    assert len(multi_dds) == 1
    assert "B, C, D" in str(multi_dds[0].label)


def test_app_redesign_verdict_dataset_overview_and_blind_web_research(tmp_path: Path, monkeypatch) -> None:
    import io
    import json
    from types import SimpleNamespace
    import gradio as gr
    from PIL import Image

    from app import (
        ModelManager,
        build_demo,
        format_dataset_overview_markdown,
        format_verdict_markdown,
        handle_analyze,
        handle_web_research_retry,
    )
    from src.inference import PredictionResult
    from src.labels import UPMC_FOOD101_LABELS

    # 1. format_verdict_markdown across solo / composed / ambiguous / web-refined states
    assert "Resultado Principal" in format_verdict_markdown(None)

    verdict_high = format_verdict_markdown(
        {
            "top5": [("milanesa", 0.91), ("pork_chop", 0.03)],
            "visual_attributes": [("breaded_crispy_crust", 0.88)],
        }
    )
    assert "Alta confianza" in verdict_high and "91.0%" in verdict_high

    verdict_composed = format_verdict_markdown(
        {
            "top5": [("milanesa", 0.68), ("french_fries", 0.21)],
            "plate_composition": {
                "is_composed": True,
                "display_es": "Milanesa + Papas fritas",
                "summary_es": "Plato principal a la izquierda y acompañamiento a la derecha.",
            },
            "web_research": {"triggered": True, "distilled_clue": "breaded beef cutlet"},
        }
    )
    assert "Plato combinado: **Milanesa + Papas fritas**" in verdict_composed
    assert "Refinado con búsqueda web ciega" in verdict_composed

    # 2. format_dataset_overview_markdown on temp JSONL feedback dir
    fb_dir = tmp_path / "fb_overview"
    fb_dir.mkdir()
    rows = [{"true_label": "completo"} for _ in range(3)] + [{"true_label": "milanesa"} for _ in range(2)]
    (fb_dir / "feedback.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows),
        encoding="utf-8",
    )
    overview_md = format_dataset_overview_markdown(fb_dir, target_per_class=300)
    assert "Clases regionales (`49`)" in overview_md
    assert "completo" in overview_md and "**3**" in overview_md

    # 3. handle_analyze triggers blind web search when uncertain and skips when confident
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CSE_ID", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    class _FakeResp:
        def __init__(self, body: str):
            self._buf = io.BytesIO(body.encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.getvalue()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_web_opener(req, timeout=None):
        if "wikipedia.org" in req.full_url:
            return _FakeResp(
                json.dumps(
                    {
                        "query": {
                            "search": [
                                {
                                    "title": "Milanesa",
                                    "snippet": "Thin breaded beef cutlet coated in fine pan rallado breadcrumbs.",
                                }
                            ]
                        }
                    }
                )
            )
        return _FakeResp(json.dumps({"meals": None}))

    class _RecordingManager(ModelManager):
        def __init__(self, labels, *, uncertain: bool = True):
            super().__init__(SimpleNamespace(run_id="r_web", device="cpu", label_names=labels, warning_message=""))
            self.calls: list[str] = []
            self.uncertain = uncertain

        def predict(self, image, text: str, force_drop_text: bool = False):
            self.calls.append(text)
            if self.uncertain and len(self.calls) == 1:
                return PredictionResult(
                    run_id="r_web",
                    top5=[("milanesa", 0.51), ("fish_and_chips", 0.42)],
                    vision_top3=[("milanesa", 0.51), ("fish_and_chips", 0.42)],
                    text_top3=[],
                    gate_text_pct=15.0,
                    gate_vision_pct=85.0,
                    text_present=bool(text),
                    cleaned_text=text,
                    latency_ms=10.0,
                    device_str="cpu",
                    audit_source="aux_heads",
                    visual_attributes=[("breaded_crispy_crust", 0.89)],
                )
            return PredictionResult(
                run_id="r_web",
                top5=[("milanesa", 0.91), ("fish_and_chips", 0.04)],
                vision_top3=[("milanesa", 0.89)],
                text_top3=[("milanesa", 0.92)],
                gate_text_pct=45.0,
                gate_vision_pct=55.0,
                text_present=bool(text),
                cleaned_text=text,
                latency_ms=11.0,
                device_str="cpu",
                audit_source="aux_heads",
                visual_attributes=[("breaded_crispy_crust", 0.89)],
            )

    labels_122 = UPMC_FOOD101_LABELS + ("milanesa", "completo")
    img = Image.new("RGB", (64, 64), (180, 120, 60))

    uncertain_mgr = _RecordingManager(labels_122, uncertain=True)
    steps = list(
        handle_analyze(
            image=img,
            user_query="",
            use_gemma=False,
            keep_alive="2m",
            think_mode=False,
            model_manager=uncertain_mgr,
            bridge=None,
            use_web_research=True,
            web_opener=_fake_web_opener,
        )
    )
    assert len(uncertain_mgr.calls) == 2
    assert uncertain_mgr.calls[1] != ""
    final_scores, _, _, final_state = steps[-1]
    assert final_scores["milanesa"] == 0.91
    assert final_state["web_research"]["triggered"] is True

    confident_mgr = _RecordingManager(labels_122, uncertain=False)
    list(
        handle_analyze(
            image=img,
            user_query="",
            use_gemma=False,
            keep_alive="2m",
            think_mode=False,
            model_manager=confident_mgr,
            bridge=None,
            use_web_research=True,
            web_opener=_fake_web_opener,
        )
    )
    assert len(confident_mgr.calls) == 1

    # 4. handle_web_research_retry forces blind search on demand
    retry_steps = list(
        handle_web_research_retry(
            image=img,
            use_gemma=False,
            keep_alive="2m",
            think_mode=False,
            last_state={"raw_query": "", "translated_text": "", "top5": [("milanesa", 0.85)], "label_names": list(labels_122)},
            model_manager=confident_mgr,
            bridge=None,
            web_opener=_fake_web_opener,
        )
    )
    _, _, _, retry_state, web_md = retry_steps[-1]
    assert retry_state["web_research"]["triggered"] is True
    assert "Investigación Web Ciega" in web_md

    # 5. build_demo exposes 3 tabs + blind web research controls
    demo = build_demo(
        model_manager=confident_mgr,
        bridge=None,
        runs_dir=tmp_path / "runs",
        models_dir=tmp_path / "models",
        feedback_dir=fb_dir,
    )
    tab_labels = [getattr(b, "label", "") for b in demo.blocks.values() if isinstance(b, gr.Tab)]
    assert any("Identificar Comida" in t for t in tab_labels)
    assert any("Laboratorio Puro" in t for t in tab_labels)
    assert any("Modelos y Base de Datos" in t for t in tab_labels)
    btn_values = [getattr(b, "value", "") for b in demo.blocks.values() if isinstance(b, gr.Button)]
    assert any("Investigar en Google/Web" in str(v) for v in btn_values)
    assert any("Principal bien, adicionales mal" in str(v) for v in btn_values)


def test_partial_feedback_button_autofill_and_web_harm_protection(tmp_path: Path):
    import gradio as gr
    from app import (
        ModelManager,
        build_demo,
        handle_analyze,
        resolve_feedback_submission,
    )
    from src.inference import PredictionResult
    from src.labels import UPMC_FOOD101_LABELS

    composed_state = {
        "gmu_top1": "hamburger",
        "plate_composition": {
            "is_composed": True,
            "primary": {"slug": "hamburger"},
            "accompaniments": [
                {"slug": "shepherd_s_pie"},
                {"slug": "morcilla"},
                {"slug": "alfajores"},
            ],
        },
    }

    # 1. 1-click partial feedback: user left bogus auto-filled chips untouched and clicked 🟡 button -> rejects all
    p1, comp1, rej1, ok1 = resolve_feedback_submission(
        "partial_companions_wrong",
        "hamburger",
        ["shepherd_s_pie", "morcilla", "alfajores"],
        composed_state,
    )
    assert (p1, ok1) == ("hamburger", True)
    assert comp1 == []
    assert rej1 == ["shepherd_s_pie", "morcilla", "alfajores"]

    # 2. Edited chips: user kept french_fries, deleted fish_and_chips -> saves french_fries and rejects fish_and_chips
    p2, comp2, rej2, ok2 = resolve_feedback_submission(
        "partial_companions_wrong",
        "milanesa",
        ["french_fries"],
        {
            "gmu_top1": "milanesa",
            "plate_composition": {
                "is_composed": True,
                "primary": {"slug": "milanesa"},
                "accompaniments": [{"slug": "french_fries"}, {"slug": "fish_and_chips"}],
            },
        },
    )
    assert (p2, ok2) == ("milanesa", True)
    assert comp2 == ["french_fries"]
    assert rej2 == ["fish_and_chips"]

    # 3. Live web search protection: noisy flip must keep pred_before while streaming live URLs
    class _HarmfulWebManager(ModelManager):
        def __init__(self):
            super().__init__(
                SimpleNamespace(
                    run_id="r_protect",
                    device="cpu",
                    label_names=UPMC_FOOD101_LABELS + ("guiso_de_mondongo", "morcilla"),
                    warning_message="",
                )
            )
            self.calls = 0

        def predict(self, image, text: str, force_drop_text: bool = False):
            self.calls += 1
            if self.calls == 1:
                return PredictionResult(
                    run_id="r_protect",
                    top5=[("guiso_de_mondongo", 0.48), ("locro", 0.25)],
                    vision_top3=[("guiso_de_mondongo", 0.48)],
                    text_top3=[],
                    gate_text_pct=0.0,
                    gate_vision_pct=100.0,
                    text_present=bool(text),
                    cleaned_text=text,
                    latency_ms=10.0,
                    device_str="cpu",
                    audit_source="aux_heads",
                )
            return PredictionResult(
                run_id="r_protect",
                top5=[("morcilla", 0.34), ("guiso_de_mondongo", 0.29)],
                vision_top3=[("guiso_de_mondongo", 0.48)],
                text_top3=[("morcilla", 0.41)],
                gate_text_pct=52.0,
                gate_vision_pct=48.0,
                text_present=bool(text),
                cleaned_text=text,
                latency_ms=11.0,
                device_str="cpu",
                audit_source="aux_heads",
            )

    def _noisy_opener(req, timeout=None):
        import io
        import json

        if "es.wikipedia.org" in req.full_url:
            body = json.dumps(
                {
                    "query": {
                        "search": [
                            {
                                "title": "Locro norteño",
                                "snippet": "Locro argentino tradicional con maiz.",
                            }
                        ]
                    }
                }
            ).encode("utf-8")
            return type(
                "_R",
                (),
                {
                    "__enter__": lambda s: s,
                    "__exit__": lambda *a: False,
                    "read": lambda s: body,
                },
            )()
        empty = json.dumps({"query": {"search": []}, "meals": None}).encode("utf-8")
        return type(
            "_R",
            (),
            {
                "__enter__": lambda s: s,
                "__exit__": lambda *a: False,
                "read": lambda s: empty,
            },
        )()

    mgr = _HarmfulWebManager()
    img = Image.new("RGB", (64, 64), (150, 80, 40))
    steps = list(
        handle_analyze(
            image=img,
            user_query="",
            use_gemma=False,
            keep_alive="2m",
            think_mode=False,
            model_manager=mgr,
            bridge=None,
            use_web_research=True,
            web_opener=_noisy_opener,
        )
    )
    assert len(steps) >= 3  # streamed live search progress before final result
    assert any("es.wikipedia.org/wiki/Locro" in str(st[3].get("web_research_md", "")) for st in steps[:-1])
    final_scores, _, _, final_state = steps[-1]
    assert list(final_scores.keys())[0] == "guiso_de_mondongo"
    assert final_state["web_research"]["accepted"] is False

    # 4. Verify analyze output targets include true_label_dd auto-fill
    demo = build_demo(
        model_manager=mgr,
        bridge=None,
        runs_dir=tmp_path / "runs",
        models_dir=tmp_path / "models",
        feedback_dir=tmp_path / "fb",
    )
    dd_labels = [getattr(b, "label", "") for b in demo.blocks.values() if isinstance(b, gr.Dropdown)]
    assert any("Plato principal A" in str(lbl) for lbl in dd_labels)
    assert not any(isinstance(b, gr.Audio) for b in demo.blocks.values())
    acc_labels = [str(getattr(b, "label", "")) for b in demo.blocks.values() if isinstance(b, gr.Accordion)]
    assert not any("Dictado por voz" in lbl for lbl in acc_labels)


def test_swap_preserves_old_bundle_on_invalid_path_and_verdict_respects_rejected_web(tmp_path: Path, monkeypatch):
    import pytest
    from app import ModelManager, format_audit_markdown, format_verdict_markdown, parse_args
    from src.inference import PredictionResult

    # 1. parse_args honors OLLAMA_HOST / OLLAMA_MODEL without mutating env defaults
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11499")
    monkeypatch.setenv("OLLAMA_MODEL", "custom-gemma")
    ns = parse_args([])
    assert ns.ollama_url == "http://127.0.0.1:11499"
    assert ns.ollama_model == "custom-gemma"

    # 2. Invalid hot-swap checkpoint keeps existing bundle intact
    sentinel_bundle = SimpleNamespace(run_id="keep_me", label_names=("pizza",))
    mgr = ModelManager(sentinel_bundle)
    with pytest.raises(FileNotFoundError):
        mgr.swap(tmp_path / "missing_ckpt.pt")
    assert mgr.get() is sentinel_bundle

    # 3. Rejected web search does not render "Refinado con búsqueda web ciega" badge
    md_rej = format_verdict_markdown(
        {
            "top5": [("milanesa", 0.55), ("fish_and_chips", 0.25)],
            "web_research": {"triggered": True, "distilled_clue": "some clue", "accepted": False},
        }
    )
    assert "Refinado con búsqueda web ciega" not in md_rej

    # 4. Vision branch N/A does not say "(sin texto)"
    pred_empty_branches = PredictionResult(
        run_id="r",
        device_str="cpu",
        latency_ms=1.0,
        cleaned_text="",
        text_present=False,
        gate_text_pct=0.0,
        gate_vision_pct=100.0,
        top5=[("pizza", 0.9)],
        vision_top3=[],
        text_top3=[],
        audit_source="stage1_heads",
    )
    audit_md = format_audit_markdown(pred_empty_branches)
    assert "**Solo Visión (`exp1`):** `N/A`\n" in audit_md


def test_parse_args_and_main_forward_share_and_auth_to_launch(tmp_path: Path, monkeypatch):
    import gradio as gr
    import pytest
    import app as app_mod
    from app import _parse_auth_arg, main, parse_args

    default_args = parse_args([])
    assert default_args.share is False
    assert default_args.auth is None

    shared_args = parse_args(["--share", "--auth", "amigo:clave123"])
    assert shared_args.share is True
    assert shared_args.auth == "amigo:clave123"

    for bad_auth in ("sin_dos_puntos", ":clave", "amigo:"):
        with pytest.raises(SystemExit):
            _parse_auth_arg(bad_auth)
        with pytest.raises(SystemExit):
            main(["--auth", bad_auth])

    launched: dict[str, object] = {}

    def _fake_launch(self, **kwargs):
        launched.clear()
        launched.update(kwargs)
        return None, "http://127.0.0.1:7860", "https://example.gradio.live" if kwargs.get("share") else ""

    monkeypatch.setattr(app_mod, "DEFAULT_RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(app_mod, "DEFAULT_MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(app_mod, "DEFAULT_FEEDBACK_DIR", tmp_path / "feedback")
    monkeypatch.setattr(app_mod, "DEFAULT_ACTIVE_CKPT_FILE", tmp_path / "active_checkpoint.json")
    monkeypatch.setattr(gr.Blocks, "launch", _fake_launch)

    assert main(["--device", "cpu"]) == 0
    assert launched["share"] is False
    assert launched["auth"] is None

    assert main(["--device", "cpu", "--share", "--auth", "amigo:clave123"]) == 0
    assert launched["share"] is True
    assert launched["auth"] == ("amigo", "clave123")



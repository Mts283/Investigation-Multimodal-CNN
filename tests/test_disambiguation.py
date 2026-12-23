from __future__ import annotations

from src.disambiguation import (
    CONFUSABLE_PAIRS,
    EXTRA_CLASS_INGREDIENT_PROFILES,
    analyze_prediction_ambiguity,
    build_disambiguation_query,
    format_gemma_disambiguation_guidance,
    serialize_ambiguity_report,
)
from src.labels import UPMC_FOOD101_LABELS


def test_disambiguation_matches_confusable_fries_poutine_and_fish_and_chips():
    labels_122 = UPMC_FOOD101_LABELS + ("completo",)

    # feedback.jsonl:5 case: french_fries 56.5% vs poutine 33.2%
    rep_fries_poutine = analyze_prediction_ambiguity(
        top5=[
            ("french_fries", 0.565),
            ("poutine", 0.332),
            ("clam_chowder", 0.003),
            ("risotto", 0.003),
            ("waffles", 0.002),
        ],
        vision_top3=[("french_fries", 0.565), ("poutine", 0.332), ("clam_chowder", 0.003)],
        text_top3=[],
        text_present=False,
        available_labels=labels_122,
    )
    assert rep_fries_poutine.matched_pair is not None
    assert rep_fries_poutine.matched_pair.pair_id == "french_fries_vs_poutine"
    assert rep_fries_poutine.is_close_margin is True
    assert rep_fries_poutine.is_low_confidence is True

    # feedback.jsonl:2 case: confident poutine 83.4% with french_fries 0.3%
    rep_confident_poutine = analyze_prediction_ambiguity(
        top5=[
            ("poutine", 0.834),
            ("nachos", 0.055),
            ("waffles", 0.005),
            ("tortilla_de_patatas", 0.003),
            ("french_fries", 0.003),
        ],
        vision_top3=[("poutine", 0.834)],
        text_top3=[],
        text_present=False,
        available_labels=labels_122,
    )
    assert rep_confident_poutine.matched_pair is None
    assert rep_confident_poutine.is_close_margin is False

    # feedback.jsonl:4 case: french_fries 53.7% vs fish_and_chips 14.0%
    rep_fries_fish = analyze_prediction_ambiguity(
        top5=[
            ("french_fries", 0.537),
            ("fish_and_chips", 0.140),
            ("gnocchi", 0.026),
            ("macaroni_and_cheese", 0.018),
            ("shepherd_s_pie", 0.010),
        ],
        vision_top3=[("french_fries", 0.537)],
        text_top3=[],
        text_present=False,
        available_labels=labels_122,
    )
    assert rep_fries_fish.matched_pair is not None
    assert rep_fries_fish.matched_pair.pair_id == "french_fries_vs_fish_and_chips"


def test_disambiguation_hot_dog_vs_completo_respects_available_labels_and_confidence():
    labels_122 = UPMC_FOOD101_LABELS + ("completo",)

    # 1. Ambiguous hot_dog vs completo when both classes exist in active model
    rep_pair = analyze_prediction_ambiguity(
        top5=[("hot_dog", 0.72), ("completo", 0.11), ("choripan", 0.04)],
        vision_top3=[("hot_dog", 0.72)],
        text_top3=[],
        text_present=False,
        available_labels=labels_122,
    )
    assert rep_pair.matched_pair is not None
    assert rep_pair.matched_pair.pair_id == "hot_dog_vs_completo"

    # 2. High visual overlap solo-image fallback (< 0.75) even without partner in top-5
    rep_solo = analyze_prediction_ambiguity(
        top5=[("hot_dog", 0.70), ("hamburger", 0.08)],
        vision_top3=[("hot_dog", 0.70)],
        text_top3=[],
        text_present=False,
        available_labels=labels_122,
    )
    assert rep_solo.matched_pair is not None
    assert rep_solo.matched_pair.pair_id == "hot_dog_vs_completo"

    # 3. Does NOT suggest completo when active checkpoint only has the 101 UPMC classes
    rep_101_only = analyze_prediction_ambiguity(
        top5=[("hot_dog", 0.70), ("hamburger", 0.08)],
        vision_top3=[("hot_dog", 0.70)],
        text_top3=[],
        text_present=False,
        available_labels=UPMC_FOOD101_LABELS,
    )
    assert rep_101_only.matched_pair is None

    # 4. Very confident hot_dog (0.95) with negligible completo (0.01) stays clean
    rep_confident = analyze_prediction_ambiguity(
        top5=[("hot_dog", 0.95), ("completo", 0.01)],
        vision_top3=[("hot_dog", 0.95)],
        text_top3=[],
        text_present=False,
        available_labels=labels_122,
    )
    assert rep_confident.matched_pair is None


def test_disambiguation_unlisted_close_pair_helpers_and_extra_profiles():
    labels_122 = UPMC_FOOD101_LABELS + ("completo", "choripan", "chorizo", "milanesa", "milanesa_napolitana")

    # Unlisted close pair + modality conflict
    rep_unlisted = analyze_prediction_ambiguity(
        top5=[("pizza", 0.52), ("lasagna", 0.35), ("bruschetta", 0.05)],
        vision_top3=[("pizza", 0.60)],
        text_top3=[("lasagna", 0.55)],
        text_present=True,
        available_labels=labels_122,
    )
    assert rep_unlisted.matched_pair is None
    assert rep_unlisted.is_close_margin is True
    assert rep_unlisted.is_low_confidence is True
    assert rep_unlisted.modality_conflict is True

    gemma_close = format_gemma_disambiguation_guidance(rep_unlisted)
    assert "Margen cerrado" in gemma_close and "pizza" in gemma_close and "lasagna" in gemma_close

    # Helper serialization, query building & guidance for matched pair
    rep_fries = analyze_prediction_ambiguity(
        top5=[("french_fries", 0.565), ("poutine", 0.332)],
        available_labels=labels_122,
    )
    serialized = serialize_ambiguity_report(rep_fries)
    assert serialized["pair_id"] == "french_fries_vs_poutine"
    assert len(serialized["options"]) == 2
    gemma_pair = format_gemma_disambiguation_guidance(rep_fries)
    assert "Papas fritas vs. Poutine" in gemma_pair
    assert "gravy" in gemma_pair.lower()

    q1 = build_disambiguation_query("", "plain crispy salted french fries")
    assert q1 == "plain crispy salted french fries"
    q2 = build_disambiguation_query("homemade potatoes", "plain crispy salted french fries")
    assert q2 == "plain crispy salted french fries | homemade potatoes"
    assert build_disambiguation_query(q2, "plain crispy salted french fries") == q2

    assert len(CONFUSABLE_PAIRS) == 35
    assert "completo" in EXTRA_CLASS_INGREDIENT_PROFILES
    pair_ids = {p.pair_id for p in CONFUSABLE_PAIRS}
    for expected_pair in (
        "batatas_fritas_vs_french_fries",
        "papas_al_horno_vs_french_fries",
        "canelones_vs_lasagna",
        "sorrentinos_vs_ravioli",
        "tortellini_vs_ravioli",
        "fettuccine_alfredo_vs_spaghetti_carbonara",
        "polenta_argentina_vs_locro",
        "chocotorta_vs_tiramisu",
        "selva_negra_vs_chocolate_cake",
        "pasta_frola_vs_apple_pie",
    ):
        assert expected_pair in pair_ids

    from scripts.collect_feedback_samples import NEW_DISH_CATALOG
    from src.disambiguation import CULINARY_DESCRIPTIONS_ES, format_culinary_reference_notes

    for stew_slug in ("guiso_de_lentejas", "guiso_de_fideos", "guiso_de_mondongo"):
        assert stew_slug in EXTRA_CLASS_INGREDIENT_PROFILES
        assert stew_slug in CULINARY_DESCRIPTIONS_ES

    assert set(NEW_DISH_CATALOG.keys()).issubset(EXTRA_CLASS_INGREDIENT_PROFILES.keys())
    for slug in NEW_DISH_CATALOG:
        prof = EXTRA_CLASS_INGREDIENT_PROFILES[slug]
        assert {"ingredients", "preparations", "descriptions"}.issubset(prof.keys())
        assert len(prof["ingredients"]) >= 5
        assert len(prof["preparations"]) >= 2
        assert len(prof["descriptions"]) >= 3
        assert len({d.strip().lower() for d in prof["descriptions"]}) == len(prof["descriptions"])
        assert slug in CULINARY_DESCRIPTIONS_ES and CULINARY_DESCRIPTIONS_ES[slug].strip()
    for enriched_slug in (
        "alfajores",
        "asado",
        "cazuela",
        "cookies",
        "coxinha",
        "feijoada",
        "gazpacho",
        "locro",
        "morcilla",
        "pao_de_queijo",
        "pastel_de_choclo",
        "pulpo_a_la_gallega",
        "shepherd_s_pie",
    ):
        prof = EXTRA_CLASS_INGREDIENT_PROFILES[enriched_slug]
        assert len(prof["ingredients"]) >= 6
        assert len(prof["preparations"]) >= 3
        assert len(prof["descriptions"]) >= 4
    completo_ing = " ".join(EXTRA_CLASS_INGREDIENT_PROFILES["completo"]["ingredients"]).lower()
    assert "palta" in completo_ing or "avocado" in completo_ing

    for mila_slug in ("milanesa", "milanesa_napolitana"):
        prof = EXTRA_CLASS_INGREDIENT_PROFILES[mila_slug]
        assert len(prof["ingredients"]) >= 8
        assert len(prof["preparations"]) >= 4
        assert len(prof["descriptions"]) >= 6
        assert mila_slug in CULINARY_DESCRIPTIONS_ES
    assert "fish_and_chips" in CULINARY_DESCRIPTIONS_ES

    mila_text = " ".join(
        EXTRA_CLASS_INGREDIENT_PROFILES["milanesa"]["ingredients"]
        + EXTRA_CLASS_INGREDIENT_PROFILES["milanesa"]["descriptions"]
    ).lower()
    napo_text = " ".join(
        EXTRA_CLASS_INGREDIENT_PROFILES["milanesa_napolitana"]["ingredients"]
        + EXTRA_CLASS_INGREDIENT_PROFILES["milanesa_napolitana"]["descriptions"]
    ).lower()
    assert "breadcrumbs" in mila_text and "garlic" in mila_text and "parsley" in mila_text and "lemon" in mila_text
    assert "tomato" in napo_text and "ham" in napo_text and "mozzarella" in napo_text and "oregano" in napo_text

    ref = format_culinary_reference_notes(["milanesa", "fish_and_chips", "milanesa_napolitana"])
    assert "pan rallado" in ref.lower() and "mozzarella" in ref.lower() and "bacalao" in ref.lower()
    fries_ref = format_culinary_reference_notes(["french_fries"])
    assert "papas fritas" in fries_ref.lower() and "gravy" in fries_ref.lower()
    filtered_ref = format_culinary_reference_notes(["hot_dog", "completo"], available_labels=UPMC_FOOD101_LABELS)
    assert "Hot Dog" in filtered_ref and "Completo chileno" not in filtered_ref
    assert format_culinary_reference_notes(["nonexistent_dish_xyz"]) == ""


def test_disambiguation_new_confusable_pairs_and_region_crop_overlap():
    labels_122 = UPMC_FOOD101_LABELS + (
        "completo",
        "croquetas",
        "empanadas",
        "milanesa",
        "milanesa_napolitana",
        "tortilla_de_patatas",
    )

    # 1. Real milanesa+fries case: fish_and_chips 0.799 full frame, top_left fries 0.648, top_right milanesa 0.194
    # Step 2b prioritizes high_visual_overlap=True (milanesa_vs_fish_and_chips) over side-crop french_fries
    rep_milanesa_region = analyze_prediction_ambiguity(
        top5=[("fish_and_chips", 0.799), ("lobster_roll_sandwich", 0.028), ("fried_calamari", 0.022)],
        vision_top3=[("fish_and_chips", 0.799)],
        text_top3=[],
        text_present=False,
        available_labels=labels_122,
        region_predictions={
            "top_left": [("french_fries", 0.648), ("fish_and_chips", 0.186)],
            "top_right": [("fish_and_chips", 0.262), ("milanesa", 0.194)],
        },
    )
    assert rep_milanesa_region.matched_pair is not None
    assert rep_milanesa_region.matched_pair.pair_id == "milanesa_vs_fish_and_chips"
    assert "fish" not in rep_milanesa_region.matched_pair.options[0].prompt_en.lower()

    # 2. Tortilla de patatas vs omelette, croquetas vs falafel, empanadas vs samosa
    rep_tortilla = analyze_prediction_ambiguity(
        top5=[("omelette", 0.435), ("tortilla_de_patatas", 0.150)],
        available_labels=labels_122,
    )
    assert rep_tortilla.matched_pair is not None
    assert rep_tortilla.matched_pair.pair_id == "tortilla_de_patatas_vs_omelette"

    rep_croq = analyze_prediction_ambiguity(
        top5=[("falafel", 0.483), ("croquetas", 0.157)],
        available_labels=labels_122,
    )
    assert rep_croq.matched_pair is not None
    assert rep_croq.matched_pair.pair_id == "croquetas_vs_falafel"

    rep_emp = analyze_prediction_ambiguity(
        top5=[("empanadas", 0.520), ("samosa", 0.140)],
        available_labels=labels_122,
    )
    assert rep_emp.matched_pair is not None
    assert rep_emp.matched_pair.pair_id == "empanadas_vs_samosa"

    # 3. Newly added confusable pairs
    labels_plus = labels_122 + ("alfajores",)
    rep_alfa = analyze_prediction_ambiguity(
        top5=[("macarons", 0.44), ("alfajores", 0.22)],
        available_labels=labels_plus,
    )
    assert rep_alfa.matched_pair is not None
    assert rep_alfa.matched_pair.pair_id == "alfajores_vs_macarons"

    rep_pho = analyze_prediction_ambiguity(
        top5=[("ramen", 0.48), ("pho", 0.36)],
        available_labels=labels_plus,
    )
    assert rep_pho.matched_pair is not None
    assert rep_pho.matched_pair.pair_id == "ramen_vs_pho"

    rep_sushi = analyze_prediction_ambiguity(
        top5=[("sashimi", 0.50), ("sushi", 0.34)],
        available_labels=labels_plus,
    )
    assert rep_sushi.matched_pair is not None
    assert rep_sushi.matched_pair.pair_id == "sushi_vs_sashimi"

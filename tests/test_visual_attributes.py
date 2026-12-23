from __future__ import annotations

from pathlib import Path

import torch

from src.labels import UPMC_FOOD101_LABELS
from src.visual_attributes import (
    NUM_VISUAL_ATTRIBUTES,
    VISUAL_ATTRIBUTE_LABELS_ES,
    VISUAL_ATTRIBUTE_SLUGS,
    VISUAL_ATTRIBUTES,
    build_class_attribute_matrix,
    decode_top_visual_attributes,
)

REGIONAL_CLASSES = (
    "alfajores",
    "apple",
    "asado",
    "banana",
    "batatas_fritas",
    "canelones",
    "cazuela",
    "chocotorta",
    "choripan",
    "chorizo",
    "completo",
    "cookies",
    "coxinha",
    "croquetas",
    "dragon_fruit",
    "empanadas",
    "feijoada",
    "fettuccine_alfredo",
    "gazpacho",
    "grapes",
    "guiso_de_fideos",
    "guiso_de_lentejas",
    "guiso_de_mondongo",
    "lemon_pie",
    "locro",
    "mango",
    "milanesa",
    "milanesa_napolitana",
    "morcilla",
    "orange",
    "pao_de_queijo",
    "papas_al_horno",
    "pasta_frola",
    "pastel_de_choclo",
    "penne_arrabbiata",
    "pineapple",
    "polenta_argentina",
    "pulpo_a_la_gallega",
    "selva_negra",
    "shepherd_s_pie",
    "sorrentinos",
    "spaghetti_pesto",
    "strawberry",
    "tagliatelle",
    "torta_rogel",
    "tortellini",
    "tortilla_de_patatas",
    "tres_leches",
    "watermelon",
)


def _active_attrs(mat: torch.Tensor, labels: list[str], slug: str) -> set[str]:
    idx = labels.index(slug)
    row = mat[idx]
    return {VISUAL_ATTRIBUTE_SLUGS[i] for i, val in enumerate(row.tolist()) if val > 0.5}


def test_visual_attribute_specs_unique_and_labeled():
    assert NUM_VISUAL_ATTRIBUTES == len(VISUAL_ATTRIBUTES) == 32
    assert len(set(VISUAL_ATTRIBUTE_SLUGS)) == NUM_VISUAL_ATTRIBUTES
    for slug in VISUAL_ATTRIBUTE_SLUGS:
        assert VISUAL_ATTRIBUTE_LABELS_ES[slug].strip()


def test_class_attribute_matrix_covers_150_classes_without_negation_leakage():
    all_labels = list(UPMC_FOOD101_LABELS) + list(REGIONAL_CLASSES)
    assert len(all_labels) == 150

    mat = build_class_attribute_matrix(all_labels)
    assert NUM_VISUAL_ATTRIBUTES == 32
    assert mat.shape == (150, NUM_VISUAL_ATTRIBUTES)
    assert mat.dtype == torch.float32
    assert torch.all((mat == 0.0) | (mat == 1.0))

    empty_classes = [all_labels[i] for i in range(len(all_labels)) if mat[i].sum().item() < 1.0]
    assert empty_classes == [], f"Classes missing visual attributes: {empty_classes}"

    # Poutine vs French Fries vs Fish and Chips
    fries = _active_attrs(mat, all_labels, "french_fries")
    poutine = _active_attrs(mat, all_labels, "poutine")
    fish_chips = _active_attrs(mat, all_labels, "fish_and_chips")
    assert "fried_potato_sticks" in fries
    assert "brown_gravy_sauce" not in fries
    assert "melted_or_curd_cheese" not in fries
    assert "battered_fish_seafood" not in fries
    assert {"fried_potato_sticks", "brown_gravy_sauce", "melted_or_curd_cheese"}.issubset(poutine)
    assert {"fried_potato_sticks", "battered_fish_seafood", "breaded_crispy_crust"}.issubset(fish_chips)

    # Completo vs Hot Dog
    hot_dog = _active_attrs(mat, all_labels, "hot_dog")
    completo = _active_attrs(mat, all_labels, "completo")
    assert {"bread_bun_roll", "sausage_link", "mustard_ketchup_relish"}.issubset(hot_dog)
    assert "mashed_avocado_green" not in hot_dog
    assert "diced_fresh_tomato" not in hot_dog
    assert "creamy_white_mayo_sauce" not in hot_dog
    assert {
        "bread_bun_roll",
        "sausage_link",
        "mashed_avocado_green",
        "diced_fresh_tomato",
        "creamy_white_mayo_sauce",
    }.issubset(completo)
    assert "mustard_ketchup_relish" not in completo

    # Milanesa vs Milanesa Napolitana vs Fish and Chips
    milan = _active_attrs(mat, all_labels, "milanesa")
    milan_napo = _active_attrs(mat, all_labels, "milanesa_napolitana")
    assert "breaded_crispy_crust" in milan
    assert "red_tomato_sauce" not in milan
    assert "melted_or_curd_cheese" not in milan
    assert "battered_fish_seafood" not in milan
    assert "creamy_white_mayo_sauce" not in milan
    assert "battered_fish_seafood" not in milan_napo
    assert "creamy_white_mayo_sauce" in fish_chips
    assert {"breaded_crispy_crust", "red_tomato_sauce", "melted_or_curd_cheese", "cured_or_sliced_ham_meat"}.issubset(
        milan_napo
    )

    # Croquetas vs Falafel separation
    croq = _active_attrs(mat, all_labels, "croquetas")
    fal = _active_attrs(mat, all_labels, "falafel")
    assert "battered_fish_seafood" not in croq and "legumes_beans_corn" not in croq
    assert "battered_fish_seafood" not in fal and "legumes_beans_corn" in fal

    # Chorizo vs Choripan
    chorizo = _active_attrs(mat, all_labels, "chorizo")
    choripan = _active_attrs(mat, all_labels, "choripan")
    assert "sausage_link" in chorizo
    assert "bread_bun_roll" not in chorizo
    assert {"sausage_link", "bread_bun_roll", "green_herb_chimichurri"}.issubset(choripan)

    # Spaghetti Bolognese vs Carbonara
    bolognese = _active_attrs(mat, all_labels, "spaghetti_bolognese")
    carbonara = _active_attrs(mat, all_labels, "spaghetti_carbonara")
    assert "red_tomato_sauce" in bolognese and "creamy_white_mayo_sauce" not in bolognese
    assert "creamy_white_mayo_sauce" in carbonara and "red_tomato_sauce" not in carbonara

    # New confusable pair separations
    sushi = _active_attrs(mat, all_labels, "sushi")
    sashimi = _active_attrs(mat, all_labels, "sashimi")
    assert {"rice_grain_base", "raw_sliced_protein"}.issubset(sushi)
    assert "raw_sliced_protein" in sashimi and "rice_grain_base" not in sashimi

    alfajores = _active_attrs(mat, all_labels, "alfajores")
    macarons = _active_attrs(mat, all_labels, "macarons")
    assert "chocolate_cocoa_glaze" in alfajores
    assert "powdered_sugar_frosting" in macarons and "chocolate_cocoa_glaze" not in macarons

    pao = _active_attrs(mat, all_labels, "pao_de_queijo")
    beignets = _active_attrs(mat, all_labels, "beignets")
    assert "melted_or_curd_cheese" in pao and "powdered_sugar_frosting" not in pao
    assert "powdered_sugar_frosting" in beignets and "melted_or_curd_cheese" not in beignets

    pulpo = _active_attrs(mat, all_labels, "pulpo_a_la_gallega")
    calamari = _active_attrs(mat, all_labels, "fried_calamari")
    assert "mashed_potato_puree" in pulpo and "crispy_fried_golden" not in pulpo and "breaded_crispy_crust" not in pulpo
    assert {"crispy_fried_golden", "breaded_crispy_crust"}.issubset(calamari)

    ramen = _active_attrs(mat, all_labels, "ramen")
    pho = _active_attrs(mat, all_labels, "pho")
    assert "egg_yolk_or_omelette" in ramen
    assert "egg_yolk_or_omelette" not in pho and {"leafy_fresh_salad", "green_herb_chimichurri"}.issubset(pho)

    # Three regional stews separation (lentejas vs fideos vs mondongo vs locro)
    lentejas = _active_attrs(mat, all_labels, "guiso_de_lentejas")
    fideos = _active_attrs(mat, all_labels, "guiso_de_fideos")
    mondongo = _active_attrs(mat, all_labels, "guiso_de_mondongo")
    assert {"broth_soup_stew", "legumes_beans_corn", "sausage_link", "red_tomato_sauce"}.issubset(lentejas)
    assert "pasta_noodles" not in lentejas
    assert {"broth_soup_stew", "pasta_noodles", "red_tomato_sauce", "ground_or_braised_meat"}.issubset(fideos)
    assert "legumes_beans_corn" not in fideos
    assert {"broth_soup_stew", "legumes_beans_corn", "sausage_link", "red_tomato_sauce"}.issubset(mondongo)
    assert "pasta_noodles" not in mondongo


def test_decode_top_visual_attributes_filters_and_sorts():
    logits = torch.full((1, NUM_VISUAL_ATTRIBUTES), -6.0)
    idx_gravy = VISUAL_ATTRIBUTE_SLUGS.index("brown_gravy_sauce")
    idx_cheese = VISUAL_ATTRIBUTE_SLUGS.index("melted_or_curd_cheese")
    idx_fries = VISUAL_ATTRIBUTE_SLUGS.index("fried_potato_sticks")
    logits[0, idx_cheese] = 1.5
    logits[0, idx_gravy] = 3.0
    logits[0, idx_fries] = 0.8

    decoded = decode_top_visual_attributes(logits, top_k=2, threshold=0.25)
    assert len(decoded) == 2
    assert decoded[0][0] == "brown_gravy_sauce"
    assert decoded[1][0] == "melted_or_curd_cheese"
    assert decoded[0][1] > decoded[1][1] > 0.7


def test_chocolate_chips_word_boundary_milanesa_fries_override_and_decode_guards(tmp_path: Path):
    import json

    profiles = {
        "chocolate_cake": {
            "ingredients": ["dark chocolate chips", "sugar"],
            "preparations": ["served rather than no fries"],
        },
        "milanesa": {
            "ingredients": ["beef cutlet", "breadcrumbs"],
            "preparations": ["plated alongside french fries"],
        },
    }
    pfile = tmp_path / "profiles.json"
    pfile.write_text(json.dumps(profiles), encoding="utf-8")
    labels = ["chocolate_cake", "milanesa"]
    mat = build_class_attribute_matrix(labels, profiles_path=pfile)

    assert "fried_potato_sticks" not in _active_attrs(mat, labels, "chocolate_cake")
    assert "fried_potato_sticks" not in _active_attrs(mat, labels, "milanesa")

    nan_logits = torch.full((1, NUM_VISUAL_ATTRIBUTES), float("nan"))
    assert decode_top_visual_attributes(nan_logits, top_k=0) == []
    assert decode_top_visual_attributes(nan_logits, top_k=3) == []


def test_new_25_classes_visual_attribute_overrides_and_distinctions():
    all_labels = list(UPMC_FOOD101_LABELS) + list(REGIONAL_CLASSES)
    mat = build_class_attribute_matrix(all_labels)

    # Fresh fruits must NOT leak pastry/cake attributes
    for fruit_slug in ("apple", "banana", "orange", "strawberry", "grapes", "watermelon", "pineapple", "mango", "dragon_fruit"):
        fruit_attrs = _active_attrs(mat, all_labels, fruit_slug)
        assert "fresh_fruit_berry" in fruit_attrs
        assert "sweet_cake_baked_dessert" not in fruit_attrs
        assert "baked_pastry_dough" not in fruit_attrs

    # Baked potatoes vs sweet potato fries vs polenta
    batatas = _active_attrs(mat, all_labels, "batatas_fritas")
    papas_horno = _active_attrs(mat, all_labels, "papas_al_horno")
    polenta = _active_attrs(mat, all_labels, "polenta_argentina")
    assert "fried_potato_sticks" in batatas
    assert "mashed_potato_puree" in papas_horno or "crispy_fried_golden" in papas_horno
    assert "fried_potato_sticks" not in papas_horno
    assert "broth_soup_stew" in polenta or "melted_or_curd_cheese" in polenta
    assert "fried_potato_sticks" not in polenta

    # Pastas separation
    alfredo = _active_attrs(mat, all_labels, "fettuccine_alfredo")
    arrabbiata = _active_attrs(mat, all_labels, "penne_arrabbiata")
    pesto = _active_attrs(mat, all_labels, "spaghetti_pesto")
    assert "pasta_noodles" in alfredo and "red_tomato_sauce" not in alfredo
    assert "red_tomato_sauce" in arrabbiata
    assert "green_herb_chimichurri" in pesto and "red_tomato_sauce" not in pesto

    # Tortas separation
    choco = _active_attrs(mat, all_labels, "chocotorta")
    lemon = _active_attrs(mat, all_labels, "lemon_pie")
    frola = _active_attrs(mat, all_labels, "pasta_frola")
    assert "sweet_cake_baked_dessert" in choco
    assert "sweet_cake_baked_dessert" in lemon
    assert "baked_pastry_dough" in frola or "sweet_cake_baked_dessert" in frola


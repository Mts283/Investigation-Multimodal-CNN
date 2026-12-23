from __future__ import annotations

from PIL import Image

from src.labels import UPMC_FOOD101_LABELS
from src.plate_composition import (
    analyze_plate_composition,
    build_plate_region_crops,
    format_gemma_composition_guidance,
    is_compatible_plate_pair,
    serialize_plate_composition,
)

ALL_LABELS_122 = UPMC_FOOD101_LABELS + (
    "alfajores",
    "asado",
    "cazuela",
    "choripan",
    "chorizo",
    "completo",
    "cookies",
    "coxinha",
    "croquetas",
    "empanadas",
    "feijoada",
    "gazpacho",
    "locro",
    "milanesa",
    "milanesa_napolitana",
    "morcilla",
    "pao_de_queijo",
    "pastel_de_choclo",
    "pulpo_a_la_gallega",
    "shepherd_s_pie",
    "tortilla_de_patatas",
)


def test_build_plate_region_crops_sizes_and_guards():
    normal = Image.new("RGB", (200, 150), (120, 80, 40))
    crops = build_plate_region_crops(normal)
    assert len(crops) == 8
    names = [name for name, _ in crops]
    assert names == [
        "left",
        "right",
        "top",
        "bottom",
        "top_left",
        "top_right",
        "bottom_left",
        "bottom_right",
    ]
    assert all(img.width > 0 and img.height > 0 for _, img in crops)

    tiny = Image.new("RGB", (24, 24), (10, 20, 30))
    assert build_plate_region_crops(tiny) == []


def test_general_compositional_a_plus_b_pairings_and_main_first_promotion():
    # 1. Milanesa (main) + French Fries (side)
    comp_mila = analyze_plate_composition(
        full_top5=[("milanesa", 0.65), ("french_fries", 0.18), ("steak", 0.04)],
        region_predictions={
            "left": [("milanesa", 0.78), ("french_fries", 0.08)],
            "right": [("french_fries", 0.72), ("milanesa", 0.15)],
        },
        available_labels=ALL_LABELS_122,
    )
    assert comp_mila.is_composed is True
    assert comp_mila.composed_slugs == ("milanesa", "french_fries")
    assert comp_mila.display_es == "Milanesa + Papas fritas"
    assert comp_mila.accompaniments[0].evidence == "spatial_crop"
    ser = serialize_plate_composition(comp_mila)
    assert ser is not None and ser["is_composed"] is True
    gemma_txt = format_gemma_composition_guidance(ser)
    assert "Milanesa + Papas fritas" in gemma_txt

    # 2. French fries edges out full Top-1, while left crop shows Milanesa -> promote Milanesa as A
    comp_promoted = analyze_plate_composition(
        full_top5=[("french_fries", 0.52), ("milanesa", 0.35)],
        region_predictions={
            "left": [("milanesa", 0.78), ("french_fries", 0.12)],
            "right": [("french_fries", 0.81), ("milanesa", 0.09)],
        },
        available_labels=ALL_LABELS_122,
    )
    assert comp_promoted.is_composed is True
    assert comp_promoted.composed_slugs == ("milanesa", "french_fries")
    assert comp_promoted.display_es == "Milanesa + Papas fritas"

    # 3. Hot Dog + French Fries
    comp_hd = analyze_plate_composition(
        full_top5=[("hot_dog", 0.64), ("french_fries", 0.21)],
        region_predictions={
            "left": [("hot_dog", 0.80), ("french_fries", 0.05)],
            "bottom_right": [("french_fries", 0.68), ("hot_dog", 0.14)],
        },
        available_labels=ALL_LABELS_122,
    )
    assert comp_hd.is_composed is True
    assert comp_hd.composed_slugs == ("hot_dog", "french_fries")
    assert comp_hd.display_es == "Hot Dog + Papas fritas"

    # 4. Milanesa a la napolitana + French Fries
    comp_napo = analyze_plate_composition(
        full_top5=[("milanesa_napolitana", 0.69), ("french_fries", 0.14)],
        region_predictions={
            "top": [("milanesa_napolitana", 0.74), ("french_fries", 0.07)],
            "bottom": [("french_fries", 0.66), ("milanesa_napolitana", 0.12)],
        },
        available_labels=ALL_LABELS_122,
    )
    assert comp_napo.is_composed is True
    assert comp_napo.composed_slugs == ("milanesa_napolitana", "french_fries")
    assert comp_napo.display_es == "Milanesa a la napolitana + Papas fritas"

    # 5. Any companion dish in real life: Asado + Morcilla, Steak + Caesar Salad, Apple Pie + Ice Cream
    comp_asado = analyze_plate_composition(
        full_top5=[("asado", 0.71), ("morcilla", 0.12)],
        region_predictions={"right": [("morcilla", 0.63), ("asado", 0.18)]},
        available_labels=ALL_LABELS_122,
    )
    assert comp_asado.composed_slugs == ("asado", "morcilla")
    assert comp_asado.display_es == "Asado + Morcilla"

    comp_steak = analyze_plate_composition(
        full_top5=[("steak", 0.68), ("caesar_salad", 0.19)],
        region_predictions={"left": [("caesar_salad", 0.64), ("steak", 0.15)]},
        available_labels=ALL_LABELS_122,
    )
    assert comp_steak.composed_slugs == ("steak", "caesar_salad")
    assert comp_steak.display_es == "Bife / Steak + Ensalada César"

    comp_dessert = analyze_plate_composition(
        full_top5=[("apple_pie", 0.72), ("ice_cream", 0.16)],
        region_predictions={"top_right": [("ice_cream", 0.61), ("apple_pie", 0.14)]},
        available_labels=ALL_LABELS_122,
    )
    assert comp_dessert.composed_slugs == ("apple_pie", "ice_cream")
    assert comp_dessert.display_es == "Tarta de manzana + Helado"

    # 6. Attribute-corroborated moderate crop (0.40 with fried_potato_sticks >= 0.45)
    comp_attr = analyze_plate_composition(
        full_top5=[("milanesa", 0.78), ("steak", 0.04)],
        region_predictions={"bottom": [("french_fries", 0.40), ("milanesa", 0.25)]},
        visual_attributes=[("breaded_crispy_crust", 0.90), ("fried_potato_sticks", 0.76)],
        available_labels=ALL_LABELS_122,
    )
    assert comp_attr.is_composed is True
    assert comp_attr.composed_slugs == ("milanesa", "french_fries")
    assert comp_attr.accompaniments[0].evidence == "spatial_and_attribute"

    # 7. Text-corroborated vs deceptive text rejection
    comp_text_ok = analyze_plate_composition(
        full_top5=[("milanesa", 0.76), ("onion_rings", 0.04)],
        region_predictions={"right": [("milanesa", 0.45), ("french_fries", 0.27)]},
        text_query="milanesa con papas fritas",
        available_labels=ALL_LABELS_122,
    )
    assert comp_text_ok.is_composed is True
    assert comp_text_ok.composed_slugs == ("milanesa", "french_fries")
    assert comp_text_ok.accompaniments[0].evidence == "spatial_and_text"

    # Deceptive "pizza" text on pure ramen photo (zero crop/attr support) must NOT compose
    comp_deceptive = analyze_plate_composition(
        full_top5=[("ramen", 0.89), ("pho", 0.05)],
        region_predictions={"left": [("ramen", 0.85)], "right": [("ramen", 0.82)]},
        text_query="pizza pepperoni con papas fritas",
        available_labels=ALL_LABELS_122,
    )
    assert comp_deceptive.is_composed is False
    assert serialize_plate_composition(comp_deceptive) is None


def test_mutual_exclusion_and_universal_combination_across_foods():
    assert is_compatible_plate_pair("milanesa", "french_fries") is True
    assert is_compatible_plate_pair("milanesa", "chocolate_cake") is True
    assert is_compatible_plate_pair("hamburger", "ice_cream") is True
    assert is_compatible_plate_pair("pizza", "sushi") is True

    assert is_compatible_plate_pair("poutine", "french_fries") is False
    assert is_compatible_plate_pair("fish_and_chips", "french_fries") is False
    assert is_compatible_plate_pair("milanesa", "fish_and_chips") is False
    assert is_compatible_plate_pair("tortilla_de_patatas", "omelette") is False
    assert is_compatible_plate_pair("croquetas", "falafel") is False
    assert is_compatible_plate_pair("empanadas", "samosa") is False
    assert is_compatible_plate_pair("completo", "hot_dog") is False
    assert is_compatible_plate_pair("milanesa_napolitana", "milanesa") is False

    cases = [
        ("poutine", "french_fries"),
        ("fish_and_chips", "french_fries"),
        ("milanesa", "fish_and_chips"),
        ("tortilla_de_patatas", "omelette"),
        ("croquetas", "falafel"),
        ("empanadas", "samosa"),
        ("completo", "hot_dog"),
        ("milanesa_napolitana", "milanesa"),
        ("caesar_salad", "greek_salad"),
    ]
    for main_cls, crop_cls in cases:
        comp = analyze_plate_composition(
            full_top5=[(main_cls, 0.72), (crop_cls, 0.14)],
            region_predictions={
                "left": [(crop_cls, 0.75), (main_cls, 0.10)],
                "right": [(crop_cls, 0.74), (main_cls, 0.11)],
            },
            available_labels=ALL_LABELS_122,
        )
        assert comp.is_composed is False, f"Unexpected A+B composition for {(main_cls, crop_cls)}"


def test_universal_three_and_four_dish_plates_a_b_c_d():
    # 1. Three dishes: Pizza + Sushi + Caesar Salad (includes non-side main + main)
    comp_abc = analyze_plate_composition(
        full_top5=[("pizza", 0.48), ("sushi", 0.27), ("caesar_salad", 0.16)],
        region_predictions={
            "left": [("pizza", 0.85), ("sushi", 0.05)],
            "right": [("sushi", 0.82), ("pizza", 0.06)],
            "bottom_right": [("caesar_salad", 0.76), ("pizza", 0.08)],
        },
        available_labels=ALL_LABELS_122,
    )
    assert comp_abc.is_composed is True
    assert comp_abc.composed_slugs == ("pizza", "sushi", "caesar_salad")
    assert comp_abc.display_es == "Pizza + Sushi + Ensalada César"

    # 2. Four dishes (A + B + C + D): Milanesa + French Fries + Caesar Salad + Empanadas
    comp_abcd = analyze_plate_composition(
        full_top5=[
            ("milanesa", 0.40),
            ("french_fries", 0.22),
            ("caesar_salad", 0.14),
            ("empanadas", 0.09),
        ],
        region_predictions={
            "top_left": [("milanesa", 0.84), ("french_fries", 0.05)],
            "top_right": [("french_fries", 0.81), ("milanesa", 0.06)],
            "bottom_left": [("caesar_salad", 0.77), ("milanesa", 0.08)],
            "bottom_right": [("empanadas", 0.74), ("milanesa", 0.07)],
        },
        available_labels=ALL_LABELS_122,
    )
    assert comp_abcd.is_composed is True
    assert set(comp_abcd.composed_slugs) == {"milanesa", "french_fries", "caesar_salad", "empanadas"}
    assert len(comp_abcd.composed_slugs) == 4
    assert comp_abcd.composed_slugs[0] == "milanesa"
    gemma_txt = format_gemma_composition_guidance(comp_abcd)
    assert "A + B + C + D" in gemma_txt
    assert "(C)" in gemma_txt and "(D)" in gemma_txt

    # 3. Savory + sweet/dessert combination when spatially distinct
    comp_sweet_savory = analyze_plate_composition(
        full_top5=[("hamburger", 0.61), ("ice_cream", 0.25)],
        region_predictions={
            "left": [("hamburger", 0.88), ("ice_cream", 0.04)],
            "right": [("ice_cream", 0.83), ("hamburger", 0.05)],
        },
        available_labels=ALL_LABELS_122,
    )
    assert comp_sweet_savory.is_composed is True
    assert comp_sweet_savory.composed_slugs == ("hamburger", "ice_cream")


def test_closeup_solo_burger_zoom_guards_vs_real_burger_and_fries():
    # Single burger close-up where bun corner predicts garlic_bread despite shared 'bread_bun_roll' attribute
    comp_bun_zoom = analyze_plate_composition(
        full_top5=[("hamburger", 0.97), ("falafel", 0.01)],
        region_predictions={
            "left": [("hamburger", 0.96)],
            "right": [("hamburger", 0.95)],
            "top_left": [("garlic_bread", 0.76), ("hamburger", 0.12)],
        },
        visual_attributes=[("bread_bun_roll", 1.0), ("leafy_fresh_salad", 0.99)],
        available_labels=ALL_LABELS_122,
    )
    assert comp_bun_zoom.is_composed is False

    # Single burger where one corner sees grilled patty as filet_mignon
    comp_patty_zoom = analyze_plate_composition(
        full_top5=[("hamburger", 0.95), ("filet_mignon", 0.01)],
        region_predictions={
            "left": [("hamburger", 0.96)],
            "right": [("hamburger", 0.91)],
            "bottom_left": [("filet_mignon", 0.95), ("hamburger", 0.03)],
        },
        available_labels=ALL_LABELS_122,
    )
    assert comp_patty_zoom.is_composed is False

    # Genuine opposite-half plate: Hamburger (left, 0.97) + French Fries (right, 0.96)
    comp_burger_fries = analyze_plate_composition(
        full_top5=[("hamburger", 0.63), ("french_fries", 0.24), ("poutine", 0.004)],
        region_predictions={
            "left": [("hamburger", 0.975), ("pao_de_queijo", 0.001)],
            "right": [("french_fries", 0.960), ("poutine", 0.004)],
            "top": [("french_fries", 0.795), ("hamburger", 0.080)],
            "bottom": [("french_fries", 0.665), ("poutine", 0.228)],
        },
        available_labels=ALL_LABELS_122,
    )
    assert comp_burger_fries.is_composed is True
    assert comp_burger_fries.composed_slugs == ("hamburger", "french_fries")
    assert comp_burger_fries.display_es == "Hamburguesa + Papas fritas"
    assert comp_burger_fries.primary is not None
    assert comp_burger_fries.primary.confidence == 0.975

    # Real-world loaded burger + fries (high anchor 0.979 + bottom 0.547 + bottom_right 0.945) -> MUST detect
    comp_real_burger_fries = analyze_plate_composition(
        full_top5=[("hamburger", 0.979), ("ravioli", 0.001), ("falafel", 0.001)],
        region_predictions={
            "top": [("hamburger", 0.976)],
            "bottom": [("french_fries", 0.547), ("hamburger", 0.298)],
            "bottom_right": [("french_fries", 0.945), ("fish_and_chips", 0.002)],
        },
        available_labels=ALL_LABELS_122,
    )
    assert comp_real_burger_fries.is_composed is True
    assert comp_real_burger_fries.composed_slugs == ("hamburger", "french_fries")

    # Real-world bruschetta & beet_salad close-up crop artifacts -> must NOT false-positive
    comp_bruschetta_fp = analyze_plate_composition(
        full_top5=[("bruschetta", 0.948), ("choripan", 0.002), ("mussels", 0.002)],
        region_predictions={
            "top": [("lobster_roll_sandwich", 0.831)],
            "bottom": [("bruschetta", 0.958)],
            "top_left": [("gyoza", 0.272)],
        },
        visual_attributes=[("bread_bun_roll", 0.99), ("diced_fresh_tomato", 0.96)],
        available_labels=ALL_LABELS_122,
    )
    assert comp_bruschetta_fp.is_composed is False

    comp_beet_fp = analyze_plate_composition(
        full_top5=[("beet_salad", 0.955), ("chicken_quesadilla", 0.002)],
        region_predictions={
            "top": [("beet_salad", 0.878)],
            "bottom": [("beef_tartare", 0.894), ("beet_salad", 0.015)],
            "bottom_left": [("beef_tartare", 0.839)],
        },
        visual_attributes=[("melted_or_curd_cheese", 0.97), ("leafy_fresh_salad", 0.91)],
        available_labels=ALL_LABELS_122,
    )
    assert comp_beet_fp.is_composed is False


def test_no_false_combined_plate_when_anchor_full_or_single_corner_noise() -> None:
    from src.plate_composition import _regions_are_disjoint, is_compatible_plate_pair

    # Mutual exclusions around milanesa / milanesa_napolitana / fish_and_chips / pizza
    assert is_compatible_plate_pair("milanesa", "fish_and_chips") is False
    assert is_compatible_plate_pair("milanesa_napolitana", "fish_and_chips") is False
    assert is_compatible_plate_pair("milanesa_napolitana", "pizza") is False
    assert is_compatible_plate_pair("milanesa", "pork_chop") is False
    assert is_compatible_plate_pair("milanesa", "crab_cakes") is False

    assert _regions_are_disjoint("left", "right") is True
    assert _regions_are_disjoint("left", "top_right") is True
    assert _regions_are_disjoint("right", "top_right") is False
    assert _regions_are_disjoint("top_left", "top_right") is True

    # 1. Exact user-reported case: milanesa ("plato completo") + fish_and_chips ("top_right")
    comp_mila_fish = analyze_plate_composition(
        full_top5=[("milanesa", 0.78), ("fish_and_chips", 0.14), ("french_fries", 0.02)],
        region_predictions={
            "left": [("croquetas", 0.41), ("milanesa", 0.39)],
            "right": [("pork_chop", 0.40), ("milanesa", 0.38)],
            "top_right": [("fish_and_chips", 0.76), ("milanesa", 0.18)],
        },
        visual_attributes=[("crispy_fried_golden", 0.96)],
        available_labels=ALL_LABELS_122,
    )
    assert comp_mila_fish.is_composed is False
    assert comp_mila_fish.composed_slugs == ("milanesa",)

    # 2. Milanesa napolitana + pizza / fish_and_chips in crops -> never combined
    comp_napo = analyze_plate_composition(
        full_top5=[("milanesa_napolitana", 0.82), ("pizza", 0.11)],
        region_predictions={
            "left": [("milanesa_napolitana", 0.78)],
            "right": [("pizza", 0.74), ("milanesa_napolitana", 0.15)],
            "top_right": [("fish_and_chips", 0.81)],
        },
        available_labels=ALL_LABELS_122,
    )
    assert comp_napo.is_composed is False

    # 3. Rule A: 0-region anchor fallback ("plato completo") with non-excluded corner dish
    comp_zero_anchor = analyze_plate_composition(
        full_top5=[("milanesa", 0.74), ("onion_rings", 0.12)],
        region_predictions={
            "left": [("pork_chop", 0.42), ("milanesa", 0.40)],
            "top_right": [("onion_rings", 0.73), ("milanesa", 0.19)],
        },
        visual_attributes=[("crispy_fried_golden", 0.94)],
        available_labels=ALL_LABELS_122,
    )
    assert comp_zero_anchor.is_composed is False

    # 4. Rules C & D: 4-half dominance + single corner quadrant noise -> blocked without text
    comp_four_halves = analyze_plate_composition(
        full_top5=[("milanesa", 0.79), ("onion_rings", 0.08)],
        region_predictions={
            "left": [("milanesa", 0.76)],
            "right": [("milanesa", 0.69)],
            "top": [("milanesa", 0.71)],
            "bottom": [("milanesa", 0.74)],
            "top_left": [("milanesa", 0.80)],
            "bottom_left": [("milanesa", 0.77)],
            "bottom_right": [("milanesa", 0.66)],
            "top_right": [("onion_rings", 0.72), ("milanesa", 0.21)],
        },
        visual_attributes=[("crispy_fried_golden", 0.93)],
        available_labels=ALL_LABELS_122,
    )
    assert comp_four_halves.is_composed is False

    # 5. Disjoint legitimate plate (Milanesa left + Papas fritas right) MUST still combine
    comp_real_mila_fries = analyze_plate_composition(
        full_top5=[("milanesa", 0.76), ("french_fries", 0.16)],
        region_predictions={
            "left": [("milanesa", 0.84)],
            "right": [("french_fries", 0.79), ("milanesa", 0.12)],
            "top_right": [("french_fries", 0.88), ("milanesa", 0.08)],
        },
        visual_attributes=[("fried_potato_sticks", 0.89)],
        available_labels=ALL_LABELS_122,
    )
    assert comp_real_mila_fries.is_composed is True
    assert comp_real_mila_fries.composed_slugs == ("milanesa", "french_fries")


def test_solo_hamburger_does_not_attach_zero_top5_quadrant_noise_or_uncorroborated_desserts():
    # Reproduces real DB failure record 95deab1bfe27c0f2:
    # solo hamburger (0.80) getting shepherd_s_pie, morcilla, alfajores from isolated quadrant crops
    comp_solo_burger = analyze_plate_composition(
        full_top5=[("hamburger", 0.80), ("pulled_pork_sandwich", 0.05), ("club_sandwich", 0.03)],
        region_predictions={
            "left": [("hamburger", 0.78)],
            "right": [("hamburger", 0.75)],
            "top": [("hamburger", 0.81)],
            "top_right": [("shepherd_s_pie", 0.74), ("hamburger", 0.14)],
            "bottom_left": [("morcilla", 0.71), ("hamburger", 0.19)],
            "bottom_right": [("alfajores", 0.76), ("hamburger", 0.15)],
        },
        visual_attributes=[("bread_bun_roll", 0.94), ("melted_or_curd_cheese", 0.88)],
        available_labels=ALL_LABELS_122,
    )
    assert comp_solo_burger.is_composed is False
    assert comp_solo_burger.composed_slugs == ("hamburger",)


def test_text_mention_accent_negation_word_boundary_and_zero_max_accompaniments():
    from src.plate_composition import _extract_mentioned_classes

    # Negated / substring mentions must not trigger false detections; accented alias must match
    avail = {"milanesa", "french_fries", "tiramisu", "pan", "empanadas"}
    mentioned = _extract_mentioned_classes("empanadas con tiramisu, sin papas fritas", avail)
    assert "empanadas" in mentioned
    assert "tiramisu" in mentioned
    assert "french_fries" not in mentioned
    assert "pan" not in mentioned

    # max_accompaniments=0 returns single non-composed plate cleanly
    comp_zero = analyze_plate_composition(
        full_top5=[("milanesa", 0.72), ("french_fries", 0.20)],
        region_predictions={
            "left": [("milanesa", 0.85)],
            "right": [("french_fries", 0.82)],
        },
        visual_attributes=[("fried_potato_sticks", 0.90)],
        available_labels=ALL_LABELS_122,
        max_accompaniments=0,
    )
    assert comp_zero.is_composed is False
    assert comp_zero.accompaniments == ()


def test_new_sides_pastas_cakes_and_fruits_composition_and_exclusions():
    avail = set(ALL_LABELS_122) | {
        "papas_al_horno",
        "batatas_fritas",
        "canelones",
        "sorrentinos",
        "fettuccine_alfredo",
        "chocotorta",
        "polenta_argentina",
        "apple",
        "strawberry",
    }

    # Milanesa + papas al horno (baked potato wedges) must compose cleanly
    comp_mila_baked = analyze_plate_composition(
        full_top5=[("milanesa", 0.75), ("papas_al_horno", 0.17)],
        region_predictions={
            "left": [("milanesa", 0.85)],
            "right": [("papas_al_horno", 0.81), ("milanesa", 0.11)],
        },
        visual_attributes=[("crispy_fried_golden", 0.88), ("breaded_crispy_crust", 0.91)],
        available_labels=avail,
    )
    assert comp_mila_baked.is_composed is True
    assert comp_mila_baked.composed_slugs == ("milanesa", "papas_al_horno")

    # Hamburger + batatas fritas (sweet potato fries) must compose cleanly
    comp_burger_batatas = analyze_plate_composition(
        full_top5=[("hamburger", 0.77), ("batatas_fritas", 0.16)],
        region_predictions={
            "left": [("hamburger", 0.84)],
            "right": [("batatas_fritas", 0.82), ("hamburger", 0.10)],
        },
        visual_attributes=[("fried_potato_sticks", 0.86), ("bread_bun_roll", 0.90)],
        available_labels=avail,
    )
    assert comp_burger_batatas.is_composed is True
    assert comp_burger_batatas.composed_slugs == ("hamburger", "batatas_fritas")

    # Mutually exclusive pairs must NOT compose when text doesn't mention both:
    # batatas_fritas vs french_fries, canelones vs lasagna, apple vs apple_pie
    comp_excl_potatoes = analyze_plate_composition(
        full_top5=[("batatas_fritas", 0.72), ("french_fries", 0.21)],
        region_predictions={
            "left": [("batatas_fritas", 0.80)],
            "right": [("french_fries", 0.78)],
        },
        visual_attributes=[("fried_potato_sticks", 0.91)],
        available_labels=avail,
    )
    assert comp_excl_potatoes.is_composed is False

    comp_excl_pasta = analyze_plate_composition(
        full_top5=[("canelones", 0.74), ("lasagna", 0.19)],
        region_predictions={
            "left": [("canelones", 0.82)],
            "right": [("lasagna", 0.77)],
        },
        visual_attributes=[("pasta_noodles", 0.89), ("red_tomato_sauce", 0.85)],
        available_labels=avail,
    )
    assert comp_excl_pasta.is_composed is False

    comp_excl_apple = analyze_plate_composition(
        full_top5=[("apple_pie", 0.78), ("apple", 0.15)],
        region_predictions={
            "left": [("apple_pie", 0.85)],
            "right": [("apple", 0.76)],
        },
        visual_attributes=[("baked_pastry_dough", 0.88), ("fresh_fruit_berry", 0.70)],
        available_labels=avail,
    )
    assert comp_excl_apple.is_composed is False



from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

_DEFAULT_PROFILES_PATH = Path(__file__).resolve().parent.parent / "data" / "ingredient_profiles.json"

_NEGATION_RE = re.compile(
    r"(?:^|\b)(?:no|not|without|never|sin|neither|rather\s+than)\b",
    flags=re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(r"[,.;/|]+")
_PROFILES_CACHE: dict[tuple[str, int, int], dict[str, dict[str, list[str]]]] = {}


@dataclass(frozen=True)
class VisualAttributeSpec:
    """Single observable visual texture, topping, sauce, crust, or plating cue."""

    slug: str
    label_es: str
    keywords: tuple[str, ...]


VISUAL_ATTRIBUTES: tuple[VisualAttributeSpec, ...] = (
    VisualAttributeSpec(
        slug="fried_potato_sticks",
        label_es="Bastones de papa frita",
        keywords=("french fries", "potato sticks", "fries", "shoestring potato", "fish and chips"),
    ),
    VisualAttributeSpec(
        slug="brown_gravy_sauce",
        label_es="Salsa gravy o reducción oscura",
        keywords=("brown gravy", "beef gravy", "gravy", "au jus", "demi-glace"),
    ),
    VisualAttributeSpec(
        slug="melted_or_curd_cheese",
        label_es="Queso derretido, curds o fresco",
        keywords=(
            "cheese curds",
            "melted mozzarella",
            "mozzarella",
            "cheddar",
            "parmesan",
            "pecorino",
            "gruyere",
            "feta",
            "goat cheese",
            "ricotta",
            "queso",
            "queijo",
            "cheese",
        ),
    ),
    VisualAttributeSpec(
        slug="mashed_avocado_green",
        label_es="Palta o aguacate verde",
        keywords=("mashed palta", "palta", "avocado", "guacamole"),
    ),
    VisualAttributeSpec(
        slug="diced_fresh_tomato",
        label_es="Tomate fresco picado o en rodajas",
        keywords=("diced fresh tomato", "chopped tomato", "sliced tomato", "pico de gallo", "cherry tomato", "heirloom tomato", "tomatoes"),
    ),
    VisualAttributeSpec(
        slug="red_tomato_sauce",
        label_es="Salsa roja de tomate",
        keywords=("tomato sauce", "marinara", "ragu", "bolognese", "tomato broth", "tomato soup", "salsa roja"),
    ),
    VisualAttributeSpec(
        slug="creamy_white_mayo_sauce",
        label_es="Mayonesa espesa o salsa cremosa blanca",
        keywords=("mayonnaise", "mayo", "tartar sauce", "creamy white sauce", "hollandaise", "bechamel", "cream sauce", "caesar dressing", "sour cream"),
    ),
    VisualAttributeSpec(
        slug="mustard_ketchup_relish",
        label_es="Mostaza amarilla, kétchup o relish",
        keywords=("yellow mustard", "mustard", "ketchup", "relish"),
    ),
    VisualAttributeSpec(
        slug="green_herb_chimichurri",
        label_es="Chimichurri o hierbas verdes frescas",
        keywords=("chimichurri", "pesto", "salsa criolla", "parsley", "cilantro", "herb butter", "basil leaves"),
    ),
    VisualAttributeSpec(
        slug="bread_bun_roll",
        label_es="Pan, pancho o sándwich",
        keywords=(
            "hot dog bun",
            "pan de completo",
            "baguette",
            "marraqueta",
            "bread roll",
            "brioche bun",
            "sandwich",
            "toast",
            "sourdough",
            "garlic bread",
            "crostini",
            "english muffin",
            "bun",
            "bread",
        ),
    ),
    VisualAttributeSpec(
        slug="sausage_link",
        label_es="Salchicha, vienesa, chorizo o morcilla",
        keywords=("frankfurter", "vienesa", "chorizo", "morcilla", "blood sausage", "sausage", "hot dog", "wiener"),
    ),
    VisualAttributeSpec(
        slug="breaded_crispy_crust",
        label_es="Empanado o rebozado crujiente",
        keywords=("breadcrumbs", "breaded", "panko", "battered", "milanesa", "croquetas", "tempura", "cornmeal crust"),
    ),
    VisualAttributeSpec(
        slug="crispy_fried_golden",
        label_es="Fritura dorada crujiente",
        keywords=("deep-fried", "pan-fried crisp", "french fries", "fried", "crispy golden", "onion rings", "beignets", "churros", "donuts", "coxinha"),
    ),
    VisualAttributeSpec(
        slug="charred_grilled_meat",
        label_es="Carne asada o sellada a la parrilla",
        keywords=("grilled", "parrilla", "charred", "steak", "prime rib", "filet mignon", "pork chop", "baby back ribs", "asado", "roasted rack"),
    ),
    VisualAttributeSpec(
        slug="ground_or_braised_meat",
        label_es="Carne picada, desmechada o estofada",
        keywords=("minced beef", "ground beef", "pulled pork", "meat sauce", "braised", "shredded beef", "carnitas", "duck", "chicken curry", "mondongo", "tripe", "callos"),
    ),
    VisualAttributeSpec(
        slug="cured_or_sliced_ham_meat",
        label_es="Jamón feteado, panceta o fiambre",
        keywords=("sliced ham", "ham", "bacon", "pancetta", "guanciale", "prosciutto", "serrano"),
    ),
    VisualAttributeSpec(
        slug="battered_fish_seafood",
        label_es="Pescado o mariscos visibles",
        keywords=(
            "fish fillet",
            "salmon",
            "tuna",
            "calamari",
            "shrimp",
            "prawn",
            "lobster",
            "crab",
            "mussels",
            "oysters",
            "scallops",
            "clam",
            "octopus",
            "pulpo",
            "seafood",
        ),
    ),
    VisualAttributeSpec(
        slug="raw_sliced_protein",
        label_es="Corte crudo o curado fino",
        keywords=("raw beef", "sashimi", "carpaccio", "tartare", "ceviche", "raw fish", "sushi"),
    ),
    VisualAttributeSpec(
        slug="pasta_noodles",
        label_es="Pasta o fideos largos",
        keywords=("spaghetti", "macaroni", "gnocchi", "lasagna", "ravioli", "noodles", "ramen", "pho", "pad thai", "pasta", "fideos", "fusilli", "farfalle"),
    ),
    VisualAttributeSpec(
        slug="rice_grain_base",
        label_es="Arroz o granos cocidos",
        keywords=("steamed rice", "fried rice", "arborio", "risotto", "paella", "sushi rice", "white rice", "rice"),
    ),
    VisualAttributeSpec(
        slug="broth_soup_stew",
        label_es="Caldo, sopa líquida o guiso en bol",
        keywords=("broth", "soup", "chowder", "bisque", "stew", "gazpacho", "locro", "cazuela", "feijoada", "ramen", "pho", "miso", "guiso"),
    ),
    VisualAttributeSpec(
        slug="leafy_fresh_salad",
        label_es="Hojas verdes frescas o ensalada",
        keywords=("lettuce", "romaine", "arugula", "spinach", "seaweed", "salad", "mixed greens", "cabbage slaw"),
    ),
    VisualAttributeSpec(
        slug="egg_yolk_or_omelette",
        label_es="Huevo frito, poché o revuelto",
        keywords=("egg yolk", "poached egg", "fried egg", "omelette", "deviled eggs", "huevos", "scrambled egg", "tortilla espanola"),
    ),
    VisualAttributeSpec(
        slug="tortilla_wrap_shell",
        label_es="Tortilla de maíz/trigo o totopos",
        keywords=("tortilla", "quesadilla", "burrito", "taco shell", "tacos", "nachos", "tortilla chips"),
    ),
    VisualAttributeSpec(
        slug="baked_pastry_dough",
        label_es="Masa horneada, hojaldre o relleno",
        keywords=("phyllo", "pie crust", "pastry", "dumpling", "gyoza", "samosa", "empanada", "cannoli", "spring roll", "pizza crust", "pizza dough"),
    ),
    VisualAttributeSpec(
        slug="sweet_cake_baked_dessert",
        label_es="Torta, masita o postre horneado",
        keywords=("cake", "cheesecake", "cookies", "alfajores", "pancakes", "waffles", "creme brulee", "tiramisu", "bread pudding", "macaron"),
    ),
    VisualAttributeSpec(
        slug="chocolate_cocoa_glaze",
        label_es="Chocolate, cacao o dulce de leche oscuro",
        keywords=("chocolate", "cocoa", "ganache", "espresso", "mousse"),
    ),
    VisualAttributeSpec(
        slug="powdered_sugar_frosting",
        label_es="Azúcar impalpable, glaseado o crema batida",
        keywords=("powdered sugar", "confectioners sugar", "frosting", "cream cheese icing", "whipped cream", "glaze", "icing"),
    ),
    VisualAttributeSpec(
        slug="cold_creamy_scoop",
        label_es="Postre frío cremoso o bochas",
        keywords=("ice cream", "frozen yogurt", "gelato", "panna cotta", "custard"),
    ),
    VisualAttributeSpec(
        slug="fresh_fruit_berry",
        label_es="Fruta fresca o frutos rojos",
        keywords=(
            "strawberries",
            "strawberry",
            "berries",
            "apples",
            "apple",
            "orange",
            "citrus",
            "grapes",
            "watermelon",
            "pineapple",
            "dragon fruit",
            "pitaya",
            "kiwi",
            "blueberry",
            "banana",
            "mango",
            "fruit",
        ),
    ),
    VisualAttributeSpec(
        slug="legumes_beans_corn",
        label_es="Legumbres, maíz, choclo o garbanzos",
        keywords=("chickpeas", "garbanzos", "black beans", "beans", "corn", "choclo", "edamame", "peas", "grits", "lentils", "lentejas"),
    ),
    VisualAttributeSpec(
        slug="mashed_potato_puree",
        label_es="Puré cremoso o papa cocida pisada",
        keywords=("mashed potato", "potato puree", "boiled potato", "potatoes", "patatas"),
    ),
)

VISUAL_ATTRIBUTE_SLUGS: tuple[str, ...] = tuple(spec.slug for spec in VISUAL_ATTRIBUTES)
VISUAL_ATTRIBUTE_LABELS_ES: dict[str, str] = {spec.slug: spec.label_es for spec in VISUAL_ATTRIBUTES}
NUM_VISUAL_ATTRIBUTES: int = len(VISUAL_ATTRIBUTES)
_SLUG_TO_INDEX: dict[str, int] = {spec.slug: idx for idx, spec in enumerate(VISUAL_ATTRIBUTES)}
_ATTR_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(kw) for kw in spec.keywords) + r")(?!\w)",
        flags=re.IGNORECASE,
    )
    for spec in VISUAL_ATTRIBUTES
)

# Explicit curated positives guarantee sharp compositional A+B+C targets on confusable & regional dishes.
CLASS_ATTRIBUTE_POSITIVE_OVERRIDES: dict[str, tuple[str, ...]] = {
    "apple_pie": ("baked_pastry_dough", "fresh_fruit_berry", "sweet_cake_baked_dessert"),
    "baby_back_ribs": ("charred_grilled_meat",),
    "baklava": ("baked_pastry_dough", "sweet_cake_baked_dessert"),
    "beef_carpaccio": ("raw_sliced_protein", "leafy_fresh_salad", "melted_or_curd_cheese"),
    "beef_tartare": ("raw_sliced_protein", "egg_yolk_or_omelette"),
    "beet_salad": ("leafy_fresh_salad", "melted_or_curd_cheese"),
    "beignets": ("crispy_fried_golden", "powdered_sugar_frosting", "baked_pastry_dough"),
    "bibimbap": ("rice_grain_base", "egg_yolk_or_omelette", "ground_or_braised_meat", "leafy_fresh_salad"),
    "bread_pudding": ("sweet_cake_baked_dessert", "baked_pastry_dough"),
    "breakfast_burrito": ("tortilla_wrap_shell", "egg_yolk_or_omelette", "melted_or_curd_cheese", "legumes_beans_corn"),
    "bruschetta": ("bread_bun_roll", "diced_fresh_tomato", "green_herb_chimichurri"),
    "caesar_salad": ("leafy_fresh_salad", "creamy_white_mayo_sauce", "melted_or_curd_cheese"),
    "cannoli": ("baked_pastry_dough", "powdered_sugar_frosting", "chocolate_cocoa_glaze"),
    "caprese_salad": ("diced_fresh_tomato", "melted_or_curd_cheese", "leafy_fresh_salad"),
    "carrot_cake": ("sweet_cake_baked_dessert", "powdered_sugar_frosting"),
    "ceviche": ("raw_sliced_protein", "diced_fresh_tomato"),
    "cheese_plate": ("melted_or_curd_cheese",),
    "cheesecake": ("sweet_cake_baked_dessert",),
    "chicken_curry": ("broth_soup_stew", "rice_grain_base", "ground_or_braised_meat"),
    "chicken_quesadilla": ("tortilla_wrap_shell", "melted_or_curd_cheese"),
    "chicken_wings": ("crispy_fried_golden", "charred_grilled_meat"),
    "chocolate_cake": ("sweet_cake_baked_dessert", "chocolate_cocoa_glaze"),
    "chocolate_mousse": ("chocolate_cocoa_glaze", "cold_creamy_scoop"),
    "churros": ("crispy_fried_golden", "powdered_sugar_frosting", "chocolate_cocoa_glaze"),
    "clam_chowder": ("broth_soup_stew", "battered_fish_seafood"),
    "club_sandwich": ("bread_bun_roll", "cured_or_sliced_ham_meat", "diced_fresh_tomato", "leafy_fresh_salad", "creamy_white_mayo_sauce"),
    "crab_cakes": ("crispy_fried_golden", "breaded_crispy_crust", "battered_fish_seafood"),
    "creme_brulee": ("sweet_cake_baked_dessert",),
    "croque_madame": ("bread_bun_roll", "melted_or_curd_cheese", "cured_or_sliced_ham_meat", "egg_yolk_or_omelette"),
    "cup_cakes": ("sweet_cake_baked_dessert", "powdered_sugar_frosting"),
    "deviled_eggs": ("egg_yolk_or_omelette", "creamy_white_mayo_sauce"),
    "donuts": ("crispy_fried_golden", "powdered_sugar_frosting", "sweet_cake_baked_dessert"),
    "dumplings": ("baked_pastry_dough", "ground_or_braised_meat"),
    "edamame": ("legumes_beans_corn",),
    "eggs_benedict": ("egg_yolk_or_omelette", "bread_bun_roll", "cured_or_sliced_ham_meat"),
    "escargots": ("green_herb_chimichurri",),
    "falafel": ("crispy_fried_golden", "legumes_beans_corn"),
    "filet_mignon": ("charred_grilled_meat",),
    "fish_and_chips": ("fried_potato_sticks", "crispy_fried_golden", "breaded_crispy_crust", "battered_fish_seafood", "creamy_white_mayo_sauce"),
    "foie_gras": ("bread_bun_roll", "ground_or_braised_meat"),
    "french_fries": ("fried_potato_sticks", "crispy_fried_golden"),
    "french_onion_soup": ("broth_soup_stew", "melted_or_curd_cheese", "bread_bun_roll"),
    "french_toast": ("bread_bun_roll", "egg_yolk_or_omelette", "powdered_sugar_frosting"),
    "fried_calamari": ("crispy_fried_golden", "breaded_crispy_crust", "battered_fish_seafood"),
    "fried_rice": ("rice_grain_base", "egg_yolk_or_omelette", "legumes_beans_corn"),
    "frozen_yogurt": ("cold_creamy_scoop", "fresh_fruit_berry"),
    "garlic_bread": ("bread_bun_roll", "green_herb_chimichurri"),
    "gnocchi": ("pasta_noodles", "red_tomato_sauce", "mashed_potato_puree"),
    "greek_salad": ("leafy_fresh_salad", "diced_fresh_tomato", "melted_or_curd_cheese"),
    "grilled_cheese_sandwich": ("bread_bun_roll", "melted_or_curd_cheese", "crispy_fried_golden"),
    "grilled_salmon": ("charred_grilled_meat", "battered_fish_seafood"),
    "guacamole": ("mashed_avocado_green", "diced_fresh_tomato", "tortilla_wrap_shell"),
    "gyoza": ("baked_pastry_dough", "crispy_fried_golden", "ground_or_braised_meat"),
    "hamburger": ("bread_bun_roll", "ground_or_braised_meat", "melted_or_curd_cheese", "diced_fresh_tomato", "leafy_fresh_salad"),
    "hot_and_sour_soup": ("broth_soup_stew", "egg_yolk_or_omelette"),
    "hot_dog": ("bread_bun_roll", "sausage_link", "mustard_ketchup_relish"),
    "huevos_rancheros": ("egg_yolk_or_omelette", "tortilla_wrap_shell", "red_tomato_sauce", "legumes_beans_corn"),
    "hummus": ("legumes_beans_corn",),
    "ice_cream": ("cold_creamy_scoop",),
    "lasagna": ("pasta_noodles", "red_tomato_sauce", "melted_or_curd_cheese", "ground_or_braised_meat"),
    "lobster_bisque": ("broth_soup_stew", "battered_fish_seafood", "creamy_white_mayo_sauce"),
    "lobster_roll_sandwich": ("bread_bun_roll", "battered_fish_seafood", "creamy_white_mayo_sauce"),
    "macaroni_and_cheese": ("pasta_noodles", "melted_or_curd_cheese"),
    "macarons": ("sweet_cake_baked_dessert", "powdered_sugar_frosting"),
    "miso_soup": ("broth_soup_stew",),
    "mussels": ("battered_fish_seafood", "broth_soup_stew"),
    "nachos": ("tortilla_wrap_shell", "melted_or_curd_cheese", "legumes_beans_corn", "mashed_avocado_green"),
    "omelette": ("egg_yolk_or_omelette", "melted_or_curd_cheese"),
    "onion_rings": ("crispy_fried_golden", "breaded_crispy_crust"),
    "oysters": ("raw_sliced_protein", "battered_fish_seafood"),
    "pad_thai": ("pasta_noodles", "egg_yolk_or_omelette"),
    "paella": ("rice_grain_base", "battered_fish_seafood"),
    "pancakes": ("sweet_cake_baked_dessert", "fresh_fruit_berry"),
    "panna_cotta": ("cold_creamy_scoop", "fresh_fruit_berry", "sweet_cake_baked_dessert"),
    "peking_duck": ("crispy_fried_golden", "cured_or_sliced_ham_meat"),
    "pho": ("broth_soup_stew", "pasta_noodles", "leafy_fresh_salad", "green_herb_chimichurri"),
    "pizza": ("baked_pastry_dough", "red_tomato_sauce", "melted_or_curd_cheese"),
    "pork_chop": ("charred_grilled_meat",),
    "poutine": ("fried_potato_sticks", "crispy_fried_golden", "brown_gravy_sauce", "melted_or_curd_cheese"),
    "prime_rib": ("charred_grilled_meat", "brown_gravy_sauce"),
    "pulled_pork_sandwich": ("bread_bun_roll", "ground_or_braised_meat"),
    "ramen": ("broth_soup_stew", "pasta_noodles", "egg_yolk_or_omelette"),
    "ravioli": ("pasta_noodles", "red_tomato_sauce", "melted_or_curd_cheese"),
    "red_velvet_cake": ("sweet_cake_baked_dessert", "powdered_sugar_frosting"),
    "risotto": ("rice_grain_base", "melted_or_curd_cheese"),
    "samosa": ("baked_pastry_dough", "crispy_fried_golden", "mashed_potato_puree", "legumes_beans_corn"),
    "sashimi": ("raw_sliced_protein",),
    "scallops": ("battered_fish_seafood", "charred_grilled_meat"),
    "seaweed_salad": ("leafy_fresh_salad",),
    "shrimp_and_grits": ("battered_fish_seafood", "legumes_beans_corn"),
    "spaghetti_bolognese": ("pasta_noodles", "red_tomato_sauce", "ground_or_braised_meat"),
    "spaghetti_carbonara": ("pasta_noodles", "creamy_white_mayo_sauce", "melted_or_curd_cheese", "cured_or_sliced_ham_meat"),
    "spring_rolls": ("crispy_fried_golden", "baked_pastry_dough", "leafy_fresh_salad"),
    "steak": ("charred_grilled_meat",),
    "strawberry_shortcake": ("sweet_cake_baked_dessert", "fresh_fruit_berry", "powdered_sugar_frosting"),
    "sushi": ("rice_grain_base", "raw_sliced_protein"),
    "tacos": ("tortilla_wrap_shell", "ground_or_braised_meat", "diced_fresh_tomato", "mashed_avocado_green"),
    "takoyaki": ("crispy_fried_golden", "battered_fish_seafood", "creamy_white_mayo_sauce"),
    "tiramisu": ("sweet_cake_baked_dessert", "chocolate_cocoa_glaze"),
    "tuna_tartare": ("raw_sliced_protein", "mashed_avocado_green"),
    "waffles": ("sweet_cake_baked_dessert", "fresh_fruit_berry", "powdered_sugar_frosting"),
    # 24 regional classes
    "alfajores": ("baked_pastry_dough", "sweet_cake_baked_dessert", "powdered_sugar_frosting", "chocolate_cocoa_glaze"),
    "asado": ("charred_grilled_meat", "sausage_link"),
    "cazuela": ("broth_soup_stew", "ground_or_braised_meat", "legumes_beans_corn", "mashed_potato_puree"),
    "choripan": ("sausage_link", "charred_grilled_meat", "bread_bun_roll", "green_herb_chimichurri"),
    "chorizo": ("sausage_link", "charred_grilled_meat"),
    "completo": ("bread_bun_roll", "sausage_link", "mashed_avocado_green", "diced_fresh_tomato", "creamy_white_mayo_sauce"),
    "cookies": ("sweet_cake_baked_dessert", "baked_pastry_dough", "chocolate_cocoa_glaze"),
    "coxinha": ("crispy_fried_golden", "breaded_crispy_crust"),
    "croquetas": ("crispy_fried_golden", "breaded_crispy_crust", "cured_or_sliced_ham_meat"),
    "empanadas": ("baked_pastry_dough", "ground_or_braised_meat"),
    "feijoada": ("broth_soup_stew", "legumes_beans_corn", "rice_grain_base", "sausage_link", "ground_or_braised_meat"),
    "gazpacho": ("broth_soup_stew", "red_tomato_sauce", "diced_fresh_tomato"),
    "guiso_de_fideos": ("broth_soup_stew", "pasta_noodles", "red_tomato_sauce", "ground_or_braised_meat", "mashed_potato_puree"),
    "guiso_de_lentejas": ("broth_soup_stew", "legumes_beans_corn", "sausage_link", "red_tomato_sauce", "ground_or_braised_meat", "cured_or_sliced_ham_meat", "mashed_potato_puree"),
    "guiso_de_mondongo": ("broth_soup_stew", "legumes_beans_corn", "sausage_link", "red_tomato_sauce", "ground_or_braised_meat", "mashed_potato_puree"),
    "locro": ("broth_soup_stew", "legumes_beans_corn", "ground_or_braised_meat", "sausage_link"),
    "milanesa": ("breaded_crispy_crust", "crispy_fried_golden"),
    "milanesa_napolitana": (
        "breaded_crispy_crust",
        "crispy_fried_golden",
        "red_tomato_sauce",
        "melted_or_curd_cheese",
        "cured_or_sliced_ham_meat",
    ),
    "morcilla": ("sausage_link", "charred_grilled_meat"),
    "pao_de_queijo": ("baked_pastry_dough", "melted_or_curd_cheese"),
    "pastel_de_choclo": ("legumes_beans_corn", "ground_or_braised_meat", "baked_pastry_dough"),
    "pulpo_a_la_gallega": ("battered_fish_seafood", "mashed_potato_puree"),
    "shepherd_s_pie": ("mashed_potato_puree", "ground_or_braised_meat", "brown_gravy_sauce", "legumes_beans_corn"),
    "tortilla_de_patatas": ("egg_yolk_or_omelette", "mashed_potato_puree"),
    # 25 expanded classes: comfort/Argentine, pastas, tortas & world fruits
    "polenta_argentina": ("legumes_beans_corn", "red_tomato_sauce", "melted_or_curd_cheese", "ground_or_braised_meat"),
    "papas_al_horno": ("crispy_fried_golden", "mashed_potato_puree", "green_herb_chimichurri"),
    "batatas_fritas": ("fried_potato_sticks", "crispy_fried_golden"),
    "canelones": ("pasta_noodles", "red_tomato_sauce", "creamy_white_mayo_sauce", "melted_or_curd_cheese"),
    "sorrentinos": ("pasta_noodles", "red_tomato_sauce", "melted_or_curd_cheese"),
    "fettuccine_alfredo": ("pasta_noodles", "creamy_white_mayo_sauce", "melted_or_curd_cheese"),
    "penne_arrabbiata": ("pasta_noodles", "red_tomato_sauce", "green_herb_chimichurri"),
    "spaghetti_pesto": ("pasta_noodles", "green_herb_chimichurri", "melted_or_curd_cheese"),
    "tortellini": ("pasta_noodles", "melted_or_curd_cheese", "creamy_white_mayo_sauce"),
    "tagliatelle": ("pasta_noodles", "red_tomato_sauce", "ground_or_braised_meat"),
    "chocotorta": ("sweet_cake_baked_dessert", "chocolate_cocoa_glaze", "cold_creamy_scoop"),
    "lemon_pie": ("sweet_cake_baked_dessert", "baked_pastry_dough", "powdered_sugar_frosting"),
    "pasta_frola": ("sweet_cake_baked_dessert", "baked_pastry_dough", "fresh_fruit_berry"),
    "torta_rogel": ("sweet_cake_baked_dessert", "baked_pastry_dough", "powdered_sugar_frosting"),
    "selva_negra": ("sweet_cake_baked_dessert", "chocolate_cocoa_glaze", "powdered_sugar_frosting", "fresh_fruit_berry"),
    "tres_leches": ("sweet_cake_baked_dessert", "powdered_sugar_frosting", "cold_creamy_scoop"),
    "apple": ("fresh_fruit_berry",),
    "banana": ("fresh_fruit_berry",),
    "orange": ("fresh_fruit_berry",),
    "strawberry": ("fresh_fruit_berry",),
    "grapes": ("fresh_fruit_berry",),
    "watermelon": ("fresh_fruit_berry",),
    "pineapple": ("fresh_fruit_berry",),
    "mango": ("fresh_fruit_berry",),
    "dragon_fruit": ("fresh_fruit_berry",),
}

# Explicit negatives prevent false positives from contrastive phrasing or generic ingredient overlap.
CLASS_ATTRIBUTE_NEGATIVE_OVERRIDES: dict[str, tuple[str, ...]] = {
    "french_fries": (
        "brown_gravy_sauce",
        "melted_or_curd_cheese",
        "battered_fish_seafood",
        "red_tomato_sauce",
        "creamy_white_mayo_sauce",
        "breaded_crispy_crust",
    ),
    "fish_and_chips": ("brown_gravy_sauce", "melted_or_curd_cheese"),
    "hot_dog": (
        "mashed_avocado_green",
        "diced_fresh_tomato",
        "creamy_white_mayo_sauce",
        "green_herb_chimichurri",
    ),
    "completo": ("mustard_ketchup_relish",),
    "milanesa": (
        "red_tomato_sauce",
        "melted_or_curd_cheese",
        "cured_or_sliced_ham_meat",
        "battered_fish_seafood",
        "creamy_white_mayo_sauce",
        "fried_potato_sticks",
    ),
    "milanesa_napolitana": ("battered_fish_seafood", "fried_potato_sticks"),
    "croquetas": ("battered_fish_seafood", "legumes_beans_corn"),
    "coxinha": ("battered_fish_seafood", "legumes_beans_corn"),
    "falafel": ("battered_fish_seafood", "cured_or_sliced_ham_meat"),
    "tortilla_de_patatas": ("melted_or_curd_cheese", "battered_fish_seafood"),
    "omelette": ("mashed_potato_puree",),
    "empanadas": ("legumes_beans_corn",),
    "chorizo": ("bread_bun_roll", "mashed_avocado_green", "diced_fresh_tomato", "creamy_white_mayo_sauce"),
    "choripan": ("mashed_avocado_green", "diced_fresh_tomato", "creamy_white_mayo_sauce", "mustard_ketchup_relish"),
    "spaghetti_bolognese": ("creamy_white_mayo_sauce",),
    "spaghetti_carbonara": ("red_tomato_sauce",),
    "ceviche": ("breaded_crispy_crust", "crispy_fried_golden"),
    "beignets": ("melted_or_curd_cheese",),
    "pao_de_queijo": ("powdered_sugar_frosting", "crispy_fried_golden", "sweet_cake_baked_dessert"),
    "pulpo_a_la_gallega": ("crispy_fried_golden", "breaded_crispy_crust", "red_tomato_sauce"),
    "sashimi": ("rice_grain_base",),
    "macarons": ("chocolate_cocoa_glaze",),
    "pho": ("egg_yolk_or_omelette",),
    "dumplings": ("crispy_fried_golden",),
    "shepherd_s_pie": ("pasta_noodles", "red_tomato_sauce"),
    "lasagna": ("mashed_potato_puree", "brown_gravy_sauce"),
    "locro": ("mashed_potato_puree",),
    "guiso_de_lentejas": ("pasta_noodles", "melted_or_curd_cheese", "crispy_fried_golden", "breaded_crispy_crust"),
    "guiso_de_fideos": ("legumes_beans_corn", "crispy_fried_golden", "breaded_crispy_crust"),
    "guiso_de_mondongo": ("pasta_noodles", "melted_or_curd_cheese", "crispy_fried_golden", "breaded_crispy_crust"),
    "cazuela": ("sausage_link",),
    "beef_carpaccio": ("egg_yolk_or_omelette",),
    "beef_tartare": ("melted_or_curd_cheese",),
    "batatas_fritas": ("brown_gravy_sauce", "melted_or_curd_cheese", "battered_fish_seafood", "red_tomato_sauce"),
    "papas_al_horno": ("fried_potato_sticks", "brown_gravy_sauce", "battered_fish_seafood"),
    "polenta_argentina": ("pasta_noodles", "fried_potato_sticks", "mashed_potato_puree"),
    "canelones": ("mashed_potato_puree", "brown_gravy_sauce"),
    "sorrentinos": ("broth_soup_stew", "crispy_fried_golden"),
    "fettuccine_alfredo": ("red_tomato_sauce",),
    "penne_arrabbiata": ("creamy_white_mayo_sauce",),
    "spaghetti_pesto": ("red_tomato_sauce", "creamy_white_mayo_sauce"),
    "tortellini": ("crispy_fried_golden",),
    "tagliatelle": ("broth_soup_stew",),
    "chocotorta": ("fresh_fruit_berry", "baked_pastry_dough"),
    "lemon_pie": ("chocolate_cocoa_glaze",),
    "pasta_frola": ("chocolate_cocoa_glaze", "powdered_sugar_frosting"),
    "torta_rogel": ("chocolate_cocoa_glaze",),
    "tres_leches": ("chocolate_cocoa_glaze",),
    "apple": ("sweet_cake_baked_dessert", "baked_pastry_dough", "crispy_fried_golden", "powdered_sugar_frosting", "cold_creamy_scoop", "chocolate_cocoa_glaze"),
    "banana": ("sweet_cake_baked_dessert", "baked_pastry_dough", "crispy_fried_golden", "powdered_sugar_frosting", "cold_creamy_scoop", "chocolate_cocoa_glaze"),
    "orange": ("sweet_cake_baked_dessert", "baked_pastry_dough", "crispy_fried_golden", "powdered_sugar_frosting", "cold_creamy_scoop", "chocolate_cocoa_glaze"),
    "strawberry": ("sweet_cake_baked_dessert", "baked_pastry_dough", "crispy_fried_golden", "powdered_sugar_frosting", "cold_creamy_scoop", "chocolate_cocoa_glaze"),
    "grapes": ("sweet_cake_baked_dessert", "baked_pastry_dough", "crispy_fried_golden", "powdered_sugar_frosting", "cold_creamy_scoop", "chocolate_cocoa_glaze"),
    "watermelon": ("sweet_cake_baked_dessert", "baked_pastry_dough", "crispy_fried_golden", "powdered_sugar_frosting", "cold_creamy_scoop", "chocolate_cocoa_glaze"),
    "pineapple": ("sweet_cake_baked_dessert", "baked_pastry_dough", "crispy_fried_golden", "powdered_sugar_frosting", "cold_creamy_scoop", "chocolate_cocoa_glaze"),
    "mango": ("sweet_cake_baked_dessert", "baked_pastry_dough", "crispy_fried_golden", "powdered_sugar_frosting", "cold_creamy_scoop", "chocolate_cocoa_glaze"),
    "dragon_fruit": ("sweet_cake_baked_dessert", "baked_pastry_dough", "crispy_fried_golden", "powdered_sugar_frosting", "cold_creamy_scoop", "chocolate_cocoa_glaze"),
}


def _strip_negated_clauses(raw_phrase: str) -> str:
    """Keep only affirmative text before negation markers so contrastive phrases never trigger cues."""
    text = str(raw_phrase or "").strip().lower()
    if not text:
        return ""
    # Split on punctuation boundaries and discard clauses containing explicit negation cues.
    kept_clauses: list[str] = []
    for clause in _CLAUSE_SPLIT_RE.split(text):
        cleaned = clause.strip()
        if not cleaned or _NEGATION_RE.search(cleaned):
            continue
        kept_clauses.append(cleaned)
    return " ".join(kept_clauses)


def _load_merged_profiles(profiles_path: Path | None = None) -> dict[str, dict[str, list[str]]]:
    from src.disambiguation import EXTRA_CLASS_INGREDIENT_PROFILES
    from src.labels import normalize_label_slug

    resolved_path = (_DEFAULT_PROFILES_PATH if profiles_path is None else Path(profiles_path)).resolve()
    try:
        st = resolved_path.stat() if resolved_path.is_file() else None
    except OSError:
        st = None
    cache_key = (
        str(resolved_path),
        int(st.st_mtime_ns) if st is not None else -1,
        int(st.st_size) if st is not None else -1,
    )
    cached = _PROFILES_CACHE.get(cache_key)
    if cached is not None:
        return cached

    merged: dict[str, dict[str, list[str]]] = {}
    if st is not None:
        try:
            raw = json.loads(resolved_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for k, v in raw.items():
                    if isinstance(v, dict):
                        norm_k = normalize_label_slug(str(k))
                        if norm_k:
                            merged[norm_k] = v
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            pass

    for cls_slug, profile in EXTRA_CLASS_INGREDIENT_PROFILES.items():
        merged.setdefault(cls_slug, profile)

    if len(_PROFILES_CACHE) >= 8:
        _PROFILES_CACHE.clear()
    _PROFILES_CACHE[cache_key] = merged
    return merged


def build_class_attribute_matrix(
    label_names: Sequence[str],
    profiles_path: Path | None = None,
) -> torch.Tensor:
    """Build deterministic binary matrix (num_classes, NUM_VISUAL_ATTRIBUTES) from profiles + rules."""
    from src.labels import normalize_label_slug

    profiles = _load_merged_profiles(profiles_path=profiles_path)
    matrix = torch.zeros((len(label_names), NUM_VISUAL_ATTRIBUTES), dtype=torch.float32)

    for row_idx, raw_label in enumerate(label_names):
        slug = normalize_label_slug(str(raw_label))
        profile = profiles.get(slug) or profiles.get(str(raw_label)) or {}

        positive_fragments = [slug.replace("_", " ")]
        for field_name in ("ingredients", "preparations"):
            items = profile.get(field_name)
            if isinstance(items, list):
                for entry in items:
                    clean_entry = _strip_negated_clauses(str(entry))
                    if clean_entry:
                        positive_fragments.append(clean_entry)
        corpus = " ".join(positive_fragments)

        for attr_idx, pattern in enumerate(_ATTR_PATTERNS):
            if pattern.search(corpus):
                matrix[row_idx, attr_idx] = 1.0

        for pos_attr in CLASS_ATTRIBUTE_POSITIVE_OVERRIDES.get(slug, ()):
            idx = _SLUG_TO_INDEX.get(pos_attr)
            if idx is not None:
                matrix[row_idx, idx] = 1.0

        for neg_attr in CLASS_ATTRIBUTE_NEGATIVE_OVERRIDES.get(slug, ()):
            idx = _SLUG_TO_INDEX.get(neg_attr)
            if idx is not None:
                matrix[row_idx, idx] = 0.0

    return matrix


def decode_top_visual_attributes(
    attr_logits: torch.Tensor,
    top_k: int = 5,
    threshold: float = 0.25,
) -> list[tuple[str, float]]:
    """Decode model visual attribute logits into sorted (slug, prob) pairs above threshold."""
    if int(top_k) <= 0:
        return []
    probs = torch.sigmoid(attr_logits.detach().float()).squeeze(0)
    if probs.ndim != 1 or probs.numel() == 0:
        return []
    count = min(int(top_k), int(probs.numel()))
    values, indices = probs.topk(count)
    results: list[tuple[str, float]] = []
    for val, idx in zip(values.tolist(), indices.tolist()):
        fval = float(val)
        if not math.isfinite(fval) or fval < float(threshold):
            continue
        slug = VISUAL_ATTRIBUTE_SLUGS[idx] if idx < len(VISUAL_ATTRIBUTE_SLUGS) else f"attr_{idx}"
        results.append((slug, fval))
    return results

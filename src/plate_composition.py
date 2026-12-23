from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any
import unicodedata

from PIL import Image

from src.disambiguation import CONFUSABLE_PAIRS
from src.labels import normalize_label_slug
from src.visual_attributes import CLASS_ATTRIBUTE_POSITIVE_OVERRIDES

_OPPOSITE_HALF_PAIRS: tuple[tuple[str, str], ...] = (("left", "right"), ("top", "bottom"))

REGION_SPECS: tuple[tuple[str, str, tuple[float, float, float, float]], ...] = (
    ("left", "mitad izquierda", (0.0, 0.0, 0.60, 1.0)),
    ("right", "mitad derecha", (0.40, 0.0, 1.0, 1.0)),
    ("top", "mitad superior", (0.0, 0.0, 1.0, 0.60)),
    ("bottom", "mitad inferior", (0.0, 0.40, 1.0, 1.0)),
    ("top_left", "arriba a la izquierda", (0.0, 0.0, 0.58, 0.58)),
    ("top_right", "arriba a la derecha", (0.42, 0.0, 1.0, 0.58)),
    ("bottom_left", "abajo a la izquierda", (0.0, 0.42, 0.58, 1.0)),
    ("bottom_right", "abajo a la derecha", (0.42, 0.42, 1.0, 1.0)),
)

REGION_LABELS_ES: dict[str, str] = {
    "full": "plato completo",
    **{slug: label_es for slug, label_es, _ in REGION_SPECS},
}

SIDE_DISH_CLASSES: frozenset[str] = frozenset(
    {
        "french_fries",
        "papas_al_horno",
        "batatas_fritas",
        "onion_rings",
        "garlic_bread",
        "caesar_salad",
        "greek_salad",
        "caprese_salad",
        "beet_salad",
        "seaweed_salad",
        "guacamole",
        "hummus",
        "edamame",
        "spring_rolls",
        "pao_de_queijo",
        "fried_rice",
        "miso_soup",
        "bruschetta",
        "macaroni_and_cheese",
        "deviled_eggs",
        "cheese_plate",
        "nachos",
        "samosa",
        "falafel",
        "croquetas",
        "coxinha",
        "gyoza",
        "dumplings",
    }
)

SHARED_COMPANION_CLASSES: frozenset[str] = frozenset(
    {
        "chorizo",
        "morcilla",
        "empanadas",
        "omelette",
        "tortilla_de_patatas",
        "fried_calamari",
        "chicken_wings",
        "risotto",
        "gnocchi",
        "mussels",
        "oysters",
        "clam_chowder",
        "french_onion_soup",
        "lobster_bisque",
        "gazpacho",
    }
)

DESSERT_COMPANION_CLASSES: frozenset[str] = frozenset(
    {
        "ice_cream",
        "frozen_yogurt",
        "chocolate_mousse",
        "churros",
        "cookies",
        "macarons",
        "alfajores",
        "apple",
        "banana",
        "orange",
        "strawberry",
        "grapes",
        "watermelon",
        "pineapple",
        "mango",
        "dragon_fruit",
    }
)

DESSERT_CLASSES: frozenset[str] = DESSERT_COMPANION_CLASSES | frozenset(
    {
        "apple_pie",
        "baklava",
        "beignets",
        "bread_pudding",
        "cannoli",
        "carrot_cake",
        "cheesecake",
        "chocotorta",
        "chocolate_cake",
        "creme_brulee",
        "cup_cakes",
        "donuts",
        "french_toast",
        "lemon_pie",
        "pancakes",
        "panna_cotta",
        "pasta_frola",
        "red_velvet_cake",
        "selva_negra",
        "strawberry_shortcake",
        "tiramisu",
        "torta_rogel",
        "tres_leches",
        "waffles",
    }
)

# Classes within each group are alternative interpretations of one plate or already include the other.
_STATIC_MUTUALLY_EXCLUSIVE_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"french_fries", "poutine", "fish_and_chips", "batatas_fritas", "papas_al_horno"}),
    frozenset({"hot_dog", "completo", "choripan"}),
    frozenset({"milanesa", "milanesa_napolitana", "fish_and_chips"}),
    frozenset({"milanesa", "pork_chop"}),
    frozenset({"milanesa", "crab_cakes"}),
    frozenset({"milanesa_napolitana", "pizza"}),
    frozenset({"milanesa_napolitana", "pork_chop"}),
    frozenset({"milanesa_napolitana", "crab_cakes"}),
    frozenset({"chorizo", "choripan"}),
    frozenset(
        {
            "spaghetti_bolognese",
            "spaghetti_carbonara",
            "lasagna",
            "ravioli",
            "gnocchi",
            "canelones",
            "sorrentinos",
            "fettuccine_alfredo",
            "penne_arrabbiata",
            "spaghetti_pesto",
            "tortellini",
            "tagliatelle",
        }
    ),
    frozenset({"polenta_argentina", "locro", "shepherd_s_pie", "shrimp_and_grits", "macaroni_and_cheese"}),
    frozenset({"steak", "filet_mignon", "prime_rib", "pork_chop", "asado"}),
    frozenset({"beet_salad", "caesar_salad", "caprese_salad", "greek_salad", "seaweed_salad"}),
    frozenset(
        {
            "hamburger",
            "pulled_pork_sandwich",
            "club_sandwich",
            "grilled_cheese_sandwich",
            "lobster_roll_sandwich",
            "croque_madame",
        }
    ),
    frozenset({"tacos", "breakfast_burrito", "chicken_quesadilla"}),
    frozenset({"sushi", "sashimi"}),
    frozenset({"ramen", "pho", "hot_and_sour_soup"}),
    frozenset({"clam_chowder", "lobster_bisque", "french_onion_soup", "miso_soup", "gazpacho", "cazuela", "locro", "guiso_de_lentejas", "guiso_de_fideos", "guiso_de_mondongo"}),
    frozenset({"spaghetti_bolognese", "spaghetti_carbonara", "lasagna", "ravioli", "gnocchi", "canelones", "sorrentinos", "fettuccine_alfredo", "penne_arrabbiata", "spaghetti_pesto", "tortellini", "tagliatelle", "guiso_de_fideos"}),
    frozenset({"dumplings", "gyoza"}),
    frozenset({"croquetas", "coxinha", "falafel", "crab_cakes", "takoyaki"}),
    frozenset({"pancakes", "waffles", "french_toast"}),
    frozenset({"ice_cream", "frozen_yogurt", "panna_cotta", "chocolate_mousse"}),
    frozenset(
        {
            "chocolate_cake",
            "carrot_cake",
            "red_velvet_cake",
            "cheesecake",
            "cup_cakes",
            "strawberry_shortcake",
            "tiramisu",
            "bread_pudding",
            "chocotorta",
            "lemon_pie",
            "pasta_frola",
            "torta_rogel",
            "selva_negra",
            "tres_leches",
        }
    ),
    frozenset({"apple", "apple_pie"}),
    frozenset({"strawberry", "strawberry_shortcake"}),
    frozenset({"donuts", "beignets", "churros"}),
    frozenset({"cookies", "alfajores", "macarons"}),
    frozenset({"beef_carpaccio", "beef_tartare", "tuna_tartare"}),
    frozenset({"fried_rice", "risotto", "paella", "bibimbap"}),
)

MUTUALLY_EXCLUSIVE_GROUPS: tuple[frozenset[str], ...] = (
    tuple(frozenset(pair.classes) for pair in CONFUSABLE_PAIRS) + _STATIC_MUTUALLY_EXCLUSIVE_GROUPS
)


def _build_mutually_exclusive_map() -> dict[str, frozenset[str]]:
    excl: dict[str, set[str]] = defaultdict(set)
    for group in MUTUALLY_EXCLUSIVE_GROUPS:
        for item in group:
            excl[item].update(group)
    return {k: frozenset(v - {k}) for k, v in excl.items()}


_MUTUALLY_EXCLUSIVE_MAP: dict[str, frozenset[str]] = _build_mutually_exclusive_map()

DISH_DISPLAY_ES: dict[str, str] = {
    "alfajores": "Alfajores",
    "apple_pie": "Tarta de manzana",
    "asado": "Asado",
    "baby_back_ribs": "Costillas a la barbacoa",
    "baklava": "Baklava",
    "beef_carpaccio": "Carpaccio de carne",
    "beef_tartare": "Steak tartare",
    "beet_salad": "Ensalada de remolacha",
    "beignets": "Beignets",
    "bibimbap": "Bibimbap",
    "bread_pudding": "Budín de pan",
    "breakfast_burrito": "Burrito de desayuno",
    "bruschetta": "Bruschetta",
    "caesar_salad": "Ensalada César",
    "cannoli": "Cannoli",
    "caprese_salad": "Ensalada Caprese",
    "carrot_cake": "Torta de zanahoria",
    "cazuela": "Cazuela",
    "ceviche": "Ceviche",
    "cheese_plate": "Tabla de quesos",
    "cheesecake": "Cheesecake",
    "chicken_curry": "Pollo al curry",
    "chicken_quesadilla": "Quesadilla de pollo",
    "chicken_wings": "Alitas de pollo",
    "chocolate_cake": "Torta de chocolate",
    "chocolate_mousse": "Mousse de chocolate",
    "choripan": "Choripán",
    "chorizo": "Chorizo",
    "churros": "Churros",
    "clam_chowder": "Sopa cremosa de almejas",
    "club_sandwich": "Club sándwich",
    "completo": "Completo chileno",
    "cookies": "Galletas / Cookies",
    "coxinha": "Coxinha",
    "crab_cakes": "Croquetas de cangrejo",
    "creme_brulee": "Crème brûlée",
    "croque_madame": "Croque madame",
    "croquetas": "Croquetas",
    "cup_cakes": "Cupcakes",
    "deviled_eggs": "Huevos rellenos",
    "donuts": "Donas / Donuts",
    "dumplings": "Dumplings",
    "edamame": "Edamame",
    "eggs_benedict": "Huevos Benedict",
    "empanadas": "Empanadas",
    "escargots": "Caracoles (Escargots)",
    "falafel": "Falafel",
    "feijoada": "Feijoada",
    "filet_mignon": "Filet mignon",
    "fish_and_chips": "Fish and Chips",
    "foie_gras": "Foie gras",
    "french_fries": "Papas fritas",
    "french_onion_soup": "Sopa de cebolla francesa",
    "french_toast": "Tostadas francesas",
    "fried_calamari": "Rabas / Calamares fritos",
    "fried_rice": "Arroz frito",
    "frozen_yogurt": "Yogur helado",
    "garlic_bread": "Pan de ajo",
    "gazpacho": "Gazpacho",
    "gnocchi": "Ñoquis (Gnocchi)",
    "greek_salad": "Ensalada griega",
    "grilled_cheese_sandwich": "Sándwich de queso grillado",
    "grilled_salmon": "Salmón grillado",
    "guacamole": "Guacamole",
    "guiso_de_fideos": "Guiso de fideos",
    "guiso_de_lentejas": "Guiso de lentejas",
    "guiso_de_mondongo": "Guiso de mondongo",
    "gyoza": "Gyozas",
    "hamburger": "Hamburguesa",
    "hot_and_sour_soup": "Sopa agripicante",
    "hot_dog": "Hot Dog",
    "huevos_rancheros": "Huevos rancheros",
    "hummus": "Hummus",
    "ice_cream": "Helado",
    "lasagna": "Lasaña",
    "lobster_bisque": "Bisque de langosta",
    "lobster_roll_sandwich": "Sándwich de langosta",
    "locro": "Locro",
    "macaroni_and_cheese": "Macarrones con queso",
    "macarons": "Macarons",
    "milanesa": "Milanesa",
    "milanesa_napolitana": "Milanesa a la napolitana",
    "miso_soup": "Sopa de miso",
    "morcilla": "Morcilla",
    "mussels": "Mejillones",
    "nachos": "Nachos",
    "omelette": "Omelette",
    "onion_rings": "Aros de cebolla",
    "oysters": "Ostras",
    "pad_thai": "Pad Thai",
    "paella": "Paella",
    "pancakes": "Panqueques (Pancakes)",
    "panna_cotta": "Panna cotta",
    "pao_de_queijo": "Pan de queso (Pão de queijo)",
    "pastel_de_choclo": "Pastel de choclo",
    "peking_duck": "Pato laqueado",
    "pho": "Sopa Pho",
    "pizza": "Pizza",
    "pork_chop": "Costilla / Chuleta de cerdo",
    "poutine": "Poutine",
    "prime_rib": "Prime rib",
    "pulled_pork_sandwich": "Sándwich de cerdo desmechado",
    "pulpo_a_la_gallega": "Pulpo a la gallega",
    "ramen": "Ramen",
    "ravioli": "Ravioles",
    "red_velvet_cake": "Torta Red Velvet",
    "risotto": "Risotto",
    "samosa": "Samosas",
    "sashimi": "Sashimi",
    "scallops": "Vieiras grilladas",
    "seaweed_salad": "Ensalada de algas",
    "shepherd_s_pie": "Pastel de papa (Shepherd's pie)",
    "shrimp_and_grits": "Camarones con sémola",
    "spaghetti_bolognese": "Spaghetti a la boloñesa",
    "spaghetti_carbonara": "Spaghetti a la carbonara",
    "spring_rolls": "Arrolladitos primavera",
    "steak": "Bife / Steak",
    "strawberry_shortcake": "Torta de frutillas",
    "sushi": "Sushi",
    "tacos": "Tacos",
    "takoyaki": "Takoyaki",
    "tiramisu": "Tiramisú",
    "tortilla_de_patatas": "Tortilla de papas",
    "tuna_tartare": "Tartar de atún",
    "waffles": "Waffles",
    "polenta_argentina": "Polenta argentina",
    "papas_al_horno": "Papas al horno",
    "batatas_fritas": "Batatas fritas",
    "canelones": "Canelones",
    "sorrentinos": "Sorrentinos",
    "fettuccine_alfredo": "Fettuccine Alfredo",
    "penne_arrabbiata": "Penne all'arrabbiata",
    "spaghetti_pesto": "Spaghetti al pesto",
    "tortellini": "Tortellini",
    "tagliatelle": "Tagliatelle",
    "chocotorta": "Chocotorta",
    "lemon_pie": "Lemon Pie",
    "pasta_frola": "Pasta frola",
    "torta_rogel": "Torta Rogel",
    "selva_negra": "Torta Selva Negra",
    "tres_leches": "Torta Tres Leches",
    "apple": "Manzana",
    "banana": "Banana / Plátano",
    "orange": "Naranja",
    "strawberry": "Frutillas / Fresas",
    "grapes": "Uvas",
    "watermelon": "Sandía",
    "pineapple": "Ananá / Piña",
    "mango": "Mango",
    "dragon_fruit": "Pitaya / Fruta del dragón",
}

TEXT_CLASS_ALIASES: dict[str, tuple[str, ...]] = {
    "alfajores": ("alfajor", "alfajores"),
    "apple": ("apple", "manzana"),
    "apple_pie": ("apple pie", "tarta de manzana", "pastel de manzana"),
    "asado": ("asado", "parrilla", "parrillada"),
    "baby_back_ribs": ("baby back ribs", "costillas barbacoa", "costillas a la barbacoa"),
    "banana": ("banana", "platano", "plátano"),
    "batatas_fritas": ("batatas fritas", "sweet potato fries", "boniatos fritos"),
    "beet_salad": ("beet salad", "ensalada de remolacha"),
    "bruschetta": ("bruschetta",),
    "caesar_salad": ("caesar salad", "ensalada cesar", "ensalada césar"),
    "caprese_salad": ("caprese salad", "ensalada caprese"),
    "cazuela": ("cazuela",),
    "ceviche": ("ceviche", "cebiche"),
    "cheese_plate": ("cheese plate", "tabla de quesos", "picada"),
    "cheesecake": ("cheesecake", "tarta de queso"),
    "chicken_wings": ("chicken wings", "alitas de pollo"),
    "chocolate_cake": ("chocolate cake", "torta de chocolate", "pastel de chocolate"),
    "chocolate_mousse": ("chocolate mousse", "mousse de chocolate"),
    "choripan": ("choripan", "choripán"),
    "chorizo": ("chorizo",),
    "churros": ("churros",),
    "club_sandwich": ("club sandwich", "club sándwich"),
    "completo": ("completo", "completo italiano", "completo chileno"),
    "cookies": ("cookies", "galletas", "galletitas"),
    "coxinha": ("coxinha",),
    "croquetas": ("croqueta", "croquetas", "croquettes"),
    "deviled_eggs": ("deviled eggs", "huevos rellenos"),
    "donuts": ("donuts", "donas", "rosquillas"),
    "dumplings": ("dumplings",),
    "edamame": ("edamame",),
    "empanadas": ("empanada", "empanadas"),
    "falafel": ("falafel",),
    "feijoada": ("feijoada",),
    "filet_mignon": ("filet mignon", "lomo"),
    "fish_and_chips": ("fish and chips", "pescado con papas"),
    "french_fries": ("french fries", "papas fritas", "patatas fritas", "fries"),
    "fried_calamari": ("fried calamari", "rabas", "calamares fritos"),
    "fried_rice": ("fried rice", "arroz frito"),
    "frozen_yogurt": ("frozen yogurt", "yogur helado"),
    "garlic_bread": ("garlic bread", "pan de ajo"),
    "gazpacho": ("gazpacho",),
    "gnocchi": ("gnocchi", "ñoquis"),
    "greek_salad": ("greek salad", "ensalada griega"),
    "grilled_salmon": ("grilled salmon", "salmon grillado", "salmón grillado"),
    "guacamole": ("guacamole",),
    "guiso_de_fideos": ("guiso de fideos", "fideos con tuco guiso"),
    "guiso_de_lentejas": ("guiso de lentejas", "lentejas guisadas", "lentejas con chorizo"),
    "guiso_de_mondongo": ("guiso de mondongo", "mondongo", "callos a la madrileña", "callos"),
    "gyoza": ("gyoza", "gyozas"),
    "hamburger": ("hamburger", "burger", "hamburguesa"),
    "hot_dog": ("hot dog", "pancho", "perro caliente"),
    "hummus": ("hummus",),
    "ice_cream": ("ice cream", "helado"),
    "lasagna": ("lasagna", "lasaña"),
    "locro": ("locro",),
    "macaroni_and_cheese": ("macaroni and cheese", "mac and cheese", "macarrones con queso"),
    "macarons": ("macarons",),
    "milanesa": ("milanesa",),
    "milanesa_napolitana": ("milanesa napolitana", "milanesa a la napolitana"),
    "miso_soup": ("miso soup", "sopa de miso"),
    "morcilla": ("morcilla", "blood sausage"),
    "nachos": ("nachos",),
    "omelette": ("omelette",),
    "onion_rings": ("onion rings", "aros de cebolla"),
    "paella": ("paella",),
    "pancakes": ("pancakes", "panqueques"),
    "pao_de_queijo": ("pao de queijo", "pan de queso", "pão de queijo"),
    "pastel_de_choclo": ("pastel de choclo",),
    "pho": ("pho", "sopa pho"),
    "pizza": ("pizza",),
    "pork_chop": ("pork chop", "chuleta de cerdo", "costilla de cerdo"),
    "poutine": ("poutine",),
    "pulled_pork_sandwich": ("pulled pork", "cerdo desmechado"),
    "pulpo_a_la_gallega": ("pulpo a la gallega",),
    "ramen": ("ramen",),
    "ravioli": ("ravioli", "ravioles"),
    "risotto": ("risotto",),
    "samosa": ("samosa", "samosas"),
    "sashimi": ("sashimi",),
    "seaweed_salad": ("seaweed salad", "ensalada de algas"),
    "shepherd_s_pie": ("shepherd's pie", "shepherds pie", "pastel de papa"),
    "spaghetti_bolognese": ("bolognese", "boloñesa", "espagueti"),
    "spaghetti_carbonara": ("carbonara",),
    "spring_rolls": ("spring rolls", "arrolladitos primavera"),
    "steak": ("steak", "bife", "churrasco"),
    "sushi": ("sushi",),
    "tacos": ("tacos",),
    "tiramisu": ("tiramisu", "tiramisú"),
    "tortilla_de_patatas": ("tortilla de patatas", "tortilla de papas", "spanish omelette"),
    "canelones": ("canelones", "cannelloni"),
    "chocotorta": ("chocotorta",),
    "dragon_fruit": ("dragon fruit", "pitaya", "fruta del dragon"),
    "fettuccine_alfredo": ("fettuccine alfredo", "alfredo"),
    "grapes": ("grapes", "uva", "uvas"),
    "lemon_pie": ("lemon pie", "lemon meringue pie"),
    "mango": ("mango",),
    "orange": ("orange", "naranja"),
    "papas_al_horno": ("papas al horno", "baked potatoes", "roasted potatoes"),
    "pasta_frola": ("pasta frola", "pastafrola"),
    "penne_arrabbiata": ("penne arrabbiata", "arrabbiata"),
    "pineapple": ("pineapple", "anana", "ananá", "piña"),
    "polenta_argentina": ("polenta", "polenta argentina", "polenta con tuco"),
    "selva_negra": ("selva negra", "black forest cake"),
    "sorrentinos": ("sorrentinos", "sorrentino"),
    "spaghetti_pesto": ("spaghetti pesto", "pasta al pesto", "pesto"),
    "strawberry": ("strawberry", "strawberries", "frutilla", "frutillas", "fresa", "fresas"),
    "tagliatelle": ("tagliatelle", "tallarines"),
    "torta_rogel": ("torta rogel", "rogel"),
    "tortellini": ("tortellini",),
    "tres_leches": ("tres leches", "torta tres leches"),
    "waffles": ("waffles",),
    "watermelon": ("watermelon", "sandia", "sandía"),
}

ATTRIBUTE_TO_COMPANION_HINTS: dict[str, tuple[str, ...]] = {
    "fried_potato_sticks": ("french_fries",),
    "leafy_fresh_salad": ("caesar_salad", "greek_salad", "caprese_salad", "beet_salad", "seaweed_salad"),
    "sausage_link": ("chorizo", "morcilla", "hot_dog"),
    "mashed_avocado_green": ("guacamole",),
    "cold_creamy_scoop": ("ice_cream", "frozen_yogurt", "chocolate_mousse"),
    "broth_soup_stew": ("miso_soup", "clam_chowder", "french_onion_soup", "lobster_bisque", "gazpacho"),
    "rice_grain_base": ("fried_rice", "risotto"),
    "bread_bun_roll": ("garlic_bread", "bruschetta", "pao_de_queijo"),
}

_ENCLOSING_HALVES: dict[str, tuple[str, str]] = {
    "top_left": ("top", "left"),
    "top_right": ("top", "right"),
    "bottom_left": ("bottom", "left"),
    "bottom_right": ("bottom", "right"),
}

_REGION_QUADRANTS: dict[str, frozenset[str]] = {
    "top_left": frozenset({"tl"}),
    "top_right": frozenset({"tr"}),
    "bottom_left": frozenset({"bl"}),
    "bottom_right": frozenset({"br"}),
    "top": frozenset({"tl", "tr"}),
    "bottom": frozenset({"bl", "br"}),
    "left": frozenset({"tl", "bl"}),
    "right": frozenset({"tr", "br"}),
    "full": frozenset({"tl", "tr", "bl", "br"}),
}


def _fold_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


_TEXT_NEGATION_RE = re.compile(
    r"(?:^|\b)(?:no|not|without|never|sin)\b",
    flags=re.IGNORECASE,
)
_TEXT_CLAUSE_SPLIT_RE = re.compile(r"[,.;/|]+")
_ALIAS_PATTERNS: dict[str, re.Pattern[str]] = {
    slug: re.compile(
        r"(?<!\w)(?:" + "|".join(re.escape(_fold_accents(alias.lower())) for alias in aliases) + r")(?!\w)",
        flags=re.IGNORECASE,
    )
    for slug, aliases in TEXT_CLASS_ALIASES.items()
    if aliases
}


def _build_cand_to_attrs() -> dict[str, frozenset[str]]:
    mapping: dict[str, set[str]] = defaultdict(set)
    for cls_slug, attrs in CLASS_ATTRIBUTE_POSITIVE_OVERRIDES.items():
        mapping[cls_slug].update(attrs)
    for attr_name, hint_targets in ATTRIBUTE_TO_COMPANION_HINTS.items():
        for target in hint_targets:
            mapping[target].add(attr_name)
    return {k: frozenset(v) for k, v in mapping.items()}


_CAND_TO_ATTRS: dict[str, frozenset[str]] = _build_cand_to_attrs()


def _regions_are_disjoint(region_a: str, region_b: str) -> bool:
    """Return True if two named plate regions occupy non-overlapping sub-quadrants."""
    qa = _REGION_QUADRANTS.get(region_a)
    qb = _REGION_QUADRANTS.get(region_b)
    if qa is None or qb is None:
        return False
    return qa.isdisjoint(qb)


@dataclass(frozen=True)
class PlateItem:
    """Single detected dish component within a multi-dish plate."""

    slug: str
    display_es: str
    role: str
    confidence: float
    region: str
    region_es: str
    evidence: str


@dataclass(frozen=True)
class PlateComposition:
    """Compositional breakdown of primary (A) and companion (B) dishes in one image."""

    is_composed: bool
    primary: PlateItem | None
    accompaniments: tuple[PlateItem, ...]
    composed_slugs: tuple[str, ...]
    display_es: str
    summary_es: str


def build_plate_region_crops(rgb_img: Image.Image) -> list[tuple[str, Image.Image]]:
    """Build 8 overlapping spatial crops to isolate sides and co-occurring dishes cleanly."""
    w, h = rgb_img.size
    if w < 32 or h < 32:
        return []

    crops: list[tuple[str, Image.Image]] = []
    for region_slug, _, (fx0, fy0, fx1, fy1) in REGION_SPECS:
        x0 = max(0, min(w - 1, int(round(fx0 * w))))
        y0 = max(0, min(h - 1, int(round(fy0 * h))))
        x1 = max(x0 + 1, min(w, int(round(fx1 * w))))
        y1 = max(y0 + 1, min(h, int(round(fy1 * h))))
        crops.append((region_slug, rgb_img.crop((x0, y0, x1, y1))))
    return crops


def format_dish_name_es(slug: str) -> str:
    """Convert an internal dish slug into a readable Spanish display label."""
    norm = normalize_label_slug(slug)
    if norm in DISH_DISPLAY_ES:
        return DISH_DISPLAY_ES[norm]
    return norm.replace("_", " ").title() if norm else str(slug)


def get_dish_role(slug: str) -> str:
    """Return culinary pairing role ('side', 'shared', 'dessert', or 'main') for a dish."""
    norm = normalize_label_slug(slug)
    if norm in SIDE_DISH_CLASSES:
        return "side"
    if norm in SHARED_COMPANION_CLASSES:
        return "shared"
    if norm in DESSERT_CLASSES:
        return "dessert"
    return "main"


def is_compatible_plate_pair(slug_a: str, slug_b: str) -> bool:
    """Check whether two dishes can coexist as distinct items on the same plate."""
    a = normalize_label_slug(slug_a)
    b = normalize_label_slug(slug_b)
    if not a or not b or a == b:
        return False

    return b not in _MUTUALLY_EXCLUSIVE_MAP.get(a, frozenset())


def _extract_mentioned_classes(text_query: str, available_set: set[str]) -> set[str]:
    raw_text = str(text_query or "").strip()
    if not raw_text:
        return set()

    positive_clauses: list[str] = []
    for clause in _TEXT_CLAUSE_SPLIT_RE.split(_fold_accents(raw_text).lower()):
        cleaned = clause.strip()
        if not cleaned or _TEXT_NEGATION_RE.search(cleaned):
            continue
        positive_clauses.append(cleaned)
    if not positive_clauses:
        return set()
    searchable = " ".join(positive_clauses)

    mentioned: set[str] = set()
    for slug, pattern in _ALIAS_PATTERNS.items():
        if available_set and slug not in available_set:
            continue
        if pattern.search(searchable):
            mentioned.add(slug)

    for slug in available_set:
        if slug in mentioned:
            continue
        spaced = slug.replace("_", " ")
        if spaced and re.search(rf"(?<!\w){re.escape(spaced)}(?!\w)", searchable):
            mentioned.add(slug)
    return mentioned


def _region_prob_dict(pairs: Sequence[tuple[str, float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for raw_lbl, raw_prob in pairs:
        slug = normalize_label_slug(str(raw_lbl))
        if not slug:
            continue
        prob = float(raw_prob)
        if slug not in out or prob > out[slug]:
            out[slug] = prob
    return out


def _is_attr_supported(
    cand_slug: str,
    anchor_own_attrs: set[str],
    active_non_anchor_attrs: set[str],
) -> bool:
    """Check whether observed non-anchor visual textures uniquely corroborate a candidate dish."""
    if not active_non_anchor_attrs:
        return False
    cand_attrs = _CAND_TO_ATTRS.get(cand_slug, frozenset())
    unique_cand_attrs = cand_attrs - anchor_own_attrs
    return bool(unique_cand_attrs & active_non_anchor_attrs)


def analyze_plate_composition(
    full_top5: Sequence[tuple[str, float]] | None,
    region_predictions: Mapping[str, Sequence[tuple[str, float]]] | None = None,
    visual_attributes: Sequence[tuple[str, float]] | None = None,
    text_query: str = "",
    available_labels: Iterable[str] | None = None,
    max_accompaniments: int = 3,
) -> PlateComposition:
    """Detect co-occurring A + B (+ C + D) dishes across spatial regions and attribute/text cues."""
    norm_full: list[tuple[str, float]] = []
    for raw_lbl, raw_prob in full_top5 or ():
        slug = normalize_label_slug(str(raw_lbl))
        if slug:
            norm_full.append((slug, float(raw_prob)))

    if not norm_full:
        return PlateComposition(
            is_composed=False,
            primary=None,
            accompaniments=(),
            composed_slugs=(),
            display_es="",
            summary_es="",
        )

    anchor_slug, anchor_prob = norm_full[0]
    norm_avail = {
        norm
        for lbl in (available_labels or ())
        if (norm := normalize_label_slug(str(lbl)))
    }
    full_prob_map: dict[str, float] = {}
    for slug, prob in norm_full:
        if slug not in full_prob_map or prob > full_prob_map[slug]:
            full_prob_map[slug] = prob
    mentioned_classes = _extract_mentioned_classes(text_query, norm_avail)
    anchor_own_attrs = set(CLASS_ATTRIBUTE_POSITIVE_OVERRIDES.get(anchor_slug, ()))
    active_non_anchor_attrs = {
        str(attr_slug)
        for attr_slug, attr_prob in (visual_attributes or ())
        if float(attr_prob) >= 0.45 and str(attr_slug) not in anchor_own_attrs
    }

    win_count: dict[str, int] = defaultdict(int)
    won_regions: dict[str, set[str]] = defaultdict(set)
    best_win_prob: dict[str, float] = defaultdict(float)
    best_win_region: dict[str, str] = {}
    best_win_margin: dict[str, float] = {}
    max_region_prob: dict[str, float] = defaultdict(float)
    region_top1: dict[str, tuple[str, float]] = {}
    quadrant_names = frozenset({"top_left", "top_right", "bottom_left", "bottom_right"})

    for region_name, reg_pairs in (region_predictions or {}).items():
        if not reg_pairs:
            continue
        reg_probs = _region_prob_dict(reg_pairs)
        for slug, prob in reg_probs.items():
            if prob > max_region_prob[slug]:
                max_region_prob[slug] = prob

        top1_slug = normalize_label_slug(str(reg_pairs[0][0]))
        top1_prob = float(reg_pairs[0][1])
        if not top1_slug:
            continue
        region_top1[region_name] = (top1_slug, top1_prob)
        win_count[top1_slug] += 1
        if region_name != "full":
            won_regions[top1_slug].add(region_name)
        anchor_in_region = reg_probs.get(anchor_slug, 0.0)
        margin = top1_prob - anchor_in_region
        if margin > best_win_margin.get(top1_slug, float("-inf")):
            best_win_margin[top1_slug] = margin
        if top1_prob >= best_win_prob[top1_slug]:
            best_win_prob[top1_slug] = top1_prob
            best_win_region[top1_slug] = region_name

    is_multi_region_scan = len(region_top1) >= 2
    anchor_won_regions = won_regions.get(anchor_slug, set())
    anchor_all_halves_top1 = all(
        region_top1.get(h, ("", 0.0))[0] == anchor_slug
        for h in ("left", "right", "top", "bottom")
    )

    candidates: set[str] = set(win_count.keys()) | set(full_prob_map.keys()) | set(mentioned_classes)
    candidates.discard(anchor_slug)

    anchor_role = get_dish_role(anchor_slug)
    accepted: list[tuple[float, PlateItem]] = []

    for cand in sorted(candidates):
        if norm_avail and cand not in norm_avail:
            continue
        if not is_compatible_plate_pair(anchor_slug, cand):
            continue

        cand_role = get_dish_role(cand)
        cand_is_side_or_shared = cand_role in {"side", "shared"}
        is_natural_companion = (
            cand_is_side_or_shared
            or (anchor_role == "side" and cand_role in {"main", "shared"})
            or (anchor_role == "dessert" and cand in DESSERT_COMPANION_CLASSES)
        )

        wins = win_count.get(cand, 0)
        cand_won_regions = won_regions.get(cand, set())
        win_prob = best_win_prob.get(cand, 0.0)
        win_margin = best_win_margin.get(cand, -1.0)
        max_reg_p = max_region_prob.get(cand, 0.0)
        top5_p = full_prob_map.get(cand, 0.0)
        attr_supported = _is_attr_supported(cand, anchor_own_attrs, active_non_anchor_attrs)
        text_mentioned = cand in mentioned_classes
        cand_has_quadrant_win = any(
            region_top1.get(q, ("", 0.0))[0] == cand for q in quadrant_names
        )
        cand_only_quadrants = bool(cand_won_regions) and cand_won_regions.issubset(quadrant_names)
        quadrant_enclosed_by_anchor = cand_only_quadrants and all(
            all(region_top1.get(h, ("", 0.0))[0] == anchor_slug for h in _ENCLOSING_HALVES[q])
            for q in cand_won_regions
        )

        # Spatial-separation guardrails (Rules A-D) on multi-region scans when uncorroborated by text:
        # A: If the anchor won zero spatial crops (falls back to "plato completo"), do not attach a corner dish.
        # B: Candidate crops must contain at least one region disjoint from the anchor's winning crops.
        # C/D: Single/quadrant-only corner wins cannot contradict all 4 halves or both enclosing anchor halves.
        if is_multi_region_scan and not text_mentioned:
            if not anchor_won_regions:
                continue
            if cand_won_regions and not any(
                _regions_are_disjoint(ar, cr) for ar in anchor_won_regions for cr in cand_won_regions
            ):
                continue
            if anchor_all_halves_top1 and cand_only_quadrants:
                continue

        has_opposite_half_sep = False
        for r1, r2 in _OPPOSITE_HALF_PAIRS:
            t1 = region_top1.get(r1)
            t2 = region_top1.get(r2)
            if t1 is None or t2 is None:
                continue
            if win_prob < 0.55:
                continue
            if (t1[0] == anchor_slug and t1[1] >= 0.55 and t2[0] == cand and t2[1] >= 0.50) or (
                t2[0] == anchor_slug and t2[1] >= 0.55 and t1[0] == cand and t1[1] >= 0.50
            ):
                has_opposite_half_sep = True
                break

        # Single-dish & savory+dessert guardrails when uncorroborated by text:
        if not text_mentioned:
            if (anchor_slug not in DESSERT_CLASSES) and (cand in DESSERT_CLASSES):
                if not ((has_opposite_half_sep and win_prob >= 0.60) or (top5_p >= 0.12 and wins >= 2)):
                    continue
            if (
                anchor_prob >= 0.72
                and not has_opposite_half_sep
                and not is_natural_companion
                and top5_p < 0.04
            ):
                continue

        allow_uncorroborated_corner = not (
            is_multi_region_scan and not text_mentioned and quadrant_enclosed_by_anchor
        )
        quadrant_corroborated = (
            (wins >= 2 or top5_p >= 0.03 or attr_supported)
            if is_natural_companion
            else (top5_p >= 0.06 and (wins >= 2 or win_prob >= 0.72) and anchor_prob < 0.78)
        )

        evidence = ""
        if (
            has_opposite_half_sep
            and win_margin >= 0.15
            and (
                cand_is_side_or_shared
                or top5_p >= 0.03
                or attr_supported
                or (anchor_prob < 0.90 and win_prob >= 0.60)
            )
        ):
            evidence = "spatial_crop"
        elif (
            allow_uncorroborated_corner
            and wins >= 1
            and win_prob >= 0.50
            and win_margin >= 0.12
            and top5_p >= 0.05
        ):
            evidence = "full_and_crop"
        elif (
            wins >= 1
            and attr_supported
            and (
                (is_natural_companion and win_prob >= 0.35 and win_margin >= 0.08)
                or (allow_uncorroborated_corner and win_prob >= 0.55 and win_margin >= 0.15)
            )
        ):
            evidence = "spatial_and_attribute"
        elif (
            allow_uncorroborated_corner
            and quadrant_corroborated
            and wins >= 1
            and win_prob >= 0.65
            and win_margin >= 0.25
            and anchor_prob < 0.85
            and (cand_has_quadrant_win or wins >= 2)
        ):
            evidence = "spatial_quadrant"
        elif text_mentioned and (
            (wins >= 1 and win_prob >= 0.35)
            or (is_natural_companion and (max_reg_p >= 0.22 or top5_p >= 0.08 or attr_supported))
            or (max_reg_p >= 0.30 and (top5_p >= 0.05 or attr_supported))
        ):
            evidence = "spatial_and_text"

        if not evidence:
            continue

        region = best_win_region.get(cand, "full")
        conf = max(win_prob, max_reg_p, top5_p)
        item = PlateItem(
            slug=cand,
            display_es=format_dish_name_es(cand),
            role=cand_role,
            confidence=float(conf),
            region=region,
            region_es=REGION_LABELS_ES.get(region, region),
            evidence=evidence,
        )
        accepted.append((float(conf), item))

    accepted.sort(key=lambda pair: pair[0], reverse=True)

    filtered_accompaniments: list[PlateItem] = []
    cap = int(max_accompaniments)
    if cap > 0:
        for _, item in accepted:
            if any(not is_compatible_plate_pair(kept.slug, item.slug) for kept in filtered_accompaniments):
                continue
            filtered_accompaniments.append(item)
            if len(filtered_accompaniments) >= cap:
                break

    if not filtered_accompaniments:
        return PlateComposition(
            is_composed=False,
            primary=PlateItem(
                slug=anchor_slug,
                display_es=format_dish_name_es(anchor_slug),
                role=anchor_role,
                confidence=float(anchor_prob),
                region="full",
                region_es=REGION_LABELS_ES["full"],
                evidence="full_plate",
            ),
            accompaniments=(),
            composed_slugs=(anchor_slug,),
            display_es=format_dish_name_es(anchor_slug),
            summary_es="",
        )

    anchor_region = best_win_region.get(anchor_slug, "full")
    anchor_conf = best_win_prob[anchor_slug] if anchor_region != "full" else anchor_prob
    anchor_item = PlateItem(
        slug=anchor_slug,
        display_es=format_dish_name_es(anchor_slug),
        role=anchor_role,
        confidence=float(anchor_conf),
        region=anchor_region,
        region_es=REGION_LABELS_ES.get(anchor_region, anchor_region),
        evidence="full_plate",
    )

    primary_item = anchor_item
    final_accompaniments = list(filtered_accompaniments)

    # Always order main dish first (A + B) even if a generous heap of fries wins full-frame Top-1.
    if anchor_role == "side":
        main_idx = next((idx for idx, it in enumerate(final_accompaniments) if it.role == "main"), None)
        if main_idx is not None:
            promoted_main = final_accompaniments.pop(main_idx)
            primary_item = promoted_main
            final_accompaniments.insert(0, anchor_item)

    all_items = [primary_item, *final_accompaniments]
    composed_slugs = tuple(item.slug for item in all_items)
    display_es = " + ".join(item.display_es for item in all_items)
    parts_desc = ", ".join(
        f"{item.display_es} ({item.region_es}, {item.confidence * 100:.0f}%)"
        for item in all_items
    )
    summary_es = f"Plato combinado detectado: {display_es} [{parts_desc}]."

    return PlateComposition(
        is_composed=True,
        primary=primary_item,
        accompaniments=tuple(final_accompaniments),
        composed_slugs=composed_slugs,
        display_es=display_es,
        summary_es=summary_es,
    )


def serialize_plate_composition(comp: PlateComposition | None) -> dict[str, Any] | None:
    """Convert composed multi-dish detection into JSON-safe dict (None for single dishes)."""
    if comp is None or not comp.is_composed or comp.primary is None:
        return None

    def _ser_item(item: PlateItem) -> dict[str, Any]:
        return {
            "slug": item.slug,
            "display_es": item.display_es,
            "role": item.role,
            "confidence": round(float(item.confidence), 6),
            "region": item.region,
            "region_es": item.region_es,
            "evidence": item.evidence,
        }

    return {
        "is_composed": True,
        "display_es": comp.display_es,
        "summary_es": comp.summary_es,
        "composed_slugs": list(comp.composed_slugs),
        "primary": _ser_item(comp.primary),
        "accompaniments": [_ser_item(item) for item in comp.accompaniments],
    }


def format_gemma_composition_guidance(comp_or_dict: PlateComposition | Mapping[str, Any] | None) -> str:
    """Format A + B multi-dish spatial detections for Gemma 4 grounded explanations."""
    if comp_or_dict is None:
        return ""

    if isinstance(comp_or_dict, PlateComposition):
        data = serialize_plate_composition(comp_or_dict)
    elif isinstance(comp_or_dict, Mapping):
        data = dict(comp_or_dict) if comp_or_dict.get("is_composed") else None
    else:
        data = None

    if not data or not data.get("is_composed"):
        return ""

    primary = data.get("primary") or {}
    accomps = data.get("accompaniments") or []
    slot_tag = " + ".join(chr(ord("A") + idx) for idx in range(1 + len(accomps)))
    lines = [
        f"PLATO COMBINADO DETECTADO ({slot_tag}): {data.get('display_es', '')} "
        f"({' + '.join(data.get('composed_slugs') or [])})",
        f"- Plato principal (A): {primary.get('display_es', '')} (`{primary.get('slug', '')}`, "
        f"zona: {primary.get('region_es', 'plato completo')}, {float(primary.get('confidence') or 0.0) * 100:.1f}%)",
    ]
    for idx, acc in enumerate(accomps):
        slot_letter = chr(ord("B") + idx)
        role_label = "Acompañamiento detectado" if acc.get("role") == "side" else "Plato adicional detectado"
        lines.append(
            f"- {role_label} ({slot_letter}): {acc.get('display_es', '')} (`{acc.get('slug', '')}`, "
            f"zona: {acc.get('region_es', '')}, {float(acc.get('confidence') or 0.0) * 100:.1f}%)"
        )
    lines.append(
        "Presenta el resultado combinando todos los platos reales detectados de la base de datos "
        "(por ejemplo 'Milanesa + Papas fritas + Ensalada César' o 'Hamburguesa + Papas fritas'), "
        "como un conjunto real sin inventar una categoría nueva."
    )
    return "\n".join(lines)

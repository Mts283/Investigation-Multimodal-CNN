from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import http.client
import io
import ipaddress
import json
import random
import sqlite3
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline import clean_food_text  # noqa: E402
from src.feedback_db import (  # noqa: E402
    DEFAULT_BLOB_DB_FILENAME,
    DEFAULT_DB_FILENAME,
    get_known_hashes_and_texts,
    import_jsonl_to_db,
    list_stored_blob_keys,
    parse_companion_labels,
    read_image_blob,
    upsert_feedback_record,
    upsert_image_blob,
)
from src.feedback_store import FeedbackEntry  # noqa: E402
from src.gemma_bridge import strip_thought_blocks  # noqa: E402
from src.labels import UPMC_FOOD101_LABELS, normalize_label_slug  # noqa: E402

USER_AGENT = "InvestigationMultimodalCNN/1.0 (https://github.com/Mts283/Investigation-Multimodal-CNN; educational research)"
_INGREDIENT_PROFILES_CACHE: dict[str, dict[str, Any]] | None = None
ALLOWED_MIMES = frozenset({"image/jpeg", "image/png", "image/webp"})
MIN_IMAGE_SIDE = 150
MAX_THUMB_SIDE = 384
MAX_ASPECT_RATIO = 3.0
_DHASH_ALL_ONES = (1 << 64) - 1
_DHASH_MAX_HAMMING = 2
_DOWNLOAD_BATCH_SIZE = 24
_DOWNLOAD_MAX_WORKERS = 8
_BLOCKED_CANDIDATE_KEYWORDS = (
    "trattato",
    "illustration from",
    "fig0",
    "fig1",
    "botanical",
    "herbar",
    "lithograph",
)
_BLOCKED_IMAGE_DOMAINS: frozenset[str] = frozenset(
    {
        "dreamstime.com",
        "shutterstock.com",
        "istockphoto.com",
        "alamy.com",
        "123rf.com",
        "depositphotos.com",
        "gettyimages.com",
        "vectorstock.com",
        "vecteezy.com",
        "lookaside.fbsbx.com",
        "lookaside.instagram.com",
        "fbsbx.com",
        "tiktok.com",
        "static.xx.fbcdn.net",
    }
)
_BLOCKED_URL_FRAGMENTS: tuple[str, ...] = (
    "/icon",
    "/logo",
    "favicon",
    ".svg",
    ".gif",
)


@dataclass(frozen=True)
class DishSpec:
    """Metadata and culinary cues used to collect and describe a new food class."""

    slug: str
    display_name: str
    categories: tuple[str, ...]
    search_queries: tuple[str, ...]
    core_ingredients: tuple[str, ...]
    variant_ingredients: tuple[str, ...]
    preparations: tuple[str, ...]
    regional_context: str


NEW_DISH_CATALOG: dict[str, DishSpec] = {
    "cookies": DishSpec(
        slug="cookies",
        display_name="Cookies",
        categories=("Cookies", "Chocolate chip cookies", "Baked cookies", "Biscuits (sweet)"),
        search_queries=(
            "chocolate chip cookies",
            "homemade baked cookies",
            "butter cookies plate",
            "oatmeal raisin cookies",
            "sugar cookies glazed",
            "galletas con chispas de chocolate",
        ),
        core_ingredients=("wheat flour", "butter", "sugar", "eggs", "vanilla extract"),
        variant_ingredients=("chocolate chips", "brown sugar", "oatmeal", "nuts", "icing"),
        preparations=("baked golden in the oven", "crisp edges with soft chewy centers", "decorated with icing or chocolate chunks"),
        regional_context="Classic baked sweet cookies including chocolate chip, sugar, and butter varieties",
    ),
    "shepherd_s_pie": DishSpec(
        slug="shepherd_s_pie",
        display_name="Shepherd's pie",
        categories=("Shepherd's pie", "Cottage pie", "Pastel de papa", "Meat pies"),
        search_queries=(
            "shepherd's pie",
            "cottage pie baked",
            "pastel de papa argentino",
            "pastel de papas carne molida",
            "british shepherd pie mash",
        ),
        core_ingredients=("ground meat", "mashed potatoes", "onions", "carrots", "butter"),
        variant_ingredients=("gratin cheese", "peas", "garlic", "beef broth", "herbs"),
        preparations=("layered in a baking dish", "topped with golden gratinated mashed potatoes", "oven-baked until bubbling"),
        regional_context="Savory baked meat-and-mashed-potato casserole (shepherd's pie, cottage pie, pastel de papa)",
    ),
    "milanesa": DishSpec(
        slug="milanesa",
        display_name="Milanesa",
        categories=("Milanesa", "Wiener Schnitzel", "Breaded cutlets", "Escalopes", "Cotoletta"),
        search_queries=(
            "milanesa de carne",
            "argentine milanesa plate",
            "breaded beef cutlet schnitzel",
            "milanesa con papas fritas",
            "milanesa de pollo empanada",
            "milanesa con pure",
            "milanesa de ternera limon",
            "milanesa a caballo",
            "bife empanado crocante",
            "milanesa bodegon argentino",
        ),
        core_ingredients=(
            "thin beef nalga peceto or chicken suprema cutlet",
            "fine dry breadcrumbs (pan rallado)",
            "beaten eggs",
            "minced garlic",
            "fresh parsley",
            "salt and black pepper",
        ),
        variant_ingredients=(
            "lemon wedges",
            "french fries",
            "mashed potatoes (puré)",
            "mixed green salad",
            "fried egg (a caballo)",
        ),
        preparations=(
            "pounded thin, marinated in garlic-parsley beaten egg, and double-coated in fine breadcrumbs",
            "shallow-fried or oven-baked until the golden crust is crispy outside and tender inside",
            "served uncovered so the crunchy golden breading stays visible",
            "plated hot with fresh lemon wedges and french fries, puré, or salad on the side",
        ),
        regional_context=(
            "Rioplatense and South American classic thin meat or chicken cutlet passed through seasoned egg "
            "and breadcrumbs, with bare golden crust and lemon — no tomato sauce or melted cheese"
        ),
    ),
    "milanesa_napolitana": DishSpec(
        slug="milanesa_napolitana",
        display_name="Milanesa a la napolitana",
        categories=("Milanesa a la napolitana", "Milanesa napolitana", "Milanesa", "Chicken parmigiana"),
        search_queries=(
            "milanesa napolitana",
            "milanesa a la napolitana",
            "breaded steak tomato sauce melted mozzarella",
            "milanesa a la napolitana con papas fritas",
            "milanesa napolitana argentina queso jamon",
            "suprema a la napolitana",
            "milanesa napolitana con pure",
            "milanesa napolitana casera",
        ),
        core_ingredients=(
            "crispy breaded beef or chicken milanesa cutlet",
            "red tomato fileto sauce",
            "sliced cooked ham (jamón cocido)",
            "melted broiled mozzarella or queso cremoso",
            "dried oregano",
        ),
        variant_ingredients=(
            "french fries",
            "fresh sliced tomato",
            "green olives",
            "mashed potatoes",
            "grated parmesan",
        ),
        preparations=(
            "fried or baked breaded cutlet layered pizza-style with rich red tomato sauce and cooked ham",
            "blanketed with sliced mozzarella or queso cremoso and broiled until bubbly and golden-spotted",
            "finished with fragrant dried oregano and optional green olives or fresh tomato rings",
            "classic Argentine bodegón main commonly accompanied by crispy french fries or mashed potatoes",
        ),
        regional_context=(
            "Iconic Buenos Aires bodegón creation: a crispy breaded beef or chicken milanesa crowned "
            "with tomato fileto sauce, cooked ham, melted broiled mozzarella, and oregano"
        ),
    ),
    "chorizo": DishSpec(
        slug="chorizo",
        display_name="Chorizo",
        categories=("Chorizo", "Grilled sausages", "Spanish chorizo", "Sausages of Argentina"),
        search_queries=(
            "grilled chorizo sausage",
            "chorizo argentino parrilla",
            "sliced Spanish chorizo",
            "chorizo criollo parrillero",
            "roasted chorizo links",
            "chorizo rojo embutido",
        ),
        core_ingredients=("pork meat", "paprika", "garlic", "oregano", "black pepper"),
        variant_ingredients=("red wine", "cumin", "chili flakes", "chimichurri", "fennel"),
        preparations=("grilled over charcoal embers", "pan-seared juicy sausage links", "cured and sliced"),
        regional_context="Savory spiced pork sausage either grilled fresh on the parrilla or cured with paprika",
    ),
    "choripan": DishSpec(
        slug="choripan",
        display_name="Choripán",
        categories=("Choripán", "Choripanes", "Sausage sandwiches", "Argentine street food"),
        search_queries=(
            "choripan argentino",
            "choripan chimichurri sandwich",
            "grilled sausage crusty bread roll",
            "choripan marraqueta chileno",
            "choripan uruguayo parrilla",
            "choripan salsa criolla",
            "choripan costanera parrilla",
        ),
        core_ingredients=("grilled chorizo sausage", "crusty baguette bread", "chimichurri sauce", "garlic", "parsley"),
        variant_ingredients=("salsa criolla", "red bell pepper", "onion", "oregano", "vinegar"),
        preparations=("butterflied grilled sausage tucked inside split crusty bread", "drizzled generously with herb chimichurri", "served hot off the grill"),
        regional_context="Rioplatense street-food sandwich of grilled butterflied chorizo and chimichurri on crusty bread",
    ),
    "morcilla": DishSpec(
        slug="morcilla",
        display_name="Morcilla",
        categories=("Morcilla", "Blood sausage", "Morcilla de Burgos", "Blood sausages", "Black pudding"),
        search_queries=(
            "morcilla asada",
            "morcilla espanola",
            "grilled blood sausage",
            "morcilla de burgos arroz",
            "morcilla parrilla argentina",
            "sliced blood pudding sausage",
            "morcilla criolla parrilla",
        ),
        core_ingredients=("blood sausage", "pork fat", "onion", "paprika", "oregano"),
        variant_ingredients=("rice", "pine nuts", "raisins", "cumin", "crusty bread"),
        preparations=("grilled whole over hot coals until skin crisps", "sliced in thick rounds", "pan-fried crisp"),
        regional_context="Traditional dark spiced blood sausage served on the grill in Argentina, Uruguay, and Spain",
    ),
    "empanadas": DishSpec(
        slug="empanadas",
        display_name="Empanadas",
        categories=("Empanadas", "Empanadas argentinas", "Empanadas chilenas", "Empanadas de pino", "Salteñas"),
        search_queries=(
            "empanadas argentinas",
            "baked empanadas repulgue",
            "beef empanadas golden pastry",
            "empanadas saltenas",
            "empanadas de pino chilenas",
            "empanadas tucumanas carne",
            "empanadas fritas criollas",
        ),
        core_ingredients=("wheat pastry dough", "seasoned ground beef", "onions", "cumin", "paprika"),
        variant_ingredients=("hard-boiled egg", "green olives", "raisins", "scallions", "melted cheese"),
        preparations=("folded and crimped with decorative repulgue edges", "baked until golden brown", "deep-fried crispy turnovers"),
        regional_context="Half-moon stuffed savory pastry turnovers popular across Argentina, Chile, and Latin America",
    ),
    "asado": DishSpec(
        slug="asado",
        display_name="Asado",
        categories=("Asado", "Barbecue in Argentina", "Parrilla", "Asado argentino", "Parrillada"),
        search_queries=(
            "asado argentino parrilla",
            "grilled beef ribs chimichurri",
            "argentine barbecue platter",
            "tira de asado parrilla",
            "parrillada argentina carne",
            "vacio a la parrilla argentina",
            "asado uruguayo brasa",
        ),
        core_ingredients=("beef short ribs", "flank steak", "coarse salt", "wood embers", "chimichurri"),
        variant_ingredients=("chorizo", "morcilla", "provoleta cheese", "lemon", "bell peppers"),
        preparations=("slow-grilled over hardwood or charcoal embers", "seasoned simply with coarse salt", "carved on a wooden board"),
        regional_context="Traditional Argentine and Uruguayan wood-fired barbecue feast of slow-grilled beef cuts",
    ),
    "locro": DishSpec(
        slug="locro",
        display_name="Locro",
        categories=("Locro", "Stews of Argentina", "Andean cuisine", "Latin American stews"),
        search_queries=(
            "locro argentino",
            "locro criollo stew bowl",
            "white corn squash bean stew",
            "locro patrio argentino",
            "locro de zapallo y maiz",
            "locro salteno argentino",
            "locro cordobes cazuela",
        ),
        core_ingredients=("hominy white corn", "butternut squash", "white beans", "beef", "pork belly"),
        variant_ingredients=("chorizo colorado", "scallions", "paprika chili oil", "cumin", "tripe"),
        preparations=("slow-simmered into a thick golden stew", "ladled hot into clay bowls", "topped with spicy red scallion sauce"),
        regional_context="Hearty Andean and Argentine festive stew of hominy corn, squash, beans, pork, and spicy paprika topping",
    ),
    "alfajores": DishSpec(
        slug="alfajores",
        display_name="Alfajores",
        categories=("Alfajores", "Dulce de leche desserts", "Alfajores argentinos", "Alfajor"),
        search_queries=(
            "alfajores de maicena",
            "alfajores chocolate dulce de leche",
            "argentine cookie sandwich",
            "alfajor marplatense dulce de leche",
            "alfajor argentino coco",
            "alfajores cordobeses glaseados",
        ),
        core_ingredients=("shortbread or cornstarch cookies", "dulce de leche", "butter", "sugar", "eggs"),
        variant_ingredients=("grated coconut", "dark chocolate coating", "white meringue glaze", "vanilla", "lemon zest"),
        preparations=("two tender cookies sandwiched around thick dulce de leche", "rolled in shredded coconut", "dipped in chocolate"),
        regional_context="Iconic South American sandwich cookies filled generously with rich caramelized dulce de leche",
    ),
    "completo": DishSpec(
        slug="completo",
        display_name="Completo chileno",
        categories=("Completos (Chile)", "Hot dogs of Chile", "Hot dogs in Chile"),
        search_queries=(
            "completo italiano chileno",
            "completo italiano palta tomate mayo",
            "completo chileno palta",
            "completo chileno hot dog",
            "completo chilenito mayo tomate palta",
            "hot dog completo chile",
            "completo dinamico chileno",
            "italiano vienesa palta tomate mayonesa",
        ),
        core_ingredients=(
            "mashed palta avocado",
            "diced fresh tomato",
            "thick Chilean mayonnaise",
            "vienesa sausage",
            "long soft pan de completo bun",
        ),
        variant_ingredients=(
            "chucrut sauerkraut",
            "salsa americana pickle relish",
            "pebre chili sauce",
            "aji verde chili",
            "italiano palta tomate mayo layers",
        ),
        preparations=(
            "steamed or grilled sausage in a long soft roll",
            "piled tall with chopped tomato, palta avocado, and creamy mayo",
            "served street-style",
        ),
        regional_context="Chilean loaded hot dog famous for its red-white-green italiano layers of tomato, mayonnaise, and avocado",
    ),
    "pastel_de_choclo": DishSpec(
        slug="pastel_de_choclo",
        display_name="Pastel de choclo",
        categories=("Pastel de choclo", "Chilean cuisine", "Pastel de choclo (Chile)"),
        search_queries=(
            "pastel de choclo",
            "pastel de choclo chile",
            "pastel de choclo chileno",
            "pastel de choclo paila greda",
            "chilean corn beef casserole",
            "pastel de choclo casero albahaca",
            "pastel de choclo argentino humita",
        ),
        core_ingredients=("pureed sweet corn", "seasoned ground beef", "onions", "fresh basil", "hard-boiled egg"),
        variant_ingredients=("roast chicken pieces", "black olives", "raisins", "sugar crust", "milk"),
        preparations=("baked in traditional clay paila dishes", "layered meat pino beneath golden sweet corn puree", "broiled browned sugar top"),
        regional_context="Traditional Chilean savory-sweet casserole of beef pino, chicken, egg, and olives topped with baked basil corn puree",
    ),
    "cazuela": DishSpec(
        slug="cazuela",
        display_name="Cazuela",
        categories=("Cazuela chilena", "Soups of Chile", "Chilean soups", "Cazuelas"),
        search_queries=(
            "cazuela chilena",
            "cazuela de vacuno",
            "cazuela de ave",
            "cazuela de pollo chilena",
            "cazuela chile",
            "cazuela de cordero chilena",
            "cazuela de cerdo zapallo choclo",
        ),
        core_ingredients=("beef or chicken on the bone", "potatoes", "pumpkin squash", "corn cob slice", "clear broth"),
        variant_ingredients=("green beans", "rice", "carrots", "cilantro", "bell pepper"),
        preparations=("simmered gently in clear flavorful broth", "served with large intact vegetable chunks", "garnished with fresh cilantro"),
        regional_context="Comforting Chilean rustic soup combining bone-in meat with whole potato, winter squash, and corn cob",
    ),
    "feijoada": DishSpec(
        slug="feijoada",
        display_name="Feijoada",
        categories=("Feijoada", "Cuisine of Brazil", "Brazilian dishes"),
        search_queries=(
            "feijoada brasileira",
            "feijoada prato",
            "brazilian feijoada stew",
            "feijoada completa arroz farofa couve",
            "feijoada carioca",
            "feijoada panela barro",
        ),
        core_ingredients=("black beans", "smoked pork ribs", "sausage", "garlic", "bay leaves"),
        variant_ingredients=("white rice", "toasted farofa cassava flour", "sauteed collard greens", "orange slices", "salted pork"),
        preparations=("slow-stewed rich black bean pot", "served in clay bowls with rice and crispy farofa", "paired with greens and orange"),
        regional_context="National Brazilian black bean and smoked pork stew accompanied by rice, collard greens, farofa, and orange",
    ),
    "pao_de_queijo": DishSpec(
        slug="pao_de_queijo",
        display_name="Pão de queijo",
        categories=("Pão de queijo", "Cheese breads", "Brazilian pastries"),
        search_queries=(
            "pao de queijo",
            "brazilian cheese bread puffs",
            "tapioca cheese rolls",
            "pao de queijo mineiro",
            "pao de queijo brasileiro forno",
            "pao de queijo cafe da manha",
        ),
        core_ingredients=("tapioca cassava starch", "minas or parmesan cheese", "milk", "eggs", "vegetable oil"),
        variant_ingredients=("mozzarella cheese", "butter", "salt", "garlic"),
        preparations=("baked into small puffed golden spheres", "crisp thin shell with chewy cheesy interior", "served warm fresh from oven"),
        regional_context="Gluten-free Brazilian baked cheese bread rolls made from tapioca starch with a light chewy crumb",
    ),
    "coxinha": DishSpec(
        slug="coxinha",
        display_name="Coxinha",
        categories=("Coxinha", "Coxinhas", "Brazilian street food", "Salgados"),
        search_queries=(
            "coxinha de frango",
            "coxinha brasileira",
            "brazilian fried chicken coxinha",
            "salgado coxinha",
            "coxinha catupiry frita",
            "coxinha de galinha lanchonete",
        ),
        core_ingredients=("shredded seasoned chicken", "chicken broth wheat dough", "breadcrumbs", "eggs", "onion"),
        variant_ingredients=("catupiry cream cheese", "parsley", "garlic", "paprika", "hot sauce"),
        preparations=("molded into teardrop shapes", "breaded and deep-fried golden crisp", "served hot as street food"),
        regional_context="Beloved Brazilian teardrop-shaped breaded fried dough snack filled with savory shredded chicken and creamy cheese",
    ),
    "tortilla_de_patatas": DishSpec(
        slug="tortilla_de_patatas",
        display_name="Tortilla de patatas",
        categories=("Tortilla de patatas", "Spanish omelette", "Tapas"),
        search_queries=(
            "tortilla de patatas",
            "tortilla espanola",
            "spanish potato omelette slice",
            "pincho tortilla de patatas",
            "tortilla de papas",
            "tortilla espanola con cebolla",
        ),
        core_ingredients=("sliced potatoes", "beaten eggs", "olive oil", "salt"),
        variant_ingredients=("caramelized onions", "chorizo", "bell peppers", "parsley"),
        preparations=("potatoes poached gently in olive oil", "pan-set thick round omelette flipped in skillet", "sliced into wedges"),
        regional_context="Classic thick round Spanish potato and egg omelette tender inside with golden exterior",
    ),
    "gazpacho": DishSpec(
        slug="gazpacho",
        display_name="Gazpacho",
        categories=("Gazpacho", "Cold soups", "Andalusian cuisine"),
        search_queries=(
            "gazpacho andaluz",
            "chilled spanish tomato soup",
            "cold gazpacho bowl",
            "gazpacho espanol tradicional",
            "sopa fria gazpacho tomate",
        ),
        core_ingredients=("ripe tomatoes", "cucumber", "bell pepper", "garlic", "olive oil"),
        variant_ingredients=("sherry vinegar", "soaked bread", "croutons", "diced onion", "basil"),
        preparations=("blended raw and silky smooth", "chilled thoroughly before serving", "drizzled with olive oil and diced vegetable garnish"),
        regional_context="Refreshing chilled Andalusian raw vegetable soup of blended ripe tomatoes, pepper, cucumber, garlic, and olive oil",
    ),
    "guiso_de_lentejas": DishSpec(
        slug="guiso_de_lentejas",
        display_name="Guiso de lentejas",
        categories=("Lentil stews", "Lentil soups", "Lentejas", "Argentine cuisine", "Stews of Spain"),
        search_queries=(
            "guiso de lentejas argentino",
            "lentejas estofadas con chorizo",
            "cazuela de lentejas chorizo panceta",
            "argentine lentil stew guiso de lentejas",
            "potaje de lentejas espanol chorizo",
            "lentejas a la riojana plato",
            "estofado de lentejas casero",
        ),
        core_ingredients=("brown lentils", "chorizo colorado paprika sausage", "smoked bacon panceta", "diced potatoes", "tomato sauce and carrots"),
        variant_ingredients=("beef roast cubes", "sweet paprika", "bay leaf", "onion", "bell pepper"),
        preparations=("slow-simmered until brown lentils thicken the tomato-paprika stew", "served hot in deep bowls with sliced chorizo and potato cubes", "hearty winter casserole rich in visible lentil grains"),
        regional_context="Traditional Argentine and Rioplatense winter stew of brown lentils, chorizo colorado, bacon, potatoes, carrots, and tomato sauce",
    ),
    "guiso_de_fideos": DishSpec(
        slug="guiso_de_fideos",
        display_name="Guiso de fideos",
        categories=("Pasta soups", "Stews of Argentina", "Noodle soups", "Minestrone"),
        search_queries=(
            "guiso de fideos argentino",
            "guiso carrero argentino",
            "guiso de fideos monito carne papa",
            "fideos guiseros con tuco y carne",
            "sopa guiso de pasta carne papas",
            "estofado de fideos coditos",
            "argentine pasta beef potato stew",
        ),
        core_ingredients=("short tubular stew pasta (fideos moñito/codito)", "diced beef chuck", "potato cubes", "crushed tomato tuco sauce", "onion and bell pepper"),
        variant_ingredients=("pumpkin squash cubes", "carrots", "sweet paprika", "garlic", "grated cheese"),
        preparations=("short noodles simmered directly in seasoned red tomato-beef broth", "ladled hot in deep soup plates with glossy sauce and diced beef", "one-pot pasta stew without lentils or chickpeas"),
        regional_context="Comforting Argentine one-pot stew of short hollow or bow-tie pasta simmered in rich tomato-beef broth with potatoes and vegetables",
    ),
    "guiso_de_mondongo": DishSpec(
        slug="guiso_de_mondongo",
        display_name="Guiso de mondongo",
        categories=("Tripe dishes", "Callos", "Callos a la madrileña", "Mondongo"),
        search_queries=(
            "guiso de mondongo argentino",
            "mondongo a la espanola garbanzos",
            "callos a la madrilena plato",
            "cazuela de mondongo criollo",
            "estofado de mondongo con garbanzos",
            "beef tripe chickpea stew callos",
            "mondongo guisado chorizo pimenton",
        ),
        core_ingredients=("honeycomb beef tripe (mondongo)", "chickpeas (garbanzos)", "chorizo colorado sausage", "tomato paprika sauce", "diced potatoes"),
        variant_ingredients=("pork trotter or panceta", "bay leaf", "garlic", "carrots", "red bell pepper"),
        preparations=("long-braised until textured white honeycomb tripe turns tender in red paprika broth", "served steaming in deep clay bowls studded with chickpeas and chorizo rounds", "thick savory tripe stew rich in smoked paprika"),
        regional_context="Traditional Argentine and Hispanic winter stew of tender honeycomb beef tripe, chickpeas, chorizo colorado, and potatoes in spiced red sauce",
    ),
    "croquetas": DishSpec(
        slug="croquetas",
        display_name="Croquetas",
        categories=("Croquetas", "Croquettes", "Tapas"),
        search_queries=(
            "croquetas de jamon",
            "spanish creamy bechamel croquettes",
            "fried golden croquetas",
            "croquetas caseras tapas",
            "croquetas de pollo espanolas",
        ),
        core_ingredients=("creamy bechamel sauce", "cured serrano ham", "breadcrumbs", "eggs", "butter"),
        variant_ingredients=("salt cod", "mushrooms", "roast chicken", "nutmeg", "parsley"),
        preparations=("chilled thick bechamel shaped into ovals", "coated in egg and breadcrumbs", "deep-fried crisp golden brown"),
        regional_context="Traditional Spanish tapas cylinders with a crisp golden crust around molten savory ham or chicken bechamel",
    ),
    "pulpo_a_la_gallega": DishSpec(
        slug="pulpo_a_la_gallega",
        display_name="Pulpo a la gallega",
        categories=("Pulpo a la gallega", "Pulpo á feira", "Octopus as food", "Galician cuisine"),
        search_queries=(
            "pulpo a la gallega",
            "pulpo a feira wooden plate",
            "galician octopus paprika olive oil",
            "polbo a feira pimenton",
            "pulpo a la gallega con cachelos",
            "tapa pulpo a la gallega",
        ),
        core_ingredients=("boiled octopus tentacles", "cooked potatoes", "olive oil", "smoked paprika", "coarse sea salt"),
        variant_ingredients=("sweet pimenton", "spicy paprika", "garlic", "bay leaf", "parsley"),
        preparations=("tender boiled octopus snipped into thick medallions", "arranged over sliced boiled potatoes on a wooden board", "dressed in olive oil and red paprika"),
        regional_context="Galician specialty of tender sliced octopus over potatoes dressed generously with olive oil, sea salt, and Spanish paprika",
    ),
    "polenta_argentina": DishSpec(
        slug="polenta_argentina",
        display_name="Polenta argentina",
        categories=("Polenta", "Polenta dishes", "Cornmeal", "Cornmeal porridge"),
        search_queries=(
            "polenta con tuco y queso",
            "polenta argentina salsa boloñesa",
            "creamy yellow polenta ragu parmesan",
            "polenta bolognese cheese bowl",
            "polenta al ragu italiano",
            "polenta morbida sugo di carne",
            "yellow cornmeal polenta meat sauce",
            "polenta con estofado",
        ),
        core_ingredients=("creamy yellow cornmeal polenta", "beef tomato tuco meat sauce", "melted fresh mozzarella", "grated parmesan reggianito", "butter"),
        variant_ingredients=("chorizo sausage", "fresh basil", "black pepper", "beef ragu", "fresh parsley"),
        preparations=("whisked into silky golden yellow cornmeal porridge", "topped with rich red beef tomato tuco", "finished with bubbling melted mozzarella and parmesan", "served steaming hot in deep ceramic bowls"),
        regional_context="Argentine and Italian comfort bowl of smooth yellow cornmeal polenta crowned with red beef tomato tuco and melted mozzarella cheese",
    ),
    "papas_al_horno": DishSpec(
        slug="papas_al_horno",
        display_name="Papas al horno",
        categories=("Roasted potatoes", "Baked potatoes", "Potato wedges", "Patatas al horno"),
        search_queries=(
            "papas al horno romero",
            "oven roasted potato wedges rosemary",
            "roasted potatoes garlic olive oil",
            "crispy oven baked potatoes",
            "patatas asadas al horno",
            "rosemary roasted baby potatoes",
            "papas rusticas al horno",
            "herb roasted potato cubes",
        ),
        core_ingredients=("roasted potato wedges and cubes", "olive oil", "fresh rosemary", "garlic cloves", "coarse sea salt"),
        variant_ingredients=("thyme", "smoked paprika", "onion petals", "cracked black pepper", "fresh parsley"),
        preparations=("tossed in seasoned olive oil", "oven-roasted on high heat until crispy golden outside", "blistered in rustic wedges with herbs and garlic", "plated straight from baking tray"),
        regional_context="Savory oven-roasted potato wedges and rustic chunks crisped in olive oil with rosemary, garlic, and toasted skin edges",
    ),
    "batatas_fritas": DishSpec(
        slug="batatas_fritas",
        display_name="Batatas fritas",
        categories=("Sweet potato fries", "Fried sweet potatoes", "Batatas fritas"),
        search_queries=(
            "sweet potato fries",
            "batatas fritas crocantes",
            "crispy sweet potato fries aioli",
            "fried sweet potato sticks basket",
            "camote frito bastones",
            "boniato frito crujiente",
            "sweet potato chips fries",
            "orange sweet potato fries",
        ),
        core_ingredients=("vibrant orange sweet potato batons", "sea salt", "vegetable frying oil", "smoked paprika", "garlic aioli"),
        variant_ingredients=("rosemary", "black pepper", "honey mustard dip", "grated parmesan", "chopped parsley"),
        preparations=("cut into bright orange batons and deep-fried", "crisped with lightly caramelized tips", "piled hot in baskets with dipping aioli", "served vibrant amber-orange alongside burgers or mains"),
        regional_context="Crispy fried bright-orange sweet potato batons (batatas / boniato / camote) with caramelized edges",
    ),
    "canelones": DishSpec(
        slug="canelones",
        display_name="Canelones",
        categories=("Cannelloni", "Cannelloni dishes", "Canelones", "Baked pasta"),
        search_queries=(
            "canelones con salsa blanca y tuco",
            "baked stuffed cannelloni",
            "canelones de espinaca y ricotta",
            "canelones de carne salsa mixta",
            "cannelloni al forno besciamella",
            "stuffed pasta tubes gratinated cheese",
            "canelones argentinos gratinados",
            "spinach ricotta cannelloni bake",
        ),
        core_ingredients=("rolled cylindrical pasta tubes", "spinach ricotta or beef filling", "white bechamel sauce", "red tomato sauce", "grated parmesan mozzarella"),
        variant_ingredients=("nutmeg", "fresh parsley", "onion", "garlic", "basil leaves"),
        preparations=("rolled neatly in stuffed cylindrical pasta tubes", "coated in creamy bechamel and red tomato sauce", "baked in a ceramic dish with bubbling gratinated cheese", "served warm in individual portions"),
        regional_context="Rioplatense, Catalan, and Italian baked stuffed rolled pasta tubes napped with salsa blanca and tomato sauce under golden cheese",
    ),
    "sorrentinos": DishSpec(
        slug="sorrentinos",
        display_name="Sorrentinos",
        categories=("Sorrentinos", "Stuffed pasta", "Pasta of Argentina", "Italian pasta dishes"),
        search_queries=(
            "sorrentinos de jamon y queso",
            "sorrentinos salsa rosa",
            "sorrentinos caseros argentinos",
            "round stuffed pasta parcels tomato cream",
            "sorrentinos de calabaza y queso",
            "sorrentinos con tuco",
            "pasta rellena argentina sorrentinos",
            "handmade round filled pasta",
        ),
        core_ingredients=("large round domed pasta parcels", "ham and mozzarella or ricotta filling", "tomato cream scarparo sauce", "grated parmesan reggianito", "fresh basil"),
        variant_ingredients=("roasted squash filling", "walnuts", "four-cheese cream sauce", "black pepper", "olive oil"),
        preparations=("cut and sealed into thick round smooth-edged discs", "simmered until tender and silky", "coated generously in glossy pink cream-tomato or beef sauce", "topped with freshly grated parmesan"),
        regional_context="Mar del Plata Argentine stuffed round pasta parcels bigger and rounder than square ravioli, plated in pink, tomato, or four-cheese sauce",
    ),
    "fettuccine_alfredo": DishSpec(
        slug="fettuccine_alfredo",
        display_name="Fettuccine Alfredo",
        categories=("Fettuccine Alfredo", "Fettuccine", "Pasta alfredo", "Cream pasta dishes"),
        search_queries=(
            "fettuccine alfredo",
            "fettuccine alfredo cream sauce",
            "fettuccine al burro e parmigiano",
            "creamy alfredo ribbon pasta",
            "fettuccine alfredo parmesan parsley",
            "homemade fettuccine alfredo bowl",
            "pasta alfredo blanca cremosa",
        ),
        core_ingredients=("wide flat ribbon fettuccine pasta", "heavy dairy cream", "unsalted butter", "grated Parmigiano-Reggiano cheese", "cracked black pepper"),
        variant_ingredients=("chopped flat-leaf parsley", "garlic", "nutmeg", "grilled chicken strips", "parmesan curls"),
        preparations=("tossed with butter, cream, and starchy cooking water", "emulsified into a glossy ivory white sauce", "twirled into lush ribbons topped with grated parmesan", "garnished lightly with parsley and black pepper"),
        regional_context="Wide flat pasta ribbons bathed in rich glossy ivory butter, cream, and Parmigiano-Reggiano cheese sauce",
    ),
    "penne_arrabbiata": DishSpec(
        slug="penne_arrabbiata",
        display_name="Penne arrabbiata",
        categories=("Penne all'arrabbiata", "Penne", "Arrabbiata", "Tomato pasta dishes"),
        search_queries=(
            "penne all arrabbiata",
            "penne arrabbiata spicy tomato pasta",
            "penne rigate red tomato garlic chili",
            "italian penne arrabbiata basil",
            "pasta penne salsa roja picante",
            "spicy tomato penne parsley",
        ),
        core_ingredients=("ridged tubular penne rigate pasta", "red tomato passata", "sauteed garlic", "crushed red peperoncino chili", "extra virgin olive oil"),
        variant_ingredients=("fresh chopped parsley", "fresh basil", "grated pecorino romano", "cherry tomatoes"),
        preparations=("simmered briskly in garlic-chili infused olive oil and crushed tomato", "tossed al dente so spicy red sauce fills every ridged tube", "finished with bright green parsley and basil"),
        regional_context="Spicy Roman pasta featuring diagonally cut ridged penne tubes glistening in vibrant red garlic-chili tomato sauce",
    ),
    "spaghetti_pesto": DishSpec(
        slug="spaghetti_pesto",
        display_name="Spaghetti al pesto",
        categories=("Pesto pasta", "Spaghetti al pesto", "Trofie al pesto", "Green pasta dishes"),
        search_queries=(
            "spaghetti al pesto",
            "basil pesto pasta",
            "spaghetti pesto genovese pine nuts",
            "green pesto spaghetti parmesan",
            "tallarines al pesto verde",
            "pasta al pesto albahaca",
            "italian green basil pesto spaghetti",
        ),
        core_ingredients=("long spaghetti pasta", "emerald green Genovese basil pesto", "toasted pine nuts", "extra virgin olive oil", "grated Parmigiano-Reggiano"),
        variant_ingredients=("pecorino cheese", "garlic", "whole basil leaves", "halved cherry tomatoes"),
        preparations=("tossed off heat with vibrant crushed sweet basil pesto", "emulsified with pasta water for emerald gloss", "twirled and crowned with pine nuts, fresh basil leaves, and parmesan"),
        regional_context="Classic Ligurian spaghetti coated in bright green sweet basil, pine nut, olive oil, and parmesan pesto sauce",
    ),
    "tortellini": DishSpec(
        slug="tortellini",
        display_name="Tortellini",
        categories=("Tortellini", "Tortellini in brodo", "Tortelloni", "Italian pasta dishes"),
        search_queries=(
            "italian tortellini",
            "tortellini alla panna cream",
            "tortellini in brodo",
            "cheese stuffed tortellini butter sage",
            "pasta tortellini anillos rellenos",
            "tortellini parmesan basil",
        ),
        core_ingredients=("ring-shaped stuffed tortellini pasta", "prosciutto or cheese ricotta filling", "parmesan cream or butter-sage sauce", "grated Parmigiano-Reggiano", "nutmeg"),
        variant_ingredients=("golden clear broth", "fresh sage leaves", "green peas", "cracked black pepper"),
        preparations=("folded into small navel-shaped stuffed pasta rings", "simmered until al dente", "coated in light cream parmesan, sage butter, or served in golden broth"),
        regional_context="Emilian small ring-shaped stuffed pasta folded neatly around savory meat or cheese filling",
    ),
    "tagliatelle": DishSpec(
        slug="tagliatelle",
        display_name="Tagliatelle",
        categories=("Tagliatelle", "Tagliatelle al ragù", "Tagliatelle ai funghi", "Fresh egg pasta"),
        search_queries=(
            "tagliatelle al ragu",
            "tagliatelle alla bolognese",
            "fresh egg tagliatelle pasta",
            "tagliatelle ai funghi porcini",
            "cintas tagliatelle pasta italiana",
            "homemade tagliatelle ribbons",
        ),
        core_ingredients=("flat golden egg ribbon tagliatelle pasta", "slow-simmered meat ragu sauce", "aged Parmigiano-Reggiano", "olive oil soffritto", "fresh basil or mushrooms"),
        variant_ingredients=("porcini mushrooms", "truffle butter", "fresh parsley", "pancetta"),
        preparations=("cut from rolled fresh egg sheets into 7mm flat ribbons", "twirled neatly with hearty meat ragu or creamy mushroom sauce", "sprinkled liberally with parmesan"),
        regional_context="Bolognese fresh golden egg-dough ribbon pasta typically twirled with traditional meat ragu or woodland mushrooms",
    ),
    "chocotorta": DishSpec(
        slug="chocotorta",
        display_name="Chocotorta",
        categories=("Chocotorta", "Argentine desserts", "No-bake cakes", "Dulce de leche desserts"),
        search_queries=(
            "chocotorta argentina",
            "chocotorta porcion capas",
            "chocotorta chocolinas dulce de leche",
            "torta de galletitas chocolate dulce de leche",
            "argentine chocolate biscuit cake",
            "chocotorta casera decorada",
        ),
        core_ingredients=("dark rectangular chocolate biscuits", "Argentine dulce de leche caramel", "smooth cream cheese", "brewed coffee soak", "dark chocolate curls"),
        variant_ingredients=("cocoa powder", "chocolate ganache drip", "piped dulce de leche rosettes"),
        preparations=("soaked briefly in coffee and stacked in flat horizontal layers", "alternated with smooth tan dulce de leche cream cheese filling", "chilled firm for crisp striped cross-section slices", "topped with chocolate curls or piped caramel peaks"),
        regional_context="Beloved Argentine no-bake layered dessert cake made of dark chocolate cookies and dulce de leche cream cheese",
    ),
    "lemon_pie": DishSpec(
        slug="lemon_pie",
        display_name="Lemon pie",
        categories=("Lemon meringue pie", "Lemon pie", "Tarte au citron", "Meringue pies"),
        search_queries=(
            "lemon meringue pie",
            "lemon pie merengue tostado",
            "slice of lemon meringue pie",
            "tarta de limon y merengue",
            "homemade lemon pie argentina",
            "classic lemon curd meringue tart",
        ),
        core_ingredients=("crisp sweet shortcrust pastry shell", "bright yellow tangy lemon curd", "fluffy white Italian meringue peaks", "fresh lemon zest", "butter and egg yolks"),
        variant_ingredients=("torched caramel meringue tips", "lime zest", "whipped cream"),
        preparations=("baked crisp in a fluted tart crust", "filled smooth with glossy bright yellow lemon custard", "crowned high with swirled white meringue toasted golden brown", "sliced to show crisp yellow and white contrast"),
        regional_context="Two-layer citrus dessert tart contrasting crisp shortcrust pastry, vibrant yellow lemon curd, and torched white meringue peaks",
    ),
    "pasta_frola": DishSpec(
        slug="pasta_frola",
        display_name="Pasta frola",
        categories=("Pasta frola", "Pastafrola", "Quince desserts", "Lattice pies"),
        search_queries=(
            "pasta frola membrillo",
            "pastafrola argentina",
            "pastafrola de batata",
            "quince lattice tart pasta frola",
            "crostata marmellata lattice",
            "pasta frola porcion coco",
        ),
        core_ingredients=("buttery golden shortbread dough", "glossy ruby quince paste dulce de membrillo", "diagonal criss-cross lattice strips", "fluted pastry crust", "shredded coconut rim"),
        variant_ingredients=("sweet potato jam dulce de batata", "lemon zest", "apricot glaze"),
        preparations=("spread with melted glossy ruby quince jam in a fluted tin", "topped with diagonal open lattice pastry strips", "baked golden until shortcrust crisps and jam gleams", "dusted optionally with white coconut along the border"),
        regional_context="Rioplatense golden shortbread lattice tart exposing bright ruby dulce de membrillo quince or sweet potato jam diamonds",
    ),
    "torta_rogel": DishSpec(
        slug="torta_rogel",
        display_name="Torta Rogel",
        categories=("Rogel", "Argentine cakes", "Dulce de leche", "Mille-feuille"),
        search_queries=(
            "torta rogel argentina",
            "rogel dulce de leche merengue",
            "porcion torta rogel",
            "argentine rogel cake layers",
            "alfajor rogel merengue italiano",
            "postre rogel capas hojaldre",
        ),
        core_ingredients=("crispy baked thin pastry biscuit discs", "thick dark Argentine dulce de leche", "pillowy white Italian meringue", "torched golden meringue swirls"),
        variant_ingredients=("egg yolks dough", "rum", "vanilla"),
        preparations=("stacked eight to twelve layers high with crisp pastry rounds and thick dulce de leche", "crowned generously with swirled white Italian meringue", "sliced vertically showing stacked crunchy horizontal strata"),
        regional_context="Traditional Buenos Aires towering layered pastry cracker cake glued together with thick dulce de leche under toasted meringue",
    ),
    "selva_negra": DishSpec(
        slug="selva_negra",
        display_name="Torta Selva Negra",
        categories=("Black Forest gateau", "Torta Selva Negra", "Chocolate cherry cakes"),
        search_queries=(
            "black forest cake",
            "torta selva negra argentina",
            "schwarzwalder kirschtorte",
            "black forest gateau cherries whipped cream",
            "porcion selva negra cerezas",
            "chocolate cherry whipped cream cake",
        ),
        core_ingredients=("moist dark chocolate sponge cake", "fluffy white chantilly whipped cream", "whole red sour cherries", "dark chocolate curls and shavings"),
        variant_ingredients=("maraschino cherries", "kirsch syrup", "powdered sugar", "piped cream rosettes"),
        preparations=("layered with dark cocoa sponge, white whipped cream, and juicy cherries", "frosted in white cream and coated with shaved dark chocolate curls", "garnished on top with piped cream crowns and bright red cherries"),
        regional_context="Classic Black Forest chocolate sponge gateau contrasted by fluffy white chantilly cream layers, red cherries, and chocolate curls",
    ),
    "tres_leches": DishSpec(
        slug="tres_leches",
        display_name="Torta Tres Leches",
        categories=("Tres leches cake", "Torta tres leches", "Milk cakes"),
        search_queries=(
            "tres leches cake",
            "pastel tres leches",
            "torta tres leches argentina",
            "tres leches slice strawberries cinnamon",
            "homemade tres leches cake whipped cream",
            "sponge cake three milks",
        ),
        core_ingredients=("airy golden vanilla sponge cake", "evaporated milk and condensed milk soak", "fluffy white whipped cream frosting", "ground cinnamon dusting"),
        variant_ingredients=("fresh strawberry slices", "maraschino cherry", "toasted meringue", "dulce de leche drizzle"),
        preparations=("soaked deeply in sweet three-milk syrup until velvety moist", "topped with billowy white whipped cream", "finished with light cinnamon dusting and red berries on a pooled plate"),
        regional_context="Latin American pale airy sponge cake drenched in three milks under fluffy whipped cream and cinnamon",
    ),
    "apple": DishSpec(
        slug="apple",
        display_name="Apple",
        categories=("Apples", "Sliced apples", "Red apples", "Green apples"),
        search_queries=(
            "fresh red apples fruit",
            "green granny smith apple slices",
            "whole and cut apple wooden table",
            "manzanas rojas frescas",
            "fresh gala apples harvest",
            "sliced crisp apple wedges",
        ),
        core_ingredients=("fresh glossy red or green orchard apples", "natural smooth fruit peel with stem", "crisp pale white inner apple flesh"),
        variant_ingredients=("apple halves", "quartered apple wedges", "water droplets", "woven basket"),
        preparations=("washed and photographed fresh whole or sliced cleanly in halves", "displayed raw with crisp pale flesh and shiny red or green skin"),
        regional_context="Fresh raw orchard apples (Red Delicious, Gala, Granny Smith) whole or freshly sliced",
    ),
    "banana": DishSpec(
        slug="banana",
        display_name="Banana",
        categories=("Bananas", "Peeled bananas", "Cavendish bananas", "Banana slices"),
        search_queries=(
            "fresh yellow bananas bunch",
            "peeled banana fruit",
            "sliced ripe bananas plate",
            "bananas maduras racimo",
            "cavendish bananas raw fruit",
            "yellow banana half peeled",
        ),
        core_ingredients=("bright yellow curved ripe bananas", "creamy pale ivory sweet inner flesh", "sliced banana coins"),
        variant_ingredients=("partially peeled banana skin", "banana bunch stems", "brown sugar spots"),
        preparations=("displayed raw in golden yellow clusters or partially peeled", "sliced fresh into soft pale rounds"),
        regional_context="Fresh ripe yellow tropical bananas whole in clusters, peeled, or sliced raw",
    ),
    "orange": DishSpec(
        slug="orange",
        display_name="Orange",
        categories=("Oranges (fruit)", "Citrus sinensis", "Sliced oranges", "Oranges"),
        search_queries=(
            "fresh whole and sliced oranges",
            "halved juicy orange citrus",
            "navel orange segments plate",
            "naranjas frescas cortadas",
            "valencia oranges fruit harvest",
            "orange citrus wheels",
        ),
        core_ingredients=("bright orange dimpled citrus peel", "juicy segmented triangular orange pulp", "white inner pith"),
        variant_ingredients=("fresh green citrus leaf", "orange halves", "sliced round citrus wheels"),
        preparations=("displayed fresh whole beside cleanly halved citrus wheels", "showing glistening juicy translucent orange segments"),
        regional_context="Fresh ripe whole and halved sweet citrus oranges with dimpled peel and bright segmented pulp",
    ),
    "strawberry": DishSpec(
        slug="strawberry",
        display_name="Strawberry",
        categories=("Strawberries", "Fragaria × ananassa", "Sliced strawberries", "Strawberries in bowls"),
        search_queries=(
            "fresh red strawberries bowl",
            "ripe strawberries halved close up",
            "frutillas frescas rojas",
            "fresas frescas canasta",
            "fresh strawberries green leaves",
            "harvested garden strawberries",
        ),
        core_ingredients=("glossy crimson-red heart-shaped strawberries", "green leafy calyx caps", "tiny golden surface seeds"),
        variant_ingredients=("halved strawberry cross-sections", "rustic basket", "water droplets"),
        preparations=("piled freshly picked whole in bowls or baskets", "halved raw showing bright red-and-pink juicy berry flesh"),
        regional_context="Fresh bright red strawberries with intact green leafy crowns and visible seeds",
    ),
    "grapes": DishSpec(
        slug="grapes",
        display_name="Grapes",
        categories=("Table grapes", "Green grapes", "Red grapes", "Bunches of grapes"),
        search_queries=(
            "fresh grapes bunch bowl",
            "green and red table grapes",
            "purple concord grapes cluster",
            "uvas frescas racimo",
            "seedless green grapes",
            "black table grapes",
        ),
        core_ingredients=("plump smooth green red or purple grapes", "branching natural grapevine stems", "translucent juicy fruit pulp"),
        variant_ingredients=("mixed green and purple clusters", "halved grapes", "vine leaf"),
        preparations=("displayed fresh on natural stems in clusters or ceramic bowls", "showing powdery natural fruit bloom on plump skins"),
        regional_context="Fresh crisp table grape bunches in emerald-green, crimson-red, or deep purple clusters",
    ),
    "watermelon": DishSpec(
        slug="watermelon",
        display_name="Watermelon",
        categories=("Watermelons", "Sliced watermelons", "Citrullus lanatus"),
        search_queries=(
            "fresh sliced watermelon wedges",
            "red watermelon cut half",
            "watermelon cubes bowl",
            "sandia fresca cortada",
            "whole striped green watermelon",
            "juicy red watermelon slices",
        ),
        core_ingredients=("crimson-red watery sweet fruit flesh", "dark and pale green striped thick rind", "small black watermelon seeds"),
        variant_ingredients=("triangular watermelon wedges", "cubed chilled chunks", "half melon"),
        preparations=("carved raw into bright scarlet triangular slices or half-moons", "shown beside striped green outer rind"),
        regional_context="Refreshing crimson-red cut watermelon wedges and green striped rinds",
    ),
    "pineapple": DishSpec(
        slug="pineapple",
        display_name="Pineapple",
        categories=("Pineapples", "Sliced pineapples", "Ananas comosus"),
        search_queries=(
            "fresh pineapple whole and sliced",
            "cut pineapple yellow rings",
            "pineapple spears board",
            "pina anana fresca cortada",
            "ripe tropical pineapple crown",
            "fresh pineapple chunks",
        ),
        core_ingredients=("sunny yellow juicy fibrous pineapple flesh", "geometric diamond golden-brown skin", "spiky green leafy crown tuft"),
        variant_ingredients=("cored yellow rings", "pineapple spears", "halved pineapple boat"),
        preparations=("photographed intact with spiky green crown and scaly golden skin", "sliced cleanly into bright yellow juicy rings and chunks"),
        regional_context="Ripe tropical golden pineapple shown whole with spiky green crown and sliced sunny yellow flesh",
    ),
    "mango": DishSpec(
        slug="mango",
        display_name="Mango",
        categories=("Mangoes", "Sliced mangoes", "Mangifera indica"),
        search_queries=(
            "fresh ripe mangoes cut",
            "diced mango cheeks",
            "mango slices wooden board",
            "mangos maduros cortados",
            "alphonso yellow mango fruit",
            "whole and sliced mango",
        ),
        core_ingredients=("golden-orange juicy sweet mango flesh", "red-yellow-green blushing smooth fruit skin", "scored diced mango cheeks"),
        variant_ingredients=("mango slices", "oval mango seed pit", "green mango leaf"),
        preparations=("displayed ripe whole with smooth colorful skin beside scored crosshatched mango halves", "cut into vibrant saffron-orange cubes"),
        regional_context="Ripe tropical mangoes with blushing skin and glowing orange juicy fruit flesh",
    ),
    "dragon_fruit": DishSpec(
        slug="dragon_fruit",
        display_name="Dragon fruit",
        categories=("Pitaya", "Hylocereus", "Dragon fruit", "Pitahaya"),
        search_queries=(
            "dragon fruit pitaya cut half",
            "white flesh dragon fruit black seeds",
            "red pitaya dragon fruit",
            "fruta del dragon pitaya fresca",
            "fresh dragon fruit slices",
            "pink scaly pitahaya",
        ),
        core_ingredients=("hot-pink cactus skin with green-tipped scale fins", "white or magenta juicy fruit flesh", "tiny speckled black edible seeds"),
        variant_ingredients=("purple-red pitaya interior", "quartered wedges", "peeled cubes"),
        preparations=("halved cleanly to expose unmistakable black-seed speckled white or magenta flesh", "plated fresh as raw exotic tropical cactus fruit"),
        regional_context="Exotic pink-skinned dragon fruit (pitaya) cut open to reveal seed-speckled white or ruby flesh",
    ),
}


def _safe_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _is_svg_url(url: str) -> bool:
    return urllib.parse.urlparse(url).path.lower().endswith(".svg")


def is_allowed_image_url(url: str) -> bool:
    """Validate HTTP(S) image URLs and reject private IPs, watermarked stock, or social crawler domains."""
    raw = str(url or "").strip()
    if not raw:
        return False
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme.lower() not in {"http", "https"}:
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    if not host or host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return False
    except ValueError:
        pass
    if any(host == dom or host.endswith(f".{dom}") for dom in _BLOCKED_IMAGE_DOMAINS):
        return False
    path_lower = parsed.path.lower()
    if any(frag in path_lower for frag in _BLOCKED_URL_FRAGMENTS):
        return False
    return True


def _load_ingredient_profiles() -> dict[str, dict[str, Any]]:
    global _INGREDIENT_PROFILES_CACHE
    if _INGREDIENT_PROFILES_CACHE is not None:
        return _INGREDIENT_PROFILES_CACHE
    profiles_path = PROJECT_ROOT / "data" / "ingredient_profiles.json"
    loaded_map: dict[str, dict[str, Any]] = {}
    if profiles_path.is_file():
        try:
            loaded = json.loads(profiles_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                loaded_map = {str(k): v for k, v in loaded.items() if isinstance(v, dict)}
        except (OSError, json.JSONDecodeError):
            loaded_map = {}
    _INGREDIENT_PROFILES_CACHE = loaded_map
    return _INGREDIENT_PROFILES_CACHE


def build_dish_spec_for_slug(slug: str) -> DishSpec:
    """Resolve DishSpec from NEW_DISH_CATALOG or build one for any UPMC/regional class."""
    norm = normalize_label_slug(slug)
    if norm in NEW_DISH_CATALOG:
        return NEW_DISH_CATALOG[norm]

    profiles = _load_ingredient_profiles()
    profile: dict[str, Any] = profiles.get(norm, {})

    if not profile:
        from src.disambiguation import EXTRA_CLASS_INGREDIENT_PROFILES

        if norm in EXTRA_CLASS_INGREDIENT_PROFILES:
            profile = EXTRA_CLASS_INGREDIENT_PROFILES[norm]

    raw_ing = [str(x).strip() for x in (profile.get("ingredients") or []) if str(x).strip()]
    raw_prep = [str(x).strip() for x in (profile.get("preparations") or []) if str(x).strip()]
    raw_desc = [str(x).strip() for x in (profile.get("descriptions") or []) if str(x).strip()]

    display = norm.replace("_", " ").title() if norm else str(slug)
    core = tuple(raw_ing[:5]) if raw_ing else (display.lower(),)
    variants = tuple(raw_ing[5:]) if len(raw_ing) > 5 else ("fresh herbs", "seasoning")
    preps = tuple(raw_prep) if raw_prep else ("freshly prepared and plated",)
    context = raw_desc[0] if raw_desc else f"Traditional {display} dish"
    return DishSpec(
        slug=norm,
        display_name=display,
        categories=(),
        search_queries=(display.lower(),),
        core_ingredients=core,
        variant_ingredients=variants,
        preparations=preps,
        regional_context=context,
    )


def _is_blocked_candidate(*texts: str) -> bool:
    haystack = " ".join(str(t) for t in texts if t).lower()
    return any(kw in haystack for kw in _BLOCKED_CANDIDATE_KEYWORDS)


def _open_url(
    opener: Callable[..., Any] | None,
    url: str,
    headers: dict[str, str] | None = None,
    timeout: float = 20.0,
    max_bytes: int = 15 * 1024 * 1024,
) -> bytes:
    fn = opener if opener is not None else urllib.request.urlopen
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    with fn(req, timeout=timeout) as resp:
        try:
            raw = resp.read(max_bytes)
        except TypeError:
            raw = resp.read()
        return bytes(raw)[:max_bytes]


def _parse_pages(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        return []
    query_obj = payload.get("query") or {}
    if not isinstance(query_obj, dict):
        return []
    pages = query_obj.get("pages") or {}
    if isinstance(pages, dict):
        return list(pages.values())
    if isinstance(pages, list):
        return pages
    return []


def _extract_wikimedia_item(page: dict[str, Any]) -> dict[str, str] | None:
    infos = page.get("imageinfo")
    if not isinstance(infos, list) or not infos:
        return None
    info = infos[0] if isinstance(infos[0], dict) else {}
    mime = str(info.get("mime", "")).lower().strip()
    if mime not in ALLOWED_MIMES:
        return None

    width = _safe_int(info.get("width"))
    height = _safe_int(info.get("height"))
    if width <= 0 or height <= 0 or min(width, height) < MIN_IMAGE_SIDE:
        return None

    url = str(info.get("url") or "").strip()
    thumburl = str(info.get("thumburl") or url).strip()
    if not thumburl and not url:
        return None

    extmeta = info.get("extmetadata") if isinstance(info.get("extmetadata"), dict) else {}
    raw_desc = ""
    if isinstance(extmeta.get("ImageDescription"), dict):
        raw_desc = str(extmeta["ImageDescription"].get("value") or "")
    raw_obj = ""
    if isinstance(extmeta.get("ObjectName"), dict):
        raw_obj = str(extmeta["ObjectName"].get("value") or "")

    raw_title = str(page.get("title") or "")
    if raw_title.startswith("File:"):
        raw_title = raw_title[5:]
    raw_title = raw_title.rsplit(".", 1)[0].replace("_", " ")

    title = clean_food_text(raw_obj or raw_title)
    desc = clean_food_text(raw_desc)
    if _is_blocked_candidate(raw_title, title, desc):
        return None

    return {
        "source": "wikimedia",
        "url": url or thumburl,
        "thumburl": thumburl or url,
        "title": title,
        "description": desc,
        "mime": mime,
        "width": str(width),
        "height": str(height),
    }


def fetch_wikimedia_candidates(
    queries: list[str],
    categories: list[str],
    limit: int = 40,
    opener=None,
    max_pages: int = 18,
) -> list[dict[str, str]]:
    """Query Wikimedia Commons categorymembers and file search with API continuation pagination."""
    endpoint = "https://commons.wikimedia.org/w/api.php"
    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    def _run_query(base_params: dict[str, str]) -> None:
        cont_params: dict[str, str] = {}
        seen_cont_tokens: set[tuple[tuple[str, str], ...]] = set()
        for _ in range(max(1, int(max_pages))):
            if len(results) >= limit:
                return
            merged_params = dict(base_params)
            merged_params.update(cont_params)
            query_str = urllib.parse.urlencode(merged_params)
            try:
                raw = _open_url(opener, f"{endpoint}?{query_str}", timeout=20.0)
                payload = json.loads(raw.decode("utf-8"))
            except (
                urllib.error.URLError,
                urllib.error.HTTPError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
                json.JSONDecodeError,
                ValueError,
            ):
                return

            if not isinstance(payload, dict):
                return
            for page in _parse_pages(payload):
                if not isinstance(page, dict):
                    continue
                item = _extract_wikimedia_item(page)
                if item is None:
                    continue
                dedup_key = item["thumburl"] or item["url"]
                if dedup_key in seen_urls:
                    continue
                seen_urls.add(dedup_key)
                results.append(item)
                if len(results) >= limit:
                    return

            raw_cont = payload.get("continue")
            if not isinstance(raw_cont, dict) or not raw_cont:
                return
            next_cont = {str(k): str(v) for k, v in raw_cont.items() if str(k) != "continue" and v is not None}
            if not next_cont:
                return
            token_sig = tuple(sorted(next_cont.items()))
            if token_sig in seen_cont_tokens:
                return
            seen_cont_tokens.add(token_sig)
            cont_params = next_cont

    per_req_limit = str(min(50, max(10, limit)))
    for category in categories:
        if len(results) >= limit:
            break
        cat_title = category if category.startswith("Category:") else f"Category:{category}"
        _run_query(
            {
                "action": "query",
                "format": "json",
                "generator": "categorymembers",
                "gcmtitle": cat_title,
                "gcmtype": "file",
                "gcmlimit": per_req_limit,
                "prop": "imageinfo",
                "iiprop": "url|extmetadata|mime|size",
                "iiurlwidth": "448",
            }
        )
        if len(results) < limit:
            try:
                sub_q = urllib.parse.urlencode(
                    {
                        "action": "query",
                        "format": "json",
                        "list": "categorymembers",
                        "cmtitle": cat_title,
                        "cmtype": "subcat",
                        "cmlimit": "8",
                    }
                )
                sub_raw = _open_url(opener, f"{endpoint}?{sub_q}", timeout=15.0)
                sub_payload = json.loads(sub_raw.decode("utf-8"))
                subcats = [
                    str(item.get("title") or "")
                    for item in ((sub_payload.get("query") or {}).get("categorymembers") or [])
                    if isinstance(item, dict) and str(item.get("title") or "").startswith("Category:")
                ]
            except Exception:
                subcats = []
            for sub_title in subcats[:6]:
                if len(results) >= limit:
                    break
                _run_query(
                    {
                        "action": "query",
                        "format": "json",
                        "generator": "categorymembers",
                        "gcmtitle": sub_title,
                        "gcmtype": "file",
                        "gcmlimit": per_req_limit,
                        "prop": "imageinfo",
                        "iiprop": "url|extmetadata|mime|size",
                        "iiurlwidth": "448",
                    }
                )

    for query in queries:
        if len(results) >= limit:
            break
        _run_query(
            {
                "action": "query",
                "format": "json",
                "generator": "search",
                "gsrsearch": query,
                "gsrnamespace": "6",
                "gsrlimit": per_req_limit,
                "prop": "imageinfo",
                "iiprop": "url|extmetadata|mime|size",
                "iiurlwidth": "448",
            }
        )

    return results[:limit]


def fetch_openverse_candidates(
    queries: list[str],
    limit: int = 40,
    opener=None,
    max_pages: int = 20,
) -> list[dict[str, str]]:
    """Query Openverse public image API across paginated result pages."""
    endpoint = "https://api.openverse.org/v1/images/"
    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    page_size_int = min(20, max(5, limit))
    page_size = str(page_size_int)

    for query in queries:
        if len(results) >= limit:
            break
        for page_num in range(1, max(1, int(max_pages)) + 1):
            if len(results) >= limit:
                break
            params = urllib.parse.urlencode({"q": query, "page_size": page_size, "page": str(page_num)})
            try:
                raw = _open_url(
                    opener,
                    f"{endpoint}?{params}",
                    headers={"Accept": "application/json"},
                    timeout=20.0,
                )
                payload = json.loads(raw.decode("utf-8"))
            except (
                urllib.error.URLError,
                urllib.error.HTTPError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
                json.JSONDecodeError,
                ValueError,
            ):
                break

            if not isinstance(payload, dict):
                break
            items = payload.get("results") or []
            if not isinstance(items, list) or not items:
                break

            added_this_page = 0
            for item in items:
                if not isinstance(item, dict):
                    continue
                url = str(item.get("url") or "").strip()
                thumb = str(item.get("thumbnail") or url).strip()
                if not thumb and not url:
                    continue
                if url and not is_allowed_image_url(url):
                    continue
                if thumb and not is_allowed_image_url(thumb):
                    continue

                filetype = str(item.get("filetype") or "").lower().strip()
                if filetype == "svg" or _is_svg_url(url) or _is_svg_url(thumb):
                    continue

                width = _safe_int(item.get("width"))
                height = _safe_int(item.get("height"))
                if width > 0 and height > 0 and min(width, height) < MIN_IMAGE_SIDE:
                    continue

                dedup_key = thumb or url
                if dedup_key in seen_urls:
                    continue
                seen_urls.add(dedup_key)

                title = clean_food_text(str(item.get("title") or ""))
                raw_tags = item.get("tags")
                tag_words: list[str] = []
                if isinstance(raw_tags, list):
                    for tag in raw_tags[:5]:
                        if isinstance(tag, dict) and tag.get("name"):
                            tag_words.append(str(tag["name"]))
                        elif isinstance(tag, str):
                            tag_words.append(tag)
                desc = clean_food_text(", ".join(tag_words))
                if _is_blocked_candidate(title, desc):
                    continue

                results.append(
                    {
                        "source": "openverse",
                        "url": url or thumb,
                        "thumburl": thumb or url,
                        "title": title,
                        "description": desc,
                        "mime": f"image/{filetype}" if filetype else "",
                        "width": str(width),
                        "height": str(height),
                    }
                )
                added_this_page += 1
                if len(results) >= limit:
                    break

            page_count = _safe_int(payload.get("page_count"))
            if added_this_page == 0:
                break
            if page_count > 0:
                if page_num >= page_count:
                    break
            elif len(items) < page_size_int:
                break

    return results[:limit]


def fetch_flickr_public_candidates(
    queries: list[str],
    limit: int = 40,
    opener=None,
) -> list[dict[str, str]]:
    """Query Flickr's unauthenticated public photo feed by dish tags."""
    endpoint = "https://www.flickr.com/services/feeds/photos_public.gne"
    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()

    for query in queries:
        if len(results) >= limit:
            break
        tags = ",".join(w.strip().lower() for w in str(query or "").split() if len(w.strip()) >= 2)[:80]
        if not tags:
            continue
        params = urllib.parse.urlencode(
            {
                "format": "json",
                "nojsoncallback": "1",
                "tags": tags,
                "tagmode": "all",
            }
        )
        try:
            raw = _open_url(
                opener,
                f"{endpoint}?{params}",
                headers={"Accept": "application/json"},
                timeout=15.0,
            )
            payload = json.loads(raw.decode("utf-8"))
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
            ValueError,
        ):
            continue

        if not isinstance(payload, dict):
            continue
        items = payload.get("items") or []
        if not isinstance(items, list):
            continue

        for item in items:
            if not isinstance(item, dict):
                continue
            media = item.get("media") if isinstance(item.get("media"), dict) else {}
            m_url = str(media.get("m") or "").strip()
            if not m_url or not is_allowed_image_url(m_url):
                continue
            large_url = m_url.replace("_m.jpg", "_b.jpg") if m_url.endswith("_m.jpg") else m_url
            medium_url = m_url.replace("_m.jpg", "_z.jpg") if m_url.endswith("_m.jpg") else m_url

            dedup_key = large_url
            if dedup_key in seen_urls:
                continue
            seen_urls.add(dedup_key)

            title = clean_food_text(str(item.get("title") or ""))
            raw_tags = str(item.get("tags") or "")
            desc = clean_food_text(raw_tags)
            if _is_blocked_candidate(title, desc):
                continue

            results.append(
                {
                    "source": "flickr_public",
                    "url": large_url,
                    "thumburl": medium_url,
                    "title": title,
                    "description": desc,
                    "mime": "image/jpeg",
                }
            )
            if len(results) >= limit:
                break

    return results[:limit]


def fetch_wikipedia_page_images(
    queries: Sequence[str],
    limit: int = 40,
    opener=None,
) -> list[dict[str, str]]:
    """Query ES/EN/PT Wikipedia search with prop=pageimages to harvest article food photography."""
    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    langs = ("es", "en", "pt")

    for query in queries:
        if len(results) >= limit:
            break
        clean_q = str(query or "").strip()
        if not clean_q:
            continue
        for lang in langs:
            if len(results) >= limit:
                break
            params = urllib.parse.urlencode(
                {
                    "action": "query",
                    "format": "json",
                    "generator": "search",
                    "gsrsearch": clean_q,
                    "gsrlimit": "12",
                    "prop": "pageimages|extracts",
                    "piprop": "original|thumbnail",
                    "pithumbsize": "448",
                    "exintro": "1",
                    "explaintext": "1",
                    "exchars": "180",
                }
            )
            try:
                raw = _open_url(
                    opener,
                    f"https://{lang}.wikipedia.org/w/api.php?{params}",
                    headers={"Accept": "application/json"},
                    timeout=15.0,
                )
                payload = json.loads(raw.decode("utf-8"))
            except (
                urllib.error.URLError,
                urllib.error.HTTPError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
                json.JSONDecodeError,
                ValueError,
            ):
                continue

            for page in _parse_pages(payload):
                if not isinstance(page, dict):
                    continue
                orig = page.get("original") if isinstance(page.get("original"), dict) else {}
                thumb = page.get("thumbnail") if isinstance(page.get("thumbnail"), dict) else {}
                url = str(orig.get("source") or thumb.get("source") or "").strip()
                thumb_url = str(thumb.get("source") or url).strip()
                if not url or not is_allowed_image_url(url) or _is_svg_url(url):
                    continue
                w = _safe_int(orig.get("width") or thumb.get("width"))
                h = _safe_int(orig.get("height") or thumb.get("height"))
                if w > 0 and h > 0 and min(w, h) < MIN_IMAGE_SIDE:
                    continue
                if url in seen_urls:
                    continue
                seen_urls.add(url)

                title = clean_food_text(str(page.get("title") or ""))
                extract = clean_food_text(str(page.get("extract") or ""))
                if _is_blocked_candidate(title, extract):
                    continue
                results.append(
                    {
                        "source": f"wikipedia_page_{lang}",
                        "url": url,
                        "thumburl": thumb_url or url,
                        "title": title,
                        "description": extract,
                    }
                )
                if len(results) >= limit:
                    break

    return results[:limit]


def _call_ollama_description(
    spec: DishSpec,
    image_meta: dict[str, str],
    index: int,
    ollama_url: str,
    ollama_model: str,
    opener=None,
) -> str:
    style_hints = (
        "comma-separated list of visible ingredients and seasonings",
        "concise natural dish description mentioning texture and cooking method",
        "short realistic user query describing what is on the plate",
        "menu-style culinary summary highlighting core and garnish ingredients",
    )
    style = style_hints[index % len(style_hints)]
    meta_cue = clean_food_text(image_meta.get("description") or image_meta.get("title") or "")
    prompt = (
        f"Dish: {spec.display_name} ({spec.regional_context}).\n"
        f"Core ingredients: {', '.join(spec.core_ingredients)}.\n"
        f"Optional ingredients: {', '.join(spec.variant_ingredients)}.\n"
        f"Preparations: {', '.join(spec.preparations)}.\n"
        f"Photo caption hint: {meta_cue or 'none'}.\n"
        f"Write ONE concise English food text (8 to 22 words) in the style of a {style}. "
        f"Output ONLY the text with no quotes or markdown."
    )
    payload = {
        "model": ollama_model,
        "messages": [
            {
                "role": "system",
                "content": "You write varied, accurate, concise English food ingredient and dish descriptions.",
            },
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "think": False,
        "options": {"temperature": 0.7, "num_ctx": 2048},
    }
    fn = opener if opener is not None else urllib.request.urlopen
    req = urllib.request.Request(
        f"{ollama_url.rstrip('/')}/api/chat",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
        method="POST",
    )
    with fn(req, timeout=30.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw_content = ((data.get("message") or {}).get("content") or "") if isinstance(data, dict) else ""
    return clean_food_text(strip_thought_blocks(str(raw_content)))


def _build_template_candidates(spec: DishSpec, image_meta: dict[str, str], index: int) -> list[str]:
    rng = random.Random(f"{spec.slug}:{index}")
    core = list(spec.core_ingredients)
    variants = list(spec.variant_ingredients)
    preps = list(spec.preparations)

    rng.shuffle(core)
    rng.shuffle(variants)
    picked_core = core[: min(4, len(core))]
    picked_var = variants[: min(2, len(variants))]
    prep = preps[index % len(preps)]
    alt_prep = preps[(index + 1) % len(preps)]

    meta_desc = clean_food_text(image_meta.get("description") or "")
    meta_title = clean_food_text(image_meta.get("title") or "")
    if len(meta_desc) > 160:
        meta_desc = meta_desc[:160].rsplit(" ", 1)[0]

    ing_all = ", ".join(picked_core + picked_var)
    ing_short = ", ".join(picked_core[:3] + [picked_var[0]]) if picked_var else ", ".join(picked_core)
    pair_core = ", ".join(picked_core[:2])
    var_single = picked_var[0] if picked_var else prep
    alt_var = picked_var[1] if len(picked_var) > 1 else var_single

    templates = [
        f"{spec.display_name} made with {ing_all}, {prep}",
        f"{ing_all}",
        f"This dish features {ing_short} and {alt_prep}",
        f"Homemade {spec.display_name}: {', '.join(picked_core)} garnished with {var_single}",
        f"{spec.display_name} — {prep} using {', '.join(picked_core[:3])}",
        f"Close-up serving of {spec.display_name} highlighting {pair_core} and {var_single}",
        f"Traditional preparation of {spec.display_name}, {alt_prep} with {ing_short}",
        f"Plated {spec.display_name} prepared with {picked_core[0]}, {alt_var}, and {prep}",
        f"{spec.regional_context.split('.')[0]} — featuring {ing_short}",
        f"Fresh {spec.display_name.lower()} showcase: {alt_prep} along with {picked_core[-1]} and {var_single}",
    ]
    if meta_desc and len(meta_desc.split()) >= 3:
        templates.append(f"{meta_desc} | {ing_short}")
        templates.append(f"{spec.display_name}: {meta_desc} ({pair_core})")
    if meta_title and len(meta_title.split()) >= 2:
        templates.append(f"{meta_title}: {ing_short}")
        templates.append(f"{meta_title} — {spec.display_name} with {var_single}")

    rotated = templates[index % len(templates) :] + templates[: index % len(templates)]
    return [clean_food_text(t) for t in rotated if clean_food_text(t)]


def synthesize_varied_description(
    spec: DishSpec,
    image_meta: dict[str, str],
    index: int,
    used_texts: set[str],
    use_ollama: bool = False,
    ollama_url: str = "http://localhost:11434",
    ollama_model: str = "gemma4:e4b",
) -> str:
    """Return a clean, varied English food description not already present in used_texts."""
    used_lower = {u.strip().lower() for u in used_texts}

    if use_ollama:
        try:
            llm_text = _call_ollama_description(
                spec=spec,
                image_meta=image_meta,
                index=index,
                ollama_url=ollama_url,
                ollama_model=ollama_model,
            )
            if llm_text and llm_text not in used_texts and llm_text.lower() not in used_lower:
                return llm_text
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
            ValueError,
        ):
            pass

    candidates = _build_template_candidates(spec, image_meta, index)
    for cand in candidates:
        if cand not in used_texts and cand.lower() not in used_lower:
            return cand

    # Guaranteed unique fallback variation if all base templates collided
    base = candidates[0] if candidates else f"{spec.display_name} with {', '.join(spec.core_ingredients)}"
    for i, var in enumerate(spec.variant_ingredients):
        varied = clean_food_text(f"{base}, served with {var}")
        if varied not in used_texts and varied.lower() not in used_lower:
            return varied
        if spec.preparations:
            varied_prep = clean_food_text(f"{base} ({spec.preparations[i % len(spec.preparations)]})")
            if varied_prep not in used_texts and varied_prep.lower() not in used_lower:
                return varied_prep

    suffix_num = index + 1
    while True:
        varied = clean_food_text(f"{base} — portion {suffix_num}")
        if varied not in used_texts and varied.lower() not in used_lower:
            return varied
        suffix_num += 1


def _resize_max_side(rgb: Image.Image) -> Image.Image:
    w, h = rgb.size
    longest = max(w, h)
    if longest > MAX_THUMB_SIDE:
        scale = float(MAX_THUMB_SIDE) / float(longest)
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        return rgb.resize(new_size, Image.Resampling.LANCZOS)
    return rgb


def _normalize_and_resize_rgb(raw_bytes: bytes) -> Image.Image | None:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            rgb = ImageOps.exif_transpose(im).convert("RGB")
    except Exception:
        return None

    w, h = rgb.size
    if min(w, h) < MIN_IMAGE_SIDE:
        return None
    if max(w, h) / float(min(w, h)) > MAX_ASPECT_RATIO:
        return None

    return _resize_max_side(rgb)


def _compute_dhash(rgb: Image.Image) -> int:
    """Compute a 64-bit horizontal gradient difference hash (dHash)."""
    gray = rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = list(getattr(gray, "get_flattened_data", gray.getdata)())
    bits = 0
    bit_pos = 0
    for row in range(8):
        offset = row * 9
        for col in range(8):
            if pixels[offset + col] > pixels[offset + col + 1]:
                bits |= 1 << bit_pos
            bit_pos += 1
    return bits


def _hamming_distance(hash_a: int, hash_b: int) -> int:
    return (int(hash_a) ^ int(hash_b)).bit_count()


def _is_near_duplicate_dhash(dhash: int, seen_dhashes: Sequence[int], max_dist: int = _DHASH_MAX_HAMMING) -> bool:
    """Return True if a textured image's dHash is within max_dist bits of an existing image."""
    # Flat/solid-color images (dhash == 0 or all-ones) collide trivially; fall back to SHA-1 for those.
    if dhash in (0, _DHASH_ALL_ONES):
        return False
    return any(_hamming_distance(dhash, prev) <= max_dist for prev in seen_dhashes)


def _load_class_dhashes(feedback_dir: Path, target_slug: str) -> list[int]:
    """Seed dHash values from existing images/blobs belonging to target_slug."""
    dhashes: list[int] = []
    db_path = feedback_dir / DEFAULT_DB_FILENAME
    blob_db_path = feedback_dir / DEFAULT_BLOB_DB_FILENAME
    images_dir = feedback_dir / "images"

    if db_path.is_file():
        try:
            with contextlib.closing(sqlite3.connect(str(db_path))) as conn:
                rows = conn.execute(
                    "SELECT image_filename FROM feedback_records WHERE true_label = ?",
                    (target_slug,),
                ).fetchall()
            filenames = [str(r[0]) for r in rows if r and r[0]]
        except sqlite3.Error:
            filenames = []

        blob_map: dict[str, bytes] = {}
        if filenames and blob_db_path.is_file():
            try:
                with contextlib.closing(sqlite3.connect(str(blob_db_path))) as bconn:
                    for start in range(0, len(filenames), 500):
                        chunk = filenames[start : start + 500]
                        placeholders = ",".join("?" * len(chunk))
                        brows = bconn.execute(
                            f"SELECT image_filename, content FROM image_blobs WHERE image_filename IN ({placeholders})",
                            chunk,
                        ).fetchall()
                        for r_fn, r_blob in brows:
                            if r_fn and r_blob:
                                blob_map[str(r_fn)] = bytes(r_blob)
            except sqlite3.Error:
                pass

        for fname in filenames:
            raw: bytes | None = blob_map.get(fname)
            if raw is None and images_dir.is_dir():
                p = images_dir / fname
                if p.is_file():
                    try:
                        raw = p.read_bytes()
                    except OSError:
                        raw = None
            if not raw:
                continue
            try:
                with Image.open(io.BytesIO(raw)) as im:
                    im.load()
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                dh = _compute_dhash(rgb)
                if dh not in (0, _DHASH_ALL_ONES):
                    dhashes.append(dh)
            except Exception:
                continue
    elif images_dir.is_dir():
        prefix = f"auto_{target_slug}_"
        for p in images_dir.iterdir():
            if not p.is_file() or not p.name.startswith(prefix):
                continue
            try:
                with Image.open(p) as im:
                    im.load()
                    rgb = ImageOps.exif_transpose(im).convert("RGB")
                dh = _compute_dhash(rgb)
                if dh not in (0, _DHASH_ALL_ONES):
                    dhashes.append(dh)
            except Exception:
                continue
    return dhashes


def _encode_jpeg_bytes(rgb: Image.Image) -> bytes:
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _decode_rgb_sha1(raw_bytes: bytes) -> str | None:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        return _rgb_sha1(rgb)
    except Exception:
        return None


def _rgb_sha1(rgb: Image.Image) -> str:
    header = f"{rgb.size[0]}x{rgb.size[1]}:".encode("ascii")
    return hashlib.sha1(header + rgb.tobytes()).hexdigest()


def _load_existing_state(
    feedback_dir: Path,
    target_slug: str,
    *,
    shared_seen_hashes: set[str] | None = None,
) -> tuple[int, set[str], set[str]]:
    jsonl_path = feedback_dir / "feedback.jsonl"
    images_dir = feedback_dir / "images"
    db_path = feedback_dir / DEFAULT_DB_FILENAME
    existing_count = 0
    used_texts: set[str] = set()
    seen_hashes: set[str] = shared_seen_hashes if shared_seen_hashes is not None else set()
    skip_disk_scan = shared_seen_hashes is not None and len(shared_seen_hashes) > 0

    if db_path.is_file():
        if jsonl_path.is_file():
            import_jsonl_to_db(feedback_dir, db_path=db_path)
        db_count, db_texts, db_hashes = get_known_hashes_and_texts(
            feedback_dir,
            target_slug=target_slug,
            db_path=db_path,
        )
        existing_count = db_count
        for raw_txt in db_texts:
            txt = clean_food_text(raw_txt)
            if txt:
                used_texts.add(txt)
        seen_hashes.update(db_hashes)
    elif jsonl_path.is_file():
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                raw_line = line.strip()
                if not raw_line:
                    continue
                try:
                    row = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(row, dict):
                    continue
                row_slug = normalize_label_slug(str(row.get("true_label", "")))
                if row_slug == target_slug:
                    existing_count += 1
                for key in ("translated_text", "raw_query"):
                    txt = clean_food_text(row.get(key, ""))
                    if txt:
                        used_texts.add(txt)

    if not skip_disk_scan:
        blob_db_path = feedback_dir / DEFAULT_BLOB_DB_FILENAME
        if blob_db_path.is_file():
            seen_hashes.update(list_stored_blob_keys(blob_db_path).values())

        if images_dir.is_dir():
            for img_path in images_dir.iterdir():
                if not img_path.is_file():
                    continue
                try:
                    file_bytes = img_path.read_bytes()
                except OSError:
                    continue
                seen_hashes.add(hashlib.sha1(file_bytes).hexdigest())
                try:
                    with Image.open(io.BytesIO(file_bytes)) as im:
                        im.load()
                        rgb = ImageOps.exif_transpose(im).convert("RGB")
                    seen_hashes.add(_rgb_sha1(rgb))
                    if max(rgb.size) > MAX_THUMB_SIDE:
                        resized = _resize_max_side(rgb)
                        seen_hashes.add(_rgb_sha1(resized))
                        seen_hashes.add(hashlib.sha1(_encode_jpeg_bytes(resized)).hexdigest())
                except Exception:
                    pass

    return existing_count, used_texts, seen_hashes


def _download_candidate_bytes(candidate: Mapping[str, Any], opener=None) -> bytes | None:
    urls: list[str] = []
    for key in ("thumburl", "url"):
        u = str(candidate.get(key) or "").strip()
        if u and u not in urls:
            urls.append(u)

    for url in urls:
        if not is_allowed_image_url(url):
            continue
        try:
            return _open_url(opener, url, timeout=20.0)
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            http.client.HTTPException,
            TimeoutError,
            OSError,
            ValueError,
        ):
            continue
    return None


def _ingest_candidate_list(
    *,
    normalized_slug: str,
    spec: DishSpec,
    candidates: Sequence[Mapping[str, Any]],
    root: Path,
    existing_count: int,
    used_texts: set[str],
    seen_hashes: set[str],
    seen_dhashes: list[int] | None = None,
    max_total_for_class: int | None = None,
    max_add: int | None = None,
    use_ollama: bool = False,
    seed: int = 42,
    opener=None,
    ollama_url: str = "http://localhost:11434",
    ollama_model: str = "gemma4:e4b",
) -> int:
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = root / "feedback.jsonl"
    db_path = root / DEFAULT_DB_FILENAME
    blob_db_path = root / DEFAULT_BLOB_DB_FILENAME
    known_labels = {normalize_label_slug(lbl) for lbl in UPMC_FOOD101_LABELS}
    dhash_list = seen_dhashes if seen_dhashes is not None else []

    filtered_cands: list[tuple[Mapping[str, Any], str, str]] = []
    for cand in candidates:
        title_txt = clean_food_text(str(cand.get("title") or ""))
        desc_txt = clean_food_text(str(cand.get("description") or ""))
        if _is_blocked_candidate(title_txt, desc_txt):
            continue
        filtered_cands.append((cand, title_txt, desc_txt))

    added = 0
    sample_idx = existing_count

    with jsonl_path.open("a", encoding="utf-8") as out_f:
        batch_idx = 0
        while batch_idx < len(filtered_cands):
            rem_total = (max_total_for_class - (existing_count + added)) if max_total_for_class is not None else len(filtered_cands)
            rem_add = (max_add - added) if max_add is not None else len(filtered_cands)
            remaining = min(rem_total, rem_add)
            if remaining <= 0:
                break

            batch_cap = min(_DOWNLOAD_BATCH_SIZE, max(1, remaining))
            batch = filtered_cands[batch_idx : batch_idx + batch_cap]
            batch_idx += len(batch)
            if opener is None and len(batch) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=_DOWNLOAD_MAX_WORKERS) as pool:
                    batch_bytes = list(pool.map(lambda item: _download_candidate_bytes(item[0], opener=None), batch))
            else:
                batch_bytes = [_download_candidate_bytes(item[0], opener=opener) for item in batch]

            for (cand, title_txt, desc_txt), raw_bytes in zip(batch, batch_bytes):
                if max_total_for_class is not None and (existing_count + added) >= max_total_for_class:
                    break
                if max_add is not None and added >= max_add:
                    break

                if not raw_bytes:
                    continue

                raw_sha1 = hashlib.sha1(raw_bytes).hexdigest()
                if raw_sha1 in seen_hashes:
                    continue

                rgb = _normalize_and_resize_rgb(raw_bytes)
                if rgb is None:
                    continue

                dhash = _compute_dhash(rgb)
                if _is_near_duplicate_dhash(dhash, dhash_list):
                    continue

                rgb_sha1 = _rgb_sha1(rgb)
                if rgb_sha1 in seen_hashes:
                    continue

                jpeg_bytes = _encode_jpeg_bytes(rgb)
                jpeg_sha1 = hashlib.sha1(jpeg_bytes).hexdigest()
                compressed_rgb_sha1 = _decode_rgb_sha1(jpeg_bytes)
                if jpeg_sha1 in seen_hashes or (compressed_rgb_sha1 and compressed_rgb_sha1 in seen_hashes):
                    continue

                hash8 = jpeg_sha1[:8]
                filename = f"auto_{normalized_slug}_{hash8}.jpg"
                dest_path = images_dir / filename
                if dest_path.exists():
                    continue

                dest_path.write_bytes(jpeg_bytes)
                seen_hashes.update({raw_sha1, rgb_sha1, jpeg_sha1})
                if compressed_rgb_sha1:
                    seen_hashes.add(compressed_rgb_sha1)
                if dhash not in (0, _DHASH_ALL_ONES):
                    dhash_list.append(dhash)

                companion_labels = parse_companion_labels(
                    cand.get("companion_labels"),
                    primary_label=normalized_slug,
                )
                image_meta = {"title": title_txt, "description": desc_txt}
                description = synthesize_varied_description(
                    spec=spec,
                    image_meta=image_meta,
                    index=sample_idx + abs(int(seed)),
                    used_texts=used_texts,
                    use_ollama=use_ollama,
                    ollama_url=ollama_url,
                    ollama_model=ollama_model,
                )
                if companion_labels:
                    comp_words = ", ".join(c.replace("_", " ") for c in companion_labels)
                    if not any(c.replace("_", " ") in description.lower() for c in companion_labels):
                        augmented_desc = clean_food_text(f"{description} | served with {comp_words}")
                        if augmented_desc and augmented_desc not in used_texts:
                            description = augmented_desc

                used_texts.add(description)
                sample_idx += 1

                all_targets = [s for s in (normalized_slug, *companion_labels) if s]
                is_new_class = any(s not in known_labels for s in all_targets)

                entry = FeedbackEntry(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    run_id="auto_collector",
                    image_rel_path=f"images/{filename}",
                    raw_query=description,
                    translated_text=description,
                    gmu_top1="",
                    gmu_top1_conf=0.0,
                    gmu_top5=[],
                    vision_top1="",
                    text_top1="",
                    gate_text_pct=0.0,
                    is_correct=False,
                    true_label=normalized_slug,
                    is_new_class=is_new_class,
                    notes="auto_collected",
                    companion_labels=companion_labels,
                )
                entry_dict = asdict(entry)
                out_f.write(json.dumps(entry_dict, ensure_ascii=False) + "\n")
                out_f.flush()
                if db_path.is_file():
                    upsert_feedback_record(
                        db_path,
                        entry_dict,
                        image_path=dest_path,
                        image_sha1=jpeg_sha1,
                        image_bytes=len(jpeg_bytes),
                        source="auto_collector",
                        storage_mode="local_pending",
                    )
                    upsert_image_blob(
                        blob_db_path,
                        image_filename=filename,
                        content=jpeg_bytes,
                        image_sha1=jpeg_sha1,
                    )
                added += 1

    return added


def collect_class_samples(
    slug: str,
    spec: DishSpec,
    feedback_dir: Path,
    target_count: int = 55,
    use_ollama: bool = False,
    seed: int = 42,
    opener=None,
    ollama_url: str = "http://localhost:11434",
    ollama_model: str = "gemma4:e4b",
    shared_seen_hashes: set[str] | None = None,
) -> int:
    """Collect, deduplicate, resize (<=384px JPEG), and append FeedbackEntry rows for one dish."""
    normalized_slug = normalize_label_slug(slug)
    root = Path(feedback_dir)
    (root / "images").mkdir(parents=True, exist_ok=True)

    existing_count, used_texts, seen_hashes = _load_existing_state(
        root,
        normalized_slug,
        shared_seen_hashes=shared_seen_hashes,
    )
    if existing_count >= target_count:
        return 0

    needed = target_count - existing_count
    fetch_limit = max(needed * 3, 80)
    seen_dhashes = _load_class_dhashes(root, normalized_slug)

    wm_candidates = fetch_wikimedia_candidates(
        queries=list(spec.search_queries),
        categories=list(spec.categories),
        limit=fetch_limit,
        opener=opener,
    )
    ov_candidates = fetch_openverse_candidates(
        queries=list(spec.search_queries),
        limit=fetch_limit,
        opener=opener,
    )
    fl_candidates = fetch_flickr_public_candidates(
        queries=list(spec.search_queries),
        limit=fetch_limit,
        opener=opener,
    )
    wp_candidates = (
        fetch_wikipedia_page_images(
            queries=list(spec.search_queries),
            limit=fetch_limit,
            opener=opener,
        )
        if target_count >= 100
        else []
    )

    return _ingest_candidate_list(
        normalized_slug=normalized_slug,
        spec=spec,
        candidates=wm_candidates + ov_candidates + fl_candidates + wp_candidates,
        root=root,
        existing_count=existing_count,
        used_texts=used_texts,
        seen_hashes=seen_hashes,
        seen_dhashes=seen_dhashes,
        max_total_for_class=target_count,
        use_ollama=use_ollama,
        seed=seed,
        opener=opener,
        ollama_url=ollama_url,
        ollama_model=ollama_model,
    )


def ingest_external_candidates(
    slug: str,
    candidates: Sequence[Mapping[str, Any]],
    feedback_dir: Path,
    *,
    max_add: int = 30,
    target_count: int | None = None,
    seed: int = 42,
    use_ollama: bool = False,
    opener=None,
    ollama_url: str = "http://localhost:11434",
    ollama_model: str = "gemma4:e4b",
) -> int:
    """Download, filter, deduplicate, and ingest Tavily/browser image candidates into feedback storage."""
    normalized_slug = normalize_label_slug(slug)
    if not normalized_slug or not candidates:
        return 0

    root = Path(feedback_dir)
    (root / "images").mkdir(parents=True, exist_ok=True)
    spec = build_dish_spec_for_slug(normalized_slug)
    existing_count, used_texts, seen_hashes = _load_existing_state(root, normalized_slug)
    if target_count is not None and existing_count >= target_count:
        return 0
    seen_dhashes = _load_class_dhashes(root, normalized_slug)

    return _ingest_candidate_list(
        normalized_slug=normalized_slug,
        spec=spec,
        candidates=candidates,
        root=root,
        existing_count=existing_count,
        used_texts=used_texts,
        seen_hashes=seen_hashes,
        seen_dhashes=seen_dhashes,
        max_total_for_class=target_count,
        max_add=max_add,
        use_ollama=use_ollama,
        seed=seed,
        opener=opener,
        ollama_url=ollama_url,
        ollama_model=ollama_model,
    )


def _parse_classes_arg(raw_classes: list[str] | None) -> list[str]:
    if not raw_classes:
        return list(NEW_DISH_CATALOG.keys())
    selected: list[str] = []
    for token in raw_classes:
        for part in str(token).split(","):
            slug = normalize_label_slug(part)
            if not slug:
                continue
            if slug not in NEW_DISH_CATALOG:
                raise ValueError(f"Unknown dish slug '{part}' (normalized '{slug}'). Valid: {sorted(NEW_DISH_CATALOG)}")
            if slug not in selected:
                selected.append(slug)
    return selected


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Automated Wikimedia + Openverse food feedback collector for 24 regional/expanded dishes."
    )
    parser.add_argument(
        "--feedback-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "real_world_feedback",
        help="Target feedback directory containing feedback.jsonl and images/",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Optional subset of dish slugs to collect (space or comma separated).",
    )
    parser.add_argument(
        "--target-per-class",
        type=int,
        default=55,
        help="Target total samples per class (default: 55).",
    )
    parser.add_argument(
        "--use-ollama",
        action="store_true",
        help="Use local Ollama /api/chat (text-only, think=false) to vary descriptions.",
    )
    parser.add_argument(
        "--ollama-url",
        type=str,
        default="http://localhost:11434",
        help="Base URL for local Ollama daemon.",
    )
    parser.add_argument(
        "--ollama-model",
        type=str,
        default="gemma4:e4b",
        help="Ollama model name for description synthesis.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic template/ingredient variation.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        selected_slugs = _parse_classes_arg(args.classes)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    total_added = 0
    shared_hashes: set[str] = set()
    for slug in selected_slugs:
        spec = NEW_DISH_CATALOG[slug]
        added = collect_class_samples(
            slug=slug,
            spec=spec,
            feedback_dir=args.feedback_dir,
            target_count=int(args.target_per_class),
            use_ollama=bool(args.use_ollama),
            seed=int(args.seed),
            ollama_url=str(args.ollama_url),
            ollama_model=str(args.ollama_model),
            shared_seen_hashes=shared_hashes,
        )
        total_added += added
        print(f"[{slug}] +{added} samples -> {args.feedback_dir}", flush=True)

    print(f"Completed collection across {len(selected_slugs)} classes: +{total_added} new samples.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

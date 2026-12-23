from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from src.labels import normalize_label_slug


@dataclass(frozen=True)
class DisambiguationOption:
    """Single clickable clarification choice for a confusable pair."""

    slug: str
    button_label_es: str
    short_cue_es: str
    prompt_en: str
    gemma_check_es: str


@dataclass(frozen=True)
class ConfusablePair:
    """Definition of two visually/conceptually confusable dish classes."""

    pair_id: str
    classes: tuple[str, str]
    title_es: str
    question_es: str
    options: tuple[DisambiguationOption, DisambiguationOption]
    high_visual_overlap: bool = False


@dataclass(frozen=True)
class AmbiguityReport:
    """Structured ambiguity analysis over GMU fusion and unimodal top predictions."""

    top1_label: str
    top1_prob: float
    top2_label: str
    top2_prob: float
    margin: float
    is_low_confidence: bool
    is_close_margin: bool
    modality_conflict: bool
    matched_pair: ConfusablePair | None


CONFUSABLE_PAIRS: tuple[ConfusablePair, ...] = (
    ConfusablePair(
        pair_id="hot_dog_vs_completo",
        classes=("hot_dog", "completo"),
        title_es="Hot Dog clásico vs. Completo chileno",
        question_es="¿Tiene palta molida, tomate picado y abundante mayo encima (estilo chileno)?",
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="hot_dog",
                button_label_es="🌭 Hot Dog clásico (mostaza / kétchup)",
                short_cue_es="pancho clásico con mostaza, kétchup o relish, sin palta molida.",
                prompt_en=(
                    "classic American hot dog frankfurter sausage in split bun with yellow mustard "
                    "ketchup and relish"
                ),
                gemma_check_es=(
                    "`hot_dog`: salchicha en pan largo con mostaza, kétchup o cebolla, "
                    "SIN palta molida ni capa abundante de tomate picado y mayonesa."
                ),
            ),
            DisambiguationOption(
                slug="completo",
                button_label_es="🥑 Completo chileno (palta, tomate y mayo)",
                short_cue_es="vienesa en pan largo cubierta con palta verde molida, tomate picado y abundante mayo.",
                prompt_en=(
                    "completo chileno italiano hot dog piled high with mashed palta avocado, "
                    "diced fresh tomato, and thick mayonnaise"
                ),
                gemma_check_es=(
                    "`completo`: CON palta verde molida, tomate picado y abundante mayonesa "
                    "estilo italiano o chucrut sobre la salchicha."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="french_fries_vs_poutine",
        classes=("french_fries", "poutine"),
        title_es="Papas fritas vs. Poutine",
        question_es="¿Las papas están secas/saladas o cubiertas con salsa gravy marrón y queso en cuajada?",
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="french_fries",
                button_label_es="🍟 Papas fritas solas (sin gravy ni queso)",
                short_cue_es="papas doradas y secas con sal o dip aparte, sin salsa marrón espesa encima.",
                prompt_en="plain crispy salted french fries potato sticks served dry with sea salt",
                gemma_check_es=(
                    "`french_fries`: bastones de papa dorados y secos con sal (o kétchup/mayo aparte), "
                    "SIN salsa gravy marrón ni trozos de queso blanco."
                ),
            ),
            DisambiguationOption(
                slug="poutine",
                button_label_es="🧀 Poutine (salsa gravy marrón + queso)",
                short_cue_es="papas bañadas en salsa gravy marrón caliente y queso blanco en cuajada (cheese curds).",
                prompt_en=(
                    "Canadian poutine french fries smothered in hot dark brown beef gravy "
                    "and melting white cheddar cheese curds"
                ),
                gemma_check_es=(
                    "`poutine`: papas CON salsa gravy marrón oscura espesa y trozos de queso blanco "
                    "(cheese curds) derritiéndose por encima."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="french_fries_vs_fish_and_chips",
        classes=("french_fries", "fish_and_chips"),
        title_es="Papas fritas solas vs. Fish and Chips",
        question_es="¿Hay un filete grande de pescado rebozado junto a las papas fritas?",
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="french_fries",
                button_label_es="🍟 Solo papas fritas (sin pescado)",
                short_cue_es="únicamente papas fritas sin filete de pescado rebozado en el plato.",
                prompt_en="plain crispy salted french fries potato sticks served dry in basket",
                gemma_check_es=(
                    "`french_fries`: únicamente papas fritas en el plato, SIN filete de pescado rebozado."
                ),
            ),
            DisambiguationOption(
                slug="fish_and_chips",
                button_label_es="🐟 Fish and Chips (con filete rebozado)",
                short_cue_es="acompañado de un filete grande de pescado frito rebozado y salsa tártara o limón.",
                prompt_en=(
                    "fish and chips crispy battered fried white fish fillet served beside "
                    "french fries and tartar sauce"
                ),
                gemma_check_es=(
                    "`fish_and_chips`: incluye un filete visible de pescado blanco rebozado y frito "
                    "junto a las papas."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="milanesa_vs_milanesa_napolitana",
        classes=("milanesa", "milanesa_napolitana"),
        title_es="Milanesa clásica vs. Milanesa a la napolitana",
        question_es="¿La milanesa tiene salsa de tomate, jamón y queso mozzarella derretido arriba?",
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="milanesa",
                button_label_es="🥩 Milanesa clásica (sin salsa ni queso)",
                short_cue_es=(
                    "filete fino de carne vacuna o pollo pasado por huevo con ajo y perejil y pan rallado, "
                    "frito o al horno, con la costra dorada y crujiente completamente a la vista, "
                    "servido con limón y guarnición aparte, sin salsa roja ni queso fundido."
                ),
                prompt_en=(
                    "plain crispy breaded beef or chicken milanesa cutlet coated in breadcrumbs, egg, "
                    "garlic and parsley, served golden with lemon wedge"
                ),
                gemma_check_es=(
                    "`milanesa`: filete fino de carne o pollo empanado con huevo, ajo, perejil y pan rallado "
                    "(dorado y crujiente a la vista), servido con limón y guarnición aparte, SIN salsa de "
                    "tomate roja ni queso mozzarella gratinado encima."
                ),
            ),
            DisambiguationOption(
                slug="milanesa_napolitana",
                button_label_es="🍕 Milanesa napolitana (tomate, jamón y mozzarella)",
                short_cue_es=(
                    "milanesa clásica cubierta al estilo pizza con salsa de tomate roja, fetas de jamón cocido, "
                    "queso mozzarella o cremoso gratinado al horno y orégano."
                ),
                prompt_en=(
                    "milanesa a la napolitana breaded beef or chicken cutlet topped pizza-style with red "
                    "tomato sauce, sliced cooked ham, melted mozzarella cheese and dried oregano"
                ),
                gemma_check_es=(
                    "`milanesa_napolitana`: empanado cubierto CON salsa de tomate roja, fetas de jamón "
                    "cocido, queso mozzarella o cremoso gratinado y orégano encima."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="chorizo_vs_choripan",
        classes=("chorizo", "choripan"),
        title_es="Chorizo solo vs. Choripán",
        question_es="¿El chorizo está servido en un pan crujiente tipo baguette o solo en plato/parrilla?",
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="chorizo",
                button_label_es="🔥 Chorizo solo (en plato o parrilla)",
                short_cue_es="chorizo asado o curado servido sin pan alrededor.",
                prompt_en="grilled chorizo pork sausage links served on wooden board or parrilla plate",
                gemma_check_es=(
                    "`chorizo`: embutido servido suelto en plato, tabla o parrilla, SIN pan de sándwich."
                ),
            ),
            DisambiguationOption(
                slug="choripan",
                button_label_es="🥖 Choripán (en pan con chimichurri)",
                short_cue_es="sándwich de chorizo abierto tipo mariposa dentro de pan francés/marraqueta con chimichurri.",
                prompt_en=(
                    "choripan street sandwich grilled butterflied chorizo sausage tucked inside "
                    "crusty baguette bread roll with chimichurri"
                ),
                gemma_check_es=(
                    "`choripan`: chorizo colocado DENTRO de un pan crujiente abierto con chimichurri o criolla."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="spaghetti_bolognese_vs_carbonara",
        classes=("spaghetti_bolognese", "spaghetti_carbonara"),
        title_es="Spaghetti Bolognese vs. Carbonara",
        question_es="¿La pasta tiene salsa roja de tomate con carne o salsa cremosa clara con panceta y pimienta?",
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="spaghetti_bolognese",
                button_label_es="🍅 Spaghetti Bolognese (salsa roja con carne)",
                short_cue_es="salsa roja de tomate con carne picada ragú.",
                prompt_en="spaghetti bolognese pasta with rich red tomato minced beef meat sauce",
                gemma_check_es=(
                    "`spaghetti_bolognese`: salsa ROJA de tomate con carne picada visible."
                ),
            ),
            DisambiguationOption(
                slug="spaghetti_carbonara",
                button_label_es="🥓 Spaghetti Carbonara (cremosa de huevo, queso y panceta)",
                short_cue_es="salsa cremosa amarilla/blanca con huevo, queso pecorino, pimienta negra y guanciale.",
                prompt_en=(
                    "spaghetti carbonara pasta in creamy egg yolk pecorino cheese black pepper "
                    "and crispy guanciale pancetta sauce"
                ),
                gemma_check_es=(
                    "`spaghetti_carbonara`: salsa CREMOSA pálida/amarillenta con panceta y pimienta negra, SIN tomate."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="milanesa_vs_fish_and_chips",
        classes=("milanesa", "fish_and_chips"),
        title_es="Milanesa vs. Fish and Chips",
        question_es=(
            "¿Es un filete fino de carne/pollo empanado en pan rallado (Milanesa) "
            "o pescado blanco en rebozado grueso estilo pub (Fish & Chips)?"
        ),
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="milanesa",
                button_label_es="🥩 Milanesa (carne o pollo en pan rallado fino)",
                short_cue_es=(
                    "filete fino y plano de carne vacuna o pollo en pan rallado seco y fino, "
                    "servido con limón (aunque lleve papas fritas al costado), sin pescado blanco ni salsa tártara."
                ),
                prompt_en=(
                    "milanesa breaded beef or chicken cutlet coated in fine dry breadcrumbs "
                    "pan rallado, egg, garlic, parsley and lemon wedge, thin flat golden Argentine meat fillet"
                ),
                gemma_check_es=(
                    "`milanesa`: filete fino y plano de carne vacuna o pollo empanado en pan rallado "
                    "seco y fino (textura arenosa uniforme), servido con limón y guarnición aparte "
                    "(incluso papas fritas), SIN pescado blanco escamoso ni salsa tártara."
                ),
            ),
            DisambiguationOption(
                slug="fish_and_chips",
                button_label_es="🐟 Fish and Chips (pescado blanco rebozado + tártara)",
                short_cue_es=(
                    "filete grueso de pescado blanco escamoso con rebozado inflado de cerveza (beer batter), "
                    "papas gruesas y salsa tártara o arvejas."
                ),
                prompt_en=(
                    "British fish and chips thick puffy beer-battered flaky white cod or haddock "
                    "fish fillet deep-fried with thick potato chips, tartar sauce and mushy peas"
                ),
                gemma_check_es=(
                    "`fish_and_chips`: filete grueso de pescado blanco escamoso (bacalao/merluza) "
                    "envuelto en rebozado inflado y liso (beer batter), con papas gruesas y habitualmente "
                    "salsa tártara, vinagre de malta o arvejas."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="tortilla_de_patatas_vs_omelette",
        classes=("tortilla_de_patatas", "omelette"),
        title_es="Tortilla de papas vs. Omelette",
        question_es=(
            "¿Es una torta redonda y gruesa repleta de rodajas de papa (Tortilla española) "
            "o huevo fino doblado al medio con queso/jamón (Omelette)?"
        ),
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="tortilla_de_patatas",
                button_label_es="🥔 Tortilla de papas (gruesa con rodajas de papa)",
                short_cue_es=(
                    "torta española gruesa y cuajada en sartén llena de láminas de papa y cebolla, cortada en cuñas."
                ),
                prompt_en=(
                    "Spanish tortilla de patatas thick round pan-set potato and onion egg cake "
                    "with visible sliced potatoes, cut in tall wedges"
                ),
                gemma_check_es=(
                    "`tortilla_de_patatas`: torta gruesa y compacta llena de láminas de papa y cebolla "
                    "en su interior (a menudo servida en porciones triangulares)."
                ),
            ),
            DisambiguationOption(
                slug="omelette",
                button_label_es="🍳 Omelette (huevo fino doblado)",
                short_cue_es=(
                    "lámina fina de huevo batido doblada en media luna alrededor de queso, jamón o champiñones."
                ),
                prompt_en=(
                    "classic thin folded French or American egg omelette filled with melted cheese, "
                    "ham, herbs or mushrooms"
                ),
                gemma_check_es=(
                    "`omelette`: tortilla fina de huevo doblada sobre rellenos como queso o jamón, "
                    "SIN capas gruesas de rodajas de papa."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="croquetas_vs_falafel",
        classes=("croquetas", "falafel"),
        title_es="Croquetas vs. Falafel",
        question_es=(
            "¿Tienen empanado de pan rallado con interior cremoso de bechamel (Croquetas) "
            "o son bolitas de garbanzo con hierbas verdes (Falafel)?"
        ),
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="croquetas",
                button_label_es="🥖 Croquetas (rebozado en pan rallado + bechamel)",
                short_cue_es=(
                    "cilindros u óvalos rebozados en pan rallado fino dorado con centro cremoso claro de bechamel."
                ),
                prompt_en=(
                    "Spanish breaded croquetas coated in crisp fine breadcrumbs with creamy "
                    "bechamel ham or chicken filling inside"
                ),
                gemma_check_es=(
                    "`croquetas`: piezas doradas cubiertas de pan rallado con centro cremoso blanco "
                    "de bechamel y jamón o pollo."
                ),
            ),
            DisambiguationOption(
                slug="falafel",
                button_label_es="🧆 Falafel (garbanzo especiado verdoso por dentro)",
                short_cue_es=(
                    "bolitas o medallones oscuros fritos de garbanzo con interior verde de perejil y cilantro, "
                    "servidos con pita, hummus o tahini."
                ),
                prompt_en=(
                    "Middle Eastern deep-fried chickpea herb falafel balls with bright green "
                    "parsley cilantro crumb interior served with tahini or pita"
                ),
                gemma_check_es=(
                    "`falafel`: bolitas de garbanzo fritas sin pan rallado fino, de corteza rugosa "
                    "oscura e interior verdoso de hierbas."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="empanadas_vs_samosa",
        classes=("empanadas", "samosa"),
        title_es="Empanadas vs. Samosa",
        question_es=(
            "¿Tiene forma de media luna con repulgue en el borde (Empanada) "
            "o triángulo frito con papa especiada y curry (Samosa)?"
        ),
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="empanadas",
                button_label_es="🥟 Empanadas (media luna con repulgue)",
                short_cue_es=(
                    "empanadillas sudamericanas/españolas en media luna con borde trenzado (repulgue), "
                    "horneadas o fritas."
                ),
                prompt_en=(
                    "Argentine baked or fried half-moon crescent empanadas with braided repulgue "
                    "crimped edge stuffed with seasoned beef chicken or cheese"
                ),
                gemma_check_es=(
                    "`empanadas`: masa en forma de media luna cerrada con repulgue trenzado o "
                    "marcado con tenedor."
                ),
            ),
            DisambiguationOption(
                slug="samosa",
                button_label_es="🔺 Samosa (triángulo crujiente con chutney)",
                short_cue_es=(
                    "triángulos o conos fritos con masa ampollada rellenos de papa con arvejas y curry, "
                    "acompañados de chutney verde o tamarindo."
                ),
                prompt_en=(
                    "crispy Indian triangular pastry samosa stuffed with spiced potato and green peas "
                    "served with mint and tamarind chutney"
                ),
                gemma_check_es=(
                    "`samosa`: pastelillo triangular o piramidal de masa frita burbujeante con "
                    "relleno indio especiado y chutneys."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="alfajores_vs_macarons",
        classes=("alfajores", "macarons"),
        title_es="Alfajores vs. Macarons",
        question_es=(
            "¿Son tapitas de maicena/manteca con dulce de leche y coco o baño de chocolate (Alfajores) "
            "o merengue de almendras liso con pie rizado y colores pastel (Macarons)?"
        ),
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="alfajores",
                button_label_es="🧉 Alfajores (maicena/chocolate + dulce de leche)",
                short_cue_es=(
                    "tapas secas o bañadas en chocolate rellenas con capa gruesa de dulce de leche marrón y bordes con coco rallado."
                ),
                prompt_en=(
                    "Argentine alfajores cornstarch shortbread cookie sandwich filled thickly with caramel dulce de leche "
                    "and shredded coconut or dark chocolate coating"
                ),
                gemma_check_es=(
                    "`alfajores`: masa quebrada mate o bañada en chocolate con abundante dulce de leche marrón y coco rallado en el borde."
                ),
            ),
            DisambiguationOption(
                slug="macarons",
                button_label_es="🍬 Macarons (almendra brillante + colores pastel)",
                short_cue_es=(
                    "cúpulas francesas lisas y brillantes de merengue de almendras con base rizada (pie) y relleno fino de ganache o buttercream."
                ),
                prompt_en=(
                    "French pastel meringue macarons almond flour shells with ruffled feet and buttercream ganache filling"
                ),
                gemma_check_es=(
                    "`macarons`: cáscaras lisas y brillantes de merengue en colores vivos o pastel con volado/pie en la base."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="coxinha_vs_croquetas",
        classes=("coxinha", "croquetas"),
        title_es="Coxinha brasileña vs. Croquetas españolas",
        question_es=(
            "¿Tienen forma de lágrima/gota en punta con pollo desmenuzado y masa de caldo (Coxinha) "
            "o cilindros ovalados uniformes con interior blanco cremoso de bechamel (Croquetas)?"
        ),
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="coxinha",
                button_label_es="💧 Coxinha (forma de gota con pollo deshebrado)",
                short_cue_es=(
                    "bocado brasileño cónico en punta (gota/muslito) con masa gruesa de caldo rellena de pollo desmenuzado y catupiry."
                ),
                prompt_en=(
                    "Brazilian teardrop pear-shaped fried coxinha street snack stuffed with shredded chicken and catupiry cream cheese"
                ),
                gemma_check_es=(
                    "`coxinha`: pieza cónica terminada en punta (forma de gota) con masa cocida espesa alrededor de pollo deshebrado."
                ),
            ),
            DisambiguationOption(
                slug="croquetas",
                button_label_es="🥖 Croquetas (cilindro uniforme con bechamel)",
                short_cue_es=(
                    "cilindros u óvalos parejos cubiertos de pan rallado crujiente y centro muy fluido de salsa bechamel con jamón."
                ),
                prompt_en=(
                    "Spanish uniform cylindrical breaded tapas croquetas with creamy white ham bechamel center"
                ),
                gemma_check_es=(
                    "`croquetas`: cilindros u óvalos uniformes de extremos redondeados rellenos de bechamel blanca cremosa."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="shepherd_s_pie_vs_lasagna",
        classes=("shepherd_s_pie", "lasagna"),
        title_es="Pastel de papa (Shepherd's pie) vs. Lasaña",
        question_es=(
            "¿Tiene cobertura de puré de papas dorado al horno sobre carne picada (Pastel de papa) "
            "o láminas planas de pasta intercaladas con salsa roja y mozzarella (Lasaña)?"
        ),
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="shepherd_s_pie",
                button_label_es="🥔 Pastel de papa / Shepherd's pie (puré arriba)",
                short_cue_es=(
                    "fuente horneada cubierta por una capa gruesa y surcada de puré de papa dorado sobre relleno de carne y verduras, sin pasta."
                ),
                prompt_en=(
                    "shepherd's pie baked meat casserole crowned with fork-ridged golden mashed potato crust over minced beef and peas"
                ),
                gemma_check_es=(
                    "`shepherd_s_pie`: cobertura gruesa de puré de papa con surcos dorados encima de carne picada, SIN láminas de pasta."
                ),
            ),
            DisambiguationOption(
                slug="lasagna",
                button_label_es="🍝 Lasaña (láminas de pasta + tomate + mozzarella)",
                short_cue_es=(
                    "porción cuadrada con capas visibles horizontales de masa de pasta, salsa roja de tomate, ricotta y queso mozzarella gratinado."
                ),
                prompt_en=(
                    "Italian baked lasagna layered flat pasta sheets alternating with red tomato meat ragu, ricotta and melted mozzarella"
                ),
                gemma_check_es=(
                    "`lasagna`: capas horizontales visibles de láminas de pasta alternadas con salsa roja de tomate y queso gratinado."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="locro_vs_cazuela",
        classes=("locro", "cazuela"),
        title_es="Locro argentino vs. Cazuela chilena",
        question_es=(
            "¿Es un guiso espeso y cremoso amarillo de maíz blanco y zapallo pisado (Locro) "
            "o un caldo transparente con trozos grandes enteros de carne, choclo y papa (Cazuela)?"
        ),
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="locro",
                button_label_es="🌽 Locro (guiso espeso amarillo de maíz y zapallo)",
                short_cue_es=(
                    "guiso denso y cremoso amarillo-naranja de maíz blanco pisado, porotos, zapallo deshecho, chorizo y salsita roja picante arriba."
                ),
                prompt_en=(
                    "thick creamy yellow Argentine locro criollo stew of hominy white corn, melted squash, beans, pork, chorizo and red paprika sauce"
                ),
                gemma_check_es=(
                    "`locro`: caldo muy espeso y cremoso amarillo de zapallo deshecho y granos de maíz blanco con salsita roja picante encima."
                ),
            ),
            DisambiguationOption(
                slug="cazuela",
                button_label_es="🥣 Cazuela chilena (caldo claro con trozos grandes enteros)",
                short_cue_es=(
                    "caldo líquido y liviano transparente con presa de carne con hueso, papa entera, trozo grande de zapallo y rodaja de choclo entero."
                ),
                prompt_en=(
                    "Chilean cazuela clear light broth soup with whole bone-in beef or chicken piece, intact boiled potato, large pumpkin chunk and corn cob wheel"
                ),
                gemma_check_es=(
                    "`cazuela`: caldo ligero y transparente donde flotan separados presa de carne, papa entera, bloque de zapallo y rodaja de choclo."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="pulpo_a_la_gallega_vs_fried_calamari",
        classes=("pulpo_a_la_gallega", "fried_calamari"),
        title_es="Pulpo a la gallega vs. Rabas / Calamares fritos",
        question_es=(
            "¿Son medallones de pulpo hervido sin rebozar sobre tabla de madera con pimentón rojo y aceite (Pulpo a la gallega) "
            "o aros de calamar rebozados y fritos crujientes (Rabas)?"
        ),
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="pulpo_a_la_gallega",
                button_label_es="🐙 Pulpo a la gallega (hervido sin rebozar + pimentón)",
                short_cue_es=(
                    "rodajas tiernas de tentáculo de pulpo morado/blanco hervido sobre cachelos de papa en tabla de madera, con pimentón rojo y aceite de oliva."
                ),
                prompt_en=(
                    "pulpo a la gallega boiled Spanish octopus tentacle medallions sliced with olive oil, red smoked paprika and potatoes on wooden board"
                ),
                gemma_check_es=(
                    "`pulpo_a_la_gallega`: rodajas de pulpo hervido con ventosas visibles, espolvoreadas de pimentón rojo sobre tabla de madera, SIN rebozado frito."
                ),
            ),
            DisambiguationOption(
                slug="fried_calamari",
                button_label_es="🦑 Rabas / Calamares fritos (aros rebozados)",
                short_cue_es=(
                    "aros y tentáculos cubiertos de harina/rebozado fritos dorados y crujientes con limón y salsa marinara."
                ),
                prompt_en=(
                    "crispy deep-fried battered calamari squid rings golden brown served with lemon wedges and marinara sauce"
                ),
                gemma_check_es=(
                    "`fried_calamari`: aros crujientes recubiertos de masa/harina frita dorada, servidos sin cama de pimentón ni papas hervidas en tabla."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="pao_de_queijo_vs_beignets",
        classes=("pao_de_queijo", "beignets"),
        title_es="Pão de queijo vs. Beignets",
        question_es=(
            "¿Son bollitos redondos horneados con motitas doradas de queso y tapioca (Pão de queijo) "
            "o masas cuadradas fritas sepultadas bajo azúcar impalpable blanco (Beignets)?"
        ),
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="pao_de_queijo",
                button_label_es="🧀 Pão de queijo (bollitos de queso horneados)",
                short_cue_es=(
                    "esferas doradas horneadas con corteza ligeramente agrietada y manchas tostadas de queso, sin azúcar blanco."
                ),
                prompt_en=(
                    "Brazilian baked round pao de queijo cheese bread spheres with blistered golden cheesy crust"
                ),
                gemma_check_es=(
                    "`pao_de_queijo`: bollitos esféricos horneados de queso sin nada de azúcar impalpable."
                ),
            ),
            DisambiguationOption(
                slug="beignets",
                button_label_es="🍩 Beignets (fritos cuadrados con azúcar impalpable)",
                short_cue_es=(
                    "almohadillas o cuadrados de masa frita dorada cubiertos por una gruesa capa de azúcar impalpable blanco."
                ),
                prompt_en=(
                    "New Orleans square fried yeast dough beignets buried under thick white powdered sugar"
                ),
                gemma_check_es=(
                    "`beignets`: cuadrados fritos e inflados cubiertos de abundante azúcar impalpable blanco."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="ramen_vs_pho",
        classes=("ramen", "pho"),
        title_es="Ramen japonés vs. Sopa Pho vietnamita",
        question_es=(
            "¿Tiene fideos amarillos ondulados de trigo, caldo cremoso o de soja y huevo marinado (Ramen) "
            "o fideos blancos planos de arroz en caldo claro aromático con albahaca, brotes de soja y lima (Pho)?"
        ),
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="ramen",
                button_label_es="🍜 Ramen (fideos amarillos de trigo + huevo + chashu)",
                short_cue_es=(
                    "fideos amarillentos elásticos de trigo, caldo denso (tonkotsu/miso/shoyu), huevo soft ajitama, alga nori y panceta chashu."
                ),
                prompt_en=(
                    "Japanese ramen soup with wavy yellow alkaline wheat noodles, rich pork miso broth, halved soft-boiled ajitama egg, nori and chashu belly"
                ),
                gemma_check_es=(
                    "`ramen`: fideos amarillos de trigo (frecuentemente ondulados), caldo opaco/oscuro y huevo partido con nori o panceta gruesa."
                ),
            ),
            DisambiguationOption(
                slug="pho",
                button_label_es="🌿 Sopa Pho (fideos blancos de arroz + caldo claro + hierbas)",
                short_cue_es=(
                    "fideos blancos planos y traslúcidos de arroz en caldo transparente especiado, con brotes de soja crudos, albahaca tailandesa y lima."
                ),
                prompt_en=(
                    "Vietnamese pho clear aromatic star-anise beef broth over flat white translucent rice noodles with raw bean sprouts, Thai basil, cilantro and lime"
                ),
                gemma_check_es=(
                    "`pho`: caldo muy claro y transparente con cintas blancas planas de arroz, carne fina y plato fresco de brotes, lima y albahaca."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="sushi_vs_sashimi",
        classes=("sushi", "sashimi"),
        title_es="Sushi vs. Sashimi",
        question_es=(
            "¿Las piezas incluyen arroz avinagrado en rollos o bases nigiri (Sushi) "
            "o son únicamente láminas puras de pescado crudo sin arroz (Sashimi)?"
        ),
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="sushi",
                button_label_es="🍣 Sushi (CON arroz en rolls o nigiri)",
                short_cue_es=(
                    "piezas armadas sobre colchón de arroz blanco avinagrado (nigiri) o enrolladas con alga nori (maki/uramaki)."
                ),
                prompt_en=(
                    "Japanese sushi maki rolls and hand-pressed nigiri featuring vinegared white rice with nori seaweed and raw salmon or tuna"
                ),
                gemma_check_es=(
                    "`sushi`: presencia visible de arroz blanco avinagrado debajo del pescado o enrollado en maki."
                ),
            ),
            DisambiguationOption(
                slug="sashimi",
                button_label_es="🐟 Sashimi (solo láminas de pescado crudo SIN arroz)",
                short_cue_es=(
                    "cortes gruesos y limpios de salmón o atún crudo presentados sobre hielo o rábano daikon rallado, sin arroz."
                ),
                prompt_en=(
                    "Japanese sashimi plain raw sliced salmon and tuna fillets arranged neatly over shredded white daikon radish with wasabi"
                ),
                gemma_check_es=(
                    "`sashimi`: láminas puras de pescado crudo servidas sobre daikon o shiso, COMPLETAMENTE SIN arroz."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="pancakes_vs_waffles",
        classes=("pancakes", "waffles"),
        title_es="Panqueques (Pancakes) vs. Waffles",
        question_es=(
            "¿Son discos lisos apilados hechos en sartén/plancha (Pancakes) "
            "o masa crujiente moldeada con huecos cuadrados en rejilla profunda (Waffles)?"
        ),
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="pancakes",
                button_label_es="🥞 Panqueques / Pancakes (discos lisos apilados)",
                short_cue_es=(
                    "torre de tortitas redondas de superficie lisa dorada en plancha, sin cuadrícula profunda."
                ),
                prompt_en=(
                    "tall stack of smooth flat round griddle buttermilk pancakes topped with melting butter and maple syrup"
                ),
                gemma_check_es=(
                    "`pancakes`: tortitas redondas de superficie plana y lisa apiladas una sobre otra."
                ),
            ),
            DisambiguationOption(
                slug="waffles",
                button_label_es="🧇 Waffles (cuadrícula / rejilla profunda)",
                short_cue_es=(
                    "masas horneadas en wafflera con patrón característico de profundos bolsillos cuadrados."
                ),
                prompt_en=(
                    "crisp golden Belgian waffles featuring deep square honeycomb grid pockets with berries and whipped cream"
                ),
                gemma_check_es=(
                    "`waffles`: patrón geométrico inconfundible de celdas o huecos cuadrados profundos hechos en wafflera."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="gyoza_vs_dumplings",
        classes=("gyoza", "dumplings"),
        title_es="Gyozas selladas vs. Dumplings al vapor",
        question_es=(
            "¿Son empanadillas en media luna con base plana tostada y crujiente en sartén (Gyozas) "
            "o bolitas/saquitos fruncidos blandos cocidos al vapor o hervidos (Dumplings)?"
        ),
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="gyoza",
                button_label_es="🥟 Gyozas (base plana dorada/crujiente al sartén)",
                short_cue_es=(
                    "media lunas delgadas selladas a la plancha con una costra encaje dorada y crocante en su cara inferior."
                ),
                prompt_en=(
                    "Japanese pan-seared gyoza potstickers with crispy lacy browned flat bottoms and thin crescent pleats"
                ),
                gemma_check_es=(
                    "`gyoza`: empanadillas en media luna fina con clara base tostada/dorada crujiente hecha en sartén."
                ),
            ),
            DisambiguationOption(
                slug="dumplings",
                button_label_es="🥡 Dumplings (blandos al vapor / hervidos en canasta)",
                short_cue_es=(
                    "piezas translúcidas o gruesas cocidas completamente al vapor o en agua (sin base quemada crujiente), en vaporera de bambú."
                ),
                prompt_en=(
                    "soft Chinese steamed or boiled dumplings xiaolongbao dim sum served moist in bamboo steamer basket"
                ),
                gemma_check_es=(
                    "`dumplings`: masa pareja blanda o translúcida cocida totalmente al vapor/hervida, sin cara inferior tostada."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="guiso_de_lentejas_vs_guiso_de_mondongo",
        classes=("guiso_de_lentejas", "guiso_de_mondongo"),
        title_es="Guiso de lentejas vs. Guiso de mondongo",
        question_es="¿Predominan pequeños discos marrones de lentejas o trozos blancos esponjosos de mondongo/callos con garbanzos?",
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="guiso_de_lentejas",
                button_label_es="🍲 Guiso de lentejas (lentejas marrones y chorizo/panceta)",
                short_cue_es="cazuela de lentejas pequeñas oscuras con chorizo colorado, panceta, zanahoria y papa en salsa de tomate.",
                prompt_en=(
                    "Argentine lentil stew guiso de lentejas rich brown lentils with chorizo colorado sausage bacon potato carrots tomato broth"
                ),
                gemma_check_es=(
                    "`guiso_de_lentejas`: abundantes lentejas marrones pequeñas visibles junto con rodajas de chorizo, cubos de papa y panceta."
                ),
            ),
            DisambiguationOption(
                slug="guiso_de_mondongo",
                button_label_es="🍲 Guiso de mondongo (callos blancos en panal y garbanzos)",
                short_cue_es="estofado rojizo con tiras o cubos blancos texturizados de mondongo/callos y garbanzos redondos grandes.",
                prompt_en=(
                    "Argentine beef tripe stew guiso de mondongo callos a la madrileña honeycomb white tripe chickpeas tomato chorizo paprika stew"
                ),
                gemma_check_es=(
                    "`guiso_de_mondongo`: trozos claros de mondongo con textura de panal/toalla, garbanzos redondos beige y salsa roja espesa."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="guiso_de_lentejas_vs_locro",
        classes=("guiso_de_lentejas", "locro"),
        title_es="Guiso de lentejas vs. Locro criollo",
        question_es="¿Es un guiso oscuro/rojizo de lentejas o una crema espesa amarillo-naranja de maíz blanco y zapallo?",
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="guiso_de_lentejas",
                button_label_es="🟤 Guiso de lentejas (lentejas y salsa de tomate)",
                short_cue_es="lentejas pequeñas enteras en caldo o estofado marrón-rojizo con chorizo y papa.",
                prompt_en=(
                    "guiso de lentejas hearty lentil stew brown lentils sausage chorizo diced potato tomato paprika stew"
                ),
                gemma_check_es=(
                    "`guiso_de_lentejas`: granos pequeños planos de lentejas marrones en salsa marrón/roja."
                ),
            ),
            DisambiguationOption(
                slug="locro",
                button_label_es="🌽 Locro criollo (maíz blanco, zapallo amarillo y porotos)",
                short_cue_es="base espesa dorada/amarilla de zapallo deshecho y granos grandes de maíz blanco hominy.",
                prompt_en=(
                    "locro argentino criollo thick golden squash pumpkin hominy white corn white beans pork stew red paprika oil"
                ),
                gemma_check_es=(
                    "`locro`: base cremosa amarillo-anaranjada de zapallo y granos gruesos de maíz blanco pisado."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="guiso_de_fideos_vs_guiso_de_lentejas",
        classes=("guiso_de_fideos", "guiso_de_lentejas"),
        title_es="Guiso de fideos vs. Guiso de lentejas",
        question_es="¿El guiso está hecho principalmente de fideos cortos/pasta guisera o de lentejas?",
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="guiso_de_fideos",
                button_label_es="🍝 Guiso de fideos (fideos moñito/codito/mostachol en tuco)",
                short_cue_es="fideos cortos de trigo cocidos directamente en salsa roja espesa con cubos de carne y papa.",
                prompt_en=(
                    "Argentine pasta stew guiso de fideos moñito elbow macaroni short pasta cooked in red tomato beef potato broth"
                ),
                gemma_check_es=(
                    "`guiso_de_fideos`: fideos cortos (coditos, tirabuzones, moñitos, mostacholes) inmersos en salsa roja espesa con carne."
                ),
            ),
            DisambiguationOption(
                slug="guiso_de_lentejas",
                button_label_es="🟤 Guiso de lentejas (legumbres marrones, sin pasta)",
                short_cue_es="cazuela de lentejas pequeñas con chorizo colorado, panceta y papa, sin fideos.",
                prompt_en=(
                    "Argentine lentil stew guiso de lentejas lentils sausage bacon potato carrots in thick tomato broth"
                ),
                gemma_check_es=(
                    "`guiso_de_lentejas`: lentejas pequeñas marrones visibles y embutidos, sin pasta ni fideos."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="guiso_de_mondongo_vs_locro",
        classes=("guiso_de_mondongo", "locro"),
        title_es="Guiso de mondongo vs. Locro criollo",
        question_es="¿Lleva mondongo/callos en salsa roja con garbanzos o maíz blanco con zapallo espeso amarillo?",
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="guiso_de_mondongo",
                button_label_es="🍲 Guiso de mondongo (callos y garbanzos en salsa roja)",
                short_cue_es="estofado rojizo de mondongo tierno con textura alveolar, garbanzos y chorizo colorado.",
                prompt_en=(
                    "guiso de mondongo beef tripe stew chickpeas chorizo red tomato paprika sauce"
                ),
                gemma_check_es=(
                    "`guiso_de_mondongo`: trozos claros de mondongo/callos con garbanzos en caldo o salsa roja."
                ),
            ),
            DisambiguationOption(
                slug="locro",
                button_label_es="🌽 Locro criollo (maíz blanco y zapallo amarillo)",
                short_cue_es="guiso espeso amarillo-dorado de maíz blanco hominy y calabaza deshecha.",
                prompt_en=(
                    "locro argentino white hominy corn yellow squash stew pork chorizo"
                ),
                gemma_check_es=(
                    "`locro`: maíz blanco hominy visible en puré espeso amarillo-naranja de zapallo."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="guiso_de_fideos_vs_spaghetti_bolognese",
        classes=("guiso_de_fideos", "spaghetti_bolognese"),
        title_es="Guiso de fideos vs. Spaghetti a la boloñesa",
        question_es="¿Son fideos cortos sumergidos en caldo espeso/guiso con cubos de carne y papa o spaghetti largos escurridos?",
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="guiso_de_fideos",
                button_label_es="🍲 Guiso de fideos (fideos cortos en caldo/salsa espesa con papa)",
                short_cue_es="fideos cortos guiseros cocidos dentro del caldo rojo con trozos de carne vacuna y papa en cubos.",
                prompt_en=(
                    "guiso de fideos short pasta macaroni stew simmered in rich tomato broth with diced beef cubes and potatoes"
                ),
                gemma_check_es=(
                    "`guiso_de_fideos`: pasta corta en plato hondo con abundante jugo/caldo rojizo y cubos de papa o carne."
                ),
            ),
            DisambiguationOption(
                slug="spaghetti_bolognese",
                button_label_es="🍝 Spaghetti Bolognesa (fideos largos con salsa encima)",
                short_cue_es="nido seco de spaghetti largos escurridos coronados con salsa boloñesa de carne picada y queso rallado.",
                prompt_en=(
                    "Italian spaghetti bolognese long pasta strands drained and topped with minced beef tomato meat sauce and parmesan"
                ),
                gemma_check_es=(
                    "`spaghetti_bolognese`: fideos largos enrollados en plato playo con carne picada, sin caldo abundante ni papas."
                ),
            ),
        ),
    ),
    ConfusablePair(
        pair_id="batatas_fritas_vs_french_fries",
        classes=("batatas_fritas", "french_fries"),
        title_es="Batatas fritas vs. Papas fritas",
        question_es="¿Son bastones naranja/cobre intenso de batata o camote dulce frito o papas fritas amarillas clásicas?",
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="batatas_fritas",
                button_label_es="🍠 Batatas fritas (color naranja intenso / boniato)",
                short_cue_es="bastones fritos de camote o batata de color naranja vibrante ligeramente caramelizados en las puntas.",
                prompt_en="crispy bright orange sweet potato fries batatas fritas lightly salted",
                gemma_check_es="`batatas_fritas`: bastones claramente ANARANJADOS o cobrizos de batata/boniato.",
            ),
            DisambiguationOption(
                slug="french_fries",
                button_label_es="🍟 Papas fritas (amarillo pálido clásico)",
                short_cue_es="bastones de papa blanca amarilla dorada clásica.",
                prompt_en="classic pale yellow crispy salted potato french fries sticks",
                gemma_check_es="`french_fries`: bastones de color AMARILLO PÁLIDO/DORADO propios de la papa blanca.",
            ),
        ),
    ),
    ConfusablePair(
        pair_id="papas_al_horno_vs_french_fries",
        classes=("papas_al_horno", "french_fries"),
        title_es="Papas al horno vs. Papas fritas",
        question_es="¿Son cuñas o cubos grandes de papa asados al horno con romero y ajo o bastones delgados fritos?",
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="papas_al_horno",
                button_label_es="🥔 Papas al horno (gajos o cubos con hierbas y cáscara)",
                short_cue_es="papas en cuñas, cubos o rodajas tostadas en fuente de horno con aceite de oliva, ajo y romero.",
                prompt_en="oven roasted crispy potato wedges and cubes seasoned with rosemary garlic and olive oil",
                gemma_check_es="`papas_al_horno`: cubos, rodajas o gajos gruesos tostados al horno con hierbas o cáscara.",
            ),
            DisambiguationOption(
                slug="french_fries",
                button_label_es="🍟 Papas fritas (bastones largos sumergidos en aceite)",
                short_cue_es="bastones uniformes largos de papa frita.",
                prompt_en="crispy golden deep-fried potato french fries sticks",
                gemma_check_es="`french_fries`: bastones largos y delgados fritos en aceite.",
            ),
        ),
    ),
    ConfusablePair(
        pair_id="canelones_vs_lasagna",
        classes=("canelones", "lasagna"),
        title_es="Canelones vs. Lasaña",
        question_es="¿Son tubos cilíndricos enrollados de pasta rellena (Canelones) o capas planas apiladas en rectángulo (Lasaña)?",
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="canelones",
                button_label_es="🌯 Canelones (tubos enrollados con bechamel/tuco)",
                short_cue_es="rollos cilíndricos individuales rellenos (carne o espinaca y ricotta) bañados en salsa blanca y tuco gratinado.",
                prompt_en="baked stuffed rolled cylindrical cannelloni pasta tubes topped with white bechamel red tomato sauce and cheese",
                gemma_check_es="`canelones`: cilindros o rollos de masa enrollados lado a lado bajo salsa gratinada.",
            ),
            DisambiguationOption(
                slug="lasagna",
                button_label_es="🍝 Lasaña (capas planas horizontales apiladas)",
                short_cue_es="bloque cuadrado de láminas horizontales planas superpuestas con ragú.",
                prompt_en="Italian baked lasagna flat stacked horizontal pasta sheets layered with meat sauce and cheese",
                gemma_check_es="`lasagna`: bloque cuadrado en pisos planos horizontales superpuestos.",
            ),
        ),
    ),
    ConfusablePair(
        pair_id="sorrentinos_vs_ravioli",
        classes=("sorrentinos", "ravioli"),
        title_es="Sorrentinos vs. Ravioles",
        question_es="¿Son discos grandes, redondos y abombados estilo argentino (Sorrentinos) o almohadillas cuadradas con borde dentado (Ravioles)?",
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="sorrentinos",
                button_label_es="🥟 Sorrentinos (redondos grandes con relleno abundante)",
                short_cue_es="discos redondos gruesos de pasta fresca rellena estilo Mar del Plata sin bordes dentados cuadrados.",
                prompt_en="large round domed Argentine sorrentinos stuffed pasta with jamon queso or ricotta in tomato cream sauce",
                gemma_check_es="`sorrentinos`: piezas REDONDAS, grandes y abombadas con bordes curvos lisos.",
            ),
            DisambiguationOption(
                slug="ravioli",
                button_label_es="🟥 Ravioles (almohadillas cuadradas pequeñas)",
                short_cue_es="cuadraditos de pasta rellena con borde ondulado.",
                prompt_en="classic square crimped-edge Italian ravioli pasta pillows with tomato or butter herb sauce",
                gemma_check_es="`ravioli`: piezas CUADRADAS más pequeñas con bordes sellados rectos o festoneados.",
            ),
        ),
    ),
    ConfusablePair(
        pair_id="tortellini_vs_ravioli",
        classes=("tortellini", "ravioli"),
        title_es="Tortellini vs. Ravioles",
        question_es="¿La pasta tiene forma de anillo doblado con ombligo en el centro (Tortellini) o almohadilla plana cuadrada (Ravioles)?",
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="tortellini",
                button_label_es="💍 Tortellini (anillos doblados rellenos)",
                short_cue_es="pequeños anillos de pasta doblados y unidos en los extremos, estilo capelletti.",
                prompt_en="folded ring-shaped stuffed Italian tortellini pasta with parmesan cream or herb butter",
                gemma_check_es="`tortellini`: forma de ANILLO o sombrerito plegado en el centro.",
            ),
            DisambiguationOption(
                slug="ravioli",
                button_label_es="🟥 Ravioles (almohadillas planas cuadradas)",
                short_cue_es="cuadraditos planos sellados.",
                prompt_en="flat square Italian ravioli pasta pillows with red sauce and basil",
                gemma_check_es="`ravioli`: almohadillas planas cuadradas selladas por los 4 lados.",
            ),
        ),
    ),
    ConfusablePair(
        pair_id="fettuccine_alfredo_vs_spaghetti_carbonara",
        classes=("fettuccine_alfredo", "spaghetti_carbonara"),
        title_es="Fettuccine Alfredo vs. Spaghetti Carbonara",
        question_es="¿Son cintas anchas planas en salsa blanca mantecosa de crema/parmesano (Alfredo) o fideos finos con panceta crujiente y pimienta (Carbonara)?",
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="fettuccine_alfredo",
                button_label_es="🧈 Fettuccine Alfredo (cintas anchas + salsa blanca)",
                short_cue_es="cintas planas anchas envueltas en salsa blanca cremosa de manteca, crema y queso parmesano.",
                prompt_en="wide flat fettuccine alfredo ribbon pasta tossed in glossy white butter cream parmesan sauce",
                gemma_check_es="`fettuccine_alfredo`: cintas ANCHAS y planas cubiertas de salsa blanca sedosa sin panceta dominante.",
            ),
            DisambiguationOption(
                slug="spaghetti_carbonara",
                button_label_es="🥓 Spaghetti Carbonara (fideos redondos + panceta + pimienta)",
                short_cue_es="spaghetti cilíndricos cubiertos de emulsión amarilla de yema, pecorino, guanciale/panceta y abundante pimienta.",
                prompt_en="spaghetti carbonara round noodles with crispy guanciale pancetta cubes egg yolk emulsion and black pepper",
                gemma_check_es="`spaghetti_carbonara`: fideos cilíndricos con trozos dorados de panceta/guanciale y puntos de pimienta negra.",
            ),
        ),
    ),
    ConfusablePair(
        pair_id="polenta_argentina_vs_locro",
        classes=("polenta_argentina", "locro"),
        title_es="Polenta argentina vs. Locro criollo",
        question_es="¿Es puré liso amarillo de harina de maíz coronado con tuco rojo y queso derretido (Polenta) o guiso con granos enteros de maíz blanco, porotos y zapallo (Locro)?",
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="polenta_argentina",
                button_label_es="🌽 Polenta con tuco y queso (puré liso amarillo)",
                short_cue_es="base lisa y cremosa de harina de maíz amarilla cubierta con salsa roja boloñesa/tuco y queso mozzarella derretido.",
                prompt_en="creamy smooth yellow Argentine cornmeal polenta topped with red beef tomato tuco sauce and melted mozzarella",
                gemma_check_es="`polenta_argentina`: base LISA homogénea de harina de maíz con salsa roja y queso fundido arriba.",
            ),
            DisambiguationOption(
                slug="locro",
                button_label_es="🍲 Locro (guiso con granos enteros de maíz blanco y porotos)",
                short_cue_es="guiso criollo con granos grandes de maíz blanco hominy, porotos, panceta, mondongo y zapallo.",
                prompt_en="hearty Argentine locro criollo stew with whole white hominy corn kernels beans squash and chorizo",
                gemma_check_es="`locro`: mezcla rústica con granos ENTEROS visibles de maíz blanco, porotos y zapallo.",
            ),
        ),
    ),
    ConfusablePair(
        pair_id="chocotorta_vs_tiramisu",
        classes=("chocotorta", "tiramisu"),
        title_es="Chocotorta vs. Tiramisú",
        question_es="¿Tiene capas alternadas de galletitas de chocolate rectangulares con crema marrón de dulce de leche (Chocotorta) o crema blanca espolvoreada con cacao (Tiramisú)?",
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="chocotorta",
                button_label_es="🍫 Chocotorta argentina (galletitas de cacao + dulce de leche)",
                short_cue_es="capas finas oscuras de galletitas Chocolinas embebidas alternadas con relleno uniforme color caramelo de dulce de leche y queso crema.",
                prompt_en="Argentine chocotorta layered dark chocolate biscuit cake filled with brown dulce de leche cream cheese frosting",
                gemma_check_es="`chocotorta`: capas finas rectas de galletita de chocolate oscura con crema color DULCE DE LECHE caramelo.",
            ),
            DisambiguationOption(
                slug="tiramisu",
                button_label_es="☕ Tiramisú (vainillas + crema blanca de mascarpone + cacao)",
                short_cue_es="capas esponjosas de vainillas con crema blanca de mascarpone y capa gruesa de cacao en polvo arriba.",
                prompt_en="Italian tiramisu layered pale savoiardi ladyfingers soaked in espresso with white mascarpone cream and dusted cocoa",
                gemma_check_es="`tiramisu`: relleno BLANCO de mascarpone entre bizcochos esponjosos claros y polvo de cacao arriba.",
            ),
        ),
    ),
    ConfusablePair(
        pair_id="selva_negra_vs_chocolate_cake",
        classes=("selva_negra", "chocolate_cake"),
        title_es="Torta Selva Negra vs. Torta de chocolate",
        question_es="¿Tiene relleno visible de crema chantilly blanca, cerezas rojas y virutas de chocolate (Selva Negra) o cobertura uniforme de chocolate?",
        high_visual_overlap=True,
        options=(
            DisambiguationOption(
                slug="selva_negra",
                button_label_es="🍒 Selva Negra (capas crema blanca + cerezas + virutas)",
                short_cue_es="bizcochuelo de chocolate intercalado con crema chantilly blanca, cerezas enteras rojas al marrasquino y rizos de chocolate.",
                prompt_en="Black Forest cake selva negra dark chocolate sponge layers filled with white whipped cream sour cherries and chocolate curls",
                gemma_check_es="`selva_negra`: contraste claro entre crema CHANTILLY BLANCA, CEREZAS ROJAS y virutas de chocolate.",
            ),
            DisambiguationOption(
                slug="chocolate_cake",
                button_label_es="🍰 Torta de chocolate clásica (cobertura de ganache oscuro)",
                short_cue_es="bizcochuelo húmedo cubierto íntegramente de ganache o frosting de chocolate oscuro.",
                prompt_en="rich layered chocolate cake frosted with dark chocolate fudge ganache glaze",
                gemma_check_es="`chocolate_cake`: torta íntegramente oscura cubierta de crema o ganache de chocolate.",
            ),
        ),
    ),
    ConfusablePair(
        pair_id="pasta_frola_vs_apple_pie",
        classes=("pasta_frola", "apple_pie"),
        title_es="Pasta frola vs. Tarta de manzana (Apple Pie)",
        question_es="¿Tiene enrejado abierto dejando ver mermelada brillante de membrillo o batata roja/naranja (Pasta frola) o relleno pálido de manzanas horneadas?",
        high_visual_overlap=False,
        options=(
            DisambiguationOption(
                slug="pasta_frola",
                button_label_es="🥧 Pasta frola (enrejado con dulce de membrillo o batata)",
                short_cue_es="tarta baja abierta con tiras cruzadas de masa mantecosa dejando ver relleno liso rubí de dulce de membrillo o batata.",
                prompt_en="Argentine pasta frola lattice pastry tart filled with glossy ruby quince paste dulce de membrillo",
                gemma_check_es="`pasta_frola`: tarta plana con tiras cruzadas y mermelada LISA roja rubí de membrillo o dulce de batata.",
            ),
            DisambiguationOption(
                slug="apple_pie",
                button_label_es="🍏 Tarta de manzana (láminas de manzana horneadas)",
                short_cue_es="tarta alta rellena con gajos visibles de manzana cocida con canela bajo tapa dorada.",
                prompt_en="deep-dish American apple pie stuffed with spiced baked cinnamon apple slices inside golden flaky crust",
                gemma_check_es="`apple_pie`: trozos visibles de manzana horneada con canela.",
            ),
        ),
    ),
)


EXTRA_CLASS_INGREDIENT_PROFILES: dict[str, dict[str, list[str]]] = {
    "completo": {
        "ingredients": [
            "mashed palta avocado",
            "diced fresh tomato",
            "thick Chilean mayonnaise",
            "vienesa frankfurter sausage",
            "long soft pan de completo bun",
            "chucrut sauerkraut",
            "salsa americana pickle relish",
        ],
        "preparations": [
            "piled tall with chopped tomato, green mashed palta avocado, and creamy mayonnaise",
            "layered in red, green, and white completo italiano stripes over steamed vienesa",
            "loaded generously street-style in a soft Chilean hot dog bun",
        ],
        "descriptions": [
            (
                "Chilean completo italiano hot dog topped abundantly with diced tomato, bright green "
                "mashed palta avocado, and heavy white mayonnaise rather than plain mustard."
            ),
            (
                "Long soft Chilean pan de completo filled with a steamed vienesa sausage, chucrut "
                "sauerkraut, fresh chopped tomato, mashed avocado, and thick mayo."
            ),
            (
                "Mashed palta avocado, diced red tomato, thick mayonnaise, vienesa sausage, and "
                "soft hot dog roll — classic completo italiano."
            ),
            (
                "Loaded Chilean street-food hot dog distinguished from a plain American hot dog by "
                "its thick green avocado puree, tomato, and generous mayo layers."
            ),
        ],
    },
    "milanesa": {
        "ingredients": [
            "thin beef nalga, peceto, or chicken breast suprema cutlet",
            "fine dry breadcrumbs (pan rallado)",
            "beaten eggs",
            "minced garlic",
            "fresh chopped parsley",
            "fresh lemon wedges",
            "sea salt",
            "cracked black pepper",
        ],
        "preparations": [
            "pounded thin for even tenderness, dipped in garlic-parsley beaten egg, and pressed firmly into fine breadcrumbs",
            "pan-fried in shallow hot oil or oven-baked until the golden crust turns crisp outside and juicy inside",
            "served uncovered so the crunchy golden breading stays visible alongside lemon wedges",
            "classic Rioplatense bodegón cutlet often plated with french fries, mashed potatoes, or mixed salad",
        ],
        "descriptions": [
            (
                "Classic Argentine and Uruguayan milanesa: thin beef cutlet (nalga, cuadril, or peceto) or chicken "
                "suprema passed through beaten egg seasoned with garlic and parsley, coated in fine breadcrumbs, "
                "fried or baked golden with fresh lemon and no tomato sauce or melted cheese, distinct from puffy beer-battered white fish fillet."
            ),
            (
                "Plain crispy breaded beef or chicken milanesa cutlet with completely bare golden crunchy fine-breadcrumb crust, "
                "lemon wedges, garlic, and parsley — commonly accompanied by french fries or puré, with flat firm meat rather than flaky fish."
            ),
            (
                "South American bodegón breaded steak (milanesa de carne o pollo) featuring even toasted dry "
                "breadcrumbs and tender seared meat underneath, served without napolitana sauce, mozzarella, or tartar sauce."
            ),
            (
                "Golden breaded veal, beef, or chicken schnitzel-style milanesa finished with squeezed lemon juice "
                "beside crisp salted french fries or creamy mashed potatoes, not pub beer-battered fish and chips."
            ),
            (
                "Savory thin meat fillet double-dredged in egg wash with parsley and garlic then crispy pan rallado, "
                "sliced easily with a knife and showing crisp flat golden edges rather than cheese topping or battered cod."
            ),
            (
                "Homemade Argentine milanesa plate with uncovered crunchy breadcrumb coating, lemon slice, "
                "and optional side of salad or french fries — beef or chicken cutlet, no seafood or tartar dip."
            ),
        ],
    },
    "milanesa_napolitana": {
        "ingredients": [
            "crispy breaded beef or chicken milanesa cutlet",
            "red tomato fileto sauce",
            "sliced cooked ham (jamón cocido)",
            "melted broiled mozzarella or queso cremoso",
            "dried oregano",
            "green olives",
            "fresh sliced tomato",
            "grated parmesan cheese",
        ],
        "preparations": [
            "fried or baked breaded milanesa topped pizza-style with red tomato sauce and layers of cooked ham",
            "blanketed in melted broiled mozzarella or queso cremoso until bubbling and lightly golden-spotted",
            "finished generously with dried oregano and occasional green olives or tomato rings",
            "iconic Buenos Aires bodegón main famously served on the same plate beside crispy french fries or mashed potatoes",
        ],
        "descriptions": [
            (
                "Argentine milanesa a la napolitana invented in Buenos Aires: a crispy breaded beef or chicken "
                "milanesa layered pizza-style with rich red tomato fileto sauce, sliced cooked ham, bubbling "
                "melted mozzarella or queso cremoso, and dried oregano."
            ),
            (
                "Crispy breaded cutlet blanketed under warm red tomato sauce, savory ham slices, melted cheese, "
                "and oregano, famously served alongside a generous portion of french fries."
            ),
            (
                "Milanesa napolitana crowned with bubbling gratinated mozzarella, ruby tomato sauce, cooked ham, "
                "green olives, and oregano — unmistakably topped unlike plain uncovered milanesa."
            ),
            (
                "Rioplatense tavern favorite combining a crunchy pan-fried beef milanesa base with stacked pizza-like "
                "layers of tomato sauce, ham, melted mozzarella, and aromatic oregano beside papas fritas."
            ),
            (
                "Oven-broiled milanesa a la napolitana where red tomato sauce and folded slices of jamón cocido "
                "sit under a stretched blanket of molten golden-bubbled mozzarella."
            ),
            (
                "Savory breaded meat cutlet finished under the broiler with tomato fileto sauce, ham, mozzarella "
                "cheese, oregano, and plated with french fries or puré."
            ),
        ],
    },
    "chorizo": {
        "ingredients": [
            "pork sausage links",
            "sweet smoked paprika",
            "garlic",
            "oregano",
            "black pepper",
            "chimichurri",
        ],
        "preparations": [
            "grilled whole over wood or charcoal embers on a parrilla",
            "sliced on a wooden board or plate without any sandwich bread roll",
        ],
        "descriptions": [
            (
                "Juicy spiced pork chorizo sausage grilled on the parrilla or cured and sliced "
                "on a plate without a bread roll."
            ),
            (
                "Spanish or Argentine paprika-seasoned chorizo links served plated or on a cutting "
                "board, not tucked inside a baguette sandwich."
            ),
            (
                "Grilled parrilla chorizo sausages charred crisp outside and seasoned with garlic, "
                "oregano, and paprika, served standalone."
            ),
        ],
    },
    "choripan": {
        "ingredients": [
            "grilled butterflied chorizo sausage",
            "crusty baguette or marraqueta bread roll",
            "herb chimichurri sauce",
            "salsa criolla",
            "garlic",
            "parsley",
        ],
        "preparations": [
            "butterflied grilled chorizo tucked inside a split crusty bread roll",
            "drizzled generously with parsley-garlic chimichurri or onion-pepper salsa criolla",
        ],
        "descriptions": [
            (
                "Rioplatense choripan sandwich featuring a butterflied grilled chorizo sausage "
                "inside crusty baguette bread topped with chimichurri, never plain avocado mayo."
            ),
            (
                "Crusty split bread roll stuffed with charred grilled chorizo and bright herb "
                "chimichurri or salsa criolla — Argentine and Uruguayan street classic."
            ),
            (
                "Grilled chorizo sausage sandwich in crusty white bread dressed with chimichurri "
                "sauce, distinctly wrapped in bread unlike plated chorizo."
            ),
        ],
    },
    "tortilla_de_patatas": {
        "ingredients": [
            "thinly sliced potatoes",
            "beaten eggs",
            "sweet caramelized onions",
            "extra-virgin olive oil",
            "sea salt",
        ],
        "preparations": [
            "potato slices poached gently in olive oil then bound thick in beaten egg inside a deep skillet",
            "flipped cleanly in a pan and sliced into thick round cake wedges rather than a thin folded omelette",
        ],
        "descriptions": [
            (
                "Traditional Spanish tortilla de patatas: thick round skillet omelet packed with tender olive-oil poached "
                "potato slices and sweet onion, cut into tall triangular wedges, not a thin folded cheese omelette."
            ),
            (
                "Golden crusty exterior with a dense, moist sliced-potato and egg interior — authentic tortilla española "
                "served warm or room temperature on tapas plates."
            ),
            (
                "Sliced potatoes, onions, beaten eggs, and olive oil cooked into a tall firm round Spanish potato tortilla."
            ),
        ],
    },
    "croquetas": {
        "ingredients": [
            "creamy thick bechamel sauce",
            "finely chopped serrano ham or shredded chicken",
            "fine dry breadcrumbs (pan rallado)",
            "beaten egg",
            "nutmeg",
        ],
        "preparations": [
            "shaped into smooth cylinders or ovals, dredged in flour, egg, and fine breadcrumbs",
            "deep-fried crisp golden outside while staying molten and creamy pale white inside, without chickpeas",
        ],
        "descriptions": [
            (
                "Spanish tapas croquetas de jamón o pollo: crisp finely breaded golden cylinders with a smooth, creamy "
                "pale white bechamel filling inside, unlike dark green herb-filled chickpea falafel."
            ),
            (
                "Golden breadcrumb-crusted bechamel croquettes served hot on a tapas plate with crunchy exterior and velvety center."
            ),
            (
                "Breaded fried croquetas made from butter-flour milk bechamel, cured ham bits, nutmeg, and crisp fine breadcrumbs."
            ),
        ],
    },
    "empanadas": {
        "ingredients": [
            "wheat pastry dough discs (tapas de empanada)",
            "seasoned minced beef or shredded chicken",
            "sauteed onions and red bell pepper",
            "cumin and smoked paprika",
            "chopped hard-boiled egg and green olives",
        ],
        "preparations": [
            "folded into half-moon crescents and sealed with a hand-braided repulgue crust",
            "baked golden in an oven or deep-fried crispy on street markets, rather than triangular Indian curry samosas",
        ],
        "descriptions": [
            (
                "South American and Argentine half-moon empanadas with braided repulgue crimped edge stuffed with juicy "
                "spiced beef, cumin, onions, egg, or melted cheese — baked or fried golden."
            ),
            (
                "Crescent-shaped hand pies featuring characteristic twisted repulgue seams and savory meat or cheese fillings, "
                "distinct from crisp triangular potato-pea Indian samosas."
            ),
            (
                "Homemade Argentine empanadas salteñas or tucumanas sealed with braided pastry borders and browned evenly."
            ),
        ],
    },
    "alfajores": {
        "ingredients": [
            "two tender cornstarch (maicena) or chocolate shortbread cookie rounds",
            "thick creamy dulce de leche caramel filling",
            "shredded desiccated coconut rolled along the exposed caramel edge",
            "dark chocolate coating or smooth white meringue glaze",
            "butter and egg yolks",
            "vanilla and lemon zest",
        ],
        "preparations": [
            "sandwiched as two crumbly shortbread cookies around a tall thick layer of dulce de leche caramel",
            "edges rolled in shredded coconut or enrobed completely in tempered dark chocolate or white glaze",
            "baked into flat uniform cookie discs rather than puffed almond meringue shells",
        ],
        "descriptions": [
            (
                "South American sandwich cookies built from two shortbread or cornstarch rounds generously filled with "
                "thick brown dulce de leche caramel and edged with grated coconut, unlike airy pastel French macarons."
            ),
            (
                "Argentine chocolate or snow-glazed alfajores with dense biscuit crumb and gooey caramel center, distinct "
                "from glossy almond-flour macarons filled with buttercream or fruit jam."
            ),
            (
                "Maicena alfajores showing a visible thick band of caramel rimmed in white coconut flakes between matte "
                "pale-yellow shortbread cookies, not ruffled French meringue macaron feet."
            ),
            (
                "Stacked and halved dulce de leche sandwich pastries with flat biscuit layers and rich caramel core, "
                "not hollow crisp meringue shells."
            ),
        ],
    },
    "asado": {
        "ingredients": [
            "slow-roasted beef short ribs (tira de asado) and entraña skirt steak",
            "flank cut vacío with browned crispy fat cap",
            "coarse sea salt (sal parrillera)",
            "chopped parsley, garlic, oregano, and olive oil chimichurri",
            "grilled bell peppers or provolone provoleta on the grill",
            "wood-ember and charcoal smokiness",
        ],
        "preparations": [
            "slow-grilled over hardwood quebracho or charcoal embers on an open steel parrilla grate",
            "carved on a wooden cutting board showing bone-in strip ribs, charred crust, and juicy medium-rare beef interior",
            "served family-style as mixed beef cuts with fresh green herb chimichurri",
        ],
        "descriptions": [
            (
                "Traditional Argentine parrilla barbecue platter featuring bone-in tira de asado short ribs and flame-charred "
                "beef cuts served on a wooden board, unlike a single plated restaurant steak or glazed baby back ribs."
            ),
            (
                "Wood-fired South American grilled beef cuts with coarse salt crust, rendered fat cap, and fresh green "
                "chimichurri, distinct from sweet barbecue-sauce-lacquered pork ribs."
            ),
            (
                "Charcoal-roasted short ribs and sliced steak from a metal parrilla grate with deep smoky sear, not a "
                "pan-seared solo filet mignon or breaded cutlet."
            ),
            (
                "Shared rustic wooden board piled with ember-grilled beef ribs, vacío, and herb chimichurri sauce."
            ),
        ],
    },
    "cazuela": {
        "ingredients": [
            "clear golden beef, chicken, or lamb broth",
            "large bone-in meat cut",
            "big golden boiled potato chunks",
            "thick yellow pumpkin (zapallo) wedges",
            "whole ear section of sweet corn (choclo)",
            "green beans, white rice, and fresh cilantro leaves",
        ],
        "preparations": [
            "simmered gently in clear seasoned broth so large whole vegetable pieces stay intact",
            "plated as distinct large chunks of potato, orange pumpkin, corn cob wheel, and meat submerged in light broth",
            "topped with chopped fresh parsley or cilantro right before serving",
        ],
        "descriptions": [
            (
                "Chilean clear-broth stew served with whole intact chunks of potato, bright orange pumpkin wedge, corn on "
                "the cob section, and a large piece of beef or chicken, unlike thick creamy beige corn-bean locro stew."
            ),
            (
                "Light aromatic broth bowl showcasing recognizable separate boiled vegetables and a bone-in meat cut, "
                "distinct from rice noodles with bean sprouts in pho or coiled ramen noodles."
            ),
            (
                "Clear savory soup loaded with corn cob wheels, zapallo squash, green beans, and whole potatoes rather "
                "than pureed black beans or creamy mashed corn."
            ),
            (
                "Home-style South American cazuela de vacuno or ave in crystal-clear broth without noodle strands or thick "
                "cornstarch slurry."
            ),
        ],
    },
    "cookies": {
        "ingredients": [
            "creamed butter and brown sugar",
            "all-purpose wheat flour and baking soda",
            "beaten whole eggs and vanilla extract",
            "semi-sweet chocolate chips or chunks",
            "toasted oats, walnuts, or pecans",
            "pinch of flaky sea salt",
        ],
        "preparations": [
            "scooped onto parchment trays and baked flat with golden crisp edges and chewy centers",
            "studded visibly with melted dark chocolate morsels or cracked crackle surfaces",
            "cooled on wire racks or stacked on a plate without sandwich filling",
        ],
        "descriptions": [
            (
                "Single-layer baked sweet cookies with irregular golden-brown edges and embedded chocolate chips or nuts, "
                "unlike double-decker dulce de leche alfajores or smooth pastel almond macarons."
            ),
            (
                "Flat circular butter and brown-sugar biscuits showing rustic baked cracks and visible chocolate chunks, "
                "distinct from deep-fried powdered beignets or ridged churros."
            ),
            (
                "Freshly baked golden cookie stack with chewy centers and crisp rims rather than filled cream sandwich "
                "pastries or glazed cake doughnuts."
            ),
            (
                "Homemade American-style chocolate chip and oatmeal cookies plated crisp without syrup or frosting shells."
            ),
        ],
    },
    "coxinha": {
        "ingredients": [
            "shredded seasoned chicken breast",
            "creamy catupiry or cream cheese core",
            "rich chicken-broth potato dough encasing",
            "finely ground golden breadcrumbs (farinha de rosca)",
            "chopped onions, garlic, and parsley",
            "vegetable oil for deep frying",
        ],
        "preparations": [
            "molded by hand into a signature pointed teardrop or drumstick silhouette",
            "dipped in batter, coated evenly in fine breadcrumbs, and deep-fried until matte golden-amber",
            "served upright or halved to show creamy shredded chicken inside soft cooked dough",
        ],
        "descriptions": [
            (
                "Brazilian teardrop-shaped fried croquette with a tapered pointed top stuffed with shredded chicken and "
                "creamy cheese, unlike round or cylindrical Spanish ham croquetas."
            ),
            (
                "Iconic pear-shaped golden breaded street snack encasing savory chicken filling inside thick broth dough, "
                "distinct from crescent baked empanadas or triangular vegetable samosas."
            ),
            (
                "Pointed golden-brown Brazilian coxinhas with smooth fine breading crust, not cheese puffs like pão de "
                "queijo or oval chickpeas falafel."
            ),
            (
                "Crispy teardrop fritters split open to reveal moist shredded chicken and cream cheese instead of liquid "
                "ham bechamel."
            ),
        ],
    },
    "feijoada": {
        "ingredients": [
            "slow-simmered black beans in glossy dark gravy",
            "smoked pork sausage slices (linguiça calabresa)",
            "cured pork ribs, smoked bacon, and dried beef (carne seca)",
            "steamed fluffy white rice",
            "finely shredded sautéed collard greens (couve)",
            "toasted cassava flour (farofa) and fresh orange slices",
        ],
        "preparations": [
            "braised slowly until black beans turn dark, velvety, and thick around tender smoked pork cuts",
            "served in an earthenware casserole alongside white rice, bright green couve greens, toasted farofa, and orange wedges",
            "garnished cleanly to balance smoky meat and rich black bean broth",
        ],
        "descriptions": [
            (
                "Brazilian national black-bean stew packed with smoked pork cuts and sausage, traditionally plated beside "
                "white rice, thinly shredded collard greens, toasted farofa, and orange slices — unlike creamy yellow corn locro."
            ),
            (
                "Rich glossy dark black bean pot simmering with linguiça sausage and pork ribs, distinct from clear broth "
                "vegetable cazuela or spiced red kidney-bean chili."
            ),
            (
                "Hearty Afro-Brazilian black bean feast contrasted on the plate with bright orange citrus segments and "
                "emerald sautéed couve, not baked corn casserole."
            ),
            (
                "Clay pot of dark smoky Brazilian feijoada with tender beans and pork meats accompanied by toasted cassava meal."
            ),
        ],
    },
    "gazpacho": {
        "ingredients": [
            "vine-ripened red tomatoes",
            "peeled cucumber and green bell pepper",
            "garlic clove and stale white bread",
            "extra-virgin olive oil and sherry vinegar",
            "sea salt and cold water",
            "diced tomato, pepper, and crunchy crouton topping",
        ],
        "preparations": [
            "blended completely smooth raw and chilled thoroughly without cooking",
            "emulsified with olive oil into a vibrant coral-orange or tomato-red silky texture",
            "served cold in bowls or glasses finished with diced vegetables, croutons, and olive oil drizzle",
        ],
        "descriptions": [
            (
                "Andalusian cold raw tomato-and-pepper soup blended velvety coral-red and topped with tiny vegetable brunoise "
                "and olive oil drops, unlike beige clam chowder or chunky hot vegetable cazuela."
            ),
            (
                "Chilled uncooked Spanish summer soup featuring smooth bright red-orange puree in a bowl or glass, "
                "distinct from dairy-heavy orange lobster bisque with cream swirls."
            ),
            (
                "Silky cold gazpacho garnished with crisp cucumber cubes, diced bell pepper, and toasted croutons, not dark "
                "hot noodle broth or spicy tofu soup."
            ),
            (
                "Refreshing chilled Spanish tomato puree soup with raw vegetable confetti and golden olive oil shine."
            ),
        ],
    },
    "guiso_de_lentejas": {
        "ingredients": [
            "brown lentils (lentejas)",
            "chorizo colorado Spanish-style paprika sausage slices",
            "diced smoked panceta bacon and beef chunks",
            "diced potato and carrot cubes",
            "tomato puree, sautéed onion, and sweet paprika (pimentón)",
            "bay leaf and garlic broth",
        ],
        "preparations": [
            "simmered slowly in one pot until tender brown lentils thicken the tomato-paprika gravy",
            "served steaming in deep bowls crowded with chorizo rounds, diced potatoes, bacon, and beef",
            "contrasted cleanly from pasta stews or yellow squash locro by abundant tiny flat brown lentil discs",
        ],
        "descriptions": [
            (
                "Classic Argentine guiso de lentejas packed with small dark-brown lentils, sliced red chorizo colorado, "
                "diced potatoes, carrots, and rich tomato-paprika gravy rather than pasta noodles or beef tripe."
            ),
            (
                "Hearty South American lentil stew ladled deep in a bowl with visible flat brown lentil grains, smoky "
                "bacon cubes, and tender beef roast."
            ),
            (
                "One-pot winter guiso de lentejas featuring thick brown-red lentil sauce, paprika sausage slices, and "
                "soft potato chunks without macaroni noodles."
            ),
            (
                "Estofado casero de lentejas con chorizo colorado, panceta, papa y zanahoria en salsa espesa de tomate, "
                "distinto del locro amarillo de maíz y zapallo."
            ),
        ],
    },
    "guiso_de_fideos": {
        "ingredients": [
            "short tubular or bow-tie stew pasta (fideos moñito, codito, tirabuzón, mostachol)",
            "diced beef chuck roast or chicken chunks",
            "diced potato and squash cubes",
            "rich crushed tomato tuco sauce and savory beef broth",
            "onions, red bell pepper, garlic, paprika, and parsley",
            "optional grated hard cheese garnish",
        ],
        "preparations": [
            "short pasta cooked directly inside spiced tomato-beef broth so starch thickens the red stew",
            "plated piping hot in deep soup bowls with abundant glossy tomato-meat broth surrounding tender pasta",
            "distinguished from spaghetti bolognese by short hollow noodles swimming in soupy tuco with potato chunks",
        ],
        "descriptions": [
            (
                "Traditional Argentine guiso de fideos with short elbow macaroni, fusilli, or farfalle pasta simmered directly "
                "in brothy red tomato stew with diced beef and potatoes rather than brown lentils or tripe."
            ),
            (
                "Comforting home-style short pasta stew in deep bowl showing saucy broth, bell peppers, potato cubes, and "
                "beef pieces rather than drained long spaghetti."
            ),
            (
                "Thick brothy tomato-paprika guiso de fideos moñito or coditos cooked in one pot with meat roast chunks and "
                "vegetables, without legumes or chickpeas."
            ),
            (
                "Guiso carrero o guiso de fideos cortos argentinos con cubos de carne, papa y tuco jugoso en plato hondo."
            ),
        ],
    },
    "guiso_de_mondongo": {
        "ingredients": [
            "sliced beef honeycomb tripe (mondongo / callos)",
            "cooked beige chickpeas (garbanzos) or white beans",
            "chorizo colorado rounds and pork sausage",
            "diced potatoes, sweet paprika, tomato sauce, and onion",
            "garlic, bay leaf, cumin, and parsley",
        ],
        "preparations": [
            "long-simmered until textured pale honeycomb tripe strips turn tender inside spiced red paprika-tomato broth",
            "served hot in deep earthenware or soup bowls dotted with round chickpeas, chorizo slices, and diced potatoes",
            "clearly identified by distinctive pale honeycomb tripe strips and round beige chickpeas rather than lentils or corn",
        ],
        "descriptions": [
            (
                "Traditional Rioplatense guiso de mondongo (callos) featuring tender pale honeycomb beef tripe strips, round "
                "chickpeas (garbanzos), chorizo colorado, and potatoes in bright spiced red tomato-paprika stew."
            ),
            (
                "Rich red paprika beef tripe casserole with visible textured white tripe ribbons, whole beige chickpeas, "
                "and smoky sausage coins rather than dark tiny lentils or yellow squash porridge."
            ),
            (
                "Slow-cooked Argentine and Spanish-style callos / mondongo stew rich in tomato gravy, garlic, and chickpeas."
            ),
            (
                "Guiso de mondongo argentino tradicional con tiras de panza vacuna texturizadas, garbanzos, chorizo colorado y pimentón."
            ),
        ],
    },
    "locro": {
        "ingredients": [
            "cracked dried white corn (maíz blanco) and white beans",
            "mashed orange pumpkin (zapallo) creating a thick golden base",
            "red chorizo sausage coins and beef roast cubes",
            "pork belly (panceta), tripe, or pork rinds",
            "sweet paprika, cumin, and bay leaf",
            "red chili-paprika hot oil sauce (grasita colorada) and scallions",
        ],
        "preparations": [
            "slow-simmered for hours until pumpkin and hominy dissolve into a dense creamy amber porridge-like stew",
            "ladled thick into deep clay bowls studded with smoky chorizo rounds and tender pork chunks",
            "swirled on top with bright red paprika oil and crisp sliced green onions",
        ],
        "descriptions": [
            (
                "Thick hearty Argentine-Andean stew of white hominy corn, dissolved orange pumpkin, white beans, pork, and "
                "chorizo topped with red paprika oil and scallions — unlike thin clear broth Chilean cazuela with whole "
                "intact vegetable chunks."
            ),
            (
                "Dense golden-orange creamy corn-and-squash potage rich with sausage slices and braised meat, distinct "
                "from black-bean Brazilian feijoada or creamy white clam chowder."
            ),
            (
                "Deep rustic earthenware bowl of Argentine locro criollo finished with bright red grasita colorada swirl "
                "and green scallion rings, not thin soup broth."
            ),
            (
                "Traditional velvety Andean corn and bean stew simmering into a thick spoon-coating comfort dish."
            ),
        ],
    },
    "morcilla": {
        "ingredients": [
            "dark seasoned pork blood sausage encased in thin natural casing",
            "cooked pork fat cubes and minced onion",
            "warm spices including nutmeg, clove, cumin, and black pepper",
            "cooked rice (optional Burgos style) or pine nuts and walnuts",
            "fresh parsley and garlic",
            "crusty grilled bread or lemon wedge",
        ],
        "preparations": [
            "grilled whole over charcoal embers or pan-sliced into thick glossy dark medallions",
            "caramelized on the exterior skin while keeping a deeply dark nearly black soft interior",
            "served on a wooden parrilla board alongside grilled meats, bread, or tapas",
        ],
        "descriptions": [
            (
                "Traditional dark mahogany-black blood sausage with thin wrinkled casing and dark glossy interior, unlike "
                "reddish-orange paprika chorizo sausage or smooth pale pink frankfurter hot dogs."
            ),
            (
                "Charcoal-grilled Argentine or Spanish morcilla links and thick charred coins showing nearly black spiced "
                "filling and white fat flecks, distinct from red cured sausage."
            ),
            (
                "Plump dark parrilla blood sausage served grilled or sliced on rustic wood without ketchup, mustard, or "
                "steamed hot dog buns."
            ),
            (
                "Rich dark Argentine morcilla criolla with soft spiced interior and crisp blistered casing."
            ),
        ],
    },
    "pao_de_queijo": {
        "ingredients": [
            "sour and sweet cassava tapioca starch (polvilho)",
            "aged grated Minas cheese and Parmesan cheese",
            "scalded milk and neutral vegetable oil",
            "whole beaten eggs",
            "fine table salt",
            "butter greasing for baking",
        ],
        "preparations": [
            "mixed into a stretchy gluten-free tapioca cheese batter",
            "baked into smooth dome-shaped round puffs with crisp light-gold crackled cheese crust",
            "torn open warm to reveal an airy hollow chewy cheese-scented interior",
        ],
        "descriptions": [
            (
                "Brazilian baked tapioca-cheese bread rolls forming round light-golden domes with slightly crackled cheese "
                "tops and chewy elastic centers, unlike deep-fried square French beignets dusted in white powdered sugar."
            ),
            (
                "Bite-sized baked gluten-free cheese puffs golden on the outside and stretchy inside, distinct from "
                "deep-fried breaded chicken coxinha or crescent croissants."
            ),
            (
                "Basket of warm Brazilian pão de queijo spheres showing baked browned cheese spots without sugar dusting, "
                "chocolate drizzle, or fried breadcrumbs."
            ),
            (
                "Pulled-apart golden tapioca cheese bun displaying honeycomb chewy texture inside rather than puffy fried pastry."
            ),
        ],
    },
    "pastel_de_choclo": {
        "ingredients": [
            "fresh grated sweet corn topped into a thick custard crust",
            "savory seasoned ground beef pino with caramelized onions and cumin",
            "roasted chicken thigh or shredded chicken pieces",
            "sliced hard-boiled eggs, black olives, and raisins",
            "fresh sweet basil leaves blended into the corn puree",
            "sprinkled granulated sugar broiled into a caramelized golden top",
        ],
        "preparations": [
            "baked inside deep dark clay librillo dishes over a richly spiced beef-and-chicken pino layer",
            "crowned with smooth pale-yellow sweet corn paste rather than white mashed potatoes",
            "broiled until bubbly, blistered, and deeply caramelized dark brown along the top crust",
        ],
        "descriptions": [
            (
                "Chilean baked casserole featuring a sugar-caramelized golden sweet-corn puree crust over spiced beef pino, "
                "hard-boiled egg, olives, and chicken — unlike shepherd's pie topped with forked white mashed potato."
            ),
            (
                "Rustic clay bowl of sweet broiled corn topping with dark charred blisters and savory ground beef beneath, "
                "distinct from layered flat pasta sheets and red ragu in lasagna."
            ),
            (
                "Traditional pastel de choclo served piping hot in black terracotta stoneware with yellow creamy corn crust "
                "and whole olives peeking through, not ridged baked potato."
            ),
            (
                "Deep golden-brown Chilean corn casserole showing creamy corn puree over meat stew rather than pasta noodles."
            ),
        ],
    },
    "pulpo_a_la_gallega": {
        "ingredients": [
            "boiled tender octopus tentacles sliced into thick coins",
            "thick sliced or boiled russet potatoes (cachelos)",
            "smoked sweet and hot Spanish paprika (pimentón de la Vera)",
            "extra-virgin olive oil",
            "coarse flaky Maldon sea salt",
            "wooden serving platter",
        ],
        "preparations": [
            "simmered whole until tender then snipped into white purple-rimmed octopus coins",
            "arranged flat over warm sliced boiled potatoes on a traditional wooden plate",
            "dressed generously with extra-virgin olive oil, bright rusty-red paprika dust, and sea salt",
        ],
        "descriptions": [
            (
                "Galician steamed purple-white octopus medallions laid over boiled potato slices, dusted vividly with red "
                "Spanish paprika and coarse salt on a wooden board — unlike crispy battered fried calamari rings."
            ),
            (
                "Unbreaded glistening boiled octopus discs showing distinct suction cups and bright paprika oil on wood, "
                "distinct from raw lime-cured diced fish ceviche or golden deep-fried seafood."
            ),
            (
                "Classic pulpo á feira topped cleanly with flaky sea salt and olive oil sheen over white potato rounds, "
                "not crunchy flour-coated calamari."
            ),
            (
                "Spanish tapas plate of unbreaded sliced octopus tentacles seasoned simply with paprika and virgin olive oil."
            ),
        ],
    },
    "shepherd_s_pie": {
        "ingredients": [
            "seasoned minced lamb or ground beef simmered in thick brown gravy",
            "finely diced carrots, onions, celery, and green peas",
            "Worcestershire sauce, rosemary, thyme, and beef stock",
            "creamy buttered mashed potatoes whipped with milk and egg yolk",
            "grated aged cheddar melted lightly on potato peaks",
            "ceramic baking casserole dish",
        ],
        "preparations": [
            "spread into a rich dark-brown meat and pea filling inside a baking dish",
            "covered generously with snowy white mashed potato dragged into ridged fork tines or piped swirls",
            "baked until golden-brown potato peaks crisp and gravy bubbles up around the rim",
        ],
        "descriptions": [
            (
                "British baked meat pie made of ground lamb or beef, peas, and diced carrots under creamy fork-ridged mashed "
                "potato crust, unlike Chilean pastel de choclo with flat caramelized yellow sweet-corn topping."
            ),
            (
                "Golden ridged mashed potato casserole revealing savory brown gravy and green peas underneath when spooned, "
                "distinct from flat lasagna pasta sheets layered with red tomato ragu and mozzarella."
            ),
            (
                "Comforting cottage or shepherd's pie baked in a ceramic gratin dish showing crisp tine-scored potato peaks, "
                "not yellow cornmeal custard or stacked lasagna noodles."
            ),
            (
                "Savory minced meat and vegetable ragout sealed under browned potato peaks rather than pasta or corn crust."
            ),
        ],
    },
    "polenta_argentina": {
        "ingredients": [
            "yellow cornmeal polenta boiled creamy in milk and broth",
            "rich beef tomato tuco meat sauce with onion and bay leaf",
            "melted fresh mozzarella or queso cremoso",
            "grated parmesan or reggianito cheese",
            "butter, oregano, and chopped fresh parsley",
            "sliced chorizo or beef stew chunks",
        ],
        "preparations": [
            "whisked slowly into smooth velvety golden yellow cornmeal puree",
            "spooned warm into deep bowls topped generously with red beef tuco sauce and melting cheese",
            "finished with grated parmesan and baked lightly or served steaming hot Rioplatense style",
        ],
        "descriptions": [
            (
                "Argentine polenta con tuco y queso: smooth golden-yellow cornmeal porridge crowned with rich red beef tomato "
                "ragu and bubbling melted mozzarella cheese."
            ),
            (
                "Creamy traditional South American polenta served piping hot in a deep plate layered with savory bolognese "
                "tuco and grated reggianito cheese."
            ),
            (
                "Comforting yellow corn flour polenta garnished with tomato meat gravy, fresh herbs, and stretchy melted cheese."
            ),
            (
                "Polenta argentina cremosa servida con abundante salsa tuco de carne y queso fresco derretido."
            ),
        ],
    },
    "papas_al_horno": {
        "ingredients": [
            "roasted white or yellow potato wedges and thick cubes",
            "extra virgin olive oil crisping golden-brown skin edges",
            "fresh rosemary needles, thyme, and roasted garlic cloves",
            "sweet paprika, coarse sea salt, and cracked black pepper",
            "caramelized onion petals",
            "chopped fresh parsley garnish",
        ],
        "preparations": [
            "tossed in seasoned olive oil and roasted on high heat in a baking tray until crisp golden outside and fluffy inside",
            "char-blistered in wedges or rustic chunks with visible aromatic herbs and garlic",
            "plated straight from the oven tray as a classic savory roasted potato side dish",
        ],
        "descriptions": [
            (
                "Golden oven-roasted potatoes (papas al horno) in crispy herb-crusted wedges and rustic cubes seasoned with "
                "rosemary, garlic cloves, and olive oil."
            ),
            (
                "Crispy blistered baked potato chunks browned unevenly on a sheet pan, garnished with thyme and sea salt "
                "beside grilled meats or milanesa."
            ),
            (
                "Rustic seasoned roasted potatoes with tender fluffy centers and caramelized crispy edges on wood or ceramic."
            ),
            (
                "Papas al horno doradas al romero y ajo con bordes bien crocantes y cáscara tostada."
            ),
        ],
    },
    "batatas_fritas": {
        "ingredients": [
            "vibrant bright-orange sweet potatoes (batatas / boniato)",
            "crispy deep-fried batons and crinkle or thick-cut sticks",
            "fine sea salt, smoked paprika, and light cornstarch dusting",
            "creamy garlic aioli or honey-mustard dipping bowl",
            "fresh chopped herbs",
        ],
        "preparations": [
            "cut into uniform bright orange batons and deep-fried until lightly caramelized at the tips",
            "served piled crisp in baskets or ceramic platters alongside aioli or burger",
            "distinguished immediately by vivid orange-copper interior color contrasting against golden-yellow potato fries",
        ],
        "descriptions": [
            (
                "Crispy bright-orange sweet potato fries (batatas fritas) seasoned with sea salt and mild paprika, lightly "
                "caramelized on the edges with aioli dip."
            ),
            (
                "Golden-orange fried camote / boniato sticks plated hot in a metal basket or alongside gourmet burgers."
            ),
            (
                "Crunchy sweet potato batons featuring rich amber-orange color and sweet-savory caramelized crust."
            ),
            (
                "Batatas fritas crocantes color naranja intenso servidas calientes con salsa aioli o mostaza."
            ),
        ],
    },
    "canelones": {
        "ingredients": [
            "rolled fresh pasta sheets or baked cylindrical pasta tubes (canelones)",
            "spinach and ricotta cheese or seasoned ground beef filling",
            "red tomato fileto sauce",
            "creamy white bechamel salsa blanca",
            "grated parmesan and bubbling gratinated mozzarella",
            "nutmeg, onion, and garlic",
        ],
        "preparations": [
            "stuffed and neatly rolled side-by-side inside a ceramic oven baking dish",
            "napped with creamy white bechamel and rich red tomato sauce in classic salsa mixta style",
            "baked under parmesan and mozzarella until bubbling golden-brown at the gratin edges",
        ],
        "descriptions": [
            (
                "Argentine and Italian baked canelones: stuffed cylindrical rolled pasta tubes filled with spinach-ricotta or "
                "minced beef, coated in creamy bechamel and tomato sauce under bubbling gratin cheese."
            ),
            (
                "Oven-baked stuffed cannelloni served in salsa mixta showing rolled pasta ends glistening with parmesan crust."
            ),
            (
                "Homemade Sunday canelones de verdura y ricotta bubbling in ceramic casserole dish with white sauce and red tuco."
            ),
            (
                "Canelones argentinos rellenos gratinados al horno con salsa blanca, fileto rojo y queso dorado."
            ),
        ],
    },
    "sorrentinos": {
        "ingredients": [
            "large round domed homemade egg pasta parcels",
            "diced cooked ham and melted mozzarella cheese filling or ricotta-spinach",
            "red tomato scarparo or pink tomato-cream sauce",
            "grated reggianito parmesan cheese",
            "fresh basil leaves and cracked black pepper",
        ],
        "preparations": [
            "sealed into plump thick circular pillows with smooth round curved edges",
            "simmered gently until tender and coated in velvety pink, four-cheese, or red tomato sauce",
            "plated hot with freshly grated parmesan and torn basil",
        ],
        "descriptions": [
            (
                "Argentine sorrentinos: large plump round domed fresh pasta parcels stuffed with ham and mozzarella, served in "
                "glossy pink cream-tomato or beef sauce with parmesan."
            ),
            (
                "Oversized circular handmade sorrentinos plated generously in creamy scarparo tomato sauce and fresh herbs."
            ),
            (
                "Mar del Plata classic stuffed round pasta pillows with generous ricotta, mozzarella, and ham filling."
            ),
            (
                "Sorrentinos caseros grandes y redondos bañados en salsa rosa o tuco rojo con queso rallado."
            ),
        ],
    },
    "fettuccine_alfredo": {
        "ingredients": [
            "wide flat ribbon fettuccine egg pasta",
            "emulsified unsalted butter and heavy dairy cream",
            "finely grated aged Parmigiano-Reggiano cheese",
            "freshly cracked white and black pepper",
            "chopped flat-leaf parsley garnish",
        ],
        "preparations": [
            "tossed hot in melted butter, heavy cream, and starchy pasta water until every wide ribbon gleams white",
            "twirled into a glossy ivory pasta nest finished with abundant grated parmesan cheese",
            "plated steaming hot in shallow white bowls",
        ],
        "descriptions": [
            (
                "Italian-American fettuccine alfredo: wide flat pasta ribbons coated in a velvety glossy ivory emulsion of "
                "butter, cream, and melted parmesan cheese."
            ),
            (
                "Silky white Alfredo cream sauce clinging to broad flat fettuccine ribbons garnished with parsley and parmesan."
            ),
            (
                "Rich indulgent plate of fettuccine alfredo with creamy white cheese sauce and cracked black pepper."
            ),
            (
                "Fettuccine Alfredo con cintas anchas de pasta en salsa blanca cremosa de manteca y queso parmesano."
            ),
        ],
    },
    "penne_arrabbiata": {
        "ingredients": [
            "ridged tubular penne rigate pasta cut diagonally",
            "bright red crushed San Marzano tomato sauce",
            "sautéed sliced garlic and crushed red chili flakes (peperoncino)",
            "extra virgin olive oil",
            "fresh chopped flat-leaf parsley and torn basil",
        ],
        "preparations": [
            "tossed al dente so spicy red tomato-garlic sauce clings inside ridges and diagonally cut tubes",
            "simmered briskly with garlic oil and chili peppers for a fiery vibrant red sheen",
            "finished with fresh green parsley or grated pecorino",
        ],
        "descriptions": [
            (
                "Roman penne all'arrabbiata: diagonally cut ridged pasta tubes coated in spicy bright red garlic and crushed "
                "chili tomato sauce with fresh parsley."
            ),
            (
                "Fiery Italian penne pasta tossed in olive oil, garlic, red pepper flakes, and vibrant tomato passata."
            ),
            (
                "Spicy red arrabbiata tubular penne plated hot with fresh basil leaves and light grated pecorino."
            ),
            (
                "Pasta penne arrabbiata italiana picante con salsa de tomate roja intensa, ajo, ají molido y perejil."
            ),
        ],
    },
    "spaghetti_pesto": {
        "ingredients": [
            "long spaghetti or trenette pasta strands",
            "vibrant green Genovese basil pesto sauce",
            "toasted pine nuts, crushed garlic, and extra virgin olive oil",
            "grated Parmigiano-Reggiano and Pecorino cheese",
            "whole green basil leaves and cherry tomatoes",
        ],
        "preparations": [
            "tossed off the heat with vibrant emerald basil-pine-nut pesto and warm pasta water",
            "twirled into bright green pasta nests topped with toasted pine nuts and cheese",
            "garnished with crisp fresh basil leaves",
        ],
        "descriptions": [
            (
                "Italian spaghetti al pesto genovese coated evenly in vibrant emerald basil, pine nut, olive oil, and parmesan "
                "sauce garnished with whole basil leaves."
            ),
            (
                "Bright green herbaceous pesto pasta twirled onto a white ceramic plate with toasted pine nuts and parmesan shavings."
            ),
            (
                "Fragrant cold-blended sweet basil pesto coating tender al-dente spaghetti noodles."
            ),
            (
                "Spaghetti al pesto verde brillante de albahaca fresca, aceite de oliva, piñones y queso parmesano."
            ),
        ],
    },
    "tortellini": {
        "ingredients": [
            "small folded ring-shaped stuffed pasta tortellini",
            "prosciutto, pork, or ricotta and parmesan cheese filling",
            "light cream, butter sage glaze, or golden clear broth",
            "grated Parmigiano-Reggiano",
            "fresh ground nutmeg and thyme",
        ],
        "preparations": [
            "folded by hand around savory filling and pinched into characteristic navel-like rings",
            "tossed gently in brown butter sage, creamy cheese sauce, or classic tortellini in brodo",
            "served piping hot topped with aged parmesan shavings",
        ],
        "descriptions": [
            (
                "Emilian folded ring-shaped stuffed tortellini pasta tossed with creamy parmesan sauce or golden butter and sage "
                "with visible pinched ring shapes."
            ),
            (
                "Homemade Italian tortellini little pasta rings filled with cheese and herbs in silky cream sauce or clear broth."
            ),
            (
                "Delicate navel-shaped stuffed pasta rings finished with grated parmesan and cracked black pepper."
            ),
            (
                "Tortellini italianos en forma de anillo rellenos servidos con manteca, crema o caldo y queso parmesano."
            ),
        ],
    },
    "tagliatelle": {
        "ingredients": [
            "fresh golden egg ribbon pasta tagliatelle",
            "slow-simmered traditional ragù meat sauce or butter herb glaze",
            "grated Parmigiano-Reggiano cheese",
            "olive oil, sautéed onions, carrots, and celery sofrito",
            "fresh basil or wild mushrooms",
        ],
        "preparations": [
            "rolled from rich yellow egg dough and cut into flat 7-mm ribbon strips",
            "cooked fresh al dente and twirled with hearty meat ragu or porcini mushroom sauce",
            "dusted generously with grated parmesan on warm plates",
        ],
        "descriptions": [
            (
                "Traditional Bolognese egg tagliatelle long flat golden ribbon noodles tossed with savory meat ragu or "
                "mushroom sauce and grated parmesan."
            ),
            (
                "Artisanal flat golden egg-pasta tagliatelle twirled into ribbons with velvety ragù bolognese."
            ),
            (
                "Wide delicate fresh pasta ribbons glistening with rich sauce and aged Italian cheese."
            ),
            (
                "Tagliatelle frescos en cintas de pasta al huevo servidos con ragú tradicional o hongos y parmesano."
            ),
        ],
    },
    "chocotorta": {
        "ingredients": [
            "rectangular dark chocolate cookie layers (Chocolinas)",
            "equal-part whipped caramel cream of dulce de leche and cream cheese",
            "strong black espresso coffee soak",
            "dark chocolate shavings and cocoa curls",
            "piped dulce de leche swirls",
        ],
        "preparations": [
            "layered neatly in crisp alternating horizontal bands of coffee-soaked chocolate biscuits and brown dulce de leche cream",
            "chilled overnight for sharp clean cross-section slices",
            "decorated on top with piped caramel cream rosettes and dark chocolate curls",
        ],
        "descriptions": [
            (
                "Iconic Argentine no-bake chocotorta: neat alternating horizontal layers of dark chocolate cookies soaked in "
                "coffee and smooth caramel-colored dulce de leche cream cheese."
            ),
            (
                "Square slice of Buenos Aires chocotorta showing striped dark biscuit and tan dulce de leche layers dusted "
                "with chocolate shavings."
            ),
            (
                "Popular Argentine birthday cookie cake rich with dulce de leche flavor and piped cream top."
            ),
            (
                "Chocotorta argentina clásica en capas de galletitas de chocolate embebidas con crema de dulce de leche y queso crema."
            ),
        ],
    },
    "lemon_pie": {
        "ingredients": [
            "crisp baked shortcrust sweet tart shell (masa sablée)",
            "bright tangy yellow lemon curd custard filling",
            "tall fluffy whipped meringue peaks toasted golden-brown",
            "fresh lemon zest curls",
            "egg yolks, fresh squeezed lemon juice, and butter",
        ],
        "preparations": [
            "baked into a golden tart crust filled with glossy bright yellow lemon custard",
            "crowned high with whipped white Italian meringue browned delicately with a torch",
            "sliced cleanly to reveal the sharp two-tone yellow lemon curd and white meringue profile",
        ],
        "descriptions": [
            (
                "Classic lemon meringue pie sliced neatly to reveal crisp golden pastry base, bright yellow citrus lemon curd, "
                "and tall torch-browned white meringue peaks."
            ),
            (
                "Tangy baked lemon pie topped with billowy golden-tipped toasted meringue swirls on a ceramic cake plate."
            ),
            (
                "Sweet shortcrust citrus tart contrasting vibrant yellow lemon custard against fluffy white toasted meringue."
            ),
            (
                "Lemon pie con masa quebrada crocante, crema cítrica amarilla de limón y picos de merengue italiano tostado."
            ),
        ],
    },
    "pasta_frola": {
        "ingredients": [
            "buttery golden shortcrust pastry base and crimped rim",
            "glossy deep-ruby quince paste (dulce de membrillo) or sweet potato jam filling",
            "signature diagonal lattice pastry strips across top",
            "shredded coconut rim garnish",
            "vanilla and lemon zest dough",
        ],
        "preparations": [
            "spread evenly with melted quince jelly inside a low fluted tart pan",
            "topped with open diagonal cross-hatched pastry strips exposing glossy red-ruby jam diamonds",
            "baked golden-yellow and optionally dusted along the rim with shredded coconut",
        ],
        "descriptions": [
            (
                "Traditional Argentine and Uruguayan pasta frola tart featuring buttery diagonal lattice strips over glossy "
                "ruby-red quince paste (dulce de membrillo) or sweet potato jam."
            ),
            (
                "Low golden shortbread tea tart with characteristic open crosshatch pastry grid revealing bright fruit jam "
                "and coconut-rimmed crust."
            ),
            (
                "Classic Rioplatense merienda pastry pie ideal with mate, showcasing crisp lattice ribbons over sweet membrillo."
            ),
            (
                "Pasta frola tradicional con enrejado de masa dorada sobre relleno brillante de dulce de membrillo o batata."
            ),
        ],
    },
    "torta_rogel": {
        "ingredients": [
            "crispy thin blistered baked puff-like pastry discs (8 to 12 layers)",
            "thick glossy caramel Argentine dulce de leche repostero",
            "pillowy white toasted Italian meringue dome topping",
            "golden-browned torch peaks",
            "egg yolk flour dough baked crisp into thin rounds",
        ],
        "preparations": [
            "stacked high by alternating crisp wafer-thin pastry rounds with thick ribbons of dark dulce de leche",
            "enrobed across the top with abundant swirled white Italian meringue",
            "lightly torched and cut into towering multi-layered wedges showing crisp biscuit strata",
        ],
        "descriptions": [
            (
                "Monumental Argentine torta Rogel featuring many thin crunchy baked pastry crackers layered thickly with dark "
                "dulce de leche and crowned by toasted white meringue."
            ),
            (
                "Layered Buenos Aires alfajor cake cut tall to expose stacked crisp biscuit layers oozing glossy dulce de leche "
                "under white meringue waves."
            ),
            (
                "Festive Argentine mille-feuille dessert pie contrasting crunchy golden pastry sheets with rich caramel filling."
            ),
            (
                "Torta Rogel argentina con múltiples discos crocantes de masa finita, dulce de leche repostero y merengue."
            ),
        ],
    },
    "selva_negra": {
        "ingredients": [
            "moist dark chocolate sponge cake layers",
            "fluffy white sweetened whipped cream (crema chantilly)",
            "bright red whole sour cherries in kirsch syrup",
            "shaved dark chocolate curls coating the sides and top",
            "light cherry kirsch liqueur soak",
        ],
        "preparations": [
            "stacked in alternating tiers of dark cocoa sponge, thick white whipped cream, and juicy red cherries",
            "covered with snow-white whipped cream piped rosettes crowned by bright red cherries",
            "showered generously in dark chocolate curls",
        ],
        "descriptions": [
            (
                "Classic Black Forest gateau (Torta Selva Negra): dark chocolate sponge cake layered with fluffy white "
                "whipped cream, whole red cherries, and abundant shaved chocolate curls."
            ),
            (
                "Slice of Selva Negra cake highlighting striking contrast between white chantilly cream layers, ruby cherries, "
                "and dark cocoa sponge."
            ),
            (
                "German Schwarzwälder Kirschtorte topped with piped whipped cream crowns and bright cherries."
            ),
            (
                "Torta Selva Negra clásica de bizcochuelo de chocolate, crema chantilly blanca, cerezas rojas y virutas."
            ),
        ],
    },
    "tres_leches": {
        "ingredients": [
            "light airy golden vanilla sponge cake soaked in three milks",
            "evaporated milk, condensed milk, and heavy cream soak",
            "billowy white whipped cream frosting across the top",
            "ground cinnamon dusting and fresh strawberries or maraschino cherry",
            "whipped eggs, flour, and vanilla extract sponge",
        ],
        "preparations": [
            "baked into a tender airy sponge pierced and drenched in rich sweetened three-milk mixture",
            "frosted cleanly in fluffy white chantilly cream dusted lightly with cinnamon",
            "served chilled on plates showing milky pooled glaze around the base",
        ],
        "descriptions": [
            (
                "Latin American tres leches cake: moist pale vanilla sponge soaked in sweetened three-milk syrup, topped with "
                "fluffy white whipped cream, ground cinnamon, and fruit."
            ),
            (
                "Square slice of creamy pastel tres leches resting in sweet milk sauce with light cinnamon sprinkle."
            ),
            (
                "Ultra-moist milk-drenched sponge dessert finished with whipped topping and berries."
            ),
            (
                "Torta Tres Leches húmeda bañada en mezcla de leches con cobertura blanca batida y toque de canela."
            ),
        ],
    },
    "apple": {
        "ingredients": [
            "whole crisp fresh red, green, or bicolored orchard apples",
            "smooth shiny natural fruit skin with stem and calyx",
            "pale juicy crisp cream-colored inner fruit flesh in halves or wedges",
            "natural crisp watery apple juice",
            "central fruit core with dark brown apple pips",
        ],
        "preparations": [
            "displayed fresh whole or cleanly sliced raw fruit showing shiny skin and juicy white crisp flesh",
            "washed orchard produce photographed in bowls, crates, or on tabletops",
        ],
        "descriptions": [
            (
                "Fresh whole and sliced crisp orchard apples (manzanas) showing smooth glossy red or green peel and clean white fruit flesh."
            ),
            (
                "Crisp ripe raw fruit apples (Red Delicious, Granny Smith, Gala) freshly harvested and plated whole or quartered."
            ),
            (
                "Healthy fresh whole apples with natural stem and dewy shiny skin on wooden or market table."
            ),
            (
                "Manzanas frescas enteras o en gajos crudos con cáscara brillante roja o verde y pulpa blanca jugosa."
            ),
        ],
    },
    "banana": {
        "ingredients": [
            "bright yellow curved ripe tropical bananas",
            "peeled creamy pale-ivory sweet banana fruit flesh",
            "clusters or halved fresh banana slices",
            "natural starchy sweet yellow banana tip",
            "soft edible pale fruit center without seeds",
        ],
        "preparations": [
            "shown in yellow ripe bunches, single peeled half-exposed bananas, or fresh sliced rounds",
            "photographed as raw fresh tropical produce with clean yellow peel",
        ],
        "descriptions": [
            (
                "Fresh ripe yellow tropical bananas shown whole in curved bunches, partially peeled, or sliced raw."
            ),
            (
                "Bright yellow Cavendish bananas and soft pale fruit slices photographed fresh on wooden board or white table."
            ),
            (
                "Ripe yellow banana bunch with slight brown sugar flecks displaying smooth peeled cream flesh."
            ),
            (
                "Bananas o plátanos amarillos maduros enteros en racimo o pelados mostrando su pulpa dulce natural."
            ),
        ],
    },
    "orange": {
        "ingredients": [
            "bright vibrant orange textured citrus fruit peel",
            "juicy segmented orange citrus wedges with white pith and translucent pulp",
            "whole navel or Valencia oranges with fresh green leaf",
            "translucent citrus juice vesicles",
            "aromatic essential oil dimpled orange skin",
        ],
        "preparations": [
            "presented whole dimpled citrus fruits beside halved cross-sections showing juicy triangular pulp segments",
            "harvested fresh raw citrus fruit on wood or market counter",
        ],
        "descriptions": [
            (
                "Fresh bright-orange citrus fruits (naranjas) shown whole with dimpled aromatic rind and halved into juicy pulp wheels."
            ),
            (
                "Ripe navel oranges freshly cut open to reveal glistening segmented orange juice vesicles."
            ),
            (
                "Whole tangy sweet Valencia oranges grouped with green citrus leaves and halved slices."
            ),
            (
                "Naranjas frescas enteras y cortadas al medio mostrando sus gajos jugosos de color naranja vibrante."
            ),
        ],
    },
    "strawberry": {
        "ingredients": [
            "bright ruby-red heart-shaped fresh strawberries",
            "tiny golden surface achenes seeds and crisp green leafy calyx cap",
            "halved juicy red berry interiors",
            "fragrant juicy ruby berry pulp",
            "fresh stem and leafy green crown",
        ],
        "preparations": [
            "piled freshly picked in rustic punnets, bowls, or halved cleanly on cutting boards",
            "displayed raw with bright green leafy crowns and vibrant red sheen",
        ],
        "descriptions": [
            (
                "Fresh glossy ruby-red strawberries (frutillas / fresas) with bright green leafy caps and visible tiny seeds."
            ),
            (
                "Ripe sweet summer berries freshly picked whole and sliced in half inside a ceramic bowl or basket."
            ),
            (
                "Close-up harvest of bright red juicy garden strawberries glistening fresh."
            ),
            (
                "Frutillas o fresas frescas de color rojo intenso brillante con cabito verde, enteras o partidas al medio."
            ),
        ],
    },
    "grapes": {
        "ingredients": [
            "plump rounded green, crimson-red, or deep purple table grapes",
            "natural woody branched grapevine cluster stems",
            "translucent juicy grape berry halves",
            "crisp thin edible grape skin with natural bloom",
            "sweet translucent seedless or seeded berry flesh",
        ],
        "preparations": [
            "arranged on branching clusters with powdery natural bloom coating",
            "served fresh in bowls or harvested bunches directly off the vine",
        ],
        "descriptions": [
            (
                "Fresh plump red, black, and green table grape clusters hanging on natural stems with delicate matte bloom."
            ),
            (
                "Sweet seedless grapes gathered in vibrant purple and emerald-green bunches inside rustic fruit bowls."
            ),
            (
                "Freshly picked vineyard grapes glistening clean as healthy raw fruit produce."
            ),
            (
                "Racimos frescos de uvas verdes, rojas o negras jugosas con cabos naturales de vid."
            ),
        ],
    },
    "watermelon": {
        "ingredients": [
            "thick striped dark-and-light green outer watermelon rind",
            "vibrant crimson-red crisp watery fruit flesh with pale rim",
            "small dark black watermelon seeds scattered across wedges",
            "crisp pale-green inner rind border",
            "refreshing high-water crimson fruit juice",
        ],
        "preparations": [
            "sliced into bright red triangular wedges, thick half-moons, or cubed chilled fruit chunks",
            "displayed whole striped green melon alongside cut scarlet slices",
        ],
        "descriptions": [
            (
                "Fresh juicy crimson watermelon (sandía) sliced into crisp red triangular wedges with dark green striped rind and black seeds."
            ),
            (
                "Refreshing red summer watermelon halves and chilled fruit cubes showcasing bright pink-red texture and green skin."
            ),
            (
                "Whole green striped watermelon paired with freshly carved red slices on wooden summer board."
            ),
            (
                "Sandía fresca cortada en cuñas rojas brillantes con cáscara verde rayada y semillas oscuras."
            ),
        ],
    },
    "pineapple": {
        "ingredients": [
            "spiky diamond-patterned golden-brown pineapple rind",
            "stiff green spiky leafy crown tuft",
            "bright sunny yellow fibrous juicy pineapple rings and spears",
            "fibrous firm cylindrical central pineapple core",
            "aromatic golden tropical fruit juice",
        ],
        "preparations": [
            "photographed whole with spiky green crown and hexagonal textured skin alongside peeled yellow slices",
            "carved raw into juicy yellow rings and spears on wooden board",
        ],
        "descriptions": [
            (
                "Tropical golden pineapple (ananá / piña) whole with stiff green crown and geometric diamond skin beside sliced bright yellow rings."
            ),
            (
                "Freshly peeled sunny yellow pineapple wedges and juicy chunks arranged beside intact spiky tropical fruit."
            ),
            (
                "Sweet aromatic raw pineapple sliced cleanly to reveal golden tangy fruit flesh."
            ),
            (
                "Ananá o piña tropical entera con corona verde espinosa y rodajas frescas de pulpa amarilla intensa."
            ),
        ],
    },
    "mango": {
        "ingredients": [
            "smooth red-green-yellow blushing oval tropical mangoes",
            "vibrant rich golden-orange juicy fibrous mango flesh",
            "scored diced mango cheek hedgehog halves",
            "flat fibrous central mango pit stone",
            "sweet aromatic tropical nectar pulp",
        ],
        "preparations": [
            "displayed whole sunset-colored skin alongside scored cross-hatched mango cheeks bursting with golden cubes",
            "served raw as freshly sliced juicy tropical fruit",
        ],
        "descriptions": [
            (
                "Ripe tropical mangoes with smooth red-gold blushing skin paired with diced golden-orange mango cheeks."
            ),
            (
                "Juicy sweet Alphonso and Tommy Atkins mangoes scored into bright saffron-orange cubes on wooden cutting board."
            ),
            (
                "Fresh whole oval mangoes and sliced golden fruit wedges ready to eat raw."
            ),
            (
                "Mangos maduros tropicales enteros de piel rojiza-dorada y cortados en dados de pulpa naranja brillante."
            ),
        ],
    },
    "dragon_fruit": {
        "ingredients": [
            "bright magenta-pink cactus fruit skin tipped with green-edged fin scales",
            "snow-white or deep magenta flesh speckled heavily with tiny black edible seeds",
            "sliced exotic tropical dragon fruit halves",
            "crisp watery mildly sweet cactus fruit flesh",
            "leathery curved green-tipped pink outer bracts",
        ],
        "preparations": [
            "halved raw to reveal striking speckled white or magenta interior studded with tiny black kiwi-like seeds",
            "plated exotic whole pink pitaya beside clean cross-section slices",
        ],
        "descriptions": [
            (
                "Exotic tropical dragon fruit (pitaya): vivid hot-pink scaly cactus peel sliced open to show seed-speckled snow-white "
                "or ruby-magenta flesh."
            ),
            (
                "Fresh cut pitahaya halves displaying unmistakable black-and-white polka-dot flesh inside flame-pink green-tipped skin."
            ),
            (
                "Ripe exotic Asian and Latin American dragon fruit plated whole and quartered."
            ),
            (
                "Pitaya o fruta del dragón exótica de piel fucsia con escamas verdes y pulpa blanca o roja llena de semillitas negras."
            ),
        ],
    },
}


def _extract_prob_map(pairs: Sequence[tuple[str, float]] | None) -> dict[str, float]:
    prob_map: dict[str, float] = {}
    if not pairs:
        return prob_map
    for raw_label, raw_prob in pairs:
        slug = normalize_label_slug(str(raw_label))
        if not slug:
            continue
        prob = float(raw_prob)
        if slug not in prob_map or prob > prob_map[slug]:
            prob_map[slug] = prob
    return prob_map


def analyze_prediction_ambiguity(
    top5: Sequence[tuple[str, float]] | None,
    vision_top3: Sequence[tuple[str, float]] | None = None,
    text_top3: Sequence[tuple[str, float]] | None = None,
    text_present: bool = False,
    available_labels: Iterable[str] | None = None,
    region_predictions: Mapping[str, Sequence[tuple[str, float]]] | None = None,
) -> AmbiguityReport:
    """Analyze prediction margins, modality disagreement, and confusable food pairs."""
    norm_top5: list[tuple[str, float]] = []
    for raw_lbl, raw_prob in top5 or ():
        slug = normalize_label_slug(str(raw_lbl))
        if slug:
            norm_top5.append((slug, float(raw_prob)))

    if not norm_top5:
        return AmbiguityReport(
            top1_label="",
            top1_prob=0.0,
            top2_label="",
            top2_prob=0.0,
            margin=1.0,
            is_low_confidence=True,
            is_close_margin=False,
            modality_conflict=False,
            matched_pair=None,
        )

    top1_label, top1_prob = norm_top5[0]
    top2_label, top2_prob = norm_top5[1] if len(norm_top5) >= 2 else ("", 0.0)
    margin = max(0.0, top1_prob - top2_prob) if len(norm_top5) >= 2 else 1.0
    is_low_confidence = top1_prob < 0.60
    is_close_margin = len(norm_top5) >= 2 and margin < 0.25 and top2_prob >= 0.15

    norm_avail = {
        slug
        for lbl in (available_labels or ())
        if (slug := normalize_label_slug(str(lbl)))
    }
    if norm_avail:
        eligible_pairs = [
            pair for pair in CONFUSABLE_PAIRS if pair.classes[0] in norm_avail and pair.classes[1] in norm_avail
        ]
    else:
        eligible_pairs = list(CONFUSABLE_PAIRS)

    vis_map = _extract_prob_map(vision_top3)
    txt_map = _extract_prob_map(text_top3)
    top5_map = _extract_prob_map(norm_top5)

    region_max_map: dict[str, float] = {}
    if region_predictions:
        for reg_pairs in region_predictions.values():
            for raw_lbl, raw_prob in reg_pairs or ():
                slug = normalize_label_slug(str(raw_lbl))
                if not slug:
                    continue
                prob = float(raw_prob)
                if prob > region_max_map.get(slug, 0.0):
                    region_max_map[slug] = prob

    vis_top1 = normalize_label_slug(str(vision_top3[0][0])) if vision_top3 else ""
    txt_top1 = normalize_label_slug(str(text_top3[0][0])) if text_top3 else ""
    modality_conflict = bool(text_present and vis_top1 and txt_top1 and vis_top1 != txt_top1)

    matched_pair: ConfusablePair | None = None

    # 1. Exact Top-1 + Top-2 match
    if top2_label:
        top_pair = {top1_label, top2_label}
        for pair in eligible_pairs:
            if set(pair.classes) == top_pair and top2_prob >= 0.03 and (top2_prob >= 0.08 or top1_prob < 0.85):
                matched_pair = pair
                break

    # 2a. Partner present in full-frame top5 / vision_top3 / text_top3
    if matched_pair is None and top1_prob < 0.90:
        best_partner_prob = 0.0
        for pair in eligible_pairs:
            if top1_label not in pair.classes:
                continue
            partner = pair.classes[1] if top1_label == pair.classes[0] else pair.classes[0]
            partner_prob = max(
                top5_map.get(partner, 0.0),
                vis_map.get(partner, 0.0),
                txt_map.get(partner, 0.0),
            )
            if partner_prob >= 0.05 and partner_prob > best_partner_prob:
                best_partner_prob = partner_prob
                matched_pair = pair

    # 2b. Spatial crop evidence for high-visual-overlap confusable lookalikes (e.g. milanesa vs fish_and_chips)
    if matched_pair is None and top1_prob < 0.90 and region_max_map:
        best_reg_prob = 0.0
        for pair in eligible_pairs:
            if not pair.high_visual_overlap or top1_label not in pair.classes:
                continue
            partner = pair.classes[1] if top1_label == pair.classes[0] else pair.classes[0]
            reg_prob = region_max_map.get(partner, 0.0)
            if reg_prob >= 0.12 and reg_prob > best_reg_prob:
                best_reg_prob = reg_prob
                matched_pair = pair

    # 3. High-overlap solo-image fallback
    if matched_pair is None and (not text_present) and top1_prob < 0.75:
        for pair in eligible_pairs:
            if pair.high_visual_overlap and top1_label in pair.classes:
                matched_pair = pair
                break

    return AmbiguityReport(
        top1_label=top1_label,
        top1_prob=top1_prob,
        top2_label=top2_label,
        top2_prob=top2_prob,
        margin=margin,
        is_low_confidence=is_low_confidence,
        is_close_margin=is_close_margin,
        modality_conflict=modality_conflict,
        matched_pair=matched_pair,
    )


def serialize_ambiguity_report(report: AmbiguityReport) -> dict[str, Any]:
    """Convert AmbiguityReport into a JSON-serializable dict for Gradio state."""
    payload: dict[str, Any] = {
        "top1_label": report.top1_label,
        "top1_prob": round(float(report.top1_prob), 6),
        "top2_label": report.top2_label,
        "top2_prob": round(float(report.top2_prob), 6),
        "margin": round(float(report.margin), 6),
        "is_low_confidence": bool(report.is_low_confidence),
        "is_close_margin": bool(report.is_close_margin),
        "modality_conflict": bool(report.modality_conflict),
    }
    if report.matched_pair is not None:
        pair = report.matched_pair
        payload.update(
            {
                "pair_id": pair.pair_id,
                "title_es": pair.title_es,
                "question_es": pair.question_es,
                "options": [
                    {
                        "slug": opt.slug,
                        "button_label_es": opt.button_label_es,
                        "short_cue_es": opt.short_cue_es,
                        "prompt_en": opt.prompt_en,
                        "gemma_check_es": opt.gemma_check_es,
                    }
                    for opt in pair.options
                ],
            }
        )
    else:
        payload["options"] = []
    return payload


def format_gemma_disambiguation_guidance(report: AmbiguityReport) -> str:
    """Format visual verification instructions for Gemma 4 when top classes are confusable."""
    if report.matched_pair is not None:
        pair = report.matched_pair
        opt0, opt1 = pair.options
        return (
            f"ATENCIÓN — Par visualmente confuso detectado ({pair.title_es}):\n"
            f"- {opt0.gemma_check_es}\n"
            f"- {opt1.gemma_check_es}\n"
            "Mira directamente la foto para buscar esos ingredientes decisivos y dile al usuario con claridad "
            "cuál de los dos platos es el que realmente se ve en la imagen."
        )
    if report.is_close_margin and report.top1_label and report.top2_label:
        return (
            "ATENCIÓN — Margen cerrado en el clasificador: "
            f"`{report.top1_label}` ({report.top1_prob * 100:.1f}%) vs. "
            f"`{report.top2_label}` ({report.top2_prob * 100:.1f}%). "
            "Compara visualmente ambos candidatos en la foto para ayudar al usuario a desempatar."
        )
    return ""


def build_disambiguation_query(base_translated_text: str, option_prompt_en: str) -> str:
    """Combine a disambiguating English ingredient prompt with any existing translated clues."""
    clue = str(option_prompt_en or "").strip()
    existing = str(base_translated_text or "").strip()
    if not existing:
        return clue
    if not clue:
        return existing
    if clue.lower() in existing.lower():
        return existing
    return f"{clue} | {existing}"


CULINARY_DESCRIPTIONS_ES: dict[str, str] = {
    "alfajores": (
        "**Alfajores:** Dos tapitas tiernas de maicena o masa de manteca/cacao rellenas con abundante dulce de leche espeso, "
        "con coco rallado en el borde o baño de chocolate. **Diferencia clave:** a diferencia de los macarons franceses, "
        "su masa es quebrada/mate (no merengue liso brillante de almendras) y lleva dulce de leche marrón."
    ),
    "asado": (
        "**Asado:** Cortes vacunos argentinos/uruguayos (tira de asado con hueso, vacío, entraña) asados lentamente a las brasas "
        "de leña o carbón solo con sal gruesa y acompañados de chimichurri. **Diferencia clave:** presenta cortes con hueso y costra "
        "ahumada de parrilla, a diferencia de un medallón chico de `filet_mignon` sellado en sartén."
    ),
    "beef_carpaccio": (
        "**Carpaccio de carne:** Láminas crudas finísimas y traslúcidas de lomo vacuno servidas planas con aceite de oliva, limón, "
        "rúcula, alcaparras y escamas de parmesano. **Diferencia clave:** es carne en lonjas planas muy delgadas, no picada en torre como el tartare."
    ),
    "beef_tartare": (
        "**Steak tartare:** Carne vacuna cruda picada a cuchillo en cubitos y moldeada en cilindro, condimentada con alcaparras, "
        "mostaza, cebolla y coronada con yema cruda. **Diferencia clave:** textura granulada picada en torre, nunca láminas finas planas."
    ),
    "beignets": (
        "**Beignets:** Cuadrados o almohadillas fritas e infladas estilo Nueva Orleans sepultadas bajo una capa espesa de azúcar impalpable blanco. "
        "**Diferencia clave:** a diferencia del `pao_de_queijo` brasileño (redondo, horneado y salado), son fritos, cuadrados y cubiertos de azúcar blanco."
    ),
    "cazuela": (
        "**Cazuela chilena:** Caldo ligero y transparente servido en bol hondo con presas enteras de carne o pollo con hueso, papa entera, "
        "trozo grande de zapallo y rodaja gruesa de choclo. **Diferencia clave:** caldo liviano con ingredientes separados y enteros, no un guiso espeso y cremoso como el locro."
    ),
    "choripan": (
        "**Choripán:** Chorizo parrillero abierto en mariposa dentro de un pan francés o marraqueta crujiente con chimichurri o criolla. "
        "**Diferencia clave:** el pan es rústico/crujiente y la carne es embutido grueso de parrilla con hierbas, sin palta molida ni salchicha vienesa lisa."
    ),
    "chorizo": (
        "**Chorizo:** Embutido de cerdo condimentado con pimentón y ajo servido asado o en rodajas sobre tabla/plato. "
        "**Diferencia clave:** va suelto sin pan (si está dentro de pan es `choripan`) y tiene tono rojizo/tostado más claro que la `morcilla` negra."
    ),
    "completo": (
        "**Completo chileno:** Pan suave largo con vienesa cubierto generosamente con palta verde molida, tomate picado en cubos, mayonesa abundante "
        "o chucrut (estilo italiano). **Diferencia clave:** frente al `hot_dog` clásico (solo mostaza/kétchup), destacan las capas abundantes de palta y mayo."
    ),
    "cookies": (
        "**Galletas / Cookies:** Discos planos individuales horneados en bandeja con manteca, azúcar y chips de chocolate o chispas. "
        "**Diferencia clave:** galleta simple plana sin doble tapa ni relleno espeso de dulce de leche como un alfajor."
    ),
    "coxinha": (
        "**Coxinha:** Bocado brasileño frito moldeado en forma cónica de gota o muslito con masa cocida de caldo, pollo desmenuzado y queso catupiry. "
        "**Diferencia clave:** forma punteaguda de lágrima e interior fibroso de pollo, frente a los cilindros ovalados de bechamel blanca de las croquetas."
    ),
    "croquetas": (
        "**Croquetas:** Cilindros u óvalos dorados cubiertos de pan rallado fino crujiente con centro muy cremoso de salsa bechamel y jamón o pollo. "
        "**Diferencia clave:** extremos redondeados parejos y centro lácteo claro, sin forma de gota ni interior verde de garbanzo como el falafel."
    ),
    "dumplings": (
        "**Dumplings:** Masitas rellenas de cerdo, camarón o verduras cocidas al vapor en canasta de bambú o hervidas. "
        "**Diferencia clave:** envoltorio blando y parejo en toda su superficie, sin la cara inferior plana tostada/crujiente típica de las `gyoza`."
    ),
    "empanadas": (
        "**Empanadas:** Masa horneada o frita en forma de media luna cerrada con repulgue trenzado o marcas de tenedor, rellena de pino/carne, pollo o queso. "
        "**Diferencia clave:** forma de media luna con borde trenzado, distinta al triángulo hindú con papa y curry de la `samosa`."
    ),
    "falafel": (
        "**Falafel:** Bolitas o medallones fritos de garbanzo molido con perejil y cilantro, de corteza rugosa oscura e interior verde intenso. "
        "**Diferencia clave:** textura granulosa de legumbre e interior verde de hierbas, sin rebozado fino de pan rallado ni bechamel blanca."
    ),
    "feijoada": (
        "**Feijoada:** Guiso brasileño espeso de porotos negros cocidos lentamente con costillas de cerdo ahumadas y chorizos, servido con arroz blanco, "
        "farofa crocante, col rizada y rodajas de naranja. **Diferencia clave:** color negro intenso por los frijoles negros con naranja al costado."
    ),
    "fish_and_chips": (
        "**Fish and Chips:** Plato británico de pub con filete grueso de pescado blanco escamoso (bacalao/merluza) envuelto en rebozado inflado a la cerveza "
        "(*beer batter*), acompañado de papas gruesas, salsa tártara cremosa o puré de arvejas. **Diferencia clave:** filete grueso de pescado blanco en lascas con masa lisa inflada, no carne/pollo plano en pan rallado fino."
    ),
    "french_fries": (
        "**Papas fritas:** Bastones dorados y crujientes de papa frita servidos secos con sal (o dip aparte). "
        "**Diferencia clave:** papas secas sueltas sin salsa marrón gravy ni queso en cuajada (`poutine`), y sin filete rebozado grande (`fish_and_chips`)."
    ),
    "fried_calamari": (
        "**Rabas / Calamares fritos:** Aros y pequeños tentáculos de calamar rebozados ligeramente en harina y fritos hasta quedar dorados y crocantes, con limón y salsa marinara. "
        "**Diferencia clave:** fritura crujiente seca en aros, muy distinta al pulpo hervido sin rebozar con pimentón del `pulpo_a_la_gallega`."
    ),
    "gazpacho": (
        "**Gazpacho andaluz:** Sopa fría española licuada completamente en crudo de tomate maduro, pepino, pimiento, ajo, vinagre de Jerez y aceite de oliva, "
        "servida fría con picadillo o crutones. **Diferencia clave:** textura líquida fría rojo-anaranjada cruda (no crema tibia espesa de mariscos)."
    ),
    "guiso_de_lentejas": (
        "**Guiso de lentejas:** Cazuela argentina invernal de lentejas marrones tiernas guisadas en salsa de tomate y pimentón con chorizo colorado en rodajas, "
        "panceta, cubos de papa, carne y zanahoria. **Diferencia clave:** abundantes granos pequeños y planos de lentejas marrones, sin fideos (`guiso_de_fideos`), "
        "sin callos blancos (`guiso_de_mondongo`) ni base amarilla espesa de zapallo/maíz (`locro`)."
    ),
    "guiso_de_fideos": (
        "**Guiso de fideos:** Guiso casero de olla con fideos cortos (coditos, tirabuzones, moñitos o mostacholes) cocidos directamente en un caldo rojizo espeso "
        "de tomate con cubos de carne vacuna, papa y morrón. **Diferencia clave:** fideos cortos inmersos en salsa/caldo jugoso con papa, distinto de los fideos largos "
        "escurridos (`spaghetti_bolognese`) y sin lentejas ni garbanzos."
    ),
    "guiso_de_mondongo": (
        "**Guiso de mondongo:** Estofado rioplatense e hispano de mondongo/callos vacunos cortados en tiras, garbanzos, chorizo colorado y papas en salsa roja "
        "condimentada con pimentón, ajo y laurel. **Diferencia clave:** tiras claras de mondongo con textura de panal y garbanzos redondos beige, nunca lentejas marrones "
        "(`guiso_de_lentejas`) ni maíz blanco molido (`locro`)."
    ),
    "gyoza": (
        "**Gyozas:** Empanadillas japonesas delgadas en media luna selladas en sartén con base plana dorada/crocante (*potstickers*) y lomo cocido al vapor. "
        "**Diferencia clave:** base claramente tostada y crujiente frente a dumplings cocidos totalmente al vapor."
    ),
    "hot_dog": (
        "**Hot Dog clásico:** Salchicha frankfurter en pan largo blando con hilos de mostaza amarilla, kétchup, cebolla o relish. "
        "**Diferencia clave:** sin montañas de palta verde molida ni capa abundante de tomate picado y mayo como el `completo` chileno."
    ),
    "lasagna": (
        "**Lasaña:** Capas horizontales alternadas de láminas de pasta, salsa boloñesa de tomate con carne, ricotta/bechamel y queso mozzarella gratinado al horno. "
        "**Diferencia clave:** estratos visibles de pasta plana y salsa roja, a diferencia del techo surcado de puré de papas del `shepherd_s_pie`."
    ),
    "locro": (
        "**Locro criollo:** Guiso denso, espeso y amarillo-naranja de maíz blanco partido, zapallo deshecho, porotos, panceta, carne y chorizo colorado, "
        "rematado con salsita roja picante y verdeo. **Diferencia clave:** consistencia cremosa/espesa de maíz y zapallo pisado, no caldo transparente (`cazuela`)."
    ),
    "macarons": (
        "**Macarons:** Pequeñas tapitas francesas redondas de merengue de harina de almendras con superficie lisa brillante, volado rizado en el borde (pie) "
        "y relleno fino entre colores pastel. **Diferencia clave:** merengue liso y colorido, nunca galleta quebrada con dulce de leche y coco (`alfajores`)."
    ),
    "milanesa": (
        "**Milanesa clásica:** Filete fino de carne vacuna (nalga, peceto, cuadril) o pollo tiernizado, pasado por huevo con ajo y perejil y pan rallado fino, "
        "frito o al horno y servido **descubierto** con limón. **Diferencia clave:** costra arenosa fina de pan rallado adherida a carne o pollo plano, sin rebozado inflado ni pescado blanco escamoso (`fish_and_chips`)."
    ),
    "milanesa_napolitana": (
        "**Milanesa a la napolitana:** Milanesa crujiente cubierta al estilo pizza con salsa de tomate roja, jamón cocido, queso mozzarella/cremoso gratinado y orégano. "
        "**Diferencia clave:** siempre lleva salsa de tomate y queso derretido encima cubriendo la costra empanada."
    ),
    "morcilla": (
        "**Morcilla:** Embutido oscuro/negro a base de sangre condimentada, cebolla, especias y a veces arroz (estilo Burgos), asado a la parrilla o en rodajas. "
        "**Diferencia clave:** color negro intenso por fuera y oscuro por dentro, distinto al color rojizo de pimentón del `chorizo`."
    ),
    "omelette": (
        "**Omelette:** Tortilla delgada y esponjosa de huevo batido cocida rápido en sartén y doblada en media luna alrededor de queso, jamón o champiñones. "
        "**Diferencia clave:** huevo fino doblado sobre relleno, sin la altura ni las capas de láminas de papa de la `tortilla_de_patatas`."
    ),
    "pancakes": (
        "**Panqueques (Pancakes):** Discos tiernos, redondos y lisos apilados en torre con manteca y miel de maple o frutas. "
        "**Diferencia clave:** superficie pareja hecha en plancha sin huecos profundos en rejilla como los `waffles`."
    ),
    "pao_de_queijo": (
        "**Pão de queijo:** Bollitos brasileños horneados hechos con almidón de yuca/tapioca y queso Minas o parmesano, de corteza dorada moteada y miga elástica. "
        "**Diferencia clave:** salados, redondos y horneados, nunca fritos cuadrados cubiertos de azúcar impalpable (`beignets`)."
    ),
    "pastel_de_choclo": (
        "**Pastel de choclo:** Budín chileno horneado en paila de greda con pino de carne picada, pollo, aceitunas negras, pasas y huevo duro debajo de una costra gruesa de maíz molido dulce con albahaca. "
        "**Diferencia clave:** cobertura dorada de puré granuloso de maíz amarillo, no papa blanca (`shepherd_s_pie`)."
    ),
    "pho": (
        "**Sopa Pho:** Sopa vietnamita de caldo muy claro y transparente aromatizado con anís estrellado y jengibre, fideos blancos planos de arroz, carne fina y hierbas frescas (albahaca, lima, brotes). "
        "**Diferencia clave:** caldo liviano traslúcido y fideos blancos planos de arroz frente al caldo opaco, huevo y fideos amarillos del `ramen`."
    ),
    "poutine": (
        "**Poutine canadiense:** Papas fritas gruesas bañadas completamente en salsa gravy marrón oscura caliente y trozos de queso blanco en cuajada (*cheese curds*). "
        "**Diferencia clave:** siempre combina gravy marrón oscuro y queso blanco visible sobre las papas."
    ),
    "pulpo_a_la_gallega": (
        "**Pulpo a la gallega:** Medallones tiernos de tentáculo de pulpo hervido sin rebozar (con ventosas visibles), dispuestos sobre papas hervidas en tabla de madera con pimentón rojo y aceite de oliva. "
        "**Diferencia clave:** pulpo hervido al natural con pimentón rojo, nunca aros rebozados y fritos (`fried_calamari`)."
    ),
    "ramen": (
        "**Ramen:** Sopa japonesa de fideos amarillos elásticos de trigo en caldo sabroso (tonkotsu, miso o shoyu), con huevo ajitama partido, láminas gruesas de panceta chashu y alga nori. "
        "**Diferencia clave:** fideos de trigo amarillentos y caldo concentrado con huevo, muy distinto al caldo claro con brotes del `pho`."
    ),
    "samosa": (
        "**Samosa:** Pastelillo triangular/piramidal de masa fina burbujeante frita relleno de papa especiada con arvejas y curry hindú. "
        "**Diferencia clave:** geometría en triángulo o cono con chutneys, frente a la media luna con repulgue de las `empanadas`."
    ),
    "sashimi": (
        "**Sashimi:** Cortes puros y gruesos de pescado crudo fresco (salmón, atún) servidos sobre rábano daikon rallado con wasabi y soja. "
        "**Diferencia clave:** no incluye absolutamente nada de arroz ni rollos de alga (`sushi`)."
    ),
    "shepherd_s_pie": (
        "**Pastel de papa (Shepherd's pie):** Cazuela horneada de carne picada con cebolla, arvejas, zanahorias y salsa jugosa cubierta totalmente por una capa gruesa de puré de papas surcado y dorado. "
        "**Diferencia clave:** techo de puré de papa blanco/dorado (sin láminas de pasta como la `lasagna` ni costra dulce de maíz como el `pastel_de_choclo`)."
    ),
    "spaghetti_bolognese": (
        "**Spaghetti a la boloñesa:** Pasta larga servida con ragú rojo espeso de tomate, carne vacuna picada, cebolla, zanahoria y hierbas italianas. "
        "**Diferencia clave:** salsa roja de tomate y carne molida, frente a la salsa blanca/amarilla con huevo y panceta de `spaghetti_carbonara`."
    ),
    "spaghetti_carbonara": (
        "**Spaghetti a la carbonara:** Pasta italiana ligada con emulsión cremosa de yema de huevo, queso pecorino o parmesano, pimienta negra molida y trozos crujientes de guanciale o panceta. "
        "**Diferencia clave:** salsa pálida cremosa sin tomate ni salsa roja de carne (`spaghetti_bolognese`)."
    ),
    "sushi": (
        "**Sushi:** Piezas japonesas que combinan arroz blanco avinagrado ya sea envuelto en alga nori (rolls/maki) o presionado en bolitas bajo pescado crudo (nigiri). "
        "**Diferencia clave:** la presencia visible de arroz blanco distingue inmediatamente al sushi del `sashimi`."
    ),
    "tortilla_de_patatas": (
        "**Tortilla de papas / española:** Torta redonda gruesa cuajada en sartén repleta de rodajas tiernas de papa confitadas en aceite de oliva, huevo y cebolla, cortada en cuñas altas. "
        "**Diferencia clave:** gruesa y densa en láminas de papa, nunca delgada y doblada como el `omelette`."
    ),
    "waffles": (
        "**Waffles:** Masas horneadas en wafflera con profundo relieve cuadriculado en forma de panal, servidas con frutas, crema batida o miel. "
        "**Diferencia clave:** celdas cuadradas profundas inconfundibles frente a discos lisos de `pancakes`."
    ),
    "polenta_argentina": (
        "**Polenta argentina:** Puré liso y cremoso de harina de maíz amarilla cocida, cubierto con abundante tuco rojo de carne, queso fresco/mozzarella derretido y queso rallado. "
        "**Diferencia clave:** masa amarilla lisa homogénea, distinta del `locro` criollo que tiene granos enteros de maíz blanco y porotos."
    ),
    "papas_al_horno": (
        "**Papas al horno:** Gajos, cubos o rodajas gruesas de papa asadas en bandeja con aceite de oliva, romero, ajo y cáscara tostada. "
        "**Diferencia clave:** cortes gruesos irregulares con bordes dorados de horno y hierbas, no bastones delgados fritos (`french_fries`)."
    ),
    "batatas_fritas": (
        "**Batatas fritas:** Bastones crocantes fritos de batata o camote dulce con su color naranja/cobre intenso y puntas ligeramente caramelizadas. "
        "**Diferencia clave:** su tono naranja vibrante inconfundible las separa de las `french_fries` amarillo pálido de papa común."
    ),
    "canelones": (
        "**Canelones:** Tubos cilíndricos enrollados rellenos de carne o ricotta y verdura, bañados en salsa mixta (bechamel blanca y tuco rojo) y gratinados con queso. "
        "**Diferencia clave:** rollos cilíndricos individuales dispuestos lado a lado, no capas planas horizontales de `lasagna`."
    ),
    "sorrentinos": (
        "**Sorrentinos:** Pasta fresca argentina de gran tamaño en forma de discos redondos, altos y abombados rellenos de jamón/mozzarella o ricotta, cubiertos de salsa rosa o tuco. "
        "**Diferencia clave:** son más grandes, redondos y lisos que los `ravioli` cuadrados con borde dentado."
    ),
    "fettuccine_alfredo": (
        "**Fettuccine Alfredo:** Cintas anchas y planas de pasta envueltas en una salsa blanca sedosa y brillante de manteca, crema y queso parmesano rallado. "
        "**Diferencia clave:** cintas anchas blancas sin panceta/yema picada como la `spaghetti_carbonara`."
    ),
    "penne_arrabbiata": (
        "**Penne all'arrabbiata:** Tubos cortos rayados cortados en diagonal con salsa roja picante de tomate, ajo laminado, ají peperoncino y perejil fresco. "
        "**Diferencia clave:** tubos cortos estriados en salsa roja liviana picante sin crema ni carne picada gruesa."
    ),
    "spaghetti_pesto": (
        "**Spaghetti al pesto:** Fideos largos bañados en vibrante salsa verde esmeralda de albahaca fresca, aceite de oliva, piñones y queso parmesano. "
        "**Diferencia clave:** color verde intenso inconfundible."
    ),
    "tortellini": (
        "**Tortellini:** Pequeños anillos doblados de pasta rellena unidos en sus extremos, servidos con salsa de crema, manteca y salvia o en caldo claro. "
        "**Diferencia clave:** silueta cerrada de anillo con pliegue central frente a los cuadrados planos de `ravioli`."
    ),
    "tagliatelle": (
        "**Tagliatelle:** Cintas largas planas de pasta fresca dorada al huevo cortadas en tiras de unos 7 mm, servidas con ragú clásico o salsa de hongos. "
        "**Diferencia clave:** cintas planas doradas anchas frente a hilos redondos de `spaghetti`."
    ),
    "chocotorta": (
        "**Chocotorta:** Torta heladera argentina en capas rectas alternadas de galletitas chocolinas negras embebidas en café y relleno color caramelo de dulce de leche y queso crema. "
        "**Diferencia clave:** relleno marrón uniforme de dulce de leche entre láminas oscuras de galletita, no crema blanca de mascarpone (`tiramisu`)."
    ),
    "lemon_pie": (
        "**Lemon Pie:** Tarta de masa sablée crocante con relleno brillante amarillo intenso de crema ácida de limón y picos altos de merengue italiano tostado. "
        "**Diferencia clave:** contraste nítido amarillo limón abajo y merengue blanco tostado arriba."
    ),
    "pasta_frola": (
        "**Pasta frola:** Tarta baja mantecosa con clásico enrejado abierto de tiras cruzadas dejando visible mermelada brillante roja de membrillo o batata. "
        "**Diferencia clave:** tiras abiertas en rejilla con dulce rojo rubí liso, distinta del relleno de trozos de manzana de `apple_pie`."
    ),
    "torta_rogel": (
        "**Torta Rogel:** Torre alta de muchos discos finísimos y crocantes de masa neutra alternados con abundante dulce de leche repostero y coronada de merengue italiano. "
        "**Diferencia clave:** numerosas láminas crocantes horizontales tipo milhojas con dulce de leche y copete de merengue."
    ),
    "selva_negra": (
        "**Torta Selva Negra:** Bizcochuelo de chocolate en capas rellenas de crema chantilly blanca, cerezas rojas enteras y abundante lluvia de virutas de chocolate oscuro. "
        "**Diferencia clave:** crema chantilly blanca y cerezas rojas contrastando entre bizcocho oscuro."
    ),
    "tres_leches": (
        "**Torta Tres Leches:** Bizcochuelo esponjoso claro embebido en mezcla dulce de tres leches, cubierto con crema batida blanca, canela y fruta fresca. "
        "**Diferencia clave:** miga húmeda pálida en charco de leche con cobertura blanca aireada."
    ),
    "apple": "**Manzana fresca:** Fruta fresca entera o cortada de cáscara brillante roja o verde y pulpa blanca firme y jugosa.",
    "banana": "**Banana / Plátano:** Fruta tropical alargada curva de cáscara amarilla madura o pelada con pulpa crema.",
    "orange": "**Naranja:** Cítrico redondo anaranjado de cáscara rugosa o partido mostrando gajos jugosos de pulpa naranja.",
    "strawberry": "**Frutillas / Fresas:** Frutas pequeñas rojo rubí brillantes con cabito de hojas verdes y diminutas semillas superficiales.",
    "grapes": "**Uvas:** Racimos de frutas redondas jugosas verdes, rojas o violetas sobre cabos naturales de vid.",
    "watermelon": "**Sandía:** Melón grande de cáscara verde rayada abierto mostrando pulpa roja acuosa brillante y semillas oscuras.",
    "pineapple": "**Ananá / Piña:** Fruta tropical de piel geométrica dorada, corona de hojas verdes rígidas y rodajas amarillas brillantes.",
    "mango": "**Mango:** Fruta tropical ovalada de piel rojiza-amarilla y pulpa naranja brillante cortada en dados jugosos.",
    "dragon_fruit": "**Pitaya / Fruta del dragón:** Fruta exótica de piel fucsia con brácteas verdes e interior blanco o magenta repleto de semillitas negras.",
}


def format_culinary_reference_notes(
    candidate_slugs: Iterable[str],
    *,
    available_labels: Iterable[str] | None = None,
) -> str:
    """Format verified Spanish culinary reference definitions for matching dish slugs."""
    allowed: set[str] | None = None
    if available_labels is not None:
        allowed = {
            norm
            for lbl in available_labels
            if (norm := normalize_label_slug(str(lbl)))
        }
    seen: list[str] = []
    seen_set: set[str] = set()
    for raw_slug in candidate_slugs:
        slug = normalize_label_slug(str(raw_slug))
        if not slug or slug in seen_set or slug not in CULINARY_DESCRIPTIONS_ES:
            continue
        if allowed and slug not in allowed:
            continue
        seen_set.add(slug)
        seen.append(slug)

    if not seen:
        return ""
    lines = [f"- {CULINARY_DESCRIPTIONS_ES[slug]}" for slug in seen]
    return "Referencia culinaria verificada:\n" + "\n".join(lines)

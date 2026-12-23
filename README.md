# 🍽️ Food-101 Multimodal Lab

[![CI](https://github.com/Mts283/Investigation-Multimodal-CNN/actions/workflows/ci.yml/badge.svg)](https://github.com/Mts283/Investigation-Multimodal-CNN/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Laboratorio completo de **clasificación multimodal de comidas** (imagen + texto) sobre **UPMC Food-101** ampliado a **150 categorías** (**101** internacionales + **49** clases adicionales entre platos regionales hispanos y sudamericanos, pastas, tortas y postres, guarniciones y frutas frescas). Combina un estudio de ablación reproducible en PyTorch con una aplicación local en **Gradio 6.32** de 3 pestañas asistida por **Gemma 4 vía Ollama**, detección espacial de platos combinados (**A + B + C + D**), búsqueda web ciega anti-alucinación y un ciclo continuo de *post-training* respaldado en **SQLite + BLOBs**.

---

## ✨ Características Principales

- **Fusión Multimodal Adaptativa (GMU):** En lugar de promediar probabilidades de forma estática, la *Gated Multimodal Unit* calcula canal por canal una compuerta `z = sigmoid(W_z [z_v; z_t])` para priorizar imagen o texto según la calidad de cada entrada, tolera consultas solo con foto (`z_t = 0`), incorpora atajo residual Stage-1 (`use_stage1_shortcut`), pérdida de margen para pares confusos (`confusable_margin_weight=0.15`) y minería de negativos difíciles (`hard_negative_weight=0.25`).
- **Codificadores de Dos Etapas optimizados para GPUs de 6 GB VRAM:**
  - **Visión:** `convnext_tiny` con `MultiScaleSpatialHead` (`multiscale_attn`, `finetune_textures`, `288x288`, `channels_last`, `bfloat16`/`fp16`) y `CompositionalAttributeModule` para predecir **32 atributos visuales** (`src/visual_attributes.py`).
  - **Texto multilingüe:** `microsoft/mdeberta-v3-base` (`multilingual_pro`) con adaptadores **LoRA QKVO** (`r=16`, `alpha=32`), `AttentiveTextPooler`, `MultiSampleDropoutHead`, cabeza auxiliar de 32 atributos textuales, `text_word_dropout=0.12` y **`gradient_checkpointing` activado por defecto** (reduciendo el pico de VRAM en fine-tuning conjunto de 5,320.1 MB a 3,498.9 MB).
- **Composición Espacial de Platos (`src/plate_composition.py`):** Combina TTA horizontal sobre el encuadre completo con un escaneo en lote de 8 recortes regionales (mitades y cuadrantes) para detectar platos combinados reales (**A + B + C + D**, por ejemplo `Milanesa + Papas fritas` o `Asado + Chorizo + Morcilla`), distinguiendo guarniciones, acompañamientos compartidos, postres/frutas y aplicando reglas de exclusión mutua.
- **Desambiguación y Búsqueda Web Ciega (`src/disambiguation.py`, `src/web_research.py`):** Desempata **35 pares visualmente cercanos** (`CONFUSABLE_PAIRS`) con pistas en 1 clic, **49 perfiles culinarios extra** y **72 fichas de referencia en español**, además de búsqueda web ciega en tiempo real (Wikipedia ES/EN, TheMealDB, Google News RSS o Google CSE/Tavily opcionales) **sin mostrar la foto** a Gemma 4 antes del clasificador y con guardas anti-regresión (`should_accept_web_refinement`).
- **Interfaz Gradio 6.32 de 3 Pestañas y Asistente Gemma 4 (`app.py`, `src/gemma_bridge.py`):**
  - `🍽️ Identificar Comida`: traducción ciega anti-alucinación de pistas del usuario, tarjeta de veredicto, desambiguación interactiva, chat multi-turno en español vía **Ollama (`gemma4:e4b`)**, modo *thinking* opcional y botón para liberar VRAM.
  - `🧪 Laboratorio Puro`: inferencia directa sin Ollama con comparación lado a lado frente a texto anulado (`z_t = 0`).
  - `⚙️ Modelos y Base de Datos`: selector con *hot-swap* de checkpoints en `runs/` y `models/` (persistido en `data/active_checkpoint.json`) y monitor en vivo del dataset regional.
- **Ciclo de Post-Training Multi-Plato (`src/feedback_db.py`, `src/feedback_store.py`, `scripts/collect_feedback_samples.py`, `scripts/sync_drive_db.py`):** Desde la UI permite guardar `✅ Acertó`, `🟡 Principal bien, adicionales mal` (registrando `companion_labels` y penalizando `rejected_companions`) o `❌ Falló` con clases nuevas personalizadas; persiste de forma idempotente en `feedback.jsonl`, `feedback.sqlite` y `feedback_blobs.sqlite` (permitiendo reentrenar directamente desde BLOBs locales sin re-descargar de Drive) e incluye un recolector multi-fuente (Wikimedia Commons, Openverse, Flickr y Wikipedia) para 49 clases con deduplicación dHash/SHA-1.

---

## 📊 Resultados Verificados de Ablación

### 1. Estudio de Ablación Completo — UPMC Food-101 Base (101 clases, N test = 22,712)

Evaluado sobre el conjunto oficial de test bajo particiones estratificadas idénticas (`val_size=5000`, `seed=42`, run `2026-11-13_14-20-31`, backbones `convnext_tiny` + `microsoft/deberta-v3-small` LoRA `r=8`):

| Experimento | Modalidad | Params Entrenables | Val Top-1 | Test Top-1 | Test Top-5 | Macro F1 | Delta vs. Mejor Unimodal | VRAM Pico |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp1_vision_only` | Visión (`ConvNeXt-Tiny`) | 15,549,797 | 71.30% | 71.20% | 87.01% | 0.7109 | -12.19 pp | 483.5 MB |
| `exp2_text_only` | Texto (`DeBERTa-v3-small` + LoRA) | 225,125 | 82.82% | 83.40% | 87.83% | 0.8404 | Base (0.00 pp) | 1,292.4 MB |
| `exp3_late_fusion` | Fusión Tardía (logits) | 103 | 88.52% | 88.36% | 97.19% | 0.8828 | +4.96 pp | 530.5 MB |
| `exp4_concat_mlp` | Fusión Intermedia (`Concat-MLP`) | 604,463 | 92.44% | 92.99% | **97.33%** | 0.9290 | +9.59 pp | 539.9 MB |
| **`exp5_gmu_fusion`** | **Fusión Adaptativa (`GMU`)** | **736,047** | **92.62%** | **93.17%** | 97.26% | **0.9308** | **+9.78 pp** | **541.9 MB** |

### 2. Modelo Multilingüe Expandido — 150 Clases (101 Base + 49 Nuevas, N test = 24,920)

Evaluado en el run activo `2026-12-04_20-33-35` (22,712 muestras base + 2,208 muestras de las 49 clases nuevas) con la arquitectura v2 (`convnext_tiny` `multiscale_attn` @ 288px + `microsoft/mdeberta-v3-base` `multilingual_pro` LoRA QKVO `r=16`/`alpha=32`, 32 atributos, `gradient_checkpointing=True` y fine-tuning conjunto `--retrain`):

| Experimento | Test Top-1 Global | Test Top-5 | Macro F1 | Base (101 cls) | Nuevas (49 cls) | Delta vs. Mejor Unimodal | VRAM Pico |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp1_vision_only` | 72.13% | 87.37% | 0.7018 | 72.36% | 69.75% | -14.24 pp | 1,156.3 MB |
| `exp2_text_only` | 86.37% | 90.32% | 0.9013 | 85.05% | 99.95% | Base (0.00 pp) | 1,596.5 MB |
| **`exp5_gmu_fusion`** | **94.82%** | **98.16%** | **0.9602** | **94.32%** | **99.95%** | **+8.45 pp** | **3,498.9 MB** |

> **Evolución frente al hito previo de 125 clases (`2026-11-30_21-07-31`):** Al escalar de 125 a 150 categorías, `exp5_gmu_fusion` subió de 94.57% a **94.82%** en Test Top-1 y de 0.9531 a **0.9602** en Macro F1, la rama unimodal de visión mejoró **+10.68 pp** en las clases nuevas (59.07% → 69.75%) y `gradient_checkpointing` redujo el pico de VRAM en un **34%** (5,320.1 MB → 3,498.9 MB).

<details>
<summary>Ver las 49 clases agregadas (101 UPMC base + 49 nuevas = 150 clases)</summary>

- **Platos regionales, parrilla y guisos (23):** `asado`, `cazuela`, `choripan`, `chorizo`, `completo`, `coxinha`, `croquetas`, `empanadas`, `feijoada`, `gazpacho`, `guiso_de_fideos`, `guiso_de_lentejas`, `guiso_de_mondongo`, `locro`, `milanesa`, `milanesa_napolitana`, `morcilla`, `pao_de_queijo`, `pastel_de_choclo`, `polenta_argentina`, `pulpo_a_la_gallega`, `shepherd_s_pie`, `tortilla_de_patatas`
- **Guarniciones (2):** `batatas_fritas`, `papas_al_horno`
- **Pastas (7):** `canelones`, `fettuccine_alfredo`, `penne_arrabbiata`, `sorrentinos`, `spaghetti_pesto`, `tagliatelle`, `tortellini`
- **Tortas y repostería (8):** `alfajores`, `chocotorta`, `cookies`, `lemon_pie`, `pasta_frola`, `selva_negra`, `torta_rogel`, `tres_leches`
- **Frutas frescas (9):** `apple`, `banana`, `dragon_fruit`, `grapes`, `mango`, `orange`, `pineapple`, `strawberry`, `watermelon`

</details>

---

## 🚀 Inicio Rápido

### 1. Clonar e instalar dependencias

```bash
git clone https://github.com/Mts283/Investigation-Multimodal-CNN.git
cd Investigation-Multimodal-CNN
python -m venv .venv
```

Activar el entorno virtual e instalar PyTorch (ajusta la URL de CUDA según tu GPU o usa la versión CPU) y dependencias:

```bash
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
# Para desarrollo y tests:
pip install -r requirements-dev.txt
```

> **Nota sobre GPU:** Si entrenas en GPU NVIDIA, instala previamente el wheel CUDA oficial de `torch` y `torchvision` desde <https://pytorch.org/get-started/locally/> antes de instalar el resto de requerimientos.

### 2. Descargar dataset UPMC Food-101 (para entrenar o evaluar)

```bash
python scripts/download_upmc.py
```

Descarga `kkim0451/UPMC-Food101` en `data/raw/` y lo extrae de forma segura en `data/upmc_food101/`.

### 3. Entrenamiento y ablación (`main.py`)

La configuración por defecto definida en `src/config.py` usa: `convnext_tiny` (`multiscale_attn`, `finetune_textures`, `288px`), `microsoft/mdeberta-v3-base` (`multilingual_pro`, LoRA `r=16`, `lora_alpha=32`, `max_len=160`, `gradient_checkpointing=True`), `proj_dim=256`, `batch_size=16`, `grad_accum=2`, `epochs=5`, `val_size=5000`, `seed=42`.

```bash
# Verificación smoke CUDA de VRAM para las 3 etapas (150 clases por defecto)
python scripts/verify_gpu_smoke.py

# Estudio de ablación completo (5 experimentos)
python main.py

# Prueba rápida estratificada (25% del dataset, 2 épocas)
python main.py --subset 0.25 --epochs-unimodal 2 --epochs-fusion 2

# Post-training automatizado (auto-descubre el último exp1_vision_only.pt, carga feedback_blobs.sqlite y hace fine-tuning conjunto en exp5_gmu_fusion)
python main.py --retrain

# Opcional: iniciar desde un checkpoint Stage-2 específico o entrenar visión desde cero
python main.py --retrain --fusion-ckpt runs/<RUN_ID>/checkpoints/exp5_gmu_fusion.pt
```

### 4. Lanzar la aplicación interactiva (`app.py`)

```bash
# Configurar variables opcionales (ver .env.example)
cp .env.example .env

# Iniciar UI web local en http://127.0.0.1:7860 (usa el checkpoint fijado en data/active_checkpoint.json o el más reciente)
python app.py

# Opcional: indicar un run concreto, enlace público temporal o protección con usuario:contraseña
python app.py --run-dir runs/<RUN_ID> --share --auth usuario:contraseña
```

Si tienes [Ollama](https://ollama.com/) instalado localmente con Gemma 4:

```bash
ollama pull gemma4:e4b
python app.py --ollama-url http://localhost:11434 --ollama-model gemma4:e4b
```

La interfaz funciona igualmente al 100% en **Modo Laboratorio Puro** sin Ollama instalado.

---

## 📁 Estructura del Repositorio

```text
├── app.py                                 # Interfaz web Gradio 6.32 de 3 tabs (identificación, laboratorio puro, gestor de modelos/dataset)
├── main.py                                # CLI principal de entrenamiento, ablación y post-training (--retrain)
├── config.py                              # Re-export de configuración en raíz
├── .env.example                           # Plantilla de variables de entorno (Ollama, Google CSE, Tavily, HF_TOKEN)
├── requirements.txt / requirements-dev.txt
├── pyproject.toml                         # Metadatos del proyecto y configuración de Ruff
├── pytest.ini                             # Configuración de descubrimiento y rutas de pytest
├── data/
│   ├── ingredient_profiles.json           # Perfiles de ingredientes para las 101 clases base de UPMC
│   └── drive_db_config.example.json       # Plantilla sin secretos para sincronización opcional con Drive/Sheets
├── docs/
│   └── architecture.md                    # Diagrama de arquitectura y detalles técnicos del pipeline
├── src/
│   ├── config.py                          # Hiperparámetros globales y presets de ablación
│   ├── data_pipeline.py                   # Carga UPMC Food-101, splits, deduplicación y aumentación de texto
│   ├── dataset.py                         # Dataset PyTorch multimodal (imágenes, blobs SQLite y tokenización)
│   ├── disambiguation.py                  # 35 pares confusos, 49 perfiles extra y 72 referencias culinarias en español
│   ├── feedback_db.py / feedback_store.py # Persistencia JSONL + SQLite + BLOBs (multi-plato/negativos) y exportación a Sheets
│   ├── gemma_bridge.py                    # Cliente HTTP para Ollama Gemma 4 (traducción ciega anti-alucinación, consultas web y chat)
│   ├── inference.py                       # Descubrimiento de runs, carga de bundles y predict_food con TTA y escaneo espacial
│   ├── labels.py                          # Normalización y resolución dinámica de etiquetas
│   ├── plate_composition.py               # Detección espacial multi-plato (A + B + C + D) con acompañamientos y exclusión mutua
│   ├── reporting.py                       # Tablas de ablación, McNemar pareado y curvas por época
│   ├── trainer.py                         # Bucle AMP, warmup/unfreeze, MixUp/CutMix, margen confusable, negativos difíciles y attrs
│   ├── visual_attributes.py               # Taxonomía de 32 atributos visuales y decodificación
│   ├── web_research.py                    # Búsqueda web ciega (Wikipedia ES/EN, TheMealDB, RSS, CSE, Tavily) con guardas anti-regresión
│   └── models/                            # VisionBackboneClassifier, TextLoRAClassifier y MultimodalFusionClassifier
├── scripts/
│   ├── download_upmc.py                   # Descarga segura de UPMC Food-101 desde Hugging Face
│   ├── verify_gpu_smoke.py                # Verificación smoke CUDA de VRAM para las 3 etapas (150 clases por defecto)
│   ├── analyze_checkpoints.py             # Calibración (ECE), Risk-Coverage, McNemar y complementariedad
│   ├── generate_report_artifacts.py       # Gráficos Matplotlib y reporte HTML técnico autocontenido
│   ├── collect_feedback_samples.py        # Recolector automatizado multi-fuente (Wikimedia/Openverse/Flickr/Wikipedia, 49 clases)
│   └── sync_drive_db.py                   # Sincronización SQLite/BLOBs (pack-blobs, hydrate-cache, verify-and-clean) y Drive/Sheets
└── tests/                                 # Suite de 17 módulos (127 funciones test_* / 131 casos con parametrización)
```

---

## 🧪 Tests y Calidad de Código

```bash
# Verificación rápida de sintaxis y compilación
python -m compileall -q app.py main.py config.py src scripts tests

# Reglas críticas de linting (Ruff)
ruff check --select=E9,F63,F7,F82 .

# Suite completa de tests
pytest -v --tb=short
```

---

## 📚 Documentación y Licencia

- [Arquitectura Técnica](docs/architecture.md)
- [Licencia MIT](LICENSE) — Copyright (c) 2026 Mts283

# Arquitectura Técnica — Food-101 Multimodal Lab

Este documento detalla la arquitectura de dos etapas, el mecanismo de fusión **GMU (Gated Multimodal Unit)**, la composición espacial de platos múltiples y los lazos ciegos de desambiguación y post-training.

## 1. Diagrama de Flujo End-to-End

```mermaid
flowchart LR
    subgraph S1["Etapa 1 — Baselines Unimodales"]
        IMG["Imagen RGB (288x288)"] --> VIS["ConvNeXt-Tiny<br/>MultiScaleSpatialHead + Attrs<br/>(finetune_textures)"]
        TXT["Título / Pista (EN/ES)"] --> TK["mDeBERTa-v3-base<br/>+ LoRA QKVO (r=16)<br/>+ AttentiveTextPooler"]
        VIS --> VFEAT["h_v (768-d) + 32 Atributos"]
        TK --> TFEAT["h_t (768-d) + 32 Atributos"]
    end

    subgraph S2["Etapa 2 — Fusión Adaptativa (exp5_gmu_fusion)"]
        VFEAT --> PV["Proyección L2 -> z_v (256-d)"]
        TFEAT --> PT["Proyección L2 + Word/Modality Dropout -> z_t (256-d)"]
        PV --> GATE["Compuerta sigmoidea z = sigmoid(W_z [z_v; z_t])"]
        PT --> GATE
        GATE --> FUSED["h = z * tanh(W_t z_t) + (1 - z) * tanh(W_v z_v)"]
        FUSED --> CLF["Clasificador Final (101 UPMC + 49 Nuevas = 150 Clases)"]
    end

    subgraph INF["Inferencia y Auditoría en app.py"]
        CLF --> TOP5["Veredicto Top-5 + Confianza + Gate (%)"]
        IMG --> CROPS["8 Recortes Espaciales (mitades + cuadrantes)"]
        CROPS --> COMP["Composición A + B (+ C + D)"]
        TOP5 --> AMB{"¿Baja confianza o par confuso?"}
        AMB -- Sí --> DIS["Desambiguación rápida / Búsqueda Web Ciega (Gemma sin foto)"]
        AMB -- No --> GEM["Explicación en Español (Ollama Gemma 4 + Referencias)"]
        DIS --> GEM
        GEM --> FB["SQLite + BLOBs (feedback.sqlite / feedback_blobs.sqlite)"]
    end
```

## 2. Etapa 1: Codificadores Unimodales y Atributos Visuales

### Rama de Visión (`src/models/vision.py`)
- **Backbone:** `convnext_tiny` (768 canales) o `efficientnet_b0` (1280 canales) de `torchvision`, ejecutado en `channels_last` cuando hay GPU CUDA.
- **Modo `multiscale_attn` (`finetune_textures`):**
  - Descongela los estadios superiores para capturar texturas finas (empanado, salsa gravy, palta molida, masa criolla).
  - Combina el *Global Average Pooling* base con `MultiScaleSpatialHead` (fusión residual del mapa intermedio con *attention/max pooling* y del mapa superior con codificación posicional 3×3 + `MultiheadAttention`) y `CompositionalAttributeModule`, que predice **32 atributos visuales interpretables** (`src/visual_attributes.py`) supervisados con `BCEWithLogitsLoss` y realimenta conjunciones A+B+C a la representación.
- **Aumentaciones de entrenamiento (`src/trainer.py`):** MixUp/CutMix opcionales (`vision_mixup_alpha=0.2`, `vision_cutmix_alpha=0.4`, `vision_mixup_prob=0.4`) y recorte aleatorio equilibrado.

### Rama de Texto (`src/models/text.py`)
- **Backbone:** `microsoft/mdeberta-v3-base` multilingüe (configurable vía `--text-backbone`) con adaptadores **LoRA** (`peft`, por defecto `r=16`, `lora_alpha=32`, módulos `query_proj`, `key_proj`, `value_proj`, `dense`).
- **Modo `multilingual_pro`:**
  - Sustituye el mean pooling simple por `AttentiveTextPooler`, `MultiSampleDropoutHead` (5 muestras) y una cabeza auxiliar de 32 atributos textuales (`text_attr_loss_weight=0.15`), con `gradient_checkpointing=True` activado por defecto en `GLOBAL_CONFIG` (reduciendo el pico de VRAM de 5,320.1 MB a 3,498.9 MB), permitiendo entender descripciones tanto en inglés como en español.
  - Aplica `text_word_dropout=0.12` para evitar sobredependencia de una sola palabra clave.

## 3. Etapa 2: Estrategias de Fusión (`src/models/fusion.py`)

El pipeline soporta tres estrategias comparables bajo idénticas particiones en `main.py`:
1. **`exp3_late_fusion`:** Mezcla lineal ponderada por `softmax` de los logits congelados de `exp1` y `exp2` y sesgo aprendible por clase (`logit_bias`).
2. **`exp4_concat_mlp`:** Proyección a 256-d normalizada L2, concatenación `[z_v; z_t]` y MLP con *Modality Dropout*.
3. **`exp5_gmu_fusion` (principal):** **Gated Multimodal Unit** que pondera canal a canal entre la representación visual y textual mediante una compuerta `z ∈ (0, 1)`.
   - Cuando `text_present=False` o `drop_text=True`, la rama textual se anula explícitamente (`z_t = 0`), permitiendo inferencia *solo foto* estable.
   - En `python main.py` estándar los backbones Stage-1 permanecen congelados (`freeze_backbones=True`). Al activar `--joint-finetune` o `--retrain` (o automáticamente por *guardrail* al entrenar Etapa 2 con >101 clases sin reentrenar `exp1_vision_only`), ejecuta 1 época de warmup con backbones congelados y luego ajuste fino conjunto con LR reducido (`fusion_backbone_lr_mult=0.10`), atajo residual Stage-1 (`use_stage1_shortcut=True` en los presets de `src/config.py`), pérdida de margen para pares confusos (`confusable_margin_weight=0.15`) y minería de negativos difíciles (`hard_negative_weight=0.25`).

## 4. Composición Espacial Multi-Plato (A + B + C + D) y Desambiguación (`src/plate_composition.py`, `src/disambiguation.py`)

- **Detección de platos combinados:** Además del encuadre completo con TTA horizontal, `src/inference.py` evalúa en un solo lote 8 sub-regiones (`left`, `right`, `top`, `bottom` y 4 cuadrantes) usando únicamente visión calibrada (`drop_text=True`) para detectar hasta `max_accompaniments=3` platos o guarniciones adicionales (`A + B + C + D`, como `Milanesa + Papas fritas`) sin mezclar clases mutuamente excluyentes (como `french_fries` y `poutine`).
- **Desambiguación de 35 pares confusos:** Pares visualmente cercanos (`CONFUSABLE_PAIRS`, p. ej. `hot_dog` vs. `completo`, `milanesa` vs. `milanesa_napolitana`, `tortilla_de_patatas` vs. `omelette`, `alfajores` vs. `macarons`) ofrecen pistas guiadas en 1 clic sin sesgar la etiqueta por texto negativo, apoyados en **49 perfiles culinarios extra** (`EXTRA_CLASS_INGREDIENT_PROFILES`) y **72 fichas de referencia en español** (`CULINARY_DESCRIPTIONS_ES`).

## 5. Puente Ollama Gemma 4 y Búsqueda Web Ciega (`src/gemma_bridge.py`, `src/web_research.py`)

- **Aislamiento visual en pre-clasificación:** Antes de ejecutar `exp5_gmu_fusion`, Gemma 4 **nunca recibe la imagen**; únicamente traduce/destila al inglés los ingredientes o platos que el usuario escribió manualmente (`extract_food_query`), bloqueando mediante `_HALLUCINATED_DISH_GUARDS` la invención de platos no mencionados.
- **Búsqueda web ciega:** Ante predicciones dudosas o en conflicto, Gemma genera consultas sin ver la foto contra Wikipedia ES/EN, TheMealDB y Google News RSS (o Google CSE / Tavily si hay claves en `.env`). La predicción refinada solo reemplaza a la original si pasa las guardas anti-daño de `should_accept_web_refinement`.
- **Explicación final:** Una vez emitido el veredicto GMU, Gemma 4 recibe la foto, el Top-5, la compuerta `z`, los atributos visuales y la composición detectada para responder en español (chat multi-turno en español vía `/api/chat` de Ollama, con modo *thinking* opcional).

## 6. Post-Training e Hidratación de Datos (`src/feedback_db.py`, `src/data_pipeline.py`, `scripts/`)

- Las correcciones manuales de Gradio (`src/feedback_store.py`) y muestras recolectadas (`scripts/collect_feedback_samples.py`) se registran en `feedback.jsonl`, `feedback.sqlite` y `feedback_blobs.sqlite`.
- `main.py --retrain` entrena directamente desde `feedback.sqlite` + `feedback_blobs.sqlite` (`pack-blobs`) sin re-descargar de Drive, y `scripts/sync_drive_db.py` también permite preparar paquetes por clase para Google Drive / Google Sheets o reconstruir `.train_cache/` (`hydrate-cache`) como respaldo si faltan BLOBs.
- `src/data_pipeline.py` fusiona el split oficial de UPMC Food-101 (manteniendo el `val_size=5000` y el test base intacto), muestras de feedback deduplicadas por SHA-1 y aumentación sintética de perfiles de ingredientes (`data/ingredient_profiles.json`).

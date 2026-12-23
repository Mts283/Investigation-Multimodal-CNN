---
name: Solicitud de mejora (Feature)
about: Propón una mejora de arquitectura, desambiguación, interfaz o flujo de entrenamiento.
title: "[Feat] "
labels: enhancement
---

## Resumen de la propuesta
Explica brevemente qué funcionalidad o mejora propones y qué problema resuelve.

## Detalles técnicos
- Módulos involucrados (`src/`, `app.py`, `main.py`, `scripts/`)
- Impacto esperado en métricas, latencia, VRAM o experiencia de usuario
- Compatibilidad con checkpoints existentes (`exp5_gmu_fusion.pt`)

## Criterios de aceptación
- [ ] Cambios probados con `pytest` sin romper compatibilidad con checkpoints previos
- [ ] Documentación actualizada si cambia la CLI o configuración

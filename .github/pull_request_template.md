## Descripción
Resume los cambios realizados y el motivo del PR.

## Tipo de cambio
- [ ] Corrección de bug
- [ ] Optimización segura / refactor
- [ ] Nueva funcionalidad
- [ ] Documentación / CI

## Verificación realizada
- [ ] `python -m compileall -q app.py main.py config.py src scripts tests`
- [ ] `pytest -v --tb=short`
- [ ] No se modificaron credenciales, datasets locales ni checkpoints binarios en Git

## Notas adicionales
Incluye detalles sobre pruebas manuales en `app.py` o `main.py` si aplica.

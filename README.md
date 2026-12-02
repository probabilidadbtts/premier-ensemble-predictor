# Premier League Ensemble Predictor

Pipeline automatizado para descubrir temporadas y equipos de TheStatsAPI, descargar resultados y fixtures, enriquecer partidos con estadísticas disponibles, generar características temporales (últimos 5/10 partidos), entrenar modelos, validar con walk-forward y publicar predicciones como artefactos de GitHub Actions.

## Ejecución

Python 3.11 recomendado. Desde la raíz:

```bash
python -m pip install -r requirements.txt
python -m src.ingest
python -m src.backtest
python -m src.train
python -m src.predict
```

La acción programada `.github/workflows/train_and_predict.yml` automatiza la cadena de ingesta, backtest, entrenamiento y predicciones. También puede iniciarse manualmente y seleccionar IDs de temporada.

## Configuración de TheStatsAPI

Obligatorio: `THESTATSAPI_KEY`. Opcionales:

| Variable | Comportamiento |
| --- | --- |
| `THESTATSAPI_BASE_URL` | URL base; por defecto `https://api.thestatsapi.com/v1.0.0` |
| `THESTATSAPI_COMPETITION_ID` | ID `comp_...`; si se omite, se descubre Premier League activa |
| `THESTATSAPI_SEASON_IDS` | IDs `sn_...` separados por coma; vacío usa descubrimiento automático |
| `THESTATSAPI_SEASONS_BACK` | Número de temporadas a descargar automáticamente (por defecto 5) |
| `THESTATSAPI_STATS_LIMIT` | Número de partidos finalizados recientes a consultar en `/stats`; por defecto 0 para proteger cuotas. Los datos no disponibles se guardan como nulos |

La ingesta consulta `/football/competitions`, luego `/football/matches` por competición, temporada y estado. Guarda `data/raw/season_catalog.csv` y `team_catalog.csv` junto con `matches.csv`; los partidos futuros quedan en `data/upcoming/fixtures.csv`. Los errores 429 respetan `Retry-After` y registran las cuotas restantes. `STATS_NOT_AVAILABLE_AT_SOURCE` y `ADDON_REQUIRED` no interrumpen la ingesta: dejan los campos de estadísticas vacíos.

## Datos y mercados

Las características evitan usar el resultado del propio partido: incluyen promedios rolling por equipo (5/10 partidos), descanso, forma y, cuando la fuente los proporciona, xG, tiros, tiros a puerta, córners, grandes ocasiones y posesión. Los campos ausentes permanecen nulos y el pipeline de modelos los imputa dentro del entrenamiento. Objetivos: BTTS y over 1.5/2.5/3.5 goles. No se fabrican cuotas, estadísticas ni predicciones de datos no disponibles.

Los archivos principales se escriben en `data/raw/`, `data/upcoming/`, `data/predictions/` y `models/`. Revisa cobertura, calidad y métricas fuera de muestra antes de usar las probabilidades en decisiones.

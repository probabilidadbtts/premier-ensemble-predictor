# Premier League Ensemble Predictor

Pipeline reproducible para descargar resultados y fixtures de Premier League, crear características temporales, entrenar modelos de probabilidad, evaluar con backtesting walk-forward y producir predicciones.

## Requisitos y ejecución

Se recomienda Python 3.11. Instala dependencias y ejecuta desde la raíz del repositorio:

```bash
python -m pip install -r requirements.txt
python -m src.ingest
python -m src.backtest
python -m src.train
python -m src.predict
```

La ingesta consulta TheStatsAPI: descubre competiciones activas con `GET /football/competitions`, identifica Premier League y descarga partidos finalizados y programados con `GET /football/matches`. La URL base predeterminada es `https://api.thestatsapi.com/v1.0.0`; puede cambiarse con `THESTATSAPI_BASE_URL` si tu plan usa otra versión.

Configura `THESTATSAPI_KEY` como secreto/variable de entorno. Para seleccionar temporadas (IDs `sn_...`) usa `THESTATSAPI_SEASON_IDS` separado por comas. Si el catálogo no identifica la Premier League automáticamente, fija `THESTATSAPI_COMPETITION_ID` (`comp_...`). El histórico predeterminado cubre cinco años y los fixtures hasta un año futuro.

Las estadísticas por partido se consultan opcionalmente desde `/football/matches/{match_id}/stats`: `THESTATSAPI_STATS_LIMIT` limita la cantidad de partidos recientes que se enriquecen y por defecto es `0`, para no gastar cuota inesperadamente. Los códigos `STATS_NOT_AVAILABLE_AT_SOURCE` y `ADDON_REQUIRED` dejan las métricas como nulas, sin generar valores simulados. Las respuestas HTTP 429 se reintentan respetando `Retry-After` y se reportan las cabeceras de cuota.

## Mercados

El entrenamiento produce probabilidades para `btts_yes`, `over_1_5`, `over_2_5` y `over_3_5`. Las características se calculan cronológicamente a partir de resultados anteriores. Si la fuente ofrece xG y se habilita su ingesta, esas columnas se añaden como características; los valores no disponibles se mantienen vacíos para la imputación del modelo.

## Automatización y límites

El pipeline también puede ejecutarse desde GitHub Actions. Respeta las cuotas y permisos asociados a la clave API y revisa cobertura y calidad de datos antes de usar las probabilidades en decisiones.

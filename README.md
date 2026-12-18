# Lotería de Navidad Live · ETL en Tiempo Real + Motor de Voz MIR/TD-PSOLA + OBS SSE

Proyecto de **Ingeniería de Datos y Procesamiento de Señal de Audio (MIR / ASR / TD-PSOLA)** para seguir el Sorteo Extraordinario de la Lotería de Navidad en directo en Twitch y OBS con latencia ultrabaja.

## Arquitectura del sistema

```mermaid
flowchart LR
    API["API JSON El País<br/>(?n=resumen / ?n=XXXXX)"] --> ETL["ETL Python (etl/)<br/>Limpieza JSONP + Deltas + Podio"]
    ETL --> LOG["data/sorteo_log.jsonl"]
    ETL --> VOICE["Motor de Voz (voice/)<br/>1. Banco real por rol (Whisper + Praat)<br/>2. Reglas morfológicas + TD-PSOLA"]
    VOICE --> SSE["Servidor Local HTTP + SSE<br/>127.0.0.1:8765 (/events, /sing, /studio)"]
    SSE --> OBS["Overlay OBS 1920x1080<br/>Décimo HD + Podio + Chat Twitch + Mascota 3D"]
```

## Módulos principales

| Carpeta / Archivo | Descripción |
| :--- | :--- |
| `etl/extractor.py` | Extracción de baja latencia sobre la API JSON de resultados (con caché TTL) + simulador `--demo`. |
| `etl/transformer.py` | Normalización a 5 cifras, detección de deltas y clasificación de los 13 grandes premios (`El Gordo`, `2.º`, `3.º`, `4.º`, `5.º`). |
| `etl/spanish_numbers.py` | Conversor exacto `00000–99999` y etiquetas de premio a castellano correcto (con apócopes). |
| `voice/extract_prosody.py` | Análisis MIR con `pyworld` para medir curvas reales de `f0` e intervalos en semitonos de grabaciones del sorteo. |
| `voice/build_voicebank.py` | Pipeline automático de limpieza (`ffmpeg afftdn`), alineado palabra por palabra (`faster-whisper`), etiquetado por rol prosódico (`mil_rapido`, `mil_largo`, `melisma`, `cadence`, `prize_mil`, `prize_euros`) y normalización tonal con **Praat TD-PSOLA**. |
| `voice/san_ildefonso_synth.py` | Motor basado en reglas según la estructura de cifras (`24390`, `34500`, `54089`, `00100`) sobre frase continua (`edge-tts` `WordBoundary`) + resíntesis **Praat TD-PSOLA** (sin artefactos robóticos de vocoder). |
| `voice/concat_synth.py` | Motor concatenativo en RAM (< 50 ms) con *crossfade* coseno + estudio web local (`studio.html`). |
| `notebooks/build_san_ildefonso_voicebank.ipynb` | Notebook reproducible de **Google Colab (GPU T4)** con `Demucs` + `faster-whisper` + `parselmouth` para generar el banco completo desde una tabla entera de pedrea. |
| `main.py` | Orquestador ETL + servidor HTTP/SSE en tiempo real (`127.0.0.1:8765`). |
| `tests/test_pipeline.py` | Suite de tests unitarios (ETL, conversor numérico y reglas prosódicas). |

## Por qué API JSON en vez de OCR sobre La 1

En la retransmisión de La 1 (RTVE), los números de pedrea no permanecen siempre en una caja fija y los rótulos cambian rápido, introduciendo errores de OCR (`3` ↔ `8`, `0` ↔ `6`). La API JSON estructurada ofrece **0 % de errores de dígito**, clasifica los grandes premios automáticamente y permite comprobar décimos del chat al instante.

## Instalación y uso rápido

```bash
pip install -r requirements.txt

# 1. Ejecutar tests unitarios
python -m unittest discover -s tests -v

# 2. (Opcional) Extraer banco de voces reales por rol prosódico desde clips propios
python -m voice.build_voicebank data/raw_clips data/voicebank_pro

# 3. (Opcional) Grabar tu propio banco de voz en 2 minutos desde el navegador
python main.py --studio
# -> Abrir http://127.0.0.1:8765/studio

# 4. Modo ensayo en directo (empuja eventos por SSE a OBS)
python main.py --demo --mis-decimos 24819 07532 51904 88310

# 5. Día del sorteo (22 de diciembre, tiempo real)
python main.py --live --mis-decimos 24819 07532 51904 88310
```

## Cómo subirlo a GitHub

Este directorio ya está inicializado como repositorio Git local (`main`):

```bash
git remote add origin https://github.com/TU_USUARIO/loteria-navidad-live.git
git push -u origin main
```

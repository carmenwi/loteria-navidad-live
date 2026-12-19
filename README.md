# Lotería de Navidad Live · ETL en Tiempo Real + Voz Neural San-Ildefonso-F5 / MIR TD-PSOLA + OBS SSE

Proyecto de **Ingeniería de Datos, Deep Learning de Audio (F5-TTS Flow Matching) y Procesamiento de Señal (MIR / ASR / TD-PSOLA)** para seguir el Sorteo Extraordinario de la Lotería de Navidad en directo en Twitch y OBS con latencia ultrabaja.

## Arquitectura del sistema

```mermaid
flowchart LR
    API["API JSON El País<br/>(?n=resumen / ?n=XXXXX)"] --> ETL["ETL Python (etl/)<br/>Limpieza JSONP + Deltas + Podio"]
    ETL --> LOG["data/sorteo_log.jsonl"]
    ETL --> VOICE["Motor de Voz Híbrido<br/>1. Neural San-Ildefonso-F5 (--api-url, Colab Pro)<br/>2. Banco real en RAM (< 50 ms) / TD-PSOLA"]
    COLAB["Colab Pro GPU (L4/A100)<br/>ml/serve_colab.py + Cloudflare Tunnel"] -. "POST /sing (WAV 24kHz)" .-> VOICE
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
| `ml/dataset_curation.py` | Curación de enunciados completos cantados (2–8 s), validación estricta de gramática numérica española, filtrado por consistencia tonal `F0` y exportación `audio_file\|text` para `SWivid/F5-TTS`. |
| `ml/evaluate_model.py` | Benchmark reproducible sobre 10 números no vistos (`UNSEEN_BENCHMARK_NUMBERS`): **WER** (Whisper back-transcription), **RTF** (Real-Time Factor) y estadísticas de rango `F0` (Praat/Parselmouth). |
| `ml/serve_colab.py` | Servidor FastAPI + Uvicorn para inferencia en GPU (Colab Pro L4/A100) con `GET /health`, `POST /sing` (WAV 24 kHz mono PCM16 + caché LRU + `X-Inference-Ms`) y túnel público automático `trycloudflare.com`. |
| `notebooks/01_build_san_ildefonso_dataset.ipynb` | Notebook Colab (Paso 1): separación vocal (`Demucs`), alineación Whisper, curación de frases completas (`ml/dataset_curation.py`) y generación de `metadata.csv` + `ref_chant.wav`. |
| `notebooks/02_finetune_f5_san_ildefonso.ipynb` | Notebook Colab (Paso 2): fine-tuning de `jpgallegoar/F5-Spanish` (`F5TTS_Base`, preservando `vocab.txt`), evaluación A/B (Época 0 vs Fine-Tuned) y subida de checkpoints. |
| `notebooks/03_train_and_export_san_ildefonso_a100.ipynb` | Notebook Colab Pro **A100** (Paso 3): entrenamiento acelerado `bf16` con batch optimizado, exportación `safetensors` lista para Hugging Face Hub y despliegue del endpoint en directo (`ml/serve_colab.py`). |
| `MODEL_CARD.md` | Ficha técnica (Hugging Face Model Card) de **San-Ildefonso-F5** (`carmenwi/san-ildefonso-f5-tts`): arquitectura, hiperparámetros, benchmark y consideraciones éticas (`CC-BY-NC-4.0`). |
| `main.py` | Orquestador ETL + servidor HTTP/SSE en tiempo real (`127.0.0.1:8765`), con cliente prioritario `--api-url` hacia San-Ildefonso-F5 y *fallback* local automático. |
| `tests/test_pipeline.py` | Suite de tests unitarios (ETL, conversor numérico y reglas prosódicas). |
| `tests/test_ml_pipeline.py` | Suite de tests unitarios del pipeline ML (curación de dataset, métricas WER/RTF, helpers de `serve_colab.py` y cliente HTTP remoto con *fallback*). |

## Arquitectura Neural: San-Ildefonso-F5 (F5-TTS + Colab Pro)

Además del motor concatenativo en RAM y la resíntesis TD-PSOLA, el proyecto incorpora **San-Ildefonso-F5**, un modelo neuronal basado en **Flow-Matching Diffusion Transformer (`F5TTS_Base` + Vocos 24 kHz)** ajustado (*fine-tuned*) a partir de [`jpgallegoar/F5-Spanish`](https://huggingface.co/jpgallegoar/F5-Spanish) preservando íntegramente su `vocab.txt` original en castellano.

1. **Curación del corpus (`notebooks/01_build_san_ildefonso_dataset.ipynb` + `ml/dataset_curation.py`)**: extrae enunciados completos cantados (*número + premio*) sin trocear palabras para conservar coarticulación, vibrato y melisma.
2. **Fine-tuning y evaluación (`notebooks/02_finetune_f5_san_ildefonso.ipynb`, `notebooks/03_train_and_export_san_ildefonso_a100.ipynb` + `ml/evaluate_model.py`)**: entrena en Colab Pro (GPU L4/A100) y evalúa WER, RTF y rango `F0` frente al baseline zero-shot. Todos los detalles técnicos figuran en [`MODEL_CARD.md`](MODEL_CARD.md).
3. **Inferencia en directo con fallback automático (`ml/serve_colab.py` + `main.py --api-url`)**:
   - Lanza el servidor de inferencia en Colab Pro con túnel público instantáneo (`python -m ml.serve_colab --ckpt ... --ref-wav ... --ref-txt ... --port 8000 --tunnel`).
   - Pasa la URL `https://xxxx.trycloudflare.com` a `main.py` mediante `--api-url` (o la variable de entorno `SAN_ILDEFONSO_API_URL`).
   - Si el endpoint remoto responde `200 OK` con un WAV válido dentro del timeout (`6s`), se emite la voz neural; si hay timeout o error HTTP, `main.py` cae automáticamente al motor concatenativo en RAM / TD-PSOLA sin interrumpir el directo.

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

# 6. Día del sorteo con voz neural San-Ildefonso-F5 (Colab Pro + Cloudflare Tunnel)
python main.py --live --api-url https://xxxx.trycloudflare.com --mis-decimos 24819 07532 51904 88310
```

## Cómo subirlo a GitHub

Este directorio ya está inicializado como repositorio Git local (`main`):

```bash
git remote add origin https://github.com/TU_USUARIO/loteria-navidad-live.git
git push -u origin main
```

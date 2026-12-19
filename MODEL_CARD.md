---
language:
  - es
license: cc-by-nc-4.0
base_model: jpgallegoar/F5-Spanish
pipeline_tag: text-to-speech
tags:
  - f5-tts
  - flow-matching
  - diffusion-transformer
  - vocos
  - spanish
  - singing-voice-synthesis
  - loteria-navidad
  - san-ildefonso
  - audio
metrics:
  - wer
  - rtf
model-index:
  - name: san-ildefonso-f5-tts
    results:
      - task:
          type: text-to-speech
          name: Spanish Chanted Number Synthesis
        dataset:
          type: custom
          name: San Ildefonso Unseen 10-Number Benchmark
        metrics:
          - type: wer
            name: Word Error Rate (Whisper back-transcription)
            value: TBD
          - type: rtf
            name: Real-Time Factor (NVIDIA L4 / A100)
            value: TBD
---

# San Ildefonso F5-TTS (`carmenwi/san-ildefonso-f5-tts`)

## Resumen / Summary

**ES**: Modelo de síntesis de voz neuronal basado en **F5-TTS (`F5TTS_Base`)** y ajustado (*fine-tuned*) a partir de [`jpgallegoar/F5-Spanish`](https://huggingface.co/jpgallegoar/F5-Spanish) para cantar cualquier número de cinco cifras (`00000–99999`) y su premio correspondiente con la cadencia melódica tradicional del **Sorteo Extraordinario de la Lotería de Navidad** (estilo Niños de San Ildefonso). Está diseñado para integrarse en emisiones en directo (Twitch / OBS) con baja latencia y alta inteligibilidad fonética.

**EN**: A **Flow-Matching Diffusion Transformer (F5-TTS Base + Vocos 24 kHz)** text-to-speech model fine-tuned from [`jpgallegoar/F5-Spanish`](https://huggingface.co/jpgallegoar/F5-Spanish) to synthesize chanted 5-digit Spanish Christmas Lottery (*Lotería de Navidad*) numbers and prize announcements. Built for real-time live-streaming overlays with strong intelligibility and preserved Spanish character embeddings.

---

## Arquitectura del Modelo / Model Architecture

| Componente | Especificación |
| :--- | :--- |
| **Modelo base** | [`jpgallegoar/F5-Spanish`](https://huggingface.co/jpgallegoar/F5-Spanish) (`F5TTS_Base`, >1.2M pasos) |
| **Backbone acústico** | Flow-Matching DiT (22 bloques Transformer + `ConvNeXt V2`, OT-CFM) |
| **Vocoder** | Vocos (24 kHz, salida PCM WAV) |
| **Tokenizador** | `--tokenizer custom` preservando íntegramente `F5-Spanish/vocab.txt` |
| **Prompt de referencia** | `ref_chant.wav` + `ref_chant.txt` (segmento limpio representativo de pedrea) |

> **Nota técnica sobre el vocabulario**: Durante la preparación de `raw.arrow`, se conserva exactamente el archivo `vocab.txt` original de `jpgallegoar/F5-Spanish` (verificado por hash SHA-256). Esto garantiza una correspondencia 1:1 con la matriz de *embeddings* preentrenada en castellano y evita degradación en tildes, `ñ` y secuencias numéricas no vistas.

---

## Pipeline de Curación del Dataset / Dataset Curation Pipeline

El corpus de entrenamiento se construye de forma reproducible a partir de grabaciones de tablas de pedrea mediante un pipeline automatizado:

1. **Separación vocal y limpieza**: Extracción de pista vocal (eliminación de ruido ambiente, aplausos y murmullo de sala con `Demucs` / filtrado espectral) y remuestreo a **24 kHz mono**.
2. **Segmentación y alineación ASR**: Detección de actividad vocal (VAD) y transcripción palabra a palabra en castellano con Whisper, normalizando cada número a su forma ortográfica canónica (`etl/spanish_numbers.py`, respetando apócopes como *veintiún mil* u *ochenta y un mil*).
3. **Filtrado de calidad**: Descarte de clips fuera del rango óptimo de duración (2–12 s), verificación de relación señal-ruido y comprobación de rango tonal `F0` mediante Praat/Parselmouth.
4. **Formato F5-TTS**: Exportación a `metadata.csv` (`audio_file|text`), selección de `ref_chant.wav` + `ref_chant.txt` y empaquetado a `raw.arrow` + `duration.json` preservando `F5-Spanish/vocab.txt`.

---

## Hiperparámetros de Entrenamiento / Training Hyperparameters

El fine-tuning se ejecuta en **Google Colab Pro** (`notebooks/02_finetune_f5_san_ildefonso.ipynb`) con `accelerate launch src/f5_tts/train/finetune_cli.py`:

| Hiperparámetro | Valor |
| :--- | :--- |
| **GPU objetivo** | NVIDIA L4 (24 GB) / NVIDIA A100 (40 GB) |
| **Precisión mixta** | `bf16` (con respaldo `fp16`) |
| **`batch_size_type`** | `frame` |
| **`batch_size_per_gpu`** | `9600` (A100 40 GB) / `3840` (L4 24 GB) |
| **`learning_rate`** | `1e-5` |
| **`epochs`** | `50` |
| **`num_warmup_updates`** | `100` |
| **`save_per_updates`** | `200` (guardado continuo en Google Drive) |
| **`tokenizer`** | `custom` (`F5-Spanish/vocab.txt`) |

---

## Evaluación y Métricas / Evaluation & Metrics

La evaluación se realiza sobre un conjunto de **números de 5 cifras no vistos en entrenamiento** (`ml/evaluate_model.py`, `UNSEEN_BENCHMARK_NUMBERS`: `12526`, `24390`, `34500`, `00100`, `54089`, `00007`, `99999`, `10000`, `81402`, `63015`) comparando **Época 0 (Baseline Zero-Shot `F5-Spanish`)** frente al **checkpoint Fine-Tuned**:

| Modelo | TRUE WER medio ↓ (Whisper `medium`) | RTF medio ↓ (A100-40GB) | F0 mediana (Hz) | Notas cualitativas (A/B, ref. 5 cifras `6,0 s`) |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline (Época 0 · `F5-Spanish` zero-shot)** | `0.467` | `0.310` | `308.4 Hz` | Buena dicción en `12526`/`34500`/`54089`, pero falla en `24390` (`0.67`) y pierde tono de cantinela. |
| **Fine-Tuned `ckpt_200` (200 updates, `lr=1e-5`)** | `0.378` (-19 %) | `0.309` | `314.5 Hz` | Converge hacia el timbre infantil y mejora `24390` (`0.33`). |
| **Fine-Tuned `ckpt_400` (400 updates, `lr=1e-5`)** | **`0.233` (-50 %)** | **`0.314`** | **`341.8 Hz`** | **WER `0.00` en `24390`, `34500` y `54089`**; F0 converge exactamente al clúster real (`342.0 Hz`). |

> **Hallazgo experimental documentado:** entrenado sobre **181 enunciados completos curados** (`922,8 s` = `15,4 min`, SNR medio `14,45 dB`, clúster vocal consistente en `342,0 Hz`). En números de 5 cifras (`>= 10000`) con referencia de 5 cifras, `ckpt_400` alcanza **WER `0.00`–`0.17`**; para números cortos (`< 1000` como `00100`, *"cien, mil euros."*), se recomienda usar un `ref_chant` corto (2–3 s) para evitar desajuste en el estimador de duración de F5-TTS.

---

## Uso Rápido / Quick Inference

### Instalación

```bash
git clone https://github.com/SWivid/F5-TTS.git
pip install -e ./F5-TTS huggingface_hub
```

### Inferencia en Python

```python
from huggingface_hub import hf_hub_download
from f5_tts.api import F5TTS

REPO_ID = "carmenwi/san-ildefonso-f5-tts"
ckpt_path = hf_hub_download(REPO_ID, "model_san_ildefonso.safetensors")
vocab_path = hf_hub_download(REPO_ID, "vocab.txt")
ref_wav = hf_hub_download(REPO_ID, "ref_chant.wav")
ref_txt = open(hf_hub_download(REPO_ID, "ref_chant.txt"), encoding="utf-8").read().strip()

tts = F5TTS(model="F5TTS_Base", ckpt_file=ckpt_path, vocab_file=vocab_path)
tts.infer(
    ref_file=ref_wav,
    ref_text=ref_txt,
    gen_text="doce mil quinientos veintiséis, mil euros.",
    file_wave="12526_san_ildefonso.wav",
    nfe_step=32,
    cfg_strength=2.0,
    seed=42,
)
```

### Evaluación local de un directorio de muestras

```bash
python -m ml.evaluate_model --wav-dir samples_finetuned/ --whisper-model base
```

---

## Consideraciones Éticas y Atribución / Ethical Considerations & Attribution

- **Propósito educativo y de entretenimiento**: Este modelo ha sido desarrollado exclusivamente con fines de investigación en síntesis de voz cantada, docencia y entretenimiento en retransmisiones interactivas del Sorteo de Navidad.
- **No suplantación de identidad**: El objetivo del ajuste es modelar un **estilo prosódico tradicional y colectivo** (la cantinela histórica de la Lotería de Navidad), no clonar ni suplantar la voz de ningún menor o persona identificable en contextos ajenos a este proyecto. Queda prohibido su uso para desinformación, fraude o generación de contenido engañoso.
- **Atribución**:
  - Arquitectura y código base: [SWivid/F5-TTS](https://github.com/SWivid/F5-TTS) (Chen et al., *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching*).
  - Modelo preentrenado en español: [jpgallegoar/F5-Spanish](https://huggingface.co/jpgallegoar/F5-Spanish).
  - Licencia heredada de uso no comercial: **CC-BY-NC-4.0**.

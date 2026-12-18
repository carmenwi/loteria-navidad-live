"""
Módulo de evaluación reproducible para modelos F5-TTS fine-tuneados
en el estilo cantado de los Niños de San Ildefonso (Lotería de Navidad).

Métricas implementadas:
- WER (Word Error Rate) por distancia de Levenshtein sobre texto normalizado
  en castellano (sin dependencias externas).
- RTF (Real-Time Factor): tiempo de generación / duración del audio.
- Estadísticas de F0 (mediana, mínimo, máximo, rango en Hz y semitonos)
  mediante Praat/Parselmouth si está disponible.
- Back-transcription ASR mediante OpenAI Whisper si está disponible.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import unicodedata
import wave
from pathlib import Path
from typing import Any


# 10 números de 5 cifras diversos (no vistos en entrenamiento) con sus
# transcripciones canónicas en castellano (alineadas con etl/spanish_numbers.py).
UNSEEN_BENCHMARK_NUMBERS: list[tuple[str, str]] = [
    ("12526", "doce mil quinientos veintiséis, mil euros."),
    ("24390", "veinticuatro mil trescientos noventa, mil euros."),
    ("34500", "treinta y cuatro mil quinientos, mil euros."),
    ("00100", "cien, mil euros."),
    ("54089", "cincuenta y cuatro mil ochenta y nueve, mil euros."),
    ("00007", "siete, mil euros."),
    ("99999", "noventa y nueve mil novecientos noventa y nueve, mil euros."),
    ("10000", "diez mil, mil euros."),
    ("81402", "ochenta y un mil cuatrocientos dos, mil euros."),
    ("63015", "sesenta y tres mil quince, mil euros."),
]


def get_benchmark_ref_map() -> dict[str, str]:
    """Devuelve el diccionario {numero_5_cifras: transcripcion_canonica}."""
    return dict(UNSEEN_BENCHMARK_NUMBERS)


def normalize_spanish_text(text: str) -> str:
    """Normaliza texto en castellano para cálculo robusto de WER.

    - Convierte a minúsculas.
    - Conserva la letra 'ñ' mientras elimina tildes y diéresis (á -> a, ü -> u).
    - Elimina signos de puntuación y colapsa espacios múltiples.
    """
    text = text.lower().strip()
    # Proteger la 'ñ' antes de descomponer Unicode NFD
    placeholder = "\u0000"
    text = text.replace("ñ", placeholder)
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = text.replace(placeholder, "ñ")
    # Mantener solo letras, dígitos, ñ y espacios
    text = re.sub(r"[^a-z0-9ñ\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_wer(reference: str, hypothesis: str) -> float:
    """Calcula el Word Error Rate (WER) mediante distancia de Levenshtein.

    Args:
        reference: Texto de referencia (ground truth).
        hypothesis: Texto transcrito (hipótesis ASR).

    Returns:
        WER en [0.0, +inf). Devuelve 0.0 si ambos textos están vacíos y 1.0 si
        la referencia está vacía pero la hipótesis contiene palabras.
    """
    ref_words = normalize_spanish_text(reference).split()
    hyp_words = normalize_spanish_text(hypothesis).split()

    if not ref_words:
        return 0.0 if not hyp_words else 1.0

    # Programación dinámica O(len(ref) * len(hyp)) en tiempo, O(len(hyp)) en memoria
    prev_row = list(range(len(hyp_words) + 1))
    for i, ref_w in enumerate(ref_words, start=1):
        curr_row = [i] + [0] * len(hyp_words)
        for j, hyp_w in enumerate(hyp_words, start=1):
            cost = 0 if ref_w == hyp_w else 1
            curr_row[j] = min(
                prev_row[j] + 1,         # borrado
                curr_row[j - 1] + 1,     # inserción
                prev_row[j - 1] + cost,  # sustitución / acierto
            )
        prev_row = curr_row

    return prev_row[-1] / len(ref_words)


def compute_rtf(gen_time_s: float, audio_dur_s: float) -> float:
    """Calcula el Real-Time Factor (RTF = tiempo_generación / duración_audio).

    Un RTF < 1.0 indica generación más rápida que el tiempo real.
    """
    if gen_time_s < 0:
        raise ValueError(f"gen_time_s debe ser >= 0, recibido {gen_time_s}")
    if audio_dur_s <= 0:
        raise ValueError(f"audio_dur_s debe ser > 0, recibido {audio_dur_s}")
    return float(gen_time_s) / float(audio_dur_s)


def get_wav_duration(wav_path: str | Path) -> float:
    """Obtiene la duración en segundos de un archivo WAV."""
    path = Path(wav_path)
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate <= 0:
                raise ValueError(f"Sample rate inválido en {path}: {rate}")
            return frames / float(rate)
    except wave.Error:
        # Respaldo para WAV en formato float32/extensible si soundfile está instalado
        import soundfile as sf  # type: ignore[import-not-found]

        info = sf.info(str(path))
        return float(info.duration)


def extract_f0_stats(
    wav_path: str | Path,
    pitch_floor: float = 120.0,
    pitch_ceiling: float = 650.0,
) -> dict[str, float | None]:
    """Extrae estadísticas de F0 (Hz y semitonos) usando Praat/Parselmouth.

    Si `parselmouth` no está instalado o no hay frames sonoros, devuelve None
    en los campos correspondientes sin lanzar excepción.
    """
    empty: dict[str, float | None] = {
        "f0_median_hz": None,
        "f0_min_hz": None,
        "f0_max_hz": None,
        "f0_range_hz": None,
        "f0_range_semitones": None,
    }
    try:
        import numpy as np  # type: ignore[import-not-found]
        import parselmouth  # type: ignore[import-not-found]
    except ImportError:
        return empty

    sound = parselmouth.Sound(str(wav_path))
    pitch = sound.to_pitch(pitch_floor=pitch_floor, pitch_ceiling=pitch_ceiling)
    freqs = pitch.selected_array["frequency"]
    voiced = freqs[freqs > 0]
    if len(voiced) == 0:
        return empty

    # Percentiles 5 y 95 para evitar outliers de detección de pitch
    f0_low = float(np.percentile(voiced, 5))
    f0_high = float(np.percentile(voiced, 95))
    f0_med = float(np.median(voiced))
    f0_range_hz = max(0.0, f0_high - f0_low)
    f0_range_st = (
        12.0 * math.log2(f0_high / f0_low) if f0_low > 0 and f0_high > f0_low else 0.0
    )

    return {
        "f0_median_hz": round(f0_med, 2),
        "f0_min_hz": round(f0_low, 2),
        "f0_max_hz": round(f0_high, 2),
        "f0_range_hz": round(f0_range_hz, 2),
        "f0_range_semitones": round(f0_range_st, 2),
    }


def _match_wav_to_ref(wav_path: Path, ref_map: dict[str, str]) -> str | None:
    """Empareja un archivo WAV con su clave en `ref_map`."""
    stem = wav_path.stem
    if stem in ref_map:
        return stem
    for key in ref_map:
        if key in stem:
            return key
    return None


def _mean_or_none(values: list[float | None]) -> float | None:
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 4)


def evaluate_wav_directory(
    wav_dir: str | Path,
    ref_map: dict[str, str],
    whisper_model_name: str = "base",
    use_whisper: bool = True,
) -> dict[str, Any]:
    """Evalúa todos los WAV de un directorio emparejados con `ref_map`.

    Calcula duración, estadísticas de F0 (si `parselmouth` está instalado)
    y WER mediante back-transcription con Whisper (si `whisper` está instalado
    y `use_whisper=True`).

    Args:
        wav_dir: Carpeta que contiene los archivos `.wav` sintetizados.
        ref_map: Diccionario `{identificador: texto_referencia}`.
        whisper_model_name: Tamaño del modelo Whisper (`tiny`, `base`, `small`, etc.).
        use_whisper: Si es False, omite la transcripción con Whisper.

    Returns:
        Diccionario con métricas agregadas y el desglose por muestra.
    """
    wav_dir_path = Path(wav_dir)
    if not wav_dir_path.is_dir():
        raise FileNotFoundError(f"Directorio no encontrado: {wav_dir_path}")

    whisper_model = None
    if use_whisper:
        try:
            import whisper  # type: ignore[import-not-found]

            whisper_model = whisper.load_model(whisper_model_name)
        except ImportError:
            whisper_model = None

    wav_files = sorted(wav_dir_path.glob("*.wav"))
    samples: list[dict[str, Any]] = []

    for wav_path in wav_files:
        key = _match_wav_to_ref(wav_path, ref_map)
        if key is None:
            continue

        reference = ref_map[key]
        duration_s = round(get_wav_duration(wav_path), 3)
        f0_stats = extract_f0_stats(wav_path)

        hypothesis: str | None = None
        wer_val: float | None = None
        if whisper_model is not None:
            result = whisper_model.transcribe(str(wav_path), language="es", fp16=False)
            hypothesis = str(result.get("text", "")).strip()
            wer_val = round(compute_wer(reference, hypothesis), 4)

        samples.append(
            {
                "id": key,
                "wav_path": str(wav_path),
                "reference": reference,
                "hypothesis": hypothesis,
                "wer": wer_val,
                "duration_s": duration_s,
                **f0_stats,
            }
        )

    return {
        "wav_dir": str(wav_dir_path),
        "num_evaluated": len(samples),
        "whisper_available": whisper_model is not None,
        "mean_wer": _mean_or_none([s["wer"] for s in samples]),
        "mean_duration_s": _mean_or_none([s["duration_s"] for s in samples]),
        "mean_f0_median_hz": _mean_or_none([s["f0_median_hz"] for s in samples]),
        "mean_f0_range_hz": _mean_or_none([s["f0_range_hz"] for s in samples]),
        "mean_f0_range_semitones": _mean_or_none(
            [s["f0_range_semitones"] for s in samples]
        ),
        "samples": samples,
    }


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Evalúa un directorio de WAVs sintetizados (WER, duración y F0)."
    )
    parser.add_argument(
        "--wav-dir",
        required=True,
        help="Directorio con archivos .wav nombrados por número (p. ej. 12526.wav).",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        help="Modelo de OpenAI Whisper para back-transcription (default: base).",
    )
    parser.add_argument(
        "--no-whisper",
        action="store_true",
        help="Omitir transcripción con Whisper.",
    )
    args = parser.parse_args()

    report = evaluate_wav_directory(
        wav_dir=args.wav_dir,
        ref_map=get_benchmark_ref_map(),
        whisper_model_name=args.whisper_model,
        use_whisper=not args.no_whisper,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _main()

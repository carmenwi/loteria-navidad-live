"""
Pipeline automático de Ingeniería de Audio (MIR + ASR + TD-PSOLA) para construir
un banco de voces real por rol prosódico a partir de grabaciones de los Niños de San Ildefonso.

Etapas del pipeline:
1. Limpieza de estudio (`ffmpeg` afftdn + highpass/lowpass + normalización) para
   eliminar ruido de bombos y eco de sala dejando la voz nítida.
2. Transcripción y alineado al milisegundo palabra por palabra (`faster-whisper`,
   `word_timestamps=True`, idioma español).
3. Clasificación automática por rol prosódico según la posición de cada palabra:
   - `mil_rapido` vs `mil_largo`
   - `melisma` (centenas sostenidas) vs `cadence` (final de número)
   - `prize_mil` / `prize_euros` («¡miiiil euuuros!»)
4. Normalización tonal con Praat TD-PSOLA (`praat-parselmouth`) a una tónica
   común para que todos los recortes reales encajen afinados al ensamblarlos.
5. Exportación a `data/voicebank_pro/` con `manifest.json` de cobertura y SNR.
"""

from __future__ import annotations
import json
import os
import re
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import parselmouth
from parselmouth.praat import call

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SR = 24000

VALID_NUMBER_WORDS = {
    "cero", "un", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
    "diez", "once", "doce", "trece", "catorce", "quince", "dieciseis", "diecisiete",
    "dieciocho", "diecinueve", "veinte", "veintiun", "veintiuno", "veintidos", "veintitres",
    "veinticuatro", "veinticinco", "veintiseis", "veintisiete", "veintiocho", "veintinueve",
    "treinta", "cuarenta", "cincuenta", "sesenta", "setenta", "ochenta", "noventa",
    "cien", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos",
    "seiscientos", "setecientos", "ochocientos", "novecientos",
    "mil", "y", "euros", "millones", "millon", "de",
}

HUNDREDS_WORDS = {
    "cien", "ciento", "doscientos", "trescientos", "cuatrocientos", "quinientos",
    "seiscientos", "setecientos", "ochocientos", "novecientos",
}


def normalize_word(w: str) -> str:
    w = w.lower().strip().strip(".,¡!¿?;:")
    # Si Whisper devuelve cifras ("1000", "1.000", "5"), convertirlas a palabra
    digits = re.sub(r"[.\s]", "", w)
    if digits == "1000":
        return "mil"
    if digits.isdigit() and len(digits) <= 2:
        from etl.spanish_numbers import numero_a_castellano
        w = numero_a_castellano(int(digits))
    w = re.sub(r"[^a-záéíóúüñ]", "", w)
    rep = str.maketrans("áéíóúü", "aeiouu")
    return w.translate(rep)


def clean_audio_to_wav(src_path: str, out_wav: str) -> str:
    """Limpia eco/ruido de sala y normaliza a mono 24 kHz PCM16."""
    af = (
        "highpass=f=130,lowpass=f=7600,"
        "afftdn=nf=-24:tn=1,"
        "loudnorm=I=-16:TP=-1.5:LRA=11"
    )
    cmd = [FFMPEG, "-y", "-i", src_path, "-af", af, "-ac", "1", "-ar", str(SR), out_wav]
    subprocess.run(cmd, capture_output=True, check=True)
    return out_wav


def _load_wav_float(path: str) -> np.ndarray:
    with wave.open(path, "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    return pcm.astype(np.float64) / 32768.0


def _save_wav_float(pcm: np.ndarray, out_path: str) -> None:
    peak = np.max(np.abs(pcm)) or 1.0
    pcm = (pcm / peak) * 0.90
    fade = min(int(0.010 * SR), len(pcm) // 4)
    if fade > 0:
        pcm[:fade] *= np.linspace(0, 1, fade)
        pcm[-fade:] *= np.linspace(1, 0, fade)
    pcm16 = np.clip(pcm * 32767.0, -32768, 32767).astype(np.int16)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm16.tobytes())


def _normalize_pitch_praat(seg: np.ndarray, target_hz: float = 392.0) -> tuple[np.ndarray, float]:
    """
    Alinea la mediana tonal del recorte real a `target_hz` usando Praat TD-PSOLA
    (sin artefactos de vocoder) y devuelve también la confianza/SNR estimada.
    """
    with tempfile.TemporaryDirectory() as tmp:
        in_w = os.path.join(tmp, "in.wav")
        _save_wav_float(seg, in_w)
        snd = parselmouth.Sound(in_w)
        pitch = snd.to_pitch(time_step=0.01, pitch_floor=140.0, pitch_ceiling=720.0)
        f0 = pitch.selected_array["frequency"]
        voiced = f0[f0 > 120.0]
        voiced_ratio = float(len(voiced)) / max(1, len(f0))
        if len(voiced) < 4:
            return seg, 0.0
        med_hz = float(np.median(voiced))
        ratio = float(np.clip(target_hz / med_hz, 0.78, 1.32))
        if abs(ratio - 1.0) < 0.03:
            return seg, voiced_ratio
        manip = call(snd, "To Manipulation", 0.01, 140.0, 720.0)
        pt = call(manip, "Extract pitch tier")
        call(pt, "Multiply frequencies", 0.0, snd.get_total_duration(), ratio)
        call([manip, pt], "Replace pitch tier")
        res = call(manip, "Get resynthesis (overlap-add)")
        return res.values[0].astype(np.float64), voiced_ratio


def classify_role(word: str, prev_word: str, next_word: str, dur_s: float) -> str:
    """Clasifica automáticamente el rol prosódico real de una palabra recortada."""
    if word == "euros":
        return "prize_euros"
    if word == "mil":
        if next_word == "euros":
            return "prize_mil"
        return "mil_largo" if dur_s >= 0.42 else "mil_rapido"
    if word in HUNDREDS_WORDS:
        return "melisma" if dur_s >= 0.45 else "cadence"
    if next_word in ("mil", "y"):
        return "recitative"
    if next_word in ("", "euros"):
        return "cadence"
    return "recitative"


def extract_valid_chant_windows(
    words: list[dict], max_window_s: float = 10.0
) -> list[list[dict]]:
    """
    Filtro anti-comentaristas:
    Localiza cada aparición de la palabra ancla «euros» y recorta ÚNICAMENTE los
    últimos `max_window_s` segundos (10 s por defecto) anteriores a «euros».
    Descarta cualquier ventana donde antes de «X euros» no se mencione un número
    válido de lotería (garantizando que solo entren cánticos reales de San Ildefonso).
    """
    windows: list[list[dict]] = []
    used_until = -1.0

    for idx, item in enumerate(words):
        if item["word"] != "euros":
            continue
        t_euros = item["end"]
        t_min = max(used_until, t_euros - max_window_s)

        # Recoger palabras dentro de [t_euros - 10s, t_euros]
        cand = [w for w in words[: idx + 1] if w["start"] >= t_min and w["end"] <= t_euros + 0.35]
        if len(cand) < 3:
            continue

        # Antes de «euros» debe haber un importe de premio («mil» o «de» en «millones de euros»)
        prev_before_euros = cand[-2]["word"]
        if prev_before_euros not in ("mil", "de", "cientos"):
            continue

        # Recortar desde la primera palabra numérica de la secuencia continua hacia atrás
        # (para eliminar cualquier frase previa de un comentarista dentro de esos 10 s)
        num_seq: list[dict] = [cand[-1], cand[-2]]
        non_num_streak = 0
        for w in reversed(cand[:-2]):
            if w["word"] in VALID_NUMBER_WORDS:
                num_seq.append(w)
                non_num_streak = 0
            else:
                non_num_streak += 1
                if non_num_streak >= 2:
                    break
        num_seq.reverse()

        # Exigir al menos 2 palabras numéricas ANTES del importe («X euros»)
        num_before_prize = [w for w in num_seq[:-2] if w["word"] in VALID_NUMBER_WORDS and w["word"] != "y"]
        if len(num_before_prize) < 2:
            continue

        windows.append(num_seq)
        used_until = t_euros
    return windows


def build_voicebank_from_dir(
    input_dir: str,
    out_dir: str,
    whisper_model: str = "base",
    target_hz: float = 392.0,
    max_window_s: float = 10.0,
) -> dict:
    """Ejecuta el pipeline completo sobre todos los audios de `input_dir`."""
    from faster_whisper import WhisperModel

    os.makedirs(out_dir, exist_ok=True)
    audio_files = sorted(
        str(p) for p in Path(input_dir).iterdir()
        if p.suffix.lower() in (".wav", ".mp3", ".webm", ".m4a", ".ogg")
    )
    if not audio_files:
        raise FileNotFoundError(f"No hay archivos de audio en {input_dir}")

    print(f"[Voicebank] Cargando faster-whisper ({whisper_model}, int8 CPU)...")
    model = WhisperModel(whisper_model, device="cpu", compute_type="int8")

    # Guardamos la mejor toma (mayor score de claridad) para cada clave "<palabra>__<rol>"
    best_takes: dict[str, dict] = {}
    valid_chants_count = 0

    with tempfile.TemporaryDirectory() as tmp:
        for src in audio_files:
            base = Path(src).stem
            clean_wav = os.path.join(tmp, f"{base}_clean.wav")
            print(f"[Voicebank] Limpiando y transcribiendo: {Path(src).name}")
            clean_audio_to_wav(src, clean_wav)
            full_pcm = _load_wav_float(clean_wav)
            # Remuestrear a 16 kHz float32 para faster-whisper (evita dependencia de PyAV)
            n16 = int(round(len(full_pcm) * 16000 / SR))
            audio_16k = np.interp(
                np.linspace(0, len(full_pcm) - 1, n16),
                np.arange(len(full_pcm)),
                full_pcm,
            ).astype(np.float32)

            segments, _ = model.transcribe(
                audio_16k,
                language="es",
                word_timestamps=True,
                vad_filter=False,
                initial_prompt=(
                    "Veinticuatro mil trescientos noventa, mil euros. "
                    "Treinta y cuatro mil quinientos, mil euros. "
                    "Cincuenta y cuatro mil ochenta y nueve, mil euros."
                ),
            )
            words = []
            for seg in segments:
                for w in (seg.words or []):
                    nw = normalize_word(w.word)
                    if nw:
                        words.append({
                            "word": nw,
                            "start": float(w.start),
                            "end": float(w.end),
                            "prob": float(getattr(w, "probability", 0.7)),
                        })

            chant_windows = extract_valid_chant_windows(words, max_window_s=max_window_s)
            valid_chants_count += len(chant_windows)
            print(f"[Voicebank] Ventanas válidas (<{max_window_s:.0f}s antes de 'euros' con número): {len(chant_windows)}")

            for win in chant_windows:
                for i, item in enumerate(win):
                    w = item["word"]
                    if w not in VALID_NUMBER_WORDS:
                        continue
                    dur_s = item["end"] - item["start"]
                    if dur_s < 0.08 or dur_s > 2.2:
                        continue

                    prev_w = win[i - 1]["word"] if i > 0 else ""
                    next_w = win[i + 1]["word"] if i + 1 < len(win) else ""
                    role = classify_role(w, prev_w, next_w, dur_s)

                    i0 = max(0, int((item["start"] - 0.015) * SR))
                    i1 = min(len(full_pcm), int((item["end"] + 0.025) * SR))
                    seg_pcm = full_pcm[i0:i1]
                    if len(seg_pcm) < int(0.08 * SR):
                        continue

                    rms = float(np.sqrt(np.mean(seg_pcm ** 2)))
                    if rms < 0.015:
                        continue

                    tuned_pcm, voiced_ratio = _normalize_pitch_praat(seg_pcm, target_hz=target_hz)
                    score = item["prob"] * 0.55 + voiced_ratio * 0.35 + min(rms * 4.0, 0.10)

                    key = f"{w}__{role}"
                    if key not in best_takes or score > best_takes[key]["score"]:
                        out_wav = os.path.join(out_dir, f"{key}.wav")
                        _save_wav_float(tuned_pcm, out_wav)
                        best_takes[key] = {
                            "word": w,
                            "role": role,
                            "file": f"{key}.wav",
                            "dur_s": round(len(tuned_pcm) / SR, 3),
                            "score": round(score, 3),
                            "source": Path(src).name,
                        }

    manifest = {
        "target_hz": target_hz,
        "sample_rate": SR,
        "max_window_s": max_window_s,
        "valid_chant_windows": valid_chants_count,
        "total_clips": len(best_takes),
        "clips": best_takes,
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[Voicebank] Listo: {len(best_takes)} recortes reales guardados en {out_dir}")
    return manifest


if __name__ == "__main__":
    src_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "data", "raw_clips")
    dst_dir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), "..", "data", "voicebank_pro")
    build_voicebank_from_dir(src_dir, dst_dir)

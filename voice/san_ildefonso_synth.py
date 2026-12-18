"""
Motor prosódico basado en reglas + Praat TD-PSOLA (`praat-parselmouth`) para recrear
la cantinela alegre de los Niños de San Ildefonso con voz natural de niña de doblaje animado.

Por qué esta arquitectura suena natural y NO robótica:
1. Frase continua (cero palabras cortadas): `edge-tts` (`es-ES-XimenaNeural`) pronuncia el
   número entero en una sola frase fluida y nos devuelve los timestamps exactos al milisegundo
   de cada palabra (`WordBoundary`).
2. Reglas morfológicas de San Ildefonso según las cifras del número (00000–99999):
   - 24390 (miles + centenas + decenas): «veinticuatro mil» (rápido) | «trescieeeentos» (+2.8 st, x1.50) | «noventa» (cadencia -2.2 st)
   - 34500 (miles + centena redonda):    «treinta y cuatro» (rápido) | «miiiiil» (+3.0 st, x1.80)        | «quinientos» (cadencia -2.4 st)
   - 54089 (miles + sin centenas):       «cincuenta y cuatro» (rápido)| «miiiiil» (+3.0 st, x1.80)       | «ochenta y nueve» (cadencia -2.4 st)
   - 00100 (solo centena):               «cieeeen» (arco completo 0 -> +3.0 -> -2.4 st, x1.82)
   - Premio («¡Mil euros!»):             «miiiiil» (+3.6 st, x1.85)  | «euuuros» (+1.6 st -> -2.0 st, x1.48)
3. Resíntesis TD-PSOLA (Praat Overlap-Add): modifica pitch y estira solo el núcleo vocálico
   directamente sobre los pulsos glotales humanos reales (sin vocoder espectral) y conserva
   un 25 % de la micro-inflexión alegre natural de la actriz.
"""

from __future__ import annotations
import asyncio
import os
import subprocess
import tempfile
import wave
from dataclasses import dataclass
import edge_tts
import imageio_ffmpeg
import numpy as np
import parselmouth
from parselmouth.praat import call

from etl.spanish_numbers import numero_a_castellano, premio_a_castellano

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SR = 24000
VOICE_NAME = os.environ.get("LOTERIA_VOICE", "es-ES-XimenaNeural")
VOICE_PITCH = os.environ.get("LOTERIA_PITCH", "+34Hz")
VOICE_RATE = os.environ.get("LOTERIA_RATE", "+6%")


@dataclass
class WordTiming:
    text: str
    start: float
    end: float
    role: str = "recitative"


async def _tts_with_boundaries(text: str, mp3_path: str, pitch: str, rate: str) -> list[WordTiming]:
    """Genera el MP3 continuo con edge-tts y captura los timestamps exactos de cada palabra."""
    comm = edge_tts.Communicate(
        text, voice=VOICE_NAME, pitch=pitch, rate=rate, boundary="WordBoundary"
    )
    words: list[WordTiming] = []
    with open(mp3_path, "wb") as f:
        async for chunk in comm.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                f.write(chunk["data"])
            elif ctype == "WordBoundary":
                t0 = chunk["offset"] / 1e7
                dur = chunk["duration"] / 1e7
                wtxt = str(chunk.get("text", "")).strip().lower()
                if wtxt:
                    words.append(WordTiming(text=wtxt, start=t0, end=t0 + dur))
    return words


def _mp3_to_wav(mp3_path: str, wav_path: str) -> None:
    cmd = [FFMPEG, "-y", "-i", mp3_path, "-ac", "1", "-ar", str(SR), wav_path]
    subprocess.run(cmd, capture_output=True, check=True)


def _fallback_words(text: str, total_dur: float) -> list[WordTiming]:
    """Si alguna voz no emitiera WordBoundary, estima los límites proporcionalmente."""
    toks = [w.strip("¡!.,?").lower() for w in text.split() if w.strip("¡!.,?")]
    if not toks:
        return []
    weights = np.array([max(2, len(t)) for t in toks], dtype=float)
    weights /= weights.sum()
    t = 0.04
    usable = max(0.2, total_dur - 0.10)
    out = []
    for tok, w in zip(toks, weights):
        d = usable * w
        out.append(WordTiming(text=tok, start=t, end=t + d))
        t += d
    return out


def assign_number_roles(numero: str | int, words: list[WordTiming]) -> list[WordTiming]:
    """
    Aplica las reglas melódicas exactas de San Ildefonso según la estructura de cifras
    del número (00000–99999) sobre los timestamps reales de cada palabra.
    """
    if not words:
        return words

    n = int(str(numero).strip())
    miles, resto = divmod(n, 1000)
    centenas, decenas = divmod(resto, 100)

    mil_idx = next((i for i, w in enumerate(words) if w.text == "mil"), -1)

    # Caso 1: miles + centenas + decenas (ej. 24390 -> veinticuatro mil | trescieeeentos | noventa)
    if miles > 0 and centenas > 0 and decenas > 0 and mil_idx >= 0:
        for i, w in enumerate(words):
            if i <= mil_idx:
                w.role = "recitative"
            elif i == mil_idx + 1:
                w.role = "melisma"
            elif i == len(words) - 1:
                w.role = "cadence_end"
            else:
                w.role = "cadence_mid"
        return words

    # Caso 2: miles + centena redonda (ej. 34500 -> treinta y cuatro | miiiiil | quinientos)
    if miles > 0 and centenas > 0 and decenas == 0 and mil_idx >= 0:
        for i, w in enumerate(words):
            if i < mil_idx:
                w.role = "recitative"
            elif i == mil_idx:
                w.role = "melisma_short"
            else:
                w.role = "cadence_end"
        return words

    # Caso 3: miles + sin centenas (ej. 54089 -> cincuenta y cuatro | miiiiil | ochenta y nueve)
    if miles > 0 and centenas == 0 and decenas > 0 and mil_idx >= 0:
        for i, w in enumerate(words):
            if i < mil_idx:
                w.role = "recitative"
            elif i == mil_idx:
                w.role = "melisma_short"
            elif i == len(words) - 1:
                w.role = "cadence_end"
            else:
                w.role = "cadence_mid"
        return words

    # Caso 4: miles exactos (ej. 24000 -> veinticuatro | miiiiil)
    if miles > 0 and resto == 0 and mil_idx >= 0:
        for i, w in enumerate(words):
            w.role = "recitative" if i < mil_idx else "solo_arc"
        return words

    # Caso 5: < 1000 con centenas y decenas (ej. 00834 -> ochocieeentos | treinta y cuatro)
    if miles == 0 and centenas > 0 and decenas > 0:
        for i, w in enumerate(words):
            if i == 0:
                w.role = "melisma"
            elif i == len(words) - 1:
                w.role = "cadence_end"
            else:
                w.role = "cadence_mid"
        return words

    # Caso 6: < 1000 de 1 unidad (ej. 00100 -> cieeeen, 00042 -> cuarenta y dos)
    for i, w in enumerate(words):
        w.role = "solo_arc" if i == len(words) - 1 else "recitative"
    return words


def assign_prize_roles(premio_label: str, words: list[WordTiming]) -> list[WordTiming]:
    """Asigna la cantinela del premio («¡miiiiil euuuros!» o premio gordo)."""
    if not words:
        return words
    if len(words) == 2 and words[0].text == "mil":
        words[0].role = "prize_hi"
        words[1].role = "prize_lo"
        return words
    for i, w in enumerate(words):
        if i == len(words) - 1:
            w.role = "prize_lo"
        elif i == len(words) - 2:
            w.role = "prize_hi"
        else:
            w.role = "recitative"
    return words


# Perfil musical por rol: (dur_factor, semitones_knots_u, semitones_knots_val)
ROLE_PROFILES: dict[str, tuple[float, tuple[float, ...], tuple[float, ...]]] = {
    "recitative":    (0.92, (0.0, 0.5, 1.0),             (0.0, 0.3, 0.0)),
    "melisma":       (1.52, (0.0, 0.22, 0.78, 1.0),      (0.8, 2.8, 2.8, 1.8)),
    "melisma_short": (1.82, (0.0, 0.18, 0.80, 1.0),      (0.8, 3.0, 3.0, 2.0)),
    "cadence_mid":   (1.02, (0.0, 0.5, 1.0),             (0.6, 0.4, 0.0)),
    "cadence_end":   (1.26, (0.0, 0.25, 0.72, 1.0),      (0.4, -0.4, -1.8, -2.5)),
    "solo_arc":      (1.85, (0.0, 0.20, 0.58, 0.84, 1.0),(0.0, 3.0, 3.0, -0.8, -2.4)),
    "prize_hi":      (1.88, (0.0, 0.15, 0.85, 1.0),      (2.0, 3.6, 3.6, 2.8)),
    "prize_lo":      (1.50, (0.0, 0.18, 0.65, 0.88, 1.0),(1.8, 1.6, 1.3, -0.8, -2.0)),
}


def _apply_praat_psola(
    wav_path: str, words: list[WordTiming], excited: bool = False
) -> np.ndarray:
    """
    Aplica la melodía y estiramiento vocálico de San Ildefonso usando Praat TD-PSOLA
    (overlap-add sobre los pulsos glotales originales -> cero artefacto de vocoder).
    """
    snd = parselmouth.Sound(wav_path)
    total_dur = snd.get_total_duration()
    if not words:
        return snd.values[0].astype(np.float64)

    pitch_obj = snd.to_pitch(time_step=0.01, pitch_floor=120.0, pitch_ceiling=680.0)
    orig_f0 = pitch_obj.selected_array["frequency"]
    voiced_vals = orig_f0[orig_f0 > 80.0]
    if len(voiced_vals) < 5:
        return snd.values[0].astype(np.float64)

    # Tónica en el registro dulce y natural de la actriz (sin forzarla a zona artificial)
    base_hz = float(np.median(voiced_vals)) * (1.10 if excited else 1.04)
    base_hz = float(np.clip(base_hz, 300.0, 410.0))

    manip = call(snd, "To Manipulation", 0.01, 120.0, 680.0)

    # 1. DurationTier: estira suavemente SOLO el núcleo vocálico de cada palabra
    dur_tier = call("Create DurationTier", "dur", 0.0, total_dur)
    for w in words:
        factor, _, _ = ROLE_PROFILES.get(w.role, ROLE_PROFILES["recitative"])
        wd = max(0.04, w.end - w.start)
        if abs(factor - 1.0) < 0.03:
            continue
        # Rampa suave hacia el núcleo vocálico para dejar intactas las consonantes
        t_a = max(0.002, w.start)
        t_b = min(total_dur - 0.004, w.start + wd * 0.22)
        t_c = min(total_dur - 0.003, w.start + wd * 0.78)
        t_d = min(total_dur - 0.001, w.end)
        call(dur_tier, "Add point", t_a, 1.0)
        call(dur_tier, "Add point", t_b, factor)
        call(dur_tier, "Add point", t_c, factor)
        call(dur_tier, "Add point", t_d, 1.0)
    call([manip, dur_tier], "Replace duration tier")

    # 2. PitchTier: 76 % curva musical de San Ildefonso + 24 % micro-inflexión alegre real
    pitch_tier = call("Create PitchTier", "pitch", 0.0, total_dur)
    orig_med = float(np.median(voiced_vals))
    times = pitch_obj.xs()
    for t_val, f_orig in zip(times, orig_f0):
        if f_orig <= 80.0:
            continue
        # Buscar en qué palabra cae este instante
        active = None
        for w in words:
            if w.start <= t_val <= w.end:
                active = w
                break
        if active is None:
            # Entre palabras: interpolar hacia la palabra más cercana
            active = min(words, key=lambda w: min(abs(t_val - w.start), abs(t_val - w.end)))
        _, ku, kv = ROLE_PROFILES.get(active.role, ROLE_PROFILES["recitative"])
        u = float(np.clip((t_val - active.start) / max(0.03, active.end - active.start), 0.0, 1.0))
        st_offset = float(np.interp(u, ku, kv))
        target_hz = base_hz * (2.0 ** (st_offset / 12.0))

        # Mezcla orgánica que conserva la chispa humana de doblaje
        rel = float(np.clip(f_orig / orig_med, 0.86, 1.16))
        # Micro-vibrato alegre muy sutil solo en notas sostenidas (melisma / prize)
        vib = 1.0
        if active.role in ("melisma", "melisma_short", "solo_arc", "prize_hi", "prize_lo"):
            vib = 1.0 + 0.007 * np.sin(2.0 * np.pi * 5.2 * t_val)
        final_hz = target_hz * (0.76 + 0.24 * rel) * vib
        call(pitch_tier, "Add point", float(t_val), float(np.clip(final_hz, 150.0, 620.0)))

    call([manip, pitch_tier], "Replace pitch tier")
    resynth = call(manip, "Get resynthesis (overlap-add)")
    pcm = resynth.values[0].astype(np.float64)

    # Recortar silencios sobrantes en los extremos
    nz = np.where(np.abs(pcm) > 0.01)[0]
    if len(nz) > 0:
        i0 = max(0, int(nz[0]) - int(0.02 * SR))
        i1 = min(len(pcm), int(nz[-1]) + int(0.04 * SR))
        pcm = pcm[i0:i1]
    return pcm


def synthesize_lottery_chant(numero: str, premio_label: str, out_wav: str) -> str:
    """
    Genera el archivo WAV completo con voz natural de niña de doblaje animado
    imitando la entonación y ritmo de San Ildefonso según las cifras del número.
    """
    num_txt = f"¡{numero_a_castellano(numero).capitalize()}!"
    prz_txt = f"¡{premio_a_castellano(premio_label).capitalize()}!"
    excited = any(k in premio_label.lower() for k in ("gordo", "segundo", "tercero", "400.000", "125.000"))

    with tempfile.TemporaryDirectory() as tmp:
        mp3_num = os.path.join(tmp, "num.mp3")
        mp3_prz = os.path.join(tmp, "prz.mp3")
        wav_num = os.path.join(tmp, "num.wav")
        wav_prz = os.path.join(tmp, "prz.wav")

        async def _gen_both():
            return await asyncio.gather(
                _tts_with_boundaries(num_txt, mp3_num, VOICE_PITCH, VOICE_RATE),
                _tts_with_boundaries(prz_txt, mp3_prz, VOICE_PITCH, "+2%"),
            )

        w_num, w_prz = asyncio.run(_gen_both())
        _mp3_to_wav(mp3_num, wav_num)
        _mp3_to_wav(mp3_prz, wav_prz)

        if not w_num:
            w_num = _fallback_words(num_txt, parselmouth.Sound(wav_num).get_total_duration())
        if not w_prz:
            w_prz = _fallback_words(prz_txt, parselmouth.Sound(wav_prz).get_total_duration())

        w_num = assign_number_roles(numero, w_num)
        w_prz = assign_prize_roles(premio_label, w_prz)

        pcm_num = _apply_praat_psola(wav_num, w_num, excited=excited)
        pcm_prz = _apply_praat_psola(wav_prz, w_prz, excited=excited)

    # Pausa respiratoria natural de 130 ms entre el número y «¡miiiiil euuuros!»
    pause = np.zeros(int(0.13 * SR), dtype=np.float64)
    full = np.concatenate([pcm_num, pause, pcm_prz])

    # Normalización limpia + fade-in/out de 12 ms
    peak = np.max(np.abs(full)) or 1.0
    full = (full / peak) * 0.90
    fade = min(int(0.012 * SR), len(full) // 4)
    if fade > 0:
        full[:fade] *= np.linspace(0, 1, fade)
        full[-fade:] *= np.linspace(1, 0, fade)

    pcm16 = np.clip(full * 32767.0, -32768, 32767).astype(np.int16)
    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    with wave.open(out_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm16.tobytes())

    return out_wav


if __name__ == "__main__":
    base_dir = os.path.join(os.path.dirname(__file__), "..", "data", "pruebas")
    os.makedirs(base_dir, exist_ok=True)
    for num in ("24390", "34500", "00100", "54089"):
        out = os.path.join(base_dir, f"{num}_psola_natural.wav")
        synthesize_lottery_chant(num, "1.000 € · Pedrea", out)
        print(f"OK {num} -> {os.path.abspath(out)}")
    # Actualizar también el WAV de muestra por defecto de OBS
    default_wav = os.path.join(os.path.dirname(__file__), "..", "data", "prueba_san_ildefonso.wav")
    synthesize_lottery_chant("24390", "1.000 € · Pedrea", default_wav)
    print("OK default ->", os.path.abspath(default_wav))

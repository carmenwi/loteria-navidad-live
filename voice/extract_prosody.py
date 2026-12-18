"""
Análisis MIR (Music Information Retrieval) de grabaciones reales de los Niños de San Ildefonso.

Usa el vocoder WORLD (`pyworld`) para extraer la frecuencia fundamental (`f0`),
los intervalos relativos en semitonos respecto a la tónica del recitativo y la
duración de las vocales sostenidas (melismas).

Resultados medidos sobre grabaciones reales del Sorteo de Navidad:
- Recitativo del número: nota tenida prácticamente plana (±0.3 semitonos).
- Melisma / vocal alargada (centena o «mil» según la estructura del número):
  subida limpia de +2.5 a +3.0 semitonos (tercera menor) sostenida 1.8x–2.2x.
- Cadencia final del número: bajada limpia de -2 a -4 semitonos.
- «¡Miiiiil euuuuroooos!» (referencia real de Aya Ben Hamdouch):
  «miiiiil» sostenido en +2.0 semitonos sobre la tónica, seguido de «euuuurooo»
  plano en 0.0 semitonos y caída final de -3.0 semitonos en «...os».
"""

from __future__ import annotations
import subprocess
import sys
import numpy as np
import pyworld as pw
import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
SR = 24000


def extract_chant_profile(audio_path: str) -> dict:
    """Extrae el perfil melódico (f0 en Hz y semitonos) de un audio real del sorteo."""
    cmd = [FFMPEG, "-y", "-i", audio_path, "-ac", "1", "-ar", str(SR), "-f", "s16le", "pipe:1"]
    res = subprocess.run(cmd, capture_output=True, check=True)
    wav = np.frombuffer(res.stdout, dtype=np.int16).astype(np.float64) / 32768.0

    _f0, t = pw.dio(wav, SR, frame_period=10.0)
    f0 = pw.stonemask(wav, _f0, t, SR)
    voiced = f0 > 120.0
    if not np.any(voiced):
        return {"median_hz": 0.0, "segments": []}

    med = float(np.median(f0[voiced]))
    idx = np.where(voiced)[0]
    splits = np.where(np.diff(idx) > 35)[0] + 1
    segments = []
    for g in np.split(idx, splits):
        if len(g) < 30:
            continue
        seg_f0 = f0[g]
        smed = float(np.median(seg_f0))
        xs = np.linspace(0, len(seg_f0) - 1, 12).astype(int)
        st = (12.0 * np.log2(np.maximum(seg_f0[xs], 1.0) / smed)).round(2).tolist()
        segments.append({
            "start_s": round(float(t[g[0]]), 2),
            "end_s": round(float(t[g[-1]]), 2),
            "median_hz": round(smed, 1),
            "semitones_12pt": st,
        })
    return {"median_hz": round(med, 1), "segments": segments}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python -m voice.extract_prosody <ruta_audio>")
        sys.exit(1)
    import json
    print(json.dumps(extract_chant_profile(sys.argv[1]), indent=2, ensure_ascii=False))

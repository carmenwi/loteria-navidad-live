"""
Curación de frases completas cantadas de los Niños de San Ildefonso (2.0–8.0 s)
para el fine-tuning de ``jpgallegoar/F5-Spanish`` (``SWivid/F5-TTS``).

Principio rector
----------------
En síntesis neuronal por flujo (F5-TTS), trocear palabras aisladas destruye la
coarticulación, el vibrato y la cadencia melódica de la pedrea. Este módulo
extrae únicamente **enunciados completos** (número + premio, p. ej.
``"doce mil quinientos veintiséis, mil euros."``), valida estrictamente la
gramática numérica española para descartar ruido de comentaristas o errores de
ASR, agrupa por consistencia de locutor (F0 en semitonos) y exporta el CSV en el
formato exacto ``audio_file|text`` de ``SWivid/F5-TTS``.
"""

from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any

from etl.spanish_numbers import numero_a_castellano

# ---------------------------------------------------------------------------
# Léxico y gramática estricta de números en castellano (0 .. 99999)
# ---------------------------------------------------------------------------

_UNITS_1_9: dict[str, int] = {
    "uno": 1,
    "dos": 2,
    "tres": 3,
    "cuatro": 4,
    "cinco": 5,
    "seis": 6,
    "siete": 7,
    "ocho": 8,
    "nueve": 9,
}

_UNITS_10_29: dict[str, int] = {
    "diez": 10,
    "once": 11,
    "doce": 12,
    "trece": 13,
    "catorce": 14,
    "quince": 15,
    "dieciseis": 16,
    "diecisiete": 17,
    "dieciocho": 18,
    "diecinueve": 19,
    "veinte": 20,
    "veintiuno": 21,
    "veintidos": 22,
    "veintitres": 23,
    "veinticuatro": 24,
    "veinticinco": 25,
    "veintiseis": 26,
    "veintisiete": 27,
    "veintiocho": 28,
    "veintinueve": 29,
}

_TENS_30_90: dict[str, int] = {
    "treinta": 30,
    "cuarenta": 40,
    "cincuenta": 50,
    "sesenta": 60,
    "setenta": 70,
    "ochenta": 80,
    "noventa": 90,
}

_HUNDREDS_200_900: dict[str, int] = {
    "doscientos": 200,
    "trescientos": 300,
    "cuatrocientos": 400,
    "quinientos": 500,
    "seiscientos": 600,
    "setecientos": 700,
    "ochocientos": 800,
    "novecientos": 900,
}

SPANISH_NUMBER_TOKENS: frozenset[str] = frozenset(
    {"cero", "un", "veintiun", "y", "cien", "ciento", "mil"}
    | set(_UNITS_1_9.keys())
    | set(_UNITS_10_29.keys())
    | set(_TENS_30_90.keys())
    | set(_HUNDREDS_200_900.keys())
)

_NON_ALPHA_RE = re.compile(r"[^a-z]")


def normalize_spanish_token(word: str) -> str:
    """Normaliza un token en español a minúsculas ASCII sin tildes ni signos."""
    if not isinstance(word, str):
        return ""
    w = word.strip().lower().strip(".,¡!¿?;:\"'()[]-")
    w = unicodedata.normalize("NFD", w)
    w = "".join(ch for ch in w if unicodedata.category(ch) != "Mn")
    w = _NON_ALPHA_RE.sub("", w)
    return "euros" if w == "euro" else w


def _parse_under_100(tokens: list[str], allow_apocope: bool) -> int | None:
    """Parsea estrictamente un número en 1..99 (respetando apócope antes de 'mil')."""
    n_toks = len(tokens)
    if n_toks == 1:
        tok = tokens[0]
        if tok == "un":
            return 1 if allow_apocope else None
        if tok == "uno":
            return 1 if not allow_apocope else None
        if tok == "veintiun":
            return 21 if allow_apocope else None
        if tok == "veintiuno":
            return 21 if not allow_apocope else None
        if tok in _UNITS_1_9:
            return _UNITS_1_9[tok]
        if tok in _UNITS_10_29:
            return _UNITS_10_29[tok]
        if tok in _TENS_30_90:
            return _TENS_30_90[tok]
        return None

    if n_toks == 3:
        tens_tok, conj_tok, unit_tok = tokens
        if tens_tok not in _TENS_30_90 or conj_tok != "y":
            return None
        if unit_tok == "un":
            return (_TENS_30_90[tens_tok] + 1) if allow_apocope else None
        if unit_tok == "uno":
            return (_TENS_30_90[tens_tok] + 1) if not allow_apocope else None
        if unit_tok in _UNITS_1_9:
            return _TENS_30_90[tens_tok] + _UNITS_1_9[unit_tok]
        return None

    return None


def _parse_under_1000(tokens: list[str], allow_apocope: bool = False) -> int | None:
    """Parsea estrictamente un número en 1..999."""
    if not tokens:
        return None

    first = tokens[0]
    rest = tokens[1:]

    if first == "cien":
        return 100 if not rest else None

    if first == "ciento":
        if not rest:
            return None
        rem = _parse_under_100(rest, allow_apocope=allow_apocope)
        return (100 + rem) if rem is not None else None

    if first in _HUNDREDS_200_900:
        base = _HUNDREDS_200_900[first]
        if not rest:
            return base
        rem = _parse_under_100(rest, allow_apocope=allow_apocope)
        return (base + rem) if rem is not None else None

    return _parse_under_100(tokens, allow_apocope=allow_apocope)


def spanish_words_to_int(tokens: list[str]) -> int | None:
    """
    Parsea estrictamente una secuencia de palabras numéricas en castellano
    (rango ``0..99999``) y devuelve el entero correspondiente, o ``None`` si la
    secuencia está mal formada o contiene ruido de ASR.
    """
    if not tokens:
        return None

    norm: list[str] = []
    for raw in tokens:
        if not isinstance(raw, str):
            return None
        stripped = raw.strip()
        if not stripped:
            return None
        tk = normalize_spanish_token(stripped)
        # Rechazar tokens con dígitos o signos internos que alteren la palabra
        if not tk or tk not in SPANISH_NUMBER_TOKENS:
            return None
        norm.append(tk)

    if norm == ["cero"]:
        return 0
    if "cero" in norm:
        return None

    mil_indices = [idx for idx, tk in enumerate(norm) if tk == "mil"]
    if len(mil_indices) > 1:
        return None

    if not mil_indices:
        val = _parse_under_1000(norm, allow_apocope=False)
        return val

    mil_idx = mil_indices[0]
    left = norm[:mil_idx]
    right = norm[mil_idx + 1 :]

    if not left:
        thousands = 1
    else:
        thousands = _parse_under_100(left, allow_apocope=True)
        # En castellano 1000 es "mil", nunca "un mil" ni "uno mil"
        if thousands is None or thousands < 2:
            return None

    if not right:
        remainder = 0
    else:
        remainder = _parse_under_1000(right, allow_apocope=False)
        if remainder is None:
            return None

    total = thousands * 1000 + remainder
    if not (0 <= total <= 99999):
        return None
    return total


def canonicalize_chant_text(number: int, prize_phrase: str = "mil euros") -> str:
    """
    Genera la transcripción ortográfica exacta (con tildes, sin dígitos y con
    puntuación uniforme) para entrenar F5-TTS.

    Ejemplo:
        >>> canonicalize_chant_text(12526)
        'doce mil quinientos veintiséis, mil euros.'
    """
    if isinstance(number, bool) or not isinstance(number, int):
        raise ValueError(f"Se esperaba un entero en 0..99999, recibido: {number!r}")
    if not (0 <= number <= 99999):
        raise ValueError(f"Número fuera del rango de Lotería (0..99999): {number}")

    num_text = numero_a_castellano(number).strip()
    prize_clean = " ".join(str(prize_phrase).strip().strip(".,;:!?").lower().split())
    if not prize_clean:
        return f"{num_text}."
    return f"{num_text}, {prize_clean}."


def _extract_token(item: dict[str, Any]) -> str:
    if "token" in item and item["token"] is not None:
        return normalize_spanish_token(str(item["token"]))
    return normalize_spanish_token(str(item.get("word", "")))


def _extract_prob(item: dict[str, Any]) -> float:
    if "prob" in item and item["prob"] is not None:
        return float(item["prob"])
    if "probability" in item and item["probability"] is not None:
        return float(item["probability"])
    return 1.0


def _detect_prize_anchor(
    tokens: list[str],
    aligned_words: list[dict[str, Any]],
    euros_idx: int,
    min_idx: int,
    max_prize_gap_s: float = 1.2,
) -> tuple[int, str] | None:
    """
    Detecta si el token ``'euros'`` en ``euros_idx`` cierra un premio válido:
    - Pedrea estándar: ``"mil euros"``
    - Premio mayor: ``"<N> millones de euros"`` o ``"un millón de euros"``

    Devuelve ``(prize_start_idx, canonical_prize_phrase)`` o ``None``.
    """
    if euros_idx <= min_idx:
        return None

    # Caso 1: Premio mayor ("<cantidad> millones de euros" / "un millón de euros")
    if (
        euros_idx - 2 >= min_idx
        and tokens[euros_idx - 1] == "de"
        and tokens[euros_idx - 2] in ("millones", "millon")
    ):
        g1 = float(aligned_words[euros_idx]["start"]) - float(aligned_words[euros_idx - 1]["end"])
        g2 = float(aligned_words[euros_idx - 1]["start"]) - float(aligned_words[euros_idx - 2]["end"])
        if g1 <= max_prize_gap_s and g2 <= max_prize_gap_s:
            qty_idx = euros_idx - 3
            if qty_idx >= min_idx and tokens[qty_idx] in ("un", "dos", "tres", "cuatro"):
                g3 = float(aligned_words[euros_idx - 2]["start"]) - float(
                    aligned_words[qty_idx]["end"]
                )
                if g3 <= max_prize_gap_s:
                    qty_tok = tokens[qty_idx]
                    unit_word = "millón" if qty_tok == "un" else "millones"
                    return qty_idx, f"{qty_tok} {unit_word} de euros"

    # Caso 2: Pedrea estándar ("mil euros")
    if euros_idx - 1 >= min_idx and tokens[euros_idx - 1] == "mil":
        gap = float(aligned_words[euros_idx]["start"]) - float(aligned_words[euros_idx - 1]["end"])
        if gap <= max_prize_gap_s:
            return euros_idx - 1, "mil euros"

    return None


def extract_complete_chant_utterances(
    aligned_words: list[dict[str, Any]],
    max_pre_euros_s: float = 9.0,
    min_dur_s: float = 2.0,
    max_dur_s: float = 8.0,
    min_avg_prob: float = 0.65,
) -> list[dict[str, Any]]:
    """
    Extrae enunciados completos cantados (número + premio) a partir de una lista
    de palabras alineadas con marcas temporales.

    Algoritmo
    ---------
    1. Localiza cada ancla ``"euros"`` precedida por ``"mil"`` (o por un premio
       mayor ``"<N> millones de euros"``).
    2. Retrocede desde el inicio del premio para capturar la frase numérica
       contigua máxima dentro de ``max_pre_euros_s`` (sin cruzar silencios
       largos ni solapar enunciados previos).
    3. Valida el número estrictamente con :func:`spanish_words_to_int` para
       descartar charla de comentaristas o transcripciones corruptas.
    4. Filtra por duración ``[min_dur_s, max_dur_s]`` y confianza media
       ``avg_prob >= min_avg_prob``.
    """
    if not aligned_words:
        return []

    tokens = [_extract_token(w) for w in aligned_words]
    utterances: list[dict[str, Any]] = []
    last_used_end_idx = -1

    max_intra_num_gap_s = 1.8
    max_num_to_prize_gap_s = 2.5

    for i, tok in enumerate(tokens):
        if tok != "euros":
            continue

        anchor = _detect_prize_anchor(
            tokens=tokens,
            aligned_words=aligned_words,
            euros_idx=i,
            min_idx=last_used_end_idx + 1,
        )
        if anchor is None:
            continue

        prize_start_idx, prize_phrase = anchor
        euros_end = float(aligned_words[i]["end"])
        prize_start_t = float(aligned_words[prize_start_idx]["start"])

        # Retroceder capturando la secuencia contigua máxima de tokens numéricos
        num_start = prize_start_idx
        j = prize_start_idx - 1
        while j > last_used_end_idx:
            cand_tok = tokens[j]
            if cand_tok not in SPANISH_NUMBER_TOKENS:
                break

            cand_start = float(aligned_words[j]["start"])
            cand_end = float(aligned_words[j]["end"])

            if euros_end - cand_start > max_pre_euros_s:
                break

            if j == prize_start_idx - 1:
                if prize_start_t - cand_end > max_num_to_prize_gap_s:
                    break
            else:
                next_start = float(aligned_words[j + 1]["start"])
                if next_start - cand_end > max_intra_num_gap_s:
                    break

            num_start = j
            j -= 1

        if num_start >= prize_start_idx:
            continue

        num_tokens = tokens[num_start:prize_start_idx]
        number = spanish_words_to_int(num_tokens)
        if number is None:
            continue

        utt_start = float(aligned_words[num_start]["start"])
        utt_end = euros_end
        duration_s = utt_end - utt_start
        if not (min_dur_s <= duration_s <= max_dur_s):
            continue

        span_words = aligned_words[num_start : i + 1]
        avg_prob = mean(_extract_prob(w) for w in span_words)
        if avg_prob < min_avg_prob:
            continue

        utterances.append(
            {
                "start": round(utt_start, 4),
                "end": round(utt_end, 4),
                "duration_s": round(duration_s, 4),
                "number": number,
                "prize_phrase": prize_phrase,
                "canonical_text": canonicalize_chant_text(number, prize_phrase),
                "avg_prob": round(avg_prob, 4),
            }
        )
        last_used_end_idx = i

    return utterances


def _hz_to_semitones(hz: float, ref_hz: float = 55.0) -> float:
    return 12.0 * math.log2(hz / ref_hz)


def select_consistent_speaker_cluster(
    utterances: list[dict[str, Any]],
    max_pitch_std_st: float = 2.8,
) -> list[dict[str, Any]]:
    """
    Agrupa enunciados anotados con ``median_f0_hz`` (y opcionalmente ``snr_db``)
    seleccionando el clúster modal más numeroso dentro de una ventana deslizante
    de 1.8 semitonos para que F5-TTS aprenda una única voz infantil coherente.

    Si la desviación típica del clúster supera ``max_pitch_std_st``, recorta
    iterativamente los elementos más alejados de la mediana tonal hasta cumplir
    el umbral.
    """
    indexed: list[tuple[int, float, float, dict[str, Any]]] = []
    for idx, utt in enumerate(utterances):
        f0 = utt.get("median_f0_hz")
        if f0 is None:
            continue
        try:
            f0_val = float(f0)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(f0_val) or f0_val <= 0.0:
            continue
        snr = utt.get("snr_db", 0.0)
        try:
            snr_val = float(snr) if snr is not None and math.isfinite(float(snr)) else 0.0
        except (TypeError, ValueError):
            snr_val = 0.0
        indexed.append((idx, _hz_to_semitones(f0_val), snr_val, utt))

    if not indexed:
        return []

    window_st = 1.8
    best_cluster: list[tuple[int, float, float, dict[str, Any]]] = []
    best_key: tuple[int, float, float] = (-1, float("-inf"), float("-inf"))

    # Ventana deslizante de 1.8 semitonos anclada en cada punto
    unique_anchors = sorted({item[1] for item in indexed})
    for anchor in unique_anchors:
        upper = anchor + window_st + 1e-9
        cand = [item for item in indexed if anchor - 1e-9 <= item[1] <= upper]
        if not cand:
            continue
        avg_snr = mean(item[2] for item in cand)
        pitch_std = pstdev(item[1] for item in cand) if len(cand) > 1 else 0.0
        # Prioridad: mayor número de enunciados -> mayor SNR medio -> menor dispersión tonal
        key = (len(cand), round(avg_snr, 4), -round(pitch_std, 6))
        if key > best_key:
            best_key = key
            best_cluster = cand

    # Garantizar desviación típica <= max_pitch_std_st si el llamador pide un umbral aún más estricto
    selected = list(best_cluster)
    while len(selected) > 1 and pstdev(item[1] for item in selected) > max_pitch_std_st:
        med_st = median(item[1] for item in selected)
        farthest_i = max(range(len(selected)), key=lambda k: abs(selected[k][1] - med_st))
        selected.pop(farthest_i)

    # Preservar el orden original de entrada
    selected.sort(key=lambda item: item[0])
    return [item[3] for item in selected]


def pick_best_reference_chant(
    utterances: list[dict[str, Any]],
    target_min_s: float = 4.0,
    target_max_s: float = 5.5,
) -> dict[str, Any] | None:
    """
    Elige el mejor enunciado de referencia (4–5.5 s) para el prompt de F5-TTS,
    priorizando duración óptima, alto SNR, alta confianza ASR y F0 cercano a la
    mediana del clúster.
    """
    if not utterances:
        return None

    f0_vals = [
        float(u["median_f0_hz"])
        for u in utterances
        if u.get("median_f0_hz") and float(u["median_f0_hz"]) > 0
    ]
    med_st = median(_hz_to_semitones(v) for v in f0_vals) if f0_vals else None
    target_mid = 0.5 * (target_min_s + target_max_s)

    def _score(u: dict[str, Any]) -> tuple[int, float]:
        dur = float(u.get("duration_s", 0.0))
        in_range = 1 if (target_min_s <= dur <= target_max_s) else 0
        dur_penalty = abs(dur - target_mid)
        snr = float(u.get("snr_db", 15.0) or 15.0)
        prob = float(u.get("avg_prob", 0.8) or 0.8)
        pitch_penalty = 0.0
        if med_st is not None and u.get("median_f0_hz") and float(u["median_f0_hz"]) > 0:
            pitch_penalty = abs(_hz_to_semitones(float(u["median_f0_hz"])) - med_st)
        score = snr + 10.0 * prob - 2.0 * dur_penalty - 1.5 * pitch_penalty
        return (in_range, score)

    return max(utterances, key=_score)


def write_f5_metadata_csv(records: list[dict[str, Any]], out_csv: str) -> str:
    """
    Escribe ``metadata.csv`` en el formato exacto de ``SWivid/F5-TTS``
    (``prepare_csv_wavs.py``): separador ``|`` y cabecera ``audio_file|text``.
    """
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = ["audio_file|text"]
    for rec in records:
        audio_file = str(
            rec.get("audio_file")
            or rec.get("wav_path")
            or rec.get("filename")
            or ""
        ).strip()
        text = str(rec.get("text") or rec.get("canonical_text") or "").strip()
        # Sanitizar saltos de línea o pipes que romperían el formato delimitado por '|'
        audio_file = audio_file.replace("|", "_").replace("\r", "").replace("\n", "")
        text = " ".join(text.replace("|", " ").splitlines()).strip()
        if not audio_file or not text:
            raise ValueError(f"Registro incompleto para metadata.csv: {rec!r}")
        lines.append(f"{audio_file}|{text}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return str(out_path)

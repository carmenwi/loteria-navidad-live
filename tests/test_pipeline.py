"""
Suite de pruebas unitarias para el pipeline ETL y el motor prosódico de
Lotería de Navidad Live (compatible con `unittest` y `pytest`).

Ejecución:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
import sys
import unittest

# Asegura que el paquete raíz `loteria-navidad-live` sea importable desde cualquier cwd
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from etl.spanish_numbers import numero_a_castellano, premio_a_castellano
from etl.transformer import major_to_prize_map, pad5, parse_major_podium
from voice.san_ildefonso_synth import (
    WordTiming,
    assign_number_roles,
    assign_prize_roles,
)


def _words_for_number(numero: str) -> list[WordTiming]:
    """Construye una lista sintética de WordTiming a partir de la lectura en castellano."""
    tokens = numero_a_castellano(numero).split()
    t = 0.05
    out: list[WordTiming] = []
    for tok in tokens:
        dur = 0.25
        out.append(WordTiming(text=tok, start=t, end=t + dur))
        t += dur + 0.02
    return out


class TestSpanishNumbers(unittest.TestCase):
    """Pruebas del conversor exacto de números (00000–99999) a castellano."""

    def test_edge_cases_numero_a_castellano(self) -> None:
        casos = {
            "00000": "cero",
            "00100": "cien",
            "01000": "mil",
            "21000": "veintiún mil",
            "24390": "veinticuatro mil trescientos noventa",
            "34500": "treinta y cuatro mil quinientos",
            "54089": "cincuenta y cuatro mil ochenta y nueve",
            "99999": "noventa y nueve mil novecientos noventa y nueve",
        }
        for numero, esperado in casos.items():
            with self.subTest(numero=numero):
                self.assertEqual(numero_a_castellano(numero), esperado)

    def test_apocope_and_integer_inputs(self) -> None:
        self.assertEqual(numero_a_castellano(101), "ciento uno")
        self.assertEqual(numero_a_castellano(31000), "treinta y un mil")
        self.assertEqual(numero_a_castellano(24390), "veinticuatro mil trescientos noventa")
        self.assertEqual(numero_a_castellano("00021"), "veintiuno")

    def test_premio_a_castellano(self) -> None:
        self.assertIn("gordo", premio_a_castellano("400.000 € · ¡EL GORDO!"))
        self.assertIn("segundo", premio_a_castellano("125.000 € · 2.º Premio"))
        self.assertIn("tercer", premio_a_castellano("50.000 € · 3.º Premio"))
        self.assertIn("cuarto", premio_a_castellano("20.000 € · 4.º Premio"))
        self.assertIn("quinto", premio_a_castellano("6.000 € · 5.º Premio"))
        self.assertEqual(premio_a_castellano("1.000 € · Pedrea"), "mil euros")


class TestLotteryTransformer(unittest.TestCase):
    """Pruebas de normalización, podio de grandes premios, delta y matching de décimos."""

    def test_pad5_normalization(self) -> None:
        self.assertEqual(pad5(0), "00000")
        self.assertEqual(pad5(100), "00100")
        self.assertEqual(pad5("24390"), "24390")
        self.assertEqual(pad5("Nº 7532"), "07532")
        self.assertEqual(pad5(-1), "")
        self.assertEqual(pad5(None), "")

    def test_major_prize_classification(self) -> None:
        resumen = {
            "numero1": 72480,  # Gordo
            "numero2": 40014,  # 2.º
            "numero3": 11840,  # 3.º
            "numero4": 77768,  # 4.º (1)
            "numero5": 48020,  # 4.º (2)
            "numero6": 37876,  # 5.º (1)
            "numero7": 72853,  # 5.º (2)
            "numero8": 74778,  # 5.º (3)
            "numero9": 45456,  # 5.º (4)
            "numero10": 45225,  # 5.º (5)
            "numero11": 97345,  # 5.º (6)
            "numero12": 75143,  # 5.º (7)
            "numero13": 60622,  # 5.º (8)
        }
        major = parse_major_podium(resumen)
        self.assertEqual(major["gordo"], "72480")
        self.assertEqual(major["segundo"], "40014")
        self.assertEqual(major["tercero"], "11840")
        self.assertEqual(major["cuartos"], ["77768", "48020"])
        self.assertEqual(len(major["quintos"]), 8)

        pmap = major_to_prize_map(major)
        self.assertEqual(len(pmap), 13)
        self.assertIn("EL GORDO", pmap["72480"])
        self.assertIn("2.º Premio", pmap["40014"])
        self.assertIn("3.º Premio", pmap["11840"])
        self.assertIn("4.º Premio", pmap["77768"])
        self.assertIn("5.º Premio", pmap["37876"])

    def test_empty_or_partial_resumen(self) -> None:
        empty = parse_major_podium(None)
        self.assertEqual(
            empty,
            {"gordo": "", "segundo": "", "tercero": "", "cuartos": [], "quintos": []},
        )
        partial = parse_major_podium({"numero1": -1, "numero2": -1, "numero6": 123})
        self.assertEqual(partial["gordo"], "")
        self.assertEqual(partial["quintos"], ["00123"])

    def test_delta_detection_and_ticket_matching(self) -> None:
        seen_major: set[str] = set()

        # Instantánea 1: sale solo el primer 5.º premio
        snap_1 = {"numero1": -1, "numero6": 37876}
        pmap_1 = major_to_prize_map(parse_major_podium(snap_1))
        delta_1 = {n: lbl for n, lbl in pmap_1.items() if n not in seen_major}
        seen_major.update(delta_1)
        self.assertEqual(list(delta_1.keys()), ["37876"])

        # Instantánea 2: repite el 5.º y aparece El Gordo -> solo debe emitirse El Gordo
        snap_2 = {"numero1": 7532, "numero6": 37876}
        pmap_2 = major_to_prize_map(parse_major_podium(snap_2))
        delta_2 = {n: lbl for n, lbl in pmap_2.items() if n not in seen_major}
        seen_major.update(delta_2)
        self.assertEqual(list(delta_2.keys()), ["07532"])

        # Ticket matching sobre los décimos del usuario
        mis_decimos = ["24819", "7532", "51904"]
        aciertos = {
            pad5(d): pmap_2[pad5(d)]
            for d in mis_decimos
            if pad5(d) in pmap_2
        }
        self.assertEqual(list(aciertos.keys()), ["07532"])
        self.assertIn("EL GORDO", aciertos["07532"])


class TestSanIldefonsoProsody(unittest.TestCase):
    """Pruebas del etiquetador prosódico morfológico de San Ildefonso."""

    def test_24390_puts_melisma_on_trescientos(self) -> None:
        words = assign_number_roles("24390", _words_for_number("24390"))
        roles = {w.text: w.role for w in words}
        self.assertEqual(roles["veinticuatro"], "recitative")
        self.assertEqual(roles["mil"], "recitative")
        self.assertEqual(roles["trescientos"], "melisma")
        self.assertEqual(roles["noventa"], "cadence_end")

    def test_34500_puts_melisma_short_on_mil(self) -> None:
        words = assign_number_roles("34500", _words_for_number("34500"))
        roles = {w.text: w.role for w in words}
        self.assertEqual(roles["treinta"], "recitative")
        self.assertEqual(roles["cuatro"], "recitative")
        self.assertEqual(roles["mil"], "melisma_short")
        self.assertEqual(roles["quinientos"], "cadence_end")

    def test_54089_puts_melisma_short_on_mil(self) -> None:
        words = assign_number_roles("54089", _words_for_number("54089"))
        roles = {w.text: w.role for w in words}
        self.assertEqual(roles["cincuenta"], "recitative")
        self.assertEqual(roles["mil"], "melisma_short")
        self.assertEqual(roles["ochenta"], "cadence_mid")
        self.assertEqual(roles["nueve"], "cadence_end")

    def test_00100_puts_solo_arc_on_cien(self) -> None:
        words = assign_number_roles("00100", _words_for_number("00100"))
        self.assertEqual(len(words), 1)
        self.assertEqual(words[0].text, "cien")
        self.assertEqual(words[0].role, "solo_arc")

    def test_exact_thousands_and_sub_thousand(self) -> None:
        w_24000 = assign_number_roles("24000", _words_for_number("24000"))
        self.assertEqual({w.text: w.role for w in w_24000}["mil"], "solo_arc")

        w_00834 = assign_number_roles("00834", _words_for_number("00834"))
        roles_834 = {w.text: w.role for w in w_00834}
        self.assertEqual(roles_834["ochocientos"], "melisma")
        self.assertEqual(roles_834["cuatro"], "cadence_end")

    def test_assign_prize_roles_pedrea(self) -> None:
        words = [
            WordTiming(text="mil", start=0.05, end=0.45),
            WordTiming(text="euros", start=0.47, end=0.95),
        ]
        tagged = assign_prize_roles("1.000 € · Pedrea", words)
        self.assertEqual(tagged[0].role, "prize_hi")
        self.assertEqual(tagged[1].role, "prize_lo")


class TestChantWindowFilter(unittest.TestCase):
    def test_keeps_valid_chant_and_rejects_commentary(self) -> None:
        from voice.build_voicebank import extract_valid_chant_windows

        stream = [
            # Comentarista hablando de euros SIN número previo -> debe descartarse
            {"word": "hoy", "start": 1.0, "end": 1.2, "prob": 0.9},
            {"word": "reparten", "start": 1.3, "end": 1.6, "prob": 0.9},
            {"word": "mil", "start": 1.7, "end": 1.9, "prob": 0.9},
            {"word": "euros", "start": 2.0, "end": 2.4, "prob": 0.9},
            # Cántico real < 10 s antes de «mil euros» -> debe conservarse
            {"word": "veinticuatro", "start": 20.0, "end": 20.6, "prob": 0.95},
            {"word": "mil", "start": 20.7, "end": 20.9, "prob": 0.95},
            {"word": "trescientos", "start": 21.0, "end": 21.8, "prob": 0.95},
            {"word": "noventa", "start": 21.9, "end": 22.5, "prob": 0.95},
            {"word": "mil", "start": 22.7, "end": 23.4, "prob": 0.95},
            {"word": "euros", "start": 23.5, "end": 24.4, "prob": 0.95},
        ]
        wins = extract_valid_chant_windows(stream, max_window_s=10.0)
        self.assertEqual(len(wins), 1)
        self.assertEqual([w["word"] for w in wins[0]], ["veinticuatro", "mil", "trescientos", "noventa", "mil", "euros"])


if __name__ == "__main__":
    unittest.main()

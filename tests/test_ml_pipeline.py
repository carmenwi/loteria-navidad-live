"""
Suite de pruebas unitarias para el pipeline ML / Inferencia Real-Time de
San-Ildefonso-F5 (`main.py`, `ml/serve_colab.py`, `ml/evaluate_model.py`,
`ml/dataset_curation.py`).

Ejecución:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
import wave
from unittest.mock import MagicMock, patch

import numpy as np
import requests

# Asegura que el paquete raíz `loteria-navidad-live` sea importable desde cualquier cwd
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import main as app_main
from ml.serve_colab import (
    LRUWavCache,
    TARGET_SR,
    canonicalize_sing_request,
    encode_pcm16_wav,
    extract_trycloudflare_url,
)

try:
    from ml.evaluate_model import compute_rtf, compute_wer

    HAS_EVALUATE_MODEL = True
except ImportError:
    HAS_EVALUATE_MODEL = False

try:
    from ml.dataset_curation import (
        extract_complete_chant_utterances,
        spanish_words_to_int,
    )

    HAS_DATASET_CURATION = True
except ImportError:
    HAS_DATASET_CURATION = False


def _make_valid_wav_bytes(sr: int = 24_000, duration_s: float = 0.2) -> bytes:
    """Genera un WAV mono PCM16 válido en memoria para pruebas."""
    n_samples = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n_samples, endpoint=False, dtype=np.float32)
    sine = (0.3 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(sine.tobytes())
    return buf.getvalue()


class TestRemoteF5ApiClient(unittest.TestCase):
    """Pruebas del cliente neural remoto en `main.py` y su fallback local."""

    def test_returns_false_without_api_url(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_wav = os.path.join(tmpdir, "out.wav")
            with patch.object(app_main, "SAN_ILDEFONSO_API_URL", ""), patch.dict(
                os.environ, {"SAN_ILDEFONSO_API_URL": ""}, clear=False
            ), patch.object(app_main.requests, "post") as mock_post:
                ok = app_main._try_remote_f5_api("12526", "1.000 € · Pedrea", out_wav)
                self.assertFalse(ok)
                mock_post.assert_not_called()
                self.assertFalse(os.path.exists(out_wav))

    def test_saves_wav_on_200_ok(self) -> None:
        wav_bytes = _make_valid_wav_bytes(sr=24_000, duration_s=0.25)
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.content = wav_bytes
        fake_resp.headers = {"X-Inference-Ms": "342.5"}

        with tempfile.TemporaryDirectory() as tmpdir:
            out_wav = os.path.join(tmpdir, "voice.wav")
            with patch.object(
                app_main, "SAN_ILDEFONSO_API_URL", "https://demo-f5.trycloudflare.com/"
            ), patch.object(app_main.requests, "post", return_value=fake_resp) as mock_post:
                ok = app_main._try_remote_f5_api("12526", "1.000 € · Pedrea", out_wav)

                self.assertTrue(ok)
                mock_post.assert_called_once_with(
                    "https://demo-f5.trycloudflare.com/sing",
                    json={"numero": "12526", "premio": "1.000 € · Pedrea"},
                    timeout=app_main.REMOTE_F5_TIMEOUT_S,
                )
                self.assertTrue(os.path.isfile(out_wav))
                with wave.open(out_wav, "rb") as wf:
                    self.assertEqual(wf.getnchannels(), 1)
                    self.assertEqual(wf.getsampwidth(), 2)
                    self.assertEqual(wf.getframerate(), 24_000)

    def test_graceful_fallback_on_timeout_or_http_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_wav = os.path.join(tmpdir, "voice.wav")

            # 1) Timeout de red
            with patch.object(
                app_main, "SAN_ILDEFONSO_API_URL", "https://offline.trycloudflare.com"
            ), patch.object(
                app_main.requests, "post", side_effect=requests.Timeout("timed out")
            ):
                self.assertFalse(
                    app_main._try_remote_f5_api("24390", "1.000 € · Pedrea", out_wav)
                )
                self.assertFalse(os.path.exists(out_wav))

            # 2) HTTP 503 del servidor
            err_resp = MagicMock(status_code=503, content=b"Service Unavailable", headers={})
            with patch.object(
                app_main, "SAN_ILDEFONSO_API_URL", "https://offline.trycloudflare.com"
            ), patch.object(app_main.requests, "post", return_value=err_resp):
                self.assertFalse(
                    app_main._try_remote_f5_api("24390", "1.000 € · Pedrea", out_wav)
                )

            # 3) HTTP 200 pero payload no-WAV (p.ej. HTML de proxy)
            bad_resp = MagicMock(status_code=200, content=b"<html>error</html>", headers={})
            with patch.object(
                app_main, "SAN_ILDEFONSO_API_URL", "https://offline.trycloudflare.com"
            ), patch.object(app_main.requests, "post", return_value=bad_resp):
                self.assertFalse(
                    app_main._try_remote_f5_api("24390", "1.000 € · Pedrea", out_wav)
                )

    def test_synthesize_best_priority_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_wav = os.path.join(tmpdir, "voice.wav")

            # Prioridad 1: si remoto funciona, NO llama a motores locales
            with patch.object(app_main, "_try_remote_f5_api", return_value=True) as mock_remote, \
                 patch.object(app_main.VOICE_ENGINE, "synthesize_fast") as mock_concat, \
                 patch.object(app_main, "synthesize_lottery_chant") as mock_fallback:
                res = app_main._synthesize_best("12526", "1.000 € · Pedrea", out_wav)
                self.assertEqual(res, out_wav)
                mock_remote.assert_called_once_with("12526", "1.000 € · Pedrea", out_wav)
                mock_concat.assert_not_called()
                mock_fallback.assert_not_called()

            # Prioridad 2a: si remoto falla, cae al motor concatenativo
            with patch.object(app_main, "_try_remote_f5_api", return_value=False), \
                 patch.object(app_main.VOICE_ENGINE, "synthesize_fast", return_value=True) as mock_concat, \
                 patch.object(app_main, "synthesize_lottery_chant") as mock_fallback:
                res = app_main._synthesize_best("12526", "1.000 € · Pedrea", out_wav)
                self.assertEqual(res, out_wav)
                mock_concat.assert_called_once_with("12526", "1.000 € · Pedrea", out_wav)
                mock_fallback.assert_not_called()

            # Prioridad 2b: si remoto y concatenativo fallan, cae a synthesize_lottery_chant
            with patch.object(app_main, "_try_remote_f5_api", return_value=False), \
                 patch.object(app_main.VOICE_ENGINE, "synthesize_fast", return_value=False), \
                 patch.object(app_main, "synthesize_lottery_chant") as mock_fallback:
                res = app_main._synthesize_best("12526", "1.000 € · Pedrea", out_wav)
                self.assertEqual(res, out_wav)
                mock_fallback.assert_called_once_with("12526", "1.000 € · Pedrea", out_wav)


class TestServeColabHelpers(unittest.TestCase):
    """Pruebas de utilidades puras del servidor FastAPI `ml/serve_colab.py`."""

    def test_canonicalize_sing_request(self) -> None:
        self.assertEqual(
            canonicalize_sing_request(numero="12526", premio="1.000 € · Pedrea"),
            "doce mil quinientos veintiséis, mil euros.",
        )
        self.assertEqual(
            canonicalize_sing_request(text="  cien,   mil euros. "),
            "cien, mil euros.",
        )
        with self.assertRaises(ValueError):
            canonicalize_sing_request()

    def test_encode_pcm16_wav_resamples_stereo_to_24k_mono(self) -> None:
        # 0.1 s stereo a 48 kHz -> debe convertirse a 24 kHz mono PCM16
        stereo = np.zeros((4800, 2), dtype=np.float32)
        stereo[:, 0] = 0.5
        stereo[:, 1] = 0.5
        wav_bytes = encode_pcm16_wav(stereo, src_sr=48_000, dst_sr=TARGET_SR)
        self.assertTrue(wav_bytes.startswith(b"RIFF"))
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            self.assertEqual(wf.getnchannels(), 1)
            self.assertEqual(wf.getsampwidth(), 2)
            self.assertEqual(wf.getframerate(), 24_000)
            self.assertEqual(wf.getnframes(), 2400)

    def test_lru_cache_eviction(self) -> None:
        cache = LRUWavCache(maxsize=2)
        cache.put(("a",), b"1")
        cache.put(("b",), b"2")
        # Acceder a 'a' lo marca como más reciente -> 'b' debe expulsarse primero
        self.assertEqual(cache.get(("a",)), b"1")
        cache.put(("c",), b"3")
        self.assertEqual(len(cache), 2)
        self.assertIsNone(cache.get(("b",)))
        self.assertEqual(cache.get(("a",)), b"1")
        self.assertEqual(cache.get(("c",)), b"3")

    def test_extract_trycloudflare_url(self) -> None:
        log = "2026-12-22 INF |  https://san-ildefonso-live-42.trycloudflare.com  |"
        self.assertEqual(
            extract_trycloudflare_url(log),
            "https://san-ildefonso-live-42.trycloudflare.com",
        )
        self.assertIsNone(extract_trycloudflare_url("sin url publica aqui"))


@unittest.skipUnless(HAS_EVALUATE_MODEL, "ml.evaluate_model no disponible")
class TestEvaluateModel(unittest.TestCase):
    """Pruebas de métricas de evaluación (`compute_wer`, `compute_rtf`)."""

    def test_compute_wer_exact_and_accent_insensitive(self) -> None:
        self.assertEqual(
            compute_wer(
                "doce mil quinientos veintiséis, mil euros.",
                "Doce mil quinientos veintiseis mil euros",
            ),
            0.0,
        )
        self.assertEqual(compute_wer("", ""), 0.0)
        self.assertEqual(compute_wer("", "hola"), 1.0)

    def test_compute_wer_edits(self) -> None:
        # 1 sustitución sobre 4 palabras -> WER = 0.25
        wer = compute_wer("treinta y cuatro mil", "treinta y cinco mil")
        self.assertAlmostEqual(wer, 0.25, places=6)

    def test_compute_rtf(self) -> None:
        self.assertAlmostEqual(compute_rtf(0.35, 3.5), 0.1, places=6)
        self.assertAlmostEqual(compute_rtf(0.0, 2.0), 0.0, places=6)
        with self.assertRaises(ValueError):
            compute_rtf(-0.1, 2.0)
        with self.assertRaises(ValueError):
            compute_rtf(0.5, 0.0)


@unittest.skipUnless(HAS_DATASET_CURATION, "ml.dataset_curation no disponible")
class TestDatasetCuration(unittest.TestCase):
    """Pruebas de curación estricta de cánticos (`spanish_words_to_int`, `extract_complete_chant_utterances`)."""

    def test_spanish_words_to_int_valid_and_invalid(self) -> None:
        valid_cases = {
            ("cero",): 0,
            ("cien",): 100,
            ("mil",): 1000,
            ("doce", "mil", "quinientos", "veintiséis"): 12526,
            ("veintiún", "mil"): 21000,
            ("treinta", "y", "un", "mil"): 31000,
            ("noventa", "y", "nueve", "mil", "novecientos", "noventa", "y", "nueve"): 99999,
        }
        for toks, expected in valid_cases.items():
            with self.subTest(tokens=toks):
                self.assertEqual(spanish_words_to_int(list(toks)), expected)

        invalid_cases = [
            [],
            ["un", "mil"],
            ["veintiuno", "mil"],
            ["cero", "cinco"],
            ["hola", "mundo"],
            ["mil", "mil"],
        ]
        for toks in invalid_cases:
            with self.subTest(invalid_tokens=toks):
                self.assertIsNone(spanish_words_to_int(toks))

    def test_extract_complete_chant_utterances(self) -> None:
        aligned_words = [
            # Comentarista hablando de euros SIN número válido -> descartado
            {"word": "hoy", "start": 0.5, "end": 0.8, "prob": 0.95},
            {"word": "reparten", "start": 0.9, "end": 1.3, "prob": 0.95},
            {"word": "mil", "start": 1.4, "end": 1.7, "prob": 0.95},
            {"word": "euros", "start": 1.8, "end": 2.2, "prob": 0.95},
            # Enunciado completo válido (duración = 3.8 s, prob = 0.94) -> aceptado
            {"word": "doce", "start": 10.0, "end": 10.5, "prob": 0.95},
            {"word": "mil", "start": 10.6, "end": 10.9, "prob": 0.95},
            {"word": "quinientos", "start": 11.0, "end": 11.7, "prob": 0.93},
            {"word": "veintiséis", "start": 11.8, "end": 12.6, "prob": 0.92},
            {"word": "mil", "start": 12.8, "end": 13.2, "prob": 0.95},
            {"word": "euros", "start": 13.3, "end": 13.8, "prob": 0.94},
            # Enunciado con confianza ASR muy baja -> descartado
            {"word": "cien", "start": 20.0, "end": 21.0, "prob": 0.30},
            {"word": "mil", "start": 21.2, "end": 22.0, "prob": 0.35},
            {"word": "euros", "start": 22.1, "end": 22.8, "prob": 0.30},
        ]
        utts = extract_complete_chant_utterances(
            aligned_words,
            min_dur_s=2.0,
            max_dur_s=8.0,
            min_avg_prob=0.65,
        )
        self.assertEqual(len(utts), 1)
        self.assertEqual(utts[0]["number"], 12526)
        self.assertEqual(utts[0]["prize_phrase"], "mil euros")
        self.assertEqual(
            utts[0]["canonical_text"],
            "doce mil quinientos veintiséis, mil euros.",
        )
        self.assertAlmostEqual(utts[0]["duration_s"], 3.8, places=3)


if __name__ == "__main__":
    unittest.main()

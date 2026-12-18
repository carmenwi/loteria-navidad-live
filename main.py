"""
Servidor local Real-Time (SSE + HTTP) + Orquestador ETL + Estudio de Voz
para el Especial Lotería de Navidad.

Arquitectura Real-Time:
- Precarga en RAM el banco de voz concatenativa (`voice_bank/*.wav`) aplicando una sola vez
  el filtro cute de mascotita (`pyworld`), logrando síntesis de cualquier número en < 50 ms.
- Empuja cada número nuevo al overlay de OBS al instante por Server-Sent Events (`/events`)
  con latencia < 5 ms (sin esperas de polling).
- Incluye un Estudio Web en `http://127.0.0.1:8765/studio` para grabar tus palabras cantadas
  con barra espaciadora en 2 minutos y escuchar la versión cute al instante.

Uso:
  python main.py --studio         # Solo abrir el estudio de grabación (http://127.0.0.1:8765/studio)
  python main.py --demo           # Ensayo completo con bolas simuladas + overlay en tiempo real
  python main.py --live           # Día del sorteo (22 de diciembre) en tiempo real
  python main.py --live --api-url https://xxxx.trycloudflare.com  # Con voz neural F5-TTS en Colab Pro
"""

from __future__ import annotations
import argparse
import asyncio
import json
import os
import queue
import threading
import time
import wave
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
import edge_tts
import numpy as np
import requests

from etl.extractor import DemoExtractor, ElPaisExtractor
from etl.transformer import major_to_prize_map, pad5, parse_major_podium
from voice.concat_synth import ConcatenativeVoiceEngine, SR
from voice.san_ildefonso_synth import synthesize_lottery_chant

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
BANK_DIR = os.path.join(BASE_DIR, "voice_bank")
PRO_BANK_DIR = os.path.join(DATA_DIR, "voicebank_pro")
STUDIO_HTML = os.path.join(BASE_DIR, "studio.html")
VOICE_WAV = os.path.join(DATA_DIR, "voice.wav")
LOG_FILE = os.path.join(DATA_DIR, "sorteo_log.jsonl")

STATE_LOCK = threading.Lock()
STATE = {
    "feedId": "",
    "lastNum": "",
    "lastPrize": "",
    "voiceUrl": "",
    "major": {"gordo": "", "segundo": "", "tercero": "", "cuartos": [], "quintos": []},
    "prizes": {},
}

# Suscriptores SSE activos (OBS overlay recibe eventos en < 5 ms)
SSE_CLIENTS: list[queue.Queue[str]] = []
SSE_LOCK = threading.Lock()

EXTRACTOR_LIVE = ElPaisExtractor()
VOICE_ENGINE = ConcatenativeVoiceEngine(
    BANK_DIR, pitch_semitones=3.5, formant_shift=1.22, pro_bank_dir=PRO_BANK_DIR
)
SAN_ILDEFONSO_API_URL = os.environ.get("SAN_ILDEFONSO_API_URL", "").strip().rstrip("/")
REMOTE_F5_TIMEOUT_S = 6.0


def _broadcast_sse(payload: dict) -> None:
    msg = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
    with SSE_LOCK:
        dead = []
        for q in SSE_CLIENTS:
            try:
                q.put_nowait(msg)
            except queue.Full:
                dead.append(q)
        for q in dead:
            SSE_CLIENTS.remove(q)


def _append_log(event: dict) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def _try_remote_f5_api(
    num: str,
    prize_label: str,
    out_wav: str,
    api_url: str | None = None,
    timeout: float = REMOTE_F5_TIMEOUT_S,
) -> bool:
    """
    Intenta sintetizar el cántico mediante el servidor neural remoto San-Ildefonso-F5
    (Google Colab Pro + Cloudflare Tunnel). Devuelve True si guardó un WAV válido.
    """
    base_url = (
        api_url
        if api_url is not None
        else (SAN_ILDEFONSO_API_URL or os.environ.get("SAN_ILDEFONSO_API_URL", ""))
    ).strip().rstrip("/")
    if not base_url:
        return False

    endpoint = f"{base_url}/sing"
    t0 = time.perf_counter()
    try:
        resp = requests.post(
            endpoint,
            json={"numero": num, "premio": prize_label},
            timeout=timeout,
        )
        if resp.status_code != 200:
            print(f"[VOICE NEURAL F5] HTTP {resp.status_code} en {endpoint}, usando fallback local.")
            return False

        wav_bytes = resp.content or b""
        if len(wav_bytes) <= 44 or wav_bytes[:4] != b"RIFF":
            print(f"[VOICE NEURAL F5] Respuesta WAV inválida ({len(wav_bytes)} bytes), usando fallback local.")
            return False

        out_dir = os.path.dirname(os.path.abspath(out_wav))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        tmp_wav = f"{out_wav}.tmp"
        with open(tmp_wav, "wb") as f:
            f.write(wav_bytes)
        os.replace(tmp_wav, out_wav)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        header_ms = resp.headers.get("X-Inference-Ms") if getattr(resp, "headers", None) else None
        try:
            display_ms = float(header_ms) if header_ms is not None else elapsed_ms
        except (TypeError, ValueError):
            display_ms = elapsed_ms
        print(f"[VOICE NEURAL F5] {num} generado en {display_ms:.0f} ms")
        return True
    except (requests.RequestException, OSError) as exc:
        print(f"[VOICE NEURAL F5] Servidor remoto no disponible ({exc}), usando fallback local.")
        return False


def _synthesize_best(num: str, prize_label: str, out_wav: str) -> str:
    """
    Prioridad 1: API neural San-Ildefonso-F5 remota (si SAN_ILDEFONSO_API_URL / --api-url está configurado).
    Prioridad 2: Motor concatenativo en RAM (< 50 ms) o fallback prosódico local.
    """
    if _try_remote_f5_api(num, prize_label, out_wav):
        return out_wav

    t0 = time.perf_counter()
    if VOICE_ENGINE.synthesize_fast(num, prize_label, out_wav):
        ms = (time.perf_counter() - t0) * 1000
        print(f"[VOICE CONCAT] {num} ensamblado en {ms:.0f} ms (tiempo real)")
        return out_wav
    synthesize_lottery_chant(num, prize_label, out_wav)
    ms = (time.perf_counter() - t0) * 1000
    print(f"[VOICE FALLBACK] {num} sintetizado en {ms:.0f} ms (faltan palabras en voice_bank/)")
    return out_wav


def _publish_number(num: str, prize_label: str, major: dict, extra_prizes: dict | None = None) -> None:
    n = pad5(num)
    if not n:
        return
    fid = f"{n}-{int(time.time() * 1000)}"
    print(f"[EVENTO] {n} — {prize_label}")

    voice_url = ""
    try:
        _synthesize_best(n, prize_label, VOICE_WAV)
        voice_url = f"http://127.0.0.1:8765/voice.wav?t={fid}"
    except Exception as exc:
        print(f"[VOICE] Error al sintetizar {n}: {exc}")

    with STATE_LOCK:
        STATE["feedId"] = fid
        STATE["lastNum"] = n
        STATE["lastPrize"] = prize_label
        STATE["voiceUrl"] = voice_url
        STATE["major"] = major
        STATE["prizes"].update(major_to_prize_map(major))
        if extra_prizes:
            STATE["prizes"].update(extra_prizes)
        STATE["prizes"][n] = prize_label
        snapshot = dict(STATE)

    _broadcast_sse(snapshot)
    _append_log({
        "ts": datetime.now().isoformat(timespec="seconds"),
        "numero": n,
        "premio": prize_label,
        "major": major,
    })


def _write_pcm_wav(arr: np.ndarray, path: str) -> None:
    pcm16 = np.clip(arr * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm16.tobytes())


async def _tts_announcement_bytes(text: str) -> bytes:
    voice = os.environ.get("LOTERIA_ANNOUNCE_VOICE", "es-ES-XimenaNeural")
    comm = edge_tts.Communicate(text, voice=voice, pitch="+18Hz", rate="+4%")
    chunks: list[bytes] = []
    async for chunk in comm.stream():
        if chunk.get("type") == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


def _synthesize_announcement_mp3(text: str) -> bytes:
    return asyncio.run(_tts_announcement_bytes(text))


class OverlayHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def _send_cors(self, status: int, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)

        if parsed.path == "/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            q: queue.Queue[str] = queue.Queue(maxsize=32)
            with SSE_LOCK:
                SSE_CLIENTS.append(q)
            try:
                # Enviar estado inicial al conectar
                with STATE_LOCK:
                    if STATE["lastNum"]:
                        self.wfile.write(f"data: {json.dumps(STATE, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                while True:
                    try:
                        msg = q.get(timeout=15.0)
                        self.wfile.write(msg.encode("utf-8"))
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                with SSE_LOCK:
                    if q in SSE_CLIENTS:
                        SSE_CLIENTS.remove(q)

        elif parsed.path == "/state.json":
            with STATE_LOCK:
                body = json.dumps(STATE, ensure_ascii=False).encode("utf-8")
            self._send_cors(200, "application/json; charset=utf-8")
            self.wfile.write(body)

        elif parsed.path == "/voice.wav":
            if not os.path.exists(VOICE_WAV):
                self._send_cors(404, "text/plain")
                return
            data = open(VOICE_WAV, "rb").read()
            self._send_cors(200, "audio/wav")
            self.wfile.write(data)

        elif parsed.path == "/sing":
            qs = parse_qs(parsed.query)
            n = pad5((qs.get("n") or ["24819"])[0])
            prize = (qs.get("prize") or ["1.000 € · Pedrea"])[0]
            try:
                _synthesize_best(n, prize, VOICE_WAV)
                data = open(VOICE_WAV, "rb").read()
                self._send_cors(200, "audio/wav")
                self.wfile.write(data)
            except Exception as exc:
                print(f"[SING] Error: {exc}")
                self._send_cors(500, "text/plain")

        elif parsed.path == "/announce":
            qs = parse_qs(parsed.query)
            text = (qs.get("text") or [""])[0].strip()
            if not text:
                name = (qs.get("name") or ["alguien"])[0].strip()
                prize = (qs.get("prize") or ["un premio"])[0].strip()
                text = f"¡Atención! ¡Le ha tocado a {name}! ¡{prize}! ¡Enhorabuena, {name}!"
            try:
                mp3_data = _synthesize_announcement_mp3(text)
                self._send_cors(200, "audio/mpeg")
                self.wfile.write(mp3_data)
            except Exception as exc:
                print(f"[ANNOUNCE] Error: {exc}")
                self._send_cors(500, "text/plain")

        elif parsed.path == "/studio":
            data = open(STUDIO_HTML, "rb").read()
            self._send_cors(200, "text/html; charset=utf-8")
            self.wfile.write(data)

        elif parsed.path == "/api/tokens":
            body = json.dumps(VOICE_ENGINE.status(), ensure_ascii=False).encode("utf-8")
            self._send_cors(200, "application/json; charset=utf-8")
            self.wfile.write(body)

        elif parsed.path == "/api/preview-token":
            qs = parse_qs(parsed.query)
            tok = (qs.get("id") or [""])[0].strip()
            arr = VOICE_ENGINE.cache.get(tok)
            if arr is None:
                self._send_cors(404, "text/plain")
                return
            tmp_p = os.path.join(DATA_DIR, f"_prev_{tok}.wav")
            _write_pcm_wav(arr, tmp_p)
            data = open(tmp_p, "rb").read()
            self._send_cors(200, "audio/wav")
            self.wfile.write(data)

        elif parsed.path == "/check":
            qs = parse_qs(parsed.query)
            n = pad5((qs.get("n") or [""])[0])
            res = EXTRACTOR_LIVE.fetch_numero(n) if n else None
            body = json.dumps(res or {"numero": n, "premio": 0}, ensure_ascii=False).encode("utf-8")
            self._send_cors(200, "application/json; charset=utf-8")
            self.wfile.write(body)

        else:
            self._send_cors(404, "text/plain")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/save-token":
            qs = parse_qs(parsed.query)
            tok = "".join(c for c in (qs.get("id") or [""])[0] if c.isalnum() or c == "_")
            length = int(self.headers.get("Content-Length", "0"))
            if not tok or length <= 0:
                self._send_cors(400, "text/plain")
                return
            raw = self.rfile.read(length)
            raw_path = os.path.join(BANK_DIR, f"{tok}.webm")
            with open(raw_path, "wb") as f:
                f.write(raw)
            # Preprocesar al instante en RAM con filtro cute
            VOICE_ENGINE.load_token(tok)
            self._send_cors(200, "application/json")
            self.wfile.write(b'{"ok":true}')
        else:
            self._send_cors(404, "text/plain")


def etl_loop_live(my_numbers: list[str], interval: float = 2.5) -> None:
    seen_major: set[str] = set()
    seen_my: set[str] = set()
    print(f"[ETL LIVE] Escuchando resultados en tiempo real cada {interval:.1f}s…")
    while True:
        resumen = EXTRACTOR_LIVE.fetch_resumen()
        major = parse_major_podium(resumen)
        pmap = major_to_prize_map(major)
        for num, label in pmap.items():
            if num not in seen_major:
                seen_major.add(num)
                _publish_number(num, label, major)
        for mine in my_numbers:
            n = pad5(mine)
            if not n or n in seen_my:
                continue
            info = EXTRACTOR_LIVE.fetch_numero(n)
            if info and info.get("premio", 0) > 0:
                seen_my.add(n)
                eur = int(info["premio"])
                label = pmap.get(n) or f"{eur:,} € · ¡Premiado!".replace(",", ".")
                _publish_number(n, label, major, {n: label})
        time.sleep(interval)


def etl_loop_demo(my_numbers: list[str], interval: float = 10.0) -> None:
    demo = DemoExtractor(target_numbers=my_numbers)
    print(f"[ETL DEMO] Simulando sorteo cada {interval:.0f}s (Ctrl+C para parar)…")
    while True:
        num, label, resumen = demo.next_event()
        major = parse_major_podium(resumen)
        _publish_number(num, label, major)
        time.sleep(interval)


def main() -> None:
    global SAN_ILDEFONSO_API_URL
    parser = argparse.ArgumentParser(description="Lotería Live Real-Time (SSE + Síntesis Neural/Concatenativa)")
    parser.add_argument("--studio", action="store_true", help="Solo abrir el estudio de grabación de voz")
    parser.add_argument("--demo", action="store_true", help="Modo simulador para ensayar")
    parser.add_argument("--live", action="store_true", help="Modo sorteo real (22 de diciembre)")
    parser.add_argument("--port", type=int, default=8765, help="Puerto local HTTP (default 8765)")
    parser.add_argument(
        "--api-url",
        default="",
        help="URL pública del servidor neural San-Ildefonso-F5 (ej. https://xxxx.trycloudflare.com)",
    )
    parser.add_argument("--mis-decimos", nargs="*", default=["24819", "07532", "51904", "88310"])
    args = parser.parse_args()

    if args.api_url:
        SAN_ILDEFONSO_API_URL = args.api_url.strip().rstrip("/")
        os.environ["SAN_ILDEFONSO_API_URL"] = SAN_ILDEFONSO_API_URL

    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(BANK_DIR, exist_ok=True)
    VOICE_ENGINE.load_bank()

    server = ThreadingHTTPServer(("127.0.0.1", args.port), OverlayHandler)
    t_http = threading.Thread(target=server.serve_forever, daemon=True)
    t_http.start()
    print(f"[REAL-TIME] SSE overlay : http://127.0.0.1:{args.port}/events")
    print(f"[STUDIO]    Grabar voz  : http://127.0.0.1:{args.port}/studio")
    if SAN_ILDEFONSO_API_URL:
        print(f"[NEURAL F5] API remota  : {SAN_ILDEFONSO_API_URL}/sing (timeout {REMOTE_F5_TIMEOUT_S:.0f}s)")

    try:
        if args.studio:
            print("[STUDIO] Abre http://127.0.0.1:8765/studio en tu navegador (Ctrl+C para salir).")
            while True:
                time.sleep(1)
        elif args.live:
            etl_loop_live(args.mis_decimos)
        else:
            etl_loop_demo(args.mis_decimos)
    except KeyboardInterrupt:
        print("\n[INFO] Cerrando servidor.")
        server.shutdown()


if __name__ == "__main__":
    main()

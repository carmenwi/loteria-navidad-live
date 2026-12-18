"""
Servidor de inferencia en tiempo real (FastAPI + Uvicorn) para **San-Ildefonso-F5**.

Diseñado para ejecutarse en Google Colab Pro (GPU L4 / A100) o en cualquier
máquina local con CUDA, exponiendo un túnel público instantáneo mediante
Cloudflare (`trycloudflare.com`, sin cuenta ni tarjeta).

Características clave:
- Carga única al arrancar del checkpoint fine-tuned de F5-TTS (`f5_tts.api.F5TTS`)
  junto a `ref_chant.wav` y `ref_chant.txt`, seguida de una inferencia de
  warm-up para compilar kernels CUDA (~0.35 s por petición en vivo en L4/A100).
- `GET /health` -> `{"status": "ok", "model": "san-ildefonso-f5", "device": ...}`
- `POST /sing`  -> acepta `{"numero": "12526", "premio": "1.000 € · Pedrea"}`
  o `{"text": "..."}`, canonicaliza vía `etl.spanish_numbers`, aplica caché LRU
  en RAM para números repetidos y devuelve `audio/wav` (24 kHz mono PCM16) con
  cabecera `X-Inference-Ms`.
- Helper `start_with_cloudflare_tunnel(port=8000)` que lanza `cloudflared` y
  muestra la URL pública `https://*.trycloudflare.com` lista para pegar en
  `SAN_ILDEFONSO_API_URL` o `--api-url`.

Uso en Colab Pro / terminal:
    python -m ml.serve_colab \
        --ckpt checkpoints/san_ildefonso_f5/model_last.pt \
        --ref-wav data/ref_chant.wav \
        --ref-txt data/ref_chant.txt \
        --port 8000 --tunnel
"""

from __future__ import annotations

import argparse
import io
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import wave
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass
from math import gcd
from typing import Any

import numpy as np

# Garantiza que `etl.spanish_numbers` sea importable aunque se lance desde otra ruta
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from etl.spanish_numbers import numero_a_castellano, premio_a_castellano

MODEL_ID = "san-ildefonso-f5"
TARGET_SR = 24_000
DEFAULT_PREMIO = "1.000 € · Pedrea"
WARMUP_TEXT = "veinticuatro mil trescientos noventa, mil euros."
TRYCLOUDFLARE_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


# ---------------------------------------------------------------------------
# Utilidades puras (testables sin GPU ni F5-TTS instalado)
# ---------------------------------------------------------------------------

def canonicalize_sing_request(
    numero: str | int | None = None,
    premio: str | None = None,
    text: str | None = None,
) -> str:
    """Convierte la petición JSON en el texto canónico en castellano para F5-TTS."""
    if text is not None and text.strip():
        return " ".join(text.strip().split())

    if numero is None or str(numero).strip() == "":
        raise ValueError("Debe proporcionar 'numero' o 'text'.")

    num_txt = numero_a_castellano(numero)
    premio_txt = premio_a_castellano(premio or DEFAULT_PREMIO)
    return f"{num_txt}, {premio_txt}."


def resample_audio_mono(wav: np.ndarray, src_sr: int, dst_sr: int = TARGET_SR) -> np.ndarray:
    """Convierte a mono float32 y remuestrea a `dst_sr` (24 kHz por defecto)."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 2:
        # Soporta tanto (samples, channels) como (channels, samples)
        if arr.shape[0] <= 4 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    elif arr.ndim > 2:
        arr = arr.reshape(-1)

    if arr.size == 0 or src_sr == dst_sr:
        return arr

    try:
        from scipy.signal import resample_poly

        g = gcd(int(src_sr), int(dst_sr))
        arr = resample_poly(arr, int(dst_sr) // g, int(src_sr) // g).astype(np.float32)
    except Exception:
        new_len = max(1, int(round(arr.shape[0] * dst_sr / src_sr)))
        x_old = np.linspace(0.0, 1.0, arr.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)

    return arr


def encode_pcm16_wav(wav: np.ndarray, src_sr: int, dst_sr: int = TARGET_SR) -> bytes:
    """Codifica un array de audio a WAV 24 kHz mono PCM16 en memoria."""
    mono = resample_audio_mono(wav, src_sr=src_sr, dst_sr=dst_sr)
    if mono.size > 0:
        peak = float(np.max(np.abs(mono)))
        if peak > 0.99:
            mono = mono * (0.98 / peak)

    pcm16 = np.clip(mono * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(dst_sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def extract_trycloudflare_url(text: str) -> str | None:
    """Extrae la URL pública `https://*.trycloudflare.com` de la salida de cloudflared."""
    m = TRYCLOUDFLARE_RE.search(text)
    return m.group(0) if m else None


class LRUWavCache:
    """Caché LRU thread-safe en memoria para audios WAV ya sintetizados."""

    def __init__(self, maxsize: int = 256) -> None:
        self.maxsize = max(1, int(maxsize))
        self._store: OrderedDict[tuple[Any, ...], bytes] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: tuple[Any, ...]) -> bytes | None:
        with self._lock:
            val = self._store.get(key)
            if val is not None:
                self._store.move_to_end(key)
            return val

    def put(self, key: tuple[Any, ...], value: bytes) -> None:
        with self._lock:
            self._store[key] = value
            self._store.move_to_end(key)
            while len(self._store) > self.maxsize:
                self._store.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


# ---------------------------------------------------------------------------
# Motor de inferencia San-Ildefonso-F5
# ---------------------------------------------------------------------------

@dataclass
class EngineConfig:
    model_name: str = os.environ.get("SAN_ILDEFONSO_MODEL", "F5TTS_v1_Base")
    ckpt_file: str = os.environ.get("SAN_ILDEFONSO_CKPT", "")
    vocab_file: str = os.environ.get("SAN_ILDEFONSO_VOCAB", "")
    ref_wav: str = os.environ.get("SAN_ILDEFONSO_REF_WAV", "ref_chant.wav")
    ref_txt: str = os.environ.get("SAN_ILDEFONSO_REF_TXT", "ref_chant.txt")
    device: str = os.environ.get("SAN_ILDEFONSO_DEVICE", "")
    nfe_step: int = int(os.environ.get("SAN_ILDEFONSO_NFE_STEP", "16"))
    cfg_strength: float = float(os.environ.get("SAN_ILDEFONSO_CFG", "2.0"))
    speed: float = float(os.environ.get("SAN_ILDEFONSO_SPEED", "1.0"))
    cache_size: int = int(os.environ.get("SAN_ILDEFONSO_CACHE_SIZE", "256"))


def _resolve_device(requested: str = "") -> str:
    if requested:
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _load_ref_text(ref_txt_path_or_literal: str) -> str:
    if ref_txt_path_or_literal and os.path.isfile(ref_txt_path_or_literal):
        with open(ref_txt_path_or_literal, "r", encoding="utf-8") as f:
            return f.read().strip()
    return (ref_txt_path_or_literal or "").strip()


class SanIldefonsoF5Engine:
    """Gestiona el ciclo de vida del modelo F5-TTS fine-tuned, caché LRU y warm-up."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        self.device = _resolve_device(self.config.device)
        self.tts: Any = None
        self.ref_text: str = ""
        self.ready: bool = False
        self.cache = LRUWavCache(maxsize=self.config.cache_size)
        self._infer_lock = threading.Lock()

    def load_and_warmup(self) -> None:
        """Carga el checkpoint F5-TTS + referencia y ejecuta una inferencia de warm-up."""
        from f5_tts.api import F5TTS

        t0 = time.perf_counter()
        self.device = _resolve_device(self.config.device)

        if not os.path.isfile(self.config.ref_wav):
            raise FileNotFoundError(
                f"No se encontró el audio de referencia: {self.config.ref_wav}. "
                "Configura SAN_ILDEFONSO_REF_WAV o pasa --ref-wav."
            )
        self.ref_text = _load_ref_text(self.config.ref_txt)

        print(
            f"[SAN-ILDEFONSO-F5] Cargando modelo={self.config.model_name} "
            f"ckpt={self.config.ckpt_file or '(pretrained)'} device={self.device}..."
        )
        self.tts = F5TTS(
            model=self.config.model_name,
            ckpt_file=self.config.ckpt_file,
            vocab_file=self.config.vocab_file,
            device=self.device,
        )
        load_ms = (time.perf_counter() - t0) * 1000
        print(f"[SAN-ILDEFONSO-F5] Modelo cargado en {load_ms:.0f} ms. Ejecutando warm-up...")

        t_warm = time.perf_counter()
        self._infer_raw(WARMUP_TEXT, speed=self.config.speed, nfe_step=self.config.nfe_step)
        warm_ms = (time.perf_counter() - t_warm) * 1000
        self.ready = True
        print(f"[SAN-ILDEFONSO-F5] Warm-up completado en {warm_ms:.0f} ms. Listo para live.")

    def _infer_raw(self, text: str, speed: float, nfe_step: int) -> bytes:
        if self.tts is None:
            raise RuntimeError("El motor F5-TTS no está inicializado.")

        with self._infer_lock:
            try:
                import torch

                ctx = torch.inference_mode()
            except Exception:
                from contextlib import nullcontext

                ctx = nullcontext()

            with ctx:
                wav, sr, _spec = self.tts.infer(
                    ref_file=self.config.ref_wav,
                    ref_text=self.ref_text,
                    gen_text=text,
                    nfe_step=nfe_step,
                    cfg_strength=self.config.cfg_strength,
                    speed=speed,
                    remove_silence=False,
                )

        return encode_pcm16_wav(wav, src_sr=int(sr), dst_sr=TARGET_SR)

    def synthesize(
        self,
        text: str,
        speed: float | None = None,
        nfe_step: int | None = None,
    ) -> tuple[bytes, float, bool]:
        """Devuelve `(wav_bytes, inference_ms, cache_hit)`."""
        eff_speed = float(speed if speed is not None else self.config.speed)
        eff_nfe = int(nfe_step if nfe_step is not None else self.config.nfe_step)
        cache_key = (text, round(eff_speed, 3), eff_nfe)

        t0 = time.perf_counter()
        cached = self.cache.get(cache_key)
        if cached is not None:
            ms = (time.perf_counter() - t0) * 1000.0
            return cached, ms, True

        wav_bytes = self._infer_raw(text, speed=eff_speed, nfe_step=eff_nfe)
        self.cache.put(cache_key, wav_bytes)
        ms = (time.perf_counter() - t0) * 1000.0
        return wav_bytes, ms, False


# ---------------------------------------------------------------------------
# Aplicación FastAPI
# ---------------------------------------------------------------------------

def create_app(engine: SanIldefonsoF5Engine | None = None) -> Any:
    """Construye la aplicación FastAPI con carga y warm-up en el lifespan."""
    from fastapi import FastAPI, HTTPException, Response
    from pydantic import BaseModel, Field

    active_engine = engine or SanIldefonsoF5Engine()

    class SingRequest(BaseModel):
        numero: str | int | None = Field(default=None, description="Número de 5 dígitos (ej. '12526')")
        premio: str | None = Field(default=DEFAULT_PREMIO, description="Etiqueta del premio")
        text: str | None = Field(default=None, description="Texto literal opcional (anula numero/premio)")
        speed: float | None = Field(default=None, ge=0.5, le=1.6, description="Velocidad opcional")
        nfe_step: int | None = Field(default=None, ge=4, le=64, description="Pasos ODE opcionales")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if not active_engine.ready:
            active_engine.load_and_warmup()
        yield

    app = FastAPI(
        title="San-Ildefonso-F5 Real-Time Inference API",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.engine = active_engine

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": MODEL_ID,
            "device": active_engine.device,
            "ready": active_engine.ready,
            "cache_size": len(active_engine.cache),
        }

    @app.post("/sing")
    def sing(req: SingRequest) -> Response:
        try:
            canonical_text = canonicalize_sing_request(
                numero=req.numero,
                premio=req.premio,
                text=req.text,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        try:
            wav_bytes, elapsed_ms, cache_hit = active_engine.synthesize(
                canonical_text,
                speed=req.speed,
                nfe_step=req.nfe_step,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "X-Inference-Ms": f"{elapsed_ms:.1f}",
                "X-Cache": "HIT" if cache_hit else "MISS",
                "X-Canonical-Text": canonical_text,
            },
        )

    return app


# Instancia por defecto para `uvicorn ml.serve_colab:app` (creada bajo demanda si FastAPI está instalado)
try:
    app = create_app()
except ImportError:
    app = None


# ---------------------------------------------------------------------------
# Helper Cloudflare Tunnel (ideal para Google Colab Pro sin cuenta)
# ---------------------------------------------------------------------------

def start_with_cloudflare_tunnel(
    port: int = 8000,
    host: str = "127.0.0.1",
    config: EngineConfig | None = None,
    background: bool = False,
    tunnel_timeout: float = 30.0,
) -> dict[str, Any]:
    """
    Arranca Uvicorn + `cloudflared tunnel --url http://127.0.0.1:{port}` y muestra
    la URL pública `https://*.trycloudflare.com` para configurar `SAN_ILDEFONSO_API_URL`.

    En una celda de Google Colab puedes pasar `background=True` para no bloquear
    la celda y recibir `{"url": ..., "tunnel_proc": ..., "server_thread": ...}`.
    """
    import uvicorn

    cloudflared_bin = shutil.which("cloudflared")
    if not cloudflared_bin:
        raise FileNotFoundError(
            "No se encontró el binario 'cloudflared' en PATH. En Google Colab instálalo con:\n"
            "  !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared"
        )

    engine = SanIldefonsoF5Engine(config or EngineConfig())
    fastapi_app = create_app(engine)

    uv_config = uvicorn.Config(
        fastapi_app,
        host=host,
        port=port,
        log_level="info",
    )
    server = uvicorn.Server(uv_config)

    server_thread = threading.Thread(target=server.run, daemon=True)
    server_thread.start()

    # Esperamos brevemente a que el socket/modelo esté arrancando antes de abrir el túnel
    proc = subprocess.Popen(
        [cloudflared_bin, "tunnel", "--url", f"http://{host}:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    url_found = threading.Event()
    public_url_box: list[str] = []

    def _read_tunnel_logs() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            found = extract_trycloudflare_url(line)
            if found and not public_url_box:
                public_url_box.append(found)
                url_found.set()

    log_thread = threading.Thread(target=_read_tunnel_logs, daemon=True)
    log_thread.start()

    url_found.wait(timeout=tunnel_timeout)
    public_url = public_url_box[0] if public_url_box else ""

    if public_url:
        print("\n" + "=" * 72)
        print(f"  SAN-ILDEFONSO-F5 ONLINE EN: {public_url}")
        print(f"  Health check : {public_url}/health")
        print(f"  Env var      : SAN_ILDEFONSO_API_URL={public_url}")
        print(f"  Comando OBS  : python main.py --live --api-url {public_url}")
        print("=" * 72 + "\n", flush=True)
    else:
        print(
            "[CLOUDFLARE] No se pudo detectar la URL pública dentro del tiempo límite. "
            "Revisa la salida de cloudflared.",
            flush=True,
        )

    result = {
        "url": public_url,
        "tunnel_proc": proc,
        "server": server,
        "server_thread": server_thread,
    }

    if background:
        return result

    try:
        while server_thread.is_alive():
            server_thread.join(timeout=1.0)
    except KeyboardInterrupt:
        print("\n[SAN-ILDEFONSO-F5] Deteniendo servidor y túnel Cloudflare...")
    finally:
        server.should_exit = True
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

    return result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Servidor FastAPI + Uvicorn para inferencia real-time de San-Ildefonso-F5"
    )
    parser.add_argument("--ckpt", default=os.environ.get("SAN_ILDEFONSO_CKPT", ""), help="Ruta al checkpoint F5-TTS")
    parser.add_argument("--vocab", default=os.environ.get("SAN_ILDEFONSO_VOCAB", ""), help="Ruta opcional al vocab.txt")
    parser.add_argument("--model", default=os.environ.get("SAN_ILDEFONSO_MODEL", "F5TTS_v1_Base"), help="Arquitectura F5-TTS")
    parser.add_argument("--ref-wav", default=os.environ.get("SAN_ILDEFONSO_REF_WAV", "ref_chant.wav"), help="Audio de referencia (ref_chant.wav)")
    parser.add_argument("--ref-txt", default=os.environ.get("SAN_ILDEFONSO_REF_TXT", "ref_chant.txt"), help="Transcripción de referencia (ref_chant.txt o texto literal)")
    parser.add_argument("--device", default=os.environ.get("SAN_ILDEFONSO_DEVICE", ""), help="Dispositivo ('cuda' o 'cpu')")
    parser.add_argument("--nfe-step", type=int, default=int(os.environ.get("SAN_ILDEFONSO_NFE_STEP", "16")), help="Pasos ODE (default 16)")
    parser.add_argument("--host", default="0.0.0.0", help="Host de escucha (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Puerto HTTP (default 8000)")
    parser.add_argument("--tunnel", action="store_true", help="Exponer públicamente con cloudflared (trycloudflare.com)")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = EngineConfig(
        model_name=args.model,
        ckpt_file=args.ckpt,
        vocab_file=args.vocab,
        ref_wav=args.ref_wav,
        ref_txt=args.ref_txt,
        device=args.device,
        nfe_step=args.nfe_step,
    )

    if args.tunnel:
        start_with_cloudflare_tunnel(port=args.port, host="127.0.0.1", config=cfg, background=False)
    else:
        import uvicorn

        fastapi_app = create_app(SanIldefonsoF5Engine(cfg))
        uvicorn.run(fastapi_app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

"""
Capa EXTRACT del pipeline ETL en directo para la Lotería de Navidad.

Investigación de fuentes con mínima latencia en España:
1. API JSON en tiempo real de El País (`api.elpais.com/ws/LoteriaNavidadPremiados`):
   - `?n=resumen`: devuelve el estado del sorteo y los grandes premios (Gordo, 2º, 3º,
     dos 4º y ocho 5º) en una sola petición ligera (~1 KB, latencia ~2-5 s).
   - `?n=XXXXX`: comprueba un décimo concreto al instante (incluye pedreas y aproximaciones).
   - Nota: devuelve JSONP (`busqueda={...}` o `premios={...}`), que limpiamos en Transformer.
2. Por qué es mejor que OCR sobre La 1:
   - En la retransmisión de La 1 los números de pedrea no siempre aparecen fijos en pantalla
     (y cuando salen en rótulo duran muy poco o se solapan con gráficos), provocando falsos
     positivos (ej. 3↔8). El endpoint JSON estructurado da 0% errores de dígito.
3. Modo simulador (`DemoExtractor`):
   - Genera bolas realistas (pedreas + grandes premios) para ensayar antes del 22 de diciembre.
"""

from __future__ import annotations
import json
import random
import re
import time
from typing import Any
import requests


ELPAIS_ENDPOINT = "https://api.elpais.com/ws/LoteriaNavidadPremiados"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) LoteriaNavidadETL/1.0",
    "Accept": "application/json, text/plain, */*",
}


def _strip_jsonp(raw: str) -> dict[str, Any]:
    """Limpia el prefijo JSONP (`busqueda=...` o `premios=...`) y parsea el JSON."""
    text = raw.strip()
    m = re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*\s*=\s*(.*)$", text, re.S)
    if m:
        text = m.group(1).strip().rstrip(";")
    return json.loads(text)


class ElPaisExtractor:
    """Extractor de baja latencia contra la API en directo de El País."""

    def __init__(self, timeout: float = 4.0) -> None:
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.timeout = timeout
        # Caché local para no bombardear la API con el mismo número si ya tiene resultado final
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def fetch_resumen(self) -> dict[str, Any] | None:
        """Descarga el resumen global del sorteo (grandes premios + estado)."""
        try:
            r = self.session.get(
                ELPAIS_ENDPOINT, params={"n": "resumen"}, timeout=self.timeout
            )
            r.raise_for_status()
            return _strip_jsonp(r.text)
        except Exception as exc:
            print(f"[EXTRACT] Aviso al leer resumen El País: {exc}")
            return None

    def fetch_numero(self, numero: str, ttl: float = 8.0) -> dict[str, Any] | None:
        """Consulta el premio de un número de 5 cifras con caché TTL para cuidar la API."""
        n = str(numero).zfill(5)[-5:]
        now = time.time()
        if n in self._cache:
            ts, cached = self._cache[n]
            if now - ts < ttl or cached.get("premio", 0) > 0:
                return cached
        try:
            r = self.session.get(
                ELPAIS_ENDPOINT, params={"n": int(n)}, timeout=self.timeout
            )
            r.raise_for_status()
            data = _strip_jsonp(r.text)
            self._cache[n] = (now, data)
            return data
        except Exception as exc:
            print(f"[EXTRACT] Aviso al consultar número {n}: {exc}")
            return None


class DemoExtractor:
    """
    Simulador realista del Sorteo de Navidad para ensayar el overlay,
    el podio metálico, los décimos propios y la voz cantada antes del martes.
    """

    def __init__(self, target_numbers: list[str] | None = None) -> None:
        self.target_numbers = [str(x).zfill(5) for x in (target_numbers or [])]
        self.step = 0
        self.state: dict[str, Any] = {
            "status": 1,
            "numero1": -1,
            "numero2": -1,
            "numero3": -1,
            "numero4": -1,
            "numero5": -1,
            "numero6": -1,
            "numero7": -1,
            "numero8": -1,
            "numero9": -1,
            "numero10": -1,
            "numero11": -1,
            "numero12": -1,
            "numero13": -1,
        }
        self._demo_prizes: dict[str, int] = {}

    def next_event(self) -> tuple[str, str, dict[str, Any]]:
        """Avanza un paso simulado del sorteo y devuelve (numero, etiqueta_premio, resumen)."""
        self.step += 1
        if self.step == 2:
            num = "37876"
            self.state["numero6"] = int(num)
            self._demo_prizes[num] = 6000
            return num, "6.000 € · 5.º Premio", dict(self.state)
        if self.step == 4:
            num = "77768"
            self.state["numero4"] = int(num)
            self._demo_prizes[num] = 20000
            return num, "20.000 € · 4.º Premio", dict(self.state)
        if self.step == 6:
            num = "40014"
            self.state["numero2"] = int(num)
            self._demo_prizes[num] = 125000
            return num, "125.000 € · 2.º Premio", dict(self.state)
        if self.step == 8 and self.target_numbers:
            num = self.target_numbers[0]
            self.state["numero1"] = int(num)
            self._demo_prizes[num] = 400000
            return num, "400.000 € · ¡EL GORDO!", dict(self.state)

        num = f"{random.randint(0, 99999):05d}"
        self._demo_prizes[num] = 1000
        return num, "1.000 € · Pedrea", dict(self.state)

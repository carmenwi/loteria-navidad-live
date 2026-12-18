"""
Capa TRANSFORM del pipeline ETL:
- Normaliza números a 5 cifras (`00000`..`99999`).
- Mapea los campos oficiales (`numero1`..`numero13`) al podio de grandes premios.
- Detecta qué premios nuevos han salido (delta) para disparar la voz y el overlay una sola vez.
"""

from __future__ import annotations
from typing import Any


def pad5(val: Any) -> str:
    if val is None:
        return ""
    try:
        n = int(val)
        if n < 0:
            return ""
        return f"{n:05d}"
    except (ValueError, TypeError):
        digits = "".join(ch for ch in str(val) if ch.isdigit())
        return digits.zfill(5)[-5:] if digits else ""


def parse_major_podium(resumen: dict[str, Any] | None) -> dict[str, Any]:
    """
    Convierte el JSON de `?n=resumen` de El País en la estructura limpia del podio:
      - numero1 -> 1.º El Gordo (400.000 € al décimo)
      - numero2 -> 2.º Premio (125.000 €)
      - numero3 -> 3.º Premio (50.000 €)
      - numero4..numero5 -> Dos 4.º Premios (20.000 €)
      - numero6..numero13 -> Ocho 5.º Premios (6.000 €)
    """
    if not resumen:
        return {"gordo": "", "segundo": "", "tercero": "", "cuartos": [], "quintos": []}

    cuartos = [p for k in ("numero4", "numero5") if (p := pad5(resumen.get(k)))]
    quintos = [p for k in (f"numero{i}" for i in range(6, 14)) if (p := pad5(resumen.get(k)))]

    return {
        "gordo": pad5(resumen.get("numero1")),
        "segundo": pad5(resumen.get("numero2")),
        "tercero": pad5(resumen.get("numero3")),
        "cuartos": cuartos,
        "quintos": quintos,
    }


def major_to_prize_map(major: dict[str, Any]) -> dict[str, str]:
    """Genera el diccionario {numero_5_cifras: etiqueta_premio} para el comprobador."""
    prizes: dict[str, str] = {}
    if major.get("gordo"):
        prizes[major["gordo"]] = "400.000 € · ¡EL GORDO!"
    if major.get("segundo"):
        prizes[major["segundo"]] = "125.000 € · 2.º Premio"
    if major.get("tercero"):
        prizes[major["tercero"]] = "50.000 € · 3.º Premio"
    for n in major.get("cuartos", []):
        prizes[n] = "20.000 € · 4.º Premio"
    for n in major.get("quintos", []):
        prizes[n] = "6.000 € · 5.º Premio"
    return prizes

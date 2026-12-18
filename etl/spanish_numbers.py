"""
Conversor exacto de números de Lotería de Navidad (00000–99999) a castellano
para la síntesis de voz cantada estilo Niños de San Ildefonso.
"""

UNIDADES = [
    "", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
    "diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete",
    "dieciocho", "diecinueve", "veinte", "veintiuno", "veintidós", "veintitrés",
    "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve",
]

DECENAS = [
    "", "", "", "treinta", "cuarenta", "cincuenta",
    "sesenta", "setenta", "ochenta", "noventa",
]

CENTENAS = [
    "", "ciento", "doscientos", "trescientos", "cuatrocientos",
    "quinientos", "seiscientos", "setecientos", "ochocientos", "novecientos",
]


def _menor_de_1000(n: int, apocope: bool = False) -> str:
    if n == 0:
        return ""
    if n == 100:
        return "cien"
    c, r = divmod(n, 100)
    partes = []
    if c:
        partes.append(CENTENAS[c])
    if r > 0:
        if r < 30:
            if apocope and r == 1:
                partes.append("un")
            elif apocope and r == 21:
                partes.append("veintiún")
            else:
                partes.append(UNIDADES[r])
        else:
            d, u = divmod(r, 10)
            if u == 0:
                partes.append(DECENAS[d])
            else:
                u_txt = "un" if (apocope and u == 1) else UNIDADES[u]
                partes.append(f"{DECENAS[d]} y {u_txt}")
    return " ".join(partes)


def numero_a_castellano(numero: str | int) -> str:
    """Convierte un número de 0 a 99999 en su lectura exacta en castellano."""
    n = int(str(numero).strip())
    if n == 0:
        return "cero"
    miles, resto = divmod(n, 1000)
    partes = []
    if miles == 1:
        partes.append("mil")
    elif miles > 1:
        partes.append(f"{_menor_de_1000(miles, apocope=True)} mil")
    if resto > 0:
        partes.append(_menor_de_1000(resto, apocope=False))
    return " ".join(partes)


def premio_a_castellano(premio_label: str) -> str:
    """Normaliza la etiqueta del premio para que suene natural al cantarlo."""
    txt = premio_label.lower()
    if "gordo" in txt or "400.000" in txt or "4.000.000" in txt:
        return "cuatro millones de euros, el gordo"
    if "125.000" in txt or "segundo" in txt:
        return "un millón doscientos cincuenta mil euros, segundo premio"
    if "50.000" in txt or "tercero" in txt:
        return "quinientos mil euros, tercer premio"
    if "20.000" in txt or "cuarto" in txt:
        return "doscientos mil euros, cuarto premio"
    if "6.000" in txt or "quinto" in txt:
        return "sesenta mil euros, quinto premio"
    return "mil euros"

"""simuladores/pasajes.py — buscar en la biblioteca el pasaje que respalda un modelo (MOTOR, sin matplotlib, solo lectura).

Objetivo: que escribir una `base.Fuente` no dependa de la memoria. Busca una expresión regular en el texto por hoja de
una obra de Calibre (`core/py-common/biblioteca.py › texto`, el mismo que usa `fuentes.py` para comprobar) y devuelve
la hoja del PDF, el folio impreso probable y el contexto.
Límite: el folio es una conjetura leída del borde de la hoja (el primer número suelto de cabecera o pie); `fuentes.py`
lo vuelve a comprobar y avisa si no se ve. Un PDF escaneado sin texto no devuelve nada.
"""

import re

import fuentes


def _folio(hoja):
    """El número suelto del borde de la hoja (cabecera o pie): la página impresa probable, o ''."""
    lineas = [l.strip() for l in hoja.splitlines() if l.strip()]
    for l in lineas[:2] + lineas[-2:]:
        m = re.match(r"^(\d{1,4})(?!\S*[.\d])\b", l) or re.search(r"(?<![\w.])(\d{1,4})$", l)
        if m:
            return m.group(1)
    return ""


def buscar(calibre_id, patron, limite=12, contexto=90):
    """[{hoja, folio, texto}] de las hojas donde aparece `patron` (sin distinguir mayúsculas; espacios flexibles)."""
    hojas = fuentes._hojas(int(calibre_id)) or ()
    expr = re.compile(re.sub(r"\s+", r"\\s+", patron.strip()).replace("'", "['’]"), re.I)
    salida = []
    for n, hoja in enumerate(hojas, 1):
        m = expr.search(hoja)
        if m:
            trozo = hoja[max(0, m.start() - contexto):m.end() + contexto]
            salida.append({"hoja": n, "folio": _folio(hoja), "texto": re.sub(r"\s+", " ", trozo).strip()})
            if len(salida) >= limite:
                break
    return salida


def hoja(calibre_id, numero):
    """El texto completo de una hoja (para leer el contexto antes de citar)."""
    hojas = fuentes._hojas(int(calibre_id)) or ()
    return hojas[numero - 1] if 1 <= numero <= len(hojas) else ""

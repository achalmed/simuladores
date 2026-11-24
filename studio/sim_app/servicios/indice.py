"""studio/sim_app/servicios/indice.py — cómo se presenta el catálogo (sin Qt): el número de cada modelo por su posición en
el temario («9.4» = sección 9, cuarto), el grupo en que se lista y el orden. El código del modelo (u34) es su identidad, lo
citan los cursos y otros repos, y no sigue el temario: se creó cuando se creó. El número sí, y se recalcula al recargar."""
from __future__ import annotations

import unicodedata

AGRUPAR = (("seccion", "Por sección"), ("disciplina", "Por disciplina"), ("curso", "Por curso"), ("estado", "Por estado"), ("nada", "Sin agrupar"))
ORDENAR = (("temario", "Orden del temario"), ("titulo", "Por título"), ("codigo", "Por código"), ("estado", "Por estado"))
SIN_CURSO = "Sin curso"
_ACENTOS = {"economia": "economía", "econometria": "econometría", "microeconometria": "microeconometría", "microeconomia": "microeconomía",
            "macroeconomia": "macroeconomía", "estadistica": "estadística", "matematicas": "matemáticas", "publica": "pública",
            "dinamica": "dinámica", "organizacion": "organización", "politica": "política", "economica": "económica", "economico": "económico", "economicas": "económicas", "evaluacion": "evaluación"}
_MINUSCULAS = {"de", "los", "del", "la", "para", "y", "en"}


def en_orden(filas) -> list[dict]:
    """El orden del temario: la disciplina como viene en el catálogo, la sección y, dentro, el código como número (m27 antes
    que m117; el catálogo los da por el nombre del archivo)."""
    filas = list(filas)
    disciplinas = {d: i for i, d in enumerate(dict.fromkeys(f.get("disciplina") for f in filas))}
    return sorted(filas, key=lambda f: (disciplinas[f.get("disciplina")], f.get("nivelCurricular", f.get("nivel")) or 0, _codigo(f)))


def numeros(filas) -> dict[str, str]:
    """{ref: «9.4»}: la sección (nivel) y el lugar del modelo en ella."""
    cuenta, salida = {}, {}
    for f in en_orden(filas):
        k = (f.get("disciplina"), f.get("nivel") or 0)
        cuenta[k] = cuenta.get(k, 0) + 1
        salida[f["ref"]] = f"{k[1]}.{cuenta[k]}" if k[1] else str(cuenta[k])
    return salida


def nombre_de_curso(clave: str) -> str:
    """«microeconomia-ii» → «Microeconomía II»."""
    clave = {"economia-recursos-naturales-ambientales": "economia-de-los-recursos-naturales-y-ambientales"}.get(clave, clave)
    palabras = [_ACENTOS.get(p, p) for p in str(clave).split("-")]
    palabras = [p.upper() if p in ("i", "ii", "iii", "iv") else p if p in _MINUSCULAS else p for p in palabras]
    texto = " ".join(palabras)
    return texto[:1].upper() + texto[1:]


def _llano(t: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", str(t).lower()) if unicodedata.category(c) != "Mn")


def _codigo(f) -> tuple:
    letras = "".join(c for c in f["id"] if c.isalpha())
    cifras = "".join(c for c in f["id"] if c.isdigit())
    return letras, int(cifras or 0)


def presentar(filas: list[dict], agrupar: str, orden: str, varias: bool, estados: dict[str, int]) -> list[dict]:
    """Las filas del catálogo con su `grupo`, en el orden pedido y con los grupos juntos. `varias`: se ven varias disciplinas
    (la sección lleva entonces la suya delante). Por curso, un modelo sale en cada curso que lo usa."""
    filas = en_orden(filas)
    lugar = {f["ref"]: i for i, f in enumerate(filas)}
    clave = {"titulo": lambda f: _llano(f["titulo"]), "codigo": _codigo,
             "estado": lambda f: (estados.get(f["clave"], 9), lugar[f["ref"]])}.get(orden, lambda f: lugar[f["ref"]])
    ordenadas = sorted(filas, key=clave)
    if agrupar == "curso":
        pares = [(nombre_de_curso(c), f) for f in ordenadas for c in (dict.fromkeys(f.get("cursos") or []) or [""])]
        pares = [(SIN_CURSO if g == "" else g, f) for g, f in pares]
        pares.sort(key=lambda gf: (gf[0] == SIN_CURSO, _llano(gf[0])))
    elif agrupar == "estado":
        pares = sorted(((f["estado"], f) for f in ordenadas), key=lambda gf: estados.get(gf[1]["clave"], 9))
    elif agrupar == "nada":
        pares = [("", f) for f in ordenadas]
    else:
        def grupo(f):
            if agrupar == "disciplina" or not f["seccion"]:
                return f["textoDisciplina"]
            return f"{f['textoDisciplina']} · {f['seccion']}" if varias else f["seccion"]
        primero = {}
        for f in filas:
            primero.setdefault(grupo(f), lugar[f["ref"]])
        pares = sorted(((grupo(f), f) for f in ordenadas), key=lambda gf: primero[gf[0]])
    return [dict(f, grupo=g) for g, f in pares]

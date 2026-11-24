"""simuladores/mathtexto.py — del LaTeX de una ficha (pensado para MathJax) al subconjunto mathtext de matplotlib.

Una sola traducción para las láminas, la aplicación y el studio. `preparar` no necesita matplotlib; `seguro` devuelve
el texto listo para dibujar o None si mathtext no lo entiende. Una línea puede ser toda fórmula (`Y = C + I`) o texto
con fórmulas (`impulso $= 10$`): si trae `$`, se respeta.
"""

import re
from functools import lru_cache

_IGUALES = ((r"\tfrac", r"\frac"), (r"\dfrac", r"\frac"), (r"\displaystyle", ""), (r"\boxed", ""),
            (r"\lvert", "|"), (r"\rvert", "|"), (r"\lVert", r"\Vert "), (r"\rVert", r"\Vert "),
            (r"\implies", r"\Rightarrow "), (r"\iff", r"\Leftrightarrow "), (r"\land", r"\wedge "), (r"\lor", r"\vee "),
            (r"\le", r"\leq"), (r"\ge", r"\geq"), (r"\ne", r"\neq"), (r"\to", r"\rightarrow"),
            (r"\argmax", r"\mathrm{arg\,max}"), (r"\argmin", r"\mathrm{arg\,min}"), (r"\plim", r"\mathrm{plim}"),
            (r"\mid", "|"), (r"\qquad", r"\quad\quad"), (r"\lim", r"\mathrm{lim}\,"),
            (r"\overset{d}{\to}", r"\rightarrow_d"), (r"\land", r"\wedge"))


def _sin_llaves(orden, texto, plantilla):
    """Reemplaza \\orden{…} (llaves anidadas incluidas) por plantilla(contenido)."""
    salida, i, marca = "", 0, orden + "{"
    while True:
        j = texto.find(marca, i)
        if j < 0:
            return salida + texto[i:]
        k, hondo = j + len(marca), 1
        while k < len(texto) and hondo:
            hondo += {"{": 1, "}": -1}.get(texto[k], 0)
            k += 1
        salida += texto[i:j] + plantilla(texto[j + len(marca):k - 1])
        i = k


def _formula(s):
    s = re.sub(r"\\(begin|end)\{(p|b|v)?matrix\}", "", s)
    s = re.sub(r"\\begin\{cases\}", r"\\{\;", s)
    s = re.sub(r"\\end\{cases\}", "", s)
    s = s.replace(r"\\", r"\;;\;\;").replace("&", r"\;")
    s = s.replace(r"\left.", "").replace(r"\right.", "")
    s = re.sub(r"\\(left|right|Bigg?|bigg?)(?![a-zA-Z])([lr](?![a-zA-Z]))?", "", s)
    for orden in (r"\text", r"\textrm", r"\operatorname", r"\mbox"):
        s = _sin_llaves(orden, s, lambda c: r"\mathrm{" + c.replace(" ", r"\ ") + "}")
    s = re.sub(r"\\x(right|left)arrow\{[^{}]*\}", lambda m: r"\long" + m.group(1) + "arrow", s)
    s = re.sub(r"\\(under|over)brace\{([^{}]*)\}(_\{[^{}]*\})?", r"\2", s)
    for de, a in _IGUALES:
        s = re.sub(re.escape(de) + (r"(?![a-zA-Z])" if de[-1].isalpha() else ""), lambda _m: a, s)
    s = re.sub(r"\\sqrt\s+([A-Za-z0-9])", r"\\sqrt{\1}", s)
    s = re.sub(r"\\frac\s*([0-9])\s*([0-9])(?![0-9])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\(bar|hat|tilde|dot|ddot|vec)\s+([A-Za-z])", r"\\\1{\2}", s)
    return s.replace("%", r"\%").replace(r"\\%", r"\%")


def preparar(latex):
    """La fórmula, o el texto con fórmulas, en lo que mathtext dibuja (con sus `$`)."""
    s = latex.strip()
    if "$" not in s:
        return f"${_formula(s)}$"
    partes = re.split(r"(?<!\\)\$", s)
    if len(partes) % 2 == 0:                      # un «$» suelto (US$, o una llave de más): se escapa el último
        partes[-2:] = [partes[-2] + r"\$" + partes[-1]]
    return "".join(f"${_formula(p)}$" if i % 2 else p.replace(r"\%", "%") for i, p in enumerate(partes))


@lru_cache(maxsize=4096)
def seguro(latex):
    """El texto listo para dibujar, o None (también si no hay matplotlib)."""
    try:
        from matplotlib.mathtext import MathTextParser
        linea = preparar(latex)
        MathTextParser("path").parse(linea, dpi=72)
        return linea
    except Exception:
        return None

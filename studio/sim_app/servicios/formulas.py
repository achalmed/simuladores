"""studio/sim_app/servicios/formulas.py — una ecuación LaTeX dibujada con mathtext (la tipografía de las figuras) a un
PNG de la caché del studio, como hacía la ventana 1.x; None si no hay matplotlib o mathtext no la entiende (la ficha
muestra entonces el LaTeX). Sin Qt."""
from __future__ import annotations

import hashlib
from pathlib import Path

_traducir = None


def _preparar(latex: str) -> str:
    """La traducción única del motor (`mathtexto.py`): la fórmula con sus `$`."""
    import importlib.util
    from sim_app.servicios.rutas import REPO
    global _traducir
    if _traducir is None:                         # del repo y por ruta: la raíz activa puede ser la muestra
        spec = importlib.util.spec_from_file_location("mathtexto_del_motor", REPO / "mathtexto.py")
        modulo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(modulo)
        _traducir = modulo.preparar
    return _traducir(latex)


def _en_bloque(texto: str) -> str:
    """Las fracciones de primer nivel, a tamaño pleno (`\\dfrac`): en línea, el numerador y el denominador salen diminutos.
    Las que van en un exponente, un subíndice o dentro de otra fracción se quedan como están."""
    salida, hondo, i = "", 0, 0
    while i < len(texto):
        if texto.startswith(r"\frac", i) and hondo == 0:
            salida, i = salida + r"\dfrac", i + 5
            continue
        if texto[i] == "\\" and i + 1 < len(texto) and texto[i + 1] in "{}":
            salida, i = salida + texto[i:i + 2], i + 2
            continue
        hondo += {"{": 1, "}": -1}.get(texto[i], 0)
        salida, i = salida + texto[i], i + 1
    return salida


def disponible() -> bool:
    from sim_app.servicios.rutas import hay_matplotlib
    return hay_matplotlib()                                    # el matplotlib vacío de navegador.py no cuenta


def imagen(latex: str, color: str, carpeta: Path, tam: float = 13, dpi: int = 150, bloque: bool = True) -> Path | None:
    """El PNG de la ecuación con el color de texto dado (uno por latex, color y tamaño; se reutiliza)."""
    if not disponible():
        return None
    carpeta = Path(carpeta)
    clave = hashlib.sha1(f"{latex}|{color}|{tam}|{dpi}|{bloque}".encode("utf-8")).hexdigest()[:20]
    ruta = carpeta / f"{clave}.png"
    if ruta.is_file():
        return ruta
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.font_manager import FontProperties
        from matplotlib.mathtext import MathTextParser
        carpeta.mkdir(parents=True, exist_ok=True)
        fuente, texto = FontProperties(size=tam, family="serif", math_fontfamily="stix"), _preparar(latex)
        texto = _en_bloque(texto) if bloque else texto
        ancho, alto, hondo, _g, _r = MathTextParser("path").parse(texto, dpi=72, prop=fuente)
        fig = Figure(figsize=((ancho + 2) / 72, (alto + 2) / 72))
        FigureCanvasAgg(fig)
        fig.text(1 / (ancho + 2), (hondo + 1) / (alto + 2), texto, fontproperties=fuente, color=color)
        fig.savefig(str(ruta), dpi=dpi, format="png", transparent=True)      # sin fondo: math_to_image lo pinta blanco
    except Exception:       # noqa: BLE001  una ecuación que mathtext no entiende se muestra como texto
        try:
            ruta.unlink()
        except OSError:
            pass
        return None
    return ruta

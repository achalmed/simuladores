"""simuladores/graficos.py — capa de RENDER del laboratorio (matplotlib).

Todo el dibujo vive aquí: primitivas (_dibujar), colocación AUTOMÁTICA de
etiquetas (anti-solape: las anotaciones buscan la esquina/offset con menos
tinta debajo), dibujo progresivo (hasta_lineas: revela las curvas una a una,
para el recorrido pedagógico de app.py), figura suelta, demo de sensibilidad
y overlay de experimento (E1 → E2). El núcleo (base.py) no importa
matplotlib; la experiencia vive en laboratorio.py y app.py.
"""

import numpy as np
import matplotlib
from matplotlib.figure import Figure

import base
import config

config.aplicar_estilo()          # tipografía académica global (serif + mathtext STIX)

_CAJA = dict(boxstyle="round,pad=0.32", fc="white", ec=config.GRIS, alpha=0.92)


def _simbolo(etiqueta):
    """Símbolo del eje para anotar el equilibrio: 'Producto ($Y$)' → '$Y^*{=}$'.
    Sin símbolo corto entre paréntesis, no se antepone nada (solo el número)."""
    if "(" in etiqueta and ")" in etiqueta:
        s = etiqueta[etiqueta.find("(") + 1:etiqueta.find(")")].strip().strip("$")
        if 0 < len(s) <= 3 and s != "%" and "^" not in s and "*" not in s:
            return f"${s}^*{{=}}$"
    return ""


# --- colocación automática de etiquetas (anti-solape) ----------------------
# Todo se mide con la caja REAL del texto ya dibujado (no con una estimación por número de letras) y contra las curvas
# densificadas. Una etiqueta prueba posiciones cada vez más lejanas del punto, con una línea guía; la leyenda y la caja
# de anotación prueban nueve sitios y, si ninguno está libre, se abre sitio ampliando el eje vertical.
# auditoria.solapes comprueba el resultado figura por figura.

def _muestras(ax, datos, n=400):
    """Puntos de las curvas y cajas de las barras en coordenadas de pantalla: la «tinta» que no se debe tapar."""
    ax.get_xlim(), ax.get_ylim()                  # fija los límites pendientes de autoescala antes de transformar
    pts = []
    for ln in ax.lines:
        xs = np.atleast_1d(np.asarray(ln.get_xdata(), float))
        if len(xs) < 2:
            continue
        xy = ax.transData.transform(np.column_stack([xs, np.asarray(ln.get_ydata(), float)]))
        paso = np.linspace(0, len(xy) - 1, n)
        pts.append(np.column_stack([np.interp(paso, range(len(xy)), xy[:, k]) for k in (0, 1)]))
    marcas = [(q[0], q[1], 7 if q[2] else 3) for q in datos.get("puntos", [])]     # las marcas también son tinta
    if datos.get("equilibrio") is not None:
        marcas.append((*datos["equilibrio"], 7))
    for x, y, r in marcas:
        c = ax.transData.transform((float(x), float(y)))
        pts.append(c + r * np.array([(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]))
    b = datos.get("barras")
    if b:
        for i, v in enumerate(b[1]):
            y = np.linspace(0, float(v), 30)
            for dx in (-0.31, -0.1, 0.1, 0.31):
                pts.append(ax.transData.transform(np.column_stack([np.full(30, i + dx), y])))
    if not pts:
        return np.empty((0, 2))
    pts = np.vstack(pts)
    return pts[np.isfinite(pts).all(axis=1)]


def _rect_libre(rect, muestras, bb, ocupados=()):
    """Puntaje de una caja candidata: tinta que tapa + castigo por salirse del eje + por pisar etiquetas ya puestas."""
    x0, y0, x1, y1 = rect
    dentro = 0
    if len(muestras):
        dentro = int(np.sum((muestras[:, 0] >= x0) & (muestras[:, 0] <= x1)
                            & (muestras[:, 1] >= y0) & (muestras[:, 1] <= y1)))
    fuera = 10_000 if (x0 < bb.x0 or y0 < bb.y0 or x1 > bb.x1 or y1 > bb.y1) else 0
    choque = sum(2_000 for (a0, b0, a1, b1) in ocupados if not (x1 < a0 or a1 < x0 or y1 < b0 or b1 < y0))
    return dentro + fuera + choque


def _medir(ax, texto, fontsize, peso="normal"):
    """(ancho, alto) reales en píxeles del texto con su caja, medidos con el renderizador de la figura."""
    t = ax.text(0, 0, texto, fontsize=fontsize, fontweight=peso, transform=None, bbox=_CAJA)
    bb = t.get_window_extent(_render(ax.figure))
    t.remove()
    margen = 0.75 * fontsize * ax.figure.dpi / 72           # el relleno de la caja (pad 0,32 a cada lado, con holgura)
    return bb.width + margen, bb.height + margen


def _render(fig):
    if hasattr(fig.canvas, "get_renderer"):
        return fig.canvas.get_renderer()
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    return FigureCanvasAgg(fig).get_renderer()


def _ocupados(ax):
    if getattr(ax, "_lab_ocupados", None) is None:
        ax._lab_ocupados = []
    return ax._lab_ocupados


def _anotar_punto(ax, xy, texto, muestras, fontsize=9, color=None, peso="bold"):
    """Anota un punto en la primera posición que no tapa curvas, bordes ni etiquetas ya colocadas en este eje."""
    ocupados = _ocupados(ax)
    px, py = ax.transData.transform(xy)
    if not (np.isfinite(px) and np.isfinite(py)):
        return
    ancho, alto = _medir(ax, texto, fontsize, peso)
    bb = ax.get_window_extent()
    marca = (px - 5, py - 5, px + 5, py + 5)
    muestras = muestras[np.hypot(muestras[:, 0] - px, muestras[:, 1] - py) > 9] if len(muestras) else muestras    # su propia marca
    mejor = None
    for radio in (10, 22, 38, 60, 90, 130, 180, 240, 320, 400):
        for ang in np.deg2rad([45, 135, -45, -135, 90, -90, 0, 180, 20, 160, -20, -160, 70, 110, -70, -110]):
            c, s = np.cos(ang), np.sin(ang)
            cx = px + c * radio + (np.sign(round(c, 3)) * ancho / 2)
            cy = py + s * radio + (np.sign(round(s, 3)) * alto / 2)
            rect = (cx - ancho / 2, cy - alto / 2, cx + ancho / 2, cy + alto / 2)
            p = _rect_libre(rect, muestras, bb, [*ocupados, marca]) + radio / 1000
            if mejor is None or p < mejor[0]:
                mejor = (p, rect, radio)
        if mejor[0] < 1:
            break
    _p, rect, radio = mejor
    ocupados.append(rect)
    pt = 72 / ax.figure.dpi                               # en puntos: la posición vale a cualquier dpi al guardar
    ax.annotate(texto, xy, textcoords="offset points",
                xytext=(((rect[0] + rect[2]) / 2 - px) * pt, ((rect[1] + rect[3]) / 2 - py) * pt), ha="center", va="center",
                fontsize=fontsize, color=color or config.AZUL, fontweight=peso, bbox=_CAJA, zorder=7,
                arrowprops=dict(arrowstyle="-", color=config.GRIS, lw=0.9, shrinkB=4) if radio > 12 else None)


_SITIOS = [(fx, fy, {0.02: "left", 0.5: "center", 0.98: "right"}[fx], {0.02: "bottom", 0.5: "center", 0.98: "top"}[fy])
           for fx, fy in ((0.02, 0.98), (0.98, 0.98), (0.98, 0.02), (0.02, 0.02), (0.5, 0.98), (0.5, 0.02),
                          (0.02, 0.5), (0.98, 0.5), (0.5, 0.5))]


def _sitio(ax, muestras, ancho, alto):
    """(puntaje, rect, fx, fy, ha, va) del mejor de los nueve sitios del eje para una caja de ese tamaño."""
    bb = ax.get_window_extent()
    def rect(fx, fy, ha, va):
        x, y = bb.x0 + fx * bb.width, bb.y0 + fy * bb.height
        x0 = {"left": x, "center": x - ancho / 2, "right": x - ancho}[ha]
        y0 = {"bottom": y, "center": y - alto / 2, "top": y - alto}[va]
        return (x0, y0, x0 + ancho, y0 + alto)
    return min(((_rect_libre(rect(*s), muestras, bb, _ocupados(ax)), rect(*s), *s) for s in _SITIOS), key=lambda q: q[0])


def _colocar_cajas(ax, datos, anotacion, con_leyenda):
    """Leyenda y caja de anotación sin tapar nada: si no hay sitio, se amplía el eje vertical (hasta ocho veces)."""
    ley = ax.legend(frameon=False, loc="upper left") if con_leyenda else None
    for intento in range(9):
        muestras = _muestras(ax, datos)
        cajas = [t.get_window_extent(_render(ax.figure)) for t in ax.texts if t.get_text()]    # los valores de las barras
        ax._lab_ocupados = [(c.x0, c.y0, c.x1, c.y1) for c in cajas]
        puntaje, puestos = 0, []
        if ley is not None:
            bl = ley.get_window_extent(_render(ax.figure))
            q = _sitio(ax, muestras, bl.width + 6, bl.height + 6)
            puntaje += q[0]
            puestos.append(("leyenda", q))
            ax._lab_ocupados.append(q[1])
        if anotacion:
            q = _sitio(ax, muestras, *_medir(ax, anotacion, 9))
            puntaje += q[0]
            puestos.append(("anotacion", q))
            ax._lab_ocupados.append(q[1])
        if puntaje == 0 or intento == 8:
            break
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0, y1 + 0.16 * (y1 - y0))
    for tipo, (_p, _rect, fx, fy, ha, va) in puestos:
        if tipo == "leyenda":
            v = {"top": "upper", "center": "center", "bottom": "lower"}[va]
            h = {"left": "left", "center": "center", "right": "right"}[ha]
            ley.set_loc("center" if v == h == "center" else f"{v} {h}")
        else:
            ax.text(fx, fy, anotacion, transform=ax.transAxes, va=va, ha=ha, fontsize=9, color=config.AZUL,
                    bbox=_CAJA, zorder=8)
    return muestras


def _partir(texto, ancho):
    """Una categoría larga, en varias líneas (no se parte dentro de una fórmula)."""
    import textwrap
    texto = str(texto)
    if "\n" in texto or "$" in texto or len(texto) <= ancho:
        return texto
    return "\n".join(textwrap.wrap(texto, ancho, break_long_words=False))


# --- primitiva principal ---------------------------------------------------

def _dibujar(ax, modelo, params, hasta_lineas=None, con_equilibrio=True,
             con_puntos=True, con_anotacion=True, con_leyenda=True, titulo=None):
    """Dibuja el modelo. `hasta_lineas=i` revela solo las primeras i curvas
    (construcción progresiva); los demás flags apagan capas para el recorrido."""
    ax.clear()
    datos = modelo.curvas(params)

    barras = datos.get("barras")
    if barras:
        cats, vals, cols = barras
        pos = range(len(cats))
        ax.bar(pos, vals, color=cols, width=0.62)
        ax.set_xticks(list(pos))
        n = len(cats)
        tam = 10 if n <= 6 else (8.5 if n <= 10 else 7)
        ancho = 0.9 * ax.get_window_extent().width / max(1, n) / (0.55 * tam * ax.figure.dpi / 72)
        ax.set_xticklabels([_partir(c, max(6, int(ancho))) for c in cats], fontsize=tam)
        for i, v in enumerate(vals):
            ax.annotate(base.fmt(v), (i, v), ha="center", fontsize=9, xytext=(0, 2 if v >= 0 else -2),
                        textcoords="offset points", va="bottom" if v >= 0 else "top", color=config.AZUL)
        ax.margins(y=0.12)
        if max(vals) <= 0 > min(vals):                  # todo negativo: el borde del cero no deja margen al rótulo
            ax.set_ylim(top=-0.08 * min(vals))
        ax.axhline(0, color=config.GRIS, lw=0.8)

    lineas = list(datos.get("lineas", {}).items())
    if hasta_lineas is not None:
        lineas = lineas[:hasta_lineas]
    for etq, (x, y, color) in lineas:
        ax.plot(x, y, label=etq, color=color, lw=2)

    ax.set_xlabel(modelo.xlabel); ax.set_ylabel(modelo.ylabel)
    if modelo.xlabel.strip().lower().startswith("año"):
        ax.locator_params(axis="x", integer=True)      # un año no lleva decimales
    ax.set_title(_titulo(titulo or modelo.nombre), color=config.AZUL, fontweight="bold", loc="left")
    ax.grid(color=config.GRIS, alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    if getattr(ax.figure, "_lab_ajustar", False):      # figura suelta: los márgenes, antes de medir solapes
        ax.figure.tight_layout()
    ax.relim(); ax.autoscale_view()
    eq = datos.get("equilibrio") if con_equilibrio else None
    if con_puntos:
        for (px, py, etq) in datos.get("puntos", []):             # sin rótulo: una observación de una nube de dispersión
            ax.plot([px], [py], "o", color=config.DORADO if etq else config.AZUL2, ms=8 if etq else 3.6,
                    alpha=1 if etq else 0.75, zorder=5 if etq else 3)
    if eq:
        ax.plot([eq[0]], [eq[1]], "o", color=config.DORADO, ms=9, zorder=6)
    muestras = _colocar_cajas(ax, datos, datos.get("anotacion") if con_anotacion else None, bool(lineas and con_leyenda))
    if con_puntos:
        for (px, py, etq) in datos.get("puntos", []):
            if etq:
                _anotar_punto(ax, (px, py), etq, muestras)
    if eq:
        sx, sy = _simbolo(modelo.xlabel), _simbolo(modelo.ylabel)
        _anotar_punto(ax, eq, f"({sx}{_cifra(eq[0])}, {sy}{_cifra(eq[1])})", muestras)
    return datos


def _cifra(v):
    """Las coordenadas del equilibrio con tres cifras significativas (0.0583, 9.75, 103.0): con un decimal fijo, un eje pequeño salía 0.1."""
    return f"{v:.1f}" if abs(v) >= 100 else (f"{v:.3g}" if v and abs(v) >= 1e-4 else f"{v:.2f}")


def _titulo(nombre, ancho=72):
    import textwrap
    return "\n".join(textwrap.wrap(nombre, ancho))


def marcar_transicion(ax, modelo, params_antes, params_despues):
    """Overlay de experimento: marca E1 (hueco) y la flecha E1 → E2 cuando
    ambos estados declaran un equilibrio distinto. E2 ya lo dibuja _dibujar."""
    datos1 = modelo.curvas(params_despues)
    e0 = modelo.curvas(params_antes).get("equilibrio")
    e1 = datos1.get("equilibrio")
    if not e0 or not e1 or (abs(e0[0] - e1[0]) + abs(e0[1] - e1[1])) < 1e-9:
        return False
    muestras = _muestras(ax, datos1)
    ax.plot([e0[0]], [e0[1]], "o", mfc="white", mec=config.DORADO, mew=1.8,
            ms=9, zorder=6)
    _anotar_punto(ax, e0, "$E_1$", muestras, fontsize=10)
    _anotar_punto(ax, e1, "$E_2$", muestras, fontsize=10)
    ax.annotate("", xy=e1, xytext=e0,
                arrowprops=dict(arrowstyle="-|>", color=config.AZUL, lw=1.6,
                                shrinkA=8, shrinkB=8))
    return True


def figura(modelo, params=None, titulo=None):
    """Figura suelta (sin pyplot: no toca el backend ni las ventanas abiertas)."""
    fig = Figure(figsize=config.TAMANO_FIGURA)
    fig._lab_ajustar = True
    ax = fig.add_subplot()
    # el título va antes del ajuste de márgenes: puesto después, uno de dos líneas se salía por arriba
    _dibujar(ax, modelo, params or modelo.dict_params(), titulo=f"{modelo.nombre} — {titulo}" if titulo else None)
    return fig


def figura_sensibilidad(modelo, sens):
    """Gráfico del análisis de sensibilidad (base.sensibilidad) — magnitud vs parámetro."""
    fig = Figure(figsize=(7.5, 4.8))
    ax = fig.add_subplot()
    xs = [f[0] for f in sens["filas"]]; ys = [f[1] for f in sens["filas"]]
    ax.plot(xs, ys, "o-", color=config.AZUL2, lw=2, ms=5)
    ax.axvline(sens["base"], color=config.GRIS, lw=1, ls="--")
    ax.set_xlabel(f"parámetro {sens['parametro']}")
    ax.set_ylabel(sens["magnitud"])
    ax.set_title(f"{modelo.nombre} — sensibilidad "
                 f"($\\partial/\\partial {sens['parametro']} = {sens['derivada']:.3f}$ en la base)",
                 color=config.AZUL, fontweight="bold", loc="left", fontsize=11)
    ax.grid(color=config.GRIS, alpha=0.3)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    return fig


def demo(modelo, parametro, valores, ruta):
    """Headless: renderiza el modelo a varios valores de `parametro` en una
    grilla y guarda un PDF (demuestra el efecto comparativo de ese parámetro)."""
    ncols = min(3, len(valores))
    nrows = (len(valores) + ncols - 1) // ncols
    fig = Figure(figsize=(5.5 * ncols, 4 * nrows))
    axes = fig.subplots(nrows, ncols, squeeze=False)
    base_p = modelo.dict_params()
    for k, v in enumerate(valores):
        ax = axes[k // ncols][k % ncols]
        params = dict(base_p, **{parametro: v})
        _dibujar(ax, modelo, params)
        ax.set_title(f"{parametro} = {v}", color=config.AZUL, fontweight="bold",
                     loc="left", fontsize=10)
    for k in range(len(valores), nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    fig.suptitle(f"{modelo.nombre} — sensibilidad a {parametro}",
                 color=config.AZUL, fontweight="bold", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(ruta, bbox_inches="tight")
    return ruta

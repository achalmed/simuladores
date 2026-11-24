"""simuladores/auditoria.py — control de calidad de un modelo MÁS ALLÁ de sus valores por defecto (MOTOR COMPARTIDO).

`base.verificar` prueba los teoremas del modelo con su calibración base; esto prueba lo que el alumno puede tocar: cada
deslizador en sus dos extremos y combinaciones al azar de todo el rango, cada escenario dentro del rango y con efecto,
cada fórmula dibujable por mathtext, y (con `figuras=True`) que en la figura académica ninguna etiqueta pise a otra ni
tape una curva, medido con las cajas reales del texto ya dibujado.

Método: barrido determinista (extremos, uno a la vez) más 40 combinaciones con semilla fija; comparación por firma
numérica para detectar parámetros sin efecto y escenarios iguales a la base.
Límite: un hallazgo no siempre es un defecto (un escenario puede ser a propósito el caso base; un parámetro puede
importar solo en un régimen): `ERROR` bloquea, `AVISO` se lee.
"""

import math
import random
import time

import numpy as np

ERROR, AVISO = "error", "aviso"
LENTO = 0.15          # segundos por cálculo en CPython: por encima, el navegador (2-4 veces más lento) se nota
COMBINACIONES = 40
MIN_VERIFICACIONES = 3


def _numeros(res):
    return {k: float(v) for k, v in (res or {}).items()
            if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)}


def _calcular(m, p):
    """(resultados, curvas, [lo no finito])."""
    res = m.resultados(p) if m.resultados else {}
    cur = m.curvas(p)
    malos = [k for k, v in _numeros(res).items() if not math.isfinite(v)]
    for nombre, (x, y, _c) in cur.get("lineas", {}).items():
        y = np.asarray(y, float)
        if len(np.atleast_1d(x)) != len(np.atleast_1d(y)):
            malos.append(f"línea «{nombre}»: x e y de distinto largo")
        if np.isinf(y).any() or (y.size and np.isnan(y).all()):
            malos.append(f"línea «{nombre}»")
    if cur.get("equilibrio") is not None and not np.all(np.isfinite(np.asarray(cur["equilibrio"], float))):
        malos.append("equilibrio")
    return res, cur, malos


def _firma(res, cur):
    f = [round(v, 9) for v in _numeros(res).values()]
    for x, y, _c in cur.get("lineas", {}).values():
        y = np.asarray(y, float)                                   # suma y suma ponderada: una rotación también cuenta
        f += [round(float(np.nansum(np.asarray(x, float))), 7), round(float(np.nansum(y)), 7),
              round(float(np.nansum(y * np.arange(y.size))), 6)]
    if cur.get("barras"):
        f += [round(float(v), 9) for v in cur["barras"][1]]
    for q in cur.get("puntos", []):
        f += [round(float(q[0]), 8), round(float(q[1]), 8)]
    return tuple(f)


def es_base(m, esc):
    """¿El escenario deja el modelo igual que la base? (no es un experimento: es la lectura del caso base)."""
    b = m.dict_params()
    r0, c0, _ = _calcular(m, b)
    r1, c1, _ = _calcular(m, dict(b, **esc.cambios))
    return _firma(r0, c0) == _firma(r1, c1)


def _azar(m, semilla=1):
    """Combinaciones de todo el rango sobre la rejilla del paso (lo que el deslizador deja fijar)."""
    rnd = random.Random(semilla)
    for _ in range(COMBINACIONES):
        p = {}
        for q in m.parametros:
            n = max(1, int(round((q.maximo - q.minimo) / q.paso))) if q.paso else 1
            p[q.nombre] = min(q.maximo, q.minimo + rnd.randint(0, n) * q.paso) if q.paso else rnd.uniform(q.minimo, q.maximo)
        yield p


def modelo(m, exigir_ficha=False):
    """[(nivel, tipo, detalle)] de un modelo. `exigir_ficha`: lo que pide una disciplina nueva (EXIGIR_FUENTES)."""
    h = []
    ficha_n = ERROR if exigir_ficha else AVISO
    b = m.dict_params()
    with np.errstate(all="ignore"):
        try:
            r0, c0, malos = _calcular(m, b)
        except Exception as e:
            return [(ERROR, "base", f"{type(e).__name__}: {e}")]
        if malos:
            h.append((ERROR, "no finito en la base", ", ".join(malos[:3])))
        f0 = _firma(r0, c0)
        for p in m.parametros:
            if not p.minimo <= p.valor <= p.maximo:
                h.append((ERROR, "valor fuera de rango", f"{p.nombre} = {p.valor}"))
            if not p.definicion:
                h.append((ficha_n, "parámetro sin definición", p.nombre))
            if not p.grupo and len(m.parametros) > 3:
                h.append((ficha_n, "parámetro sin grupo", p.nombre))
            vivo = False
            for v in (p.minimo, p.maximo):
                try:
                    r, c, malos = _calcular(m, dict(b, **{p.nombre: v}))
                    if malos:
                        h.append((ERROR, "no finito en un extremo", f"{p.nombre} = {v}: {', '.join(malos[:2])}"))
                    vivo = vivo or _firma(r, c) != f0
                except Exception as e:
                    vivo = True
                    h.append((ERROR, "falla en un extremo", f"{p.nombre} = {v}: {type(e).__name__}: {e}"))
            if not vivo:
                h.append((AVISO, "parámetro sin efecto desde la base", p.nombre))
        fallos, ejemplo = 0, ""
        for p in _azar(m):
            try:
                _r, _c, malos = _calcular(m, p)
                if malos:
                    fallos, ejemplo = fallos + 1, ", ".join(malos[:2])
            except Exception as e:
                fallos, ejemplo = fallos + 1, f"{type(e).__name__}: {e}"
        if fallos:
            h.append((ERROR, "falla con combinaciones del rango", f"{fallos} de {COMBINACIONES}; p. ej. {ejemplo}"))
        for e in m.escenarios:
            for k, v in e.cambios.items():
                try:
                    p = m.parametro(k)
                except KeyError:
                    h.append((ERROR, "escenario con parámetro inexistente", f"{e.nombre}: {k}"))
                    continue
                if not p.minimo <= v <= p.maximo:
                    h.append((ERROR, "escenario fuera del rango", f"{e.nombre}: {k} = {v} no está en [{p.minimo}, {p.maximo}]"))
            try:
                if es_base(m, e):
                    h.append((ERROR if exigir_ficha else AVISO, "escenario igual a la base", e.nombre))
            except Exception as ex:
                h.append((ERROR, "escenario que falla", f"{e.nombre}: {type(ex).__name__}: {ex}"))
            if not e.lectura:
                h.append((ficha_n, "escenario sin lectura", e.nombre))
            if not e.cadena:
                h.append((ficha_n, "escenario sin mecanismo", e.nombre))
        t = time.process_time()
        for _ in range(3):
            m.calcular()
            m.curvas(b)
        t = (time.process_time() - t) / 3
        if t > LENTO:
            h.append((AVISO, "lento", f"{t:.2f} s por cálculo"))
    if len(m.verificaciones) < MIN_VERIFICACIONES:
        h.append((ficha_n, "pocas verificaciones", str(len(m.verificaciones))))
    F = m.ficha
    if F is None:
        return h + [(ERROR, "sin ficha", "")]
    for campo in ("pregunta", "variables", "derivacion", "equilibrio", "limitaciones", "evolucion"):
        if not getattr(F, campo):
            h.append((ficha_n, f"ficha sin {campo}", ""))
    if not F.fuentes:
        h.append((ERROR, "sin fuentes comprobables", ""))
    import fuentes                                   # de dónde sale todo: ERROR en todas las disciplinas, sin excepción
    h += [(ERROR, "sin origen en la bibliografía", f"{que}: {detalle}") for que, _f, estado, detalle in fuentes.origen(m)
          if estado == fuentes.FALLA]
    if not m.ecuaciones_calibradas:
        h.append((ficha_n, "sin ecuaciones con los valores", ""))
    return h + formulas(m)


def formulas(m):
    """Las fórmulas de la ficha y las calibradas que mathtext no dibuja ni tras adaptarlas (sin matplotlib: nada)."""
    try:
        import laboratorio
        laboratorio._math_seguro("x")
    except Exception:
        return []
    F, textos = m.ficha, []
    textos += [e.latex for e in F.ecuaciones] + list(F.derivacion)
    if m.ecuaciones_calibradas:
        textos += list(m.ecuaciones_calibradas(m.dict_params()))
    return [(ERROR, "fórmula que no se dibuja", t[:80]) for t in textos if laboratorio._math_seguro(t) is None]


# ── la figura: ninguna etiqueta sobre otra ni sobre una curva ─────────────────────────────────────────────────────

def _se_pisan(a, b, holgura=1.0):
    return min(a.x1, b.x1) - max(a.x0, b.x0) > holgura and min(a.y1, b.y1) - max(a.y0, b.y0) > holgura


def solapes(m, params=None):
    """[str] de los solapes de la figura académica del modelo con esos parámetros, medidos tras dibujarla."""
    import warnings
    import graficos
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        fig = graficos.figura(m, params or m.dict_params())
        lienzo = FigureCanvasAgg(fig)
        lienzo.draw()
    r, ax, hallados = lienzo.get_renderer(), fig.axes[0], []
    cajas = [(t.get_text()[:28].replace("\n", " "), _caja(t, r)) for t in ax.texts if t.get_text()]
    if ax.get_legend():
        cajas.append(("leyenda", ax.get_legend().get_window_extent(r)))
    for i, (na, a) in enumerate(cajas):
        hallados += [f"«{na}» sobre «{nb}»" for nb, b in cajas[:i] if _se_pisan(a, b)]
        if a.x0 < 0 or a.y0 < 0 or a.x1 > fig.bbox.x1 or a.y1 > fig.bbox.y1:
            hallados.append(f"«{na}» fuera de la figura")
        tapada = next((str(ln.get_label())[:24] for ln in ax.lines if _tapa(ax, ln, a)), None)
        if tapada:
            hallados.append(f"«{na}» tapa la curva «{tapada}»")
    for ln in ax.lines:                                              # una etiqueta sobre la marca de un punto
        if ln.get_linestyle() in ("None", "none", "") and len(np.atleast_1d(ln.get_xdata())) == 1:
            c = ax.transData.transform((float(np.atleast_1d(ln.get_xdata())[0]), float(np.atleast_1d(ln.get_ydata())[0])))
            hallados += [f"«{n}» tapa un punto" for n, b in cajas if b.x0 < c[0] < b.x1 and b.y0 < c[1] < b.y1]
    marcas = [t for t in ax.get_xticklabels() if t.get_text() and t.get_visible()]
    ext = [t.get_window_extent(r) for t in marcas]
    if any(_se_pisan(ext[i], ext[i - 1]) for i in range(1, len(ext))):
        hallados.append("marcas del eje x encimadas")
    for tit in (ax.title, ax._left_title):
        if tit.get_text() and tit.get_window_extent(r).x1 > fig.bbox.x1 + 1:
            hallados.append("título fuera de la figura")
    return hallados


def _caja(texto, r):
    """La caja del texto con su recuadro, sin la línea guía (que `Annotation.get_window_extent` sí incluye)."""
    from matplotlib.text import Text
    parche = texto.get_bbox_patch()
    return parche.get_window_extent(r) if parche is not None else Text.get_window_extent(texto, r)


def _tapa(ax, linea, caja, minimo=4):
    xs = np.atleast_1d(np.asarray(linea.get_xdata(), float))
    if len(xs) < 2 or linea.get_linestyle() in ("None", "none", ""):
        return False
    xy = ax.transData.transform(np.column_stack([xs, np.asarray(linea.get_ydata(), float)]))
    t = np.linspace(0, len(xy) - 1, 600)
    x, y = np.interp(t, range(len(xy)), xy[:, 0]), np.interp(t, range(len(xy)), xy[:, 1])
    return int(np.sum((x > caja.x0 + 1) & (x < caja.x1 - 1) & (y > caja.y0 + 1) & (y < caja.y1 - 1))) > minimo


def figuras(m):
    """[(escenario, solape)] de la base y de cada escenario."""
    salida = [("base", s) for s in solapes(m)]
    for e in m.escenarios:
        salida += [(e.nombre, s) for s in solapes(m, dict(m.dict_params(), **e.cambios))]
    return salida

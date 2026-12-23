"""studio/sim_app/servicios/numerico.py — el cálculo con números de la calculadora: evaluar, cortar asíntotas, contornos, campos y soluciones de una ecuación diferencial, y las medidas sobre una función.

Las raíces y los extremos se buscan por cambio de signo en una malla y se afinan por bisección sobre la expresión; una raíz doble se halla como
extremo que toca el eje. El cálculo simbólico corre con un tope de tiempo. Sin Qt.
"""
from __future__ import annotations

import math

import numpy as np
import sympy as sp

from sim_app.servicios.calculadora_datos import SIMBOLICO
from sim_app.servicios.lenguaje import ErrorHoja, X, Y

MUESTRAS = 1200

def con_tope(trabajo, segundos=4.0):
    """El resultado de un cálculo simbólico, o None si pasa del tope o no tiene fórmula (en un hilo aparte: la ventana no se queda esperando)."""
    import threading
    caja = {}

    def correr():
        try:
            caja["r"] = trabajo()
        except Exception:       # noqa: BLE001  SymPy falla de muchas formas; aquí todas son «no hay fórmula»
            pass
    h = threading.Thread(target=correr, daemon=True)
    h.start()
    h.join(segundos)
    return caja.get("r")


def lista(v) -> list:
    return [float(q) if math.isfinite(q) else None for q in np.asarray(v, float)]


def numerica(expr, *variables):
    """La expresión como función de numpy; lo complejo y lo infinito, NaN."""
    sobran = expr.free_symbols - set(variables)
    if sobran:
        raise ErrorHoja("Falta el valor de " + ", ".join(sorted(map(str, sobran))))
    f = sp.lambdify(variables, expr, modules=["numpy", {"Abs": np.abs}])

    def g(*vs):
        vs = [np.asarray(v, dtype=complex) for v in vs]
        with np.errstate(all="ignore"):
            try:
                r = np.asarray(f(*vs), dtype=complex)
            except TypeError:                              # floor, Min, Max, sign, Piecewise: solo admiten reales
                r = np.asarray(f(*[v.real for v in vs]), dtype=complex)
        r = np.broadcast_to(r, np.broadcast_shapes(*[v.shape for v in vs]))
        return np.where((np.abs(r.imag) > 1e-9 * (1 + np.abs(r.real))) | ~np.isfinite(r.real), np.nan, r.real)
    return g


def cortar(xs, ys, alto, expr):
    """NaN en el punto donde la curva salta de un lado al otro (tan x, 1/x): una asíntota no se une."""
    ys = ys.copy()
    salto = np.abs(np.diff(ys)) > 2 * alto
    cruza = np.sign(ys[:-1]) != np.sign(ys[1:])
    ys[:-1][salto & cruza] = np.nan
    if expr.has(sp.floor, sp.ceiling, sp.sign, sp.Piecewise):      # un escalón tampoco
        d = np.abs(np.diff(ys))
        tipico = np.nanmedian(d) if np.isfinite(d).any() else 0
        ys[:-1][d > max(50 * tipico, alto / 40)] = np.nan
    return ys


def contornos(expr, caja, base, niveles) -> list[dict]:
    from contourpy import contour_generator
    x, y = np.linspace(caja[0], caja[1], 260), np.linspace(caja[2], caja[3], 260)
    gx, gy = np.meshgrid(x, y)
    z = numerica(expr, X, Y)(gx, gy)
    if not np.isfinite(z).any():
        return []
    g = contour_generator(x, y, np.ma.masked_invalid(z))
    if niveles:
        lo, hi = np.nanpercentile(z, [3, 97])
        cuales = np.linspace(lo, hi, 9)
    else:
        cuales, lo, hi = [0.0], np.nanmin(z), np.nanmax(z)
    salida = []
    for v in cuales:
        xs, ys = [], []
        for tramo in g.lines(float(v)):
            if not niveles and np.nanmax(np.abs(numerica(expr, X, Y)(tramo[:, 0], tramo[:, 1]))) > 0.05 * (hi - lo):
                continue                                          # un cambio de signo por una asíntota, no una solución
            xs += [*tramo[:, 0].tolist(), None]
            ys += [*tramo[:, 1].tolist(), None]
        if xs:
            salida.append({**base, "x": xs, "y": ys, **({"nivel": float(f"{v:.3g}")} if niveles else {})})
    return salida


def campo(expr, caja, n=22) -> list[list[float]]:
    """Los segmentos [x0, y0, x1, y1] de un campo de direcciones, todos del mismo largo en la pantalla."""
    a, b, c, d = caja
    gx, gy = np.meshgrid(np.linspace(a, b, n + 2)[1:-1], np.linspace(c, d, n + 2)[1:-1])
    p = numerica(expr, X, Y)(gx, gy)
    ex, ey = (b - a) / n * 0.36, (d - c) / n * 0.36
    ang = np.arctan2(p * (b - a), d - c)
    return [[float(x - ex * np.cos(q)), float(y - ey * np.sin(q)), float(x + ex * np.cos(q)), float(y + ey * np.sin(q))]
            for x, y, q in zip(gx.ravel(), gy.ravel(), ang.ravel()) if math.isfinite(q)]


def trayectoria(expr, x0, y0, xmin, xmax, pasos=600) -> tuple[list, list]:
    """La solución de y' = f(x, y) que pasa por (x0, y0), por Runge-Kutta de orden 4 hacia los dos lados."""
    if expr.free_symbols - {X, Y}:
        raise ErrorHoja("Falta el valor de un parámetro")
    f = sp.lambdify((X, Y), expr, modules="math")          # escalar: con numpy, de punto en punto, tarda cien veces más

    def g(a, b):
        try:
            return float(f(a, b))
        except (ValueError, ZeroDivisionError, OverflowError, TypeError):
            return math.nan
    lados = []
    for fin in (xmin, xmax):
        h, x, y, ps = (fin - x0) / pasos, x0, y0, []
        for _ in range(pasos):
            k1 = g(x, y)
            k2 = g(x + h / 2, y + h * k1 / 2)
            k3 = g(x + h / 2, y + h * k2 / 2)
            k4 = g(x + h, y + h * k3)
            y, x = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6, x + h
            if not math.isfinite(y) or abs(y) > 1e6:
                break
            ps.append((x, y))
        lados.append(ps)
    ps = lados[0][::-1] + [(x0, y0)] + lados[1]
    return [p[0] for p in ps], [p[1] for p in ps]


def afinar(f, a, b) -> float:
    fa = f(a)
    for _ in range(80):
        m = (a + b) / 2
        fm = f(m)
        if fm == 0 or not math.isfinite(fm):
            return m
        if (fa < 0) == (fm < 0):
            a, fa = m, fm
        else:
            b = m
    return (a + b) / 2


def ceros(expr, xmin: float, xmax: float) -> list[float]:
    """Los ceros en el intervalo: cambios de signo afinados por bisección, y los toques sin cruce (raíces dobles)."""
    f = numerica(expr, X)
    g = lambda v: float(f(np.array([v]))[0])
    xs = np.linspace(xmin, xmax, 4001)
    ys = f(xs)
    escala = np.nanmax(np.abs(ys)) if np.isfinite(ys).any() else 0.0
    if escala == 0:
        return []
    hallados = [float(x) for x, y in zip(xs, ys) if y == 0]
    for i in np.flatnonzero(ys[:-1] * ys[1:] < 0):
        r = afinar(g, float(xs[i]), float(xs[i + 1]))
        if abs(g(r)) <= max(abs(ys[i]), abs(ys[i + 1])):           # en una asíntota el valor crece al acercarse
            hallados.append(r)
    d = numerica(sp.diff(expr, X), X)
    h = lambda v: float(d(np.array([v]))[0])
    ds = d(xs)
    for i in np.flatnonzero(ds[:-1] * ds[1:] < 0):
        r = afinar(h, float(xs[i]), float(xs[i + 1]))
        if abs(g(r)) < 1e-9 * max(escala, 1):
            hallados.append(r)
    unicos = []
    for r in sorted(hallados):
        if not unicos or r - unicos[-1] > (xmax - xmin) * 1e-6:
            unicos.append(0.0 if abs(r) < (xmax - xmin) * 1e-13 else r)
    return unicos


def puntos(expr, xs) -> list[dict]:
    f = numerica(expr, X)
    return [{"x": x, "y": float(f(np.array([x]))[0])} for x in xs]


def raices(expr, xmin, xmax) -> list[dict]:
    return [{"x": r, "y": 0.0, "que": "raíz"} for r in ceros(expr, xmin, xmax)]


def extremos(expr, xmin, xmax) -> list[dict]:
    """Máximos y mínimos locales interiores, por el signo de la derivada a cada lado."""
    d1 = sp.diff(expr, X)
    f, salida, h = numerica(d1, X), [], (xmax - xmin) * 1e-5
    for p in puntos(expr, ceros(d1, xmin, xmax)):
        a, b = f(np.array([p["x"] - h, p["x"] + h]))
        if a * b < 0 and math.isfinite(p["y"]):
            salida.append({**p, "que": "máximo" if a > 0 else "mínimo"})
    return salida


def inflexiones(expr, xmin, xmax) -> list[dict]:
    d2 = sp.diff(expr, X, 2)
    f, h = numerica(d2, X), (xmax - xmin) * 1e-5
    return [{**p, "que": "inflexión"} for p in puntos(expr, ceros(d2, xmin, xmax)) if np.prod(f(np.array([p["x"] - h, p["x"] + h]))) < 0]


def intersecciones(e1, e2, xmin, xmax) -> list[dict]:
    return [{**p, "que": "intersección"} for p in puntos(e1, ceros(e1 - e2, xmin, xmax))]


def tangente(expr, x0: float) -> dict:
    """{x, y, pendiente, texto}: la recta tangente en x0."""
    y = float(numerica(expr, X)(np.array([x0]))[0])
    m = float(numerica(sp.diff(expr, X), X)(np.array([x0]))[0])
    if not (math.isfinite(y) and math.isfinite(m)):
        raise ErrorHoja("La función no tiene tangente en ese punto")
    return {"x": x0, "y": y, "pendiente": m, "corte": y - m * x0}


def area(expr, a: float, b: float, otra=None) -> dict:
    """La integral entre a y b y el área sin signo (de la función, o entre dos), por Simpson partido en los cruces."""
    if a == b:
        raise ErrorHoja("Los límites del área deben ser distintos")
    a, b = min(a, b), max(a, b)
    e = expr - otra if otra is not None else expr
    f = numerica(e, X)
    total = sin_signo = 0.0
    for p, q in zip([a, *ceros(e, a, b)], [*ceros(e, a, b), b]):
        if q - p < 1e-12:
            continue
        xs = np.linspace(p, q, 2001)
        ys = f(xs)
        if not np.isfinite(ys).all():
            raise ErrorHoja("La función no está definida en todo el intervalo")
        s = (q - p) / 6000 * (ys[0] + ys[-1] + 4 * ys[1:-1:2].sum() + 2 * ys[2:-1:2].sum())
        total, sin_signo = total + s, sin_signo + abs(s)
    xs = np.linspace(a, b, 300)
    y1, y0 = numerica(expr, X)(xs), numerica(otra, X)(xs) if otra is not None else np.zeros(300)
    return {"integral": float(total), "area": float(sin_signo), "x": [*xs.tolist(), *xs[::-1].tolist()], "y": [*y1.tolist(), *np.asarray(y0)[::-1].tolist()]}


def tabla(expr, desde, hasta, paso) -> list[dict]:
    if paso <= 0 or hasta <= desde or (hasta - desde) / paso > 2000:
        raise ErrorHoja("La tabla pide desde < hasta y un paso positivo (hasta 2 000 filas)")
    xs = desde + paso * np.arange(int(math.floor((hasta - desde) / paso + 1e-9)) + 1)
    return [{"x": float(x), "y": y} for x, y in zip(xs, lista(numerica(expr, X)(xs)))]



def simbolico(expr, que: str, punto: float = 0.0) -> dict:
    """{latex, texto}: el resultado exacto, con los parámetros como letras (a diferencia de las herramientas numéricas)."""
    if que not in SIMBOLICO:
        raise ErrorHoja(f"No conozco la operación «{que}»")
    p = sp.nsimplify(punto, rational=True)
    trabajos = {
        "derivada": lambda: sp.simplify(sp.diff(expr, X)), "derivada2": lambda: sp.simplify(sp.diff(expr, X, 2)), "integral": lambda: sp.integrate(expr, X),
        "simplificar": lambda: sp.simplify(expr), "factorizar": lambda: sp.factor(expr), "desarrollar": lambda: sp.expand(expr), "parciales": lambda: sp.apart(expr, X),
        "resolver": lambda: sp.solveset(expr, X, sp.S.Reals), "limite_inf": lambda: sp.limit(expr, X, sp.oo), "limite_menos": lambda: sp.limit(expr, X, -sp.oo),
        "limite": lambda: sp.limit(expr, X, p, "+-"), "taylor": lambda: sp.series(expr, X, p, 4).removeO(), "elasticidad": lambda: sp.simplify(sp.diff(expr, X) * X / expr)}
    r = con_tope(trabajos[que])
    if r is None or (isinstance(r, sp.Basic) and r.has(sp.Integral, sp.Limit, sp.ConditionSet)):
        raise ErrorHoja(f"{SIMBOLICO[que]}: no hay una fórmula cerrada (o tarda demasiado); usa las herramientas numéricas")
    izquierda = {"derivada": r"f'(x) = ", "derivada2": r"f''(x) = ", "integral": r"\int f(x)\,dx = ", "resolver": r"x \in ", "limite_inf": r"\lim_{x \to \infty} f(x) = ",
                 "limite_menos": r"\lim_{x \to -\infty} f(x) = ", "limite": r"\lim_{x \to " + sp.latex(p) + "} f(x) = ", "elasticidad": r"\varepsilon(x) = "}.get(que, "f(x) = ")
    return {"latex": izquierda + sp.latex(r) + (" + C" if que == "integral" else ""), "texto": str(r).replace("**", "^"), "funcion": isinstance(r, sp.Expr) and que not in ("resolver",)}

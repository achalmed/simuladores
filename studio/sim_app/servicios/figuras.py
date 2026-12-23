"""studio/sim_app/servicios/figuras.py — las figuras de la calculadora: rectas, cónicas, polígonos, arcos, transformaciones, cortes, lugares, gráficos estadísticos, grafos de puntos, cuerpos y superficies.

Una figura guarda números (`Objeto.datos`), no expresiones: se rehace entera cuando cambia un parámetro o se arrastra un punto. Dos vistas
bastan para casi todo: `camino` (la figura como curva x(t), y(t)) e `implicito` (la función F(x, y) que vale 0 sobre ella); el corte de dos
figuras recorre el camino de una y busca los ceros de la otra. Límite: un corte tangente que no cambia de signo solo se halla entre rectas y
cónicas, que se resuelven con su ecuación de segundo grado; las demostraciones son comprobaciones numéricas, no pruebas.
"""
from __future__ import annotations

import ast
import math
from functools import lru_cache

import numpy as np
import sympy as sp

from sim_app.servicios import numerico as num
from sim_app.servicios.lenguaje import T, X, Y, Z, ErrorHoja, Falta, Objeto, a_matriz, cifra, es_matriz, orden
from sim_app.servicios.ordenes import _con_simbolos, _nombres, _nums, _xy

_F, INF, TAU = sp.Float, math.inf, 2 * math.pi
_pt = lambda p: tuple(_F(float(q)) for q in p)


def _resta(a, b):
    return tuple(p - q for p, q in zip(a, b))


def _norma(v):
    return math.sqrt(sum(q * q for q in v))


def recta(p, d, t0=-INF, t1=INF, clase="recta") -> Objeto:
    if _norma(d) < 1e-300:
        raise ErrorHoja("Hacen falta dos puntos distintos")
    return Objeto(clase, datos={"p": tuple(map(float, p)), "d": tuple(map(float, d)), "t0": t0, "t1": t1})


def segmento(p, q) -> Objeto:
    return Objeto("segmento", datos={"p": tuple(map(float, p)), "d": _resta(q, p), "t0": 0.0, "t1": 1.0})


def conica(A, B, C, D, E, F) -> Objeto:
    """Ax² + Bxy + Cy² + Dx + Ey + F = 0; una circunferencia guarda además su centro y su radio."""
    m = [float(q) for q in (A, B, C, D, E, F)]
    if abs(m[0] - m[2]) < 1e-12 * max(1, abs(m[0])) and abs(m[1]) < 1e-12 and m[0]:
        h, k = -m[3] / (2 * m[0]), -m[4] / (2 * m[0])
        r2 = h * h + k * k - m[5] / m[0]
        if r2 > 0:
            return circulo((h, k), math.sqrt(r2))
    return Objeto("conica", datos={"m": m})


def circulo(c, r) -> Objeto:
    if not r > 0:
        raise ErrorHoja("El radio debe ser positivo")
    h, k = c[:2]
    return Objeto("circulo", datos={"m": [1.0, 0.0, 1.0, -2 * h, -2 * k, h * h + k * k - r * r], "c": (float(h), float(k)), "r": float(r)})


def arco(c, r, a0, a1, sector=False) -> Objeto:
    return Objeto("arco", datos={"c": tuple(map(float, c)), "r": float(r), "a0": a0, "a1": a1 if a1 > a0 else a1 + TAU, "sector": sector})


# --- de lo escrito a una figura -----------------------------------------------------------------------------------
def figura(c, v) -> Objeto:
    """Un valor como figura: una ecuación de primer o segundo grado es una recta o una cónica; lo demás queda como curva."""
    if isinstance(v, list) and len(v) == 1:
        v = v[0]
    if isinstance(v, sp.Eq):
        v = Objeto("implicita", expr=v.lhs - v.rhs)
    elif isinstance(v, sp.Expr):
        v = Objeto("funcion", expr=v)
    elif isinstance(v, tuple) and len(v) == 2 and any(T in q.free_symbols for q in v):
        v = Objeto("parametrica", expr=v)
    if not isinstance(v, Objeto):
        raise ErrorHoja("Aquí va una recta, una curva o una figura")
    if v.clase in ("funcion", "implicita", "vertical", "ecuacion"):
        e = v.expr.lhs - v.expr.rhs if isinstance(v.expr, sp.Eq) else v.expr
        e = c.fijo(e)
        F = Y - e if v.clase == "funcion" else X - e if v.clase == "vertical" else e
        if F.is_polynomial(X, Y) and not F.free_symbols - {X, Y}:
            p = sp.Poly(sp.expand(F), X, Y)
            k = lambda i, j: float(p.coeff_monomial(X**i * Y**j))
            if p.total_degree() == 1:
                a, b, f = k(1, 0), k(0, 1), k(0, 0)
                return recta((-a * f / (a * a + b * b), -b * f / (a * a + b * b)), (b, -a) if b > 0 or (b == 0 and a < 0) else (-b, a))
            if p.total_degree() == 2:
                return conica(k(2, 0), k(1, 1), k(0, 2), k(1, 0), k(0, 1), k(0, 0))
        return Objeto(v.clase, expr=e, datos=v.datos)
    if v.clase == "parametrica":
        return Objeto("parametrica", expr=tuple(c.fijo(q) for q in v.expr), datos=v.datos)
    return v


def _ejes_conica(m):
    """(tipo, centro, semieje a, semieje b, ángulo) de una cónica."""
    A, B, C, D, E, F = m
    d = B * B - 4 * A * C
    w = 0.5 * math.atan2(B, A - C)
    co, si = math.cos(w), math.sin(w)
    a, b = A * co * co + B * co * si + C * si * si, A * si * si - B * co * si + C * co * co
    if abs(d) < 1e-9 * max(A * A, B * B, C * C):
        return "parábola", None, a, b, w
    h, k = (2 * C * D - B * E) / d, (2 * A * E - B * D) / d
    g = -(F + (D * h + E * k) / 2)
    if g == 0:
        return "degenerada", (h, k), 0, 0, w
    p, q = g / a, g / b
    if p > 0 and q > 0:
        if q > p:
            p, q, w = q, p, w + math.pi / 2
        return "elipse", (h, k), math.sqrt(p), math.sqrt(q), w
    if p < 0 and q < 0:
        return "vacía", (h, k), 0, 0, w
    if p < 0:
        p, q, w = q, p, w + math.pi / 2
    return "hipérbola", (h, k), math.sqrt(p), math.sqrt(-q), w


def _parabola(m):
    """(vértice, foco) de una parábola."""
    A, B, C, D, E, F = m
    _t, _c, a, b, w = _ejes_conica(m)
    co, si = math.cos(w), math.sin(w)
    d, e = D * co + E * si, -D * si + E * co                      # girada: a u² + b v² + d u + e v + F = 0
    if abs(b) < abs(a):
        u = -d / (2 * a)
        v, foco = -(F - a * u * u) / e if e else 0.0, (0, -e / (4 * a))
        v = -(a * u * u + d * u + F) / e
    else:
        v = -e / (2 * b)
        u, foco = -(b * v * v + e * v + F) / d, (-d / (4 * b), 0)
    gira = lambda u, v: (u * co - v * si, u * si + v * co)
    return gira(u, v), gira(u + foco[0], v + foco[1])


def camino(c, o: Objeto):
    """(función t → (x, y), t0, t1) de una figura, con t0 y t1 finitos."""
    d, v = o.datos, c.hoja.vista if c.hoja else (-10, 10, -7, 7)
    if o.clase in ("recta", "semirrecta", "segmento"):
        L = 40 * max(1, v[1] - v[0], v[3] - v[2], *map(abs, d["p"])) / _norma(d["d"])
        return (lambda t: (d["p"][0] + t * d["d"][0], d["p"][1] + t * d["d"][1])), max(d.get("t0", -INF), -L), min(d.get("t1", INF), L)
    if o.clase == "circulo":
        return (lambda t: (d["c"][0] + d["r"] * np.cos(t), d["c"][1] + d["r"] * np.sin(t))), 0.0, TAU
    if o.clase == "arco":
        return (lambda t: (d["c"][0] + d["r"] * np.cos(t), d["c"][1] + d["r"] * np.sin(t))), d["a0"], d["a1"]
    if o.clase == "conica":
        tipo, ce, a, b, w = _ejes_conica(d["m"])
        co, si = math.cos(w), math.sin(w)
        g = lambda x, y, h, k: (h + x * co - y * si, k + x * si + y * co)
        if tipo == "elipse":
            return (lambda t: g(a * np.cos(t), b * np.sin(t), *ce)), 0.0, TAU
        if tipo == "hipérbola":
            return (lambda t: g(a / np.cos(t), b * np.tan(t), *ce)), -math.pi / 2 + 1e-6, 1.5 * math.pi - 1e-6
        if tipo == "parábola":
            V, Fo = _parabola(d["m"])
            u = _resta(Fo, V)
            return (lambda t: (V[0] - u[1] * t + u[0] * t * t / 4, V[1] + u[0] * t + u[1] * t * t / 4)), -200.0, 200.0
        raise ErrorHoja("Esa cónica no tiene puntos, o son dos rectas")
    if o.clase in ("poligono", "poligonal"):
        p = np.array([*d["v"], *(d["v"][:1] if o.clase == "poligono" else [])], float)
        i = np.arange(len(p))
        return (lambda t: (np.interp(t, i, p[:, 0]), np.interp(t, i, p[:, 1]))), 0.0, float(len(p) - 1)
    if o.clase in ("funcion", "area"):
        f = num.numerica(c.fijo(o.expr), X)
        return (lambda t: (np.asarray(t, float), f(np.asarray(t, float)))), min(v[0], -50.0), max(v[1], 50.0)
    if o.clase == "parametrica":
        x, y = (num.numerica(c.fijo(q), T) for q in o.expr[:2])
        return (lambda t: (x(np.asarray(t, float)), y(np.asarray(t, float)))), d.get("t0", 0.0), d.get("t1", TAU)
    raise ErrorHoja("Esa figura no se puede recorrer")


def implicito(c, o: Objeto):
    """La función F(x, y) que vale 0 sobre la figura (sin sus extremos)."""
    d = o.datos
    if o.clase in ("recta", "semirrecta", "segmento"):
        (px, py), (dx, dy) = d["p"][:2], d["d"][:2]
        k = math.hypot(dx, dy)
        return lambda x, y: ((x - px) * dy - (y - py) * dx) / k
    if o.clase == "arco":
        o = circulo(d["c"], d["r"])
        d = o.datos
    if o.clase in ("conica", "circulo"):
        A, B, C, D, E, F = d["m"]
        return lambda x, y: A * x * x + B * x * y + C * y * y + D * x + E * y + F
    e = Y - o.expr if o.clase == "funcion" else o.expr if o.clase == "implicita" else None
    if e is None:
        return None
    f = num.numerica(c.fijo(e), X, Y)
    return lambda x, y: f(np.asarray(x, float), np.asarray(y, float))


def _dentro(o, p) -> bool:
    """¿El punto cae en el tramo que la figura dibuja (un segmento, un arco)?"""
    d = o.datos
    if o.clase in ("segmento", "semirrecta", "recta"):
        t = sum((q - r) * s for q, r, s in zip(p, d["p"], d["d"])) / sum(s * s for s in d["d"])
        return d.get("t0", -INF) - 1e-7 <= t <= d.get("t1", INF) + 1e-7
    if o.clase == "arco":
        a = (math.atan2(p[1] - d["c"][1], p[0] - d["c"][0]) - d["a0"]) % TAU
        return a <= d["a1"] - d["a0"] + 1e-7 or a > TAU - 1e-7
    return True


def cortes(c, a: Objeto, b: Objeto, a0=None, b0=None) -> list[tuple]:
    """Los puntos comunes de dos figuras."""
    lin = ("recta", "semirrecta", "segmento")
    if a.clase in lin and b.clase in lin:
        (px, py), (ux, uy), (qx, qy), (vx, vy) = a.datos["p"][:2], a.datos["d"][:2], b.datos["p"][:2], b.datos["d"][:2]
        D = ux * vy - uy * vx
        if abs(D) < 1e-12 * math.hypot(ux, uy) * math.hypot(vx, vy):
            return []
        t = ((qx - px) * vy - (qy - py) * vx) / D
        ps = [(px + t * ux, py + t * uy)]
    elif (a.clase in lin and b.clase in ("conica", "circulo", "arco")) or (b.clase in lin and a.clase in ("conica", "circulo", "arco")):
        r, k = (a, b) if a.clase in lin else (b, a)
        F, (px, py), (ux, uy) = implicito(c, k), r.datos["p"][:2], r.datos["d"][:2]
        f0, f1, f_1 = (F(px + t * ux, py + t * uy) for t in (0, 1, -1))
        A, B = (f1 + f_1) / 2 - f0, (f1 - f_1) / 2
        disc = B * B - 4 * A * f0
        esc = max(B * B, abs(4 * A * f0), 1e-300)
        ts = [-f0 / B] if abs(A) < 1e-13 * max(1, abs(B)) and B else [] if disc < -1e-10 * esc or not A else [-B / (2 * A)] if abs(disc) <= 1e-10 * esc else [(-B - math.sqrt(disc)) / (2 * A), (-B + math.sqrt(disc)) / (2 * A)]
        ps = [(px + t * ux, py + t * uy) for t in ts]
    elif {a.clase, b.clase} == {"recta", "funcion"} and abs((a if a.clase == "recta" else b).datos["d"][0]) > 1e-12:
        r, f = (a, b) if a.clase == "recta" else (b, a)       # la recta, como función: se busca donde se mira, no en todo su largo
        (px, py), (dx, dy) = r.datos["p"], r.datos["d"]
        return cortes(c, f, Objeto("funcion", expr=_F(py) + _F(dy / dx) * (X - _F(px))), a0, b0)
    else:
        orden_ = ("circulo", "arco", "conica", "recta", "segmento", "semirrecta", "poligono", "poligonal", "parametrica", "funcion", "area")
        if a.clase == "funcion" and b.clase == "funcion":
            v = c.hoja.vista if c.hoja else (-10, 10)
            lo, hi = (a0, b0) if a0 is not None else (min(v[0], -50.0), max(v[1], 50.0)) if (a.expr - b.expr).is_polynomial(X) else (v[0], v[1])
            return [(p["x"], p["y"]) for p in num.intersecciones(a.expr, b.expr, lo, hi)]
        r, k = (a, b) if a.clase in orden_ and implicito(c, b) and (b.clase not in orden_ or orden_.index(a.clase) <= orden_.index(b.clase) or implicito(c, a) is None) else (b, a)
        F = implicito(c, k)
        if F is None:
            raise ErrorHoja("Esos dos objetos no se pueden cortar")
        if r.clase not in orden_:
            return _cortes_implicitos(c, r, k)
        g, t0, t1 = camino(c, r)
        t0, t1 = (a0, b0) if a0 is not None and r.clase == "funcion" else (t0, t1)
        ts = np.linspace(t0, t1, 8001)
        with np.errstate(all="ignore"):
            ys = np.asarray(F(*g(ts)), float)
        i = np.flatnonzero((ys[:-1] * ys[1:] < 0) | (ys[:-1] == 0))
        lo, hi, s = ts[i], ts[i + 1], np.sign(ys[i])
        for _ in range(60 if len(i) else 0):                  # bisección de todos los cruces a la vez
            m = (lo + hi) / 2
            with np.errstate(all="ignore"):
                antes = np.sign(np.asarray(F(*g(m)), float)) == s
            lo, hi = np.where(antes, m, lo), np.where(antes, hi, m)
        t = np.where(s == 0, ts[i], (lo + hi) / 2)
        x, y = (np.asarray(q, float) for q in g(t)) if len(i) else (np.empty(0), np.empty(0))
        with np.errstate(all="ignore"):
            bien = np.abs(np.asarray(F(x, y), float)) <= np.maximum(np.maximum(np.abs(ys[i]), np.abs(ys[i + 1])), 1e-9) if len(i) else []
        ps = [(float(p), float(q)) for p, q, k in zip(np.broadcast_to(x, t.shape), np.broadcast_to(y, t.shape), bien) if k]
    fuera = [p for p in ps if _dentro(a, p) and _dentro(b, p)]
    unicos = []
    for p in fuera:
        if all(math.dist(p, q) > 1e-7 * (1 + _norma(p)) for q in unicos):
            unicos.append(p)
    return unicos


def _cortes_implicitos(c, a, b):
    """Dos curvas implícitas: los cambios de signo de una sobre el contorno de la otra, afinados por Newton."""
    v = c.hoja.vista if c.hoja else (-10, 10, -7, 7)
    caja, F, G = (v[0], v[1], v[2], v[3]), sp.lambdify((X, Y), a.expr, "math"), implicito(c, b)
    g = c.fijo(b.expr)
    J = sp.lambdify((X, Y), [[a.expr.diff(X), a.expr.diff(Y)], [g.diff(X), g.diff(Y)]], "math")
    gm, ps, cand = sp.lambdify((X, Y), g, "math"), [], []
    for q in num.contornos(a.expr, caja, {}, False):
        x, y = np.array([np.nan if s is None else s for s in q["x"]], float), np.array([np.nan if s is None else s for s in q["y"]], float)
        with np.errstate(all="ignore"):
            w = np.asarray(G(x, y), float)
        i = np.flatnonzero(w[:-1] * w[1:] <= 0)
        cand += [(x[k], y[k]) for k in i]
    rejilla = [(p, q) for p in np.linspace(v[0], v[1], 13) for q in np.linspace(v[2], v[3], 13)] if len(cand) < 40 else []
    for p in [*cand, *rejilla]:                              # la rejilla halla los cruces en un punto doble, que el contorno esquiva
        x, y = map(float, p)
        try:
            for _ in range(40):
                f0, g0, ((p1, p2), (q1, q2)) = F(x, y), gm(x, y), J(x, y)
                D = p1 * q2 - p2 * q1
                dx, dy = (f0 * q2 - g0 * p2) / D, (g0 * p1 - f0 * q1) / D
                x, y = x - dx, y - dy
                if abs(dx) + abs(dy) < 1e-13 * (1 + abs(x) + abs(y)):
                    break
            if abs(F(x, y)) + abs(gm(x, y)) < 1e-8 and v[0] - 1 <= x <= v[1] + 1 and v[2] - 1 <= y <= v[3] + 1 and all(math.dist((x, y), q) > 1e-5 for q in ps):
                ps.append((0.0 if abs(x) < 1e-12 else x, 0.0 if abs(y) < 1e-12 else y))
        except (ZeroDivisionError, OverflowError, ValueError):
            continue
    return sorted(ps)


# --- medidas ------------------------------------------------------------------------------------------------------
def _area_pol(v):
    return 0.5 * sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(v, [*v[1:], v[0]]))


def medida(o: Objeto) -> float:
    """Lo que vale una figura usada como número: la longitud de un segmento, el área de un polígono o de un sector."""
    d = o.datos
    if o.clase == "segmento":
        return _norma(d["d"])
    if o.clase == "vector":
        return math.dist(d["p"], d["q"])
    if o.clase == "poligono":
        return abs(_area_pol(d["v"]))
    if o.clase == "arco":
        w = d["a1"] - d["a0"]
        return d["r"] ** 2 * w / 2 if d["sector"] else d["r"] * w
    if o.clase == "circulo":
        return TAU * d["r"]
    raise ErrorHoja("Esa figura no tiene un valor")


def iguales(a: Objeto, b: Objeto) -> bool:
    if a.clase in ("segmento", "poligono", "arco"):
        return abs(medida(a) - medida(b)) < 1e-9 * max(1, medida(a))
    if a.clase == "recta":
        F = implicito(None, a)
        return all(abs(F(b.datos["p"][0] + t * b.datos["d"][0], b.datos["p"][1] + t * b.datos["d"][1])) < 1e-9 for t in (0, 1))
    if "m" in a.datos and "m" in b.datos:
        p, q = np.array(a.datos["m"]), np.array(b.datos["m"])
        return bool(np.allclose(p / _norma(p), q / _norma(q)) or np.allclose(p / _norma(p), -q / _norma(q)))
    return a.datos == b.datos and a.expr == b.expr


def ecuacion(o: Objeto) -> str:
    """La ecuación o la descripción de una figura, para la lista."""
    d = o.datos
    s = lambda k, v, primero=False: "" if abs(k) < 1e-10 else (("" if primero and k > 0 else " + " if k > 0 else ("−" if primero else " − ")) + ("" if abs(abs(k) - 1) < 1e-10 and v else cifra(abs(k))) + v)
    if o.clase in ("recta", "semirrecta") and len(d["p"]) == 2:
        (px, py), (dx, dy) = d["p"], d["d"]
        return f"x = {cifra(px)}" if abs(dx) < 1e-12 * abs(dy) else f"y = {(s(dy / dx, 'x', True) + s(py - dy / dx * px, '', abs(dy) < 1e-12)) or '0'}"
    if o.clase == "circulo":
        return f"(x − {cifra(d['c'][0])})² + (y − {cifra(d['c'][1])})² = {cifra(d['r'] ** 2)}".replace("− -", "+ ").replace("(x − 0)", "x").replace("(y − 0)", "y")
    if o.clase == "conica":
        uno = next((k for k in d["m"] if abs(k) > 1e-10), 1.0)              # el primer coeficiente, 1
        t = "".join(s(k / uno, v, i == 0) for i, (k, v) in enumerate([(k, v) for k, v in zip(d["m"], ("x²", "xy", "y²", "x", "y", "")) if abs(k) > 1e-10]))
        return f"{t} = 0"
    if o.clase in ("segmento", "arco", "poligono"):
        return cifra(medida(o))
    if o.clase == "vector":
        return "(" + "; ".join(cifra(b - a) for a, b in zip(d["p"], d["q"])) + ")"
    if o.expr is not None and isinstance(o.expr, sp.Expr) and not o.expr.free_symbols:
        return cifra(float(o.expr))
    return {"tabla": "tabla", "boton": "botón"}.get(o.clase, o.clase)


# --- puntos -------------------------------------------------------------------------------------------------------
@orden("PuntoEn(Circunferencia(A, 2), 0.25)", "Point", "PointIn", "Punto", "PuntoAleatorioEn", "RandomPointIn", "APunto", "ToPoint")
def _punto_en(c, o, u=None):
    """El punto de una figura en la fracción `u` de su recorrido; en una recta, a `u` unidades de su origen."""
    if isinstance(o, tuple) and not any(T in q.free_symbols for q in o):
        return o if u is None else tuple(a + b for a, b in zip(o, u if isinstance(u, tuple) else _pt(c.p(u))))
    u = c.n(u) if u is not None else 0.0
    if isinstance(o, list) and o and isinstance(o[0], tuple):
        return o[min(len(o) - 1, max(0, round(u * (len(o) - 1))))]
    o = figura(c, o)
    if o.clase in ("recta", "semirrecta"):
        k = _norma(o.datos["d"])
        t = max(o.datos.get("t0", -INF), u / k)
        return _pt(tuple(p + t * q for p, q in zip(o.datos["p"], o.datos["d"])))
    g, t0, t1 = camino(c, o)
    t = u if o.clase == "funcion" else t0 + min(max(u, 0.0), 1.0) * (t1 - t0)
    return _pt(float(np.asarray(q).ravel()[0]) for q in g(np.array([t])))


def fraccion(c, o, p) -> float:
    """La `u` de PuntoEn cuyo punto queda más cerca de `p` (al arrastrar, y al importar)."""
    if isinstance(o, list) and o and isinstance(o[0], tuple):
        return min(range(len(o)), key=lambda i: math.dist(c.p(o[i])[:2], p)) / max(1, len(o) - 1)
    o = figura(c, o)
    if o.clase in ("recta", "semirrecta"):
        return sum((q - r) * s for q, r, s in zip(p, o.datos["p"], o.datos["d"])) / _norma(o.datos["d"])
    if o.clase == "funcion":
        return p[0]
    g, t0, t1 = camino(c, o)
    a, b = t0, t1
    for _ in range(5):                                        # se estrecha alrededor del más cercano
        ts = np.linspace(a, b, 2001)
        x, y = g(ts)
        i = int(np.nanargmin((np.asarray(x) - p[0]) ** 2 + (np.asarray(y) - p[1]) ** 2))
        a, b = ts[max(0, i - 1)], ts[min(2000, i + 1)]
    return float((ts[i] - t0) / (t1 - t0))


orden("PuntoMásCercano(Recta(A, B), C)", "ClosestPoint", "PuntoRegiónMásCercano", "ClosestPointRegion")(
    lambda c, o, p: (lambda o, p: _punto_en(c, o, _F(fraccion(c, o, c.p(p)))))(*((o, p) if not isinstance(o, tuple) else (p, o))))


@orden("PuntoMedio(A, B)", "Midpoint")
def _medio(c, a, b=None):
    if b is None:
        if isinstance(a, Objeto) and a.clase == "segmento":
            return _pt(p + q / 2 for p, q in zip(a.datos["p"], a.datos["d"]))
        return _centro(c, a)
    return tuple((p + q) / 2 for p, q in zip(a, b))


@orden("Centro(x^2 + y^2 = 4)", "Center")
def _centro(c, o):
    o = figura(c, o)
    if o.clase in ("circulo", "arco", "esfera"):
        return _pt(o.datos["c"])
    if o.clase == "conica":
        r = _ejes_conica(o.datos["m"])[1]
        if r:
            return _pt(r)
    raise ErrorHoja("Esa figura no tiene centro")


orden("Radio(x^2 + y^2 = 4)", "Radius")(lambda c, o: (lambda f: _F(f.datos["r"]))(figura(c, o)))


@orden("Interseca(f, g)", "Intersect", "IntersecaCónica", "IntersectConic")
def _interseca(c, a, b, u=None, v=None):
    if isinstance(a, Objeto) and a.clase in ("plano", "recta3", "esfera") or isinstance(b, Objeto) and b.clase in ("plano", "recta3", "esfera"):
        return _corte3(c, a, b)
    f, g = figura(c, a), figura(c, b)
    ps = [_pt(p) for p in (cortes(c, f, g, c.n(u), c.n(v)) if v is not None and not isinstance(u, tuple) else cortes(c, f, g))]
    if u is not None and v is None:
        i = c.ent(u)
        if not 1 <= i <= len(ps):
            raise ErrorHoja(f"Hay {len(ps)} punto(s) de corte")
        return ps[i - 1]
    if not ps:
        raise ErrorHoja("No se cortan en la parte del plano que se ve")
    return ps[0] if len(ps) == 1 else ps


# --- rectas y figuras ----------------------------------------------------------------------------------------------
@orden("Segmento(A, B)", "Segment")
def _segmento(c, a, b):
    p = c.p(a)
    if not isinstance(b, (tuple, list, Objeto)):
        b = _pt((p[0] + c.n(b), p[1]))
    q = c.p(b)
    if len(p) == 3 or len(q) == 3:
        p, q = ((*v, 0.0) if len(v) == 2 else v for v in (p, q))
        return Objeto("trazo3", datos={"v": [p, q]})
    return Objeto("segmento", datos={"p": p, "d": _resta(q, p), "t0": 0.0, "t1": 1.0})


@orden("Recta(A, B)", "Line")
def _recta(c, a, b, t0=-INF):
    p = c.p(a)
    if isinstance(b, tuple) and not isinstance(b, Objeto):
        d = _resta(c.p(b), p)
    elif isinstance(b, Objeto) and b.clase == "vector":
        d = c.p(b)
    else:
        d = figura(c, b).datos["d"]                          # paralela a una recta por un punto
    if len(p) == 3 or len(d) == 3:
        return Objeto("recta3", datos={"p": (*p, 0.0)[:3], "d": (*d, 0.0)[:3]})
    return recta(p, d, t0, clase="recta" if t0 == -INF else "semirrecta")


orden("Semirrecta(A, B)", "Ray")(lambda c, a, b: _recta(c, a, b, 0.0))
orden("Vector(A, B)")(lambda c, a, b=None: (lambda p, q: Objeto("vector", datos={"p": p, "q": q}))(*((c.p(a), c.p(b)) if b is not None else ((0.0,) * len(c.p(a)), c.p(a)))))
orden("Poligonal(A, B, C)", "PolyLine", "Polyline")(lambda c, *v: Objeto("poligonal", datos={"v": [c.p(p) for p in (v[0] if len(v) == 1 else v)]}))


@orden("Polígono(A, B, C)", "Polygon", "PolígonoRígido", "RigidPolygon")
def _poligono(c, *v):
    if len(v) == 3 and isinstance(v[2], sp.Expr):              # regular: dos vértices y el número de lados
        a, b, n = complex(*c.p(v[0])), complex(*c.p(v[1])), c.ent(v[2])
        if not 3 <= n <= 500:
            raise ErrorHoja("Un polígono regular tiene de 3 a 500 lados")
        ps, d = [a], b - a
        for _ in range(n - 1):
            ps.append(ps[-1] + d)
            d *= complex(math.cos(TAU / n), math.sin(TAU / n))
        return Objeto("poligono", datos={"v": [(p.real, p.imag) for p in ps]})
    ps = [c.p(p) for p in (v[0] if len(v) == 1 else v)]
    if len(ps) < 3:
        raise ErrorHoja("Polígono se usa así: Polígono(A, B, C)")
    if any(len(p) == 3 for p in ps):
        ps = [(*p, 0.0)[:3] for p in ps]
        return Objeto("solido", datos={"caras": [ps], "volumen": 0.0})
    return Objeto("poligono", datos={"v": ps})


orden("Vértices(Polígono(A, B, C))", "Vertex", "Esquina", "Corner")(lambda c, o, i=None: _vertices(c, o, i))


def _vertices(c, o, i=None):
    if isinstance(o, sp.Expr) and i is None and not o.free_symbols:                  # Esquina(n): una esquina de la vista
        x0, x1, y0, y1 = c.hoja.vista if c.hoja else (-10, 10, -7, 7)
        return _pt([(x0, y0), (x1, y0), (x1, y1), (x0, y1)][(c.ent(o) - 1) % 4])
    o = figura(c, o)
    if o.clase in ("poligono", "poligonal"):
        ps = [_pt(p) for p in o.datos["v"]]
    elif o.clase == "segmento":
        ps = [_pt(o.datos["p"]), _pt(p + q for p, q in zip(o.datos["p"], o.datos["d"]))]
    else:
        tipo, ce, a, b, w = _ejes_conica(o.datos["m"])
        if tipo == "parábola":
            return _pt(_parabola(o.datos["m"])[0])
        co, si = math.cos(w), math.sin(w)
        ps = [_pt((ce[0] + s * a * co, ce[1] + s * a * si)) for s in (1, -1)] + ([_pt((ce[0] - s * b * si, ce[1] + s * b * co)) for s in (1, -1)] if tipo == "elipse" else [])
    return ps if i is None else ps[c.ent(i) - 1]


@orden("Circunferencia(A, 2)", "Circle")
def _circunferencia(c, a, b, d=None):
    p = c.p(a)
    if d is not None and isinstance(b, tuple) and isinstance(d, tuple):
        q, r = c.p(b), c.p(d)
        if len(p) == 2:
            m = np.array([[2 * (q[0] - p[0]), 2 * (q[1] - p[1])], [2 * (r[0] - p[0]), 2 * (r[1] - p[1])]])
            if abs(np.linalg.det(m)) < 1e-12:
                raise ErrorHoja("Los tres puntos están alineados")
            ce = np.linalg.solve(m, [q[0] ** 2 + q[1] ** 2 - p[0] ** 2 - p[1] ** 2, r[0] ** 2 + r[1] ** 2 - p[0] ** 2 - p[1] ** 2])
            return circulo(ce, math.dist(ce, p))
    r = math.dist(p, c.p(b)) if isinstance(b, tuple) else c.n(b)
    if len(p) == 3:
        n = c.p(d) if d is not None and not (isinstance(d, Objeto) and d.clase == "plano") else d.datos["n"] if d is not None else (0, 0, 1)
        u, w = _base(n)
        return Objeto("parametrica3", expr=tuple(_F(p[i]) + _F(r) * (_F(u[i]) * sp.cos(T) + _F(w[i]) * sp.sin(T)) for i in range(3)), datos={"t0": 0.0, "t1": TAU})
    return circulo(p, r)


orden("Semicircunferencia(A, B)", "Semicircle")(lambda c, a, b: (lambda p, q: arco(((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), math.dist(p, q) / 2, math.atan2(q[1] - p[1], q[0] - p[0]), math.atan2(p[1] - q[1], p[0] - q[0])))(c.p(a), c.p(b)))


def _arco(c, o, a, b, sector):
    o, a, b = c.p(o), c.p(a), c.p(b)
    ang = lambda p: math.atan2(p[1] - o[1], p[0] - o[0])
    return arco(o, math.dist(o, a), ang(a), ang(b), sector)


def _arco3(c, a, b, d, sector):
    k = _circunferencia(c, a, b, d).datos
    ang = [math.atan2(c.p(p)[1] - k["c"][1], c.p(p)[0] - k["c"][0]) for p in (a, b, d)]
    directo = (ang[1] - ang[0]) % TAU < (ang[2] - ang[0]) % TAU
    return arco(k["c"], k["r"], *((ang[0], ang[2]) if directo else (ang[2], ang[0])), sector)


orden("ArcoCircunferencia(A, B, C)", "CircleArc", "CircularArc")(lambda c, o, a, b: _arco(c, o, a, b, False))
orden("SectorCircular(A, B, C)", "CircleSector", "CircularSector")(lambda c, o, a, b: _arco(c, o, a, b, True))
orden("ArcoTresPuntos(A, B, C)", "CircumcircleArc", "CircumcircularArc")(lambda c, a, b, d: _arco3(c, a, b, d, False))
orden("SectorTresPuntos(A, B, C)", "CircumcircleSector", "CircumcircularSector")(lambda c, a, b, d: _arco3(c, a, b, d, True))


@orden("Arco(Circunferencia(A, 2), 0, 1)", "Arc", "Sector")
def _arco_de(c, k, a, b):
    k = figura(c, k)
    ang = lambda v: math.atan2(c.p(v)[1] - k.datos["c"][1], c.p(v)[0] - k.datos["c"][0]) if isinstance(v, tuple) else c.n(v)
    return arco(k.datos["c"], k.datos["r"], ang(a), ang(b))


def _por_focos(c, f, g, d, signo):
    (p, q), (r, s) = c.p(f), c.p(g)
    a = abs(math.dist((p, q), c.p(d)) + signo * math.dist((r, s), c.p(d))) / 2 if isinstance(d, tuple) else c.n(d)
    F2 = math.dist((p, q), (r, s)) / 2
    if not (a > F2 if signo > 0 else 0 < a < F2):
        raise ErrorHoja("El semieje debe ser " + ("mayor" if signo > 0 else "menor") + " que la mitad de la distancia entre los focos")
    # |P−G|² − |P−F|² = k x + l y + m; al elevar |P−G| = 2a ∓ |P−F| queda (k x + l y + m − 4a²)² = 16a² |P−F|²
    k, l, n, h = 2 * (p - r), 2 * (q - s), r * r + s * s - p * p - q * q - 4 * a * a, 16 * a * a
    return conica(k * k - h, 2 * k * l, l * l - h, 2 * k * n + 2 * h * p, 2 * l * n + 2 * h * q, n * n - h * (p * p + q * q))


orden("Elipse(A, B, 3)", "Ellipse")(lambda c, f, g, d: _por_focos(c, f, g, d, 1))
orden("Hipérbola(A, B, 1)", "Hyperbola")(lambda c, f, g, d: _por_focos(c, f, g, d, -1))


@orden("Parábola(A, Recta(B, C))", "Parabola")
def _parabola_de(c, f, d):
    (p, q), r = c.p(f), figura(c, d).datos
    a, b = r["d"][1], -r["d"][0]
    k = math.hypot(a, b)
    a, b = a / k, b / k
    e = -(a * r["p"][0] + b * r["p"][1])
    return conica(1 - a * a, -2 * a * b, 1 - b * b, -2 * p - 2 * a * e, -2 * q - 2 * b * e, p * p + q * q - e * e)


@orden("Cónica((0, 1), (1, 0), (-1, 0), (0, -1), (0.6, 0.8))", "Conic")
def _conica5(c, *ps):
    if len(ps) == 6:
        return conica(*[c.n(q) for q in (ps[0], ps[3], ps[1], ps[4], ps[5], ps[2])])
    m = [[x * x, x * y, y * y, x, y, 1.0] for x, y in map(c.p, ps)]
    _u, s, v = np.linalg.svd(np.array(m))
    if len(ps) != 5 or s[-1] < 1e-10 * s[0]:
        raise ErrorHoja("Hacen falta cinco puntos sin cuatro alineados")
    return conica(*(v[-1] / v[-1][int(np.argmax(np.abs(v[-1])))]))


@orden("AjusteImplícita({(0, 1), (1, 0), (-1, 0), (0, -1), (0.6, 0.8), (0.8, 0.6)}, 2)", "FitImplicit")
def _ajuste_impl(c, v, n):
    n, (x, y) = c.ent(n), _xy(c, v)
    ms = [(i, j) for g in range(n + 1) for i in range(g + 1) for j in [g - i]]
    u = np.linalg.svd(np.column_stack([x**i * y**j for i, j in ms]))[2][-1]
    return Objeto("implicita", expr=sum((_F(k) * X**i * Y**j for k, (i, j) in zip(u, ms)), sp.Integer(0)))


def _de_conica(uso, f, *otros):
    orden(uso, *otros)(lambda c, o: f(c, figura(c, o)))


def _focos(c, o):
    if o.clase == "circulo":
        return _pt(o.datos["c"])
    tipo, ce, a, b, w = _ejes_conica(o.datos["m"])
    if tipo == "parábola":
        return _pt(_parabola(o.datos["m"])[1])
    f = math.sqrt(a * a + (b * b if tipo == "hipérbola" else -b * b))
    return [_pt((ce[0] + s * f * math.cos(w), ce[1] + s * f * math.sin(w))) for s in ((-1, 1) if math.cos(w) > 1e-12 or (abs(math.cos(w)) <= 1e-12 and math.sin(w) > 0) else (1, -1))]


def _excentricidad(c, o):
    if o.clase == "circulo":
        return sp.Integer(0)
    tipo, _c, a, b, _w = _ejes_conica(o.datos["m"])
    return sp.Integer(1) if tipo == "parábola" else _F(math.sqrt(1 - (b / a) ** 2) if tipo == "elipse" else math.sqrt(1 + (b / a) ** 2))


def _directriz(c, o):
    tipo, ce, a, _b, w = _ejes_conica(o.datos["m"])
    if tipo == "parábola":
        v, f = _parabola(o.datos["m"])
        return recta((2 * v[0] - f[0], 2 * v[1] - f[1]), (v[1] - f[1], f[0] - v[0]))
    e = float(_excentricidad(c, o))
    return [recta((ce[0] + s * a / e * math.cos(w), ce[1] + s * a / e * math.sin(w)), (-math.sin(w), math.cos(w))) for s in (-1, 1)]


_eje = lambda i: lambda c, o: (lambda ce, w: recta(ce, (math.cos(w + i * math.pi / 2), math.sin(w + i * math.pi / 2))))(
    *((o.datos["c"], 0.0) if o.clase == "circulo" else (_ejes_conica(o.datos["m"])[1] or _parabola(o.datos["m"])[0], _ejes_conica(o.datos["m"])[4])))
_semi = lambda i: lambda c, o: _F(o.datos["r"] if o.clase == "circulo" else _ejes_conica(o.datos["m"])[2 + i])
_de_conica("Foco(x^2/9 + y^2/4 = 1)", _focos, "Focus")
_de_conica("Excentricidad(x^2/9 + y^2/4 = 1)", _excentricidad, "Eccentricity", "Excentricity")
_de_conica("Directriz(x^2/9 + y^2/4 = 1)", _directriz, "Directrix")
_de_conica("EjeMayor(x^2/9 + y^2/4 = 1)", _eje(0), "FirstAxis", "MajorAxis")
_de_conica("EjeMenor(x^2/9 + y^2/4 = 1)", _eje(1), "SecondAxis", "MinorAxis")
_de_conica("LongitudSemiejeMayor(x^2/9 + y^2/4 = 1)", _semi(0), "FirstAxisLength", "SemiMajorAxisLength")
_de_conica("LongitudSemiejeMenor(x^2/9 + y^2/4 = 1)", _semi(1), "SecondAxisLength", "SemiMinorAxisLength")
_de_conica("SemiFocal(x^2/9 + y^2/4 = 1)", lambda c, o: _F(float(_excentricidad(c, o)) * _ejes_conica(o.datos["m"])[2]) if o.clase != "circulo" else sp.Integer(0), "LinearEccentricity")
_de_conica("Ejes(x^2/9 + y^2/4 = 1)", lambda c, o: [_eje(0)(c, o), _eje(1)(c, o)], "Axes")
_de_conica("Parámetro(y = x^2)", lambda c, o: _F(2 * math.dist(*_parabola(o.datos["m"]))), "Parameter")


def _polar_mat(o):
    A, B, C, D, E, F = o.datos["m"]
    return np.array([[A, B / 2, D / 2], [B / 2, C, E / 2], [D / 2, E / 2, F]])


def _de_abc(a, b, c0):
    return recta((-a * c0 / (a * a + b * b), -b * c0 / (a * a + b * b)), (b, -a))


orden("Polar((3, 0), x^2 + y^2 = 4)")(lambda c, p, o: _de_abc(*(_polar_mat(figura(c, o)) @ np.array([*c.p(p), 1.0]))))


@orden("DiámetroConjugado(Recta(A, B), x^2/9 + y^2/4 = 1)", "Diameter", "ConjugateDiameter")
def _conjugado(c, r, o):
    d = figura(c, r).datos["d"]
    return _de_abc(*(_polar_mat(figura(c, o)) @ np.array([*d, 0.0])))


@orden("Tangente(1, x^2)", "Tangent")
def _tangente(c, a, b):
    """Tangente(1, f), Tangente(f, 1), Tangente(A, cónica) o Tangente(recta, cónica)."""
    if isinstance(b, sp.Expr) and (isinstance(a, sp.Expr) and not c.fijo(b).free_symbols) and c.fijo(a).free_symbols & {X}:
        a, b = b, a
    if isinstance(b, sp.Expr) or (isinstance(b, Objeto) and b.clase == "funcion"):
        x0, f = a[0] if isinstance(a, tuple) else c.expr(a), b if isinstance(b, sp.Expr) else b.expr
        return f.subs(X, x0) + sp.diff(f, X).subs(X, x0) * (X - x0)
    o = figura(c, b)
    if isinstance(a, tuple):
        if o.clase not in ("circulo", "conica"):
            p = c.p(a)
            if o.clase == "implicita":
                g = [float(sp.diff(o.expr, v).subs({X: p[0], Y: p[1]})) for v in (X, Y)]
                return _de_abc(g[0], g[1], -g[0] * p[0] - g[1] * p[1])
            u = fraccion(c, o, p)
            q = [c.p(_punto_en(c, o, _F(u + s))) for s in (-1e-5, 1e-5)]
            return recta(p, _resta(q[1], q[0]))
        p, F = c.p(a), implicito(c, o)
        polar = _polar_mat(o) @ np.array([*p, 1.0])
        if abs(F(*p)) < 1e-7 * max(1, *map(abs, o.datos["m"])):
            return _de_abc(*polar)
        ts = [recta(p, _resta(q, p)) for q in cortes(c, _de_abc(*polar), o)]
        if not ts:
            raise ErrorHoja("Desde un punto interior no hay tangentes")
        return ts
    d = figura(c, a)
    if d.clase in ("circulo", "conica"):                      # las tangentes comunes de dos circunferencias
        return _comunes(d.datos, o.datos)
    d = d.datos["d"]
    M = _polar_mat(o)
    dia = _de_abc(*(M @ np.array([*d, 0.0])))
    return [recta(q, d) for q in cortes(c, dia, o)]


def _comunes(a, b):
    if "r" not in a or "r" not in b:
        raise ErrorHoja("Las tangentes comunes se trazan entre circunferencias")
    (x1, y1), (x2, y2), r1, r2, salida = a["c"], b["c"], a["r"], b["r"], []
    d = math.dist((x1, y1), (x2, y2))
    for s in (1, -1):
        q = (r1 - s * r2) / d if d else 2
        if abs(q) > 1:
            continue
        for w in (1, -1):
            h = math.sqrt(max(0.0, 1 - q * q))
            nx, ny = ((x2 - x1) * q - w * h * (y2 - y1)) / d, ((y2 - y1) * q + w * h * (x2 - x1)) / d
            salida.append(recta((x1 + r1 * nx, y1 + r1 * ny), (-ny, nx)))
    return salida


@orden("Perpendicular(A, Recta(B, C))", "OrthogonalLine", "PerpendicularLine")
def _perpendicular(c, p, r):
    if isinstance(r, Objeto) and r.clase in ("plano",):
        return Objeto("recta3", datos={"p": (*c.p(p), 0.0)[:3], "d": r.datos["n"]})
    d = c.p(r) if isinstance(r, Objeto) and r.clase == "vector" else figura(c, r).datos["d"]
    return recta(c.p(p), (-d[1], d[0]))


orden("Mediatriz(A, B)", "LineBisector", "PerpendicularBisector")(lambda c, a, b=None: (lambda p, q: recta(((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), (p[1] - q[1], q[0] - p[0])))(
    *((c.p(a), c.p(b)) if b is not None else (a.datos["p"], tuple(x + y for x, y in zip(a.datos["p"], a.datos["d"]))))))


@orden("Bisectriz(A, B, C)", "AngularBisector", "AngleBisector")
def _bisectriz(c, a, b, d=None):
    u = lambda v: (v[0] / _norma(v), v[1] / _norma(v))
    if d is not None:
        a, b, d = c.p(a), c.p(b), c.p(d)
        p, q = u(_resta(a, b)), u(_resta(d, b))
        s = (p[0] + q[0], p[1] + q[1])
        return recta(b, s if _norma(s) > 1e-12 else (-p[1], p[0]))
    f, g = figura(c, a), figura(c, b)
    quien = lambda o: Objeto("recta", datos={"p": o.datos["p"], "d": o.datos["d"]})
    ps = cortes(c, quien(f), quien(g))
    if not ps:
        raise ErrorHoja("Esas rectas son paralelas")
    p, q = u(f.datos["d"]), u(g.datos["d"])
    return [recta(ps[0], (p[0] + q[0], p[1] + q[1])), recta(ps[0], (p[0] - q[0], p[1] - q[1]))]


# --- medidas ------------------------------------------------------------------------------------------------------
@orden("Distancia(A, B)", "Distance", "MenorDistancia", "ShortestDistance")
def _distancia(c, a, b):
    if isinstance(a, tuple) and isinstance(b, tuple):
        p, q = ((*v, sp.Integer(0)) if len(v) < max(len(a), len(b)) else v for v in (a, b))
        return sp.sqrt(sum(((r - s) ** 2 for r, s in zip(p, q)), sp.Integer(0)))
    if isinstance(b, tuple):
        a, b = b, a
    if isinstance(b, Objeto) and b.clase == "plano":
        n = b.datos["n"]
        return _F(abs(sum(x * y for x, y in zip(n, (*c.p(a), 0.0))) - b.datos["k"]) / _norma(n))
    if isinstance(a, tuple):
        q = _punto_en(c, b, _F(fraccion(c, b, c.p(a))))
        return _F(math.dist(c.p(a), c.p(q)))
    f, g = figura(c, a), figura(c, b)
    if cortes(c, f, g):
        return sp.Integer(0)
    return _F(abs(implicito(c, g)(*f.datos["p"][:2])))


@orden("Ángulo(A, B, C)", "Angle")
def _angulo(c, a, b=None, d=None):
    """El ángulo en B de A a C, en sentido antihorario y en radianes; o entre dos rectas o vectores."""
    if d is not None:
        p, o, q = c.p(a), c.p(b), c.p(d)
        u, v = _resta(p, o), _resta(q, o)
    elif b is None:
        v = c.p(a)
        u = (1.0, 0.0)
    else:
        u, v = (c.p(q) if isinstance(q, tuple) or q.clase == "vector" else figura(c, q).datos["d"] if q.clase != "plano" else q.datos["n"] for q in (a, b))
    if len(u) == 3 or len(v) == 3:
        return _F(math.acos(max(-1, min(1, sum(p * q for p, q in zip(u, v)) / _norma(u) / _norma(v)))))
    w = (math.atan2(v[1], v[0]) - math.atan2(u[1], u[0])) % TAU
    return _F(0.0 if TAU - w < 1e-12 else w)


orden("ÁngulosInteriores(Polígono(A, B, C))", "InteriorAngles")(lambda c, o: (lambda v, s: [_angulo(c, *map(_pt, (v[(i + 1) % len(v)], v[i], v[i - 1])[::s])) for i in range(len(v))])(
    o.datos["v"], 1 if _area_pol(o.datos["v"]) > 0 else -1))


@orden("Área(Polígono(A, B, C))", "Area")
def _area(c, *v):
    if len(v) > 1:
        return _F(abs(_area_pol([c.p(p) for p in v])))
    o = v[0] if isinstance(v[0], Objeto) and v[0].clase in ("poligono", "arco", "solido", "esfera", "superficie", "area") else figura(c, v[0])
    if o.clase == "area":
        return _F(num.area(o.datos["f"], o.datos["a"], o.datos["b"], o.datos["g"])["area"])
    if o.clase == "circulo":
        return _F(math.pi * o.datos["r"] ** 2)
    if o.clase == "conica" and _ejes_conica(o.datos["m"])[0] == "elipse":
        return _F(math.pi * math.prod(_ejes_conica(o.datos["m"])[2:4]))
    if o.clase == "esfera":
        return _F(4 * math.pi * o.datos["r"] ** 2)
    if o.clase == "arco":
        return _F(o.datos["r"] ** 2 * (o.datos["a1"] - o.datos["a0"]) / 2)
    if o.clase == "solido":
        return _F(sum(_norma(_newell(q)) / 2 for q in o.datos["caras"]))
    return _F(medida(o))


@orden("Perímetro(Polígono(A, B, C))", "Perimeter", "PerímetroCircunferencia", "Circumference")
def _perimetro(c, o):
    o = o if isinstance(o, Objeto) and o.clase == "poligono" else figura(c, o)
    if o.clase == "poligono":
        return _F(sum(math.dist(a, b) for a, b in zip(o.datos["v"], [*o.datos["v"][1:], o.datos["v"][0]])))
    if o.clase == "conica":
        g, t0, t1 = camino(c, o)
        x, y = g(np.linspace(t0, t1, 20001))
        return _F(float(np.hypot(np.diff(x), np.diff(y)).sum()))
    return _F(medida(o))


orden("Pendiente(Recta(A, B))", "Slope")(lambda c, r: (lambda d: _F(d[1] / d[0]))(c.p(r) if isinstance(r, Objeto) and r.clase == "vector" else figura(c, r).datos["d"]))
orden("Dirección(Recta(A, B))", "Direction")(lambda c, r: (lambda d: Objeto("vector", datos={"p": (0.0,) * len(d), "q": tuple(d)}))(figura(c, r).datos["d"]))
_vec = lambda c, v: c.p(v) if isinstance(v, tuple) or v.clase == "vector" else figura(c, v).datos["d"] if v.clase != "plano" else v.datos["n"]
_como_vector = lambda d: Objeto("vector", datos={"p": (0.0,) * len(d), "q": tuple(map(float, d))})
orden("VectorUnitario(Vector(A, B))", "UnitVector")(lambda c, v: (lambda d: _como_vector([q / _norma(d) for q in d]))(_vec(c, v)))
orden("VectorNormal(Vector(A, B))", "OrthogonalVector", "PerpendicularVector")(lambda c, v: (lambda d: _como_vector((-d[1], d[0]) if len(d) == 2 else d))(_vec(c, v)))
orden("VectorNormalUnitario(Vector(A, B))", "UnitOrthogonalVector", "UnitPerpendicularVector")(lambda c, v: (lambda d: _como_vector((-d[1] / _norma(d), d[0] / _norma(d)) if len(d) == 2 else [q / _norma(d) for q in d]))(_vec(c, v)))
orden("RazónSimple(A, B, C)", "AffineRatio")(lambda c, a, b, d: (lambda p, q, r: _F(sum((x - y) * (z - y) for x, y, z in zip(r, p, q)) / sum((z - y) ** 2 for y, z in zip(p, q))))(c.p(a), c.p(b), c.p(d)))
orden("RazónDoble((0, 0), (1, 0), (2, 0), (3, 0))", "CrossRatio")(lambda c, *ps: (lambda A, B, C, D: _F(((C - A) / (C - B)) / ((D - A) / (D - B))))(*_en_recta(c, *ps)))


def _en_recta(c, *ps):
    ps = [c.p(p) for p in ps]
    d = _resta(ps[1], ps[0])
    return [sum((x - y) * z for x, y, z in zip(p, ps[0], d)) / _norma(d) for p in ps]


@orden("CírculoOsculador(1, x^2)", "OsculatingCircle", "CírculoOsculatriz")
def _osculador(c, p, f):
    x0 = c.n(p[0] if isinstance(p, tuple) else p)
    g = c.fijo(f)
    y, d, s = (float(e.subs(X, x0)) for e in (g, sp.diff(g, X), sp.diff(g, X, 2)))
    if abs(s) < 1e-12:
        raise ErrorHoja("Ahí la curvatura es 0")
    return circulo((x0 - d * (1 + d * d) / s, y + (1 + d * d) / s), (1 + d * d) ** 1.5 / abs(s))


orden("VectorCurvatura(A, x^2)", "CurvatureVector")(lambda c, p, f: (lambda k, q: Objeto("vector", datos={"p": q, "q": tuple(a + (b - a) / k.datos["r"] ** 2 for a, b in zip(q, k.datos["c"]))}))(
    _osculador(c, p, f), (c.n(p[0]), float(c.fijo(f).subs(X, c.n(p[0]))))))


# --- triángulos y puntos notables ---------------------------------------------------------------------------------
@orden("CentroTriángulo(A, B, C, 1)", "TriangleCenter", "Incentro")
def _centro_tri(c, a, b, d, n=sp.Integer(1)):
    """1 incentro · 2 baricentro · 3 circuncentro · 4 ortocentro · 5 centro de los nueve puntos · 6 simediano."""
    A, B, C = (np.array(c.p(p)) for p in (a, b, d))
    x, y, z = (float(np.linalg.norm(q)) for q in (B - C, C - A, A - B))
    k = c.ent(n)
    ca = lambda u, v, w: (v * v + w * w - u * u) / (2 * v * w)
    cc = [x * ca(x, y, z), y * ca(y, z, x), z * ca(z, x, y)]
    w = {1: (x, y, z), 2: (1, 1, 1), 3: cc, 6: (x * x, y * y, z * z)}.get(k)
    bar = lambda w: (w[0] * A + w[1] * B + w[2] * C) / sum(w)
    if w:
        return _pt(bar(w))
    if k in (4, 5):
        O, G = bar(cc), bar((1, 1, 1))
        H = O + 3 * (G - O)
        return _pt(H if k == 4 else (O + H) / 2)
    raise ErrorHoja("Hay seis centros: 1 incentro, 2 baricentro, 3 circuncentro, 4 ortocentro, 5 nueve puntos y 6 simediano")


orden("CircunferenciaInscrita(A, B, C)", "Incircle")(lambda c, a, b, d: (lambda i: circulo(c.p(i), float(c.n(_distancia(c, i, _recta(c, a, b))))))(_centro_tri(c, a, b, d)))
orden("Baricentro(Polígono(A, B, C))", "Centroid")(lambda c, o: _pt(_centroide(o.datos["v"])))
orden("BaricentroPonderado({A, B, C}, {1, 1, 2})", "Barycenter", "BaricentroBaremado")(lambda c, v, w: tuple(sum((k * p[i] for k, p in zip(w, v)), sp.Integer(0)) / sum(w) for i in range(len(v[0]))))
orden("Trilineal(A, B, C, 1, 1, 1)", "Trilinear")(lambda c, a, b, d, u, v, w: (lambda A, B, C: (lambda k: _pt((k[0] * A + k[1] * B + k[2] * C) / sum(k)))(
    [c.n(u) * np.linalg.norm(B - C), c.n(v) * np.linalg.norm(C - A), c.n(w) * np.linalg.norm(A - B)]))(*(np.array(c.p(p)) for p in (a, b, d))))


def _centroide(v):
    a = _area_pol(v)
    s = [(p[0] * q[1] - q[0] * p[1], p, q) for p, q in zip(v, [*v[1:], v[0]])]
    return (sum((p[0] + q[0]) * k for k, p, q in s) / (6 * a), sum((p[1] + q[1]) * k for k, p, q in s) / (6 * a))


# --- transformaciones ---------------------------------------------------------------------------------------------
def _transforma(c, o, M, b):
    """Aplica x → Mx + b a cualquier cosa: un punto, una lista o una figura."""
    M, b = np.array(M, float), np.array(b, float)
    f = lambda p: tuple(float(q) for q in M @ np.array(p[:2]) + b)
    if isinstance(o, list):
        return [_transforma(c, q, M, b) for q in o]
    if isinstance(o, tuple) and not any(T in q.free_symbols for q in o):
        return _pt(f(c.p(o)))
    o = figura(c, o)
    d = o.datos
    if o.clase in ("recta", "segmento", "semirrecta"):
        return Objeto(o.clase, datos={**d, "p": f(d["p"]), "d": tuple(float(q) for q in M @ np.array(d["d"]))})
    if o.clase == "vector":
        w = tuple(float(q) for q in M @ np.array(c.p(o)))
        return Objeto("vector", datos={"p": d["p"], "q": tuple(p + q for p, q in zip(d["p"], w))})
    if o.clase in ("poligono", "poligonal"):
        return Objeto(o.clase, datos={"v": [f(p) for p in d["v"]]})
    if o.clase == "arco":
        k, det = math.sqrt(abs(np.linalg.det(M))), np.linalg.det(M)
        ang = lambda a: (lambda q: math.atan2(q[1], q[0]))(M @ np.array([math.cos(a), math.sin(a)]))
        return arco(f(d["c"]), d["r"] * k, *((ang(d["a0"]), ang(d["a1"])) if det > 0 else (ang(d["a1"]), ang(d["a0"]))), d["sector"])
    if o.clase in ("circulo", "conica"):
        N = np.eye(3)
        N[:2, :2], N[:2, 2] = M, b
        I = np.linalg.inv(N)
        Q = I.T @ _polar_mat(o) @ I
        return conica(Q[0, 0], 2 * Q[0, 1], Q[1, 1], 2 * Q[0, 2], 2 * Q[1, 2], Q[2, 2])
    I = np.linalg.inv(M)
    u, v = (sum((_F(I[i, j]) * (w - _F(b[j])) for j, w in enumerate((X, Y))), sp.Integer(0)) for i in (0, 1))
    if o.clase in ("funcion", "implicita"):
        e = (Y - o.expr if o.clase == "funcion" else o.expr).subs({X: u, Y: v}, simultaneous=True)
        if o.clase == "funcion" and abs(I[0, 1]) < 1e-15:       # sigue siendo función de x
            return sp.expand(sp.solve(e, Y)[0])
        return Objeto("implicita", expr=e)
    if o.clase == "parametrica":
        return Objeto("parametrica", expr=tuple(sum((_F(M[i, j]) * o.expr[j] for j in (0, 1)), _F(b[i])) for i in (0, 1)), datos=d)
    raise ErrorHoja("Esa figura no se puede transformar")


_giro = lambda w: [[math.cos(w), -math.sin(w)], [math.sin(w), math.cos(w)]]


@orden("Rota(A, pi/2, B)", "Rotate")
def _rota(c, o, w, p=None):
    w = c.n(w)
    if isinstance(o, tuple) and len(o) == 3 or isinstance(o, Objeto) and o.clase in ("solido", "superficie"):
        return _rota3(c, o, w, p)
    q = np.array(c.p(p)[:2]) if p is not None else np.zeros(2)
    M = np.array(_giro(w))
    return _transforma(c, o, M, q - M @ q)


@orden("Traslada(A, Vector(B, C))", "Translate")
def _traslada(c, o, v):
    d = c.p(v)
    if isinstance(o, tuple) and len(o) == 3:
        return tuple(p + _F(q) for p, q in zip(o, (*d, 0.0)))
    if isinstance(o, Objeto) and o.clase == "vector":
        return Objeto("vector", datos={"p": d, "q": tuple(p + q for p, q in zip(d, c.p(o)))})
    return _transforma(c, o, np.eye(2), d[:2])


@orden("Refleja(A, Recta(B, C))", "Mirror", "Reflect")
def _refleja(c, o, e):
    if isinstance(e, tuple):
        return _transforma(c, o, -np.eye(2), 2 * np.array(c.p(e)))
    e = figura(c, e)
    if e.clase == "circulo":                                  # inversión en una circunferencia
        (h, k), r, p = e.datos["c"], e.datos["r"], c.p(o)
        q = r * r / ((p[0] - h) ** 2 + (p[1] - k) ** 2)
        return _pt((h + q * (p[0] - h), k + q * (p[1] - k)))
    w = 2 * math.atan2(e.datos["d"][1], e.datos["d"][0])
    M = np.array([[math.cos(w), math.sin(w)], [math.sin(w), -math.cos(w)]])
    p = np.array(e.datos["p"])
    return _transforma(c, o, M, p - M @ p)


@orden("Homotecia(A, 2, B)", "Dilate", "Enlarge")
def _homotecia(c, o, k, p=None):
    q = np.array(c.p(p)[:2]) if p is not None else np.zeros(2)
    return _transforma(c, o, c.n(k) * np.eye(2), (1 - c.n(k)) * q)


def _segun_recta(c, o, r, k, cizalla):
    d = figura(c, r).datos
    w, p = math.atan2(d["d"][1], d["d"][0]), np.array(d["p"])
    G = np.array(_giro(w))
    M = G @ (np.array([[1, k], [0, 1]]) if cizalla else np.diag([1, k])) @ G.T
    return _transforma(c, o, M, p - M @ p)


orden("Inclina(A, EjeX, 2)", "Shear", "Desliza")(lambda c, o, r, k: _segun_recta(c, o, r, c.n(k), True))
orden("Estira(A, EjeX, 2)", "Stretch")(lambda c, o, r, k: _segun_recta(c, o, r, c.n(k), False))


@orden("AplicaMatriz({{0, -1}, {1, 0}}, A)", "ApplyMatrix")
def _aplica(c, m, o):
    M = np.array(a_matriz(m).evalf().tolist(), float)
    return _transforma(c, o, M[:2, :2], M[:2, 2] if M.shape == (3, 3) else (0, 0))


# --- relaciones: comprobaciones con números, sobre lo dibujado -----------------------------------------------------
def _cerca(v, escala=1.0):
    return abs(v) < 1e-8 * max(1, abs(escala))


_dir = lambda c, o: (lambda d: (d[0] / _norma(d), d[1] / _norma(d)))(c.p(o) if isinstance(o, Objeto) and o.clase == "vector" else figura(c, o).datos["d"])
orden("EstánAlineados(A, B, C)", "AreCollinear")(lambda c, a, b, d: _cerca(_area_pol([c.p(p) for p in (a, b, d)])))
orden("SonConcurrentes(Recta(A, B), Recta(B, C), Recta(A, C))", "AreConcurrent")(lambda c, a, b, d: any(_cerca(implicito(c, figura(c, d))(*p)) for p in cortes(c, figura(c, a), figura(c, b))))
orden("SonCocíclicos((1, 0), (0, 1), (-1, 0), (0, -1))", "AreConcyclic")(lambda c, a, b, d, e: (lambda k: _cerca(math.dist(k["c"], c.p(e)) - k["r"], k["r"]))(_circunferencia(c, a, b, d).datos))
orden("SonParalelas(Recta(A, B), Recta(B, C))", "AreParallel")(lambda c, a, b: (lambda u, v: _cerca(u[0] * v[1] - u[1] * v[0]))(_dir(c, a), _dir(c, b)))
orden("SonPerpendiculares(Recta(A, B), Recta(B, C))", "ArePerpendicular")(lambda c, a, b: (lambda u, v: _cerca(u[0] * v[0] + u[1] * v[1]))(_dir(c, a), _dir(c, b)))
orden("SonIguales(A, B)", "AreEqual")(lambda c, a, b: c.iguales(a, b))
orden("SonCongruentes(Segmento(A, B), Segmento(B, C))", "AreCongruent")(lambda c, a, b: _cerca(c.n(a) - c.n(b), c.n(a)) and a.clase == b.clase)
orden("EsTangente(EjeX, x^2)", "IsTangent")(lambda c, r, o: _es_tangente(c, figura(c, r), figura(c, o)))


def _es_tangente(c, r, o):
    if o.clase == "circulo":
        return _cerca(abs(implicito(c, r)(*o.datos["c"])) - o.datos["r"], o.datos["r"])
    return any(abs(sum(a * b for a, b in zip(_dir(c, _tangente(c, _pt(p), o)), (-r.datos["d"][1] / _norma(r.datos["d"]), r.datos["d"][0] / _norma(r.datos["d"]))))) < 1e-5 for p in cortes(c, r, o)) if o.clase != "funcion" else \
        any(abs(float(sp.diff(o.expr, X).subs(X, p[0])) - r.datos["d"][1] / r.datos["d"][0]) < 1e-5 and _cerca(implicito(c, r)(p[0], float(o.expr.subs(X, p[0])))) for p in
            [(q, 0) for q in num.ceros(sp.diff(o.expr, X) - _F(r.datos["d"][1] / r.datos["d"][0]), -50, 50)])


@orden("EstáEnRegión((1, 1), Polígono(A, B, C))", "IsInRegion")
def _en_region(c, p, o):
    x, y = c.p(p)
    o = o if isinstance(o, Objeto) and o.clase == "poligono" else figura(c, o)
    if o.clase == "poligono":
        v = o.datos["v"]
        return sum((a[1] > y) != (b[1] > y) and x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0] for a, b in zip(v, [*v[1:], v[0]])) % 2 == 1
    return implicito(c, o)(x, y) <= 1e-9


@orden("Relación(Recta(A, B), Recta(B, C))", "Relation")
def _relacion(c, a, b):
    r = []
    prueba = lambda t, f: r.append(t) if _intenta(f) else None
    lineal = all(isinstance(q, Objeto) and q.clase in ("recta", "segmento", "semirrecta", "vector") for q in (a, b))
    prueba("son iguales", lambda: c.iguales(a, b))
    if lineal:
        prueba("son paralelas", lambda: _cerca(_dir(c, a)[0] * _dir(c, b)[1] - _dir(c, a)[1] * _dir(c, b)[0]))
        prueba("son perpendiculares", lambda: _cerca(_dir(c, a)[0] * _dir(c, b)[0] + _dir(c, a)[1] * _dir(c, b)[1]))
        prueba("miden lo mismo", lambda: a.clase == b.clase == "segmento" and _cerca(c.n(a) - c.n(b)))
    elif isinstance(a, tuple) != isinstance(b, tuple):
        p, o = (a, b) if isinstance(a, tuple) else (b, a)
        r.append("el punto está sobre la figura" if _intenta(lambda: _cerca(implicito(c, figura(c, o))(*c.p(p)), 10) and _dentro(figura(c, o), c.p(p))) else "el punto no está sobre la figura")
    if not isinstance(a, tuple) and not isinstance(b, tuple):
        n = len(_intenta(lambda: cortes(c, figura(c, a), figura(c, b))) or [])
        r.append("se cortan en un punto" if n == 1 else f"se cortan en {n} puntos" if n else "no se cortan")
    return "; ".join(r) + " (comprobado con números)"


def _intenta(f):
    try:
        return f()
    except (ErrorHoja, ValueError, TypeError, AttributeError, KeyError, ZeroDivisionError):
        return None


@orden("Demuestra(SonParalelas(Recta(A, B), Recta(B, C)))", "Prove", "DemuestraDetalles", "ProveDetails", arbol=True)
def _demuestra(c, n, *_):
    """Mueve al azar los puntos libres y mira si la relación se mantiene: una comprobación, no una demostración."""
    if not c.cierto(c.ver(n)):
        return "falso: no se cumple ni en la posición actual"
    if c.hoja is None:
        return "se cumple en la posición actual"
    falla = c.hoja.sacudir(n)
    return "falso en general: solo se cumple en algunas posiciones" if falla else "cierto en las 25 posiciones probadas (comprobación numérica, no una demostración)"


@orden("LugarGeométrico(P, a)", "Locus", "EcuaciónLugar", "LocusEquation", "Envolvente", "Envelope", arbol=True)
def _lugar(c, p, a):
    """La curva que recorre un punto cuando un parámetro (o la u de PuntoEn) va de un extremo a otro de su rango."""
    ps, k = getattr(p, "id", None), getattr(a, "id", None)
    if c.hoja is None or not k or not ps:
        raise ErrorHoja("LugarGeométrico se usa así: LugarGeométrico(P, a)")
    return Objeto("poligonal", datos={"v": c.hoja.recorrer(ps, k)})


# --- curvas y regiones --------------------------------------------------------------------------------------------
@orden("Curva(cos(t), sin(2t), t, 0, 2pi)", "CurveCartesian", "Curve", "ParametricCurve", arbol=True)
def _curva(c, *n):
    k = _nombres(n[-3])[0]
    c2 = c.con(**{k: T})
    es = tuple(c2.expr(q) for q in n[:-3])
    d = {"t0": c.n(c.expr(n[-2])), "t1": c.n(c.expr(n[-1]))}
    return Objeto("parametrica" if len(es) == 2 else "parametrica3", expr=es, datos=d)


orden("CurvaImplícita(x^2 + y^2 - 1)", "ImplicitCurve")(lambda c, e: Objeto("implicita", expr=e.lhs - e.rhs if isinstance(e, sp.Eq) else e))
orden("CampoDirecciones(y - x)", "SlopeField")(lambda c, e, *_: Objeto("campo", expr=e))
orden("MapaDensidad(sin(x) cos(y))", "DensityPlot")(lambda c, e, *_: Objeto("densidad", expr=e))
orden("Función(x^2, 0, 2)", "Function")(lambda c, f, a=None, b=None: f if a is None else sp.Piecewise((f, sp.And(X >= a, X <= b)), (sp.nan, True)))
orden("GráficaAnimada(x^2)", "SlowPlot")(lambda c, f, *_: f)


# --- gráficos estadísticos ----------------------------------------------------------------------------------------
def _barras(xs, hs, ancho):
    return Objeto("rectangulos", expr=_F(sum(h * a for h, a in zip(hs, ancho))), datos={"cajas": [(x - a / 2, x + a / 2, h) for x, h, a in zip(xs, hs, ancho)]})


@orden("Histograma({0, 1, 2, 3}, {1, 1, 2, 2, 2, 3})", "Histogram", "HistogramaDerecha", "HistogramRight")
def _histograma(c, cortes_, datos, *_):
    k = _nums(c, cortes_)
    h = _nums(c, datos)
    if len(h) != len(k) - 1:                                  # datos sin contar: frecuencias por clase
        h = [sum(a <= q < b or (b == k[-1] and q == b) for q in h) for a, b in zip(k, k[1:])]
    return Objeto("rectangulos", expr=_F(sum(q * (b - a) for q, a, b in zip(h, k, k[1:]))), datos={"cajas": [(a, b, float(q)) for q, a, b in zip(h, k, k[1:])]})


@orden("Barras({1, 2, 3}, {4, 2, 5})", "BarChart")
def _barras_de(c, x, h=None, ancho=None):
    x = _nums(c, x)
    if h is None or not isinstance(h, list):
        u = sorted(set(x))
        x, h = u, [float(x.count(q)) for q in u]
    else:
        h = _nums(c, h)
    paso = min([b - a for a, b in zip(sorted(x), sorted(x)[1:])] or [1.0])
    return _barras(x, h, [c.n(ancho) if ancho is not None else 0.8 * paso] * len(x))


orden("GráficoBastones({1, 2, 3}, {4, 2, 5})", "StickGraph")(lambda c, x, h, *_: Objeto("tramos", datos={"tramos": [[(a, 0.0), (a, b)] for a, b in zip(_nums(c, x), _nums(c, h))], "puntos": list(zip(_nums(c, x), _nums(c, h)))}))
orden("GráficoEscalonado({1, 2, 3}, {4, 2, 5})", "StepGraph")(lambda c, x, h, *_: Objeto("poligonal", datos={"v": [q for a, b, k in zip(_nums(c, x), [*_nums(c, x)[1:], _nums(c, x)[-1]], _nums(c, h)) for q in ((a, k), (b, k))]}))
orden("GráficoPoligonal({1, 2, 3}, {4, 2, 5})", "LineGraph")(lambda c, x, h: Objeto("poligonal", datos={"v": list(zip(_nums(c, x), _nums(c, h)))}))


@orden("PolígonoFrecuencias({0, 1, 2, 3}, {1, 1, 2, 2, 2, 3})", "FrequencyPolygon")
def _poligono_frec(c, k, d):
    cajas = _histograma(c, k, d).datos["cajas"]
    m = [((a + b) / 2, h) for a, b, h in cajas]
    w = cajas[0][1] - cajas[0][0]
    return Objeto("poligonal", datos={"v": [(m[0][0] - w, 0.0), *m, (m[-1][0] + w, 0.0)]})


@orden("DiagramaCaja(1, 0.5, {1, 2, 3, 4, 9})", "BoxPlot")
def _caja(c, y, alto, *v):
    from sim_app.servicios.ordenes import _cuartil
    import statistics as st
    y, h = c.n(y), c.n(alto)
    if isinstance(v[0], list):
        x = _nums(c, v[0])
        a, q1, m, q3, b = min(x), _cuartil(x, 1), st.median(x), _cuartil(x, 3), max(x)
    else:
        a, q1, m, q3, b = map(c.n, v[:5])
    r = [[(a, y), (q1, y)], [(q3, y), (b, y)], [(m, y - h), (m, y + h)], [(a, y - h / 2), (a, y + h / 2)], [(b, y - h / 2), (b, y + h / 2)], [(q1, y - h), (q3, y - h), (q3, y + h), (q1, y + h), (q1, y - h)]]
    return Objeto("tramos", datos={"tramos": r, "puntos": [], "relleno": r[-1]})


@orden("GráficoPuntos({1, 1, 2, 3, 3, 3})", "DotPlot")
def _puntos_ap(c, v, *_):
    n, r = {}, []
    for q in sorted(_nums(c, v)):
        n[q] = n.get(q, 0) + 1
        r.append(_pt((q, n[q])))
    return r


@orden("GráficoQQ({1, 2, 3, 5})", "NormalQuantilePlot")
def _qq(c, v):
    from sim_app.servicios import probabilidad as prob
    x = sorted(_nums(c, v))
    return [_pt((q, prob.cuantil("normal", (i + 0.5) / len(x), [0, 1]))) for i, q in enumerate(x)]


@orden("GráficoCircular({3, 2, 5}, (0, 0), 2)", "PieChart")
def _circular(c, v, ce=None, r=None):
    x, t, salida = _nums(c, v), math.pi / 2, []
    for q in x:
        w = TAU * q / sum(x)
        salida.append(arco(c.p(ce) if ce is not None else (0, 0), c.n(r) if r is not None else 2.0, t - w, t, True))
        t -= w
    return salida


# --- grafos sobre puntos ------------------------------------------------------------------------------------------
def _ps(c, v):
    return list(dict.fromkeys(tuple(c.p(p)[:2]) for p in v))


@orden("EnvolventeConvexa({A, B, C, (2, 2)})", "ConvexHull", "Net", "Casco")
def _casco(c, v, *_):
    ps = sorted(_ps(c, v))
    cruz = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def media(q):
        r = []
        for p in q:
            while len(r) > 1 and cruz(r[-2], r[-1], p) <= 0:
                r.pop()
            r.append(p)
        return r[:-1]
    return Objeto("poligono", datos={"v": media(ps) + media(ps[::-1])})


def _delaunay(ps):
    """Los triángulos de Delaunay (Bowyer-Watson): índices de tres puntos."""
    x, y = [p[0] for p in ps], [p[1] for p in ps]
    m, R = ((min(x) + max(x)) / 2, (min(y) + max(y)) / 2), 1000 * max(max(x) - min(x), max(y) - min(y), 1e-9)
    q = [*ps, (m[0] - R, m[1] - R), (m[0] + R, m[1] - R), (m[0], m[1] + R)]
    n = len(ps)

    def circ(t):
        (ax, ay), (bx, by), (cx, cy) = (q[i] for i in t)
        d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
        if abs(d) < 1e-14:
            return (0, 0), INF
        u = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
        w = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
        return (u, w), math.dist((u, w), (ax, ay))
    ts = {(n, n + 1, n + 2): circ((n, n + 1, n + 2))}
    for i in range(n):
        malos = [t for t, (o, r) in ts.items() if math.dist(o, q[i]) < r * (1 - 1e-12)]
        bordes = {}
        for t in malos:
            for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                bordes[tuple(sorted(e))] = bordes.get(tuple(sorted(e)), 0) + 1
            ts.pop(t)
        for e, k in bordes.items():
            if k == 1:
                ts[(*e, i)] = circ((*e, i))
    return ts, n


def _aristas(c, v, cuales):
    ps = _ps(c, v)
    if len(ps) < 2 or len(ps) > 400:
        raise ErrorHoja("Hacen falta de 2 a 400 puntos distintos")
    return Objeto("tramos", datos={"tramos": cuales(ps), "puntos": []})


orden("Delaunay({A, B, C, (2, 2)})", "DelauneyTriangulation", "DelaunayTriangulation")(lambda c, v: _aristas(c, v, lambda ps: (lambda ts, n: [[ps[a], ps[b]] for a, b in {tuple(sorted(e)) for t in ts for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])) if max(e) < n}])(*_delaunay(ps))))


@orden("Voronoi({A, B, C, (2, 2)})")
def _voronoi(c, v):
    def f(ps):
        ts, _n = _delaunay(ps)
        por = {}
        for t, (o, r) in ts.items():
            if r < INF:
                for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
                    por.setdefault(tuple(sorted(e)), []).append(o)
        return [q for q in por.values() if len(q) == 2]
    return _aristas(c, v, f)


@orden("ÁrbolRecubridorMínimo({A, B, C, (2, 2)})", "MinimumSpanningTree")
def _arbol(c, v):
    def f(ps):
        dentro, r = {0}, []
        while len(dentro) < len(ps):
            i, j = min(((a, b) for a in dentro for b in range(len(ps)) if b not in dentro), key=lambda e: math.dist(ps[e[0]], ps[e[1]]))
            dentro.add(j)
            r.append([ps[i], ps[j]])
        return r
    return _aristas(c, v, f)


@orden("Viajante({A, B, C, (2, 2)})", "TravelingSalesman")
def _viajante(c, v):
    ps = _ps(c, v)
    ruta, resto = [ps[0]], ps[1:]
    while resto:
        q = min(resto, key=lambda p: math.dist(p, ruta[-1]))
        resto.remove(q)
        ruta.append(q)
    mejora = len(ruta) < 250
    while mejora:                                             # 2-opt: se deshacen los cruces
        mejora = False
        for i in range(1, len(ruta) - 1):
            for j in range(i + 1, len(ruta)):
                a, b, p, q = ruta[i - 1], ruta[i], ruta[j], ruta[(j + 1) % len(ruta)]
                if math.dist(a, p) + math.dist(b, q) < math.dist(a, b) + math.dist(p, q) - 1e-12:
                    ruta[i:j + 1] = ruta[i:j + 1][::-1]
                    mejora = True
    return Objeto("poligonal", expr=_F(sum(math.dist(a, b) for a, b in zip(ruta, [*ruta[1:], ruta[0]]))), datos={"v": [*ruta, ruta[0]]})


# --- tres dimensiones ---------------------------------------------------------------------------------------------
def _base(n):
    """Dos vectores unitarios perpendiculares a n (y entre sí)."""
    n = np.array(n, float) / _norma(n)
    u = np.cross(n, [0, 0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0, 0])
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def _p3(c, v):
    p = c.p(v)
    return (*p, 0.0)[:3]


def _newell(ps):
    return np.sum([np.cross(a, b) for a, b in zip(ps, [*ps[1:], ps[0]])], axis=0)


def plano3(n, k) -> Objeto:
    if _norma(n) < 1e-12:
        raise ErrorHoja("Los tres puntos están alineados")
    return Objeto("plano", datos={"n": tuple(map(float, n)), "k": float(k)})


@orden("Plano((1, 0, 0), (0, 1, 0), (0, 0, 1))", "Plane")
def _plano(c, *v):
    if len(v) == 1:
        o = v[0]
        if isinstance(o, sp.Eq) or isinstance(o, sp.Expr):
            return _de_ecuacion3(c, o)
        a, b, d = o.datos["caras"][0][:3] if "caras" in o.datos else [(*p, 0.0) for p in o.datos["v"][:3]]
    elif len(v) == 2 and isinstance(v[1], Objeto) and v[1].clase == "plano":
        n = v[1].datos["n"]
        return plano3(n, sum(p * q for p, q in zip(n, _p3(c, v[0]))))
    else:
        a, b, d = (_p3(c, p) for p in v)
    n = np.cross(_resta(b, a), _resta(d, a))
    return plano3(n, float(n @ np.array(a)))


@orden("PlanoPerpendicular((1, 0, 0), Vector((0, 0, 0), (0, 0, 1)))", "OrthogonalPlane", "PerpendicularPlane")
def _plano_perp(c, p, v):
    n = (*c.p(v), 0.0)[:3] if isinstance(v, tuple) or v.clase == "vector" else (*v.datos["d"], 0.0)[:3]
    return plano3(n, sum(a * b for a, b in zip(n, _p3(c, p))))


orden("PlanoBisector((0, 0, 0), (0, 0, 2))", "PlaneBisector")(lambda c, a, b: (lambda p, q: plano3(_resta(q, p), sum((y - x) * (x + y) / 2 for x, y in zip(p, q))))(_p3(c, a), _p3(c, b)))


def _de_ecuacion3(c, e):
    """Una ecuación en x, y, z: un plano si es de primer grado; si no, una superficie implícita."""
    F = c.fijo(e.lhs - e.rhs if isinstance(e, sp.Eq) else e)
    if F.is_polynomial(X, Y, Z) and sp.Poly(F, X, Y, Z).total_degree() == 1:
        n = [float(sp.diff(F, v)) for v in (X, Y, Z)]
        return plano3(n, -float(F.subs({X: 0, Y: 0, Z: 0})))
    return Objeto("implicita3", expr=F)


@orden("Superficie(u cos(v), u sin(v), u, u, 0, 1, v, 0, 2pi)", "Surface", arbol=True)
def _superficie(c, *n):
    if len(n) in (2, 3) and not (len(n) == 3 and isinstance(n[2], ast.Name)):           # Superficie(f, ángulo): f gira en torno al eje x
        f, w = c.ver(n[0]), c.n(c.ver(n[1]))
        v = c.hoja.vista if c.hoja else (-5, 5)
        f = f if isinstance(f, sp.Expr) else f.expr
        return Objeto("superficie", expr=(X, f * sp.cos(Y), f * sp.sin(Y)), datos={"u": (max(v[0], -10.0), min(v[1], 10.0)), "v": (0.0, w)})
    a, b = _nombres(n[3])[0], _nombres(n[6])[0]
    c2 = c.con(**{a: X, b: Y})
    lim = [c.n(c.expr(n[i])) for i in (4, 5, 7, 8)]
    return Objeto("superficie", expr=tuple(c2.expr(q) for q in n[:3]), datos={"u": (lim[0], lim[1]), "v": (lim[2], lim[3])})


@orden("Esfera((0, 0, 0), 2)", "Sphere")
def _esfera(c, a, r):
    p = _p3(c, a)
    return Objeto("esfera", datos={"c": p, "r": math.dist(p, _p3(c, r)) if isinstance(r, tuple) else c.n(r)})


def _solido(caras, volumen):
    return Objeto("solido", datos={"caras": [[tuple(map(float, p)) for p in f] for f in caras], "volumen": float(volumen)})


def _redondo(c, a, b, r, cono, tapa=True):
    p, q, r, n = np.array(_p3(c, a)), np.array(_p3(c, b)), c.n(r), 40
    u, w = _base(q - p)
    aro = lambda o: [o + r * (u * math.cos(TAU * i / n) + w * math.sin(TAU * i / n)) for i in range(n)]
    A, h = aro(p), float(np.linalg.norm(q - p))
    if cono:
        s = _solido([A, *[[A[i], A[(i + 1) % n], q] for i in range(n)]], math.pi * r * r * h / 3)
    else:
        B = aro(q)
        s = _solido([A, B, *[[A[i], A[(i + 1) % n], B[(i + 1) % n], B[i]] for i in range(n)]], math.pi * r * r * h)
    s.datos.update(redondo=True, altura=h)
    return s


orden("Cono((0, 0, 0), (0, 0, 3), 1)", "Cone")(lambda c, a, b, r: _redondo(c, a, b, r, True))
orden("Cilindro((0, 0, 0), (0, 0, 3), 1)", "Cylinder")(lambda c, a, b, r: _redondo(c, a, b, r, False))
orden("ConoInfinito((0, 0, 0), (0, 0, 1), pi/6)", "ConeInfinite", "InfiniteCone")(lambda c, a, b, w: (lambda p, q: _redondo(c, _pt(p + 8 * q), a, _F(8 * np.linalg.norm(q) * math.tan(c.n(w))), True))(np.array(_p3(c, a)), np.array(_p3(c, b)) - np.array(_p3(c, a))))
orden("CilindroInfinito((0, 0, 0), (0, 0, 1), 1)", "CylinderInfinite", "InfiniteCylinder")(lambda c, a, b, r: (lambda p, q: _redondo(c, _pt(p - 8 * q), _pt(p + 8 * q), r, False))(np.array(_p3(c, a)), np.array(_p3(c, b)) - np.array(_p3(c, a))))


def _vertices3(c, v):
    if isinstance(v, Objeto):
        return [np.array((*p, 0.0)[:3], float) for p in (v.datos["v"] if "v" in v.datos else v.datos["caras"][0])]
    return [np.array(_p3(c, p)) for p in v]


@orden("Prisma(Polígono(A, B, C), 3)", "Prism")
def _prisma(c, base, *r):
    b = _vertices3(c, base if isinstance(base, Objeto) else [base, *r[:-1]])
    n = _newell(b)
    s = r[-1]
    d = np.array(_p3(c, s)) - b[0] if isinstance(s, tuple) else n / np.linalg.norm(n) * c.n(s)
    t = [p + d for p in b]
    return _solido([b, t, *[[b[i], b[(i + 1) % len(b)], t[(i + 1) % len(b)], t[i]] for i in range(len(b))]], abs(n @ d) / 2)


@orden("Pirámide(Polígono(A, B, C), 3)", "Pyramid")
def _piramide(c, base, *r):
    b = _vertices3(c, base if isinstance(base, Objeto) else [base, *r[:-1]])
    n, s = _newell(b), r[-1]
    v = np.array(_p3(c, s)) if isinstance(s, tuple) else np.mean(b, axis=0) + n / np.linalg.norm(n) * c.n(s)
    return _solido([b, *[[b[i], b[(i + 1) % len(b)], v] for i in range(len(b))]], abs(n @ (v - b[0])) / 6)


@lru_cache
def _caras(vertices):
    """(vértices, arista, normales, caras) de un poliedro regular; tarda, así que se calcula al pedirlo y una vez."""
    V = np.array(vertices, float)
    lado = min(np.linalg.norm(V[i] - V[j]) for i in range(len(V)) for j in range(i))
    normales, caras = [], []
    for i in range(len(V)):                                   # las caras: los planos que dejan todos los vértices a un lado
        for j in range(i + 1, len(V)):
            for k in range(j + 1, len(V)):
                n = np.cross(V[j] - V[i], V[k] - V[i])
                if np.linalg.norm(n) < 1e-9:
                    continue
                n /= np.linalg.norm(n)
                s = (V - V[i]) @ n
                n, s = (n, s) if s.max() < 1e-9 else (-n, -s)
                if s.max() < 1e-9 and not any(np.allclose(n, m) for m in normales):
                    f = [q for q in range(len(V)) if abs(s[q]) < 1e-9]
                    u, w = _base(n)
                    m = V[f].mean(axis=0)
                    f.sort(key=lambda q: math.atan2((V[q] - m) @ w, (V[q] - m) @ u))
                    normales.append(n)
                    caras.append(f)
    return V, lado, normales, caras


def _platonico(uso, vertices, *otros):
    """Un poliedro regular con arista AB, apoyado en el plano horizontal de A."""
    @orden(uso, *otros)
    def g(c, a, b, *_):
        V, lado, normales, caras = _caras(tuple(map(tuple, vertices)))
        p, q = np.array(_p3(c, a)), np.array(_p3(c, b))
        f, n = caras[0], normales[0]
        e = V[f[1]] - V[f[0]]
        B1 = np.column_stack([e / np.linalg.norm(e), np.cross(n, e / np.linalg.norm(e)), n])
        d = (q - p) / np.linalg.norm(q - p)
        z = np.array([0, 0, -1.0]) - np.array([0, 0, -1.0]) @ d * d
        z = z / np.linalg.norm(z) if np.linalg.norm(z) > 1e-9 else _base(d)[0]
        M = np.column_stack([d, np.cross(z, d), z]) @ B1.T * (np.linalg.norm(q - p) / lado)
        W = [(M @ (v - V[f[0]])) + p for v in V]
        fs = [[W[i] for i in k] for k in caras]
        o = np.mean(W, axis=0)
        return _solido(fs, sum(abs(_newell(k) @ (k[0] - o)) / 6 for k in fs))


_o = (1 + math.sqrt(5)) / 2
_platonico("Tetraedro((0, 0, 0), (2, 0, 0))", [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)], "Tetrahedron")
_platonico("Cubo((0, 0, 0), (2, 0, 0))", [(i, j, k) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], "Cube")
_platonico("Octaedro((0, 0, 0), (2, 0, 0))", [(s, 0, 0) for s in (1, -1)] + [(0, s, 0) for s in (1, -1)] + [(0, 0, s) for s in (1, -1)], "Octahedron")
_ico = [q for a in (1, -1) for b in (_o, -_o) for q in ((0, a, b), (a, b, 0), (b, 0, a))]
_platonico("Icosaedro((0, 0, 0), (2, 0, 0))", _ico, "Icosahedron")
_platonico("Dodecaedro((0, 0, 0), (1, 0, 0))", [(i, j, k) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)] + [q for a in (1 / _o, -1 / _o) for b in (_o, -_o) for q in ((0, a, b), (a, b, 0), (b, 0, a))], "Dodecahedron")


@orden("Volumen(Cubo((0, 0, 0), (2, 0, 0)))", "Volume")
def _volumen(c, o):
    if o.clase == "esfera":
        return _F(4 / 3 * math.pi * o.datos["r"] ** 3)
    return _F(o.datos["volumen"])


orden("Altura(Cono((0, 0, 0), (0, 0, 3), 1))", "Height")(lambda c, o: _F(o.datos.get("altura") or 3 * o.datos["volumen"] / (np.linalg.norm(_newell(o.datos["caras"][0])) / 2) * (1 if len(o.datos["caras"][1]) == 3 else 1 / 3)))
orden("Tapa(Cono((0, 0, 0), (0, 0, 3), 1))", "Bottom", "Fondo", "Ends", "Extremos", "Top")(lambda c, o: _solido([o.datos["caras"][0]], 0))
orden("Desarrollo(Cubo((0, 0, 0), (2, 0, 0)), 1)", "NetOf")(lambda c, o, *_: _desarrollo(o))


def _desarrollo(o):
    """Las caras de un poliedro abatidas sobre el plano de la primera, girando cada una en su arista común."""
    fs = [[np.array(p) for p in f] for f in o.datos["caras"]]
    clave = lambda p: tuple(np.round(p, 6))
    puestas, cola = {0: (np.eye(3), np.zeros(3))}, [0]
    while cola:
        i = cola.pop(0)
        ei = {frozenset((clave(a), clave(b))): (a, b) for a, b in zip(fs[i], [*fs[i][1:], fs[i][0]])}
        for j in range(len(fs)):
            if j in puestas:
                continue
            for a, b in zip(fs[j], [*fs[j][1:], fs[j][0]]):
                if frozenset((clave(a), clave(b))) in ei:
                    d = (b - a) / np.linalg.norm(b - a)
                    n1, n2 = (_newell(fs[k]) / np.linalg.norm(_newell(fs[k])) for k in (i, j))
                    ce = [np.mean(fs[k], axis=0) - a for k in (i, j)]
                    ce = [v - v @ d * d for v in ce]
                    ce = [v / np.linalg.norm(v) for v in ce]
                    destino = -ce[0]                           # la cara queda al otro lado de la arista
                    m = np.cross(d, ce[1])
                    m2 = np.cross(d, destino)
                    R = np.outer(d, d) + np.outer(destino, ce[1]) + np.outer(m2, m)
                    M, t = puestas[i]
                    puestas[j] = (M @ R, M @ (a - R @ a) + t)
                    cola.append(j)
                    break
    return _solido([[puestas[i][0] @ p + puestas[i][1] for p in f] for i, f in enumerate(fs) if i in puestas], 0)


def _rota3(c, o, w, eje):
    d = np.array(eje.datos["d"] if isinstance(eje, Objeto) else (0, 0, 1.0), float)
    p = np.array(eje.datos["p"] if isinstance(eje, Objeto) else _p3(c, eje) if eje is not None else (0, 0, 0), float)
    d /= np.linalg.norm(d)
    K = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]])
    R = np.eye(3) + math.sin(w) * K + (1 - math.cos(w)) * K @ K
    f = lambda q: R @ (np.array(q, float) - p) + p
    return _pt(f(c.p(o))) if isinstance(o, tuple) else Objeto("solido", datos={**o.datos, "caras": [[tuple(f(q)) for q in k] for k in o.datos["caras"]]})


def _corte3(c, a, b):
    """Recta y plano, dos planos, recta o plano y esfera."""
    if a.clase == "plano" and b.clase == "plano":
        n, m = np.array(a.datos["n"]), np.array(b.datos["n"])
        d = np.cross(n, m)
        if np.linalg.norm(d) < 1e-12:
            raise ErrorHoja("Los planos son paralelos")
        return Objeto("recta3", datos={"p": tuple(np.linalg.solve(np.array([n, m, d]), [a.datos["k"], b.datos["k"], 0])), "d": tuple(d)})
    if b.clase in ("recta3", "recta", "segmento", "trazo3"):
        a, b = b, a
    if a.clase in ("recta3", "recta", "segmento", "trazo3"):
        p, d = (np.array(a.datos["v"][0]), np.subtract(a.datos["v"][1], a.datos["v"][0])) if a.clase == "trazo3" else (np.array((*a.datos["p"], 0.0)[:3]), np.array((*a.datos["d"], 0.0)[:3]))
        if b.clase == "plano":
            q = float(np.array(b.datos["n"]) @ d)
            if abs(q) < 1e-12:
                raise ErrorHoja("La recta es paralela al plano")
            return _pt(p + d * (b.datos["k"] - np.array(b.datos["n"]) @ p) / q)
        if b.clase == "esfera":
            o = p - np.array(b.datos["c"])
            A, B, C = d @ d, 2 * o @ d, o @ o - b.datos["r"] ** 2
            D = B * B - 4 * A * C
            if D < 0:
                raise ErrorHoja("La recta no toca la esfera")
            return [_pt(p + d * (-B + s * math.sqrt(D)) / (2 * A)) for s in (-1, 1)]
    pl, e = (a, b) if a.clase == "plano" else (b, a)
    if pl.clase == "plano" and e.clase == "esfera":
        n = np.array(pl.datos["n"]) / _norma(pl.datos["n"])
        h = pl.datos["k"] / _norma(pl.datos["n"]) - n @ np.array(e.datos["c"])
        if abs(h) >= e.datos["r"]:
            raise ErrorHoja("El plano no corta la esfera")
        return _circunferencia(c, _pt(np.array(e.datos["c"]) + h * n), _F(math.sqrt(e.datos["r"] ** 2 - h * h)), _pt(n))
    raise ErrorHoja("Ese corte en el espacio no está previsto")


@orden("IntersecaRecorridos(z = 0, x^2 + y^2 - 4)", "IntersectPath", "IntersectRegion")
def _interseca_plano(c, a, b):
    """La curva en que un plano corta la superficie z = f(x, y); si el plano es z = 0, es la curva f(x, y) = 0."""
    pl, f = (a, b) if (isinstance(a, Objeto) and a.clase == "plano") or isinstance(a, sp.Eq) else (b, a)
    pl = _de_ecuacion3(c, pl) if isinstance(pl, sp.Eq) else pl
    f = f.expr if isinstance(f, Objeto) else f
    n, k = pl.datos["n"], pl.datos["k"]
    e = f if n[0] == n[1] == k == 0 else _F(n[0]) * X + _F(n[1]) * Y + _F(n[2]) * f - _F(k)
    return Objeto("implicita", expr=e, datos={"sobre": f})


# --- lo que se ve o se pulsa ---------------------------------------------------------------------------------------
orden("Texto(\"hola\", A)", "Text")(lambda c, t, p=None, *_: Objeto("texto", expr=c.escribir(t), datos={"en": c.p(p) if p is not None else None}))
orden("Rótulo(\"hola\", A)", "TextoVertical", "VerticalText", "RotaTexto", "RotateText")(lambda c, t, p=None, *_: Objeto("texto", expr=c.escribir(t), datos={"en": c.p(p) if isinstance(p, tuple) else None}))
orden("Imagen(\"foto.png\", A, B)", "Image", "ToolImage", "ImagenHerramienta")(lambda c, r, a, b=None: Objeto("imagen", datos={"ruta": r, "a": c.p(a), "b": c.p(b) if b is not None else None}))
orden("Botón(\"Cero\", \"a = 0\")", "Button")(lambda c, t, g="": Objeto("boton", datos={"rotulo": t, "guion": g}))
orden("Casilla(true)", "Checkbox", "CasillaControl")(lambda c, v=True: Objeto("logico", expr=c.cierto(v), libre=True))

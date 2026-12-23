"""studio/sim_app/servicios/herramientas.py — medir sobre las curvas de un modelo tal como se dibujan: cruces, ceros, extremos, pendiente, área y tabla de valores (sin Qt).

Trabaja con las líneas de `simulacion.grafico` ({nombre, x, y}): son puntos calculados por el motor, así que todo se obtiene por interpolación
lineal entre ellos y lleva ese error; el equilibrio que declara el modelo sigue siendo el valor exacto. No toca el modelo ni sus verificaciones.
"""
from __future__ import annotations

import numpy as np


def _curva(linea: dict) -> tuple[np.ndarray, np.ndarray]:
    x, y = np.asarray(linea["x"], float), np.asarray(linea["y"], float)
    o = np.argsort(x, kind="stable")
    x, y = x[o], y[o]
    if len(x) < 2 or (np.diff(x) <= 0).any():
        raise ValueError(f"«{linea.get('nombre', '')}» no es una función del eje horizontal: esta medida no aplica")
    return x, y


def _ceros(x, y) -> list[float]:
    r = [float(a) for a, b in zip(x, y) if b == 0]
    r += [float(x[i] - y[i] * (x[i + 1] - x[i]) / (y[i + 1] - y[i])) for i in np.flatnonzero(y[:-1] * y[1:] < 0)]
    return sorted(r)


def cruces(a: dict, b: dict) -> list[dict]:
    xa, ya = _curva(a)
    xb, yb = _curva(b)
    lo, hi = max(xa[0], xb[0]), min(xa[-1], xb[-1])
    if lo >= hi:
        return []
    x = np.unique(np.concatenate([xa, xb]))
    x = x[(x >= lo) & (x <= hi)]
    return [{"x": r, "y": float(np.interp(r, xa, ya)), "que": "cruce"} for r in _ceros(x, np.interp(x, xa, ya) - np.interp(x, xb, yb))]


def ceros(a: dict) -> list[dict]:
    return [{"x": r, "y": 0.0, "que": "cero"} for r in _ceros(*_curva(a))]


def extremos(a: dict) -> list[dict]:
    """Los máximos y mínimos interiores y, aparte, el mayor y el menor valor si están en un borde."""
    x, y = _curva(a)
    d = np.sign(np.diff(y))
    salida, previo = [], 0.0
    for i, s in enumerate(d):
        if s and previo and s != previo:
            salida.append({"x": float(x[i]), "y": float(y[i]), "que": "máximo" if previo > 0 else "mínimo"})
        previo = s or previo
    for i, que in ((int(np.argmax(y)), "mayor valor (borde)"), (int(np.argmin(y)), "menor valor (borde)")):
        if i in (0, len(x) - 1) and np.ptp(y) > 0:
            salida.append({"x": float(x[i]), "y": float(y[i]), "que": que})
    return salida


def pendiente(a: dict, x0: float) -> dict:
    """El valor, la pendiente y la elasticidad en x0, y los extremos de la recta tangente."""
    x, y = _curva(a)
    if not x[0] <= x0 <= x[-1]:
        raise ValueError(f"El punto va entre {x[0]:.4g} y {x[-1]:.4g}")
    m, v = float(np.interp(x0, x, np.gradient(y, x))), float(np.interp(x0, x, y))
    return {"x": x0, "y": v, "pendiente": m, "elasticidad": m * x0 / v if v else None, "recta": {"x": [float(x[0]), float(x[-1])], "y": [v + m * (float(x[0]) - x0), v + m * (float(x[-1]) - x0)]}}


def area(a: dict, desde: float, hasta: float, otra: dict | None = None) -> dict:
    """El área bajo la curva (o entre dos) en el intervalo, con signo, por trapecios."""
    x, y = _curva(a)
    desde, hasta = max(min(desde, hasta), float(x[0])), min(max(desde, hasta), float(x[-1]))
    if otra is not None:
        xb, yb = _curva(otra)
        desde, hasta = max(desde, float(xb[0])), min(hasta, float(xb[-1]))
    if hasta <= desde:
        raise ValueError("El intervalo no toca las curvas")
    m = np.unique(np.concatenate([[desde, hasta], x[(x > desde) & (x < hasta)], xb[(xb > desde) & (xb < hasta)] if otra is not None else []]))
    d = np.interp(m, x, y) - (np.interp(m, xb, yb) if otra is not None else 0)
    return {"desde": desde, "hasta": hasta, "area": float(np.trapezoid(d, m))}


def tabla(lineas: list[dict], n: int = 21) -> dict:
    """{columnas, filas}: el valor de cada curva en n puntos regulares del eje común; vacío donde una curva no llega."""
    utiles = []
    for q in lineas:
        try:
            utiles.append((q.get("nombre") or "curva", *_curva(q)))
        except ValueError:
            continue
    if not utiles:
        raise ValueError("Ninguna curva de este gráfico es función del eje horizontal")
    xs = np.linspace(min(x[0] for _n, x, _y in utiles), max(x[-1] for _n, x, _y in utiles), max(2, int(n)))
    cols = [np.interp(xs, x, y, left=np.nan, right=np.nan) for _n, x, y in utiles]
    return {"columnas": ["x", *[u[0] for u in utiles]], "filas": [[float(v), *[None if np.isnan(c[i]) else float(c[i]) for c in cols]] for i, v in enumerate(xs)]}

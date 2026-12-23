"""studio/sim_app/servicios/probabilidad.py — la calculadora de probabilidad: densidad, acumulada, cuantil e intervalo de quince distribuciones.

Objetivo: responder «¿cuánto vale P(a ≤ X ≤ b)?» y «¿qué valor deja p a la izquierda?» viendo el área, como el cálculo de probabilidades de GeoGebra.
Método: densidades en forma cerrada; acumuladas por las funciones gamma y beta incompletas de mpmath; las discretas, por suma; el
  cuantil, por bisección de la acumulada.
Fundamento: conocimiento-general y doc-técnica (mpmath). Las pruebas comparan con SciPy cuando está instalado y con valores de tabla.
Alternativa: SciPy. Se descarta como requisito: el repo solo pide numpy y mpmath ya viene con SymPy.
Límite: las discretas suman término a término (parámetros enteros de hasta 100 000).
"""
from __future__ import annotations

import math

import mpmath as mp

INF = math.inf
_p = lambda nombre, valor, minimo=None, maximo=None, entero=False: {"nombre": nombre, "valor": valor, "min": minimo, "max": maximo, "entero": entero}
_bin = lambda n, k: math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _exp(v):
    return math.exp(v) if v < 700 else INF


def _beta_inc(a, b, x):
    return float(mp.betainc(a, b, 0, min(max(x, 0.0), 1.0), regularized=True))


def _gamma_inc(a, x):
    return float(mp.gammainc(a, 0, x, regularized=True)) if x > 0 else 0.0


def _binom(k, n, p):
    if not 0 <= k <= n:
        return 0.0
    if p in (0, 1):
        return float(k == n * p)
    return _exp(_bin(n, k) + k * math.log(p) + (n - k) * math.log1p(-p))


def _hiper(k, N, K, n):
    return _exp(_bin(K, k) + _bin(N - K, n - k) - _bin(N, n)) if max(0, n + K - N) <= k <= min(n, K) else 0.0


def _t_acumulada(x, v):
    if x * x < v:                                          # cerca de 0, por el centro: por la cola se pierden cifras
        return 0.5 + math.copysign(0.5 * _beta_inc(0.5, v / 2, x * x / (v + x * x)), x)
    c = 0.5 * _beta_inc(v / 2, 0.5, v / (v + x * x))
    return 1 - c if x > 0 else c


# id: (título, parámetros, discreta, soporte(θ), densidad(x, θ), acumulada(x, θ) o None si se suma, ventana(θ))
D = {
    "normal": ("Normal", [_p("μ", 0.0), _p("σ", 1.0, 0)], False, lambda m, s: (-INF, INF), lambda x, m, s: math.exp(-((x - m) / s) ** 2 / 2) / (s * math.sqrt(2 * math.pi)),
               lambda x, m, s: 0.5 * math.erfc(-(x - m) / (s * math.sqrt(2))), lambda m, s: (m - 4 * s, m + 4 * s)),
    "t": ("t de Student", [_p("gl", 10.0, 0)], False, lambda v: (-INF, INF), lambda x, v: math.exp(math.lgamma((v + 1) / 2) - math.lgamma(v / 2)) / math.sqrt(v * math.pi) * (1 + x * x / v) ** (-(v + 1) / 2),
          _t_acumulada, lambda v: (-5, 5)),
    "ji2": ("Ji cuadrado", [_p("gl", 5.0, 0)], False, lambda k: (0, INF), lambda x, k: 0.0 if x <= 0 else math.exp((k / 2 - 1) * math.log(x) - x / 2 - k / 2 * math.log(2) - math.lgamma(k / 2)),
            lambda x, k: _gamma_inc(k / 2, x / 2), lambda k: (0, k + 4 * math.sqrt(2 * k) + 4)),
    "f": ("F de Fisher", [_p("gl1", 3.0, 0), _p("gl2", 30.0, 0)], False, lambda a, b: (0, INF),
          lambda x, a, b: 0.0 if x <= 0 else math.exp(0.5 * (a * math.log(a * x) + b * math.log(b) - (a + b) * math.log(a * x + b)) - math.log(x) - (math.lgamma(a / 2) + math.lgamma(b / 2) - math.lgamma((a + b) / 2))),
          lambda x, a, b: _beta_inc(a / 2, b / 2, a * x / (a * x + b)) if x > 0 else 0.0, lambda a, b: (0, 6)),
    "exponencial": ("Exponencial", [_p("λ", 1.0, 0)], False, lambda r: (0, INF), lambda x, r: r * math.exp(-r * x) if x >= 0 else 0.0, lambda x, r: -math.expm1(-r * x) if x > 0 else 0.0, lambda r: (0, 6 / r)),
    "uniforme": ("Uniforme", [_p("a", 0.0), _p("b", 1.0)], False, lambda a, b: (a, b), lambda x, a, b: 1 / (b - a) if a <= x <= b else 0.0, lambda x, a, b: min(max((x - a) / (b - a), 0.0), 1.0),
                 lambda a, b: (a - 0.2 * (b - a), b + 0.2 * (b - a))),
    "gamma": ("Gamma", [_p("α", 2.0, 0), _p("β", 1.0, 0)], False, lambda a, b: (0, INF), lambda x, a, b: 0.0 if x <= 0 else math.exp((a - 1) * math.log(x) - x / b - math.lgamma(a) - a * math.log(b)),
              lambda x, a, b: _gamma_inc(a, x / b), lambda a, b: (0, b * (a + 5 * math.sqrt(a) + 2))),
    "beta": ("Beta", [_p("α", 2.0, 0), _p("β", 3.0, 0)], False, lambda a, b: (0, 1),
             lambda x, a, b: 0.0 if not 0 < x < 1 else math.exp((a - 1) * math.log(x) + (b - 1) * math.log1p(-x) + math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)),
             lambda x, a, b: _beta_inc(a, b, x), lambda a, b: (0, 1)),
    "lognormal": ("Log-normal", [_p("μ", 0.0), _p("σ", 0.5, 0)], False, lambda m, s: (0, INF), lambda x, m, s: 0.0 if x <= 0 else math.exp(-((math.log(x) - m) / s) ** 2 / 2) / (x * s * math.sqrt(2 * math.pi)),
                  lambda x, m, s: 0.5 * math.erfc(-(math.log(x) - m) / (s * math.sqrt(2))) if x > 0 else 0.0, lambda m, s: (0, math.exp(m + 3 * s))),
    "weibull": ("Weibull", [_p("k", 1.5, 0), _p("λ", 1.0, 0)], False, lambda k, b: (0, INF), lambda x, k, b: 0.0 if x <= 0 else k / b * (x / b) ** (k - 1) * math.exp(-((x / b) ** k)),
                lambda x, k, b: -math.expm1(-((x / b) ** k)) if x > 0 else 0.0, lambda k, b: (0, b * 5 ** (1 / k))),
    "logistica": ("Logística", [_p("μ", 0.0), _p("s", 1.0, 0)], False, lambda m, s: (-INF, INF), lambda x, m, s: 1 / (4 * s * math.cosh(min(abs(x - m) / (2 * s), 300)) ** 2),
                  lambda x, m, s: 1 / (1 + _exp(-(x - m) / s)), lambda m, s: (m - 8 * s, m + 8 * s)),
    "binomial": ("Binomial", [_p("n", 20, 1, 100000, True), _p("p", 0.4, 0, 1)], True, lambda n, p: (0, n), _binom, None, lambda n, p: (0, n)),
    "poisson": ("Poisson", [_p("λ", 4.0, 0, 50000)], True, lambda r: (0, INF), lambda k, r: _exp(k * math.log(r) - r - math.lgamma(k + 1)) if k >= 0 else 0.0, None, lambda r: (0, math.ceil(r + 5 * math.sqrt(r) + 3))),
    "geometrica": ("Geométrica (ensayo del primer éxito)", [_p("p", 0.3, 0, 1)], True, lambda p: (1, INF), lambda k, p: p * (1 - p) ** (k - 1) if k >= 1 else 0.0, None,
                   lambda p: (1, max(5, math.ceil(5 / p)))),
    "hipergeometrica": ("Hipergeométrica", [_p("N", 50, 1, 100000, True), _p("K", 20, 0, 100000, True), _p("n", 10, 1, 100000, True)], True,
                        lambda N, K, n: (max(0, n + K - N), min(n, K)), _hiper, None, lambda N, K, n: (max(0, n + K - N), min(n, K))),
}


def catalogo() -> list[dict]:
    return [{"id": k, "titulo": v[0], "parametros": v[1], "discreta": v[2]} for k, v in D.items()]


def validar(ident: str, valores: list[float]) -> str:
    ps = D[ident][1]
    if len(valores) != len(ps):
        return "Faltan parámetros"
    for p, v in zip(ps, valores):
        if not math.isfinite(v) or (p["min"] is not None and (v < p["min"] if p["entero"] or (ident == "binomial" and p["max"] == 1) else v <= p["min"])) or (p["max"] is not None and v > p["max"]) or (p["entero"] and v != int(v)):
            return f"{p['nombre']} debe ser " + ("un entero " if p["entero"] else "") + (f"mayor que {p['min']:g}" if p["max"] is None and p["min"] is not None else f"un valor entre {p['min']} y {p['max']}" if p["max"] is not None else "un número")
    if ident == "uniforme" and valores[0] >= valores[1]:
        return "a debe ser menor que b"
    if ident == "hipergeometrica" and (valores[1] > valores[0] or valores[2] > valores[0]):
        return "K y n no pueden pasar de N"
    return ""


def densidad(ident, x, valores) -> float:
    return D[ident][4](int(x) if D[ident][2] else x, *valores)


def acumulada(ident: str, x: float, valores) -> float:
    """P(X ≤ x)."""
    lo, hi = D[ident][3](*valores)
    if x == INF or x >= hi:
        return 1.0
    if x < lo or x == -INF:
        return 0.0
    if not D[ident][2]:
        return min(1.0, max(0.0, D[ident][5](x, *valores)))
    return min(1.0, math.fsum(densidad(ident, k, valores) for k in range(int(lo), math.floor(x) + 1)))


def intervalo(ident: str, a: float, b: float, valores) -> float:
    """P(a ≤ X ≤ b), con los dos extremos dentro (en las discretas importa)."""
    if a > b:
        return 0.0
    antes = acumulada(ident, math.ceil(a) - 1, valores) if D[ident][2] and math.isfinite(a) else acumulada(ident, a, valores)
    return max(0.0, acumulada(ident, b, valores) - antes)


def cuantil(ident: str, p: float, valores) -> float:
    """El menor x con P(X ≤ x) ≥ p."""
    if not 0 < p < 1:
        raise ValueError("La probabilidad va entre 0 y 1, sin los extremos")
    if D[ident][2]:
        k, s = int(D[ident][3](*valores)[0]), 0.0
        while True:
            s += densidad(ident, k, valores)
            if s >= p * (1 - 1e-12) or k > 10**6:
                return float(k)
            k += 1
    a, b = D[ident][3](*valores)
    if a == -INF:
        a = -1.0
        while acumulada(ident, a, valores) > p:
            a *= 2
    if b == INF:
        b = max(1.0, a + 1)
        while acumulada(ident, b, valores) < p:
            b *= 2
    for _ in range(100):
        m = (a + b) / 2
        if acumulada(ident, m, valores) < p:
            a = m
        else:
            b = m
    return (a + b) / 2


def dibujo(ident: str, valores, a: float, b: float) -> dict:
    """Lo que pinta `PlanoXY`: la densidad (o las barras) con [a, b] sombreado, y sus límites."""
    x0, x1 = D[ident][6](*valores)
    d = {"lineas": [], "puntos": [], "campo": [], "rellenos": [], "barras": []}
    if D[ident][2]:
        ks = range(int(x0), int(x1) + 1)
        ks = ks if len(ks) <= 400 else range(int(x0), int(x1) + 1, len(ks) // 400 + 1)
        d["barras"] = [{"x": k, "y": densidad(ident, k, valores), "dentro": a <= k <= b} for k in ks]
        alto, x0, x1 = max(q["y"] for q in d["barras"]), x0 - 1, x1 + 1
    else:
        xs = [x0 + (x1 - x0) * i / 400 for i in range(401)]
        ys = [densidad(ident, x, valores) for x in xs]
        orden = sorted(ys)
        alto = min(orden[-1], 3 * orden[-8]) or 1.0                     # una densidad sin cota en el borde no aplasta lo demás
        d["lineas"] = [{"x": xs, "y": ys, "rol": "azul", "nombre": D[ident][0], "linea": -1}]
        p, q = max(a, x0), min(b, x1)
        if p < q:
            zs = [p + (q - p) * i / 200 for i in range(201)]
            d["rellenos"] = [{"rol": "azul", "x": [p, *zs, q], "y": [0, *[min(densidad(ident, z, valores), 2 * alto) for z in zs], 0]}]
    d["limites"] = {"xMin": x0, "xMax": x1, "yMin": -0.04 * alto, "yMax": 1.12 * alto}
    return d

"""simuladores/econometria/modelos/nivel_01/_mc.py — lo común de los experimentos de Monte Carlo de la disciplina.

Solo numpy y biblioteca estándar: una densidad suavizada (núcleo gaussiano sobre una rejilla de conteos), la función de
distribución de t, F y χ² por sus integrales incompletas (Lentz y serie), sus valores críticos por bisección, y el dibujo
de una nube de puntos con las líneas del motor. Las distribuciones se contrastan en las verificaciones de r05 y r08 con
cifras publicadas en la obra citada.
"""

import math
from functools import lru_cache
from statistics import NormalDist

import numpy as np

SEMILLA = 20261123                # aleatoriedad reproducible (regla del laboratorio)
_N01 = NormalDist()


def normal(x, mu=0.0, sd=1.0):
    """Densidad normal."""
    return np.exp(-0.5 * ((np.asarray(x, float) - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))


def cdf_normal(x):
    """Distribución normal estándar de un escalar."""
    return 0.5 * math.erfc(-float(x) / math.sqrt(2))


def cuantiles_normales(n):
    """Los n cuantiles normales (i − ½)/n: un diseño fijo, simétrico y sin azar."""
    return np.array([_N01.inv_cdf((i + 0.5) / n) for i in range(int(n))])


def densidad(v, xs):
    """Densidad de v en la rejilla uniforme xs: conteos en 401 casillas suavizados con un núcleo gaussiano.

    La regla de referencia normal (1,06·s·n^-1/5) usa el menor entre la desviación y RIC/1,34: resiste colas pesadas (estimadores sin momentos).
    Lo que cae fuera de la ventana se cuenta en el total: la curva puede integrar menos de uno."""
    v = np.asarray(v, float)
    q1, q3 = np.percentile(v, [25, 75])
    escala = min(float(np.std(v)), (q3 - q1) / 1.34) or 1e-9
    h = max(1.06 * escala * len(v) ** -0.2, (xs[-1] - xs[0]) / 400)
    m = 4 * h
    conteo, bordes = np.histogram(v, bins=401, range=(xs[0] - m, xs[-1] + m))
    centros = 0.5 * (bordes[1:] + bordes[:-1])
    return normal(xs[:, None], centros[None, :], h) @ conteo / len(v)


def vertical(x, alto, n=2):
    """Línea vertical en x, de 0 a alto."""
    return np.full(n, float(x)), np.linspace(0.0, float(alto), n)


def cruces(x, y, dx, dy):
    """Una nube de puntos como una sola línea de aspas (el motor dibuja líneas; los cortes son NaN en y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    px = np.column_stack([x - dx, x + dx, x + dx, x - dx, x + dx, x + dx]).ravel()
    py = np.column_stack([y + dy, y - dy, np.full_like(y, np.nan), y - dy, y + dy, np.full_like(y, np.nan)]).ravel()
    return px, py


def palitos(x, y0, y1):
    """Segmentos verticales de (x, y0) a (x, y1): los residuos."""
    x = np.asarray(x, float)
    return (np.column_stack([x, x, x]).ravel(),
            np.column_stack([y0, y1, np.full_like(x, np.nan)]).ravel())


def asimetria(v):
    d = np.asarray(v, float) - np.mean(v)
    return float(np.mean(d ** 3) / np.mean(d ** 2) ** 1.5)


def distancia_ks(v):
    """Distancia de Kolmogórov entre v y la normal estándar."""
    x = np.sort(np.asarray(v, float))
    m = len(x)
    phi = np.interp(x, _REJ, _PHI)
    return float(max((np.arange(1, m + 1) / m - phi).max(), (phi - np.arange(m) / m).max()))


_REJ = np.linspace(-9, 9, 3601)
_PHI = np.array([cdf_normal(z) for z in _REJ])


# ── t, F y χ²: distribución y valores críticos ────────────────────────────────────────────────────────────────────

def _beta_cf(a, b, x):
    """Fracción continua de la beta incompleta (método de Lentz)."""
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 400):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1.0 + num / c
            c = c if abs(c) > 1e-300 else 1e-300
            h *= d * c
        if abs(d * c - 1.0) < 1e-14:
            break
    return h


def beta_inc(a, b, x):
    """Beta incompleta regularizada I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    f = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return f * _beta_cf(a, b, x) / a
    return 1.0 - f * _beta_cf(b, a, 1.0 - x) / b


def cdf_f(x, q, gl):
    return beta_inc(q / 2, gl / 2, q * x / (q * x + gl)) if x > 0 else 0.0


def cdf_t(x, gl):
    cola = 0.5 * beta_inc(gl / 2, 0.5, gl / (gl + x * x))
    return 1.0 - cola if x > 0 else cola


def cdf_chi2(x, q):
    """Gamma incompleta P(q/2, x/2) por su serie."""
    if x <= 0:
        return 0.0
    a, z = q / 2, x / 2
    termino = suma = 1.0 / a
    for k in range(1, 2000):
        termino *= z / (a + k)
        suma += termino
        if termino < suma * 1e-15:
            break
    return suma * math.exp(-z + a * math.log(z) - math.lgamma(a))


def _critico(cdf, alfa, tope):
    lo, hi = 0.0, tope
    while cdf(hi) < 1 - alfa:
        hi *= 2
    for _ in range(80):
        medio = 0.5 * (lo + hi)
        lo, hi = (medio, hi) if cdf(medio) < 1 - alfa else (lo, medio)
    return 0.5 * (lo + hi)


@lru_cache(maxsize=None)
def t_critico(gl, alfa=0.05):
    """Valor crítico bilateral: P(|t| > c) = alfa."""
    return _critico(lambda x: cdf_t(x, gl), alfa / 2, 10.0)


@lru_cache(maxsize=None)
def f_critico(q, gl, alfa=0.05):
    return _critico(lambda x: cdf_f(x, q, gl), alfa, 10.0)


@lru_cache(maxsize=None)
def chi2_critico(q, alfa=0.05):
    return _critico(lambda x: cdf_chi2(x, q), alfa, 10.0)


def reps(maximo, por_replica, presupuesto, minimo=800):
    """Réplicas que caben en un presupuesto de números al azar: con muestras grandes hacen falta menos para el dibujo."""
    return int(max(minimo, min(maximo, presupuesto // por_replica)))


def ee_prop(p, reps):
    """Error estándar de una proporción simulada con `reps` réplicas."""
    return math.sqrt(p * (1 - p) / reps)

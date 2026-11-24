"""simuladores/estadistica/modelos/_distribuciones.py — distribuciones de muestreo con numpy y la biblioteca estándar.

Lo común de los modelos de probabilidad e inferencia: la normal, la gamma y la χ² (gamma incompleta P(a, x): serie si
x < a + 1 y fracción continua de Lentz si no), y la beta, la t y la F (beta incompleta I_x(a, b) por Lentz). Los
cuantiles salen por partición sucesiva sobre la función de distribución. Todo admite arreglos salvo los cuantiles, que son de un
escalar y se guardan en caché. Se contrasta con las tablas publicadas en las verificaciones de e61.
"""

import math
from functools import lru_cache
from statistics import NormalDist

import numpy as np

_N01 = NormalDist()
_ERFC = np.frompyfunc(math.erfc, 1, 1)
_LGAMMA = np.frompyfunc(math.lgamma, 1, 1)
_EPS, _MINIMO = 3e-16, 1e-300


def lgamma(x):
    return _LGAMMA(np.asarray(x, float)).astype(float) if np.ndim(x) else math.lgamma(x)


# ── normal ────────────────────────────────────────────────────────────────────────────────────────────────────────

def normal(x, mu=0.0, sd=1.0):
    """Densidad N(mu, sd²)."""
    return np.exp(-0.5 * ((np.asarray(x, float) - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))


def cdf_normal(x, mu=0.0, sd=1.0):
    """Φ((x − mu)/sd), de un escalar o un arreglo (por erfc: precisa también en las colas)."""
    z = (np.asarray(x, float) - mu) / (sd * math.sqrt(2))
    return 0.5 * _ERFC(-z).astype(float) if np.ndim(z) else 0.5 * math.erfc(-float(z))


def cuantil_normal(p):
    return _N01.inv_cdf(p)


# ── gamma incompleta y χ² ─────────────────────────────────────────────────────────────────────────────────────────

def gamma_inc(a, x):
    """P(a, x) = γ(a, x)/Γ(a), la función de distribución de la gamma de forma a y escala 1; `a` escalar."""
    x = np.atleast_1d(np.asarray(x, float))
    res = np.zeros_like(x)
    pos = x > 0
    frente = np.zeros_like(x)
    frente[pos] = np.exp(-x[pos] + a * np.log(x[pos]) - math.lgamma(a))
    serie = pos & (x < a + 1)
    if serie.any():
        t = x[serie]
        termino = np.full_like(t, 1.0 / a)
        suma, n = termino.copy(), a
        for _ in range(2000):
            n += 1
            termino = termino * t / n
            suma += termino
            if np.all(termino < suma * _EPS):
                break
        res[serie] = suma * frente[serie]
    frac = pos & ~serie
    if frac.any():
        t = x[frac]
        b = t + 1 - a
        c = np.full_like(t, 1 / _MINIMO)
        d = 1 / b
        h = d.copy()
        for i in range(1, 2000):
            an = -i * (i - a)
            b = b + 2
            d = an * d + b
            d = 1 / np.where(np.abs(d) < _MINIMO, _MINIMO, d)
            c = b + an / c
            c = np.where(np.abs(c) < _MINIMO, _MINIMO, c)
            delta = d * c
            h *= delta
            if np.all(np.abs(delta - 1) < _EPS * 4):
                break
        res[frac] = 1 - h * frente[frac]
    return np.clip(res, 0, 1)


def _salida(v, x):
    return v if np.ndim(x) else float(v[0])


def pdf_gamma(x, forma, escala=1.0):
    """Densidad gamma; en x = 0 devuelve el límite si es finito (forma ≥ 1)."""
    t = np.atleast_1d(np.asarray(x, float)) / escala
    y = np.zeros_like(t)
    m = t > 0
    y[m] = np.exp((forma - 1) * np.log(t[m]) - t[m] - math.lgamma(forma)) / escala
    if forma == 1:
        y[t == 0] = 1 / escala
    return _salida(y, x)


def cdf_gamma(x, forma, escala=1.0):
    return _salida(gamma_inc(forma, np.asarray(x, float) / escala), x)


def pdf_chi2(x, gl):
    return pdf_gamma(x, gl / 2, 2.0)


def cdf_chi2(x, gl):
    return cdf_gamma(x, gl / 2, 2.0)


# ── beta incompleta, t y F ────────────────────────────────────────────────────────────────────────────────────────

def _beta_cf(a, b, x):
    """Fracción continua de la beta incompleta (Lentz), para x < (a + 1)/(a + b + 2)."""
    c = np.ones_like(x)
    d = 1 - (a + b) * x / (a + 1)
    d = 1 / np.where(np.abs(d) < _MINIMO, _MINIMO, d)
    h = d.copy()
    for m in range(1, 2000):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 + num * d
            d = 1 / np.where(np.abs(d) < _MINIMO, _MINIMO, d)
            c = 1 + num / c
            c = np.where(np.abs(c) < _MINIMO, _MINIMO, c)
            delta = c * d
            h *= delta
        if np.all(np.abs(delta - 1) < _EPS * 4):
            break
    return h


def beta_inc(a, b, x):
    """I_x(a, b), la función de distribución de la beta; a y b escalares, x escalar o arreglo."""
    t = np.clip(np.atleast_1d(np.asarray(x, float)), 0, 1)
    res = np.where(t >= 1, 1.0, 0.0)
    dentro = (t > 0) & (t < 1)
    directo = dentro & (t < (a + 1) / (a + b + 2))
    ln_b = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    if directo.any():
        u = t[directo]
        res[directo] = np.exp(ln_b + a * np.log(u) + b * np.log1p(-u)) * _beta_cf(a, b, u) / a
    inverso = dentro & ~directo
    if inverso.any():
        u = 1 - t[inverso]
        res[inverso] = 1 - np.exp(ln_b + b * np.log(u) + a * np.log1p(-u)) * _beta_cf(b, a, u) / b
    return _salida(np.clip(res, 0, 1), x)


def pdf_t(x, gl):
    x = np.asarray(x, float)
    ln_c = math.lgamma((gl + 1) / 2) - math.lgamma(gl / 2) - 0.5 * math.log(gl * math.pi)
    return np.exp(ln_c - (gl + 1) / 2 * np.log1p(x * x / gl))


def cdf_t(x, gl):
    z = np.atleast_1d(np.asarray(x, float))
    cola = 0.5 * np.atleast_1d(beta_inc(gl / 2, 0.5, gl / (gl + z * z)))
    return _salida(np.where(z > 0, 1 - cola, cola), x)


def pdf_f(x, d1, d2):
    t = np.atleast_1d(np.asarray(x, float))
    y = np.zeros_like(t)
    m = t > 0
    ln_c = math.lgamma((d1 + d2) / 2) - math.lgamma(d1 / 2) - math.lgamma(d2 / 2) + d1 / 2 * math.log(d1 / d2)
    y[m] = np.exp(ln_c + (d1 / 2 - 1) * np.log(t[m]) - (d1 + d2) / 2 * np.log1p(d1 * t[m] / d2))
    if d1 == 2:
        y[t == 0] = 1.0
    return _salida(y, x)


def cdf_f(x, d1, d2):
    t = np.atleast_1d(np.asarray(x, float))
    u = np.where(t > 0, d1 * t / (d1 * t + d2), 0.0)
    return _salida(np.atleast_1d(beta_inc(d1 / 2, d2 / 2, u)), x)


# ── cuantiles (escalares, por partición del intervalo) ──────────────────────────────────────────────────────────────────────────

def _bisecar(cdf, p, lo, hi):
    """Raíz de cdf(x) = p partiendo el intervalo en 32 a cada vuelta (una llamada vectorizada en vez de cinco)."""
    while cdf(hi) < p:
        lo, hi = hi, hi * 2
    for _ in range(12):
        malla = np.linspace(lo, hi, 33)
        i = int(np.clip(np.searchsorted(cdf(malla), p), 1, 32))
        lo, hi = malla[i - 1], malla[i]
        if hi - lo < 1e-13 * max(1.0, abs(hi)):
            break
    return float(0.5 * (lo + hi))


@lru_cache(maxsize=4096)
def cuantil_t(p, gl):
    """Cuantil p de la t (por simetría se busca en la cola derecha)."""
    if p == 0.5:
        return 0.0
    return -cuantil_t(1 - p, gl) if p < 0.5 else _bisecar(lambda x: cdf_t(x, gl), p, 0.0, 4.0)


@lru_cache(maxsize=4096)
def cuantil_chi2(p, gl):
    return _bisecar(lambda x: cdf_chi2(x, gl), p, 0.0, gl + 10.0)


@lru_cache(maxsize=4096)
def cuantil_f(p, d1, d2):
    return _bisecar(lambda x: cdf_f(x, d1, d2), p, 0.0, 10.0)


@lru_cache(maxsize=1024)
def cuantil_gamma(p, forma, escala=1.0):
    return _bisecar(lambda x: cdf_gamma(x, forma, escala), p, 0.0, escala * (forma + 10.0))


@lru_cache(maxsize=1024)
def cuantil_beta(p, a, b):
    return _bisecar(lambda x: beta_inc(a, b, x), p, 0.0, 1.0)


# ── discretas ─────────────────────────────────────────────────────────────────────────────────────────────────────

def pmf_binomial(k, n, p):
    k = np.asarray(k, float)
    if p <= 0 or p >= 1:
        return np.where(k == (0 if p <= 0 else n), 1.0, 0.0)
    ln = math.lgamma(n + 1) - lgamma(k + 1) - lgamma(n - k + 1) + k * math.log(p) + (n - k) * math.log1p(-p)
    return np.exp(ln)


def pmf_poisson(k, lam):
    k = np.asarray(k, float)
    return np.exp(k * math.log(lam) - lam - lgamma(k + 1))

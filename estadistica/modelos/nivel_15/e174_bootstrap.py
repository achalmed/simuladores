"""simuladores/estadistica/modelos/nivel_15/e174_bootstrap.py — bootstrap y jackknife de una correlación (sección XV).

Los quince pares de LSAT y GPA de Efron (Wasserman, ejemplo 8.6): θ̂ = correlación entre LSAT y GPA = 0,776.
  no paramétrico: se remuestrean los pares con reemplazo     paramétrico: se simulan de la normal bivariada ajustada
  intervalos: normal θ̂ ± z·se    pivotal (2θ̂ − θ*_{1−α/2}, 2θ̂ − θ*_{α/2})    percentil (θ*_{α/2}, θ*_{1−α/2})
Reúne los temas e174 (bootstrap no paramétrico), e175 (intervalos bootstrap) y e180 (jackknife) del temario.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
from modelos import _figuras as F
import config

_LSAT = np.array([576, 635, 558, 578, 666, 580, 555, 661, 651, 605, 653, 575, 545, 572, 594], float)
# El último GPA está impreso 3.96; con él la correlación es 0,546 y no 0,776: el dato de la figura 8.1 es 2,96.
_GPA = np.array([3.39, 3.30, 2.81, 3.03, 3.44, 3.07, 3.00, 3.43, 3.36, 3.13, 3.12, 2.74, 2.76, 2.88, 2.96])
_N = len(_LSAT)


def _corr(x, y):
    """Correlación por filas."""
    dx, dy = x - x.mean(axis=-1, keepdims=True), y - y.mean(axis=-1, keepdims=True)
    return (dx * dy).sum(axis=-1) / np.sqrt((dx ** 2).sum(axis=-1) * (dy ** 2).sum(axis=-1))


_THETA = float(_corr(_LSAT, _GPA))


@lru_cache(maxsize=128)
def _replicas(B, parametrico, semilla):
    g = np.random.default_rng(semilla)
    if parametrico:
        u, v = g.standard_normal((2, B, _N))
        return np.sort(_corr(u, _THETA * u + math.sqrt(1 - _THETA ** 2) * v))
    i = g.integers(0, _N, (B, _N))
    return np.sort(_corr(_LSAT[i], _GPA[i]))


def _jackknife():
    q = np.array([float(_corr(np.delete(_LSAT, i), np.delete(_GPA, i))) for i in range(_N)])
    return math.sqrt((_N - 1) / _N * float(((q - q.mean()) ** 2).sum()))


_SE_JACK = _jackknife()


def _leer(p):
    return _replicas(int(round(p["B"])), p["parametrico"] >= 0.5, int(round(p["semilla"]))), p["conf"] / 100


def _intervalos(t, c):
    se = float(t.std())
    z = D.cuantil_normal((1 + c) / 2)
    q1, q2 = (float(v) for v in np.quantile(t, [(1 - c) / 2, (1 + c) / 2]))
    return se, (_THETA - z * se, _THETA + z * se), (2 * _THETA - q2, 2 * _THETA - q1), (q1, q2)


def _resultados(p):
    t, c = _leer(p)
    se, no, pi, pe = _intervalos(t, c)
    return {"correlación de la muestra": _THETA, "error estándar bootstrap": se, "error estándar jackknife": _SE_JACK,
            "normal, límite inferior": no[0], "normal, límite superior": no[1], "pivotal, límite inferior": pi[0],
            "pivotal, límite superior": pi[1], "percentil, límite inferior": pe[0], "percentil, límite superior": pe[1]}


def _curvas(p):
    t, c = _leer(p)
    se, no, pi, pe = _intervalos(t, c)
    lo = min(0.2, 0.05 * math.floor(float(t[0]) / 0.05))
    n_clases = int(round((1.0 - lo) / 0.05))
    k, b = np.histogram(t, bins=n_clases, range=(lo, 1.0))
    x = np.column_stack([b[:-1], b[:-1], b[1:], b[1:], b[1:] * np.nan]).ravel()
    y = np.column_stack([0 * k, k, k, 0 * k, k * np.nan]).ravel().astype(float)
    top = float(k.max())

    def seg(i, f):
        return np.array([i[0], i[1]]), np.array([f * top, f * top])

    return {"lineas": {f"réplicas de la correlación (B = {len(t)})": (x, y, config.AZUL2),
                       "intervalo normal": (*seg(no, 1.08), config.GRIS), "intervalo pivotal": (*seg(pi, 1.16), config.DORADO),
                       "intervalo percentil": (*seg(pe, 1.24), config.ROJO)},
            "anotacion": (f"$\\hat\\theta$ = {_THETA:.3f}\n"
                          f"error estándar: bootstrap {se:.3f}, jackknife {_SE_JACK:.3f}\n"
                          f"percentil de {100 * c:.0f}%: {pe[0]:.2f} a {pe[1]:.2f}")}


def _ecuaciones_calibradas(p):
    t, c = _leer(p)
    se, no, pi, pe = _intervalos(t, c)
    z = D.cuantil_normal((1 + c) / 2)
    return [f"\\hat{{se}}_{{boot}} = \\sqrt{{\\frac{{1}}{{{len(t)}}}\\,\\sum_b (\\theta_b^* - \\bar\\theta^*)^2}} = {se:.4f}",
            f"{_THETA:.3f} \\pm {z:.3f} \\times {se:.3f} = ({no[0]:.2f},\\; {no[1]:.2f})",
            f"(2\\,({_THETA:.3f}) - {pe[1]:.3f},\\; 2\\,({_THETA:.3f}) - {pe[0]:.3f}) = ({pi[0]:.2f},\\; {pi[1]:.2f})",
            f"(\\theta^*_{{\\alpha/2}},\\; \\theta^*_{{1-\\alpha/2}}) = ({pe[0]:.2f},\\; {pe[1]:.2f})"]


_P0 = {"B": 1000.0, "conf": 95.0, "parametrico": 0.0, "semilla": 1.0}


def _v_wasserman():
    r = _resultados(_P0)
    ok = abs(_THETA - 0.776) < 5e-4 and abs(r["error estándar bootstrap"] - 0.137) < 0.012
    ok = ok and abs(r["percentil, límite inferior"] - 0.46) < 0.04 and abs(r["percentil, límite superior"] - 0.96) < 0.015
    return ok and abs(_THETA - 2 * r["error estándar bootstrap"] - 0.51) < 0.025, \
        (f"θ̂ = {_THETA:.3f}; error estándar {r['error estándar bootstrap']:.3f} (0,137); percentil ({r['percentil, límite inferior']:.2f}, "
         f"{r['percentil, límite superior']:.2f}), con (0,46; 0,96) en la obra")


def _v_parche():
    """Ejemplo 8.7: el cociente de medias del parche hormonal."""
    z = np.array([8406, 2342, 8187, 8459, 4795, 3516, 4796, 10238], float)
    y = np.array([-1200, 2601, -2705, 1982, -1290, 351, -638, -2719], float)
    i = np.random.default_rng(8).integers(0, 8, (20000, 8))
    t = y[i].mean(1) / z[i].mean(1)
    q = np.quantile(t, [0.025, 0.975])
    th = float(y.mean() / z.mean())
    return abs(th + 0.0713) < 5e-5 and abs(t.std() - 0.105) < 0.008 and abs(q[0] + 0.24) < 0.03 and abs(q[1] - 0.15) < 0.03, \
        f"θ̂ = {th:.4f} (−0,0713); error estándar {t.std():.3f} (0,105); intervalo ({q[0]:.2f}, {q[1]:.2f}), con (−0,24; 0,15) en la obra"


def _v_media():
    """Para la media, el bootstrap tiene respuesta exacta: σ̂²/n; y el jackknife, s²/n."""
    b = np.random.default_rng(3).integers(0, _N, (40000, _N))
    v = float(_LSAT[b].mean(1).var())
    exacta = float(_LSAT.var()) / _N
    q = np.array([np.delete(_LSAT, i).mean() for i in range(_N)])
    jack = (_N - 1) / _N * float(((q - q.mean()) ** 2).sum())
    return abs(v / exacta - 1) < 4 * math.sqrt(2 / 40000) and abs(jack - _LSAT.var(ddof=1) / _N) < 1e-9, \
        f"varianza de la media: bootstrap {v:.2f} y σ̂²/n {exacta:.2f}; jackknife {jack:.2f} = s²/n"


def _v_jackknife_mediana():
    """El jackknife no es consistente para los cuantiles: con la mediana de una normal, frente al bootstrap y a la verdad."""
    g, n, reps = np.random.default_rng(12), 99, 250
    x = np.sort(g.standard_normal((reps, n)), axis=1)
    verdad = float(np.median(g.standard_normal((20000, n)), axis=1).var())
    m = (n - 1) // 2                                            # al quitar un dato la mediana es una de dos medias de vecinos
    a, b, c = x[:, m - 1], x[:, m], x[:, m + 1]
    t = np.column_stack([np.repeat(((b + c) / 2)[:, None], m, 1), ((a + c) / 2)[:, None], np.repeat(((a + b) / 2)[:, None], m, 1)])
    vj = (n - 1) / n * ((t - t.mean(1, keepdims=True)) ** 2).sum(1)
    vb = np.array([np.median(f[g.integers(0, n, (200, n))], axis=1).var() for f in x])
    cj, cb = float(vj.std() / vj.mean()), float(vb.std() / vb.mean())
    return cj > 1.4 * cb and abs(vb.mean() / verdad - 1) < 0.35, \
        f"varianza de la mediana (n = 99): verdad {verdad:.4f}; bootstrap {vb.mean():.4f}, con variación relativa {cb:.2f}; jackknife {vj.mean():.4f}, con {cj:.2f}"


def _v_cobertura():
    """Los tres intervalos con muestras nuevas de una normal bivariada de correlación 0,776: cubren menos del 95% con n = 15."""
    g, reps, B = np.random.default_rng(6), 300, 300
    c = np.zeros(3)
    for _ in range(reps):
        u, v = g.standard_normal((2, _N))
        w = 0.776 * u + math.sqrt(1 - 0.776 ** 2) * v
        th = float(_corr(u, w))
        i = g.integers(0, _N, (B, _N))
        t = _corr(u[i], w[i])
        q1, q2 = np.quantile(t, [0.025, 0.975])
        s = t.std()
        c += [abs(th - 0.776) <= 1.96 * s, 2 * th - q2 <= 0.776 <= 2 * th - q1, q1 <= 0.776 <= q2]
    c /= reps
    return bool(np.all(c > 0.75) and np.all(c < 0.97)), f"cobertura con n = 15: normal {100 * c[0]:.0f}%, pivotal {100 * c[1]:.0f}%, percentil {100 * c[2]:.0f}%: son aproximados"


MODELO = Modelo(
    id="e174", nivel=15, nombre="Bootstrap y jackknife",
    xlabel="Correlación en cada remuestra", ylabel="Frecuencia",
    parametros=[
        Parametro("B", _P0["B"], 100, 5000, 100, "Remuestras B", grupo="simulación", unidad="remuestras", definicion="veces que se remuestrea y se recalcula la correlación"),
        Parametro("conf", _P0["conf"], 50, 99, 1, "Confianza", grupo="intervalo", unidad="%", definicion="confianza nominal de los tres intervalos"),
        Parametro("parametrico", _P0["parametrico"], 0, 1, 1, "Bootstrap (0 no paramétrico, 1 paramétrico)", grupo="simulación", unidad="",
                  definicion="de dónde salen las remuestras: de los quince pares con reemplazo, o de la normal bivariada ajustada a ellos"),
        Parametro("semilla", _P0["semilla"], 1, 60, 1, "Simulación (semilla)", grupo="simulación", unidad="", definicion="qué conjunto de remuestras al azar se usa"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Con una sola muestra de quince pares de notas, ¿cuánto habría variado la correlación con otras muestras, si no hay fórmula para su error estándar?",
        contexto="Es uno de los primeros ejemplos con que se ilustró el bootstrap: quince pares con la puntuación LSAT, la de ingreso a una facultad de derecho, y la nota media (GPA). Como no se conoce la "
                 "distribución de la población, se pone en su lugar la empírica y se muestrea de ella.",
        autores="El bootstrap es de Efron (1979); el jackknife, de Quenouille (1949), según Wasserman (p. 115).",
        supuestos=["Los quince pares son una muestra independiente.", "La distribución empírica se parece a la de la población.", "En la versión paramétrica, la población es normal bivariada."],
        variables=[("θ̂", "correlación de la muestra"), ("θ*_b", "correlación de la remuestra b — endógena"), ("B, confianza", "exógenas")],
        ecuaciones=[
            Ecuacion("\\hat\\theta = \\frac{\\sum_i (Y_i - \\bar Y)(Z_i - \\bar Z)}{\\sqrt{\\sum_i (Y_i - \\bar Y)^2\\,\\sum_i (Z_i - \\bar Z)^2}}", "correlación de la muestra", "el estadístico que se remuestrea: 0,776 con los quince pares (Y es el LSAT y Z, el GPA)",
                     Fuente(250, "113", 129, "The plug-in estimate is the sample correlation", "correlación"), "s. n.", relacion="literal"),
            Ecuacion("v_{boot} = \\frac{1}{B}\\,\\sum_{b=1}^{B}\\left(T^*_{n,b} - \\frac{1}{B}\\,\\sum_{r=1}^{B} T^*_{n,r}\\right)^2", "varianza bootstrap", "la dispersión de las réplicas: estima la del estadístico",
                     Fuente(250, "109", 125, "Bootstrap Variance Estimation", "varianza bootstrap"), "(8.1)", relacion="literal"),
            Ecuacion("T_n \\pm z_{\\alpha/2}\\,\\hat{se}_{boot}", "intervalo normal", "vale si la distribución del estadístico es casi normal",
                     Fuente(250, "110", 126, "interval is not accurate unless the distribution of", "intervalo normal"), "(8.2)", relacion="literal"),
            Ecuacion("C_n = (2\\,\\hat\\theta_n - \\theta^*_{1-\\alpha/2},\\; 2\\,\\hat\\theta_n - \\theta^*_{\\alpha/2})", "intervalo pivotal", "invierte la distribución de θ̂ − θ",
                     Fuente(250, "111", 127, "bootstrap pivotal confidence interval is", "intervalo pivotal"), "(8.6)", relacion="literal"),
            Ecuacion("C_n = (\\theta^*_{\\alpha/2},\\; \\theta^*_{1-\\alpha/2})", "intervalo percentil", "los cuantiles de las réplicas, sin más",
                     Fuente(250, "111", 127, "The bootstrap percentile interval is de", "intervalo percentil"), "s. n.", relacion="literal"),
            Ecuacion("v_{jack} = \\frac{n-1}{n}\\,\\sum_{i=1}^{n}\\left(T_{(-i)} - \\bar T_n\\right)^2", "varianza jackknife", "se recalcula el estadístico quitando un dato cada vez",
                     Fuente(250, "116", 132, "The jackknife estimate of var", "jackknife"), "s. n.", relacion="literal",
                     notacion="T_(−i) es el estadístico sin el dato i, y T̄_n, la media de los n valores T_(−i)")],
        derivacion=["\\text{mundo real: } F \\to X_1,\\dots,X_n \\to T_n = g(X_1,\\dots,X_n)",
                    "\\text{mundo bootstrap: } \\hat F_n \\to X_1^*,\\dots,X_n^* \\to T_n^* = g(X_1^*,\\dots,X_n^*)",
                    "V_F(T_n) \\approx V_{\\hat F_n}(T_n) \\approx v_{boot}",
                    "R_n = \\hat\\theta_n - \\theta, \\qquad P(a \\leq \\theta \\leq b) = H(\\hat\\theta_n - a) - H(\\hat\\theta_n - b) = 1 - \\alpha",
                    "\\hat H^{-1}(\\beta) = \\theta^*_\\beta - \\hat\\theta_n \\quad \\Rightarrow \\quad a = 2\\,\\hat\\theta_n - \\theta^*_{1-\\alpha/2}, \\quad b = 2\\,\\hat\\theta_n - \\theta^*_{\\alpha/2}"],
        intuicion="La muestra hace de población: sacar quince pares con reemplazo de los quince que hay imita lo que habría pasado con otra muestra. Las réplicas dibujan la "
                  "distribución de la correlación, con su cola larga a la izquierda, que una fórmula normal no vería.",
        equilibrio="Más remuestras quitan el ruido de la simulación, no el de la muestra: con B grande el error estándar se estabiliza cerca de 0,13.",
        limitaciones=["Con quince datos los tres intervalos son aproximados: cubren menos de lo que prometen.", "El intervalo normal puede pasar de 1.",
                      "El jackknife no es consistente para la mediana ni otros cuantiles.", "El dato 15 de la edición tiene una errata (3,96 por 2,96): se usa el de su figura."],
        evolucion="La función que se remuestrea es la distribución empírica (e121). Si lo que se contrasta es que dos grupos son iguales, se permutan las etiquetas en vez de "
                  "remuestrear (e179).",
        fuentes=[Fuente(250, "109", 125, "drawing an observation from", "remuestrear"),
                 Fuente(250, "113", 129, "This histogram is an approximation to the sampling", "el histograma"),
                 Fuente(250, "134", 150, "parametric bootstrap we sample instead from", "versión paramétrica"),
                 Fuente(250, "116", 132, "jackknife does not produce consistent estimates of the standard error of", "límite del jackknife")],
        graficos=[FuenteGrafica("reproduce", Fuente(250, "114", 130, "is a histogram of the correlations computed from each bootstrap sample", "el histograma de réplicas"),
                                "FIGURE 8.1", "correlación de cada remuestra en el horizontal y frecuencia en el vertical",
                                "el histograma del panel inferior, con B = 1000; se añaden los tres intervalos como segmentos")],
    ),
    escenarios=[
        Escenario("parametrico", "simulando de la normal bivariada ajustada", {"parametrico": 1.0},
                  "En vez de repetir los pares se generan nuevos con la misma correlación: las réplicas se concentran un poco más y el error estándar baja de 0,14 a 0,12.",
                  cadena=["se ajusta un modelo", "se simula de él", "réplicas de la correlación", "mismo cálculo de error e intervalos"],
                  fuente=Fuente(250, "134", 150, "parametric bootstrap we sample instead from", "bootstrap paramétrico")),
        Escenario("muchas_remuestras", "cinco mil remuestras", {"B": 5000.0},
                  "El histograma se alisa y el error estándar se asienta en 0,133: lo que falta no es simulación, son datos.",
                  cadena=["↑B", "↓ ruido de la simulación", "v_boot se acerca a la varianza bajo la empírica", "el error de la muestra sigue"],
                  fuente=Fuente(250, "108", 124, "So if we draw a large sample from G, we can use the sample", "B grande")),
        Escenario("pocas_remuestras", "solo cien remuestras", {"B": 100.0},
                  "Con cien réplicas los extremos del intervalo percentil dependen de dos o tres valores y cambian con la semilla.",
                  cadena=["↓B", "histograma irregular", "cuantiles inestables", "intervalos que dependen de la semilla"],
                  fuente=Fuente(250, "109", 125, "The following schematic diagram will remind you that we are using two", "dos aproximaciones")),
    ],
    verificaciones=[
        Verificacion("LSAT y GPA (ejemplo 8.6 de Wasserman)", _v_wasserman),
        Verificacion("el parche hormonal (ejemplo 8.7)", _v_parche),
        Verificacion("para la media, bootstrap y jackknife tienen fórmula", _v_media),
        Verificacion("el jackknife falla con la mediana", _v_jackknife_mediana),
        Verificacion("cobertura de los tres intervalos", _v_cobertura),
    ],
)

"""simuladores/estadistica/modelos/nivel_16/e189_discriminante.py — análisis discriminante lineal y cuadrático (sección XVI).

Dos clases normales de una variable (James, Witten, Hastie y Tibshirani, sección 4.4; su figura 4.4 usa μ = ∓1,25, σ = 1 y π = 0,5):
  p_k(x) = π_k f_k(x) / Σ π_l f_l(x)      δ_k(x) = x μ_k/σ² − μ_k²/(2σ²) + log π_k  (lineal, varianza común)
  δ_k(x) = −(x − μ_k)²/(2σ_k²) − log σ_k + log π_k  (cuadrático)            se asigna a la clase de mayor δ_k
La regla de Bayes usa los parámetros verdaderos; la estimada, los de una muestra de entrenamiento.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
from modelos import _figuras as F
import config


def regla(m1, m2, v1, v2, pi1):
    """Coeficientes (a, b, c) de δ₁(x) − δ₂(x) = a x² + b x + c: la regla elige la clase 1 donde es positiva."""
    a = 0.5 * (1 / v2 - 1 / v1)
    b = m1 / v1 - m2 / v2
    c = 0.5 * (m2 * m2 / v2 - m1 * m1 / v1) + 0.5 * math.log(v2 / v1) + math.log(pi1 / (1 - pi1))
    return a, b, c


def fronteras(r):
    """Puntos donde la regla cambia de clase (0, 1 o 2), en orden."""
    a, b, c = r
    if abs(a) < 1e-12:
        return [] if abs(b) < 1e-12 else [-c / b]
    q = b * b - 4 * a * c
    if q <= 0:
        return []
    return sorted([(-b - math.sqrt(q)) / (2 * a), (-b + math.sqrt(q)) / (2 * a)])


def error(r, m1, m2, s1, s2, pi1):
    """Probabilidad de equivocarse con la regla r si las clases son N(m1, s1²) y N(m2, s2²) con prioris pi1 y 1 − pi1."""
    a, b, c = r
    cortes = [-60.0, *fronteras(r), 60.0]
    e = 0.0
    for lo, hi in zip(cortes[:-1], cortes[1:]):
        x = 0.5 * (lo + hi)
        if a * x * x + b * x + c > 0:                                # aquí dice clase 1: yerra la 2
            e += (1 - pi1) * (float(D.cdf_normal(hi, m2, s2)) - float(D.cdf_normal(lo, m2, s2)))
        else:
            e += pi1 * (float(D.cdf_normal(hi, m1, s1)) - float(D.cdf_normal(lo, m1, s1)))
    return e


@lru_cache(maxsize=128)
def _muestra(mu, s2, n, semilla):
    g = np.random.default_rng(4400 + semilla)
    z = g.standard_normal((2, n))
    return -mu + z[0], mu + s2 * z[1]


def _reglas(p):
    """(Bayes, lineal estimada, cuadrática estimada) y las estimaciones."""
    mu, s2, pi, n = p["mu"], p["s2"], p["pi1"], int(round(p["n"]))
    x1, x2 = _muestra(round(mu, 6), round(s2, 6), n, int(round(p["semilla"])))
    m1, m2, v1, v2 = x1.mean(), x2.mean(), x1.var(ddof=1), x2.var(ddof=1)
    v = ((n - 1) * v1 + (n - 1) * v2) / (2 * n - 2)
    return regla(-mu, mu, 1.0, s2 * s2, pi), regla(m1, m2, v, v, pi), regla(m1, m2, v1, v2, pi), (m1, m2, v, v1, v2), (x1, x2)


def _resultados(p):
    B, L, Q, (m1, m2, v, v1, v2), _x = _reglas(p)
    t = (-p["mu"], p["mu"], 1.0, p["s2"], p["pi1"])
    fb, fl = fronteras(B), fronteras(L)
    return {"δ₁ − δ₂ de Bayes en x = 0": float(B[2]), "frontera lineal estimada": float(fl[0]) if fl else 0.0,
            "fronteras de la regla de Bayes": float(len(fb)), "error de Bayes": error(B, *t), "error de la regla lineal": error(L, *t),
            "error de la regla cuadrática": error(Q, *t), "varianza común estimada": float(v)}


def _vertical(xs, alto):
    xs = [x for x in xs if abs(x) < 6] or [np.nan]
    return F.verticales(xs, [alto] * len(xs))


def _curvas(p):
    B, L, Q, est, (x1, x2) = _reglas(p)
    r = _resultados(p)
    pie = (f"error de Bayes: {100 * r['error de Bayes']:.1f}%\nerror de la regla lineal: {100 * r['error de la regla lineal']:.1f}%\n"
           f"error de la cuadrática: {100 * r['error de la regla cuadrática']:.1f}%")
    if p["vista"] >= 0.5:
        h1, h2 = (np.histogram(x, bins=28, range=(-7, 7))[0] for x in (x1, x2))
        b = np.linspace(-7, 7, 29)
        alto = float(max(h1.max(), h2.max())) * 1.05
        cont = lambda h: (np.repeat(b, 2), np.concatenate([[0.0], np.repeat(h, 2), [0.0]]))
        return {"lineas": {"muestra de la clase 1": (*cont(h1), config.VERDE), "muestra de la clase 2": (*cont(h2), config.ROJO),
                           "frontera de Bayes": (*_vertical(fronteras(B), alto), config.GRIS), "frontera lineal estimada": (*_vertical(fronteras(L), alto), config.AZUL)},
                "anotacion": pie}
    g = np.linspace(-6, 6, 400)
    f1, f2 = D.normal(g, -p["mu"], 1.0), D.normal(g, p["mu"], p["s2"])
    alto = float(max(f1.max(), f2.max())) * 1.05
    return {"lineas": {"densidad de la clase 1": (g, f1, config.VERDE), "densidad de la clase 2": (g, f2, config.ROJO),
                       "frontera de Bayes": (*_vertical(fronteras(B), alto), config.GRIS)}, "anotacion": pie}


def _ecuaciones_calibradas(p):
    B, L, Q, (m1, m2, v, v1, v2), _x = _reglas(p)
    r = _resultados(p)
    return [f"f_1 = N({-p['mu']:g},\\; 1), \\quad f_2 = N({p['mu']:g},\\; {p['s2']:g}^2), \\qquad \\pi_1 = {p['pi1']:g}",
            f"\\hat\\mu_1 = {m1:.3f}, \\quad \\hat\\mu_2 = {m2:.3f}, \\quad \\hat\\sigma^2 = {v:.3f}",
            f"\\hat\\delta_1(x) - \\hat\\delta_2(x) = {L[1]:.3f}\\,x {L[2]:+.3f} \\quad \\Rightarrow \\quad x = {r['frontera lineal estimada']:.3f}",
            f"\\text{{error: }} {r['error de Bayes']:.4f} \\;(\\text{{Bayes}}), \\quad {r['error de la regla lineal']:.4f} \\;(\\text{{lineal}}), \\quad {r['error de la regla cuadrática']:.4f} \\;(\\text{{cuadrática}})"]


_P0 = {"mu": 1.25, "s2": 1.0, "pi1": 0.5, "n": 20.0, "semilla": 15.0, "vista": 0.0}


def _v_figura():
    """La figura 4.4: frontera de Bayes en 0 y error del 10,6%; y el 11,1% publicado cae en el rango de las reglas con 20 datos por clase."""
    e = np.array([_resultados(dict(_P0, semilla=s))["error de la regla lineal"] for s in range(1, 61)])
    r = _resultados(_P0)
    return np.allclose(fronteras(_reglas(_P0)[0]), [0.0]) and round(100 * r["error de Bayes"], 1) == 10.6 and e.min() >= r["error de Bayes"] - 1e-12 and e.min() < 0.111 < e.max(), \
        f"error de Bayes {100 * r['error de Bayes']:.2f}%; la regla lineal, entre {100 * e.min():.2f}% y {100 * e.max():.2f}% en 60 muestras (publicado 11,1%)"


def _v_bayes_optima():
    """Entre miles de fronteras ninguna yerra menos que la de Bayes; y la frontera es donde π₁f₁ = π₂f₂."""
    peor, cruce = 1.0, 0.0
    for mu, pi in ((1.25, 0.5), (1.25, 0.8), (0.5, 0.3)):
        B = regla(-mu, mu, 1.0, 1.0, pi)
        eb = error(B, -mu, mu, 1.0, 1.0, pi)
        c = fronteras(B)[0]
        cruce = max(cruce, abs(pi * float(D.normal(c, -mu, 1.0)) - (1 - pi) * float(D.normal(c, mu, 1.0))))
        k = np.linspace(-5, 5, 4001)
        ek = pi * (1 - D.cdf_normal(k, -mu, 1.0)) + (1 - pi) * D.cdf_normal(k, mu, 1.0)
        peor = min(peor, float(ek.min()) - eb)
    return peor > -1e-12 and cruce < 1e-12, f"12 003 fronteras probadas: ninguna baja del error de Bayes (la mejor queda {peor:.0e} por encima)"


def _v_posteriori():
    """Elegir la mayor δ es elegir la mayor probabilidad posterior (4.15), también con varianzas distintas."""
    x, dif = np.linspace(-6, 6, 2401), 0
    for mu, s2, pi in ((1.25, 1.0, 0.5), (1.25, 2.0, 0.5), (0.75, 0.5, 0.3)):
        a, b, c = regla(-mu, mu, 1.0, s2 * s2, pi)
        f1, f2 = pi * D.normal(x, -mu, 1.0), (1 - pi) * D.normal(x, mu, s2)
        dif += int(np.sum((a * x * x + b * x + c > 1e-9) != (f1 > f2 * (1 + 1e-9))))
    return dif == 0, "7203 puntos: la clase de mayor δ es siempre la de mayor π·f"


def _v_error_simulado():
    """El error exacto frente a 400 000 observaciones nuevas clasificadas, con varianzas y prioris desiguales."""
    p = dict(_P0, s2=2.0, pi1=0.4, n=20.0)
    B, L, Q, _e, _x = _reglas(p)
    g, n = np.random.default_rng(11), 400000
    uno = g.random(n) < 0.4
    z = g.standard_normal(n)
    x = np.where(uno, -1.25 + z, 1.25 + 2.0 * z)
    peor, r = 0.0, _resultados(p)
    for (a, b, c), k in ((B, "error de Bayes"), (L, "error de la regla lineal"), (Q, "error de la regla cuadrática")):
        f = float(np.mean((a * x * x + b * x + c > 0) != uno))
        peor = max(peor, abs(f - r[k]) / math.sqrt(r[k] * (1 - r[k]) / n))
    return peor < 4, f"los tres errores exactos difieren de los simulados como mucho {peor:.1f} errores estándar"


def _v_varianza_sesgo():
    """Con varianza común gana la lineal en media; con σ₂ = 2 y muestras grandes gana la cuadrática (sección 4.4.3)."""
    def medias(s2, n):
        v = [_resultados(dict(_P0, s2=s2, n=float(n), semilla=float(s))) for s in range(1, 61)]
        return tuple(float(np.mean([w[k] for w in v])) for k in ("error de la regla lineal", "error de la regla cuadrática"))
    a, b = medias(1.0, 10), medias(2.0, 100)
    return a[0] < a[1] and b[1] < b[0], f"σ₂ = 1, n = 10: lineal {100 * a[0]:.2f}% y cuadrática {100 * a[1]:.2f}%; σ₂ = 2, n = 100: {100 * b[0]:.2f}% y {100 * b[1]:.2f}%"


MODELO = Modelo(
    id="e189", nivel=16, nombre="Análisis discriminante lineal y cuadrático",
    xlabel="$x$", ylabel="Densidad (o número de observaciones)",
    parametros=[
        Parametro("mu", _P0["mu"], 0.25, 2.5, 0.25, "Media de la clase 2 (la de la 1, con signo menos)", grupo="clases", unidad="", definicion="la media de la clase 2 es μ y la de la clase 1, −μ"),
        Parametro("s2", _P0["s2"], 0.5, 2.0, 0.25, "Desviación de la clase 2", grupo="clases", unidad="", definicion="desviación estándar de la clase 2; la de la clase 1 es 1"),
        Parametro("pi1", _P0["pi1"], 0.1, 0.9, 0.05, "Probabilidad previa de la clase 1", grupo="clases", unidad="", definicion="proporción de la clase 1 en la población, que las reglas conocen"),
        Parametro("n", _P0["n"], 5, 100, 5, "Observaciones por clase", grupo="muestra", unidad="datos", definicion="tamaño de la muestra de entrenamiento en cada clase"),
        Parametro("semilla", _P0["semilla"], 1, 60, 1, "Muestra (semilla)", grupo="muestra", unidad="", definicion="qué muestra de entrenamiento se usa"),
        Parametro("vista", _P0["vista"], 0, 1, 1, "Gráfico (0 densidades, 1 muestra)", grupo="gráfico", unidad="", definicion="con 0, las dos densidades; con 1, los histogramas de la muestra"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si se conoce cómo se distribuye una medida en cada clase, ¿dónde se pone la frontera para equivocarse lo menos posible, y cuánto se pierde al estimarla?",
        contexto="En vez de modelar directamente la probabilidad de la clase, el análisis discriminante modela la medida dentro de cada clase y le da la vuelta con el teorema de Bayes.",
        autores="Exposición de James, Witten, Hastie y Tibshirani (2023), secciones 4.4.1 y 4.4.3.",
        supuestos=["En cada clase la variable es normal.", "La regla lineal supone la misma varianza en las dos clases; la cuadrática, no.", "Las probabilidades previas se conocen."],
        variables=[("f_k, μ_k, σ_k", "densidad, media y desviación de la clase k — exógenas"), ("π_k", "probabilidad previa — exógena"),
                   ("δ_k(x)", "función discriminante — endógena"), ("n", "observaciones por clase — exógena")],
        ecuaciones=[
            Ecuacion("Pr(Y = k\\,|\\,X = x) = \\frac{\\pi_k\\,f_k(x)}{\\sum_{l=1}^{K}\\pi_l\\,f_l(x)}", "probabilidad posterior", "el teorema de Bayes: cuánto pesa cada clase en x",
                     Fuente(9795, "142", 153, "for an observation that comes from the kth class", "posterior"), "(4.15)", relacion="literal"),
            Ecuacion("\\delta_k(x) = x \\cdot \\frac{\\mu_k}{\\sigma^2} - \\frac{\\mu_k^2}{2\\,\\sigma^2} + \\log(\\pi_k)", "función discriminante lineal",
                     "con varianza común, lo que se compara entre clases es lineal en x",
                     Fuente(9795, "143", 154, "this is equivalent to", "discriminante lineal"), "(4.18)", relacion="literal"),
            Ecuacion("x = \\frac{\\mu_1 + \\mu_2}{2}", "frontera con previas iguales", "el punto medio de las dos medias",
                     Fuente(9795, "143", 154, "The Bayes decision boundary is the point for which", "frontera"), "(4.19)", relacion="literal"),
            Ecuacion("x = \\frac{\\mu_1 + \\mu_2}{2} + \\frac{\\sigma^2}{\\mu_2 - \\mu_1}\\,\\log\\frac{\\pi_1}{\\pi_2}", "frontera con previas distintas", "la clase más frecuente empuja la frontera hacia la otra",
                     Fuente(9795, "143", 154, "The Bayes decision boundary is the point for which", "frontera"), "(4.18)", relacion="algebra",
                     pasos="se igualan δ₁(x) y δ₂(x) de (4.18): x(μ₂ − μ₁)/σ² = (μ₂² − μ₁²)/(2σ²) + log(π₁/π₂), y se despeja x"),
            Ecuacion("\\hat\\mu_k = \\frac{1}{n_k}\\,\\sum_{i:\\,y_i = k} x_i, \\qquad \\hat\\sigma^2 = \\frac{1}{n-K}\\,\\sum_{k=1}^{K}\\,\\sum_{i:\\,y_i = k}(x_i - \\hat\\mu_k)^2", "estimaciones",
                     "la media de cada clase y la varianza común ponderada",
                     Fuente(9795, "144", 155, "a weighted average of the sample variances for each of the", "estimaciones"), "(4.20)", relacion="literal"),
            Ecuacion("\\delta_k(x) = -\\frac{(x-\\mu_k)^2}{2\\,\\sigma_k^2} - \\log \\sigma_k + \\log \\pi_k", "función discriminante cuadrática", "si cada clase tiene su varianza, queda un término en x² y puede haber dos fronteras",
                     Fuente(9795, "152", 163, "Under this assumption, the Bayes classifier assigns an obser", "discriminante cuadrática"), "(4.28)", relacion="algebra",
                     pasos="es (4.28) con una sola variable: Σ_k = σ_k² y ½ log|Σ_k| = log σ_k")],
        derivacion=["p_k(x) > p_l(x) \\quad \\Leftrightarrow \\quad \\pi_k\\,f_k(x) > \\pi_l\\,f_l(x)",
                    "\\log(\\pi_k\\,f_k(x)) = \\log \\pi_k - \\log(\\sqrt{2\\pi}\\,\\sigma) - \\frac{x^2}{2\\,\\sigma^2} + x \\cdot \\frac{\\mu_k}{\\sigma^2} - \\frac{\\mu_k^2}{2\\,\\sigma^2}",
                    "\\text{lo común a las clases se quita: } \\quad \\delta_k(x) = x \\cdot \\frac{\\mu_k}{\\sigma^2} - \\frac{\\mu_k^2}{2\\,\\sigma^2} + \\log \\pi_k",
                    "\\pi_1 = \\pi_2,\\; \\delta_1(x) = \\delta_2(x) \\quad \\Rightarrow \\quad x = \\frac{\\mu_1^2 - \\mu_2^2}{2\\,(\\mu_1 - \\mu_2)} = \\frac{\\mu_1 + \\mu_2}{2}"],
        intuicion="La frontera está donde las dos densidades, ponderadas por lo frecuente que es cada clase, se cruzan. Ningún método puede bajar del error de Bayes, que es el solapamiento; "
                  "estimar los parámetros añade un poco más.",
        equilibrio="Con la misma varianza la regla de Bayes es una sola frontera; con varianzas distintas son dos, y la clase más dispersa se queda con los dos extremos; si una clase es muy frecuente puede no haber ninguna.",
        limitaciones=["Si las clases no son normales, la regla puede no ser óptima.", "La cuadrática estima más parámetros y con pocos datos varía más.",
                      "La lineal se equivoca por sistema cuando las varianzas son muy distintas.",
                      "La muestra de entrenamiento se simula: la de la obra no está publicada."],
        evolucion="La densidad normal es la de e182. Mover el umbral en vez de usar la mayor probabilidad da la curva ROC (e237); una frontera que no supone normalidad, en e238.",
        fuentes=[Fuente(9795, "142", 153, "has the lowest possible", "el clasificador de Bayes"),
                 Fuente(9795, "144", 155, "Sometimes we have knowledge of the class membership probabili", "previas conocidas"),
                 Fuente(9795, "145", 156, "How well does the LDA classifier perform on this data", "errores del ejemplo"),
                 Fuente(9795, "153", 164, "The answer lies in the bias-variance trade-off", "lineal o cuadrática")],
        graficos=[FuenteGrafica("reproduce", Fuente(9795, "144", 155, "Two one-dimensional normal density functions are shown", "densidades y frontera"),
                                "FIGURE 4.4", "x en el horizontal y densidad en el vertical (panel izquierdo)", "las dos densidades y la frontera de Bayes, con los valores de la obra en la base"),
                  FuenteGrafica("reproduce", Fuente(9795, "144", 155, "The solid", "muestra y fronteras"),
                                "FIGURE 4.4", "x en el horizontal y número de observaciones en el vertical (panel derecho)",
                                "los histogramas de la muestra de cada clase, la frontera de Bayes y la lineal estimada")],
    ),
    escenarios=[
        Escenario("muestra", "la muestra de 20 por clase y su frontera", {"vista": 1.0},
                  "La frontera estimada queda cerca de la de Bayes y el error apenas sube: con una variable y 20 datos por clase se estima bien el punto medio.",
                  cadena=["20 datos por clase", "medias y varianza estimadas", "frontera en el punto medio estimado", "error un poco mayor que el de Bayes"],
                  fuente=Fuente(9795, "145", 156, "The right-hand panel of Figure 4.4 displays a histogram", "la muestra")),
        Escenario("previas_distintas", "la clase 1 es el 80% de la población", {"pi1": 0.8},
                  "La frontera se mueve a la derecha: hay que ver un valor bastante alto para creer que la observación es de la clase rara.",
                  cadena=["↑π₁", "↑δ₁(x) para todo x", "la frontera se aleja de la clase 1", "más valores se asignan a la clase 1"],
                  fuente=Fuente(9795, "143", 154, "The Bayes decision boundary is the point for which", "previas")),
        Escenario("varianzas_distintas", "la clase 2 es el doble de dispersa, con muchos datos", {"s2": 2.0, "n": 100.0},
                  "La regla de Bayes tiene dos fronteras: a la izquierda del todo también gana la clase 2. La lineal no puede hacerlo y yerra más que la cuadrática.",
                  cadena=["σ₂ > σ₁", "queda un término en x²", "dos fronteras", "la lineal arrastra sesgo"],
                  fuente=Fuente(9795, "153", 164, "the variance of the classifier is not a major concern", "cuadrática")),
    ],
    verificaciones=[
        Verificacion("la figura 4.4: frontera 0, errores 10,6% y 11,1%", _v_figura),
        Verificacion("ninguna frontera mejora a la de Bayes", _v_bayes_optima),
        Verificacion("mayor δ es mayor probabilidad posterior", _v_posteriori),
        Verificacion("errores exactos frente a simulados", _v_error_simulado),
        Verificacion("lineal o cuadrática: sesgo y varianza", _v_varianza_sesgo),
    ],
)

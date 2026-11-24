"""simuladores/estadistica/modelos/nivel_15/e177_transformada_inversa.py — sacar valores al azar de una distribución (sección XV).

De una uniforme a cualquier distribución (Blitzstein y Hwang, sección 5.3; Greenberg, sección 5.3):
  transformada inversa   X = F⁻¹(U):   Rayleigh √(−2 log(1−U));   logística log(U/(1−U))
  aceptación-rechazo     se propone y ~ g y se acepta si u ≤ f(y)/[c·g(y)]:   Beta(3, 3) con g uniforme y c = 1,875
Reúne los temas e173 (números pseudoaleatorios y semillas), e177 y e178 (aceptación-rechazo) del temario.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _figuras as F
import config

_C = 1.875                                                        # el máximo de la densidad Beta(3, 3), en 1/2


def _f_beta(x):
    return 30 * x ** 2 * (1 - x) ** 2


# caso: (nombre, densidad, función de distribución, inversa o None, media, desviación, rango del dibujo)
_CASOS = {
    1: ("Rayleigh", lambda x: x * np.exp(-x ** 2 / 2), lambda x: 1 - np.exp(-x ** 2 / 2), lambda u: np.sqrt(-2 * np.log1p(-u)),
        math.sqrt(math.pi / 2), math.sqrt(2 - math.pi / 2), (0.0, 5.0)),
    2: ("logística", lambda x: np.exp(-x) / (1 + np.exp(-x)) ** 2, lambda x: 1 / (1 + np.exp(-x)), lambda u: np.log(u / (1 - u)),
        0.0, math.pi / math.sqrt(3), (-8.0, 8.0)),
    3: ("Beta(3, 3)", _f_beta, lambda x: 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5, None, 0.5, math.sqrt(1 / 28), (0.0, 1.0)),
}


@lru_cache(maxsize=128)
def _sortear(caso, n, semilla):
    """(valores obtenidos, proporción de propuestas aceptadas) con n números uniformes (o n propuestas)."""
    g = np.random.default_rng(semilla)
    inv = _CASOS[caso][3]
    if inv is not None:
        return inv(g.random(n)), 1.0
    y, u = g.random((2, n))
    ok = u <= _f_beta(y) / _C
    return y[ok], float(ok.mean())


def _leer(p):
    caso = min(3, max(1, int(round(p["caso"]))))
    x, a = _sortear(caso, int(round(p["n"])), int(round(p["semilla"])))
    return caso, x, a, p["u"]


def _generado(caso, u):
    """(valor que da la u elegida, probabilidad de aceptarlo)."""
    inv = _CASOS[caso][3]
    return (float(inv(np.array(u))), 1.0) if inv is not None else (u, float(_f_beta(u) / _C))


def _resultados(p):
    caso, x, a, u = _leer(p)
    _nom, _f, cdf, _inv, m, s, _r = _CASOS[caso]
    v = np.sort(cdf(x))
    n = len(v)
    i = np.arange(1, n + 1)
    y, pa = _generado(caso, u)
    return {"valores obtenidos": float(n), "proporción de propuestas aceptadas": a, "media de los valores": float(x.mean()), "media de la distribución": m,
            "desviación de los valores": float(x.std()), "desviación de la distribución": s,
            "distancia máxima a F": float(max((i / n - v).max(), (v - (i - 1) / n).max())),
            "valor que da la u elegida": y, "probabilidad de aceptarlo": pa}


def _curvas(p):
    caso, x, a, u = _leer(p)
    nom, f, _cdf, inv, _m, _s, (lo, hi) = _CASOS[caso]
    y, pa = _generado(caso, u)
    hx, hy = F.histograma(x, lo, hi, 25 if caso == 3 else 40)
    g = np.linspace(lo, hi, 300)
    r = _resultados(p)
    lineas = {f"histograma de {len(x)} valores": (hx, hy, config.AZUL2), f"densidad {nom}": (g, f(g), config.ROJO)}
    if inv is None:
        lineas["$c\\,g(y)$ = 1.875"] = (np.array([0.0, 1.0]), np.array([_C, _C]), config.DORADO)
        lineas["propuesta $y$"] = (np.array([y, y]), np.array([0.0, _C]), config.GRIS)
        marca, nota = [(y, float(f(y)), f"{float(f(y)):.4f}")], f"y = {u:.2f} se acepta con probabilidad {pa:.4f}"
    else:
        marca, nota = [(y, float(f(np.array(y))), f"$F^{{-1}}$({u:g}) = {y:.2f}")], f"u = {u:.2f} da x = {y:.3f}"
    return {"lineas": lineas, "puntos": marca,
            "anotacion": (f"{nota}\n"
                          f"media {r['media de los valores']:.3f} (verdad {r['media de la distribución']:.3f})\n"
                          f"aceptadas: {100 * a:.1f}%")}


def _ecuaciones_calibradas(p):
    caso, x, a, u = _leer(p)
    y, pa = _generado(caso, u)
    r = _resultados(p)
    if caso == 1:
        uno = f"F(x) = 1 - e^{{-x^2/2}}, \\qquad F^{{-1}}({u:g}) = \\sqrt{{-2\\,\\log(1-{u:g})}} = {y:.4f}"
    elif caso == 2:
        uno = f"F(x) = \\frac{{e^x}}{{1+e^x}}, \\qquad F^{{-1}}({u:g}) = \\log\\frac{{{u:g}}}{{1-{u:g}}} = {y:.4f}"
    else:
        uno = f"\\frac{{f({u:g})}}{{c\\,g({u:g})}} = \\frac{{{30 * u * u * (1 - u) ** 2:.4f}}}{{1.875}} = {pa:.4f}"
    return [uno, f"\\text{{aceptadas: }} {a:.4f} \\quad (1/c = {1.0 if caso < 3 else 1 / _C:.4f})",
            f"\\bar x = {r['media de los valores']:.4f} \\quad \\text{{frente a }} {r['media de la distribución']:.4f}"]


_P0 = {"caso": 1.0, "n": 5000.0, "u": 0.15, "semilla": 1.0}


def _v_inversas():
    """F(F⁻¹(u)) = u en una malla, y la derivada numérica de F es la densidad."""
    u, peor = np.linspace(0.001, 0.999, 999), 0.0
    for c in (1, 2):
        _n, f, cdf, inv, _m, _s, _r = _CASOS[c]
        x, h = inv(u), 1e-5
        peor = max(peor, float(np.abs(cdf(x) - u).max()), float(np.abs((cdf(x + h) - cdf(x - h)) / (2 * h) - f(x)).max()))
    return peor < 1e-8, f"Rayleigh y logística: F(F⁻¹(u)) = u y F' = f, error máximo {peor:.0e}"


def _v_greenberg():
    """Beta(3, 3): máximo 1,875 en 1/2, f(0,15) = 0,4877 aceptada con 0,2601 y aceptación media 1/c = 0,5333."""
    x = np.linspace(0, 1, 100001)
    f = _f_beta(x)
    a = np.mean([_sortear(3, 50000, s)[1] for s in range(1, 5)])
    ok = abs(f.max() - 1.875) < 1e-9 and abs(x[np.argmax(f)] - 0.5) < 1e-9 and abs(_f_beta(0.15) - 0.4877) < 5e-5
    return ok and abs(_f_beta(0.15) / _C - 0.2601) < 5e-5 and abs(a - 0.5333) < 4 * math.sqrt(0.25 / 200000), \
        f"f(0,15) = {_f_beta(0.15):.4f}, aceptada con {_f_beta(0.15) / _C:.4f}; de 200 000 propuestas se acepta {a:.4f} (0,5333)"


def _v_ajuste():
    """Media, desviación y distancia de Kolmogórov de 50 000 valores frente a la distribución, en los tres casos."""
    texto, bien = [], True
    for c in (1, 2, 3):
        x, _a = _sortear(c, 50000, 5)
        _n, _f, cdf, _i, m, s, _r = _CASOS[c]
        v, n = np.sort(cdf(x)), len(x)
        k = math.sqrt(n) * float(max((np.arange(1, n + 1) / n - v).max(), (v - np.arange(n) / n).max()))
        bien = bien and abs(x.mean() - m) < 4 * s / math.sqrt(n) and abs(x.std() / s - 1) < 0.02 and k < 1.95
        texto.append(f"{_CASOS[c][0]} √n·D = {k:.2f}")
    return bien, "; ".join(texto) + " (por debajo de 1,95)"


def _v_rechazo_normal():
    """El segundo ejemplo de Greenberg: N(0, 1) con propuesta exponencial. c = √(e/2π) = 0,6577 domina a f en y > 0, donde f
    integra 1/2: la probabilidad de aceptar es 0,5/c = 0,7602 (la obra imprime 1/c = 0,6577, que es c)."""
    g, n = np.random.default_rng(53), 200000
    y = -np.log(g.random(n))
    f = np.exp(-y ** 2 / 2) / math.sqrt(2 * math.pi)
    c = math.sqrt(math.e / (2 * math.pi))                            # sup de f(y)/e^{−y} en y > 0, en y = 1
    malla = np.linspace(0, 10, 100001)
    sup = float((np.exp(-malla ** 2 / 2 + malla) / math.sqrt(2 * math.pi)).max())
    ok = g.random(n) <= f / (c * np.exp(-y))
    z = y[ok] * np.where(g.random(int(ok.sum())) <= 0.5, 1, -1)
    return abs(sup - c) < 1e-9 and abs(z.mean()) < 4 / math.sqrt(len(z)) and abs(z.std() - 1) < 0.01 and abs((np.abs(z) <= 1.96).mean() - 0.95) < 0.003 and abs(len(z) / n - 0.5 / c) < 0.004, \
        f"c = √(e/2π) = {c:.4f}; se acepta {len(z) / n:.4f} (0,5/c = {0.5 / c:.4f}); los {len(z)} valores tienen media {z.mean():.3f}, desviación {z.std():.3f} y 95% dentro de ±1,96"


def _v_semilla():
    """Pseudoaleatorios: la misma semilla repite los números; dos semillas distintas, no."""
    a, b = np.random.default_rng(7).random(100), np.random.default_rng(7).random(100)
    c = np.random.default_rng(8).random(100)
    r = float(np.corrcoef(a, c)[0, 1])
    return bool(np.array_equal(a, b)) and not np.array_equal(a, c) and abs(r) < 0.4, f"semilla 7 dos veces: idénticos; semillas 7 y 8: correlación {r:.2f}"


MODELO = Modelo(
    id="e177", nivel=15, nombre="Transformada inversa y aceptación-rechazo",
    xlabel="Valor generado", ylabel="Densidad",
    parametros=[
        Parametro("caso", _P0["caso"], 1, 3, 1, "Distribución (1 Rayleigh, 2 logística, 3 Beta(3, 3))", grupo="método", unidad="",
                  definicion="las dos primeras por transformada inversa; la tercera, por aceptación-rechazo"),
        Parametro("n", _P0["n"], 500, 50000, 500, "Números uniformes (o propuestas) n", grupo="simulación", unidad="sorteos", definicion="cuántas veces se sortea"),
        Parametro("u", _P0["u"], 0.01, 0.99, 0.01, "Uniforme que se sigue u", grupo="simulación", unidad="", definicion="un valor de la uniforme cuyo recorrido se muestra"),
        Parametro("semilla", _P0["semilla"], 1, 60, 1, "Semilla", grupo="simulación", unidad="", definicion="punto de partida del generador: la misma semilla repite los mismos números"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si el ordenador solo sabe dar números uniformes entre 0 y 1, ¿cómo se obtienen valores de cualquier otra distribución?",
        contexto="Los generadores producen números pseudoaleatorios: un algoritmo determinista cuyos resultados parecen al azar y que, con la misma semilla, se repiten. Todo lo "
                 "demás se fabrica con ellos.",
        autores="Blitzstein y Hwang llaman al resultado la universalidad de la uniforme; el método de aceptación-rechazo se toma de Greenberg (2007).",
        supuestos=["El generador da uniformes independientes en (0, 1).", "Inversa: F es continua y estrictamente creciente.", "Rechazo: f(y) ≤ c·g(y) en todo el soporte."],
        variables=[("U", "uniforme en (0, 1)"), ("F, F⁻¹", "función de distribución y su inversa"), ("f, g, c", "densidad objetivo, propuesta y constante que la domina"),
                   ("n, semilla, u", "exógenas")],
        ecuaciones=[
            Ecuacion("X = F^{-1}(U) \\quad \\Rightarrow \\quad X \\text{ tiene función de distribución } F", "universalidad de la uniforme", "la u se lee como un percentil y F⁻¹ da el valor que le toca",
                     Fuente(9802, "224", 241, "Then X is an r.v. with CDF F", "transformada inversa"), "Theorem 5.3.1", relacion="literal"),
            Ecuacion("F^{-1}(u) = \\log\\left(\\frac{u}{1-u}\\right)", "logística", "se despeja x de u = eˣ/(1 + eˣ)",
                     Fuente(9802, "226", 243, "Suppose we have U ∼ Unif(0, 1) and wish to generate a Logistic r.v", "logística"), "s. n.", relacion="literal"),
            Ecuacion("F^{-1}(u) = \\sqrt{-2\\,\\log(1-u)}", "Rayleigh", "se despeja x de u = 1 − e^{−x²/2}",
                     Fuente(9802, "228", 245, "with Rayleigh PDF for comparison", "Rayleigh"), "s. n.", relacion="literal"),
            Ecuacion("\\text{aceptar } y \\text{ si } u \\leq \\frac{f(y)}{c\\,g(y)}, \\qquad f(y) \\leq c\\,g(y)", "aceptación-rechazo", "donde la propuesta se queda corta se acepta más; donde sobra, menos",
                     Fuente(776, "66", 81, "Return y as a draw from", "regla de aceptación"), "s. n.", relacion="literal"),
            Ecuacion("\\int P(u \\leq f(y)/cg(y) \\,|\\, y)\\,g(y)\\,dy = \\frac{1}{c}", "probabilidad de aceptar", "cuanto más ajustada la tapa, menos se desperdicia",
                     Fuente(776, "67", 82, "is the probability that a generated value of y is accepted", "probabilidad de aceptar"), "s. n.", relacion="literal")],
        derivacion=["P(X \\leq x) = P(F^{-1}(U) \\leq x) = P(U \\leq F(x)) = F(x)",
                    "u = 1 - e^{-x^2/2} \\quad \\Rightarrow \\quad x = \\sqrt{-2\\,\\log(1-u)}",
                    "h[y \\,|\\, u \\leq f(y)/cg(y)] = \\frac{[f(y)/cg(y)]\\,g(y)}{(1/c)\\int f(y)\\,dy} = f(y)",
                    "f(y) = 30\\,y^2(1-y)^2 \\quad \\Rightarrow \\quad \\max f = f(1/2) = 1.875 = c"],
        intuicion="Repartir los números del 0 al 1 por igual es repartir percentiles; F⁻¹ traduce cada percentil al valor que lo ocupa. Si F no se puede invertir, se lanzan puntos "
                  "bajo una tapa que cubre la densidad y se guardan los que caen por debajo.",
        equilibrio="Con n grande el histograma se pega a la densidad; la proporción aceptada, a 1/c.",
        limitaciones=["Sin F⁻¹ en forma cerrada la inversa exige resolver una ecuación por valor.", "En varias dimensiones la tapa es difícil de ajustar y se rechaza casi todo: ahí entra la cadena de Markov (e170).",
                      "Los números son pseudoaleatorios: se repiten con la semilla."],
        evolucion="Es el motor de todas las simulaciones del laboratorio. Si además no se conoce la constante de f ni una buena propuesta, se usa Metropolis-Hastings (e170).",
        fuentes=[Fuente(9802, "225", 242, "A percentile is also called a quantile", "F⁻¹ es la función de cuantiles"),
                 Fuente(776, "67", 82, "because rejected values use computer time without adding to the sample", "elegir c"),
                 Fuente(9802, "30", 47, "since there is an underlying deterministic algorithm", "pseudoaleatorios")],
        graficos=[FuenteGrafica("reproduce", Fuente(9802, "228", 245, "with Rayleigh PDF for comparison", "histograma y densidad"),
                                "FIGURE 5.8", "valor en el horizontal y densidad en el vertical",
                                "el histograma de los valores transformados y la densidad de Rayleigh, superpuestos en lugar de en dos paneles; con caso 2, los de la logística (figura 5.7)"),
                  FuenteGrafica("reproduce", Fuente(776, "68", 83, "Target and proposal density to sample from Beta(3, 3)", "objetivo y tapa"),
                                "Figure 5.1", "y en el horizontal y densidad en el vertical",
                                "con caso 3: la densidad Beta(3, 3), la tapa c·g = 1,875 y la propuesta y = 0,15 con su altura 0,4877; se añade el histograma de los aceptados")],
    ),
    escenarios=[
        Escenario("logistica", "la logística", {"caso": 2.0},
                  "La misma u = 0,15 da ahora −1,73: es el percentil 15 de la logística. El histograma de log(u/(1−u)) sigue su densidad.",
                  cadena=["U uniforme", "se lee como percentil", "log(u/(1−u))", "valores logísticos"],
                  fuente=Fuente(9802, "226", 243, "the transformed numbers should follow a Logistic distribution", "logística")),
        Escenario("rechazo", "la Beta(3, 3) por aceptación-rechazo", {"caso": 3.0},
                  "La propuesta 0,15 se acepta solo con probabilidad 0,26: ahí la uniforme propone más de lo que la beta necesita. En conjunto se acepta el 53%.",
                  cadena=["se propone y uniforme", "se compara con f(y)/c", "se rechazan sobre todo los extremos", "lo aceptado es Beta(3, 3)"],
                  fuente=Fuente(776, "67", 82, "are accepted with low probability to compensate for the oversampling", "y = 0,15")),
        Escenario("mas_sorteos", "cincuenta mil sorteos", {"n": 50000.0},
                  "El histograma casi no se distingue de la densidad y la distancia máxima a F baja a la tercera parte, como la raíz de n.",
                  cadena=["↑n", "histograma más liso", "↓ distancia a F (1/√n)", "media cerca de la verdadera"],
                  fuente=Fuente(9802, "228", 245, "look very similar to the Rayleigh PDF, as predicted by", "muchos sorteos")),
    ],
    verificaciones=[
        Verificacion("las inversas y las densidades", _v_inversas),
        Verificacion("Beta(3, 3): las cifras de Greenberg", _v_greenberg),
        Verificacion("los valores siguen la distribución", _v_ajuste),
        Verificacion("N(0, 1) con propuesta exponencial", _v_rechazo_normal),
        Verificacion("la semilla repite los números", _v_semilla),
    ],
)

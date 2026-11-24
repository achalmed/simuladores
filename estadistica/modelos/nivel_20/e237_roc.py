"""simuladores/estadistica/modelos/nivel_20/e237_roc.py — matriz de confusión, umbral y curva ROC (sección XX).

Dos clases normales con varianza 1 y medias separadas d (el discriminante lineal de James, Witten, Hastie y Tibshirani, sección 4.4):
  se dice «+» si Pr(+ | x) > t      verdaderos positivos VP/P, falsos positivos FP/N, valor predictivo positivo VP/P*
  curva ROC: VP = 1 − Φ(Φ⁻¹(1 − FP) − d)          AUC = Φ(d/√2)
Reúne los temas e236 (precisión, exhaustividad y F1) y e237 del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

Phi = D.cdf_normal


def frontera(d, pi, t):
    """x a partir del cual Pr(+ | x) > t, con − ~ N(0, 1) y + ~ N(d, 1)."""
    return d / 2 + (np.log(t / (1 - t)) + math.log((1 - pi) / pi)) / d


def tasas(d, pi, t):
    """(sensibilidad, falsos positivos) con el umbral t de la probabilidad posterior."""
    c = frontera(d, pi, t)
    return 1 - Phi(c - d), 1 - Phi(c)


def medidas(vn, fn, fp, vp):
    """Las de la tabla 4.7 a partir de la matriz de confusión: (falsos positivos, verdaderos positivos, valor predictivo + y −, error)."""
    return fp / (fp + vn), vp / (vp + fn), vp / (vp + fp), vn / (vn + fn), (fp + fn) / (vn + fn + fp + vp)


def f1(precision, exhaustividad):
    """Media armónica de la precisión y la exhaustividad (sensibilidad); 0 si las dos son 0."""
    s = precision + exhaustividad
    return 2 * precision * exhaustividad / s if s > 0 else 0.0


def _matriz(p):
    """(VN, FN, FP, VP) esperados por cada 10 000 casos."""
    d, pi, t = p["d"], p["pi"] / 100, p["t"]
    s, f = (float(v) for v in tasas(d, pi, t))
    P, N = 10000 * pi, 10000 * (1 - pi)
    return N * (1 - f), P * (1 - s), N * f, P * s


def _resultados(p):
    d = p["d"]
    vn, fn, fp, vp = _matriz(p)
    tot = vp + fp
    return {"tasa de verdaderos positivos (sensibilidad)": vp / (vp + fn), "tasa de falsos positivos": fp / (fp + vn),
            "valor predictivo positivo (precisión)": vp / tot if tot > 1e-12 else 0.0, "valor predictivo negativo": vn / (vn + fn),
            "F1": f1(vp / tot if tot > 1e-12 else 0.0, vp / (vp + fn)), "error total": (fp + fn) / 10000, "AUC": float(Phi(d / math.sqrt(2))), "señalados por cada 10 000": tot}


def _curvas(p):
    d, pi, t = p["d"], p["pi"] / 100, p["t"]
    r = _resultados(p)
    s, f = r["tasa de verdaderos positivos (sensibilidad)"], r["tasa de falsos positivos"]
    if p["vista"] < 0.5:
        c = np.linspace(-6, 6 + d, 801)
        return {"lineas": {"curva ROC": (1 - Phi(c), 1 - Phi(c - d), config.AZUL2), "sin información": (np.array([0.0, 1.0]), np.array([0.0, 1.0]), config.GRIS)},
                "puntos": [(f, s, f"t = {t:g}")],
                "anotacion": (f"umbral {t:g}:  sensibilidad {100 * s:.1f}%,  falsos positivos {100 * f:.1f}%\n"
                              f"AUC = {r['AUC']:.3f}")}
    u = np.linspace(0.005, 0.5, 300)
    S, F_ = tasas(d, pi, u)
    return {"lineas": {"error total": (u, pi * (1 - S) + (1 - pi) * F_, config.ROJO), "positivos no detectados": (u, 1 - S, config.AZUL2), "falsos positivos": (u, F_, config.DORADO)},
            "anotacion": (f"umbral {t:g}:  error total {100 * r['error total']:.2f}%\n"
                          f"positivos no detectados {100 * (1 - s):.1f}%,  falsos positivos {100 * f:.1f}%")}


def _ecuaciones_calibradas(p):
    vn, fn, fp, vp = _matriz(p)
    r = _resultados(p)
    c = float(frontera(p["d"], p["pi"] / 100, p["t"]))
    return [f"Pr(+|x) > {p['t']:g} \\quad \\Leftrightarrow \\quad x > {c:.3f}",
            f"VP = {vp:.0f}, \\quad FN = {fn:.0f}, \\quad FP = {fp:.0f}, \\quad VN = {vn:.0f} \\quad (\\text{{por cada }} 10\\,000)",
            f"\\frac{{VP}}{{P}} = {r['tasa de verdaderos positivos (sensibilidad)']:.4f}, \\quad \\frac{{FP}}{{N}} = {r['tasa de falsos positivos']:.4f}, \\quad \\frac{{VP}}{{P^*}} = {r['valor predictivo positivo (precisión)']:.4f}",
            f"AUC = \\Phi\\left(\\frac{{{p['d']:g}}}{{\\sqrt{{2}}}}\\right) = {r['AUC']:.4f}"]


_P0 = {"d": 2.3, "pi": 3.3, "t": 0.5, "vista": 0.0}


def _v_tablas():
    """Las tablas 4.4 y 4.5 de la obra: errores del 2,75% y 3,73%, 75,7% y 41,4% de impagos no detectados, 99,8% de especificidad."""
    a, b = medidas(9644, 252, 23, 81), medidas(9432, 138, 235, 195)
    ok = np.allclose([a[4], 1 - a[1], 1 - a[0], b[4], 1 - b[1]], [0.0275, 0.757, 0.998, 0.0373, 0.414], atol=6e-4)
    return bool(ok), f"umbral 0,5: error {100 * a[4]:.2f}%, precisión {a[2]:.3f}; umbral 0,2: error {100 * b[4]:.2f}%, precisión {b[2]:.3f} y exhaustividad {b[1]:.3f}"


def _v_f1():
    """F1 = 2VP/(2VP + FP + FN), contado con las tablas 4.4 y 4.5, y por casos simulados; sube al bajar el umbral a 0,2 aunque el error total empeore."""
    v = []
    for vn, fn, fp, vp in ((9644, 252, 23, 81), (9432, 138, 235, 195)):
        m = medidas(vn, fn, fp, vp)
        v.append((f1(m[2], m[1]), 2 * vp / (2 * vp + fp + fn)))
    r = [_resultados(dict(_P0, t=t)) for t in (0.5, 0.2)]
    g, n = np.random.default_rng(1), 400000
    pos = g.random(n) < 0.033
    x = g.standard_normal(n) + 2.3 * pos
    si = x > float(frontera(2.3, 0.033, 0.2))
    sim = 2 * int(np.sum(si & pos)) / (int(si.sum()) + int(pos.sum()))
    ok = all(abs(a - b) < 1e-12 for a, b in v) and v[1][0] > v[0][0] and r[1]["F1"] > r[0]["F1"] and r[1]["error total"] > r[0]["error total"]
    return ok and abs(sim - r[1]["F1"]) < 0.02, f"tablas de la obra: F1 = {v[0][0]:.3f} con umbral 0,5 y {v[1][0]:.3f} con 0,2; en el modelo con 0,2, {r[1]['F1']:.3f} (simulado {sim:.3f})"


def _v_auc():
    """Φ(d/√2) frente al área por trapecios y a la proporción de parejas (+, −) bien ordenadas; y d = 2,3 da el 0,95 de la obra."""
    g, peor, sim = np.random.default_rng(237), 0.0, 0.0
    for d in (0.0, 1.0, 2.3, 4.0):
        c = np.linspace(-9, 13, 20001)[::-1]
        x, y = 1 - Phi(c), 1 - Phi(c - d)
        area = float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))
        v = float(Phi(d / math.sqrt(2)))
        peor = max(peor, abs(area - v))
        f = float(np.mean(d + g.standard_normal(200000) > g.standard_normal(200000)))
        sim = max(sim, abs(f - v) / math.sqrt(max(v * (1 - v), 1e-4) / 200000))
    return peor < 1e-6 and sim < 4 and abs(_resultados(_P0)["AUC"] - 0.95) < 0.005, f"área y fórmula a {peor:.0e}; parejas bien ordenadas a {sim:.1f} errores estándar; con d = 2,3, AUC = {_resultados(_P0)['AUC']:.3f}"


def _v_simulacion():
    """Las cuatro casillas frente a 400 000 casos clasificados por su probabilidad posterior."""
    g, n, peor = np.random.default_rng(45), 400000, 0.0
    for d, pi, t in ((2.3, 3.3, 0.5), (2.3, 3.3, 0.2), (1.0, 40.0, 0.3)):
        pos = g.random(n) < pi / 100
        x = g.standard_normal(n) + d * pos
        a, b = pi / 100 * D.normal(x, d, 1.0), (1 - pi / 100) * D.normal(x, 0.0, 1.0)
        si = a / (a + b) > t
        m = np.array(_matriz({"d": d, "pi": pi, "t": t})) / 10000
        s = np.array([np.mean(~si & ~pos), np.mean(~si & pos), np.mean(si & ~pos), np.mean(si & pos)])
        peor = max(peor, float((np.abs(s - m) / np.sqrt(m * (1 - m) / n)).max()))
    return peor < 4.5, f"doce casillas: la mayor diferencia es de {peor:.1f} errores estándar"


def _v_umbral_medio():
    """El umbral 0,5 da el menor error total (clasificador de Bayes), y al bajarlo sube la sensibilidad."""
    ok = True
    u = np.linspace(0.005, 0.995, 991)
    for d, pi in ((2.3, 0.033), (1.0, 0.4), (3.0, 0.2)):
        S, F_ = tasas(d, pi, u)
        e = pi * (1 - S) + (1 - pi) * F_
        ok = ok and abs(u[int(np.argmin(e))] - 0.5) < 0.0051 and bool(np.all(np.diff(S) <= 1e-12)) and bool(np.all(np.diff(F_) <= 1e-12))
    return ok, "tres poblaciones y 991 umbrales: el error total es mínimo en 0,5 y las dos tasas bajan al subir el umbral"


def _v_curva():
    """La curva es siempre la misma sea cual sea la proporción de positivos; la precisión, no."""
    f = np.linspace(0.01, 0.99, 50)
    z = np.array([D.cuantil_normal(1 - v) for v in f])
    peor, pre = 0.0, []
    for pi in (0.033, 0.5):
        u = np.linspace(0.001, 0.999, 4000)
        S, F_ = tasas(2.3, pi, u)
        s = np.interp(f[(f > F_.min()) & (f < F_.max())], F_[::-1], S[::-1])
        peor = max(peor, float(np.abs(s - (1 - Phi(z - 2.3))[(f > F_.min()) & (f < F_.max())]).max()))
        i = int(np.argmin(np.abs(S - 0.8)))
        pre.append(pi * S[i] / (pi * S[i] + (1 - pi) * F_[i]))
    return peor < 2e-3 and pre[1] > pre[0] + 0.3, f"misma ROC con 3,3% y 50% de positivos (diferencia {peor:.0e}); con sensibilidad 80%, la precisión es {pre[0]:.2f} y {pre[1]:.2f}"


MODELO = Modelo(
    id="e237", nivel=20, nombre="Curva ROC: el umbral y los dos errores",
    xlabel="Tasa de falsos positivos (o umbral)", ylabel="Tasa de verdaderos positivos (o error)",
    parametros=[
        Parametro("d", _P0["d"], 0.2, 4.0, 0.1, "Separación de las clases d", grupo="clases", unidad="desviaciones", definicion="distancia entre las medias de la medida en las dos clases"),
        Parametro("pi", _P0["pi"], 1, 50, 0.1, "Positivos en la población", grupo="clases", unidad="%", definicion="parte de la población que es positiva"),
        Parametro("t", _P0["t"], 0.02, 0.98, 0.01, "Umbral t", grupo="regla", unidad="", definicion="probabilidad posterior a partir de la cual se dice que el caso es positivo"),
        Parametro("vista", _P0["vista"], 0, 1, 1, "Gráfico (0 ROC, 1 errores)", grupo="gráfico", unidad="", definicion="con 0, la curva ROC; con 1, los errores según el umbral"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Un clasificador acierta el 97% de las veces y deja pasar a tres de cada cuatro morosos. ¿Es bueno, y cómo se arregla sin cambiar de modelo?",
        contexto="El error total esconde dos errores distintos: alarmas falsas y casos que se escapan. Mover el umbral cambia uno por otro; la curva ROC los enseña para todos los "
                 "umbrales a la vez.",
        autores="Exposición de James, Witten, Hastie y Tibshirani (2023), sección 4.4.2; la F1, de Peñarrubia (2024).",
        supuestos=["La medida es normal en cada clase, con la misma varianza.", "La proporción de positivos se conoce.", "Se decide por la probabilidad posterior."],
        variables=[("t", "umbral — exógeno"), ("VP, FP, VN, FN", "verdaderos y falsos positivos y negativos — endógenos"), ("d", "separación de las clases — exógena"), ("AUC", "área bajo la curva — endógena")],
        ecuaciones=[
            Ecuacion("Pr(+\\,|\\,X=x) > t", "regla con umbral", "con 0,5 es el clasificador de Bayes; bajarlo señala más casos",
                     Fuente(9795, "149", 160, "instead of assigning an observation to the default class if", "umbral"), "(4.27)", relacion="literal", notacion="0,2 → t; default = Yes → +"),
            Ecuacion("\\frac{FP}{N}, \\qquad \\frac{VP}{P}", "falsos positivos y verdaderos positivos", "los denominadores son los casos reales de cada clase",
                     Fuente(9795, "152", 163, "are the actual population counts in each class", "tasas"), "s. n.", relacion="literal", notacion="TP → VP"),
            Ecuacion("\\frac{VP}{P^*}, \\qquad \\frac{VN}{N^*}", "valores predictivos", "los denominadores son los casos que se predicen en cada clase; el primero es la precisión",
                     Fuente(9795, "153", 164, "Important measures for classification and diagnostic testing", "valores predictivos"), "TABLE 4.7", relacion="literal", notacion="TP → VP; TN → VN"),
            Ecuacion("F1 = \\frac{2 \\cdot \\text{precisión} \\cdot \\text{exhaustividad}}{\\text{precisión} + \\text{exhaustividad}}", "F1", "un solo número que equilibra las dos: se hunde si cualquiera de ellas es baja",
                     Fuente(9669, "82", 82, "que nos da un balance entre la precisión y la sensibilidad", "F1"), "s. n.", relacion="literal", notacion="Recall → exhaustividad (VP/P); Precision → precisión (VP/P*)"),
            Ecuacion("x > \\frac{d}{2} + \\frac{1}{d}\\left[\\log\\frac{t}{1-t} + \\log\\frac{1-\\pi}{\\pi}\\right]", "el umbral, en la medida", "un umbral más bajo mueve la frontera hacia la clase negativa",
                     Fuente(9795, "143", 154, "we find that", "posterior con varianza común"), "(4.17)", relacion="algebra",
                     pasos="en (4.17) con σ = 1, μ₋ = 0 y μ₊ = d, p₊(x)/(1 − p₊(x)) = [π/(1 − π)] exp(dx − d²/2); se pide que sea mayor que t/(1 − t), se toma logaritmo y se despeja x"),
            Ecuacion("\\frac{VP}{P} = 1 - \\Phi\\left(\\Phi^{-1}\\left(1 - \\frac{FP}{N}\\right) - d\\right)", "curva ROC", "no depende de la proporción de positivos ni de cómo se elija el umbral",
                     Fuente(9795, "143", 154, "dimensional setting, the normal density takes the form", "clases normales"), "(4.16)", relacion="algebra",
                     pasos="con las normales (4.16), FP/N = 1 − Φ(c) y VP/P = 1 − Φ(c − d) para la frontera c; se despeja c de la primera y se lleva a la segunda"),
            Ecuacion("AUC = \\Phi\\left(\\frac{d}{\\sqrt{2}}\\right)", "área bajo la curva", "0,5 si las clases no se distinguen y 1 si se separan del todo",
                     Fuente(9795, "151", 162, "The overall performance of a classifier, sum", "AUC"), "s. n.", relacion="algebra",
                     pasos="el área es la integral de VP/P sobre FP/N: ∫[1 − Φ(c − d)] φ(c) dc = P(X₊ > X₋); X₊ − X₋ es N(d, 2), y esa probabilidad es Φ(d/√2)")],
        derivacion=["\\frac{p_+(x)}{1 - p_+(x)} = \\frac{\\pi}{1-\\pi}\\,e^{d x - d^2/2} > \\frac{t}{1-t} \\quad \\Leftrightarrow \\quad x > c",
                    "\\frac{FP}{N} = P(X_- > c) = 1 - \\Phi(c), \\qquad \\frac{VP}{P} = P(X_+ > c) = 1 - \\Phi(c - d)",
                    "AUC = \\int_{-\\infty}^{\\infty}[1 - \\Phi(c-d)]\\,\\phi(c)\\,dc = P(X_+ > X_-)",
                    "X_+ - X_- \\sim N(d,\\, 2) \\quad \\Rightarrow \\quad AUC = \\Phi(d/\\sqrt{2})"],
        intuicion="Con un 3% de positivos, casi cualquier caso es más probable que sea negativo: el umbral 0,5 acierta mucho y detecta poco. Bajarlo es aceptar más alarmas falsas a cambio "
                  "de que se escapen menos casos, y eso es moverse por la curva, no cambiar de curva.",
        equilibrio="El umbral 0,5 da el menor error total. Cuál conviene depende de lo que cuesta cada error.",
        limitaciones=["Las clases normales son una simplificación; d = 2,3 se eligió porque da el AUC de 0,95 que la obra halla en sus datos (calibración ilustrativa).",
                      "La curva ROC no ve la proporción de positivos: con clases raras la precisión puede ser muy baja.", "La AUC resume umbrales que quizá nadie usaría."],
        evolucion="La regla y el error de Bayes vienen de e189. El mismo cálculo con una prueba diagnóstica es e39; los errores tipo I y II, e99.",
        fuentes=[Fuente(9795, "148", 159, "A confusion matrix compares the LDA predictions to the true", "matriz de confusión"),
                 Fuente(9795, "149", 160, "Why does LDA do such a poor job of classifying the customers who de", "sensibilidad baja"),
                 Fuente(9795, "150", 161, "The ROC curve is a popular graphic for simultaneously displaying the", "curva ROC")],
        graficos=[FuenteGrafica("deriva", Fuente(9795, "143", 154, "dimensional setting, the normal density takes the form", "curva ROC"),
                                "(4.16)", "tasa de falsos positivos en el horizontal y de verdaderos positivos en el vertical",
                                "la curva de dos clases normales y la diagonal, con el punto del umbral; la figura 4.8 dibuja lo mismo con datos que la obra no imprime", busqueda=[9795, 9796, 9798]),
                  FuenteGrafica("deriva", Fuente(9795, "143", 154, "we find that", "errores según el umbral"),
                                "(4.17)", "umbral en el horizontal, de 0 a 0,5, y tasa de error en el vertical",
                                "error total, positivos no detectados y falsos positivos; la figura 4.7 dibuja las mismas tres curvas para datos que la obra no imprime", busqueda=[9795, 9796, 9798])],
    ),
    escenarios=[
        Escenario("umbral_bajo", "bajar el umbral a 0,2", {"t": 0.2},
                  "Se detectan muchos más positivos a cambio de más falsos: el punto sube por la misma curva y el error total crece un poco.",
                  cadena=["↓t", "se señalan más casos", "↑ sensibilidad", "↑ falsos positivos"],
                  fuente=Fuente(9795, "149", 160, "then we can consider", "umbral 0,2")),
        Escenario("errores", "los tres errores según el umbral", {"vista": 1.0},
                  "El error total es casi el de los falsos positivos, porque los negativos son mayoría; el de los positivos sube sin parar con el umbral.",
                  cadena=["pocos positivos", "pesan poco en el error total", "el error total se aplana", "pero se escapan casi todos"],
                  fuente=Fuente(9795, "150", 161, "As the threshold is reduced, the error rate among individuals", "errores y umbral")),
        Escenario("casi_sin_informacion", "una medida que apenas distingue", {"d": 0.3},
                  "La curva se pega a la diagonal: con esa medida, cada acierto más cuesta casi las mismas alarmas falsas que acertar al azar.",
                  cadena=["↓d", "las clases se solapan", "ROC cerca de la diagonal", "AUC cerca de 0,5"],
                  fuente=Fuente(9795, "151", 162, "classifier that performs no better than chance to have an AUC of", "sin información")),
    ],
    verificaciones=[
        Verificacion("las tablas 4.4 y 4.5", _v_tablas),
        Verificacion("F1, la precisión y la exhaustividad juntas", _v_f1),
        Verificacion("el AUC de tres maneras", _v_auc),
        Verificacion("las cuatro casillas, simuladas", _v_simulacion),
        Verificacion("el umbral 0,5 minimiza el error total", _v_umbral_medio),
        Verificacion("la ROC no depende de la proporción", _v_curva),
    ],
)

"""simuladores/estadistica/modelos/nivel_09/e117_mann_whitney.py — pruebas de rangos: Mann-Whitney-Wilcoxon (sección IX).

W es la suma de los rangos de la primera muestra (n₁ datos) entre los n₁ + n₂ ordenados. Si las poblaciones son idénticas,
todos los repartos de los rangos son igualmente probables:
  E(W) = n₁(n₁+n₂+1)/2     σ_W = √(n₁n₂(n₁+n₂+1)/12)     W − n₁(n₁+1)/2 = pares en que gana la primera muestra
Reúne los temas e115 (signos), e116 (Wilcoxon de rangos con signo), e117, e118 (Kruskal-Wallis) y e119 (Friedman) del temario:
los que no se dibujan están en las verificaciones, con los ejemplos de las obras.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
from modelos import _figuras as F
import config

_BANCO1 = np.array([1095, 955, 1200, 1195, 925, 950, 805, 945, 875, 1055, 1025, 975], float)      # tabla 19.11 de Anderson et al.
_BANCO2 = np.array([885, 850, 915, 950, 800, 750, 865, 1000, 1050, 935], float)


def rangos(x):
    """Rangos 1..n, con el promedio en los empates."""
    x = np.asarray(x, float)
    u, inv, c = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(c) - (c - 1) / 2)[inv]


@lru_cache(maxsize=256)
def _exacta(n1, n2):
    """(w, P(W = w)): cuántos subconjuntos de n₁ rangos entre 1..N suman w, entre todos los que hay."""
    N = n1 + n2
    tope = n1 * (2 * N - n1 + 1) // 2
    c = np.zeros((n1 + 1, tope + 1))
    c[0, 0] = 1.0
    for r in range(1, N + 1):
        for j in range(min(n1, r), 0, -1):
            c[j, r:] += c[j - 1, :tope + 1 - r]
    lo = n1 * (n1 + 1) // 2
    return np.arange(lo, tope + 1), c[n1, lo:] / math.comb(N, n1)


def _leer(p):
    n1, n2 = int(round(p["n1"])), int(round(p["n2"]))
    u = math.floor(2 * p["gana"] * n1 * n2 + 0.5) / 2             # los empates cuentan medio par
    return n1, n2, n1 * (n1 + 1) / 2 + u, u


def _p_exacto(w, n1, n2):
    v, q = _exacta(n1, n2)
    return min(1.0, 2 * min(float(q[v <= w + 1e-9].sum()), float(q[v >= w - 1e-9].sum())))


def _resultados(p):
    n1, n2, w, u = _leer(p)
    mu, sd = n1 * (n1 + n2 + 1) / 2, math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
    z = max(abs(w - mu) - 0.5, 0.0) / sd
    return {"suma de rangos W": w, "media de W si son idénticas": mu, "desviación de W": sd, "z con corrección de continuidad": z,
            "valor-p exacto (dos colas)": _p_exacto(w, n1, n2), "valor-p con la normal": 2 * D.cdf_normal(-z),
            "pares en que gana la primera muestra": u}


def _curvas(p):
    n1, n2, w, _u = _leer(p)
    r = _resultados(p)
    mu, sd = r["media de W si son idénticas"], r["desviación de W"]
    v, q = _exacta(n1, n2)
    cerca = np.abs(v - mu) <= max(4.2 * sd, abs(w - mu) * 1.05)
    bx, by = F.bastones(v[cerca], q[cerca])
    x = np.linspace(v[cerca][0], v[cerca][-1], 300)
    return {"lineas": {"probabilidad exacta de W": (bx, by, config.AZUL2),
                       "aproximación normal": (x, D.normal(x, mu, sd), config.DORADO),
                       "W observada": (np.array([w, w]), np.array([0.0, 1.12 * float(q.max())]), config.ROJO)},
            "anotacion": (f"W = {w:g};  si son idénticas, media {mu:g}\n"
                          f"valor-p exacto {r['valor-p exacto (dos colas)']:.4f}\n"
                          f"con la normal {r['valor-p con la normal']:.4f}")}


def _ecuaciones_calibradas(p):
    n1, n2, w, u = _leer(p)
    r = _resultados(p)
    return [f"W = \\frac{{{n1}\\,({n1 + 1})}}{{2}} + {u:g} = {w:g}",
            f"\\mu_W = \\frac{{1}}{{2}}\\,({n1})\\,({n1 + n2 + 1}) = {r['media de W si son idénticas']:g}, \\qquad "
            f"\\sigma_W = \\sqrt{{\\frac{{1}}{{12}}\\,({n1})({n2})({n1 + n2 + 1})}} = {r['desviación de W']:.4f}",
            f"z = \\frac{{|{w:g} - {r['media de W si son idénticas']:g}| - 0.5}}{{{r['desviación de W']:.4f}}} = {r['z con corrección de continuidad']:.3f}"]


_P0 = {"n1": 4.0, "n2": 5.0, "gana": 0.2}


def _v_tabla():
    """La distribución exacta de la tabla 19.10, y la misma listando los 126 repartos de rangos."""
    import itertools
    v, q = _exacta(4, 5)
    lista = [sum(c) for c in itertools.combinations(range(1, 10), 4)]
    directo = np.array([lista.count(int(k)) / 126 for k in v])
    ok = np.allclose(q, directo) and abs(q[0] - 0.0079) < 5e-5 and abs(q[10] - 0.0952) < 5e-5 and abs(q[6] - 0.0635) < 5e-5
    return ok and abs(_p_exacto(14, 4, 5) - 0.1904) < 2e-4, f"126 repartos: P(W = 10) = {q[0]:.4f}, P(W = 20) = {q[10]:.4f}; valor-p de W = 14: {_p_exacto(14, 4, 5):.4f} (0,1904)"


def _v_banco():
    """Los saldos de las dos sucursales: rangos, W, media, desviación y valor-p."""
    w = float(rangos(np.concatenate([_BANCO1, _BANCO2]))[:12].sum())
    r = _resultados({"n1": 12, "n2": 10, "gana": 0.7625})
    ok = w == 169.5 == r["suma de rangos W"] and r["media de W si son idénticas"] == 138 and abs(r["desviación de W"] - 15.1658) < 1e-4
    return ok and abs(r["valor-p con la normal"] - 0.0414) < 5e-4, f"W = {w:g}, σ = {r['desviación de W']:.4f}, z = {r['z con corrección de continuidad']:.2f}, valor-p {r['valor-p con la normal']:.4f} (0,0414)"


def _v_pares():
    """W − n₁(n₁+1)/2 cuenta los pares en que el dato de la primera muestra es mayor."""
    g, bien = np.random.default_rng(117), True
    for _ in range(200):
        a, b = g.integers(0, 15, int(g.integers(3, 12))).astype(float), g.integers(0, 15, int(g.integers(3, 12))).astype(float)
        w = float(rangos(np.concatenate([a, b]))[:len(a)].sum())
        u = float((a[:, None] > b).sum() + 0.5 * (a[:, None] == b).sum())
        bien = bien and abs(w - len(a) * (len(a) + 1) / 2 - u) < 1e-9
    return bien, "200 pares de muestras con empates: la suma de rangos es n₁(n₁+1)/2 más los pares ganados"


def _v_momentos():
    peor = 0.0
    for n1, n2 in ((4, 5), (7, 9), (12, 10), (20, 20)):
        v, q = _exacta(n1, n2)
        m = float((v * q).sum())
        peor = max(peor, abs(q.sum() - 1), abs(m - n1 * (n1 + n2 + 1) / 2), abs(float(((v - m) ** 2 * q).sum()) / (n1 * n2 * (n1 + n2 + 1) / 12) - 1))
    return peor < 1e-9, f"media y varianza de la distribución exacta frente a (19.5) y (19.6): error máximo {peor:.0e}"


def _v_sin_normalidad():
    """El tamaño de la prueba no depende de la población: normal, exponencial y Cauchy, al 5%."""
    g, reps, n = np.random.default_rng(171), 8000, 8
    v, q = _exacta(n, n)
    fr = []
    for x in (g.standard_normal((reps, 2 * n)), g.exponential(1, (reps, 2 * n)), g.standard_cauchy((reps, 2 * n))):
        w = (np.argsort(np.argsort(x, axis=1), axis=1)[:, :n] + 1).sum(axis=1)
        fr.append(float(np.mean(np.abs(w - n * (2 * n + 1) / 2) >= 19)))
    teor = float(q[np.abs(v - n * (2 * n + 1) / 2) >= 19].sum())
    return all(abs(f - teor) < 4 * math.sqrt(teor * (1 - teor) / reps) for f in fr), \
        f"|W − 68| ≥ 19 con probabilidad exacta {teor:.4f}; simulado: normal {fr[0]:.4f}, exponencial {fr[1]:.4f}, Cauchy {fr[2]:.4f}"


def _v_otras_de_rangos():
    """Wilcoxon con signo (tabla 19.7), Kruskal-Wallis (tabla 19.14) y Friedman (caso 14.5.1 de Larsen y Marx)."""
    d = np.array([.7, -.2, .4, .5, -.4, .9, .1, .6, .5, .8])
    tmas = float(rangos(np.round(np.abs(d), 6))[d > 0].sum())
    z = (tmas - 0.5 - 27.5) / math.sqrt(10 * 11 * 21 / 24)
    g = [np.array([25, 70, 60, 85, 95, 90, 80.]), np.array([60, 20, 30, 15, 40, 35.]), np.array([50, 70, 60, 80, 90, 70, 75.])]
    R = rangos(np.concatenate(g))
    s = [R[:7].sum(), R[7:13].sum(), R[13:].sum()]
    h = 12 / (20 * 21) * sum(t * t / len(a) for t, a in zip(s, g)) - 3 * 21
    fr = 12 / (22 * 2 * 3) * (39 ** 2 + 27 ** 2) - 3 * 22 * 3
    ok = tmas == 49.5 and abs(2 * D.cdf_normal(-z) - 0.0286) < 5e-4 and abs(h - 8.92) < 5e-3 and abs(fr - 6.54) < 1e-2
    return ok and abs(1 - D.cdf_chi2(h, 2) - 0.0116) < 1e-4, \
        f"T⁺ = {tmas:g} y valor-p {2 * D.cdf_normal(-z):.4f}; H = {h:.2f} y valor-p {1 - D.cdf_chi2(h, 2):.4f}; Friedman g = {fr:.2f}"


MODELO = Modelo(
    id="e117", nivel=9, nombre="Pruebas de rangos: Mann-Whitney-Wilcoxon",
    xlabel="Suma de rangos de la primera muestra ($W$)", ylabel="Probabilidad",
    parametros=[
        Parametro("n1", _P0["n1"], 3, 20, 1, "Tamaño n₁", grupo="muestras", unidad="datos", definicion="datos de la primera muestra"),
        Parametro("n2", _P0["n2"], 3, 20, 1, "Tamaño n₂", grupo="muestras", unidad="datos", definicion="datos de la segunda muestra"),
        Parametro("gana", _P0["gana"], 0, 1, 0.0125, "Proporción de pares en que gana la primera", grupo="muestras", unidad="proporción",
                  definicion="de todos los pares (uno de cada muestra), en cuántos el de la primera es mayor; los empates cuentan medio"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Sin suponer normalidad, y aunque los datos solo se puedan ordenar, ¿cómo se decide si una población tiende a dar valores mayores que otra?",
        contexto="Si las dos poblaciones son idénticas, cualquier reparto de los rangos entre las dos muestras es igual de probable: la distribución del estadístico se obtiene "
                 "contando, sin saber nada de la forma de la población.",
        autores="Mann y Whitney por un lado y Wilcoxon por otro, según Anderson et al. (p. 871).",
        supuestos=["Dos muestras aleatorias independientes.", "Los datos se pueden ordenar (ordinales o cuantitativos).", "Los empates reciben el rango promedio."],
        variables=[("W", "suma de los rangos de la primera muestra — endógena"), ("n₁, n₂", "tamaños — exógenas"), ("μ_W, σ_W", "media y desviación de W si son idénticas")],
        ecuaciones=[
            Ecuacion("\\mu_W = \\frac{1}{2}\\,n_1\\,(n_1+n_2+1)", "media de W", "la mitad del camino entre la suma menor y la mayor posibles",
                     Fuente(896, "877", 911, "la distribución de muestreo del estadístico de prueba W es la siguiente", "media de W"), "(19.5)", relacion="literal"),
            Ecuacion("\\sigma_W = \\sqrt{\\frac{1}{12}\\,n_1\\,n_2\\,(n_1+n_2+1)}", "desviación de W", "para la aproximación normal, con siete datos o más en cada muestra",
                     Fuente(896, "877", 911, "blaciones son idénticas, la distribución de muestreo del estadístico de prueba W", "desviación de W"), "(19.6)", relacion="literal"),
            Ecuacion("z = \\frac{|W - \\mu_W| - 0.5}{\\sigma_W}", "corrección de continuidad", "W va de uno en uno y la normal es continua: se toma medio paso hacia la media; el valor-p es el doble de la cola",
                     Fuente(896, "878", 912, "distribución normal. Con W = 169.5 en la cola superior", "corrección de continuidad"), "s. n.", relacion="algebra",
                     pasos="la obra calcula P(W ≥ 169.5) = P(z ≥ (169 − 138)/15.1658) y lo duplica: a W le quita 0,5, resta la media y divide entre la desviación; el valor absoluto recoge el caso en que W queda por debajo"),
            Ecuacion("P(W = w) = \\frac{\\#\\{\\text{conjuntos de } n_1 \\text{ rangos que suman } w\\}}{\\binom{n_1+n_2}{n_1}}", "distribución exacta", "se cuentan todos los órdenes posibles",
                     Fuente(896, "874", 908, "cular todos los órdenes posibles para los nueve estudiantes", "distribución exacta"), "s. n.", relacion="algebra",
                     pasos="si las poblaciones son idénticas los C(n₁+n₂, n₁) conjuntos de rangos son igualmente probables; para cada uno se calcula su suma y se cuentan los que dan w, "
                           "como hace la obra con los nueve estudiantes"),
            Ecuacion("W - \\frac{n_1(n_1+1)}{2} = n_1 n_2 - U", "pares en que gana la primera muestra", "U cuenta los pares en que el dato de la primera precede al de la segunda",
                     Fuente(9855, "349", 358, "corresponding to sample 1", "estadístico U"), "(2)", relacion="algebra",
                     pasos="de (2), U = N₁N₂ + N₁(N₁+1)/2 − R₁: se pasa R₁ = W al otro lado; según la observación 4 de la obra (p. 350) U son los pares en que la primera precede, y N₁N₂ − U, los restantes", notacion="R₁ → W; N → n"),
            Ecuacion("H = \\frac{12}{n_T(n_T+1)}\\,\\sum_{i=1}^{k} \\frac{R_i^2}{n_i} - 3\\,(n_T+1)", "Kruskal-Wallis", "la misma idea con k muestras; se compara con una χ² de k − 1 gl",
                     Fuente(896, "883", 917, "El estadístico de la prueba de Kruskal-Wallis utiliza la suma de los rangos", "Kruskal-Wallis"), "(19.7)", relacion="literal"),
            Ecuacion("\\mu_{T^+} = \\frac{n(n+1)}{4}, \\qquad \\sigma_{T^+} = \\sqrt{\\frac{n(n+1)(2n+1)}{24}}", "rangos con signo (pareadas)", "para pares: se ordenan las diferencias en valor absoluto y se suman los rangos de las positivas",
                     Fuente(896, "867", 901, "se puede aproximar mediante una distribución normal de la siguiente manera", "rangos con signo"), "(19.3) y (19.4)", relacion="literal")],
        derivacion=["\\text{rangos } 1, 2, \\dots, N = n_1+n_2; \\quad E(\\text{rango}) = \\frac{N+1}{2}, \\quad Var(\\text{rango}) = \\frac{N^2-1}{12}",
                    "E(W) = n_1\\,\\frac{N+1}{2}",
                    "Var(W) = n_1\\,\\frac{N^2-1}{12}\\left(1 - \\frac{n_1-1}{N-1}\\right) = \\frac{n_1 n_2 (N+1)}{12}"],
        intuicion="Cambiar los datos por sus rangos quita la escala: un valor enorme cuenta como el mayor y nada más. Si las poblaciones son iguales, los rangos altos y bajos se "
                  "reparten al azar y W queda cerca de su media.",
        equilibrio="W va de n₁(n₁+1)/2 (todos los rangos bajos) a n₁(n₁+2n₂+1)/2 (todos los altos); los dos extremos son señal de poblaciones distintas.",
        limitaciones=["Rechazar no dice en qué difieren las poblaciones; solo si tienen la misma forma se lee como diferencia de medianas.",
                      "Con muestras muy pequeñas no hay valor-p chico posible.", "Con muchos empates la distribución exacta ya no es la de los enteros."],
        evolucion="Con normalidad, la t de dos muestras (e109); contando permutaciones de los propios datos y no de los rangos, la prueba de permutación (e179).",
        fuentes=[Fuente(896, "871", 905, "se pueden utilizar ya sea los datos ordinales", "no exige normalidad"),
                 Fuente(896, "875", 909, "es una aproximación bastante buena para un tamaño de muestra tan pequeño", "la aproximación normal"),
                 Fuente(542, "682", 693, "The nonparametric analog of the analysis of variance for a randomized block design", "Friedman")],
        graficos=[FuenteGrafica("reproduce", Fuente(896, "874", 908, "Distribución de muestreo exacta de la suma de rangos para la muestra de", "los bastones"),
                                "FIGURA 19.5", "todas las sumas de rangos posibles en el horizontal y su probabilidad en el vertical",
                                "los bastones de la distribución exacta con 4 y 5 datos; se añade la W observada"),
                  FuenteGrafica("reproduce", Fuente(896, "878", 912, "Distribución de muestreo de W para el ejemplo del Third National Bank", "la normal"),
                                "FIGURA 19.6", "W en el horizontal y densidad en el vertical",
                                "la curva normal de media μ_W y desviación σ_W sobre los bastones")],
    ),
    escenarios=[
        Escenario("banco", "dos sucursales, 12 y 10 cuentas", {"n1": 12.0, "n2": 10.0, "gana": 0.7625},
                  "W = 169,5 queda a dos desviaciones de su media, 138: el valor-p con la normal es 0,04 y se rechaza que los saldos sean iguales.",
                  cadena=["la primera gana 91,5 de 120 pares", "W = 169,5, por encima de 138", "z = 2,04", "valor-p 0,04: se rechaza"],
                  fuente=Fuente(896, "878", 912, "es rechazada y se concluye que las dos", "Third National Bank")),
        Escenario("separadas", "la primera muestra tiene los cuatro rangos más bajos", {"gana": 0.0},
                  "W = 10, el mínimo: solo uno de los 126 repartos es tan extremo en cada cola, y el valor-p es 2/126 = 0,016.",
                  cadena=["la primera no gana ningún par", "W en el mínimo", "un reparto de 126", "fuerte indicación de que no son idénticas"],
                  fuente=Fuente(896, "873", 907, "esta permutación u orden separa las dos muestras con todos los estudiantes", "rangos separados")),
        Escenario("mezcladas", "los rangos se reparten por igual", {"gana": 0.5},
                  "W = 20, justo la media: el orden de las dos muestras está tan mezclado como se esperaría si fueran la misma población.",
                  cadena=["gana la mitad de los pares", "W = (10 + 30)/2", "z = 0", "no hay indicio de diferencia"],
                  fuente=Fuente(896, "874", 908, "suma de los rangos de W esté más cerca del promedio de los dos extremos", "W cerca de 20")),
    ],
    verificaciones=[
        Verificacion("la tabla 19.10 de Anderson et al., listando los repartos", _v_tabla),
        Verificacion("Third National Bank: W, σ y valor-p", _v_banco),
        Verificacion("la suma de rangos cuenta pares ganados", _v_pares),
        Verificacion("media y varianza de la distribución exacta", _v_momentos),
        Verificacion("el tamaño no depende de la población", _v_sin_normalidad),
        Verificacion("Wilcoxon con signo, Kruskal-Wallis y Friedman", _v_otras_de_rangos),
    ],
)

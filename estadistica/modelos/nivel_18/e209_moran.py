"""simuladores/estadistica/modelos/nivel_18/e209_moran.py — autocorrelación espacial: la I de Moran y el índice local (sección XVIII).

Regiones en una cuadrícula con vecindad de torre o de reina y matriz W estandarizada por filas (Quintana y Mendoza, capítulo de
econometría espacial); los valores salen del proceso autorregresivo espacial ε = (I − λW)⁻¹ v (Greene, sección 11.7):
  I = (R/ΣΣw_ij) ΣΣ w_ij (x_i − x̄)(x_j − x̄) / Σ(x_i − x̄)²      E(I) = −1/(R − 1)      I_i = z_i/(Σz²/R) Σ_j w_ij z_j
El contraste es por permutaciones: se reparten los valores al azar entre las regiones.
Reúne los temas e208 (matriz de pesos), e209 y e210 (LISA) del temario.
"""

from functools import lru_cache
from itertools import permutations
import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _figuras as F
import config


@lru_cache(maxsize=32)
def vecinos(lado, reina):
    """Matriz binaria de vecindades de una cuadrícula lado × lado."""
    i, j = np.divmod(np.arange(lado * lado), lado)
    a, b = np.abs(i[:, None] - i[None]), np.abs(j[:, None] - j[None])
    return (np.maximum(a, b) == 1) * 1.0 if reina else (a + b == 1) * 1.0


def por_filas(C):
    return C / C.sum(1, keepdims=True)


def moran(x, W):
    z = x - x.mean()
    return float(len(x) / W.sum() * (z @ W @ z) / (z @ z))


def tipificada(I, R, desviacion):
    """I* = (I − E(I))/√V(I), con E(I) = −1/(R − 1)."""
    return (I + 1 / (R - 1)) / desviacion


def locales(x, W):
    z = x - x.mean()
    return z / (z @ z / len(z)) * (W @ z)


@lru_cache(maxsize=64)
def _datos(lado, reina, lam, semilla):
    W = por_filas(vecinos(lado, reina))
    v = np.random.default_rng(2090 + semilla).standard_normal(lado * lado)
    x = np.linalg.solve(np.eye(lado * lado) - lam * W, v)
    return x, W


@lru_cache(maxsize=64)
def _permutaciones(lado, reina, lam, semilla, B=999):
    """I de Moran de B repartos al azar de los mismos valores."""
    x, W = _datos(lado, reina, lam, semilla)
    z = x - x.mean()
    g = np.random.default_rng(7)
    Z = z[np.argsort(g.random((B, len(z))), axis=1)]
    return np.einsum("ij,ij->i", Z @ W.T, Z) * len(z) / W.sum() / (z @ z)


def _leer(p):
    return int(round(p["lado"])), p["reina"] >= 0.5, round(p["lam"], 6), int(round(p["semilla"]))


def _resultados(p):
    k = _leer(p)
    x, W = _datos(*k)
    per, I = _permutaciones(*k), moran(x, W)
    R, e = len(x), -1 / (len(x) - 1)
    z = (x - x.mean()) / x.std()
    r = W @ z
    return {"I de Moran": I, "valor esperado sin dependencia": e, "desviación de I al repartir al azar": float(per.std()), "I tipificada": tipificada(I, R, float(per.std())),
            "valor p por permutaciones": float((1 + np.sum(np.abs(per - e) >= abs(I - e))) / (len(per) + 1)),
            "parte de regiones alto-alto o bajo-bajo": float(np.mean(z * r > 0)), "mayor índice local": float(locales(x, W).max()),
            "vecinos por región": float((W > 0).sum() / R)}


def _curvas(p):
    k = _leer(p)
    x, W = _datos(*k)
    r = _resultados(p)
    pie = f"I = {r['I de Moran']:.3f}  (esperada al azar: {r['valor esperado sin dependencia']:.3f})\nI tipificada: {r['I tipificada']:.1f}\nvalor p por permutaciones: {r['valor p por permutaciones']:.3f}"
    if p["vista"] >= 0.5:
        per = _permutaciones(*k)
        lo, hi = min(per.min(), r["I de Moran"]) - 0.03, max(per.max(), r["I de Moran"]) + 0.03
        hx, hy = F.histograma(per, lo, hi, 40)
        return {"lineas": {"repartos al azar": (hx, hy, config.AZUL2), "I observada": (*F.verticales([r["I de Moran"]], [float(hy.max())]), config.ROJO)}, "anotacion": pie}
    z = (x - x.mean()) / x.std()
    y = W @ z
    a, b = float(np.abs(z).max()) * 1.1, float(np.abs(y).max()) * 1.2
    b = max(b, 0.5)
    g = np.array([-a, a])
    return {"lineas": {"pendiente $I$": (g, r["I de Moran"] * g, config.ROJO),
                       "medias": (np.array([-a, a, np.nan, 0, 0]), np.array([0, 0, np.nan, -b, b]), config.GRIS)},
            "puntos": [(float(u), float(v), "") for u, v in zip(z, y)], "anotacion": pie}


def _ecuaciones_calibradas(p):
    k = _leer(p)
    x, W = _datos(*k)
    r = _resultados(p)
    z = x - x.mean()
    return [f"R = {len(x)}, \\qquad \\sum_i\\sum_j w_{{ij}} = {W.sum():.0f}, \\qquad \\lambda = {k[2]:g}",
            f"I = \\frac{{{len(x)}}}{{{W.sum():.0f}}} \\cdot \\frac{{{z @ W @ z:.2f}}}{{{z @ z:.2f}}} = {r['I de Moran']:.4f}",
            f"E(I) = \\frac{{-1}}{{{len(x)} - 1}} = {r['valor esperado sin dependencia']:.4f}",
            f"I^* = \\frac{{{r['I de Moran']:.4f} - ({r['valor esperado sin dependencia']:.4f})}}{{{r['desviación de I al repartir al azar']:.4f}}} = {r['I tipificada']:.2f}"]


_P0 = {"lam": 0.6, "lado": 8.0, "reina": 0.0, "semilla": 1.0, "vista": 0.0}


def _v_matriz():
    """La matriz de vecindades de la cuadrícula de 3 × 3 del ejemplo 1 (torre), fila a fila."""
    t = ["010100000", "101010000", "010001000", "100010100", "010101010", "001010001", "000100010", "000010101", "000001010"]
    M = np.array([[int(c) for c in f] for f in t], float)
    C = vecinos(3, False)
    return bool(np.array_equal(C, M) and vecinos(3, True)[4].sum() == 8), f"las 81 entradas coinciden; con torre hay {C.sum():.0f} unos y con reina {vecinos(3, True).sum():.0f}"


def _v_esperanza():
    """Con las 5040 permutaciones de siete valores la media de I es −1/(R − 1) exacta."""
    W = vecinos(3, False)[:7, :7]
    x = np.array([1.0, 4.0, 2.0, 8.0, 5.0, 7.0, 0.5])
    v = np.array([moran(x[list(q)], W) for q in permutations(range(7))])
    return abs(v.mean() + 1 / 6) < 1e-12, f"5040 repartos: media {v.mean():.6f} = −1/6; entre {v.min():.2f} y {v.max():.2f}"


def _v_tipificada():
    """El empleo de 174 municipios de la obra: con I = 0,5875, E(I) = −1/173 y su varianza, la I tipificada publicada es 12,466; y para el capital humano, 14,652 y 14,843."""
    e = -1 / 173
    z = [tipificada(I, 174, math.sqrt(V)) for I, V in ((0.587496960, 0.002264968), (0.687457813, 0.002238704), (0.698986435, 0.002254493))]
    return abs(e + 0.005780347) < 5e-10 and np.allclose(z, [12.466, 14.652, 14.843], atol=1e-3), f"E(I) = {e:.9f}; I tipificadas {', '.join(f'{v:.3f}' for v in z)}"


def _v_pendiente():
    """Con W estandarizada por filas, I es la pendiente de la regresión del retardo espacial sobre x, y la media de los índices locales."""
    peor = 0.0
    for lado, reina, lam in ((5, False, 0.0), (8, True, 0.6), (10, False, -0.7)):
        x, W = _datos(lado, reina, lam, 3)
        z = x - x.mean()
        peor = max(peor, abs(np.polyfit(z, W @ z, 1)[0] - moran(x, W)), abs(locales(x, W).mean() - moran(x, W)))
    return peor < 1e-12, f"pendiente, media de los índices locales e I coinciden (error máximo {peor:.0e})"


def _v_tamano():
    """Sin dependencia (λ = 0) el contraste por permutaciones rechaza al 5% cerca del 5% de las veces; con λ = 0,6, casi siempre."""
    f = [np.mean([_resultados(dict(_P0, lam=l, semilla=float(s)))["valor p por permutaciones"] <= 0.05 for s in range(1, n + 1)]) for l, n in ((0.0, 300), (0.6, 60))]
    return 0.02 < f[0] < 0.09 and f[1] > 0.8, f"rechaza el {100 * f[0]:.1f}% con λ = 0 (300 muestras) y el {100 * f[1]:.0f}% con λ = 0,6"


def _v_proceso():
    """ε = (I − λW)⁻¹v cumple ε = λWε + v, y en 4000 muestras la covarianza es (I − λW)⁻¹(I − λW)⁻ᵀ; la I media crece con λ."""
    W = por_filas(vecinos(4, False))
    A = np.linalg.inv(np.eye(16) - 0.6 * W)
    v = np.random.default_rng(5).standard_normal((4000, 16))
    X = v @ A.T
    eq = float(np.abs(X - 0.6 * X @ W.T - v).max())
    S = X.T @ X / 4000
    T = A @ A.T
    ee = np.sqrt((T ** 2 + np.outer(np.diag(T), np.diag(T))) / 4000)
    m = [np.mean([moran(*_datos(8, False, l, s)) for s in range(1, 31)]) for l in (-0.6, 0.0, 0.3, 0.6, 0.9)]
    return eq < 1e-12 and np.abs((S - T) / ee).max() < 4.5 and all(a < b for a, b in zip(m, m[1:])), \
        f"covarianza simulada a {np.abs((S - T) / ee).max():.1f} errores estándar como mucho; I media {', '.join(f'{a:.2f}' for a in m)} con λ = −0,6, 0, 0,3, 0,6 y 0,9"


MODELO = Modelo(
    id="e209", nivel=18, nombre="Autocorrelación espacial: la I de Moran",
    xlabel="Variable normalizada (o $I$ de Moran)", ylabel="Retardo espacial (o densidad)",
    parametros=[
        Parametro("lam", _P0["lam"], -0.9, 0.9, 0.1, "Dependencia espacial λ", grupo="proceso", unidad="", definicion="cuánto pesan los vecinos en el valor de cada región"),
        Parametro("lado", _P0["lado"], 4, 10, 1, "Lado de la cuadrícula", grupo="mapa", unidad="regiones", definicion="el mapa tiene lado × lado regiones"),
        Parametro("reina", _P0["reina"], 0, 1, 1, "Vecindad (0 torre, 1 reina)", grupo="mapa", unidad="", definicion="torre: comparten un lado; reina: comparten un lado o un vértice"),
        Parametro("semilla", _P0["semilla"], 1, 60, 1, "Muestra (semilla)", grupo="proceso", unidad="", definicion="qué perturbaciones al azar se usan"),
        Parametro("vista", _P0["vista"], 0, 1, 1, "Gráfico (0 dispersión, 1 permutaciones)", grupo="gráfico", unidad="",
                  definicion="con 0, el diagrama de dispersión de Moran; con 1, la I de 999 repartos al azar"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Las regiones se parecen a sus vecinas más de lo que lo harían si sus valores se hubieran repartido al azar por el mapa?",
        contexto="Los datos de lugares cercanos suelen parecerse. La matriz de vecindades dice quién es vecino de quién y la I de Moran resume en un número cuánto se parecen los vecinos.",
        autores="Moran (1948); matrices de contactos de Anselin (1988), según Quintana y Mendoza. El proceso autorregresivo espacial, de Greene (2011).",
        supuestos=["La vecindad es conocida y no depende de los valores.", "Cada fila de W suma uno: el retardo espacial es la media de los vecinos.",
                   "El contraste supone que, sin dependencia, cualquier reparto de los valores es igual de probable."],
        variables=[("x_i", "valor de la región i — dato simulado"), ("w_ij", "peso de la región j como vecina de i — exógeno"), ("I, I_i", "índices global y local — endógenos"), ("λ", "dependencia espacial — exógena")],
        ecuaciones=[
            Ecuacion("I = \\frac{R}{\\sum_i\\sum_j w_{ij}} \\cdot \\frac{\\sum_i\\sum_j w_{ij}\\,(x_i - \\bar x)(x_j - \\bar x)}{\\sum_i (x_i - \\bar x)^2}", "índice de Moran",
                     "la covariación de cada región con sus vecinas, en proporción de la variación total",
                     Fuente(419, "344", 344, "numerosos estadísticos, uno de los más utilizados es el índice de Moran", "índice"), "s. n.", relacion="literal"),
            Ecuacion("E(I) = \\frac{-1}{R-1}", "valor esperado sin dependencia", "es un poco negativo, y tiende a cero con muchas regiones",
                     Fuente(419, "344", 344, "los pesos de la matriz W, R es el tamaño de muestra", "valor esperado"), "s. n.", relacion="literal"),
            Ecuacion("I^* = \\frac{I - E(I)}{\\sqrt{V(I)}}", "índice tipificado", "con muchas regiones es casi una normal estándar si no hay dependencia",
                     Fuente(419, "345", 345, "Bajo la hipótesis nula de no autocorrelación, el estadístico de Moran es", "tipificado"), "s. n.", relacion="literal"),
            Ecuacion("(Wx)_i = \\sum_{j=1}^{N} w_{ij}\\,x_j", "retardo espacial", "la media ponderada de los valores vecinos",
                     Fuente(419, "346", 346, "se puede leer como una media ponderada de los valores vecinos", "retardo espacial"), "s. n.", relacion="literal", notacion="WY → (Wx)_i, escrito para la región i; y → x"),
            Ecuacion("I_i = \\frac{z_i}{\\sum_i z_i^2 / N}\\,\\sum_{j} w_{ij}\\,z_j", "índice local", "lo que aporta cada región: alto si ella y sus vecinas son altas, o bajas",
                     Fuente(419, "354", 354, "tal es el caso del índice local de Moran que se calcula en cada", "índice local"), "s. n.", relacion="literal",
                     notacion="la obra imprime N_j en el denominador y la suma con el índice i: se leen como N y como suma en j, sobre las vecinas"),
            Ecuacion("\\varepsilon = (I_n - \\lambda\\,W)^{-1}\\,v", "proceso autorregresivo espacial", "de ahí salen los datos: cada valor mezcla el de sus vecinos y una perturbación propia",
                     Fuente(955, "390", 432, "are such that", "proceso"), "s. n.", relacion="literal")],
        derivacion=["\\varepsilon = \\lambda\\,W\\,\\varepsilon + v \\quad \\Rightarrow \\quad (I_n - \\lambda W)\\,\\varepsilon = v",
                    "\\varepsilon = (I_n - \\lambda W)^{-1}\\,v",
                    "\\sum_j w_{ij} = 1 \\quad \\Rightarrow \\quad \\sum_i\\sum_j w_{ij} = R",
                    "I = \\frac{\\sum_i z_i\\,(Wz)_i}{\\sum_i z_i^2} = \\text{pendiente de } Wz \\text{ sobre } z = \\frac{1}{R}\\,\\sum_i I_i"],
        intuicion="En el diagrama cada punto es una región: su valor frente a la media de sus vecinas. Si los puntos se alinean hacia arriba, los altos están junto a los altos; si la nube es "
                  "redonda, el mapa podría haberse repartido al azar.",
        equilibrio="Con λ = 0 la I se queda cerca de −1/(R − 1). Con λ positiva crece; con λ negativa los vecinos se alternan como en un tablero y la I es negativa.",
        limitaciones=["La respuesta depende de la vecindad que se elija.", "La I es global: puede ocultar grupos locales, que ve el índice local.",
                      "No dice por qué se parecen los vecinos.", "El mapa y los valores son simulados (calibración ilustrativa).",
                      "La varianza se toma de las permutaciones: la fórmula impresa en la obra no da la varianza de los repartos."],
        evolucion="Las permutaciones son las de e179. Incorporar la dependencia a una regresión es el modelo espacial de econometría.",
        fuentes=[Fuente(419, "336", 336, "Para ilustrar la forma en la que se construye una matriz binaria de vecindades", "matriz de vecindades"),
                 Fuente(419, "334", 334, "plantea diferentes medidas de vecindad, las cuales se asemejan a un tablero", "torre y reina"),
                 Fuente(419, "349", 349, "permite simular la", "permutaciones"),
                 Fuente(955, "391", 433, "The standard procedure", "contraste")],
        graficos=[FuenteGrafica("deriva", Fuente(419, "345", 345, "presenta en el eje horizontal a la variable", "diagrama de dispersión de Moran"),
                                "s. n.", "variable normalizada en el horizontal y su retardo espacial en el vertical",
                                "un punto por región, las dos medias y la recta de pendiente I; la figura 14.2 de la obra dibuja lo mismo con 174 municipios cuyos datos no publica",
                                busqueda=[419, 955, 1635, 10277]),
                  FuenteGrafica("deriva", Fuente(419, "349", 349, "se obtiene con un proceso de aleatorización", "distribución de I al azar"),
                                "s. n.", "I de Moran en el horizontal y densidad en el vertical", "histograma de la I de 999 repartos al azar de los mismos valores, y la I observada", busqueda=[419, 955, 1635, 10277])],
    ),
    escenarios=[
        Escenario("sin_dependencia", "valores sin dependencia (λ = 0)", {"lam": 0.0},
                  "La nube es redonda: el valor de una región no dice nada de sus vecinas y la I queda dentro de lo que da el azar.",
                  cadena=["λ = 0", "cada región es independiente", "I cerca de −1/(R − 1)", "no se rechaza"],
                  fuente=Fuente(419, "345", 345, "La visualización de un patrón aleatorio", "sin dependencia")),
        Escenario("negativa", "dependencia negativa (λ = −0,9)", {"lam": -0.9},
                  "Cada región tiende a ser lo contrario de sus vecinas, como en un tablero: la recta del diagrama baja.",
                  cadena=["λ < 0", "vecinos de signo contrario", "I negativa", "autocorrelación espacial negativa"],
                  fuente=Fuente(419, "332", 332, "La dependencia espacial puede ser positiva o negativa", "negativa")),
        Escenario("permutaciones", "la I frente a 999 repartos al azar", {"vista": 1.0},
                  "La I observada queda muy a la derecha de las que salen al barajar los valores por el mapa: la dependencia es significativa.",
                  cadena=["se barajan los valores", "I de cada reparto", "I observada en el extremo", "valor p pequeño"],
                  fuente=Fuente(419, "349", 349, "se obtiene con un proceso de aleatorización", "permutaciones")),
        Escenario("vecindad_reina", "el mismo proceso con vecindad de reina", {"reina": 1.0},
                  "Con la reina cada región tiene 6,6 vecinas en promedio, en vez de 3,5: el retardo promedia más regiones y la I pasa de 0,40 a 0,28.",
                  cadena=["más vecinas por región", "el retardo promedia más", "los datos se generan con otra W", "la I cambia"],
                  fuente=Fuente(419, "334", 334, "plantea diferentes medidas de vecindad, las cuales se asemejan a un tablero", "reina")),
    ],
    verificaciones=[
        Verificacion("la matriz de vecindades de 3 × 3", _v_matriz),
        Verificacion("E(I) con todas las permutaciones", _v_esperanza),
        Verificacion("las I tipificadas que publica la obra", _v_tipificada),
        Verificacion("I es una pendiente y la media de los índices locales", _v_pendiente),
        Verificacion("tamaño y potencia del contraste", _v_tamano),
        Verificacion("el proceso autorregresivo espacial", _v_proceso),
    ],
)

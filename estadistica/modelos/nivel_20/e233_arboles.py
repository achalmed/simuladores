"""simuladores/estadistica/modelos/nivel_20/e233_arboles.py — árboles de clasificación, bagging y bosques aleatorios (sección XX).

Impureza de un nodo con proporción p de la clase 2 (Hastie, Tibshirani y Friedman, sección 9.2.3):
  error de clasificación 1 − máx(p, 1 − p)      Gini 2p(1 − p)      entropía −p log p − (1 − p) log(1 − p)
Promedio de árboles (sección 8.7.1): N = 30, cinco variables normales con correlación 0,95, P(Y = 1 | x₁ ≤ 0,5) = 0,2 y
P(Y = 1 | x₁ > 0,5) = 0,8; un árbol por remuestra; en cada corte se mira un número m de variables al azar (m = 5 es bagging).
Reúne los temas e233 (árboles) y e234 (bosques aleatorios) del temario.
"""

from functools import lru_cache
import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_NMIN, _P = 5, 5                                                    # tamaño mínimo de un nodo que se parte; variables


def error_clas(p):
    return 1 - np.maximum(p, 1 - p)


def gini(p):
    return 2 * p * (1 - p)


def entropia(p):
    p = np.asarray(p, float)
    return -(np.where(p > 0, p * np.log(np.maximum(p, 1e-300)), 0) + np.where(p < 1, (1 - p) * np.log(np.maximum(1 - p, 1e-300)), 0))


def corte(medida, a1, a2, b1, b2):
    """Impureza de los dos nodos (a1, a2) y (b1, b2), ponderada por su tamaño."""
    n, m = a1 + a2, b1 + b2
    return float((n * medida(a2 / n) + m * medida(b2 / m)) / (n + m))


def mejor_corte(X, y):
    """(columna, umbral, Gini ponderado) del mejor corte de un nodo, probando todos los cortes de todas las columnas de X."""
    n = len(y)
    o = np.argsort(X, axis=0, kind="stable")
    Xs = np.take_along_axis(X, o, 0)
    c = np.cumsum(y[o], axis=0)[:-1]
    k = np.arange(1, n)[:, None]
    tot = y.sum()
    g = 2 * (c * (k - c) / k + (tot - c) * ((n - k) - (tot - c)) / (n - k)) / n
    g = np.where(Xs[1:] > Xs[:-1], g, np.inf)
    i, j = np.unravel_index(int(np.argmin(g)), g.shape)
    return j, (Xs[i, j] + Xs[i + 1, j]) / 2, float(g[i, j])


def arbol(X, y, Xt, m, g):
    """Árbol sin podar hecho con (X, y): probabilidad de la clase 1 que da a cada fila de Xt."""
    sal = np.empty(len(Xt))
    pila = [(np.arange(len(y)), np.arange(len(Xt)))]
    while pila:
        q, t = pila.pop()
        p = y[q].mean()
        if len(q) <= _NMIN or p == 0 or p == 1:
            sal[t] = p
            continue
        cols = np.arange(_P) if m >= _P else g.choice(_P, m, replace=False)
        sub = X[q][:, cols]
        j, u, gi = mejor_corte(sub, y[q])
        if not math.isfinite(gi):
            sal[t] = p
            continue
        izq, ti = sub[:, j] <= u, Xt[t, cols[j]] <= u
        pila += [(q[izq], t[ti]), (q[~izq], t[~ti])]
    return sal


def _muestra(g, n, corr):
    X = math.sqrt(corr) * g.standard_normal((n, 1)) + math.sqrt(1 - corr) * g.standard_normal((n, _P))
    return X, (g.random(n) < np.where(X[:, 0] > 0.5, 0.8, 0.2)).astype(float)


@lru_cache(maxsize=64)
def _curvas_error(corr, m, B, semilla):
    """(error de prueba del árbol original, por consenso según b, por probabilidad según b)."""
    g = np.random.default_rng(8700 + semilla)
    X, y = _muestra(g, 30, corr)
    Xt, yt = _muestra(g, 2000, corr)
    e0 = float(np.mean((arbol(X, y, Xt, _P, g) > 0.5) != yt))
    P = np.empty((B, 2000))
    for b in range(B):
        i = g.integers(0, 30, 30)
        P[b] = arbol(X[i], y[i], Xt, m, g)
    k = np.arange(1, B + 1)[:, None]
    cons = np.mean((np.cumsum(P > 0.5, axis=0) / k > 0.5) != yt, axis=1)
    prob = np.mean((np.cumsum(P, axis=0) / k > 0.5) != yt, axis=1)
    return e0, cons, prob


def _leer(p):
    return (round(p["corr"], 6), int(round(p["m"])), int(round(p["B"])), int(round(p["semilla"])))


def _resultados(p):
    a, b = p["n1"], p["n2"]
    e0, c, q = _curvas_error(*_leer(p))
    return {"Gini antes del corte": 0.5, "Gini después del corte": corte(gini, a, b, 400 - a, 400 - b), "entropía después del corte": corte(entropia, a, b, 400 - a, 400 - b),
            "error de clasificación después": corte(error_clas, a, b, 400 - a, 400 - b), "error de prueba de un árbol": e0,
            "error de prueba por consenso": float(c[-1]), "error de prueba por probabilidad": float(q[-1])}


def _curvas(p):
    r = _resultados(p)
    if p["vista"] < 0.5:
        g = np.linspace(0, 1, 301)
        a, b = p["n1"], p["n2"]
        pl, pr = b / (a + b), (400 - b) / (800 - a - b)
        return {"lineas": {"error de clasificación": (g, error_clas(g), config.AZUL2), "índice de Gini": (g, gini(g), config.DORADO),
                           "entropía (a escala)": (g, entropia(g) / (2 * math.log(2)), config.VERDE)},
                "puntos": [(pl, float(gini(pl)), "izquierdo"), (pr, float(gini(pr)), "derecho")],
                "anotacion": (f"Gini: de 0.500 a {r['Gini después del corte']:.3f}\nentropía: de 0.693 a {r['entropía después del corte']:.3f}\n"
                              f"error de clasificación: de 0.500 a {r['error de clasificación después']:.3f}")}
    e0, c, q = _curvas_error(*_leer(p))
    x = np.arange(1, len(c) + 1).astype(float)
    ext = np.array([0.0, float(len(c))])
    return {"lineas": {"consenso (voto)": (x, c, config.DORADO), "probabilidad media": (x, q, config.VERDE),
                       "un solo árbol": (ext, np.full(2, e0), config.ROJO), "error de Bayes": (ext, np.full(2, 0.2), config.GRIS)},
            "anotacion": f"un árbol: {e0:.3f}\n{len(c)} árboles: {c[-1]:.3f} (voto) y {q[-1]:.3f} (probabilidad)"}


def _ecuaciones_calibradas(p):
    a, b, r = p["n1"], p["n2"], _resultados(p)
    n = a + b
    return [f"({a:.0f},\\, {b:.0f}) \\;|\\; ({400 - a:.0f},\\, {400 - b:.0f}): \\qquad p_{{izq}} = {b / n:.3f}, \\quad p_{{der}} = {(400 - b) / (800 - n):.3f}",
            f"Gini = \\frac{{{n:.0f}}}{{800}}\\,({gini(b / n):.3f}) + \\frac{{{800 - n:.0f}}}{{800}}\\,({gini((400 - b) / (800 - n)):.3f}) = {r['Gini después del corte']:.4f}",
            f"\\text{{error de prueba: }} {r['error de prueba de un árbol']:.3f} \\;(\\text{{un árbol}}), \\quad {r['error de prueba por consenso']:.3f} \\;(\\text{{voto de }} B = {p['B']:.0f}), \\quad {r['error de prueba por probabilidad']:.3f} \\;(\\text{{probabilidad}})"]


_P0 = {"n1": 300.0, "n2": 100.0, "m": 5.0, "B": 60.0, "corr": 0.95, "semilla": 1.0, "vista": 0.0}


def _v_cortes():
    """Los dos cortes de la obra: (300, 100)|(100, 300) y (200, 400)|(200, 0) yerran lo mismo, 0,25, y Gini y entropía prefieren el segundo."""
    A = [corte(f, 300, 100, 100, 300) for f in (error_clas, gini, entropia)]
    C = [corte(f, 200, 400, 200, 0) for f in (error_clas, gini, entropia)]
    return abs(A[0] - 0.25) < 1e-12 and abs(C[0] - 0.25) < 1e-12 and C[1] < A[1] and C[2] < A[2], \
        f"error 0,25 en los dos; Gini {A[1]:.3f} y {C[1]:.3f}; entropía {A[2]:.3f} y {C[2]:.3f}"


def _v_gini():
    """Gini es la probabilidad de errar si se asigna la clase al azar según las proporciones, y el doble de la varianza de un 0-1 (simulado)."""
    g, peor = np.random.default_rng(233), 0.0
    for p in (0.1, 0.35, 0.5):
        n = 200000
        y, d = g.random(n) < p, g.random(n) < p
        peor = max(peor, abs(float(np.mean(y != d)) - float(gini(p))) / math.sqrt(gini(p) / n), abs(2 * float(y.var()) - float(gini(p))) * 100)
    return peor < 4, f"tres proporciones: la regla al azar yerra 2p(1 − p) (a {peor:.1f} errores estándar como mucho)"


def _v_mejor_corte():
    """El corte que elige el algoritmo, por sumas acumuladas, es el de menor Gini entre todos, probados uno a uno."""
    g, peor = np.random.default_rng(9), 0.0
    for _ in range(60):
        X, y = _muestra(g, 25, 0.6)
        mejor = math.inf
        for j in range(_P):
            for u in np.sort(X[:, j])[:-1]:
                i = X[:, j] <= u
                mejor = min(mejor, corte(gini, (1 - y[i]).sum(), y[i].sum(), (1 - y[~i]).sum(), y[~i].sum()))
        peor = max(peor, abs(mejor - mejor_corte(X, y)[2]))
    return peor < 1e-12, f"60 nodos de 25 casos, 120 cortes en cada uno: mismo Gini (error máximo {peor:.0e})"


def _v_poblacion():
    """El diseño: correlación 0,95 entre variables y error de Bayes 0,2 con la regla x₁ > 0,5."""
    X, y = _muestra(np.random.default_rng(4), 200000, 0.95)
    R = np.corrcoef(X.T)
    e = float(np.mean((X[:, 0] > 0.5) != y))
    return abs(R[0, 1] - 0.95) < 0.002 and abs(R[2, 4] - 0.95) < 0.002 and abs(e - 0.2) < 4 * math.sqrt(0.16 / 200000), f"correlaciones {R[0, 1]:.3f} y {R[2, 4]:.3f}; error de la regla de Bayes {e:.4f}"


def _v_promedio():
    """Promediar mejora: en 40 muestras el error medio del voto baja del de un árbol, y el de la probabilidad no es peor con pocos árboles (figura 8.10)."""
    R = [_curvas_error(0.95, 5, 30, s) for s in range(1, 41)]
    uno, voto, prob = np.mean([r[0] for r in R]), np.mean([r[1][-1] for r in R]), np.mean([r[2][-1] for r in R])
    v3, p3 = np.mean([r[1][2] for r in R]), np.mean([r[2][2] for r in R])
    return voto < uno - 0.005 and prob < uno - 0.005 and p3 < v3 + 0.004 and min(r[1].min() for r in R) > 0.15, \
        f"error de prueba medio: un árbol {uno:.3f}, voto de 30 {voto:.3f}, probabilidad {prob:.3f} (Bayes 0,2)"


def _v_varianza():
    """(15.1): la varianza de la media de B variables con correlación ρ es ρσ² + (1 − ρ)σ²/B, simulada."""
    g, peor = np.random.default_rng(151), 0.0
    for rho, B in ((0.5, 1), (0.5, 10), (0.05, 25), (0.9, 100)):
        n = 100000
        m = math.sqrt(rho) * g.standard_normal(n) + math.sqrt((1 - rho) / B) * g.standard_normal(n)        # media de B equicorreladas
        chico = math.sqrt(rho) * g.standard_normal((4000, 1)) + math.sqrt(1 - rho) * g.standard_normal((4000, B))
        v = rho + (1 - rho) / B
        peor = max(peor, abs(m.var() / v - 1) / math.sqrt(2 / n), abs(chico.mean(1).var() / v - 1) / math.sqrt(2 / 4000))
    return peor < 4, f"cuatro casos: la varianza simulada se aparta {peor:.1f} errores estándar como mucho; con ρ = 0,5 no baja de la mitad por mucho que crezca B"


MODELO = Modelo(
    id="e233", nivel=20, nombre="Árboles: impureza de un corte y promedio de árboles",
    xlabel="Proporción $p$ de la clase 2 (o número de árboles)", ylabel="Impureza (o error de prueba)",
    parametros=[
        Parametro("n1", _P0["n1"], 20, 380, 10, "Clase 1 al nodo izquierdo", grupo="corte", unidad="casos", definicion="de los 400 casos de la clase 1, los que van a la izquierda"),
        Parametro("n2", _P0["n2"], 0, 400, 10, "Clase 2 al nodo izquierdo", grupo="corte", unidad="casos", definicion="de los 400 casos de la clase 2, los que van a la izquierda"),
        Parametro("m", _P0["m"], 1, 5, 1, "Variables que se miran en cada corte m", grupo="bosque", unidad="variables", definicion="cuántas de las cinco, al azar; con 5 es bagging y con menos, un bosque aleatorio"),
        Parametro("B", _P0["B"], 10, 100, 10, "Número de árboles B", grupo="bosque", unidad="árboles", definicion="remuestras, con un árbol en cada una"),
        Parametro("corr", _P0["corr"], 0.0, 0.95, 0.05, "Correlación entre variables", grupo="datos", unidad="", definicion="correlación de cada par de las cinco variables"),
        Parametro("semilla", _P0["semilla"], 1, 60, 1, "Muestra (semilla)", grupo="datos", unidad="", definicion="qué muestra de 30 casos y qué prueba de 2000 se usan"),
        Parametro("vista", _P0["vista"], 0, 1, 1, "Gráfico (0 impureza, 1 error)", grupo="gráfico", unidad="", definicion="con 0, las tres medidas de impureza; con 1, el error de prueba según el número de árboles"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo decide un árbol por dónde partir los datos, y por qué muchos árboles malos juntos predicen mejor que uno?",
        contexto="Un árbol parte los datos en dos una y otra vez buscando nodos puros. Es fácil de leer, pero cambia mucho con otra muestra. Promediar árboles hechos con remuestras "
                 "quita esa varianza, y más cuanto menos se parezcan entre sí.",
        autores="Exposición y ejemplos de Hastie, Tibshirani y Friedman (2008), secciones 8.7, 9.2 y 15.2.",
        supuestos=["Hay dos clases.", "Los árboles no se podan y no parten nodos de cinco casos o menos.", "Cada árbol usa una remuestra con reemplazo del mismo tamaño que la muestra."],
        variables=[("p", "proporción de la clase 2 en un nodo"), ("Q", "impureza del nodo — endógena"), ("B, m", "árboles y variables por corte — exógenos"), ("ρ", "correlación entre árboles")],
        ecuaciones=[
            Ecuacion("1 - \\max(p,\\, 1-p), \\qquad 2\\,p\\,(1-p), \\qquad -p\\,\\log p - (1-p)\\,\\log(1-p)", "tres medidas de impureza", "error de clasificación, índice de Gini y entropía: cero si el nodo es puro y máximas si está a medias",
                     Fuente(9796, "309", 328, "is the proportion in the second class, these three mea", "impureza"), "(9.17)", relacion="literal"),
            Ecuacion("\\frac{N_L}{N}\\,Q_L + \\frac{N_R}{N}\\,Q_R", "impureza de un corte", "la de los dos hijos, cada uno con el peso de su tamaño",
                     Fuente(9796, "309", 328, "weight the node impurity measures by the number", "ponderar"), "s. n.", relacion="algebra",
                     pasos="la obra manda ponderar las impurezas por el número de observaciones de cada hijo: se dividen los pesos N_L y N_R entre el total N"),
            Ecuacion("\\hat f_{bag}(x) = \\frac{1}{B}\\,\\sum_{b=1}^{B}\\hat f^{*b}(x)", "promedio de árboles", "cada árbol se hace con una remuestra; se promedian las probabilidades o se vota",
                     Fuente(9796, "282", 301, "The bagging estimate is defined by", "bagging"), "(8.51)", relacion="literal"),
            Ecuacion("\\rho\\,\\sigma^2 + \\frac{1-\\rho}{B}\\,\\sigma^2", "varianza del promedio", "más árboles quitan el segundo término; el primero solo baja si los árboles se parecen menos",
                     Fuente(9796, "588", 607, "necessarily independent) with positive pairwise correlation", "varianza"), "(15.1)", relacion="literal"),
            Ecuacion("Pr(Y=1\\,|\\,x_1 \\leq 0.5) = 0.2, \\qquad Pr(Y=1\\,|\\,x_1 > 0.5) = 0.8", "de dónde salen los datos", "solo importa x₁, pero las otras cuatro se le parecen mucho",
                     Fuente(9796, "283", 302, "each having a standard Gaussian distribution with pairwise correlation", "los datos"), "s. n.", relacion="literal")],
        derivacion=["Var\\left(\\frac{1}{B}\\,\\sum_b T_b\\right) = \\frac{1}{B^2}\\left[B\\,\\sigma^2 + B\\,(B-1)\\,\\rho\\,\\sigma^2\\right]",
                    "= \\frac{\\sigma^2}{B} + \\frac{B-1}{B}\\,\\rho\\,\\sigma^2",
                    "= \\rho\\,\\sigma^2 + \\frac{1-\\rho}{B}\\,\\sigma^2"],
        intuicion="Dos cortes pueden equivocarse igual y uno ser mejor: el que deja un nodo puro ya no tiene nada que hacer allí. Gini y entropía lo notan porque son curvas; el error, que son "
                  "dos rectas, no.",
        equilibrio="Con muchos árboles el error se estabiliza: queda la parte que comparten. Mirar menos variables en cada corte los hace más distintos.",
        limitaciones=["Al promediar se pierde el árbol que se podía leer.", "Si un clasificador es malo, el voto puede hacerlo peor.",
                      "Con 30 datos el resultado depende mucho de la muestra.", "El boosting, que no promedia sino que corrige, es otro modelo (e235).",
                      "La obra llega a 200 árboles; aquí, a 100, por tiempo de cálculo."],
        evolucion="Las remuestras son las de e174. La varianza que se quita es la de e226. Otra frontera, con márgenes, en e238.",
        fuentes=[Fuente(9796, "310", 329, "Both splits produce a mis", "dos cortes"),
                 Fuente(9796, "308", 327, "The preferred strategy is to grow a large tree", "árbol grande"),
                 Fuente(9796, "285", 304, "in short because averaging reduces", "por qué promediar"),
                 Fuente(9796, "589", 608, "will reduce the correlation between any pair of trees", "bosques")],
        graficos=[FuenteGrafica("reproduce", Fuente(9796, "309", 328, "Node impurity measures for two-class classification, as a function", "impureza"),
                                "FIGURE 9.3", "proporción p de la clase 2 en el horizontal e impureza en el vertical", "las tres curvas, con la entropía a escala para pasar por (0,5, 0,5); se señalan los dos nodos del corte sobre la de Gini"),
                  FuenteGrafica("reproduce", Fuente(9796, "285", 304, "Error curves for the bagging example of Figure", "error según B"),
                                "FIGURE 8.10", "número de remuestras en el horizontal y error de prueba en el vertical", "el error del voto y de la probabilidad media según el número de árboles, el de un solo árbol y el de Bayes")],
    ),
    escenarios=[
        Escenario("nodo_puro", "el corte (200, 400) y (200, 0)", {"n1": 200.0, "n2": 400.0},
                  "Yerra lo mismo que el de la base, 0,25, pero deja un nodo puro: el Gini baja de 0,375 a 0,333 y la entropía también.",
                  cadena=["un nodo con una sola clase", "el otro algo más mezclado", "mismo error", "↓ Gini y entropía"],
                  fuente=Fuente(9796, "310", 329, "but the second split produces a pure node", "segundo corte")),
        Escenario("muchos_arboles", "error de prueba al promediar cien árboles", {"vista": 1.0, "B": 100.0},
                  "Las dos curvas bajan del error de un solo árbol y se quedan oscilando: la mejora viene de quitar varianza, porque los cinco predictores casi se confunden.",
                  cadena=["remuestras", "árboles distintos", "se promedian", "↓ varianza, ↓ error"],
                  fuente=Fuente(9796, "283", 302, "Bagging succeeds in smoothing out this variance", "bagging")),
        Escenario("bosque", "un bosque que mira una variable por corte", {"vista": 1.0, "m": 1.0},
                  "Cada corte mira una sola variable al azar: los árboles se parecen menos entre sí, a cambio de que cada uno sea peor.",
                  cadena=["m = 1", "↓ correlación entre árboles", "cada árbol yerra más", "el promedio decide"],
                  fuente=Fuente(9796, "589", 608, "will reduce the correlation between any pair of trees", "bosque")),
    ],
    verificaciones=[
        Verificacion("los dos cortes de (400, 400)", _v_cortes),
        Verificacion("qué mide el índice de Gini", _v_gini),
        Verificacion("el mejor corte, uno a uno", _v_mejor_corte),
        Verificacion("el diseño de los datos", _v_poblacion),
        Verificacion("promediar baja el error de prueba", _v_promedio),
        Verificacion("varianza de un promedio correlacionado", _v_varianza),
    ],
)

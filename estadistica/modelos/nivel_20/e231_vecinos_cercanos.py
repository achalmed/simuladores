"""simuladores/estadistica/modelos/nivel_20/e231_vecinos_cercanos.py — k vecinos más cercanos (sección XX).

La mezcla de Hastie, Tibshirani y Friedman (sección 2.3.3): diez medias de N((1, 0), I) para la clase azul y diez de N((0, 1), I)
para la naranja; cada observación sale de N(m, I/5) con una media m de su clase elegida al azar; 100 observaciones por clase.
  Pr(Y = j | X = x₀) = (1/k) Σ_{i en N_k(x₀)} I(y_i = j)      se elige la clase con más votos entre los k más cercanos
  grados de libertad N/k      error de Bayes 1 − E[máx_j Pr(Y = j | X)]
"""

from functools import lru_cache
import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _marcas as M
import config

_N = 200                                                            # 100 por clase
_KS = np.arange(1, 152, 2)


def _puntos(g, medias, n, v):
    """n observaciones de una clase: una media al azar más N(0, v I)."""
    return medias[g.integers(0, 10, n)] + math.sqrt(v) * g.standard_normal((n, 2))


def densidad(X, medias, v):
    """Densidad de la mezcla de diez normales en cada fila de X."""
    d2 = ((X[:, None, 0] - medias[None, :, 0]) ** 2 + (X[:, None, 1] - medias[None, :, 1]) ** 2)
    return np.exp(-d2 / (2 * v)).mean(1) / (2 * math.pi * v)


@lru_cache(maxsize=48)
def _datos(v, medias, muestra):
    g = np.random.default_rng(230 + medias)
    ma, mn = g.standard_normal((10, 2)) + [1, 0], g.standard_normal((10, 2)) + [0, 1]
    g = np.random.default_rng(9000 + muestra)
    X = np.vstack([_puntos(g, ma, 100, v), _puntos(g, mn, 100, v)])
    Xt = np.vstack([_puntos(g, ma, 1000, v), _puntos(g, mn, 1000, v)])
    return X, np.repeat([0.0, 1.0], 100), Xt, np.repeat([0.0, 1.0], 1000), ma, mn


def proporcion(X, y, Xt):
    """Para cada fila de Xt y cada k = 1 … N, la proporción de la clase 1 entre sus k vecinos."""
    d2 = (Xt ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None] - 2 * Xt @ X.T
    return np.cumsum(y[np.argsort(d2, axis=1)], axis=1) / np.arange(1, len(y) + 1)


def bayes(ma, mn, v, n=140):
    """Error de Bayes: la mitad de la integral del mínimo de las dos densidades."""
    a = np.vstack([ma, mn])
    x = np.linspace(a[:, 0].min() - 4.5 * math.sqrt(v), a[:, 0].max() + 4.5 * math.sqrt(v), n)
    y = np.linspace(a[:, 1].min() - 4.5 * math.sqrt(v), a[:, 1].max() + 4.5 * math.sqrt(v), n)
    f = []
    for m in (ma, mn):                                             # la densidad es una suma de productos de normales
        A = np.exp(-(x[:, None] - m[None, :, 0]) ** 2 / (2 * v))
        B = np.exp(-(y[:, None] - m[None, :, 1]) ** 2 / (2 * v))
        f.append(A @ B.T / (10 * 2 * math.pi * v))
    return 0.5 * float(np.minimum(*f).sum()) * float((x[1] - x[0]) * (y[1] - y[0]))


@lru_cache(maxsize=48)
def _errores(v, medias, muestra):
    """(error de entrenamiento y de prueba por k = 1 … 200, errores del modelo lineal, error de Bayes)."""
    X, y, Xt, yt, ma, mn = _datos(v, medias, muestra)
    tr = ((proporcion(X, y, X) > 0.5) != y[:, None]).mean(0)
    te = ((proporcion(X, y, Xt) > 0.5) != yt[:, None]).mean(0)
    A, At = np.column_stack([np.ones(_N), X]), np.column_stack([np.ones(len(Xt)), Xt])
    b = np.linalg.solve(A.T @ A, A.T @ y)
    return tr, te, float(np.mean((A @ b > 0.5) != y)), float(np.mean((At @ b > 0.5) != yt)), bayes(ma, mn, v)


def _leer(p):
    return int(round(p["k"])), (round(p["v"], 6), int(round(p["medias"])), int(round(p["muestra"])))


def _resultados(p):
    k, c = _leer(p)
    tr, te, lt, lp, eb = _errores(*c)
    return {"error de entrenamiento": float(tr[k - 1]), "error de prueba": float(te[k - 1]), "error de Bayes": eb, "k con menor error de prueba": float(_KS[te[_KS - 1].argmin()]),
            "menor error de prueba": float(te[_KS - 1].min()), "error de prueba del modelo lineal": lp, "error de entrenamiento del modelo lineal": lt, "grados de libertad N/k": _N / k}


def _frontera(k, c, m=70):
    """Borde entre las dos regiones de decisión, celda a celda, en una malla m × m."""
    X, y, _a, _b, _c, _d = _datos(*c)
    lo, hi = X.min(0) - 0.3, X.max(0) + 0.3
    gx, gy = np.linspace(lo[0], hi[0], m), np.linspace(lo[1], hi[1], m)
    G = np.column_stack([np.repeat(gx, m), np.tile(gy, m)])
    d2 = (G ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None] - 2 * G @ X.T
    Z = (y[np.argpartition(d2, min(k, _N - 1) - 1, axis=1)[:, :k]].mean(1) > 0.5).reshape(m, m)
    dx, dy = (gx[1] - gx[0]) / 2, (gy[1] - gy[0]) / 2
    px, py = [], []
    i, j = np.nonzero(Z[1:] != Z[:-1])                              # entre columnas: un tramo vertical
    for a, b in zip(i, j):
        px += [gx[a] + dx, gx[a] + dx, np.nan]
        py += [gy[b] - dy, gy[b] + dy, np.nan]
    i, j = np.nonzero(Z[:, 1:] != Z[:, :-1])                        # entre filas: un tramo horizontal
    for a, b in zip(i, j):
        px += [gx[a] - dx, gx[a] + dx, np.nan]
        py += [gy[b] + dy, gy[b] + dy, np.nan]
    if px:                                                          # un punto suelto (no se dibuja): deja sitio a la leyenda
        px, py = px + [lo[0]], py + [hi[1] + 0.3 * (hi[1] - lo[1])]
    return np.array(px), np.array(py), hi - lo


def _curvas(p):
    k, c = _leer(p)
    tr, te, lt, lp, eb = _errores(*c)
    if p["vista"] >= 0.5:
        X, y, _a, _b, _c, _d = _datos(*c)
        fx, fy, (an, al) = _frontera(k, c)
        a, b = X[y == 0], X[y == 1]
        lineas = {"clase azul": (*M.marcas(a[:, 0], a[:, 1], "x", an, al, 0.7), config.AZUL2), "clase naranja": (*M.marcas(b[:, 0], b[:, 1], "o", an, al, 0.6), config.DORADO)}
        if len(fx) > 1:
            lineas["frontera de decisión"] = (fx, fy, config.AZUL)
        return {"lineas": lineas}                                   # los errores de ese k están en los resultados: en el gráfico no queda sitio
    x = np.log10(_N / _KS)
    ext = np.array([x.min(), x.max()])
    return {"lineas": {"entrenamiento": (x, tr[_KS - 1], config.AZUL2), "prueba": (x, te[_KS - 1], config.DORADO), "error de Bayes": (ext, np.full(2, eb), config.ROJO)},
            "puntos": [(math.log10(3), lp, "lineal, prueba"), (math.log10(3), lt, "lineal, entrenamiento"), (math.log10(_N / k), float(te[k - 1]), f"k = {k}")],
            "anotacion": f"k = {k}: entrenamiento {100 * tr[k - 1]:.1f}%, prueba {100 * te[k - 1]:.1f}%"}


def _ecuaciones_calibradas(p):
    k, c = _leer(p)
    r = _resultados(p)
    X, y, _a, _b, _c, _d = _datos(*c)
    q = proporcion(X, y, np.array([[0.5, 0.5]]))[0, k - 1]
    return [f"\\hat Pr(\\text{{naranja}}\\,|\\,X = (0.5,\\, 0.5)) = \\frac{{{q * k:.0f}}}{{{k}}} = {q:.3f}",
            f"\\frac{{N}}{{k}} = \\frac{{{_N}}}{{{k}}} = {_N / k:.1f}",
            f"\\text{{error: }} {r['error de entrenamiento']:.3f} \\;(\\text{{entrenamiento}}), \\quad {r['error de prueba']:.3f} \\;(\\text{{prueba}}), \\quad {r['error de Bayes']:.3f} \\;(\\text{{Bayes}})"]


_P0 = {"k": 15.0, "v": 0.2, "medias": 1.0, "muestra": 1.0, "vista": 0.0}


def _v_ejercicio():
    """Ejercicio 7 del capítulo 2 de James y otros: seis observaciones y el punto (0, 0, 0); distancias, K = 1 da verde y K = 3, rojo."""
    X = np.array([[0, 3, 0], [2, 0, 0], [0, 1, 3], [0, 1, 2], [-1, 0, 1], [1, 1, 1]], float)
    y = np.array([1, 1, 1, 0, 0, 1.0])                              # 1 = rojo, 0 = verde
    d = np.sqrt((X ** 2).sum(1))
    q = proporcion(X, y, np.zeros((1, 3)))[0]
    ok = np.allclose(d, np.sqrt([9, 4, 10, 5, 2, 3])) and q[0] == 0 and abs(q[2] - 2 / 3) < 1e-12
    return bool(ok), f"distancias {', '.join(f'{v:.2f}' for v in d)}; con K = 1, verde; con K = 3, dos rojos de tres"


def _v_vecinos():
    """Las proporciones frente a buscar los k vecinos uno a uno; y al añadir un punto lejano no cambia nada."""
    X, y, Xt, _t, _a, _b = _datos(0.2, 3, 4)
    q, peor = proporcion(X, y, Xt[:60]), 0.0
    for i in range(60):
        o = sorted(range(_N), key=lambda j: (X[j, 0] - Xt[i, 0]) ** 2 + (X[j, 1] - Xt[i, 1]) ** 2)
        for k in (1, 7, 51):
            peor = max(peor, abs(sum(y[o[j]] for j in range(k)) / k - q[i, k - 1]))
    q2 = proporcion(np.vstack([X, [50, 50]]), np.append(y, 1.0), Xt[:60])
    return peor < 1e-12 and np.array_equal(q2[:, :_N], q), f"180 votaciones iguales (diferencia {peor:.0e})"


def _v_bayes():
    """El error de Bayes por integración frente al de la regla de densidades en 100 000 observaciones nuevas, en tres mezclas."""
    g, peor = np.random.default_rng(21), 0.0
    for c in ((0.2, 1, 1), (0.2, 5, 1), (0.5, 2, 1)):
        _X, _y, _Xt, _yt, ma, mn = _datos(*c)
        n, e = 50000, bayes(ma, mn, c[0])
        A, B = _puntos(g, ma, n, c[0]), _puntos(g, mn, n, c[0])
        m = 0.5 * (np.mean(densidad(A, mn, c[0]) > densidad(A, ma, c[0])) + np.mean(densidad(B, ma, c[0]) > densidad(B, mn, c[0])))
        peor = max(peor, abs(float(m) - e) / math.sqrt(e * (1 - e) / (2 * n)))
    return peor < 4, f"tres mezclas: la integral y la simulación se apartan {peor:.1f} errores estándar como mucho"


def _v_figura():
    """Lo que dice la obra: con k = 1 el error de entrenamiento es 0; el de prueba tiene forma de U, no baja del de Bayes y el mejor k queda en medio."""
    R = [_errores(0.2, s, s) for s in range(1, 31)]
    cero = max(r[0][0] for r in R)
    med = np.mean([r[1] for r in R], axis=0)
    b = np.mean([r[4] for r in R])
    mejor = int(_KS[med[_KS - 1].argmin()])
    return cero == 0 and 3 <= mejor <= 41 and med[0] > med[mejor - 1] + 0.02 and med[150] > med[mejor - 1] + 0.02 and med.min() > b, \
        f"30 mezclas: entrenamiento 0 con k = 1; prueba media {med[0]:.3f} con k = 1, {med[mejor - 1]:.3f} con k = {mejor} y {med[150]:.3f} con k = 151; Bayes {b:.3f}"


def _v_un_vecino():
    """Con muchos datos, un vecino yerra entre el error de Bayes y el doble: 20 000 de entrenamiento en dos mezclas."""
    g, ok, tx = np.random.default_rng(5), True, []
    for s in (1, 4):
        _X, _y, _Xt, _yt, ma, mn = _datos(0.2, s, 1)
        X = np.vstack([_puntos(g, ma, 10000, 0.2), _puntos(g, mn, 10000, 0.2)])
        Xt = np.vstack([_puntos(g, ma, 1500, 0.2), _puntos(g, mn, 1500, 0.2)])
        y, yt = np.repeat([0, 1], 10000), np.repeat([0, 1], 1500)
        e = float(np.mean([y[((X - x) ** 2).sum(1).argmin()] != t for x, t in zip(Xt, yt)]))
        b = bayes(ma, mn, 0.2)
        ok = ok and b - 0.02 < e < 2 * b + 0.02
        tx.append(f"{e:.3f} frente a Bayes {b:.3f}")
    return ok, "error de un vecino: " + "; ".join(tx)


MODELO = Modelo(
    id="e231", nivel=20, nombre="K vecinos más cercanos",
    xlabel="Logaritmo decimal de $N/k$ (o $X_1$)", ylabel="Error de clasificación (o $X_2$)",
    parametros=[
        Parametro("k", _P0["k"], 1, 151, 2, "Vecinos k", grupo="modelo", unidad="vecinos", definicion="cuántas observaciones cercanas votan"),
        Parametro("v", _P0["v"], 0.05, 1.0, 0.05, "Varianza de cada grupo", grupo="datos", unidad="", definicion="varianza de las observaciones alrededor de su media (en la obra, 1/5)"),
        Parametro("medias", _P0["medias"], 1, 30, 1, "Medias de los grupos (semilla)", grupo="datos", unidad="", definicion="qué diez medias tiene cada clase"),
        Parametro("muestra", _P0["muestra"], 1, 30, 1, "Muestra (semilla)", grupo="datos", unidad="", definicion="qué 200 observaciones de entrenamiento y 2000 de prueba se usan"),
        Parametro("vista", _P0["vista"], 0, 1, 1, "Gráfico (0 errores, 1 frontera)", grupo="gráfico", unidad="", definicion="con 0, los errores según N/k; con 1, los datos y la frontera de decisión"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Para clasificar un punto nuevo se pregunta a sus vecinos. ¿A cuántos: al más cercano o a medio pueblo?",
        contexto="Es el método que menos supone: no hay forma de la frontera, solo la idea de que los puntos cercanos se parecen. Todo depende de cuántos vecinos votan.",
        autores="Exposición y ejemplo de Hastie, Tibshirani y Friedman (2008), sección 2.3; notación de James, Witten, Hastie y Tibshirani (2023), sección 2.2.3.",
        supuestos=["La distancia es la euclídea.", "Las dos clases son igual de frecuentes.", "Cada clase es una mezcla de diez normales con la misma varianza."],
        variables=[("k", "número de vecinos — exógeno"), ("N_k(x)", "los k puntos más cercanos a x"), ("Ŷ", "proporción de la clase 1 entre ellos — endógena"), ("N/k", "grados de libertad — endógenos")],
        ecuaciones=[
            Ecuacion("\\hat Y(x) = \\frac{1}{k}\\,\\sum_{x_i \\in N_k(x)} y_i", "promedio de los vecinos", "con respuestas 0 y 1 es la proporción de unos: si pasa de 0,5, gana la clase 1",
                     Fuente(9796, "14", 33, "find the k observations with", "promedio"), "(2.8)", relacion="literal"),
            Ecuacion("\\hat Pr(Y = j\\,|\\,X = x_0) = \\frac{1}{K}\\,\\sum_{i \\in N_0} I(y_i = j)", "probabilidad estimada", "la fracción de vecinos que son de la clase j",
                     Fuente(9795, "39", 50, "It then estimates the conditional probability for class", "probabilidad"), "(2.12)", relacion="literal", notacion="Pr → Pr con gorro: es la estimación"),
            Ecuacion("\\text{grados de libertad} = \\frac{N}{k}", "flexibilidad", "si los vecindarios no se pisaran, se ajustaría una media en cada uno de los N/k",
                     Fuente(9796, "15", 34, "the effective number of parameters", "grados de libertad"), "s. n.", relacion="literal"),
            Ecuacion("1 - E\\left(\\max_j\\, Pr(Y = j\\,|\\,X)\\right)", "error de Bayes", "el menor posible: lo que se solapan las clases",
                     Fuente(9795, "39", 50, "In general, the overall Bayes error rate is given by", "Bayes"), "(2.11)", relacion="literal"),
            Ecuacion("X\\,|\\,\\text{clase} \\sim \\frac{1}{10}\\,\\sum_{k=1}^{10} N(m_k,\\; I/5)", "de dónde salen los datos", "se elige una de las diez medias de la clase y se añade ruido",
                     Fuente(9796, "16", 35, "Then for each class we generated 100 observations as follows", "los datos"), "s. n.", relacion="algebra",
                     pasos="la obra lo dice con palabras: se elige una de las diez medias con probabilidad 1/10 y se genera una N(m_k, I/5); por probabilidad total, la densidad es la media de las diez")],
        derivacion=["\\hat Y(x) = \\frac{1}{k}\\,\\sum_{x_i \\in N_k(x)} y_i, \\qquad y_i \\in \\{0, 1\\}",
                    "\\hat Y(x) > 0.5 \\quad \\Leftrightarrow \\quad \\text{la mayoría de los } k \\text{ vecinos es de la clase 1}",
                    "k = 1 \\quad \\Rightarrow \\quad \\hat Y(x_i) = y_i \\quad \\Rightarrow \\quad \\text{error de entrenamiento } 0",
                    "k = N \\quad \\Rightarrow \\quad \\hat Y(x) = \\bar y \\; \\text{ en todo punto}"],
        intuicion="Con un vecino la frontera rodea cada punto suelto: acierta todos los datos que ya vio y se equivoca en los nuevos. Con demasiados vecinos todos opinan lo mismo en todas "
                  "partes y la frontera casi no mira los datos.",
        equilibrio="El mejor k está en medio: equilibra la varianza de votar pocos y el sesgo de preguntar lejos. El error de entrenamiento no sirve para elegirlo.",
        limitaciones=["Depende de la escala de las variables.", "Con muchas variables casi no hay vecinos cercanos.", "La muestra de la obra no está impresa: se simula otra del mismo modelo.",
                      "La prueba usa 2000 casos (la obra, 10 000) y el eje va en logaritmo, como en la figura."],
        evolucion="Es el caso extremo del compromiso de e226. El discriminante lineal (e189) supone la forma de las clases; los árboles (e233) parten el espacio en regiones fijas.",
        fuentes=[Fuente(9796, "15", 34, "should be approximately an increasing function of", "error de entrenamiento"),
                 Fuente(9796, "16", 35, "is thus wiggly and unstable", "varianza alta"),
                 Fuente(9795, "54", 65, "The table below provides a training data set containing six observa", "ejercicio"),
                 Fuente(9796, "468", 487, "twice the Bayes error rate", "un vecino y el error de Bayes"),
                 Fuente(9795, "42", 53, "choosing the correct", "elegir la flexibilidad")],
        graficos=[FuenteGrafica("reproduce", Fuente(9796, "17", 36, "Misclassification curves for the simulation example used in Fig", "errores"),
                                "FIGURE 2.4", "N/k en el horizontal, en escala logarítmica, y error en el vertical",
                                "los errores de entrenamiento y de prueba, el de Bayes y, como puntos en tres grados de libertad, los del modelo lineal; se señala el k elegido"),
                  FuenteGrafica("reproduce", Fuente(9796, "15", 34, "The same classification example in two dimensions as in", "frontera"),
                                "FIGURE 2.2", "X₁ en el horizontal y X₂ en el vertical", "las observaciones de las dos clases y la frontera de los k vecinos (la obra, con k = 15), sobre una malla")],
    ),
    escenarios=[
        Escenario("frontera_15", "la frontera con quince vecinos", {"vista": 1.0},
                  "La frontera sigue los grupos sin rodear puntos sueltos: quince votos bastan para no hacer caso de uno raro.",
                  cadena=["votan 15 vecinos", "un punto raro no decide", "frontera que sigue los grupos", "error de prueba moderado"],
                  fuente=Fuente(9796, "14", 33, "We see that the", "quince vecinos")),
        Escenario("un_vecino", "un solo vecino", {"vista": 1.0, "k": 1.0},
                  "Aparecen islas alrededor de observaciones sueltas: el error de entrenamiento es cero y el de prueba sube.",
                  cadena=["k = 1", "cada punto manda en su celda", "entrenamiento sin error", "↑ error de prueba"],
                  fuente=Fuente(9796, "14", 33, "correspond to a Voronoi tessellation of the training data", "un vecino")),
        Escenario("muchos_vecinos", "ciento un vecinos", {"vista": 1.0, "k": 101.0},
                  "La mitad de los datos vota en cada sitio: la frontera se alisa tanto que deja de ver los grupos.",
                  cadena=["k grande", "votan puntos lejanos", "frontera muy lisa", "↑ sesgo"],
                  fuente=Fuente(9795, "41", 52, "low-variance but high-bias", "muchos vecinos")),
    ],
    verificaciones=[
        Verificacion("seis observaciones a mano", _v_ejercicio),
        Verificacion("los vecinos, uno a uno", _v_vecinos),
        Verificacion("error de Bayes: integral y simulación", _v_bayes),
        Verificacion("la forma de la figura 2.4", _v_figura),
        Verificacion("un vecino con muchos datos", _v_un_vecino),
    ],
)

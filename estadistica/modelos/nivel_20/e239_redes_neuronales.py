"""simuladores/estadistica/modelos/nivel_20/e239_redes_neuronales.py — red neuronal de una capa oculta (sección XX).

El ejemplo «suma de sigmoides» de Hastie, Tibshirani y Friedman (sección 11.6): Y = σ(a₁ᵀX) + σ(a₂ᵀX) + ε, a₁ = (3, 3), a₂ = (3, −3),
X normal estándar, 100 datos y razón de señal a ruido 4:
  Z_m = σ(α_0m + α_mᵀX)      f(X) = β₀ + Σ β_m Z_m      σ(v) = 1/(1 + e^{−v})
  R(θ) + λJ(θ) = Σ(y_i − f(x_i))² + λ(Σβ² + Σα²), por descenso de gradiente con propagación hacia atrás
"""

from functools import lru_cache
import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_GAMMA = 0.005                                                      # tasa de aprendizaje (calibración ilustrativa)
_PASOS = 20                                                         # puntos en que se miden los errores


def sigmoide(v):
    return 1 / (1 + np.exp(-v))


def _varianza_f():
    """Var(f(X)): los dos argumentos son N(0, 18) independientes; se integra por cuadratura."""
    z = np.linspace(-8, 8, 8001) * math.sqrt(18)
    w = np.exp(-z * z / 36)
    return 2 * float(((sigmoide(z) - 0.5) ** 2 * w).sum() / w.sum())


_VARF = _varianza_f()
_S2 = _VARF / 4                                                     # razón de señal a ruido 4


def verdad(X):
    return sigmoide(3 * X[:, 0] + 3 * X[:, 1]) + sigmoide(3 * X[:, 0] - 3 * X[:, 1])


@lru_cache(maxsize=32)
def _datos(semilla):
    g = np.random.default_rng(semilla)
    sal = []
    for n in (100, 2000):
        X = g.standard_normal((n, 2))
        sal += [np.hstack([np.ones((n, 1)), X]), verdad(X) + math.sqrt(_S2) * g.standard_normal(n)]
    return sal


def gradiente(W, b, A, y, lam):
    """Derivadas de R + λJ por propagación hacia atrás (11.12 a 11.15): respecto de los pesos ocultos W y los de salida b."""
    Z = sigmoide(A @ W)
    d = 2 * (b[0] + Z @ b[1:] - y)                                  # el error de la salida
    s = d[:, None] * b[1:] * Z * (1 - Z)                            # el de cada unidad oculta
    gb = np.concatenate([[d.sum()], Z.T @ d + 2 * lam * b[1:]])
    gW = A.T @ s
    gW[1:] += 2 * lam * W[1:]
    return gW, gb


@lru_cache(maxsize=48)
def _entrenar(M, lam, vueltas, arranque, datos):
    """(vueltas medidas, error de entrenamiento, error de prueba, relativos al de Bayes, pesos)."""
    A, y, At, yt = _datos(datos)
    g = np.random.default_rng(arranque)
    W, b = g.uniform(-0.7, 0.7, (3, M)), g.uniform(-0.7, 0.7, M + 1)
    tr, te, paso = [], [], vueltas // _PASOS
    for t in range(vueltas + 1):
        if t % paso == 0:
            tr.append(float(((y - b[0] - sigmoide(A @ W) @ b[1:]) ** 2).mean()))
            te.append(float(((yt - b[0] - sigmoide(At @ W) @ b[1:]) ** 2).mean()))
        gW, gb = gradiente(W, b, A, y, lam)
        W, b = W - _GAMMA * gW, b - _GAMMA * gb
    return np.arange(0, vueltas + 1, paso).astype(float), np.array(tr) / _S2, np.array(te) / _S2, W, b


@lru_cache(maxsize=32)
def _lineal(datos):
    A, y, At, yt = _datos(datos)
    c = np.linalg.solve(A.T @ A, A.T @ y)
    return float(((yt - At @ c) ** 2).mean()) / _S2


def _leer(p):
    return int(round(p["M"])), round(p["lam"], 6), int(round(p["vueltas"])), int(round(p["arranque"])), int(round(p["datos"]))


def _resultados(p):
    k = _leer(p)
    t, tr, te, W, b = _entrenar(*k)
    return {"error de entrenamiento, relativo": float(tr[-1]), "error de prueba, relativo": float(te[-1]), "menor error de prueba del camino": float(te.min()),
            "error de prueba del modelo lineal": _lineal(k[4]), "pesos de la red": float(4 * k[0] + 1), "suma de cuadrados de los pesos": float((W[1:] ** 2).sum() + (b[1:] ** 2).sum()),
            "pendiente de σ(sv) en el origen": p["s"] / 4}


def _curvas(p):
    k, r = _leer(p), _resultados(p)
    if p["vista"] >= 0.5:
        v = np.linspace(-10, 10, 401)
        return {"lineas": {"$\\sigma(v)$": (v, sigmoide(v), config.ROJO), "$\\sigma(sv)$": (v, sigmoide(p["s"] * v), config.AZUL2)},
                "anotacion": f"s = {p['s']:g}\npendiente en 0: {r['pendiente de σ(sv) en el origen']:.3f}"}
    t, tr, te, _W, _b = _entrenar(*k)
    ext = np.array([0.0, t[-1]])
    tope = 5.0
    return {"lineas": {"entrenamiento": (t[1:], np.minimum(tr, tope)[1:], config.AZUL2), "prueba": (t[1:], np.minimum(te, tope)[1:], config.DORADO),
                       "modelo lineal (prueba)": (ext, np.full(2, r["error de prueba del modelo lineal"]), config.VERDE), "error de Bayes": (ext, np.ones(2), config.GRIS)},
            "anotacion": f"M = {k[0]}, λ = {k[1]:g}\nprueba {r['error de prueba, relativo']:.2f},  entrenamiento {r['error de entrenamiento, relativo']:.2f}\nlineal {r['error de prueba del modelo lineal']:.2f}"}


def _ecuaciones_calibradas(p):
    k, r = _leer(p), _resultados(p)
    _t, _a, _c, W, b = _entrenar(*k)
    return [f"Z_1 = \\sigma({W[0, 0]:.2f} {W[1, 0]:+.2f}\\,X_1 {W[2, 0]:+.2f}\\,X_2), \\qquad \\beta_1 = {b[1]:.2f}",
            f"\\beta_0 = {b[0]:.2f}, \\qquad M\\,(p+1) + (M+1) = {4 * k[0] + 1} \\text{{ pesos}}",
            f"Var(f) = {_VARF:.4f}, \\qquad Var(\\varepsilon) = \\frac{{{_VARF:.4f}}}{{4}} = {_S2:.4f}",
            f"\\text{{error de prueba}} = {r['error de prueba, relativo']:.3f} \\times {_S2:.4f}"]


_P0 = {"M": 2.0, "lam": 0.0, "vueltas": 2000.0, "arranque": 1.0, "datos": 1.0, "s": 10.0, "vista": 0.0}


def _v_gradiente():
    """La propagación hacia atrás frente a diferencias finitas de R + λJ, en los 41 pesos de una red de diez unidades."""
    g, peor = np.random.default_rng(1114), 0.0
    A, y, _a, _b = _datos(3)
    for M, lam in ((2, 0.0), (10, 0.1)):
        W, b = g.uniform(-0.7, 0.7, (3, M)), g.uniform(-0.7, 0.7, M + 1)
        R = lambda W, b: float(((y - b[0] - sigmoide(A @ W) @ b[1:]) ** 2).sum() + lam * ((W[1:] ** 2).sum() + (b[1:] ** 2).sum()))
        gW, gb = gradiente(W, b, A, y, lam)
        for i in range(3):
            for m in range(M):
                E = np.zeros_like(W)
                E[i, m] = 1e-5
                peor = max(peor, abs((R(W + E, b) - R(W - E, b)) / 2e-5 - gW[i, m]))
        for m in range(M + 1):
            e = np.zeros_like(b)
            e[m] = 1e-5
            peor = max(peor, abs((R(W, b + e) - R(W, b - e)) / 2e-5 - gb[m]))
    return peor < 1e-4, f"50 derivadas: la mayor diferencia con las diferencias finitas es {peor:.0e}"


def _v_senal():
    """La varianza de f por cuadratura, frente a un millón de X simuladas; la razón de señal a ruido es 4."""
    X = np.random.default_rng(18).standard_normal((1000000, 2))
    v = float(verdad(X).var())
    return abs(v / _VARF - 1) < 4 * math.sqrt(2 / 1e6) and abs(_VARF / _S2 - 4) < 1e-12, f"Var(f) = {_VARF:.5f} (simulada {v:.5f}); Var(ε) = {_S2:.5f}"


def _v_producto():
    """El ejemplo (10.6) de James y otros: dos unidades con g(z) = z² y esos pesos dan exactamente X₁X₂."""
    X = np.random.default_rng(10).uniform(-3, 3, (500, 2))
    f = 0.25 * (X[:, 0] + X[:, 1]) ** 2 - 0.25 * (X[:, 0] - X[:, 1]) ** 2
    W, b = np.array([[0, 0], [1, 1], [1, -1.0]]), np.array([0, 0.25, -0.25])
    h = (np.hstack([np.ones((500, 1)), X]) @ W) ** 2
    return float(np.abs(b[0] + h @ b[1:] - X[:, 0] * X[:, 1]).max()) < 1e-12 and np.allclose(f, X[:, 0] * X[:, 1]), "500 puntos: la red con activación cuadrática vale X₁X₂"


def _v_exacta():
    """Con los pesos verdaderos, dos unidades reproducen f y el gradiente sin ruido es cero: la red está hecha para este problema."""
    A, _y, At, yt = _datos(5)
    W, b = np.array([[0, 0], [3, 3], [3, -3.0]]), np.array([0, 1.0, 1.0])
    e = float(np.abs(b[0] + sigmoide(A @ W) @ b[1:] - verdad(A[:, 1:])).max())
    gW, gb = gradiente(W, b, A, verdad(A[:, 1:]), 0.0)
    rel = float(((yt - b[0] - sigmoide(At @ W) @ b[1:]) ** 2).mean()) / _S2
    return e < 1e-12 and max(np.abs(gW).max(), np.abs(gb).max()) < 1e-12 and abs(rel - 1) < 4 * math.sqrt(2 / 2000), f"error de prueba relativo con los pesos verdaderos: {rel:.3f} (el de Bayes es 1)"


def _v_figura():
    """Lo que cuenta la figura 11.6: con dos unidades se llega cerca de Bayes, pero algún arranque no mejora al modelo lineal; con una, nunca."""
    R = {M: np.array([_entrenar(M, 0.0, 2000, s, d)[2][-1] for d in (1, 2) for s in range(1, 11)]) for M in (1, 2)}
    lin = np.mean([_lineal(d) for d in (1, 2)])
    malos = int(np.sum(R[2] > 0.9 * lin))
    return np.median(R[2]) < 1.2 and malos >= 1 and np.median(R[1]) > 1.5 and 1.5 < lin < 1.9, \
        f"dos unidades: mediana {np.median(R[2]):.2f} y {malos} de 20 arranques como el lineal ({lin:.2f}); una unidad: mediana {np.median(R[1]):.2f}"


def _v_encoger():
    """Con λ = 0,1 los pesos de dos unidades salen menores, y el error de entrenamiento, mayor."""
    a = [_entrenar(2, l, 2000, 2, d) for l in (0.0, 0.1) for d in (1, 2, 3)]
    j = [float((w[3][1:] ** 2).sum() + (w[4][1:] ** 2).sum()) for w in a]
    return all(q > w for q, w in zip(j[:3], j[3:])) and all(q[1][-1] < w[1][-1] for q, w in zip(a[:3], a[3:])), \
        f"suma de cuadrados de los pesos: {np.mean(j[:3]):.1f} sin penalizar y {np.mean(j[3:]):.1f} con λ = 0,1"


MODELO = Modelo(
    id="e239", nivel=20, nombre="Red neuronal de una capa oculta",
    xlabel="Vuelta del descenso de gradiente (o $v$)", ylabel="Error relativo al de Bayes (o activación)",
    parametros=[
        Parametro("M", _P0["M"], 1, 10, 1, "Unidades ocultas M", grupo="red", unidad="unidades", definicion="sigmoides de la capa oculta"),
        Parametro("lam", _P0["lam"], 0, 0.5, 0.05, "Penalización de los pesos λ", grupo="red", unidad="", definicion="castigo a los pesos grandes"),
        Parametro("vueltas", _P0["vueltas"], 200, 2000, 100, "Vueltas del descenso", grupo="entrenamiento", unidad="vueltas", definicion="cuántas veces se corrigen los pesos con todos los datos"),
        Parametro("arranque", _P0["arranque"], 1, 20, 1, "Pesos iniciales (semilla)", grupo="entrenamiento", unidad="", definicion="qué pesos al azar, entre −0,7 y 0,7, abren el descenso"),
        Parametro("datos", _P0["datos"], 1, 20, 1, "Muestra (semilla)", grupo="datos", unidad="", definicion="qué 100 datos de entrenamiento y 2000 de prueba se usan"),
        Parametro("s", _P0["s"], 0.5, 10, 0.5, "Escala s de la sigmoide", grupo="gráfico", unidad="", definicion="cuánto se estira el argumento en el gráfico de la sigmoide"),
        Parametro("vista", _P0["vista"], 0, 1, 1, "Gráfico (0 errores, 1 sigmoide)", grupo="gráfico", unidad="", definicion="con 0, los errores según la vuelta; con 1, la función de activación"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Qué hace por dentro una red neuronal, cómo aprende sus pesos y por qué dos redes iguales pueden acabar en sitios distintos?",
        contexto="Una red de una capa oculta es una regresión sobre variables que ella misma fabrica: combinaciones lineales de las entradas pasadas por una sigmoide. Los pesos se aprenden "
                 "bajando por el gradiente del error.",
        autores="Exposición y ejemplo de Hastie, Tibshirani y Friedman (2008), capítulo 11; el ejemplo de la interacción es de James, Witten, Hastie y Tibshirani (2023).",
        supuestos=["Una capa oculta y una salida sin transformar.", "Las entradas son normales estándar.", "El ruido es normal, con una cuarta parte de la varianza de la señal."],
        variables=[("X", "entradas"), ("Z_m", "unidad oculta m — endógena"), ("α, β", "pesos — endógenos"), ("M, λ", "unidades y penalización — exógenas"), ("γ", "tasa de aprendizaje — exógena")],
        ecuaciones=[
            Ecuacion("Z_m = \\sigma(\\alpha_{0m} + \\alpha_m^{T}X), \\qquad f(X) = \\beta_0 + \\sum_{m=1}^{M}\\beta_m\\,Z_m", "red de una capa oculta", "una regresión lineal sobre variables fabricadas",
                     Fuente(9796, "392", 411, "are created from linear combinations of the inputs", "la red"), "(11.5)", relacion="literal", notacion="una sola salida (K = 1) con g la identidad"),
            Ecuacion("\\sigma(v) = \\frac{1}{1 + e^{-v}}", "sigmoide", "pasa de 0 a 1 de forma suave; cerca de 0 es casi una recta",
                     Fuente(9796, "392", 411, "is usually chosen to be the sigmoid", "sigmoide"), "s. n.", relacion="literal"),
            Ecuacion("R(\\theta) = \\sum_{i=1}^{N}(y_i - f(x_i))^2", "error", "la suma de cuadrados de siempre",
                     Fuente(9796, "395", 414, "we use sum-of-squared errors as our measure of fit", "error"), "(11.9)", relacion="literal", notacion="una sola salida"),
            Ecuacion("\\frac{\\partial R_i}{\\partial \\beta_m} = -2\\,(y_i - f(x_i))\\,z_{mi}, \\qquad \\frac{\\partial R_i}{\\partial \\alpha_{m\\ell}} = -2\\,(y_i - f(x_i))\\,\\beta_m\\,\\sigma'(\\alpha_m^{T}x_i)\\,x_{i\\ell}", "propagación hacia atrás",
                     "el error de la salida se reparte hacia las unidades ocultas según su peso",
                     Fuente(9796, "396", 415, "Here is back-propagation in detail for squared error loss", "derivadas"), "(11.12)", relacion="literal", notacion="una sola salida, g' = 1"),
            Ecuacion("\\beta_m^{(r+1)} = \\beta_m^{(r)} - \\gamma\\,\\sum_{i=1}^{N}\\frac{\\partial R_i}{\\partial \\beta_m^{(r)}}", "descenso de gradiente", "cada vuelta corrige los pesos con todos los datos",
                     Fuente(9796, "396", 415, "Given these derivatives, a gradient descent update at the", "descenso"), "(11.13)", relacion="literal"),
            Ecuacion("Y = \\sigma(a_1^{T}X) + \\sigma(a_2^{T}X) + \\varepsilon, \\qquad a_1 = (3, 3), \\; a_2 = (3, -3)", "de dónde salen los datos", "la función es justo una red con dos unidades",
                     Fuente(9796, "401", 420, "We generated data from two additive error models", "los datos"), "s. n.", relacion="literal"),
            Ecuacion("\\frac{Var(f(X))}{Var(\\varepsilon)} = 4", "razón de señal a ruido", "fija cuánto ruido lleva el resultado",
                     Fuente(9796, "401", 420, "variance chosen so that the signal-to-noise ratio", "señal y ruido"), "(11.18)", relacion="literal")],
        derivacion=["\\frac{\\partial R_i}{\\partial \\beta_m} = \\delta_i\\,z_{mi}, \\qquad \\delta_i = -2\\,(y_i - f(x_i))",
                    "\\frac{\\partial R_i}{\\partial \\alpha_{m\\ell}} = s_{mi}\\,x_{i\\ell}, \\qquad s_{mi} = \\sigma'(\\alpha_m^{T}x_i)\\,\\beta_m\\,\\delta_i",
                    "\\sigma'(v) = \\sigma(v)\\,(1 - \\sigma(v))",
                    "\\text{con penalización: } \\quad \\frac{\\partial\\,[R + \\lambda J]}{\\partial \\beta_m} = \\sum_i \\frac{\\partial R_i}{\\partial \\beta_m} + 2\\,\\lambda\\,\\beta_m"],
        intuicion="Cada unidad oculta aprende una dirección y un umbral. Con una sola no se puede imitar una suma de dos; con dos, basta. El descenso empieza en pesos al azar y a veces se "
                  "queda en un sitio donde una unidad no hace nada: por eso se prueba con varios arranques.",
        equilibrio="El descenso se para en un mínimo local de R, que depende del arranque. Más unidades de las necesarias no sobran si se penalizan los pesos o se para a tiempo.",
        limitaciones=["El descenso simple es lento: 2000 vueltas no siempre llegan al mínimo, y parar antes también regulariza.",
                      "La prueba usa 2000 casos (la obra, 10 000) y la tasa de aprendizaje, 0,005, es ilustrativa.", "Los pesos no se interpretan uno a uno.", "El error se corta en 5 veces el de Bayes al dibujarlo."],
        evolucion="Sin la sigmoide la red es una regresión lineal. La penalización es la de ridge (e229) y el sobreajuste, el de e226.",
        fuentes=[Fuente(9796, "394", 413, "the entire model collapses", "sin sigmoide, lineal"),
                 Fuente(9796, "400", 419, "it is typical to take", "pesos iniciales"),
                 Fuente(9796, "395", 414, "or indirectly by early stopping", "parar a tiempo"),
                 Fuente(9795, "406", 417, "So the sum of two nonlinear transformations of linear functions can give", "interacción")],
        graficos=[FuenteGrafica("deriva", Fuente(9796, "396", 415, "Given these derivatives, a gradient descent update at the", "errores por vuelta"),
                                "(11.13)", "vuelta del descenso en el horizontal y error relativo al de Bayes en el vertical",
                                "errores de entrenamiento y de prueba de la red en cada tramo del descenso, con el del modelo lineal y el de Bayes; la figura 11.6 da el error de prueba final "
                                "por número de unidades, no el camino", busqueda=[9796, 9795, 9797]),
                  FuenteGrafica("reproduce", Fuente(9796, "394", 413, "Plot of the sigmoid function", "sigmoide"),
                                "FIGURE 11.3", "v en el horizontal y σ en el vertical", "σ(v) y σ(sv) con la escala elegida (la figura trae s = 1/2 y s = 10)")],
    ),
    escenarios=[
        Escenario("una_unidad", "una sola unidad oculta", {"M": 1.0},
                  "Una sigmoide no puede imitar la suma de dos: el error de prueba se queda cerca del modelo lineal, por mucho que se entrene.",
                  cadena=["M = 1", "una sola dirección", "no alcanza a f", "error como el lineal"],
                  fuente=Fuente(9796, "401", 420, "The neural network is perfectly suited to", "número de unidades")),
        Escenario("diez_unidades", "diez unidades con penalización", {"M": 10.0, "lam": 0.1},
                  "Sobran unidades, pero la penalización mantiene los pesos pequeños: se llega cerca del error de Bayes sin sobreajustar.",
                  cadena=["M grande", "λ encoge los pesos", "las unidades de más pesan poco", "buen error de prueba"],
                  fuente=Fuente(9796, "402", 421, "produces good results for all numbers of hidden units", "penalización")),
        Escenario("mal_arranque", "la misma red con otros pesos iniciales", {"arranque": 4.0},
                  "Con dos unidades y otro arranque el descenso se queda atascado: el error de prueba es 1,66, casi el del modelo lineal (1,77).",
                  cadena=["otros pesos al azar", "otro mínimo local", "una unidad no ayuda", "hay que probar varios arranques"],
                  fuente=Fuente(9796, "401", 420, "confirming the importance", "arranques")),
        Escenario("sigmoide", "la función de activación", {"vista": 1.0},
                  "Con s = 10 la sigmoide es casi un escalón; con s = 1/2, casi una recta en todo el tramo central.",
                  cadena=["↑s", "↑ pendiente en 0", "activación dura", "s pequeño: zona lineal"],
                  fuente=Fuente(9796, "394", 413, "The scale parameter", "escala")),
    ],
    verificaciones=[
        Verificacion("propagación hacia atrás y diferencias finitas", _v_gradiente),
        Verificacion("razón de señal a ruido 4", _v_senal),
        Verificacion("el ejemplo X₁X₂ de James y otros", _v_producto),
        Verificacion("los pesos verdaderos son un óptimo", _v_exacta),
        Verificacion("lo que cuenta la figura 11.6", _v_figura),
        Verificacion("la penalización encoge los pesos", _v_encoger),
    ],
)

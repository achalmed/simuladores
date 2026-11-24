"""simuladores/estadistica/modelos/nivel_20/e235_boosting.py — boosting: AdaBoost con tocones (sección XX).

Los datos (10.2) de Hastie, Tibshirani y Friedman: diez variables normales estándar, Y = 1 si Σ X_j² > 9,34 (la mediana de la
χ² con 10 grados de libertad) y −1 si no. Clasificador débil: un tocón, que parte por una sola variable y un solo umbral.
  AdaBoost (algoritmo 10.1): err_m = Σ w_i I(y_i ≠ G_m(x_i)) / Σ w_i, β_m = ½ log((1 − err_m)/err_m), f_m = f_{m−1} + ν β_m G_m,
  con w_i = exp(−y_i f(x_i)); ν = 1 es AdaBoost.M1
  boosting por gradiente (algoritmo 10.3, desviación binomial): se ajusta un tocón a los residuos y − p y en cada lado se da el mejor paso
La figura 10.2 de la obra (5,8% tras 400 vueltas) no sale del algoritmo 10.1, sino del segundo: la 10.9, que los compara, lo muestra.
"""

from functools import lru_cache
import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

_P = 10
_MED = float(D.cuantil_chi2(0.5, _P))


def muestra(g, n):
    X = g.standard_normal((n, _P))
    return X, np.where((X ** 2).sum(1) > _MED, 1.0, -1.0)


class Tocones:
    """Todos los tocones posibles (un umbral entre cada dos valores seguidos de cada variable) y sus sumas por la izquierda."""

    def __init__(self, X):
        self.X, self.N = X, len(X)
        self.orden = np.argsort(X, axis=0).T                        # una fila por variable
        self.g = max(1, self.N // 200)                              # para el gradiente, un umbral de cada g (como mucho unos 200 por variable)
        k = np.arange(self.g, self.N, self.g)
        self.k, self.peso = k, self.N / (k * (self.N - k))

    def izquierda(self, v):
        """Σ v de los casos hasta cada umbral: arreglo [variable, umbral]."""
        return np.cumsum(v.take(self.orden), axis=1)[:, :-1]

    def izquierda_gruesa(self, v):
        """Lo mismo solo en los umbrales que se usan en el gradiente."""
        m = len(self.k) * self.g
        S = v.take(self.orden[:, :m]).reshape(_P, len(self.k), self.g).sum(axis=2) if self.g > 1 else v.take(self.orden[:, :m])
        return np.cumsum(S, axis=1)

    def umbral(self, j, i):
        a, b = self.orden[j, i], self.orden[j, i + 1]
        return (self.X[a, j] + self.X[b, j]) / 2


def mejor_tocon(T, wy):
    """(columna, umbral, sentido, Σ w y G) del tocón que más acierta con los pesos; G vale `sentido` a la derecha del umbral."""
    C, tot = T.izquierda(wy), float(wy.sum())
    a, b = int(C.argmin()), int(C.argmax())                         # Σ w y G = tot − 2C si a la derecha se dice +1
    alto, bajo = tot - 2 * float(C.flat[a]), tot - 2 * float(C.flat[b])
    j, i = divmod(a if alto >= -bajo else b, T.N - 1)
    return j, T.umbral(j, i), 1.0 if alto >= -bajo else -1.0, max(alto, -bajo)


def mejor_corte(T, r):
    """(columna, umbral, lo que baja la suma de cuadrados) del tocón que mejor ajusta r por mínimos cuadrados."""
    G = T.izquierda_gruesa(r)
    G -= T.k * (float(r.sum()) / T.N)
    G *= G
    G *= T.peso
    j, i = divmod(int(G.argmax()), len(T.k))
    return j, T.umbral(j, int(T.k[i]) - 1), float(G[j, i])


@lru_cache(maxsize=24)
def _datos(N, semilla, n_prueba=4000):
    g = np.random.default_rng(1020 + semilla)
    X, y = muestra(g, N)
    Xt, yt = muestra(g, n_prueba)
    X, Xt = np.asfortranarray(X), np.asfortranarray(Xt)              # por columnas, que es como se leen
    return X, y, Xt, yt, Tocones(X)


@lru_cache(maxsize=24)
def _boosting(N, M, nu, semilla):
    """AdaBoost, por vuelta: error de prueba, error de entrenamiento, pérdida exponencial media, error ponderado err_m."""
    X, y, Xt, yt, T = _datos(N, semilla)
    f, ft, w = np.zeros(N), np.zeros(len(yt)), np.full(N, 1.0)
    sal = np.zeros((4, M))
    for m in range(M):
        j, u, s, q = mejor_tocon(T, w * y)
        err = min(max(0.5 * (1 - q / float(w.sum())), 1e-12), 0.5)
        b = 0.5 * nu * math.log((1 - err) / err)
        f += b * s * (2.0 * (X[:, j] > u) - 1)
        ft += b * s * (2.0 * (Xt[:, j] > u) - 1)
        w = np.exp(-y * f)
        sal[:, m] = np.count_nonzero(ft * yt <= 0) / len(yt), np.count_nonzero(f * y <= 0) / N, w.sum() / N, err
    return sal


@lru_cache(maxsize=24)
def _gradiente(N, M, nu, semilla):
    """Boosting por gradiente con desviación binomial, por vuelta: error de prueba y error de entrenamiento."""
    X, y, Xt, yt, T = _datos(N, semilla)
    Y, f, ft = (y > 0) * 1.0, np.zeros(N), np.zeros(len(yt))
    sal = np.zeros((2, M))
    for m in range(M):
        r = Y - 1 / (1 + np.exp(-2 * f))
        j, u, _g = mejor_corte(T, r)
        d = (X[:, j] > u).astype(float)
        h = np.abs(r)
        h -= h * h - 1e-12
        rd, hd = float(r @ d), float(h @ d)
        gd, gi = 0.5 * rd / hd, 0.5 * (float(r.sum()) - rd) / (float(h.sum()) - hd)
        f += nu * (gi + (gd - gi) * d)
        ft += nu * (gi + (gd - gi) * (Xt[:, j] > u))
        sal[:, m] = np.count_nonzero(ft * yt <= 0) / len(yt), np.count_nonzero(f * y <= 0) / N
    return sal


def _leer(p):
    return int(round(p["N"])), int(round(p["M"])), round(p["nu"], 6), int(round(p["semilla"]))


def _resultados(p):
    e, q = _boosting(*_leer(p)), _gradiente(*_leer(p))
    return {"error de prueba de un tocón": float(e[0, 0]), "error de prueba de AdaBoost": float(e[0, -1]), "error de prueba por gradiente": float(q[0, -1]),
            "error de entrenamiento de AdaBoost": float(e[1, -1]), "error de entrenamiento por gradiente": float(q[1, -1]), "pérdida exponencial final": float(e[2, -1]),
            "error ponderado del último tocón": float(e[3, -1])}


def _curvas(p):
    N, M, nu, s = _leer(p)
    e, q = _boosting(N, M, nu, s), _gradiente(N, M, nu, s)
    t = np.arange(1, M + 1).astype(float)
    if p["vista"] >= 0.5:
        return {"lineas": {"pérdida exponencial (AdaBoost)": (t, e[2], config.AZUL2), "error de entrenamiento (AdaBoost)": (t, e[1], config.ROJO)},
                "anotacion": f"tras {M} vueltas: pérdida {e[2, -1]:.3f}\nerror de entrenamiento {100 * e[1, -1]:.1f}%"}
    return {"lineas": {"AdaBoost": (t, e[0], config.GRIS), "tocones, desviación binomial": (t, q[0], config.VERDE)},
            "anotacion": f"un tocón: {100 * e[0, 0]:.1f}%\n{M} vueltas: AdaBoost {100 * e[0, -1]:.1f}%, gradiente {100 * q[0, -1]:.1f}%"}


def _ecuaciones_calibradas(p):
    N, M, nu, s = _leer(p)
    e, q = _boosting(N, M, nu, s), _gradiente(N, M, nu, s)
    b = [0.5 * math.log((1 - v) / v) for v in e[3, :2]]
    return [f"\\chi^2_{{10}}(0.5) = {_MED:.3f}, \\qquad N = {N}, \\qquad \\nu = {nu:g}",
            f"err_1 = {e[3, 0]:.4f} \\;\\Rightarrow\\; \\beta_1 = \\frac{{1}}{{2}}\\,\\log\\frac{{1 - {e[3, 0]:.4f}}}{{{e[3, 0]:.4f}}} = {b[0]:.4f}",
            f"err_2 = {e[3, 1]:.4f} \\;\\Rightarrow\\; \\beta_2 = {b[1]:.4f}",
            f"\\text{{error de prueba: }} {e[0, 0]:.4f} \\;\\to\\; {e[0, -1]:.4f} \\;(\\text{{AdaBoost}}), \\quad {q[0, -1]:.4f} \\;(\\text{{gradiente}})"]


_P0 = {"M": 400.0, "N": 2000.0, "nu": 1.0, "semilla": 1.0, "vista": 0.0}


def _v_obra():
    """Lo publicado: un tocón yerra el 45,8%; tras 400 vueltas, los tocones por gradiente, cerca del 5,8% (figura 10.2), y AdaBoost, cerca del 12% (figura 10.9)."""
    R = [(_boosting(2000, 400, 1.0, s), _gradiente(2000, 400, 1.0, s)) for s in range(1, 7)]
    uno, ada, gra = np.mean([a[0, 0] for a, _b in R]), np.mean([a[0, -1] for a, _b in R]), np.mean([b[0, -1] for _a, b in R])
    cero = np.mean([b[1, -1] for _a, b in R])
    return abs(uno - 0.458) < 0.02 and abs(gra - 0.058) < 0.012 and 0.105 < ada < 0.14 and cero < 0.005, \
        f"seis muestras: un tocón {100 * uno:.1f}%; gradiente {100 * gra:.1f}% (entrenamiento {100 * cero:.2f}%); AdaBoost {100 * ada:.1f}%"


def _v_mediana():
    """9,34 es la mediana de la χ² con 10 grados de libertad, y las clases salen a medias (200 000 casos)."""
    _X, y = muestra(np.random.default_rng(10), 200000)
    return abs(_MED - 9.34) < 0.005 and abs(float(np.mean(y > 0)) - 0.5) < 4 * 0.5 / math.sqrt(200000), f"mediana {_MED:.4f}; proporción de la clase 1: {np.mean(y > 0):.4f}"


def _v_tocon():
    """El mejor tocón por sumas acumuladas frente a probar todos los umbrales en los dos sentidos; y el corte por mínimos cuadrados, igual."""
    g, peor, cuad = np.random.default_rng(12), 0.0, 0.0
    for _ in range(6):
        X, y = muestra(g, 80)
        w, T = g.exponential(size=80), Tocones(X)
        r = g.standard_normal(80)
        mejor, sse = 1.0, np.inf
        for j in range(_P):
            for u in np.sort(X[:, j])[:-1]:
                d = X[:, j] > u
                e = float(w[np.where(d, 1, -1) != y].sum() / w.sum())
                mejor = min(mejor, e, 1 - e)
                sse = min(sse, float(((r[d] - r[d].mean()) ** 2).sum() + ((r[~d] - r[~d].mean()) ** 2).sum()))
        j, u, s, q = mejor_tocon(T, w * y)
        peor = max(peor, abs(0.5 * (1 - q / w.sum()) - mejor), abs(float(w[np.where(X[:, j] > u, s, -s) != y].sum() / w.sum()) - mejor))
        cuad = max(cuad, abs(float(((r - r.mean()) ** 2).sum()) - mejor_corte(T, r)[2] - sse))
    return peor < 1e-12 and cuad < 1e-9, f"seis muestras y 1580 tocones en cada una: mismo error ponderado ({peor:.0e}) y misma suma de cuadrados ({cuad:.0e})"


def _v_producto():
    """Con ν = 1 la pérdida exponencial es el producto de 2√(err(1 − err)), por (10.11) y (10.12); y nunca sube, con cualquier ν."""
    e = _boosting(400, 150, 1.0, 3)
    prod = np.cumprod(2 * np.sqrt(e[3] * (1 - e[3])))
    baja = all(np.all(np.diff(_boosting(400, 150, v, 3)[2]) < 0) for v in (0.1, 0.5, 1.0))
    acota = bool(np.all(e[1] <= e[2] + 1e-12))
    return float(np.abs(prod / e[2] - 1).max()) < 1e-9 and baja and acota, f"150 vueltas: pérdida = producto (diferencia relativa {np.abs(prod / e[2] - 1).max():.0e}); el error de entrenamiento queda siempre por debajo"


def _v_adaboost():
    """AdaBoost.M1 tal como lo escribe el algoritmo 10.1 (pesos que solo crecen donde se yerra, α = 2β) da las mismas predicciones vuelta a vuelta."""
    X, y, Xt, yt, T = _datos(400, 2)
    w, ft, e = np.full(400, 1 / 400), np.zeros(len(yt)), []
    for _ in range(60):
        j, u, s, _q = mejor_tocon(T, w * y)
        mal = np.where(X[:, j] > u, s, -s) != y
        err = float(w[mal].sum() / w.sum())
        a = math.log((1 - err) / err)
        w = w * np.exp(a * mal)
        ft += a * np.where(Xt[:, j] > u, s, -s)
        e.append(float(np.mean(ft * yt <= 0)))
    d = float(np.abs(np.array(e) - _boosting(400, 60, 1.0, 2)[0]).max())
    return d < 1e-12, f"60 vueltas: los mismos errores de prueba (diferencia {d:.0e})"


def _v_beta():
    """(10.12): β es el mínimo de Σ w exp(−βyG), hallado en una malla."""
    peor, g = 0.0, np.random.default_rng(1012)
    for err in (0.05, 0.3, 0.458):
        w = g.exponential(size=500)
        mal = np.cumsum(w) <= err * w.sum()
        er = float(w[mal].sum() / w.sum())
        B = np.linspace(-0.5, 3, 35001)
        L = np.exp(-B) * w[~mal].sum() + np.exp(B) * w[mal].sum()
        peor = max(peor, abs(float(B[np.argmin(L)]) - 0.5 * math.log((1 - er) / er)))
    return peor < 1e-4, f"tres errores: el mínimo de la malla queda a {peor:.0e} de ½ log((1 − err)/err)"


MODELO = Modelo(
    id="e235", nivel=20, nombre="Boosting: muchos clasificadores débiles",
    xlabel="Vuelta del boosting", ylabel="Error (o pérdida)",
    parametros=[
        Parametro("M", _P0["M"], 50, 400, 50, "Vueltas M", grupo="algoritmo", unidad="vueltas", definicion="cuántos tocones se suman"),
        Parametro("N", _P0["N"], 200, 2000, 200, "Casos de entrenamiento N", grupo="datos", unidad="casos", definicion="tamaño de la muestra con que se aprende"),
        Parametro("nu", _P0["nu"], 0.1, 1.0, 0.1, "Tasa de aprendizaje ν", grupo="algoritmo", unidad="", definicion="fracción de cada paso que se da en los dos algoritmos; con 1 es AdaBoost.M1"),
        Parametro("semilla", _P0["semilla"], 1, 40, 1, "Muestra (semilla)", grupo="datos", unidad="", definicion="qué muestra de entrenamiento y qué 4000 casos de prueba se usan"),
        Parametro("vista", _P0["vista"], 0, 1, 1, "Gráfico (0 prueba, 1 entrenamiento)", grupo="gráfico", unidad="", definicion="con 0, el error de prueba de los dos algoritmos; con 1, la pérdida exponencial y el error de entrenamiento de AdaBoost"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Un clasificador que acierta poco más que una moneda, ¿puede formar parte de un comité que se equivoca una vez de cada veinte?",
        contexto="El boosting encadena clasificadores débiles: cada uno se concentra en lo que los anteriores fallaron, y todos votan con un peso según su acierto. No se promedia lo mismo muchas "
                 "veces, como en el bagging: se corrige.",
        autores="Freund y Schapire (1997); exposición y ejemplo de Hastie, Tibshirani y Friedman (2008), secciones 10.1 a 10.4.",
        supuestos=["Dos clases, −1 y +1.", "El clasificador débil es un tocón: una variable y un umbral; en el gradiente, con hasta unos 200 umbrales por variable.", "La frontera verdadera es una esfera, que ningún tocón puede imitar."],
        variables=[("w_i", "peso del caso i — endógeno"), ("err_m", "error ponderado del tocón m — endógeno"), ("β_m", "peso del tocón m — endógeno"), ("M, ν", "vueltas y tasa de aprendizaje — exógenas")],
        ecuaciones=[
            Ecuacion("Y = 1 \\; \\text{ si } \\; \\sum_{j=1}^{10} X_j^2 > \\chi^2_{10}(0.5), \\qquad Y = -1 \\; \\text{ si no}", "de dónde salen los datos", "una bola frente a lo de fuera, a medias",
                     Fuente(9796, "339", 358, "is the median of a chi-squared random variable with", "los datos"), "(10.2)", relacion="literal"),
            Ecuacion("G(x) = \\mathrm{signo}\\left(\\sum_{m=1}^{M}\\alpha_m\\,G_m(x)\\right)", "voto ponderado", "cada tocón vota con un peso según lo que acierta",
                     Fuente(9796, "338", 357, "majority vote to produce the final prediction", "voto"), "(10.1)", relacion="literal"),
            Ecuacion("L(y, f(x)) = \\exp(-y\\,f(x))", "pérdida exponencial", "castiga mucho estar lejos y del lado equivocado",
                     Fuente(9796, "343", 362, "equivalent to forward", "pérdida"), "(10.8)", relacion="literal"),
            Ecuacion("G_m = \\mathrm{arg\\,min}_G\\, \\sum_{i=1}^{N} w_i^{(m)}\\,I(y_i \\neq G(x_i)), \\qquad w_i^{(m)} = \\exp(-y_i\\,f_{m-1}(x_i))", "el tocón de cada vuelta", "el que menos yerra con los pesos del momento",
                     Fuente(9796, "343", 362, "The solution to (10.9) can be obtained in two steps", "tocón"), "(10.10)", relacion="literal"),
            Ecuacion("\\beta_m = \\frac{1}{2}\\,\\log\\frac{1 - err_m}{err_m}, \\qquad err_m = \\frac{\\sum_i w_i^{(m)}\\,I(y_i \\neq G_m(x_i))}{\\sum_i w_i^{(m)}}", "peso del tocón", "mayor cuanto menos yerra; cero si acierta como una moneda",
                     Fuente(9796, "344", 363, "is the minimized weighted error rate", "peso"), "(10.12)", relacion="literal"),
            Ecuacion("f_m(x) = f_{m-1}(x) + \\nu\\,\\beta_m\\,G_m(x)", "actualización", "se suma una fracción ν del tocón; con ν = 1 es AdaBoost",
                     Fuente(9796, "364", 383, "to scale the contribution of each", "encogimiento"), "(10.41)", relacion="algebra",
                     pasos="en (10.41) el árbol que se suma es el tocón con sus dos valores, ±β_m: la suma de γ_jm I(x ∈ R_jm) es β_m G_m(x)"),
            Ecuacion("\\frac{1}{N}\\,\\sum_{i=1}^{N} e^{-y_i f_M(x_i)} = \\prod_{m=1}^{M} 2\\,\\sqrt{err_m\\,(1-err_m)} \\qquad (\\nu = 1)", "pérdida de entrenamiento", "baja en cada vuelta en que el tocón acierta algo más que la moneda",
                     Fuente(9796, "344", 363, "is the minimized weighted error rate", "pérdida de entrenamiento"), "(10.11)", relacion="algebra",
                     pasos="(10.11) dividida entre Σw es e^{β}err + e^{−β}(1 − err); con la β de (10.12) vale 2√(err(1 − err)), y las razones de cada vuelta se multiplican"),
            Ecuacion("r_i = I(y_i = 1) - p(x_i), \\qquad p(x) = \\frac{1}{1 + e^{-2 f(x)}}", "residuos del boosting por gradiente", "con la desviación binomial, el tocón se ajusta por mínimos cuadrados a lo que falta para acertar",
                     Fuente(9796, "360", 379, "only one tree is needed", "residuos"), "(10.38)", relacion="algebra",
                     pasos="(10.38) con dos clases; p es (10.17), porque f es la mitad del logaritmo de la razón de probabilidades"),
            Ecuacion("\\hat\\gamma_{jm} = \\frac{1}{2}\\,\\frac{\\sum_{x_i \\in R_{jm}} r_i}{\\sum_{x_i \\in R_{jm}} p_i\\,(1-p_i)}", "paso de cada lado del tocón", "un paso de Newton por lado",
                     Fuente(9796, "386", 405, "is an appropriate update", "paso"), "(10.58)", relacion="algebra",
                     pasos="(10.57) da γ₁ = Σ(y − p)/Σp(1 − p) y, con dos clases, γ₂ = −γ₁; en (10.58) con K = 2 queda ½(γ₁ − ½·0) = ½γ₁")],
        derivacion=["\\sum_i w_i\\,e^{-\\beta\\,y_i G(x_i)} = e^{-\\beta}\\,\\sum_{y_i = G(x_i)} w_i + e^{\\beta}\\,\\sum_{y_i \\neq G(x_i)} w_i",
                    "= (e^{\\beta} - e^{-\\beta})\\,\\sum_i w_i\\,I(y_i \\neq G(x_i)) + e^{-\\beta}\\,\\sum_i w_i",
                    "\\frac{d}{d\\beta} = 0 \\quad \\Rightarrow \\quad e^{2\\beta} = \\frac{1 - err}{err} \\quad \\Rightarrow \\quad \\beta = \\frac{1}{2}\\,\\log\\frac{1-err}{err}",
                    "w_i^{(m+1)} = w_i^{(m)}\\,e^{-\\beta_m y_i G_m(x_i)} = w_i^{(m)}\\,e^{\\alpha_m I(y_i \\neq G_m(x_i))}\\,e^{-\\beta_m}, \\qquad \\alpha_m = 2\\,\\beta_m"],
        intuicion="Cada vuelta sube el peso de los casos fallados, así que el siguiente tocón mira justo ahí. Sumados, los tocones hacen una función por variable, y con diez curvas se imita "
                  "una esfera que ninguno de ellos podía ver.",
        equilibrio="La pérdida exponencial de entrenamiento baja siempre. El error de prueba puede seguir bajando cuando el de entrenamiento ya es cero.",
        limitaciones=["La pérdida exponencial es sensible a datos mal clasificados por error.", "Si la frontera tuviera interacciones entre variables, los tocones no bastarían.",
                      "Se puede sobreajustar con demasiadas vueltas, aunque despacio.", "La prueba usa 4000 casos (la obra, 10 000).",
                      "La obra atribuye a AdaBoost el 5,8% de su figura 10.2; con su algoritmo 10.1 se llega a cerca del 12%, que es lo que dibuja su figura 10.9: aquí se sigue el algoritmo."],
        evolucion="Promediar árboles en vez de encadenarlos es e233. Aprender despacio es una forma de encoger (e229); el compromiso, e226.",
        fuentes=[Fuente(9796, "337", 356, "A weak classifier is one whose error rate is only slightly better than", "clasificador débil"),
                 Fuente(9796, "363", 382, "The boosting algorithm used the binomial deviance loss in Algorithm", "los dos algoritmos"),
                 Fuente(9796, "361", 380, "Gradient Tree Boosting Algorithm", "algoritmo por gradiente"),
                 Fuente(9795, "345", 356, "each tree is grown using information from previously", "boosting y bagging")],
        graficos=[FuenteGrafica("reproduce", Fuente(9796, "363", 382, "Boosting with different sized trees, applied to the example", "error de prueba"),
                                "FIGURE 10.9", "número de términos en el horizontal y error de prueba en el vertical", "dos de las cuatro curvas: los tocones con desviación binomial y AdaBoost"),
                  FuenteGrafica("deriva", Fuente(9796, "343", 362, "equivalent to forward", "entrenamiento"),
                                "(10.8)", "vuelta en el horizontal y error de entrenamiento en el vertical",
                                "la pérdida exponencial media y el error de entrenamiento de AdaBoost; la figura 10.3 dibuja esas dos curvas, con valores que no salen del algoritmo 10.1", busqueda=[9796, 9795, 9798])],
    ),
    escenarios=[
        Escenario("entrenamiento", "pérdida y error de entrenamiento", {"vista": 1.0},
                  "AdaBoost baja la pérdida exponencial en todas las vueltas; el error de entrenamiento va a saltos y siempre por debajo de ella: lo que se minimiza es la pérdida.",
                  cadena=["se minimiza la pérdida exponencial", "baja en cada vuelta", "el error de entrenamiento queda debajo", "baja con altibajos"],
                  fuente=Fuente(9796, "344", 363, "Clearly Adaboost is not optimizing training", "entrenamiento")),
        Escenario("despacio", "aprender despacio (ν = 0,1)", {"nu": 0.1},
                  "Con la décima parte de cada paso hacen falta muchas más vueltas: con 400 el error de prueba aún no ha bajado del todo.",
                  cadena=["↓ν", "pasos más cortos", "↑ pérdida con las mismas vueltas", "hace falta M mayor"],
                  fuente=Fuente(9796, "364", 383, "The parameter", "tasa de aprendizaje")),
        Escenario("pocas_vueltas", "solo cincuenta vueltas", {"M": 50.0},
                  "En cincuenta vueltas ya se ha ganado la mayor parte: el error cae deprisa al principio y después poco a poco.",
                  cadena=["cada tocón corrige al anterior", "la caída inicial es rápida", "después, poco a poco", "M se elige con validación"],
                  fuente=Fuente(9796, "340", 359, "as boosting iterations proceed the error rate", "vueltas")),
    ],
    verificaciones=[
        Verificacion("los errores publicados del ejemplo", _v_obra),
        Verificacion("la mediana de la χ² y las clases", _v_mediana),
        Verificacion("el mejor tocón, probado uno a uno", _v_tocon),
        Verificacion("la pérdida de AdaBoost es un producto y no sube", _v_producto),
        Verificacion("es AdaBoost.M1", _v_adaboost),
        Verificacion("el peso óptimo de un tocón", _v_beta),
    ],
)

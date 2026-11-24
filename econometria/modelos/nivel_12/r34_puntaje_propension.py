"""simuladores/econometria/modelos/nivel_12/r34_puntaje_propension.py — emparejamiento, puntaje de propensión, IPW y doble robustez (sección XII).

Diseño de Rubin (1973): x ~ N(η₁, σ₁²) en los inscritos y N(η₂, σ₂²) en los demás, con η₁ = −η₂, (σ₁² + σ₂²)/2 = 1 y B = 2η₁;
  y = α_i + V(x) + e,   V(x) = x, exp(±x/2) o exp(±x),   τ = α₁ − α₂
Por la regla de Bayes el logit del puntaje es lineal en x si σ₁² = σ₂² y cuadrático si no. Se estima el puntaje con un logit
lineal y el efecto por diferencia de medias, regresión por grupos (21.33), ponderación (21.39), ponderación con regresión
(21.53) y el vecino más cercano (21.58) de Wooldridge. Varianzas distintas estropean el logit; V curva, la regresión lineal.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_N = 8000
_CLAVES = ("diferencia", "regresion", "ipw", "doble", "vecino")


_V = {1: ("x", lambda x: x), 2: ("exp(x/2)", lambda x: np.exp(x / 2)), 3: ("exp(x)", np.exp),
      4: ("exp(−x/2)", lambda x: np.exp(-x / 2)), 5: ("exp(−x)", lambda x: np.exp(-x))}      # las de Rubin (1973), más la lineal


def _poblacion(B, razon):
    """(η₁, σ₁, σ₂) con η₂ = −η₁ y (σ₁² + σ₂²)/2 = 1."""
    return B / 2, math.sqrt(2 * razon / (1 + razon)), math.sqrt(2 / (1 + razon))


@lru_cache(maxsize=4)
def _azar(semilla, n):
    return np.random.default_rng(semilla).standard_normal((2, n))


def _datos(p, semilla=_mc.SEMILLA + 34, n=_N):
    """(x, w, y): n/(1 + r) inscritos y el resto no inscritos."""
    z, e = _azar(semilla, n)
    h, s1, s2 = _poblacion(p["B"], p["razon"])
    w = np.arange(n) < int(round(n / (1 + p["r"])))
    x = np.where(w, h + s1 * z, -h + s2 * z)
    return x, w, _V[int(round(p["V"]))][1](x) + e + p["tau"] * w


def _logit(X, w):
    b = np.zeros(X.shape[1])
    for _ in range(40):
        F = 1 / (1 + np.exp(-np.clip(X @ b, -35, 35)))
        paso = np.linalg.solve((X * (F * (1 - F))[:, None]).T @ X + 1e-10 * np.eye(X.shape[1]), X.T @ (w - F))
        b = b + paso
        if np.abs(paso).max() < 1e-10:
            break
    return 1 / (1 + np.exp(-np.clip(X @ b, -35, 35)))


def _recta(X, y, peso=None):
    Z = X if peso is None else X * peso[:, None]
    return np.linalg.solve(Z.T @ X, Z.T @ y)


def _vecino(x, w, y):
    """ATE por el vecino más cercano en x (el puntaje estimado es monótono en x: da las mismas parejas)."""
    sal = np.empty(len(x))
    for g in (True, False):
        otro = np.flatnonzero(w != g)
        o = otro[np.argsort(x[otro])]
        xs = x[o]
        i = np.flatnonzero(w == g)
        k = np.clip(np.searchsorted(xs, x[i]), 1, len(xs) - 1)
        k = k - (np.abs(x[i] - xs[k - 1]) <= np.abs(x[i] - xs[k]))
        sal[i] = (y[i] - y[o[k]]) * (1 if g else -1)
    return float(sal.mean())


def _estimar(x, w, y):
    """dict con los cinco estimadores del ATE, el puntaje estimado y los pesos."""
    X = np.column_stack([np.ones_like(x), x])
    ph = _logit(X, w)
    b1, b0 = _recta(X[w], y[w]), _recta(X[~w], y[~w])
    c1, c0 = _recta(X[w], y[w], 1 / ph[w]), _recta(X[~w], y[~w], 1 / (1 - ph[~w]))
    m = X.mean(axis=0)
    return {"diferencia": float(y[w].mean() - y[~w].mean()), "regresion": float(m @ (b1 - b0)),
            "ipw": float(np.mean((w - ph) * y / (ph * (1 - ph)))), "doble": float(m @ (c1 - c0)), "vecino": _vecino(x, w, y), "ph": ph}


@lru_cache(maxsize=64)
def _calcular(B, razon, V, r, tau):
    x, w, y = _datos({"B": B, "razon": razon, "V": V, "r": r, "tau": tau})
    d = _estimar(x, w, y)
    ph = d["ph"]
    lo, hi = float(np.percentile(ph[w], 1)), float(np.percentile(ph[~w], 99))
    d.update(w=w, lo=lo, hi=hi, fuera=float(np.mean((ph < lo) | (ph > hi))), peso=float(np.max(np.where(w, 1 / ph, 1 / (1 - ph)))))
    return d


def _sim(p):
    return _calcular(*(float(p[k]) for k in ("B", "razon", "V", "r", "tau")))


def _resultados(p):
    r = _sim(p)
    return {"efecto verdadero τ": p["tau"], "diferencia de medias": r["diferencia"], "regresión por grupos": r["regresion"],
            "ponderación por el puntaje (IPW)": r["ipw"], "doble robustez": r["doble"], "vecino más cercano": r["vecino"],
            "fuera del rango común (%)": 100 * r["fuera"], "mayor peso de una observación": r["peso"], "tratados (%)": 100 * float(r["w"].mean())}


def _curvas(p):
    r = _sim(p)
    g = np.linspace(0.0, 1.0, 241)
    a, b = _mc.densidad(r["ph"][~r["w"]], g), _mc.densidad(r["ph"][r["w"]], g)
    alto = float(max(a.max(), b.max()))
    lo, hi = min(r["lo"], r["hi"]), max(r["lo"], r["hi"])
    return {"lineas": {"no inscritos": (g, a, config.ROJO), "inscritos": (g, b, config.AZUL2),
                       "límites del rango común": (np.array([lo, lo, np.nan, hi, hi]), np.array([0, alto, np.nan, 0, alto]), config.DORADO)},
            "anotacion": (f"efecto verdadero {p['tau']:.2f};  diferencia de medias {r['diferencia']:.2f}\n"
                          f"regresión {r['regresion']:.2f};  IPW {r['ipw']:.2f}\n"
                          f"doble robustez {r['doble']:.2f};  vecino {r['vecino']:.2f}")}


def _ecuaciones_calibradas(p):
    d = _sim(p)
    h, s1, s2 = _poblacion(p["B"], p["razon"])
    k0 = math.log(s2 / s1) - (h / s1) ** 2 / 2 + (h / s2) ** 2 / 2 - math.log(p["r"])
    k1, k2 = h / s1 ** 2 + h / s2 ** 2, 0.5 * (1 / s2 ** 2 - 1 / s1 ** 2)
    return [f"x|w=1 \\sim N({h:.2f},\\, {s1 ** 2:.2f}), \\quad x|w=0 \\sim N({-h:.2f},\\, {s2 ** 2:.2f})",
            f"\\ln\\frac{{p(x)}}{{1-p(x)}} = {k0:.2f} + {k1:.2f}\\,x + {k2:.2f}\\,x^2",
            f"\\hat\\tau_{{psw}} = {d['ipw']:.3f}, \\quad \\hat\\tau_{{reg}} = {d['regresion']:.3f}, \\quad \\hat\\tau_{{pswreg}} = {d['doble']:.3f}"]


_P0 = {"B": 1.0, "razon": 1.0, "V": 1.0, "r": 3.0, "tau": 1.0}


def _medias(p, R=60, n=3000):
    """(media, error estándar) de cada estimador en R muestras de n."""
    M = []
    for s in range(R):
        d = _estimar(*_datos(p, 5000 + s, n))
        M.append([d[k] for k in _CLAVES])
    M = np.array(M)
    return dict(zip(_CLAVES, zip(M.mean(axis=0), M.std(axis=0) / math.sqrt(R))))


def _v_correctos():
    m = _medias(_P0)
    z = {k: (v[0] - 1) / v[1] for k, v in m.items()}
    return all(abs(z[k]) < 4 for k in _CLAVES[1:4]) and abs(m["vecino"][0] - 1) < 0.05 and z["diferencia"] > 20, \
        ", ".join(f"{k} {v[0]:.3f}" for k, v in m.items()) + " (verdadero 1)"


def _v_doble_robustez():
    """Basta que uno de los dos modelos sea correcto; con los dos equivocados, no."""
    a, b, c = _medias(dict(_P0, V=3.0)), _medias(dict(_P0, razon=0.5)), _medias(dict(_P0, V=3.0, razon=0.5))
    s = lambda m, k: abs(m[k][0] - 1)                                        # noqa: E731
    return s(a, "regresion") > 0.15 and s(a, "doble") < 0.08 and s(b, "doble") < 0.03 and s(b, "ipw") > 0.08 and s(c, "doble") > 0.12, \
        (f"V = exp(x): reg {a['regresion'][0]:.2f}, doble {a['doble'][0]:.2f}; varianzas distintas: IPW {b['ipw'][0]:.2f}, "
         f"doble {b['doble'][0]:.2f}; las dos cosas: doble {c['doble'][0]:.2f}")


def _reducciones(B, razon, V, R=20000, N=50):
    """Porcentaje del sesgo que quitan τ̂₁, τ̂₂ y τ̂_p de Rubin (4.4) en muestras al azar de N y N."""
    rng = np.random.default_rng(342)
    h, s1, s2 = _poblacion(B, razon)
    x1, x2 = h + s1 * rng.standard_normal((R, N)), -h + s2 * rng.standard_normal((R, N))
    v1, v2 = _V[V][1](x1), _V[V][1](x2)
    c = lambda q: q - q.mean(axis=1, keepdims=True)                          # noqa: E731
    a1, a2 = (c(x1) * c(v1)).sum(axis=1), (c(x2) * c(v2)).sum(axis=1)
    b1, b2 = (c(x1) ** 2).sum(axis=1), (c(x2) ** 2).sum(axis=1)
    dv, dx = v1.mean(axis=1) - v2.mean(axis=1), x1.mean(axis=1) - x2.mean(axis=1)
    return [100 * (1 - float(np.mean(dv - q * dx) / dv.mean())) for q in (a1 / b1, a2 / b2, (a1 + a2) / (b1 + b2))]


def _v_rubin():
    """Tablas 4.4 y 4.5 de Rubin (N = 50, B = 1, muestras al azar): τ̂₁, τ̂₂ y τ̂_p; la obra también los simuló."""
    peor, det = 0.0, []
    for razon, V, pub in ((1.0, 2, (127, 77, 102)), (1.0, 3, (158, 58, 108)), (0.5, 4, (63, 113, 96)), (0.5, 5, (36, 136, 102))):
        q = _reducciones(1.0, razon, V)
        peor = max(peor, max(abs(u - v) for u, v in zip(q, pub)))
        det.append("/".join(f"{u:.0f}" for u in q) + " (" + "/".join(str(v) for v in pub) + ")")
    return peor < 3.5, "; ".join(det) + f"; mayor diferencia {peor:.1f} puntos"


def _v_emparejamiento():
    """Tabla 4.2 de Rubin: con r = 2 y V lineal, el vecino disponible más cercano en orden al azar quita el 69 % del sesgo (B = 1) y el 92 % (B = 1/4)."""
    rng, det, peor = np.random.default_rng(343), [], 0.0
    for B, pub in ((1.0, 69), (0.25, 92)):
        R, N, dif = 1500, 50, np.zeros(1500)
        x1, x2 = B / 2 + rng.standard_normal((R, N)), -B / 2 + rng.standard_normal((R, 2 * N))
        libre, fila = np.zeros((R, 2 * N)), np.arange(R)
        for j in range(N):
            k = np.argmin(np.abs(x2 - x1[:, j:j + 1]) + libre, axis=1)
            dif += (x1[:, j] - x2[fila, k]) / N
            libre[fila, k] = 1e9
        q = 100 * (1 - dif.mean() / B)
        ee = 100 * dif.std() / math.sqrt(R) / B
        peor = max(peor, abs(q - pub) / (ee + 0.6))
        det.append(f"B = {B}: {q:.1f} % ({pub})")
    return peor < 4, "; ".join(det)


def _v_puntaje():
    """El logit del puntaje por Bayes: lineal si σ₁² = σ₂² y con el término cuadrático si no (densidades contra la fórmula)."""
    peor = 0.0
    for razon in (0.5, 1.0, 2.0):
        h, s1, s2 = _poblacion(0.8, razon)
        x = np.linspace(-3, 3, 61)
        lo = np.log(_mc.normal(x, h, s1) / _mc.normal(x, -h, s2)) - math.log(3)
        k = np.polynomial.polynomial.polyfit(x, lo, 2)
        peor = max(peor, abs(k[2] - 0.5 * (1 / s2 ** 2 - 1 / s1 ** 2)), abs(k[1] - h / s1 ** 2 - h / s2 ** 2))
    return peor < 1e-9, f"coeficientes de x y x²: error máximo {peor:.1e}"


def _v_balance():
    """Con el logit correcto, ponderar iguala la media de x en los dos grupos; y las dos formas de (21.39) coinciden."""
    x, w, y = _datos(_P0)
    ph = _estimar(x, w, y)["ph"]
    d1, d0 = np.sum(w * x / ph) / np.sum(w / ph), np.sum(~w * x / (1 - ph)) / np.sum(~w / (1 - ph))
    f = float(np.mean(w * y / ph - ~w * y / (1 - ph)) - np.mean((w - ph) * y / (ph * (1 - ph))))
    return abs(d1 - d0) < 0.06 and abs(x[w].mean() - x[~w].mean()) > 0.9 and abs(f) < 1e-12, \
        f"diferencia de medias de x: {x[w].mean() - x[~w].mean():.3f} sin ponderar y {d1 - d0:+.3f} ponderada"


def _v_vecino():
    """El vecino más cercano por búsqueda ordenada, contra la búsqueda exhaustiva en una muestra pequeña."""
    x, w, y = _datos(_P0, 341, 200)
    s = 0.0
    for i in range(200):
        o = np.flatnonzero(w != w[i])
        j = o[np.argmin(np.abs(x[o] - x[i]))]
        s += (y[i] - y[j]) * (1 if w[i] else -1)
    return abs(s / 200 - _vecino(x, w, y)) < 1e-12, f"{s / 200:.6f} en los dos cálculos"


_G82 = Fuente(10540, "162", 191, "El gráfico muestra la distribución de los puntajes de propensión por separado", "la figura del rango común")

MODELO = Modelo(
    id="r34", nivel=12, nombre="Puntaje de propensión: emparejar, ponderar y doble robustez",
    xlabel="Puntaje de propensión estimado", ylabel="Densidad",
    parametros=[
        Parametro("B", _P0["B"], 0.0, 1.5, 0.05, "Distancia entre los grupos B", grupo="quién se inscribe", unidad="desviaciones",
                  definicion="diferencia entre las medias de x de inscritos y no inscritos, en desviaciones estándar; con 0 y varianzas iguales es un sorteo"),
        Parametro("razon", _P0["razon"], 0.5, 2.0, 0.1, "Razón de varianzas de x", grupo="quién se inscribe", unidad="—",
                  definicion="varianza de x en los inscritos entre la de los no inscritos: si no es 1, el logit verdadero es cuadrático y el estimado, lineal, está mal"),
        Parametro("r", _P0["r"], 1.0, 4.0, 1.0, "No inscritos por inscrito", grupo="quién se inscribe", unidad="personas", definicion="tamaño del grupo de no inscritos"),
        Parametro("V", _P0["V"], 1, 5, 1, "Forma del resultado V(x)", grupo="resultado", unidad="1 a 5",
                  definicion="1: x; 2: exp(x/2); 3: exp(x); 4: exp(−x/2); 5: exp(−x). Con 1, la regresión lineal está bien especificada"),
        Parametro("tau", _P0["tau"], -2, 3, 0.1, "Efecto del programa τ", grupo="resultado", unidad="u. de y", definicion="el mismo para todos"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si los inscritos difieren de los demás en cosas que sí se observan, ¿se puede construir con los demás un grupo que se les "
                 "parezca, y qué pasa si el modelo con que se construye está mal?",
        contexto="Rosenbaum y Rubin (1983) mostraron que, en vez de emparejar por muchas características, basta hacerlo por una sola "
                 "cifra: la probabilidad de participar. Ponderar por su inversa y combinarla con una regresión da dos oportunidades de acertar.",
        autores="Rubin (1973), diseño; Rosenbaum y Rubin (1983); Horvitz y Thompson (1952); Robins y Rotnitzky (1995); exposición de Wooldridge y figura de Gertler y otros.",
        supuestos=["Ignorabilidad dado x: nada no observado afecta a la vez a inscribirse y al resultado.",
                   "Superposición: para cada x hay inscritos y no inscritos.", "x normal en los dos grupos y efecto igual para todos."],
        variables=[("\\hat p(x), \\hat\\tau", "puntaje y efecto estimados — endógenos"), ("x", "característica observada — exógena"),
                   ("B, \\sigma_1^2/\\sigma_2^2, r, V", "diseño de Rubin: distancia, varianzas, tamaños y forma del resultado — exógenos")],
        ecuaciones=[
            Ecuacion("X \\sim N(\\eta_i, \\sigma_i^2), \\quad \\eta_1 = -\\eta_2 \\geq 0, \\quad (\\sigma_1^2 + \\sigma_2^2)/2 = 1, \\quad B = 2\\eta_1", "los dos grupos",
                     "x se distribuye distinto en inscritos (1) y no inscritos (2)",
                     Fuente(368, "85", 99, "The choice of X as normal is obvious but restrictive"), "s. n.", relacion="literal"),
            Ecuacion("y_{ij} = \\alpha_i + V(x_{ij}) + e_{ij}, \\quad \\tau = \\alpha_1 - \\alpha_2", "resultado", "V es x o una de las cuatro exponenciales exp(ax), a = ±1/2, ±1",
                     Fuente(368, "82", 96, "For the jth matched pair of subjects in"), "(4.2)", relacion="literal", notacion="v_ij = V(x_ij)"),
            Ecuacion("\\ln\\frac{p(x)}{1-p(x)} = k_0 + \\left(\\frac{\\eta_1}{\\sigma_1^2} - \\frac{\\eta_2}{\\sigma_2^2}\\right)x + \\frac{1}{2}\\left(\\frac{1}{\\sigma_2^2} - \\frac{1}{\\sigma_1^2}\\right)x^2",
                     "logit del puntaje", "lineal solo si las dos varianzas son iguales",
                     Fuente(368, "288", 302, "if the variance matrices differ, then the logit model contains linear and quadratic terms"), "s. n.", relacion="algebra",
                     pasos="regla de Bayes: p/(1 − p) es la razón de las dos densidades normales por la razón de tamaños; se toma logaritmo y se agrupan los términos en x y x²"),
            Ecuacion("p(x) = P(w = 1\\,|\\,x)", "puntaje de propensión", "una sola cifra resume todo lo observado",
                     Fuente(1203, "911", 942, "The probability of treatment, as a function of x"), "(21.12)", relacion="literal"),
            Ecuacion("\\hat\\tau_{reg} = (\\hat\\alpha_1 - \\hat\\alpha_0) + \\bar x\\,(\\hat\\beta_1 - \\hat\\beta_0)", "regresión por grupos",
                     "se predice lo que cada uno tendría en el otro grupo",
                     Fuente(1203, "919", 950, "mentioned earlier, linear regression is still the most popular method of regres"), "(21.33)", relacion="literal"),
            Ecuacion("\\hat\\tau_{psw} = N^{-1}\\sum \\frac{[w_i - \\hat p(x_i)]\\,y_i}{\\hat p(x_i)[1 - \\hat p(x_i)]}", "ponderación por la inversa del puntaje",
                     "pesa más a los inscritos improbables y a los no inscritos que parecían inscritos",
                     Fuente(1203, "921", 952, "is the same as an esti"), "(21.39)", relacion="literal"),
            Ecuacion("\\min_{\\alpha_1,\\beta_1} \\sum w_i\\,(y_i - \\alpha_1 - x_i\\beta_1)^2/\\hat p(x_i)", "regresión ponderada (doble robustez)",
                     "acierta si el puntaje o la regresión están bien: no hacen falta los dos",
                     Fuente(1203, "930", 961, "we would use the IPW linear least squares problem"), "(21.53)", relacion="literal"),
            Ecuacion("\\hat y_{i0} = M^{-1}\\sum_{h \\in \\aleph_M(i)} y_h", "vecinos más cercanos", "aquí M = 1: el más parecido del otro grupo",
                     Fuente(1203, "935", 966, "we can impute the missing values using an average of M nearest neighbors"), "(21.58)", relacion="literal"),
        ],
        derivacion=["E\\left[\\frac{w\\,y}{p(x)}\\,|\\,x\\right] = \\frac{E[w|x]}{p(x)}\\,E(y_1|x) = \\mu_1(x)",
                    "E\\left[\\frac{(1-w)\\,y}{1-p(x)}\\,|\\,x\\right] = \\mu_0(x)",
                    "\\tau_{ate} = E\\left\\{\\frac{[w - p(x)]\\,y}{p(x)[1-p(x)]}\\right\\}",
                    "E(y_g) = E[\\alpha_g + x\\beta_g]: \\; la \\; proyección \\; lineal \\; ponderada \\; conserva \\; la \\; media"],
        intuicion="Donde las dos curvas se superponen hay con quién comparar; en los extremos, no. Ponderar da voz a los pocos raros de cada "
                  "grupo para que los dos representen a la misma población. La doble robustez es llevar cinturón y tirantes: si uno falla, "
                  "el otro sostiene.",
        equilibrio="Con B = 0 y varianzas iguales las dos densidades coinciden y todos los métodos dan lo mismo.",
        limitaciones=["Nada de lo no observado se corrige: si decide algo que no está en los datos, todos los métodos se equivocan (r06, r33).",
                      "Con poca superposición, unos pocos pesos enormes mandan en la ponderación y la regresión extrapola.",
                      "Con una sola x, el vecino más cercano funciona aunque el logit esté mal; con muchas, no.",
                      "El rango común se marca con los percentiles 1 y 99 para que no dependa de un caso.",
                      "Diseño de Rubin (1973); el efecto τ y la varianza uno de e son ilustrativos."],
        evolucion="Resuelve el sesgo de selección de r33 cuando es por lo observado. El logit es el de r20; con aprendizaje automático y ajuste "
                  "cruzado, r38; con datos de antes y después, r35.",
        fuentes=[_G82, Fuente(1203, "930", 961, "is said to be doubly robust because it only requires either the conditional mean", "la doble robustez"),
                 Fuente(1203, "911", 942, "The overlap assumption rules out the possibility that the propensity score is ever", "la superposición")],
        graficos=[FuenteGrafica("reproduce", _G82, "Gráfico 8.2", "puntaje de propensión en el horizontal y densidad en el vertical",
                                "las densidades del puntaje de los inscritos y de los no inscritos y los límites del rango común")],
    ),
    escenarios=[
        Escenario("mas_distancia", "los grupos se alejan (B = 1,5)", {"B": 1.5},
                  "Las dos curvas se superponen menos: más inscritos quedan sin pareja y unas pocas observaciones cargan con pesos mayores.",
                  cadena=["↑B", "↓ superposición", "↑ pesos extremos", "↑ sesgo de la diferencia de medias"],
                  fuente=Fuente(10540, "162", 191, "El problema es que estas distribuciones no se superponen perfectamente")),
        Escenario("regresion_equivocada", "el resultado es exp(x) y la regresión no lo sabe", {"V": 3.0},
                  "La regresión lineal por grupos se equivoca; la ponderación acierta, y la doble robustez también, porque el logit es correcto (varianzas iguales).",
                  cadena=["V curva", "regresión mal especificada", "puntaje correcto", "doble robustez acierta"],
                  fuente=Fuente(368, "84", 98, "if the response surface is nonlinear all estimates are in general biased even")),
        Escenario("puntaje_equivocado", "x varía menos entre los inscritos (razón de varianzas 0,5)", {"razon": 0.5},
                  "El logit verdadero tiene un término cuadrático y el estimado no: la ponderación se equivoca. La regresión está bien especificada y la doble robustez se apoya en ella.",
                  cadena=["σ₁² ≠ σ₂²", "logit mal especificado", "regresión correcta", "doble robustez acierta"],
                  fuente=Fuente(368, "288", 302, "if the variance matrices differ, then the logit model contains linear and quadratic terms")),
        Escenario("los_dos_mal", "resultado exp(x) y varianzas distintas", {"V": 3.0, "razon": 0.5},
                  "Fallan el puntaje y la regresión: ya no hay nada que sostenga a la doble robustez. El vecino más cercano, que no supone formas, sigue cerca.",
                  cadena=["logit mal", "regresión mal", "doble robustez falla"],
                  fuente=Fuente(368, "87", 101, "regression adjusted estimates based on random samples are substantially more biased than")),
    ],
    verificaciones=[
        Verificacion("con los dos modelos correctos, los cuatro métodos aciertan", _v_correctos),
        Verificacion("doble robustez: basta un modelo correcto", _v_doble_robustez),
        Verificacion("tablas 4.4 y 4.5 de Rubin: ajuste por regresión", _v_rubin),
        Verificacion("tabla 4.2 de Rubin: emparejamiento", _v_emparejamiento),
        Verificacion("logit del puntaje por Bayes", _v_puntaje),
        Verificacion("balance de x y las dos formas de (21.39)", _v_balance),
        Verificacion("vecino más cercano contra búsqueda exhaustiva", _v_vecino),
    ],
)

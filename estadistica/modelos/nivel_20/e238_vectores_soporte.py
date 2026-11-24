"""simuladores/estadistica/modelos/nivel_20/e238_vectores_soporte.py — clasificador de vectores de soporte (sección XX).

Las siete observaciones del ejercicio 9.3 de James, Witten, Hastie y Tibshirani, con la séptima móvil y una octava opcional:
  margen máximo: max M con Σβ² = 1, y_i(β₀ + β₁x_i1 + β₂x_i2) ≥ M
  margen blando: min ½‖β‖² + C Σξ_i con y_i(xᵀβ + β₀) ≥ 1 − ξ_i, ξ_i ≥ 0    (M = 1/‖β‖; C infinito es el margen máximo)
  dual: max Σα_i − ½ΣΣ α_i α_j y_i y_j x_iᵀx_j con 0 ≤ α_i ≤ C, Σα_i y_i = 0;   β = Σα_i y_i x_i
"""

from functools import lru_cache
import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _marcas as M
import config

_X = np.array([[3, 4], [2, 2], [4, 4], [1, 4], [2, 1], [4, 3], [4, 1]], float)
_Y = np.array([1, 1, 1, 1, -1, -1, -1], float)
_OCTAVA = [2.5, 3.0]                                                # de la clase −1, dentro de los rojos: ya no hay recta que separe


def dual(X, y, C, tol=1e-9, maxit=6000):
    """Resuelve el dual por pares (SMO, par que más viola y segundo orden). Devuelve (α, β, β₀)."""
    K = X @ X.T
    Q, n = K * np.outer(y, y), len(y)
    a, G = np.zeros(n), -np.ones(n)
    diag = np.diag(K)
    for _ in range(maxit):
        sube = ((y > 0) & (a < C - 1e-13)) | ((y < 0) & (a > 1e-13))
        baja = ((y < 0) & (a < C - 1e-13)) | ((y > 0) & (a > 1e-13))
        v = -y * G
        i = int(np.argmax(np.where(sube, v, -np.inf)))
        if v[i] - np.min(np.where(baja, v, np.inf)) < tol:
            break
        d, q = v[i] - v, np.maximum(K[i, i] + diag - 2 * K[i], 1e-12)
        j = int(np.argmax(np.where(baja & (d > 0), d * d / q, -np.inf)))
        s = min(d[j] / q[j], (C - a[i]) if y[i] > 0 else a[i], a[j] if y[j] > 0 else C - a[j])
        ai, aj = a[i], a[j]
        a[i] = min(max(ai + y[i] * s, 0.0), C)
        a[j] = min(max(aj - y[j] * s, 0.0), C)
        G = G + Q[:, i] * (a[i] - ai) + Q[:, j] * (a[j] - aj)
    v = -y * G
    sube = ((y > 0) & (a < C - 1e-9 * C)) | ((y < 0) & (a > 1e-9 * C))
    baja = ((y < 0) & (a < C - 1e-9 * C)) | ((y > 0) & (a > 1e-9 * C))
    b0 = (np.max(np.where(sube, v, -np.inf)) + np.min(np.where(baja, v, np.inf))) / 2
    return a, X.T @ (a * y), float(b0)


@lru_cache(maxsize=128)
def _ajuste(x7, y7, extra, logC):
    X, y = _X.copy(), _Y
    X[6] = x7, y7
    if extra:
        X, y = np.vstack([X, _OCTAVA]), np.append(y, -1.0)
    return (X, y, *dual(X, y, 10.0 ** logC))


def _leer(p):
    return _ajuste(round(p["x7"], 6), round(p["y7"], 6), p["extra"] >= 0.5, round(p["logC"], 6))


def _resultados(p):
    X, y, a, b, b0 = _leer(p)
    f = X @ b + b0
    xi = np.maximum(0.0, 1 - y * f)
    xi = np.where(xi < 1e-6, 0.0, xi)
    nb = float(np.hypot(*b))
    return {"margen M": min(1 / max(nb, 1e-9), 1e6), "β₁ (con Σβ² = 1)": float(b[0] / max(nb, 1e-9)), "β₂ (con Σβ² = 1)": float(b[1] / max(nb, 1e-9)),
            "β₀ (con Σβ² = 1)": b0 / max(nb, 1e-9), "vectores de soporte": float(np.sum(a > 1e-7 * 10.0 ** p["logC"])),
            "observaciones que violan el margen": float(np.sum(xi > 0)), "mal clasificadas": float(np.sum(y * f < -1e-9)), "suma de holguras": float(xi.sum())}


def _recta(b, c, lo=0.0, hi=5.5):
    """Tramo de la recta b₁x + b₂y = c dentro del cuadro [lo, hi]²; nan si no lo corta."""
    pts = []
    if abs(b[1]) > 1e-12:
        pts += [(x, (c - b[0] * x) / b[1]) for x in (lo, hi)]
    if abs(b[0]) > 1e-12:
        pts += [((c - b[1] * y) / b[0], y) for y in (lo, hi)]
    pts = sorted({(round(x, 9), round(y, 9)) for x, y in pts if lo - 1e-9 <= x <= hi + 1e-9 and lo - 1e-9 <= y <= hi + 1e-9})
    if len(pts) < 2:
        return np.array([np.nan]), np.array([np.nan])
    return np.array([pts[0][0], pts[-1][0]]), np.array([pts[0][1], pts[-1][1]])


def _curvas(p):
    r = _resultados(p)
    if p["vista"] >= 0.5:
        v = np.linspace(-7, 3, 301)
        return {"lineas": {"vectores de soporte (bisagra)": (v, np.maximum(0, 1 - v), config.AZUL), "regresión logística": (v, np.log1p(np.exp(-v)), config.VERDE)},
                "anotacion": "la bisagra es cero desde 1"}
    X, y, a, b, b0 = _leer(p)
    sop = a > 1e-7 * 10.0 ** p["logC"]
    lineas = {}
    for s, nombre, forma, color in ((1, "clase +1", "+", config.ROJO), (-1, "clase −1", "x", config.AZUL2)):
        q = y == s
        partes = [M.marcas(X[q, 0], X[q, 1], forma, 5.5, 5.5, 1.3)]
        if (q & sop).any():
            partes.append(M.marcas(X[q & sop, 0], X[q & sop, 1], "o", 5.5, 5.5, 2.2))
        lineas[nombre] = (*M.unir(*partes), color)
    if np.hypot(*b) > 1e-9:
        for nombre, niveles, color in (("hiperplano", (0.0,), config.AZUL), ("márgenes", (1.0, -1.0), config.GRIS)):
            tramos = [q for q in (_recta(b, v - b0) for v in niveles) if len(q[0]) > 1]             # los que caen dentro del cuadro
            if tramos:
                lineas[nombre] = (*M.unir(*tramos), color)
    return {"lineas": lineas,
            "anotacion": (f"margen M = {r['margen M']:.3f}\n{r['vectores de soporte']:.0f} vectores de soporte (con círculo)\n"
                          f"violan el margen {r['observaciones que violan el margen']:.0f};  mal clasificadas {r['mal clasificadas']:.0f}")}


def _ecuaciones_calibradas(p):
    X, y, a, b, b0 = _leer(p)
    r = _resultados(p)
    return [f"f(x) = {b0:.3f} {b[0]:+.3f}\\,x_1 {b[1]:+.3f}\\,x_2, \\qquad C = {10.0 ** p['logC']:.4g}",
            f"\\alpha = ({', '.join(f'{v:.3g}' for v in a)})",
            f"M = \\frac{{1}}{{\\|\\beta\\|}} = {r['margen M']:.4f}, \\qquad \\sum_i \\xi_i = {r['suma de holguras']:.3f}"]


_P0 = {"logC": 2.0, "x7": 4.0, "y7": 1.0, "extra": 0.0, "vista": 0.0}


def _v_ejercicio():
    """El ejercicio 9.3: hiperplano 0,5 − X₁ + X₂ = 0, margen √2/4 y soporte en las observaciones 2, 3, 5 y 6; comprobado con todas las rectas posibles."""
    r = _resultados(_P0)
    X, y, a, b, b0 = _leer(_P0)
    ok = np.allclose([b0 / b[1], b[0] / b[1]], [0.5, -1.0], atol=1e-6) and abs(r["margen M"] - math.sqrt(2) / 4) < 1e-7
    d = y * (X @ b + b0) / np.hypot(*b)
    en = set(np.nonzero(d < r["margen M"] + 1e-6)[0] + 1)
    th = np.linspace(0, 2 * np.pi, 200001)
    u = np.vstack([np.cos(th), np.sin(th)])
    s = X @ u
    mejor = float(((s[y > 0].min(0) - s[y < 0].max(0)) / 2).max())                   # el mayor margen de cada dirección
    return bool(ok and en == {2, 3, 5, 6} and abs(mejor - r["margen M"]) < 1e-8), f"0,5 − X₁ + X₂ = 0, margen {r['margen M']:.5f}; el mayor margen de 200 001 direcciones es {mejor:.5f}; en el margen, {sorted(int(v) for v in en)}"


def _v_septima():
    """Apartado (f): mover un poco la séptima observación no cambia el hiperplano; moverla hasta dentro del margen, sí."""
    base = _resultados(_P0)
    k = ("margen M", "β₀ (con Σβ² = 1)", "β₁ (con Σβ² = 1)")
    quieto = max(abs(_resultados(dict(_P0, x7=x, y7=y))[c] - base[c]) for x, y in ((4.5, 1.0), (4.0, 0.5), (3.5, 1.0), (5.0, 2.0), (3.0, 0.0)) for c in k)
    cambia = abs(_resultados(dict(_P0, x7=2.0, y7=1.5))["margen M"] - base["margen M"])
    return quieto < 1e-6 and cambia > 0.01, f"cinco posiciones fuera del margen: cambio máximo {quieto:.0e}; dentro del margen, M cambia {cambia:.3f}"


def _v_primal():
    """Sin el dual: el mínimo de ½‖β‖² + CΣ máx(0, 1 − y f) por una búsqueda exhaustiva en (β₁, β₂, β₀) alrededor no baja del valor hallado."""
    peor, g = 0.0, np.random.default_rng(238)
    for c in ({"logC": 0.0}, {"logC": 1.0, "extra": 1.0}, {"logC": -1.0, "extra": 1.0}, {"logC": 2.0, "x7": 3.0, "y7": 3.5}):
        X, y, a, b, b0 = _leer(dict(_P0, **c))
        C = 10.0 ** c["logC"]
        val = lambda w, t: 0.5 * (w * w).sum(-1) + C * np.maximum(0, 1 - y * (w @ X.T + t[..., None])).sum(-1)
        mio = float(val(b, np.array(b0)))
        for esc in (1e-3, 1e-2, 0.1, 1.0):
            w = b + esc * g.standard_normal((50000, 2))
            t = b0 + esc * g.standard_normal(50000)
            peor = max(peor, (mio - float(val(w, t).min())) / max(mio, 1e-9))
        dualidad = float(a.sum() - 0.5 * b @ b)
        peor = max(peor, abs(mio - dualidad) / max(mio, 1e-9))
    return peor < 1e-5, f"cuatro problemas: ni 800 000 rectas al azar mejoran el valor, y primal = dual (diferencia relativa {peor:.0e})"


def _v_kkt():
    """Condiciones de Karush-Kuhn-Tucker (12.10 a 12.16): α en [0, C], Σαy = 0, los de fuera del margen con α = 0 y los que lo violan con α = C."""
    peor, casos = 0.0, 0
    g = np.random.default_rng(12)
    for _ in range(60):
        c = {"x7": float(g.integers(0, 11)) / 2, "y7": float(g.integers(0, 11)) / 2, "extra": float(g.integers(0, 2)), "logC": float(g.integers(-8, 5)) / 4}
        X, y, a, b, b0 = _leer(dict(_P0, **c))
        C = 10.0 ** c["logC"]
        f = y * (X @ b + b0)
        peor = max(peor, abs(float(a @ y)) / C, float(np.max(np.where(f > 1 + 1e-4, a, 0))) / C, float(np.max(np.where(f < 1 - 1e-4, C - a, 0))) / C)
        casos += len(y)
    return peor < 1e-4, f"60 problemas y {casos} observaciones: las condiciones se cumplen (error máximo {peor:.0e})"


def _v_margen_C():
    """Al bajar C se tolera más y el margen se ensancha (figura 9.7), y hay al menos tantos vectores de soporte."""
    M_ = [_resultados(dict(_P0, logC=v))["margen M"] for v in (1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0)]
    s = [_resultados(dict(_P0, logC=v))["vectores de soporte"] for v in (1.0, -2.0)]
    return all(q >= w - 1e-9 for q, w in zip(M_[1:], M_)) and s[1] >= s[0], f"M = {', '.join(f'{v:.2f}' for v in M_)} con C de 10 a 0,01; vectores de soporte: {s[0]:.0f} y {s[1]:.0f}"


def _v_bisagra():
    """(9.25): minimizar bisagra + λΣβ² da el mismo clasificador que (12.8) con C = 1/(2λ)."""
    peor = 0.0
    for lc in (-1.0, 0.0, 1.0):
        X, y, a, b, b0 = _leer(dict(_P0, logC=lc, extra=1.0))
        lam = 1 / (2 * 10.0 ** lc)
        val = lambda w, t: np.maximum(0, 1 - y * (w @ X.T + t[..., None])).sum(-1) + lam * (w * w).sum(-1)
        g = np.random.default_rng(int(10 + lc))
        mio = float(val(b, np.array(b0)))
        for esc in (1e-3, 0.03, 0.5):
            peor = max(peor, mio - float(val(b + esc * g.standard_normal((40000, 2)), b0 + esc * g.standard_normal(40000)).min()))
    return peor < 1e-6, f"tres valores de C: ninguna de 360 000 rectas baja de la solución (ventaja máxima {peor:.0e})"


MODELO = Modelo(
    id="e238", nivel=20, nombre="Vectores de soporte: el margen",
    xlabel="$X_1$ (o $y\\,f(x)$)", ylabel="$X_2$ (o pérdida)",
    parametros=[
        Parametro("logC", _P0["logC"], -2, 2, 0.25, "Costo de violar el margen (log₁₀ C)", grupo="modelo", unidad="", definicion="con 2, C = 100: casi no se toleran violaciones; con −2, C = 0,01"),
        Parametro("x7", _P0["x7"], 0, 5, 0.5, "Observación 7: X₁", grupo="datos", unidad="", definicion="coordenada horizontal de la séptima observación, de la clase −1"),
        Parametro("y7", _P0["y7"], 0, 5, 0.5, "Observación 7: X₂", grupo="datos", unidad="", definicion="coordenada vertical de la séptima observación"),
        Parametro("extra", _P0["extra"], 0, 1, 1, "Octava observación (0 no, 1 sí)", grupo="datos", unidad="", definicion="añade una observación de la clase −1 en (2,5, 3), entre las de la otra clase"),
        Parametro("vista", _P0["vista"], 0, 1, 1, "Gráfico (0 margen, 1 pérdidas)", grupo="gráfico", unidad="", definicion="con 0, las observaciones y el margen; con 1, la pérdida de bisagra y la logística"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Muchas rectas separan dos grupos de puntos. ¿Cuál elegir, y qué observaciones deciden cuál es?",
        contexto="El clasificador de margen máximo elige la recta que deja el corredor más ancho entre las dos clases. Si no se pueden separar, o no conviene, se deja que algunas "
                 "observaciones pisen el corredor pagando un costo.",
        autores="Exposición y ejercicio de James, Witten, Hastie y Tibshirani (2023), capítulo 9; el problema dual es de Hastie, Tibshirani y Friedman (2008), sección 12.2.",
        supuestos=["Dos clases, codificadas −1 y +1.", "La frontera es una recta.", "El costo C está dado."],
        variables=[("β₀, β₁, β₂", "coeficientes del hiperplano — endógenos"), ("M", "margen — endógeno"), ("ξ_i", "holgura de la observación i — endógena"), ("α_i", "peso de la observación i en la solución — endógeno"), ("C", "costo — exógeno")],
        ecuaciones=[
            Ecuacion("\\max_{\\beta_0,\\beta_1,\\dots,\\beta_p,\\,M}\\; M \\quad \\text{con} \\quad \\sum_{j=1}^{p}\\beta_j^2 = 1, \\quad y_i\\,(\\beta_0 + \\beta_1 x_{i1} + \\dots + \\beta_p x_{ip}) \\geq M", "margen máximo",
                     "que todas las observaciones queden del lado correcto y lo más lejos posible",
                     Fuente(9795, "372", 383, "is the solution to the optimization problem", "margen máximo"), "(9.9)", relacion="literal"),
            Ecuacion("y_i\\,(\\beta_0 + \\beta_1 x_{i1} + \\dots + \\beta_p x_{ip}) \\geq M\\,(1 - \\epsilon_i), \\qquad \\epsilon_i \\geq 0, \\quad \\sum_{i=1}^{n}\\epsilon_i \\leq C", "margen blando", "con holguras: alguna observación puede pisar el margen o cruzar la frontera",
                     Fuente(9795, "375", 386, "It is the solution to the optimization problem", "margen blando"), "(9.14)", relacion="literal"),
            Ecuacion("\\min_{\\beta,\\beta_0}\\; \\frac{1}{2}\\,\\|\\beta\\|^2 + C\\,\\sum_{i=1}^{N}\\xi_i \\quad \\text{con} \\quad \\xi_i \\geq 0, \\; y_i\\,(x_i^{T}\\beta + \\beta_0) \\geq 1 - \\xi_i", "forma con costo",
                     "la misma idea sin fijar la norma: M = 1/‖β‖, y aquí C es un costo, no un presupuesto",
                     Fuente(9796, "420", 439, "parameter C replaces the constant in (12.7); the separable", "forma con costo"), "(12.8)", relacion="literal"),
            Ecuacion("\\max\\; \\sum_i \\alpha_i - \\frac{1}{2}\\,\\sum_i\\sum_{i'}\\alpha_i\\,\\alpha_{i'}\\,y_i\\,y_{i'}\\,x_i^{T}x_{i'} \\quad \\text{con} \\quad 0 \\leq \\alpha_i \\leq C, \\; \\sum_i \\alpha_i\\,y_i = 0", "problema dual",
                     "solo intervienen productos entre observaciones",
                     Fuente(9796, "420", 439, "which gives a lower bound on the objective function", "dual"), "(12.13)", relacion="literal"),
            Ecuacion("\\hat\\beta = \\sum_{i=1}^{N}\\hat\\alpha_i\\,y_i\\,x_i", "solo cuentan los vectores de soporte", "las observaciones con α = 0, bien lejos del margen, no influyen",
                     Fuente(9796, "421", 440, "These observations", "vectores de soporte"), "(12.17)", relacion="literal"),
            Ecuacion("\\min\\; \\sum_{i=1}^{n}\\max[0,\\, 1 - y_i\\,f(x_i)] + \\lambda\\,\\sum_{j=1}^{p}\\beta_j^2", "bisagra y penalización", "el mismo clasificador como pérdida más encogimiento",
                     Fuente(9795, "386", 397, "rewrite the criterion", "bisagra"), "(9.25)", relacion="literal")],
        derivacion=["L_P = \\frac{1}{2}\\,\\|\\beta\\|^2 + C\\,\\sum_i\\xi_i - \\sum_i\\alpha_i\\,[y_i\\,(x_i^{T}\\beta + \\beta_0) - (1-\\xi_i)] - \\sum_i\\mu_i\\,\\xi_i",
                    "\\beta = \\sum_i\\alpha_i\\,y_i\\,x_i, \\qquad 0 = \\sum_i\\alpha_i\\,y_i, \\qquad \\alpha_i = C - \\mu_i",
                    "L_D = \\sum_i\\alpha_i - \\frac{1}{2}\\,\\sum_i\\sum_{i'}\\alpha_i\\,\\alpha_{i'}\\,y_i\\,y_{i'}\\,x_i^{T}x_{i'}",
                    "\\alpha_i\\,[y_i\\,(x_i^{T}\\beta + \\beta_0) - (1-\\xi_i)] = 0 \\quad \\Rightarrow \\quad \\alpha_i > 0 \\text{ solo en el margen o violándolo}"],
        intuicion="Es como meter la calle más ancha posible entre dos barrios: solo importan las casas que tocan la acera. Mover otra casa no cambia la calle mientras no la pise.",
        equilibrio="Con C muy grande y clases separables es el margen máximo. Al bajar C la calle se ensancha y más observaciones quedan dentro.",
        limitaciones=["Solo se dibuja la frontera recta; con núcleos puede ser curva.", "Sin costo suave, una sola observación puede cambiar por completo la recta.",
                      "C se elige por validación cruzada.", "La octava observación es ilustrativa: la obra pide añadir una, sin decir cuál.", "La C de los libros es en un caso un presupuesto y en otro un costo, y van al revés."],
        evolucion="El discriminante lineal (e189) usa todas las observaciones; aquí, solo unas pocas. La penalización es la de ridge (e229).",
        fuentes=[Fuente(9795, "399", 410, "Argue that a slight movement of the seventh observation would", "el ejercicio"),
                 Fuente(9795, "377", 388, "only observations that either lie on the margin or that", "quién decide"),
                 Fuente(9795, "377", 388, "As the budget", "el margen y C"),
                 Fuente(9795, "387", 398, "This is known as hinge loss", "bisagra")],
        graficos=[FuenteGrafica("deriva", Fuente(9795, "372", 383, "is the solution to the optimization problem", "hiperplano y márgenes"),
                                "(9.9)", "X₁ en el horizontal y X₂ en el vertical",
                                "las observaciones del ejercicio 9.3, el hiperplano y sus márgenes, con un círculo en los vectores de soporte; las figuras 9.3 y 9.6 dibujan lo mismo con datos "
                                "que la obra no imprime", busqueda=[9795, 9796, 9797, 9798]),
                  FuenteGrafica("reproduce", Fuente(9795, "388", 399, "The SVM and logistic regression loss functions are compared", "pérdidas"),
                                "FIGURE 9.12", "y·f(x) en el horizontal y pérdida en el vertical", "las dos curvas: bisagra y pérdida logística")],
    ),
    escenarios=[
        Escenario("septima_se_mueve", "la séptima observación se mueve sin pisar el margen", {"x7": 5.0, "y7": 2.0},
                  "Nada cambia: la recta, el margen y los vectores de soporte son los mismos, porque esa observación está bien lejos.",
                  cadena=["se mueve una observación lejana", "sigue fuera del margen", "su α sigue en cero", "mismo hiperplano"],
                  fuente=Fuente(9795, "399", 410, "not affect the maximal margin hyperplane", "séptima")),
        Escenario("no_separable", "una octava observación entre los rojos", {"extra": 1.0, "logC": 0.0},
                  "Ya no hay recta que separe las clases: el margen blando deja esa observación mal clasificada y reparte las holguras.",
                  cadena=["observación dentro del otro grupo", "no hay hiperplano separador", "holguras positivas", "alguna mal clasificada"],
                  fuente=Fuente(9795, "399", 410, "Draw an additional observation on the plot so that the two", "no separable")),
        Escenario("mas_tolerancia", "tolerar más violaciones (C = 0,1)", {"logC": -1.0},
                  "El margen se ensancha, casi todas las observaciones quedan dentro y pasan a ser vectores de soporte.",
                  cadena=["↓ costo C", "se tolera pisar el margen", "↑ margen", "más vectores de soporte"],
                  fuente=Fuente(9795, "378", 389, "As C decreases, the tolerance for observations being on the wrong side of", "tolerancia")),
        Escenario("perdidas", "la bisagra y la pérdida logística", {"vista": 1.0},
                  "La bisagra vale cero en cuanto la observación pasa del margen; la logística nunca llega a cero: por eso en ella influyen todas.",
                  cadena=["observación del lado correcto del margen", "bisagra = 0", "no influye", "logística > 0: sí influye"],
                  fuente=Fuente(9795, "387", 398, "In contrast, the loss function for logistic", "pérdidas")),
    ],
    verificaciones=[
        Verificacion("el ejercicio 9.3: hiperplano y margen", _v_ejercicio),
        Verificacion("mover la séptima observación", _v_septima),
        Verificacion("primal y dual", _v_primal),
        Verificacion("condiciones de Karush-Kuhn-Tucker", _v_kkt),
        Verificacion("el margen crece al bajar C", _v_margen_C),
        Verificacion("la forma de bisagra y penalización", _v_bisagra),
    ],
)

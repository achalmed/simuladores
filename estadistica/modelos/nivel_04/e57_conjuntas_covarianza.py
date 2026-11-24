"""simuladores/estadistica/modelos/nivel_04/e57_conjuntas_covarianza.py — distribución conjunta, marginales y covarianza (sección IV).

La normal bivariada con marginales N(0, 1) y correlación ρ:
  f(x, y) = exp[−(x² + y² − 2ρxy)/(2τ²)]/(2πτ),  τ = √(1 − ρ²)
  marginal f_X(x) = ∫ f(x, y) dy     condicional f(y|x) = f(x, y)/f_X(x), N(ρx, τ²)     P(región) = integral doble
  Cov(X, Y) = E(XY) − E(X)E(Y)       Var(X + Y) = Var(X) + Var(Y) + 2 Cov(X, Y)
La conjunta discreta (tabla de 2 × 2) está en las verificaciones.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config


def _f(x, y, rho):
    t = math.sqrt(1 - rho * rho)
    return np.exp(-(x * x + y * y - 2 * rho * x * y) / (2 * t * t)) / (2 * math.pi * t)


def _conjunta(a, b, rho, n=600):
    """P(X ≤ a, Y ≤ b): la integral doble, hecha primero en y (da una Φ) y después en x por Simpson."""
    t = math.sqrt(1 - rho * rho)
    x = np.linspace(-8.0, a, 2 * n + 1)
    g = D.normal(x) * D.cdf_normal((b - rho * x) / t)
    w = np.ones_like(x)
    w[1:-1:2], w[2:-1:2] = 4.0, 2.0
    return float((x[1] - x[0]) / 3 * np.sum(w * g))


def _elipse(nivel, rho, n=90):
    """La curva de nivel f(x, y) = nivel: x² + y² − 2ρxy = −2τ² ln(2πτ·nivel)."""
    t = math.sqrt(1 - rho * rho)
    r = math.sqrt(-2 * math.log(2 * math.pi * t * nivel))        # (x, (y − ρx)/τ) recorre un círculo de radio r
    th = np.linspace(0, 2 * np.pi, n)
    x = r * np.cos(th)
    return x, rho * x + t * r * np.sin(th)


def _resultados(p):
    rho, a, b = p["rho"], p["x0"], p["y0"]
    t2 = 1 - rho * rho
    fa, fb = D.cdf_normal(a), D.cdf_normal(b)
    q = _conjunta(a, b, rho)
    return {"covarianza Cov(X, Y)": rho, "P(X ≤ x₀, Y ≤ y₀)": q, "P(X ≤ x₀)·P(Y ≤ y₀)": fa * fb,
            "media de Y si X = x₀": rho * a, "varianza de Y si X = x₀": t2,
            "Var(X + Y)": 2 + 2 * rho, "Var(X − Y)": 2 - 2 * rho}


def _curvas(p):
    rho, a, b = p["rho"], p["x0"], p["y0"]
    pico = 1 / (2 * math.pi * math.sqrt(1 - rho * rho))
    paso = 0.02 if pico < 0.25 else 0.05
    ex, ey = [], []
    for nivel in np.arange(0.01, 0.95 * pico, paso):
        x, y = _elipse(nivel, rho)
        ex += [x, [np.nan]]
        ey += [y, [np.nan]]
    r = _resultados(p)
    tope = 3.0
    xs = np.array([-tope, tope])
    return {"lineas": {"curvas de nivel de $f(x, y)$": (np.concatenate(ex), np.concatenate(ey), config.AZUL2),
                       "media de $Y$ dado $x$: $\\rho x$": (xs, rho * xs, config.DORADO),
                       "región $X \\leq x_0$, $Y \\leq y_0$": (np.array([a, a, -tope]), np.array([-tope, b, b]), config.ROJO)},
            "anotacion": (f"Cov(X, Y) = {rho:.2f}\n"
                          f"P(X ≤ {a:g}, Y ≤ {b:g}) = {r['P(X ≤ x₀, Y ≤ y₀)']:.4f}\n"
                          f"si fueran independientes: {r['P(X ≤ x₀)·P(Y ≤ y₀)']:.4f}")}


def _ecuaciones_calibradas(p):
    rho, a, b = p["rho"], p["x0"], p["y0"]
    t, r = math.sqrt(1 - rho * rho), _resultados(p)
    return [f"f(x,y) = \\frac{{1}}{{2\\pi\\,({t:.3f})}}\\,\\exp\\left(-\\frac{{x^2 + y^2 - {2 * rho:.2f}\\,xy}}{{2\\,({t * t:.3f})}}\\right)",
            f"\\int_{{-\\infty}}^{{{a:g}}}\\int_{{-\\infty}}^{{{b:g}}} f(x,y)\\,dy\\,dx = {r['P(X ≤ x₀, Y ≤ y₀)']:.4f}",
            f"Y \\,|\\, X = {a:g} \\;\\sim\\; N({rho * a:.2f},\\; {t * t:.3f})",
            f"Var(X+Y) = 1 + 1 + 2\\,({rho:.2f}) = {2 + 2 * rho:.2f}"]


_P0 = {"rho": 0.75, "x0": 1.0, "y0": 0.5}


def _malla(rho):
    v = np.linspace(-7, 7, 561)
    x, y = np.meshgrid(v, v, indexing="ij")
    return v, x, y, _f(x, y, rho)


def _v_marginal():
    """Sumar la conjunta sobre y devuelve la N(0, 1), y toda la superficie encierra volumen 1."""
    peor = 0.0
    for rho in (-0.6, 0.0, 0.75):
        v, _x, _y, f = _malla(rho)
        h = v[1] - v[0]
        peor = max(peor, abs(f.sum() * h * h - 1), float(np.abs(f.sum(axis=1) * h - D.normal(v)).max()))
    return peor < 1e-9, f"volumen total 1 y marginal N(0, 1) con ρ = −0,6, 0 y 0,75 (error máximo {peor:.1e})"


def _v_covarianza():
    """Cov(X, Y) por la integral doble de xy·f (2D LOTUS) es ρ; y la varianza de la suma, 2 + 2ρ."""
    peor = 0.0
    for rho in (-0.6, 0.3, 0.75):
        v, x, y, f = _malla(rho)
        h2 = (v[1] - v[0]) ** 2
        peor = max(peor, abs(float((x * y * f).sum() * h2) - rho), abs(float(((x + y) ** 2 * f).sum() * h2) - 2 - 2 * rho),
                   abs(float(((x - y) ** 2 * f).sum() * h2) - 2 + 2 * rho))
    return peor < 1e-9, f"E(XY) = ρ y Var(X ± Y) = 2 ± 2ρ, integrando sobre la malla (error máximo {peor:.1e})"


def _v_region():
    """La integral doble frente a 200 000 pares simulados como Z = X, W = ρX + τY (ejemplo 7.5.10)."""
    g, n = np.random.default_rng(57), 200000
    z, u = g.standard_normal((2, n))
    q = _resultados(_P0)["P(X ≤ x₀, Y ≤ y₀)"]
    f = float(np.mean((z <= 1.0) & (0.75 * z + math.sqrt(1 - 0.75 ** 2) * u <= 0.5)))
    indep = abs(_conjunta(1.0, 0.5, 0.0) - D.cdf_normal(1.0) * D.cdf_normal(0.5))
    return abs(f - q) < 4 * math.sqrt(q * (1 - q) / n) and indep < 1e-10, \
        f"P(X ≤ 1, Y ≤ 0,5) = {q:.4f}; simulado {f:.4f}; con ρ = 0 es el producto de las marginales (error {indep:.0e})"


def _v_condicional():
    """El corte de la conjunta en x = 1, renormalizado, tiene media ρ y varianza 1 − ρ²."""
    v, _x, _y, f = _malla(0.75)
    i = int(np.argmin(np.abs(v - 1.0)))
    h = v[1] - v[0]
    c = f[i] / (f[i].sum() * h)
    m = float((v * c).sum() * h)
    s = float(((v - m) ** 2 * c).sum() * h)
    return abs(m - 0.75 * v[i]) < 1e-9 and abs(s - (1 - 0.75 ** 2)) < 1e-9, f"corte en x = {v[i]:.0f}: media {m:.4f} = ρx y varianza {s:.4f} = 1 − ρ²"


def _v_tabla():
    """La tabla de 2 × 2 de Blitzstein y Hwang: marginales, condicionales y covarianza de dos indicadores."""
    t = np.array([[5, 20], [3, 72]]) / 100                      # filas X = 1, 0; columnas Y = 1, 0
    px, py = t.sum(axis=1), t.sum(axis=0)
    cov = t[0, 0] - px[0] * py[0]
    ok = np.allclose(px, [.25, .75]) and np.allclose(py, [.08, .92]) and abs(t[0, 0] / px[0] - 0.2) < 1e-12 and abs(t[1, 0] / px[1] - 0.04) < 1e-12
    return ok and abs(cov - 0.03) < 1e-12, f"marginales 0,25 y 0,08; P(Y=1|X=1) = 0,20 y P(Y=1|X=0) = 0,04; Cov = 0,05 − 0,25·0,08 = {cov:.2f}"


def _v_no_lineal():
    """X normal e Y = X²: covarianza cero y dependencia total (ejemplo del teorema 7.3.2)."""
    v = np.linspace(-9, 9, 3601)
    w = D.normal(v) * (v[1] - v[0])
    cov = float((v ** 3 * w).sum() - (v * w).sum() * (v ** 2 * w).sum())
    p = float(w[(v ** 2 <= 1) & (v <= 1)].sum())
    return abs(cov) < 1e-12 and abs(p - 0.6827 * 0.8413) > 0.1, f"Cov(X, X²) = {cov:.0e}, pero P(X ≤ 1, X² ≤ 1) = {p:.3f}, no el producto {0.6827 * 0.8413:.3f}"


MODELO = Modelo(
    id="e57", nivel=4, nombre="Distribución conjunta, marginales y covarianza",
    xlabel="$x$", ylabel="$y$",
    parametros=[
        Parametro("rho", _P0["rho"], -0.95, 0.95, 0.05, "Correlación ρ", grupo="dependencia", unidad="",
                  definicion="correlación de X e Y; como las dos varianzas son 1, también su covarianza"),
        Parametro("x0", _P0["x0"], -2, 2, 0.1, "Valor x₀", grupo="región", unidad="desviaciones", definicion="límite de X en la región y valor de X que se da por conocido"),
        Parametro("y0", _P0["y0"], -2, 2, 0.1, "Valor y₀", grupo="región", unidad="desviaciones", definicion="límite de Y en la región"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Dos variables con las mismas marginales pueden ir juntas de muchas maneras: ¿qué añade la distribución conjunta y qué parte de ello resume la covarianza?",
        contexto="Conocer por separado la distribución de cada variable no dice cómo se mueven a la vez. La conjunta lo dice todo; las marginales se sacan de ella integrando la "
                 "otra variable, y la covarianza es un solo número que resume hacia dónde van juntas.",
        autores="Exposición de Blitzstein y Hwang (2019), capítulo 7.",
        supuestos=["(X, Y) es normal bivariada con marginales N(0, 1).", "La correlación está estrictamente entre −1 y 1."],
        variables=[("f(x, y)", "densidad conjunta"), ("f_X, f_{Y|X}", "marginal y condicional — endógenas"), ("ρ", "correlación (y covarianza) — exógena"),
                   ("x₀, y₀", "región y valor observado — exógenas")],
        ecuaciones=[
            Ecuacion("f_{X,Y}(x,y) = \\frac{1}{2\\pi\\tau}\\,\\exp\\left(-\\frac{1}{2\\tau^2}\\,(x^2 + y^2 - 2\\rho\\,xy)\\right), \\quad \\tau = \\sqrt{1-\\rho^2}",
                     "densidad conjunta de la normal bivariada", "la altura de la superficie; sus curvas de nivel son elipses, y círculos si ρ = 0",
                     Fuente(9802, "339", 356, "marginal distributions and correlation", "la densidad conjunta"), "s. n.", relacion="literal"),
            Ecuacion("P((X,Y) \\in A) = \\iint_A f_{X,Y}(x,y)\\,dx\\,dy", "probabilidad de una región", "el volumen bajo la superficie sobre A: una integral doble",
                     Fuente(9802, "312", 329, "When we integrate the joint PDF over a region A", "integral doble"), "s. n.", relacion="literal"),
            Ecuacion("f_X(x) = \\int_{-\\infty}^{\\infty} f_{X,Y}(x,y)\\,dy", "densidad marginal", "se integra la variable que no interesa",
                     Fuente(9802, "313", 330, "by integrating over all possible values of Y in the joint PDF", "marginal"), "Definition 7.1.14", relacion="literal"),
            Ecuacion("f_{Y|X}(y|x) = \\frac{f_{X,Y}(x,y)}{f_X(x)}", "densidad condicional", "el corte de la superficie en x, renormalizado para que su área sea 1",
                     Fuente(9802, "313", 330, "the conditional PDF of Y given X = x is", "condicional"), "Definition 7.1.15", relacion="literal"),
            Ecuacion("E(Y|X) = \\rho\\,X, \\qquad Var(Y|X) = 1 - \\rho^2", "media y varianza condicionales", "conocer x mueve la media de Y y reduce su varianza",
                     Fuente(9802, "433", 450, "Conditional expectation and conditional variance in a BVN", "condicional en la normal bivariada"), "s. n.", relacion="literal",
                     notacion="Z → X; W → Y"),
            Ecuacion("Cov(X,Y) = E(XY) - E(X)\\,E(Y)", "covarianza", "positiva si tienden a subir juntas; con varianzas 1 es la correlación",
                     Fuente(9802, "326", 343, "Multiplying this out and using linearity, we have an equivalent expression", "covarianza"), "s. n.", relacion="literal"),
            Ecuacion("Var(X+Y) = Var(X) + Var(Y) + 2\\,Cov(X,Y)", "varianza de la suma", "las varianzas solo se suman sin más cuando la covarianza es cero",
                     Fuente(9802, "327", 344, "Covariance has the following key properties", "propiedad 7"), "s. n.", relacion="literal")],
        derivacion=["x^2 + y^2 - 2\\rho\\,xy = (y - \\rho x)^2 + (1-\\rho^2)\\,x^2",
                    "f(x,y) = \\frac{1}{\\sqrt{2\\pi}}\\,e^{-x^2/2}\\;\\frac{1}{\\tau\\sqrt{2\\pi}}\\,\\exp\\left(-\\frac{(y-\\rho x)^2}{2\\tau^2}\\right)",
                    "\\int f(x,y)\\,dy = \\frac{1}{\\sqrt{2\\pi}}\\,e^{-x^2/2} \\quad \\Rightarrow \\quad X \\sim N(0,1)",
                    "f(y|x) = \\frac{f(x,y)}{f_X(x)} \\quad \\Rightarrow \\quad Y|X=x \\;\\sim\\; N(\\rho x,\\, 1-\\rho^2)",
                    "E(XY) = \\int x\\,f_X(x)\\left[\\int y\\,f(y|x)\\,dy\\right]dx = \\rho\\int x^2 f_X(x)\\,dx = \\rho \\quad \\Rightarrow \\quad Cov(X,Y) = \\rho"],
        intuicion="Mover ρ no cambia ninguna marginal: cada variable sigue siendo N(0, 1). Lo que cambia es el reparto de la masa en el plano, de círculos a elipses, y con ello la "
                  "probabilidad de que las dos sean grandes a la vez.",
        equilibrio="ρ = 0: la conjunta es el producto de las marginales y, en la normal bivariada, eso es independencia. ρ → ±1: toda la masa se pega a una recta.",
        limitaciones=["Covarianza cero no es independencia fuera de la normal: X y X² tienen covarianza cero.", "La covarianza depende de las unidades; la correlación, no.",
                      "Las marginales no determinan la conjunta."],
        evolucion="Con datos, la covarianza se estima en e125 (correlación); la media condicional ρx es la recta de regresión.",
        fuentes=[Fuente(9802, "339", 356, "the level curves of the joint PDF", "círculos y elipses"),
                 Fuente(9802, "309", 326, "marginal distributions do not determine the joint distribution", "las marginales no bastan"),
                 Fuente(9802, "308", 325, "This shows that the marginal distribution of X is Bern(0.25)", "la tabla de 2 × 2")],
        graficos=[FuenteGrafica("reproduce", Fuente(9802, "340", 357, "Joint PDFs of two Bivariate Normal distributions, and the corresponding contour", "las curvas de nivel"),
                                "FIGURE 7.10", "x en el horizontal e y en el vertical",
                                "las curvas de nivel de la densidad conjunta (los paneles inferiores), con ρ = 0,75 en la base; se añaden la recta de la media condicional ρx y "
                                "el borde de la región cuya probabilidad se integra")],
    ),
    escenarios=[
        Escenario("independientes", "sin correlación (ρ = 0)", {"rho": 0.0},
                  "Las curvas de nivel son círculos, saber X no cambia nada de Y y la probabilidad de la región es el producto de las dos marginales.",
                  cadena=["ρ = 0", "la conjunta es el producto de las marginales", "curvas de nivel circulares", "E(Y|X) = 0 para todo x"],
                  fuente=Fuente(9802, "341", 358, "Bivariate Normal and Corr(X, Y ) = 0, then X and Y are independent", "independencia")),
        Escenario("negativa", "correlación negativa (ρ = −0,75)", {"rho": -0.75},
                  "Las elipses giran: cuando X es grande, Y tiende a ser pequeña. La suma varía menos (0,5) y la diferencia, más (3,5).",
                  cadena=["ρ < 0", "Cov(X, Y) < 0", "↓ Var(X + Y)", "↑ Var(X − Y)"],
                  fuente=Fuente(9802, "326", 343, "and negative covariance indicates", "covarianza negativa")),
        Escenario("mas_dependencia", "correlación casi perfecta (ρ = 0,95)", {"rho": 0.95},
                  "Las marginales siguen siendo N(0, 1), pero conocer X deja a Y una varianza de 0,0975: la masa se pega a la recta y = ρx.",
                  cadena=["↑ρ", "τ² = 1 − ρ² baja", "elipses más estrechas", "saber X dice casi todo de Y"],
                  fuente=Fuente(9802, "433", 450, "And the conditional variance is", "varianza condicional")),
    ],
    verificaciones=[
        Verificacion("volumen 1 y marginales N(0, 1) por integración", _v_marginal),
        Verificacion("covarianza y varianza de la suma por integral doble", _v_covarianza),
        Verificacion("P de la región: integral doble frente a simulación", _v_region),
        Verificacion("el corte renormalizado es N(ρx, 1 − ρ²)", _v_condicional),
        Verificacion("la tabla de 2 × 2 de Blitzstein y Hwang", _v_tabla),
        Verificacion("covarianza cero sin independencia (X y X²)", _v_no_lineal),
    ],
)

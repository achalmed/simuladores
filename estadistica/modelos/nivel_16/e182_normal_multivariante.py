"""simuladores/estadistica/modelos/nivel_16/e182_normal_multivariante.py — normal multivariante y distancia de Mahalanobis (sección XVI).

La normal de dos variables del ejemplo 6.6 de Deisenroth, Faisal y Ong, con media (0, 2) y covarianza [[0,3, −1], [−1, 5]]:
  p(x) = (2π)^{−D/2} |Σ|^{−1/2} exp[−½ (x − μ)ᵀ Σ⁻¹ (x − μ)]
  marginal p(x₁) = N(μ₁, Σ₁₁)      condicional p(x₁|x₂) = N(μ₁ + Σ₁₂ Σ₂₂⁻¹ (x₂ − μ₂), Σ₁₁ − Σ₁₂ Σ₂₂⁻¹ Σ₂₁)
  distancia de Mahalanobis (x − μ)ᵀ Σ⁻¹ (x − μ) ~ χ² con tantos grados de libertad como variables
Reúne los temas e181 (matriz de covarianzas), e182 y e188 (Mahalanobis) del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

_MU = np.array([0.0, 2.0])


def _sigma(p):
    return np.array([[p["s11"], p["s12"]], [p["s12"], p["s22"]]], float)


def condicional(mu, S, ia, ib, xb):
    """(media, covarianza) de las variables `ia` dado que las `ib` valen `xb` (6.66 y 6.67)."""
    A = S[np.ix_(ia, ib)] @ np.linalg.inv(S[np.ix_(ib, ib)])
    return mu[ia] + A @ (np.atleast_1d(xb) - mu[ib]), S[np.ix_(ia, ia)] - A @ S[np.ix_(ib, ia)]


def mahalanobis2(x, mu, S):
    d = np.asarray(x, float) - mu
    return float(d @ np.linalg.inv(S) @ d)


def densidad(x1, x2, mu, S):
    """Densidad de la normal bivariada (6.63), por puntos."""
    P = np.linalg.inv(S)
    a, b = x1 - mu[0], x2 - mu[1]
    return np.exp(-0.5 * (P[0, 0] * a * a + 2 * P[0, 1] * a * b + P[1, 1] * b * b)) / (2 * math.pi * math.sqrt(np.linalg.det(S)))


def _elipse(d2, mu, S, n=90):
    """Los puntos a distancia de Mahalanobis al cuadrado d2: la curva de nivel de la densidad."""
    L = np.linalg.cholesky(S)
    th = np.linspace(0, 2 * np.pi, n)
    z = math.sqrt(d2) * np.vstack([np.cos(th), np.sin(th)])
    return mu[:, None] + L @ z


def _resultados(p):
    S = _sigma(p)
    m, v = condicional(_MU, S, [0], [1], p["x2"])
    d2 = mahalanobis2([p["x1"], p["x2"]], _MU, S)
    return {"media de x₁ dado x₂": float(m[0]), "varianza de x₁ dado x₂": float(v[0, 0]), "varianza marginal de x₁": float(S[0, 0]),
            "correlación": float(S[0, 1] / math.sqrt(S[0, 0] * S[1, 1])), "determinante de Σ": float(np.linalg.det(S)),
            "distancia de Mahalanobis al cuadrado": d2, "probabilidad de quedar más lejos": float(math.exp(-d2 / 2)),
            "densidad en el punto": float(densidad(p["x1"], p["x2"], _MU, S))}


def _curvas(p):
    S, r = _sigma(p), _resultados(p)
    m, v = r["media de x₁ dado x₂"], r["varianza de x₁ dado x₂"]
    if p["vista"] >= 0.5:
        s = math.sqrt(S[0, 0])
        g = np.linspace(min(-3 * s, m - 3 * math.sqrt(v)), max(3 * s, m + 3 * math.sqrt(v)), 400)
        return {"lineas": {"marginal $p(x_1)$": (g, D.normal(g, 0.0, s), config.AZUL2),
                           "condicional $p(x_1\\,|\\,x_2)$": (g, D.normal(g, m, math.sqrt(v)), config.ROJO)},
                "anotacion": (f"marginal: N(0, {S[0, 0]:.2f})\n"
                              f"dado $x_2$ = {p['x2']:g}: N({m:.2f}, {v:.2f})")}
    ex, ey = [], []
    for k in range(10):                                             # diez niveles igualmente espaciados de la densidad
        x, y = _elipse(-2 * math.log(0.06 + 0.1 * k), _MU, S)
        ex += [x, [np.nan]]
        ey += [y, [np.nan]]
    ancho = 2.6 * math.sqrt(S[0, 0])
    ancho = max(ancho, 1.6)
    return {"lineas": {"curvas de nivel de $p(x_1, x_2)$": (np.concatenate(ex), np.concatenate(ey), config.AZUL2),
                       "valor conocido de $x_2$": (np.array([-ancho, ancho]), np.array([p["x2"], p["x2"]]), config.ROJO)},
            "puntos": [(p["x1"], p["x2"], "$x$")],
            "anotacion": (f"dado $x_2$ = {p['x2']:g}: media {m:.2f}, varianza {v:.2f}\n"
                          f"Mahalanobis al cuadrado de $x$: {r['distancia de Mahalanobis al cuadrado']:.2f}\n"
                          f"P(quedar más lejos) = {r['probabilidad de quedar más lejos']:.3f}")}


def _ecuaciones_calibradas(p):
    r = _resultados(p)
    a, b, c = p["s11"], p["s12"], p["s22"]
    return [f"\\mu = (0,\\; 2), \\qquad \\Sigma_{{11}} = {a:g}, \\quad \\Sigma_{{12}} = {b:g}, \\quad \\Sigma_{{22}} = {c:g}",
            f"\\mu_{{1|2}} = 0 + ({b:g})\\,\\frac{{1}}{{{c:g}}}\\,({p['x2']:g} - 2) = {r['media de x₁ dado x₂']:.3f}",
            f"\\sigma^2_{{1|2}} = {a:g} - ({b:g})\\,\\frac{{1}}{{{c:g}}}\\,({b:g}) = {r['varianza de x₁ dado x₂']:.3f}",
            f"(x-\\mu)^{{T}}\\,\\Sigma^{{-1}}\\,(x-\\mu) = {r['distancia de Mahalanobis al cuadrado']:.3f}"]


_P0 = {"s11": 0.3, "s12": -1.0, "s22": 5.0, "x2": -1.0, "x1": 0.6, "vista": 0.0}


def _v_ejemplo():
    """El ejemplo 6.6: p(x₁|x₂ = −1) = N(0,6, 0,1) y p(x₁) = N(0, 0,3)."""
    r = _resultados(_P0)
    ok = abs(r["media de x₁ dado x₂"] - 0.6) < 1e-12 and abs(r["varianza de x₁ dado x₂"] - 0.1) < 1e-12
    return ok and r["varianza marginal de x₁"] == 0.3, f"media {r['media de x₁ dado x₂']:.3f} y varianza {r['varianza de x₁ dado x₂']:.3f}, como (6.70) y (6.71)"


def _v_corte():
    """La condicional sale también de cortar la densidad conjunta y renormalizar, sin la fórmula."""
    peor = 0.0
    for s12, x2 in ((-1.0, -1.0), (0.7, 4.0), (1.1, 0.0)):
        S = _sigma(dict(_P0, s12=s12))
        g = np.linspace(-8, 8, 8001)
        f = densidad(g, x2, _MU, S)
        h = g[1] - g[0]
        f = f / (f.sum() * h)
        m = float((g * f).sum() * h)
        v = float(((g - m) ** 2 * f).sum() * h)
        mc, vc = condicional(_MU, S, [0], [1], x2)
        peor = max(peor, abs(m - mc[0]), abs(v - vc[0, 0]))
    return peor < 1e-9, f"media y varianza del corte renormalizado, en tres casos (error máximo {peor:.1e})"


def _v_chi2():
    """(x − μ)ᵀΣ⁻¹(x − μ) de vectores μ + LZ sigue la χ²: proporción bajo cinco cuantiles, en 2 y en 3 dimensiones."""
    g, n, peor = np.random.default_rng(182), 60000, 0.0
    S3 = np.array([[2.0, 0.8, -0.5], [0.8, 1.5, 0.3], [-0.5, 0.3, 1.0]])
    for mu, S in ((_MU, _sigma(_P0)), (np.zeros(3), S3)):
        k = len(mu)
        x = mu[:, None] + np.linalg.cholesky(S) @ g.standard_normal((k, n))
        d = x - mu[:, None]
        q = np.sum(d * (np.linalg.inv(S) @ d), axis=0)
        for pr in (0.1, 0.5, 0.9, 0.95, 0.99):
            f = float(np.mean(q <= D.cuantil_chi2(pr, k)))
            peor = max(peor, abs(f - pr) / math.sqrt(pr * (1 - pr) / n))
    return peor < 4, f"60 000 vectores en 2 y 3 dimensiones: la proporción bajo cada cuantil de la χ² se aparta como mucho {peor:.1f} errores estándar"


def _v_condicional_muestra():
    """Entre 400 000 pares simulados, los de x₂ ≈ −1 tienen media 0,6 y varianza 0,1."""
    g, n = np.random.default_rng(66), 400000
    x = _MU[:, None] + np.linalg.cholesky(_sigma(_P0)) @ g.standard_normal((2, n))
    c = x[0][np.abs(x[1] + 1) < 0.05]
    ee = math.sqrt(0.1 / len(c))
    return abs(c.mean() - 0.6) < 4 * ee + 0.001 and abs(c.var() - 0.1) < 4 * 0.1 * math.sqrt(2 / len(c)), \
        f"{len(c)} pares con |x₂ + 1| < 0,05: media {c.mean():.3f} y varianza {c.var():.3f}"


def _v_lineal():
    """Una combinación aᵀx tiene media aᵀμ y varianza aᵀΣa; al tipificar con Σ^{−1/2} quedan covarianza I y la misma distancia."""
    S = _sigma(_P0)
    w, V = np.linalg.eigh(S)
    R = V @ np.diag(w ** -0.5) @ V.T
    x = np.array([-0.4, 3.0])
    z = R @ (x - _MU)
    ok = np.allclose(R @ S @ R.T, np.eye(2), atol=1e-12) and abs(z @ z - mahalanobis2(x, _MU, S)) < 1e-12
    u, v = np.linspace(-6, 6, 801), np.linspace(-20, 24, 1601)
    g1, g2 = np.meshgrid(u, v, indexing="ij")
    f = densidad(g1, g2, _MU, S) * (u[1] - u[0]) * (v[1] - v[0])
    a = np.array([2.0, 0.5])
    m = float(((a[0] * g1 + a[1] * g2) * f).sum())
    s2 = float(((a[0] * g1 + a[1] * g2 - m) ** 2 * f).sum())
    return ok and abs(m - a @ _MU) < 1e-9 and abs(s2 - a @ S @ a) < 1e-9, \
        f"tipificar deja la covarianza identidad; 2x₁ + 0,5x₂ tiene media {m:.3f} y varianza {s2:.3f} (aᵀΣa = {a @ S @ a:.3f})"


MODELO = Modelo(
    id="e182", nivel=16, nombre="Normal multivariante y distancia de Mahalanobis",
    xlabel="$x_1$", ylabel="$x_2$ (o densidad)",
    parametros=[
        Parametro("s11", _P0["s11"], 0.3, 1.0, 0.05, "Varianza de x₁ (Σ₁₁)", grupo="covarianzas", unidad="", definicion="primer elemento de la diagonal de la matriz de covarianzas"),
        Parametro("s12", _P0["s12"], -1.1, 1.1, 0.1, "Covarianza (Σ₁₂)", grupo="covarianzas", unidad="", definicion="covarianza de x₁ y x₂"),
        Parametro("s22", _P0["s22"], 4.5, 8.0, 0.5, "Varianza de x₂ (Σ₂₂)", grupo="covarianzas", unidad="", definicion="segundo elemento de la diagonal de la matriz de covarianzas"),
        Parametro("x2", _P0["x2"], -4, 8, 0.5, "Valor conocido de x₂", grupo="punto", unidad="", definicion="valor en que se corta la densidad conjunta"),
        Parametro("x1", _P0["x1"], -1.5, 1.5, 0.1, "Valor de x₁ del punto", grupo="punto", unidad="", definicion="con x₂, el punto del que se mide la distancia a la media"),
        Parametro("vista", _P0["vista"], 0, 1, 1, "Gráfico (0 nivel, 1 densidades)", grupo="gráfico", unidad="",
                  definicion="con 0, las curvas de nivel de la conjunta; con 1, las densidades marginal y condicional de x₁"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si dos variables son conjuntamente normales y se observa una, ¿qué se sabe de la otra? ¿Y cuándo un par de valores es raro?",
        contexto="La normal de varias variables queda fija con un vector de medias y una matriz de covarianzas. Sus marginales y condicionales son normales también y tienen fórmula, "
                 "y por eso aparece en la regresión, el filtro de Kalman o los procesos gaussianos.",
        autores="Exposición de Deisenroth, Faisal y Ong (2020), sección 6.5, y de Wasserman (2003), sección 2.10.",
        supuestos=["El vector (x₁, x₂) es normal con media (0, 2).", "La matriz de covarianzas es simétrica y definida positiva."],
        variables=[("μ, Σ", "media y matriz de covarianzas — exógenas"), ("x₂", "valor observado — exógeno"), ("p(x₁), p(x₁|x₂)", "marginal y condicional — endógenas"),
                   ("(x − μ)ᵀΣ⁻¹(x − μ)", "distancia de Mahalanobis al cuadrado — endógena")],
        ecuaciones=[
            Ecuacion("p(x\\,|\\,\\mu,\\Sigma) = (2\\pi)^{-D/2}\\,|\\Sigma|^{-1/2}\\,\\exp\\left(-\\frac{1}{2}\\,(x-\\mu)^{T}\\,\\Sigma^{-1}\\,(x-\\mu)\\right)",
                     "densidad de la normal multivariante", "el exponente mide lo lejos que está x de la media; el determinante, lo extendida que está la masa",
                     Fuente(9797, "198", 204, "The multivariate Gaussian distribution is fully characterized by a mean", "densidad"), "(6.63)", relacion="literal"),
            Ecuacion("\\mu_{x|y} = \\mu_x + \\Sigma_{xy}\\,\\Sigma_{yy}^{-1}\\,(y - \\mu_y)", "media condicional", "la media de x se corrige según lo que y se aparta de la suya",
                     Fuente(9797, "199", 205, "The conditional distribution p(x | y) is also Gaussian", "media condicional"), "(6.66)", relacion="literal"),
            Ecuacion("\\Sigma_{x|y} = \\Sigma_{xx} - \\Sigma_{xy}\\,\\Sigma_{yy}^{-1}\\,\\Sigma_{yx}", "covarianza condicional", "observar y reduce la dispersión de x, y lo mismo sea cual sea y",
                     Fuente(9797, "199", 205, "The conditional distribution p(x | y) is also Gaussian", "covarianza condicional"), "(6.67)", relacion="literal"),
            Ecuacion("p(x) = \\int p(x,y)\\,dy = N(x\\,|\\,\\mu_x,\\, \\Sigma_{xx})", "marginal", "se integra la variable que no interesa: quedan su media y su varianza",
                     Fuente(9797, "199", 205, "is itself Gaussian and computed by applying the sum rule", "marginal"), "(6.68)", relacion="literal"),
            Ecuacion("V = (X-\\mu)^{T}\\,\\Sigma^{-1}\\,(X-\\mu) \\sim \\chi^2_k", "distancia de Mahalanobis al cuadrado", "es la suma de k normales estándar al cuadrado: dice cuán raro es un vector",
                     Fuente(250, "40", 56, "Suppose we partition a random Normal vector X as", "ley χ²"), "2.44 Theorem", relacion="literal")],
        derivacion=["\\log p(x) = -\\frac{1}{2}\\,(x-\\mu)^{T}\\,\\Sigma^{-1}\\,(x-\\mu) + \\text{constante}",
                    "p(x) = \\text{constante} \\quad \\Leftrightarrow \\quad (x-\\mu)^{T}\\,\\Sigma^{-1}\\,(x-\\mu) = \\text{constante}",
                    "Z = \\Sigma^{-1/2}\\,(X-\\mu) \\sim N(0, I) \\quad \\Rightarrow \\quad (X-\\mu)^{T}\\,\\Sigma^{-1}\\,(X-\\mu) = \\sum_{j=1}^{k} Z_j^2 \\sim \\chi^2_k",
                    "k = 2 \\quad \\Rightarrow \\quad P(V > v) = e^{-v/2}"],
        intuicion="Cada curva de nivel reúne los puntos igual de raros. Como las elipses están inclinadas, un punto puede quedar cerca de la media a simple vista y, sin embargo, ser raro: "
                  "es el que va contra la correlación. Cortar la colina en un valor de x₂ deja una campana para x₁, más estrecha que la marginal.",
        equilibrio="Con covarianza cero la condicional coincide con la marginal: observar x₂ no enseña nada de x₁. La varianza condicional no depende del valor observado.",
        limitaciones=["Que cada variable sea normal por separado no asegura que el vector lo sea.", "Con datos, la media y la covarianza se estiman y los atípicos las arrastran.",
                      "Fuera de la normal, la distancia de Mahalanobis no sigue la χ²."],
        evolucion="El caso tipificado, con las marginales, está en e57. Los ejes de las elipses son las componentes principales (e183); con dos normales de la misma covarianza se "
                  "clasifica en e189.",
        fuentes=[Fuente(9797, "200", 206, "Consider the bivariate Gaussian distribution (illustrated in Figure", "el ejemplo"),
                 Fuente(3490, "27", 10, "distancia cuadrática generalizada", "distancia de Mahalanobis"),
                 Fuente(3490, "22", 8, "no garantiza la normalidad conjunta", "límite"),
                 Fuente(250, "40", 56, "where Z1 , . . . , Zk", "tipificar")],
        graficos=[FuenteGrafica("reproduce", Fuente(9797, "200", 206, "Consider the bivariate Gaussian distribution (illustrated in Figure", "curvas de nivel"),
                                "Figure 6.9", "x₁ en el horizontal y x₂ en el vertical",
                                "el panel (a): las curvas de nivel y la recta del valor observado de x₂; se añade el punto cuya distancia a la media se calcula"),
                  FuenteGrafica("reproduce", Fuente(9797, "200", 206, "We can compute the parameters of the univariate Gaussian, conditioned", "marginal y condicional"),
                                "Figure 6.9", "x₁ en el horizontal y densidad en el vertical", "los paneles (b) y (c) en los mismos ejes: la marginal y la condicional de x₁")],
    ),
    escenarios=[
        Escenario("marginal_condicional", "marginal y condicional de x₁", {"vista": 1.0},
                  "Saber que x₂ vale −1, por debajo de su media, sube la media de x₁ de 0 a 0,6 y reduce su varianza de 0,3 a 0,1.",
                  cadena=["se observa x₂", "x₂ por debajo de su media", "covarianza negativa: ↑ media de x₁", "↓ varianza de x₁"],
                  fuente=Fuente(9797, "200", 206, "We can compute the parameters of the univariate Gaussian, conditioned", "condicional")),
        Escenario("sin_covarianza", "covarianza cero", {"s12": 0.0},
                  "Los ejes de las elipses quedan paralelos a los del gráfico y observar x₂ no cambia nada: la condicional es la marginal, N(0, 0,3).",
                  cadena=["Σ₁₂ = 0", "la corrección de la media se anula", "condicional = marginal", "las variables son independientes"],
                  fuente=Fuente(3490, "30", 11, "son independientes si", "independencia")),
        Escenario("contra_la_correlacion", "un punto contra la correlación", {"x1": -0.6},
                  "El punto (−0,6, −1) está a la misma distancia de la vertical de la media que (0,6, −1), pero su Mahalanobis al cuadrado pasa de 1,8 a 16,2: es rarísimo.",
                  cadena=["x₁ y x₂ bajos a la vez", "la covarianza es negativa", "↑ distancia de Mahalanobis", "↓ probabilidad de quedar más lejos"],
                  fuente=Fuente(3490, "27", 10, "distancia cuadrática generalizada", "distancia de Mahalanobis")),
    ],
    verificaciones=[
        Verificacion("el ejemplo 6.6 de Deisenroth, Faisal y Ong", _v_ejemplo),
        Verificacion("la condicional por corte de la conjunta", _v_corte),
        Verificacion("la distancia de Mahalanobis sigue la χ²", _v_chi2),
        Verificacion("la condicional en una muestra simulada", _v_condicional_muestra),
        Verificacion("tipificar y combinar linealmente", _v_lineal),
    ],
)

"""simuladores/econometria/modelos/nivel_07/r55_eleccion_multinomial.py — elección entre varias alternativas, sin orden y con orden (sección VII).

Tres alternativas (0, 1, 2) y un regresor x. Sin orden, logit multinomial (Cameron y Trivedi, 15.11), con la 0 de base:
  p_j = exp(V_j)/Σ_l exp(V_l),   V_0 = 0,   V_1 = c + β·x,   V_2 = −μ + β2·x
Con orden, probit ordenado (Greene, 18.3.1), con un índice z = c + β·x y los cortes 0 y μ:
  P0 = Φ(−z),   P1 = Φ(μ − z) − Φ(−z),   P2 = 1 − Φ(μ − z)
Los valores iniciales son los de la elección de modo de pesca (tabla 15.2): bote propio (0), chárter (1) y playa (2), con el ingreso en miles
de dólares por mes. `copias` repite la alternativa 1 (el bus rojo y el bus azul).
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_XMAX = 20.0
_PHI = np.frompyfunc(_mc.cdf_normal, 1, 1)


def _mnl(V):
    """Probabilidades del logit multinomial; V: alternativas en la primera dimensión."""
    V = np.asarray(V, float)
    e = np.exp(V - V.max(axis=0))
    return e / e.sum(axis=0)


def _ordenado(z, cortes):
    """Probabilidades del probit ordenado con cortes crecientes."""
    z = np.asarray(z, float)
    F = [np.zeros_like(z)] + [np.asarray(_PHI(c - z), float) for c in cortes] + [np.ones_like(z)]
    return np.array([b - a for a, b in zip(F[:-1], F[1:])])


def _prob(p, x):
    """(P0, P1, P2) en x; P1 suma las copias de la alternativa 1."""
    x = np.asarray(x, float)
    z = p["c"] + p["beta"] * x
    if int(round(p["orden"])) == 2:
        return _ordenado(z, (0.0, p["mu"]))
    m = int(round(p["copias"]))
    return _mnl([np.zeros_like(z), z + math.log(m), p["beta2"] * x - p["mu"]])


def _efectos(p, x):
    """Efectos marginales de x: (15.19) sin orden; con orden, las derivadas de Greene."""
    P = _prob(p, x)
    if int(round(p["orden"])) == 2:
        z = p["c"] + p["beta"] * x
        f0, f1 = float(_mc.normal(-z)), float(_mc.normal(p["mu"] - z))
        return np.array([-f0, f0 - f1, f1]) * p["beta"]
    b = np.array([0.0, p["beta"], p["beta2"]])
    return P * (b - float(P @ b))


def _resultados(p):
    x = p["x0"]
    P, d = _prob(p, x), _efectos(p, x)
    m = int(round(p["copias"]))
    una = float(P[1]) / (m if int(round(p["orden"])) == 1 else 1)
    return {"probabilidad de la alternativa 0": float(P[0]), "probabilidad de la alternativa 1": float(P[1]),
            "probabilidad de la alternativa 2": float(P[2]), "efecto de x en P0": float(d[0]), "efecto de x en P1": float(d[1]),
            "efecto de x en P2": float(d[2]), "P(una sola de las 1)/P0": una / max(float(P[0]), 1e-12)}


def _curvas(p):
    x = np.linspace(0, _XMAX, 161)
    P = _prob(p, x)
    r = _resultados(p)
    modo = "con orden (probit ordenado)" if int(round(p["orden"])) == 2 else f"sin orden (logit), {int(round(p['copias']))} alternativa(s) 1"
    return {"lineas": {"$P_0$": (x, P[0], config.AZUL2), "$P_1$": (x, P[1], config.VERDE), "$P_2$": (x, P[2], config.ROJO)},
            "puntos": [(p["x0"], float(v), "") for v in _prob(p, p["x0"])],
            "anotacion": (f"{modo}\n"
                          f"x = {p['x0']:.1f}: $P_0$ = {r['probabilidad de la alternativa 0']:.2f}, $P_1$ = {r['probabilidad de la alternativa 1']:.2f},"
                          f" $P_2$ = {r['probabilidad de la alternativa 2']:.2f}\n"
                          f"efectos de x: {r['efecto de x en P0']:+.3f}, {r['efecto de x en P1']:+.3f}, {r['efecto de x en P2']:+.3f}")}


def _ecuaciones_calibradas(p):
    P = _prob(p, p["x0"])
    if int(round(p["orden"])) == 2:
        z = p["c"] + p["beta"] * p["x0"]
        return [f"z = {p['c']:.3f} {p['beta']:+.3f}\\,x = {z:.3f}, \\quad cortes: \\; 0, \\; {p['mu']:.2f}",
                f"P_0 = \\Phi({-z:.3f}) = {P[0]:.3f}, \\quad P_2 = 1 - \\Phi({p['mu'] - z:.3f}) = {P[2]:.3f}",
                f"P_1 = 1 - {P[0]:.3f} - {P[2]:.3f} = {P[1]:.3f}"]
    return [f"\\ln(p_1/p_0) = {p['c']:.3f} {p['beta']:+.3f}\\,x \\quad (cada \\; alternativa \\; 1)",
            f"\\ln(p_2/p_0) = {-p['mu']:.3f} {p['beta2']:+.3f}\\,x",
            f"x = {p['x0']:.1f}: \\quad P_0 = {P[0]:.3f}, \\; P_1 = {P[1]:.3f}, \\; P_2 = {P[2]:.3f}"]


_P0 = {"orden": 1.0, "c": 0.602, "beta": -0.124, "mu": 0.739, "beta2": -0.092, "copias": 1.0, "x0": 4.1}


def _v_pesca():
    """Modo de pesca (tablas 15.1 y 15.2): con el ingreso medio, probabilidades ≈ muestrales y efectos 0,000; −0,021; 0,033 y −0,012 (p. 494)."""
    a, b = np.array([0.0, 0.814, 0.739, 1.341]), np.array([0.0, -0.143, 0.092, -0.032])
    P = _mnl(a + b * 4.099)
    d = P * (b - P @ b)
    e1 = np.abs(P - [0.113, 0.151, 0.354, 0.382]).max()
    e2 = np.abs(d - [0.000, -0.021, 0.033, -0.012]).max()
    atajo = 100 * 0.113 * (1 - 0.113) * (-0.021)
    return e1 < 0.008 and e2 < 1e-3 and abs(atajo + 0.21) < 5e-3, \
        "P = " + ", ".join(f"{v:.3f}" for v in P) + "; efectos = " + ", ".join(f"{v:+.3f}" for v in d) + f"; atajo del precio {atajo:.3f} (−0,21)"


def _v_base():
    """Los valores iniciales son los de la obra con otra alternativa de base, y quitar el muelle no cambia los cocientes (IIA)."""
    a, b = np.array([0.0, 0.814, 0.739, 1.341]), np.array([0.0, -0.143, 0.092, -0.032])
    peor = 0.0
    for x in (0.5, 4.1, 12.0):
        P4, P3 = _mnl(a + b * x), _prob(_P0, x)
        peor = max(peor, abs(P4[3] / P4[2] - P3[1] / P3[0]), abs(P4[0] / P4[2] - P3[2] / P3[0]))
    return peor < 1e-9, f"cocientes con cuatro y con tres alternativas: diferencia máxima {peor:.1e}"


def _v_ordenado_publicado():
    """Asignación de puestos en la Marina (Greene, ejemplo 18.3): probabilidades, efectos del puntaje y cambio de estado civil (tabla 18.11)."""
    P = _ordenado(0.8479, (0.0, 0.8479 + 0.9421))
    q = dict(_P0, orden=2.0, c=0.8479, beta=0.039, mu=0.8479 + 0.9421)
    d = _efectos(q, 0.0)
    A, B = _ordenado(0.8863, (0.0, 0.8863 + 0.9037)), _ordenado(0.4063, (0.0, 0.4063 + 1.3837))
    e = max(np.abs(P - [0.198, 0.628, 0.174]).max(), np.abs(A - [0.187, 0.629, 0.184]).max(), np.abs(B - [0.342, 0.574, 0.084]).max())
    f = np.abs(d - [-0.01084, 0.0009, 0.00995]).max()
    return e < 1.2e-3 and f < 1.5e-4, "P = " + ", ".join(f"{v:.3f}" for v in P) + "; efectos = " + ", ".join(f"{v:+.5f}" for v in d)


def _v_utilidad_aleatoria():
    """Elegir la mayor utilidad con errores de valor extremo da el logit; el índice latente normal con cortes da el probit ordenado."""
    R, rng = 400_000, np.random.default_rng(551)
    p = dict(_P0, copias=2.0)
    z, v2 = p["c"] + p["beta"] * 6, p["beta2"] * 6 - p["mu"]
    U = np.array([0.0, z, z, v2])[:, None] - np.log(rng.standard_exponential((4, R)))
    j = np.argmax(U, axis=0)
    fr = np.array([np.mean(j == 0), np.mean((j == 1) | (j == 2)), np.mean(j == 3)])
    q = dict(_P0, orden=2.0, c=-0.5, beta=0.2, mu=1.2)
    y = -0.5 + 0.2 * 6 + rng.standard_normal(R)
    fo = np.array([np.mean(y <= 0), np.mean((y > 0) & (y <= 1.2)), np.mean(y > 1.2)])
    zs = [abs(a - b) / _mc.ee_prop(b, R) for a, b in zip(np.append(fr, fo), np.append(_prob(p, 6.0), _prob(q, 6.0)))]
    return max(zs) < 4, f"mayor |z| de seis frecuencias: {max(zs):.2f}"


def _v_derivadas():
    """Efectos marginales contra diferencias centrales; suman cero."""
    peor = suma = 0.0
    for q in (_P0, dict(_P0, copias=3.0, beta2=0.3), dict(_P0, orden=2.0, mu=1.5, beta=0.4)):
        for x in (1.0, 5.0, 12.0):
            d = _efectos(q, x)
            peor = max(peor, float(np.abs(d - (_prob(q, x + 1e-5) - _prob(q, x - 1e-5)) / 2e-5).max()))
            suma = max(suma, abs(float(d.sum())))
    return peor < 1e-8 and suma < 1e-12, f"error máximo {peor:.1e}; suma máxima {suma:.1e}"


_F_MNL = Fuente(726, "500", 524, "When instead the regressors do not vary over alternatives, the multinomial logit", "el logit multinomial")
_F_ORD = Fuente(955, "788", 830, "For all the probabilities to be positive, we must have", "las probabilidades del probit ordenado")

MODELO = Modelo(
    id="r55", nivel=7, nombre="Elegir entre varias alternativas, sin orden y con orden",
    xlabel="Regresor $x$", ylabel="Probabilidad de elegir",
    parametros=[
        Parametro("orden", _P0["orden"], 1, 2, 1, "Modelo: 1 sin orden, 2 con orden", grupo="modelo", unidad="1 o 2",
                  definicion="1: logit multinomial; 2: probit ordenado con los cortes 0 y μ"),
        Parametro("c", _P0["c"], -3, 3, 0.001, "Constante c", grupo="coeficientes", unidad="utilidad",
                  definicion="atractivo de la alternativa 1 frente a la 0 cuando x = 0; con orden, el nivel del índice"),
        Parametro("beta", _P0["beta"], -0.5, 0.5, 0.001, "Coeficiente β", grupo="coeficientes", unidad="utilidad por unidad de x",
                  definicion="cuánto cambia con x la utilidad de la 1 frente a la 0; con orden, la pendiente del índice"),
        Parametro("mu", _P0["mu"], 0.1, 4.0, 0.001, "Umbral μ", grupo="coeficientes", unidad="utilidad",
                  definicion="sin orden, lo que le falta a la 2 para igualar a la 0 cuando x = 0; con orden, el corte entre la 1 y la 2"),
        Parametro("beta2", _P0["beta2"], -0.5, 0.5, 0.001, "Coeficiente de la alternativa 2, β₂", grupo="coeficientes", unidad="utilidad por unidad de x",
                  definicion="cuánto cambia con x la utilidad de la 2 frente a la 0 (solo sin orden)"),
        Parametro("copias", _P0["copias"], 1, 4, 1, "Copias de la alternativa 1", grupo="alternativas", unidad="alternativas",
                  definicion="alternativas idénticas a la 1 que se ofrecen a la vez (solo sin orden)"),
        Parametro("x0", _P0["x0"], 0, 20, 0.1, "Valor de x que se evalúa", grupo="alternativas", unidad="unidades de x",
                  definicion="dónde se leen las probabilidades y los efectos (en la base, ingreso en miles de dólares por mes)"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Cuando se elige entre varias cosas, ¿qué dice y qué no dice un coeficiente, y qué cambia si las alternativas tienen un orden natural?",
        contexto="Luce (1959) supuso que el cociente entre dos probabilidades no depende de las demás alternativas. McFadden lo derivó de la "
                 "utilidad aleatoria y lo aplicó al transporte. Para respuestas ordenadas, Zavoina y McElvey (1975) propusieron el probit ordenado.",
        autores="Luce (1959); McFadden (1974); Zavoina y McElvey (1975); exposición de Cameron y Trivedi, y de Greene.",
        supuestos=["Sin orden: errores de valor extremo independientes entre alternativas.", "Con orden: un solo índice latente con error normal estándar.",
                   "Un regresor que no cambia entre alternativas.", "Coeficientes dados: no se estiman aquí."],
        variables=[("P_0, P_1, P_2", "probabilidades de elección — endógenas"), ("c, \\beta, \\mu, \\beta_2", "coeficientes — exógenos"), ("x, copias", "regresor y conjunto de elección — exógenos")],
        ecuaciones=[
            Ecuacion("p_{ij} = \\frac{e^{x_i'\\beta_j}}{\\sum_{l=1}^m e^{x_i'\\beta_l}}", "logit multinomial", "cada alternativa pesa por la exponencial de su utilidad; una hace de base", _F_MNL, "(15.11)",
                     relacion="literal"),
            Ecuacion("\\frac{\\partial p_{ij}}{\\partial x_i} = p_{ij}(\\beta_j - \\bar\\beta_i), \\quad \\bar\\beta_i = \\sum_l p_{il}\\beta_l", "efecto de x sin orden",
                     "sube la probabilidad de la que tiene un coeficiente mayor que el promedio, aunque sea negativo",
                     Fuente(726, "502", 526, "sign of the response is not necessarily given by the sign of"), "(15.19)", relacion="literal"),
            Ecuacion("Pr[y_i = j|y_i = j \\; o \\; k] = \\frac{e^{x_i'(\\beta_j-\\beta_k)}}{1 + e^{x_i'(\\beta_j-\\beta_k)}}", "independencia de las alternativas irrelevantes",
                     "entre dos alternativas, las demás no cuentan", Fuente(726, "502", 526, "which is a logit model with coeﬃcient"), "(15.20)", relacion="literal"),
            Ecuacion("U_j = V_j + \\varepsilon_j, \\quad Pr[y = j] = Pr[U_j \\geq U_k, \\; k \\ne j]", "utilidad aleatoria", "se elige lo que da más utilidad; parte de ella no se observa",
                     Fuente(726, "504", 528, "The chosen alternative is that with the highest utility, so that"), "(15.22)", relacion="literal", notacion="(15.22) y (15.23) juntas"),
            Ecuacion("P_0 = \\Phi(-x'\\beta), \\quad P_1 = \\Phi(\\mu - x'\\beta) - \\Phi(-x'\\beta), \\quad P_2 = 1 - \\Phi(\\mu - x'\\beta)", "probit ordenado",
                     "un índice que cruza umbrales", _F_ORD, "s. n.", relacion="literal", notacion="μ₁ → μ; J = 2"),
            Ecuacion("\\frac{\\partial P_0}{\\partial x} = -\\phi(x'\\beta)\\beta, \\quad \\frac{\\partial P_1}{\\partial x} = [\\phi(-x'\\beta) - \\phi(\\mu - x'\\beta)]\\beta, \\quad \\frac{\\partial P_2}{\\partial x} = \\phi(\\mu - x'\\beta)\\beta",
                     "efecto de x con orden", "los extremos tienen signo claro; el medio, no", Fuente(955, "789", 831, "For the three probabilities, the partial effects of changes in the regressors are"), "s. n.", relacion="literal"),
        ],
        derivacion=["\\frac{p_j}{p_0} = e^{V_j} \\Rightarrow \\ln\\frac{p_1}{p_0} = c + \\beta x, \\quad \\ln\\frac{p_2}{p_0} = -\\mu + \\beta_2x",
                    "m \\; copias: \\quad p_0 = \\frac{1}{1 + m\\,e^{V_1} + e^{V_2}}, \\quad \\frac{p_1}{p_0} = e^{V_1} \\; no \\; cambia",
                    "y^* = x'\\beta + \\varepsilon, \\; y = 0 \\; si \\; y^* \\leq 0, \\; 1 \\; si \\; 0 < y^* \\leq \\mu, \\; 2 \\; si \\; \\mu < y^*",
                    "P_0 + P_1 + P_2 = 1 \\Rightarrow \\sum_j\\frac{\\partial P_j}{\\partial x} = 0"],
        intuicion="Sin orden, un coeficiente dice si una alternativa gana terreno frente a la de base, no si su probabilidad sube: puede perder ante "
                  "todas las demás. Con orden, al subir el índice la masa se corre de izquierda a derecha: el primer escalón pierde, el último gana "
                  "y el del medio recibe y entrega.",
        equilibrio="Las tres curvas suman uno en cada x. Con orden, el escalón del medio sube hasta que el índice está a mitad de los cortes y después baja.",
        limitaciones=["El logit multinomial trata dos buses iguales de distinto color como alternativas diferentes.",
                      "El probit ordenado impone el mismo coeficiente en todos los cortes.", "Con orden, β₂ y las copias no intervienen.",
                      "Se muestran tres de los cuatro modos de pesca de la obra; por la independencia de alternativas, los cocientes son los publicados.",
                      "Los modelos con errores correlacionados (logit anidado, probit multinomial) no están simulados."],
        evolucion="Generaliza el logit y el probit de r20 a más de dos alternativas; con errores correlacionados haría falta otro modelo.",
        fuentes=[_F_MNL, _F_ORD, Fuente(726, "493", 517, "Fishing Mode Multinomial Choice: Logit Estimates", "los coeficientes del modo de pesca"),
                 Fuente(955, "790", 832, "Note that the marginal effects sum to zero", "el ejemplo numérico del probit ordenado")],
        graficos=[FuenteGrafica("deriva", _F_MNL, "(15.11)", "el regresor en el horizontal y la probabilidad de elegir cada alternativa en el vertical",
                                "las tres probabilidades del logit multinomial (15.11) como función del regresor o, con orden, las tres del probit ordenado de Greene; "
                                "los puntos son el valor que se evalúa", busqueda=[726, 955, 1203, 669])],
    ),
    escenarios=[
        Escenario("bus_azul", "se ofrece otra alternativa idéntica a la 1 (bus rojo y bus azul)", {"copias": 2.0},
                  "El modelo mantiene el cociente entre cada alternativa 1 y la 0, así que las dos juntas se llevan mucho más: les quita usuarios también a la 0 y a la 2. "
                  "Lo razonable sería que se repartieran los que ya tenía la 1.",
                  cadena=["alternativa clonada", "cada cociente queda igual", "↑P₁ conjunta", "↓P₀ y ↓P₂ en la misma proporción"],
                  fuente=Fuente(726, "503", 527, "introduction of a blue bus, which is the same as a red bus in every")),
        Escenario("coeficiente_positivo", "la 1 y la 2 tienen coeficientes positivos (0,1 y 0,3)", {"beta": 0.1, "beta2": 0.3, "x0": 12.0},
                  "El coeficiente de la 1 es positivo y su probabilidad baja con x: gana frente a la 0, pero pierde frente a la 2, que sube más.",
                  cadena=["β > 0 y β₂ > β", "promedio de coeficientes mayor que β", "efecto de x en P₁ negativo"],
                  fuente=Fuente(726, "494", 518, "a positive regression parameter does not mean that an increase in the regressor")),
        Escenario("con_orden", "tres niveles ordenados, con cortes 0 y 1,79 y pendiente 0,19 (índice 0,85 en x = 12,1)",
                  {"orden": 2.0, "c": -1.451, "beta": 0.19, "mu": 1.79, "x0": 12.1},
                  "Es la asignación de puestos de Greene según los años de estudio: en el promedio, 20 %, 63 % y 17 %. Al subir x baja P₀, sube P₂ y la del medio casi no cambia.",
                  cadena=["↑x", "↑ índice", "masa hacia la derecha", "↓P₀, ↑P₂, P₁ ambigua"],
                  fuente=Fuente(955, "790", 832, "estimated an ordered probit model for the job assignments of")),
        Escenario("medio_que_baja", "los mismos niveles, evaluados en x = 18", {"orden": 2.0, "c": -1.451, "beta": 0.19, "mu": 1.79, "x0": 18.0},
                  "Con el índice ya alto, el escalón del medio entrega más de lo que recibe: su probabilidad baja aunque β sea positivo.",
                  cadena=["índice alto", "densidad mayor en el corte μ que en el 0", "efecto de x en P₁ negativo"],
                  fuente=Fuente(955, "789", 831, "to the middle cell is ambiguous. It depends on the two densities")),
    ],
    verificaciones=[
        Verificacion("modo de pesca publicado", _v_pesca),
        Verificacion("cambio de base e IIA", _v_base),
        Verificacion("probit ordenado publicado", _v_ordenado_publicado),
        Verificacion("utilidad aleatoria e índice latente simulados", _v_utilidad_aleatoria),
        Verificacion("efectos marginales por diferencias", _v_derivadas),
    ],
)

"""simuladores/econometria/modelos/nivel_14/r39_regresion_bayesiana.py — regresión bayesiana: previa, posterior y contracción (sección XIV).

Regresión con un regresor y previa conjugada Normal-Gamma (Koop, capítulo 2): β, h ~ NG(β̲, V̲, s̲⁻², ν̲). La posterior es
  V̄ = 1/(V̲⁻¹ + Σx²)     β̄ = V̄(V̲⁻¹β̲ + β̂Σx²)     ν̄ = ν̲ + N     ν̄s̄² = ν̲s̲² + νs² + (β̂ − β̲)²/(V̲ + 1/Σx²)
y la marginal de β es t(β̄, s̄²V̄, ν̄): un promedio de la previa y de MCO, con pesos según su precisión. Los datos son los del ejemplo de
Koop (N = 50), resumidos en β̂, s² y Σx², que se despejan de sus tablas 2.1 y 2.2.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_S2, _X2 = 50 / 49 / 1.07, 17.4 / 50      # s² de MCO y Σx²/N, despejados de las tablas 2.1 y 2.2 de Koop
_REF = 2.0                                # valor verdadero de β con que Koop generó los datos


def _datos(p):
    """(β̂, ν, s², Σx²) de la muestra."""
    N = int(round(p["N"]))
    return p["b"], N - 1, _S2, _X2 * N


def _posterior(p, informativa=True):
    """(β̄, V̄, s̄², ν̄): con la previa informativa, (2.9)-(2.12); sin información, (2.19)-(2.22)."""
    b, v, s2, x2 = _datos(p)
    if not informativa:
        return b, 1 / x2, v * s2 / (v + 1), v + 1
    V = 1 / (1 / p["V"] + x2)
    m = V * (p["b0"] / p["V"] + b * x2)
    nu = p["nu0"] + v + 1
    return m, V, (p["nu0"] * p["s20"] + v * s2 + (b - p["b0"]) ** 2 / (p["V"] + 1 / x2)) / nu, nu


def _t_dens(x, m, esc2, nu):
    k = math.exp(math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2)) / math.sqrt(nu * math.pi * esc2)
    return k * (1 + (x - m) ** 2 / (nu * esc2)) ** (-(nu + 1) / 2)


def _desv(esc2, nu):
    """Desviación estándar de una t(·, esc2, ν); con ν ≤ 2 no existe y se da la escala."""
    return math.sqrt(esc2 * nu / (nu - 2)) if nu > 2 else math.sqrt(esc2)


def _resultados(p):
    m, V, s2, nu = _posterior(p)
    b, V1, s21, nu1 = _posterior(p, False)
    c = _mc.t_critico(nu) * math.sqrt(s2 * V)
    return {"media posterior de β": m, "desviación posterior de β": _desv(s2 * V, nu), "media sin previa (MCO)": b,
            "desviación sin previa": _desv(s21 * V1, nu1), "peso de los datos en la media": V * _datos(p)[3],
            "intervalo del 95 %, límite inferior": m - c, "intervalo del 95 %, límite superior": m + c,
            "media posterior de la precisión h": 1 / s2, "probabilidad de β > 2": 1 - _mc.cdf_t((_REF - m) / math.sqrt(s2 * V), nu)}


def _curvas(p):
    m, V, s2, nu = _posterior(p)
    b, V1, s21, nu1 = _posterior(p, False)
    e0 = p["s20"] * p["V"]
    ancho = 4 * math.sqrt(max(s2 * V, s21 * V1))
    lo, hi = min(m, b) - ancho, max(m, b) + ancho
    lo, hi = min(lo, max(p["b0"] - 2 * math.sqrt(e0), lo - 1.0)), max(hi, min(p["b0"] + 2 * math.sqrt(e0), hi + 1.0))
    x = np.linspace(lo, hi, 301)
    return {"lineas": {"previa": (x, _t_dens(x, p["b0"], e0, p["nu0"]), config.DORADO), "posterior": (x, _t_dens(x, m, s2 * V, nu), config.AZUL2),
                       "verosimilitud (previa no informativa)": (x, _t_dens(x, b, s21 * V1, nu1), config.ROJO)},
            "puntos": [(m, 0.0, f"$\\bar{{\\beta}}$ = {m:.2f}")],
            "anotacion": (f"previa {p['b0']:.2f};  MCO {b:.2f};  posterior {m:.2f}\n"
                          f"peso de los datos: {100 * V * _datos(p)[3]:.0f} %\n"
                          f"desviación: MCO {_desv(s21 * V1, nu1):.2f}, posterior {_desv(s2 * V, nu):.2f}")}


def _ecuaciones_calibradas(p):
    m, V, s2, nu = _posterior(p)
    b, v, s, x2 = _datos(p)
    return [f"\\bar V = \\frac{{1}}{{1/{p['V']:.2f} + {x2:.2f}}} = {V:.5f}",
            f"\\bar\\beta = {V:.5f}\\,({1 / p['V']:.2f} \\times {p['b0']:.2f} + {b:.2f} \\times {x2:.2f}) = {m:.4f}",
            f"\\bar\\nu = {p['nu0']:.0f} + {v + 1}, \\quad \\bar s^2 = {s2:.4f}",
            f"\\beta|y \\sim t({m:.3f},\\, {s2 * V:.5f},\\, {nu:.0f})"]


_P0 = {"b0": 1.5, "V": 0.25, "nu0": 10.0, "s20": 1.0, "N": 50.0, "b": 2.06}


def _v_tablas():
    """Koop, tablas 2.1 y 2.2: las diez cifras (con dos decimales) de β y de h, con tres números despejados de ellas."""
    m, V, s2, nu = _posterior(_P0)
    b, V1, s21, nu1 = _posterior(_P0, False)
    calc = [_desv(0.25, 10), b, _desv(s21 * V1, nu1), m, _desv(s2 * V, nu), math.sqrt(2 / 10), 1 / s21, math.sqrt(2 / nu1) / s21, 1 / s2, math.sqrt(2 / nu) / s2]
    pub = [0.56, 2.06, 0.24, 1.96, 0.22, 0.45, 1.07, 0.21, 1.04, 0.19]
    return max(abs(a - c) for a, c in zip(calc, pub)) < 0.0055, "calculado/publicado: " + ", ".join(f"{a:.3f}/{c:.2f}" for a, c in zip(calc, pub))


def _v_cuadratura():
    """La marginal t de (2.13), contra verosimilitud por previa integrada en una malla de (β, h)."""
    p = dict(_P0, b0=0.8, V=0.1, nu0=6.0, s20=1.6, N=20.0)
    b, v, s2d, x2 = _datos(p)
    be, h = np.linspace(-0.5, 4.0, 901), np.linspace(1e-4, 4.5, 1500)
    B, H = np.meshgrid(be, h, indexing="ij")
    lp = (10.0 * np.log(H) - H / 2 * (v * s2d + (B - b) ** 2 * x2)                                      # N/2 = 10
          + 0.5 * np.log(H) - H / (2 * p["V"]) * (B - p["b0"]) ** 2 + (p["nu0"] / 2 - 1) * np.log(H) - H * p["nu0"] * p["s20"] / 2)
    f = np.exp(lp - lp.max()).sum(axis=1)
    f = f / (f.sum() * (be[1] - be[0]))
    m, V, s2, nu = _posterior(p)
    return float(np.abs(f - _t_dens(be, m, s2 * V, nu)).max()) < 2e-3, f"mayor diferencia de densidad {np.abs(f - _t_dens(be, m, s2 * V, nu)).max():.1e} (máximo de la densidad {f.max():.2f})"


def _v_promedio():
    """β̄ es el promedio de β̲ y β̂ con pesos V̲⁻¹ y Σx², y la precisión posterior, la suma de las dos."""
    peor = 0.0
    for V in (0.02, 0.25, 4.0):
        for N in (10.0, 50.0, 400.0):
            p = dict(_P0, V=V, N=N)
            m, Vb, *_ = _posterior(p)
            x2 = _datos(p)[3]
            peor = max(peor, abs(m - (p["b0"] / V + p["b"] * x2) / (1 / V + x2)), abs(1 / Vb - 1 / V - x2))
    return peor < 1e-9, f"error máximo {peor:.1e} en nueve combinaciones"


def _v_limites():
    """Previa vaga → MCO; previa firme → β̲; muchos datos → β̂ con cualquier previa."""
    a = _posterior(dict(_P0, V=1e6, nu0=1e-6))
    b = _posterior(dict(_P0, V=1e-6))
    c = _posterior(dict(_P0, N=5e6, b0=-5.0))
    d = _posterior(_P0, False)
    return abs(a[0] - d[0]) < 1e-5 and abs(a[2] - d[2]) < 1e-4 and abs(b[0] - 1.5) < 1e-4 and abs(c[0] - 2.06) < 1e-4, \
        f"vaga {a[0]:.4f} (MCO {d[0]:.4f}); firme {b[0]:.4f}; N enorme {c[0]:.4f}"


def _v_muestreo():
    """Sorteo exacto de la Normal-Gamma (h de una gama; β dado h, normal): media, desviación y P(β > 2) de la t."""
    m, V, s2, nu = _posterior(_P0)
    rng = np.random.default_rng(391)
    R = 200000
    h = rng.gamma(nu / 2, 2 / (nu * s2), R)
    be = m + np.sqrt(V / h) * rng.standard_normal(R)
    pr = _resultados(_P0)["probabilidad de β > 2"]
    ee = _desv(s2 * V, nu) / math.sqrt(R)
    return abs(be.mean() - m) < 4 * ee and abs(be.std() / _desv(s2 * V, nu) - 1) < 4 / math.sqrt(2 * R) + 1e-3 and abs(np.mean(be > 2) - pr) < 4 * _mc.ee_prop(pr, R) \
        and abs(h.mean() - 1 / s2) < 4 * h.std() / math.sqrt(R), f"media {be.mean():.4f} ({m:.4f}); desviación {be.std():.4f} ({_desv(s2 * V, nu):.4f}); P(β > 2) {np.mean(be > 2):.4f} ({pr:.4f})"


_F21 = Fuente(535, "29", 43, "Marginal Prior and Posteriors for", "la figura de previa, posterior y verosimilitud")

MODELO = Modelo(
    id="r39", nivel=14, nombre="Regresión bayesiana: cuánto pesa lo que ya se creía",
    xlabel="Coeficiente ($\\beta$)", ylabel="Densidad de probabilidad",
    parametros=[
        Parametro("b0", _P0["b0"], -1, 4, 0.1, "Media de la previa", grupo="previa", unidad="u. de y", definicion="lo que se creía de β antes de ver los datos"),
        Parametro("V", _P0["V"], 0.01, 5, 0.01, "Varianza de la previa V", grupo="previa", unidad="en unidades de la varianza del error",
                  definicion="cuánta duda había: con un valor alto la previa pesa poco"),
        Parametro("nu0", _P0["nu0"], 1, 100, 1, "Muestra ficticia de la previa ν", grupo="previa", unidad="observaciones",
                  definicion="grados de libertad de la previa: a cuántas observaciones equivale lo que se creía de la varianza"),
        Parametro("s20", _P0["s20"], 0.25, 4, 0.05, "Varianza del error según la previa", grupo="previa", unidad="u. de y²", definicion="lo que se creía de la varianza del error"),
        Parametro("N", _P0["N"], 5, 500, 5, "Observaciones N", grupo="datos", unidad="observaciones", definicion="tamaño de la muestra, con la misma dispersión de x y la misma s²"),
        Parametro("b", _P0["b"], 0, 4, 0.02, "Estimación de MCO", grupo="datos", unidad="u. de y", definicion="lo que dicen los datos por sí solos"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si antes de ver los datos ya se tenía una idea del coeficiente, ¿cómo se combina con lo que dicen los datos, y quién "
                 "manda al final?",
        contexto="La econometría bayesiana trata al coeficiente como incierto y actualiza lo que se cree con la regla de Bayes. Con la previa "
                 "conjugada, que Zellner difundió en econometría (1971), todo sale en fórmulas, sin simular.",
        autores="Zellner (1971); exposición y ejemplo de Koop.",
        supuestos=["Regresión con un regresor y sin constante; errores normales independientes de precisión h.",
                   "Previa Normal-Gamma: conjugada, así la posterior es de la misma familia.", "El regresor es exógeno."],
        variables=[("\\bar\\beta, \\bar V, \\bar s^2, \\bar\\nu", "parámetros de la posterior — endógenos"), ("\\beta_0, V_0, s_0^2, \\nu_0", "previa — la elige quien analiza"),
                   ("\\hat\\beta, s^2, \\sum x^2, N", "resumen de los datos")],
        ecuaciones=[
            Ecuacion("\\beta, h \\sim NG(\\beta_0, V_0, s_0^{-2}, \\nu_0)", "previa Normal-Gamma", "lo que se cree de la pendiente y de la precisión del error",
                     Fuente(535, "19", 33, "The researcher would then choose particular values of the so-called prior"), "(2.7)", relacion="literal", notacion="barra inferior (previa) → subíndice 0"),
            Ecuacion("\\bar V = \\frac{1}{V_0^{-1} + \\sum x_i^2}", "precisión posterior", "suma de la precisión de la previa y la de los datos",
                     Fuente(535, "19", 33, "Formally, we have a posterior of the form"), "(2.9)", relacion="literal", notacion="barra inferior (previa) → subíndice 0"),
            Ecuacion("\\bar\\beta = \\bar V(V_0^{-1}\\beta_0 + \\hat\\beta\\sum x_i^2)", "media posterior", "un promedio de la previa y de MCO",
                     Fuente(535, "19", 33, "Formally, we have a posterior of the form"), "(2.10)", relacion="literal", notacion="barra inferior (previa) → subíndice 0"),
            Ecuacion("\\bar\\nu\\bar s^2 = \\nu_0s_0^2 + \\nu s^2 + \\frac{(\\hat\\beta - \\beta_0)^2}{V_0 + 1/\\sum x_i^2}, \\quad \\bar\\nu = \\nu_0 + N", "suma de cuadrados posterior",
                     "la de la previa, la de MCO y lo que chocan la previa y los datos",
                     Fuente(535, "19", 33, "is defined implicitly through"), "(2.12)", relacion="literal", notacion="barra inferior (previa) → subíndice 0"),
            Ecuacion("\\beta|y \\sim t(\\bar\\beta, \\bar s^2\\bar V, \\bar\\nu)", "marginal posterior de β", "la densidad que se dibuja",
                     Fuente(535, "20", 34, "marginal posterior distribution for"), "(2.13)", relacion="literal"),
        ],
        derivacion=["p(\\beta, h|y) \\propto p(y|\\beta, h)\\,p(\\beta, h)",
                    "\\sum(y_i - \\beta x_i)^2 = \\nu s^2 + (\\beta - \\hat\\beta)^2\\sum x_i^2",
                    "\\frac{(\\beta-\\beta_0)^2}{V_0} + (\\beta-\\hat\\beta)^2\\sum x_i^2 = \\frac{(\\beta-\\bar\\beta)^2}{\\bar V} + \\frac{(\\hat\\beta-\\beta_0)^2}{V_0 + 1/\\sum x_i^2}",
                    "\\nu_0 = 0, \\; V_0^{-1} = 0: \\quad \\bar V = \\frac{1}{\\sum x_i^2}, \\; \\bar\\beta = \\hat\\beta, \\; \\bar\\nu = N, \\; \\bar\\nu\\bar s^2 = \\nu s^2"],
        intuicion="La previa funciona como una muestra imaginaria que se suma a la real. Si la idea previa era vaga, es una muestra de casi "
                  "nada y mandan los datos; si era firme, hacen falta muchos datos para mover la opinión. La posterior queda en medio y, "
                  "si no chocan, es más precisa que cualquiera de las dos, porque suma información.",
        equilibrio="La media posterior está siempre entre la previa y MCO. Al crecer N, la previa deja de importar.",
        limitaciones=["Otra previa da otra posterior: conviene mostrar la sensibilidad.",
                      "La previa conjugada hace que la duda sobre β se mida en unidades de la varianza del error.",
                      "Si la previa y los datos chocan, la fórmula promedia igual: solo lo delata la suma de cuadrados.",
                      "β̂, s² y Σx² se despejan de las tablas de la obra, que no imprime los datos; cambiar N mantiene s² y la dispersión de x (ilustrativo)."],
        evolucion="Con previa no informativa es MCO (r01) e inferencia t (r05). Contraer hacia una previa es lo que hace la regresión ridge; con "
                  "muchas ecuaciones, la previa de Minnesota (r40).",
        fuentes=[_F21, Fuente(535, "28", 42, "values of the explanatory variable", "los datos y la previa del ejemplo"),
                 Fuente(535, "21", 35, "posterior precision is an average of prior precision", "cómo se combinan")],
        graficos=[FuenteGrafica("reproduce", _F21, "Figure 2.1", "β en el horizontal y densidad de probabilidad en el vertical",
                                "la previa, la posterior y la verosimilitud (posterior con previa no informativa), las tres t de (2.13)")],
    ),
    escenarios=[
        Escenario("previa_vaga", "casi no se sabía nada (V = 5; ν = 1)", {"V": 5.0, "nu0": 1.0},
                  "La posterior y la verosimilitud casi coinciden: el resultado es prácticamente el de MCO.",
                  cadena=["↑V, ↓ν", "↓ precisión de la previa", "peso de los datos → 100 %", "posterior ≈ MCO"],
                  fuente=Fuente(535, "22", 36, "will ensure that prior information plays little role in the posterior formula")),
        Escenario("previa_firme", "se estaba muy seguro (V = 0,02)", {"V": 0.02},
                  "Los datos pesan solo una cuarta parte: la media posterior queda cerca de 1,64, entre la previa y MCO pero más cerca de la previa.",
                  cadena=["↓V", "↑ precisión de la previa", "↓ peso de los datos", "β̄ cerca de la previa"],
                  fuente=Fuente(535, "20", 34, "The latter of these reflects the confidence in the")),
        Escenario("mas_datos", "la muestra pasa de 50 a 500", {"N": 500.0},
                  "La misma previa apenas se nota: los datos pesan el 98 % y la posterior se estrecha alrededor de MCO.",
                  cadena=["↑N", "↑Σx²", "↑ peso de los datos", "posterior ≈ MCO, más estrecha"],
                  fuente=Fuente(535, "21", 35, "simply be the sample size, a reasonable measure for the amount of information")),
        Escenario("conflicto", "la previa contradice a los datos (media −1)", {"b0": -1.0},
                  "La media posterior se mueve hacia la previa y aumenta la varianza estimada: el choque entre las dos fuentes entra como un error más.",
                  cadena=["previa lejos de β̂", "β̄ se desplaza", "(β̂ − β̲)² grande", "↑s̄²"],
                  fuente=Fuente(535, "21", 35, "and a term which measures the conflict")),
    ],
    verificaciones=[
        Verificacion("tablas 2.1 y 2.2 de Koop", _v_tablas),
        Verificacion("marginal t contra integración numérica", _v_cuadratura),
        Verificacion("media posterior = promedio por precisiones", _v_promedio),
        Verificacion("límites: previa vaga, firme y muchos datos", _v_limites),
        Verificacion("sorteo exacto de la Normal-Gamma", _v_muestreo),
    ],
)

"""simuladores/estadistica/modelos/nivel_14/e163_beta_binomial.py — priori, verosimilitud y posteriori (sección XIV).

Beta-binomial (Greenberg, figura 2.2; Gelman et al., sección 2.4):
  priori Beta(α₀, β₀) × verosimilitud θ^y (1−θ)^{n−y}  ∝  posteriori Beta(α₀ + y, β₀ + n − y)
  media posterior = media ponderada de la media a priori y de y/n, con pesos α₀ + β₀ y n
Reúne los temas e161 (enfoque bayesiano), e162 (priori × verosimilitud), e163, e164 (normal-normal) y e165 (gamma-Poisson) en las
verificaciones, e166 (prioris no informativas), e167 (intervalos de credibilidad) y e168 (predictiva) del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

# Tabla 5.1 de Gelman et al.: ratas con tumor y total, en los 70 experimentos anteriores.
_RATAS = ("0/20 0/20 0/20 0/20 0/20 0/20 0/20 0/19 0/19 0/19 0/19 0/18 0/18 0/17 1/20 1/20 1/20 1/20 1/19 1/19 1/18 1/18 2/25 2/24 2/23 "
          "2/20 2/20 2/20 2/20 2/20 2/20 1/10 5/49 2/19 5/46 3/27 2/17 7/49 7/47 3/20 3/20 2/13 9/48 10/50 4/20 4/20 4/20 4/20 4/20 4/20 "
          "4/20 10/48 4/19 4/19 4/19 5/22 11/46 12/49 5/20 5/20 6/23 5/19 6/22 6/20 6/20 6/20 16/52 15/47 15/46 9/24")


def pdf_beta(x, a, b):
    ln = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    return np.exp(ln + (a - 1) * np.log(x) + (b - 1) * np.log1p(-x))


def _leer(p):
    n = int(round(p["n"]))
    return p["a0"], p["b0"], n, min(int(round(p["y"])), n), p["cred"] / 100


def _resultados(p):
    a0, b0, n, y, c = _leer(p)
    a1, b1 = a0 + y, b0 + n - y
    return {"media a priori": a0 / (a0 + b0),
            "proporción observada y/n": y / n,
            "media posterior": a1 / (a1 + b1),
            "peso de la priori en la media": (a0 + b0) / (a0 + b0 + n),
            "desviación posterior": math.sqrt(a1 * b1 / ((a1 + b1) ** 2 * (a1 + b1 + 1))),
            "límite inferior del intervalo posterior": D.cuantil_beta((1 - c) / 2, a1, b1),
            "límite superior del intervalo posterior": D.cuantil_beta((1 + c) / 2, a1, b1),
            "P(éxito en el próximo ensayo | datos)": a1 / (a1 + b1)}


def _curvas(p):
    a0, b0, n, y, c = _leer(p)
    x = np.linspace(0.002, 0.998, 400)
    r = _resultados(p)
    lo, hi = r["límite inferior del intervalo posterior"], r["límite superior del intervalo posterior"]
    return {"lineas": {"priori": (x, pdf_beta(x, a0, b0), config.GRIS),
                       "verosimilitud (área 1)": (x, pdf_beta(x, y + 1, n - y + 1), config.DORADO),
                       "posteriori": (x, pdf_beta(x, a0 + y, b0 + n - y), config.AZUL2),
                       f"intervalo posterior de {p['cred']:.0f}%": (np.array([lo, hi]), np.zeros(2), config.ROJO)},
            "anotacion": (f"posteriori: Beta({a0 + y:g}, {b0 + n - y:g})\n"
                          f"media {r['media posterior']:.3f};  y/n = {y / n:.3f}\n"
                          f"peso de la priori: {r['peso de la priori en la media']:.2f}")}


def _ecuaciones_calibradas(p):
    a0, b0, n, y, c = _leer(p)
    r = _resultados(p)
    w = r["peso de la priori en la media"]
    return [f"\\pi(\\theta|y) \\propto \\theta^{{{y}}}(1-\\theta)^{{{n - y}}}\\;\\theta^{{{a0 - 1:g}}}(1-\\theta)^{{{b0 - 1:g}}}",
            f"\\theta|y \\sim Beta({a0:g} + {y},\\; {b0:g} + {n - y}) = Beta({a0 + y:g},\\; {b0 + n - y:g})",
            f"E(\\theta|y) = {w:.3f} \\times {a0 / (a0 + b0):.3f} + {1 - w:.3f} \\times {y / n:.3f} = {r['media posterior']:.4f}",
            f"P({r['límite inferior del intervalo posterior']:.3f} < \\theta < {r['límite superior del intervalo posterior']:.3f} \\,|\\, y) = {c:.2f}"]


_P0 = {"a0": 5.0, "b0": 5.0, "n": 10.0, "y": 3.0, "cred": 95.0}


def _v_bayes():
    """La regla de Bayes sobre una malla (priori × verosimilitud, normalizada) da la beta conjugada."""
    x = np.linspace(1e-6, 1 - 1e-6, 200001)
    peor = 0.0
    for a0, b0, n, y in ((5, 5, 10, 3), (1.4, 8.6, 14, 4), (2, 2, 50, 15)):
        f = pdf_beta(x, a0, b0) * x ** y * (1 - x) ** (n - y)
        f /= f.sum() * (x[1] - x[0])
        peor = max(peor, float(np.abs(f - pdf_beta(x, a0 + y, b0 + n - y)).max()))
    return peor < 1e-3, f"priori × verosimilitud normalizada frente a Beta(α₀+y, β₀+n−y): diferencia máxima {peor:.1e}"


def _v_placenta():
    """Gelman et al.: 437 niñas en 980 partos con placenta previa, y la sensibilidad de la tabla 2.1."""
    m, lo, hi = 438 / 982, D.cuantil_beta(0.025, 438, 544), D.cuantil_beta(0.975, 438, 544)
    ok = abs(m - 0.446) < 5e-4 and abs(lo - 0.415) < 5e-4 and abs(hi - 0.477) < 5e-4
    filas = []
    for suma, li, ls in ((2, .415, .477), (20, .416, .478), (100, .420, .479), (200, .424, .481)):
        a, b = 0.485 * suma + 437, 0.515 * suma + 543
        u, v = D.cuantil_beta(0.025, a, b), D.cuantil_beta(0.975, a, b)
        filas.append(abs(u - li) < 1e-3 and abs(v - ls) < 1e-3)
    return ok and all(filas), f"priori uniforme: media {m:.3f} e intervalo [{lo:.3f}, {hi:.3f}]; las cuatro filas de la tabla 2.1 con más priori, dentro de 0,001"


def _v_ratas():
    """Bayes empírico: media y desviación de los 70 experimentos → α = 1,4, β = 8,6; posteriori Beta(5,4; 18,6)."""
    v = np.array([int(a) / int(b) for a, b in (q.split("/") for q in _RATAS.split())])
    m, s = float(v.mean()), float(v.std(ddof=1))
    suma = m * (1 - m) / s ** 2 - 1
    a, b = m * suma, (1 - m) * suma
    r = _resultados({"a0": a, "b0": b, "n": 14, "y": 4, "cred": 95})
    ok = len(v) == 70 and abs(m - 0.136) < 5e-4 and abs(s - 0.103) < 5e-4 and abs(a - 1.4) < 0.05 and abs(b - 8.6) < 0.1
    return ok and abs(r["media posterior"] - 0.223) < 6e-4 and abs(r["desviación posterior"] - 0.083) < 5e-4, \
        (f"70 experimentos: media {m:.3f} y desviación {s:.3f} → α = {a:.2f}, β = {b:.2f}; posteriori de 4/14: media "
         f"{r['media posterior']:.3f} y desviación {r['desviación posterior']:.3f}")


def _v_credibilidad():
    """Qué promete un intervalo de 95%: si θ sale de la priori, el 95% de los intervalos lo contiene."""
    g, reps = np.random.default_rng(163), 20000
    th = g.beta(5, 5, reps)
    y = g.binomial(10, th)
    lim = {k: (D.cuantil_beta(0.025, 5 + k, 15 - k), D.cuantil_beta(0.975, 5 + k, 15 - k)) for k in range(11)}
    dentro = float(np.mean([lim[k][0] <= t <= lim[k][1] for t, k in zip(th, y)]))
    m3 = float(th[y == 3].mean())
    return abs(dentro - 0.95) < 4 * math.sqrt(0.0475 / reps) and abs(m3 - 0.4) < 4 * math.sqrt(0.4 * 0.6 / 21 / np.sum(y == 3)), \
        f"simulados 20 000 θ y sus datos: cubre {100 * dentro:.1f}%; entre los que dieron y = 3, la media de θ es {m3:.3f} (posterior: 0,400)"


def _v_gamma_poisson():
    """Mortalidad por asma: Gamma(3, 5) con 3 muertes y exposición 2 → Gamma(6, 7); con 30 y 20 → Gamma(33, 25)."""
    q1, q2 = 1 - D.cdf_gamma(1.0, 6, 1 / 7), 1 - D.cdf_gamma(1.0, 33, 1 / 25)
    x = np.linspace(1e-6, 6, 300001)
    f = x ** 2 * np.exp(-5 * x) * x ** 3 * np.exp(-2 * x)
    m = float((x * f).sum() / f.sum())
    return abs(m - 0.86) < 5e-3 and abs(q1 - 0.30) < 5e-3 and abs(q2 - 0.93) < 5e-3, \
        f"media {m:.2f} (0,86); P(θ > 1) = {q1:.2f} con un año y {q2:.2f} con diez (0,30 y 0,93)"


def _v_normal_normal():
    """Normal-normal: la precisión posterior es la suma de precisiones, por la regla de Bayes en una malla."""
    x = np.linspace(-20, 30, 200001)
    f = D.normal(x, 2.0, 3.0) * D.normal(7.0, x, 1.5)
    f /= f.sum()
    m = float((x * f).sum())
    v = float(((x - m) ** 2 * f).sum())
    prec = 1 / 9 + 1 / 2.25
    return abs(v - 1 / prec) < 1e-8 and abs(m - (2 / 9 + 7 / 2.25) / prec) < 1e-8, f"media posterior {m:.4f} y varianza {v:.4f} = 1/(1/τ₀² + 1/σ²)"


MODELO = Modelo(
    id="e163", nivel=14, nombre="Inferencia bayesiana: el beta-binomial",
    xlabel="$\\theta$", ylabel="Densidad",
    parametros=[
        Parametro("a0", _P0["a0"], 0.5, 60, 0.1, "α₀ de la priori", grupo="priori", unidad="éxitos", definicion="éxitos que equivalen a la información previa"),
        Parametro("b0", _P0["b0"], 0.5, 60, 0.1, "β₀ de la priori", grupo="priori", unidad="fracasos", definicion="fracasos que equivalen a la información previa"),
        Parametro("n", _P0["n"], 1, 100, 1, "Número de ensayos n", grupo="datos", unidad="ensayos", definicion="ensayos observados"),
        Parametro("y", _P0["y"], 0, 100, 1, "Éxitos observados y", grupo="datos", unidad="éxitos", definicion="éxitos entre los n ensayos (si se pide más que n, se toma n)"),
        Parametro("cred", _P0["cred"], 50, 99, 1, "Probabilidad del intervalo posterior", grupo="resumen", unidad="%",
                  definicion="probabilidad posterior que encierra el intervalo central"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si antes de ver los datos ya se sabe algo de una proporción, ¿cómo se combina ese saber con los datos y quién pesa más?",
        contexto="En el enfoque bayesiano la incertidumbre sobre un parámetro se expresa con una distribución. Los datos no la sustituyen: la actualizan, multiplicando la "
                 "priori por la verosimilitud.",
        autores="Bayes y Laplace plantearon el problema con una priori uniforme. Exposición de Greenberg (2007) y de Gelman et al. (2013).",
        supuestos=["n ensayos independientes con la misma probabilidad θ.", "La información previa se puede describir con una beta.",
                   "La priori se fija antes de mirar los datos."],
        variables=[("θ", "probabilidad de éxito — parámetro"), ("α₀, β₀", "priori — exógenas"), ("y, n", "datos — exógenas"),
                   ("α₁, β₁", "posteriori — endógenas")],
        ecuaciones=[
            Ecuacion("\\pi(\\theta|y) \\propto f(y|\\theta)\\,\\pi(\\theta)", "regla de Bayes", "posteriori proporcional a verosimilitud por priori",
                     Fuente(776, "14", 29, "the posterior distribution is proportional to the likelihood function times the", "regla de Bayes"), "(2.3)", relacion="literal"),
            Ecuacion("p(y_1,\\dots,y_n|\\theta) = \\theta^{\\sum y_i}(1-\\theta)^{n-\\sum y_i}", "verosimilitud", "los ensayos entran solo por el número de éxitos",
                     Fuente(776, "15", 30, "For n independent tosses of a coin, we", "verosimilitud"), "(2.4)", relacion="literal", notacion="Σyᵢ se escribe y en el resto de la ficha"),
            Ecuacion("\\pi(\\theta) \\propto \\theta^{\\alpha_0-1}(1-\\theta)^{\\beta_0-1}", "priori beta", "α₀ y β₀ cuentan como éxitos y fracasos de un experimento previo",
                     Fuente(776, "15", 30, "A common choice is the beta distribution", "priori"), "s. n.", relacion="literal",
                     notacion="α → α₀, β → β₀; se omite la constante Γ(α+β)/[Γ(α)Γ(β)], que no depende de θ"),
            Ecuacion("\\alpha_1 = \\alpha_0 + y, \\qquad \\beta_1 = \\beta_0 + n - y", "posteriori conjugada", "otra beta: se suman los éxitos y los fracasos",
                     Fuente(776, "16", 31, "is in the form of a beta distribution with parameters", "posteriori"), "s. n.", relacion="literal", notacion="Σyᵢ → y"),
            Ecuacion("E(\\theta|y) = \\frac{\\alpha_0+\\beta_0}{\\alpha_0+\\beta_0+n}\\,\\frac{\\alpha_0}{\\alpha_0+\\beta_0} + \\frac{n}{\\alpha_0+\\beta_0+n}\\,\\bar y", "media posterior",
                     "media ponderada de lo que se creía y de lo que se ve",
                     Fuente(776, "17", 32, "as a weighted average of the", "media posterior"), "(2.5)", relacion="literal"),
            Ecuacion("\\Pr(\\tilde y = 1|y) = \\int_0^1 \\theta\\,p(\\theta|y)\\,d\\theta = E(\\theta|y)", "predictiva del próximo ensayo", "con la priori uniforme es la ley de sucesión de Laplace, (y+1)/(n+2)",
                     Fuente(492, "32", 47, "be more interested in the outcome of one new trial", "predictiva"), "(2.6)", relacion="literal")],
        derivacion=["\\pi(\\theta|y) \\propto \\theta^{y}(1-\\theta)^{n-y}\\;\\theta^{\\alpha_0-1}(1-\\theta)^{\\beta_0-1}",
                    "\\pi(\\theta|y) \\propto \\theta^{\\alpha_0+y-1}(1-\\theta)^{\\beta_0+n-y-1} \\quad \\Rightarrow \\quad \\theta|y \\sim Beta(\\alpha_0+y,\\, \\beta_0+n-y)",
                    "E(\\theta|y) = \\frac{\\alpha_0+y}{\\alpha_0+\\beta_0+n}",
                    "n \\to \\infty \\quad \\Rightarrow \\quad E(\\theta|y) \\to \\bar y"],
        intuicion="La priori vale lo que α₀ + β₀ ensayos que no se hicieron. Si los datos son pocos frente a eso, la posteriori se queda cerca de la priori; si son muchos, la "
                  "priori deja de importar y la posteriori se pega a la verosimilitud.",
        equilibrio="La media posterior está siempre entre la media a priori y la proporción observada.",
        limitaciones=["Una beta no recoge cualquier creencia: si la priori es de otra forma hay que calcular la posteriori por simulación (e170).",
                      "El resultado depende de la priori, y con pocos datos mucho: conviene mostrar cuánto cambia.",
                      "Estimar la priori con los propios datos (Bayes empírico) los usa dos veces."],
        evolucion="La verosimilitud sola es e153; comparar hipótesis con estas integrales es el factor de Bayes (e169); cuando no hay conjugación, la cadena de Markov (e170).",
        fuentes=[Fuente(776, "16", 31, "This is an example of a conjugate prior, where the posterior distribution", "conjugación"),
                 Fuente(492, "35", 50, "always lies between the sample proportion", "la media posterior, entre las dos"),
                 Fuente(492, "33", 48, "Such interval estimates", "intervalo posterior"),
                 Fuente(492, "37", 52, "the median is 0.446 and the central 95% posterior interval is", "placenta previa"),
                 Fuente(492, "45", 60, "the gamma distribution for θ is conjugate", "gamma-Poisson"),
                 Fuente(492, "40", 55, "the posterior precision equals the prior precision plus the data precision", "normal-normal")],
        graficos=[FuenteGrafica("reproduce", Fuente(776, "18", 33, "Prior, likelihood, and posterior for coin-tossing example", "priori, verosimilitud y posteriori"),
                                "Figure 2.2", "θ en el horizontal y densidad en el vertical",
                                "las tres curvas, con la verosimilitud normalizada a área 1, y el intervalo posterior sobre el eje. El texto de la obra dice α₀ = β₀ = 2, pero la "
                                "priori impresa llega a 2,46 y la posteriori a 3,6, que son las de α₀ = β₀ = 5: se dibuja la figura")],
    ),
    escenarios=[
        Escenario("mas_datos", "la misma proporción con 50 ensayos", {"n": 50.0, "y": 15.0},
                  "La verosimilitud se estrecha y arrastra a la posteriori: la media pasa de 0,40 a 0,33 y el peso de la priori, de 0,50 a 0,17.",
                  cadena=["↑n", "verosimilitud más estrecha", "↓ peso de la priori", "la posteriori se acerca a la verosimilitud"],
                  fuente=Fuente(776, "17", 32, "reflected in the tighter likelihood function, causes the posterior to move further", "más datos")),
        Escenario("uniforme", "priori uniforme (α₀ = β₀ = 1)", {"a0": 1.0, "b0": 1.0},
                  "Sin opinión previa la posteriori es la verosimilitud normalizada; la probabilidad del próximo éxito es la regla de Laplace, 4/12.",
                  cadena=["α₀ = β₀ = 1", "priori plana", "posteriori = verosimilitud", "P(próximo éxito) = (y+1)/(n+2)"],
                  fuente=Fuente(776, "17", 32, "This prior indicates that you are sure that both a head", "priori uniforme")),
        Escenario("priori_fuerte", "muy seguro de que es una moneda justa (30, 30)", {"a0": 30.0, "b0": 30.0},
                  "Diez lanzamientos no mueven una creencia que vale por sesenta: la media posterior es 0,47.",
                  cadena=["↑ α₀ + β₀", "↑ peso de la priori (0,86)", "la posteriori casi no se mueve", "los datos apenas se notan"],
                  fuente=Fuente(776, "15", 30, "it can be highly concentrated, or it can be spread out", "priori concentrada")),
        Escenario("bayes_empirico", "priori estimada con 70 experimentos anteriores", {"a0": 1.4, "b0": 8.6, "n": 14.0, "y": 4.0},
                  "Cuatro ratas con tumor de catorce dan 0,286; con la experiencia de los setenta grupos anteriores la estimación baja a 0,225 (0,223 sin redondear α₀ y β₀).",
                  cadena=["media y desviación de los 70 grupos", "α₀ = 1,4 y β₀ = 8,6", "posteriori Beta(5,4; 18,6)", "la estimación se acerca a la experiencia"],
                  fuente=Fuente(492, "103", 118, "Using the simple estimate of the historical population distribution as a prior distribution", "ratas")),
    ],
    verificaciones=[
        Verificacion("la regla de Bayes en una malla da la beta conjugada", _v_bayes),
        Verificacion("placenta previa y tabla 2.1 de Gelman et al.", _v_placenta),
        Verificacion("Bayes empírico: los 70 experimentos con ratas", _v_ratas),
        Verificacion("el intervalo posterior cubre lo que promete", _v_credibilidad),
        Verificacion("gamma-Poisson: mortalidad por asma", _v_gamma_poisson),
        Verificacion("normal-normal: las precisiones se suman", _v_normal_normal),
    ],
)

"""simuladores/estadistica/modelos/nivel_08/e99_errores_potencia.py — errores I y II, potencia y valor-p (sección VIII).

El aditivo de gasolina de Larsen y Marx: H₀ μ = 25 contra H₁ μ > 25 con σ conocida.
  se rechaza si ȳ ≥ y* = μ₀ + z_α·σ/√n       β = Φ((y* − μ₁)/(σ/√n))       potencia = 1 − β
  bajo H₀ el valor-p es uniforme en (0, 1)
Reúne los temas e99 (errores I y II), e100 (potencia), e101 (nivel y valor-p), e102 (qué no es un valor-p) y e105 (potencia y
tamaño de muestra) del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
from modelos import _figuras as F
import config

_MU0 = 25.0


def _leer(p):
    return p["mu1"], p["sigma"], int(round(p["n"])), p["alfa"] / 100


def _critico(sigma, n, a):
    return _MU0 + D.cuantil_normal(1 - a) * sigma / math.sqrt(n)


def _potencia(mu, sigma, n, a):
    se = sigma / math.sqrt(n)
    return D.cdf_normal((mu - _critico(sigma, n, a)) / se)


def _resultados(p):
    mu1, s, n, a = _leer(p)
    se = s / math.sqrt(n)
    za, zb = D.cuantil_normal(1 - a), D.cuantil_normal(0.8)
    return {"valor crítico y*": _critico(s, n, a),
            "error tipo I, α": a,
            "error tipo II, β": 1 - _potencia(mu1, s, n, a),
            "potencia 1 − β": _potencia(mu1, s, n, a),
            "mediana del valor-p si μ = μ₁": D.cdf_normal(-(mu1 - _MU0) / se),
            "n para potencia de 80%": math.ceil(((za + zb) * s / (mu1 - _MU0)) ** 2 - 1e-9),
            "P(algún rechazo en 20 pruebas con H₀ cierta)": 1 - (1 - a) ** 20}


def _curvas(p):
    mu1, s, n, a = _leer(p)
    se, c = s / math.sqrt(n), _critico(s, n, a)
    x = np.linspace(min(_MU0, mu1) - 4 * se, max(_MU0, mu1) + 4 * se, 300)
    r = _resultados(p)
    alto = float(D.normal(0, 0, se))
    b = np.linspace(x[0], c, 100)
    bx, by = np.concatenate([b, [c]]), np.concatenate([D.normal(b, mu1, se), [0.0]])
    return {"lineas": {"$\\bar Y$ si $H_0$ es cierta": (x, D.normal(x, _MU0, se), config.GRIS),
                       f"$\\bar Y$ si $\\mu$ = {mu1:g}": (x, D.normal(x, mu1, se), config.AZUL2),
                       "contorno de $\\beta$": (bx, by, config.DORADO),
                       "valor crítico": (np.array([c, c]), np.array([0.0, 1.05 * alto]), config.ROJO)},
            "anotacion": (f"se rechaza si $\\bar y \\geq$ {c:.3f}\n"
                          f"α = {a:.3f},  β = {r['error tipo II, β']:.4f}\n"
                          f"potencia = {r['potencia 1 − β']:.2f}")}


def _ecuaciones_calibradas(p):
    mu1, s, n, a = _leer(p)
    c, r = _critico(s, n, a), _resultados(p)
    return [f"y^* = 25 + {D.cuantil_normal(1 - a):.3f}\\,\\frac{{{s:g}}}{{\\sqrt{{{n}}}}} = {c:.3f}",
            f"1 - \\beta = P\\left(Z \\geq \\frac{{{c:.3f} - {mu1:g}}}{{{s:g}/\\sqrt{{{n}}}}}\\right) = {r['potencia 1 − β']:.4f}",
            f"\\text{{valor-p de }} \\bar y = {mu1:g}: \\quad P\\left(Z \\geq \\frac{{{mu1:g} - 25}}{{{s:g}/\\sqrt{{{n}}}}}\\right) = {r['mediana del valor-p si μ = μ₁']:.4f}",
            f"n_{{80\\%}} \\geq \\left(\\frac{{({D.cuantil_normal(1 - a):.3f} + 0.842)\\,({s:g})}}{{{mu1:g} - 25}}\\right)^2 \\Rightarrow {r['n para potencia de 80%']:.0f}"]


_P0 = {"mu1": 25.75, "sigma": 2.4, "n": 30.0, "alfa": 5.0}


def _v_larsen():
    r, q = _resultados(_P0), _resultados(dict(_P0, alfa=10.0))
    ok = abs(r["valor crítico y*"] - 25.718) < 1e-2 and abs(r["error tipo II, β"] - 0.4721) < 3e-3
    ok = ok and abs(q["valor crítico y*"] - 25.561) < 1e-3 and abs(q["potencia 1 − β"] - 0.6664) < 3e-3
    return ok, (f"α = 0,05: y* = {r['valor crítico y*']:.3f} (25,718 con z = 1,64) y β = {r['error tipo II, β']:.4f} (0,4721); "
                f"α = 0,10: y* = {q['valor crítico y*']:.3f} (25,561) y potencia {q['potencia 1 − β']:.4f} (0,6664)")


def _v_simulacion():
    g, reps = np.random.default_rng(99), 100000
    se, c = 2.4 / math.sqrt(30), _critico(2.4, 30, 0.05)
    f0, f1 = float(np.mean(g.normal(25, se, reps) >= c)), float(np.mean(g.normal(25.75, se, reps) >= c))
    q = _potencia(25.75, 2.4, 30, 0.05)
    return abs(f0 - 0.05) < 4 * math.sqrt(0.0475 / reps) and abs(f1 - q) < 4 * math.sqrt(q * (1 - q) / reps), \
        f"100 000 medias simuladas: se rechaza {f0:.4f} si H₀ es cierta (α = 0,05) y {f1:.4f} si μ = 25,75 (potencia {q:.4f})"


def _v_p_uniforme():
    g, reps = np.random.default_rng(100), 20000
    se = 2.4 / math.sqrt(30)
    pv = np.sort(1 - D.cdf_normal((g.normal(25, se, reps) - 25) / se))
    ks = float(max((np.arange(1, reps + 1) / reps - pv).max(), (pv - np.arange(reps) / reps).max()))
    p1 = 1 - D.cdf_normal((g.normal(25.75, se, reps) - 25) / se)
    med = _resultados(_P0)["mediana del valor-p si μ = μ₁"]
    return ks < 1.95 / math.sqrt(reps) and abs(float(np.mean(p1 < med)) - 0.5) < 4 * 0.5 / math.sqrt(reps), \
        f"bajo H₀ el valor-p es uniforme (Kolmogórov {ks:.4f}); con μ = 25,75 su mediana es {med:.4f}"


def _v_no_es_probabilidad_de_h0():
    """Con la mitad de las H₀ ciertas, P(H₀ | valor-p < 0,05) no es 0,05: depende de la potencia."""
    q = _potencia(25.75, 2.4, 30, 0.05)
    post = 0.05 * 0.5 / (0.05 * 0.5 + q * 0.5)
    g, reps = np.random.default_rng(101), 200000
    h0 = g.random(reps) < 0.5
    rech = g.normal(np.where(h0, 25, 25.75), 2.4 / math.sqrt(30)) >= _critico(2.4, 30, 0.05)
    f = float(h0[rech].mean())
    return abs(f - post) < 4 * math.sqrt(post * (1 - post) / rech.sum()) and post > 0.08, \
        f"si la mitad de las H₀ probadas son ciertas, entre los rechazos lo es el {100 * f:.1f}% (Bayes: {100 * post:.1f}%), no el 5%"


def _v_n_potencia():
    n = _resultados(_P0)["n para potencia de 80%"]
    return _potencia(25.75, 2.4, n, 0.05) >= 0.8 > _potencia(25.75, 2.4, n - 1, 0.05) and abs(_potencia(25.0, 2.4, 30, 0.05) - 0.05) < 1e-12, \
        f"con n = {n} la potencia pasa de 80% (y con {n - 1}, no); en μ = μ₀ la potencia es α"


MODELO = Modelo(
    id="e99", nivel=8, nombre="Errores tipo I y II, potencia y valor-p",
    xlabel="Media muestral $\\bar y$", ylabel="Densidad",
    parametros=[
        Parametro("mu1", _P0["mu1"], 25.1, 27, 0.05, "Media verdadera μ₁", grupo="verdad", unidad="millas por galón",
                  definicion="valor de μ bajo la alternativa con el que se calcula el error tipo II"),
        Parametro("alfa", _P0["alfa"], 1, 20, 1, "Nivel de significancia α", grupo="prueba", unidad="%",
                  definicion="probabilidad de rechazar H₀ cuando es cierta: se fija antes"),
        Parametro("n", _P0["n"], 5, 120, 1, "Tamaño de muestra n", grupo="prueba", unidad="datos", definicion="observaciones con que se calcula la media"),
        Parametro("sigma", _P0["sigma"], 1, 5, 0.1, "Desviación σ", grupo="verdad", unidad="millas por galón", definicion="desviación conocida de la población"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Al decidir con datos se puede fallar de dos maneras: ¿cómo se reparten esos errores, qué los reduce y qué dice un valor-p?",
        contexto="Los dos errores nacieron en el control de calidad de los laboratorios Bell, con los nombres de riesgo del productor y riesgo del "
                 "consumidor; Neyman y Pearson los generalizaron en los años treinta en la teoría de las pruebas de hipótesis.",
        autores="Neyman y Pearson (años treinta), según Larsen y Marx (p. 377).",
        supuestos=["Población normal con σ conocida.", "Alternativa unilateral, μ > μ₀.", "Una sola prueba, fijada antes de mirar los datos."],
        variables=[("H₀: μ = 25", "hipótesis nula"), ("μ₁, σ, n, α", "verdad y diseño — exógenas"), ("y*, β, 1−β", "valor crítico, error II y potencia — endógenas")],
        ecuaciones=[
            Ecuacion("\\alpha = P(\\text{rechazar } H_0 \\,|\\, H_0 \\text{ es cierta})", "error tipo I",
                     "rechazar una hipótesis cierta: se fija de antemano",
                     Fuente(542, "367", 378, "the probability of committing a Type I error is 0.05", "error tipo I"), "s. n.", relacion="literal"),
            Ecuacion("\\beta = P(\\text{no rechazar } H_0 \\,|\\, H_1 \\text{ es cierta})", "error tipo II",
                     "no detectar un efecto que existe; la potencia es 1 − β",
                     Fuente(542, "367", 378, "we can fail to reject H0 when H0 is false", "error tipo II"), "s. n.", relacion="literal"),
            Ecuacion("\\bar X > \\frac{\\sigma\\,\\Phi^{-1}(1-\\alpha)}{\\sqrt n}, \\quad \\beta(\\mu) = 1 - \\Phi\\left(\\frac{\\sqrt n\\,(c-\\mu)}{\\sigma}\\right)", "región de rechazo y función de potencia",
                     "la prueba unilateral de una media normal con σ conocida; aquí con μ₀ = 25 en vez de 0",
                     Fuente(250, "151", 167, "This function is increasing in µ", "potencia"), "s. n.", relacion="literal",
                     notacion="µ → μ − μ₀; c → y* − μ₀; β(µ) es la potencia, no el error tipo II"),
            Ecuacion("p\\text{-value} = \\inf\\{\\alpha : T(X^n) \\in R_\\alpha\\}", "valor-p",
                     "el menor nivel al que se rechazaría H₀",
                     Fuente(250, "156", 172, "the p-value is the smallest level at which we can reject", "valor-p"), "10.11 Definition", relacion="literal")],
        derivacion=["P(\\bar Y \\geq y^* \\,|\\, \\mu = \\mu_0) = \\alpha \\quad \\Rightarrow \\quad y^* = \\mu_0 + z_\\alpha\\,\\frac{\\sigma}{\\sqrt n}",
                    "\\beta = P(\\bar Y < y^* \\,|\\, \\mu = \\mu_1) = \\Phi\\left(\\frac{y^* - \\mu_1}{\\sigma/\\sqrt n}\\right)",
                    "\\beta = 0.20 \\quad \\Rightarrow \\quad y^* = \\mu_1 - z_\\beta\\,\\frac{\\sigma}{\\sqrt n}, \\quad z_\\beta = \\Phi^{-1}(0.80)",
                    "\\mu_0 + z_\\alpha\\,\\frac{\\sigma}{\\sqrt n} = \\mu_1 - z_\\beta\\,\\frac{\\sigma}{\\sqrt n} \\quad \\Rightarrow \\quad n = \\left(\\frac{(z_\\alpha + z_\\beta)\\,\\sigma}{\\mu_1 - \\mu_0}\\right)^2"],
        intuicion="Bajar α mueve el valor crítico a la derecha: menos falsas alarmas y más efectos que se escapan. Para un μ₁ dado, lo único que reduce los dos "
                  "errores a la vez es estrechar las curvas: más datos o menos ruido.",
        equilibrio="La potencia crece con μ₁ − μ₀, con n y con α, y baja con σ; en μ₁ = μ₀ vale α. Bajo H₀ el valor-p es uniforme.",
        limitaciones=["El valor-p no es la probabilidad de que H₀ sea cierta.", "Rechazar no dice que el efecto sea grande ni importante.",
                      "Con muchas pruebas, algún rechazo falso es probable: en 20 independientes al 5%, con todas las H₀ ciertas, 64% (tema e103)."],
        evolucion="Es la otra cara del intervalo (e91). Con σ estimada se usa la t (e61); para varias medias, el análisis de varianza (e112).",
        fuentes=[Fuente(542, "377", 388, "The pioneering work was done at the Bell Telephone Laboratories", "el contexto histórico"),
                 Fuente(542, "367", 378, "we can reject H0 when H0 is true and", "los dos errores"),
                 Fuente(250, "157", 173, "The p-value is not the probability that the null hypothesis is true", "qué no es un valor-p"),
                 Fuente(250, "158", 174, "the p-value has a Uniform (0,1) distribution", "el valor-p bajo H₀")],
        graficos=[FuenteGrafica("reproduce", Fuente(542, "371", 382, "shows what happens to 1 − β",
                                           "las dos distribuciones de la media y las áreas α y β"),
                                "Figure 6.4.6", ejes="media muestral ȳ (x) y densidad (y)",
                                como="las densidades de la media bajo H₀ y bajo μ₁, el valor crítico y el contorno del área β")],
    ),
    escenarios=[
        Escenario("alfa_10", "nivel de 10%", {"alfa": 10.0},
                  "El valor crítico baja de 25,72 a 25,56 y la potencia sube de 0,53 a 0,67: se compra potencia con más falsas alarmas.",
                  cadena=["↑α", "↓y*", "↓β (de 0,47 a 0,33)", "↑potencia"],
                  fuente=Fuente(542, "371", 382, "Increasing α decreases β and increases the power", "α = 0,10")),
        Escenario("muestra_mayor", "el doble de datos (n = 60)", {"n": 60.0},
                  "Las dos curvas se estrechan: con el mismo α, la potencia pasa de 0,53 a 0,78.",
                  cadena=["↑n", "σ/√n baja", "las curvas se estrechan y se solapan menos", "↑potencia con el mismo α"],
                  fuente=Fuente(250, "154", 170, "the power is large if the sample size is large", "más datos")),
        Escenario("menos_ruido", "mediciones más precisas (σ = 1,2)", {"sigma": 1.2},
                  "Con la mitad de σ la potencia sube a 0,96: el mismo efecto que multiplicar n por cuatro.",
                  cadena=["↓σ", "curvas más estrechas", "↓y* hacia μ₀", "↑potencia"],
                  fuente=Fuente(542, "373", 384, "reducing σ can be a very effective way of increasing the power of", "σ = 1,2: potencia 0,9625")),
        Escenario("efecto_mayor", "un efecto mayor (μ₁ = 26,5)", {"mu1": 26.5},
                  "Cuanto más lejos está μ₁ de 25, más fácil es detectarlo: potencia 0,96 con los mismos datos.",
                  cadena=["↑μ₁", "curva de H₁ a la derecha", "↓β", "↑potencia"],
                  fuente=Fuente(250, "154", 170, "the power is large if", "lejos de H₀")),
    ],
    verificaciones=[
        Verificacion("las cifras de Larsen y Marx (figura 6.4.6)", _v_larsen),
        Verificacion("α y potencia por simulación", _v_simulacion),
        Verificacion("bajo H₀ el valor-p es uniforme", _v_p_uniforme),
        Verificacion("el valor-p no es P(H₀ | datos)", _v_no_es_probabilidad_de_h0),
        Verificacion("n para 80% de potencia", _v_n_potencia),
    ],
)

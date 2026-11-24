"""simuladores/estadistica/modelos/nivel_13/e153_verosimilitud.py — función de verosimilitud, score e información (sección XIII).

Bernoulli(p) con S éxitos en n ensayos (Wasserman, figura 9.1):
  L(p) = p^S (1−p)^{n−S}     ℓ(p) = S log p + (n−S) log(1−p)     score ℓ'(p) = S/p − (n−S)/(1−p)
  p̂ = S/n     I(p) = 1/[p(1−p)]     se = 1/√(n·I(p̂)) = √(p̂(1−p̂)/n)     la cota de Cramér-Rao es 1/[n·I(p)]
Reúne los temas e90 (momentos), e153, e154 (log-verosimilitud y score), e155 (normal, binomial, Poisson), e156 (información y
cota de Cramér-Rao) y e157 (propiedades asintóticas) del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config


def _leer(p):
    n = int(round(p["n"]))
    return n, int(round(n * p["prop"])), p["p0"]


def _ell(x, n, s):
    return s * np.log(x) + (n - s) * np.log1p(-x)


def _score(x, n, s):
    return s / x - (n - s) / (1 - x)


def _hess(x, n, s):
    return -s / x ** 2 - (n - s) / (1 - x) ** 2


def _resultados(p):
    n, s, p0 = _leer(p)
    ph = s / n
    se = math.sqrt(ph * (1 - ph) / n)
    z = D.cuantil_normal(0.975)
    return {"estimador p̂ = S/n": ph,
            "log-verosimilitud en p̂": float(_ell(ph, n, s)),
            "score en p₀": float(_score(p0, n, s)),
            "hessiano en p̂": float(_hess(ph, n, s)),
            "información de la muestra n·I(p̂)": n / (ph * (1 - ph)),
            "error estándar": se,
            "límite inferior (95%)": ph - z * se,
            "límite superior (95%)": ph + z * se}


def _curvas(p):
    n, s, p0 = _leer(p)
    ph = s / n
    r = _resultados(p)
    info = r["información de la muestra n·I(p̂)"]
    x = np.linspace(0.001, 0.999, 400)
    d = _ell(x, n, s) - _ell(ph, n, s)
    d0 = float(_ell(p0, n, s) - _ell(ph, n, s))
    nota = (f"$\\hat p$ = {s}/{n} = {ph:.2f},  error estándar {r['error estándar']:.3f}\n"
            f"score en $p_0$ = {p0:g}: {r['score en p₀']:.2f}\n"
            f"intervalo de 95%: {r['límite inferior (95%)']:.3f} a {r['límite superior (95%)']:.3f}")
    if p["log"] >= 0.5:
        piso = min(-6.0, 1.15 * d0)
        v = d >= piso
        q = -0.5 * info * (x - ph) ** 2
        w = q >= piso
        pend = r["score en p₀"]
        ancho = min(0.12, 0.6 * max(abs(d0), 1.0) / max(abs(pend), 1e-9))
        t = np.array([max(0.001, p0 - ancho), min(0.999, p0 + ancho)])
        return {"lineas": {"log-verosimilitud": (x[v], d[v], config.AZUL2),
                           "aproximación cuadrática en $\\hat p$": (x[w], q[w], config.DORADO),
                           "pendiente en $p_0$: el score": (t, d0 + pend * (t - p0), config.ROJO)},
                "puntos": [(ph, 0.0, "$\\hat p$")], "anotacion": nota}
    return {"lineas": {"verosimilitud": (x, np.exp(d), config.AZUL2),
                       "forma normal con error estándar $1/\\sqrt{nI}$": (x, np.exp(-0.5 * info * (x - ph) ** 2), config.DORADO),
                       "$p_0$": (np.array([p0, p0]), np.array([0.0, math.exp(d0)]), config.ROJO)},
            "puntos": [(ph, 1.0, "$\\hat p$")], "anotacion": nota}


def _ecuaciones_calibradas(p):
    n, s, p0 = _leer(p)
    r = _resultados(p)
    return [f"\\mathcal{{L}}(p) = p^{{{s}}}\\,(1-p)^{{{n - s}}}, \\qquad \\hat p = \\frac{{{s}}}{{{n}}} = {s / n:.3f}",
            f"\\ell'({p0:g}) = \\frac{{{s}}}{{{p0:g}}} - \\frac{{{n - s}}}{{{1 - p0:g}}} = {r['score en p₀']:.3f}",
            f"n\\,I(\\hat p) = \\frac{{{n}}}{{({s / n:.2f})({1 - s / n:.2f})}} = {r['información de la muestra n·I(p̂)']:.1f}",
            f"\\hat{{se}} = \\frac{{1}}{{\\sqrt{{{r['información de la muestra n·I(p̂)']:.1f}}}}} = {r['error estándar']:.4f}"]


_P0 = {"n": 20.0, "prop": 0.6, "p0": 0.4, "log": 0.0}


def _v_maximo():
    """El máximo de la verosimilitud de la figura 9.1, buscado en una malla fina y por el cero del score."""
    x = np.linspace(0.0001, 0.9999, 99980)
    m = float(x[np.argmax(x ** 12 * (1 - x) ** 8)])
    lo, hi = 0.01, 0.99
    for _ in range(80):
        c = 0.5 * (lo + hi)
        lo, hi = (c, hi) if _score(c, 20, 12) > 0 else (lo, c)
    return abs(m - 0.6) < 2e-5 and abs(lo - 0.6) < 1e-12, f"malla: {m:.4f}; cero del score: {lo:.6f}; S/n = 12/20 = 0,6"


def _v_derivadas():
    """Score y hessiano frente a las diferencias finitas de la log-verosimilitud."""
    h, peor = 1e-5, 0.0
    for x in (0.2, 0.4, 0.6, 0.8):
        d1 = (_ell(x + h, 20, 12) - _ell(x - h, 20, 12)) / (2 * h)
        d2 = (_score(x + h, 20, 12) - _score(x - h, 20, 12)) / (2 * h)
        peor = max(peor, abs(d1 / _score(x, 20, 12) - 1) if abs(d1) > 1e-6 else abs(d1), abs(d2 / _hess(x, 20, 12) - 1))
    return peor < 1e-6, f"diferencias finitas frente a las fórmulas en cuatro puntos: error relativo máximo {peor:.1e}"


def _v_score_medio_cero():
    """E[s] = 0 y Var[s] = I(p), sumando sobre los dos valores de X."""
    peor = 0.0
    for q in (0.1, 0.35, 0.6, 0.9):
        s1, s0 = 1 / q, -1 / (1 - q)
        m = q * s1 + (1 - q) * s0
        v = q * s1 ** 2 + (1 - q) * s0 ** 2 - m ** 2
        peor = max(peor, abs(m), abs(v * q * (1 - q) - 1))
    return peor < 1e-12, f"el score tiene media 0 y varianza 1/[p(1−p)] (error máximo {peor:.1e})"


def _v_cramer_rao():
    """Var(p̂) simulada frente a la cota 1/[n·I(p)] (ejemplo 5.5.1 de Larsen y Marx) y normalidad de (p̂ − p)/se."""
    g, reps, n, q = np.random.default_rng(153), 40000, 200, 0.6
    ph = g.binomial(n, q, reps) / n
    cota = q * (1 - q) / n
    v = float(ph.var())
    dentro = float(np.mean(np.abs(ph - q) <= 1.96 * np.sqrt(ph * (1 - ph) / n)))
    return abs(v / cota - 1) < 4 * math.sqrt(2 / reps) and abs(dentro - 0.95) < 0.02, \
        f"n = 200: Var(p̂) = {v:.6f} frente a la cota {cota:.6f}; el intervalo de 95% cubre {100 * dentro:.1f}%"


def _v_otras_familias():
    """Poisson (λ̂ = media, I = 1/λ) y normal (μ̂ = media, σ̂ = S con divisor n), maximizando en una malla."""
    x = np.random.default_rng(22).poisson(3.4, 60)
    lam = np.linspace(1, 7, 60001)
    ell = x.sum() * np.log(lam) - len(x) * lam
    i = int(np.argmax(ell))
    h = lam[1] - lam[0]
    info = -(ell[i + 200] - 2 * ell[i] + ell[i - 200]) / (200 * h) ** 2
    y = np.random.default_rng(23).normal(10, 2, 50)
    mu, sg = np.meshgrid(np.linspace(9, 11, 401), np.linspace(1.2, 3, 361), indexing="ij")
    ln = -len(y) * np.log(sg) - len(y) * y.var() / (2 * sg ** 2) - len(y) * (y.mean() - mu) ** 2 / (2 * sg ** 2)
    k = np.unravel_index(np.argmax(ln), ln.shape)
    ok = abs(lam[i] - x.mean()) < 1e-3 and abs(info * x.mean() / len(x) - 1) < 1e-3
    return ok and abs(mu[k] - y.mean()) < 0.006 and abs(sg[k] - y.std()) < 0.006, \
        f"Poisson: λ̂ = {lam[i]:.3f} = media; curvatura {info:.2f} = n/λ̂; normal: μ̂ = {mu[k]:.2f}, σ̂ = {sg[k]:.2f} (divisor n: {y.std():.2f})"


def _v_mediana():
    """La media (EMV de la normal) frente a la mediana: eficiencia relativa 2/π = 0,63."""
    g, reps = np.random.default_rng(147), 6000
    m = g.standard_normal((reps, 201))
    e = float(m.mean(axis=1).var() / np.median(m, axis=1).var())
    return abs(e - 2 / math.pi) < 0.05, f"Var(media)/Var(mediana) = {e:.3f} (Wasserman: 0,63)"


MODELO = Modelo(
    id="e153", nivel=13, nombre="Verosimilitud, score e información de Fisher",
    xlabel="$p$", ylabel="Verosimilitud relativa a su máximo",
    parametros=[
        Parametro("n", _P0["n"], 20, 400, 20, "Número de ensayos n", grupo="datos", unidad="ensayos", definicion="observaciones Bernoulli independientes"),
        Parametro("prop", _P0["prop"], 0.05, 0.95, 0.05, "Proporción de éxitos S/n", grupo="datos", unidad="proporción",
                  definicion="éxitos observados entre ensayos: es el estimador de máxima verosimilitud"),
        Parametro("p0", _P0["p0"], 0.05, 0.95, 0.05, "Valor p₀ donde se mira la pendiente", grupo="cálculo", unidad="proporción",
                  definicion="valor del parámetro en que se evalúa el score"),
        Parametro("log", _P0["log"], 0, 1, 1, "Escala logarítmica (0 = no, 1 = sí)", grupo="gráfico", unidad="",
                  definicion="con 0 se dibuja la verosimilitud; con 1, su logaritmo, donde la pendiente es el score"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Con los datos ya vistos, ¿qué valores del parámetro los hacen más o menos verosímiles, y qué dice la forma de esa curva sobre la precisión de la estimación?",
        contexto="La densidad conjunta de los datos se lee al revés: los datos quedan fijos y se mueve el parámetro. El valor que la hace máxima es el estimador, y lo aguda que "
                 "es la cumbre mide cuánta información llevan los datos.",
        autores="Fisher dio nombre a la información; la cota inferior es de Cramér y Rao. Exposición de Wasserman (2003) y de Larsen y Marx (2011).",
        supuestos=["n ensayos Bernoulli(p) independientes.", "El soporte de los datos no depende del parámetro (condición de regularidad).",
                   "La aproximación normal es para muestras grandes y p lejos de 0 y 1."],
        variables=[("S, n", "éxitos y ensayos — datos"), ("p", "parámetro"), ("L, ℓ, s, I", "verosimilitud, log-verosimilitud, score e información — endógenas"),
                   ("p̂, se", "estimador y error estándar — endógenas")],
        ecuaciones=[
            Ecuacion("\\mathcal{L}_n(p) = \\prod_i p^{X_i}(1-p)^{1-X_i} = p^S (1-p)^{n-S}", "función de verosimilitud", "la densidad conjunta de los datos vista como función de p",
                     Fuente(250, "123", 139, "The probability func", "verosimilitud de la Bernoulli"), "9.10 Example", relacion="literal"),
            Ecuacion("\\ell_n(p) = S\\log p + (n-S)\\log(1-p)", "log-verosimilitud", "tiene el máximo en el mismo lugar y es más fácil de derivar",
                     Fuente(250, "123", 139, "maximizing the log-likelihood leads to the same answer as maximizing the", "log-verosimilitud"), "s. n.", relacion="literal"),
            Ecuacion("\\hat p_n = \\frac{S}{n}", "estimador de máxima verosimilitud", "iguala a cero la derivada; coincide con el del método de los momentos",
                     Fuente(250, "123", 139, "set it equal to 0 to find that the mle is", "EMV"), "s. n.", relacion="literal"),
            Ecuacion("\\ell_n'(p) = \\frac{S}{p} - \\frac{n-S}{1-p}", "score de la muestra", "la pendiente de ℓ: positiva si p está por debajo de p̂",
                     Fuente(250, "128", 144, "The score function is defined to be", "score"), "(9.9)", relacion="algebra",
                     pasos="se suma el score de cada dato, X/p − (1−X)/(1−p) (ejemplo 9.20), sobre los n datos: ΣX = S"),
            Ecuacion("I(p) = E_p(-s'(X;p)) = \\frac{1}{p(1-p)}, \\qquad I_n(p) = n\\,I(p)", "información de Fisher", "la curvatura media de la log-verosimilitud: más datos, cumbre más aguda",
                     Fuente(250, "130", 146, "log f (x; p) = x log p + (1 − x) log(1 − p)", "información"), "9.20 Example", relacion="literal"),
            Ecuacion("\\hat{se} = \\sqrt{\\frac{1}{I_n(\\hat p_n)}} = \\sqrt{\\frac{\\hat p_n(1-\\hat p_n)}{n}}", "error estándar", "el inverso de la raíz de la información",
                     Fuente(250, "129", 145, "where the approximate standard error of", "error estándar"), "9.18 Theorem", relacion="algebra",
                     pasos="se sustituye I_n(p̂) = n/[p̂(1−p̂)] del ejemplo 9.20 en la segunda parte del teorema 9.18"),
            Ecuacion("C_n = (\\hat\\theta_n - z_{\\alpha/2}\\,\\hat{se},\\; \\hat\\theta_n + z_{\\alpha/2}\\,\\hat{se})", "intervalo de confianza", "contiene a p con probabilidad cercana a 1 − α si n es grande; aquí, 95%",
                     Fuente(250, "129", 145, "From this fact we can construct an (asymptotic)", "intervalo"), "9.19 Theorem", relacion="literal", notacion="θ → p"),
            Ecuacion("\\log\\frac{\\mathcal{L}(p)}{\\mathcal{L}(\\hat p)} \\approx -\\frac{1}{2}\\,I_n(\\hat p)\\,(p-\\hat p)^2", "aproximación cuadrática", "cerca de p̂ la verosimilitud tiene la forma de una normal",
                     Fuente(250, "128", 144, "a further simplification of", "curvatura"), "(9.11)", relacion="algebra",
                     pasos="desarrollo de segundo orden de ℓ en p̂: ℓ'(p̂) = 0 y −ℓ''(p̂) = S/p̂² + (n−S)/(1−p̂)² = n/[p̂(1−p̂)] = n·I(p̂)"),
            Ecuacion("Var(\\hat\\theta) \\geq \\left\\{-n\\,E\\left[\\frac{\\partial^2 \\ln f(Y;\\theta)}{\\partial\\theta^2}\\right]\\right\\}^{-1}", "cota de Cramér-Rao", "ningún estimador insesgado varía menos que el inverso de la información",
                     Fuente(542, "320", 331, "a theoretical limit below which the variance of any unbiased estimator", "cota de Cramér-Rao"), "5.5.1", relacion="literal")],
        derivacion=["\\ell(p) = S\\log p + (n-S)\\log(1-p)",
                    "\\ell'(p) = \\frac{S}{p} - \\frac{n-S}{1-p} = 0 \\quad \\Rightarrow \\quad S\\,(1-p) = (n-S)\\,p \\quad \\Rightarrow \\quad \\hat p = \\frac{S}{n}",
                    "-\\ell''(p) = \\frac{S}{p^2} + \\frac{n-S}{(1-p)^2}",
                    "E_p[-\\ell''(p)] = \\frac{n}{p} + \\frac{n}{1-p} = \\frac{n}{p(1-p)} = n\\,I(p)",
                    "Var(\\hat p) = \\frac{p(1-p)}{n} = \\frac{1}{n\\,I(p)} \\quad \\text{(alcanza la cota de Cramér-Rao)}"],
        intuicion="La verosimilitud no es una distribución de p: es una calificación de cada p según lo bien que explica los datos. Con más datos, los valores alejados quedan "
                  "descartados y la cumbre se afila; por eso la curvatura es la información.",
        equilibrio="El score es cero en p̂, positivo a su izquierda y negativo a su derecha: el máximo es único.",
        limitaciones=["La verosimilitud no integra 1: no es una densidad de p (para eso hace falta una priori, e163).",
                      "Con S = 0 o S = n el máximo está en el borde y la aproximación normal no vale.",
                      "Si el soporte depende del parámetro, como en la uniforme (0, θ), el estimador es el máximo de los datos y no hay curvatura que medir."],
        referencias=["El pasaje de Knight se cita por sección: la edición de la biblioteca no imprime número de página."],
        evolucion="Con una distribución a priori es el beta-binomial (e163). Una función del estimador, como el logit de p̂, hereda su error estándar por el método delta (e71).",
        fuentes=[Fuente(250, "122", 138, "The likelihood function is not a density function", "no es una densidad"),
                 Fuente(250, "131", 147, "Thus, the mle has the smallest (asymptotic) variance", "eficiencia asintótica"),
                 Fuente(542, "321", 332, "No unbiased estimator can possibly be more", "p̂ alcanza la cota")],
        graficos=[FuenteGrafica("reproduce", Fuente(250, "123", 139, "Likelihood function for Bernoulli with n = 20", "la verosimilitud de 12 éxitos en 20 ensayos"),
                                "FIGURE 9.1", "p en el horizontal; la verosimilitud, sin escala impresa, en el vertical",
                                "la verosimilitud dividida por su máximo (una constante no cambia el estimador) y el punto p̂ = 0,6; se añaden la forma normal de la "
                                "aproximación cuadrática y el valor p₀"),
                  FuenteGrafica("reproduce", Fuente(733, "sec. 7.4", 388, "The log-likelihood (multiplied by two and rescaled to have a maximum", "la log-verosimilitud y su tangente"),
                                "Figure 7.3", "el parámetro en el horizontal y la log-verosimilitud, llevada a un máximo de 0, en el vertical",
                                "con log = 1: la log-verosimilitud llevada a máximo 0 y su tangente en p₀, cuya pendiente es el score; aquí con la Bernoulli en lugar de la Poisson de la obra y sin multiplicar "
                                "por dos; se añade la aproximación cuadrática")],
    ),
    escenarios=[
        Escenario("mas_datos", "diez veces más datos (n = 200)", {"n": 200.0},
                  "La misma proporción con más ensayos: el estimador no cambia, pero la curva se afila y el error estándar baja de 0,110 a 0,035.",
                  cadena=["↑n", "↑ información n·I(p̂)", "cumbre más aguda", "↓ error estándar"],
                  fuente=Fuente(250, "129", 145, "the distribution of the mle can be ap", "normalidad asintótica")),
        Escenario("log_verosimilitud", "la misma curva en logaritmos", {"log": 1.0},
                  "El máximo está en el mismo lugar. La pendiente en p₀ = 0,4 es el score: positiva, porque p₀ está por debajo de p̂.",
                  cadena=["se toma el logaritmo", "el producto se vuelve suma", "el máximo no se mueve", "la pendiente es el score"],
                  fuente=Fuente(250, "123", 139, "occurs at the same place as the maximum of", "mismo máximo")),
        Escenario("cerca_del_borde", "proporción extrema (S/n = 0,95)", {"prop": 0.95, "p0": 0.8},
                  "Con 19 de 20 la verosimilitud es asimétrica y la forma normal, que la tomaría por simétrica, se sale de 1: el límite superior del intervalo pasa de 1.",
                  cadena=["p̂ cerca de 1", "verosimilitud asimétrica", "la aproximación cuadrática no la sigue", "intervalo con valores imposibles"],
                  fuente=Fuente(11085, "199", 199, "with minimums of 10 for np and n(1 − p) as our guideline", "cuándo vale la aproximación normal: aquí solo hay un fracaso")),
    ],
    verificaciones=[
        Verificacion("el máximo de la figura 9.1 de Wasserman", _v_maximo),
        Verificacion("score y hessiano por diferencias finitas", _v_derivadas),
        Verificacion("el score tiene media 0 y varianza I(p)", _v_score_medio_cero),
        Verificacion("Var(p̂) alcanza la cota de Cramér-Rao", _v_cramer_rao),
        Verificacion("EMV de la Poisson y de la normal", _v_otras_familias),
        Verificacion("eficiencia de la media frente a la mediana: 2/π", _v_mediana),
    ],
)

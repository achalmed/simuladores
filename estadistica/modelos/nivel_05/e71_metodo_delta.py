"""simuladores/estadistica/modelos/nivel_05/e71_metodo_delta.py — método delta (sección V).

Si θ̂ ≈ N(θ₀, s²) con s = σ/√n, entonces γ̂ = g(θ̂) ≈ N(g(θ₀), g'(θ₀)²·s²)  (Davidson y MacKinnon, sección 5.6; Wasserman, 5.5)
  tangente: γ̂ ≈ g(θ₀) + g'(θ₀)(θ̂ − θ₀)      s_γ = |g'(θ̂)|·s
Casos: γ = θ² (Davidson y MacKinnon) y γ = e^θ (Wasserman, ejemplo 5.14). Con θ̂ exactamente normal se conoce la distribución
exacta de γ̂ y se ve cuánto se aleja la aproximación.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

_G = {1: (lambda t: t ** 2, lambda t: 2 * t, "\\theta^2", "θ²"), 2: (np.exp, np.exp, "e^{\\theta}", "e^θ")}


def _leer(p):
    c = min(2, max(1, int(round(p["caso"]))))
    n = int(round(p["n"]))
    return c, p["theta"], p["sigma"] / math.sqrt(n), n, p["conf"] / 100


def _exacta(c, t, s):
    """(media, desviación) exactas de g(θ̂) con θ̂ ~ N(t, s²)."""
    if c == 1:
        return t * t + s * s, math.sqrt(2 * s ** 4 + 4 * t * t * s * s)
    return math.exp(t + s * s / 2), math.exp(t + s * s / 2) * math.sqrt(math.expm1(s * s))


def _densidad(c, t, s, y):
    """Densidad exacta de γ̂ en y > 0 por cambio de variable."""
    y = np.asarray(y, float)
    if c == 1:
        r = np.sqrt(y)
        return (D.normal(r, t, s) + D.normal(-r, t, s)) / (2 * r)
    return D.normal(np.log(y), t, s) / y


def _imagen(c, lo, hi):
    """El intervalo [lo, hi] de θ llevado por g."""
    if c == 2:
        return math.exp(lo), math.exp(hi)
    a, b = lo * lo, hi * hi
    return (0.0 if lo < 0 < hi else min(a, b)), max(a, b)


def _cobertura(c, t, s, z):
    """(delta, transformado): P(el intervalo contiene γ₀), integrando sobre θ̂."""
    g, dg, _l, _n = _G[c]
    u = np.linspace(-6, 6, 4001)
    th = t + s * u
    w = D.normal(u) * (u[1] - u[0])
    g0 = float(g(t))
    delta = np.abs(g(th) - g0) <= z * np.abs(dg(th)) * s
    lo, hi = th - z * s, th + z * s
    if c == 2:
        tr = (np.exp(lo) <= g0) & (g0 <= np.exp(hi))
    else:
        tr = (np.where((lo < 0) & (hi > 0), 0.0, np.minimum(lo ** 2, hi ** 2)) <= g0) & (g0 <= np.maximum(lo ** 2, hi ** 2))
    return float(w[delta].sum()), float(w[tr].sum())


def _resultados(p):
    c, t, s, n, conf = _leer(p)
    g, dg, _l, _n = _G[c]
    z = D.cuantil_normal((1 + conf) / 2)
    g0, sg = float(g(t)), abs(float(dg(t))) * s
    m, sd = _exacta(c, t, s)
    lo, hi = _imagen(c, t - z * s, t + z * s)
    cd, ct = _cobertura(c, t, s, z)
    return {"γ₀ = g(θ₀)": g0, "error estándar de θ̂": s, "error estándar de γ̂ (delta)": sg, "desviación exacta de γ̂": sd,
            "media exacta de γ̂": m, "cobertura del intervalo delta": cd, "cobertura del intervalo transformado": ct,
            "intervalo transformado, inferior": lo, "intervalo transformado, superior": hi}


def _curvas(p):
    c, t, s, n, conf = _leer(p)
    g, dg, lat, _n = _G[c]
    r = _resultados(p)
    g0, sg = r["γ₀ = g(θ₀)"], r["error estándar de γ̂ (delta)"]
    z = D.cuantil_normal((1 + conf) / 2)
    nota = (f"error estándar: delta {sg:.3f}, exacto {r['desviación exacta de γ̂']:.3f}\n"
            f"intervalo delta: {g0 - z * sg:.2f} a {g0 + z * sg:.2f} (cubre {100 * r['cobertura del intervalo delta']:.1f}%)\n"
            f"transformado: {r['intervalo transformado, inferior']:.2f} a {r['intervalo transformado, superior']:.2f} (cubre {100 * r['cobertura del intervalo transformado']:.1f}%)")
    if p["densidad"] >= 0.5:
        lo = max(g0 - 4 * sg, 1e-4)
        hi = max(g0 + 4 * sg, _imagen(c, t - 3.5 * s, t + 3.5 * s)[1])
        y = np.linspace(g0 - 4 * sg, hi, 500)
        ye = np.linspace(max(lo, 0.0004 * hi if c == 2 else 0.004 * hi), hi, 500)
        return {"lineas": {"exacta de $\\hat\\gamma = " + ("\\hat\\theta^2$" if c == 1 else "e^{\\hat\\theta}$"): (ye, _densidad(c, t, s, ye), config.AZUL2),
                           "normal del método delta": (y, D.normal(y, g0, sg), config.ROJO)},
                "anotacion": nota}
    x = np.linspace(t - 3.5 * s, t + 3.5 * s, 200)
    tan = g0 + float(dg(t)) * (x - t)
    b = np.array([t - z * s, t - z * s, np.nan, t + z * s, t + z * s])
    piso = float(min(g(x).min(), tan.min()))
    h = np.array([piso, float(g(t - z * s)), np.nan, piso, float(g(t + z * s))])
    return {"lineas": {f"$\\gamma = {lat}$": (x, g(x), config.AZUL2), "tangente en $\\theta_0$": (x, tan, config.ROJO),
                       "$\\theta_0 \\pm z\\,s$": (b, h, config.GRIS)},
            "puntos": [(t, g0, "$\\gamma_0$")], "anotacion": nota}


def _ecuaciones_calibradas(p):
    c, t, s, n, conf = _leer(p)
    _g, dg, lat, _n = _G[c]
    r = _resultados(p)
    z = D.cuantil_normal((1 + conf) / 2)
    d = float(dg(t))
    der = f"2\\,({t:g})" if c == 1 else f"e^{{{t:g}}}"
    return [f"\\gamma = {lat}, \\qquad g'({t:g}) = {der} = {d:.4f}",
            f"s_\\gamma = |g'({t:g})|\\,s = {abs(d):.4f} \\times {s:.4f} = {r['error estándar de γ̂ (delta)']:.4f}",
            f"{r['γ₀ = g(θ₀)']:.3f} \\pm {z:.3f} \\times {r['error estándar de γ̂ (delta)']:.4f}",
            f"[\\, g({t:g} - {z * s:.3f}),\\; g({t:g} + {z * s:.3f})\\,] = [\\,{r['intervalo transformado, inferior']:.3f},\\; {r['intervalo transformado, superior']:.3f}\\,]"]


_P0 = {"caso": 1.0, "theta": 1.0, "sigma": 1.0, "n": 25.0, "conf": 95.0, "densidad": 0.0}


def _v_exacta():
    """Momentos exactos de θ̂² y e^θ̂ integrando la densidad, y por simulación."""
    g, peor, sim = np.random.default_rng(71), 0.0, 0.0
    for c, t, s in ((1, 1.0, 0.2), (1, 2.0, 0.5), (2, 1.0, 0.3)):
        u = np.linspace(-9, 9, 20001)
        w = D.normal(u) * (u[1] - u[0])
        v = _G[c][0](t + s * u)
        m, sd = _exacta(c, t, s)
        peor = max(peor, abs(float(w @ v) - m), abs(math.sqrt(float(w @ (v - m) ** 2)) - sd))
        y = _G[c][0](g.normal(t, s, 100000))
        sim = max(sim, abs(y.mean() - m) / (sd / math.sqrt(100000)))
    return peor < 1e-9 and sim < 4, f"tres casos: integrales frente a fórmulas (error {peor:.0e}); simulación a {sim:.1f} errores estándar como mucho"


def _v_densidad():
    """La densidad exacta de γ̂ integra 1 y da P(γ̂ ≤ γ₀) como la de θ̂."""
    textos, bien = [], True
    for c, t, s in ((1, 2.0, 0.4), (2, 0.5, 0.3)):
        hi = _imagen(c, t - 7 * s, t + 7 * s)[1]
        y = np.linspace(1e-9, hi, 400001)
        f = _densidad(c, t, s, y)
        h = y[1] - y[0]
        total = float(f.sum() * h)
        bajo = float(f[y <= _G[c][0](t)].sum() * h)
        bien = bien and abs(total - 1) < 1e-3 and abs(bajo - 0.5) < 1e-3
        textos.append(f"{_G[c][3]}: {total:.4f} y {bajo:.4f}")
    return bien, "integral y P(γ̂ ≤ γ₀): " + "; ".join(textos)


def _v_limite():
    """s_γ/desviación exacta → 1 al crecer n; y el error relativo cae como 1/n."""
    r = [_resultados(dict(_P0, caso=2.0, n=n)) for n in (10, 100, 1000)]
    e = [1 - v["error estándar de γ̂ (delta)"] / v["desviación exacta de γ̂"] for v in r]
    return 8 < e[0] / e[1] < 12 and 8 < e[1] / e[2] < 12, f"e^θ con n = 10, 100 y 1000: el delta se queda corto en {100 * e[0]:.1f}%, {100 * e[1]:.2f}% y {100 * e[2]:.3f}%"


def _v_logit():
    """Wasserman, ejemplo 9.25: el error estándar del logit de p̂ es 1/√(n p̂(1−p̂)); simulado con n = 500."""
    g, n, q, reps = np.random.default_rng(925), 500, 0.6, 40000
    ph = g.binomial(n, q, reps) / n
    sd, dl = float(np.log(ph / (1 - ph)).std()), 1 / math.sqrt(n * q * (1 - q))
    x = g.normal(0, 3, (20000, 200))
    ls, l2 = float(np.log(x.std(1)).std()), 1 / math.sqrt(2 * 200)
    return abs(sd / dl - 1) < 0.02 and abs(ls / l2 - 1) < 0.03, f"logit: simulado {sd:.4f}, delta {dl:.4f}; log σ̂ con n = 200: simulado {ls:.4f}, delta 1/√(2n) = {l2:.4f}"


def _v_multivariado():
    """Producto de medias (Wasserman, 5.16): varianza ∇ᵀΣ∇/n = (μ₂²σ₁₁ + 2μ₁μ₂σ₁₂ + μ₁²σ₂₂)/n."""
    g, n, reps = np.random.default_rng(516), 200, 20000
    S = np.array([[1.0, 0.6], [0.6, 2.0]])
    m = np.array([3.0, 5.0])
    xb = m + g.standard_normal((reps, 2)) @ np.linalg.cholesky(S).T / math.sqrt(n)
    grad = np.array([m[1], m[0]])
    v = float(grad @ S @ grad) / n
    return abs(float((xb[:, 0] * xb[:, 1]).var()) / v - 1) < 4 * math.sqrt(2 / reps) + 0.01, f"Var(X̄₁X̄₂): simulada {float((xb[:, 0] * xb[:, 1]).var()):.4f}, delta {v:.4f}"


def _v_cobertura():
    """La cobertura integrada frente a 100 000 θ̂ simulados; el transformado de una g creciente cubre justo el 95%."""
    g = np.random.default_rng(551)
    z, t, s = 1.959963984540054, 1.0, 0.5
    th = g.normal(t, s, 100000)
    a = float(np.mean(np.abs(np.exp(th) - math.e) <= z * np.exp(th) * s))
    b = float(np.mean((np.exp(th - z * s) <= math.e) & (math.e <= np.exp(th + z * s))))
    cd, ct = _cobertura(2, t, s, z)
    tol = 4 * math.sqrt(0.06 / 100000)
    return abs(a - cd) < tol + 1e-3 and abs(b - ct) < tol + 1e-3 and abs(ct - 0.95) < 2e-3, f"e^θ con s = 0,5: delta cubre {100 * a:.1f}% (integral {100 * cd:.1f}%) y el transformado {100 * b:.1f}%"


MODELO = Modelo(
    id="e71", nivel=5, nombre="Método delta",
    xlabel="$\\hat\\theta$ (o $\\hat\\gamma$)", ylabel="$\\gamma = g(\\theta)$ (o densidad)",
    parametros=[
        Parametro("caso", _P0["caso"], 1, 2, 1, "Función (1 θ², 2 e^θ)", grupo="función", unidad="", definicion="qué función no lineal del parámetro interesa"),
        Parametro("theta", _P0["theta"], 0.1, 3, 0.1, "Parámetro θ₀", grupo="estimador", unidad="", definicion="valor verdadero del parámetro que se estima"),
        Parametro("sigma", _P0["sigma"], 0.2, 3, 0.1, "Desviación σ", grupo="estimador", unidad="", definicion="desviación de una observación: el error estándar de θ̂ es σ/√n"),
        Parametro("n", _P0["n"], 10, 400, 5, "Tamaño de muestra n", grupo="estimador", unidad="datos", definicion="observaciones con que se estima θ"),
        Parametro("conf", _P0["conf"], 50, 99, 1, "Confianza", grupo="intervalo", unidad="%", definicion="confianza nominal de los intervalos"),
        Parametro("densidad", _P0["densidad"], 0, 1, 1, "Densidades (0 = no, 1 = sí)", grupo="gráfico", unidad="",
                  definicion="con 0, la función y su tangente; con 1, la distribución de γ̂ exacta y la del método delta"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si se conoce el error estándar de un estimador, ¿cuál es el de una función no lineal de él?",
        contexto="Muchas cantidades de interés son funciones de lo que se estima: un cuadrado, una exponencial, un cociente. La idea es sustituir la función por su tangente, para la "
                 "que sí se sabe qué pasa con la varianza.",
        autores="Exposición de Davidson y MacKinnon (1999) y de Wasserman (2003).",
        supuestos=["θ̂ es (asintóticamente) normal con error estándar σ/√n.", "g es derivable y g'(θ₀) ≠ 0.", "Para la comparación exacta, θ̂ es normal también con n pequeño.",
                   "El error estándar y los dos intervalos que se muestran son los de una muestra en la que θ̂ cae justo en θ₀; las coberturas sí recorren todos los θ̂."],
        variables=[("θ̂, s", "estimador y su error estándar"), ("γ = g(θ)", "cantidad de interés"), ("s_γ", "error estándar de γ̂ — endógena"), ("θ₀, σ, n", "exógenas")],
        ecuaciones=[
            Ecuacion("\\hat\\gamma \\cong g(\\theta_0) + g'(\\theta_0)\\,(\\hat\\theta - \\theta_0)", "desarrollo de primer orden", "cerca de θ₀, la función es su tangente",
                     Fuente(455, "205", 204, "we perform a first-order Taylor expansion of", "tangente"), "(5.47)", relacion="literal"),
            Ecuacion("\\sqrt n\\,(\\hat\\gamma - \\gamma_0) \\sim N(0,\\, (g'(\\theta_0))^2\\,V^\\infty(\\hat\\theta))", "distribución asintótica", "la varianza se multiplica por el cuadrado de la pendiente",
                     Fuente(455, "205", 204, "and so we conclude that", "distribución"), "(5.49)", relacion="literal",
                     notacion="g'₀ → g'(θ₀); aquí ∼ es «se distribuye asintóticamente como»"),
            Ecuacion("s_\\gamma \\equiv |g'(\\hat\\theta)|\\,s_\\theta", "error estándar de γ̂", "con θ² es 2|θ̂|s; con e^θ, e^θ̂·s",
                     Fuente(455, "205", 204, "then the standard error of", "error estándar"), "(5.50)", relacion="literal"),
            Ecuacion("[\\,\\hat\\gamma - s_\\gamma z_{1-\\alpha/2},\\; \\hat\\gamma + s_\\gamma z_{1-\\alpha/2}\\,]", "intervalo del método delta", "simétrico alrededor de γ̂, aunque la distribución de γ̂ no lo sea",
                     Fuente(455, "206", 205, "we may still wish to construct an asymptotic confidence interval for", "intervalo"), "(5.51)", relacion="literal"),
            Ecuacion("[\\,g(\\hat\\theta - s_\\theta z_{1-\\alpha/2}),\\; g(\\hat\\theta + s_\\theta z_{1-\\alpha/2})\\,]", "intervalo transformado", "se transforman los extremos del intervalo de θ (con g creciente): sale asimétrico",
                     Fuente(455, "207", 206, "Transforming the endpoints of this interval by the function", "intervalo transformado"), "(5.52)", relacion="literal"),
            Ecuacion("W = e^{\\bar X} \\approx N(e^\\mu,\\, e^{2\\mu}\\,\\sigma^2/n)", "el caso de la exponencial", "la derivada de e^s es ella misma",
                     Fuente(250, "79", 95, "the delta method implies that", "exponencial"), "5.14 Example", relacion="literal", notacion="μ → θ₀")],
        derivacion=["\\hat\\gamma = g(\\hat\\theta) \\cong g(\\theta_0) + g'(\\theta_0)\\,(\\hat\\theta - \\theta_0)",
                    "Var(\\hat\\gamma) \\cong (g'(\\theta_0))^2\\,Var(\\hat\\theta) = (g'(\\theta_0))^2\\,\\frac{\\sigma^2}{n}",
                    "g(\\theta) = \\theta^2: \\quad g'(\\theta) = 2\\theta \\quad \\Rightarrow \\quad s_\\gamma = 2\\,|\\hat\\theta|\\,s_\\theta",
                    "g(\\theta) = e^\\theta: \\quad g'(\\theta) = e^\\theta \\quad \\Rightarrow \\quad s_\\gamma = e^{\\hat\\theta}\\,s_\\theta"],
        intuicion="Donde la función es empinada, un error pequeño en θ̂ se agranda; donde es plana, se encoge. La tangente acierta mientras el error estándar sea pequeño frente a lo "
                  "que tarda la función en curvarse.",
        equilibrio="Al crecer n, θ̂ se queda cerca de θ₀, la función se confunde con su tangente y la aproximación se vuelve exacta.",
        limitaciones=["Si θ̂ es normal y g no es lineal, γ̂ no puede ser normal: el intervalo delta es simétrico y la distribución no.", "Si g'(θ₀) está cerca de 0, la tangente es plana y el error estándar sale demasiado chico.",
                      "La fórmula del intervalo transformado pide g creciente: con θ², si el intervalo de θ cruza el 0, se toma todo lo que θ² recorre en él, de 0 al mayor de los dos extremos.",
                      "Ninguna obra consultada dibuja estas curvas; θ₀, σ y n son una calibración ilustrativa."],
        evolucion="El error estándar de partida suele salir de la información de Fisher (e153). La alternativa sin derivadas es el bootstrap (e174).",
        fuentes=[Fuente(455, "206", 205, "For example, consider the case in which", "el ejemplo θ²"),
                 Fuente(455, "206", 205, "Whenever the relationship between", "los límites del método"),
                 Fuente(250, "79", 95, "the delta method allows us to find the limiting distribution of", "el teorema")],
        graficos=[FuenteGrafica("deriva", Fuente(455, "205", 204, "we perform a first-order Taylor expansion of", "función y tangente"),
                                "(5.47)", "θ̂ en el horizontal y γ̂ en el vertical",
                                "la función g, su recta tangente en θ₀ (el lado derecho de 5.47) y los extremos θ₀ ± z·s del intervalo de θ", busqueda=[455, 250, 733, 726, 1674, 1203]),
                  FuenteGrafica("deriva", Fuente(250, "79", 95, "the delta method implies that", "las dos distribuciones"),
                                "5.14 Example", "γ̂ en el horizontal y densidad en el vertical",
                                "con densidad = 1: la normal que da el método delta y la densidad exacta de g(θ̂), por cambio de variable, cuando θ̂ es normal", busqueda=[455, 250, 733, 726, 1674, 1203])],
    ),
    escenarios=[
        Escenario("poca_muestra", "diez datos y más ruido", {"n": 10.0, "sigma": 2.0, "densidad": 1.0},
                  "θ̂ se mueve tanto que la curvatura cuenta: la distribución exacta de θ̂² es asimétrica y el error estándar del método delta, 1,26, queda por debajo del verdadero, 1,39.",
                  cadena=["↑ error estándar de θ̂", "la tangente ya no sirve lejos de θ₀", "γ̂ asimétrica", "intervalo delta poco fiable"],
                  fuente=Fuente(455, "206", 205, "the preceding arguments suggest that confidence intervals and test", "muestras finitas")),
        Escenario("mas_muestra", "cuatrocientos datos", {"n": 400.0, "densidad": 1.0},
                  "Las dos curvas casi coinciden: con θ̂ pegado a θ₀, la función se comporta como una recta.",
                  cadena=["↑n", "↓ error estándar de θ̂", "la función es casi su tangente", "delta y exacta coinciden"],
                  fuente=Fuente(455, "205", 204, "the last term of the expansion vanishes asymptotically", "límite")),
        Escenario("exponencial", "la exponencial de la media", {"caso": 2.0, "densidad": 1.0, "n": 10.0},
                  "e^θ̂ tiene cola a la derecha: el intervalo delta, simétrico, baja demasiado por la izquierda y se queda corto por la derecha; transformar el intervalo de θ lo corrige.",
                  cadena=["g convexa y creciente", "cola derecha de γ̂", "el intervalo simétrico no la sigue", "el transformado cubre 95%"],
                  fuente=Fuente(455, "207", 206, "is a nonlinear function, the confidence interval (5.52) will be asymmetric", "intervalo transformado")),
        Escenario("pendiente_casi_nula", "θ₀ = 0,1, casi en el mínimo de θ²", {"theta": 0.1},
                  "La tangente es casi plana y el error estándar sale 0,04, poco más de la mitad del verdadero, 0,07: el método pide g'(θ₀) ≠ 0 y aquí está demasiado cerca.",
                  cadena=["θ₀ → 0", "g'(θ₀) → 0", "tangente plana", "s_γ demasiado pequeño"],
                  fuente=Fuente(250, "79", 95, "and that g is a differentiable function such that", "condición g'(μ) ≠ 0")),
    ],
    verificaciones=[
        Verificacion("momentos exactos: integral y simulación", _v_exacta),
        Verificacion("la densidad exacta por cambio de variable", _v_densidad),
        Verificacion("el error del método cae con n", _v_limite),
        Verificacion("logit y log σ (Wasserman, 9.25 y siguiente)", _v_logit),
        Verificacion("versión multivariada: producto de medias", _v_multivariado),
        Verificacion("cobertura de los dos intervalos", _v_cobertura),
    ],
)

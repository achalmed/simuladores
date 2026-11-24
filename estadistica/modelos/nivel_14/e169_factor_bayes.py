"""simuladores/estadistica/modelos/nivel_14/e169_factor_bayes.py — comparar dos modelos con el factor de Bayes (sección XIV).

Michaela y Lila lanzan la moneda m veces cada una (Greenberg, sección 3.2): M₁, la misma probabilidad; M₂, dos distintas.
  verosimilitud marginal con priori Beta(a, a):   ∫ θ^s(1−θ)^{N−s} π(θ) dθ = B(a+s, a+N−s)/B(a, a)
  factor de Bayes  m₁(y)/m₂(y)        momios a posteriori  R₁₂ = (p₁/p₂)·m₁(y)/m₂(y)
Con a = 1 (priori uniforme) es la tabla 3.2 de la obra.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config


def _ln_beta(a, b):
    return D.lgamma(np.asarray(a, float)) + D.lgamma(np.asarray(b, float)) - D.lgamma(np.asarray(a, float) + np.asarray(b, float))


def _ln_marginal(s, n, a):
    """Logaritmo de la verosimilitud marginal de s caras en n lanzamientos con priori Beta(a, a)."""
    return _ln_beta(a + s, a + n - s) - _ln_beta(a, a)


def log10_bf(m, y1, y2, a=1.0):
    """log₁₀ del factor de Bayes de M₁ (misma θ) frente a M₂ (dos θ)."""
    s1, s2 = m * np.asarray(y1, float), m * np.asarray(y2, float)
    return (_ln_marginal(s1 + s2, 2 * m, a) - _ln_marginal(s1, m, a) - _ln_marginal(s2, m, a)) / math.log(10)


def _leer(p):
    return float(round(p["m"])), p["y1"], p["y2"], p["a"], p["p1"] / 100


def _jeffreys(v):
    """La guía de Jeffreys (tabla 3.1) para log₁₀ de los momios a posteriori, a favor de M₁ o de M₂."""
    quien, x = ("M₁", v) if v >= 0 else ("M₂", -v)
    return ("débil" if x < 0.5 else "sustancial" if x < 1 else "fuerte" if x < 1.5 else "muy fuerte" if x < 2 else "decisivo") + f" a favor de {quien}"


def _resultados(p):
    m, y1, y2, a, p1 = _leer(p)
    b = float(log10_bf(m, y1, y2, a))
    r = b + math.log10(p1 / (1 - p1))
    q = (y1 + y2) / 2
    se = math.sqrt(q * (1 - q) * 2 / m)
    z = abs(y1 - y2) / se
    return {"log₁₀ del factor de Bayes": b, "log₁₀ de los momios a posteriori": r, "P(M₁ | datos)": 1 / (1 + 10 ** -r) if r > -300 else 0.0,
            "log₁₀ de la verosimilitud marginal de M₁": float(_ln_marginal(m * (y1 + y2), 2 * m, a)) / math.log(10),
            "log₁₀ de la verosimilitud marginal de M₂": float(_ln_marginal(m * y1, m, a) + _ln_marginal(m * y2, m, a)) / math.log(10),
            "valor-p de la prueba de dos proporciones": 2 * D.cdf_normal(-z)}


def _curvas(p):
    m, y1, y2, a, p1 = _leer(p)
    r = _resultados(p)
    x = np.linspace(0.02, 0.98, 193)
    lineas = {f"m = {m:.0f}": (x, log10_bf(m, y1, x, a), config.AZUL2)}
    if m != 10:
        lineas["m = 10"] = (x, log10_bf(10.0, y1, x, a), config.DORADO)
    if m != 100:
        lineas["m = 100"] = (x, log10_bf(100.0, y1, x, a), config.ROJO)
    lineas["apoyo igual a los dos"] = (np.array([x[0], x[-1]]), np.zeros(2), config.GRIS)
    b = r["log₁₀ del factor de Bayes"]
    return {"lineas": lineas, "puntos": [(y2, b, f"{b:.3f}")],
            "anotacion": (f"momios a posteriori: apoyo {_jeffreys(r['log₁₀ de los momios a posteriori'])}".replace("M₁", "$M_1$").replace("M₂", "$M_2$") + "\n"
                          f"P($M_1$ | datos) = {r['P(M₁ | datos)']:.3f} (a priori {p1:.2f})\n"
                          f"valor-p de igualdad de proporciones {r['valor-p de la prueba de dos proporciones']:.4f}")}


def _ecuaciones_calibradas(p):
    m, y1, y2, a, p1 = _leer(p)
    r = _resultados(p)
    s1, s2 = m * y1, m * y2
    return [f"\\log_{{10}} m_1(y) = \\log_{{10}} \\frac{{B({a + s1 + s2:g},\\,{a + 2 * m - s1 - s2:g})}}{{B({a:g},{a:g})}} = {r['log₁₀ de la verosimilitud marginal de M₁']:.3f}",
            f"\\log_{{10}} m_2(y) = \\log_{{10}} \\frac{{B({a + s1:g},\\,{a + m - s1:g})\\,B({a + s2:g},\\,{a + m - s2:g})}}{{B({a:g},{a:g})^2}} = {r['log₁₀ de la verosimilitud marginal de M₂']:.3f}",
            f"\\log_{{10}} \\frac{{m_1(y)}}{{m_2(y)}} = {r['log₁₀ del factor de Bayes']:.3f}",
            f"R_{{12}} = \\frac{{{p1:g}}}{{{1 - p1:g}}} \\times 10^{{{r['log₁₀ del factor de Bayes']:.3f}}}, \\qquad P(M_1|y) = {r['P(M₁ | datos)']:.4f}"]


_P0 = {"m": 10.0, "y1": 0.3, "y2": 0.7, "a": 1.0, "p1": 50.0}


def _v_tabla():
    """Las diez cifras de la tabla 3.2 de Greenberg."""
    t = {(.1, .9): (-2.506, -30.775), (.2, .8): (-1.200, -15.793), (.3, .7): (-0.348, -6.316), (.4, .6): (0.138, -0.975), (.5, .5): (0.297, 0.756)}
    peor = max(abs(float(log10_bf(m, *k)) - v[i]) for k, v in t.items() for i, m in enumerate((10.0, 100.0)))
    return peor < 6e-4, f"diez factores de Bayes: diferencia máxima {peor:.4f}"


def _v_integral():
    """Las verosimilitudes marginales por integración numérica, con varias prioris."""
    th = (np.arange(400000) + 0.5) / 400000
    peor = 0.0
    for a in (0.5, 1.0, 4.0):
        pr = np.exp((a - 1) * (np.log(th) + np.log1p(-th)) - float(_ln_beta(a, a)))
        for s, n in ((3, 10), (12, 20), (50, 100)):
            v = float((np.exp(s * np.log(th) + (n - s) * np.log1p(-th)) * pr).mean())
            peor = max(peor, abs(math.log(v) - float(_ln_marginal(s, n, a))))
    return peor < 1e-3, f"nueve integrales: diferencia máxima en logaritmos {peor:.1e}"


def _v_frecuencia():
    """Qué significa P(M₁ | datos): se sortea el modelo, θ y los datos; entre los que dieron 3 y 7 caras, cuántos eran de M₁."""
    g, n = np.random.default_rng(169), 1000000
    uno = g.random(n) < 0.5
    t1 = g.random(n)
    t2 = np.where(uno, t1, g.random(n))
    s1, s2 = g.binomial(10, t1), g.binomial(10, t2)
    q = (s1 == 3) & (s2 == 7)
    f, teor = float(uno[q].mean()), _resultados(_P0)["P(M₁ | datos)"]
    return abs(f - teor) < 4 * math.sqrt(teor * (1 - teor) / q.sum()), f"{int(q.sum())} casos con 3 y 7 caras: eran de M₁ el {100 * f:.1f}% (P(M₁ | datos) = {100 * teor:.1f}%)"


def _v_tamano():
    """Con proporciones iguales el apoyo a M₁ crece como la raíz de m (½·log₁₀ m); con distintas, M₂ gana en proporción a m."""
    d = [float(log10_bf(m, 0.5, 0.5)) for m in (100.0, 1000.0, 10000.0)]
    e = [float(log10_bf(m, 0.3, 0.7)) for m in (100.0, 1000.0, 10000.0)]
    return abs(d[1] - d[0] - 0.5) < 5e-3 and abs(d[2] - d[1] - 0.5) < 1e-3 and 10 < e[1] / e[0] < 11.5 and 10 < e[2] / e[1] < 10.3, \
        f"iguales: {', '.join(f'{v:.3f}' for v in d)} (sube 0,5 cada vez que m se multiplica por diez); 0,3 y 0,7: {', '.join(f'{v:.0f}' for v in e)}"


def _v_lindley():
    """Paradoja de Jeffreys-Lindley (ejercicio 11.8 de Wasserman): con z = 1,96 el valor-p es 0,05 siempre y P(H₀|datos) crece con n."""
    z, b2, p = 1.96, 1.0, []
    for n in (1, 100, 10000):
        v = 1 / n
        xb = z * math.sqrt(v)
        m0, m1 = float(D.normal(xb, 0, math.sqrt(v))), float(D.normal(xb, 0, math.sqrt(v + b2)))
        mu = np.linspace(-12, 12, 480001)
        integral = float((D.normal(xb, mu, math.sqrt(v)) * D.normal(mu, 0, 1)).sum() * (mu[1] - mu[0]))
        if abs(integral - m1) > 1e-9:
            return False, "la marginal de H₁ no coincide con la integral"
        p.append(m0 / (m0 + m1))
    return p[0] < p[1] < p[2] and p[2] > 0.9, f"P(H₀ | datos) con n = 1, 100 y 10 000: {p[0]:.2f}, {p[1]:.2f} y {p[2]:.2f}, con el mismo valor-p de 0,05"


MODELO = Modelo(
    id="e169", nivel=14, nombre="Factor de Bayes",
    xlabel="Proporción de caras de Lila", ylabel="$\\log_{10}$ del factor de Bayes a favor de $M_1$",
    parametros=[
        Parametro("m", _P0["m"], 5, 500, 5, "Lanzamientos de cada una m", grupo="datos", unidad="lanzamientos", definicion="veces que lanza la moneda cada jugadora"),
        Parametro("y1", _P0["y1"], 0.05, 0.95, 0.05, "Proporción de caras de Michaela", grupo="datos", unidad="proporción", definicion="caras entre los lanzamientos de la primera jugadora"),
        Parametro("y2", _P0["y2"], 0.05, 0.95, 0.05, "Proporción de caras de Lila", grupo="datos", unidad="proporción", definicion="caras entre los lanzamientos de la segunda jugadora"),
        Parametro("a", _P0["a"], 0.5, 20, 0.5, "Concentración de la priori a", grupo="priori", unidad="", definicion="la priori de cada probabilidad es Beta(a, a); con 1 es uniforme"),
        Parametro("p1", _P0["p1"], 5, 95, 5, "Probabilidad a priori de M₁", grupo="priori", unidad="%", definicion="lo creíble que es, antes de los datos, que las dos tengan la misma probabilidad"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Dos explicaciones de los mismos datos, una más flexible que la otra: ¿cuánto apoya cada una lo observado, sin premiar a la flexible solo por serlo?",
        contexto="Dos niñas lanzan la misma moneda. O tienen la misma probabilidad de cara, o cada una la suya. El factor de Bayes compara lo bien que cada modelo había previsto los "
                 "datos, promediando sobre lo que su priori consideraba posible.",
        autores="La guía para leerlo es de Jeffreys (1961), según Greenberg (p. 35).",
        supuestos=["Lanzamientos independientes.", "Prioris propias: Beta(a, a) para cada probabilidad, independientes en M₂.", "Solo se comparan esos dos modelos."],
        variables=[("m₁(y), m₂(y)", "verosimilitudes marginales — endógenas"), ("m₁/m₂, R₁₂", "factor de Bayes y momios a posteriori — endógenos"), ("m, ȳ₁, ȳ₂", "datos — exógenos"), ("a, p₁", "prioris — exógenas")],
        ecuaciones=[
            Ecuacion("R_{12} = \\frac{P(M_1|y)}{P(M_2|y)} = \\frac{p_1}{p_2}\\,\\frac{m_1(y)}{m_2(y)}", "momios a posteriori", "momios a priori por factor de Bayes",
                     Fuente(776, "34", 49, "The first term on the right-hand side is the prior odds ratio", "momios"), "s. n.", relacion="literal"),
            Ecuacion("m_1(y) = \\int \\theta^{2m\\bar y}(1-\\theta)^{2m-2m\\bar y}\\,d\\theta = \\frac{\\Gamma(2m\\bar y+1)\\,\\Gamma(2m-2m\\bar y+1)}{\\Gamma(2m+2)}", "verosimilitud marginal de M₁", "con priori uniforme: una sola probabilidad para los 2m lanzamientos",
                     Fuente(776, "38", 53, "As an exercise, verify that the marginal likelihood under", "marginal de M₁"), "s. n.", relacion="literal"),
            Ecuacion("m_2(y) = \\frac{\\Gamma(m\\bar y_1+1)\\,\\Gamma(m-m\\bar y_1+1)}{\\Gamma(m+2)}\\,\\frac{\\Gamma(m\\bar y_2+1)\\,\\Gamma(m-m\\bar y_2+1)}{\\Gamma(m+2)}", "verosimilitud marginal de M₂", "dos probabilidades: el producto de dos integrales",
                     Fuente(776, "38", 53, "As an exercise, verify that the marginal likelihood under", "marginal de M₂"), "(3.5)", relacion="literal"),
            Ecuacion("\\int_0^1 \\theta^{s}(1-\\theta)^{N-s}\\,\\frac{\\theta^{a-1}(1-\\theta)^{a-1}}{B(a,a)}\\,d\\theta = \\frac{B(a+s,\\,a+N-s)}{B(a,a)}", "marginal con priori Beta(a, a)", "la forma general; con a = 1 es la anterior",
                     Fuente(776, "16", 31, "the normalizing constant of the beta distribution has been absorbed", "priori beta"), "s. n.", relacion="algebra",
                     pasos="se multiplica la verosimilitud por la densidad Beta(a, a) de la sección 2.2 de la obra; el integrando es el núcleo de una Beta(a+s, a+N−s), cuya integral es B(a+s, a+N−s)"),
            Ecuacion("z = \\frac{\\bar p_1 - \\bar p_2}{\\sqrt{\\bar p\\,(1-\\bar p)\\left(\\frac{1}{n_1}+\\frac{1}{n_2}\\right)}}", "prueba de igualdad de dos proporciones",
                     "la comparación de siempre, de la que sale el valor-p en dos colas; es para muestras grandes (cinco caras y cinco sellos o más en cada una)",
                     Fuente(896, "432", 466, "es el estimador puntual dividido entre la estimación de", "dos proporciones"), "(10.16)", relacion="literal", notacion="p̄₁, p̄₂ → ȳ₁, ȳ₂; n₁ = n₂ = m"),
            Ecuacion("\\log B_{12} \\approx \\log\\frac{L_1(\\hat\\theta_1|y)}{L_2(\\hat\\theta_2|y)} - \\frac{d_1-d_2}{2}\\,\\log n + c", "con muchos datos", "un castigo de (d/2)·log n por cada parámetro de más",
                     Fuente(776, "37", 52, "The second term shows that the log Bayes factor penalizes models", "tamaño de muestra"), "s. n.", relacion="literal", notacion="c reúne el segundo corchete de la obra, que no depende de n")],
        derivacion=["P(M_i|y) = \\frac{p_i\\,m_i(y)}{f(y)} \\quad \\Rightarrow \\quad R_{12} = \\frac{p_1}{p_2}\\,\\frac{m_1(y)}{m_2(y)}",
                    "m_i(y) = \\int f(y|\\theta_i, M_i)\\,\\pi_i(\\theta_i)\\,d\\theta_i",
                    "\\int_0^1 \\theta^{\\alpha-1}(1-\\theta)^{\\beta-1}\\,d\\theta = \\frac{\\Gamma(\\alpha)\\,\\Gamma(\\beta)}{\\Gamma(\\alpha+\\beta)}",
                    "\\log_{10}\\frac{m_1}{m_2} = \\log_{10}\\frac{\\Gamma(2m\\bar y+1)\\,\\Gamma(2m-2m\\bar y+1)}{\\Gamma(2m+2)} - \\log_{10} m_2(y)"],
        intuicion="El modelo flexible reparte su apuesta entre muchos pares de probabilidades; si los datos salen casi iguales, buena parte de esa apuesta se desperdició y gana el "
                  "sencillo. Si salen muy distintos, el sencillo no los había previsto y pierde.",
        equilibrio="El apoyo a M₁ es mayor cuando las dos proporciones se parecen (con pocos lanzamientos, en una de Lila algo más extrema que la de Michaela: 0,28 para 0,3 y m = 10); con más lanzamientos, la cumbre se estrecha y la altura crece despacio, como ½·log₁₀ m.",
        limitaciones=["Depende de la priori, y con prioris impropias ni siquiera está definido.", "No es un valor-p: con muestras grandes pueden discrepar (paradoja de Jeffreys y Lindley).",
                      "Los umbrales de Jeffreys son tan convencionales como el 5%.",
                      "Las proporciones se mueven con un control: si m·ȳ no es entero, la fórmula interpola entre los recuentos posibles."],
        evolucion="La posteriori de una sola proporción es e163. Cuando la integral no tiene forma cerrada se recurre a simulación (e170). El valor-p con que se compara es el de e99.",
        fuentes=[Fuente(776, "35", 50, "A large value of", "cómo se lee"),
                 Fuente(492, "183", 198, "the Bayes factor is only defined when the marginal density of", "prioris propias"),
                 Fuente(250, "192", 208, "This disagreement between Bayesian and frequentist testing is called the", "paradoja de Jeffreys-Lindley")],
        graficos=[FuenteGrafica("deriva", Fuente(776, "38", 53, "Bayes Factors for Selected Possible", "los factores de la tabla 3.2"),
                                "(3.5)", "proporción de caras de Lila en el horizontal y logaritmo decimal del factor de Bayes en el vertical",
                                "cada curva es el logaritmo decimal del cociente entre la marginal del primer modelo y la (3.5) para un m; la obra da esos valores en una tabla, sin figura, y las curvas pasan por ellos",
                                busqueda=[776, 492, 535, 689, 250])],
    ),
    escenarios=[
        Escenario("muchos_lanzamientos", "cien lanzamientos cada una", {"m": 100.0},
                  "Con las mismas proporciones, 0,3 y 0,7, el logaritmo pasa de −0,35 a −6,3: lo que con diez lanzamientos era débil, con cien es decisivo a favor de M₂.",
                  cadena=["↑m", "la cumbre se estrecha", "0,3 y 0,7 quedan lejos", "apoyo decisivo a dos probabilidades"],
                  fuente=Fuente(776, "38", 53, "lts are much sharper for the larger sample size", "m = 100")),
        Escenario("iguales", "las dos sacan la mitad de caras", {"y1": 0.5, "y2": 0.5},
                  "Los datos no distinguen a las niñas y gana el modelo sencillo, pero por poco: 0,30 con diez lanzamientos (0,76 con cien).",
                  cadena=["proporciones iguales", "M₁ las había previsto mejor", "log₁₀ = 0,30", "apoyo débil: con iguales crece despacio"],
                  fuente=Fuente(776, "38", 53, "increases as the proportion of heads for both girls approaches 0.5", "proporciones iguales")),
        Escenario("muy_distintas", "una saca 0,1 y la otra 0,9", {"y1": 0.1, "y2": 0.9},
                  "Aun con diez lanzamientos, log₁₀ = −2,5: un apoyo decisivo a que cada una tiene su probabilidad.",
                  cadena=["proporciones muy distintas", "M₁ no puede con las dos", "log₁₀ = −2,5", "M₁ queda descartado"],
                  fuente=Fuente(776, "38", 53, "is decisively rejected when there are large differences between Michaela", "muy distintas")),
        Escenario("priori_de_m1", "M₁ muy creíble de antemano (95%)", {"p1": 95.0},
                  "El factor de Bayes no cambia, −0,35, pero los momios a posteriori sí: con 19 a 1 a priori, M₁ sigue siendo más probable.",
                  cadena=["p₁/p₂ = 19", "mismo factor de Bayes", "R₁₂ = 19 × 0,45", "P(M₁|y) = 0,90"],
                  fuente=Fuente(776, "35", 50, "This indicates that the results favor", "momios a priori")),
    ],
    verificaciones=[
        Verificacion("la tabla 3.2 de Greenberg", _v_tabla),
        Verificacion("las marginales por integración numérica", _v_integral),
        Verificacion("P(M₁ | datos) como frecuencia", _v_frecuencia),
        Verificacion("efecto del tamaño de muestra", _v_tamano),
        Verificacion("la paradoja de Jeffreys y Lindley", _v_lindley),
    ],
)

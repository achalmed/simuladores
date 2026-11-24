"""simuladores/estadistica/modelos/nivel_04/e58_normal.py — la normal y la tipificación (sección IV).

X ~ N(μ, σ²). Toda pregunta se traduce a la normal estándar con Z = (X − μ)/σ:
  P(a < X < b) = Φ((b−μ)/σ) − Φ((a−μ)/σ)        cuantil: x_q = μ + σ·Φ⁻¹(q)
La regla 68-95-99,7 es la misma para cualquier μ y σ. Reúne los temas e58 (normal) y e60 (normal estándar y
tipificación) del temario; la descriptiva de la regla está en e28.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config


def _leer(p):
    return p["mu"], p["sigma"], min(p["a"], p["b"]), max(p["a"], p["b"])


def _prob(mu, sd, a, b):
    return D.cdf_normal(b, mu, sd) - D.cdf_normal(a, mu, sd)


def _resultados(p):
    mu, sd, a, b = _leer(p)
    return {"z de a": (a - mu) / sd,
            "z de b": (b - mu) / sd,
            "P(a < X < b)": _prob(mu, sd, a, b),
            "P(X > b)": D.cdf_normal(-(b - mu) / sd),
            "rango percentil de b": 100 * D.cdf_normal(b, mu, sd),
            "percentil q": mu + sd * D.cuantil_normal(p["q"] / 100),
            "P(μ − σ < X < μ + σ)": _prob(mu, sd, mu - sd, mu + sd),
            "P(|X − μ| > 2σ)": 2 * D.cdf_normal(-2.0)}


def _curvas(p):
    mu, sd, a, b = _leer(p)
    x = np.linspace(min(mu - 4 * sd, a), max(mu + 4 * sd, b), 320)
    y = D.normal(x, mu, sd)
    r = _resultados(p)
    ab = np.linspace(a, b, 120)
    xa = np.concatenate([[a], ab, [b], [a]])
    ya = np.concatenate([[0.0], D.normal(ab, mu, sd), [0.0], [0.0]])
    return {"lineas": {"referencia $N(100, 15^2)$": (x, D.normal(x, 100, 15), config.GRIS),
                       f"densidad $N({mu:g}, {sd:g}^2)$": (x, y, config.AZUL2),
                       "contorno del área entre a y b": (xa, ya, config.ROJO)},
            "puntos": [(r["percentil q"], float(D.normal(r["percentil q"], mu, sd)), f"P{p['q']:.0f} = {r['percentil q']:.1f}")],
            "anotacion": (f"z de a = {r['z de a']:.2f},  z de b = {r['z de b']:.2f}\n"
                          f"P({a:g} < X < {b:g}) = {r['P(a < X < b)']:.4f}")}


def _ecuaciones_calibradas(p):
    mu, sd, a, b = _leer(p)
    r = _resultados(p)
    return [f"f(x) = \\frac{{1}}{{\\sqrt{{2\\pi}}\\,({sd:g})}}\\,e^{{-(x-{mu:g})^2/2({sd:g})^2}}",
            f"z_a = \\frac{{{a:g} - {mu:g}}}{{{sd:g}}} = {r['z de a']:.2f}, \\quad z_b = \\frac{{{b:g} - {mu:g}}}{{{sd:g}}} = {r['z de b']:.2f}",
            f"P({a:g} < X < {b:g}) = \\Phi({r['z de b']:.2f}) - \\Phi({r['z de a']:.2f}) = {r['P(a < X < b)']:.4f}",
            f"x_{{{p['q'] / 100:.2f}}} = {mu:g} + {sd:g}\\,({D.cuantil_normal(p['q'] / 100):.3f}) = {r['percentil q']:.1f}"]


_P0 = {"mu": 100.0, "sigma": 15.0, "a": 90.0, "b": 125.0, "q": 95.0}


def _v_tabla():
    """Newbold: Φ(1,25) = 0,8944; y la cartera N(500, 15²), P(485 < X < 530) = 0,8185 (él resta dos colas de tabla)."""
    f, cartera = D.cdf_normal(1.25), _prob(500, 15, 485, 530)
    return abs(f - 0.8944) < 5e-5 and abs(cartera - 0.8185) < 1e-4, \
        f"Φ(1,25) = {f:.4f} (0,8944) y P(−1 < Z < 2) = {cartera:.4f} (0,8185), las cifras de Newbold"


def _v_integral():
    """La densidad integrada por Simpson frente a Φ, para varias μ y σ."""
    peor = 0.0
    for mu, sd, a, b in ((100, 15, 90, 125), (0, 1, -1.96, 1.96), (50, 4, 40, 61)):
        x = np.linspace(a, b, 2001)
        y, h = D.normal(x, mu, sd), x[1] - x[0]
        simpson = float(h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()))
        peor = max(peor, abs(simpson - _prob(mu, sd, a, b)))
    return peor < 1e-10, f"el área por Simpson coincide con Φ(z_b) − Φ(z_a) (error máximo {peor:.0e})"


def _v_regla():
    peor = 0.0
    for mu, sd in ((100, 15), (0, 1), (-3, 40)):
        for k, v in ((1, 0.682689), (2, 0.954500), (3, 0.997300)):
            peor = max(peor, abs(_prob(mu, sd, mu - k * sd, mu + k * sd) - v))
    return peor < 1e-6, f"68,27 - 95,45 - 99,73% dentro de ±1, ±2 y ±3σ, sea cual sea la media y la desviación (error {peor:.0e})"


def _v_lineal():
    """Suma de normales independientes: N(μ₁+μ₂, σ₁²+σ₂²); simulación contra Φ con distancia de Kolmogórov."""
    g = np.random.default_rng(58)
    s = np.sort(g.normal(60, 9, 40000) + g.normal(40, 12, 40000))
    f = D.cdf_normal(s, 100, 15)
    m = len(s)
    ks = float(max((np.arange(1, m + 1) / m - f).max(), (f - np.arange(m) / m).max()))
    return ks < 1.95 / math.sqrt(m), \
        f"N(60, 9²) + N(40, 12²) = N(100, 15²): distancia de Kolmogórov {ks:.4f} con 40 000 sumas (límite al 99,9%: {1.95 / math.sqrt(m):.4f})"


def _v_cuantil():
    peor = max(abs(D.cdf_normal(D.cuantil_normal(q)) - q) for q in (0.001, 0.025, 0.5, 0.9, 0.975, 0.999))
    z = D.cuantil_normal(0.975)
    return peor < 1e-9 and abs(z - 1.959964) < 1e-6, f"Φ(Φ⁻¹(q)) = q (error {peor:.0e}) y el cuantil 0,975 es {z:.6f} (1,96)"


MODELO = Modelo(
    id="e58", nivel=4, nombre="La normal y la tipificación",
    xlabel="Valor de $X$", ylabel="Densidad",
    parametros=[
        Parametro("mu", _P0["mu"], 60, 140, 1, "Media μ", grupo="distribución", definicion="centro de la campana: traslada la curva"),
        Parametro("sigma", _P0["sigma"], 5, 40, 1, "Desviación σ", grupo="distribución",
                  definicion="ancho de la campana: la baja y la ensancha sin cambiar el área"),
        Parametro("a", _P0["a"], 20, 180, 1, "Extremo a", grupo="pregunta", definicion="extremo inferior del intervalo"),
        Parametro("b", _P0["b"], 20, 180, 1, "Extremo b", grupo="pregunta", definicion="extremo superior del intervalo"),
        Parametro("q", _P0["q"], 1, 99, 1, "Percentil q", grupo="pregunta", unidad="%",
                  definicion="se busca el valor que deja por debajo el q% de la distribución"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Con solo una media y una desviación, ¿cómo se calcula la probabilidad de cualquier intervalo y cuán raro es un valor?",
        contexto="De Moivre dio con la curva a comienzos del siglo XVIII, al aproximar la binomial con p = 1/2; Laplace (1812) la llevó "
                 "a cualquier p y la dio a conocer. Su ventaja práctica es que una sola tabla, la de Z, sirve para todas.",
        autores="De Moivre (siglo XVIII) y Laplace (1812), según Larsen y Marx (p. 239).",
        supuestos=["X es exactamente normal: simétrica, con colas que decaen como exp(−z²/2).", "μ y σ son conocidas."],
        variables=[("X", "variable normal"), ("μ, σ", "media y desviación — exógenas"), ("Z", "X tipificada: cuántas σ la separan de μ"),
                   ("Φ, φ, Φ⁻¹", "función de distribución y densidad de Z, y cuantiles")],
        ecuaciones=[
            Ecuacion("f(x) = \\frac{1}{\\sqrt{2\\pi\\sigma^2}}\\,e^{-(x-\\mu)^2/2\\sigma^2}", "densidad normal",
                     "μ la traslada y σ la ensancha; el área total es 1",
                     Fuente(715, "212", 236, "podemos definir la distribución normal utilizando la notación", "densidad"), "(6.11)", relacion="literal"),
            Ecuacion("P(a < X < b) = F\\left(\\frac{b-\\mu}{\\sigma}\\right) - F\\left(\\frac{a-\\mu}{\\sigma}\\right)", "probabilidad de un intervalo",
                     "tipificar y restar dos valores de la tabla de Z = (X − μ)/σ",
                     Fuente(715, "217", 241, "Cómo se hallan las probabilidades de variables aleatorias distribuidas normalmente", "el método"), "(6.14)", relacion="literal",
                     notacion="F → Φ"),
            Ecuacion("X = \\mu + \\sigma Z", "escala y traslado",
                     "toda normal sale de la estándar; el percentil q es μ + σ·Φ⁻¹(q)",
                     Fuente(9802, "235", 252, "by a location-scale transformation (shifting and scaling)", "la normal general"), "Definition 5.4.3", relacion="literal")],
        derivacion=["P(X \\leq x) = P\\left(\\frac{X-\\mu}{\\sigma} \\leq \\frac{x-\\mu}{\\sigma}\\right) = \\Phi\\left(\\frac{x-\\mu}{\\sigma}\\right)",
                    "f(x) = \\frac{d}{dx}\\,\\Phi\\left(\\frac{x-\\mu}{\\sigma}\\right) = \\frac{1}{\\sigma}\\,\\varphi\\left(\\frac{x-\\mu}{\\sigma}\\right) = \\frac{1}{\\sqrt{2\\pi\\sigma^2}}\\,e^{-(x-\\mu)^2/2\\sigma^2}",
                    "\\Phi(-z) = 1 - \\Phi(z)",
                    "\\Phi\\left(\\frac{x_q-\\mu}{\\sigma}\\right) = q \\;\\Rightarrow\\; x_q = \\mu + \\sigma\\,\\Phi^{-1}(q)"],
        intuicion="Decir que alguien está a 1,67 desviaciones sobre la media dice lo mismo en estaturas que en notas. Por eso basta "
                  "una tabla. Lo que la campana no perdona son las colas: pasar de 2 a 4 desviaciones divide la probabilidad entre "
                  "unas 700.",
        equilibrio="La probabilidad de estar a menos de kσ de μ solo depende de k. La suma de normales independientes "
                   "es normal, con la suma de las medias y la de las varianzas.",
        limitaciones=["Muchas variables no son normales: ingresos (asimétricos), rendimientos financieros (colas pesadas, e31).",
                      "La normal da probabilidad positiva a valores imposibles (estaturas negativas), aunque ínfima.",
                      "Con σ estimada en una muestra pequeña, la que corresponde es la t (e61). Valores ilustrativos."],
        evolucion="La regla empírica como descripción está en e28. Aparece como límite de la binomial (e50) y de la media (e67); de "
                  "ella nacen la χ², la t y la F (e61), y con ella se construyen intervalos (e91) y pruebas (e99).",
        fuentes=[Fuente(542, "239", 250, "Early in the eighteenth century, Abraham DeMoivre proved that areas", "el contexto histórico"),
                 Fuente(9802, "236", 253, "we start from the definition F (x) = P (X ≤ x), standardize",
                        "la tipificación y la regla 68-95-99,7"),
                 Fuente(715, "215", 239, "en la citada tabla vemos que la probabilidad acumulada de un valor", "el uso de la tabla: Φ(1,25)"),
                 Fuente(715, "217", 241, "La probabilidad del intervalo indicado es, pues, 0,8185", "el ejemplo resuelto de la cartera")],
        graficos=[FuenteGrafica("reproduce", Fuente(715, "213", 237, "Efectos de",
                                           "dos normales con distinta media o varianza"),
                                "Figura 6.9", ejes="x (x) y densidad f(x) (y)",
                                como="la normal de los parámetros y la de referencia; se contornea el área entre a y b, como en la Figura 6.17 (p. 217)")],
    ),
    escenarios=[
        Escenario("una_sigma", "el intervalo de ±1σ", {"a": 85.0, "b": 115.0},
                  "Entre 85 y 115 está el 68,3%: los z son −1 y 1 y el resultado no depende de μ ni de σ.",
                  cadena=["a = μ − σ, b = μ + σ", "z = −1 y 1", "Φ(1) − Φ(−1)", "0,683"],
                  fuente=Fuente(9802, "236", 253, "The 68-95-99.7% rule tells us that these probabilities are what the name suggests", "regla del 68%")),
        Escenario("mas_dispersion", "la desviación sube a 25", {"sigma": 25.0},
                  "La misma franja abarca menos desviaciones: la probabilidad baja de 0,70 a 0,50 y el percentil 95 sube de 125 a "
                  "141.", cadena=["↑σ", "z de a y de b se acercan a 0", "↓P(a < X < b)", "↑percentil 95"],
                  fuente=Fuente(715, "212", 236, "las dos funciones de densidad tienen la misma media, pero diferentes varianzas", "más varianza")),
        Escenario("se_traslada", "la media sube a 115", {"mu": 115.0},
                  "La curva entera se mueve 15 a la derecha: 125 pasa de 1,67 a 0,67 desviaciones y deja de ser raro. La franja "
                  "de 90 a 125 sigue valiendo 0,70 porque sus z pasan de −0,67 y 1,67 a −1,67 y 0,67.",
                  cadena=["↑μ", "z de b de 1,67 a 0,67", "P(X > 125) de 0,05 a 0,25", "el percentil 95 sube 15"],
                  fuente=Fuente(715, "213", 237, "Dos distribuciones normales que tienen diferentes medias", "otra media")),
    ],
    verificaciones=[
        Verificacion("las cifras de Newbold (0,8944 y 0,8185)", _v_tabla),
        Verificacion("el área por integración numérica", _v_integral),
        Verificacion("regla 68-95-99,7 para cualquier μ y σ", _v_regla),
        Verificacion("suma de normales independientes", _v_lineal),
        Verificacion("cuantiles: Φ(Φ⁻¹(q)) = q", _v_cuantil),
    ],
)

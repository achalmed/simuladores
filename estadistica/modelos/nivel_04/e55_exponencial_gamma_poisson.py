"""simuladores/estadistica/modelos/nivel_04/e55_exponencial_gamma_poisson.py — tiempos de espera (sección IV).

Un proceso de Poisson de tasa λ, visto de dos maneras:
  conteo en t:  N(t) ~ Poisson(λt)           espera hasta el r-ésimo suceso:  T_r ~ gamma(r, λ)
  dualidad:     {T_r > t} = {N(t) < r}       r = 1: exponencial, sin memoria: P(T > s+t | T > s) = P(T > t)
Reúne los temas e55 (exponencial) y e56 (gamma) del temario; la Poisson (e53) como conteo en el tiempo.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config


def _leer(p):
    return p["lam"], int(round(p["r"])), p["t"], p["s"]


def _sobrevive(t, r, lam):
    """P(T_r > t), por la dualidad con la Poisson: Σ_{j<r} e^{−λt}(λt)^j/j!."""
    m = lam * np.asarray(t, float)
    j = np.arange(r)
    with np.errstate(divide="ignore", invalid="ignore"):
        ln = j * np.log(np.atleast_1d(m)[:, None]) - np.atleast_1d(m)[:, None] - D.lgamma(j + 1.0)[None, :]
    ln[np.isnan(ln)] = -np.atleast_1d(m)[:, None].repeat(r, 1)[np.isnan(ln)]          # 0·ln 0 = 0
    v = np.exp(ln).sum(axis=1)
    return v if np.ndim(t) else float(v[0])


def _resultados(p):
    lam, r, t, s = _leer(p)
    return {"P(T_r > t) = P(N(t) < r)": _sobrevive(t, r, lam),
            "media de T_r = r/λ": r / lam,
            "desviación de T_r = √r/λ": math.sqrt(r) / lam,
            "mediana de T_r": D.cuantil_gamma(0.5, float(r), 1 / lam),
            "media de N(t) = λt": lam * t,
            "P(N(t) = 0)": math.exp(-lam * t),
            "P(T_r > s + t | T_r > s)": _sobrevive(s + t, r, lam) / _sobrevive(s, r, lam)}


def _curvas(p):
    lam, r, t, s = _leer(p)
    x = np.linspace(0, max(1.15 * (s + t), (r + 4 * math.sqrt(r)) / lam), 300)
    res = _resultados(p)
    return {"lineas": {f"densidad gamma de $T_{{{r}}}$": (x, D.pdf_gamma(x, float(r), 1 / lam), config.AZUL2),
                       "densidad exponencial de $T_1$": (x, lam * np.exp(-lam * x), config.GRIS),
                       f"acumulada $P(T_{{{r}}} \\leq x)$": (x, 1 - _sobrevive(x, r, lam), config.ROJO)},
            "puntos": [(t, 1 - res["P(T_r > t) = P(N(t) < r)"], f"P = {1 - res['P(T_r > t) = P(N(t) < r)']:.3f}")],
            "anotacion": (f"tasa λ = {lam:g} por hora, suceso r = {r}\n"
                          f"espera media {r / lam:.2f} h;  en {t:g} h llegan {lam * t:.2f}\n"
                          f"P(esperar {t:g} h más tras {s:g} h) = {res['P(T_r > s + t | T_r > s)']:.3f}")}


def _ecuaciones_calibradas(p):
    lam, r, t, s = _leer(p)
    res = _resultados(p)
    return [f"N({t:g}) \\sim \\mathrm{{Poisson}}({lam * t:.2f}), \\quad P(N=0) = {res['P(N(t) = 0)']:.3f}",
            f"P(T_{{{r}}} > {t:g}) = \\sum_{{j=0}}^{{{r - 1}}} e^{{-{lam * t:.2f}}}\\,\\frac{{{lam * t:.2f}^j}}{{j!}} = {res['P(T_r > t) = P(N(t) < r)']:.3f}",
            f"f(y) = \\frac{{{lam:g}^{{{r}}}}}{{\\Gamma({r})}}\\,y^{{{r - 1}}}\\,e^{{-{lam:g}y}}",
            f"P(T_1 \\geq {s:g} + {t:g} \\,|\\, T_1 \\geq {s:g}) = P(T_1 \\geq {t:g}) = {res['P(N(t) = 0)']:.3f}"]


_P0 = {"lam": 2.0, "r": 2.0, "t": 1.0, "s": 0.5}


def _v_dualidad():
    peor = 0.0
    for lam, r, t in ((2, 1, 1), (2, 2, 1), (0.5, 4, 6), (6, 10, 2)):
        gamma = 1 - D.cdf_gamma(t, float(r), 1 / lam)
        peor = max(peor, abs(gamma - _sobrevive(t, r, lam)))
    return peor < 1e-12, f"P(T_r > t) por la gamma incompleta = P(N(t) < r) por la Poisson (error máximo {peor:.0e})"


def _v_bombas():
    """Larsen y Marx, ejemplo 4.6.1: dos bombas, λ = 0,01 por hora, P(T₂ ≤ 50) = 0,09."""
    v = 1 - _sobrevive(50.0, 2, 0.01)
    return abs(v - 0.09) < 0.0005, f"bombas de combustible de Larsen y Marx: P(T₂ ≤ 50) = {v:.4f} (publican 0,09)"


def _v_memoria():
    peor = max(abs(_sobrevive(s + 1.0, 1, 2.0) / _sobrevive(s, 1, 2.0) - _sobrevive(1.0, 1, 2.0)) for s in (0.1, 0.5, 2.0))
    v = _sobrevive(1.5, 3, 2.0) / _sobrevive(0.5, 3, 2.0)
    return peor < 1e-12 and v < _sobrevive(1.0, 3, 2.0) - 0.05, \
        (f"sin memoria solo si r = 1 (error {peor:.0e}); con r = 3, haber esperado media hora baja P(una hora más) de "
         f"{_sobrevive(1.0, 3, 2.0):.3f} a {v:.3f}")


def _v_simulacion():
    """Un proceso hecho solo con esperas exponenciales: conteos de Poisson y esperas gamma."""
    lam, t, n = 2.0, 1.5, 40000
    g = np.random.default_rng(55).exponential(1 / lam, size=(n, 20))
    llegadas = np.cumsum(g, axis=1)
    conteo = (llegadas <= t).sum(axis=1)
    ee = math.sqrt(lam * t / n)
    t3 = llegadas[:, 2]
    q = _sobrevive(t, 3, lam)
    ok = abs(conteo.mean() - lam * t) < 4 * ee and abs(conteo.var() / (lam * t) - 1) < 4 * math.sqrt((2 + 1 / (lam * t)) / n)
    ok = ok and abs(float(np.mean(t3 > t)) - q) < 4 * math.sqrt(q * (1 - q) / n) and abs(t3.var() / (3 / lam ** 2) - 1) < 4 * math.sqrt(4 / n)
    return ok, (f"40 000 procesos con esperas exponenciales: conteo en 1,5 h con media {conteo.mean():.3f} y varianza "
                f"{conteo.var():.3f} (λt = 3, las dos), y P(T₃ > 1,5) = {float(np.mean(t3 > t)):.3f} frente a {q:.3f}")


def _v_minimo():
    """El mínimo de exponenciales independientes es exponencial con la suma de las tasas; r grande ≈ normal."""
    x = np.random.default_rng(56).exponential(1, size=(100000, 2)) / np.array([1.0, 3.0])
    m = x.min(axis=1)
    z = np.linspace(-2, 2, 41)
    r = 400.0
    dif = float(np.max(np.abs(D.cdf_gamma(r + z * math.sqrt(r), r) - D.cdf_normal(z))))
    return abs(m.mean() - 0.25) < 4 * 0.25 / math.sqrt(1e5) and dif < 0.01, \
        f"el mínimo de exponenciales de tasas 1 y 3 tiene media {m.mean():.4f} = 1/4; con r = 400 la gamma dista {dif:.4f} de la normal"


MODELO = Modelo(
    id="e55", nivel=4, nombre="Exponencial, gamma y Poisson: contar sucesos y esperarlos",
    xlabel="Tiempo de espera $x$ (horas)", ylabel="Densidad o probabilidad",
    parametros=[
        Parametro("lam", _P0["lam"], 0.2, 3, 0.1, "Tasa λ", grupo="proceso", unidad="sucesos por hora",
                  definicion="cuántos sucesos llegan por hora en promedio"),
        Parametro("r", _P0["r"], 1, 10, 1, "Suceso que se espera, r", grupo="espera", unidad="sucesos",
                  definicion="T_r es el tiempo hasta el r-ésimo suceso; con r = 1 es la exponencial"),
        Parametro("t", _P0["t"], 0.1, 6, 0.1, "Tiempo t", grupo="espera", unidad="horas",
                  definicion="ventana en la que se cuenta o plazo que se pregunta si la espera supera"),
        Parametro("s", _P0["s"], 0, 3, 0.1, "Tiempo ya esperado s", grupo="espera", unidad="horas",
                  definicion="lo que ya se lleva esperando sin que llegue el r-ésimo suceso"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si los clientes llegan al azar a razón de dos por hora, ¿cuántos llegarán en una hora, cuánto tardará el segundo, "
                 "y sirve de algo haber esperado ya?",
        contexto="La Poisson nació como aproximación de la binomial (Poisson, 1837); Bortkiewicz (1898), con los soldados de la "
                 "caballería prusiana muertos por coces, mostró que sirve por sí sola para contar sucesos. Contar (Poisson) y esperar "
                 "(exponencial, gamma) son dos lecturas del mismo fenómeno: decir que el suceso r no ha llegado en t es decir que "
                 "hasta t hubo menos de r sucesos.",
        autores="Poisson (1837) y Bortkiewicz (1898), según Larsen y Marx (pp. 222 y 227).",
        supuestos=["Los sucesos llegan de uno en uno, a tasa constante λ.",
                   "Lo que pasa en intervalos que no se solapan es independiente.",
                   "El origen del tiempo no importa (proceso estacionario)."],
        variables=[("N(t)", "sucesos en t horas — aleatoria, discreta"), ("T_r", "tiempo hasta el r-ésimo — aleatoria, continua"),
                   ("λ, r, t, s", "tasa, suceso, plazo y tiempo ya esperado — exógenas")],
        ecuaciones=[
            Ecuacion("P(N_t = k) = \\frac{e^{-\\lambda t}(\\lambda t)^k}{k!}", "conteo de Poisson",
                     "las llegadas en un intervalo de largo t",
                     Fuente(9802, "244", 261, "A process of arrivals in continuous time is called a Poisson process", "proceso de Poisson"), "Definition 5.6.1", relacion="algebra",
                     pasos="de la condición 1, N_t ~ Pois(λt), con la masa de Poisson, e^{−λ}λ^k/k! (Definition 4.7.1 de la obra), puesto λt en lugar de λ",
                     notacion="N_t → N(t)"),
            Ecuacion("T_n > t \\iff N_t < n", "dualidad conteo-espera",
                     "el suceso n no ha llegado si y solo si hubo menos de n",
                     Fuente(9802, "245", 262, "We call this the count-time duality", "dualidad"), "s. n.", relacion="literal",
                     notacion="n → r"),
            Ecuacion("f_Y(y) = \\frac{\\lambda^r}{\\Gamma(r)}\\,y^{r-1}e^{-\\lambda y}, \\quad y > 0", "gamma",
                     "la espera hasta el r-ésimo suceso; r = 1 es la exponencial",
                     Fuente(542, "272", 283, "the random variable Y is said to have the gamma pdf", "densidad gamma"), "Definition 4.6.2", relacion="literal",
                     notacion="Y → T_r"),
            Ecuacion("P(X \\geq s + t \\,|\\, X \\geq s) = P(X \\geq t)", "falta de memoria",
                     "haber esperado s no cambia lo que falta",
                     Fuente(9802, "240", 257, "A continuous distribution is said to have the memoryless property if", "falta de memoria"), "Definition 5.5.2", relacion="literal",
                     notacion="X → T₁")],
        derivacion=["P(T_1 > t) = P(N(t) = 0) = e^{-\\lambda t}",
                    "f_{T_1}(t) = -\\frac{d}{dt}\\,e^{-\\lambda t} = \\lambda e^{-\\lambda t}",
                    "P(T_r > t) = P(N(t) < r) = \\sum_{j=0}^{r-1} e^{-\\lambda t}\\frac{(\\lambda t)^j}{j!}",
                    "\\frac{P(T_1 > s+t)}{P(T_1 > s)} = \\frac{e^{-\\lambda(s+t)}}{e^{-\\lambda s}} = e^{-\\lambda t}"],
        intuicion="Que no haya llegado nadie en media hora no acerca al siguiente: la exponencial no acumula paciencia. Sí la acumula "
                  "la espera del tercer suceso, porque en ese tiempo pueden haber llegado los dos primeros.",
        equilibrio="Media y varianza del conteo son iguales (λt); si en los datos la varianza es mayor, el proceso no es de Poisson. "
                   "La espera media es r/λ y, al crecer r, la gamma se vuelve normal.",
        limitaciones=["Las llegadas reales tienen horas punta y grupos: la tasa no es constante.",
                      "Las personas y las máquinas que envejecen tienen memoria: la exponencial no las describe.",
                      "Calibración ilustrativa."],
        evolucion="La Poisson llega como límite de la binomial (e50) y aquí como conteo en el tiempo. La gamma con r = k/2 y λ = 1/2 "
                  "es la χ² (e61); el promedio de muchas esperas se vuelve normal (e67).",
        fuentes=[Fuente(542, "227", 238, "that would quickly transform Poisson’s", "Bortkiewicz (1898)"),
                 Fuente(9802, "245", 262, "We call this the count-time duality", "la dualidad entre contar y esperar"),
                 Fuente(9802, "240", 257, "the success isn’t any more likely to arrive soon", "la falta de memoria"),
                 Fuente(542, "271", 282, "the primary pump and its backup would not remain operable", "la gamma como segunda espera (0,09)"),
                 Fuente(715, "232", 256, "el tiempo medio entre las ocurrencias es 1", "la exponencial y su enlace con la Poisson")],
        graficos=[FuenteGrafica("reproduce", Fuente(9802, "389", 406, "Gamma PDFs for various values of a and",
                                           "densidades gamma"),
                                "FIGURE 8.7", ejes="x (x) y densidad (y)",
                                como="la densidad de T_r, gamma(r, λ)"),
                  FuenteGrafica("reproduce", Fuente(9802, "239", 256, "Exponential r.v.s are defined to have support",
                                           "densidad y acumulada exponencial"),
                                "FIGURE 5.12", ejes="x (x); densidad y acumulada (y), en la obra en dos paneles",
                                como="la densidad exponencial de T₁ y la acumulada de T_r (con r = 1, la de la figura)")],
    ),
    escenarios=[
        Escenario("primer_suceso", "se espera solo el primero (r = 1)", {"r": 1.0},
                  "La espera es exponencial: lo más probable es que llegue pronto, la media es 0,5 h y haber esperado media hora no "
                  "cambia la probabilidad de esperar una hora más (0,135).",
                  cadena=["r de 2 a 1", "densidad decreciente", "sin memoria", "P(> 1 h más) = e⁻² = 0,135"],
                  fuente=Fuente(9802, "240", 257, "the success isn’t any more likely to arrive soon", "la exponencial sin memoria")),
        Escenario("quinto_suceso", "se espera el quinto (r = 5)", {"r": 5.0},
                  "La gamma se acampana: media 2,5 h y desviación 1,12 h. Haber esperado ya sí importa: tras media hora, la probabilidad de "
                  "esperar una hora más baja de 0,947 a 0,818.",
                  cadena=["↑r a 5", "suma de cinco esperas", "media 5/2 = 2,5 h", "asimetría menor que con r = 2"],
                  fuente=Fuente(9802, "389", 406, "Gamma PDFs for various values of a and", "la gamma de forma 5")),
        Escenario("tasa_alta", "tres sucesos por hora (λ = 3)", {"lam": 3.0},
                  "La espera media del segundo cae a 0,67 h y en una hora llegan 3: P(T₂ > 1) baja de 0,41 a 0,20.",
                  cadena=["↑λ", "↑λt", "↓P(N < 2)", "↓P(T₂ > 1)"],
                  fuente=Fuente(9802, "240", 257, "the faster the rate of arrivals λ, the shorter the average waiting time", "más tasa, menos espera")),
    ],
    verificaciones=[
        Verificacion("dualidad: gamma incompleta = suma de Poisson", _v_dualidad),
        Verificacion("las bombas de Larsen y Marx (0,09)", _v_bombas),
        Verificacion("sin memoria solo la exponencial", _v_memoria),
        Verificacion("el proceso simulado con esperas exponenciales", _v_simulacion),
        Verificacion("mínimo de exponenciales y límite normal de la gamma", _v_minimo),
    ],
)

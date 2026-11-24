"""simuladores/estadistica/modelos/nivel_04/e50_binomial_poisson_normal.py — binomial, Poisson y normal (sección IV).

X ~ Bin(n, p), el número de éxitos en n ensayos independientes, y sus dos aproximaciones:
  Poisson(np), buena si p es pequeña (error ≤ np²)
  N(np, np(1−p)), buena si np(1−p) es grande; mejor con corrección por continuidad P(X ≤ k) ≈ Φ((k + ½ − np)/√(npq))
Un modelo con escenarios en vez de cinco. Reúne los temas e50 (Bernoulli y binomial), e53 (Poisson), e69 (aproximación
normal, corrección por continuidad) y e70 (aproximación de Poisson) del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
from modelos import _figuras as F
import config


def _leer(p):
    n, k = int(round(p["n"])), int(round(p["k"]))
    return n, p["p"], min(k, n)


def _acumuladas(n, p):
    """(F binomial, F Poisson, Φ con corrección, Φ sin corrección) en k = 0…n."""
    k = np.arange(n + 1)
    mu, sd = n * p, math.sqrt(n * p * (1 - p))
    return (np.cumsum(D.pmf_binomial(k, n, p)), np.cumsum(D.pmf_poisson(k, mu)),
            D.cdf_normal((k + 0.5 - mu) / sd), D.cdf_normal((k - mu) / sd))


def _resultados(p):
    n, pr, k = _leer(p)
    b, po, nc, ns = _acumuladas(n, pr)
    return {"media np": n * pr,
            "varianza np(1−p)": n * pr * (1 - pr),
            "P(X ≤ k) binomial (exacta)": float(min(1.0, b[k])),
            "P(X ≤ k) Poisson": float(po[k]),
            "P(X ≤ k) normal con corrección": float(nc[k]),
            "P(X ≤ k) normal sin corrección": float(ns[k]),
            "error máximo de Poisson": float(np.max(np.abs(b - po))),
            "error máximo de la normal con corrección": float(np.max(np.abs(b - nc)))}


def _curvas(p):
    n, pr, k = _leer(p)
    mu, sd = n * pr, math.sqrt(n * pr * (1 - pr))
    lo, hi = max(0, int(math.floor(mu - 5 * sd - 1))), min(n, int(math.ceil(mu + 5 * sd + 1)))
    ks = np.arange(lo, hi + 1)
    peine = F.barras(ks, D.pmf_binomial(ks, n, pr))
    z = np.linspace(lo - 0.5, hi + 0.5, 200)
    r = _resultados(p)
    return {"lineas": {"histograma de la binomial": (*peine, config.AZUL2),
                       "Poisson($np$)": (ks, D.pmf_poisson(ks, mu), config.DORADO),
                       "normal $N(np, npq)$": (z, D.normal(z, mu, sd), config.ROJO)},
            "anotacion": (f"n = {n}, p = {pr:g}:  np = {mu:.1f},  npq = {sd * sd:.1f}\n"
                          f"$P(X \\leq {k})$: exacta {r['P(X ≤ k) binomial (exacta)']:.4f}\n"
                          f"Poisson {r['P(X ≤ k) Poisson']:.4f};  normal {r['P(X ≤ k) normal con corrección']:.4f}")}


def _ecuaciones_calibradas(p):
    n, pr, k = _leer(p)
    r = _resultados(p)
    return [f"P(X \\leq {k}) = \\sum_{{j=0}}^{{{k}}} \\binom{{{n}}}{{j}} {pr:g}^j\\,{1 - pr:g}^{{{n}-j}} = {r['P(X ≤ k) binomial (exacta)']:.4f}",
            f"\\text{{Poisson: }} \\lambda = {n}({pr:g}) = {n * pr:.2f}, \\quad P(X \\leq {k}) \\approx {r['P(X ≤ k) Poisson']:.4f}",
            f"\\text{{normal: }} \\Phi\\left(\\frac{{{k} + 0.5 - {n * pr:.2f}}}{{{math.sqrt(n * pr * (1 - pr)):.2f}}}\\right) = {r['P(X ≤ k) normal con corrección']:.4f}"]


_P0 = {"n": 20.0, "p": 0.3, "k": 6.0}


def _v_momentos():
    peor = 0.0
    for n, pr in ((1, 0.5), (20, 0.3), (200, 0.02), (150, 0.9)):
        k = np.arange(n + 1)
        b = D.pmf_binomial(k, n, pr)
        mu = float(np.sum(k * b))
        comb = max(abs(math.comb(n, j) * pr ** j * (1 - pr) ** (n - j) - b[j]) for j in (0, 1, n))
        peor = max(peor, abs(b.sum() - 1), abs(mu - n * pr), abs(float(np.sum((k - mu) ** 2 * b)) - n * pr * (1 - pr)), comb)
    return peor < 1e-9, f"las masas suman 1, con media np y varianza np(1−p), y coinciden con el coeficiente binomial (error {peor:.0e})"


def _v_vuelo():
    """Larsen y Marx, vuelo sobrevendido: n = 178, p = 0,9, P(169 ≤ X ≤ 178) ≈ 0,0192 con corrección."""
    mu, sd = 178 * 0.9, math.sqrt(178 * 0.09)
    aprox = D.cdf_normal((178.5 - mu) / sd) - D.cdf_normal((168.5 - mu) / sd)
    exacta = float(D.pmf_binomial(np.arange(169, 179), 178, 0.9).sum())
    sin = D.cdf_normal((178 - mu) / sd) - D.cdf_normal((169 - mu) / sd)
    b, _po, nc, ns = _acumuladas(178, 0.9)
    return abs(aprox - 0.0192) < 2e-4 and abs(exacta - 0.0133) < 1e-4 and np.max(np.abs(b - nc)) < np.max(np.abs(b - ns)) / 2, \
        (f"vuelo sobrevendido: normal con corrección {aprox:.4f} (publican 0,0192 con la tabla), exacta {exacta:.4f}. La corrección "
         f"reduce el error máximo de {np.max(np.abs(b - ns)):.3f} a {np.max(np.abs(b - nc)):.3f}, pero en esta cola asimétrica la "
         f"normal sin ella ({sin:.4f}) queda más cerca por azar")


def _v_leucemia():
    """Larsen y Marx, caso 4.2.1: n = 7076, λ = 1,75, P(X ≥ 8) = 0,00047."""
    k = np.arange(8)
    po = 1 - float(D.pmf_poisson(k, 1.75).sum())
    bi = 1 - float(D.pmf_binomial(k, 7076, 1.75 / 7076).sum())
    return abs(po - 0.00047) < 6e-6 and abs(po - bi) < 5e-6, f"P(X ≥ 8): Poisson {po:.5f} (publican 0,00047), binomial exacta {bi:.5f}"


def _v_le_cam():
    peor, decrece = 0.0, []
    for n, pr in ((20, 0.3), (200, 0.02), (50, 0.1), (100, 0.01)):
        b, po, _c, _s = _acumuladas(n, pr)
        peor = max(peor, float(np.max(np.abs(b - po))) / (n * pr * pr))
    for n in (10, 100, 1000):
        b, po, _c, _s = _acumuladas(n, 3.0 / n)
        decrece.append(float(np.max(np.abs(b - po))))
    return peor <= 1 and decrece[0] > decrece[1] > decrece[2] < 1e-3, \
        (f"el error de Poisson no pasa de np² (razón máxima {peor:.2f}) y con np = 3 fijo cae de {decrece[0]:.3f} a "
         f"{decrece[2]:.4f} al crecer n")


def _v_normal():
    """De Moivre-Laplace: el error cae como 1/√n; y la binomial con p = ½ es simétrica (mejor aún)."""
    e = {n: float(np.max(np.abs(np.subtract(*[_acumuladas(n, 0.3)[i] for i in (0, 2)])))) for n in (25, 100, 400)}
    razon = e[25] / e[100]
    sim = float(np.max(np.abs(np.subtract(*[_acumuladas(100, 0.5)[i] for i in (0, 2)]))))
    return 1.7 < razon < 2.3 and e[400] < e[100] and sim < e[100] / 10, \
        (f"error máximo de la normal con p = 0,3: {e[25]:.4f} (n = 25), {e[100]:.4f} (100), {e[400]:.4f} (400) — al cuadruplicar "
         f"n se divide entre {razon:.2f}; con p = 0,5 y n = 100 es {sim:.5f}")


MODELO = Modelo(
    id="e50", nivel=4, nombre="Binomial, Poisson y normal: cuándo se parecen",
    xlabel="Número de éxitos $k$", ylabel="Probabilidad",
    parametros=[
        Parametro("n", _P0["n"], 1, 200, 1, "Ensayos n", grupo="binomial", unidad="ensayos",
                  definicion="cuántas veces se repite el experimento, con la misma p y de forma independiente"),
        Parametro("p", _P0["p"], 0.01, 0.99, 0.01, "Probabilidad de éxito p", grupo="binomial",
                  definicion="probabilidad de éxito en cada ensayo"),
        Parametro("k", _P0["k"], 0, 200, 1, "Umbral k", grupo="pregunta", unidad="éxitos",
                  definicion="se calcula P(X ≤ k); si k supera a n, se toma n"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuándo se puede sustituir la binomial por una Poisson, cuándo por una normal y cuándo por ninguna?",
        contexto="Las sumas de la binomial eran imposibles de hacer a mano, y eso movió a buscar aproximaciones. De Moivre encontró a "
                 "comienzos del siglo XVIII la curva normal para p = 1/2 y Laplace la llevó a cualquier p (1812); Poisson (1837) dio "
                 "la otra, para n grande y p pequeña. Hoy la binomial se calcula exacta, pero las aproximaciones explican por qué un "
                 "conteo raro se trata como Poisson y una proporción como normal.",
        autores="De Moivre (siglo XVIII), Laplace (1812) y Poisson (1837), según Larsen y Marx (pp. 222 y 239).",
        supuestos=["Ensayos independientes con la misma probabilidad de éxito.", "Solo dos resultados por ensayo.",
                   "n fijado de antemano."],
        variables=[("X", "número de éxitos — aleatoria"), ("n, p", "ensayos y probabilidad de éxito — exógenas"),
                   ("λ = np", "media de la Poisson que aproxima"), ("Φ", "distribución normal estándar")],
        ecuaciones=[
            Ecuacion("P(X=k) = \\binom{n}{k} p^k (1-p)^{n-k}", "binomial",
                     "cuántos órdenes hay con k éxitos, por la probabilidad de cada uno",
                     Fuente(9802, "113", 130, "Using the story definition of the Binomial, let’s find its PMF", "binomial"), "Theorem 3.3.5", relacion="literal"),
            Ecuacion("\\lim_{n\\to\\infty,\\; p\\to 0,\\; np\\ \\mathrm{const.}} \\binom{n}{k} p^k (1-p)^{n-k} = \\frac{e^{-np}(np)^k}{k!}", "límite de Poisson",
                     "con n grande, p pequeña y np fijo: solo importa la media λ = np",
                     Fuente(542, "222", 233, "in such a way that λ = np remains constant, then"), "4.2.1", relacion="literal"),
            Ecuacion("P(a \\leq X \\leq b) \\approx \\Phi\\left(\\frac{b + 0.5 - np}{\\sqrt{np(1-p)}}\\right) - \\Phi\\left(\\frac{a - 0.5 - np}{\\sqrt{np(1-p)}}\\right)", "normal con corrección por continuidad",
                     "cada entero ocupa el intervalo de ancho 1 centrado en él",
                     Fuente(542, "242", 253, "is called the continuity correction", "aproximación normal"), "Theorem 4.3.1", relacion="literal",
                     notacion="F_Z → Φ; con a = 0, el límite inferior se omite")],
        derivacion=["P(X=k) = \\binom{n}{k}\\left(\\frac{\\lambda}{n}\\right)^k\\left(1-\\frac{\\lambda}{n}\\right)^{n-k}, \\quad p = \\frac{\\lambda}{n}",
                    "= \\frac{\\lambda^k}{k!}\\,\\frac{n(n-1)\\cdots(n-k+1)}{n^k}\\left(1-\\frac{\\lambda}{n}\\right)^{n-k}",
                    "\\to \\frac{\\lambda^k}{k!}\\, e^{-\\lambda} \\quad (n \\to \\infty)",
                    "P(X \\leq b) \\approx \\Phi\\left(\\frac{b + 0.5 - np}{\\sqrt{np(1-p)}}\\right) \\quad (a = 0: \\text{ sin límite inferior})"],
        intuicion="La Poisson olvida que el número de éxitos tiene un tope, n: vale si los éxitos son raros. La normal olvida que la "
                  "variable es entera y asimétrica: vale si hay muchos éxitos y muchos fracasos. La normal pierde con p extrema; "
                  "la Poisson, con p moderada.",
        equilibrio="Con np fijo, el error de la Poisson se anula al crecer n; en los casos comprobados no pasa de np². El de la normal "
                   "cae como 1/√n y es mayor cuanto más lejos está p de 1/2. Larsen y Marx dan como regla práctica usarla si n > 9p/(1−p) y "
                   "n > 9(1−p)/p: el modelo de partida (p = 0,3) pide n > 21 y tiene 20.",
        limitaciones=["Con n pequeño ninguna de las dos es buena (con n = 5 y p = 0,2 ambas llegan a fallar por 0,04): hay que usar la exacta.",
                      "La varianza de la Poisson (np) exagera la de la binomial (npq).",
                      "Sin independencia o con p variable la binomial misma deja de valer (sobredispersión)."],
        evolucion="Concreta la variable discreta (e45). La Poisson como conteo en el tiempo está en e55; el límite normal es un caso "
                  "del teorema central del límite (e67) y sostiene el intervalo para la proporción (e91).",
        fuentes=[Fuente(542, "239", 250, "Early in the eighteenth century, Abraham DeMoivre proved that areas", "el contexto histórico"),
                 Fuente(542, "242", 253, "As a rule of thumb, the DeMoivre-Laplace limit should be used", "la regla n > 9p/(1−p) y n > 9(1−p)/p"),
                 Fuente(9802, "182", 199, "This provides the basis for the Poisson approximation to the Binomial distribution",
                        "el límite de Poisson con np fijo"),
                 Fuente(542, "242", 253, "is called the continuity correction", "la aproximación normal y la corrección por continuidad"),
                 Fuente(542, "226", 237, "the accuracy of the Poisson limit when n is as small as one hundred",
                        "el ejemplo de la leucemia (0,00047)")],
        graficos=[FuenteGrafica("reproduce", Fuente(723, "237", 261, "muestran los histogramas binomiales de probabilidad para",
                                           "histograma binomial y normal de aproximación"),
                                "FIGURA 6.18", ejes="número de éxitos (x) y probabilidad p(x) (y)",
                                como="el histograma de la binomial y la curva normal con su media y su desviación"),
                  FuenteGrafica("deriva", Fuente(9802, "182", 199, "This provides the basis for the Poisson approximation to the Binomial distribution",
                                           "la Poisson que aproxima"),
                                "Theorem 4.8.3", ejes="número de éxitos (x) y probabilidad (y)",
                                como="los valores de la Poisson(np) unidos por una línea",
                                busqueda=[9802, 250, 542, 383, 733, 715, 896, 723, 11085])],
    ),
    escenarios=[
        Escenario("sucesos_raros", "muchos ensayos y éxito raro (n = 100, p = 0,01)", {"n": 100.0, "p": 0.01, "k": 1.0},
                  "np = 1: la Poisson calca la binomial y la normal se equivoca, porque la distribución es asimétrica y está pegada "
                  "al cero.", cadena=["↑n, ↓p con np = 1", "np² = 0,01: cota pequeña", "Poisson ≈ exacta", "normal demasiado simétrica"],
                  fuente=Fuente(542, "223", 234, "in the former, n is set equal to 5—in the latter, to 100", "n = 100, p = 1/100")),
        Escenario("muchos_exitos", "muchos ensayos y p = 0,5 (n = 100)", {"n": 100.0, "p": 0.5, "k": 50.0},
                  "np = 50 y npq = 25: la normal es excelente y la Poisson es demasiado ancha, porque su varianza es 50 y no 25.",
                  cadena=["↑n con p = 0,5", "asimetría nula", "normal ≈ exacta", "Poisson: varianza np > npq"],
                  fuente=Fuente(715, "227", 251, "Comparación de las aproximaciones binomial y normal", "n = 100 y P = 0,50")),
        Escenario("muestra_chica", "pocos ensayos (n = 5, p = 0,2)", {"n": 5.0, "p": 0.2, "k": 1.0},
                  "Aquí np = 1, como en los sucesos raros, pero con cinco ensayos el error máximo es 0,040 con las dos, unas veinte veces el de la "
                  "Poisson con n = 100 (0,002). En k = 1 la Poisson da 0,736 y la exacta es 0,737: la coincidencia depende de k.",
                  cadena=["n = 5, p = 0,2", "np = 1 con solo seis valores", "np² = 0,2: cota holgada", "error máximo 0,04 con las dos", "solo vale la exacta"],
                  fuente=Fuente(542, "223", 234, "for some k the agreement between the binomial", "n = 5, p = 1/5")),
        Escenario("vuelo_sobrevendido", "178 pasajes y p = 0,9 de presentarse (Larsen y Marx)", {"n": 178.0, "p": 0.9, "k": 168.0},
                  "P(X ≤ 168) es la probabilidad de que quepan todos en 168 asientos: 0,987. La normal con corrección da 0,981 (la "
                  "asimetría con p = 0,9 aún pesa en la cola); la Poisson no sirve: se usaría sobre los ausentes, con p = 0,1.",
                  cadena=["n = 178, p = 0,9", "np = 160,2 y npq = 16", "Poisson con varianza 160: inútil",
                          "normal con corrección: 0,981; exacta: 0,987"],
                  fuente=Fuente(542, "243", 254, "the probability that more ticket holders show up than there are seats on the", "el vuelo")),
    ],
    verificaciones=[
        Verificacion("masas, media y varianza de la binomial", _v_momentos),
        Verificacion("el vuelo sobrevendido de Larsen y Marx (0,0192)", _v_vuelo),
        Verificacion("el caso de la leucemia de Larsen y Marx (0,00047)", _v_leucemia),
        Verificacion("Poisson: error ≤ np² y se anula con np fijo", _v_le_cam),
        Verificacion("normal: el error cae como 1/√n", _v_normal),
    ],
)

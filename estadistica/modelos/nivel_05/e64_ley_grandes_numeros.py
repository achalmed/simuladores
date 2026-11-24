"""simuladores/estadistica/modelos/nivel_05/e64_ley_grandes_numeros.py — ley de los grandes números (sección V, tema 64).

Si X₁, X₂, … son independientes, con la misma distribución y media μ, la media muestral X̄_n se concentra en μ:
  débil:  P(|X̄_n − μ| > ε) → 0, y con varianza finita  P(|X̄_n − μ| > ε) ≤ σ²/(nε²)  (Chebyshev)
  fuerte: X̄_n → μ con probabilidad 1
Tres poblaciones: moneda, exponencial y Cauchy. La Cauchy no tiene media: su X̄_n se distribuye igual que un solo dato y
no converge a nada. La ley no compensa desvíos, los diluye: |S_n − nμ| crece como √n mientras |X̄_n − μ| cae como 1/√n.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

_REPLICAS = 300
_POB = {1: ("moneda (0 o 1)", 0.5, 0.5), 2: ("exponencial de media 1", 1.0, 1.0), 3: ("Cauchy (sin media)", 0.0, None)}


def _sortear(dist, forma, semilla):
    g = np.random.default_rng(semilla)
    if dist == 1:
        return (g.random(forma) < 0.5).astype(float)
    return g.exponential(1.0, forma) if dist == 2 else g.standard_cauchy(forma)


@lru_cache(maxsize=32)
def _sendas(dist, n, semilla):
    """Seis medias acumuladas (una por fila), como en la figura 10.2 de Blitzstein y Hwang."""
    return np.cumsum(_sortear(dist, (6, n), 1000 + semilla), axis=1) / np.arange(1, n + 1)


@lru_cache(maxsize=32)
def _medias(dist, n):
    """_REPLICAS medias de n datos, independientes de las sendas dibujadas."""
    return np.concatenate([_sortear(dist, (60, n), 64 + b).mean(axis=1) for b in range(_REPLICAS // 60)])


def _leer(p):
    return int(round(p["dist"])), int(round(p["n"])), p["eps"], int(round(p["semilla"]))


def _resultados(p):
    dist, n, eps, semilla = _leer(p)
    _nombre, centro, sd = _POB[dist]
    m = _medias(dist, n)
    q1, q3 = np.percentile(m, [25, 75])
    return {"centro (media; en la Cauchy, la mediana)": centro,
            "media final de la senda 1": float(_sendas(dist, n, semilla)[0, -1]),
            "rango intercuartílico de X̄ (simulado)": float(q3 - q1),
            "frecuencia de |X̄ − centro| > ε (simulada)": float(np.mean(np.abs(m - centro) > eps)),
            "cota de Chebyshev σ²/(nε²)": 1.0 if sd is None else min(1.0, sd * sd / (n * eps * eps)),
            "n que garantiza Chebyshev para 5%": 0.0 if sd is None else math.ceil(sd * sd / (0.05 * eps * eps))}


def _curvas(p):
    dist, n, eps, semilla = _leer(p)
    nombre, centro, _sd = _POB[dist]
    s = _sendas(dist, n, semilla)
    i = np.unique(np.concatenate([np.arange(min(n, 200)), np.linspace(0, n - 1, 300).astype(int)]))
    r = _resultados(p)
    hueco = np.full((6, 1), np.nan)
    sx = np.hstack([np.tile(i + 1.0, (6, 1)), hueco]).ravel()
    sy = np.hstack([s[:, i], hueco]).ravel()
    return {"lineas": {"seis sendas": (sx, sy, config.GRIS), "senda 1": (i + 1, s[0, i], config.AZUL2),
                       "centro": (np.array([1, n]), np.array([centro, centro]), config.ROJO),
                       "centro ± ε": (np.array([1, n, np.nan, 1, n]),
                                      np.array([centro + eps, centro + eps, np.nan, centro - eps, centro - eps]), config.DORADO)},
            "anotacion": (f"{nombre}, n = {n}\n"
                          f"lejos del centro más de {eps:g}: {100 * r['frecuencia de |X̄ − centro| > ε (simulada)']:.0f}% de las muestras\n"
                          + ("sin media: Chebyshev no se aplica" if dist == 3 else
                             f"cota de Chebyshev: {100 * r['cota de Chebyshev σ²/(nε²)']:.0f}%"))}


def _ecuaciones_calibradas(p):
    dist, n, eps, _s = _leer(p)
    _nombre, centro, sd = _POB[dist]
    if sd is None:
        return ["X_i \\sim \\mathrm{Cauchy} \\;\\Rightarrow\\; \\bar X_n \\sim \\mathrm{Cauchy} \\text{ para todo } n",
                "E|X_i| = \\infty: \\text{ la ley no se aplica}"]
    return [f"E(\\bar X) = {centro:g}, \\quad \\mathrm{{Var}}(\\bar X) = \\frac{{{sd * sd:g}}}{{{n}}} = {sd * sd / n:.6f}",
            f"P(|\\bar X - {centro:g}| > {eps:g}) \\leq \\frac{{{sd * sd:g}}}{{{n}\\,({eps:g})^2}} = {sd * sd / (n * eps * eps):.4f}"]


_P0 = {"dist": 1.0, "n": 500.0, "eps": 0.05, "semilla": 1.0}


def _v_chebyshev():
    """La cota se cumple con la probabilidad exacta de la binomial, y con n = 84 da lo del ejemplo de Wasserman."""
    peor = 0.0
    for n in (20, 84, 200, 1000):
        k = np.arange(n + 1)
        b = D.pmf_binomial(k, n, 0.5)
        fuera = float(b[np.abs(k / n - 0.5) > 0.1 + 1e-12].sum())
        peor = max(peor, fuera - min(1.0, 0.25 / (n * 0.01)))
    n_min = next(n for n in range(1, 500) if 1 - 0.25 / (n * 0.01) >= 0.7 - 1e-12)
    return peor <= 0 and n_min == 84, \
        f"P(|X̄ − ½| > 0,1) exacta nunca supera σ²/(nε²); Chebyshev pide n = {n_min} para P(0,4 ≤ X̄ ≤ 0,6) ≥ 0,7 (Wasserman: 84)"


def _v_varianza():
    peor = 0.0
    for dist, var in ((1, 0.25), (2, 1.0)):
        m = _sortear(dist, (4000, 100), 7 + dist).mean(axis=1)
        peor = max(peor, abs(m.mean() - _POB[dist][1]) / math.sqrt(var / 100 / 4000),
                   abs(m.var() / (var / 100) - 1) / math.sqrt(2 / 4000))
    return peor < 4, f"E(X̄) = μ y Var(X̄) = σ²/n con 4000 muestras de n = 100: a {peor:.1f} errores estándar como mucho"


def _v_cauchy():
    """La media de n Cauchy es Cauchy: distancia de Kolmogórov a F(x) = ½ + arctan(x)/π para n = 1, 10 y 500."""
    d, rics, reps = [], [], 4000
    for n in (1, 10, 500):
        v = np.sort(np.concatenate([_sortear(3, (500, n), 90 + n + b).mean(axis=1) for b in range(8)]))
        f = 0.5 + np.arctan(v) / math.pi
        d.append(float(max((np.arange(1, reps + 1) / reps - f).max(), (f - np.arange(reps) / reps).max())))
        rics.append(float(np.subtract(*np.percentile(v, [75, 25]))))
    lim = 1.95 / math.sqrt(reps)
    return max(d) < lim, f"distancia a la Cauchy con n = 1, 10 y 500: {d[0]:.3f}, {d[1]:.3f}, {d[2]:.3f} (límite {lim:.3f}); el RIC sigue en 2 ({rics[2]:.2f})"


def _v_diluye():
    """El exceso |S_n − nμ| crece como √n mientras el de la media cae: la ley no compensa."""
    x = _sortear(1, (3000, 1600), 640) - 0.5
    s = np.abs(np.cumsum(x, axis=1))
    a, b = float(s[:, 99].mean()), float(s[:, 1599].mean())
    return 3.6 < b / a < 4.4 and b / 1600 < a / 100 / 3, \
        (f"de n = 100 a 1600 el exceso medio de caras pasa de {a:.1f} a {b:.1f} (× {b / a:.2f} ≈ √16) y la desviación de la "
         f"frecuencia, de {a / 100:.3f} a {b / 1600:.4f}: se diluye, no se compensa")


def _v_exacta():
    """La frecuencia simulada del modelo, contra la binomial exacta."""
    r = _resultados(_P0)
    n, k = 500, np.arange(501)
    q = float(D.pmf_binomial(k, n, 0.5)[np.abs(k / n - 0.5) > 0.05 + 1e-12].sum())
    f = r["frecuencia de |X̄ − centro| > ε (simulada)"]
    return abs(f - q) < 4 * math.sqrt(q * (1 - q) / _REPLICAS), f"P(|X̄ − ½| > 0,05) con n = 500: exacta {q:.4f}, simulada {f:.4f} (300 muestras)"


MODELO = Modelo(
    id="e64", nivel=5, nombre="Ley de los grandes números",
    xlabel="Número de observaciones $n$", ylabel="Media acumulada",
    parametros=[
        Parametro("dist", _P0["dist"], 1, 3, 1, "Población (1 moneda · 2 exponencial · 3 Cauchy)", grupo="población",
                  definicion="1 y 2 tienen media y varianza; la Cauchy no tiene ninguna de las dos"),
        Parametro("n", _P0["n"], 20, 3000, 20, "Observaciones n", grupo="muestra", unidad="datos",
                  definicion="cuántos datos independientes se promedian"),
        Parametro("eps", _P0["eps"], 0.02, 0.5, 0.01, "Tolerancia ε", grupo="muestra",
                  definicion="distancia al centro que se considera «lejos»"),
        Parametro("semilla", _P0["semilla"], 1, 20, 1, "Sorteo (semilla)", grupo="muestra",
                  definicion="cambia las seis sendas dibujadas: otra realización del mismo azar"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué el promedio de muchas observaciones se acerca a la media de la población, y cuándo no lo hace?",
        contexto="Jacob Bernoulli (1713) la probó para la frecuencia de un suceso, después de muchos años de trabajo; Poisson "
                 "popularizó el nombre. Chebyshev (1867) la extendió a variables con varianza finita, con la desigualdad que lleva su "
                 "nombre, y Kolmogórov (1930) probó la ley fuerte. Es lo que autoriza a estimar por promedios y a simular.",
        autores="Bernoulli (1713) y Poisson, según Rincón (Calibre 383, p. 274); Chebyshev (1867) y Kolmogórov (1930), según Knight "
                "(Calibre 733, secciones 3.3 y 3.7).",
        supuestos=["Observaciones independientes y con la misma distribución.",
                   "Existe la media μ (la versión con Chebyshev pide además varianza finita)."],
        variables=[("X_i", "observaciones"), ("X̄_n", "media de las n primeras — aleatoria"), ("μ, σ²", "media y varianza de la población"),
                   ("ε", "tolerancia")],
        ecuaciones=[
            Ecuacion("E(\\bar X_n) = \\mu, \\quad \\mathrm{Var}(\\bar X_n) = \\frac{\\sigma^2}{n}", "media muestral",
                     "centrada en μ y cada vez menos dispersa",
                     Fuente(9802, "467", 484, "The sample mean is itself an r.v., with mean µ and variance σ2/n", "momentos"), "s. n.", relacion="literal"),
            Ecuacion("P(|\\bar X_n - \\mu| > \\varepsilon) \\leq \\frac{\\sigma^2}{n\\varepsilon^2}", "ley débil",
                     "Chebyshev aplicada a la media: la cota tiende a 0",
                     Fuente(9802, "468", 485, "the right-hand side goes to 0, and so must the left-hand side", "prueba de la ley débil"), "s. n.", relacion="literal"),
            Ecuacion("\\bar X_n \\to \\mu \\text{ con probabilidad } 1", "ley fuerte",
                     "la senda entera converge, salvo en un conjunto de probabilidad cero",
                     Fuente(9802, "467", 484, "Strong law of large numbers", "ley fuerte"), "Theorem 10.2.1", relacion="literal")],
        derivacion=["P(|W - E(W)| \\geq \\varepsilon) \\leq \\frac{\\mathrm{Var}(W)}{\\varepsilon^2} \\quad (\\text{Chebyshev})",
                    "W = \\bar X_n: \\quad E(W) = \\mu, \\quad \\mathrm{Var}(W) = \\frac{\\sigma^2}{n}",
                    "\\Rightarrow P(|\\bar X_n - \\mu| \\geq \\varepsilon) \\leq \\frac{\\sigma^2}{n\\,\\varepsilon^2}"],
        intuicion="Los errores de signo contrario se cancelan en parte, y la parte que no se cancela crece más despacio que n. No hay "
                  "compensación: tras una racha, los datos que vienen no la corrigen, la ahogan. En la Cauchy un solo dato enorme "
                  "puede pesar más que todos los demás juntos, por muchos que sean.",
        equilibrio="Con media finita, X̄_n → μ. Con varianza finita el error típico es σ/√n. Sin media, X̄_n no se estabiliza.",
        limitaciones=["No dice cuán rápido: eso lo da σ/√n y el teorema central del límite (e67). Chebyshev es muy floja: con n = 500 acota en 20% lo que es 2%.",
                      "Exige independencia: con datos que dependen unos de otros puede fallar.",
                      "No vale para el corto plazo ni para un solo caso (falacia del jugador, e68)."],
        evolucion="Da fundamento a la frecuencia como probabilidad (e34, e38) y a la media muestral como estimador (e02, e17, "
                  "consistencia en e86). La forma de la fluctuación es el teorema central del límite (e67).",
        fuentes=[Fuente(383, "274", 280, "Pero fue Jacobo Bernoulli", "el contexto histórico"),
                 Fuente(250, "76", 92, "Interpretation of the WLLN: The distribution of", "la ley débil, su prueba por Chebyshev y el ejemplo de n = 84"),
                 Fuente(9802, "469", 486, "past tosses are swamped by the infinitely many tosses that are yet to come",
                        "la ley no compensa los desvíos"),
                 Fuente(9802, "476", 493, "our proof of the WLLN relied on the same conditions", "el caso de la Cauchy")],
        graficos=[FuenteGrafica("reproduce", Fuente(9802, "468", 485, "Dashed lines at 0.6 and 0.4 are plotted for reference",
                                           "sendas de la proporción de caras"),
                                "FIGURE 10.2", ejes="número de lanzamientos (x) y proporción acumulada (y)",
                                como="seis sendas de la media acumulada, el centro y las rectas a ±ε (en la obra, 0,4 y 0,6); la exponencial y la Cauchy son otras poblaciones del mismo gráfico")],
    ),
    escenarios=[
        Escenario("muchos_datos", "tres mil observaciones", {"n": 3000.0},
                  "El error típico cae de 0,022 a 0,009 y casi ninguna muestra se aleja más de 0,05 del centro.",
                  cadena=["↑n", "Var(X̄) = 0,25/n baja", "las sendas se juntan", "P(lejos) ≈ 0"],
                  fuente=Fuente(250, "76", 92, "becomes more concentrated around", "n grande")),
        Escenario("exponencial", "una población asimétrica (exponencial)", {"dist": 2.0},
                  "También converge, aunque la población sea muy asimétrica; como σ es el doble, hacen falta cuatro veces los datos "
                  "para la misma precisión: con n = 500, el 28% de las muestras se aleja más de 0,05, frente al 4% de la moneda.",
                  cadena=["σ de 0,5 a 1", "Var(X̄) × 4", "más muestras lejos de ε", "pero X̄ → μ igual"],
                  fuente=Fuente(9802, "467", 484, "with finite mean µ and finite variance", "cualquier población con media y varianza")),
        Escenario("cauchy", "una población sin media (Cauchy)", {"dist": 3.0},
                  "Las sendas saltan cuando llega un dato enorme y no se asientan: con 500 datos la media es tan incierta como con uno "
                  "(rango intercuartílico 2).",
                  cadena=["E|X| no existe", "un dato enorme domina la suma", "X̄ sigue siendo Cauchy", "no converge"],
                  fuente=Fuente(9802, "476", 493, "our proof of the WLLN relied on the same conditions", "sin media no hay ley")),
        Escenario("otro_sorteo", "otra realización del azar (semilla 7)", {"semilla": 7.0},
                  "Cambian las sendas, sobre todo al principio; el destino es el mismo. La ley habla del largo plazo, no de una senda.",
                  cadena=["otros datos", "inicio distinto", "mismo centro", "mismo error típico σ/√n"],
                  fuente=Fuente(9802, "468", 485, "we simulated six sequences of fair", "seis realizaciones")),
    ],
    verificaciones=[
        Verificacion("cota de Chebyshev y el n = 84 de Wasserman", _v_chebyshev),
        Verificacion("E(X̄) = μ y Var(X̄) = σ²/n", _v_varianza),
        Verificacion("la media de Cauchy es Cauchy: no converge", _v_cauchy),
        Verificacion("la ley diluye, no compensa", _v_diluye),
        Verificacion("la frecuencia del modelo y la binomial exacta", _v_exacta),
    ],
)

"""simuladores/estadistica/modelos/nivel_04/e61_ji_t_f.py — χ², t y F, las distribuciones de muestreo de la normal (sección IV).

Las tres se construyen con normales estándar independientes:
  χ²_k = Z₁² + … + Z_k²        t_k = Z/√(χ²_k/k)        F_{m,k} = (χ²_m/m)/(χ²_k/k)
y son las de los estadísticos de una muestra normal: (n−1)S²/σ² ~ χ²_{n−1}, (X̄−μ)/(S/√n) ~ t_{n−1}, S₁²/S₂² ~ F (si
σ₁ = σ₂). El histograma sale de construirlas con normales simuladas; la curva, de la densidad.
Reúne los temas e61 (χ²), e62 (t) y e63 (F) del temario, y e85 (distribución muestral de la varianza).
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

_REPS = 4000
_NOMBRE = {1: "\\chi^2", 2: "t", 3: "F"}


def _leer(p):
    return int(round(p["dist"])), int(round(p["m"])), int(round(p["k"])), p["alfa"] / 100


def _pdf(d, m, k, x):
    return D.pdf_chi2(x, k) if d == 1 else D.pdf_t(x, k) if d == 2 else D.pdf_f(x, m, k)


def _cdf(d, m, k, x):
    return D.cdf_chi2(x, k) if d == 1 else D.cdf_t(x, k) if d == 2 else D.cdf_f(x, m, k)


def _cuantil(d, m, k, q):
    return D.cuantil_chi2(q, k) if d == 1 else D.cuantil_t(q, k) if d == 2 else D.cuantil_f(q, m, k)


@lru_cache(maxsize=64)
def _simuladas(d, m, k):
    """_REPS valores construidos con normales estándar (semilla fija)."""
    g = np.random.default_rng(61)
    chi_k = (g.standard_normal((_REPS, k)) ** 2).sum(axis=1)
    if d == 1:
        return chi_k
    if d == 2:
        return g.standard_normal(_REPS) / np.sqrt(chi_k / k)
    return (g.standard_normal((_REPS, m)) ** 2).sum(axis=1) / m / (chi_k / k)


def _resultados(p):
    d, m, k, a = _leer(p)
    c = _cuantil(d, m, k, 1 - a)
    return {"valor crítico (cola derecha α)": c,
            "valor crítico con α/2 en la cola": _cuantil(d, m, k, 1 - a / 2),
            "valor crítico de la normal (α)": D.cuantil_normal(1 - a),
            "valor crítico de F(m, k) con esa α": D.cuantil_f(1 - a, m, k),
            "mediana": _cuantil(d, m, k, 0.5),
            "rango intercuartílico": _cuantil(d, m, k, 0.75) - _cuantil(d, m, k, 0.25),
            "frecuencia simulada sobre el crítico (%)": 100 * float(np.mean(_simuladas(d, m, k) > c))}


def _rango(d, m, k):
    hi = _cuantil(d, m, k, 0.995 if d == 1 else 0.99)
    hi = min(hi, 8.0) if d == 3 else (min(hi, 6.0) if d == 2 else hi)
    return (-hi, hi) if d == 2 else (0.0, hi)


def _curvas(p):
    d, m, k, a = _leer(p)
    lo, hi = _rango(d, m, k)
    s = _simuladas(d, m, k)
    cuenta, bordes = np.histogram(s, bins=40, range=(lo, hi))
    h = cuenta / (len(s) * (bordes[1] - bordes[0]))
    x = np.linspace(lo + (hi - lo) / 400 * (d != 2), hi, 300)
    y = np.minimum(_pdf(d, m, k, x), 1.25 * float(h.max()))        # con un grado de libertad tiende a infinito en 0
    if d == 1:
        ref, nombre = D.pdf_chi2(x, 5), "referencia $\\chi^2_5$"
    elif d == 2:
        ref, nombre = D.normal(x), "normal estándar"
    else:
        ref, nombre = D.pdf_f(x, 10, 20), "referencia $F_{10,20}$"
    c = _cuantil(d, m, k, 1 - a)
    simbolo = f"${_NOMBRE[d]}_{{{m},{k}}}$" if d == 3 else f"${_NOMBRE[d]}_{{{k}}}$"
    puntos = [(c, float(_pdf(d, m, k, c)), f"crítico {c:.2f}")] if c <= hi else []
    return {"lineas": {f"construida con normales": (np.repeat(bordes, 2)[1:-1], np.repeat(h, 2), config.GRIS),
                       nombre: (x, ref, config.DORADO),
                       f"densidad {simbolo}": (x, y, config.AZUL2)},
            "puntos": puntos,
            "anotacion": (f"cola derecha {100 * a:g}%: crítico {c:.3f}\n"
                          f"en la normal estándar: {D.cuantil_normal(1 - a):.3f}\n"
                          f"mediana {_cuantil(d, m, k, 0.5):.2f}")}


def _ecuaciones_calibradas(p):
    d, m, k, a = _leer(p)
    c = _cuantil(d, m, k, 1 - a)
    cual = [("\\chi^2_1 = Z_1^2" if k == 1 else f"\\chi^2_{{{k}}} = Z_1^2 + \\cdots + Z_{{{k}}}^2") + f", \\quad E = {k}, \\quad \\mathrm{{Var}} = {2 * k}",
            f"t_{{{k}}} = \\frac{{Z}}{{\\sqrt{{\\chi^2_{{{k}}}/{k}}}}}",
            f"F_{{{m},{k}}} = \\frac{{\\chi^2_{{{m}}}/{m}}}{{\\chi^2_{{{k}}}/{k}}}"][d - 1]
    muestra = [f"n = {k + 1}: \\quad \\frac{{{k}\\,S^2}}{{\\sigma^2}} \\sim \\chi^2_{{{k}}}"] if d < 3 else []
    return [cual, *muestra, f"P(X > {c:.3f}) = {a:g}", f"z_{{{1 - a:g}}} = {D.cuantil_normal(1 - a):.3f}"]


_P0 = {"dist": 2.0, "m": 3.0, "k": 4.0, "alfa": 5.0}


def _v_tablas():
    """Valores tabulados: t, χ² y F (los F, de Newbold, p. 417)."""
    tabla = [(D.cuantil_t(0.975, 10), 2.2281), (D.cuantil_t(0.95, 1), 6.3138), (D.cuantil_t(0.995, 30), 2.7500),
             (D.cuantil_chi2(0.95, 1), 3.8415), (D.cuantil_chi2(0.95, 10), 18.3070), (D.cuantil_chi2(0.05, 30), 18.4927),
             (D.cuantil_f(0.95, 10, 20), 2.35), (D.cuantil_f(0.99, 10, 20), 3.37), (D.cuantil_f(0.95, 2, 12), 3.89)]
    peor = max(abs(v - t) / (0.005 if i >= 6 else 5e-5) for i, (v, t) in enumerate(tabla))
    return peor <= 1.01, "nueve cuantiles coinciden con las tablas hasta su última cifra: t, χ² y F (F₁₀,₂₀ = 2,35 y 3,37)"


def _v_relaciones():
    x = np.array([0.3, 1.0, 2.5, 4.0])
    e = [float(np.max(np.abs(D.cdf_f(x * x, 1, 7) - (2 * D.cdf_t(x, 7) - 1)))),                # t² = F(1, k)
         float(np.max(np.abs(D.cdf_chi2(x, 2) - (1 - np.exp(-x / 2))))),                        # χ²₂ = exponencial de media 2
         abs(D.cuantil_f(0.05, 4, 9) - 1 / D.cuantil_f(0.95, 9, 4)),                            # inversa de la F
         float(np.max(np.abs(D.cdf_t(x, 1) - (0.5 + np.arctan(x) / math.pi)))),                 # t₁ = Cauchy
         float(np.max(np.abs(D.cdf_chi2(x * x, 1) - (2 * D.cdf_normal(x) - 1))))]               # χ²₁ = Z²
    return max(e) < 1e-9, f"t² = F₁,ₖ; χ²₂ = exponencial; F inversa; t₁ = Cauchy; χ²₁ = Z² (error máximo {max(e):.0e})"


def _v_muestras():
    """De 20 000 muestras normales de n = 6: (n−1)S²/σ² es χ²₅, (X̄−μ)/(S/√n) es t₅, y X̄ y S² no se correlacionan."""
    n, reps = 6, 20000
    x = np.random.default_rng(6).normal(10, 3, size=(reps, n))
    m, s2 = x.mean(axis=1), x.var(axis=1, ddof=1)
    def ks(v, cdf):
        v = np.sort(v)
        f = cdf(v)
        return float(max((np.arange(1, reps + 1) / reps - f).max(), (f - np.arange(reps) / reps).max()))
    k1 = ks((n - 1) * s2 / 9, lambda v: D.cdf_chi2(v, n - 1))
    k2 = ks((m - 10) / np.sqrt(s2 / n), lambda v: D.cdf_t(v, n - 1))
    r = float(np.corrcoef(m, s2)[0, 1])
    lim = 1.95 / math.sqrt(reps)
    return k1 < lim and k2 < lim and abs(r) < 4 / math.sqrt(reps), \
        f"distancias de Kolmogórov {k1:.4f} (χ²₅) y {k2:.4f} (t₅), límite {lim:.4f}; correlación entre X̄ y S²: {r:+.4f}"


def _v_densidad():
    """La densidad integra la diferencia de la acumulada (Simpson)."""
    peor = 0.0
    for d, m, k, a, b in ((1, 0, 5, 1, 9), (2, 0, 3, -2, 4), (3, 4, 9, 0.5, 3), (1, 0, 40, 20, 70)):
        x = np.linspace(a, b, 2001)
        y, h = _pdf(d, m, k, x), x[1] - x[0]
        s = float(h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()))
        peor = max(peor, abs(s - (_cdf(d, m, k, b) - _cdf(d, m, k, a))))
    return peor < 1e-9, f"∫f = F(b) − F(a) en las tres familias (error máximo {peor:.0e})"


def _v_limites():
    z = np.linspace(-3, 3, 61)
    e_t = float(np.max(np.abs(D.cdf_t(z, 400) - D.cdf_normal(z))))
    e_f = float(np.max(np.abs(D.cdf_f(np.linspace(0.1, 4, 40), 5, 4000) - D.cdf_chi2(5 * np.linspace(0.1, 4, 40), 5))))
    return e_t < 1e-3 and e_f < 1e-3, f"t₄₀₀ dista {e_t:.1e} de la normal y F₅,₄₀₀₀ dista {e_f:.1e} de χ²₅/5"


MODELO = Modelo(
    id="e61", nivel=4, nombre="χ², t y F: las distribuciones que salen de la normal",
    xlabel="Valor del estadístico", ylabel="Densidad",
    parametros=[
        Parametro("dist", _P0["dist"], 1, 3, 1, "Distribución (1 χ² · 2 t · 3 F)", grupo="distribución",
                  definicion="1: suma de cuadrados; 2: normal entre la raíz de una χ² media; 3: cociente de dos χ² medias"),
        Parametro("k", _P0["k"], 1, 120, 1, "Grados de libertad k", grupo="distribución", unidad="g. l.",
                  definicion="cuadrados independientes que se suman (en la F, los del denominador)"),
        Parametro("m", _P0["m"], 1, 30, 1, "Grados del numerador m (F)", grupo="distribución", unidad="g. l.",
                  definicion="grados de libertad del numerador de la F (la χ² y la t no lo usan)"),
        Parametro("alfa", _P0["alfa"], 0.5, 20, 0.5, "Cola derecha α", grupo="pregunta", unidad="%",
                  definicion="probabilidad que se deja a la derecha del valor crítico"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si los datos son normales, ¿qué distribución siguen la varianza muestral, la media dividida por su error estándar "
                 "estimado y el cociente de dos varianzas?",
        contexto="A comienzos del siglo XX no se conocía la distribución de los estadísticos de una muestra normal. Pearson (1900) dedujo "
                 "la de la bondad de ajuste; Gosset, cervecero de Guinness, publicó en 1908 como «Student» la de la media tipificada con S; "
                 "Fisher la demostró, y la F lleva su inicial.",
        autores="Pearson (1900), Gosset o «Student» (1908) y Fisher, según Larsen y Marx (pp. 388, 390 y 620).",
        supuestos=["Las normales de las que se construyen son independientes y de la misma varianza.",
                   "En una muestra, las observaciones son normales."],
        variables=[("Z_i", "normales estándar independientes"), ("k, m", "grados de libertad — exógenos"),
                   ("χ², t, F", "estadísticos construidos — aleatorios"), ("α", "probabilidad de la cola derecha")],
        ecuaciones=[
            Ecuacion("V = Z_1^2 + \\cdots + Z_n^2 \\sim \\chi^2_n", "ji cuadrado",
                     "suma de cuadrados de normales estándar: media n, varianza 2n",
                     Fuente(9802, "477", 494, "is said to have the Chi-Square distribution with n degrees of freedom", "definición"), "Definition 10.4.1", relacion="literal",
                     notacion="n → k"),
            Ecuacion("T = \\frac{Z}{\\sqrt{V/n}} \\sim t_n", "t de Student",
                     "el denominador estimado también varía: colas más pesadas",
                     Fuente(9802, "479", 496, "is said to have the Student-t distribution with n degrees of freedom", "definición"), "Definition 10.4.4", relacion="literal",
                     notacion="n → k"),
            Ecuacion("F_{m,n} = \\frac{V/m}{U/n}", "distribución F", "dos ji cuadrado medias e independientes comparadas",
                     Fuente(542, "390", 401, "The F in the name of this distribution commemorates the renowned statistician Sir Ronald", "definición"), "Definition 7.3.2", relacion="literal",
                     notacion="n → k"),
            Ecuacion("\\frac{(n-1)S^2}{\\sigma^2} = \\frac{1}{\\sigma^2}\\sum_{i=1}^n (Y_i - \\bar Y)^2 \\sim \\chi^2_{n-1}", "varianza de una muestra normal",
                     "un grado de libertad se gasta en estimar la media; S² y la media son independientes",
                     Fuente(542, "390", 401, "be a random sample from a normal distribution with mean", "teorema 7.3.2"), "7.3.2", relacion="literal",
                     notacion="Y → X")],
        derivacion=["\\sum (X_i-\\mu)^2 = \\sum (X_i-\\bar X)^2 + n(\\bar X-\\mu)^2",
                    "\\frac{\\sum (X_i-\\mu)^2}{\\sigma^2} \\sim \\chi^2_n, \\quad \\frac{n(\\bar X-\\mu)^2}{\\sigma^2} \\sim \\chi^2_1",
                    "\\Rightarrow \\frac{(n-1)S^2}{\\sigma^2} \\sim \\chi^2_{n-1}, \\text{ independiente de } \\bar X",
                    "\\frac{(\\bar X-\\mu)/(\\sigma/\\sqrt n)}{\\sqrt{S^2/\\sigma^2}} = \\frac{\\bar X-\\mu}{S/\\sqrt n} \\sim t_{n-1}"],
        intuicion="Dividir por una desviación estimada añade azar: a veces sale pequeña por casualidad y el cociente se "
                  "dispara. Por eso la t tiene colas gordas con pocos datos y es casi normal con muchos.",
        equilibrio="Al crecer k, t_k → N(0, 1), χ²_k/k → 1 y m·F_{m,k} → χ²_m. El cuadrado de la t es una F con m = 1.",
        limitaciones=["Todo descansa en la normalidad de los datos: con colas pesadas (e31) estas distribuciones ya no son las de los estadísticos.",
                      "Con k = 1 la t es la Cauchy: no tiene media. Con k ≤ 2 la F no tiene media.",
                      "El histograma usa 4000 réplicas con semilla fija: tiene su propio ruido."],
        evolucion="Nace de la normal (e58) y la corrección de Bessel (e27). La t sirve a los intervalos (e91) y a las pruebas sobre "
                  "medias (tema e107), la F al análisis de varianza (e112) y la χ² a las tablas (e113). La cola pesada de la t "
                  "está en e31.",
        fuentes=[Fuente(542, "620", 631, "In 1900, Pearson deduced the distribution of the goodness-of", "el contexto: Pearson, Gosset y Fisher"),
                 Fuente(9802, "477", 494, "is said to have the Chi-Square distribution with n degrees of freedom",
                        "la χ² como suma de cuadrados y como gamma"),
                 Fuente(9802, "479", 496, "except with heavier tails", "la t como Z entre la raíz de una χ² media"),
                 Fuente(542, "390", 401, "is said to have an F distribution with", "la F, y la independencia de la media y S²"),
                 Fuente(715, "417", 441, "vemos en la tabla que para 10 grados de libertad en el numerador", "cuantiles tabulados de la F")],
        graficos=[FuenteGrafica("reproduce", Fuente(9802, "481", 498, "as well as the standard Normal PDF (black)",
                                           "t y normal"),
                                "FIGURE 10.6", ejes="x (x) y densidad PDF (y)",
                                como="la densidad t con k grados y la normal estándar"),
                  FuenteGrafica("reproduce", Fuente(542, "387", 398, "illustrates the distinction between the distributions of",
                                           "histograma de cocientes simulados"),
                                "Figure 7.2.1", ejes="valor del cociente (x) y densidad (y)",
                                como="el histograma de los estadísticos construidos con normales simuladas (la obra, 500 muestras de n = 4)"),
                  FuenteGrafica("reproduce", Fuente(896, "451", 485, "Ejemplos de la distribución de muestreo de",
                                           "ji cuadrada con 2, 5 y 10 g. l."),
                                "FIGURA 11.1", ejes="valor del estadístico (x) y densidad (y)",
                                como="con dist = 1, la densidad χ² y la de 5 grados como referencia"),
                  FuenteGrafica("reproduce", Fuente(715, "417", 441, "Función de densidad de la distribución F con 10 grados de libertad",
                                           "F con su cola"),
                                "Figura 11.4", ejes="valor de F (x) y densidad (y)",
                                como="con dist = 3, la densidad F, la de 10 y 20 grados como referencia y el valor crítico")],
    ),
    escenarios=[
        Escenario("t_grande", "la t con 60 grados de libertad", {"k": 60.0},
                  "Con 60 grados la t casi es la normal: el crítico del 5% es 1,671 frente a 1,645. Con 4 era 2,132.",
                  cadena=["↑k", "S estima bien σ", "el denominador casi no varía", "t ≈ normal"],
                  fuente=Fuente(9802, "480", 497, "the heavy tails become lighter, and the PDF approaches the standard Normal PDF", "t con muchos g. l.")),
        Escenario("ji_cuadrado", "la χ² con 10 grados de libertad", {"dist": 1.0, "k": 10.0},
                  "Es positiva y asimétrica: media 10, mediana 9,34 y crítico 18,31. Con más grados se corre a la derecha y se "
                  "ensancha.",
                  cadena=["suma de 10 cuadrados", "siempre positiva", "cola derecha", "crítico 18,31"],
                  fuente=Fuente(896, "451", 485, "Ejemplos de la distribución de muestreo de", "χ² con 10 g. l.")),
        Escenario("efe", "la F con 10 y 20 grados de libertad", {"dist": 3.0, "m": 10.0, "k": 20.0},
                  "El cociente de dos varianzas con 10 y 20 grados pasa de 2,35 solo el 5% de las veces si las dos estiman lo mismo.",
                  cadena=["dos χ² medias", "cociente en torno a 1", "el denominador añade cola", "crítico 2,35"],
                  fuente=Fuente(715, "417", 441, "Función de densidad de la distribución F con 10 grados de libertad", "F con 10 y 20 g. l.")),
        Escenario("cauchy", "la t con un grado de libertad", {"k": 1.0},
                  "Es la Cauchy: no tiene media, y el crítico del 5% es 6,31. Con dos observaciones, la media dividida por su error "
                  "estándar estimado puede salir enorme por azar.",
                  cadena=["↓k a 1", "S se calcula con dos datos", "el denominador cae a veces cerca de cero", "colas sin media"],
                  fuente=Fuente(9802, "480", 497, "distributions are the same", "t con 1 g. l.")),
    ],
    verificaciones=[
        Verificacion("cuantiles de las tablas (t, χ², F)", _v_tablas),
        Verificacion("relaciones exactas entre las familias", _v_relaciones),
        Verificacion("muestras normales: χ², t e independencia de X̄ y S²", _v_muestras),
        Verificacion("la densidad integra la acumulada", _v_densidad),
        Verificacion("límites: t → normal, mF → χ²", _v_limites),
    ],
)

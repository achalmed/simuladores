"""simuladores/estadistica/modelos/nivel_08/e112_anova_un_factor.py — análisis de varianza de un factor (sección VIII, tema 112).

k grupos de n datos normales con la misma varianza y medias μ_j igualmente separadas.
  STC = SCTR + SCE          F = CMTR/CME ~ F_{k−1, k(n−1)} si las medias son iguales
  E(CMTR) = σ² + Σ n(μ_j − μ)²/(k−1),  E(CME) = σ²          si no, F es no central con γ = Σ n(μ_j − μ)²/σ²
El diseño base (tres grupos de cinco) es el de Chemitech (Anderson y Sweeney), cuyos datos dan F = 9,18, y σ = 5,3 redondea la
raíz de su CME (28,33); las medias del modelo son igualmente separadas.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

_CHEMITECH = [[58, 64, 55, 66, 67], [58, 69, 71, 64, 68], [48, 57, 59, 47, 49]]


def anova(grupos):
    """(SCTR, SCE, STC, F, valor-p) de una lista de muestras."""
    x = np.concatenate([np.asarray(g, float) for g in grupos])
    sctr = sum(len(g) * (np.mean(g) - x.mean()) ** 2 for g in grupos)
    sce = sum(float(np.sum((np.asarray(g, float) - np.mean(g)) ** 2)) for g in grupos)
    k, n = len(grupos), len(x)
    f = (sctr / (k - 1)) / (sce / (n - k))
    return float(sctr), float(sce), float(np.sum((x - x.mean()) ** 2)), float(f), 1 - D.cdf_f(f, k - 1, n - k)


def _leer(p):
    d, s, k, n = p["d"], p["sigma"], int(round(p["k"])), int(round(p["n"]))
    mu = d * (np.arange(k) - (k - 1) / 2)
    gamma = n * float(np.sum(mu ** 2)) / s ** 2
    return d, s, k, n, p["alfa"] / 100, gamma


def _pesos(gamma):
    """Pesos de Poisson(γ/2) de la F no central y sus índices."""
    lam = gamma / 2
    lo, hi = max(0, int(lam - 9 * math.sqrt(lam) - 5)), int(lam + 9 * math.sqrt(lam) + 25)
    j = np.arange(lo, hi + 1)
    return (D.pmf_poisson(j, lam) if lam > 0 else np.where(j == 0, 1.0, 0.0)), j


def _potencia(fc, d1, d2, gamma):
    """P(F > fc) con F no central: mezcla de Poisson de betas, por la recurrencia de la beta incompleta."""
    w, j = _pesos(gamma)
    u = d1 * fc / (d1 * fc + d2)
    b = d2 / 2
    a = d1 / 2 + j
    lg = D.lgamma
    ln = a * math.log(u) + b * math.log1p(-u) - np.log(a) + lg(a + b) - lg(a) - math.lgamma(b)
    i0 = D.beta_inc(float(a[0]), b, u)
    inc = i0 - np.concatenate([[0.0], np.cumsum(np.exp(ln))[:-1]])
    return float(np.clip(1 - np.sum(w * np.clip(inc, 0, 1)), 0, 1))


def _densidad(x, d1, d2, gamma):
    """Densidad de la F no central (γ = 0: la central)."""
    if gamma == 0:
        return D.pdf_f(x, d1, d2)
    w, j = _pesos(gamma)
    a, b = d1 / 2 + j, d2 / 2
    u = np.clip(d1 * x / (d1 * x + d2), 1e-12, 1 - 1e-12)
    ln = ((a - 1)[:, None] * np.log(u)[None, :] + (b - 1) * np.log1p(-u)[None, :]
          + (D.lgamma(a + b) - D.lgamma(a) - math.lgamma(b))[:, None])
    return (w[:, None] * np.exp(ln)).sum(axis=0) * d1 * d2 / (d1 * x + d2) ** 2


def _resultados(p):
    d, s, k, n, a, gamma = _leer(p)
    d1, d2 = k - 1, k * (n - 1)
    fc = D.cuantil_f(1 - a, d1, d2)
    return {"F crítico": fc,
            "E(CMTR)": s ** 2 * (1 + gamma / d1),
            "E(CME) = σ²": s ** 2,
            "parámetro de no centralidad γ": gamma,
            "potencia": _potencia(fc, d1, d2, gamma),
            "comparaciones por pares": k * (k - 1) / 2,
            "cota del error global con pruebas t por pares": min(1.0, a * k * (k - 1) / 2)}


def _curvas(p):
    d, s, k, n, a, gamma = _leer(p)
    d1, d2 = k - 1, k * (n - 1)
    r = _resultados(p)
    fc = r["F crítico"]
    x = np.linspace(0.02, max(3.2 * fc, min(60.0, (1 + gamma / d1) * 2.2)), 220)
    y0, y1 = D.pdf_f(x, d1, d2), _densidad(x, d1, d2, gamma)
    tope = 1.1
    return {"lineas": {f"F si $H_0$ es cierta ({d1} y {d2} g. l.)": (x, np.minimum(y0, tope), config.GRIS),
                       "F con estas medias": (x, np.minimum(y1, tope), config.AZUL2),
                       "valor crítico": (np.array([fc, fc]), np.array([0.0, 0.6]), config.ROJO)},
            "anotacion": (f"rechazar si F ≥ {fc:.2f}\n"
                          f"E(CMTR) = {r['E(CMTR)']:.1f},  E(CME) = {s ** 2:.1f}\n"
                          f"potencia = {r['potencia']:.3f}")}


def _ecuaciones_calibradas(p):
    d, s, k, n, a, gamma = _leer(p)
    r = _resultados(p)
    return [f"E(CMTR) = {s ** 2:.2f} + \\frac{{{gamma * s ** 2:.2f}}}{{{k - 1}}} = {r['E(CMTR)']:.2f}, \\quad E(CME) = {s ** 2:.2f}",
            f"\\gamma = \\frac{{{gamma * s ** 2:.2f}}}{{{s ** 2:.2f}}} = {gamma:.2f}",
            f"F = \\frac{{CMTR}}{{CME}} \\sim F_{{{k - 1},{k * (n - 1)}}}: \\text{{ crítico }} {r['F crítico']:.2f}",
            f"P(F \\geq {r['F crítico']:.2f}) = {r['potencia']:.4f}"]


_P0 = {"d": 4.0, "sigma": 5.3, "k": 3.0, "n": 5.0, "alfa": 5.0}


def _v_chemitech():
    sctr, sce, stc, f, pv = anova(_CHEMITECH)
    fc = D.cuantil_f(0.95, 2, 12)
    return abs(sctr - 520) < 1e-9 and abs(sce - 340) < 1e-9 and abs(stc - sctr - sce) < 1e-9 and abs(f - 9.18) < 0.005 \
        and abs(pv - 0.004) < 5e-4 and abs(fc - 3.89) < 0.005, \
        f"Chemitech: SCTR = {sctr:.0f}, SCE = {sce:.0f}, STC = {stc:.0f}; F = {f:.2f} (9,18), valor-p {pv:.4f} (0,004), crítico {fc:.2f} (3,89)"


def _v_dos_grupos():
    a, b = np.array([3.1, 4.0, 5.2, 4.4]), np.array([5.0, 6.1, 4.9, 6.4, 5.5])
    f = anova([a, b])[3]
    sp = math.sqrt((a.var(ddof=1) * 3 + b.var(ddof=1) * 4) / 7)
    t = (a.mean() - b.mean()) / (sp * math.sqrt(1 / 4 + 1 / 5))
    return abs(f - t * t) < 1e-10, f"con dos grupos F = {f:.4f} = t² de la prueba con varianza común"


def _simular(d, s, k, n, reps, semilla):
    g = np.random.default_rng(semilla)
    x = g.normal(0, s, (reps, k, n)) + (d * (np.arange(k) - (k - 1) / 2))[None, :, None]
    m = x.mean(axis=2)
    cmtr = n * m.var(axis=1, ddof=1)
    cme = x.var(axis=2, ddof=1).mean(axis=1)
    return cmtr, cme


def _v_esperanzas():
    d, s, k, n, a, gamma = _leer(_P0)
    cmtr, cme = _simular(d, s, k, n, 20000, 112)
    e1, e2 = s ** 2 * (1 + gamma / (k - 1)), s ** 2
    z = [abs(v.mean() - e) / (v.std() / math.sqrt(len(v))) for v, e in ((cmtr, e1), (cme, e2))]
    return max(z) < 4, f"20 000 experimentos: CMTR medio {cmtr.mean():.2f} (teoría {e1:.2f}) y CME medio {cme.mean():.2f} ({e2:.2f})"


def _v_potencia():
    peor = 0.0
    for d in (0.0, 2.0, 4.0):
        p = dict(_P0, d=d)
        _d, s, k, n, a, gamma = _leer(p)
        fc = D.cuantil_f(0.95, k - 1, k * (n - 1))
        cmtr, cme = _simular(d, s, k, n, 20000, 113)
        q = _potencia(fc, k - 1, k * (n - 1), gamma)
        peor = max(peor, abs(float(np.mean(cmtr / cme >= fc)) - q) / math.sqrt(max(q * (1 - q), 0.01) / 20000))
    return peor < 4, f"rechazos simulados con d = 0, 2 y 4: a {peor:.1f} errores estándar de la F no central (con d = 0, el 5%)"


def _v_pares():
    """Con cuatro medias iguales y seis pruebas t, algún rechazo falso aparece mucho más del 5%."""
    g, reps = np.random.default_rng(114), 8000
    x = g.normal(0, 1, (reps, 4, 8))
    m, v = x.mean(axis=2), x.var(axis=2, ddof=1)
    tc = D.cuantil_t(0.975, 14)
    algun = np.zeros(reps, bool)
    for i in range(4):
        for j in range(i):
            algun |= np.abs(m[:, i] - m[:, j]) / np.sqrt((v[:, i] + v[:, j]) / 8) > tc
    f = float(algun.mean())
    return 0.12 < f <= 0.30, f"cuatro grupos iguales y seis pruebas t al 5%: algún rechazo falso en el {100 * f:.1f}% de los experimentos (cota 30%)"


MODELO = Modelo(
    id="e112", nivel=8, nombre="Análisis de varianza de un factor",
    xlabel="Cociente $F$ = CMTR/CME", ylabel="Densidad",
    parametros=[
        Parametro("d", _P0["d"], 0, 8, 0.5, "Separación entre medias contiguas", grupo="poblaciones", unidad="unidades",
                  definicion="diferencia entre las medias de dos grupos seguidos; con 0, H₀ es cierta"),
        Parametro("sigma", _P0["sigma"], 3, 10, 0.1, "Desviación dentro de los grupos σ", grupo="poblaciones", unidad="unidades",
                  definicion="la misma en todos los grupos"),
        Parametro("k", _P0["k"], 2, 6, 1, "Número de grupos k", grupo="diseño", unidad="grupos", definicion="tratamientos que se comparan"),
        Parametro("n", _P0["n"], 2, 30, 1, "Datos por grupo n", grupo="diseño", unidad="datos", definicion="réplicas de cada tratamiento"),
        Parametro("alfa", _P0["alfa"], 1, 20, 1, "Nivel de significancia α", grupo="diseño", unidad="%", definicion="probabilidad de rechazar si todas las medias son iguales"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo se decide si varias medias difieren comparando dos varianzas, y por qué no basta con comparar los grupos de dos en dos?",
        contexto="Fisher lo desarrolló ante los ensayos agrícolas de la estación de Rothamsted, donde el suelo y el drenaje tapaban las diferencias; su libro "
                 "es de 1925. La idea: si los tratamientos no hacen nada, la variación entre las medias "
                 "y la de dentro de los grupos estiman la misma σ². Si hacen algo, la primera se infla.",
        autores="Fisher (1925), según Larsen y Marx (pp. 595 y 620).",
        supuestos=["Poblaciones normales con la misma varianza.", "Observaciones independientes.", "Igual número de datos por grupo."],
        variables=[("μ_j", "medias de los grupos — exógenas"), ("CMTR, CME", "cuadrados medios de los tratamientos y del error — aleatorios"),
                   ("F", "su cociente"), ("γ", "parámetro de no centralidad")],
        ecuaciones=[
            Ecuacion("STC = SCTR + SCE", "partición de la variación", "la total se reparte entre los tratamientos y el error",
                     Fuente(896, "518", 552, "suma total de cuadrados (STC)", "partición"), "(13.14)", relacion="literal"),
            Ecuacion("F = \\frac{CMTR}{CME}", "estadístico de prueba",
                     "si las medias son iguales es F con k − 1 y n_T − k grados de libertad",
                     Fuente(896, "516", 550, "proporcionan dos estimaciones insesgadas", "el cociente"), "(13.12)", relacion="literal",
                     notacion="n_T = kn"),
            Ecuacion("E[SSTR/(k-1)] = \\sigma^2 + \\frac{1}{k-1}\\sum_{j=1}^k n_j(\\mu_j-\\mu)^2", "cuadrado medio esperado",
                     "igual a σ² solo si las medias coinciden",
                     Fuente(542, "601", 612, "the expected value of the numerator of F", "E(CMTR)"), "(12.2.3)", relacion="literal",
                     notacion="SSTR/(k−1) → CMTR"),
            Ecuacion("\\gamma = \\frac{1}{\\sigma^2}\\sum_{j=1}^k n_j(\\mu_j-\\mu)^2", "no centralidad",
                     "bajo H₁, F es no central con k − 1 y n − k grados y este parámetro",
                     Fuente(542, "628", 639, "the noncentral F will shift more and more to the right", "F no central"), "s. n.", relacion="literal")],
        derivacion=["\\sum_j\\sum_i (x_{ij}-\\bar x)^2 = \\sum_j n(\\bar x_j-\\bar x)^2 + \\sum_j\\sum_i (x_{ij}-\\bar x_j)^2",
                    "E(CME) = \\sigma^2, \\quad E(CMTR) = \\sigma^2 + \\frac{1}{k-1}\\sum_j n(\\mu_j-\\mu)^2",
                    "\\gamma = \\frac{1}{\\sigma^2}\\sum_j n(\\mu_j-\\mu)^2 \\quad \\Rightarrow \\quad E(CMTR) = \\sigma^2\\left(1 + \\frac{\\gamma}{k-1}\\right)",
                    "\\mu_1 = \\cdots = \\mu_k \\quad \\Rightarrow \\quad F = \\frac{CMTR}{CME} \\sim F_{k-1,\\,k(n-1)}"],
        intuicion="Si los grupos fueran iguales, sus medias bailarían solo lo que manda σ/√n. F pregunta si bailan más de la cuenta. No dice cuál "
                  "grupo es distinto: solo que alguno lo es. Comparar de dos en dos al 5% acumula errores: con tres pares, la probabilidad de algún "
                  "rechazo falso puede llegar a 15%.",
        equilibrio="F suele rondar 1 si las medias son iguales y crece con la separación, con n y con 1/σ. La potencia depende de todo ello por γ.",
        limitaciones=["Rechazar no dice qué medias difieren: hacen falta comparaciones posteriores.", "Con varianzas distintas entre grupos la F deja de ser la del modelo.",
                      "Medias igualmente separadas: un patrón entre muchos."],
        evolucion="Generaliza la prueba t de dos muestras (tema e109; con dos grupos F = t²) y usa la F (e61) y la potencia (e99).",
        fuentes=[Fuente(542, "620", 631, "The work at Rothamsted brought him face-to-face with the very", "el contexto: Fisher"),
                 Fuente(896, "527", 561, "tasa de error tipo I por comparación y tasa de error tipo I por experimentación", "el error que se acumula al comparar de dos en dos"),
                 Fuente(896, "518", 552, "se puede demostrar que estos resultados observados para el análisis", "la partición STC = SCTR + SCE"),
                 Fuente(542, "602", 613, "are especially helpful in identifying the various test statistics", "la tabla ANOVA")],
        graficos=[FuenteGrafica("reproduce", Fuente(896, "517", 551, "Distribución de muestreo de",
                                           "la distribución del cociente y su cola"),
                                "FIGURA 13.4", ejes="CMTR/CME (x) y densidad (y)",
                                como="la densidad F bajo H₀ y el valor crítico"),
                  FuenteGrafica("deriva", Fuente(542, "628", 639, "the noncentral F will shift more and more to the right",
                                           "la F no central"),
                                "12.A.3.2", ejes="cociente F (x) y densidad (y)",
                                como="la densidad de la F no central con las medias del modelo, por mezcla de Poisson",
                                busqueda=[542, 896, 723, 715, 250, 9802])],
    ),
    escenarios=[
        Escenario("h0_cierta", "las medias son iguales (d = 0)", {"d": 0.0},
                  "Las dos curvas coinciden: F pasa del crítico solo el 5% de las veces y E(CMTR) = E(CME).",
                  cadena=["d = 0", "γ = 0", "F central", "rechazo = α"],
                  fuente=Fuente(896, "516", 550, "CMTR y el CME proporcionan dos estimaciones insesgadas", "si H₀ es cierta las dos estiman σ²")),
        Escenario("mas_separadas", "medias más separadas (d = 7)", {"d": 7.0},
                  "Cuanto más se aleja H₁ de H₀, más se corre la F a la derecha y más potencia: γ sube de 5,7 a 17,4 y la potencia, de 0,45 a 0,92.",
                  cadena=["↑d", "↑γ", "F a la derecha", "↑potencia"],
                  fuente=Fuente(542, "628", 639, "As H1 gets farther from H0", "más lejos de H₀, más potencia")),
        Escenario("mucho_ruido", "más variación dentro de los grupos (σ = 8)", {"sigma": 8.0},
                  "Con más dispersión interna, las mismas medias destacan menos: γ cae de 5,7 a 2,5 y la potencia baja de 0,45 a 0,22.",
                  cadena=["↑σ", "↑CME", "↓γ", "↓potencia"],
                  fuente=Fuente(896, "512", 546, "La variación dentro de cada una de las muestras también tiene efecto sobre la", "la variación interna")),
    ],
    verificaciones=[
        Verificacion("el experimento de Chemitech (F = 9,18)", _v_chemitech),
        Verificacion("con dos grupos F = t²", _v_dos_grupos),
        Verificacion("E(CMTR) y E(CME) por simulación", _v_esperanzas),
        Verificacion("potencia: F no central contra simulación", _v_potencia),
        Verificacion("pruebas t por pares: error global", _v_pares),
    ],
)

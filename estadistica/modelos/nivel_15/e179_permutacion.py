"""simuladores/estadistica/modelos/nivel_15/e179_permutacion.py — prueba de permutación de dos muestras (sección XV).

Si H₀: F_X = F_Y es cierta, las etiquetas de grupo son intercambiables: se barajan las n_X + n_Y observaciones y se recalcula
  T = (x̄ − ȳ)/(s √(1/n_X + 1/n_Y))      valor-p = proporción de barajados con |T*| ≥ |T|
Datos: los ocho textos de Twain y las diez cartas de Snodgrass (Wasserman, ejercicio 10.7), en palabras de tres letras por mil.
Reúne el tema e179 (permutaciones y pruebas de aleatorización) del temario.
"""

import itertools
import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

_TWAIN = np.array([225, 262, 217, 240, 230, 229, 235, 217], float)
_QCS = np.array([209, 205, 196, 210, 202, 207, 224, 223, 220, 201], float)
_NX, _NY = len(_TWAIN), len(_QCS)


def _datos(resta, extra):
    """Twain menos `resta`; a su dato mayor, además, se le suma `extra`."""
    x = _TWAIN - resta
    x[int(np.argmax(x))] += extra
    return x, _QCS


def _t_de_suma(sx, total, cuad, nx, ny):
    """T (13.11) de una partición de los datos: basta la suma del primer grupo, porque el total y la suma de cuadrados no cambian."""
    mx, my = sx / nx, (total - sx) / ny
    sce = np.maximum(cuad - nx * mx ** 2 - ny * my ** 2, 1e-12)
    return (mx - my) / np.sqrt(sce / (nx + ny - 2) * (1 / nx + 1 / ny))


@lru_cache(maxsize=128)
def _barajados(resta, extra, B, semilla):
    """(T observado, B valores de T con las etiquetas barajadas)."""
    x, y = _datos(resta, extra)
    z = np.concatenate([x, y])
    g = np.random.default_rng(semilla)
    orden = np.argpartition(g.random((B, len(z))), _NX, axis=1)[:, :_NX]
    tot, cua = float(z.sum()), float((z ** 2).sum())
    return float(_t_de_suma(x.sum(), tot, cua, _NX, _NY)), _t_de_suma(z[orden].sum(axis=1), tot, cua, _NX, _NY)


def _leer(p):
    return _barajados(round(p["resta"], 6), round(p["extra"], 6), int(round(p["B"])), int(round(p["semilla"])))


def _resultados(p):
    t, ts = _leer(p)
    x, y = _datos(p["resta"], p["extra"])
    pv = float(np.mean(np.abs(ts) >= abs(t) - 1e-9))
    return {"diferencia de medias": float(x.mean() - y.mean()), "estadístico T": t, "valor-p por permutación": pv,
            "error de simulación del valor-p": math.sqrt(pv * (1 - pv) / len(ts)), "valor-p con la t de 16 gl": 2 * D.cdf_t(-abs(t), _NX + _NY - 2),
            "repartos posibles": float(math.comb(_NX + _NY, _NX))}


def _curvas(p):
    t, ts = _leer(p)
    lim = max(4.0, 1.1 * abs(t), 1.05 * float(np.abs(ts).max()))
    clases = 48
    k, b = np.histogram(ts, bins=clases, range=(-lim, lim))
    h = b[1] - b[0]
    x = np.repeat(b, 2)
    y = np.concatenate([[0.0], np.repeat(k, 2), [0.0]]).astype(float)
    g = np.linspace(-lim, lim, 300)
    r = _resultados(p)
    return {"lineas": {"T con las etiquetas barajadas": (x, y, config.DORADO),
                       "distribución teórica: t con 16 gl": (g, D.pdf_t(g, _NX + _NY - 2) * len(ts) * h, config.AZUL2),
                       "T observado": (np.array([t, t]), np.array([0.0, 1.05 * float(k.max())]), config.ROJO)},
            "anotacion": (f"T = {t:.2f};  diferencia {r['diferencia de medias']:.1f}\n"
                          f"valor-p por permutación {r['valor-p por permutación']:.4f}\n"
                          f"con la t de 16 gl {r['valor-p con la t de 16 gl']:.4f}")}


def _ecuaciones_calibradas(p):
    t, ts = _leer(p)
    x, y = _datos(p["resta"], p["extra"])
    r = _resultados(p)
    s = math.sqrt(((_NX - 1) * x.var(ddof=1) + (_NY - 1) * y.var(ddof=1)) / (_NX + _NY - 2))
    n = int(round(r["valor-p por permutación"] * len(ts)))
    return [f"T = \\frac{{{x.mean():.2f} - {y.mean():.2f}}}{{{s:.2f}\\,\\sqrt{{1/{_NX} + 1/{_NY}}}}} = {t:.3f}",
            f"\\text{{valor-p}} = \\frac{{\\#\\{{|T^*| \\geq {abs(t):.3f}\\}}}}{{B}} = \\frac{{{n}}}{{{len(ts)}}} = {r['valor-p por permutación']:.4f}",
            f"\\binom{{{_NX + _NY}}}{{{_NX}}} = {math.comb(_NX + _NY, _NX)} \\ \\text{{repartos distintos de las etiquetas}}"]


_P0 = {"resta": 0.0, "extra": 0.0, "B": 10000.0, "semilla": 1.0}


def _v_exacta():
    """Todos los repartos (43 758) frente a los 10 000 barajados, con la diferencia de base y con una menor."""
    z0 = np.array(list(itertools.combinations(range(18), 8)))
    res = []
    for resta in (0.0, 12.0):
        x, y = _datos(resta, 0.0)
        z = np.concatenate([x, y])
        tt = _t_de_suma(z[z0].sum(1), float(z.sum()), float((z ** 2).sum()), 8, 10)
        t = float(_t_de_suma(x.sum(), float(z.sum()), float((z ** 2).sum()), 8, 10))
        ex = float(np.mean(np.abs(tt) >= abs(t) - 1e-9))
        mc = _resultados(dict(_P0, resta=resta))["valor-p por permutación"]
        res.append((ex, mc, abs(ex - mc) <= 4 * math.sqrt(ex * (1 - ex) / 10000)))
    return all(r[2] for r in res), f"exacto {res[0][0]:.5f} y simulado {res[0][1]:.5f}; con 12 menos, {res[1][0]:.4f} y {res[1][1]:.4f}"


def _v_juguete():
    """El ejemplo 10.19 de Wasserman, (1, 9, 3): 4/6 de las permutaciones superan el valor observado."""
    t = [abs((a + b) / 2 - c) for a, b, c in itertools.permutations((1, 9, 3))]
    return sorted(t) == [2, 2, 5, 5, 7, 7] and sum(v > 2 for v in t) / 6 == 4 / 6, f"T de las seis permutaciones: {sorted(t)}; valor-p 4/6"


def _v_gen():
    """El gen 1 del ejemplo 10.20: diferencia de medianas 710; el valor-p de la obra, 0,045, es el de «mayor que»."""
    z = np.array([230, -1350, -1580, -400, -760, 970, 110, -50, -190, -200], float)
    c = np.array(list(itertools.combinations(range(10), 5)))
    m = np.ones((len(c), 10), bool)
    m[np.arange(len(c))[:, None], c] = False
    otros = np.array([z[f] for f in m])
    t = np.abs(np.median(z[c], axis=1) - np.median(otros, axis=1))
    mayor, igual = float(np.mean(t > 710 + 1e-9)), float(np.mean(t >= 710 - 1e-9))
    return abs(np.median(z[:5]) - np.median(z[5:])) == 710 and abs(mayor - 0.045) < 0.005, \
        f"252 repartos: {mayor:.3f} supera 710 (0,045 simulado en la obra); contando los empates, {igual:.3f}"


def _v_vacuna():
    """La vacuna contra la malaria de OpenIntro: 11 infectados entre 14 vacunados y 6 sin vacuna; exacto por combinatoria."""
    ex = math.comb(6, 6) * math.comb(14, 5) / math.comb(20, 11)
    g = np.random.default_rng(2)
    inf = np.argsort(g.random((20000, 20)), axis=1)[:, :11]
    d = (inf >= 14).sum(1) / 6 - (inf < 14).sum(1) / 14
    f = float(np.mean(d >= 6 / 6 - 5 / 14 - 1e-9))
    return abs(f - ex) < 4 * math.sqrt(ex * (1 - ex) / 20000) and ex < 0.02, f"diferencia de 64,3 puntos o más por puro azar: exacto {ex:.4f}, barajando {f:.4f} (2 de 100 en la obra)"


def _v_tamano():
    """Con H₀ cierta y una población asimétrica, el valor-p por permutación rechaza el 5% de las veces."""
    g, reps, B = np.random.default_rng(79), 600, 400
    n = 0
    for _ in range(reps):
        z = g.exponential(1, 12)
        tot, cua = z.sum(), (z ** 2).sum()
        t = abs(_t_de_suma(z[:5].sum(), tot, cua, 5, 7))
        ts = np.abs(_t_de_suma(z[np.argsort(g.random((B, 12)), axis=1)[:, :5]].sum(1), tot, cua, 5, 7))
        n += np.mean(ts >= t - 1e-9) <= 0.05
    f = n / reps
    return abs(f - 0.05) < 4 * math.sqrt(0.0475 / reps), f"muestras de 5 y 7 exponenciales iguales: se rechaza el {100 * f:.1f}% (600 simulaciones)"


MODELO = Modelo(
    id="e179", nivel=15, nombre="Prueba de permutación",
    xlabel="Estadístico $T$ si $H_0$ es cierta", ylabel="Frecuencia",
    parametros=[
        Parametro("resta", _P0["resta"], 0, 30, 1, "Lo que se resta a Twain", grupo="datos", unidad="palabras por mil",
                  definicion="cuánto se bajan las ocho proporciones de Twain: con 22 las dos medias casi coinciden"),
        Parametro("extra", _P0["extra"], 0, 200, 5, "Lo que se suma a su dato mayor", grupo="datos", unidad="palabras por mil",
                  definicion="convierte un dato de Twain en atípico"),
        Parametro("B", _P0["B"], 500, 20000, 500, "Barajados B", grupo="simulación", unidad="barajados", definicion="veces que se reparten al azar las etiquetas"),
        Parametro("semilla", _P0["semilla"], 1, 60, 1, "Simulación (semilla)", grupo="simulación", unidad="", definicion="qué conjunto de barajados se usa"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo se sabe si dos grupos difieren sin suponer qué distribución tienen los datos ni apelar a muestras grandes?",
        contexto="Diez cartas firmadas por Quintus Curtius Snodgrass se atribuyeron a Mark Twain. Si las hubiera escrito él, qué texto lleva qué etiqueta daría igual: se barajan "
                 "las etiquetas y se mira si la diferencia observada es rara.",
        autores="Los datos son de Brinegar (1963); la exposición, de Wasserman (2003) y de James et al.",
        supuestos=["Si H₀ es cierta, las dos muestras salen de la misma distribución y las etiquetas son intercambiables.", "Observaciones independientes."],
        variables=[("T", "estadístico de los datos"), ("T*_b", "estadístico del barajado b — endógena"), ("B", "barajados — exógena"), ("resta, extra", "experimentos sobre los datos")],
        ecuaciones=[
            Ecuacion("T = \\frac{\\hat\\mu_X - \\hat\\mu_Y}{s\\,\\sqrt{\\frac{1}{n_X} + \\frac{1}{n_Y}}}, \\qquad s = \\sqrt{\\frac{(n_X-1)\\,s_X^2 + (n_Y-1)\\,s_Y^2}{n_X+n_Y-2}}", "estadístico", "la t de dos muestras; sin normalidad no se sabe su distribución",
                     Fuente(9795, "574", 585, "the two-sample t-statistic takes the form", "estadístico"), "(13.11)", relacion="literal"),
            Ecuacion("\\text{valor-p} = \\frac{\\sum_{b=1}^{B} 1(|T^{*b}| \\geq |T|)}{B}", "valor-p por permutación", "la fracción de barajados tan extremos como lo observado",
                     Fuente(9795, "575", 586, "the fraction of permuted datasets for which the value of the test statistic", "valor-p"), "(13.12)", relacion="literal"),
            Ecuacion("P_0(T > t_{obs}) = \\frac{1}{N!}\\,\\sum_{j=1}^{N!} I(T_j > t_{obs})", "valor-p exacto", "con todas las permutaciones; aquí bastan los C(18, 8) = 43 758 repartos",
                     Fuente(250, "162", 178, "Under the null hypothesis, each of these values is", "valor-p exacto"), "s. n.", relacion="literal")],
        derivacion=["H_0: F_X = F_Y \\quad \\Rightarrow \\quad \\text{las } N! \\text{ ordenaciones de los datos son igualmente probables}",
                    "T \\text{ solo depende de qué datos van al primer grupo: } \\binom{N}{n_X} \\text{ repartos}",
                    "P_0(|T| \\geq |t_{obs}|) = \\frac{\\#\\{\\text{repartos con } |T_j| \\geq |t_{obs}|\\}}{\\binom{N}{n_X}} \\approx \\frac{1}{B}\\,\\sum_b 1(|T^{*b}| \\geq |t_{obs}|)"],
        intuicion="Barajar las etiquetas fabrica, con los mismos datos, el mundo en que no hay diferencia entre los grupos. Si en ese mundo casi nunca sale una T como la observada, "
                  "cuesta creer que la diferencia sea azar.",
        equilibrio="Con B grande el valor-p simulado se acerca al exacto; en muestras grandes, los dos se parecen al de la t.",
        limitaciones=["Contrasta que las distribuciones sean iguales, no solo las medias: si difieren en dispersión, también puede rechazar.",
                      "Wasserman cuenta los valores mayores que el observado y James et al. los mayores o iguales, que es lo que se usa: con pocos datos y empates cambia el resultado.",
                      "`resta` y `extra` son experimentos sobre los datos (calibración ilustrativa)."],
        evolucion="Con normalidad, la t de dos muestras sobre los mismos datos es e109; si en vez de los datos se barajan sus rangos, es Mann-Whitney (e117). El bootstrap (e174) "
                  "remuestrea con reemplazo y sirve para estimar errores, no para imponer H₀.",
        fuentes=[Fuente(250, "161", 177, "The permutation test is a nonparametric method for testing whether two", "qué contrasta"),
                 Fuente(250, "171", 187, "were signed", "los datos"),
                 Fuente(250, "164", 180, "The permutation test is thus most useful", "para qué sirve"),
                 Fuente(11085, "83", 83, "We simulated these differences assuming that the independence model was true", "la vacuna")],
        graficos=[FuenteGrafica("reproduce", Fuente(9795, "576", 587, "Its theoretical and re-sampling null distributions are almost identical", "las dos distribuciones nulas"),
                                "FIGURE 13.7", "valor del estadístico en el horizontal y frecuencia en el vertical",
                                "el histograma de T con las etiquetas barajadas, la distribución teórica escalada a B y el valor observado; con los datos de Twain en lugar del gen 11"),
                  FuenteGrafica("reproduce", Fuente(9795, "577", 588, "theoretical and re-sampling null distributions are quite different", "con un dato atípico"),
                                "FIGURE 13.8", "los mismos ejes", "con un dato muy alejado, la distribución barajada deja de parecerse a la teórica")],
    ),
    escenarios=[
        Escenario("sin_diferencia", "se restan 22 a Twain", {"resta": 22.0},
                  "Las medias casi coinciden y la T observada cae en el centro: casi cualquier barajado da una diferencia igual o mayor, y el valor-p es 0,98.",
                  cadena=["medias iguales", "T cerca de 0", "casi todos los barajados la superan", "valor-p cercano a 1"],
                  fuente=Fuente(250, "162", 178, "Assuming we reject when T is large, the p-value is", "qué se rechaza")),
        Escenario("diferencia_menor", "se restan 12 a Twain", {"resta": 12.0},
                  "Con una diferencia de diez palabras por mil, cerca del 10% de los barajados la iguala: no basta para rechazar al 5%.",
                  cadena=["↓ diferencia", "↓T", "más barajados la igualan", "↑ valor-p"],
                  fuente=Fuente(9795, "574", 585, "provides evidence against H0", "T y la evidencia")),
        Escenario("atipico", "un dato de Twain muy alejado (200 más)", {"extra": 200.0},
                  "El dato alejado infla la desviación: T baja de 3,9 a 1,8 aunque la diferencia de medias suba a 47. La distribución barajada se parte en dos, según a "
                  "qué grupo le toque ese dato, y la t ya no la describe: 0,09 con ella y 0,0007 por permutación.",
                  cadena=["un dato muy alejado", "↑s, ↓T", "distribución barajada con dos jorobas", "la t teórica no vale"],
                  fuente=Fuente(9795, "576", 587, "fact that a single observation in the 877th gene is very far from the other", "un dato alejado")),
    ],
    verificaciones=[
        Verificacion("todos los repartos frente a los barajados", _v_exacta),
        Verificacion("el ejemplo 10.19 de Wasserman", _v_juguete),
        Verificacion("el gen 1 del ejemplo 10.20", _v_gen),
        Verificacion("la vacuna contra la malaria de OpenIntro", _v_vacuna),
        Verificacion("el tamaño es el nominal sin normalidad", _v_tamano),
    ],
)

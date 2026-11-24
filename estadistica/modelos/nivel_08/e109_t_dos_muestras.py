"""simuladores/estadistica/modelos/nivel_08/e109_t_dos_muestras.py — diferencia de dos medias: t agrupada, Welch y pareada (sección VIII).

H₀: μ_X = μ_Y con dos muestras normales (Larsen y Marx, sección 9.2; Anderson et al., sección 10.3):
  agrupada   t = (x̄ − ȳ)/(s_p √(1/n + 1/m)),  n + m − 2 gl          (σ_X = σ_Y)
  Welch      w = (x̄ − ȳ)/√(s_X²/n + s_Y²/m),  ν gl                  (σ_X ≠ σ_Y)
  pareada    t = d̄/(s_d/√n),  n − 1 gl,  s_d² = s_X² + s_Y² − 2 r s_X s_Y
Reúne los temas e109 (dos muestras independientes) y e110 (pareada) del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
from modelos import _figuras as F
import config

# Caso 9.2.1 de Larsen y Marx: proporción de palabras de tres letras en ocho textos de Twain y en diez cartas de Snodgrass.
_TWAIN = np.array([.225, .262, .217, .240, .230, .229, .235, .217])
_QCS = np.array([.209, .205, .196, .210, .202, .207, .224, .223, .220, .201])
# Caso 9.2.3: rentabilidad del patrimonio de doce empresas con más ventas y doce con menos.
_GRANDES = np.array([21, 23, 13, 22, 7, 17, 19, 11, 2, 30, 15, 43], float)
_CHICAS = np.array([21, 21, 14, 31, 19, 19, 11, 29, 20, 27, 27, 24], float)
# Tabla 10.2 de Anderson et al.: minutos de seis trabajadores con dos métodos.
_M1, _M2 = np.array([6.0, 5.0, 7.0, 6.2, 6.0, 6.4]), np.array([5.4, 5.2, 6.5, 5.9, 6.0, 5.8])

_ALFA = 0.01                                                       # el nivel del caso 9.2.1, en dos colas
_NOMBRES = ("agrupada", "Welch", "pareada")


def _tres(d, sx, sy, n, m, r):
    """((t, gl) agrupada, (w, ν) de Welch, (t, gl) pareada); la pareada usa n pares."""
    sp2 = ((n - 1) * sx ** 2 + (m - 1) * sy ** 2) / (n + m - 2)
    a, b = sx ** 2 / n, sy ** 2 / m
    nu = (a + b) ** 2 / (a ** 2 / (n - 1) + b ** 2 / (m - 1))
    sd2 = sx ** 2 + sy ** 2 - 2 * r * sx * sy
    return ((d / math.sqrt(sp2 * (1 / n + 1 / m)), n + m - 2), (d / math.sqrt(a + b), int(math.floor(nu + 0.5))),
            (d / math.sqrt(sd2 / n), n - 1))


def _leer(p):
    n, m = int(round(p["n"])), int(round(p["m"]))
    return _tres(p["d"], p["sx"], p["sy"], n, m, p["r"]), min(2, max(0, int(round(p["metodo"])))), _ALFA


def _valor_p(t, gl):
    return 2 * D.cdf_t(-abs(t), gl)


def _resultados(p):
    tres, k, a = _leer(p)
    t, gl = tres[k]
    return {"estadístico t": t, "grados de libertad": float(gl), "valor crítico": D.cuantil_t(1 - a / 2, gl),
            "valor-p (dos colas)": _valor_p(t, gl), "t agrupada": tres[0][0], "t de Welch": tres[1][0],
            "grados de libertad de Welch": float(tres[1][1]), "t pareada con n pares": tres[2][0]}


def _curvas(p):
    tres, k, a = _leer(p)
    t, gl = tres[k]
    c = D.cuantil_t(1 - a / 2, gl)
    lim = max(4.5, 1.12 * abs(t), 1.15 * c)
    x = np.linspace(-lim, lim, 500)
    f = D.pdf_t(x, gl)
    alto = float(D.pdf_t(0.0, gl))
    rx, ry = F.verticales([-c, c], [0.35 * alto] * 2)
    veredicto = "se rechaza" if abs(t) >= c else "no se rechaza"
    return {"lineas": {f"t de Student, {gl} gl": (x, f, config.AZUL2),
                       f"valores críticos, α = {a:.2f}": (rx, ry, config.ROJO),
                       "estadístico observado": (np.array([t, t]), np.array([0.0, 0.6 * alto]), config.DORADO)},
            "anotacion": (f"prueba {_NOMBRES[k]}: t = {t:.2f}\n"
                          f"crítico ±{c:.3f}: {veredicto} $H_0$\n"
                          f"valor-p = {_valor_p(t, gl):.4f}")}


def _ecuaciones_calibradas(p):
    tres, k, a = _leer(p)
    n, m = int(round(p["n"])), int(round(p["m"]))
    sp = math.sqrt(((n - 1) * p["sx"] ** 2 + (m - 1) * p["sy"] ** 2) / (n + m - 2))
    sd = math.sqrt(p["sx"] ** 2 + p["sy"] ** 2 - 2 * p["r"] * p["sx"] * p["sy"])
    return [f"s_p = {sp:.3f}, \\qquad t = \\frac{{{p['d']:g}}}{{{sp:.3f}\\,\\sqrt{{1/{n} + 1/{m}}}}} = {tres[0][0]:.3f} \\quad ({n + m - 2}\\ \\text{{gl}})",
            f"w = \\frac{{{p['d']:g}}}{{\\sqrt{{{p['sx']:g}^2/{n} + {p['sy']:g}^2/{m}}}}} = {tres[1][0]:.3f}, \\qquad \\nu = {tres[1][1]}",
            f"s_d = {sd:.3f}, \\qquad t = \\frac{{{p['d']:g}}}{{{sd:.3f}/\\sqrt{{{n}}}}} = {tres[2][0]:.3f} \\quad ({n - 1}\\ \\text{{gl}})"]


_P0 = {"d": 22.2, "sx": 14.5, "sy": 9.8, "n": 8.0, "m": 10.0, "r": 0.0, "metodo": 0.0}


def _de_datos(x, y, r=0.0):
    return _tres(x.mean() - y.mean(), x.std(ddof=1), y.std(ddof=1), len(x), len(y), r)


def _v_twain():
    t, gl = _de_datos(_TWAIN, _QCS)[0]
    c = D.cuantil_t(0.995, 16)
    return gl == 16 and abs(t - 3.88) < 5e-3 and abs(c - 2.9208) < 1e-4, f"Twain y Snodgrass: t = {t:.2f} con 16 gl; crítico {c:.4f} (Larsen y Marx: 3,88 y 2,9208)"


def _v_forbes():
    w, nu = _de_datos(_GRANDES, _CHICAS)[1]
    c = D.cuantil_t(0.975, nu)
    return abs(w + 0.928) < 0.02 and nu == 17 and abs(c - 2.1098) < 1e-4, f"empresas de Forbes: w = {w:.3f} (la obra, con medias redondeadas, −0,928), ν = {nu} y crítico {c:.4f}"


def _v_pareada():
    d = _M1 - _M2
    t = float(d.mean() / (d.std(ddof=1) / math.sqrt(6)))
    r = float(np.corrcoef(_M1, _M2)[0, 1])
    t2, gl = _de_datos(_M1, _M2, r)[2]
    ind = _de_datos(_M1, _M2)[0][0]
    return abs(t - 2.196) < 5e-3 and abs(t - t2) < 1e-10 and gl == 5 and abs(_valor_p(t, 5) - 0.080) < 1e-3, \
        f"Anderson et al.: t = {t:.2f} y valor-p {_valor_p(t, 5):.3f} (2,20 y 0,080); con r = {r:.2f} sale lo mismo; como independientes, t = {ind:.2f}"


def _v_tamano():
    """Con σ_X = 4σ_Y y la muestra pequeña en X, la agrupada rechaza de más con H₀ cierta; Welch, casi lo que promete."""
    g, reps, n, m = np.random.default_rng(109), 20000, 6, 24
    x, y = g.normal(0, 4, (reps, n)), g.normal(0, 1, (reps, m))
    dif, vx, vy = x.mean(1) - y.mean(1), x.var(1, ddof=1), y.var(1, ddof=1)
    t = dif / np.sqrt(((n - 1) * vx + (m - 1) * vy) / (n + m - 2) * (1 / n + 1 / m))
    a, b = vx / n, vy / m
    w = dif / np.sqrt(a + b)
    nu = np.floor((a + b) ** 2 / (a ** 2 / (n - 1) + b ** 2 / (m - 1)) + 0.5).astype(int)
    crit = np.array([0.0] + [D.cuantil_t(0.975, int(v)) for v in range(1, n + m)])
    ft, fw = float(np.mean(np.abs(t) >= D.cuantil_t(0.975, n + m - 2))), float(np.mean(np.abs(w) >= crit[nu]))
    return ft > 0.15 and abs(fw - 0.05) < 0.012, f"rechazos con H₀ cierta al 5%: agrupada {100 * ft:.1f}%, Welch {100 * fw:.1f}% (n = 6, m = 24, σ 4 a 1)"


def _v_welch_dos_formas():
    """ν escrito con las varianzas y con su cociente θ̂ (teorema 9.2.3) es el mismo; y está entre min(n, m) − 1 y n + m − 2."""
    g, peor, dentro = np.random.default_rng(7), 0.0, True
    for _ in range(200):
        n, m = int(g.integers(2, 40)), int(g.integers(2, 40))
        v, u = g.uniform(0.1, 9, 2)
        a, b, th = v / n, u / m, v / u
        uno = (a + b) ** 2 / (a ** 2 / (n - 1) + b ** 2 / (m - 1))
        dos = (th + n / m) ** 2 / (th ** 2 / (n - 1) + (n / m) ** 2 / (m - 1))
        peor = max(peor, abs(uno / dos - 1))
        dentro = dentro and min(n, m) - 1 - 1e-9 <= uno <= n + m - 2 + 1e-9
    return peor < 1e-12 and dentro, f"200 casos al azar: las dos expresiones coinciden ({peor:.0e}) y min(n,m) − 1 ≤ ν ≤ n + m − 2"


MODELO = Modelo(
    id="e109", nivel=8, nombre="Prueba t de dos muestras: agrupada, Welch y pareada",
    xlabel="$t$", ylabel="Densidad si $H_0$ es cierta",
    parametros=[
        Parametro("d", _P0["d"], -30, 30, 0.1, "Diferencia de medias x̄ − ȳ", grupo="datos", unidad="unidad de los datos",
                  definicion="media de la primera muestra menos la de la segunda (en la base, palabras de tres letras por mil)"),
        Parametro("sx", _P0["sx"], 0.3, 30, 0.01, "Desviación s_X", grupo="datos", unidad="unidad de los datos", definicion="desviación estándar de la primera muestra"),
        Parametro("sy", _P0["sy"], 0.3, 30, 0.01, "Desviación s_Y", grupo="datos", unidad="unidad de los datos", definicion="desviación estándar de la segunda muestra"),
        Parametro("n", _P0["n"], 3, 60, 1, "Tamaño n", grupo="diseño", unidad="datos", definicion="datos de la primera muestra (o número de pares)"),
        Parametro("m", _P0["m"], 3, 60, 1, "Tamaño m", grupo="diseño", unidad="datos", definicion="datos de la segunda muestra; la pareada no lo usa"),
        Parametro("r", _P0["r"], -0.9, 0.9, 0.01, "Correlación dentro del par r", grupo="diseño", unidad="", definicion="correlación entre las dos mediciones de un mismo par; solo cuenta en la pareada"),
        Parametro("metodo", _P0["metodo"], 0, 2, 1, "Prueba (0 agrupada, 1 Welch, 2 pareada)", grupo="prueba", unidad="", definicion="qué supone la prueba: varianzas iguales, varianzas distintas o datos por pares"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Dos muestras dan medias distintas: ¿la diferencia es mayor de lo que produciría el azar, y qué prueba corresponde según cómo se tomaron los datos?",
        contexto="Larsen y Marx comparan la frecuencia de palabras de tres letras en textos de Mark Twain y en diez cartas firmadas por Quintus Curtius Snodgrass, de quien se "
                 "sospecha que era Twain. Con varianzas distintas el problema, el de Behrens y Fisher, no tiene solución exacta; Welch dio en 1938 la aproximación que se usa.",
        autores="Welch (1938) para varianzas distintas, según Larsen y Marx (p. 465).",
        supuestos=["Las dos poblaciones son normales.", "Agrupada: muestras independientes y la misma varianza.", "Welch: muestras independientes, varianzas cualesquiera.",
                   "Pareada: cada dato de una muestra va con uno de la otra y las diferencias son normales."],
        variables=[("x̄ − ȳ, s_X, s_Y, n, m, r", "datos — exógenas"), ("t, gl, valor-p", "estadístico y su referencia — endógenas"), ("α = 0,01", "nivel de la prueba, en dos colas")],
        ecuaciones=[
            Ecuacion("s_p^2 = \\frac{(n-1)\\,s_X^2 + (m-1)\\,s_Y^2}{n+m-2}", "varianza agrupada", "media de las dos varianzas, ponderada por sus grados de libertad",
                     Fuente(542, "459", 470, "be the two corresponding sample variances, and", "varianza agrupada"), "s. n.", relacion="literal"),
            Ecuacion("t = \\frac{\\bar x - \\bar y}{s_p\\,\\sqrt{1/n + 1/m}}", "t de dos muestras", "bajo H₀ es una t con n + m − 2 grados de libertad",
                     Fuente(542, "460", 471, "be independent random samples from normal", "t agrupada"), "9.2.2", relacion="literal"),
            Ecuacion("W = \\frac{\\bar X - \\bar Y - (\\mu_X - \\mu_Y)}{\\sqrt{S_X^2/n + S_Y^2/m}}", "estadístico de Welch", "cada varianza con su tamaño de muestra, sin suponerlas iguales",
                     Fuente(542, "466", 477, "the variances cannot be assumed equal", "Welch"), "9.2.3", relacion="literal"),
            Ecuacion("\\nu = \\frac{(\\hat\\theta + n/m)^2}{\\frac{1}{n-1}\\,\\hat\\theta^2 + \\frac{1}{m-1}\\,(n/m)^2}, \\qquad \\hat\\theta = \\frac{s_X^2}{s_Y^2}", "grados de libertad de Welch", "se redondean al entero más cercano",
                     Fuente(542, "466", 477, "Then W has approximately a Student t distribution with", "grados de libertad"), "9.2.3", relacion="literal"),
            Ecuacion("t = \\frac{\\bar d - \\mu_d}{s_d/\\sqrt n}", "t pareada", "la prueba de una muestra sobre las diferencias",
                     Fuente(896, "425", 459, "Con esta presunción, el estadístico", "t pareada"), "(10.9)", relacion="literal"),
            Ecuacion("s_d^2 = s_X^2 + s_Y^2 - 2\\,r\\,s_X\\,s_Y", "varianza de las diferencias", "cuanto más se parecen los dos datos de un par, menos varía su diferencia",
                     Fuente(9802, "329", 346, "For general X and Y, we have", "varianza de una diferencia"), "s. n.", relacion="algebra",
                     pasos="de Var(X − Y) = Var(X) + Var(Y) − 2 Cov(X, Y), con las varianzas de la muestra y Cov = r·s_X·s_Y por la definición 7.3.4 de correlación")],
        derivacion=["Var(\\bar X - \\bar Y) = \\frac{\\sigma_X^2}{n} + \\frac{\\sigma_Y^2}{m}",
                    "\\sigma_X = \\sigma_Y = \\sigma \\quad \\Rightarrow \\quad \\frac{\\bar X - \\bar Y - (\\mu_X - \\mu_Y)}{\\sigma\\,\\sqrt{1/n+1/m}} \\sim N(0,1), \\quad \\frac{(n+m-2)\\,S_p^2}{\\sigma^2} \\sim \\chi^2_{n+m-2}",
                    "\\frac{\\bar X - \\bar Y - (\\mu_X - \\mu_Y)}{S_p\\,\\sqrt{1/n+1/m}} \\sim t_{n+m-2}",
                    "\\sigma_X \\neq \\sigma_Y: \\quad \\frac{S_X^2}{n} + \\frac{S_Y^2}{m} \\approx \\left(\\frac{\\sigma_X^2}{n} + \\frac{\\sigma_Y^2}{m}\\right)\\frac{V}{\\nu}, \\quad V \\sim \\chi^2_\\nu",
                    "\\text{al igualar medias y varianzas:} \\quad \\nu = \\frac{(\\sigma_X^2/n + \\sigma_Y^2/m)^2}{\\frac{\\sigma_X^4}{n^2(n-1)} + \\frac{\\sigma_Y^4}{m^2(m-1)}}"],
        intuicion="El estadístico pregunta cuántos errores estándar separan las dos medias. Las tres pruebas difieren en cómo estiman ese error: juntando las varianzas, "
                  "dejándolas separadas o quitando lo que los dos datos de un par tienen en común.",
        equilibrio="Con tamaños iguales, la agrupada y la de Welch dan el mismo estadístico y solo cambian los grados de libertad. Con r > 0 el estadístico de la pareada es mayor, a cambio de menos grados de libertad; con r ≤ 0 no hay nada que ganar.",
        limitaciones=["Con varianzas muy distintas y la muestra pequeña en el grupo más disperso, la agrupada rechaza de más: 31% en vez de 5% en la simulación de abajo (n = 6, m = 24, desviaciones 4 a 1).", "La de Welch es aproximada: no hay solución exacta.",
                      "La pareada exige pares de verdad: no vale para dos muestras sueltas."],
        evolucion="Con más de dos grupos es el análisis de varianza (e112); sin normalidad, la de Mann y Whitney (e117) o una prueba de permutación (e179); la potencia es e99.",
        fuentes=[Fuente(542, "465", 476, "W is approximately distributed", "la aproximación de Welch"),
                 Fuente(542, "467", 478, "so the difference between x and y is not statistically significant", "el caso de Forbes"),
                 Fuente(896, "424", 458, "hay que considerar la columna de las diferencias", "la pareada usa solo las diferencias")],
        graficos=[FuenteGrafica("reproduce", Fuente(542, "462", 473, "Student t distribution with 16 df", "la t con 16 gl y sus dos regiones de rechazo"),
                                "Figure 9.2.1", "t en el horizontal y su densidad en el vertical",
                                "la curva t con 16 grados de libertad y los valores críticos ±2,9208; se añade el estadístico observado")],
    ),
    escenarios=[
        Escenario("welch", "sin suponer varianzas iguales", {"metodo": 1.0},
                  "El estadístico baja un poco y los grados de libertad caen de 16 a 12: la curva tiene más cola y el valor crítico sube, pero se sigue rechazando.",
                  cadena=["no se juntan las varianzas", "↓ grados de libertad", "colas más gruesas", "↑ valor crítico"],
                  fuente=Fuente(542, "466", 477, "the variances cannot be assumed equal", "varianzas distintas")),
        Escenario("forbes", "ventas y rentabilidad (12 empresas contra 12)", {"d": -3.3, "sx": 10.77, "sy": 5.98, "n": 12.0, "m": 12.0, "metodo": 1.0},
                  "La diferencia es de 3,3 puntos a favor de las empresas chicas, pero las grandes varían mucho: w = −0,93 queda entre ±2,90 (y entre ±2,11 al 5%, como en la obra) y no se rechaza.",
                  cadena=["mucha variación dentro de cada grupo", "↑ error estándar", "w cerca de 0", "no se rechaza H₀"],
                  fuente=Fuente(542, "467", 478, "falls in between the two", "caso 9.2.3")),
        Escenario("pareada", "seis trabajadores con los dos métodos", {"d": 0.3, "sx": 0.65, "sy": 0.46, "n": 6.0, "m": 6.0, "r": 0.87, "metodo": 2.0},
                  "Cada trabajador hace de su propio control: las diferencias varían poco (0,34) y t sube a 2,18, frente a 0,92 si se trataran como muestras sueltas. Aun así no llega a 2,571, el crítico del 5% en la obra, ni al 4,03 del 1% que se dibuja.",
                  cadena=["mismos sujetos en los dos métodos", "r alta", "↓ variación de las diferencias", "↑t"],
                  fuente=Fuente(896, "424", 458, "se elimina la variación entre los trabajadores", "pareadas")),
    ],
    verificaciones=[
        Verificacion("Twain y Snodgrass (caso 9.2.1 de Larsen y Marx)", _v_twain),
        Verificacion("Welch: las empresas de Forbes (caso 9.2.3)", _v_forbes),
        Verificacion("pareada: la tabla 10.2 de Anderson et al.", _v_pareada),
        Verificacion("con varianzas distintas la agrupada falla y Welch no", _v_tamano),
        Verificacion("los grados de libertad de Welch, de dos maneras", _v_welch_dos_formas),
    ],
)

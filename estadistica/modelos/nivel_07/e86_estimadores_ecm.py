"""simuladores/estadistica/modelos/nivel_07/e86_estimadores_ecm.py — insesgadez, consistencia y eficiencia (sección VII).

Cuatro estimadores de θ con una muestra de la uniforme en (0, θ) (los ejemplos y ejercicios de Larsen y Marx):
  2Ȳ (insesgado)   Y_máx (sesgado y consistente)   (n+1)Y_máx/n (insesgado y mejor)   (n+1)Y_mín (insesgado, no consistente)
  ECM = sesgo² + varianza
Reúne los temas e86 (insesgadez), e87 (eficiencia y error cuadrático medio) y e88 (consistencia) del temario.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _figuras as F
import config

_REPS = 12000


def _leer(p):
    return p["theta"], int(round(p["n"])), p["eps"]


def _momentos(theta, n):
    """{estimador: (sesgo, varianza)} exactos."""
    var_max = n * theta ** 2 / ((n + 1) ** 2 * (n + 2))
    return {"2Ȳ": (0.0, theta ** 2 / (3 * n)),
            "Y_máx": (-theta / (n + 1), var_max),
            "Y_máx corregido": (0.0, theta ** 2 / (n * (n + 2))),
            "Y_mín corregido": (0.0, n * theta ** 2 / (n + 2))}


def _resultados(p):
    theta, n, eps = _leer(p)
    m = _momentos(theta, n)
    ecm = {k: s * s + v for k, (s, v) in m.items()}
    return {"sesgo de Y_máx": m["Y_máx"][0],
            "ECM de 2Ȳ": ecm["2Ȳ"], "ECM de Y_máx": ecm["Y_máx"],
            "ECM de Y_máx corregido": ecm["Y_máx corregido"], "ECM de Y_mín corregido": ecm["Y_mín corregido"],
            "eficiencia relativa de Y_máx corregido frente a 2Ȳ": m["2Ȳ"][1] / m["Y_máx corregido"][1],
            "P(|Y_máx − θ| < ε)": 1 - (max(0.0, theta - eps) / theta) ** n}


def _curvas(p):
    theta, n, eps = _leer(p)
    hi = 1.6 * theta
    media = np.random.default_rng(86).random((_REPS, n)).mean(axis=1) if n <= 12 else \
        np.concatenate([np.random.default_rng(86 + b).random((_REPS // 4, n)).mean(axis=1) for b in range(4)])
    y = np.linspace(1e-6, theta, 300)
    c = (n + 1) / n
    f_max = n * y ** (n - 1) / theta ** n
    tope = 1.15 * max(n / theta, 1 / theta)
    x3, y3 = np.append(y * c, theta * c), np.append(f_max / c, 0.0)
    return {"lineas": {"$2\\bar Y$ (simulado)": (*F.histograma(2 * theta * media, 0, hi, 48), config.GRIS),
                       "$Y_{max}$ (sesgado)": (np.append(y, theta), np.minimum(np.append(f_max, 0.0), tope), config.ROJO),
                       "$(n+1)Y_{max}/n$": (x3, y3, config.AZUL2)},
            "puntos": [(theta, 0.0, f"θ = {theta:g}")],
            "anotacion": (f"n = {n}: sesgo de $Y_{{max}}$ = {-theta / (n + 1):.2f}\n"
                          f"ECM: {_resultados(p)['ECM de 2Ȳ']:.3f}, {_resultados(p)['ECM de Y_máx']:.3f}, "
                          f"{_resultados(p)['ECM de Y_máx corregido']:.3f}\n"
                          f"eficiencia relativa {(n + 2) / 3:.1f}")}


def _ecuaciones_calibradas(p):
    theta, n, eps = _leer(p)
    r = _resultados(p)
    return [f"E(Y_{{max}}) = \\frac{{{n}}}{{{n + 1}}}\\,({theta:g}) = {n * theta / (n + 1):.3f}",
            f"\\mathrm{{mse}}(Y_{{max}}) = ({r['sesgo de Y_máx']:.3f})^2 + {_momentos(theta, n)['Y_máx'][1]:.4f} = {r['ECM de Y_máx']:.4f}",
            f"\\frac{{\\mathrm{{Var}}(2\\bar Y)}}{{\\mathrm{{Var}}({n + 1}Y_{{max}}/{n})}} = \\frac{{{_momentos(theta, n)['2Ȳ'][1]:.4f}}}{{{_momentos(theta, n)['Y_máx corregido'][1]:.4f}}} = {(n + 2) / 3:.2f}",
            f"P(|Y_{{max}} - \\theta| < {eps:g}) = 1 - \\left(\\frac{{{theta:g} - {eps:g}}}{{{theta:g}}}\\right)^{{{n}}} = {r['P(|Y_máx − θ| < ε)']:.3f}"]


_P0 = {"theta": 4.0, "n": 8.0, "eps": 0.1}


def _v_momentos():
    th, n, reps = 4.0, 8, 60000
    x = np.random.default_rng(1).random((reps, n)) * th
    est = {"2Ȳ": 2 * x.mean(axis=1), "Y_máx": x.max(axis=1), "Y_máx corregido": (n + 1) / n * x.max(axis=1),
           "Y_mín corregido": (n + 1) * x.min(axis=1)}
    peor = 0.0
    for k, (s, v) in _momentos(th, n).items():
        e = est[k]
        m4 = float(np.mean((e - e.mean()) ** 4))
        peor = max(peor, abs(e.mean() - th - s) / math.sqrt(v / reps), abs(e.var() - v) / math.sqrt((m4 - v * v) / reps))
    return peor < 4, f"sesgo y varianza de los cuatro estimadores con 60 000 muestras: a {peor:.1f} errores estándar como mucho"


def _v_descomposicion():
    th, n = 4.0, 8
    y = np.linspace(0, th, 200001)
    f = n * y ** (n - 1) / th ** n
    h = y[1] - y[0]
    g = (y - th) ** 2 * f
    mse = float(h * (g.sum() - 0.5 * (g[0] + g[-1])))
    return abs(mse - _resultados(_P0)["ECM de Y_máx"]) < 1e-8, f"∫(y−θ)² f(y) dy = {mse:.6f} = sesgo² + varianza"


def _v_consistencia():
    """Larsen y Marx, ejemplo 5.7.1 con θ = 4: el n que da 80% de probabilidad de estar a menos de 0,10."""
    n80 = next(n for n in range(1, 400) if 1 - (3.9 / 4) ** n >= 0.8)
    crece = [_resultados(dict(_P0, n=n))["P(|Y_máx − θ| < ε)"] for n in (5, 20, 60)]
    no = _momentos(4.0, 60)["Y_mín corregido"][1]
    return n80 == math.ceil(math.log(0.2) / math.log(0.975)) and crece[0] < crece[1] < crece[2] and no > 15, \
        f"P(|Y_máx − 4| < 0,1) ≥ 0,8 desde n = {n80}; (n+1)Y_mín es insesgado y su varianza no baja ({no:.1f} con n = 60)"


def _v_eficiencia():
    """Var(θ̂₂)/Var(θ̂₁) = n² (Larsen y Marx, 5.4.21) y media frente a mediana, 1,57 (Newbold)."""
    peor = max(abs(_momentos(3.0, n)["Y_mín corregido"][1] / _momentos(3.0, n)["Y_máx corregido"][1] - n * n) for n in (2, 8, 40))
    x = np.random.default_rng(2).normal(size=(20000, 101))
    razon = float(np.median(x, axis=1).var() / x.mean(axis=1).var())
    return peor < 1e-8 and abs(razon / 1.57 - 1) < 4 * math.sqrt(4 / 20000) + 0.01, \
        f"cociente de varianzas = n² (error {peor:.0e}); mediana/media en la normal: {razon:.3f} (1,57 con n grande)"


def _v_mejor_sesgado():
    """Entre los múltiplos c·Y_máx, el de menor ECM es sesgado: c = (n+2)/(n+1), con ECM θ²/(n+1)²."""
    th, n = 4.0, 8
    s, v = _momentos(th, n)["Y_máx"]
    c = np.linspace(0.9, 1.4, 50001)
    ecm = (c * (th + s) - th) ** 2 + c * c * v
    i = int(np.argmin(ecm))
    return abs(c[i] - (n + 2) / (n + 1)) < 2e-5 and abs(ecm[i] - th ** 2 / (n + 1) ** 2) < 1e-8, \
        f"el múltiplo de menor ECM es c = {c[i]:.4f} = (n+2)/(n+1), con sesgo: insesgado no es lo mismo que mejor"


MODELO = Modelo(
    id="e86", nivel=7, nombre="Estimadores: sesgo, eficiencia, ECM y consistencia",
    xlabel="Valor del estimador de $\\theta$", ylabel="Densidad",
    parametros=[
        Parametro("theta", _P0["theta"], 1, 10, 0.5, "Parámetro θ", grupo="población", definicion="extremo de la uniforme (0, θ): lo que se estima"),
        Parametro("n", _P0["n"], 1, 60, 1, "Tamaño de muestra n", grupo="muestra", unidad="datos", definicion="observaciones independientes de la uniforme"),
        Parametro("eps", _P0["eps"], 0.05, 0.9, 0.05, "Tolerancia ε", grupo="muestra", definicion="distancia a θ que se admite al medir la consistencia"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Con qué criterio se elige entre varias fórmulas para estimar lo mismo, y es siempre mejor la insesgada?",
        contexto="La teoría de la estimación culmina con Fisher, sobre todo con su artículo de 1922. Estimar el extremo de una uniforme es un "
                 "ejemplo limpio: hay estimadores insesgados buenos y malos, y uno sesgado (Y_máx) con menos ECM que duplicar la media si n > 2.",
        autores="Fisher (1922), según Larsen y Marx (p. 345). Las definiciones son de Wasserman y de Newbold, Carlson y Thorne.",
        supuestos=["Muestra aleatoria de la uniforme en (0, θ).", "Se compara por la distribución en el muestreo de cada estimador."],
        variables=[("θ", "parámetro — exógena, desconocida"), ("Ȳ, Y_máx, Y_mín", "estadísticos — aleatorios"), ("sesgo, varianza, ECM", "propiedades — endógenas")],
        ecuaciones=[
            Ecuacion("\\mathrm{bias}(\\hat\\theta_n) = E_\\theta(\\hat\\theta_n) - \\theta", "sesgo",
                     "insesgado si vale cero para todo θ",
                     Fuente(250, "90", 106, "We say that θn is unbiased if", "sesgo"), "(6.4)", relacion="literal"),
            Ecuacion("\\mathrm{mse} = \\mathrm{bias}^2(\\hat\\theta_n) + V_\\theta(\\hat\\theta_n)", "error cuadrático medio",
                     "las dos formas de fallar, sumadas",
                     Fuente(250, "91", 107, "The quality of a point estimate is sometimes assessed by the mean squared error", "ECM"), "(6.7)", relacion="literal"),
            Ecuacion("f_{Y_{max}}(y) = \\frac{n\\,y^{n-1}}{\\theta^n}, \\quad 0 \\leq y \\leq \\theta", "densidad del máximo",
                     "en la uniforme (0, θ): se apiña junto a θ",
                     Fuente(542, "331", 342, "We already know that Ymax is biased for", "el máximo de la uniforme"), "s. n.", relacion="literal"),
            Ecuacion("\\mathrm{Eficiencia\\ relativa} = \\frac{\\mathrm{Var}(\\hat\\theta_2)}{\\mathrm{Var}(\\hat\\theta_1)}", "eficiencia relativa",
                     "de θ̂₁ respecto de θ̂₂, si los dos son insesgados",
                     Fuente(715, "299", 323, "es el cociente entre sus varianzas", "eficiencia"), "s. n.", relacion="literal")],
        derivacion=["E(Y_{max}) = \\int_0^\\theta y\\,\\frac{n\\,y^{n-1}}{\\theta^n}\\,dy = \\frac{n}{n+1}\\,\\theta \\;\\Rightarrow\\; E\\left(\\frac{n+1}{n}\\,Y_{max}\\right) = \\theta",
                    "E(Y_{max}^2) = \\int_0^\\theta y^2\\,\\frac{n\\,y^{n-1}}{\\theta^n}\\,dy = \\frac{n}{n+2}\\,\\theta^2 \\;\\Rightarrow\\; \\mathrm{Var}(Y_{max}) = \\frac{n\\,\\theta^2}{(n+1)^2(n+2)}",
                    "\\mathrm{Var}\\left(\\frac{n+1}{n}\\,Y_{max}\\right) = \\frac{(n+1)^2}{n^2}\\,\\mathrm{Var}(Y_{max}) = \\frac{\\theta^2}{n(n+2)}, \\quad \\mathrm{Var}(2\\bar Y) = \\frac{4}{n}\\,\\frac{\\theta^2}{12} = \\frac{\\theta^2}{3n}",
                    "P(|Y_{max} - \\theta| < \\varepsilon) = \\int_{\\theta-\\varepsilon}^{\\theta} \\frac{n\\,y^{n-1}}{\\theta^n}\\,dy = 1 - \\left(\\frac{\\theta - \\varepsilon}{\\theta}\\right)^n \\to 1"],
        intuicion="El máximo se queda corto siempre, pero por poco y cada vez menos; corregirlo no cuesta nada y gana a duplicar la media, que "
                  "desperdicia la información del extremo. El mínimo corregido acierta en promedio y casi nunca de cerca.",
        equilibrio="El ECM suma las dos formas de fallar: sesgo² y varianza. Si los dos tienden a cero, el estimador es consistente (Wasserman, 6.10); el "
                   "mínimo corregido, insesgado, no lo es.",
        limitaciones=["El orden entre estimadores depende de la población: en la normal, la media le gana a la mediana (cociente de varianzas 1,57).",
                      "Newbold define la consistencia por la reducción del sesgo; Larsen y Marx y Wasserman, por la convergencia en "
                      "probabilidad, que es la que se usa aquí.", "Valores ilustrativos."],
        evolucion="Parte de la media como estimador (e02) y de la varianza con n−1 (e27). La consistencia es la ley de los grandes números "
                  "(e64) para un estimador cualquiera; los intervalos (e91) usan su distribución en el muestreo.",
        fuentes=[Fuente(250, "91", 107, "The quality of a point estimate is sometimes assessed by the mean squared error", "el ECM"),
                 Fuente(542, "331", 342, "becomes increasingly concentrated in an", "el ejemplo 5.7.1 de consistencia")],
        graficos=[FuenteGrafica("deriva", Fuente(542, "331", 342, "We already know that Ymax is biased for", "el máximo de la uniforme"),
                                "ejemplo 5.7.1", ejes="valor del estimador (x) y densidad (y), como la figura 8.1 de 715 (p. 297) y la 7.11 de 896 (p. 296)",
                                como="la densidad de Y_máx y la de (n+1)Y_máx/n; 2Ȳ, simulada. Las figuras de 715 y 896 dibujan estimadores cualesquiera",
                                busqueda=[542, 250, 733, 715, 896, 723])],
    ),
    escenarios=[
        Escenario("muestra_grande", "más datos (n = 60)", {"n": 60.0},
                  "Y_máx se apiña junto a θ: P(|Y_máx − θ| < 0,1) sube de 0,18 a 0,78 y su sesgo cae de 0,44 a 0,07.",
                  cadena=["↑n", "la densidad de Y_máx se concentra en θ", "↓sesgo y ↓varianza", "consistente"],
                  fuente=Fuente(542, "331", 342, "becomes increasingly concentrated in an", "la densidad del máximo se concentra")),
        Escenario("muestra_de_cinco", "cinco datos (el ejercicio 5.4.18)", {"n": 5.0},
                  "Con cinco datos, 6·Y_máx/5 tiene varianza 25 veces menor que 6·Y_mín: los dos son insesgados y uno es mucho más eficiente.",
                  cadena=["n = 5", "los dos insesgados", "varianzas θ²/35 y 5θ²/7", "cociente n² = 25"],
                  fuente=Fuente(542, "320", 331, "Which estimator would be better to use", "el ejercicio 5.4.18")),
    ],
    verificaciones=[
        Verificacion("sesgo y varianza por simulación", _v_momentos),
        Verificacion("ECM = sesgo² + varianza (integral)", _v_descomposicion),
        Verificacion("consistencia de Y_máx; (n+1)Y_mín no lo es", _v_consistencia),
        Verificacion("eficiencia relativa (n² y 1,57)", _v_eficiencia),
        Verificacion("el de menor ECM es sesgado", _v_mejor_sesgado),
    ],
)

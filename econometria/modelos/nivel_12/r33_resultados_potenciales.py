"""simuladores/econometria/modelos/nivel_12/r33_resultados_potenciales.py — resultados potenciales y aleatorización (sección XII).

Los «datos imposibles» de Adams (4.2): y_i(0) = a + υ_i, y_i(1) = a + b_i + υ_i, con b_i ~ N(ATE, σ_b²), υ_i ~ N(0, 1). Se observa
solo uno: y = (1 − w)y(0) + w·y(1). La participación es la del modelo de Roy (Cameron y Trivedi 16.44): w = 1 si c + ε₁ > 0, con
Corr(ε₁, b) = ρ_b (participa quien más gana) y Corr(ε₁, υ) = ρ_0 (participa quien ya estaba mejor). Con ρ_b = ρ_0 = 0 es un experimento.
  diferencia de medias = ATT + {E[y₀|w = 1] − E[y₀|w = 0]}        (Wooldridge, 21.5)
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_A, _N = 2.0, 12000                       # constante a de Adams y tamaño de la muestra con que se dibujan las densidades


def _lam(k):
    return float(_mc.normal(k)) / _mc.cdf_normal(k)


def _teoria(p):
    """dict con ATE, ATT, ATU, sesgo de selección, diferencia de medias, parte tratada y varianzas por grupo."""
    c, sb, rb, r0 = p["c"], p["sb"], p["rb"], p["r0"]
    pi, l1, l0 = _mc.cdf_normal(c), _lam(c), _lam(-c)
    att, atu = p["ate"] + sb * rb * l1, p["ate"] - sb * rb * l0
    y01, y00 = _A + r0 * l1, _A - r0 * l0
    s1 = r0 + sb * rb                                                                # covarianza de ε₁ con y(1)
    return {"pi": pi, "att": att, "atu": atu, "y01": y01, "y00": y00, "y11": _A + p["ate"] + s1 * l1, "sesgo": y01 - y00,
            "dif": att + y01 - y00, "v1": 1 + sb ** 2 - s1 ** 2 * l1 * (c + l1), "v0": 1 - r0 ** 2 * l0 * (-c + l0)}


@lru_cache(maxsize=2)
def _azar(semilla=_mc.SEMILLA + 33, n=_N):
    return np.random.default_rng(semilla).standard_normal((3, n))


def _muestra(p):
    """(y0, y1, w) de la muestra de datos imposibles con esos parámetros."""
    e1, u, g = _azar()
    rb, r0 = p["rb"], p["r0"]
    zb = rb * e1 + math.sqrt(1 - rb ** 2) * g                                        # ganancia estandarizada
    k = -rb * r0 / math.sqrt(1 - rb ** 2) / math.sqrt(1 - r0 ** 2)                   # para que b y υ sean independientes
    v = r0 * e1 + math.sqrt(1 - r0 ** 2) * (k * g + math.sqrt(max(0.0, 1 - k ** 2)) * u)
    y0 = _A + v
    return y0, y0 + p["ate"] + p["sb"] * zb, p["c"] + e1 > 0


def _resultados(p):
    t = _teoria(p)
    n = int(round(p["n"]))
    n1, n0 = max(1.0, n * t["pi"]), max(1.0, n * (1 - t["pi"]))
    return {"ATE: efecto medio en todos": p["ate"], "ATT: efecto medio en los tratados": t["att"], "ATU: efecto medio en los no tratados": t["atu"],
            "diferencia de medias observada": t["dif"], "sesgo de selección E[y₀|1] − E[y₀|0]": t["sesgo"],
            "tratados (%)": 100 * t["pi"], "error estándar de la diferencia con n personas": math.sqrt(t["v1"] / n1 + t["v0"] / n0),
            "personas con efecto negativo (%)": 100 * _mc.cdf_normal(-p["ate"] / max(p["sb"], 1e-9)),
            "diferencia de medias menos ATE": t["dif"] - p["ate"]}


def _curvas(p):
    t = _teoria(p)
    y0, y1, w = _muestra(p)
    s1 = math.sqrt(1 + p["sb"] ** 2)
    x = np.linspace(min(_A - 4, _A + p["ate"] - 3.2 * s1), max(_A + 4, _A + p["ate"] + 3.2 * s1), 241)
    return {"lineas": {"$y(0)$ de todos": (x, _mc.normal(x, _A, 1.0), config.ROJO),
                       "$y(1)$ de todos": (x, _mc.normal(x, _A + p["ate"], s1), config.AZUL2),
                       "lo observado: no tratados": (x, _mc.densidad(y0[~w], x), config.DORADO),
                       "lo observado: tratados": (x, _mc.densidad(y1[w], x), config.VERDE)},
            "puntos": [(_A, 0.0, f"$E[y(0)]$ = {_A:.1f}"), (_A + p["ate"], 0.0, f"$E[y(1)]$ = {_A + p['ate']:.1f}")],
            "anotacion": (f"ATE {p['ate']:.2f};  ATT {t['att']:.2f};  ATU {t['atu']:.2f}\n"
                          f"diferencia observada: {t['y11']:.2f} − {t['y00']:.2f} = {t['dif']:.2f}\n"
                          f"sesgo de selección: {t['sesgo']:.2f}")}


def _ecuaciones_calibradas(p):
    t = _teoria(p)
    return [f"y_i(0) = {_A:.0f} + \\upsilon_i, \\quad y_i(1) = {_A:.0f} + b_i + \\upsilon_i, \\quad b_i \\sim N({p['ate']:.1f},\\, {p['sb']:.1f}^2)",
            f"ATT = {p['ate']:.2f} + {p['sb']:.1f} \\times {p['rb']:.2f} \\times {_lam(p['c']):.3f} = {t['att']:.3f}",
            f"E[y_0|w=1] - E[y_0|w=0] = {t['y01']:.3f} - {t['y00']:.3f} = {t['sesgo']:.3f}",
            f"E[y|w=1] - E[y|w=0] = {t['att']:.3f} + {t['sesgo']:.3f} = {t['dif']:.3f}"]


_P0 = {"rb": 0.0, "r0": 0.0, "ate": 2.0, "sb": 3.0, "c": 0.0, "n": 200.0}


def _v_aleatorio():
    """Con asignación al azar, ATE = ATT = ATU = diferencia de medias, y su error estándar es el de 4 000 experimentos simulados."""
    t = _teoria(_P0)
    rng = np.random.default_rng(331)
    R, n = 4000, 200
    u, b, w = rng.standard_normal((R, n)), 2 + 3 * rng.standard_normal((R, n)), rng.random((R, n)) < 0.5
    y = 2 + b * w + u
    d = (y * w).sum(axis=1) / w.sum(axis=1) - (y * ~w).sum(axis=1) / (~w).sum(axis=1)
    ee = _resultados(_P0)["error estándar de la diferencia con n personas"]
    return max(abs(t["att"] - 2), abs(t["atu"] - 2), abs(t["dif"] - 2)) < 1e-12 and abs(d.mean() - 2) < 4 * d.std() / math.sqrt(R) and abs(d.std() / ee - 1) < 4 / math.sqrt(2 * R) + 0.01, \
        f"media de las diferencias {d.mean():.3f}; desviación {d.std():.4f} (fórmula {ee:.4f})"


def _v_formulas():
    """ATT, ATU y sesgo por (16.48), contra la media de la muestra de datos imposibles, en cuatro reglas de participación."""
    peor = 0.0
    for rb, r0, c in ((0.5, 0.0, 0.3), (0.0, 0.6, -0.5), (0.5, -0.5, 0.0), (-0.4, 0.4, 0.8)):
        p = dict(_P0, rb=rb, r0=r0, c=c)
        t = _teoria(p)
        y0, y1, w = _muestra(p)
        ee = 3 / math.sqrt(min(w.sum(), (~w).sum()))
        peor = max(peor, abs((y1 - y0)[w].mean() - t["att"]) / ee, abs((y1 - y0)[~w].mean() - t["atu"]) / ee,
                   abs(y0[w].mean() - y0[~w].mean() - t["sesgo"]) / (2 * ee / 3), abs(y1[w].mean() - t["y11"]) / ee)
    return peor < 4, f"mayor diferencia, en errores estándar: {peor:.2f}"


def _v_identidad():
    """(21.5) se cumple exacta en la muestra; y ATE = π·ATT + (1 − π)·ATU."""
    p = dict(_P0, rb=0.5, r0=0.4, c=-0.3)
    y0, y1, w = _muestra(p)
    izq = y1[w].mean() - y0[~w].mean()
    der = (y0[w].mean() - y0[~w].mean()) + (y1 - y0)[w].mean()
    t = _teoria(p)
    m = t["pi"] * t["att"] + (1 - t["pi"]) * t["atu"]
    return abs(izq - der) < 1e-12 and abs(m - p["ate"]) < 1e-12, f"{izq:.5f} = {der:.5f}; π·ATT + (1 − π)·ATU = {m:.5f}"


def _v_solo_ganancia():
    """Si la participación solo depende de la ganancia (ρ_0 = 0), la diferencia de medias es el ATT y no el ATE (21.6)."""
    t = _teoria(dict(_P0, rb=0.6, c=-0.4))
    return abs(t["dif"] - t["att"]) < 1e-12 and t["att"] > 2.5, f"diferencia {t['dif']:.3f} = ATT {t['att']:.3f}; ATE = 2"


def _v_independencia():
    """En la muestra, b y υ siguen siendo independientes con cualquier regla (Adams los sortea por separado)."""
    peor = 0.0
    for rb, r0 in ((0.6, 0.6), (-0.6, 0.5), (0.3, -0.7)):
        y0, y1, w = _muestra(dict(_P0, rb=rb, r0=r0))
        peor = max(peor, abs(float(np.corrcoef(y0, y1 - y0)[0, 1])))
    return peor < 4 / math.sqrt(_N), f"mayor correlación entre el efecto y el nivel: {peor:.4f} (tolerancia {4 / math.sqrt(_N):.4f})"


_F41 = Fuente(669, "78", 109, "Density and cumulative probability distribution of potential outcomes", "la figura de los resultados potenciales")

MODELO = Modelo(
    id="r33", nivel=12, nombre="Resultados potenciales: lo que mide un experimento",
    xlabel="Resultado (y)", ylabel="Densidad",
    parametros=[
        Parametro("rb", _P0["rb"], -0.7, 0.7, 0.05, "Participa quien más gana, ρ_b", grupo="quién participa", unidad="—",
                  definicion="correlación entre la propensión a participar y la ganancia propia; con 0 no se elige por la ganancia"),
        Parametro("r0", _P0["r0"], -0.7, 0.7, 0.05, "Participa quien ya estaba mejor, ρ_0", grupo="quién participa", unidad="—",
                  definicion="correlación entre la propensión a participar y el resultado sin programa"),
        Parametro("c", _P0["c"], -1.5, 1.5, 0.1, "Nivel de participación c", grupo="quién participa", unidad="—",
                  definicion="con 0 participa la mitad; más alto, más gente"),
        Parametro("ate", _P0["ate"], -2, 4, 0.1, "Efecto medio ATE", grupo="efectos", unidad="u. de y", definicion="promedio de los efectos individuales en toda la población"),
        Parametro("sb", _P0["sb"], 0.0, 5.0, 0.25, "Dispersión de los efectos σ_b", grupo="efectos", unidad="u. de y",
                  definicion="cuánto difiere el efecto entre personas; con 0 es igual para todas"),
        Parametro("n", _P0["n"], 50, 2000, 50, "Personas en el estudio", grupo="muestra", unidad="personas", definicion="solo cambia el error estándar de la diferencia"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si cada persona solo se ve con el programa o sin él, nunca de las dos maneras, ¿cómo se mide el efecto, y qué se mide en "
                 "realidad cuando la gente decide si participa?",
        contexto="Rubin (1974) planteó la causalidad como una comparación de resultados potenciales, uno de los cuales siempre falta. El "
                 "modelo de Roy (1951) añade que la gente elige según lo que le conviene. El experimento al azar rompe ese vínculo.",
        autores="Rubin (1974); Roy (1951); Rosenbaum y Rubin (1983); exposición de Wooldridge y simulación de Adams.",
        supuestos=["El programa de uno no cambia el resultado de otro.", "Efectos y niveles normales e independientes entre sí.",
                   "La propensión a participar es normal y puede correlacionarse con la ganancia y con el nivel."],
        variables=[("y(0), y(1), b_i", "resultados potenciales y efecto propio"), ("w, y", "participación y resultado observado — endógenos"),
                   ("\\rho_b, \\rho_0, c", "cómo se decide participar — exógenos"), ("ATE, \\sigma_b", "distribución de los efectos — exógenos")],
        ecuaciones=[
            Ecuacion("y_i(x_i) = a + b_ix_i + \\upsilon_i, \\quad b_i = y_i(1) - y_i(0)", "resultados potenciales", "cada quien tiene su propio efecto",
                     Fuente(669, "76", 107, "represents some unobserved characteristic that also"), "(4.1)", relacion="literal"),
            Ecuacion("y = (1-w)\\,y_0 + w\\,y_1 = y_0 + w\\,(y_1 - y_0)", "lo que se observa", "uno solo de los dos resultados",
                     Fuente(1203, "906", 937, "More precisely, along with w, the"), "(21.3)", relacion="literal"),
            Ecuacion("\\tau_{ate} = E(y_1 - y_0), \\quad \\tau_{att} = E(y_1 - y_0\\,|\\,w = 1)", "efectos medios",
                     "en toda la población y en quienes participan",
                     Fuente(1203, "906", 937, "for those who actually participated in the program"), "(21.2)", relacion="literal",
                     notacion="la primera es la (21.1) de la página anterior, que esta página cita"),
            Ecuacion("E(y|w=1) - E(y|w=0) = [E(y_0|w=1) - E(y_0|w=0)] + \\tau_{att}", "diferencia de medias",
                     "el efecto en los tratados más lo que ya los distinguía sin el programa",
                     Fuente(1203, "907", 938, "To see this point, note that we can always write"), "(21.5)", relacion="literal"),
            Ecuacion("w = 1 \\; si \\; y_1^* = c + \\varepsilon_1 > 0", "participación", "una variable latente decide qué resultado se ve",
                     Fuente(726, "556", 580, "We deﬁne the prototypical Roy model as follows"), "(16.44)", relacion="literal", notacion="y₁ → w; x₁′β₁ → c, con y₁* de (16.46), en la misma página"),
            Ecuacion("ATT = ATE + \\sigma_b\\,\\rho_b\\,\\lambda(c), \\quad E(y_0|w=1) - E(y_0|w=0) = \\rho_0\\,[\\lambda(c) + \\lambda(-c)]", "con errores normales",
                     "λ es la inversa de la razón de Mills",
                     Fuente(726, "556", 580, "We deﬁne the prototypical Roy model as follows"), "(16.48)", relacion="algebra",
                     pasos="(16.48) da E[y₂*|y₁* > 0] y E[y₃*|y₁* ≤ 0]; la misma fórmula de media truncada se aplica a b, con covarianza σ_b·ρ_b, y a υ, con covarianza ρ_0, en cada grupo"),
        ],
        derivacion=["E(y|w=1) = E(y_1|w=1), \\quad E(y|w=0) = E(y_0|w=0)",
                    "E(y_1|w=1) - E(y_0|w=0) = E(y_1 - y_0|w=1) + E(y_0|w=1) - E(y_0|w=0)",
                    "w \\; independiente \\; de \\; (y_0, y_1) \\Rightarrow \\tau_{ate} = \\tau_{att} = E(y|w=1) - E(y|w=0)",
                    "E(y_1 - y_0|w=0) = ATE - \\sigma_b\\,\\rho_b\\,\\lambda(-c)"],
        intuicion="Comparar a quienes fueron a la universidad con quienes no mezcla dos cosas: lo que hizo la universidad y lo que ya los "
                  "hacía distintos. El sorteo hace que los dos grupos sean iguales en todo lo demás, incluso en lo que no se ve. Si la "
                  "gente elige según su propia ganancia, los tratados ganan más que el promedio: el efecto medio y el de los tratados se separan.",
        equilibrio="Con asignación al azar, ATE = ATT = ATU = diferencia de medias. Con ρ_0 = 0 la diferencia sigue midiendo el ATT; con "
                   "ρ_0 ≠ 0 no mide ninguno.",
        limitaciones=["Nunca se ve la ganancia de una persona: ni su distribución ni qué parte pierde (aquí sí, porque los datos son imposibles).",
                      "Sin datos suficientes, un sorteo concreto puede salir desequilibrado: el error estándar lo mide.",
                      "Si el programa cambia el mercado, el efecto de uno depende de los demás.",
                      "a = 2, ATE = 2, σ_b = 3 y n = 200 son los de Adams; la regla de participación es ilustrativa."],
        evolucion="Si la selección es por lo observado, emparejar o ponderar (r34); por diferencias fijas, r35; en un umbral, r36; con un "
                  "instrumento, r16. La corrección de lo no observado es Heckman (r22).",
        fuentes=[_F41, Fuente(1203, "907", 938, "Thus, randomized treatment guarantees that the", "por qué vale el experimento"),
                 Fuente(728, "24", 39, "for which selection-on-observables for only", "el efecto en los no tratados")],
        graficos=[FuenteGrafica("reproduce", _F41, "FIGURE 4.1", "resultado en el horizontal y densidad en el vertical",
                                "las densidades de los dos resultados potenciales y sus medias (panel de arriba); se añaden las de lo que se "
                                "observa en cada grupo según (21.3)")],
    ),
    escenarios=[
        Escenario("autoseleccion", "participa quien más gana (ρ_b = 0,6)", {"rb": 0.6},
                  "Los tratados ganan más que el promedio: el ATT pasa de 3 y el ATU queda cerca de 0,6. La diferencia de medias mide el ATT, no lo que pasaría si entrara cualquiera.",
                  cadena=["↑ρ_b", "entran los de mayor b", "ATT > ATE > ATU", "diferencia = ATT"],
                  fuente=Fuente(1203, "907", 938, "words, there is self-selection into treatment")),
        Escenario("ya_estaban_mejor", "participa quien ya estaba mejor (ρ_0 = 0,6)", {"r0": 0.6},
                  "El efecto es el mismo para todos en promedio, pero la diferencia observada lo sobrestima: los participantes habrían estado mejor incluso sin el programa.",
                  cadena=["↑ρ_0", "E[y₀|1] > E[y₀|0]", "sesgo de selección > 0", "diferencia > ATE"],
                  fuente=Fuente(1203, "907", 938, "is mean independent of w, that is")),
        Escenario("efecto_comun", "el efecto es igual para todos (σ_b = 0)", {"sb": 0.0},
                  "Las dos campanas tienen la misma forma y solo se desplazan: no hay diferencia entre ATE, ATT y ATU, elija quien elija.",
                  cadena=["σ_b = 0", "b igual para todos", "ATE = ATT = ATU"],
                  fuente=Fuente(669, "75", 106, "If everyone has the same treatment")),
    ],
    verificaciones=[
        Verificacion("experimento: los tres efectos y el error estándar", _v_aleatorio),
        Verificacion("fórmulas contra los datos imposibles", _v_formulas),
        Verificacion("identidad (21.5) y ATE como promedio", _v_identidad),
        Verificacion("selección solo por ganancia: diferencia = ATT", _v_solo_ganancia),
        Verificacion("efecto y nivel independientes", _v_independencia),
    ],
)

"""simuladores/estadistica/modelos/nivel_08/e103_pruebas_multiples.py — muchas pruebas a la vez (sección VIII).

m hipótesis, m₀ de ellas ciertas (James et al., capítulo 13):
  error de familia   FWER(α) = 1 − (1 − α)^m  si son independientes y todas ciertas
  Bonferroni: rechazar si p < α/m     Holm: L = min{j : p_(j) > α/(m+1−j)}, rechazar p < p_(L)
  Benjamini-Hochberg (controla FDR = E(V/R)): L = max{j : p_(j) < qj/m}, rechazar p ≤ p_(L)
Los valores-p se simulan: p = 2Φ(−|Z|), Z ~ N(0, 1) si H₀ es cierta y N(efecto, 1) si es falsa.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config


def rechazos(p, a):
    """Máscaras de rechazo (sin corregir, Bonferroni, Holm, Benjamini-Hochberg) de los valores-p `p` al nivel `a`."""
    p = np.asarray(p, float)
    m, o = len(p), np.sort(p)
    j = np.arange(1, m + 1)
    pasa = np.nonzero(o > a / (m + 1 - j))[0]
    holm = p < o[pasa[0]] if len(pasa) else np.ones(m, bool)
    bajo = np.nonzero(o < a * j / m)[0]
    bh = p <= o[bajo[-1]] if len(bajo) else np.zeros(m, bool)
    return p < a, p < a / m, holm, bh


@lru_cache(maxsize=256)
def _simular(m, falsas, efecto, semilla):
    """(valores-p, máscara de H₀ falsas)."""
    z = np.random.default_rng(semilla).standard_normal(m)
    z[:falsas] += efecto
    return 2 * D.cdf_normal(-np.abs(z)), np.arange(m) < falsas


def _leer(p):
    m = int(round(p["m"]))
    k = int(round(p["falsas"] / 100 * m))
    pv, es = _simular(m, k, round(p["efecto"], 6), int(round(p["semilla"])))
    return m, k, p["alfa"] / 100, pv, es


def _resultados(p):
    m, k, a, pv, es = _leer(p)
    s, b, h, q = rechazos(pv, a)
    return {"error de familia sin corregir": 1 - (1 - a) ** (m - k), "falsos rechazos esperados sin corregir": a * (m - k),
            "rechazos sin corregir": float(s.sum()), "rechazos con Bonferroni": float(b.sum()), "rechazos con Holm": float(h.sum()),
            "rechazos con Benjamini-Hochberg": float(q.sum()), "falsos entre los no corregidos": float((s & ~es).sum()),
            "falsos entre los de Benjamini-Hochberg": float((q & ~es).sum()), "falsos con Holm": float((h & ~es).sum())}


def _curvas(p):
    m, k, a, pv, _es = _leer(p)
    r = _resultados(p)
    nota = (f"{m} pruebas, {k} con $H_0$ falsa, α = {a:g}\n"
            f"rechazos: sin corregir {r['rechazos sin corregir']:.0f}, Bonferroni {r['rechazos con Bonferroni']:.0f}, Holm {r['rechazos con Holm']:.0f}, BH {r['rechazos con Benjamini-Hochberg']:.0f}\n"
            f"falsos: sin corregir {r['falsos entre los no corregidos']:.0f}, BH {r['falsos entre los de Benjamini-Hochberg']:.0f}")
    if p["ordenados"] >= 0.5:
        o = np.maximum(np.sort(pv), 1e-12)
        j = np.arange(1, m + 1)
        x = np.log10(j)
        g = np.linspace(0, x[-1], 100)
        return {"lineas": {"umbral de Benjamini-Hochberg $qj/m$": (g, np.log10(a / m) + g, config.DORADO),
                           "umbral de Bonferroni $α/m$": (np.array([0.0, x[-1]]), np.full(2, math.log10(a / m)), config.VERDE),
                           "sin corregir: $α$": (np.array([0.0, x[-1]]), np.full(2, math.log10(a)), config.GRIS)},
                "puntos": [(float(u), float(v), "") for u, v in zip(x, np.log10(o))], "anotacion": nota}
    tope = math.log10(max(500, m))
    x = np.linspace(0, tope, 200)
    M = 10 ** x
    return {"lineas": {f"α = {a:g}": (x, 1 - (1 - a) ** M, config.ROJO), "α = 0.01": (x, 1 - 0.99 ** M, config.AZUL2),
                       "α = 0.001": (x, 1 - 0.999 ** M, config.VERDE), f"Bonferroni: α/m, α = {a:g}": (x, 1 - (1 - a / M) ** M, config.DORADO)},
            "puntos": [(math.log10(m), 1 - (1 - a) ** m, f"m = {m}: {1 - (1 - a) ** m:.3f}")],
            "anotacion": nota}


def _ecuaciones_calibradas(p):
    m, k, a, pv, _es = _leer(p)
    o = np.sort(pv)
    return [f"FWER = 1 - (1 - {a:g})^{{{m}}} = {1 - (1 - a) ** m:.4f} \\quad \\text{{si las {m} fueran ciertas}}",
            f"\\text{{Bonferroni: }} \\frac{{\\alpha}}{{m}} = \\frac{{{a:g}}}{{{m}}} = {a / m:.2g}, \\qquad p_{{(1)}} = {o[0]:.2g}",
            f"\\text{{Holm: }} p_{{(2)}} = {o[min(1, m - 1)]:.2g} \\;\\; \\text{{frente a}} \\;\\; \\frac{{\\alpha}}{{m-1}} = {a / max(m - 1, 1):.2g}",
            f"\\text{{BH: }} \\frac{{q\\,j}}{{m}} = {a / m:.2g}\\,j"]


_P0 = {"m": 100.0, "alfa": 5.0, "falsas": 20.0, "efecto": 3.0, "semilla": 1.0, "ordenados": 0.0}


def _v_gestores():
    """Tabla 13.3 de James et al.: los cinco gestores, con Bonferroni, Holm y Benjamini-Hochberg."""
    media, s = np.array([3.0, -0.1, 2.8, 0.5, 0.3]), np.array([7.4, 6.9, 7.5, 6.7, 6.8])
    t = math.sqrt(50) * media / s
    p = np.array([2 * D.cdf_t(-abs(v), 49) for v in t])
    si, b, h, q = rechazos(p, 0.05)
    ok = np.allclose(t, [2.86, -0.10, 2.62, 0.53, 0.31], atol=0.02) and np.allclose(p, [.006, .918, .012, .601, .756], atol=0.006)
    return ok and list(b) == [True, False, False, False, False] and list(h) == list(q) == list(si) == [True, False, True, False, False], \
        f"valores-p {', '.join(f'{v:.3f}' for v in p)}; Bonferroni rechaza el 1; Holm y BH, el 1 y el 3"


def _v_fwer():
    """FWER con 100 pruebas: 0,994 (fórmula y simulación); y el control de Bonferroni y de Holm."""
    g, reps, m = np.random.default_rng(103), 20000, 100
    p = g.random((reps, m))
    f = float(np.mean(p.min(1) < 0.05))
    b = float(np.mean(p.min(1) < 0.05 / m))
    teor = 1 - 0.95 ** 100
    return abs(teor - 0.994) < 5e-4 and abs(f - teor) < 4 * math.sqrt(teor * (1 - teor) / reps) and b <= 0.05 + 4 * math.sqrt(0.0475 / reps), \
        f"1 − 0,95¹⁰⁰ = {teor:.4f}; simulado {f:.4f}; con Bonferroni, {b:.4f}"


def _v_control():
    """Con un quinto de H₀ falsas: Holm controla el error de familia y BH la proporción de falsos, con más potencia."""
    reps, m, k, a = 1500, 100, 20, 0.05
    g = np.random.default_rng(579)
    es = np.arange(m) < k
    fam, fdp, pot = np.zeros(3), np.zeros(2), np.zeros(3)
    for _ in range(reps):
        z = g.standard_normal(m) + 3.0 * es
        s, b, h, q = rechazos(2 * D.cdf_normal(-np.abs(z)), a)
        fam += [(b & ~es).any(), (h & ~es).any(), (s & ~es).any()]
        fdp += [(q & ~es).sum() / max(q.sum(), 1), (s & ~es).sum() / max(s.sum(), 1)]
        pot += [(b & es).mean() * m / k, (h & es).mean() * m / k, (q & es).mean() * m / k]
    fam, fdp, pot = fam / reps, fdp / reps, pot / reps
    tol = 4 * math.sqrt(0.0475 / reps)
    ok = fam[0] <= 0.05 + tol and fam[1] <= 0.05 + tol and fam[2] > 0.9 and fdp[0] <= 0.05 + 0.01 and pot[0] <= pot[1] < pot[2]
    return ok, (f"error de familia: Bonferroni {fam[0]:.3f}, Holm {fam[1]:.3f}, sin corregir {fam[2]:.2f}; FDR de BH {fdp[0]:.3f} (0,8 × 0,05 = 0,04); "
                f"potencia {pot[0]:.2f}, {pot[1]:.2f} y {pot[2]:.2f}")


def _v_orden():
    """Holm rechaza siempre al menos lo que Bonferroni, y BH al menos lo que Holm, en 300 conjuntos de valores-p."""
    g, bien = np.random.default_rng(13), True
    for _ in range(300):
        p = g.random(40) ** g.uniform(1, 6)
        _s, b, h, q = rechazos(p, 0.1)
        bien = bien and not np.any(b & ~h) and not np.any(h & ~q)
    return bien, "300 conjuntos de 40 valores-p: Bonferroni ⊆ Holm ⊆ Benjamini-Hochberg"


def _v_monedas():
    """1024 monedas lanzadas diez veces: se espera una con diez sellos; y ninguna es rara."""
    esperado = 1024 / 2 ** 10
    g = np.random.default_rng(1024)
    s = g.binomial(10, 0.5, (4000, 1024)) == 0
    algun = float(np.mean(s.any(1)))
    teor = 1 - (1 - 1 / 1024) ** 1024
    return esperado == 1 and abs(s.sum(1).mean() - 1) < 4 / math.sqrt(4000) and abs(algun - teor) < 4 * math.sqrt(0.24 / 4000), \
        f"monedas con diez sellos: media {s.sum(1).mean():.3f} (1); alguna en el {100 * algun:.0f}% de las veces ({100 * teor:.0f}%)"


MODELO = Modelo(
    id="e103", nivel=8, nombre="Pruebas múltiples: Bonferroni, Holm y Benjamini-Hochberg",
    xlabel="Número de hipótesis (o puesto), en potencias de 10", ylabel="Error de familia (o valor-p, potencia de 10)",
    parametros=[
        Parametro("m", _P0["m"], 2, 500, 1, "Número de pruebas m", grupo="pruebas", unidad="pruebas", definicion="hipótesis que se contrastan con los mismos criterios"),
        Parametro("alfa", _P0["alfa"], 0.1, 30, 0.1, "Nivel α (o q)", grupo="pruebas", unidad="%", definicion="nivel de cada prueba, del error de familia o de la proporción de falsos, según el método"),
        Parametro("falsas", _P0["falsas"], 0, 90, 5, "Hipótesis nulas falsas", grupo="verdad", unidad="%", definicion="qué parte de las hipótesis nulas es falsa de verdad"),
        Parametro("efecto", _P0["efecto"], 0, 5, 0.25, "Efecto de las falsas", grupo="verdad", unidad="errores estándar", definicion="a cuántos errores estándar de 0 está el estadístico cuando la nula es falsa"),
        Parametro("semilla", _P0["semilla"], 1, 60, 1, "Simulación (semilla)", grupo="verdad", unidad="", definicion="qué conjunto de valores-p se simula"),
        Parametro("ordenados", _P0["ordenados"], 0, 1, 1, "Valores-p ordenados (0 = no, 1 = sí)", grupo="gráfico", unidad="",
                  definicion="con 0, el error de familia según el número de pruebas; con 1, los valores-p ordenados y los umbrales"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si se hacen cien pruebas al 5%, casi seguro que alguna saldrá significativa por azar: ¿cómo se corrige sin dejar de descubrir lo que sí existe?",
        contexto="Rechazar al 5% protege de una falsa alarma en una prueba. Quien prueba muchas hipótesis y cuenta solo las que salieron, aunque sea sin mala intención, acumula "
                 "falsas alarmas.",
        autores="Bonferroni, Holm y Benjamini y Hochberg dan nombre a los métodos. Exposición de James et al., capítulo 13.",
        supuestos=["Pruebas independientes (para la fórmula del error de familia).", "Bonferroni y Holm no exigen independencia; Benjamini-Hochberg, independencia o dependencia leve.",
                   "Los valores-p simulados son de una normal con varianza 1."],
        variables=[("m, m₀", "pruebas y nulas ciertas — exógenas"), ("V, S, R", "rechazos falsos, acertados y totales — endógenas"), ("FWER", "probabilidad de algún rechazo falso"),
                   ("FDR", "proporción esperada de falsos entre los rechazos")],
        ecuaciones=[
            Ecuacion("FWER = \\Pr(V \\geq 1)", "error de familia", "la probabilidad de rechazar al menos una nula cierta",
                     Fuente(9795, "560", 571, "Then the family-wise error rate is given by", "error de familia"), "(13.3)", relacion="literal"),
            Ecuacion("FWER(\\alpha) = 1 - (1-\\alpha)^m", "con pruebas independientes", "con cien pruebas al 5% es 0,994; si solo m₀ de las m nulas son ciertas, el exponente es m₀, porque solo ellas pueden dar un rechazo falso",
                     Fuente(9795, "560", 571, "strong assumptions that the m tests are independent and that all m null", "independientes"), "(13.5)", relacion="literal"),
            Ecuacion("\\Pr\\left(\\bigcup_{j=1}^{m} A_j\\right) \\leq \\sum_{j=1}^{m} \\Pr(A_j) \\quad \\Rightarrow \\quad FWER(\\alpha/m) \\leq \\alpha", "Bonferroni", "rechazar solo si p < α/m: vale sin independencia",
                     Fuente(9795, "562", 573, "denote the event that we make a Type I error for the", "Bonferroni"), "(13.6)", relacion="algebra",
                     pasos="(13.6) acota el error de familia por la suma de las m probabilidades; si cada prueba se hace al nivel α/m, la suma no pasa de m × α/m = α, como escribe la obra en la página siguiente"),
            Ecuacion("L = \\min\\left\\{j : p_{(j)} > \\frac{\\alpha}{m+1-j}\\right\\}", "Holm", "el umbral se relaja conforme se rechaza; se rechazan los p < p_(L)",
                     Fuente(9795, "564", 575, "Holm’s Step-Down Procedure to Control the FWER", "Holm"), "(13.7)", relacion="literal"),
            Ecuacion("FDR = E(FDP) = E(V/R)", "proporción de falsos descubrimientos", "la parte de los rechazos que, en promedio, es falsa",
                     Fuente(9795, "569", 580, "we instead control the false discovery rate", "FDR"), "(13.9)", relacion="literal"),
            Ecuacion("L = \\max\\{j : p_{(j)} < q\\,j/m\\}", "Benjamini-Hochberg", "se rechazan los p ≤ p_(L): garantiza FDR ≤ q",
                     Fuente(9795, "571", 582, "the Benjamini–Hochberg procedure guarantees", "Benjamini-Hochberg"), "(13.10)", relacion="literal")],
        derivacion=["FWER(\\alpha) = 1 - \\Pr(V = 0) = 1 - \\Pr\\left(\\bigcap_{j=1}^{m}\\{\\text{no rechazar } H_{0j}\\}\\right)",
                    "\\text{independientes y todas ciertas:} \\quad \\Pr\\left(\\bigcap\\right) = \\prod_{j=1}^{m}(1-\\alpha) = (1-\\alpha)^m",
                    "FWER(\\alpha/m) \\leq m \\times \\frac{\\alpha}{m} = \\alpha",
                    "E(V) = m_0\\,\\alpha \\quad \\text{sin corregir}"],
        intuicion="Con una lotería de muchos números, alguno sale. Bonferroni pide tanto que casi no deja pasar falsas alarmas, ni descubrimientos. Benjamini-Hochberg cambia la "
                  "promesa: no «ninguna falsa», sino «pocas entre las que anuncio».",
        equilibrio="Siempre Bonferroni ⊆ Holm ⊆ Benjamini-Hochberg: quien controla menos, rechaza más.",
        limitaciones=["Controlar el error de familia con muchas pruebas deja muy poca potencia.", "La proporción de falsos es una media sobre repeticiones: en un conjunto concreto puede ser mayor.",
                      "El efecto y la parte de nulas falsas son una calibración ilustrativa."],
        evolucion="Es la versión múltiple de los dos errores de e99. Comparar varias medias con una sola prueba es el análisis de varianza (e112).",
        fuentes=[Fuente(9795, "559", 570, "a huge number of null hypotheses, we are bound to get some", "el problema"),
                 Fuente(9795, "563", 574, "The Bonferroni correction gives us peace of mind", "el precio de Bonferroni"),
                 Fuente(9795, "564", 575, "always reject at least as many null hypotheses as Bonferroni", "Holm gana")],
        graficos=[FuenteGrafica("reproduce", Fuente(9795, "561", 572, "The family-wise error rate, as a function of the number of", "el error de familia"),
                                "FIGURE 13.2", "número de hipótesis (escala logarítmica) en el horizontal y error de familia en el vertical",
                                "las curvas de 0,05, 0,01 y 0,001, con el eje en potencias de 10; se añaden la de Bonferroni y el punto de m"),
                  FuenteGrafica("reproduce", Fuente(9795, "572", 583, "Each panel displays the same set of m = 2,000 ordered p-values", "los valores-p ordenados"),
                                "FIGURE 13.6", "puesto (escala logarítmica) en el horizontal y valor-p (escala logarítmica) en el vertical",
                                "con ordenados = 1: los valores-p, el umbral de Bonferroni y el de Benjamini-Hochberg (se añade la recta α de no corregir), con valores simulados en lugar de los 2000 gestores")],
    ),
    escenarios=[
        Escenario("todas_ciertas", "ninguna nula es falsa", {"falsas": 0.0},
                  "Aquí no hay nada que descubrir y sin corregir se rechazan unas cinco de cien: la probabilidad de alguna falsa alarma es 0,994.",
                  cadena=["100 nulas ciertas", "α·m₀ = 5 falsos esperados", "error de familia 0,994", "Bonferroni, Holm y BH lo dejan en 0,05 como mucho"],
                  fuente=Fuente(9795, "560", 571, "we are virtually guaranteed to make at least one Type I error", "100 pruebas")),
        Escenario("umbrales", "los valores-p ordenados y los umbrales", {"ordenados": 1.0},
                  "El umbral de Bonferroni es horizontal y deja pasar pocos; el de Benjamini-Hochberg crece con el puesto y admite más, a cambio de alguna falsa alarma entre ellos.",
                  cadena=["se ordenan los valores-p", "se comparan con qj/m", "L es el último por debajo", "se rechazan todos hasta L"],
                  fuente=Fuente(9795, "572", 583, "There is a fundamental difference between the Bonferroni procedure of", "umbrales")),
        Escenario("pocas_pruebas", "cinco pruebas, como los cinco gestores", {"m": 5.0, "falsas": 40.0},
                  "Con cinco pruebas el umbral de Bonferroni es 0,01: los métodos se parecen y la corrección cuesta poco.",
                  cadena=["↓m", "α/m = 0,01", "error de familia sin corregir 0,14", "métodos parecidos"],
                  fuente=Fuente(9795, "563", 574, "we must control the Type I error for each individual manager at level", "cinco gestores")),
        Escenario("nivel_exigente", "cada prueba al 0,1%", {"alfa": 0.1},
                  "Bajar el nivel de cada prueba también contiene el error de familia, 0,08 con ochenta nulas ciertas, pero se escapan más efectos reales.",
                  cadena=["↓α", "↓ error de familia", "↓ rechazos", "↑ errores de tipo II"],
                  fuente=Fuente(9795, "561", 572, "do we manage to ensure a small FWER", "α = 0,001")),
    ],
    verificaciones=[
        Verificacion("los cinco gestores de la tabla 13.3", _v_gestores),
        Verificacion("error de familia: fórmula y simulación", _v_fwer),
        Verificacion("Holm controla el error de familia y BH la FDR", _v_control),
        Verificacion("Bonferroni ⊆ Holm ⊆ Benjamini-Hochberg", _v_orden),
        Verificacion("las 1024 monedas", _v_monedas),
    ],
)

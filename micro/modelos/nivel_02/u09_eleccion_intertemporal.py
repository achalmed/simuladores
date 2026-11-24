"""simuladores/micro/modelos/nivel_02/u09_eleccion_intertemporal.py — elección intertemporal en dos periodos (sección II).

Capítulo 10 de Varian y problema 10.2 de su cuaderno:
  c1 + c2/(1 + r) = m1 + m2/(1 + r)        U = c1^a·c2^(1 − a)
  c1 = a·[m1 + m2/(1 + r)]                 c2 = (1 − a)·[(1 + r)·m1 + m2]
El cambio de c1 cuando sube r se separa en sustitución (se compensa hasta poder comprar la cesta inicial) y renta, cuyo
signo es el de m1 − c1. Reúne ahorro y deuda, valor actual, condición de óptimo y ecuación de Slutsky intertemporal.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _elegir(R, vf, a):
    """(c1, c2) con precio R = 1 + r del consumo presente y recursos en valor futuro vf."""
    return a * vf / R, (1 - a) * vf


def _datos(p):
    R = 1 + p["r"] / 100
    return R, R * p["m1"] + p["m2"]


def _resultados(p):
    R, vf = _datos(p)
    c1, c2 = _elegir(R, vf, p["a"])
    R2 = R + 0.01                                            # un punto más de interés
    total = _elegir(R2, R2 * p["m1"] + p["m2"], p["a"])[0] - c1
    sust = _elegir(R2, R2 * c1 + c2, p["a"])[0] - c1
    return {"consumo del periodo 1": c1, "consumo del periodo 2": c2, "ahorro (−, préstamo)": p["m1"] - c1,
            "valor actual de la dotación": vf / R, "valor futuro de la dotación": vf,
            "cambio de c1 por +1 punto de r": total, "efecto sustitución": sust, "efecto renta": total - sust}


def _curvas(p):
    R, vf = _datos(p)
    a = p["a"]
    c1, c2 = _elegir(R, vf, a)
    z = np.linspace(0, vf / R, 80)
    x = np.linspace(0.02, 1, 400) * vf / R
    ind = (c1 ** a * c2 ** (1 - a) / x ** a) ** (1 / (1 - a))
    return {"lineas": {"recta presupuestaria": (z, vf - R * z, config.AZUL2),
                       "curva de indiferencia": (x, np.where(ind <= 1.15 * vf, ind, np.nan), config.ROJO)},
            "equilibrio": (c1, c2), "puntos": [(p["m1"], p["m2"], "dotación")],
            "anotacion": (f"{'presta' if p['m1'] >= c1 else 'pide prestado'} {abs(p['m1'] - c1):.1f}\n"
                          f"pendiente $-(1+r) = {-R:.2f}$\nvalor actual: {vf / R:.1f}")}


def _ecuaciones_calibradas(p):
    R, vf = _datos(p)
    c1, c2 = _elegir(R, vf, p["a"])
    r = _resultados(p)
    return [f"$c_1 + c_2/{R:.2f} = {p['m1']:.0f} + {p['m2']:.0f}/{R:.2f} = {vf / R:.2f}$",
            f"$c_1 = {p['a']:.2f} \\cdot {vf / R:.2f} = {c1:.2f}$", f"$c_2 = {1 - p['a']:.2f} \\cdot {vf:.2f} = {c2:.2f}$",
            f"$\\Delta c_1 = {r['cambio de c1 por +1 punto de r']:.3f} = ({r['efecto sustitución']:.3f}) + ({r['efecto renta']:.3f}) "
            f"\\quad (+1\\ \\mathrm{{punto\\ de}}\\ r)$"]


_P0 = {"r": 10.0, "m1": 100.0, "m2": 121.0, "a": 0.5}


def _azar(n, semilla=8):
    rng = np.random.default_rng(semilla)
    for _ in range(n):
        yield {"r": rng.uniform(0, 80), "m1": rng.uniform(10, 200), "m2": rng.uniform(10, 200), "a": rng.uniform(.1, .9)}


def _v_varian():
    """Ejemplo del cuaderno (U = c1·c2, 10 %, 100 y 121): c1 = 105, c2 = 115,50, pide prestado 5; y Nickleby (10.3)."""
    r, n = _resultados(_P0), _resultados(dict(_P0, m1=2000.0, m2=1100.0))
    return np.allclose([r["consumo del periodo 1"], r["consumo del periodo 2"], r["ahorro (−, préstamo)"]], [105, 115.5, -5]) \
        and np.allclose([n["consumo del periodo 1"], n["consumo del periodo 2"], n["valor actual de la dotación"]], [1500, 1650, 3000]), \
        f"({r['consumo del periodo 1']:.0f}, {r['consumo del periodo 2']:.2f}); Nickleby ({n['consumo del periodo 1']:.0f}, {n['consumo del periodo 2']:.0f})"


def _v_malla():
    """Ningún reparto de la restricción (200 000) da más utilidad que la fórmula."""
    peor = -1e9
    for p in _azar(25):
        R, vf = _datos(p)
        a, c = p["a"], np.linspace(1e-3, vf / R * (1 - 1e-5), 200001)
        c1, c2 = _elegir(R, vf, a)
        u = a * np.log(c) + (1 - a) * np.log(vf - R * c)
        peor = max(peor, float(u.max() - a * np.log(c1) - (1 - a) * np.log(c2)))
    return peor < 1e-12, f"mejora máxima en 25 consumidores: {peor:.1e}"


def _v_prestamista():
    """Varian: si sube r, quien presta sigue prestando; y el prestatario que sigue siéndolo empeora."""
    prestan, deben, ok = 0, 0, True
    for p in _azar(600):
        q = dict(p, r=p["r"] + 10)
        x, y = _resultados(p), _resultados(q)
        u = lambda z: p["a"] * np.log(z["consumo del periodo 1"]) + (1 - p["a"]) * np.log(z["consumo del periodo 2"])
        if x["ahorro (−, préstamo)"] > 0:
            prestan += 1
            ok &= y["ahorro (−, préstamo)"] > 0
        elif y["ahorro (−, préstamo)"] < 0:
            deben += 1
            ok &= u(y) < u(x)
    return ok and min(prestan, deben) > 50, f"{prestan} prestamistas y {deben} prestatarios al azar: se cumple en todos"


def _v_efectos():
    """La sustitución reduce siempre c1 y el efecto renta tiene el signo de m1 − c1 (Slutsky); Kandle: con m2 = 0, c1 no depende de r."""
    ok = True
    for p in _azar(300, 9):
        r = _resultados(p)
        ok &= r["efecto sustitución"] < 1e-12 and r["efecto renta"] * r["ahorro (−, préstamo)"] >= -1e-12
    q = [_resultados(dict(_P0, m1=50000.0, m2=0.0, r=x))["consumo del periodo 1"] for x in (0.0, 10.0, 80.0)]
    return ok and np.ptp(q) < 1e-9, f"300 casos; Kandle consume {q[0]:.0f} con r = 0, 10 y 80 %"


def _v_lineas():
    """La recta cumple la restricción y pasa por la dotación; la curva tiene la utilidad de la elección y no baja de la recta."""
    R, vf = _datos(_P0)
    c = _curvas(_P0)
    x, y, _c = c["lineas"]["recta presupuestaria"]
    z, t, _d = c["lineas"]["curva de indiferencia"]
    v = np.isfinite(t)
    c1, c2 = c["equilibrio"]
    e = max(float(np.max(np.abs(x + y / 1.1 - 210))), abs(100 + 121 / 1.1 - 210), float(np.max(np.abs(z[v] * t[v] / (c1 * c2) - 1))),
            max(0.0, float(np.max(vf - R * z[v] - t[v]))))
    return e < 1e-9, f"error máximo {e:.1e}"


MODELO = Modelo(
    id="u09", nivel=2, nombre="Elección intertemporal en dos periodos: ahorro, deuda e interés",
    xlabel="Consumo del periodo 1 ($c_1$)", ylabel="Consumo del periodo 2 ($c_2$)",
    parametros=[
        Parametro("r", _P0["r"], 0, 80, 1, "Tipo de interés r", grupo="mercado", unidad="% por periodo",
                  definicion="lo que se gana por prestar, o se paga por pedir prestado, de un periodo al otro"),
        Parametro("m1", _P0["m1"], 10, 200, 5, "Renta del periodo 1", grupo="dotación", unidad="euros", definicion="renta del primer periodo"),
        Parametro("m2", _P0["m2"], 1, 201, 5, "Renta del periodo 2", grupo="dotación", unidad="euros", definicion="renta del segundo periodo"),
        Parametro("a", _P0["a"], 0.1, 0.9, 0.05, "Peso del presente a", grupo="preferencias",
                  definicion="parte del valor actual que se consume en el periodo 1"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué unos prestan y otros piden prestado, y qué hace una subida del tipo de interés con su consumo y su "
                 "bienestar?",
        contexto="El análisis de dos periodos es, según Nicholson, una forma muy simplificada del que presentó Fisher (1907) para explicar "
                 "el interés. Aquí se usa la presentación de Varian.",
        autores="Fisher (1907), según Nicholson; presentación de Varian.",
        supuestos=["Dos periodos, sin inflación ni incertidumbre.", "Se presta y se pide prestado al mismo tipo de interés.",
                   "Utilidad Cobb-Douglas sobre los dos consumos.", "Las rentas están dadas."],
        variables=[("c_1, c_2", "consumos — endógenas"), ("r, m_1, m_2", "interés y dotación — exógenas"),
                   ("a", "peso del presente — preferencias")],
        ecuaciones=[
            Ecuacion("c_2 = m_2 + (1 + r)\\,(m_1 - c_1)", "restricción presupuestaria",
                     "lo que se consume mañana es la renta de mañana más lo ahorrado con intereses",
                     Fuente(263, "186", 212, "puede consumir el individuo en el periodo 2 es su renta más la cantidad ahorrada"), "[10.1]", relacion="literal"),
            Ecuacion("c_1 + \\frac{c_2}{1+r} = m_1 + \\frac{m_2}{1+r}", "en valor actual",
                     "el consumo vale lo que la dotación",
                     Fuente(263, "187", 213, "expresa la restricción presupuestaria en valor futuro y la"), "[10.3]", relacion="literal"),
            Ecuacion("U(c_1, c_2) = c_1^a\\,c_2^{1-a}", "preferencias", "a es la parte del valor actual que se consume hoy",
                     Fuente(262, "234", 235, "Magda tiene una función de utilidad Cobb-Douglas"), "s. n.", relacion="literal"),
            Ecuacion("c_1 = 0.2\\,m_1 + 0.2\\,\\frac{m_2}{1+r}", "demanda del periodo 1", "la de Magda, con a = 0,2",
                     Fuente(262, "235", 236, "La función de demanda relativa al consumo en el periodo 1 es"), "s. n.", relacion="literal",
                     notacion="0,2 → a"),
            Ecuacion("\\frac{\\Delta c_1^t}{\\Delta p_1} = \\frac{\\Delta c_1^s}{\\Delta p_1} + (m_1 - c_1)\\,\\frac{\\Delta c_1^m}{\\Delta m}", "ecuación de Slutsky",
                     "la sustitución siempre reduce c1; el signo del efecto renta es el de m1 − c1",
                     Fuente(263, "191", 217, "Según la ecuación de Slutsky, tenemos que"), "s. n.", relacion="literal",
                     notacion="p1 → 1 + r")],
        derivacion=["\\frac{UM_1}{UM_2} = 1 + r \\quad\\Rightarrow\\quad \\frac{a}{1-a}\\,\\frac{c_2}{c_1} = 1 + r",
                    "c_2 = \\frac{1-a}{a}\\,(1+r)\\,c_1",
                    "c_1 + \\frac{1-a}{a}\\,c_1 = m_1 + \\frac{m_2}{1+r}",
                    "c_1 = a\\,(m_1 + \\frac{m_2}{1+r})"],
        intuicion="1 + r es el precio de consumir hoy. Si sube, conviene esperar (sustitución). Pero quien presta también se vuelve más "
                  "rico, y quien debe, más pobre: por eso el prestatario reduce seguro su consumo presente y el del prestamista puede "
                  "moverse en cualquier sentido (con esta Cobb-Douglas no sube).",
        equilibrio="La tangencia entre la curva de indiferencia y la recta de pendiente −(1 + r), que siempre pasa por la dotación. A la "
                   "izquierda de la dotación se presta; a la derecha, se pide prestado.",
        limitaciones=["Con Cobb-Douglas la sustitución entre periodos es unitaria: los efectos se compensan si m2 = 0.",
                      "Sin límites de crédito, inflación ni diferencia entre tipos.", "Las cifras son las del cuaderno de Varian."],
        evolucion="Es la elección de u05 con una dotación en vez de un ingreso; con muchos periodos lleva al ciclo de vida (laboratorio "
                  "de macroeconomía).",
        fuentes=[Fuente(263, "190", 216, "es un prestamista y sube el tipo de interés, seguirá siendo un prestamista", "estática comparativa"),
                 Fuente(262, "234", 235, "La solución es c1 = 105 y c2 =115,50", "el ejemplo resuelto"),
                 Fuente(263, "191", 217, "es exactamente igual a una subida del precio del consumo actual", "el interés como precio")],
        graficos=[FuenteGrafica("reproduce", Fuente(263, "189", 215, "La parte A representa un prestatario, ya que c1 > m1"),
                                "Figura 10.3", ejes="c1 en el horizontal y c2 en el vertical",
                                como="la recta presupuestaria, la curva de indiferencia, la dotación y la elección")],
    ),
    escenarios=[
        Escenario("sube_interes", "el tipo de interés sube de 10 % a 25 %", {"r": 25.0},
                  "Consume menos hoy y más mañana, y deja de pedir prestado: los dos efectos van en el mismo sentido para un prestatario.",
                  cadena=["↑r", "sustitución: ↓c₁", "debía: efecto renta ↓c₁", "↑c₂", "↑ ahorro"],
                  fuente=Fuente(262, "235", 236, "Un aumento en el tipo de interés hará que disminuya su consumo el periodo 1")),
        Escenario("prestamista", "gana casi todo en el periodo 1 (200 y 11)", {"m1": 200.0, "m2": 11.0},
                  "La elección queda a la izquierda de la dotación: presta casi la mitad de su renta del primer periodo.",
                  cadena=["↑m₁ y ↓m₂", "dotación a la derecha de la elección", "c₁ < m₁", "presta"],
                  fuente=Fuente(263, "189", 215, "decimos que es un prestamista y si elige un punto en el que")),
        Escenario("deuda_cara", "el tipo de interés sube de 10 % a 15 %", {"r": 15.0},
                  "Sigue pidiendo prestado, pero más caro: elige un punto que antes era asequible y rechazó, así que su bienestar empeora.",
                  cadena=["↑r encarece la deuda", "sigue pidiendo prestado", "elige lo que antes rechazó", "↓ bienestar"],
                  fuente=Fuente(263, "190", 216, "con este nuevo tipo de interés su bienestar debe empeorar")),
    ],
    verificaciones=[
        Verificacion("ejemplo del cuaderno y Nickleby (10.3)", _v_varian),
        Verificacion("ningún reparto mejora el óptimo (malla)", _v_malla),
        Verificacion("prestamistas y prestatarios ante una subida de r", _v_prestamista),
        Verificacion("Slutsky: signos de los efectos, y el caso de Kandle", _v_efectos),
        Verificacion("la recta y la curva dibujadas cumplen sus ecuaciones", _v_lineas),
    ],
)

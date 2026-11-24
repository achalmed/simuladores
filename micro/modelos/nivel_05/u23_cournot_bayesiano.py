"""simuladores/micro/modelos/nivel_05/u23_cournot_bayesiano.py — Cournot con costo privado: equilibrio bayesiano (sección V).

Pérez, Jimeno y Cerdá, 5.3, y Zapata Lillo, ejemplo 4.5.1: demanda inversa a − q1 − q2; la empresa 1 tiene costo c, conocido;
la 2 tiene costo cA (alto) con probabilidad p o cB (bajo) con probabilidad 1 − p, y solo ella sabe cuál.
  respuesta de cada tipo de E2   q2(c2) = (a − q1 − c2)/2
  respuesta de E1                q1 = (a − c − p·q2(cA) − (1−p)·q2(cB))/2
  equilibrio bayesiano           q1 = (a − 2c + p·cA + (1−p)·cB)/3
                                 q2(cA) = (a + c − 2cA)/3 + (1−p)(cA − cB)/6,  q2(cB) = (a + c − 2cB)/3 − p(cA − cB)/6
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _equilibrio(p):
    """(q1, q2 de costo alto, q2 de costo bajo) del equilibrio bayesiano."""
    a, c, cA, cB, pr = p["a"], p["c"], p["cA"], p["cB"], p["p"]
    return ((a - 2 * c + pr * cA + (1 - pr) * cB) / 3,
            (a + c - 2 * cA) / 3 + (1 - pr) * (cA - cB) / 6,
            (a + c - 2 * cB) / 3 - pr * (cA - cB) / 6)


def _completa(p, c2):
    """(q1, q2) de Cournot si todos saben que el costo de E2 es c2."""
    return (p["a"] - 2 * p["c"] + c2) / 3, (p["a"] + p["c"] - 2 * c2) / 3


def _resultados(p):
    q1, qA, qB = _equilibrio(p)
    return {"cantidad de E1": q1, "cantidad de E2 si su costo es alto": qA, "cantidad de E2 si su costo es bajo": qB,
            "cantidad que E1 espera de E2": p["p"] * qA + (1 - p["p"]) * qB, "beneficio esperado de E1": q1 ** 2,
            "beneficio de E2 si su costo es alto": qA ** 2, "beneficio de E2 si su costo es bajo": qB ** 2,
            "lo que E2 de costo alto gana con el secreto": qA ** 2 - _completa(p, p["cA"])[1] ** 2,
            "lo que E2 de costo bajo pierde con el secreto": _completa(p, p["cB"])[1] ** 2 - qB ** 2}


def _curvas(p):
    q1, qA, qB = _equilibrio(p)
    a, c, pr = p["a"], p["c"], p["p"]
    x = np.linspace(0, a - min(p["c"], p["cB"]), 200)
    cm = pr * p["cA"] + (1 - pr) * p["cB"]

    def recta(y):
        return (x[y >= 0], y[y >= 0])
    return {"lineas": {"respuesta de E1 a lo que espera de E2": (*recta(a - c - 2 * x), config.AZUL2),
                       "respuesta de E2 de costo bajo": (*recta((a - x - p["cB"]) / 2), config.VERDE),
                       "respuesta esperada de E2": (*recta((a - x - cm) / 2), config.GRIS),
                       "respuesta de E2 de costo alto": (*recta((a - x - p["cA"]) / 2), config.ROJO)},
            "equilibrio": (q1, pr * qA + (1 - pr) * qB),
            "puntos": [(q1, qA, ""), (q1, qB, "")],
            "anotacion": f"E1 produce {q1:.3f} sin saber el costo\nE2: {qA:.3f} si es alto, {qB:.3f} si es bajo"}


def _ecuaciones_calibradas(p):
    q1, qA, qB = _equilibrio(p)
    a, c, cA, cB, pr = p["a"], p["c"], p["cA"], p["cB"], p["p"]
    return [f"$q_1^* = \\frac{{{a:.1f} - 2\\cdot {c:.2f} + {pr:.2f}\\cdot {cA:.2f} + {1 - pr:.2f}\\cdot {cB:.2f}}}{{3}} = {q1:.3f}$",
            f"$q_2^*(c_A) = \\frac{{{a:.1f} + {c:.2f} - 2\\cdot {cA:.2f}}}{{3}} + \\frac{{{1 - pr:.2f}\\cdot {cA - cB:.2f}}}{{6}} = {qA:.3f}$",
            f"$q_2^*(c_B) = \\frac{{{a:.1f} + {c:.2f} - 2\\cdot {cB:.2f}}}{{3}} - \\frac{{{pr:.2f}\\cdot {cA - cB:.2f}}}{{6}} = {qB:.3f}$"]


_P0 = {"a": 8.0, "c": 0.0, "cA": 1.0, "cB": 0.0, "p": 2 / 3}               # el caso particular de Pérez, Jimeno y Cerdá


def _v_tabla():
    """La tabla 5.2 de la obra: beneficios y cantidad total, con información incompleta y completa, si el costo es alto o bajo."""
    q1, qA, qB = _equilibrio(_P0)
    (x1, x2), (y1, y2) = _completa(_P0, 1.0), _completa(_P0, 0.0)
    filas = [(x1 ** 2, x2 ** 2, x1 + x2), (q1 ** 2, qA ** 2, q1 + qA), (y1 ** 2, y2 ** 2, y1 + y2), (q1 ** 2, qB ** 2, q1 + qB)]
    tabla = [(9, 4, 5), (8.3, 4.2, 4.9), (7.1, 7.1, 5.3), (8.3, 6.5, 5.4)]
    peor = max(abs(u - v) for f, t in zip(filas, tabla) for u, v in zip(f, t))
    exactas = abs(q1 - 52 / 18) + abs(qA - 37 / 18) + abs(qB - 46 / 18)
    return peor < 0.05 and exactas < 1e-12, f"cantidades 52/18, 37/18 y 46/18; diferencia máxima con la tabla redondeada {peor:.3f}"


def _v_iteracion():
    """Se parte de cantidades cualesquiera y cada tipo responde a lo que espera del otro hasta que nadie cambia."""
    rng, peor = np.random.default_rng(4), 0.0
    for _ in range(200):
        p = {"a": rng.uniform(6, 14), "c": rng.uniform(0, 2), "cA": rng.uniform(1, 3), "cB": rng.uniform(0, 1), "p": rng.uniform(0, 1)}
        q = rng.uniform(0, 5, 3)
        for _ in range(200):
            q[1], q[2] = (p["a"] - q[0] - p["cA"]) / 2, (p["a"] - q[0] - p["cB"]) / 2
            q[0] = (p["a"] - p["c"] - p["p"] * q[1] - (1 - p["p"]) * q[2]) / 2
        peor = max(peor, float(np.max(np.abs(q - np.array(_equilibrio(p))))))
    return peor < 1e-10, f"respuestas sucesivas contra la fórmula: error máximo {peor:.1e} en 200 casos"


def _v_bayes():
    """Nadie gana desviándose: cada tipo de E2 en su beneficio y E1 en su beneficio esperado (malla)."""
    p = dict(_P0, c=0.5, cA=2.5, cB=0.5, p=0.3)
    q1, qA, qB = _equilibrio(p)
    m = np.linspace(0, 6, 60001)
    g1 = np.max((p["a"] - p["c"] - m - p["p"] * qA - (1 - p["p"]) * qB) * m) - q1 ** 2
    gA, gB = np.max((p["a"] - p["cA"] - q1 - m) * m) - qA ** 2, np.max((p["a"] - p["cB"] - q1 - m) * m) - qB ** 2
    return max(g1, gA, gB) < 1e-9, f"ganancia máxima de desviarse de los tres: {max(g1, gA, gB):.1e}"


def _v_secreto():
    """Con costo alto el secreto favorece a E2 y con costo bajo la perjudica, en 300 casos al azar."""
    rng, ok = np.random.default_rng(9), True
    for _ in range(300):
        p = {"a": rng.uniform(6, 14), "c": rng.uniform(0, 2), "cA": rng.uniform(1.1, 3), "cB": rng.uniform(0, 1), "p": rng.uniform(.01, .99)}
        r = _resultados(p)
        ok = ok and r["lo que E2 de costo alto gana con el secreto"] > 0 and r["lo que E2 de costo bajo pierde con el secreto"] > 0
    return ok, "los dos signos se cumplen en 300 casos con 0 < p < 1"


MODELO = Modelo(
    id="u23", nivel=5, nombre="Cournot con costo privado: el equilibrio bayesiano",
    xlabel="Cantidad de la empresa 1 ($q_1$)", ylabel="Cantidad de la empresa 2 ($q_2$)",
    parametros=[
        Parametro("p", _P0["p"], 0, 1, 1 / 30, "Probabilidad de costo alto p", grupo="información", unidad="probabilidad",
                  definicion="lo que cree E1 sobre el costo de E2; es conocimiento común"),
        Parametro("cA", _P0["cA"], 1, 3, 0.1, "Costo alto de E2 (c_A)", grupo="costos", unidad="u.m. por unidad",
                  definicion="costo marginal de E2 cuando es alto"),
        Parametro("cB", _P0["cB"], 0, 1, 0.1, "Costo bajo de E2 (c_B)", grupo="costos", unidad="u.m. por unidad",
                  definicion="costo marginal de E2 cuando es bajo"),
        Parametro("c", _P0["c"], 0, 2, 0.1, "Costo de E1 (c)", grupo="costos", unidad="u.m. por unidad",
                  definicion="costo marginal de la empresa 1, conocido por las dos"),
        Parametro("a", _P0["a"], 6, 14, 0.5, "Tamaño de la demanda a", grupo="demanda", unidad="u.m.",
                  definicion="precio al que no se vende nada; la pendiente de la demanda es 1"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto produce una empresa que no sabe si su rival es cara o barata, y a quién le conviene el secreto?",
        contexto="Harsanyi (1967-1968) convirtió los juegos de información incompleta en juegos donde cada jugador tiene un tipo que solo él conoce. "
                 "El duopolio de Cournot con un costo privado es el ejemplo con el que los manuales presentan el equilibrio bayesiano.",
        autores="Cournot (1838); Harsanyi (1967-1968); exposición de Pérez, Jimeno y Cerdá.",
        supuestos=["Demanda inversa lineal, a − q₁ − q₂, conocida por las dos.", "El costo de E1 es conocido; el de E2 lo sabe solo ella.",
                   "La probabilidad p de que sea alto es conocimiento común.", "Deciden las cantidades a la vez y una sola vez."],
        variables=[("q₁, q₂(c_A), q₂(c_B)", "una cantidad para E1 y una para cada costo posible de E2 — endógenas"),
                   ("a, c, c_A, c_B, p", "demanda, costos y creencia — exógenos")],
        ecuaciones=[Ecuacion("q_2(c_A) = \\frac{a - q_1 - c_A}{2}", "E2 con costo alto", "su mejor respuesta cuando sabe que su costo es alto",
                             Fuente(2102, "173", 191, "determina la curva de reacción de la empresa 2 de tipo a"), "(4.5.3a)", relacion="literal",
                             notacion="d → a; c₂ₐ → c_A"),
                    Ecuacion("q_2(c_B) = \\frac{a - q_1 - c_B}{2}", "E2 con costo bajo", "lo mismo cuando sabe que es bajo: produce más",
                             Fuente(2102, "173", 191, "problema de optimización de la empresa 2 cuando usa"), "(4.5.3b)", relacion="literal",
                             notacion="d → a; c₂ᵦ → c_B"),
                    Ecuacion("q_1 = \\frac{a - c - p\\,q_2(c_A) - (1-p)\\,q_2(c_B)}{2}", "E1", "responde a la cantidad que espera de E2: no puede responder a su costo",
                             Fuente(2102, "173", 191, "de primer orden de maximización del pago"), "(4.5.3c)", relacion="literal", notacion="α → p; d → a"),
                    Ecuacion("q_1^* = \\frac{a - 2c + p\\,c_A + (1-p)\\,c_B}{3}", "cantidad de E1", "la de Cournot con el costo esperado del rival",
                             Fuente(2097, "313", 326, "el único EB en estrategias puras es el perfil"), "s. n.", relacion="literal",
                             notacion="c + e₁ → c_A; c + e₀ → c_B"),
                    Ecuacion("q_2^*(c_A) = \\frac{a + c - 2c_A}{3} + \\frac{(1-p)(c_A - c_B)}{6}", "cantidad de E2 con costo alto",
                             "más de lo que produciría si E1 supiera que es cara",
                             Fuente(2097, "313", 326, "las cantidades de equilibrio son las soluciones de las ecuaciones anteriores"), "s. n.", relacion="literal",
                             notacion="c + e₁ → c_A; c + e₀ → c_B; e₁ − e₀ → c_A − c_B"),
                    Ecuacion("q_2^*(c_B) = \\frac{a + c - 2c_B}{3} - \\frac{p\\,(c_A - c_B)}{6}", "cantidad de E2 con costo bajo",
                             "menos de lo que produciría si E1 supiera que es barata",
                             Fuente(2097, "313", 326, "las cantidades de equilibrio son las soluciones de las ecuaciones anteriores"), "s. n.", relacion="literal",
                             notacion="c + e₁ → c_A; c + e₀ → c_B; e₀ − e₁ → −(c_A − c_B)")],
        derivacion=["\\max_{q_2}\\,(a - c_2 - q_1 - q_2)\\,q_2 \\;\\Rightarrow\\; q_2(c_2) = \\frac{a - q_1 - c_2}{2}",
                    "\\max_{q_1}\\; p\\,[a - c - q_1 - q_2(c_A)]\\,q_1 + (1-p)\\,[a - c - q_1 - q_2(c_B)]\\,q_1",
                    "p\\,q_2(c_A) + (1-p)\\,q_2(c_B) = \\frac{a - q_1 - p\\,c_A - (1-p)\\,c_B}{2}",
                    "2\\,q_1 = a - c - \\frac{a - q_1 - p\\,c_A - (1-p)\\,c_B}{2} \\;\\Rightarrow\\; q_1^* = \\frac{a - 2c + p\\,c_A + (1-p)\\,c_B}{3}",
                    "q_2^*(c_A) = \\frac{a - q_1^* - c_A}{2}, \\qquad q_2^*(c_B) = \\frac{a - q_1^* - c_B}{2}"],
        intuicion="E1 tiene que decidir una sola cantidad para dos rivales posibles, y elige la que conviene frente al promedio. Frente a la rival cara produce "
                  "menos de lo que produciría si la viera, y la rival cara lo aprovecha; frente a la barata produce más, y la barata lo sufre.",
        equilibrio="Es un equilibrio bayesiano: cada tipo de E2 responde de la mejor manera a q₁, y q₁ es la mejor respuesta a lo que E1 espera. El punto marcado es "
                   "el cruce con la respuesta esperada de E2; los otros dos, lo que E2 produce de verdad según su costo.",
        limitaciones=["Solo una empresa tiene información privada y solo hay dos costos posibles.",
                      "Se juega una vez: E2 no puede mostrar su costo ni E1 aprenderlo.",
                      "Si los costos son muy distintos, la empresa cara dejaría de producir; los rangos lo evitan.",
                      "Las cifras son las del ejemplo de la obra; no son datos."],
        evolucion="Con p = 0 o p = 1 es el duopolio de Cournot con información completa (u17). Cuando el informado puede mostrar su tipo con una acción "
                  "costosa, es señalización (u25); con valoraciones privadas, una subasta (u36).",
        fuentes=[Fuente(2097, "312", 325, "Caso de información incompleta con dos tipos de costes de una empresa", "el modelo"),
                 Fuente(2097, "315", 328, "Información incompleta y costes de E2 altos", "la tabla 5.2, que el modelo reproduce"),
                 Fuente(2102, "172", 190, "La primera empresa no sabe cuál es la tecnología usada", "el mismo modelo, con las curvas de reacción numeradas")],
        graficos=[FuenteGrafica("deriva", Fuente(2102, "173", 191, "determina la curva de reacción de la empresa 2 de tipo a", "las tres curvas de reacción"),
                                "(4.5.3a)", "q₁ en el horizontal y q₂ en el vertical, como en las curvas de reacción de Cournot",
                                "las curvas de reacción de los dos tipos de E2, de (4.5.3a) y (4.5.3b); su media ponderada por p; y la de E1, de (4.5.3c), contra esa media",
                                busqueda=[500, 2097, 2100, 2102, 2103])],
    ),
    escenarios=[
        Escenario("costo_alto_publico", "todos saben que el costo de E2 es alto (p = 1)", {"p": 1.0},
                  "Ya no hay secreto: E1 sabe que su rival es cara, produce más (3 en vez de 2,89) y E2 produce menos (2 en vez de 2,06). Es el equilibrio de Cournot "
                  "con información completa: la rival cara pierde lo que ganaba con el secreto.",
                  cadena=["p = 1", "E1 ve a una rival cara", "↑q₁", "↓q₂(c_A)", "↓ beneficio de E2 de costo alto"],
                  fuente=Fuente(2097, "313", 326, "es de dominio público que los costes son altos")),
        Escenario("costo_bajo_publico", "todos saben que el costo de E2 es bajo (p = 0)", {"p": 0.0},
                  "E1 sabe que su rival es barata, produce menos y E2 produce más: a la rival barata le conviene que se sepa.",
                  cadena=["p = 0", "E1 ve a una rival barata", "↓q₁", "↑q₂(c_B)", "↑ beneficio de E2 de costo bajo"],
                  fuente=Fuente(2097, "313", 326, "es de dominio público que los costes son bajos")),
        Escenario("mas_distancia", "el costo alto sube a 2", {"cA": 2.0},
                  "Con costos más distintos importa más no saberlos: crece lo que la rival cara gana con el secreto y lo que pierde la barata.",
                  cadena=["↑c_A − c_B", "E1 responde a un promedio más lejano de los dos", "↑q₁", "↑ ventaja de la cara con el secreto", "↑ pérdida de la barata"],
                  fuente=Fuente(2097, "315", 328, "la empresa informada, si sus costes son altos, sale ganando")),
    ],
    verificaciones=[
        Verificacion("la tabla 5.2 de Pérez, Jimeno y Cerdá", _v_tabla),
        Verificacion("respuestas sucesivas llegan a la fórmula", _v_iteracion),
        Verificacion("equilibrio bayesiano: nadie gana desviándose", _v_bayes),
        Verificacion("el secreto favorece a la rival cara", _v_secreto),
    ],
)

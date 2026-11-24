"""simuladores/micro/modelos/nivel_01/u01_frontera_intercambio.py — posibilidades de producción e intercambio (sección I).

El campesino y el ganadero de Mankiw (capítulo 3), con la notación de Krugman, Obstfeld y Melitz (capítulo 3):
  frontera:              a_LQ·Q_Q + a_LV·Q_V ≤ L          (recta: el costo de oportunidad es constante)
  costo de oportunidad:  a_LQ / a_LV                       (kilos de carne que cuesta un kilo de papas)
  trato: el campesino se especializa en papas y cambia p·m kilos de papas por m de carne; ganan los dos si p está entre
  sus costos de oportunidad. Reúne: frontera de posibilidades, costo de oportunidad, ventaja absoluta y comparativa,
  especialización, precio del comercio y ganancias del intercambio.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_L = 480.0                                                   # las ocho horas de los dos, en minutos


def _datos(p):
    """(papas y carne máximas del campesino, del ganadero y kilos de papas por kilo de carne de cada uno)."""
    return _L / p["a1x"], _L / p["a1y"], _L / p["a2x"], _L / p["a2y"], p["a1y"] / p["a1x"], p["a2y"] / p["a2x"]


def _cestas(p):
    """A, A* (campesino sin y con comercio), B, B* (ganadero): pares (papas, carne)."""
    X1, Y1, X2, Y2, _c, _g = _datos(p)
    carne2, papas2 = 60 * p["h"] / p["a2y"], (_L - 60 * p["h"]) / p["a2x"]
    pm = p["p"] * p["m"]
    return (X1 / 2, Y1 / 2), (X1 - pm, p["m"]), (X2 / 2, Y2 / 2), (papas2 + pm, carne2 - p["m"])


def _resultados(p):
    X1, Y1, X2, Y2, c, g = _datos(p)
    A, Ac, B, Bc = _cestas(p)
    return {"costo de oportunidad de la carne, campesino (kg de papas)": c,
            "costo de oportunidad de la carne, ganadero (kg de papas)": g,
            "papas de más del campesino frente a A (kg)": Ac[0] - A[0], "carne de más del campesino frente a A (kg)": Ac[1] - A[1],
            "papas de más del ganadero frente a B (kg)": Bc[0] - B[0], "carne de más del ganadero frente a B (kg)": Bc[1] - B[1],
            "ganancia del campesino con el trato (kg de papas)": (c - p["p"]) * p["m"],
            "ganancia del ganadero con el trato (kg de papas)": (p["p"] - g) * p["m"]}


def _curvas(p):
    X1, Y1, X2, Y2, c, g = _datos(p)
    A, Ac, B, Bc = _cestas(p)
    t = np.linspace(0, 1, 40)
    return {"lineas": {"frontera del campesino": (X1 * t, Y1 * (1 - t), config.AZUL2),
                       "frontera del ganadero": (X2 * t, Y2 * (1 - t), config.ROJO)},
            "puntos": [(*Ac, "A*"), (*A, "A"), (*Bc, "B*"), (*B, "B")],
            "anotacion": (f"un kilo de carne cuesta {c:.2f} y {g:.2f} kg de papas\nse cambia a {p['p']:.2f}\n"
                          f"ganan {(c - p['p']) * p['m']:.1f} y {(p['p'] - g) * p['m']:.1f} kg de papas")}


def _ecuaciones_calibradas(p):
    X1, Y1, X2, Y2, c, g = _datos(p)
    return [f"${p['a1x']:.0f}\\,Q_Q + {p['a1y']:.0f}\\,Q_V \\leq {_L:.0f}, \\quad "
            f"{p['a2x']:.0f}\\,Q_Q^* + {p['a2y']:.0f}\\,Q_V^* \\leq {_L:.0f}$",
            f"$a_{{LQ}}/a_{{LV}} = {1 / c:.2f}, \\quad a_{{LQ}}^*/a_{{LV}}^* = {1 / g:.2f}$",
            f"$a_{{LV}}/a_{{LQ}} = {c:.2f}, \\quad a_{{LV}}^*/a_{{LQ}}^* = {g:.2f}, \\quad p = {p['p']:.2f}$"]


_P0 = {"a1x": 15.0, "a1y": 60.0, "a2x": 10.0, "a2y": 20.0, "p": 3.0, "m": 5.0, "h": 6.0}


def _v_mankiw():
    """El cuadro de la figura 2: A = (16, 4), A* = (17, 5), B = (24, 12), B* = (27, 13)."""
    c = _cestas(_P0)
    return np.allclose(c, [(16, 4), (17, 5), (24, 12), (27, 13)]) and np.allclose(_datos(_P0), [32, 8, 48, 24, 4, 2]), \
        f"A = {c[0]}, A* = {c[1]}, B = {c[2]}, B* = {c[3]}"


def _v_suma():
    """Lo consumido por los dos es lo producido por los dos: 44 kg de papas y 18 de carne (antes 40 y 16)."""
    _a, Ac, _b, Bc = _cestas(_P0)
    ok = np.allclose([Ac[0] + Bc[0], Ac[1] + Bc[1]], [44, 18])
    return ok, f"papas {Ac[0] + Bc[0]:.0f} y carne {Ac[1] + Bc[1]:.0f}, como dice el texto"


def _v_ganancia():
    """Ganan los dos si y solo si p está entre los costos de oportunidad: se compara con producir lo mismo por cuenta propia."""
    rng, ok, peor = np.random.default_rng(3), True, 0.0
    for _ in range(300):
        p = {"a1x": rng.uniform(8, 19), "a1y": rng.uniform(40, 90), "a2x": rng.uniform(5, 20), "a2y": rng.uniform(15, 45),
             "p": rng.uniform(1, 5), "m": rng.uniform(1, 5), "h": 6.0}
        X1, Y1, X2, Y2, c, g = _datos(p)
        solo1 = X1 * (1 - p["m"] / Y1)                       # papas del campesino si produce él mismo los m kilos de carne
        con1 = X1 - p["p"] * p["m"]
        minutos = p["m"] * p["a2y"]                          # lo que le cuesta al ganadero producir la carne que entrega
        con2 = p["p"] * p["m"] - minutos / p["a2x"]
        r = _resultados(p)
        peor = max(peor, abs(con1 - solo1 - r["ganancia del campesino con el trato (kg de papas)"]),
                   abs(con2 - r["ganancia del ganadero con el trato (kg de papas)"]))
        ok &= (con1 > solo1 and con2 > 0) == (g < p["p"] < c)
    return ok and peor < 1e-9, f"300 tratos al azar; error {peor:.1e}"


def _v_lineas():
    """Lo dibujado cumple a_LQ·Q_Q + a_LV·Q_V = L; A y B están en su frontera y A* y B*, fuera."""
    c = _curvas(_P0)
    L = [(np.asarray(x), np.asarray(y)) for x, y, _c in c["lineas"].values()]
    e = max(np.max(np.abs(15 * L[0][0] + 60 * L[0][1] - 480)), np.max(np.abs(10 * L[1][0] + 20 * L[1][1] - 480)))
    (a2, b2, _2), (a, b, _1), (d2, f2, _4), (d, f, _3) = c["puntos"]
    ok = abs(15 * a + 60 * b - 480) < 1e-9 and abs(10 * d + 20 * f - 480) < 1e-9 and 15 * a2 + 60 * b2 > 480 and 10 * d2 + 20 * f2 > 480
    return ok and e < 1e-9, f"error {e:.1e}; producir A* pediría {15 * a2 + 60 * b2:.0f} minutos y B*, {10 * d2 + 20 * f2:.0f}"


MODELO = Modelo(
    id="u01", nivel=1, nombre="Frontera de posibilidades, ventaja comparativa y ganancias del intercambio",
    xlabel="Papas, kg ($Q_Q$)", ylabel="Carne, kg ($Q_V$)",
    parametros=[
        Parametro("p", _P0["p"], 1, 5, 0.25, "Precio de la carne", grupo="trato", unidad="kg de papas por kg de carne",
                  definicion="kilos de papas que el campesino entrega por cada kilo de carne"),
        Parametro("m", _P0["m"], 1, 5, 0.5, "Carne que se intercambia", grupo="trato", unidad="kg",
                  definicion="kilos de carne que el ganadero entrega al campesino"),
        Parametro("h", _P0["h"], 4, 8, 0.5, "Horas del ganadero a la carne", grupo="trato", unidad="horas",
                  definicion="de las ocho horas del ganadero, las que dedica a la carne cuando comercia"),
        Parametro("a1x", _P0["a1x"], 8, 19, 1, "Minutos del campesino por kg de papas", grupo="tecnología", unidad="min/kg",
                  definicion="tiempo que el campesino dedica a un kilo de papas"),
        Parametro("a1y", _P0["a1y"], 40, 90, 5, "Minutos del campesino por kg de carne", grupo="tecnología", unidad="min/kg",
                  definicion="tiempo que el campesino dedica a un kilo de carne"),
        Parametro("a2x", _P0["a2x"], 5, 20, 1, "Minutos del ganadero por kg de papas", grupo="tecnología", unidad="min/kg",
                  definicion="tiempo que el ganadero dedica a un kilo de papas"),
        Parametro("a2y", _P0["a2y"], 15, 45, 1, "Minutos del ganadero por kg de carne", grupo="tecnología", unidad="min/kg",
                  definicion="tiempo que el ganadero dedica a un kilo de carne"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué le conviene comerciar a quien lo hace todo mejor que su vecino, y a qué precio ganan los dos?",
        contexto="David Ricardo introdujo la ventaja comparativa en 1817. El ejemplo del campesino y el ganadero es el de los "
                 "Principios de Mankiw; las ecuaciones son las del modelo ricardiano de Krugman, Obstfeld y Melitz.",
        autores="Ricardo (1817); ejemplo de Mankiw; notación de Krugman, Obstfeld y Melitz.",
        supuestos=["Un solo factor, el tiempo: ocho horas cada uno.", "Productividad constante: la frontera es una recta.",
                   "Sin comercio, cada uno reparte su tiempo por igual (puntos A y B).",
                   "Con comercio, el campesino solo produce papas y el ganadero dedica h horas a la carne."],
        variables=[("Q_Q, Q_V", "papas y carne producidas o consumidas — endógenas"),
                   ("p, m, h", "precio del trato, carne intercambiada y horas a la carne — decisiones"),
                   ("a_{LQ}, a_{LV}", "minutos por kilo de cada bien — exógenas")],
        ecuaciones=[
            Ecuacion("a_{LQ}\\,Q_Q + a_{LV}\\,Q_V \\leq L", "frontera de posibilidades",
                     "el tiempo que piden las papas y la carne no puede pasar del que hay",
                     Fuente(200, "28", 60, "se definen por la desigualdad"), "(3.1)", relacion="literal",
                     notacion="queso → papas; vino → carne; L → 480 minutos; nuestro país → el campesino"),
            Ecuacion("\\frac{a_{LQ}}{a_{LV}}", "costo de oportunidad de las papas",
                     "carne que se deja de producir por un kilo más de papas: la pendiente de la frontera",
                     Fuente(200, "28", 60, "el coste de oportunidad del queso en términos de vino es aLQ/aLV"), "s. n.", relacion="literal",
                     notacion="queso → papas; vino → carne; el de la carne, que usa Mankiw, es su inverso"),
            Ecuacion("\\frac{a_{LQ}}{a_{LV}} < \\frac{a_{LQ}^*}{a_{LV}^*}", "ventaja comparativa",
                     "el campesino la tiene en las papas aunque tarde más en todo: cuenta la razón, no cada tiempo",
                     Fuente(200, "30", 62, "una ventaja comparativa en la producción de queso"), "(3.2)", relacion="literal",
                     notacion="asterisco (extranjero) → el ganadero"),
            Ecuacion("\\frac{1}{a_{LQ}}\\,\\frac{P_Q}{P_V} > \\frac{1}{a_{LV}}", "ganancia del intercambio",
                     "una hora de papas cambiada por carne da más carne que producirla: es p < a_LV/a_LQ",
                     Fuente(200, "35", 67, "Esto es más vino que el que podría haberse producido directamente por hora"), "(3.5)", relacion="literal",
                     notacion="P_Q/P_V → 1/p, porque p son papas por kilo de carne")],
        derivacion=["Q_V = \\frac{L}{a_{LV}} - \\frac{a_{LQ}}{a_{LV}}\\,Q_Q",
                    "\\frac{1}{a_{LQ}}\\,\\frac{1}{p} > \\frac{1}{a_{LV}} \\quad\\Rightarrow\\quad p < \\frac{a_{LV}}{a_{LQ}} = 4",
                    "p > \\frac{a_{LV}^*}{a_{LQ}^*} = 2 \\quad (\\mathrm{el\\ ganadero,\\ que\\ vende\\ carne})",
                    "2 < p < 4"],
        intuicion="Lo que importa no es cuánto tardas, sino a qué renuncias mientras tanto. El ganadero es más rápido en todo, pero "
                  "cada kilo de papas le cuesta medio de carne y al campesino un cuarto. Comprar lo que a uno le sale caro y "
                  "vender lo que le sale barato deja a los dos por encima de su frontera.",
        equilibrio="No hay un precio único: cualquiera entre los costos de oportunidad beneficia a los dos y reparte la ganancia. "
                   "En el gráfico, A y B son los consumos sin comercio, sobre cada frontera; A* y B*, con comercio, fuera de ella.",
        limitaciones=["El precio y la cantidad del trato se fijan a mano, como en Mankiw; Krugman, Obstfeld y Melitz hallan el precio "
                      "con la oferta y la demanda relativas del mundo.",
                      "Con recursos poco adaptables la frontera es cóncava (Mankiw, capítulo 2).",
                      "Si el ganadero pasa a tener la ventaja en las papas, este trato lo perjudica: habría que invertirlo."],
        evolucion="u02 determina el precio con oferta y demanda; u04 abre ese mercado al comercio y lo grava.",
        fuentes=[Fuente(1053, "55", 87, "es imposible que dicha persona tenga una ventaja comparativa para producir ambos bienes",
                        "la ventaja comparativa es relativa; el total pasa de 40 a 44 y de 16 a 18 kg"),
                 Fuente(1053, "56", 88, "debe situarse entre los costos de oportunidad de cada una de las partes",
                        "el precio al que ganan los dos"),
                 Fuente(1053, "27", 59, "corresponde a la pendiente de la curva de la frontera de posibilidades de producción",
                        "el costo de oportunidad es la pendiente de la frontera"),
                 Fuente(1053, "51", 83, "es más productivo en las dos actividades", "los tiempos del ejemplo")],
        graficos=[FuenteGrafica("reproduce", Fuente(1053, "53", 85, "el campesino puede consumir en el punto A* en lugar del punto A"),
                                "Figura 2", ejes="papas (kg) en el horizontal y carne (kg) en el vertical",
                                como="las dos fronteras con A, A*, B y B*; los dos paneles de la obra, en los mismos ejes")],
    ),
    escenarios=[
        Escenario("otro_precio", "se cambia a 2,5 kg de papas por kilo de carne", {"p": 2.5},
                  "Los dos siguen ganando, porque 2,5 está entre 2 y 4, pero ahora la parte mayor es del campesino: el precio reparte "
                  "la ganancia sin cambiar su total.",
                  cadena=["p de 3 a 2,5", "sigue entre 2 y 4", "el campesino entrega menos papas", "↑ ganancia del campesino",
                          "↓ ganancia del ganadero"],
                  fuente=Fuente(1053, "56", 88, "el precio se sitúe exactamente a la mitad para que ambas partes")),
        Escenario("precio_bajo", "la carne a 1,5 kg de papas", {"p": 1.5},
                  "Está por debajo del costo de oportunidad de los dos: ambos querrían comprar carne y el ganadero pierde si la vende.",
                  cadena=["p < 2", "carne más barata que producirla, para los dos", "el ganadero pierde vendiéndola",
                          "los dos querrían comprar", "no hay trato"],
                  fuente=Fuente(1053, "56", 88, "tanto el ganadero como el campesino desearían comprar más carne")),
        Escenario("precio_alto", "la carne a 4,5 kg de papas", {"p": 4.5},
                  "Está por encima del costo de oportunidad de los dos: ambos querrían vender carne y el campesino pierde comprándola.",
                  cadena=["p > 4", "al campesino le sale más barato producirla", "pierde comprándola", "los dos querrían vender",
                          "no hay trato"],
                  fuente=Fuente(1053, "56", 88, "ambos querrían vender más carne")),
        Escenario("mismo_costo", "el ganadero tarda 5 minutos por kilo de papas: su costo de oportunidad es 4, como el del campesino",
                  {"a2x": 5.0},
                  "Con el mismo costo de oportunidad nadie tiene ventaja comparativa: todo lo que gana uno lo pierde el otro.",
                  cadena=["costos de oportunidad iguales", "sin ventaja comparativa", "el trato solo reparte", "gana uno lo que pierde el otro"],
                  fuente=Fuente(1053, "55", 87, "A menos que dos personas tengan exactamente el mismo costo de oportunidad")),
    ],
    verificaciones=[
        Verificacion("cuadro y figura 2 de Mankiw", _v_mankiw),
        Verificacion("lo consumido es lo producido (44 y 18 kg)", _v_suma),
        Verificacion("ganan los dos solo si p está entre los costos de oportunidad", _v_ganancia),
        Verificacion("las líneas y los puntos dibujados cumplen sus ecuaciones", _v_lineas),
    ],
)

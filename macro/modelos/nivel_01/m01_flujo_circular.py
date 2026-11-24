"""simuladores/macro/modelos/nivel_01/m01_flujo_circular.py — flujo circular de la renta (nivel 1).

Hogares ↔ empresas ↔ gobierno ↔ sector externo. Filtraciones (S, T, M) e
inyecciones (I, G, X) sobre proporciones fijas del ingreso:
  T = t·Y ;  Yd = (1−t)·Y ;  C = c·Yd ;  S = (1−c)·Yd ;  M = m·Y
Equilibrio del circuito:  S + T + M = I + G + X
  → Y* = (I + G + X) / [(1−c)(1−t) + t + m]

Procedencia: Jiménez (Calibre 997), Mankiw (1052) y Dornbusch, Fischer y Startz (746);
las citas comprobadas están en la ficha.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _flujos(p):
    c, t, m = p["c"], p["t"], p["m"]
    denom = (1 - c) * (1 - t) + t + m
    Y = (p["I"] + p["G"] + p["X"]) / denom
    Yd = (1 - t) * Y
    return {"Y": Y, "Yd": Yd, "C": c * Yd, "S": (1 - c) * Yd,
            "T": t * Y, "M": m * Y, "k": 1 / denom}


def _curvas(p):
    f = _flujos(p)
    filt = f["S"] + f["T"] + f["M"]
    iny = p["I"] + p["G"] + p["X"]
    Y = np.linspace(0, 2 * f["Y"], 200)
    return {"lineas": {"filtraciones $S+T+M$": (Y, Y / f["k"], config.ROJO),
                       "inyecciones $I+G+X$": (Y, np.full_like(Y, iny), config.VERDE)},
            "equilibrio": (f["Y"], iny),
            "anotacion": (f"$Y^* = {f['Y']:,.1f}$\n"
                          f"filtraciones $S{{+}}T{{+}}M$ = {filt:,.1f}\n"
                          f"inyecciones $I{{+}}G{{+}}X$ = {p['I'] + p['G'] + p['X']:,.1f}")}


def _resultados(p):
    f = _flujos(p)
    return {"Y* (producto de equilibrio)": f["Y"],
            "Yd (renta disponible)": f["Yd"],
            "C (consumo)": f["C"], "S (ahorro)": f["S"],
            "T (impuestos netos)": f["T"], "M (importaciones)": f["M"],
            "filtraciones S+T+M": f["S"] + f["T"] + f["M"],
            "inyecciones I+G+X": p["I"] + p["G"] + p["X"],
            "multiplicador del circuito": f["k"]}


def _ecuaciones_calibradas(p):
    f = _flujos(p)
    return [f"$S + T + M = {1 / f['k']:.3f}\\,Y$",
            f"$I + G + X = {p['I']:.0f} + {p['G']:.0f} + {p['X']:.0f} = {p['I'] + p['G'] + p['X']:.0f}$",
            f"$Y^* = {f['k']:.3f} \\times {p['I'] + p['G'] + p['X']:.0f} = {f['Y']:,.1f}$"]


_P0 = {"I": 200.0, "G": 150.0, "X": 250.0, "c": 0.8, "t": 0.15, "m": 0.20}


def _v_circuito():
    f = _flujos(_P0)
    dif = abs((f["S"] + f["T"] + f["M"]) - (_P0["I"] + _P0["G"] + _P0["X"]))
    return dif < 1e-9, f"en Y* las filtraciones igualan a las inyecciones (dif={dif:.1e})"


def _v_contabilidad():
    f = _flujos(_P0)
    ok = abs(f["C"] + f["S"] - f["Yd"]) < 1e-9 and abs(f["Yd"] + f["T"] - f["Y"]) < 1e-9
    return ok, "C+S=Yd y Yd+T=Y (identidades exactas)"


def _v_linealidad():
    y0, k = _flujos(_P0)["Y"], _flujos(_P0)["k"]
    y1 = _flujos(dict(_P0, I=_P0["I"] + 1))["Y"]
    return abs((y1 - y0) - k) < 1e-9, f"ΔY ante ΔI=1 es exactamente el multiplicador ({k:.3f})"


def _v_frugalidad():
    y0 = _flujos(_P0)["Y"]
    y1 = _flujos(dict(_P0, c=0.7))["Y"]
    return y1 < y0, f"más ahorro deseado (c 0.8→0.7) reduce Y* ({y0:,.1f}→{y1:,.1f}): anticipa m05"


MODELO = Modelo(
    id="m01", nivel=1,
    nombre="Flujo circular de la renta",
    xlabel="Producto ($Y$)", ylabel="$S+T+M$,  $I+G+X$",
    parametros=[
        Parametro("I", _P0["I"], 0, 500, 10, "Inversión I (inyección)", grupo="inyecciones", unidad="u.m.",
                  definicion="gasto de las empresas en capital, exógeno al ingreso"),
        Parametro("G", _P0["G"], 0, 500, 10, "Gasto público G (inyección)", grupo="inyecciones", unidad="u.m.",
                  definicion="compras del gobierno, exógenas al ingreso"),
        Parametro("X", _P0["X"], 0, 600, 10, "Exportaciones X (inyección)", grupo="inyecciones", unidad="u.m.",
                  definicion="gasto del exterior en producción nacional, exógeno al ingreso"),
        Parametro("c", _P0["c"], 0.1, 0.95, 0.05, "Propensión a consumir c", grupo="filtraciones",
                  definicion="fracción de la renta disponible que se consume; el resto, 1 − c, se ahorra"),
        Parametro("t", _P0["t"], 0.0, 0.5, 0.05, "Tasa impositiva neta t", grupo="filtraciones",
                  definicion="fracción del ingreso que el gobierno recauda, neta de transferencias"),
        Parametro("m", _P0["m"], 0.0, 0.5, 0.05, "Propensión a importar m", grupo="filtraciones",
                  definicion="fracción del ingreso que se gasta en bienes del exterior"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Por qué el gasto de unos es el ingreso de otros, y qué nivel de "
                  "ingreso puede sostener el circuito?"),
        contexto=("Es la imagen fundacional de la macroeconomía: el gasto de un agente "
                  "es el ingreso de otro. Los manuales la usan para ordenar a hogares, "
                  "empresas, gobierno y sector externo, y para preguntar qué sale del "
                  "circuito (ahorro, impuestos, importaciones) y qué entra en él "
                  "(inversión, gasto público, exportaciones)."),
        autores=("Esquema keynesiano de los manuales; aquí, Jiménez (Calibre 997) para las "
                 "ecuaciones y Mankiw (1052) para la imagen del circuito."),
        supuestos=[
            "Proporciones fijas: el consumo es una fracción constante de la renta disponible; los impuestos y las importaciones, del ingreso.",
            "Inyecciones exógenas: I, G y X no dependen de Y (no hay tasa de interés ni tipo de cambio).",
            "Sin precios ni dinero explícito: todo se mide en flujos reales por período.",
            "Economía en reposo: se analiza el estado en que el circuito se repite período a período.",
        ],
        ecuaciones=[
            Ecuacion("T = t \\, Y \\;;\\; Y_d = (1-t)\\,Y", "recaudación y renta disponible",
                     "el gobierno retiene la fracción t del ingreso; los hogares disponen del resto. Es T = T0 + tY "
                     "con T0 = 0.",
                     fuente=Fuente(997, "40", 40, "derivamos el ingreso de equilibrio",
                                   "las funciones C = C0 + cYd, T = T0 + tY y M = M0 + mY"), numero="s. n.",
                     relacion="algebra",
                     pasos="de T = T0 + tY con T0 = 0, y de Yd = Y − T (Jiménez, 1999, p. 29): Yd = Y − tY = (1 − t)Y",
                     notacion="T0 = 0"),
            Ecuacion("C = c\\,Y_d \\;;\\; S = (1-c)\\,Y_d", "uso de la renta disponible",
                     "los hogares reparten Yd entre consumo (proporción c) y ahorro (el resto): C+S=Yd por "
                     "construcción. Es C = C0 + cYd con C0 = 0.",
                     fuente=Fuente(997, "12", 12, "El ahorro (S) es la parte del ingreso disponible que no se consume",
                                   "el consumo y su contraparte, el ahorro"), numero="s. n.",
                     relacion="algebra", pasos="de S = −C0 + (1 − c)Y con C0 = 0; C = Yd − S = cYd",
                     notacion="C0 = 0; Y → Yd, que en la obra coinciden antes de incorporar al gobierno"),
            Ecuacion("M = m\\,Y", "importaciones",
                     "parte del gasto se filtra al exterior en proporción m del ingreso. Es M = M0 + mY con M0 = 0.",
                     fuente=Fuente(997, "38", 38, "donde m es la propensión marginal a importar y M0 son las importaciones autónomas",
                                   "la función de importación lineal"), numero="s. n.",
                     relacion="algebra", pasos="de M = M0 + mY con M0 = 0"),
            Ecuacion("S + T + M = I + G + X", "equilibrio del circuito",
                     "el flujo se sostiene si lo que sale del circuito (filtraciones) reingresa como inversión, "
                     "gasto público y exportaciones.",
                     fuente=Fuente(997, "41", 41, "basado en la igualdad de las inyecciones con las filtraciones del ingreso",
                                   "S + T + M = I + G + X"), numero="s. n.",
                     relacion="literal"),
            Ecuacion("Y^* = \\frac{I+G+X}{(1-c)(1-t) + t + m}", "producto de equilibrio",
                     "despeje de la condición anterior; el denominador, 1 − c(1−t) + m en la obra, es la fracción de "
                     "cada unidad de ingreso que se filtra.",
                     fuente=Fuente(997, "40", 40, "el multiplicador de los componentes autónomos de la demanda agregada es igual a",
                                   "Y con el multiplicador 1/(1 − c(1 − t) + m)"), numero="s. n.",
                     relacion="algebra",
                     pasos="de Y = [C0 − cT0 + G0 + I0 + X0 − M0]/[1 − c(1 − t) + m] con C0 = T0 = M0 = 0; y 1 − c(1 "
                           "− t) + m = (1 − c)(1 − t) + t + m"),
        ],
        intuicion=("Cada unidad monetaria gastada vuelve como ingreso y se vuelve a gastar, "
                   "menos la parte que se ahorra, se paga en impuestos o se va en importaciones. "
                   "El circuito solo se sostiene en el nivel Y* donde esas salidas son "
                   "exactamente compensadas por las entradas autónomas (I, G, X). Si las "
                   "filtraciones exceden a las inyecciones, el flujo se contrae; si son "
                   "menores, se expande: por eso el equilibrio es estable."),
        equilibrio=("Y* iguala filtraciones e inyecciones. Estabilidad: para Y > Y* las "
                    "filtraciones superan a las inyecciones y el flujo cae (y viceversa), "
                    "de modo que el circuito converge a Y*."),
        limitaciones=[
            "Es un esquema contable con proporciones fijas, no una teoría del comportamiento.",
            "I, G y X caen del cielo: no hay tasa de interés, expectativas ni tipo de cambio que los expliquen.",
            "Sin precios: no puede hablar de inflación ni distinguir flujos nominales de reales.",
            "Estático: describe la repetición del circuito, no su dinámica de ajuste período a período.",
        ],
        evolucion=("m02 mide este flujo con la identidad del PIB (Y = C+I+G+XN); m03 "
                   "reemplaza la proporción fija c por una función de consumo con "
                   "comportamiento (Keynes); m04 muestra que las inyecciones se "
                   "multiplican; y m05 explota la primera paradoja del circuito: "
                   "querer ahorrar más puede reducir el ingreso sin aumentar el ahorro."),
        referencias=[],
        variables=[
            ("Y, Yd", "producto y renta disponible — endógenas"),
            ("C, S, T, M", "consumo, ahorro, impuestos e importaciones — endógenas (proporciones de Y)"),
            ("I, G, X", "inyecciones — exógenas"),
            ("c, t, m", "propensión a consumir, tasa impositiva y propensión a importar — exógenas"),
        ],
        derivacion=[
            "S + T + M = I + G + X",
            "(1-c)(1-t)\\,Y + t\\,Y + m\\,Y = I + G + X",
            "[(1-c)(1-t) + t + m]\\,Y = I + G + X",
            "Y^* = \\frac{I + G + X}{(1-c)(1-t) + t + m}",
        ],
        fuentes=[Fuente(1052, "69", 70, "el gasto de los compradores en productos es renta para los",
                        "la imagen del circuito: el gasto de unos es el ingreso de otros"),
                 Fuente(746, "280", 308, "El gasto en importaciones escapa al flujo circular del ingreso",
                        "las importaciones como filtración del circuito")],
        graficos=[FuenteGrafica("reproduce", Fuente(997, "42", 42, "La filtración a través de la propensión marginal a importar del país",
                                       "el gráfico de inyecciones y filtraciones"),
                                "Gráfico 1.15",
                                ejes="Y en abscisas; S+T+M e I+G+X en ordenadas",
                                como="La recta creciente S+T+M (aquí por el origen: C0 = T0 = M0 = 0) y la "
                                     "horizontal I+G+X; su cruce es Y*.")],
    ),
    escenarios=[
        Escenario("mayor_inversion", "las empresas elevan la inversión de 200 a 300",
                  {"I": 300.0},
                  "una inyección adicional expande TODO el circuito: Y* sube más que la "
                  "propia ΔI (multiplicador), y con él suben C, S, T y M.",
                  cadena=["↑I", "↑ inyecciones", "el circuito se expande", "↑Y*",
                          "↑S, ↑T, ↑M hasta reequilibrar filtraciones e inyecciones"],
                  fuente=Fuente(997, "41", 41, "basado en la igualdad de las inyecciones con las filtraciones del ingreso",
                                "una inyección mayor se iguala con filtraciones mayores: sube Y")),
        Escenario("apertura_importadora", "la propensión a importar sube de 0.20 a 0.30",
                  {"m": 0.30},
                  "una filtración mayor drena el circuito: el mismo nivel de inyecciones "
                  "sostiene un Y* menor.",
                  cadena=["↑m", "mayor filtración externa", "↓ re-gasto interno",
                          "↓Y*", "el circuito reequilibra más abajo"],
                  fuente=Fuente(997, "40", 40, "debido a la presencia, en el denominador, de la propensión marginal a importar",
                                "una m mayor baja el multiplicador y el ingreso")),
        Escenario("mas_frugalidad", "los hogares consumen menos de su renta (c: 0.8→0.7)",
                  {"c": 0.70},
                  "el intento colectivo de ahorrar más encoge el circuito — anticipo de la "
                  "paradoja del ahorro (m05).",
                  cadena=["↓c", "↑ filtración por ahorro", "↓ re-gasto", "↓Y*",
                          "anticipo de la paradoja (m05)"],
                  fuente=Fuente(997, "22", 22, "Cuanto mayor es c, mayor es el multiplicador",
                                "con menos c, menos multiplicador e ingreso")),
    ],
    verificaciones=[
        Verificacion("filtraciones = inyecciones en Y*", _v_circuito),
        Verificacion("identidades contables C+S=Yd, Yd+T=Y", _v_contabilidad),
        Verificacion("linealidad: ΔY/ΔI = multiplicador", _v_linealidad),
        Verificacion("mayor frugalidad contrae el circuito", _v_frugalidad),
    ],
    notas="La recta creciente son las filtraciones; la horizontal, las inyecciones exógenas.",
)

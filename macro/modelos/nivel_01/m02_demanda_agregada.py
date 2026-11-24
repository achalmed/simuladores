"""simuladores/macro/modelos/nivel_01/m02_demanda_agregada.py — PIB y componentes de la demanda agregada (nivel 1).

Identidad del gasto:  Y = C + I + G + X − M
Es CONTABILIDAD (ex post), no comportamiento: un cambio de un componente
"mueve" Y uno a uno por definición, sin multiplicador ni expulsión — esa es
exactamente la lección que separa este modelo de m04 y m10.

Calibración base: proporciones ilustrativas (C 65 %, I 22 %, G 13 %, X 25 % y M 25 % del PIB),
NO un dato oficial: las series reales del BCRP entran en el nivel 12.

Procedencia: la identidad, de Mankiw (Calibre 1052) y De Gregorio (182); la calibración, decisión de diseño.
"""

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _y(p):
    return p["C"] + p["I"] + p["G"] + p["X"] - p["M"]


def _curvas(p):
    Y = _y(p)
    cats = ["$C$", "$I$", "$G$", "$X$", "$-M$", "PIB"]
    vals = [p["C"], p["I"], p["G"], p["X"], -p["M"], Y]
    cols = [config.AZUL2] * 4 + [config.ROJO, config.DORADO]
    return {"barras": (cats, vals, cols),
            "anotacion": (f"$Y = C+I+G+X-M = {Y:,.1f}$\n"
                          f"$XN = X - M = {p['X'] - p['M']:,.1f}$")}


def _resultados(p):
    Y = _y(p)
    return {"PIB (Y)": Y,
            "exportaciones netas XN": p["X"] - p["M"],
            "participación C/Y (%)": 100 * p["C"] / Y,
            "participación I/Y (%)": 100 * p["I"] / Y,
            "participación G/Y (%)": 100 * p["G"] / Y,
            "participación XN/Y (%)": 100 * (p["X"] - p["M"]) / Y}


def _ecuaciones_calibradas(p):
    Y = _y(p)
    return [f"$Y = {p['C']:.0f} + {p['I']:.0f} + {p['G']:.0f} + {p['X']:.0f} - {p['M']:.0f} = {Y:,.0f}$",
            f"$XN = {p['X']:.0f} - {p['M']:.0f} = {p['X'] - p['M']:,.0f}$",
            f"$C/Y = {100 * p['C'] / Y:.1f}, \\quad I/Y = {100 * p['I'] / Y:.1f}, \\quad G/Y = {100 * p['G'] / Y:.1f}\\;\\%$"]


_P0 = {"C": 650.0, "I": 220.0, "G": 130.0, "X": 250.0, "M": 250.0}


def _v_identidad():
    Y = _y(_P0)
    return abs(Y - (650 + 220 + 130 + 250 - 250)) < 1e-12, f"Y = {Y:,.1f} por identidad exacta"


def _v_participaciones():
    r = _resultados(_P0)
    suma = (r["participación C/Y (%)"] + r["participación I/Y (%)"]
            + r["participación G/Y (%)"] + r["participación XN/Y (%)"])
    return abs(suma - 100) < 1e-9, f"las participaciones suman {suma:.6f}%"


def _v_sin_multiplicador():
    dY = _y(dict(_P0, G=_P0["G"] + 50)) - _y(_P0)
    return abs(dY - 50) < 1e-12, ("ΔY = ΔG exactamente (uno a uno): en la identidad contable "
                                  "NO hay multiplicador — compárese con m04")


MODELO = Modelo(
    id="m02", nivel=1,
    nombre="PIB y componentes de la demanda agregada",
    xlabel="", ylabel="Unidades monetarias",
    parametros=[
        Parametro("C", _P0["C"], 0, 1200, 10, "Consumo privado C", grupo="gasto interno", unidad="u.m.",
                  definicion="gasto de los hogares en bienes y servicios"),
        Parametro("I", _P0["I"], 0, 600, 10, "Inversión bruta I", grupo="gasto interno", unidad="u.m.",
                  definicion="inversión fija y variación de existencias"),
        Parametro("G", _P0["G"], 0, 500, 10, "Gasto público G", grupo="gasto interno", unidad="u.m.",
                  definicion="compras del gobierno, sin transferencias"),
        Parametro("X", _P0["X"], 0, 600, 10, "Exportaciones X", grupo="sector externo", unidad="u.m.",
                  definicion="gasto del exterior en producción nacional"),
        Parametro("M", _P0["M"], 0, 600, 10, "Importaciones M", grupo="sector externo", unidad="u.m.",
                  definicion="gasto interno en producción del exterior; se resta"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Cómo se mide el producto de una economía — y qué NO dice esa "
                  "medición sobre las causas?"),
        contexto=("Durante la Gran Depresión no había ningún indicador de la actividad "
                  "agregada: se deducía de datos sueltos, como la producción de lingotes de "
                  "hierro o las ventas de los grandes almacenes. La contabilidad nacional "
                  "llenó ese vacío (Blanchard y otros, Calibre 1093, p. 18). La identidad del "
                  "gasto es su esqueleto y el punto de partida de los modelos de demanda."),
        autores=("Simon Kuznets y Richard Stone recibieron el Nobel por sus aportes a la "
                 "contabilidad nacional (Blanchard y otros, Calibre 1093, p. 18)."),
        supuestos=[
            "Identidad ex post: mide lo efectivamente ocurrido en el período; se cumple SIEMPRE, por definición.",
            "Los componentes son independientes entre sí (nada explica C, I, G, X, M: son datos).",
            "Sin precios: se trabaja a precios constantes (la distinción nominal/real llega con el deflactor).",
        ],
        ecuaciones=[
            Ecuacion("Y = C + I + G + X - M", "identidad del gasto",
                     "todo lo producido (Y) fue comprado por alguien: hogares (C), empresas (I, incluida la "
                     "variación de existencias), gobierno (G) o el exterior (X); se restan las importaciones M "
                     "porque C, I y G las incluyen y no son producción interna.",
                     fuente=Fuente(1052, "78", 79, "representando el PIB por medio del símbolo Y",
                                   "Y = C + I + G + XN"), numero="s. n.",
                     relacion="algebra",
                     pasos="de Y = C + I + G + XN con XN = X − M (2.3 de De Gregorio, 182, p. 15)"),
            Ecuacion("XN = X - M", "exportaciones netas",
                     "la contribución neta del sector externo a la demanda de producción nacional.",
                     fuente=Fuente(182, "15", 36, "es decir, el saldo en la balanza comercial es",
                                   "XN = X − M"), numero="(2.3)",
                     relacion="literal"),
        ],
        intuicion=("La identidad no explica NADA: registra. Su poder es disciplinar el "
                   "análisis — cualquier historia sobre el PIB debe cuadrar con ella. La "
                   "trampa clásica es leerla como causalidad ('si sube G, sube Y uno a "
                   "uno'): eso solo es contabilidad del período; qué pasa con Y cuando el "
                   "gobierno DECIDE gastar más exige un modelo de comportamiento "
                   "(multiplicador m04, expulsión m11)."),
        equilibrio=("No hay equilibrio que encontrar: la identidad se cumple siempre "
                    "(la variación de existencias dentro de I es la partida de ajuste)."),
        limitaciones=[
            "No es un modelo causal: no puede simular políticas, solo descomponer lo ocurrido.",
            "PIB ≠ bienestar: omite el trabajo no remunerado, la economía informal, la distribución y el medio ambiente.",
            "La calibración base es didáctica; el análisis serio exige las series oficiales (BCRP/INEI).",
        ],
        evolucion=("El paso decisivo es darle comportamiento a los componentes: m03 hace "
                   "C = f(Yd) (Keynes) y con ello m04 genera el multiplicador; m06-m10 "
                   "añaden I(r) y el dinero; el nivel 12 reemplaza esta calibración por "
                   "las cuentas nacionales reales del BCRP vía datafw."),
        procedencia=("identidad de cuentas nacionales (Mankiw, Calibre 1052; De Gregorio, 182); "
                     "calibración de proporciones: decisión de diseño didáctica, NO dato oficial"),
        referencias=[],
        variables=[
            ("Y", "PIB medido por el gasto — resultado de la identidad"),
            ("XN = X − M", "exportaciones netas — resultado de la identidad"),
            ("C, I, G, X, M", "componentes del gasto — datos (no se explican)"),
        ],
        derivacion=[
            "Y = C + I + G + X - M",
            "XN = X - M",
            "Y = C + I + G + (X - M) = C + I + G + XN",
        ],
        fuentes=[Fuente(1052, "78", 79, "El PIB es la suma del consumo, la inversión, las compras del Estado",
                        "la identidad Y = C + I + G + XN y sus cuatro componentes"),
                 Fuente(1052, "78", 79, "debe cumplirse debido a la forma en que se definen las variables",
                        "que es una identidad contable, no una relación de comportamiento")],
        graficos=[FuenteGrafica("deriva", Fuente(1052, "78", 79, "representando el PIB por medio del símbolo Y", "Y = C + I + G + XN"),
                                "s. n. · identidad del gasto", ejes="componentes C, I, G y NX del PIB",
                                como="Los mismos componentes de la parte b); barras en vez de sectores, X y M por separado y el PIB como total. No es la curva de FIGURA 2-1 (Calibre 746, p. 25): se toma solo su idea.",
                                busqueda=[746, 1052, 9910, 182])],
    ),
    escenarios=[
        Escenario("shock_consumo", "el consumo cae 10% (crisis de confianza)",
                  {"C": 585.0},
                  "contablemente el PIB cae exactamente en ΔC; en un modelo con "
                  "comportamiento (m04) la caída sería MAYOR por las rondas de gasto.",
                  cadena=["↓C", "ΔY = ΔC (identidad ex post)", "sin rondas ni multiplicador",
                          "solo contabilidad — el comportamiento llega en m03-m04"],
                  fuente=Fuente(1052, "78", 79, "Cada euro de PIB pertenece a una de estas categorías",
                                "un componente mayor o menor mueve el PIB uno a uno, por definición")),
        Escenario("impulso_fiscal", "el gasto público sube 20%",
                  {"G": 156.0},
                  "ΔY = ΔG = 26, uno a uno: la identidad no multiplica ni expulsa; "
                  "comparar con m04 (multiplicador) y m11 (expulsión).",
                  cadena=["↑G", "ΔY = ΔG uno a uno", "la identidad no multiplica ni expulsa"],
                  fuente=Fuente(1052, "78", 79, "Cada euro de PIB pertenece a una de estas categorías",
                                "un componente mayor o menor mueve el PIB uno a uno, por definición")),
        Escenario("shock_exportador", "las exportaciones caen 20% (menor demanda externa)",
                  {"X": 200.0},
                  "XN pasa de 0 a −50 y el PIB cae lo mismo, 50: la identidad no dice por qué "
                  "cayeron las exportaciones ni qué harán los demás componentes.",
                  cadena=["↓X", "↓XN", "ΔY = ΔX contable", "el comportamiento llega con m03-m04"],
                  fuente=Fuente(1052, "78", 79, "Cada euro de PIB pertenece a una de estas categorías",
                                "un componente mayor o menor mueve el PIB uno a uno, por definición")),
    ],
    verificaciones=[
        Verificacion("identidad exacta Y = C+I+G+X−M", _v_identidad),
        Verificacion("participaciones suman 100%", _v_participaciones),
        Verificacion("sin comportamiento no hay multiplicador (ΔY=ΔG)", _v_sin_multiplicador),
    ],
    notas="Identidad contable, no modelo causal: la diferencia identidad/comportamiento es la lección del nivel 1.",
)

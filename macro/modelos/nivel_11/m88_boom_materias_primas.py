"""simuladores/macro/modelos/nivel_11/m88_boom_materias_primas.py — boom de materias primas (nivel 11).

De Gregorio (2007): el auge es un choque de ingreso, ti = TI·M (p. 36), con M el peso del comercio en el PIB. La parte
que se gasta sube el gasto en transables y, por (9.25), p = φ(YN − G)/[(1 − φ)(YT + B)], el tipo de cambio real se
aprecia en la proporción en que crece YT + B (lo que hay de transables); la apreciación baja las exportaciones netas no
mineras en a1 por punto (Mendoza, 2019, (5)). Lo que se ahorra no aprecia y no hay que recortarlo si el precio revierte.

Procedencia: De Gregorio (2007) y Mendoza (2019), en la biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _efectos(p):
    ingreso = p["ti_shock"] * p["peso_export"] / 100      # ti = TI·M, % del PIB
    ahorrado = ingreso * p["ahorro"] / 100                # lo que va al fondo
    gastado = ingreso - ahorrado
    apreciacion = gastado / p["holandesa"]                # crecimiento de YT + B, %: lo que cae p en (9.25)
    dano_transables = apreciacion * p["exposicion_t"]     # a1·ΔTCR, % del PIB
    return dict(ingreso=ingreso, apreciacion=apreciacion, dano=dano_transables,
                ahorrado=ahorrado, gastado=gastado)


def _curvas(p):
    e = _efectos(p)
    cats = ["ingreso del\nboom (+)", "daño a transables\nno mineros (−)",
            "ahorrado\n(fondo)", "gastado\n(riesgo)"]
    vals = [e["ingreso"], -e["dano"], e["ahorrado"], e["gastado"]]
    cols = [config.VERDE, config.ROJO, config.AZUL, config.DORADO]
    return {"barras": (cats, vals, cols),
            "anotacion": (f"términos de intercambio {p['ti_shock']:+.0f}%, "
                          f"peso exportador {p['peso_export']:.0f}%\n"
                          f"ingreso {e['ingreso']:+.1f}% PIB · ahorro {p['ahorro']:.0f}%\n"
                          f"gastado {e['gastado']:.1f}: aprecia {e['apreciacion']:.1f}% (m46)")}


def _resultados(p):
    e = _efectos(p)
    return {"ingreso del boom (% PIB)": e["ingreso"],
            "apreciación real (m46)": e["apreciacion"],
            "daño a transables no mineros": e["dano"],
            "ahorrado en el fondo": e["ahorrado"],
            "gastado (procíclico)": e["gastado"],
            "por recortar si el precio revierte": e["gastado"]}


def _ecuaciones_calibradas(p):
    e = _efectos(p)
    return [f"ingreso $= {p['ti_shock']:+.0f}\\%\\times{p['peso_export']:.0f}\\% = {e['ingreso']:+.1f}$% PIB",
            f"ahorrado $= {p['ahorro']:.0f}\\%\\times ingreso = {e['ahorrado']:.1f}$; "
            f"gastado $= {e['gastado']:.1f}$",
            f"apreciación $= {e['gastado']:.1f}/{p['holandesa']:.2f} = {e['apreciacion']:.1f}\\%$; "
            f"$\\Delta XN = -{p['exposicion_t']:.2f}\\times{e['apreciacion']:.1f} = {-e['dano']:.2f}$"]


_P0 = {"ti_shock": 40.0, "peso_export": 25.0, "holandesa": 0.4, "exposicion_t": 0.1,
       "ahorro": 30.0}


def _v_ingreso_positivo():
    e = _efectos(_P0)
    return e["ingreso"] > 0, \
        (f"el auge es un choque de ingreso (+{e['ingreso']:.1f}% del PIB): al revés que el "
         "petróleo para un importador (m82)")


def _v_enfermedad_holandesa():
    e = _efectos(_P0)
    return e["dano"] > 0, \
        (f"la apreciación real quita {e['dano']:.2f} puntos del PIB a las otras exportaciones netas: "
         "el síndrome holandés (De Gregorio, p. 228)")


def _v_ahorrar_protege():
    riesgo_ahorra = _efectos(dict(_P0, ahorro=70.0))["gastado"]
    riesgo_gasta = _efectos(dict(_P0, ahorro=10.0))["gastado"]
    return riesgo_ahorra < riesgo_gasta, \
        (f"ahorrar 70% en vez de 10% baja lo que habrá que recortar de {riesgo_gasta:.1f} a "
         f"{riesgo_ahorra:.1f} (regla fiscal, m68)")


def _v_prociclicidad_peligrosa():
    e = _efectos(dict(_P0, ahorro=0.0))
    return abs(e["gastado"] - e["ingreso"]) < 1e-12 and e["dano"] > _efectos(_P0)["dano"], \
        (f"con ahorro 0 lo gastado es todo el ingreso ({e['gastado']:.1f}) y el daño sube a {e['dano']:.2f}: "
         "todo queda por recortar si el precio revierte (m89)")


MODELO = Modelo(
    id="m88", nivel=11,
    nombre="Boom de materias primas",
    xlabel="", ylabel="Efectos del boom (% PIB)",
    parametros=[
        Parametro("ti_shock", _P0["ti_shock"], 0, 80, 10, "Alza de términos de intercambio (%)",
                  grupo="shock", definicion="precio de exportación / importación (m105)", unidad="%"),
        Parametro("ahorro", _P0["ahorro"], 0, 100, 10, "Fracción ahorrada del boom (%)",
                  grupo="política", definicion="parte del ingreso que no se gasta (m68)",
                  unidad="%"),
        Parametro("peso_export", _P0["peso_export"], 10, 40, 5, "Peso del comercio M (% del PIB)",
                  grupo="estructura", definicion="importaciones sobre el PIB; con comercio equilibrado, también exportaciones", unidad="% del PIB"),
        Parametro("holandesa", _P0["holandesa"], 0.2, 0.8, 0.05, "Gasto en transables (parte del PIB)",
                  grupo="riesgos",
                  definicion="YT + B: lo que se gasta en transables; con más, el mismo gasto aprecia menos"),
        Parametro("exposicion_t", _P0["exposicion_t"], 0, 0.4, 0.02, "Respuesta de XN no mineras a1",
                  grupo="riesgos",
                  definicion="puntos del PIB que caen las otras exportaciones netas por punto de apreciación"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Un auge del cobre enriquece al país: ¿por qué puede terminar en un recorte?",
        variables=[
            ("ti = TI·M", "el choque de ingreso: positivo"),
            ("apreciación = gastado/(YT + B)", "lo que se gasta del auge aprecia el tipo de cambio real"),
            ("ΔXN = −a1·apreciación", "el daño a las otras exportaciones: el síndrome holandés"),
            ("ahorro", "la parte del auge que no se gasta: no aprecia ni habrá que recortarla"),
        ],
        derivacion=[
            "ti = \\widehat{TI}\\,M",
            ("p = \\frac{\\phi(Y_N-G)}{(1-\\phi)(Y_T+B)} \\Rightarrow \\hat p = -\\frac{\\Delta B}{Y_T+B} "
             "\\quad (9.25)"),
            "apreciación = -\\hat p = \\frac{gastado}{Y_T+B}, \\quad gastado = \\Delta B",
            "\\Delta XN = -a_1\\,apreciación \\quad (5)",
        ],
        contexto=("Para un país que exporta materias primas, un alza de los términos de intercambio es un "
         "choque de ingreso: compra más con lo mismo (De Gregorio). Trae dos riesgos. El primero "
         "es el «síndrome holandés»: la apreciación del tipo de cambio real quita competitividad a"
         " los otros sectores. El nombre viene de los años setenta, cuando Holanda y otros países "
         "europeos hallaron petróleo en el Mar del Norte; De Gregorio advierte que el problema "
         "está sobre todo en la transición, porque producir más con los mismos factores debería "
         "aumentar el bienestar. El segundo es la prociclicidad fiscal (m68): con una meta de "
         "déficit, la inversión pública aumenta en los auges y disminuye en las recesiones, y "
         "exacerba así las vacas gordas y las vacas flacas (Dancourt, 2016, para el Perú). La "
         "regla de balance estructural de Chile va al revés: mide los ingresos del cobre con un "
         "precio de largo plazo, y desde 2004, con el cobre excepcionalmente alto, el superávit "
         "efectivo fue mayor que el estructural. El modelo junta las dos piezas: lo que se gasta "
         "aprecia y habrá que recortarlo si el precio revierte (m89); lo que se ahorra, no."),
        autores=("De Gregorio (el ajuste por términos de intercambio, la ecuación (9.25), el síndrome "
         "holandés y la regla chilena), Mendoza (2019, las exportaciones netas) y Dancourt (2016, "
         "la regla fiscal procíclica)."),
        supuestos=[
            ("Todo lo que se gasta del auge se gasta en transables que vienen de fuera (ΔB) y, si el "
             "precio revierte, hay que recortarlo."),
            "Dotaciones fijas de transables y no transables, como en (9.25): no hay ajuste de oferta.",
            "Comercio equilibrado: M es también el peso de las exportaciones.",
            "Sin reinversión: el ingreso no financia capital ni otros sectores.",
        ],
        ecuaciones=[
            Ecuacion("ti = \\widehat{TI}\\times M",
                     "el choque de ingreso",
                     "el país compra más con lo mismo: el ingreso sube aunque no se produzca una tonelada "
                     "más.",
                     fuente=Fuente(182, "36", 57, "es el cambio porcentual en los",
                                   "ti = TI·M"), numero="s. n.",
                     relacion="literal",
                     notacion="con comercio equilibrado, M es también el peso de las exportaciones"),
            Ecuacion("p = \\frac{\\phi(Y_N-G)}{(1-\\phi)(Y_T+B)}",
                     "la apreciación real",
                     "gastar el auge en transables que vienen de fuera encarece lo que no se puede "
                     "importar: el tipo de cambio real se aprecia.",
                     fuente=Fuente(182, "250", 271, "precio relativo de los bienes no transables",
                                   "el precio relativo y sus determinantes"), numero="(9.25)",
                     relacion="literal",
                     notacion="p: precio de los transables en no transables; el gasto del auge es ΔB"),
            Ecuacion("apreciación = \\frac{gastado}{Y_T+B}",
                     "cuánto se aprecia",
                     "lo gastado del auge sobre lo que se gasta en transables; lo ahorrado no aprecia.",
                     fuente=Fuente(182, "250", 271, "precio relativo de los bienes no transables",
                                   "(9.25)"), numero="(9.25)",
                     relacion="algebra",
                     pasos="en (9.25) con YN y G dados, Δp/p = −Δ(YT + B)/(YT + B), y Δ(YT + B) es lo gastado"),
            Ecuacion("\\Delta XN = -a_1\\cdot apreciación",
                     "el daño a los no mineros",
                     "con el sol real más caro, las otras exportaciones venden menos: la enfermedad "
                     "holandesa.",
                     fuente=Fuente(1149, "5", 9, "competitiveness of the economy; and are inversely dependent on",
                                   "XN = a0 Y* + a1(E + P* − P) − m(1 − t)Y"), numero="(5)",
                     relacion="algebra",
                     pasos="derivada de (5) respecto del tipo de cambio real",
                     notacion="a1 → la exposición de los transables"),
        ],
        intuicion=("El auge no es el problema; lo es gastarlo como si fuera para siempre. En la base, un "
         "alza de 40 % en los términos de intercambio de un país cuyo comercio pesa 25 % del PIB "
         "deja 10 puntos del PIB de ingreso. Si se ahorra el 30 %, se gastan 7: el tipo de cambio "
         "real se aprecia 17.5 % y las otras exportaciones netas pierden 1.75 puntos del PIB. "
         "Ahorrar el 70 % baja lo gastado a 3 y el daño a 0.75. Lo ahorrado hace dos cosas a la "
         "vez: no aprecia y no habrá que recortarlo cuando el precio caiga."),
        equilibrio=("El auge se reparte entre lo ahorrado y lo gastado; lo gastado determina, por (9.25), la "
         "apreciación y, por (5), el daño a las otras exportaciones netas (comprobado)."),
        limitaciones=[
            ("Distinguir lo transitorio de lo permanente es difícil en tiempo real: el modelo no lo "
             "hace, lo decide el parámetro de ahorro."),
            "La apreciación es la de (9.25), con dotaciones fijas: con ajuste de oferta sería menor.",
            "Sin política cambiaria ni reinversión del ingreso (m45, m106).",
            "Calibración ilustrativa: no son datos del Perú ni de Chile.",
        ],
        evolucion=("Es la cara exportadora del choque externo (m82 es la importadora) y el preludio de m89, "
         "cuando el precio cae. Conecta con m68 (regla fiscal), m46 (tipo de cambio real) y m105 "
         "(términos de intercambio)."),
        fuentes=[Fuente(182, "228", 249, "impacta negativamente a otros sectores y puede tener costos elevados",
                        "el síndrome holandés"),
                 Fuente(1145, "5", 10, "Esta regla fiscal genera una inversión pública pro cíclica",
                        "gastar el auge y recortar en la caída")],
        graficos=[FuenteGrafica("deriva", Fuente(182, "36", 57, "es el cambio porcentual en los",
                                       "el ajuste por términos de intercambio"),
                                "ti",
                                ejes="concepto en abscisas; % del PIB en ordenadas",
                                como="Barras del ingreso del auge, del daño a otros transables ((9.25) y (5)) y de lo ahorrado y "
                                     "lo gastado, a partir del ajuste por términos de intercambio.",
                                busqueda=[182, 1145, 1159, 10175])],
    ),
    escenarios=[
        Escenario("superciclo", "alza de 60% con el mismo ahorro (30%)",
                  {"ti_shock": 60.0, "ahorro": 30.0},
                  ("15 puntos del PIB de ingreso, 4.5 ahorrados y 10.5 gastados: la apreciación llega a 26% "
                   "y quedan 10.5 puntos por recortar si el precio revierte."),
                  cadena=["TI +60%",
                          "ingreso de 15% del PIB",
                          "4.5 se ahorran (m68)",
                          "10.5 se gastan: apreciación de 26%",
                          "otras exportaciones netas −2.6"],
                  fuente=Fuente(182, "153", 174, "el superávit efectivo fue mayor que el estructural",
                                "ahorrar parte del auge (Chile desde 2004)")),
        Escenario("despilfarro", "gastar todo el auge (ahorro 0)",
                  {"ti_shock": 40.0, "ahorro": 0.0},
                  ("los 10 puntos se gastan: apreciación de 25%, daño de 2.5 y los 10 por recortar si el "
                   "precio revierte; es el gasto que aumenta en los auges y disminuye en las recesiones."),
                  cadena=["auge de 10% del PIB",
                          "ahorro cero",
                          "se gasta todo",
                          "apreciación de 25%: −2.5 en otras exportaciones netas",
                          "si el precio cae (m89), 10 puntos por recortar"],
                  fuente=Fuente(1145, "5", 10, "cíclica, es decir, que aumenta en los auges y disminuye en las recesiones",
                                "gastar el auge")),
        Escenario("fondo_soberano", "ahorro alto (70%), como la regla chilena de balance estructural",
                  {"ahorro": 70.0},
                  ("7 puntos ahorrados y 3 gastados: la apreciación baja a 7.5% y el daño a 0.75; si el "
                   "precio revierte solo hay 3 puntos por recortar."),
                  cadena=["auge de 10% del PIB",
                          "la regla ahorra lo que pasa del precio de largo plazo",
                          "7 ahorrados, 3 gastados",
                          "apreciación de 7.5%",
                          "menos que recortar en la caída (m89)"],
                  fuente=Fuente(182, "153", 174, "el superávit efectivo fue mayor que el estructural",
                                "ahorrar casi todo el auge")),
        Escenario("enfermedad_severa", "otras exportaciones netas muy sensibles (a1 = 0.3) y menos gasto en transables (0.3)",
                  {"exposicion_t": 0.3, "holandesa": 0.3},
                  ("lo gastado es el mismo (7 puntos), pero aprecia 23% y quita 7.0 puntos a las otras "
                   "exportaciones netas: tanto como se gastó."),
                  cadena=["se gastan 7% del PIB",
                          "poca base de transables: apreciación de 23%",
                          "a1 = 0.3: XN muy sensible",
                          "otras exportaciones netas −7.0",
                          "síndrome holandés (m46)"],
                  fuente=Fuente(182, "228", 249, "impacta negativamente a otros sectores y puede tener costos elevados",
                                "el síndrome holandés")),
    ],
    verificaciones=[
        Verificacion("el boom es un shock de ingreso positivo", _v_ingreso_positivo),
        Verificacion("enfermedad holandesa: daña transables no mineros", _v_enfermedad_holandesa),
        Verificacion("ahorrar el transitorio protege de la reversión", _v_ahorrar_protege),
        Verificacion("gastar todo maximiza la exposición (prociclicidad)", _v_prociclicidad_peligrosa),
    ],
    notas="Lo que se gasta del auge aprecia y habrá que recortarlo; lo que se ahorra, no.",
)

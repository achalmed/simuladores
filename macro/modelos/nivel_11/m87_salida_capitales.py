"""simuladores/macro/modelos/nivel_11/m87_salida_capitales.py — salida de capitales de un emergente (nivel 11).

La entrada neta de capitales de Dancourt y Mendoza (2016, (9)): FK = α18·(n·i − i* − Ee + E). Los términos internos
(n·i + E) son lo que atrae (`fundamentos`); los externos y de expectativas (−i* − Ee), lo que empuja (`apetito_global`).
Con la balanza de pagos (7), ΔRIN = BC + FK, la balanza comercial tiene que cubrir lo que no cubran las reservas.

Procedencia: Dancourt y Mendoza (2016), en la biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _flujo(p):
    pull = p["fundamentos"]                                # fundamentos locales
    push = p["apetito_global"]                             # apetito global de riesgo
    cf = pull + push
    # el ajuste que fuerza si CF se vuelve negativo (m75):
    ajuste = -cf if cf < 0 else 0.0
    # las reservas amortiguan: cubren hasta `reservas` del ajuste
    ajuste_sin_reservas = ajuste
    ajuste_con_reservas = max(0.0, ajuste - p["reservas"])
    return dict(pull=pull, push=push, cf=cf, ajuste=ajuste,
                ajuste_con_reservas=ajuste_con_reservas)


def _curvas(p):
    f = _flujo(p)
    cats = ["pull\n(fundamentos)", "push\n(apetito global)", "flujo neto\n$CF$",
            "ajuste sin\nreservas", "ajuste con\nreservas"]
    vals = [f["pull"], f["push"], f["cf"], -f["ajuste"], -f["ajuste_con_reservas"]]
    cols = [config.VERDE, config.DORADO, config.AZUL2, config.ROJO, config.AZUL]
    return {"barras": (cats, vals, cols),
            "anotacion": (f"apetito global {p['apetito_global']:+.0f} "
                          f"({'risk-on' if p['apetito_global'] > 0 else 'risk-OFF'})\n"
                          f"flujo neto: {f['cf']:+.0f} "
                          f"({'entra' if f['cf'] > 0 else 'HUYE'})\n"
                          f"las reservas ({p['reservas']:.0f}) cortan el ajuste de "
                          f"{f['ajuste']:.0f} a {f['ajuste_con_reservas']:.0f}")}


def _resultados(p):
    f = _flujo(p)
    return {"pull (fundamentos locales)": f["pull"],
            "push (apetito global)": f["push"],
            "flujo de capital neto CF": f["cf"],
            "ajuste forzado sin reservas": f["ajuste"],
            "ajuste con reservas (m50)": f["ajuste_con_reservas"],
            "amortiguación de las reservas": f["ajuste"] - f["ajuste_con_reservas"]}


def _ecuaciones_calibradas(p):
    f = _flujo(p)
    return [f"$CF = pull + push = {f['pull']:.0f} + ({f['push']:.0f}) = {f['cf']:.0f}$",
            f"ajuste $= \\max(0, {-f['cf']:.0f} - {p['reservas']:.0f}) = {f['ajuste_con_reservas']:.0f}$"]


_P0 = {"fundamentos": 15.0, "apetito_global": -35.0, "reservas": 20.0}


def _v_push_domina():
    f = _flujo(_P0)
    return f["cf"] < 0 and _P0["fundamentos"] > 0, \
        (f"con fundamentos SANOS ({_P0['fundamentos']:+.0f}) el capital HUYE igual (CF {f['cf']:+.0f}) "
         "porque lo externo domina: el freno súbito (m75)")


def _v_reservas_amortiguan():
    f = _flujo(_P0)
    return f["ajuste_con_reservas"] < f["ajuste"], \
        (f"las reservas cortan el ajuste ({f['ajuste']:.0f}→{f['ajuste_con_reservas']:.0f}): "
         "pagan la salida hasta agotarse (m50)")


def _v_risk_on_no_ajuste():
    f = _flujo(dict(_P0, apetito_global=20.0))
    return f["ajuste"] == 0, \
        (f"con apetito global de +20 el capital entra (CF = {f['cf']:+.0f}) y no hay ajuste")


def _v_fundamentos_no_bastan():
    f_bueno = _flujo(dict(_P0, fundamentos=25.0))
    f_malo = _flujo(dict(_P0, fundamentos=5.0))
    return f_bueno["cf"] < 0 and f_malo["cf"] < 0, \
        (f"con un push de {_P0['apetito_global']:.0f} el capital sale con fundamentos de +25 (CF {f_bueno['cf']:+.0f}) "
         f"y de +5 (CF {f_malo['cf']:+.0f})")


MODELO = Modelo(
    id="m87", nivel=11,
    nombre="Salida de capitales de un emergente",
    xlabel="", ylabel="Flujos de capital (u.m.)",
    parametros=[
        Parametro("apetito_global", _P0["apetito_global"], -50, 30, 5, "Apetito global de riesgo (push)",
                  grupo="global", definicion="−α18·(i* + Ee), en nivel: lo que el emergente no controla; negativo, el capital sale",
                  unidad="u.m."),
        Parametro("fundamentos", _P0["fundamentos"], -10, 30, 5, "Fundamentos locales (pull)",
                  grupo="local", definicion="α18·(n·i + E), en nivel: la tasa local y el tipo de cambio", unidad="u.m."),
        Parametro("reservas", _P0["reservas"], 0, 60, 5, "Reservas disponibles (m50)",
                  grupo="defensa", definicion="el colchón que amortigua el ajuste", unidad="u.m."),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué el capital huye de un emergente con buenos fundamentos, y qué lo protege?",
        variables=[
            ("pull = α18·(n·i + E)", "lo interno: lo que el país controla (fundamentos)"),
            ("push = −α18·(i* + Ee)", "lo externo y lo esperado: lo que no controla (apetito global)"),
            ("reservas", "el colchón: pagan la salida hasta agotarse"),
        ],
        derivacion=[
            "FK = \\alpha_{18}(n\\,i - i^* - E^e + E) \\quad (9)",
            "CF = pull + push, \\quad pull = \\alpha_{18}(n\\,i + E), \\quad push = -\\alpha_{18}(i^* + E^e)",
            "\\Delta RIN = BC + CF \\geq -reservas \\Rightarrow BC \\geq -CF - reservas \\quad (7)",
            "ajuste = \\max(0,\\,-CF - reservas)",
        ],
        contexto=("La entrada neta de capitales de Dancourt y Mendoza (2016) depende de dos grupos de "
         "términos: los internos, la tasa local y el tipo de cambio, y los externos y de "
         "expectativas, la tasa de fuera y el tipo de cambio esperado. Los primeros atraen (el "
         "«pull»); los segundos empujan (el «push»). En la obra, la sensibilidad a la tasa externa"
         " es mucho mayor que a la local: por eso el capital puede salir aunque dentro nada haya "
         "cambiado. Krugman, Obstfeld y Melitz llaman «sudden stop» a esa interrupción repentina "
         "de los préstamos exteriores. Para el Perú, Dancourt (2016) la trata como un choque de "
         "demanda negativo y también de oferta, por el alza del tipo de cambio, y señala que en 6 "
         "de las 7 grandes recesiones de los últimos 60 años el banco central se quedó sin "
         "reservas; la excepción fue 2008-2009, porque había acumulado dólares en las vacas "
         "gordas. El modelo pone esa cuenta: lo que no cubran las reservas lo tiene que ganar la "
         "balanza comercial."),
        autores=("Dancourt y Mendoza (2016), la balanza de pagos y la entrada de capitales; Dancourt "
         "(2016), la experiencia peruana; Krugman, Obstfeld y Melitz, el «sudden stop»."),
        supuestos=[
            "CF lineal, como (9): no hay umbrales de pánico (m74).",
            "Las reservas cubren uno a uno hasta agotarse: usarlas no acelera la salida.",
            "Sin balances en dólares: lo que la devaluación hace a los deudores es m84.",
        ],
        ecuaciones=[
            Ecuacion("FK = \\alpha_{18}\\,(n\\,i - i^* - E^e + E)",
                     "la entrada neta de capitales",
                     "entra capital si la tasa de casa, ajustada por la depreciación esperada, gana a la "
                     "de fuera.",
                     fuente=Fuente(1159, "10", 15, "Respecto a la balanza de capitales, enfocamos nuestra atención en la entrada neta de",
                                   "FK = α18(ni − i* − Ee + E)"), numero="(9)",
                     relacion="literal"),
            Ecuacion("CF = pull + push",
                     "las dos fuerzas",
                     "lo que el país ofrece y lo que el mundo quita: con un push muy negativo el capital "
                     "sale aunque los fundamentos sean buenos.",
                     fuente=Fuente(1159, "10", 15, "Respecto a la balanza de capitales, enfocamos nuestra atención en la entrada neta de",
                                   "FK = α18(ni − i* − Ee + E)"), numero="(9)",
                     relacion="algebra",
                     pasos="se agrupa (9): pull = α18·(n·i + E), lo interno; push = −α18·(i* + Ee), lo externo y "
                           "lo esperado",
                     notacion="FK → CF"),
            Ecuacion("ajuste = \\max(0,\\, -CF - reservas)",
                     "el colchón",
                     "las reservas pagan la salida hasta agotarse; el resto lo tiene que ganar la balanza "
                     "comercial.",
                     fuente=Fuente(1159, "9", 14, "saldo de la balanza de pagos es igual al cambio en las reservas de divisas",
                                   "ΔRIN = BC + FK"), numero="(7)",
                     relacion="algebra",
                     pasos="en (7), con ΔRIN ≥ −reservas, BC ≥ −CF − reservas; si el lado derecho es negativo no "
                           "hace falta ajuste",
                     notacion="FK → CF"),
        ],
        intuicion=("La salida de capitales enseña que hacer bien las cosas no basta: en la base los "
         "fundamentos suman +15 y el capital sale igual, porque lo externo suma −35. Lo que el "
         "país decide es con cuánto colchón lo espera. Con 20 de reservas la salida de 20 no "
         "obliga a ningún ajuste; si el pánico llega a −50, faltan 15 y la balanza comercial tiene"
         " que ganarlos. Las reservas no cambian el flujo: cambian quién lo paga."),
        equilibrio=("El flujo es la suma de pull y push. Si es negativo, las reservas lo pagan hasta agotarse"
         " y el resto es el ajuste de la balanza comercial (comprobado)."),
        limitaciones=[
            ("Usar reservas puede señalar debilidad y acelerar la salida (segunda generación, m74): "
             "aquí no ocurre."),
            "Push exógeno: no hay contagio entre países (m80).",
            "Sin distinción por tipo de flujo: la inversión directa y la de cartera cuentan igual (m75).",
            "Calibración ilustrativa en unidades monetarias: no son datos.",
        ],
        evolucion=("Es el sudden stop (m75) con gatillo externo (m86), y la razón de las reservas (m50). "
         "Conecta con m84 (la devaluación) y m85 (la inflación importada). La versión peruana, la "
         "FED y los flujos hacia el Perú, es m111."),
        fuentes=[Fuente(1145, "11", 16, "una salida de capitales constituyen un choque de demanda negativo y también un choque de",
                        "qué produce la salida de capitales en el Perú"),
                 Fuente(200, "521", 553, "como una interrupción repentina («sudden stop») de los préstamos exteriores",
                        "el freno súbito")],
        graficos=[FuenteGrafica("deriva", Fuente(1159, "9", 14, "saldo de la balanza de pagos es igual al cambio en las reservas de divisas",
                                       "ΔRIN = BC + FK"),
                                "(7)",
                                ejes="concepto en abscisas; flujo en ordenadas",
                                como="Barras de los componentes del flujo (9), de su suma y del ajuste con y sin "
                                     "reservas (7).",
                                busqueda=[1159, 1145, 200, 182])],
        referencias=[],
    ),
    escenarios=[
        Escenario("risk_off", "pánico global más hondo (−50) con fundamentos sanos",
                  {"apetito_global": -50.0, "fundamentos": 15.0},
                  ("el flujo pasa de −20 a −35 con los mismos fundamentos (+15): las reservas de 20 ya no "
                   "bastan y quedan 15 de ajuste."),
                  cadena=["apetito global de −35 a −50",
                          "fundamentos iguales (+15)",
                          "CF = −35",
                          "reservas de 20: se agotan",
                          "ajuste de 15 en la balanza comercial"],
                  fuente=Fuente(1159, "10", 15, "externa es mucho mayor que a la tasa de interés local",
                                "lo externo pesa más que lo interno")),
        Escenario("con_reservas", "el mismo pánico (−50) con reservas de 30",
                  {"apetito_global": -50.0, "reservas": 30.0},
                  ("las reservas cortan el ajuste de 35 a 5: la política que amortigua el choque requiere "
                   "grandes reservas de divisas en el banco central (m50)."),
                  cadena=["misma salida: CF = −35",
                          "reservas de 30 (m50)",
                          "pagan 30 de los 35",
                          "ajuste de 5",
                          "menos que los 15 con reservas de 20"],
                  fuente=Fuente(1145, "12", 17, "La aplicación de estas políticas keynesianas requiere grandes reservas de divisas en el",
                                "las reservas permiten amortiguar")),
        Escenario("risk_on", "euforia global: apetito +20",
                  {"apetito_global": 20.0},
                  ("el capital entra (CF = +35) y no hay ajuste: es la otra cara del mismo término externo, "
                   "que nadie decide dentro."),
                  cadena=["apetito global +20",
                          "push positivo",
                          "CF = +35: entra capital",
                          "ajuste cero",
                          "las reservas no se usan"],
                  fuente=Fuente(1145, "5", 10, "El otro choque externo que ha causado este enfriamiento",
                                "el crédito en dólares y los factores externos")),
        Escenario("sin_colchon", "salida fuerte (−45) con reservas de 5",
                  {"apetito_global": -45.0, "reservas": 5.0},
                  ("de los 30 que salen, las reservas pagan 5 y quedan 25 de ajuste: es lo que pasó, según "
                   "Dancourt (2016), en 6 de las 7 grandes recesiones, cuando el banco central se quedó sin "
                   "divisas."),
                  cadena=["apetito global −45",
                          "CF = −30",
                          "reservas de 5: se agotan",
                          "ajuste de 25",
                          "la balanza comercial tiene que ganarlo (m84)"],
                  fuente=Fuente(1145, "11", 16, "quedó sin reservas de divisas",
                                "sin reservas en 6 de 7 recesiones")),
    ],
    verificaciones=[
        Verificacion("el push domina: huye con fundamentos sanos", _v_push_domina),
        Verificacion("las reservas amortiguan el ajuste (m50)", _v_reservas_amortiguan),
        Verificacion("risk-on: el capital entra (no hay ajuste)", _v_risk_on_no_ajuste),
        Verificacion("los fundamentos no bastan contra el choque externo", _v_fundamentos_no_bastan),
    ],
    notas="Hacer bien las cosas no basta: lo externo puede dominar. Las reservas deciden quién paga la salida.",
)

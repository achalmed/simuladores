"""simuladores/macro/modelos/nivel_10/m77_crisis_balanza_pagos.py — crisis de balanza de pagos (nivel 10).

La versión "cuentas nacionales" de la crisis: un déficit corriente crónico
financiado por reservas menguantes (paridad fija) tiene fecha de caducidad.
Cada período:  RIN_{t+1} = RIN_t + CC_t + CF_t
Con CC < 0 crónico y un financiamiento que se seca, CF_t = CF0 − s·t, las reservas
caen hasta un piso RIN_min (el límite inferior de Feraboli, 50, p. 34). Al
tocarlo, la paridad se abandona y las reservas dejan de caer. El modelo lleva en
el tiempo la identidad de m43, sin el ataque anticipado de m74.
Procedencia: la identidad, de Calibre 746 (p. 282); la senda de reservas, de De Gregorio (182, p. 569) y Krugman y
Obstfeld (200, p. 514); calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _sendas(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    t = np.arange(T + 1)
    # CC crónica negativa, dada
    cc = p["cc0"] * np.ones(T + 1)
    cf = p["cf0"] - p["seca"] * t                       # el financiamiento se seca
    RIN = np.empty(T + 1)
    RIN[0] = p["RIN0"]
    t_crisis = None
    for k in range(T):
        RIN[k + 1] = RIN[k] + cc[k] + cf[k]
        if RIN[k + 1] <= p["RIN_min"] and t_crisis is None:
            t_crisis = k + 1
            RIN[k + 1] = p["RIN_min"]
        elif t_crisis is not None:
            RIN[k + 1] = p["RIN_min"]                    # tras devaluar, se estabiliza
    return t, RIN, cc, cf, t_crisis


def _curvas(p):
    t, RIN, cc, cf, t_crisis = _sendas(p)
    return {"lineas": {"reservas $RIN_t$": (t, RIN, config.AZUL2),
                       "piso de reservas $RIN_{min}$": (t, np.full(len(t), p["RIN_min"]), config.ROJO)},
            "puntos": ([(t_crisis, p["RIN_min"], f"CRISIS: devaluación en $t={t_crisis}$")]
                       if t_crisis else []),
            "anotacion": (f"CC crónica = {p['cc0']:+.0f} por período\n"
                          f"financiamiento se seca: CF cae {p['seca']:.0f}/período\n"
                          + (f"la paridad cae al tocar el piso (t={t_crisis})"
                             if t_crisis else "las reservas aguantan el horizonte"))}


def _resultados(p):
    t, RIN, cc, cf, t_crisis = _sendas(p)
    return {"reservas iniciales RIN0": p["RIN0"],
            "cuenta corriente crónica CC": p["cc0"],
            "períodos con la paridad en pie (de los simulados)": float(t_crisis if t_crisis else t[-1]),
            "¿cae la paridad en el horizonte? (1 = sí)": 1.0 if t_crisis else 0.0,
            "reservas en el horizonte": float(RIN[-1]),
            "financiamiento inicial CF0": p["cf0"],
            "sangría neta período 0 (CC+CF)": p["cc0"] + p["cf0"]}


def _ecuaciones_calibradas(p):
    return [f"$RIN_{{t+1}} = RIN_t + CC + CF_t$",
            f"$CC = {p['cc0']:+.0f}$ (crónica), $CF_t = {p['cf0']:.0f} - {p['seca']:.0f}\\,t$"]


_P0 = {"RIN0": 100.0, "cc0": -8.0, "cf0": 6.0, "seca": 2.0, "RIN_min": 20.0, "T": 15.0}


def _v_identidad_reservas():
    t, RIN, cc, cf, t_crisis = _sendas(dict(_P0, RIN_min=-1e9))  # sin piso: identidad pura
    res = np.max(np.abs(RIN[1:] - (RIN[:-1] + cc[:-1] + cf[:-1])))
    return res < 1e-9, f"RIN_t+1 = RIN_t + CC + CF exacto (identidad de m43 en el tiempo, residuo {res:.1e})"


def _v_crisis_al_piso():
    t, RIN, cc, cf, t_crisis = _sendas(_P0)
    return t_crisis is not None and t_crisis > 0, \
        (f"las reservas tocan el piso en t={t_crisis}: la paridad no aguanta un déficit "
         "corriente crónico con financiamiento que se seca — la crisis tiene fecha")


def _v_sobrevaluacion_causa():
    t1 = _sendas(_P0)[4]
    t2 = _sendas(dict(_P0, cc0=-2.0))[4]              # RER menos sobrevaluado
    ok = (t2 is None) or (t2 > t1)
    return ok, (f"reducir el déficit corriente (CC de −8 a −2, m46) posterga la crisis de t={t1} a "
                f"{'nunca' if t2 is None else 't=' + str(t2)}: el financiamiento se sigue secando")


def _v_financiamiento_retrasa():
    t1 = _sendas(_P0)[4]
    t2 = _sendas(dict(_P0, cf0=10.0))[4]
    ok = (t2 is None) or (t2 > t1)
    return ok, (f"más financiamiento inicial retrasa la crisis (de t={t1} a "
                f"{'nunca' if t2 is None else t2}): el capital compra tiempo, no soluciona el déficit")


def _v_fecha_cerrada():
    """La fecha de la crisis contra la suma cerrada RIN0 + t·(CC + CF0) − seca·t(t−1)/2, sin recursión; y sin valor centinela."""
    malos = []
    for cc0 in (-12.0, -8.0, -2.0):
        for cf0 in (0.0, 6.0, 10.0):
            for RIN0 in (60.0, 100.0, 200.0):
                p = dict(_P0, cc0=cc0, cf0=cf0, RIN0=RIN0)
                t = np.arange(1, int(p["T"]) + 1)
                rin = RIN0 + t * (cc0 + cf0) - p["seca"] * t * (t - 1) / 2
                toca = t[rin <= p["RIN_min"]]
                r = _resultados(p)
                esperado = float(toca[0]) if len(toca) else p["T"]
                if r["períodos con la paridad en pie (de los simulados)"] != esperado \
                        or r["¿cae la paridad en el horizonte? (1 = sí)"] != float(len(toca) > 0):
                    malos.append((cc0, cf0, RIN0))
    return not malos, ("en 27 combinaciones la paridad cae en el período que da la suma cerrada, y si no cae se cuenta el "
                       "horizonte simulado" if not malos else f"no coincide en {malos[:3]}")


MODELO = Modelo(
    id="m77", nivel=10,
    nombre="Crisis de balanza de pagos",
    xlabel="Período $t$", ylabel="Reservas internacionales",
    parametros=[
        Parametro("cc0", _P0["cc0"], -15, 0, 1, "Cuenta corriente crónica CC", grupo="causa",
                  definicion="saldo corriente de cada período, dado (m46 lo liga al tipo de cambio real)", unidad="u.m."),
        Parametro("cf0", _P0["cf0"], 0, 15, 1, "Financiamiento inicial CF0", grupo="síntoma", unidad="u.m.",
                  definicion="entrada de capital en el período 0"),
        Parametro("seca", _P0["seca"], 0, 5, 0.5, "Velocidad a la que se seca CF", grupo="síntoma",
                  unidad="u.m. por período",
                  definicion="cuánto baja la entrada de capital cada período; bajo cero es salida"),
        Parametro("RIN0", _P0["RIN0"], 40, 200, 10, "Reservas iniciales RIN0", grupo="colchón", unidad="u.m.",
                  definicion="reservas internacionales en el período 0"),
        Parametro("RIN_min", _P0["RIN_min"], 5, 50, 5, "Piso de reservas RIN_min", grupo="colchón", unidad="u.m.",
                  definicion="reservas con que se abandona la paridad"),
        Parametro("T", _P0["T"], 8, 25, 1, "Períodos simulados", grupo="experimento", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto dura una paridad con déficit corriente y un financiamiento que se seca?",
        variables=[("RIN_t", "reservas — el combustible finito de la paridad (m50)"),
                   ("CC", "el déficit corriente de cada período, dado"),
                   ("CF_t = CF_0 − s·t", "el financiamiento, que se seca s por período"),
                   ("RIN_min", "el piso — donde la defensa se rinde")],
        derivacion=["RIN_{t+1} = RIN_t + CC_t + CF_t \\;\\;(m43\\;en\\;el\\;tiempo)",
                    "RIN_T = RIN_0 + \\sum_{t<T}(CC + CF_t), \\quad CF_t = CF_0 - s\\,t",
                    "RIN_T = RIN_0 + T\\,(CC + CF_0) - s\\,\\frac{T(T-1)}{2}",
                    "crisis:\\; primer\\;T\\;con\\; RIN_T \\leq RIN_{min}"],
        contexto=("La crisis de balanza de pagos es el abandono de una paridad "
                  "fija cuyas reservas se acaban. La identidad de reservas (m43) "
                  "las hace caer período a período mientras el déficit corriente "
                  "supera al financiamiento que entra; con una entrada que se "
                  "seca, la caída se acelera y el piso tiene fecha. La causa de "
                  "fondo del déficit (un tipo de cambio real sobrevaluado, m46) y "
                  "el ajuste posterior (m75) están en otros modelos. Krugman y "
                  "Obstfeld (200, p. 514) dan el resultado: con cambio fijo y "
                  "reservas que caen de forma continua, la paridad acaba "
                  "abandonándose."),
        autores=("Krugman y Obstfeld y De Gregorio, los manuales que traen la senda de reservas; la versión "
                 "con ataque especulativo es Krugman (1979, m74)."),
        supuestos=[
            "Paridad fija defendida con reservas (m50): con flotación no hay reservas que defender (m45).",
            "CC constante y dada, y entrada de capital que baja lo mismo cada período.",
            "La paridad se abandona al tocar el piso y las reservas se quedan ahí: sin ataque especulativo anticipado (esa es la capa de m74).",
        ],
        ecuaciones=[
            Ecuacion("RIN_{t+1} = RIN_t + CC + CF_t", "la sangría de reservas",
                     "cada período de déficit no financiado se paga con reservas: la identidad de "
                     "m43 convertida en cuenta regresiva (verificada exacta).",
                     fuente=Fuente(746, "282", 310, "El aumento de las reservas oficiales se llama también superávit general de la balanza de",
                                   "aumento de reservas = cuenta corriente + entradas netas de capital"), numero="(2)",
                     relacion="literal",
                     notacion="reservas oficiales → RIN; superávit de la cuenta corriente → CC; entradas netas de "
                              "capital → CF"),
            Ecuacion("RIN_T = RIN_0 + \\sum_{t<T}(CC + CF_t)",
                     "la cuenta regresiva",
                     "la suma de los déficits no financiados se come el colchón; al tocar el piso, la "
                     "defensa se abandona.",
                     fuente=Fuente(746, "282", 310, "El aumento de las reservas oficiales se llama también superávit general de la balanza de",
                                   "aumento de reservas = cuenta corriente + entradas netas de capital"), numero="(2)",
                     relacion="algebra",
                     pasos="se suma (2) período a período desde RIN0; el piso es el «límite inferior a las "
                           "reservas» de Feraboli (2004, p. 34)"),
        ],
        intuicion=("Las reservas son un síntoma, no la enfermedad: acumularlas "
                   "para defender una paridad con déficit compra tiempo (de 9 a 12 "
                   "períodos con 60 más de reservas), y reducir el déficit también "
                   "(de 9 a 12 con CC = −2); lo que evita la crisis en el horizonte "
                   "es que el financiamiento deje de secarse tan rápido."),
        equilibrio=("Trayectoria determinista de reservas hasta el piso "
                    "(verificada como identidad de m43); al tocarlo, la paridad se "
                    "abandona. El ajuste de la cuenta corriente que sigue es m75."),
        limitaciones=[
            "Sin ataque especulativo: m74 muestra que el colapso ANTICIPA al agotamiento — este modelo da la cota lenta.",
            "CC exógena: el vínculo RER→CC (m46) es la pieza causal que aquí se resume en un número.",
            "Sin balances en dólares: si la deuda es en dólares, la devaluación quiebra a los deudores (m71; De Gregorio, 182, p. 573).",
        ],
        evolucion=("Lleva la identidad de m43 en el tiempo; m74 añade el ataque "
                   "que la adelanta, m75 el ajuste que sigue y m110 el choque "
                   "externo en el Perú."),
        fuentes=[Fuente(200, "514", 546, "las reservas exteriores disminuirán de forma continua",
                        "la sangría de reservas con cambio fijo"),
                 Fuente(182, "568", 589, "es más simple pensar en situaciones donde se abandona un régimen de",
                        "la crisis como abandono de la paridad")],
        graficos=[FuenteGrafica("reproduce", Fuente(182, "569", 590, "Crisis cambiaria",
                                       "el panel inferior: R* que cae hasta agotarse"),
                                "Figura 20.15",
                                ejes="tiempo en abscisas; reservas en ordenadas",
                                como="La senda decreciente de las reservas hasta el piso; sin el salto por ataque "
                                     "especulativo.")],
    ),
    escenarios=[
        Escenario("muerte_anunciada", "CC crónica −10 con financiamiento que se seca",
                  {"cc0": -10.0, "seca": 2.0},
                  "las reservas tocan el piso en 8 períodos (9 en la base): la paridad "
                  "cae en fecha calculable.",
                  cadena=["más déficit corriente", "más reservas por período",
                          "el capital financia… hasta que se seca", "reservas al piso",
                          "se abandona la paridad", "ajuste de la cuenta corriente (m75)"],
                  fuente=Fuente(200, "515", 547, "por lo que las reservas caerán a lo largo del",
                                "caída continua hasta abandonar la paridad")),
        Escenario("corregir_el_rer", "ajuste del RER: CC de −8 a −2 (m46) y capital que se seca despacio",
                  {"cc0": -2.0, "seca": 0.5},
                  "las reservas aguantan los 15 períodos y terminan en 107.5. Con solo CC = −2 y el "
                  "capital secándose al ritmo de la base, la crisis llega en el período 12.",
                  cadena=["tipo de cambio real más alto (m46)", "la CC mejora",
                          "el financiamiento baja despacio", "la entrada cubre el déficit varios períodos",
                          "las reservas no tocan el piso en el horizonte"],
                  fuente=Fuente(182, "553", 574, "se puede demostrar que para que domine el efecto expansivo",
                                "con Marshall-Lerner, el tipo de cambio mayor mejora el saldo")),
        Escenario("colchon_de_reservas", "más reservas iniciales (RIN0=160)",
                  {"RIN0": 160.0},
                  "la crisis se posterga del período 9 al 12 pero llega igual: acumular reservas sin "
                  "reducir el déficit solo compra tiempo.",
                  cadena=["más reservas", "más tiempo de defensa",
                          "pero la CC sigue drenando", "el piso llega igual, más tarde",
                          "las reservas compran tiempo"],
                  fuente=Fuente(79, "8", 8, "Depende de la cantidad de reservas",
                                "más reservas, más tarde")),
    ],
    verificaciones=[
        Verificacion("identidad de reservas exacta (m43 en el tiempo)", _v_identidad_reservas),
        Verificacion("las reservas tocan el piso: la crisis tiene fecha", _v_crisis_al_piso),
        Verificacion("reducir el déficit corriente posterga la crisis", _v_sobrevaluacion_causa),
        Verificacion("más financiamiento retrasa pero no cura", _v_financiamiento_retrasa),
        Verificacion("la fecha de la crisis es la de la suma cerrada", _v_fecha_cerrada),
    ],
    notas="Las reservas son el síntoma; el déficit que no se financia, la enfermedad.",
)

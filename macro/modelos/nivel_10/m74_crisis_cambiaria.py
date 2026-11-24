"""simuladores/macro/modelos/nivel_10/m74_crisis_cambiaria.py — crisis cambiaria: el ataque especulativo (nivel 10).

El reloj del trilema (m50) con EXPECTATIVAS: el ataque especulativo no
espera a que se agoten las reservas — llega antes.
Primera generación (Krugman, 1979, por Flood y Garber, 1984): con fuga constante f, las reservas
durarían T = RIN/f; pero los especuladores atacan cuando el tipo sombra
(el que habría con flotación) alcanza la paridad — en  T_ataque = T − h,
donde h = b/a, los coeficientes de la demanda de dinero M/P = a − b·i (Flood y Garber, 1984; [37] de Feraboli):
al colapsar sube la tasa, cae la demanda de dinero y el público cambia de golpe m·b/a por reservas.
La segunda generación (equilibrios múltiples) se comenta en la ficha y no se simula.

Procedencia: Feraboli (Calibre 50), Krugman y Obstfeld (200) y las notas del modelo de Krugman (79), en la biblioteca;
calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _sendas(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    t = np.arange(T + 1)
    reservas = np.maximum(0.0, p["RIN"] - p["fuga"] * t)
    t_agota = p["RIN"] / p["fuga"]                   # el rango de la fuga empieza en 5
    t_ataque = max(0.0, t_agota - p["h"])            # el ataque anticipa por h
    return t, reservas, t_agota, t_ataque


def _reservas_en(p, t):
    """R = R0 − m·t (el primer paso de [38] de Feraboli), la recta misma: el ataque puede caer después del último período dibujado."""
    return max(0.0, p["RIN"] - p["fuga"] * t)


def _curvas(p):
    t, reservas, t_agota, t_ataque = _sendas(p)
    ra, dentro = _reservas_en(p, t_ataque), t_ataque <= t[-1]
    antes, despues = t[t < t_ataque], t[t > t_ataque]
    if dentro:                                        # el salto vertical, en su momento exacto
        x = np.concatenate([antes, [t_ataque, t_ataque], despues])
        y = np.concatenate([p["RIN"] - p["fuga"] * antes, [ra, 0.0], np.zeros(len(despues))])
    else:
        x, y = t, reservas
    return {"lineas": {"reservas observadas (con ataque)": (x, y, config.AZUL2),
                       "reservas sin ataque (agotamiento lento)": (t, reservas, config.GRIS)},
            "puntos": [(t_ataque, ra, f"ATAQUE en $t={t_ataque:.1f}$")] if dentro else [],
            "anotacion": (f"agotamiento natural: $T = RIN/fuga = {t_agota:.1f}$\n"
                          f"ataque especulativo: $T - h = {t_ataque:.1f}$\n"
                          "el colapso ADELANTA: nadie espera al último dólar")}


def _resultados(p):
    t, reservas, t_agota, t_ataque = _sendas(p)
    return {"agotamiento natural T = RIN/fuga": t_agota,
            "momento del ataque (T − h)": t_ataque,
            "anticipación del ataque h = b/a": p["h"],
            "reservas en el ataque": _reservas_en(p, t_ataque),
            "reservas perdidas de golpe": _reservas_en(p, t_ataque)}


def _ecuaciones_calibradas(p):
    t_agota = p["RIN"] / p["fuga"]
    return [f"$T = {p['RIN']:.0f}/{p['fuga']:.0f} = {t_agota:.1f}$ (agotamiento lento)",
            f"$T_{{ataque}} = {t_agota:.1f} - {p['h']:.0f} = {max(0.0, t_agota - p['h']):.1f}$"]


_P0 = {"RIN": 200.0, "fuga": 20.0, "h": 3.0, "T": 12.0}


def _v_ataque_anticipa():
    t, reservas, t_agota, t_ataque = _sendas(_P0)
    return t_ataque < t_agota, \
        (f"el ataque (t={t_ataque:.1f}) llega ANTES del agotamiento natural (t={t_agota:.1f}): "
         "los especuladores no esperan al último dólar")


def _v_reservas_al_atacar():
    t, reservas, t_agota, t_ataque = _sendas(_P0)
    r_ataque = _resultados(_P0)["reservas en el ataque"]
    return r_ataque > 0, \
        (f"en el ataque QUEDAN {r_ataque:.0f} de reservas: la paridad no cae por falta de "
         "reservas sino por la EXPECTATIVA de que faltarán — se las llevan de golpe")


def _v_mas_reservas_retrasan():
    t1 = _sendas(_P0)[3]
    t2 = _sendas(dict(_P0, RIN=300.0))[3]
    return t2 > t1, \
        (f"más reservas retrasan el ataque (t: {t1:.1f}→{t2:.1f}) pero NO lo evitan: "
         "el colchón compra tiempo, no inmunidad (la fuga sigue)")


def _v_fuga_acelera():
    t1 = _sendas(_P0)[3]
    t2 = _sendas(dict(_P0, fuga=40.0))[3]
    return t2 < t1, \
        (f"más fuga adelanta el colapso (t: {t1:.1f}→{t2:.1f}): el crédito "
         "interno que crece m por período, el déficit monetizado (m36, m62), es la raíz de la primera generación")


def _v_salto_mb_a():
    """[38] de Feraboli: un instante antes del colapso quedan m·b/a, esté o no el ataque dentro de lo dibujado."""
    malos = []
    for RIN in (100.0, 200.0, 400.0):
        for fuga in (5.0, 20.0, 25.0):
            for h in (0.0, 3.0, 4.0):
                for T in (6.0, 12.0, 20.0):
                    r = _resultados(dict(_P0, RIN=RIN, fuga=fuga, h=h, T=T))["reservas en el ataque"]
                    if abs(r - fuga * h) > 1e-9:
                        malos.append((RIN, fuga, h, T, r))
    r15 = _resultados(dict(_P0, RIN=400.0, fuga=5.0))["reservas en el ataque"]
    return not malos and abs(r15 - 15.0) < 1e-9, \
        (f"en 81 combinaciones las reservas del ataque son m·b/a = fuga·h ([38]); con RIN=400 y fuga=5 el ataque "
         f"llega en t=77, fuera de lo dibujado, y se lleva {r15:.0f}" if not malos else f"fallan {malos[:2]}")


MODELO = Modelo(
    id="m74", nivel=10,
    nombre="Crisis cambiaria (tres generaciones)",
    xlabel="Período $t$", ylabel="Reservas internacionales",
    parametros=[
        Parametro("h", _P0["h"], 0, 8, 0.5, "Anticipación del ataque h = b/a", grupo="expectativas",
                  definicion="cuánto se adelanta el ataque al agotamiento: los coeficientes de M/P = a − b·i", unidad="períodos"),
        Parametro("fuga", _P0["fuga"], 5, 50, 5, "Fuga de reservas por período", grupo="fundamentos",
                  definicion="alimentada por el déficit monetizado (m36, m62)", unidad="u.m."),
        Parametro("RIN", _P0["RIN"], 50, 400, 25, "Reservas iniciales RIN", grupo="fundamentos", unidad="u.m.",
                  definicion="reservas internacionales en el período 0"),
        Parametro("T", _P0["T"], 6, 20, 1, "Períodos simulados", grupo="experimento", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué las paridades caen de golpe y sin aviso, con reservas todavía en el banco central?",
        variables=[("T = RIN/fuga", "el reloj del trilema (m50): agotamiento lento"),
                   ("T − h", "el ataque real: los especuladores anticipan"),
                   ("h = b/a", "cuánto cae la demanda de dinero cuando sube la tasa, por unidad de demanda")],
        derivacion=[
            "\\frac{M}{P} = a - b\\,i \\quad [28], \\qquad M = R + D \\quad [29], \\qquad \\dot D = m \\quad [30]",
            "\\tilde S = \\frac{b\\,m}{a^2} + \\frac{M}{a} \\quad [35] \\qquad a\\bar S = R_0 + D_0 \\quad [32]",
            "en\\;T: \\; R = 0,\\; M = D_0 + m\\,T \\Rightarrow "
            "\\frac{b\\,m}{a^2} + \\frac{D_0 + m\\,T}{a} = \\bar S \\quad [36]",
            "T = \\frac{R_0}{m} - \\frac{b}{a} \\quad [37]",
            "R_{T^-} = R_0 - m\\,T = \\frac{m\\,b}{a} \\quad [38]",
        ],
        contexto=("El trilema (m50) daba un reloj lento: las reservas duran "
                  "T=RIN/fuga. El modelo de Krugman (1979), en la versión de Flood "
                  "y Garber, muestra que el mercado no es tan "
                  "paciente: los especuladores calculan el 'tipo sombra' — el que "
                  "regiría con flotación — y atacan en el instante EXACTO en que "
                  "cruzaría la paridad, adelantándose al agotamiento. El resultado "
                  "es un colapso súbito con reservas todavía en la bóveda. La "
                  "primera generación culpa a los fundamentos (el crédito interno "
                  "que crece, m36); De Gregorio (182, pp. 571-573) resume las otras "
                  "dos: en la segunda el ataque puede cumplirse a sí mismo, como la "
                  "corrida de m73, y la tercera suma los balances en moneda "
                  "extranjera (m71) y los frenos de capital (m75). Aquí se simula "
                  "solo la primera."),
        autores=("Krugman (1979, primera generación) y Flood y Garber (1984, la versión lineal que se "
                 "simula), por Feraboli (2004); Krugman y Obstfeld, el manual que dibuja la figura."),
        supuestos=[
            "Primera generación: el crédito interno crece m por período, las reservas caen lo mismo y el ataque se prevé — determinista.",
            "El gobierno defiende hasta agotar reservas y luego flota (no sube la tasa a lo Defensa, m48 — esa es otra rama).",
            "h = b/a viene de la demanda de dinero, no de una creencia: con previsión perfecta el momento del ataque es único.",
        ],
        ecuaciones=[
            Ecuacion("T_{ataque} = \\frac{R_0}{m} - \\frac{b}{a}",
                     "el colapso anticipado",
                     "el ataque se adelanta al agotamiento en b/a: cuanto más huye del dinero el público "
                     "cuando sube la tasa, antes ocurre.",
                     fuente=Fuente(50, "35", 13, "el momento del colapso es",
                                   "T = R0/m − b/a"), numero="[37]",
                     relacion="literal",
                     notacion="R0 → RIN; m → fuga; b/a → h"),
            Ecuacion("R_{T^-} = \\frac{m\\,b}{a}",
                     "las reservas que se van de golpe",
                     "un instante antes del colapso quedan reservas, y el público las compra todas: es lo "
                     "que cae la demanda de dinero.",
                     fuente=Fuente(50, "35", 13, "el stock de reservas inme",
                                   "reservas justo antes del colapso: mb/a"), numero="[38]",
                     relacion="literal",
                     notacion="m → fuga; b/a → h: fuga·h"),
            Ecuacion("\\frac{M_t}{P_t} = a - b\\,i_t",
                     "la demanda de dinero",
                     "si la moneda flota y se deprecia, la tasa sube y se quiere menos dinero: de ahí el "
                     "salto.",
                     fuente=Fuente(50, "33", 11, "La demanda de dinero real viene dada por",
                                   "M/P = a − b·i"), numero="[28]",
                     relacion="literal"),
        ],
        intuicion=("La crisis cambiaria es el trilema (m50) leído por un mercado "
                   "que sabe contar: si todos ven que las reservas se agotarán, "
                   "nadie quiere ser el último con moneda local — y el 'último "
                   "día' se adelanta hasta el momento en que el tipo sombra iguala la "
                   "paridad. Antes de ese momento, atacar daría pérdida; después, "
                   "llegar tarde. Por eso el ataque es de golpe y se lleva m·b/a."),
        equilibrio=("El momento del ataque es único y determinista, T − h (verificado): el tipo de cambio "
                    "sombra iguala la paridad. Los equilibrios múltiples de la segunda generación no están "
                    "en este modelo (el mecanismo es el de m73)."),
        limitaciones=[
            "Solo la primera generación: sin equilibrios múltiples, un gobierno con fundamentos sanos no es atacado.",
            "Sin defensa por tasa: subir la tasa para retener capital (m48) es la otra estrategia — con su propio costo recesivo.",
            "Sin balances en dólares: la tercera generación (De Gregorio, p. 573) añade que la depreciación quiebra a los endeudados en dólares — el lazo con m71/m75.",
        ],
        evolucion=("Es el trilema de m50 con dientes. m75 (sudden stop) añade el corte "
                   "de financiamiento externo, m76 la lleva a la deuda soberana, y "
                   "m84/m87 (nivel 11) la aplican; m110 estudia el choque externo en el Perú."),
        fuentes=[Fuente(79, "8", 8, "existe exactamente un momento T** cuando la cantidad de",
                        "el ataque antes del agotamiento: hay un único momento"),
                 Fuente(200, "514", 546, "las reservas acabarán agotándose y habrá que abandonar el tipo de cambio fijo",
                        "el agotamiento natural y el ataque con reservas positivas")],
        graficos=[FuenteGrafica("reproduce", Fuente(200, "515", 547, "La parte inferior del gráfico muestra la variación de las reservas a lo largo",
                                       "la senda de reservas que cae y salta a cero"),
                                "Figura 18A2.1",
                                ejes="tiempo en abscisas; reservas en ordenadas",
                                como="La parte inferior: reservas que caen poco a poco y saltan a cero en el "
                                     "ataque; en la obra el eje de reservas va hacia abajo. Se añade la senda sin "
                                     "ataque.")],
    ),
    escenarios=[
        Escenario("ataque_de_krugman", "peores fundamentos: fuga 25, anticipación 3",
                  {"fuga": 25.0, "h": 3.0},
                  "las reservas 'durarían' 8 períodos pero el ataque llega en el 5: "
                  "colapso súbito con 75 de reservas todavía en la bóveda.",
                  cadena=["déficit monetizado alimenta la fuga", "el mercado calcula el tipo sombra",
                          "ataca cuando cruzaría la paridad", "reservas a cero de golpe en T−h",
                          "devaluación súbita sin aviso"],
                  fuente=Fuente(200, "515", 547, "el resultado del ataque especulativo, que fuerza el final del tipo de cambio fijo",
                                "el ataque con reservas positivas")),
        Escenario("mas_reservas", "el mismo país con RIN=300 (colchón mayor)",
                  {"RIN": 300.0},
                  "el ataque se retrasa del 7 al 12 pero NO se evita: con "
                  "la misma fuga, las reservas compran tiempo, no inmunidad.",
                  cadena=["más reservas", "el agotamiento natural se aleja",
                          "el ataque también se retrasa", "pero llega igual",
                          "acumular sin corregir el déficit solo posterga"],
                  fuente=Fuente(79, "8", 8, "Depende de la cantidad de reservas",
                                "más reservas, ataque más tarde")),
        Escenario("expectativas_de_panico", "el público huye más del dinero local: h = b/a = 6",
                  {"h": 6.0},
                  "el ataque salta al período 4 y se lleva 120 de reservas de golpe: cuanto más cae la "
                  "demanda de dinero con la tasa, antes y mayor es el ataque.",
                  cadena=["la demanda de dinero responde mucho a la tasa (b/a alto)", "al flotar, la tasa subiría y se querría mucho menos dinero", "el tipo sombra alcanza antes la paridad", "ataque anticipado", "más reservas perdidas de golpe"],
                  fuente=Fuente(50, "35", 13, "el momento del colapso es", "T = R0/m − b/a: más b/a, antes")),
    ],
    verificaciones=[
        Verificacion("el ataque anticipa al agotamiento (Krugman)", _v_ataque_anticipa),
        Verificacion("quedan reservas al atacar (no es falta, es expectativa)", _v_reservas_al_atacar),
        Verificacion("más reservas retrasan pero no evitan", _v_mas_reservas_retrasan),
        Verificacion("más fuga adelanta el colapso", _v_fuga_acelera),
        Verificacion("el salto es m·b/a, también si el ataque cae tras T", _v_salto_mb_a),
    ],
    notas="El trilema (m50) leído por un mercado que sabe contar: el último día se adelanta hasta ser hoy.",
)

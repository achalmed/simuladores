"""simuladores/macro/modelos/nivel_06/m39_corredor_tasas.py — el banco central y la tasa: corredor operativo (nivel 6).

Cómo se IMPLEMENTA la tasa de política (la que Taylor recomienda en m38):
el mercado interbancario de reservas con un corredor de facilidades (Walsh, 132, §12.5):
  cada banco elige el saldo T que minimiza su costo esperado, sin saber cuánto será su perturbación (F)
  (i − i* + s)[1 − F(−T)] = (i* + s − i) F(−T)
  i = i* − s[1 − 2F(−T)]   (12.37)   — el corredor [i* − s, i* + s] ACOTA siempre.
El banco central (también el BCRP, con tasa de referencia y ventanillas)
fija el PRECIO del dinero, no su cantidad.

Calibración didáctica; F normal, como en la Figure 12.2 de la obra.
"""

from math import erf, sqrt

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _corredor(p):
    return p["i_pol"] - p["ancho"] / 2, p["i_pol"] + p["ancho"] / 2


def _F(x, p):
    """F de la perturbación de los saldos: normal de media cero y desviación σ (la de la Figure 12.2)."""
    z = np.asarray(x, dtype=float) / (p["sigma"] * sqrt(2))
    return 0.5 * (1 + np.vectorize(erf)(z))


def _i_eq(p, S=None):
    """(12.37): i = i* − s[1 − 2F(−T)], con s la mitad del ancho y T la oferta neta de saldos."""
    S = p["S"] if S is None else S
    return p["i_pol"] - p["ancho"] / 2 * (1 - 2 * _F(-np.asarray(S, dtype=float), p))


def _curvas(p):
    piso, techo = _corredor(p)
    tope = max(4 * p["sigma"], abs(p["S"]) + 2 * p["sigma"])
    R = np.linspace(-tope, tope, 300)
    borde = np.array([-tope, tope])
    i = float(_i_eq(p))
    return {"lineas": {"demanda de reservas": (R, _i_eq(p, R), config.AZUL2),
                       "oferta: $T$ y las dos facilidades": (np.array([-tope, p["S"], p["S"], tope]),
                                                            np.array([piso, piso, techo, techo]), config.ROJO),
                       "techo: ventanilla $i^* + s$": (borde, np.full(2, techo), config.GRIS),
                       "piso: depósitos $i^* - s$": (borde, np.full(2, piso), config.VERDE)},
            "equilibrio": (p["S"], i),
            "anotacion": (f"corredor: $[{piso:.2f},\\,{techo:.2f}]$ en torno a "
                          f"$i^* = {p['i_pol']:.2f}\\%$\n"
                          f"interbancaria efectiva: $i = {i:.2f}\\%$\n"
                          "nadie presta bajo el piso ni pide sobre el techo")}


def _resultados(p):
    piso, techo = _corredor(p)
    i = float(_i_eq(p))
    return {"tasa interbancaria efectiva (%)": i,
            "desvío respecto de la tasa de política (pp)": i - p["i_pol"],
            "piso (facilidad de depósito, %)": piso,
            "techo (ventanilla, %)": techo,
            "probabilidad de terminar en sobregiro F(−T) (%)": 100 * float(_F(-p["S"], p))}


def _ecuaciones_calibradas(p):
    piso, techo = _corredor(p)
    f = float(_F(-p["S"], p))
    return [f"$i^* = {p['i_pol']:.2f}, \\quad s = {p['ancho'] / 2:.3f}, \\quad T = {p['S']:.0f}, \\quad \\sigma = {p['sigma']:.0f}$",
            f"$F(-T) = {f:.4f}$",
            f"$i = {p['i_pol']:.2f} - {p['ancho'] / 2:.3f}\\,[1 - 2 \\times {f:.4f}] = {float(_i_eq(p)):.3f}\\%$"]


_P0 = {"i_pol": 4.0, "ancho": 1.0, "S": 5.0, "sigma": 10.0}


def _v_interior():
    i = float(_i_eq(_P0, 0.0))
    return abs(i - _P0["i_pol"]) < 1e-12, \
        f"con saldos netos nulos y F simétrica la interbancaria queda en el centro: i = {i:.2f}% = i*"


def _costo(T, i, p):
    """Costo esperado del banco (p. 591): sobrante × [i − (i* − s)] + faltante × (i* + s − i), por cuadratura."""
    piso, techo = _corredor(p)
    e = np.linspace(-8 * p["sigma"], 8 * p["sigma"], 16001)
    f = np.exp(-e ** 2 / (2 * p["sigma"] ** 2)) / (p["sigma"] * np.sqrt(2 * np.pi))
    saldo = T + e
    return float(np.sum(f * np.where(saldo > 0, (i - piso) * saldo, -(techo - i) * saldo)) * (e[1] - e[0]))


def _v_optimo():
    p = dict(_P0, S=6.0)
    i = float(_i_eq(p))
    Ts = np.linspace(0, 12, 241)
    T_opt = float(Ts[int(np.argmin([_costo(T, i, p) for T in Ts]))])
    return abs(T_opt - p["S"]) < 0.06, \
        f"a la tasa i = {i:.3f}% el banco que minimiza su costo esperado quiere T = {T_opt:.2f}: los {p['S']:.0f} que hay"


def _v_bordes():
    piso, techo = _corredor(_P0)
    abajo, arriba = float(_i_eq(_P0, 200.0)), float(_i_eq(_P0, -200.0))
    return abs(abajo - piso) < 1e-9 and abs(arriba - techo) < 1e-9, \
        f"con exceso enorme la tasa es el piso ({abajo:.2f}%) y con escasez enorme, el techo ({arriba:.2f}%)"


def _v_acotacion_universal():
    piso, techo = _corredor(_P0)
    ok = all(piso - 1e-12 <= float(_i_eq(_P0, s)) <= techo + 1e-12 for s in np.linspace(-120, 120, 49))
    return ok, "para CUALQUIER oferta de saldos, i queda dentro del corredor: el control es robusto"


def _v_traslado():
    for s in (-15.0, 0.0, 15.0):
        if abs(float(_i_eq(dict(_P0, i_pol=5.0, S=s)) - _i_eq(dict(_P0, S=s))) - 1.0) > 1e-12:
            return False, f"con T = {s:.0f} la tasa no sube lo mismo que i*"
    return True, "subir i* un punto sube la interbancaria un punto exacto sin mover los saldos"


MODELO = Modelo(
    id="m39", nivel=6,
    nombre="Banco central y tasa de interés (corredor)",
    xlabel="Saldos de reservas ($T$)", ylabel="Tasa interbancaria $i$ (%)",
    parametros=[
        Parametro("i_pol", _P0["i_pol"], 0.5, 8, 0.25, "Tasa de política i_pol", grupo="banco central",
                  definicion="el centro del corredor: la decisión de m38", unidad="%"),
        Parametro("S", _P0["S"], -60, 60, 5, "Oferta neta de saldos T", grupo="banco central",
                  definicion="saldos netos que dejan las operaciones de mercado abierto", unidad="u.m."),
        Parametro("ancho", _P0["ancho"], 0.25, 3, 0.25, "Ancho del corredor (pp)", grupo="banco central",
                  definicion="ventanilla − depósitos (2s)", unidad="pp"),
        Parametro("sigma", _P0["sigma"], 2, 30, 1, "Incertidumbre de los saldos σ", grupo="bancos", unidad="u.m.",
                  definicion="desviación estándar de la perturbación del saldo de fin de día"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo hace el banco central para que la tasa que anuncia sea la que rige — sin adivinar la demanda de dinero?",
        variables=[("i", "tasa interbancaria — el precio que se controla"),
                   ("T", "oferta neta de saldos — el ajuste fino"),
                   ("i*, s", "tasa de política y mitad del ancho: el corredor [i* − s, i* + s]"),
                   ("F", "distribución (normal, desviación σ) de la perturbación del saldo")],
        derivacion=["(i - i^* + s)\\,[1 - F(-T^*)] = (i^* + s - i)\\,F(-T^*)",
                    "i = i^* - s + 2s\\,F(-T^*)",
                    "T^* = T \\;\\Rightarrow\\; i = i^* - s\\,[1 - 2F(-T)]"],
        contexto=("m34-m37 explicaron por qué controlar CANTIDADES de dinero falló: "
                  "V inestable, m endógeno, demanda impredecible. La solución "
                  "operativa moderna invierte el problema: fijar el PRECIO. El banco "
                  "central promete prestar sin límite a la tasa techo (ventanilla) y "
                  "remunerar depósitos a la tasa piso: ningún banco cruza esas "
                  "promesas, así que la interbancaria vive dentro del corredor pase "
                  "lo que pase con la demanda. El BCRP opera así: tasa de referencia "
                  "con facilidades de ventanilla (los datos, en el nivel 12)."),
        autores=("El sistema de canal lo usan, entre otros, Australia, Canadá, Nueva "
                 "Zelanda, Suecia y Suiza (Walsh, 132, p. 590); el corredor del BCRP, "
                 "en Calibre 3352."),
        supuestos=[
            "Las facilidades son creíbles e ilimitadas: el arbitraje hace el resto.",
            "Sin encaje exigido y con bancos neutrales al riesgo: la perturbación ε del saldo llega cuando el mercado ya cerró, y F es normal.",
            "Un solo mercado interbancario sin fricciones ni estigma de ventanilla.",
        ],
        ecuaciones=[
            Ecuacion("i^* - s \\leq i \\leq i^* + s", "la promesa doble",
                     "prestar a i* + s y captar a i* − s son opciones SIEMPRE disponibles: ninguna transacción "
                     "racional ocurre fuera — el corredor es arbitraje puro.",
                     fuente=Fuente(132, "590", 616, "no bank will borrow in the private market if the interest on such loans exceeds",
                                   "i* − s ≤ i ≤ i* + s"), numero="s. n.",
                     relacion="literal",
                     notacion="i* − s: depósitos; i* + s: ventanilla"),
            Ecuacion("(i - i^* + s)\\,[1 - F(-T^*)] - (i^* + s - i)\\,F(-T^*) = 0", "el saldo que quiere el banco",
                     "en el margen, lo que pierde si le sobra (dejar de prestar a i) iguala lo que pierde si le "
                     "falta (pedir a la ventanilla).",
                     fuente=Fuente(132, "591", 617, "is the optimal level of planned reserve balances",
                                   "condición de primer orden"), numero="(12.36)",
                     relacion="literal"),
            Ecuacion("i = i^* - s\\,[1 - 2F(-T)]", "el equilibrio acotado",
                     "si los saldos netos son nulos manda la tasa de política; cuanto más sobran, más cerca del "
                     "piso, y cuanto más faltan, más cerca del techo: un error en los saldos nunca aleja la tasa más de "
                     "s de la de política.",
                     fuente=Fuente(132, "592", 618, "showing that the private market rate",
                                   "i = i* − s[1 − 2F(−T)]"), numero="(12.37)",
                     relacion="literal",
                     notacion="T es el parámetro S; s, la mitad del ancho"),
        ],
        intuicion=("El corredor convierte un problema de puntería (acertar S para "
                   "lograr i) en uno de carpintería (poner paredes donde se quiere la "
                   "tasa). Por eso subir la tasa de política es mover el corredor — "
                   "las reservas no cambian. La 'cantidad de dinero' pasa de "
                   "instrumento a residuo: exactamente la inversión de causalidad "
                   "que la crítica endógena de m37 pedía."),
        equilibrio=("i único para cada S (verificado: centro exacto, saldo óptimo del banco, "
                    "bordes y acotación universal). La tasa efectiva sigue a la de política "
                    "por construcción — la credibilidad operativa está resuelta; la "
                    "credibilidad ESTRATÉGICA (m41) es otra historia."),
        limitaciones=[
            "Estigma de ventanilla: si los bancos evitan pedir al techo, la tasa puede pasar de i* + s; aquí no ocurre.",
            "Con una oferta de reservas muy grande el sistema opera 'de piso': solo importa i* − s (Walsh, 132, p. 594).",
            "El corredor fija la tasa CORTA: la transmisión a las tasas largas y al crédito es el canal completo (m10, m101).",
        ],
        evolucion=("Con el instrumento resuelto, las preguntas restantes son de "
                   "RÉGIMEN: qué meta anunciar (m40), cómo hacerla creíble (m41) y "
                   "qué pasa cuando los agentes anticipan la regla (m42). La versión "
                   "peruana — tasa de referencia del BCRP y su transmisión a la "
                   "inflación — es m100-m101."),
        fuentes=[Fuente(3352, "6", 6, "centro del corredor de referencia formado por la tasa de interés activa de ventanilla",
                        "el corredor del BCRP: ventanilla arriba, depósitos overnight abajo"),
                 Fuente(75, "168", 168, "hacia una meta de tasa de interés interbancaria",
                        "el banco central fija el precio (la tasa), no la cantidad")],
        graficos=[FuenteGrafica("reproduce", Fuente(132, "592", 618, "Reserve market equilibium under a channel system with a target rate of 3 percent",
                                "demanda dentro del corredor y oferta con escalón"),
                                "Figure 12.2",
                                ejes="reservas en abscisas; tasa en ordenadas",
                                como="La demanda de (12.36) con F normal entre piso y techo y la oferta: piso hasta "
                                     "T, vertical en T y techo; en la obra, i* = 3, s = 0,5 y T = 0 "
                                     "(con T positivo, dice, la oferta se corre a la derecha).")],
    ),
    escenarios=[
        Escenario("inyeccion_de_liquidez", "el BC compra títulos: los saldos netos suben a 25",
                  {"S": 25.0},
                  "sobran saldos y la tasa cae hasta casi 3.5%, el piso, y ahí se queda: "
                  "el error de cantidad no se vuelve error de precio.",
                  cadena=["↑S (compra de títulos)", "exceso de reservas",
                          "sobregirarse es improbable: i baja", "nadie presta bajo i* − s",
                          "i ≈ piso: el corredor absorbe el exceso"],
                  fuente=Fuente(132, "590", 616, "The lower bound is provided by the interest rate paid on reserves",
                                "con exceso de reservas la tasa no baja del piso")),
        Escenario("drenaje", "el BC vende títulos: los saldos netos bajan a −20",
                  {"S": -20.0},
                  "faltan saldos y la tasa sube hasta casi 4.5%, a la que la ventanilla presta "
                  "sin límite: la escasez no se vuelve crisis de liquidez.",
                  cadena=["↓S", "escasez de reservas", "presión alcista sobre i",
                          "la ventanilla presta a i* + s", "i ≈ techo"],
                  fuente=Fuente(132, "590", 616, "penalty rate on reserve borrowing, since no bank would borrow in the private market at",
                                "con escasez la tasa no pasa del techo")),
        Escenario("subir_la_tasa", "decisión de política: i_pol de 4% a 5%",
                  {"i_pol": 5.0},
                  "el corredor entero sube y la interbancaria lo sigue, punto por punto, "
                  "sin tocar las reservas: así 'sube la tasa' un banco central moderno.",
                  cadena=["anuncio: ↑i_pol", "el corredor se traslada",
                          "el arbitraje reprecia el interbancario",
                          "i efectiva sube SIN mover S", "el precio manda, la cantidad acomoda"],
                  fuente=Fuente(132, "590", 616, "A channel system can also allow the central bank to alter the market interest rate",
                                "mover i* sin mover las reservas")),
        Escenario("corredor_angosto", "afinar el control: ancho de 1.0 a 0.25 pp",
                  {"ancho": 0.25},
                  "la tasa efectiva queda a no más de 0.125 pp de la política: más precisión "
                  "a cambio de menos mercado interbancario (todo pasa por el BC).",
                  cadena=["↓ancho", "las paredes se acercan", "volatilidad de i mínima",
                          "el interbancario pierde papel (trade-off)"],
                  fuente=Fuente(132, "590", 616, "the impact of monetary policy is characterized by both the target interest rate and the",
                                "el ancho del corredor también cuenta")),
    ],
    verificaciones=[
        Verificacion("saldos nulos: i = i* exacto", _v_interior),
        Verificacion("el banco que minimiza su costo quiere el saldo que hay", _v_optimo),
        Verificacion("exceso o escasez extremos: piso y techo", _v_bordes),
        Verificacion("acotación universal (cualquier T)", _v_acotacion_universal),
        Verificacion("subir i* traslada la tasa uno a uno", _v_traslado),
    ],
    notas="Fijar el precio y dejar que la cantidad acomode: la inversión operativa que m37 pedía.",
)

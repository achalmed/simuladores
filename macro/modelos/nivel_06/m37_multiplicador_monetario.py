"""simuladores/macro/modelos/nivel_06/m37_multiplicador_monetario.py — creación de dinero y multiplicador (nivel 6).

La base B (efectivo + reservas) se multiplica en dinero M vía el circuito
depósito → préstamo → redepósito (el m04 del sistema bancario):
  redepósito por unidad depositada: κ = (1−r)/(1+c)
  m = M/B = (1+c)/(c+r)   con  c = efectivo/depósitos,  r = reservas/depósitos
Identidad de cierre: B = C + R exacta en el límite.

Procedencia: Mankiw (pp. 158-168), en la biblioteca (las citas, en la ficha);
calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _m(p):
    return (1 + p["c"]) / (p["c"] + p["r"])


def _serie(p):
    n = np.arange(int(round(p["rondas"])) + 1)
    kappa = (1 - p["r"]) / (1 + p["c"])
    dep = (p["B"] / (1 + p["c"])) * kappa ** n          # depósito nuevo de la ronda
    D_acum = np.cumsum(dep)
    M_acum = (1 + p["c"]) * D_acum                       # M = C + D = (1+c)·D
    return n, dep, M_acum, kappa


def _curvas(p):
    n, dep, M_acum, kappa = _serie(p)
    tope = np.full_like(n, _m(p) * p["B"], dtype=float)
    return {"lineas": {"dinero $M$ acumulado": (n, M_acum, config.AZUL2),
                       "depósito nuevo de la ronda": (n, dep, config.ROJO),
                       "límite $m \\cdot B$": (n, tope, config.GRIS)},
            "equilibrio": (float(n[-1]), float(M_acum[-1])),
            "anotacion": (f"$m = \\frac{{1+c}}{{c+r}} = \\frac{{{1 + p['c']:.2f}}}{{{p['c'] + p['r']:.2f}}} "
                          f"= {_m(p):.2f}$\n"
                          f"$M = m \\cdot B = {_m(p) * p['B']:,.1f}$\n"
                          f"redepósito por ronda: $\\kappa = {kappa:.2f}$")}


def _resultados(p):
    n, dep, M_acum, kappa = _serie(p)
    m = _m(p)
    D = M_acum[-1] / (1 + p["c"])
    return {"multiplicador m = (1+c)/(c+r)": m,
            "dinero total M = m·B": m * p["B"],
            "M tras las rondas simuladas": float(M_acum[-1]),
            "depósitos D": float(D),
            "efectivo C = c·D": float(p["c"] * D),
            "reservas R = r·D": float(p["r"] * D)}


def _ecuaciones_calibradas(p):
    return [f"$\\kappa = (1-{p['r']:.2f})/(1+{p['c']:.2f}) = {(1 - p['r']) / (1 + p['c']):.2f}$",
            f"$B = C + R = {p['c']:.2f}D + {p['r']:.2f}D = {p['B']:.0f}, \\quad "
            f"D = {p['B'] / (p['c'] + p['r']):,.1f}$",
            f"$m = (1+{p['c']:.2f})/({p['c']:.2f}+{p['r']:.2f}) = {_m(p):.2f}$",
            f"$M = {_m(p):.2f} \\times {p['B']:.0f} = {_m(p) * p['B']:,.0f}$"]


_P0 = {"B": 100.0, "r": 0.10, "c": 0.25, "rondas": 20.0}


def _v_suma_geometrica():
    _, _, M_acum, _ = _serie(dict(_P0, rondas=400))
    return abs(float(M_acum[-1]) - _m(_P0) * _P0["B"]) < 1e-6, \
        f"la suma de rondas converge exactamente a m·B = {_m(_P0) * _P0['B']:,.1f}"


def _v_identidad_base():
    r = _resultados(dict(_P0, rondas=400))
    uso = r["efectivo C = c·D"] + r["reservas R = r·D"]
    return abs(uso - _P0["B"]) < 1e-6, (f"C + R = {uso:,.1f} = B: cada sol de base termina "
                                        "de efectivo en bolsillos o de reserva en bóvedas")


def _v_encaje_frena():
    m1, m2 = _m(_P0), _m(dict(_P0, r=0.25))
    return m2 < m1, f"subir el encaje (r: 0.10→0.25) baja m de {m1:.2f} a {m2:.2f}: menos préstamo por depósito"


def _v_fuga_a_efectivo():
    m1, m2 = _m(_P0), _m(dict(_P0, c=0.60))
    return m2 < m1, (f"si el público huye a efectivo (c: 0.25→0.60), m cae de {m1:.2f} a {m2:.2f}: "
                     "la mecánica de una corrida bancaria (m73)")


MODELO = Modelo(
    id="m37", nivel=6,
    nombre="Multiplicador monetario",
    xlabel="Ronda del circuito bancario ($n$)", ylabel="Dinero creado",
    parametros=[
        Parametro("B", _P0["B"], 20, 300, 10, "Base monetaria B", grupo="banco central",
                  definicion="efectivo + reservas: lo único que emite el banco central", unidad="u.m."),
        Parametro("r", _P0["r"], 0.02, 0.5, 0.01, "Encaje r (reservas/depósitos)", grupo="bancos",
                  definicion="fracción de depósitos que no se presta"),
        Parametro("c", _P0["c"], 0.05, 1.0, 0.05, "Preferencia por efectivo c", grupo="público",
                  definicion="efectivo/depósitos que mantiene el público"),
        Parametro("rondas", _P0["rondas"], 5, 60, 1, "Rondas simuladas", grupo="experimento", unidad="rondas",
                  definicion="cuántas rondas de préstamo y redepósito se suman"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Quién crea el dinero — y por qué la mayor parte no la imprime el banco central?",
        variables=[("B", "base monetaria — la que emite el banco central"),
                   ("M = C + D", "dinero amplio — el que usa la economía"),
                   ("m = M/B", "el multiplicador — decidido por bancos (r) y público (c)")],
        derivacion=["B = C + R = (c + r)\\,D, \\quad M = C + D = (1 + c)\\,D",
                    "m = \\frac{M}{B} = \\frac{1+c}{c+r}",
                    "\\kappa = \\frac{1-r}{1+c} \\;\\Rightarrow\\; 1 - \\kappa = \\frac{c+r}{1+c} \\;\\Rightarrow\\; \\sum_{n} B\\,\\kappa^n = \\frac{B}{1-\\kappa} = m\\,B"],
        contexto=("Además del efectivo, el dinero son depósitos, y los depósitos crecen cuando un banco presta. La "
                  "mecánica del multiplicador — el m04 del sistema bancario — explica cómo una base pequeña sostiene "
                  "una masa mayor, y por qué esa masa es FRÁGIL: depende de las reservas de los bancos (r) y del "
                  "efectivo que guarda el público (c). En la Gran Depresión, con las quiebras bancarias, el "
                  "multiplicador de Estados Unidos bajó de 3,7 a 2,3 (Mankiw, p. 168)."),
        autores=("La exposición es la de Mankiw (pp. 158-168); los datos de la Gran Depresión que cita son de "
                 "Friedman y Schwartz (1963)."),
        supuestos=[
            "r y c constantes durante el proceso: bancos siempre dispuestos a prestar el (1−r), público siempre re-depositando.",
            "Los préstamos encuentran demanda: nadie deja liquidez ociosa (FALLA en crisis: reservas voluntarias).",
            "Causalidad B→M: el banco central fija B y M resulta (la crítica endógena la invierte).",
        ],
        ecuaciones=[
            Ecuacion("m = \\frac{1+c}{c+r}", "el multiplicador",
                     "dos filtraciones frenan el circuito: el encaje r (dinero que duerme en bóvedas) y el efectivo "
                     "c (dinero que sale del circuito bancario).",
                     fuente=Fuente(1052, "162", 163, "se representa por medio de m y se denomina multiplicador del dinero",
                                   "m = (cr + 1)/(cr + rr)"), numero="s. n.",
                     relacion="literal",
                     notacion="cr → c; rr → r"),
            Ecuacion("B = C + R", "la identidad de cierre",
                     "al final del proceso, cada sol de base está o en bolsillos o en reservas: verificable exacto, "
                     "como las filtraciones de m01.",
                     fuente=Fuente(1052, "161", 162, "La segunda establece que la base monetaria es la suma del",
                                   "B = C + R"), numero="s. n.",
                     relacion="literal"),
        ],
        intuicion=("Es una serie geométrica con dos grifos de fuga — la misma matemática del multiplicador "
                   "keynesiano (m04), con bancos en vez de hogares. La lección de política: m NO es una constante "
                   "técnica. Cuando el público corre al efectivo (c↑) o los bancos guardan reservas (r↑), m cae y la "
                   "misma base sostiene mucho menos dinero — sin que el banco central haya tocado nada."),
        equilibrio=("Convergencia geométrica (κ<1 siempre): el límite m·B es estable "
                    "MIENTRAS r y c lo sean — que es exactamente lo que una crisis "
                    "bancaria destruye."),
        limitaciones=[
            "Con una tasa como instrumento (m39) el banco central ajusta B a la demanda: el multiplicador describe "
            "una proporción, no un mecanismo de control.",
            "r y c son endógenos al ciclo y al pánico: precisamente cuando importa, m no es estable.",
            "Sin tasas de interés ni riesgo de crédito: el racionamiento crediticio queda fuera (nivel 10).",
        ],
        evolucion=("Cierra la mecánica clásica del dinero (M de m34 ya tiene anatomía) y da una razón para m39: si m "
                   "cambia con c y r, controlar B no controla M — se puede fijar el PRECIO del dinero (la tasa). La "
                   "reversa del multiplicador reaparece como corrida en m73."),
        fuentes=[Fuente(1052, "162", 163, "se representa por medio de m y se denomina multiplicador del dinero",
                        "m = (cr + 1)/(cr + rr); aquí c y r")],
        graficos=[FuenteGrafica("deriva", Fuente(1052, "158", 159, "la cantidad de dinero creada por los 1.000 euros iniciales es",
                                       "la serie [1 + (1 − rr) + (1 − rr)² + …]"),
                                "Oferta monetaria total = [1 + (1 – rr) + (1 – rr)2 + …]",
                                ejes="ronda en abscisas; dinero creado en ordenadas",
                                como="Suma parcial de la serie de la obra, con razón (1 − rr)/(1 + cr) por el "
                                     "efectivo que queda fuera de los bancos, y su límite m·B (p. 162).",
                                busqueda=[1052, 746, 182])],
    ),
    escenarios=[
        Escenario("encaje_restrictivo", "el banco central sube el encaje (r: 0.10→0.25)",
                  {"r": 0.25},
                  "m cae de 3.57 a 2.50: menos crédito por cada sol de base.",
                  cadena=["↑r", "cada depósito presta menos", "κ cae",
                          "el circuito muere antes", "↓m: menos M con la misma B"],
                  fuente=Fuente(1052, "162", 163, "una reducción del cociente entre las reservas y los depósitos eleva el multiplicador",
                                "al revés: rr mayor, m menor")),
        Escenario("panico_bancario", "el público corre al efectivo (c: 0.25→0.60)",
                  {"c": 0.60},
                  "m se hunde de 3.57 a 2.29 SIN que el banco central toque nada: la destrucción de dinero de una "
                  "corrida (m73), como en la Gran Depresión.",
                  cadena=["pánico", "↑c: retiros masivos", "los depósitos no se re-crean",
                          "↓m", "M colapsa con B constante", "menos dinero con la misma base"],
                  fuente=Fuente(1052, "168", 169, "Las quiebras de los bancos elevaron el cociente entre el efectivo y los depósitos",
                                "cr mayor en la Gran Depresión, m menor")),
        Escenario("banca_digital", "billeteras y pagos digitales bajan c a 0.10",
                  {"c": 0.10},
                  "m sube de 3.57 a 5.5: menos efectivo fuera de los bancos es más multiplicación.",
                  cadena=["↓c (pagos digitales)", "casi todo vuelve al banco",
                          "κ sube", "↑m: más M por sol de base"],
                  fuente=Fuente(1052, "163", 164, "una reducción del cociente entre el efectivo y los depósitos eleva el multiplicador",
                                "cr menor, m mayor")),
    ],
    verificaciones=[
        Verificacion("suma de rondas = m·B (fórmula cerrada)", _v_suma_geometrica),
        Verificacion("identidad B = C + R exacta en el límite", _v_identidad_base),
        Verificacion("más encaje ⇒ menos multiplicador", _v_encaje_frena),
        Verificacion("fuga a efectivo ⇒ m colapsa (corrida)", _v_fuga_a_efectivo),
    ],
    notas="El m04 del sistema bancario: cuando c o r saltan, M cae con la misma base.",
)

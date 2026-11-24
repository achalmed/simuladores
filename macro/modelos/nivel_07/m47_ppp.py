"""simuladores/macro/modelos/nivel_07/m47_ppp.py — paridad del poder adquisitivo (nivel 7).

PPP relativa: el tipo de cambio de equilibrio sigue a los diferenciales de
inflación, dejando el RER constante:
  E^{ppp}_{t+1}/E^{ppp}_t = (1+π)/(1+π*)
La evidencia: el E observado se DESVÍA del PPP por años; el desvío decae
cerca de 15% al año, una vida media de cuatro años (Calibre 236, p. 72):
  E_t = E^{ppp}_t · (1 + d_t),   d_t = d_0 · (1/2)^{t/vida}
PPP es brújula de largo plazo, no GPS de corto.

Procedencia: Krugman y otros (200, cap. 16), De Gregorio (182) y Calibre 236.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _sendas(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    t = np.arange(T + 1)
    factor = (1 + p["pi"] / 100) / (1 + p["pi_star"] / 100)
    e_ppp = p["E0"] * factor ** t
    d = (p["desvio0"] / 100) * 0.5 ** (t / p["vida"])
    e_obs = e_ppp * (1 + d)
    rer = 100 * (1 + d)                       # índice: 100 = nivel PPP
    return t, e_ppp, e_obs, rer


def _curvas(p):
    t, e_ppp, e_obs, rer = _sendas(p)
    return {"lineas": {"$E$ observado (con desvío)": (t, e_obs, config.AZUL2),
                       "$E^{ppp}$ (sigue a $\\pi-\\pi^*$)": (t, e_ppp, config.GRIS)},
            "puntos": [(0.0, float(e_obs[0]), f"desvío inicial {p['desvio0']:.0f}%")],
            "anotacion": (f"$E^{{ppp}}$ crece al "
                          f"{100 * ((1 + p['pi'] / 100) / (1 + p['pi_star'] / 100) - 1):.2f}% por período\n"
                          f"vida media del desvío: {p['vida']:.0f} períodos\n"
                          "PPP: brújula de largo plazo, no GPS de corto")}


def _resultados(p):
    t, e_ppp, e_obs, rer = _sendas(p)
    return {"crecimiento de E_ppp (%/período)":
                100 * ((1 + p["pi"] / 100) / (1 + p["pi_star"] / 100) - 1),
            "aproximación π−π* (%)": p["pi"] - p["pi_star"],
            "E_ppp al final": float(e_ppp[-1]),
            "E observado al final": float(e_obs[-1]),
            "desvío restante al final (%)": float(rer[-1] - 100),
            "RER inicial (índice)": float(rer[0])}


def _ecuaciones_calibradas(p):
    f = (1 + p["pi"] / 100) / (1 + p["pi_star"] / 100)
    return [f"$E^{{ppp}}_{{t+1}}/E^{{ppp}}_t = {1 + p['pi'] / 100:.3f}/{1 + p['pi_star'] / 100:.3f} "
            f"= {f:.4f}$",
            f"$d_t = {p['desvio0']:.0f}\\% \\times (1/2)^{{t/{p['vida']:.0f}}}$"]


_P0 = {"pi": 12.0, "pi_star": 3.0, "E0": 3.5, "desvio0": 15.0, "vida": 3.0, "T": 10.0}


def _v_crecimiento_exacto():
    t, e_ppp, _, _ = _sendas(_P0)
    razones = e_ppp[1:] / e_ppp[:-1]
    teo = (1 + _P0["pi"] / 100) / (1 + _P0["pi_star"] / 100)
    return bool(np.all(np.abs(razones - teo) < 1e-12)), \
        f"E_ppp crece exactamente a (1+π)/(1+π*) = {teo:.4f} cada período"


def _v_rer_constante_en_ppp():
    p = dict(_P0, desvio0=0.0)
    _, _, _, rer = _sendas(p)
    return bool(np.all(np.abs(rer - 100.0) < 1e-9)), \
        "sobre la senda PPP pura el RER queda clavado en 100: la paridad ES RER constante"


def _v_semivida():
    _, _, _, rer = _sendas(_P0, T=30)
    d0, d_vida = rer[0] - 100, rer[int(_P0["vida"])] - 100
    return abs(d_vida - d0 / 2) < 1e-9, \
        f"a los {int(_P0['vida'])} períodos el desvío es exactamente la mitad ({d_vida:.2f}% de {d0:.0f}%)"


def _v_sin_diferencial():
    p = dict(_P0, pi=3.0)
    _, e_ppp, _, _ = _sendas(p)
    return bool(np.all(np.abs(e_ppp - p["E0"]) < 1e-12)), \
        "con π = π* el E de PPP no se mueve: sin diferencial no hay tendencia cambiaria"


MODELO = Modelo(
    id="m47", nivel=7,
    nombre="Paridad del poder adquisitivo (PPP)",
    xlabel="Período $t$", ylabel="Tipo de cambio $E$ (PEN/USD)",
    parametros=[
        Parametro("pi", _P0["pi"], 0, 60, 1, "Inflación local π (%)", grupo="diferencial",
                  definicion="el motor de la depreciación tendencial", unidad="%"),
        Parametro("pi_star", _P0["pi_star"], 0, 15, 0.5, "Inflación externa π* (%)", grupo="diferencial",
                  unidad="%",
                  definicion="inflación del resto del mundo"),
        Parametro("desvio0", _P0["desvio0"], -30, 40, 5, "Desvío inicial del PPP (%)", grupo="corto plazo",
                  definicion="cuán 'caro' o 'barato' arranca el país", unidad="%"),
        Parametro("vida", _P0["vida"], 1, 8, 0.5, "Vida media del desvío (períodos)", grupo="corto plazo",
                  definicion="períodos en que se cierra la mitad del desvío (unos cuatro años: Calibre 236, p. 72)", unidad="períodos"),
        Parametro("E0", _P0["E0"], 2, 5, 0.1, "Tipo de cambio inicial", grupo="inicial", unidad="PEN/USD",
                  definicion="tipo de cambio de paridad en el período 0"),
        Parametro("T", _P0["T"], 5, 30, 1, "Períodos simulados", grupo="inicial", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Hacia dónde camina el tipo de cambio cuando pasan los años — y por qué tarda tanto en llegar?",
        variables=[("E_ppp", "el ancla: E que mantiene el RER constante"),
                   ("d_t", "el desvío del PPP — grande a corto, mortal a largo"),
                   ("π − π*", "el diferencial de inflación — la única tendencia")],
        derivacion=["ley\\;de\\;un\\;precio: \\;P = E\\,P^* \\;(absoluta)",
                    "en\\;tasas: \\;\\frac{E'}{E} = \\frac{1+\\pi}{1+\\pi^*} \\;(relativa)",
                    "\\Rightarrow RER\\;constante\\;sobre\\;la\\;senda\\;PPP"],
        contexto=("Gustav Cassel divulgó la PPP a principios del siglo XX (Krugman y "
                  "otros, 200, p. 397): el cambio 'correcto' iguala poderes de "
                  "compra. La evidencia da un veredicto doble: "
                  "a CORTO plazo el PPP falla (los desvíos duran "
                  "años: a los cuatro todavía queda cerca de la mitad, Calibre 236, "
                  "p. 72); a LARGO "
                  "plazo hay una tendencia hacia él (De Gregorio, 182, p. 404). El "
                  "índice Big Mac (200, pp. 410-412) es su versión popular."),
        autores=("Gustav Cassel, según Krugman y otros (200, p. 397); la vuelta lenta a "
                 "la paridad, por Calibre 236 (p. 72) y De Gregorio (182, p. 404)."),
        supuestos=["Canastas comparables y comerciables (los no transables — cortes de pelo — rompen la absoluta: De Gregorio, 182, §9.1).",
                   "El desvío decae geométricamente con vida media dada (forma didáctica del ajuste real).",
                   "π y π* exógenas: las fija el nivel 6 de cada país (m40)."],
        ecuaciones=[
            Ecuacion("\\frac{E^{ppp}_{t+1}}{E^{ppp}_t} = \\frac{1+\\pi}{1+\\pi^*}", "PPP relativa",
                     "la moneda del país que infla más se deprecia en la misma proporción: la "
                     "teoría cuantitativa (m34) exportada al tipo de cambio.",
                     fuente=Fuente(200, "397", 429, "Volviendo a ordenar la Ecuación (16.1) se obtiene",
                                   "PPA absoluta: E = PUS/PE"), numero="(16.1)",
                     relacion="algebra",
                     pasos="de la PPA absoluta (16.1), E = P/P*, dividida entre la del período anterior: "
                           "(P(t+1)/P(t))/(P*(t+1)/P*(t)) = (1 + π)/(1 + π*); (16.2) es su aproximación, π − π*",
                     notacion="US → país; E → extranjero"),
            Ecuacion("d_t = d_0\\,(1/2)^{t/vida}", "el desvío que muere lento",
                     "todo lo que UIP (m48), shocks y burbujas hacen al E de corto plazo, "
                     "medido como distancia al ancla — y su lenta agonía.",
                     fuente=Fuente(236, "72", 118, "approximately half of any PPP deviation still remains after four",
                                   "el desvío cae 15 % al año: 0,85^4 = 0,52"), numero="s. n.",
                     notacion="0,85^t → (1/2)^(t/vida)",
                     relacion="algebra",
                     pasos="la obra aplica 0,85^t y llama vida media al plazo en que queda la mitad; con una "
                           "vida media cualquiera, a^vida = 1/2 da a = (1/2)^(1/vida) y d = d0·a^t"),
        ],
        intuicion=("El PPP es la gravedad cambiaria: no explica ningún vuelo del "
                   "dólar de este mes, pero decide dónde aterrizan todos. La "
                   "lectura es doble: la depreciación TENDENCIAL es el diferencial de "
                   "inflación contra el resto del mundo, y todo lo demás es desvío que "
                   "tarda años en cerrarse."),
        equilibrio=("La senda E_ppp es el atractor (RER constante verificado "
                    "exacto); el desvío decae con la vida media declarada "
                    "(verificado). 'Equilibrio' aquí es una TENDENCIA, no un punto."),
        limitaciones=[
            "Vida media de años: para horizontes de política monetaria el PPP casi no informa (m48 manda a corto plazo).",
            "Harrod-Balassa-Samuelson: si los transables son más productivos, el tipo de cambio real de equilibrio se aprecia y el ancla misma se mueve (De Gregorio, 182, §9.1).",
            "Canastas distintas, bienes no transables y aranceles ensucian la comparación absoluta.",
        ],
        evolucion=("El PPP fija el largo plazo; m48 (UIP) toma el corto: tasas de "
                   "interés y expectativas. El overshooting de Dornbusch los une (De Gregorio, 182, "
                   "§20.3); m49 los pone dentro de la política; y m102 mira "
                   "el sol con datos del BCRP."),
        fuentes=[Fuente(200, "398", 430, "es igual a la diferencia entre las variaciones porcentuales de",
                        "la PPA relativa"),
                 Fuente(182, "404", 425, "una tendencia hacia PPP en el largo plazo",
                        "los desvíos largos y la vuelta lenta a la PPA")],
        graficos=[FuenteGrafica("reproduce", Fuente(200, "406", 438, "El gráfico muestra que la PPA relativa no explica el tipo de cambio",
                                       "E y la razón de precios en el tiempo"),
                                "Figura 16.2",
                                ejes="tiempo en abscisas; tipo de cambio y razón de niveles de precios en ordenadas",
                                como="Las dos series: el tipo de cambio y el que manda la razón de precios; aquí "
                                     "simuladas con un desvío que se cierra.")],
    ),
    escenarios=[
        Escenario("inflacion_cronica", "π local del 30% con ancla externa del 3%",
                  {"pi": 30.0},
                  "E_ppp pasa de 3.50 a 35.9 en 10 períodos, diez veces más: con "
                  "inflación crónica la depreciación no es opinión, es aritmética.",
                  cadena=["π ≫ π*", "los precios locales se disparan en dólares",
                          "el RER se apreciaría sin remedio", "E debe seguir al diferencial",
                          "depreciación tendencial inevitable"],
                  fuente=Fuente(200, "398", 430, "si el nivel de precios de Estados Unidos sube un 10 % en un año",
                                "más inflación, depreciación en la misma proporción")),
        Escenario("desvio_persistente", "vida media de 5 períodos",
                  {"vida": 5.0},
                  "a los 10 períodos aún queda un cuarto del desvío (3.75%): la "
                  "'gravedad' del PPP existe pero es débil.",
                  cadena=["shock desvía a E del PPP", "el arbitraje de bienes es lento",
                          "vida media larga", "años de sobre/subvaluación"],
                  fuente=Fuente(236, "72", 118, "economists would refer to this as a four-year half-life",
                                "medias vidas de varios años")),
        Escenario("monedas_ancladas", "ambos países con 3% de inflación",
                  {"pi": 3.0},
                  "E_ppp plano: dos anclas de m40 hacen un tipo de cambio sin "
                  "tendencia — todo lo que quede es ruido de corto plazo (m48).",
                  cadena=["π = π*", "sin diferencial", "E_ppp constante",
                          "el cambio flota alrededor de un nivel"],
                  fuente=Fuente(200, "398", 430, "es igual a la diferencia entre las variaciones porcentuales de",
                                "inflaciones iguales: E sin tendencia")),
    ],
    verificaciones=[
        Verificacion("E_ppp crece exactamente a (1+π)/(1+π*)", _v_crecimiento_exacto),
        Verificacion("sobre la senda PPP el RER es constante", _v_rer_constante_en_ppp),
        Verificacion("el desvío se hace mitad en su vida media", _v_semivida),
        Verificacion("sin diferencial no hay tendencia", _v_sin_diferencial),
    ],
    notas="La gravedad cambiaria: no explica el vuelo de este mes, pero decide dónde aterrizan todos.",
)

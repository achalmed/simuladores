"""simuladores/macro/modelos/nivel_09/m68_politica_contraciclica.py — política fiscal contracíclica (nivel 9).

Un ciclo determinista (brecha = A·sen(2πt/per)) y la regla de gasto de Jiménez (2010, pp. 84-87):
  G = G0 − g·Y     (φ es su g; φ < 0 es la regla procíclica, G = G0 + g·Y)
El multiplicador pasa de k = 1/[1 − (b − m)(1 − t)] a 1/[1/k + g] = k/(1 + k·g): el ciclo se atenúa en ese factor.
Con asimetría, el coeficiente de la regla en los booms es solo (1 − asim)·φ: se gasta en las malas y no se guarda en
las buenas. El gasto de la regla se financia con deuda: ΔB = f.

Procedencia: Jiménez (2010), en la biblioteca (Calibre 1001); calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _sendas(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    t = np.arange(T)
    brecha = p["A"] * np.sin(2 * np.pi * t / p["per"])
    g = np.where(brecha > 0, p["phi"] * (1 - p["asim"]), p["phi"])   # el boom no se ahorra entero
    estabilizada = brecha / (1 + p["mult"] * g)                      # k/(1 + k·g) en vez de k
    f = -g * estabilizada                                            # G − G0 = −g·Y, en desviaciones
    deuda = np.cumsum(f)
    return t, brecha, estabilizada, f, deuda


def _curvas(p):
    t, brecha, estab, f, deuda = _sendas(p)
    return {"lineas": {"brecha sin política": (t, brecha, config.GRIS),
                       "brecha estabilizada": (t, estab, config.AZUL2),
                       "deuda fiscal acumulada": (t, deuda, config.ROJO)},
            "anotacion": (f"regla: $G = G_0 - {p['phi']:.2f}\\,Y$, "
                          f"asimetría = {p['asim']:.1f}\n"
                          f"volatilidad: ×{1 / (1 + p['mult'] * p['phi']):.2f} "
                          f"(exacto con asimetría 0)\n"
                          f"deuda tras {int(p['T'])} períodos: {float(deuda[-1]):+.1f}")}


def _resultados(p):
    t, brecha, estab, f, deuda = _sendas(p)
    return {"razón de volatilidades (estab/original)": float(np.std(estab) / np.std(brecha)),
            "razón teórica 1/(1+mult·φ) (si asim=0)": 1 / (1 + p["mult"] * p["phi"]),
            "deuda acumulada al final": float(deuda[-1]),
            "gasto en recesiones (Σf⁻)": float(np.sum(f[brecha < 0])),
            "ahorro en booms (Σf⁺)": float(-np.sum(f[brecha > 0]))}


def _ecuaciones_calibradas(p):
    return [f"$G_t = G_0 - {p['phi']:.2f}\\,Y_t$",
            f"$brecha^{{estab}} = \\frac{{brecha}}{{1 + {p['mult']:.2f}\\times{p['phi']:.2f}}} "
            f"= {1 / (1 + p['mult'] * p['phi']):.2f}\\,brecha$",
            f"$\\Delta B_t = -{p['phi']:.2f}\\,brecha^{{estab}}_t$"]


_P0 = {"A": 3.0, "per": 8.0, "phi": 0.4, "mult": 0.7, "asim": 0.0, "T": 24.0}


def _v_estabilizacion_exacta():
    t, brecha, estab, f, deuda = _sendas(_P0)
    razon = float(np.std(estab) / np.std(brecha))
    teo = 1 / (1 + _P0["mult"] * _P0["phi"])
    return abs(razon - teo) < 1e-12, \
        (f"la volatilidad se reduce EXACTAMENTE a 1/(1+mult·φ) = {teo:.2f}: la regla "
         "simétrica es un atenuador lineal del ciclo")


def _v_simetria_gratis():
    t, brecha, estab, f, deuda = _sendas(_P0)
    return abs(float(deuda[-1])) < 1e-9, \
        ("con regla SIMÉTRICA y ciclos completos, la deuda acumulada es CERO exacto: "
         "la contracíclica bien hecha es un seguro, no un gasto")


def _v_ratchet():
    t, brecha, estab, f, deuda = _sendas(dict(_P0, asim=0.6))
    d1 = float(deuda[int(_P0["per"]) - 1])
    d2 = float(deuda[2 * int(_P0["per"]) - 1])
    d3 = float(deuda[3 * int(_P0["per"]) - 1])
    ok = d1 > 1e-9 and abs((d2 - d1) - d1) < 1e-9 and abs((d3 - d2) - d1) < 1e-9
    return ok, (f"con asimetría (no ahorrar el boom), la deuda sube en ESCALERA exacta "
                f"(+{d1:.1f} por ciclo): falta el superávit de los booms")


def _v_prociclico_amplifica():
    t, brecha, estab, f, deuda = _sendas(dict(_P0, phi=-0.3))
    razon = float(np.std(estab) / np.std(brecha))
    return razon > 1, (f"con φ<0 (gastar el boom, ajustar la recesión) la volatilidad se "
                       f"AMPLIFICA ×{razon:.2f}: la regla empuja en la dirección del ciclo")


MODELO = Modelo(
    id="m68", nivel=9,
    nombre="Política fiscal contracíclica",
    xlabel="Período $t$", ylabel="Brecha (%) · deuda (u.m.)",
    parametros=[
        Parametro("phi", _P0["phi"], -0.5, 1.0, 0.05, "Regla fiscal φ", grupo="regla",
                  definicion="el coeficiente g de G = G0 − gY: >0 contracíclica; <0 procíclica"),
        Parametro("asim", _P0["asim"], 0.0, 1.0, 0.1, "Asimetría (no ahorrar el boom)", grupo="regla",
                  definicion="el ratchet: gastar en las malas sin guardar en las buenas"),
        Parametro("mult", _P0["mult"], 0.2, 1.5, 0.05, "Multiplicador fiscal (m60)", grupo="estructura",
                  definicion="k = 1/[1 − (b − m)(1 − t)], sin la regla"),
        Parametro("A", _P0["A"], 1, 6, 0.5, "Amplitud del ciclo A", grupo="ciclo", unidad="%",
                  definicion="tamaño del ciclo sin política"),
        Parametro("per", _P0["per"], 4, 12, 1, "Período del ciclo", grupo="ciclo", unidad="períodos",
                  definicion="períodos que dura un ciclo completo"),
        Parametro("T", _P0["T"], 8, 48, 4, "Horizonte (múltiplo del período)", grupo="experimento",
                  unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Puede el fisco suavizar el ciclo sin acumular deuda, y qué pasa si la regla se cumple solo a "
                 "medias o al revés?",
        variables=[("φ", "la regla — signo y tamaño de la respuesta al ciclo"),
                   ("asim", "el ratchet — la mitad de la regla que la política no cumple"),
                   ("deuda acumulada", "el veredicto — cero si simétrica, escalera si no")],
        derivacion=[
            "k = \\frac{1}{1-(b-m)(1-t)}, \\quad G = G_0 - g\\,Y",
            "\\frac{\\Delta Y}{\\Delta I} = \\frac{1}{1-(b-m)(1-t)+g} = \\frac{k}{1+k\\,g}",
            "\\Delta B_t = f_t = -g\\,\\hat Y_t, \\quad simétrica \\Rightarrow \\sum f_t = 0 \\;(ciclos\\;completos)",
        ],
        contexto=("Gastar en la recesión y guardar en el boom atenúa el ciclo y deja la deuda donde estaba al "
                  "cerrar cada ciclo (Blanchard, 9910, p. 463: los déficits de las recesiones se compensan con "
                  "superávits en las expansiones). Lo contrario también existe: Jiménez (11061, p. 6) muestra "
                  "que, con metas de déficit, la inversión pública del Perú se recortaba en las caídas y "
                  "amplificaba las recesiones. Contra eso propone una regla de gasto contracíclica (1001, pp. "
                  "84-87), que es la de este modelo."),
        autores=("Jiménez (1001), las reglas de gasto contracíclica y procíclica; Mendoza (9912), la política "
                 "fiscal anticíclica; Blanchard (9910), la deuda a lo largo del ciclo; De Gregorio (182), los "
                 "estabilizadores automáticos."),
        supuestos=[
            "Ciclo determinista y regla lineal: permite ver por separado la regla contracíclica, la procíclica y "
            "la que se cumple a medias.",
            "El multiplicador k es constante: si es mayor en recesión (m70), la regla estabiliza más.",
            "Espacio fiscal disponible: la regla presupone el margen de m65 (sin colchón no hay contracíclica que valga).",
        ],
        ecuaciones=[
            Ecuacion("G = G_0 - g\\,Y",
                     "la regla de gasto",
                     "el gasto baja cuando el producto sube y sube cuando el producto baja; con el signo "
                     "contrario es procíclico.",
                     fuente=Fuente(1001, "84", 84, "monto determinado cuando el producto está aumentando y debe reducirse cuando el",
                                   "la regla G = G0 − gY"), numero="s. n.",
                     relacion="literal",
                     notacion="g → φ"),
            Ecuacion("\\frac{\\Delta Y}{\\Delta I} = \\frac{1}{1-(b-m)(1-t)+g}",
                     "el atenuador",
                     "la regla baja el multiplicador: el mismo golpe de la inversión mueve menos el "
                     "producto.",
                     fuente=Fuente(1001, "85", 85, "Estos valores cambian cuando se adopta la regla del gasto contracíclica",
                                   "multiplicador con y sin la regla"), numero="s. n.",
                     relacion="literal"),
            Ecuacion("brecha^{estab} = \\frac{brecha}{1 + mult\\,\\phi}",
                     "el ciclo con la regla",
                     "φ=0.4 con mult=0.7 recorta el 22% de la volatilidad.",
                     fuente=Fuente(1001, "86", 86, "Cuando el gasto es parte de una regla contracíclica, la reducción del producto",
                                   "el mismo choque con los dos multiplicadores"), numero="s. n.",
                     relacion="algebra",
                     pasos="el mismo choque ΔI da k·ΔI sin la regla y ΔI/(1/k + g) con ella; el cociente es 1/(1 "
                           "+ k·g)",
                     notacion="k → mult; g → φ"),
            Ecuacion("\\Delta B_t = f_t = G_t - G_0",
                     "la deuda de la regla",
                     "la simetría hace gratis el seguro; si el boom no se ahorra, cada ciclo deja un "
                     "peldaño de deuda.",
                     fuente=Fuente(9910, "457", 481, "La restricción presupuestaria del Gobierno relaciona la variación de la deuda pública",
                                   "ΔB = rB + (G − T)"), numero="(22.2)",
                     relacion="algebra",
                     pasos="en (22.2), con el presupuesto equilibrado en el producto potencial y sin intereses "
                           "ni cambios en T, ΔB = G − T = G − G0, en desviaciones"),
        ],
        intuicion=("La regla contracíclica es un seguro: la prima (ahorrar el boom) se paga cuando nadie ve el "
                   "riesgo, y el siniestro (la recesión) llega cuando ya no hay tiempo de asegurarse. Gastar en "
                   "las malas sin guardar en las buenas es conducir sin pagar primas: la escalera de deuda del "
                   "gráfico es la factura."),
        equilibrio=("Con regla simétrica el ciclo se atenúa y la deuda de cada ciclo completo es cero (ambos "
                    "verificados). Con asimetría la deuda sube el mismo peldaño en cada ciclo, sin estado "
                    "estacionario, y m64 espera al final de la escalera."),
        limitaciones=[
            "Rezagos de implementación: la discrecional suele llegar tarde (el ciclo ya giró) — los estabilizadores automáticos (m66) no tienen ese problema.",
            "La brecha se mide con niebla (m16): reglas sobre brechas mal medidas pueden ser procíclicas sin querer.",
            "El multiplicador es constante: m70 muestra que es mayor cuando la tasa no frena.",
        ],
        evolucion=("Define la política fiscal bien hecha para que m69 examine la mal hecha (ajustar en la "
                   "recesión) y m70 aporte de qué depende el multiplicador. El caso peruano es m107-m108."),
        fuentes=[Fuente(9912, "48", 48, "compensar las inevitables fluctuaciones de la inversión privada",
                        "la política fiscal anticíclica"),
                 Fuente(182, "151", 172, "los estabilizadores más importantes son los programas sociales ligados al desempleo",
                        "los estabilizadores que actúan como la regla")],
        graficos=[FuenteGrafica("deriva", Fuente(1001, "86", 86, "Cuando el gasto es parte de una regla contracíclica, la reducción del producto",
                                       "el choque con y sin la regla"),
                                "s. n. · el atenuador",
                                ejes="tiempo en abscisas; brecha y deuda en ordenadas",
                                como="La senda sin regla y la senda con la regla, que es la primera dividida entre 1 + "
                                     "k·g; y la deuda que acumula el gasto de la regla. La FIGURA 17-1 de Dornbusch y "
                                     "otros (746, p. 418) dibuja el caso con demoras, que aquí no se modela.",
                                busqueda=[1001, 746, 9910, 1052])],
        referencias=[],
    ),
    escenarios=[
        Escenario("seguro_bien_pagado", "regla simétrica más activa: φ=0.6, asimetría 0",
                  {"phi": 0.6, "asim": 0.0},
                  "el ciclo se atenúa 30% y la deuda vuelve a cero en cada ciclo completo: la regla no cuesta si "
                  "se cumple entera.",
                  cadena=["recesión: la regla gasta", "boom: la regla AHORRA lo mismo",
                          "el ciclo se atenúa ×1/(1+mult·φ)", "Σf = 0 por ciclo",
                          "seguro sin prima neta"],
                  fuente=Fuente(9910, "463", 487, "expansiones, a fin de que la deuda no aumente continuamente",
                                "simétrica: la deuda no sube")),
        Escenario("pecado_prociclico", "φ = −0.3: gastar el boom, ajustar la recesión",
                  {"phi": -0.3},
                  "la volatilidad se amplifica ×1.27: el gasto empuja en la dirección del ciclo. Con el ciclo "
                  "simétrico la deuda vuelve a cero; el costo es la inestabilidad.",
                  cadena=["boom: se gasta más", "recesión: se ajusta",
                          "la política empuja en la dirección del ciclo", "volatilidad amplificada ×1.27"],
                  fuente=Fuente(11061, "6", 6, "con un comportamiento procíclico que amplifica las",
                                "la política procíclica amplifica el ciclo")),
        Escenario("ratchet", "gastar en las malas sin guardar en las buenas (asim=0.6)",
                  {"asim": 0.6},
                  "el ciclo se atenúa menos (16% en vez de 22%) y la deuda sube 1.2 en cada ciclo, en escalera: "
                  "3.7 tras tres.",
                  cadena=["recesión: la regla gasta completa (6.8)",
                          "boom: el coeficiente baja al 40% y se guarda 3.1", "Σf > 0 cada ciclo",
                          "escalera de deuda", "el margen de m65 se reduce ciclo a ciclo"],
                  fuente=Fuente(9910, "463", 487, "expansiones, a fin de que la deuda no aumente continuamente",
                                "sin los superávits, la deuda sube en cada ciclo")),
    ],
    verificaciones=[
        Verificacion("atenuación exacta 1/(1+mult·φ)", _v_estabilizacion_exacta),
        Verificacion("regla simétrica ⇒ deuda de ciclo CERO", _v_simetria_gratis),
        Verificacion("ratchet ⇒ escalera de deuda exacta", _v_ratchet),
        Verificacion("procíclica ⇒ amplifica el ciclo", _v_prociclico_amplifica),
    ],
    notas="Simétrica, la regla no deja deuda; a medias, la deuda sube en escalera; al revés, amplifica el ciclo.",
)

"""simuladores/macro/modelos/nivel_06/m38_regla_taylor.py — la regla de Taylor (nivel 6, ancla).

  i = r* + π + φ_π(π − π*) + φ_y·brecha
La política monetaria como FUNCIÓN DE REACCIÓN: ante inflación alta o
sobrecalentamiento, la tasa nominal sube MÁS que uno a uno con π (principio
de Taylor: 1+φ_π > 1), de modo que la tasa REAL se endurece y estabiliza.
El nivel 12 (m100) la contrasta con la tasa de referencia del BCRP.

Procedencia: Mankiw (pp. 598-600 y 629-630), en la biblioteca (las citas, en
la ficha); calibración: la de Taylor (1993), r* = π* = 2 y φ_π = φ_y = 0.5.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _i(p, pi=None, brecha=None):
    pi = p["pi"] if pi is None else pi
    brecha = p["brecha"] if brecha is None else brecha
    return p["r_nat"] + pi + p["phi_pi"] * (pi - p["pi_meta"]) + p["phi_y"] * brecha


def _curvas(p):
    pi = np.linspace(-1, 10, 200)
    regla = _i(p, pi=pi)
    neutral = p["r_nat"] + pi
    return {"lineas": {"regla: $i(\\pi)$ con tu brecha": (pi, regla, config.AZUL2),
                       "postura neutral: $i = r^* + \\pi$": (pi, neutral, config.GRIS)},
            "equilibrio": (p["pi"], float(_i(p))),
            "puntos": [(p["pi_meta"], p["r_nat"] + p["pi_meta"],
                        f"meta: $(\\pi^*, r^*{{+}}\\pi^*)$")],
            "anotacion": (f"$i = {float(_i(p)):.2f}\\%$ → tasa real $= {float(_i(p)) - p['pi']:.2f}\\%$\n"
                          f"pendiente $= 1+\\phi_\\pi = {1 + p['phi_pi']:.2f}$: "
                          + ("cumple el principio de Taylor\n" if p["phi_pi"] > 1e-9
                             else "no cumple el principio de Taylor\n") +
                          "sobre la línea gris = apretar; debajo = estimular")}


def _resultados(p):
    i = float(_i(p))
    return {"tasa recomendada i (%)": i,
            "tasa real implícita i−π (%)": i - p["pi"],
            "postura vs neutral (pp)": i - (p["r_nat"] + p["pi"]),
            "respuesta a +1pp de π (di/dπ)": 1 + p["phi_pi"],
            "respuesta a +1pp de brecha": p["phi_y"]}


def _ecuaciones_calibradas(p):
    return [f"$i = {p['r_nat']:.1f} + {p['pi']:.1f} + {p['phi_pi']:.2f}\\,({p['pi']:.1f}-{p['pi_meta']:.1f}) "
            f"+ {p['phi_y']:.2f} \\times {p['brecha']:.1f}$",
            f"$i = {float(_i(p)):.2f}\\%, \\quad i-\\pi = {float(_i(p)) - p['pi']:.2f}\\%$",
            f"$1 + \\phi_\\pi = {1 + p['phi_pi']:.2f}$"]


_P0 = {"pi": 4.0, "brecha": 0.0, "pi_meta": 2.0, "r_nat": 2.0,
       "phi_pi": 0.5, "phi_y": 0.5}


def _v_principio_taylor():
    d = float(_i(_P0, pi=5.0) - _i(_P0, pi=4.0))
    return abs(d - (1 + _P0["phi_pi"])) < 1e-12 and d > 1, \
        (f"di/dπ = {d:.2f} > 1: ante más inflación la tasa REAL sube — sin este "
         "principio la regla desestabiliza (valida la espiral de m14)")


def _v_neutral_en_meta():
    i = float(_i(_P0, pi=_P0["pi_meta"], brecha=0.0))
    return abs(i - (_P0["r_nat"] + _P0["pi_meta"])) < 1e-12, \
        f"en (π=π*, brecha=0) la regla da exactamente la tasa neutral r*+π* = {i:.1f}%"


def _v_zlb():
    i = float(_i(_P0, pi=0.5, brecha=-5.0))
    return i < 1.0, (f"recesión profunda con π baja pide i = {i:.2f}%: la regla choca con el "
                     "piso de m12 — el ZLB es el límite operativo de Taylor")


def _v_real_endurece():
    reales = [float(_i(_P0, pi=x)) - x for x in (2.0, 4.0, 6.0)]
    return reales[0] < reales[1] < reales[2], \
        (f"la tasa real sube con π ({reales[0]:.1f} → {reales[1]:.1f} → {reales[2]:.1f}%): "
         "apretar de verdad, no solo nominalmente")


MODELO = Modelo(
    id="m38", nivel=6,
    nombre="Regla de Taylor",
    xlabel="Inflación $\\pi$ (%)", ylabel="Tasa de política $i$ (%)",
    parametros=[
        Parametro("pi", _P0["pi"], -1, 10, 0.5, "Inflación observada π (%)", grupo="situación",
                  definicion="lo que el banco central ve al decidir", unidad="%"),
        Parametro("brecha", _P0["brecha"], -6, 6, 0.5, "Brecha del producto (%)", grupo="situación",
                  definicion="la de m16 — con toda su incertidumbre de medición", unidad="%"),
        Parametro("phi_pi", _P0["phi_pi"], 0.0, 1.5, 0.05, "Respuesta a inflación φ_π", grupo="preferencias",
                  definicion="cuánto extra (sobre 1:1) responde la tasa a π"),
        Parametro("phi_y", _P0["phi_y"], 0.0, 1.5, 0.05, "Respuesta a la brecha φ_y", grupo="preferencias",
                  definicion="cuánto pesa estabilizar actividad"),
        Parametro("pi_meta", _P0["pi_meta"], 0, 5, 0.5, "Meta de inflación π* (%)", grupo="régimen",
                  definicion="el ancla del régimen (m40)", unidad="%"),
        Parametro("r_nat", _P0["r_nat"], 0, 4, 0.25, "Tasa natural r* (%)", grupo="régimen",
                  definicion="la real de equilibrio — NO observable", unidad="%"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo decide un banco central su tasa — y por qué debe responder más que uno a uno a la inflación?",
        variables=[("i", "tasa de política nominal — el instrumento (m39)"),
                   ("π, brecha", "el estado de la economía — los insumos"),
                   ("φ_π, φ_y", "las preferencias del banco central — su 'personalidad'"),
                   ("r*, π*", "los anclajes del régimen — r* no se observa, π* se anuncia")],
        derivacion=["i = r^* + \\pi + \\phi_\\pi(\\pi - \\pi^*) + \\phi_y\\,\\tilde{y}",
                    "\\frac{di}{d\\pi} = 1 + \\phi_\\pi > 1 \\;\\;(principio\\;de\\;Taylor)",
                    "\\Rightarrow \\frac{d(i-\\pi)}{d\\pi} = \\phi_\\pi > 0: \\;la\\;REAL\\;endurece"],
        contexto=("Taylor (1993) propuso una fórmula simple, con φ_π=φ_y=0.5, que se parece a lo que hizo la Fed "
                  "(Mankiw, p. 600). Responder MENOS que 1:1 a la inflación deja caer la tasa real y alimenta la "
                  "espiral de m14: en la regla estimada antes de Volcker (1960-1978) el coeficiente de la inflación "
                  "es −0,14; desde 1979, 0,72 (Mankiw, p. 629). m100 la contrastará con datos del BCRP."),
        autores=("Taylor (1993) y las estimaciones de Clarida, Galí y Gertler, por Mankiw (pp. 600 y 629)."),
        supuestos=[
            "r* y la brecha son observables al decidir — FALSO en tiempo real.",
            "Respuesta lineal y simétrica (subidas y bajadas iguales; sin ZLB dentro de la regla).",
            "El instrumento es la tasa nominal de corto plazo y su transmisión funciona (m39, m10).",
        ],
        ecuaciones=[
            Ecuacion("i = r^* + \\pi + \\phi_\\pi(\\pi-\\pi^*) + \\phi_y\\,\\tilde{y}", "la función de reacción",
                     "los dos primeros términos mantienen la real neutral; los dos últimos son la medicina: extra de "
                     "tasa por inflación desviada y por brecha.",
                     fuente=Fuente(1052, "598", 599, "basado en la inflación y la producción utilizando la regla siguiente",
                                   "it = πt + ρ + θπ(πt − πt*) + θY(Yt − Ȳt)"), numero="s. n.",
                     relacion="literal",
                     notacion="ρ → r*; θπ → φπ; θY → φy; Yt − Ȳt → ỹ (en %)"),
            Ecuacion("1 + \\phi_\\pi > 1", "el principio de Taylor",
                     "la frontera entre estabilizar y desestabilizar: con φ_π<0 la real CAE cuando π sube — el banco "
                     "central acomodaticio de los 70 en una desigualdad.",
                     fuente=Fuente(1052, "629", 630, "debe responder a un aumento de la inflación con una subida incluso mayor del tipo",
                                   "di/dπ = 1 + φπ > 1"), numero="s. n.",
                     relacion="algebra",
                     pasos="derivada de it = πt + ρ + θπ(πt − πt*) + θY(Yt − Ȳt) respecto de πt, 1 + θπ, con θπ > 0",
                     notacion="θπ → φπ"),
        ],
        intuicion=("La regla es un termostato con dos sensores: si la casa se calienta (π sobre la meta, brecha "
                   "positiva), enfría MÁS que proporcionalmente; el gráfico lo muestra como la distancia creciente "
                   "entre la regla y la línea neutral a la derecha de la meta. Además hace predecible al banco "
                   "central, y eso ayuda a anclar las expectativas (m40-m41)."),
        equilibrio=("En (π*, 0) la regla se posa en la neutral r*+π* (verificado exacto): el régimen descansa donde "
                    "su meta se cumple. El papel del principio en la dinámica se ve en m56."),
        limitaciones=[
            "r* y la brecha se miden con error: Orphanides explica la inflación de los 70 por un producto natural "
            "mal medido, no por una regla distinta (Romer, p. 566).",
            "El piso de cero la rompe por abajo (verificado: con π = 0.5 y brecha −5 pide i = −0.75%): allí manda "
            "m12.",
            "No ve estabilidad financiera ni tipo de cambio, que importan en una economía abierta.",
        ],
        evolucion=("La regla es el puente al régimen completo: m39 muestra el instrumento que la implementa "
                   "(corredor), m40 el ancla que la rodea (metas), m41 por qué ATARSE a una regla vence a la "
                   "discreción, y m56 la mete dentro del modelo nuevo keynesiano de 3 ecuaciones. En el nivel 12, "
                   "m100 la contrasta con datos del BCRP."),
        fuentes=[Fuente(1052, "600", 601, "una sencilla regla para establecer el tipo de los fondos federales",
                        "la regla de Taylor con 0,5 y 0,5; la obra mide la brecha con el signo opuesto")],
        graficos=[FuenteGrafica("deriva", Fuente(1052, "598", 599, "basado en la inflación y la producción utilizando la regla siguiente",
                                "it = πt + ρ + θπ(πt − πt*) + θY(Yt − Ȳt)"),
                                "s. n. · la regla",
                                ejes="inflación en abscisas; tasa nominal en ordenadas",
                                como="La regla con pendiente 1 + φπ y la recta r* + π, que se cortan en la meta. La "
                                     "Figure 15.11 de 247 (p. 574) dibuja la misma regla con piso en cero y su "
                                     "segundo cruce: aquí la regla no lleva piso, y se toma solo su idea.",
                                busqueda=[247, 1052, 182])],
    ),
    escenarios=[
        Escenario("brote_inflacionario", "π salta de 4% a 6% con brecha cero",
                  {"pi": 6.0},
                  "la regla pide i=10%: +2pp de π → +3pp de tasa — la real sube 1pp; "
                  "eso es 1+φ_π>1 trabajando.",
                  cadena=["↑π", "π−π* se abre", "i sube MÁS que π (1+φ_π)",
                          "↑ tasa real", "↓DA (m10/m23)", "π cede hacia la meta"],
                  fuente=Fuente(1052, "600", 601, "Por cada punto porcentual en que aumenta la inflación por encima del 2 por",
                                "el tipo real sube 0,5 por punto de inflación")),
        Escenario("recesion_con_deflacion", "brecha −4% y π en 0.5%",
                  {"pi": 0.5, "brecha": -4.0},
                  "la regla pide i=−0.25%: ya bajo el piso — la frontera con la "
                  "trampa (m12) donde Taylor deja de bastar.",
                  cadena=["brecha ≪ 0 y π ≈ 0", "la regla pide tasa mínima",
                          "i roza el ZLB", "si pide i<0: territorio m12",
                          "entran las políticas no convencionales"],
                  fuente=Fuente(1052, "600", 601, "la regla de Taylor puede recomendar un tipo de interés nominal negativo",
                                "inflación y producción bajas: tipo negativo")),
        Escenario("sobrecalentamiento", "brecha +3% con π = 5%",
                  {"pi": 5.0, "brecha": 3.0},
                  "i=10%, con la real en 5%: los dos sensores suman (+3 pp sobre la neutral, 1.5 de cada uno).",
                  cadena=["π y brecha altos a la vez", "ambos términos suman",
                          "i muy sobre la neutral", "frenazo deliberado de la DA"],
                  fuente=Fuente(1052, "600", 601, "Por cada punto porcentual en que el PIB real aumenta por encima de su tasa",
                                "las dos respuestas a la vez")),
        Escenario("banco_acomodaticio", "φ_π = 0: la tasa solo acompaña a la inflación",
                  {"phi_pi": 0.0},
                  "di/dπ = 1: la real NUNCA sube con π (queda en 2%) — el termostato roto que convalida la espiral "
                  "de m14. La regla estimada antes de Volcker quedaba aún por debajo (−0,14).",
                  cadena=["φ_π = 0", "i sube solo 1:1 con π", "tasa real constante",
                          "la inflación no encuentra freno", "espiral de m14 convalidada"],
                  fuente=Fuente(1052, "630", 631, "el Fed del periodo anterior a Volcker no respondió con la suficiente energía a la",
                                "θπ estimado de −0,14 en 1960-1978 (p. 629)")),
    ],
    verificaciones=[
        Verificacion("principio de Taylor: di/dπ = 1+φ_π > 1", _v_principio_taylor),
        Verificacion("en la meta, la regla da la tasa neutral exacta", _v_neutral_en_meta),
        Verificacion("recesión profunda empuja al ZLB (frontera con m12)", _v_zlb),
        Verificacion("la tasa REAL endurece con la inflación", _v_real_endurece),
    ],
    notas="El termostato de la macro: 1+φ_π>1 separa la regla que estabiliza de la que no. m100 la contrastará con "
          "datos del BCRP.",
)

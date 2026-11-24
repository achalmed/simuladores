"""simuladores/macro/modelos/nivel_11/m92_recesion_inflacion.py — recesión con inflación (nivel 11).

La AD-AS dinámica de Mankiw (cap. 15) con dos choques: uno de oferta, v > 0, que sube la inflación y baja la
producción, y un enfriamiento de demanda, ε < 0, que baja las dos. La inflación del período sale de las dos curvas:

  π_t = [π_{t-1} + λα·π* + λ·d_t + s_t] / (1 + λα)

El diagnóstico se lee en cómo se mueven juntas: si la inflación sube con la brecha negativa, es oferta; si baja con
ella, es demanda, y la inercia la mantiene por debajo de la meta después de que la brecha se cierra.

Procedencia: las obras citadas en la ficha, en la biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_11 import _episodio
import config


def _episodio_rec(p):
    T = int(round(p["T"]))
    # componente de oferta (persistente) y de demanda (colapso tardío)
    s = _episodio.pulso(T, 2, p["oferta"], decae=0.2)
    d = _episodio.pulso(T, 3, -p["enfriamiento"], decae=0.15)
    t, pi, Y = _episodio.simular(d, s, p["alpha"], p["lam"])
    return t, pi, Y


def _curvas(p):
    t, pi, Y = _episodio_rec(p)
    return {"lineas": {"brecha $Y_t - Y^*$ (%)": (t, Y - 100.0, config.AZUL2),
                       "inflación $\\pi_t$ (%)": (t, pi, config.ROJO),
                       "cero": (t, np.zeros(len(t)), config.GRIS)},
            "anotacion": (f"oferta {p['oferta']:+.1f}, enfriamiento {p['enfriamiento']:.1f}\n"
                          f"π pico {float(pi.max()):.1f}% con Y mín {float(Y.min()):.1f}\n"
                          "oferta: suben π y brecha negativa; demanda: bajan juntas")}


def _resultados(p):
    t, pi, Y = _episodio_rec(p)
    return {"pico de inflación (%)": float(pi.max()),
            "caída de producto (índice)": float(Y.min()) - 100,
            "inflación al final": float(pi[-1]),
            "¿inflación baja tarde? (demanda)": float(pi[-1]) - float(pi.max()),
            "coincidencia recesión-inflación": float(pi.max() * abs(Y.min() - 100))}


def _ecuaciones_calibradas(p):
    k = 1 + p["lam"] * p["alpha"]
    return [f"$Y_t = 100 - {p['alpha']:.1f}\\,(\\pi_t - 2) + d_t$, $d_3 = {-p['enfriamiento']:+.1f}$",
            f"$\\pi_t = \\pi_{{t-1}} + {p['lam']:.2f}\\,(Y_t - 100) + s_t$, $s_2 = {p['oferta']:+.1f}$",
            f"$\\pi_t = (\\pi_{{t-1}} + {p['lam'] * p['alpha'] * 2:.2f} + {p['lam']:.2f}\\,d_t + s_t)/{k:.2f}$"]


_P0 = {"oferta": 2.0, "enfriamiento": 4.0, "alpha": 1.0, "lam": 0.5, "T": 16.0}


def _v_recesion_con_inflacion():
    t, pi, Y = _episodio_rec(_P0)
    return float(pi.max()) > 2.0 and float(Y.min()) < 100, \
        (f"producción de {float(Y.min()):.1f} con inflación de hasta {float(pi.max()):.1f}%: "
         "la combinación que pide diagnóstico")


def _v_oferta_pura_estanflacion():
    t, pi, Y = _episodio_rec(dict(_P0, oferta=3.0, enfriamiento=0.0))
    return float(pi.max()) > 2.0 and float(Y.min()) < 100, \
        (f"con oferta de 3 y sin enfriamiento, inflación de {float(pi.max()):.1f}% y producción de "
         f"{float(Y.min()):.1f}: las dos por el mismo choque (m24)")


def _v_demanda_desinfla_tarde():
    t, pi, Y = _episodio_rec(dict(_P0, oferta=0.0, enfriamiento=6.0))
    return float(pi[-1]) < float(pi.max()), \
        (f"con enfriamiento de 6 la inflación baja de {float(pi.max()):.1f} a {float(pi.min()):.1f} y al final "
         f"sigue en {float(pi[-1]):.1f}, aunque la brecha ya se cerró: inercia (m14)")


def _v_inercia_persiste():
    t, pi, Y = _episodio_rec(dict(_P0, lam=0.2))
    t2, pi2, Y2 = _episodio_rec(dict(_P0, lam=0.9))
    return float(pi.sum()) > float(pi2.sum()), \
        (f"la inflación acumulada es {float(pi.sum()):.1f} con λ = 0.2 y {float(pi2.sum()):.1f} con λ = 0.9: "
         "con Phillips plana tarda más en ceder (m14)")


MODELO = Modelo(
    id="m92", nivel=11,
    nombre="Recesión con inflación",
    xlabel="Período $t$ (trimestres)", ylabel="Brecha e inflación (%)",
    parametros=[
        Parametro("oferta", _P0["oferta"], 0, 4, 0.5, "Componente de oferta", grupo="diagnóstico",
                  definicion="choque de costos s en el período 2 (m19)", unidad="pp"),
        Parametro("enfriamiento", _P0["enfriamiento"], 0, 8, 0.5, "Enfriamiento de demanda",
                  grupo="diagnóstico", definicion="caída de la demanda en el período 3: −d (m18)",
                  unidad="u. de índice"),
        Parametro("alpha", _P0["alpha"], 0.3, 2, 0.1, "Dureza de la regla α", grupo="estructura",
                  definicion="cuánto baja la demanda por cada punto de inflación sobre la meta"),
        Parametro("lam", _P0["lam"], 0.2, 1, 0.05, "Pendiente de Phillips λ", grupo="estructura",
                  definicion="puntos de inflación por cada punto de brecha"),
        Parametro("T", _P0["T"], 10, 24, 1, "Trimestres simulados", grupo="experimento", unidad="trimestres",
                  definicion="cuántos trimestres se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("Una recesión con inflación alta, ¿viene de la oferta o de la demanda? ¿Cómo se lee en "
         "las dos series?"),
        variables=[
            ("s_t", "el choque de oferta: sube π y baja Y (m19, m24)"),
            ("d_t", "el choque de demanda: aquí negativo, baja π y Y (m18)"),
            ("π_{t−1}", "la inercia: la inflación de ayer se hereda (m14)"),
        ],
        derivacion=[
            "Y_t = \\bar Y - \\alpha(\\pi_t-\\pi^*) + d_t \\quad (DAD)",
            "\\pi_t = \\pi_{t-1} + \\lambda(Y_t-\\bar Y) + s_t \\quad (OAD)",
            "\\pi_t = \\frac{\\pi_{t-1}+\\lambda\\alpha\\pi^*+\\lambda d_t+s_t}{1+\\lambda\\alpha}",
            ("\\frac{\\partial\\pi_t}{\\partial s_t} = \\frac{1}{1+\\lambda\\alpha} > 0, \\quad \\frac{\\partial"
             " Y_t}{\\partial s_t} = -\\frac{\\alpha}{1+\\lambda\\alpha} < 0"),
            ("\\frac{\\partial\\pi_t}{\\partial d_t} = \\frac{\\lambda}{1+\\lambda\\alpha} > 0, \\quad "
             "\\frac{\\partial Y_t}{\\partial d_t} = \\frac{1}{1+\\lambda\\alpha} > 0"),
        ],
        contexto=("Mankiw llama estanflación a la combinación de estancamiento económico e inflación, y "
         "distingue dos causas de que la inflación cambie. La de costes: una perturbación negativa"
         " de la oferta la sube mientras baja la producción. La de demanda: el paro cíclico la "
         "presiona, al alza si es bajo y a la baja si es alto. A las dos se suma la inercia: la "
         "inflación depende de la pasada, y si el banco central frena de repente la demanda, el "
         "elevado paro de la recesión reduce la inflación y la inflación esperada. El modelo pone "
         "los dos choques en la AD-AS dinámica y deja ver su huella: con oferta, la inflación sube"
         " mientras la brecha es negativa; con un enfriamiento de demanda, bajan juntas, y la "
         "inflación tarda en volver a la meta cuando la brecha ya se cerró."),
        autores=("Mankiw (la demanda y la oferta agregadas dinámicas y la curva de Phillips con inercia). "
         "El diagnóstico reúne m14, m18, m19 y m24."),
        supuestos=[
            "Dos choques separables: en una economía real llegan mezclados, y separarlos es el problema.",
            ("La inflación esperada es la pasada (OAD): con expectativas ancladas (m42) la inercia "
             "sería menor."),
            ("La economía parte de la meta, con inflación de 2 % y brecha cero: el enfriamiento la "
             "baja desde ahí, no desde una inflación alta."),
            ("El choque de oferta empieza en el período 2 y el de demanda en el 3, y los dos se apagan"
             " geométricamente (20 % y 15 % por período)."),
        ],
        ecuaciones=[
            Ecuacion("Y_t = \\bar Y - \\frac{\\alpha\\theta_\\pi}{1+\\alpha\\theta_Y}(\\pi_t-\\pi^*) + \\frac{1}{1+\\alpha\\theta_Y}\\,\\varepsilon_t",
                     "la demanda agregada dinámica",
                     "más inflación lleva al banco central a subir la tasa real y la demanda baja; ε es el "
                     "choque de demanda.",
                     fuente=Fuente(1052, "606", 607, "En palabras, establece que la produc",
                                   "(DAD)"), numero="(DAD)",
                     relacion="literal",
                     notacion="αθπ/(1 + αθY) → α; ε/(1 + αθY) → d"),
            Ecuacion("\\pi_t = \\pi_{t-1} + \\phi\\,(Y_t-\\bar Y) + v_t",
                     "la oferta agregada dinámica",
                     "la inflación de ayer se hereda; la brecha y el choque de costos la mueven.",
                     fuente=Fuente(1052, "608", 609, "En cualquier periodo t, estas ecuaciones determinan conjuntamente dos varia",
                                   "(OAD)"), numero="(OAD)",
                     relacion="literal",
                     notacion="φ → λ; v → s"),
            Ecuacion("\\pi_t = \\frac{\\pi_{t-1} + \\lambda\\alpha\\pi^* + \\lambda d_t + s_t}{1+\\lambda\\alpha}",
                     "la inflación del período",
                     "cada período salen juntas la inflación y la producción: los costos suben π y bajan "
                     "Y; la demanda las mueve en el mismo sentido.",
                     fuente=Fuente(1052, "608", 609, "En cualquier periodo t, estas ecuaciones determinan conjuntamente dos varia",
                                   "(DAD) y (OAD) juntas"), numero="(OAD)",
                     relacion="algebra",
                     pasos="se lleva (DAD) a (OAD): π = π(−1) − λα(π − π*) + λd + s, y se despeja π"),
        ],
        intuicion=("El mismo síntoma tiene dos causas, y la huella las separa. Un choque de oferta de 3 "
         "puntos, solo, lleva la inflación a 5.2 % con la producción 3.2 puntos bajo su nivel "
         "natural: suben y bajan por la misma perturbación. Un enfriamiento de demanda de 6, solo,"
         " hunde la producción 4.0 puntos y lleva la inflación de 2 % a −1.5 %; la brecha se "
         "cierra en pocos períodos, pero al final la inflación sigue en 0.9 %, por la inercia. Con"
         " los dos a la vez, como en la base, la inflación llega a 3.3 % y la producción cae 4.6 "
         "puntos: recesión con inflación, sin que una sola causa la explique."),
        equilibrio=("Los dos choques se apagan y la economía vuelve a la meta y al nivel natural; con λ bajo "
         "la inflación tarda más (comprobado)."),
        limitaciones=[
            "El diagnóstico real usa más series (expectativas, salarios): aquí hay dos.",
            ("La inercia es la de expectativas adaptativas (OAD): con expectativas ancladas la "
             "dinámica es otra (m42, m93)."),
            "Calibración ilustrativa: no reproduce ningún episodio.",
        ],
        evolucion=("Es el diagnóstico que m93 (la estanflación de los setenta) y m81 ponen en casos. Combina"
         " m14 (inercia), m19 (oferta) y m18 (demanda); para el Perú, m113 mira la inflación "
         "importada."),
        fuentes=[Fuente(1052, "426", 427, "porque combina un estancamiento económico",
                        "la firma de oferta"),
                 Fuente(1052, "565", 566, "que establece que la inflación depende de la inflación pasada, del paro cíclico",
                        "la inercia: la inflación que cede tarde")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "613", 614, "La respuesta dinámica a una perturbación de la oferta",
                                       "paneles b) y d)"),
                                "Figura 15.7",
                                ejes="tiempo en abscisas; producción e inflación en ordenadas",
                                como="La producción bajo su nivel natural con inflación alta, en un eje y con la "
                                     "producción como brecha; se añade un enfriamiento de demanda.")],
    ),
    escenarios=[
        Escenario("estanflacion_oferta", "choque de oferta de 3, sin enfriamiento",
                  {"oferta": 3.0, "enfriamiento": 0.0},
                  ("la inflación llega a 5.2% y la producción cae 3.2 puntos: las dos por el mismo choque. "
                   "La regla elimina la inflación poco a poco, a costa de una desaceleración prolongada."),
                  cadena=["choque de costos (m19)",
                          "sube la inflación",
                          "el banco central sube la tasa real",
                          "baja la producción: −3.2",
                          "la inflación cede poco a poco"],
                  fuente=Fuente(1052, "614", 615, "Una perturbación de la oferta provoca una subida de la inflación",
                                "oferta pura")),
        Escenario("fin_de_ciclo", "enfriamiento de demanda de 6, sin oferta",
                  {"oferta": 0.0, "enfriamiento": 6.0},
                  ("la producción cae 4.0 puntos y la inflación baja de 2% a −1.5%; la brecha se cierra en "
                   "pocos períodos y al final la inflación sigue en 0.9%: la inercia (m14)."),
                  cadena=["se frena la demanda",
                          "producción −4.0",
                          "la inflación baja con la brecha",
                          "la inflación baja se hereda (m14)",
                          "al final, 0.9%: aún bajo la meta"],
                  fuente=Fuente(1052, "566", 567, "Si el banco central frenara de repente el crecimiento del",
                                "inercia: recesión con inflación heredada")),
        Escenario("mezcla_2022", "los dos y más fuertes: oferta 2.5 + enfriamiento 5",
                  {"oferta": 2.5, "enfriamiento": 5.0},
                  ("la inflación llega a 3.7% y la producción cae 5.8 puntos: el choque de oferta sube la "
                   "inflación un período antes de que la demanda la baje, y el diagnóstico no es claro."),
                  cadena=["choque de oferta: inflación 3.7%",
                          "un período después, se enfría la demanda",
                          "producción −5.8",
                          "la inflación cede",
                          "dos causas, un solo síntoma"],
                  fuente=Fuente(1052, "566", 567, "El tercer término, v, muestra que la inflación también aumenta y disminuye",
                                "demanda y oferta a la vez")),
    ],
    verificaciones=[
        Verificacion("recesión con inflación (el síntoma)", _v_recesion_con_inflacion),
        Verificacion("oferta pura: sube la inflación y cae la producción (m24)", _v_oferta_pura_estanflacion),
        Verificacion("enfriamiento de demanda: la inflación baja y tarda en volver (m14)", _v_demanda_desinfla_tarde),
        Verificacion("con λ menor la inflación tarda más en ceder", _v_inercia_persiste),
    ],
    notas=("Un síntoma, dos causas: con oferta la inflación sube mientras cae la producción; con "
     "demanda bajan juntas."),
)

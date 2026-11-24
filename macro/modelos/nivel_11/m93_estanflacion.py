"""simuladores/macro/modelos/nivel_11/m93_estanflacion.py — estanflación: el episodio de los 70 (nivel 11).

Dos choques de oferta seguidos, como los del petróleo de 1973-1974 y 1979-1981 que cuenta Mankiw, sobre la curva de
Phillips con inercia de De Gregorio (21.6). El mismo par de choques deja sendas muy distintas según cuánto de la
inflación de ayer se hereda (1 − θ) y cuánto deja subir la demanda el banco central (el acomodo):

  π_t = θ·π* + (1 − θ)·π_{t-1} + s_t + acomodo·s_t/shock

Procedencia: Mankiw y De Gregorio, en la biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_11 import _episodio
import config


def _sendas(p, T=None):
    """La curva de Phillips con inercia (21.6), dos choques de oferta y el acomodo. θ es el anclaje."""
    T = int(round(T if T is not None else p["T"]))
    t = np.arange(T + 1)
    # dos choques de oferta, en los períodos 2 y 7
    s = _episodio.pulso(T, 2, p["shock"], decae=0.3) + _episodio.pulso(T, 7, p["shock"], decae=0.3)
    pi = np.empty(T + 1); pi[0] = 2.0
    pe = 2.0
    for j in range(T + 1):
        # con anclaje theta, pe tiende a la meta; sin él, sigue a la inflación pasada
        pe = p["theta"] * 2.0 + (1 - p["theta"]) * (pi[j - 1] if j > 0 else 2.0)
        # acomodo: (y − ȳ)/α que el banco central deja, en proporción a lo que queda del choque
        pi[j] = pe + s[j] + p["acomodo"] * s[j] / p["shock"]       # en proporción a lo que queda del choque
    return t, pi, s


def _curvas(p):
    t, pi, s = _sendas(p)
    # comparar con ancla creíble (theta alto)
    _, pi_anclado, _ = _sendas(dict(p, theta=0.8, acomodo=0.0))
    return {"lineas": {f"inflación con $\\theta={p['theta']:.2f}$, acomodo {p['acomodo']:.1f}": (t, pi, config.ROJO),
                       "referencia: $\\theta=0.8$, sin acomodo": (t, pi_anclado, config.AZUL2),
                       "meta": (t, np.full(len(t), 2.0), config.GRIS)},
            "anotacion": (f"dos choques de oferta de {p['shock']:.1f} (m19)\n"
                          f"máximo {float(pi.max()):.1f}%, al final {float(pi[-1]):.1f}%\n"
                          f"referencia: máximo {float(pi_anclado.max()):.1f}%")}


def _resultados(p):
    t, pi, s = _sendas(p)
    _, pi_anclado, _ = _sendas(dict(p, theta=0.8, acomodo=0.0))
    return {"pico de inflación sin ancla (%)": float(pi.max()),
            "pico con ancla creíble (%)": float(pi_anclado.max()),
            "inflación final sin ancla": float(pi[-1]),
            "inflación final con ancla": float(pi_anclado[-1]),
            "amplificación del desanclaje (×)": float(pi.max()) / max(float(pi_anclado.max()), 0.1)}


def _ecuaciones_calibradas(p):
    return [f"$\\pi_t = {p['theta']:.2f}\\times 2 + {1 - p['theta']:.2f}\\,\\pi_{{t-1}} + s_t + "
            f"{p['acomodo']:.1f}\\,s_t/{p['shock']:.1f}$",
            f"$s_2 = {p['shock']:.1f}$, $s_7 = {p['shock']:.1f} + {p['shock'] * 0.7 ** 5:.2f}$"]


_P0 = {"shock": 4.0, "theta": 0.1, "acomodo": 2.0, "T": 16.0}


def _v_espiral_sin_ancla():
    t, pi, s = _sendas(_P0)
    return float(pi.max()) > 8.0, \
        (f"con θ = {_P0['theta']} y acomodo {_P0['acomodo']:.0f}, la inflación llega a {float(pi.max()):.1f}%: "
         "cada choque se hereda casi entero (m14)")


def _v_ancla_mira_pasar():
    _, pi_anclado, _ = _sendas(dict(_P0, theta=0.8, acomodo=0.0))
    return float(pi_anclado.max()) < float(_sendas(_P0)[1].max()), \
        (f"con θ = 0.8 y sin acomodo, los mismos choques llevan la inflación a "
         f"{float(pi_anclado.max()):.1f}% en vez de {float(_sendas(_P0)[1].max()):.1f}% (m40)")


def _v_acomodo_convalida():
    pi_acom = float(_sendas(_P0)[1].max())
    pi_no_acom = float(_sendas(dict(_P0, acomodo=0.0))[1].max())
    return pi_acom > pi_no_acom, \
        (f"acomodar los choques lleva la inflación de {pi_no_acom:.1f}% a {pi_acom:.1f}% "
         "(Mankiw, p. 428; m41)")


def _v_dos_shocks_acumulan():
    t, pi, s = _sendas(_P0)
    # el segundo choque llega sobre una inflación que aún no bajó
    return float(pi[8]) > float(pi[3]), \
        (f"tras el primer choque la inflación es {float(pi[3]):.1f}% y tras el segundo, {float(pi[8]):.1f}%: "
         "se suma a lo que queda del primero (m14)")


MODELO = Modelo(
    id="m93", nivel=11,
    nombre="Estanflación (episodio de los 70)",
    xlabel="Período $t$", ylabel="Inflación (%)",
    parametros=[
        Parametro("theta", _P0["theta"], 0.05, 0.9, 0.05, "Anclaje de expectativas θ",
                  grupo="régimen", definicion="peso de la meta en las expectativas; bajo, la inflación pasada se hereda casi entera (m40)"),
        Parametro("acomodo", _P0["acomodo"], 0, 4, 0.5, "Grado de acomodo monetario",
                  grupo="política", definicion="demanda que deja subir el banco central con el choque; 0 = resistir", unidad="pp"),
        Parametro("shock", _P0["shock"], 1, 6, 0.5, "Tamaño de cada shock petrolero",
                  grupo="shock", unidad="pp",
                  definicion="alza de costos de cada uno de los dos choques"),
        Parametro("T", _P0["T"], 12, 24, 1, "Períodos simulados", grupo="experimento", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué dos choques de petróleo dejan una inflación larga en un régimen y pasajera en otro?",
        variables=[
            ("θ (anclaje)", "cuánto pesan las expectativas en la meta; 1 − θ es lo que se hereda de la inflación pasada"),
            ("acomodo", "cuánta demanda deja subir el banco central con el choque"),
            ("s_t", "dos choques de oferta iguales, en los períodos 2 y 7"),
        ],
        derivacion=[
            "y_t = \\bar y + \\alpha\\,(\\pi_t - \\lambda\\pi^e_t - (1-\\lambda)\\pi_{t-1}) + \\xi_t \\quad (21.6)",
            ("\\pi_t = \\theta\\pi^* + (1-\\theta)\\pi_{t-1} + \\frac{y_t-\\bar y}{\\alpha} + s_t, \\quad "
             "\\theta = \\lambda,\\; \\pi^e = \\pi^*,\\; s = -\\xi/\\alpha"),
            ("\\frac{y_t-\\bar y}{\\alpha} = acomodo\\,\\frac{s_t}{shock} \\Rightarrow \\pi_t = \\theta\\pi^* +"
             " (1-\\theta)\\pi_{t-1} + s_t + acomodo\\,\\frac{s_t}{shock}"),
        ],
        contexto=("Las subidas del petróleo de la OPEP son, según Mankiw, las perturbaciones de oferta más "
         "significativas de la historia reciente. La primera elevó la inflación de Estados Unidos "
         "de 6.2 % en 1973 a 11.0 % en 1974, con el paro en aumento; la segunda, la de 1979 a "
         "1981, provocó de nuevo una inflación de dos dígitos. La misma obra describe las dos "
         "respuestas posibles. El banco central puede acomodar: aumenta la demanda para que la "
         "producción vuelva antes, a costa de un nivel de precios permanentemente más alto. O "
         "puede resistir: con Volcker, la Reserva Federal siguió obstinadamente una política "
         "destinada a reducir la inflación, y en 1982 y 1983 el paro alcanzó su nivel más alto en "
         "cuarenta años. En 2008-2009, en cambio, las expectativas pudieron seguir ancladas en "
         "torno al 2 %. El modelo reduce esa historia a dos parámetros: cuánto se hereda la "
         "inflación pasada y cuánto se acomoda el choque."),
        autores=("De Gregorio (la curva de Phillips con inercia, (21.6)) y Mankiw (los choques de la OPEP,"
         " el acomodo, Volcker y las expectativas ancladas). Las piezas son m14, m40 y m41."),
        supuestos=[
            ("θ resume el régimen: el peso de las expectativas, que están en la meta, frente a la "
             "inflación pasada."),
            "Dos choques iguales, en los períodos 2 y 7, que se apagan 30 % por período.",
            ("El acomodo es la demanda que el banco central deja subir, en proporción a lo que queda "
             "del choque; resistir es acomodo cero."),
            "Sin acomodo, la producción está en su nivel natural: el costo en paro no aparece.",
        ],
        ecuaciones=[
            Ecuacion("y_t = \\bar y + \\alpha\\,[\\pi_t - \\lambda\\pi^e_t - (1-\\lambda)\\pi_{t-1}] + \\xi_t",
                     "la curva de Phillips con inercia",
                     "la inflación hereda una parte de la pasada y otra de la que se espera; ξ es el "
                     "choque de oferta.",
                     fuente=Fuente(182, "593", 614, "El término en",
                                   "(21.6)"), numero="(21.6)",
                     relacion="literal"),
            Ecuacion("\\pi_t = \\theta\\,\\pi^* + (1-\\theta)\\,\\pi_{t-1} + s_t + acomodo\\,\\frac{s_t}{shock}",
                     "el anclaje y el acomodo",
                     "con θ bajo, cada choque se hereda; acomodar es dejar subir la demanda con él y "
                     "sumarle inflación.",
                     fuente=Fuente(182, "593", 614, "El término en",
                                   "(21.6)"), numero="(21.6)",
                     relacion="algebra",
                     pasos="se despeja π de (21.6): π = λπe + (1 − λ)π(−1) + (y − ȳ)/α − ξ/α; con expectativas "
                           "en la meta (πe = π*), s = −ξ/α y un banco central que acomoda dejando (y − ȳ)/α = "
                           "acomodo·s/shock, en proporción a lo que queda del choque",
                     notacion="λ → θ; πe → π*"),
        ],
        intuicion=("El mismo par de choques deja inflaciones muy distintas. En la base (θ = 0.1, acomodo 2) "
         "la inflación llega a 24.9 %: cada choque se hereda casi entero y el segundo llega cuando"
         " la inflación aún es de 14.7 %. Sin acomodo, con el mismo anclaje, llega a 17.3 %. Con θ"
         " = 0.8 y sin acomodo, a 6.9 %, y entre choque y choque ya ha bajado a 3.3 %. El modelo "
         "es lineal: los choques no se multiplican, se suman, pero lo que queda del primero cuando"
         " llega el segundo depende de cuánto se hereda. Por eso el ancla pesa más que el tamaño "
         "del choque."),
        equilibrio=("Para todo θ > 0 la inflación vuelve a la meta, a razón de 1 − θ por período: con θ = 0.1"
         " tarda mucho (17.6 % al final de los dieciséis períodos) y con θ = 0.8, poco (2.3 %)."),
        limitaciones=[
            "θ exógeno: cómo se gana y se pierde la credibilidad es m41.",
            ("Sin el costo de bajar la inflación: la recesión de 1982 (la tasa de sacrificio, m14) no "
             "está."),
            ("Dos choques iguales: los de los setenta tuvieron tamaños distintos, y la calibración no "
             "reproduce las cifras de Mankiw."),
        ],
        evolucion=("Une m14 (expectativas), m19 (oferta), m24 (dilema), m40 (metas) y m41 (credibilidad). "
         "Contrasta con m81 y prepara m94-m95, el problema opuesto. Para el Perú, m99 y m113."),
        fuentes=[Fuente(1052, "429", 430, "nuevo una inflación de dos dígitos y un aumento del paro",
                        "el segundo choque (1979-1981)"),
                 Fuente(1052, "428", 429, "se dice que el banco central acomoda la perturbación de la oferta",
                        "el acomodo")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "613", 614, "La respuesta dinámica a una perturbación de la oferta",
                                       "el panel d): la inflación"),
                                "Figura 15.7",
                                ejes="tiempo en abscisas; inflación en ordenadas",
                                como="La senda de la inflación del panel d), con dos choques y con y "
                                     "sin ancla.")],
    ),
    escenarios=[
        Escenario("los_70", "menos ancla (θ = 0.05) con el mismo acomodo",
                  {"theta": 0.05, "acomodo": 2.0},
                  ("la inflación llega a 30.2% y al final está en 26.7%: casi todo lo que sube se hereda y "
                   "cada choque se acomoda."),
                  cadena=["primer choque de oferta",
                          "se hereda el 95% de la inflación pasada",
                          "el banco central acomoda",
                          "segundo choque sobre 16.5%",
                          "inflación de 30.2%"],
                  fuente=Fuente(1052, "428", 429, "se dice que el banco central acomoda la perturbación de la oferta",
                                "choques acomodados")),
        Escenario("hoy_anclado", "ancla fuerte (θ = 0.8), sin acomodo",
                  {"theta": 0.8, "acomodo": 0.0},
                  ("los mismos choques llevan la inflación a 6.0% y 6.9% y cada vez vuelve hacia la meta: al"
                   " final, 2.3%."),
                  cadena=["mismos choques",
                          "expectativas ancladas en la meta (m40)",
                          "se hereda solo el 20%",
                          "sin acomodo",
                          "inflación pasajera: 6.9% como mucho"],
                  fuente=Fuente(1052, "569", 570, "inflación siguieran ancladas en un 2 por ciento aproximadamente",
                                "expectativas ancladas")),
        Escenario("volcker", "el anclaje de la base (θ = 0.1), sin acomodo",
                  {"theta": 0.1, "acomodo": 0.0},
                  ("sin acomodo la inflación llega a 17.3% en vez de 24.9%, y al final está en 12.4%: no "
                   "convalidar el choque la baja, pero con poca ancla sigue heredándose. El costo en paro no"
                   " está en el modelo."),
                  cadena=["choques sobre poca ancla",
                          "el banco central no acomoda",
                          "la inflación sube menos: 17.3%",
                          "se hereda el 90%",
                          "baja despacio: 12.4% al final"],
                  fuente=Fuente(1052, "568", 569, "la Reserva Federal siguió obstinadamente una política monetaria destinada a reducir la inflación",
                                "sin acomodo")),
    ],
    verificaciones=[
        Verificacion("con poca ancla cada choque se hereda (m14)", _v_espiral_sin_ancla),
        Verificacion("con ancla la inflación sube mucho menos (m40)", _v_ancla_mira_pasar),
        Verificacion("acomodar sube la inflación (m41)", _v_acomodo_convalida),
        Verificacion("el segundo choque se suma a lo que queda del primero", _v_dos_shocks_acumulan),
    ],
    notas="Los mismos choques, sendas distintas: deciden cuánto se hereda (1 − θ) y cuánto se acomoda.",
)

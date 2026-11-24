"""simuladores/macro/modelos/nivel_12/m114_shock_climatico.py — shock climático: El Niño (nivel 12).

El Niño golpea la agricultura y la pesca: en macroeconomía es una perturbación de oferta adversa y transitoria. Se
simula con la demanda y la oferta agregadas dinámicas de Mankiw (cap. 15): (DAD) y (OAD) con v_t = intensidad·
persistencia^k desde el trimestre del impacto. La producción cae y la inflación sube a la vez, y ambas vuelven.
`alpha` es αθπ/(1 + αθY): 1/3 con la calibración de la p. 614; mayor, un banco central que responde más a la inflación.

Procedencia: Mankiw, en la biblioteca; la severidad del evento es ilustrativa (no hay índice climático oficial).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_11 import _episodio
import config

_T = 24                   # trimestres simulados
_T_SHOCK = 2              # trimestre del impacto de El Niño
_PI0 = 2.0                # inflación meta (%), ancla del BCRP (m40)
_PHI = 0.25               # φ de la oferta agregada dinámica (Mankiw, p. 614)


def _simular(p, T=None):
    """(t, brecha, inflación): (DAD) y (OAD) ante v_t = intensidad·persistencia^k desde _T_SHOCK."""
    T = _T if T is None else T
    t = np.arange(T + 1)
    v = np.where(t >= _T_SHOCK, p["intensidad"] * p["persistencia"] ** np.maximum(t - _T_SHOCK, 0), 0.0)
    _, pi, Y = _episodio.simular(np.zeros(T + 1), v, p["alpha"], _PHI, pi_meta=_PI0)
    return t, Y - 100.0, pi


def _curvas(p):
    t, brecha, pi = _simular(p)
    x = t.astype(float)
    return {"lineas": {"brecha de producción (%)": (x, brecha, config.AZUL2),
                       "inflación (%)": (x, pi, config.ROJO),
                       "meta": (x, np.full(len(x), _PI0), config.GRIS)},
            "puntos": [(float(_T_SHOCK), float(brecha[_T_SHOCK]), "El Niño: producción ↓"),
                       (float(_T_SHOCK), float(pi[_T_SHOCK]), "y precios ↑ (m83)")],
            "anotacion": (f"perturbación de oferta transitoria (El Niño)\n"
                          f"impacto: brecha {brecha[_T_SHOCK]:+.1f}%, inflación {pi[_T_SHOCK] - _PI0:+.1f} pp\n"
                          "las dos vuelven, despacio (inercia)")}


def _resultados(p):
    t, brecha, pi = _simular(p)
    _, blargo, plargo = _simular(p, T=120)
    return {"brecha en el impacto (%)": float(brecha[_T_SHOCK]),
            "inflación en el impacto (%)": float(pi[_T_SHOCK]),
            "brecha mínima (%)": float(blargo.min()),
            "inflación máxima (%)": float(plargo.max()),
            "brecha al final (%)": float(brecha[-1]),
            "inflación al final (%)": float(pi[-1]),
            "producción perdida acumulada (pp-trimestre)": float(-blargo.sum())}


def _ecuaciones_calibradas(p):
    return [f"$Y_t - \\bar Y = -{p['alpha']:.2f}\\,(\\pi_t - {_PI0:.0f})$",
            f"$\\pi_t = \\pi_{{t-1}} + {_PHI:.2f}\\,(Y_t-\\bar Y) + v_t$",
            f"$v_{{{_T_SHOCK}+k}} = {p['intensidad']:.1f}\\times{p['persistencia']:.1f}^k$"]


_P0 = {"intensidad": 2.0, "persistencia": 0.5, "alpha": 0.33}


def _v_estanflacionario():
    t, brecha, pi = _simular(_P0)
    return brecha[_T_SHOCK] < 0 and pi[_T_SHOCK] > _PI0, \
        (f"El Niño es un choque de OFERTA: en el impacto la producción CAE ({brecha[_T_SHOCK]:+.1f}%) y la "
         f"inflación SUBE ({pi[_T_SHOCK] - _PI0:+.1f} pp) a la vez")


def _v_transitorio():
    t, brecha, pi = _simular(_P0, T=160)
    return abs(brecha[-1]) < 0.01 and abs(pi[-1] - _PI0) < 0.01, \
        "el choque es TRANSITORIO: al disiparse El Niño, la producción vuelve a su nivel natural y la inflación a la meta"


def _v_un_periodo():
    # con persistencia casi nula es la perturbación de un período de la figura 15.7: impacto v/(1 + φ·α)
    p = dict(_P0, persistencia=0.0, intensidad=1.0, alpha=1 / 3)
    t, brecha, pi = _simular(p)
    teo = 1 / (1 + _PHI / 3)
    return abs(pi[_T_SHOCK] - _PI0 - teo) < 1e-12 and abs(brecha[_T_SHOCK] + teo / 3) < 1e-12, \
        (f"una perturbación de 1 % en un período sube la inflación {teo:.2f} pp y baja la producción {teo / 3:.2f} %, "
         "la solución de (DAD) y (OAD)")


def _v_sobre_reaccion():
    mira, dura = _simular(_P0, T=120), _simular(dict(_P0, alpha=1.0), T=120)
    return dura[1].min() < mira[1].min() and dura[2].max() < mira[2].max(), \
        (f"responder más a la inflación baja su pico ({mira[2].max():.1f}→{dura[2].max():.1f} %) al precio de hundir "
         f"más la producción ({mira[1].min():.1f}→{dura[1].min():.1f} %)")


MODELO = Modelo(
    id="m114", nivel=12,
    nombre="Shock climático: El Niño (Perú)",
    xlabel="Trimestre", ylabel="Brecha e inflación (%)",
    parametros=[
        Parametro("intensidad", _P0["intensidad"], 0, 3, 0.5, "Severidad de El Niño",
                  grupo="shock", definicion=("la perturbación v del impacto, en puntos de inflación; 3 es el "
                         "extremo del rango"),
                  unidad="pp"),
        Parametro("persistencia", _P0["persistencia"], 0.1, 0.9, 0.1, "Persistencia del shock",
                  grupo="shock", definicion="qué parte de la perturbación queda cada trimestre: más alta, dura más"),
        Parametro("alpha", _P0["alpha"], 0.1, 1.5, 0.05, "Respuesta de la demanda α",
                  grupo="política", definicion="αθπ/(1 + αθY): cuánto enfría el banco central por punto de inflación"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Cómo golpea El Niño a la producción y a la inflación — y qué gana y qué "
                  "pierde el banco central si responde más al pico de precios?"),
        variables=[
                      ("v", "la perturbación de oferta: la severidad de El Niño y lo que dura"),
                      ("Y − Ȳ", "la brecha de producción: cae con el choque"),
                      ("π", "la inflación: sube en el impacto y vuelve a π*"),
                      ("α", ("cuánto baja la demanda por punto de inflación: la respuesta del banco "
                        "central")),
                  ],
        derivacion=[
                       "Y_t - \\bar Y = -\\alpha\\,(\\pi_t - \\pi^*) \\quad (DAD,\\;\\varepsilon_t = 0)",
                       "\\pi_t = \\pi_{t-1} + \\phi\\,(Y_t-\\bar Y) + v_t \\quad (OAD)",
                       "\\pi_t = \\frac{\\pi_{t-1} + \\phi\\alpha\\pi^* + v_t}{1+\\phi\\alpha}",
                       "\\pi_t-\\pi^* = \\frac{(\\pi_{t-1}-\\pi^*) + v_t}{1+\\phi\\alpha}",
                   ],
        contexto=("El Niño es un choque de oferta para la economía peruana: Dancourt (2016) lo "
                  "cuenta entre los choques de oferta, y Mankiw pone de ejemplo de "
                  "perturbación de oferta la sequía que destruye las cosechas. Como tal (m19, "
                  "m52), mueve la producción y los precios en direcciones opuestas: en el "
                  "impacto la producción cae y la inflación sube (los alimentos, m83). También "
                  "es transitorio, y así lo trató el BCRP (Reporte de Inflación, junio de "
                  "2026): durante El Niño Costero de 2017 la inflación y las expectativas "
                  "superaron por un tiempo el rango meta y la tasa no se movió, por la corta "
                  "duración del choque; hacia el final del ciclo de alzas de 2021-2023, ante "
                  "El Niño y los conflictos sociales, optó por no seguir subiéndola. El modelo "
                  "simula el pulso con la demanda y la oferta agregadas dinámicas: una "
                  "perturbación v en un trimestre, que se apaga. Con la calibración base (v = "
                  "2, la mitad cada trimestre), la inflación sube 1.8 puntos en el impacto y "
                  "llega a 4.9% tres trimestres después, y la brecha de producción toca −1.0%. "
                  "Responder más a la inflación baja el pico y hunde más la producción: es la "
                  "decisión difícil de Mankiw entre inflación y producción."),
        autores=("Estructura: la demanda y la oferta agregadas dinámicas de Mankiw (cap. 15); "
                 "El Niño como choque de oferta: Dancourt (2016) y Mankiw (p. 426); la "
                 "respuesta del BCRP: Reporte de Inflación, junio de 2026, p. 134. Calibración "
                 "DIDÁCTICA de la severidad."),
        supuestos=[
            "El Niño es una perturbación de oferta v que se apaga: no mueve el nivel natural de "
            "producción.",
            "Expectativas adaptativas, como en la obra: la inflación hereda la del trimestre "
            "anterior.",
            "La severidad y la duración son ilustrativas: no hay índice climático oficial "
            "conectado.",
        ],
        ecuaciones=[
            Ecuacion("Y_t = \\bar Y - \\frac{\\alpha\\theta_\\pi}{1+\\alpha\\theta_Y}(\\pi_t-\\pi^*) + \\frac{1}{1+\\alpha\\theta_Y}\\,\\varepsilon_t",
                     "la demanda agregada dinámica",
                     "más inflación lleva al banco central a subir la tasa real y la demanda baja; ε es el "
                     "choque de demanda.",
                     fuente=Fuente(1052, "606", 607, "En palabras, establece que la produc",
                                   "(DAD)"), numero="(DAD)",
                     relacion="literal",
                     notacion="αθπ/(1 + αθY) → α; aquí ε = 0"),
            Ecuacion("\\pi_t = \\pi_{t-1} + \\phi\\,(Y_t-\\bar Y) + v_t",
                     "la oferta agregada dinámica",
                     "la inflación de ayer se hereda; la brecha y el choque de costos la mueven.",
                     fuente=Fuente(1052, "608", 609, "En cualquier periodo t, estas ecuaciones determinan conjuntamente dos varia",
                                   "(OAD)"), numero="(OAD)",
                     relacion="literal",
                     notacion="φ → λ; v → s"),
            Ecuacion("\\pi_t = \\frac{\\pi_{t-1} + \\phi\\alpha\\pi^* + v_t}{1+\\phi\\alpha}",
                     "la inflación del período",
                     "cada período salen juntas la inflación y la producción: los costos suben π y bajan "
                     "Y; la demanda las mueve en el mismo sentido.",
                     fuente=Fuente(1052, "608", 609, "En cualquier periodo t, estas ecuaciones determinan conjuntamente dos varia",
                                   "(DAD) y (OAD) juntas"), numero="(OAD)",
                     relacion="algebra",
                     pasos="se lleva (DAD), sin choque de demanda, a (OAD) y se despeja π",
                     notacion="αθπ/(1 + αθY) → α"),
        ],
        intuicion=("La imagen es una V en la producción y una joroba en la inflación. El golpe "
                   "dura poco, pero sus efectos no: con expectativas adaptativas la inflación "
                   "hereda la del trimestre anterior, y a los 22 trimestres del choque base "
                   "sigue en 2.7%, 0.7 puntos sobre la meta. Que el choque sea de OFERTA y "
                   "TRANSITORIO es lo que hace difícil la decisión. Con α = 1 el banco central "
                   "corta el pico (4.9 → 4.1%) y la inflación vuelve antes (2.0% al final), al "
                   "precio de una caída más honda (−1.0 → −2.1%). La producción perdida en "
                   "total es la misma, 16 puntos-trimestre: es v acumulado entre φ, y no "
                   "depende de α. Responder más no ahorra pérdida, la adelanta y la concentra; "
                   "responder menos la reparte y deja más inflación por más tiempo. El BCRP, "
                   "ante choques cortos y focalizados, no movió la tasa; la movería si el "
                   "choque pasara a la inflación subyacente y a las expectativas."),
        equilibrio=("Cada trimestre, (DAD) y (OAD) determinan juntas la producción y la "
                    "inflación. El Niño las aparta de Ȳ y π* y ambas vuelven al disiparse, más "
                    "rápido cuanto mayor es α (la razón es 1/(1 + φα) por trimestre)."),
        limitaciones=[
                         ("No usa datos climáticos: la severidad es didáctica; un modelo con "
                          "datos usaría un índice de El Niño y estimaría el impacto."),
                         "Agregado: no distingue regiones ni sectores.",
                         ("Expectativas adaptativas: con expectativas ancladas la inflación "
                          "volvería antes que aquí."),
                         ("El nivel natural no se mueve: Mankiw (p. 426) advierte que una "
                          "perturbación de oferta también puede reducirlo."),
                     ],
        evolucion=("Aplica el shock de oferta de m19 y m52 y el canal de alimentos de m83 a El "
                   "Niño, con la decisión de política de m40. Junto con m110 y m112 completa "
                   "los riesgos del Perú (externos, sectoriales, climáticos) que preceden a la "
                   "síntesis final (m115)."),
        fuentes=[Fuente(1052, "426", 427, "La reducción de la oferta de productos agrarios presiona al alza sobre sus precios",
                        "El Niño como choque de oferta adverso"),
                 Fuente(1145, "10", 15, "la caída del precio del petróleo y el fenómeno de El Niño",
                        "El Niño entre los choques de oferta del Perú")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "613", 614, "La respuesta dinámica a una perturbación de la oferta",
                                       "paneles b) y d)"),
                                "Figura 15.7",
                                ejes="trimestre en abscisas; producción e inflación en ordenadas",
                                como="La producción que cae y la inflación que sube y vuelven (paneles b y d), en "
                                     "un eje; la producción, como brecha.")],
        referencias=[],
    ),
    escenarios=[
        Escenario("nino_severo", "un evento fuerte y más persistente",
                  {"intensidad": 3.0, "persistencia": 0.6},
                  ("v = 3 que se apaga más despacio: la inflación llega a 7.1%, la brecha toca "
                   "−1.7% y se pierden 30 puntos-trimestre de producción, casi el doble que en "
                   "la base. En 2017 la inflación superó por un tiempo el rango meta (BCRP, "
                   "2026)."),
                  cadena=[
                            "El Niño fuerte: v = 3",
                            "caen las cosechas y sube el precio de los alimentos (m83)",
                            "producción ↓ e inflación ↑ a la vez (m19, m52)",
                            "el choque tarda más en apagarse (0.6)",
                            "pérdida de 30 puntos-trimestre",
                        ],
                  fuente=Fuente(10175, "134", 134, "2017, la inflación y las expectativas superaron temporalmente el rango meta",
                                "El Niño Costero de 2017")),
        Escenario("nino_leve", "un evento leve",
                  {"intensidad": 1.0, "persistencia": 0.4},
                  ("v = 1 que se apaga rápido: la inflación llega a 3.3%, la brecha a −0.4% y "
                   "se pierden 6.7 puntos-trimestre. Un choque corto y pequeño: el caso en que "
                   "el banco central puede no reaccionar."),
                  cadena=[
                            "El Niño débil: v = 1",
                            "la inflación sube 0.9 puntos en el impacto",
                            "la brecha cae 0.3%",
                            "el choque se apaga pronto (0.4)",
                            "pérdida de 6.7 puntos-trimestre",
                        ],
                  fuente=Fuente(10175, "134", 134, "dada la naturaleza transitoria de estos choques",
                                "un choque transitorio")),
        Escenario("sobre_reaccion", "responder más a la inflación (α = 1)",
                  {"intensidad": 2.0, "persistencia": 0.5, "alpha": 1.0},
                  ("con α = 1 el pico de inflación baja de 4.9 a 4.1%, pero la brecha se hunde "
                   "de −1.0 a −2.1%. La producción perdida en total es la misma (16): se "
                   "adelanta y se concentra. El BCRP no respondió así a El Niño Costero de "
                   "2017."),
                  cadena=[
                            "shock de oferta: la inflación sube",
                            "el banco central responde con α = 1",
                            "el pico de inflación baja a 4.1%",
                            "la producción cae el doble (−2.1%)",
                            "la pérdida acumulada es la misma: 16",
                        ],
                  fuente=Fuente(10175, "134", 134, "choques de oferta no dieron lugar a una respuesta de",
                                "lo contrario de lo que hizo el banco central")),
    ],
    verificaciones=[
        Verificacion("El Niño es un choque de oferta (estanflacionario)", _v_estanflacionario),
        Verificacion("el choque es transitorio (revierte)", _v_transitorio),
        Verificacion("la perturbación de un período de la obra", _v_un_periodo),
        Verificacion("responder más baja π y hunde más Y", _v_sobre_reaccion),
    ],
    notas=("El Niño = shock de oferta transitorio (m19, m52): producción ↓ e inflación ↑ "
           "(m83), que vuelven despacio porque la inflación hereda la del trimestre anterior. "
           "Responder más baja el pico de inflación y hunde más la producción; la pérdida "
           "acumulada es la misma. Calibración didáctica."),
)

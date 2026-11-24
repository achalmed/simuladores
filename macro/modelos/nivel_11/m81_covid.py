"""simuladores/macro/modelos/nivel_11/m81_covid.py — COVID-19 como shock macroeconómico (nivel 11).

Un choque SIMULTÁNEO de oferta (cierre de actividades: s>0) y de demanda (cae
el gasto: d<0), seguido de una respuesta fiscal-monetaria (d>0 tardío). En el
impacto, π − π* = (λd + s)/(1 + λα): la inflación baja si domina la demanda
(s < −λd) y sube si domina la oferta. Combina m19 (oferta), m18 (demanda) y m52
(dinámica).

Procedencia: el modelo DA-OA dinámico de Mankiw (1052, cap. 15), en la biblioteca; el episodio es una ilustración y la
calibración, didáctica.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_11 import _episodio
import config


def _episodio_covid(p):
    T = int(round(p["T"]))
    # oferta: confinamiento sube costos desde t=1, decae al reabrir
    s = _episodio.pulso(T, 1, p["shock_oferta"], decae=0.35)
    # demanda: colapso brutal en t=1-2, luego estímulo (rebote) desde t=4
    d = (_episodio.pulso(T, 1, p["shock_demanda"], dur=2)
         + _episodio.pulso(T, 4, p["estimulo"], decae=0.25))
    t, pi, Y = _episodio.simular(d, s, p["alpha"], p["lam"])
    return t, pi, Y, d, s


def _curvas(p):
    t, pi, Y, d, s = _episodio_covid(p)
    u = _episodio.okun(Y)
    return {"lineas": {"brecha $Y_t - Y^*$ (%)": (t, Y - 100.0, config.AZUL2),
                       "inflación $\\pi_t$ (%)": (t, pi, config.ROJO),
                       "desempleo $\\Delta u$ (Okun)": (t, u, config.DORADO),
                       "cero": (t, np.zeros(len(t)), config.GRIS)},
            "anotacion": (f"$t=1$: oferta {p['shock_oferta']:+.1f} Y demanda "
                          f"{p['shock_demanda']:+.1f} A LA VEZ\n"
                          f"caída de $Y$: {float(Y.min()) - 100:+.1f} · pico de $\\pi$: "
                          f"{float(pi.max()):.1f}%\n"
                          "el efecto sobre π depende de QUÉ shock domina")}


def _resultados(p):
    t, pi, Y, d, s = _episodio_covid(p)
    return {"caída máxima de Y (índice)": float(Y.min()) - 100,
            "pico de inflación (%)": float(pi.max()),
            "inflación mínima (desinflación 2020)": float(pi.min()),
            "desempleo máximo (Δu Okun)": float(_episodio.okun(Y).max()),
            "Y final (recuperación)": float(Y[-1]),
            "π final": float(pi[-1])}


def _ecuaciones_calibradas(p):
    return [f"$s_t$ (oferta) $= {p['shock_oferta']:+.1f}$ decayente desde $t{{=}}1$",
            f"$d_t$ (demanda) $= {p['shock_demanda']:+.1f}$ en $t{{=}}1,2$ + estímulo "
            f"{p['estimulo']:+.1f}$ desde $t{{=}}4$"]


_P0 = {"shock_oferta": 2.5, "shock_demanda": -8.0, "estimulo": 6.0,
       "alpha": 1.0, "lam": 0.5, "T": 16.0}


def _v_recesion_profunda():
    t, pi, Y, d, s = _episodio_covid(_P0)
    return float(Y.min()) < 95, \
        (f"el producto se hunde a {float(Y.min()):.1f} (índice 100): recesión por "
         "el doble choque, (d − αs)/(1 + λα) en el impacto")


def _v_demanda_domina_desinfla():
    # con demanda muy negativa y oferta moderada, la inflación cae
    t, pi, Y, d, s = _episodio_covid(dict(_P0, shock_demanda=-10.0, shock_oferta=1.5))
    solo_oferta = _episodio_covid(dict(_P0, shock_demanda=0.0, shock_oferta=1.5, estimulo=0.0))[1]
    return float(pi.min()) < 2.0 and float(solo_oferta.min()) >= 2.0 - 1e-9, \
        (f"con la demanda dominando, la inflación CAE (mín {float(pi.min()):.1f}%<meta): "
         "el efecto neto sobre la inflación depende de qué choque domina")


def _v_oferta_estimulo_inflan():
    # oferta mayor + estímulo grande: la inflación sube
    t, pi, Y, d, s = _episodio_covid(dict(_P0, shock_oferta=3.5, estimulo=9.0))
    return float(pi.max()) > 4.0, \
        (f"con más oferta y estímulo fuerte, π sube hasta {float(pi.max()):.1f}%: "
         "costos altos con demanda estimulada")


def _v_recuperacion():
    t, pi, Y, d, s = _episodio_covid(_P0)
    return abs(float(Y[-1]) - 100) < 3, \
        (f"al disiparse los shocks, Y vuelve cerca del potencial ({float(Y[-1]):.1f}): "
         "la producción retorna a su nivel natural")


MODELO = Modelo(
    id="m81", nivel=11,
    nombre="COVID-19 como shock macroeconómico",
    xlabel="Período $t$ (trimestres)", ylabel="Brecha, inflación y desempleo (%)",
    parametros=[
        Parametro("shock_oferta", _P0["shock_oferta"], 0, 5, 0.5, "Shock de oferta (confinamiento)",
                  grupo="shocks", definicion="alza de costos desde el trimestre 1, que se apaga 35 % por trimestre (m19)", unidad="pp"),
        Parametro("shock_demanda", _P0["shock_demanda"], -12, 0, 1, "Shock de demanda (caída del gasto)",
                  grupo="shocks", definicion="caída del gasto en los trimestres 1 y 2 (m18)",
                  unidad="u. de índice"),
        Parametro("estimulo", _P0["estimulo"], 0, 12, 1, "Estímulo fiscal-monetario",
                  grupo="respuesta", definicion="impulso a la demanda desde el trimestre 4, que se apaga 25 % por trimestre (m60)",
                  unidad="u. de índice"),
        Parametro("alpha", _P0["alpha"], 0.3, 2, 0.1, "Dureza de la regla α", grupo="política",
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
        pregunta="¿Cómo puede un choque de oferta y demanda a la vez bajar primero la inflación y subirla después?",
        variables=[("s_t, d_t", "choques de oferta y de demanda, simultáneos"),
                   ("Y, π, Δu", "producto, inflación y desempleo (m24)"),
                   ("estímulo", "el impulso de demanda que llega después")],
        derivacion=[
            "Y_t = Y^* - \\alpha(\\pi_t - \\pi^*) + d_t \\quad (DAD)",
            "\\pi_t = \\pi_{t-1} + \\lambda(Y_t - Y^*) + s_t \\quad (OAD)",
            "\\pi_t = \\frac{\\pi_{t-1} + \\lambda\\alpha\\pi^* + \\lambda d_t + s_t}{1+\\lambda\\alpha}",
            "impacto\\;(\\pi_{t-1}=\\pi^*):\\;\\; \\pi_t - \\pi^* = \\frac{\\lambda d_t + s_t}{1+\\lambda\\alpha},"
            " \\quad Y_t - Y^* = \\frac{d_t - \\alpha s_t}{1+\\lambda\\alpha}",
        ],
        contexto=("Una pandemia golpea la oferta y la demanda a la vez, algo que "
                  "los modelos de un solo choque (m18, m19) no capturan por "
                  "separado. El modelo DA-OA dinámico de Mankiw (1052, cap. 15) "
                  "permite poner los dos: si domina la caída del gasto, la "
                  "inflación baja aunque los costos suban; si después la demanda "
                  "se recupera con un estímulo mientras los costos siguen altos, "
                  "la inflación sube. El episodio sirve de ilustración: las "
                  "magnitudes son de la calibración, no datos."),
        autores=("Mankiw (el modelo DA-OA dinámico y las respuestas a cada perturbación)."),
        supuestos=[
            "Oferta y demanda son secuencias exógenas de choques.",
            "La inflación esperada es la de ayer: no hay expectativas ancladas en la meta.",
            "Passthrough y sector externo resumidos en el shock de oferta (el detalle importado es m85).",
            "Sin el límite cero de la tasa (m95).",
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
            Ecuacion("u_t - u_{t-1} = -\\beta\\,(g_{yt}-\\bar g_y)",
                     "la ley de Okun",
                     "si el producto crece menos de lo normal, el desempleo sube.",
                     fuente=Fuente(1093, "230", 263, "Un crecimiento de la producción mayor de lo normal provoca una disminución de la",
                                   "ley de Okun"), numero="[10.3]",
                     relacion="literal",
                     notacion="aquí, en niveles: Δu = −β·brecha, sumando [10.3] desde el potencial, β = 0,4"),
        ],
        intuicion=("Un choque de oferta y uno de demanda no son cajones "
                   "excluyentes: los dos bajan el producto, pero empujan la "
                   "inflación en sentidos opuestos, y cuál domina decide el signo "
                   "(s contra −λd). El estímulo que llega en el trimestre 4 "
                   "encuentra una economía casi recuperada (brecha de 0.8 en el 3) "
                   "y costos todavía altos: la brecha sube a +4.1, la inflación a "
                   "5.4 % y después hace falta una brecha negativa para bajarla."),
        equilibrio=("Es una trayectoria, no un punto: al disiparse los choques la producción retorna a su "
                    "nivel natural y la inflación a la meta (verificado); en el camino la inflación baja "
                    "primero y sube después."),
        limitaciones=[
            "Un solo país cerrado: lo importado (m85) se resume en el choque de oferta.",
            "Sin sectores: todas las actividades se golpean igual.",
            "El estímulo es exógeno: su tamaño óptimo exigiría el compromiso de m56.",
            "Calibración ilustrativa: ninguna cifra es un dato del episodio.",
        ],
        evolucion=("Abre el nivel de escenarios con los dos choques juntos. Los "
                   "siguientes aíslan cada canal: m82-m83 los choques "
                   "de oferta (petróleo, alimentos), m85 lo importado, m91 el "
                   "gasto público."),
        fuentes=[Fuente(1052, "426", 427, "Todos estos acontecimientos son perturbaciones negativas de la oferta",
                        "qué es una perturbación negativa de la oferta"),
                 Fuente(1052, "561", 562, "Los desplazamientos de la demanda agregada provocan fluctuaciones a corto plazo",
                        "el choque de demanda simultáneo")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "613", 614, "La respuesta dinámica a una perturbación de la oferta",
                                       "paneles b) producción y d) inflación"),
                                "Figura 15.7",
                                ejes="tiempo en abscisas; producción e inflación en ordenadas",
                                como="Las sendas de los paneles b) y d) tras las dos perturbaciones a la vez, en "
                                     "un eje y con la producción como brecha; se añade el desempleo por Okun.")],
        referencias=["pendiente: Guerrieri y otros, sobre choques de oferta keynesianos en la pandemia, no está en "
                     "la biblioteca; tampoco hay fuente de los hechos de 2020-2022, que por eso no se dan"],
    ),
    escenarios=[
        Escenario("2020_desinflacion", "domina la demanda: colapso −10, oferta 1.5",
                  {"shock_demanda": -10.0, "shock_oferta": 1.5},
                  "el producto cae 7.7 % y la inflación baja hasta −2.2 %: la demanda domina "
                  "(λd = −5 contra s = 1.5). Después, el estímulo la sube a 4.7 %.",
                  cadena=["cae el gasto (domina)", "suben los costos (menos)",
                          "Y cae 7.7 %", "π baja a −2.2 %",
                          "con el estímulo, π vuelve a subir"],
                  fuente=Fuente(1052, "618", 619, "Tanto la producción como la inflación disminuyen",
                                "una perturbación negativa de demanda dominante")),
        Escenario("2021_inflacion", "oferta mayor, 3.5, y estímulo fuerte, 9",
                  {"shock_oferta": 3.5, "estimulo": 9.0},
                  "la inflación apenas baja al principio (0.6 %) y llega a 7.4 % cuando el estímulo "
                  "encuentra los costos todavía altos.",
                  cadena=["más costos (s = 3.5)", "la caída de la demanda casi los compensa",
                          "estímulo de 9 desde el trimestre 4", "demanda alta con costos altos",
                          "π llega a 7.4 %"],
                  fuente=Fuente(1052, "614", 615, "Una perturbación de la oferta provoca una subida de la inflación",
                                "oferta persistente, con demanda en alza")),
        Escenario("sin_estimulo", "el contrafactual: estímulo = 0",
                  {"estimulo": 0.0},
                  "la misma caída (−7 %) y la brecha se cierra igual en el trimestre 3, porque el choque "
                  "de demanda dura dos; sin estímulo no hay auge (+4.1 en la base) y la inflación "
                  "no pasa de 2.4 % (5.4 %).",
                  cadena=["doble choque sin respuesta", "el choque de demanda se acaba solo",
                          "la brecha vuelve a cero", "sin auge ni repunte de π",
                          "en el modelo, el estímulo tardío añade inflación"],
                  fuente=Fuente(1052, "618", 619, "Tanto la producción como la inflación disminuyen",
                                "sin la demanda que repone, la caída dura más")),
    ],
    verificaciones=[
        Verificacion("el doble shock hunde el producto", _v_recesion_profunda),
        Verificacion("demanda dominante ⇒ la inflación cae", _v_demanda_domina_desinfla),
        Verificacion("oferta y estímulo ⇒ la inflación sube", _v_oferta_estimulo_inflan),
        Verificacion("la producción vuelve al disiparse los choques", _v_recuperacion),
    ],
    notas="Oferta y demanda a la vez: el signo de la inflación lo decide cuál domina.",
)

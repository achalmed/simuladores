"""simuladores/macro/modelos/nivel_11/m83_shock_alimentos.py — shock de alimentos (nivel 11).

El mismo salto del precio de los alimentos entra al IPC multiplicado por lo que
pesan en la canasta: Δπ = peso·Δp. Ese impulso es la perturbación de la oferta
del modelo DA-OA dinámico (m19, m52). Se compara un peso alto (40 %) con uno
bajo (10 %), los dos de la calibración.
Procedencia: Mankiw (1052, pp. 86, 426 y cap. 15) y el Reporte de Inflación del BCRP (10175, p. 26), en la biblioteca;
calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_11 import _episodio
import config


def _episodio_alimentos(p):
    T = int(round(p["T"]))
    # el shock a precios de alimentos entra al IPC ponderado por su peso
    s = _episodio.pulso(T, 2, p["shock_alim"] * p["peso"] / 100, decae=0.3)
    d = np.zeros(T + 1)
    t, pi, Y = _episodio.simular(d, s, p["alpha"], p["lam"])
    return t, pi, Y, s


def _curvas(p):
    t, pi, Y, s = _episodio_alimentos(p)
    # comparar el mismo shock con un peso de 10%
    s_rico = _episodio.pulso(int(p["T"]), 2, p["shock_alim"] * 10 / 100, decae=0.3)
    _, pi_rico, _ = _episodio.simular(np.zeros(int(p["T"]) + 1), s_rico, p["alpha"], p["lam"])
    return {"lineas": {f"$\\pi$ con la canasta elegida ({p['peso']:.0f}%)": (t, pi, config.ROJO),
                       "$\\pi$ con un peso de 10%": (t, pi_rico, config.AZUL2),
                       "meta": (t, np.full(len(t), 2.0), config.GRIS)},
            "anotacion": (f"mismo shock de precios de alimentos ({p['shock_alim']:+.0f}%)\n"
                          f"peso {p['peso']:.0f}%: π pico {float(pi.max()):.1f}%\n"
                          f"peso 10%: π pico {float(pi_rico.max()):.1f}% — el peso amplifica")}


def _resultados(p):
    t, pi, Y, s = _episodio_alimentos(p)
    return {"pico de inflación general (%)": float(pi.max()),
            "peso de alimentos en el IPC (%)": p["peso"],
            "contribución al IPC (shock×peso)": p["shock_alim"] * p["peso"] / 100,
            "caída de producto (índice)": float(Y.min()) - 100,
            "π final": float(pi[-1])}


def _ecuaciones_calibradas(p):
    return [f"contribución $= {p['shock_alim']:+.0f}\\% \\times {p['peso']:.0f}\\% "
            f"= {p['shock_alim'] * p['peso'] / 100:+.1f}$ pp al IPC",
            f"$\\pi_2 = (2 + {p['lam'] * p['alpha']:.2f} \\times 2 + {p['shock_alim'] * p['peso'] / 100:.1f})"
            f"/(1 + {p['lam'] * p['alpha']:.2f}) = "
            f"{(2 + 2 * p['lam'] * p['alpha'] + p['shock_alim'] * p['peso'] / 100) / (1 + p['lam'] * p['alpha']):.1f}$"]


_P0 = {"shock_alim": 30.0, "peso": 40.0, "alpha": 1.0, "lam": 0.5, "T": 14.0}


def _v_peso_amplifica():
    pi_emerg = float(_episodio_alimentos(dict(_P0, peso=40.0))[1].max())
    pi_rico = float(_episodio_alimentos(dict(_P0, peso=10.0))[1].max())
    return pi_emerg > pi_rico, \
        (f"el mismo choque de alimentos da un pico de {pi_emerg:.1f}% con peso 40% y de {pi_rico:.1f}% con 10%: "
         "el peso en el IPC es el amplificador")


def _v_contribucion_exacta():
    """El IPC de cesta fija (Mankiw, p. 86) con dos bienes y sus cantidades: cuánto sube si solo suben los alimentos."""
    malos = []
    for peso in (10.0, 40.0, 60.0):
        q_alim, p_alim, q_resto, p_resto = peso / 2.0, 2.0, (100 - peso) / 5.0, 5.0      # la cesta cuesta 100
        ipc0 = q_alim * p_alim + q_resto * p_resto
        ipc1 = q_alim * p_alim * (1 + _P0["shock_alim"] / 100) + q_resto * p_resto
        if abs(100 * (ipc1 / ipc0 - 1) - _resultados(dict(_P0, peso=peso))["contribución al IPC (shock×peso)"]) > 1e-9:
            malos.append(peso)
    return not malos, ("con una cesta fija de dos bienes el IPC sube 3, 12 y 18 % si los alimentos, que pesan 10, 40 y 60 %, "
                       "suben 30 %: la contribución es shock×peso" if not malos else f"no coincide con peso {malos}")


def _v_regresivo():
    """El impacto de la senda contra la fórmula (π − π* = peso·Δp/(1 + λα)), y el pico, proporcional al peso."""
    malos, pico = [], {}
    for peso in (10.0, 20.0, 40.0):
        for alpha in (0.5, 1.0):
            p = dict(_P0, peso=peso, alpha=alpha)
            pico[peso, alpha] = _resultados(p)["pico de inflación general (%)"] - 2.0
            impacto = float(_episodio_alimentos(p)[1][2]) - 2.0
            if abs(impacto - _P0["shock_alim"] * peso / 100 / (1 + _P0["lam"] * alpha)) > 1e-9:
                malos.append((peso, alpha))
    return not malos and abs(pico[40.0, 1.0] / pico[10.0, 1.0] - 4) < 1e-9, \
        (f"el impacto sobre la meta es peso·Δp/(1+λα) en seis casos, y el pico, {pico[10.0, 1.0]:.1f} pp con peso 10% y "
         f"{pico[40.0, 1.0]:.1f} con 40%, el cuádruple" if not malos else f"no coincide en {malos}")


def _v_transitorio_revierte():
    t, pi, Y, s = _episodio_alimentos(_P0)
    return abs(float(pi[-1]) - 2.0) < 1.5, \
        (f"al apagarse el choque, π baja del pico ({float(pi.max()):.1f}%) a {float(pi[-1]):.1f}% en "
         f"{len(pi) - 1} trimestres, cerca de la meta de 2%")


MODELO = Modelo(
    id="m83", nivel=11,
    nombre="Shock de alimentos",
    xlabel="Período $t$ (trimestres)", ylabel="Inflación (%)",
    parametros=[
        Parametro("shock_alim", _P0["shock_alim"], 0, 60, 5, "Salto de precios de alimentos (%)",
                  grupo="shock", definicion="alza del precio de los alimentos en el trimestre 2; se apaga 30 % por trimestre", unidad="%"),
        Parametro("peso", _P0["peso"], 10, 55, 5, "Peso de alimentos en el IPC (%)",
                  grupo="estructura", definicion="parte de la canasta que son alimentos: el amplificador", unidad="%"),
        Parametro("alpha", _P0["alpha"], 0.3, 2, 0.1, "Dureza de la regla α", grupo="estructura",
                  definicion="cuánto baja la demanda por cada punto de inflación sobre la meta"),
        Parametro("lam", _P0["lam"], 0.2, 1, 0.05, "Pendiente de Phillips λ", grupo="estructura",
                  definicion="puntos de inflación por cada punto de brecha"),
        Parametro("T", _P0["T"], 8, 20, 1, "Trimestres simulados", grupo="experimento", unidad="trimestres",
                  definicion="cuántos trimestres se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué un mismo salto del precio de los alimentos sube más la inflación donde pesan más en la canasta?",
        variables=[("shock_alim", "alza del precio de los alimentos"),
                   ("peso", "cuánto pesan los alimentos en el IPC: el amplificador"),
                   ("π general", "la inflación que resulta; el impulso es shock × peso")],
        derivacion=["s_t = \\Delta\\pi_{IPC} = peso_{alim}\\times\\Delta p_{alim}",
                    "\\pi_t = \\frac{\\pi_{t-1} + \\lambda\\alpha\\pi^* + s_t}{1+\\lambda\\alpha} \\quad (d_t = 0)",
                    "impacto\\;(\\pi_{t-1}=\\pi^*):\\;\\; \\pi_t - \\pi^* = "
                    "\\frac{peso_{alim}\\times\\Delta p_{alim}}{1+\\lambda\\alpha}"],
        contexto=("Una sequía que destruye cosechas reduce la oferta de productos "
                  "agrarios y presiona sus precios al alza: es uno de los "
                  "ejemplos de perturbación de la oferta de Mankiw (1052, p. 426). "
                  "Cuánto de esa alza llega a la inflación general depende del "
                  "peso de los alimentos en la canasta, porque el IPC pondera los "
                  "precios con una cesta fija (p. 86); el BCRP lo dice de la "
                  "energía: el impacto directo depende de su peso en la canasta "
                  "(10175, p. 26). La inflación subyacente del Perú excluye por "
                  "eso los alimentos frescos (1145, p. 8)."),
        autores=("Mankiw (la perturbación de la oferta, el IPC y el modelo DA-OA dinámico)."),
        supuestos=[
            "Solo suben los alimentos; el alza entra al IPC ponderada por su peso.",
            "Sin efecto ingreso para productores agrícolas (los países exportadores de alimentos ganan — matiz de m88).",
            "La inflación esperada es la de ayer; lo que la devuelve a la meta es la regla (α).",
        ],
        ecuaciones=[
            Ecuacion("\\Delta\\pi_{IPC} = peso_{alim}\\times\\Delta p_{alim}",
                     "el amplificador del peso",
                     "la misma subida de los alimentos entra al IPC multiplicada por lo que pesan en la "
                     "canasta.",
                     fuente=Fuente(1052, "86", 87, "signa ponderaciones fijas a los precios de los diferentes bienes",
                                   "el IPC: cesta fija"), numero="s. n.",
                     relacion="algebra",
                     pasos="el IPC es la cesta fija a precios de hoy sobre la del año base: si solo sube el "
                           "precio de los alimentos, la variación del IPC es su parte en el gasto por la "
                           "variación de su precio"),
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
        intuicion=("El mismo evento — una sequía lejana — sube la inflación "
                   "general a 13.2 % donde los alimentos son el 40 % de la canasta "
                   "y a 4.8 % donde son el 10 %: lo que cambia es el tamaño del "
                   "impulso, 12 puntos contra 3. El alza se hereda al trimestre "
                   "siguiente y la regla la va bajando a costa de producto."),
        equilibrio=("La inflación sube mientras dura el impulso y la regla la "
                    "devuelve hacia la meta (3.1 % a los 14 trimestres, verificado); "
                    "el producto queda por debajo de su nivel natural en el camino."),
        limitaciones=[
            "País importador de alimentos: un exportador neto tiene un efecto ingreso (m88).",
            "Un solo hogar: cómo se reparte el golpe entre hogares ricos y pobres queda fuera.",
            "Calibración ilustrativa: la persistencia y los pesos son grandes y exageran el pico y la caída del producto (−11 % en la base).",
        ],
        evolucion=("Es hermano de "
                   "m82 (petróleo). m85 añade el canal cambiario (los alimentos "
                   "importados suben con la devaluación), y m113 es la versión "
                   "peruana con datos del BCRP y el factor climático (El Niño)."),
        fuentes=[Fuente(1052, "426", 427, "La reducción de la oferta de productos agrarios presiona al alza sobre sus precios",
                        "el choque de alimentos como choque de oferta"),
                 Fuente(1145, "8", 13, "que excluye de este índice los precios volátiles de alimentos frescos y combustibles",
                        "por qué los alimentos separan la inflación total de la subyacente en el Perú")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "613", 614, "La respuesta dinámica a una perturbación de la oferta",
                                       "el panel d): la inflación"),
                                "Figura 15.7",
                                ejes="tiempo en abscisas; inflación en ordenadas",
                                como="La senda de la inflación del panel d) para dos tamaños de perturbación, los "
                                     "dos pesos de los alimentos.")],
        referencias=["pendiente: el peso de los alimentos en el IPC de países ricos y pobres no tiene fuente "
                     "comprobada en la biblioteca"],
    ),
    escenarios=[
        Escenario("emergente_golpeado", "shock mayor, de 40%, con peso 40%",
                  {"shock_alim": 40.0, "peso": 40.0},
                  "16 pp de impulso al IPC: la inflación general llega a 16.9 % porque los alimentos "
                  "son el 40 % de la canasta.",
                  cadena=["salto global de precios de alimentos", "peso alto en el IPC (40%)",
                          "contribución = shock×peso = 16 pp", "inflación general alta",
                          "la regla la baja a costa de producto"],
                  fuente=Fuente(10175, "26", 26, "el impacto directo de los mayores precios de la energía estuvo determinado por el peso",
                                "el impacto depende del peso en la canasta")),
        Escenario("mismo_shock_pais_rico", "el mismo 30% con peso 10%",
                  {"shock_alim": 30.0, "peso": 10.0},
                  "solo 3 pp de impulso: la inflación llega a 4.8 % en vez de 13.2 %.",
                  cadena=["mismo shock global", "peso bajo en el IPC (10%)",
                          "contribución = 3 pp", "pico de 4.8 %",
                          "el producto cae 2.8 % en vez de 11.2 %"],
                  fuente=Fuente(10175, "26", 26, "el impacto directo de los mayores precios de la energía estuvo determinado por el peso",
                                "con menos peso, menos impacto")),
        Escenario("guerra_de_ucrania", "choque severo de los alimentos, 50%",
                  {"shock_alim": 50.0, "peso": 40.0},
                  "20 pp de impulso al IPC: la inflación llega a 20.7 %.",
                  cadena=["menos oferta de productos agrarios", "sus precios suben 50 %",
                          "peso de 40 % en la canasta", "20 pp de impulso",
                          "inflación de 20.7 %"],
                  fuente=Fuente(1052, "426", 427, "La reducción de la oferta de productos agrarios presiona al alza sobre sus precios",
                                "un choque de oferta de alimentos mayor")),
    ],
    verificaciones=[
        Verificacion("el peso en el IPC amplifica el shock", _v_peso_amplifica),
        Verificacion("contribución = shock × peso exacta", _v_contribucion_exacta),
        Verificacion("el impacto es peso·Δp/(1+λα) y el pico, proporcional al peso", _v_regresivo),
        Verificacion("al apagarse el choque, π vuelve cerca de la meta", _v_transitorio_revierte),
    ],
    notas="El mismo choque entra al IPC multiplicado por el peso de los alimentos. Perú: m113.",
)

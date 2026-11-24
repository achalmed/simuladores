"""simuladores/macro/modelos/nivel_03/m13_curva_phillips.py — curva de Phillips original (nivel 3).

  π = πe − α(u − un)      (πe fijo; en la versión de 1958-1960, πe ≈ 0)
El "menú" entre inflación y desempleo tal como se leyó en los años 60 —
incluida la historia de su colapso en los 70, que motiva m14.

Procedencia: las citas comprobadas están en Ficha.fuentes.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _pi(u, p):
    return p["pe"] - p["alpha"] * (u - p["un"])


def _curvas(p):
    u = np.linspace(2, 12, 200)
    pi = _pi(u, p)
    return {"lineas": {"$\\pi = \\pi^e - \\alpha\\,(u - u_n)$": (u, pi, config.AZUL2),
                       "inflación cero": (u, np.zeros_like(u), config.GRIS)},
            "puntos": [(p["un"], p["pe"], f"tasa natural $u_n={p['un']:.0f}\\%$"),
                       (p["u_actual"], _pi(p["u_actual"], p), "posición elegida")],
            "anotacion": (f"$\\pi$ en $u={p['u_actual']:.1f}\\%$: ${_pi(p['u_actual'], p):+.1f}\\%$\n"
                          f"'precio' de $-1$ pp de desempleo: $+{p['alpha']:.1f}$ pp de inflación")}


def _resultados(p):
    return {"π en la posición elegida (%)": _pi(p["u_actual"], p),
            "pendiente (−α)": -p["alpha"],
            "u con inflación cero (%)": p["un"] + p["pe"] / p["alpha"],
            "costo en u de bajar π en 1 pp": 1 / p["alpha"],
            "brecha u − un (pp)": p["u_actual"] - p["un"]}


def _ecuaciones_calibradas(p):
    return [f"$\\pi = {p['pe']:.1f} - {p['alpha']:.1f}\\,(u - {p['un']:.1f})$",
            f"$u = {p['u_actual']:.1f} \\;\\Rightarrow\\; \\pi = {_pi(p['u_actual'], p):+.2f}$",
            f"$\\pi = 0 \\;\\Rightarrow\\; u = {p['un'] + p['pe'] / p['alpha']:.2f}$"]


_P0 = {"alpha": 1.5, "un": 6.0, "pe": 0.0, "u_actual": 4.0}


def _v_natural():
    return abs(_pi(_P0["un"], _P0) - _P0["pe"]) < 1e-12, "en u = un la inflación es exactamente πe"


def _v_pendiente():
    pend = (_pi(8.0, _P0) - _pi(6.0, _P0)) / 2.0
    return abs(pend + _P0["alpha"]) < 1e-12, f"pendiente = −α = {pend:.2f}"


def _v_menu():
    return _pi(4.0, _P0) > _pi(8.0, _P0), ("menos desempleo 'compra' más inflación: el menú "
                                           "que los años 60 creyeron permanente")


MODELO = Modelo(
    id="m13", nivel=3,
    nombre="Curva de Phillips (original)",
    xlabel="Desempleo $u$ (%)", ylabel="Inflación $\\pi$ (%)",
    parametros=[
        Parametro("u_actual", _P0["u_actual"], 2.0, 11.0, 0.5, "Desempleo elegido por la política",
                  grupo="política", unidad="%",
                  definicion="desempleo que la política de demanda sostiene"),
        Parametro("alpha", _P0["alpha"], 0.3, 3.0, 0.1, "Sensibilidad α (pendiente)",
                  grupo="curva de Phillips", unidad="pp por pp",
                  definicion="puntos de inflación por cada punto de desempleo bajo la tasa natural"),
        Parametro("un", _P0["un"], 3.0, 9.0, 0.5, "Tasa natural de desempleo un",
                  grupo="curva de Phillips", unidad="%",
                  definicion="desempleo compatible con una inflación igual a la esperada"),
        Parametro("pe", _P0["pe"], 0.0, 8.0, 0.5, "Inflación esperada πe (fija aquí)",
                  grupo="curva de Phillips", unidad="%",
                  definicion="inflación que esperan quienes fijan salarios y precios; aquí constante"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Existe un menú entre inflación y desempleo que la política pueda elegir?",
        contexto=("A. W. Phillips (1958) graficó casi un siglo de datos británicos "
                  "(1861-1957) y encontró una relación negativa "
                  "entre desempleo e inflación salarial. Samuelson y Solow (1960) la "
                  "hallaron en EE.UU. y la llamaron curva de Phillips. Se leyó como un "
                  "MENÚ de política: la sociedad podía 'comprar' menos desempleo "
                  "aceptando más inflación."),
        autores=("Phillips (1958); Samuelson y Solow (1960) le dieron nombre (Blanchard, 1093, "
                 "cap. 9). Era la pieza que le faltaba al IS-LM para hablar de inflación."),
        supuestos=[
            "Las expectativas de inflación (πe) están FIJAS: los trabajadores no incorporan la inflación pasada al negociar salarios — el supuesto que los 70 demolieron.",
            "La relación es estable y explotable por la política (un 'menú').",
            "un (tasa natural) resume fricciones estructurales del mercado laboral, no elegibles por demanda.",
        ],
        ecuaciones=[
            Ecuacion("\\pi = \\pi^e - \\alpha\\,(u - u_n)", "curva de Phillips",
                     "con desempleo bajo (mercado laboral apretado) los salarios — y con ellos los precios — se "
                     "aceleran; α mide cuánto. πe es el ancla: aquí, una constante.",
                     fuente=Fuente(1093, "230", 263, "La inflación depende de la inflación esperada y de la desviación del desempleo con",
                                   "πt = πet − α(ut − un)"), numero="[10.4]",
                     relacion="literal"),
        ],
        intuicion=("Es la cara 'laboral' de la demanda agregada: expandir demanda (m10) "
                   "aprieta el mercado de trabajo, y el poder de negociación empuja "
                   "salarios y precios. Mientras nadie ajuste sus expectativas, el "
                   "gobierno puede ELEGIR un punto de la curva: esa es la lectura de menú."),
        equilibrio=("No hay equilibrio interno: cada punto es una combinación (u, π) "
                    "sostenida por la política de demanda. La 'estabilidad' de la curva "
                    "misma es el supuesto crítico — y resultó falso."),
        limitaciones=[
            "Se rompió en los años 70: la inflación y el desempleo subieron a la vez (estanflación, m19) — puntos imposibles para esta curva con πe fija.",
            "Friedman (1968) y Phelps (1967) explicaron por qué ANTES del colapso: πe no se queda quieta; los trabajadores aprenden.",
            "Confunde una correlación de corto plazo con una relación estructural explotable — el ejemplo canónico de la crítica de Lucas (m42).",
        ],
        evolucion=("m14 le añade lo que faltaba: expectativas que se mueven. El menú se "
                   "vuelve transitorio, la curva de largo plazo se hace VERTICAL en un, "
                   "y explotar el trade-off pasa a costar aceleración inflacionaria. Es "
                   "el episodio más didáctico del currículo sobre cómo un modelo muere "
                   "por sus datos — y renace corregido."),
        variables=[
            ("π", "inflación — endógena"),
            ("u", "desempleo — lo fija la política de demanda"),
            ("πe", "inflación esperada — exógena y constante"),
            ("un, α", "tasa natural y pendiente — parámetros"),
        ],
        derivacion=[
            "\\pi = \\pi^e - \\alpha\\,(u - u_n)",
            "\\pi^e = 0 \\;\\Rightarrow\\; \\pi = \\alpha\\,(u_n - u)",
            "\\pi = 0 \\;\\Rightarrow\\; u = u_n + \\frac{\\pi^e}{\\alpha}",
            "\\frac{d\\pi}{du} = -\\alpha",
        ],
        fuentes=[Fuente(1052, "564", 565, "existía una relación negativa entre la tasa de paro y la tasa de inflación",
                        "la regularidad de Phillips (1958) con salarios del Reino Unido"),
                 Fuente(1052, "562", 563, "La desviación del paro con respecto a la tasa natural, llamada paro cíclico",
                        "π = Eπ − β(u − un), con Eπ fija en este modelo")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "570", 571, "La disyuntiva, a corto plazo, entre la inflación y el paro",
                                       "la curva de Phillips a corto plazo"),
                                "Figura 14.4",
                                ejes="paro u en abscisas; inflación π en ordenadas",
                                como="La recta de pendiente −β que pasa por (un, Eπ).")],
    ),
    escenarios=[
        Escenario("pleno_empleo_60s", "la política empuja u hasta 3% (bajo un=6%)",
                  {"u_actual": 3.0},
                  "π sube a +4.5%: con πe fija parece un punto sostenible del menú — m14 "
                  "muestra qué pasa cuando πe se ajusta.",
                  cadena=["política de demanda ↑", "↓u bajo un", "mercado laboral apretado",
                          "↑ salarios", "↑π (movimiento SOBRE la curva)"],
                  fuente=Fuente(1052, "569", 570, "Pueden aumentar la demanda agregada para reducir el paro y elevar la inflación",
                                "menos paro a cambio de más inflación, con Eπ dada")),
        Escenario("disciplina", "se tolera u=8% para enfriar precios",
                  {"u_actual": 8.0},
                  "π cae a −3% (deflación): el mismo menú leído al revés.",
                  cadena=["demanda contenida", "↑u sobre un", "poder salarial cede",
                          "↓π hasta la deflación"],
                  fuente=Fuente(1052, "569", 570, "pueden reducir la demanda agregada para elevar el paro y reducir la inflación",
                                "el menú al revés")),
        Escenario("curva_empinada", "salarios muy sensibles (α = 2.5)",
                  {"alpha": 2.5},
                  "cada punto de desempleo 'compra' más desinflación: α es el término de "
                  "intercambio del menú.",
                  cadena=["↑α", "salarios más sensibles a la brecha",
                          "el mismo Δu compra más Δπ", "menú más empinado"],
                  fuente=Fuente(1052, "566", 567, "El parámetro β mide la sensibilidad de la inflación al paro cíclico",
                                "β es la pendiente")),
    ],
    verificaciones=[
        Verificacion("π(un) = πe", _v_natural),
        Verificacion("pendiente = −α", _v_pendiente),
        Verificacion("trade-off: menos u, más π", _v_menu),
    ],
    notas="La curva que los 70 rompieron: m14 cuenta la reconstrucción (Friedman-Phelps).",
)

"""simuladores/macro/modelos/nivel_06/m40_metas_inflacion.py — inflación objetivo: el ancla nominal moderna (nivel 6).

Un régimen de metas ancla las expectativas: cada período, la inflación es
jalada hacia la meta con fuerza θ (el ANCLAJE, resultado de credibilidad):
  π_{t+1} = π* + (1−θ)(π_t − π*)
Con θ alto los desvíos mueren rápido (semivida = ln2/−ln(1−θ)); con θ≈0 la
inflación se queda donde está. El gráfico compara AMBOS regímenes con el mismo
punto de partida. Los datos del Perú están en el nivel 12.
Procedencia: curva de Phillips (21.6) de De Gregorio (182, p. 593) con πe = π*
y el producto en su nivel de pleno empleo; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _senda(pi0, theta, meta, T):
    pi = np.empty(int(T) + 1)
    pi[0] = pi0
    for t in range(int(T)):
        pi[t + 1] = meta + (1 - theta) * (pi[t] - meta)
    return pi


def _curvas(p):
    T = int(round(p["T"]))
    t = np.arange(T + 1)
    con = _senda(p["pi0"], p["theta"], p["pi_meta"], T)
    sin = _senda(p["pi0"], p["theta_debil"], p["pi_meta"], T)
    return {"lineas": {f"con ancla ($\\theta = {p['theta']:.2f}$)": (t, con, config.AZUL2),
                       f"sin ancla ($\\theta = {p['theta_debil']:.2f}$)": (t, sin, config.ROJO),
                       "meta $\\pi^*$": (t, np.full(T + 1, p["pi_meta"]), config.GRIS)},
            "anotacion": (f"semivida con ancla: {np.log(2) / -np.log(1 - p['theta']):.1f} períodos\n"
                          f"semivida sin ancla: {np.log(2) / -np.log(1 - p['theta_debil']):.1f}\n"
                          "θ no se decreta: se GANA (m41)")}


def _resultados(p):
    T = int(round(p["T"]))
    con = _senda(p["pi0"], p["theta"], p["pi_meta"], T)
    sin = _senda(p["pi0"], p["theta_debil"], p["pi_meta"], T)
    return {"semivida con ancla (períodos)": float(np.log(2) / -np.log(1 - p["theta"])),
            "semivida sin ancla": float(np.log(2) / -np.log(1 - p["theta_debil"])),
            "π con ancla al final (%)": float(con[-1]),
            "π sin ancla al final (%)": float(sin[-1]),
            "desvío inicial (pp)": p["pi0"] - p["pi_meta"]}


def _ecuaciones_calibradas(p):
    return [f"$\\pi_{{t+1}} = {p['pi_meta']:.1f} + {1 - p['theta']:.2f}\\,(\\pi_t - {p['pi_meta']:.1f})$",
            f"$semivida = \\ln 2 / (-\\ln{1 - p['theta']:.2f}) = "
            f"{np.log(2) / -np.log(1 - p['theta']):.1f}$"]


_P0 = {"theta": 0.6, "theta_debil": 0.08, "pi_meta": 2.0, "pi0": 8.0, "T": 12.0}


def _v_geometrica():
    pi = _senda(_P0["pi0"], _P0["theta"], _P0["pi_meta"], 30)
    desv = pi - _P0["pi_meta"]
    razones = desv[1:6] / desv[0:5]
    return bool(np.all(np.abs(razones - (1 - _P0["theta"])) < 1e-12)), \
        f"el desvío decae exactamente a razón (1−θ) = {1 - _P0['theta']:.2f} por período"


def _v_semivida():
    theta = _P0["theta"]
    pi = _senda(_P0["pi0"], theta, _P0["pi_meta"], 60)
    desv = np.abs(pi - _P0["pi_meta"])
    idx = int(np.argmax(desv <= desv[0] / 2))
    teo = np.log(2) / -np.log(1 - theta)
    return abs(idx - np.ceil(teo)) < 1 + 1e-9, \
        f"semivida simulada ({idx}) = ⌈ln2/−ln(1−θ)⌉ ({teo:.2f}): la fórmula gobierna"


def _v_ancla_acelera():
    r = _resultados(_P0)
    s1, s2 = r["semivida con ancla (períodos)"], r["semivida sin ancla"]
    simulada = {}                                     # lo que tarda cada senda simulada en bajar del 50 % del desvío
    for th in (_P0["theta"], _P0["theta_debil"]):
        d = _senda(_P0["pi0"], th, _P0["pi_meta"], 60) - _P0["pi_meta"]
        simulada[th] = int(np.argmax(d <= d[0] / 2))
    ok = (s1 < 1.0 and s2 > 8 and simulada[_P0["theta"]] == np.ceil(s1) and simulada[_P0["theta_debil"]] == np.ceil(s2))
    return ok, (f"el mismo desvío se reduce a la mitad en {s1:.1f} períodos con ancla y "
                                      f"tarda {s2:.1f} sin ella ({s2 / s1:.0f} veces más): θ ES el régimen")


def _v_sin_ancla_persiste():
    pi = _senda(_P0["pi0"], _P0["theta_debil"], _P0["pi_meta"], int(_P0["T"]))
    frac = (pi[-1] - _P0["pi_meta"]) / (_P0["pi0"] - _P0["pi_meta"])
    return frac > 1 / 3, (f"con θ={_P0['theta_debil']:.2f}, tras {int(_P0['T'])} períodos aún queda "
                          f"el {100 * frac:.0f}% del desvío (π={pi[-1]:.1f}%): sin ancla, la inflación persiste")


MODELO = Modelo(
    id="m40", nivel=6,
    nombre="Inflación objetivo (metas)",
    xlabel="Período $t$", ylabel="Inflación $\\pi$ (%)",
    parametros=[
        Parametro("theta", _P0["theta"], 0.05, 0.95, 0.05, "Anclaje θ (régimen con metas)", grupo="régimen",
                  definicion="fuerza con que las expectativas jalan π a la meta"),
        Parametro("theta_debil", _P0["theta_debil"], 0.01, 0.4, 0.01, "Anclaje sin régimen", grupo="régimen",
                  definicion="el contrafactual: casi todos repiten la inflación pasada"),
        Parametro("pi0", _P0["pi0"], 2, 15, 0.5, "Inflación inicial π0 (%)", grupo="situación",
                  definicion="el desvío que hay que domar", unidad="%"),
        Parametro("pi_meta", _P0["pi_meta"], 1, 4, 0.5, "Meta π* (%)", grupo="régimen",
                  definicion="pública y explícita: la mitad de su poder está en anunciarla", unidad="%"),
        Parametro("T", _P0["T"], 6, 30, 1, "Períodos simulados", grupo="situación", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué anunciar un número — y cumplirlo — vuelve baratos los shocks de inflación?",
        variables=[("π_t", "inflación — endógena, jalada por el ancla"),
                   ("θ", "anclaje — NO es un instrumento: es credibilidad acumulada (m41)"),
                   ("π*", "la meta pública — el número que coordina expectativas")],
        derivacion=["\\pi_{t+1} - \\pi^* = (1-\\theta)\\,(\\pi_t - \\pi^*)",
                    "\\pi_t - \\pi^* = (1-\\theta)^t\\,(\\pi_0 - \\pi^*)",
                    "t_{1/2} = \\frac{\\ln 2}{-\\ln(1-\\theta)}"],
        contexto=("Cuando la velocidad es inestable (m34) una meta de dinero no ancla la "
                  "inflación; el régimen de metas ancla directamente la inflación: el "
                  "banco central anuncia la que quiere y responde por cumplirla. Nueva "
                  "Zelanda lo adoptó a principios de la década de 1990 (De Gregorio, "
                  "182, p. 540); en el Perú, la independencia del banco central y la "
                  "transparencia de las metas han reforzado la credibilidad y el anclaje "
                  "de las expectativas (Calibre 10381, p. 119). El "
                  "mecanismo: cuando el público CREE en la meta, fija "
                  "precios y salarios con ella — y la SRAS (m21) deja de perseguir "
                  "la inflación pasada."),
        autores=("La curva de Phillips con indexación es (21.6) de De Gregorio (182); las "
                 "metas y el anclaje en el Perú, del Reporte de Inflación del BCRP "
                 "(Calibre 10381)."),
        supuestos=[
            "θ es el peso λ de la inflación esperada en la curva de Phillips (21.6): una fracción θ mira a la meta, πe = π*, y el resto repite la inflación pasada; en m41 se explica por qué la credibilidad se gana o se pierde.",
            "El producto está en su nivel de pleno empleo (y = ȳ) y no hay choques de oferta después del desvío inicial.",
            "El proceso jala hacia π* sin costo real explícito: la tasa de sacrificio (m14) vive detrás de θ — anclar AHORRA sacrificio, no lo elimina.",
            "Shocks de una vez (π0): choques repetidos de oferta tensionan el esquema.",
        ],
        ecuaciones=[
            Ecuacion("\\pi_{t+1} = \\pi^* + (1-\\theta)(\\pi_t - \\pi^*)", "el ancla en acción",
                     "cada período, una fracción θ del desvío se evapora porque contratos y expectativas ya apuntan "
                     "a π*: la meta hace parte del trabajo de la tasa.",
                     fuente=Fuente(182, "593", 614, "sencilla y realista de especificar",
                                   "yt = ȳ + α[πt − λπe − (1 − λ)πt−1] + ξt"), numero="(21.6)",
                     relacion="algebra",
                     pasos="(21.6), y = ȳ + α[πt − λπe − (1 − λ)πt−1] + ξ, con y = ȳ, ξ = 0 y πe = π*: πt = λπ* + (1 "
                           "− λ)πt−1; con θ = λ, adelantada un período",
                     notacion="λ → θ"),
            Ecuacion("t_{1/2} = \\ln 2 / (-\\ln(1-\\theta))", "el dividendo de credibilidad",
                     "con θ = 0.6 la mitad del desvío se va en 0.8 períodos; con θ = 0.08 tarda 8.3: la diferencia entre "
                     "dos regímenes ante el mismo desvío.",
                     fuente=Fuente(182, "593", 614, "sencilla y realista de especificar",
                                   "yt = ȳ + α[πt − λπe − (1 − λ)πt−1] + ξt"), numero="(21.6)",
                     relacion="algebra",
                     pasos="de la anterior, πt − π* = (1 − θ)^t(π0 − π*), y (1 − θ)^t = 1/2",
                     notacion="λ → θ"),
        ],
        intuicion=("La meta es una profecía autocumplida institucionalizada: si "
                   "todos esperan 2%, negocian al 2%, y la inflación efectiva gravita "
                   "al 2%. El gráfico de "
                   "dos líneas es el argumento completo: mismo shock, mismo país, "
                   "dos regímenes — con θ = 0.6, a los dos períodos queda el 16% del "
                   "desvío; con θ = 0.08, el 85%. Con ancla, los picos de π vuelven "
                   "solos (m99 lo mira con datos del Perú)."),
        equilibrio=("π* es el punto fijo, globalmente estable para θ∈(0,1] "
                    "(verificado: decaimiento geométrico exacto y semivida = "
                    "fórmula). Con θ→0 el punto fijo existe pero es irrelevante a "
                    "horizonte humano: el desvío persiste."),
        limitaciones=[
            "θ exógeno es la simplificación central: la credibilidad se GANA con historial y se pierde con un desliz — m41 endogeneiza el porqué.",
            "Sin distinción demanda/oferta: ante shocks de oferta la meta estricta puede costar producto: por eso la meta se busca en un horizonte.",
            "El ancla ata expectativas de INFLACIÓN, no burbujas ni tipo de cambio: los flancos abiertos son el nivel 7 y el 10.",
        ],
        evolucion=("El régimen queda montado: instrumento (m39) + regla (m38) + "
                   "ancla (m40). Falta el fundamento de todo: POR QUÉ atarse funciona "
                   "— la inconsistencia temporal y su solución institucional (m41) — "
                   "y el papel de las expectativas racionales (m42). La "
                   "inflación peruana, con datos, es m99."),
        fuentes=[Fuente(10381, "119", 2, "la credibilidad de la política monetaria y el anclaje de las expectativas de inflación",
                        "metas explícitas, credibilidad y anclaje en el Perú"),
                 Fuente(1052, "602", 603, "la inflación y la inflación esperada son iguales a la tasa de inflación fijada como",
                        "el punto fijo: π = π* en el largo plazo")],
        graficos=[FuenteGrafica("deriva", Fuente(182, "593", 614, "El término en", "yt = ȳ + α[πt − λπe − (1 − λ)πt−1]"),
                                "(21.6)", ejes="tiempo en abscisas; inflación en ordenadas",
                                como="La senda decreciente de la inflación del panel d) desde el desvío hasta la meta; se añade la senda con menos anclaje. No es la curva de Figura 15.7 (Calibre 1052, p. 613): se toma solo su idea.",
                                busqueda=[1052, 182, 9910])],
    ),
    escenarios=[
        Escenario("adopcion_del_regimen", "un país adopta metas: θ pasa de 0.08 a 0.7",
                  {"theta": 0.7},
                  "el mismo desvío de 6 pp se reduce a la mitad en 0.6 períodos en vez de "
                  "8.3: un régimen contado por un parámetro.",
                  cadena=["meta pública + independencia + historial", "↑θ",
                          "contratos apuntan a π*", "los desvíos mueren solos",
                          "la tasa trabaja menos (m38) para lo mismo"],
                  fuente=Fuente(10381, "119", 2, "la credibilidad de la política monetaria y el anclaje de las expectativas de inflación",
                                "metas explícitas y anclaje en el Perú")),
        Escenario("ancla_perdida", "crisis de credibilidad: θ cae a 0.05",
                  {"theta": 0.05},
                  "tras 12 períodos π sigue en 5.2%, más de la mitad del desvío — sin "
                  "ancla, cada choque se hereda (m14).",
                  cadena=["desliz o dominancia fiscal", "↓θ", "expectativas miran π pasada",
                          "el desvío persiste", "desinflar exigirá sacrificio (m14)"],
                  fuente=Fuente(182, "602", 623, "La inercia de la curva de Phillips",
                                "1 − λ mayor: el desvío se hereda")),
        Escenario("choque_de_alimentos", "shock transitorio: π0 = 5% con ancla fuerte",
                  {"pi0": 5.0, "theta": 0.7},
                  "en 2 períodos π está en 2.3%, casi en la meta: el choque no se "
                  "hereda (m99 lo mira con datos del Perú).",
                  cadena=["shock de oferta puntual", "π salta sobre la meta",
                          "la fracción θ mira a la meta",
                          "π regresa sola: queda 1 − θ del desvío en cada período"],
                  fuente=Fuente(1052, "613", 614, "La respuesta dinámica a una perturbación de la oferta",
                                "la inflación sube y vuelve a la meta")),
    ],
    verificaciones=[
        Verificacion("decaimiento geométrico exacto a razón (1−θ)", _v_geometrica),
        Verificacion("semivida simulada = fórmula", _v_semivida),
        Verificacion("el ancla acorta la semivida unas once veces", _v_ancla_acelera),
        Verificacion("sin ancla, el desvío persiste", _v_sin_ancla_persiste),
    ],
    notas="Una profecía autocumplida con directorio y memoria: θ no se decreta, se gana (m41).",
)

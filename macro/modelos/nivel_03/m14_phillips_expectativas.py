"""simuladores/macro/modelos/nivel_03/m14_phillips_expectativas.py — Phillips aumentada por expectativas (nivel 3).

Expectativas ADAPTATIVAS: πe_t = π_{t−1}. La curva se vuelve dinámica:
  π_t = π_{t−1} − α(u − un)   →   Δπ = α(un − u)  por período
Mantener u < un no compra un punto del menú: compra ACELERACIÓN permanente
de la inflación (hipótesis aceleracionista). En u = un, π se queda donde
esté — la curva de largo plazo es vertical.

Procedencia: las citas comprobadas están en Ficha.fuentes.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _simular(p):
    T = int(round(p["T"]))
    pi = np.empty(T + 1)
    pi[0] = p["pi0"]
    for t in range(1, T + 1):
        pi[t] = pi[t - 1] + p["alpha"] * (p["un"] - p["u_mantenida"])
    return np.arange(T + 1), pi


def _curvas(p):
    t, pi = _simular(p)
    u = np.linspace(min(p["un"], p["u_mantenida"]) - 2, max(p["un"], p["u_mantenida"]) + 2, 100)
    pe_f = float(pi[-2]) if len(pi) > 1 else p["pi0"]                      # πe del último período = π_{T−1}
    corto = lambda pe: pe - p["alpha"] * (u - p["un"])
    bajo, alto = float(min(pi.min(), p["pi0"])) - 1, float(max(pi.max(), p["pi0"])) + 1
    return {"lineas": {"corto plazo con $\\pi^e$ inicial": (u, corto(p["pi0"]), config.AZUL2),
                       "corto plazo con $\\pi^e$ final": (u, corto(pe_f), config.ROJO),
                       "largo plazo ($u = u_n$)": (np.full(2, p["un"]), np.array([bajo, alto]), config.GRIS),
                       "trayectoria": (np.r_[p["un"], np.full(len(pi) - 1, p["u_mantenida"])], pi, config.VERDE)},
            "puntos": [(p["un"], p["pi0"], "inicio"), (p["u_mantenida"], float(pi[-1]), "final")],
            "anotacion": (f"$u$ mantenida $= {p['u_mantenida']:.1f}\\%$  ($u_n = {p['un']:.1f}\\%$)\n"
                          f"$\\Delta\\pi$ por período $= \\alpha(u_n-u) = "
                          f"{p['alpha'] * (p['un'] - p['u_mantenida']):+.2f}$ pp\n"
                          f"$\\pi$ tras {int(p['T'])} períodos: ${pi[-1]:.1f}\\%$")}


def _resultados(p):
    _, pi = _simular(p)
    return {"π final (%)": float(pi[-1]),
            "Δπ por período (pp)": p["alpha"] * (p["un"] - p["u_mantenida"]),
            "brecha u − un (pp)": p["u_mantenida"] - p["un"],
            "πe final (%)": float(pi[-2]) if len(pi) > 1 else p["pi0"],
            "π acumulada sobre la inicial (pp)": float(pi[-1]) - p["pi0"]}


def _ecuaciones_calibradas(p):
    _, pi = _simular(p)
    dpi = p["alpha"] * (p["un"] - p["u_mantenida"])
    return [f"$\\pi_t = \\pi_{{t-1}} + {p['alpha']:.1f}\\,({p['un']:.1f} - {p['u_mantenida']:.1f})$",
            f"$\\Delta\\pi = {dpi:+.2f}$",
            f"$\\pi_{{T={int(round(p['T']))}}} = {pi[-1]:.1f}$"]


_P0 = {"alpha": 1.5, "un": 6.0, "u_mantenida": 5.0, "pi0": 2.0, "T": 15.0}


def _v_aceleracion():
    _, pi = _simular(_P0)
    dpi = np.diff(pi)
    teo = _P0["alpha"] * (_P0["un"] - _P0["u_mantenida"])
    return bool(np.all(np.abs(dpi - teo) < 1e-12)), (f"aceleración constante de {teo:+.2f} pp por "
                                                     "período mientras u < un (aceleracionista)")


def _v_natural_estable():
    _, pi = _simular(dict(_P0, u_mantenida=_P0["un"]))
    return bool(np.all(np.abs(pi - _P0["pi0"]) < 1e-12)), ("en u = un la inflación se queda donde está: "
                                                           "la Phillips de largo plazo es VERTICAL")


def _v_desinflacion_simetrica():
    _, pi_frio = _simular(dict(_P0, u_mantenida=7.0))
    _, pi_calor = _simular(dict(_P0, u_mantenida=5.0))
    d_frio, d_calor = pi_frio[-1] - pi_frio[0], pi_calor[-1] - pi_calor[0]
    return abs(d_frio + d_calor) < 1e-9, ("la desinflación es el espejo exacto: enfriar 1 pp de u "
                                          "por encima de un desinfla lo que 1 pp por debajo infla")


MODELO = Modelo(
    id="m14", nivel=3,
    nombre="Phillips aumentada por expectativas",
    xlabel="Desempleo $u$ (%)", ylabel="Inflación $\\pi$ (%)",
    parametros=[
        Parametro("u_mantenida", _P0["u_mantenida"], 3.0, 9.0, 0.25, "Desempleo que la política mantiene",
                  grupo="política", unidad="%",
                  definicion="desempleo que la política de demanda sostiene todos los períodos"),
        Parametro("un", _P0["un"], 4.0, 8.0, 0.5, "Tasa natural un", grupo="curva de Phillips", unidad="%",
                  definicion="desempleo compatible con una inflación estable"),
        Parametro("alpha", _P0["alpha"], 0.3, 3.0, 0.1, "Sensibilidad α",
                  grupo="curva de Phillips", unidad="pp por pp",
                  definicion="puntos de inflación por cada punto de desempleo bajo la tasa natural"),
        Parametro("pi0", _P0["pi0"], 0.0, 10.0, 0.5, "Inflación inicial π0", grupo="simulación", unidad="%",
                  definicion="inflación heredada en el período 0"),
        Parametro("T", _P0["T"], 5, 40, 1, "Períodos simulados", grupo="simulación", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Qué pasa con la inflación si la política intenta sostener el "
                  "desempleo por debajo de su tasa natural?"),
        variables=[("π_t", "inflación — endógena"),
                   ("πe_t", "inflación esperada — endógena (adaptativa: π_{t−1})"),
                   ("u", "desempleo — aquí instrumento de la política"),
                   ("un", "tasa natural — ancla real exógena")],
        derivacion=["\\pi_t = \\pi^e_t - \\alpha\\,(u - u_n)",
                    "\\pi^e_t = \\pi_{t-1} \\;\\;(adaptativas)",
                    "\\Rightarrow\\; \\pi_t - \\pi_{t-1} = \\alpha\\,(u_n - u)"],
        contexto=("En 1967-68, con la Phillips original en su apogeo, Friedman y Phelps "
                  "predijeron su colapso: los trabajadores negocian salarios REALES, así "
                  "que la inflación pasada se incorpora a las expectativas y la curva se "
                  "desplaza hacia arriba. Mantener el desempleo bajo la tasa natural "
                  "exigiría sorprender a la gente con inflación cada vez MAYOR. Los 70 "
                  "les dieron la razón (Blanchard, 1093, p. 215)."),
        autores=("Friedman (1968, 'The Role of Monetary Policy'); Phelps (1967), "
                 "independientemente. La hipótesis de la tasa natural es de ambos; la "
                 "aplicación desinflacionaria célebre es la de la Reserva Federal de Volcker "
                 "(Mankiw, 1052, p. 568)."),
        supuestos=[
            "Expectativas ADAPTATIVAS: πe_t = π_{t−1} (se aprende del pasado, con un período de rezago).",
            "La tasa natural un es un ancla real que la política de demanda no puede mover.",
            "α estable (la estructura de negociación salarial no cambia con el régimen — supuesto que Lucas discutirá, m42).",
        ],
        ecuaciones=[
            Ecuacion("\\pi_t = \\pi_{t-1} - \\alpha\\,(u - u_n)", "Phillips con expectativas adaptativas",
                     "la Phillips de m13 con πe = π_{t−1}: la curva de corto plazo se re-dibuja cada período a la "
                     "altura de la inflación heredada.",
                     fuente=Fuente(1052, "565", 566, "En este caso, podemos expresar la curva de Phillips de la forma siguiente",
                                   "π = π−1 − β(u − un) + v"), numero="s. n.",
                     relacion="literal",
                     notacion="β → α; sin perturbación de la oferta (v = 0)"),
            Ecuacion("\\Delta\\pi = \\alpha\\,(u_n - u)", "hipótesis aceleracionista",
                     "u < un no fija una inflación ALTA sino una inflación CRECIENTE: el menú de m13 solo existe "
                     "mientras la gente no aprende.",
                     fuente=Fuente(1093, "230", 263, "Cuando el desempleo es inferior a la tasa natural, la inflación aumenta",
                                   "πt − πt−1 = −α(ut − un)"), numero="[10.5]",
                     relacion="literal"),
            Ecuacion("u = u_n \\;\\Rightarrow\\; \\pi_t = \\pi_{t-1}", "Phillips de largo plazo vertical",
                     "cualquier inflación es compatible con u = un: a largo plazo no hay trade-off que explotar.",
                     fuente=Fuente(1093, "230", 263, "Cuando el desempleo es inferior a la tasa natural, la inflación aumenta",
                                   "[10.5]"), numero="[10.5]",
                     relacion="algebra", pasos="de [10.5], πt − πt−1 = −α(ut − un), con u = un"),
        ],
        intuicion=("El menú de m13 era una ilusión óptica de corto plazo: funcionaba "
                   "solo mientras la inflación efectiva superara a la esperada. En "
                   "cuanto las expectativas alcanzan a la realidad, hace falta MÁS "
                   "inflación para la misma sorpresa — la espiral de los 70. La lectura "
                   "inversa es igual de dura: desinflar exige mantener u > un por un "
                   "tiempo (la recesión de Volcker), y ese costo es la tasa de "
                   "sacrificio."),
        equilibrio=("El único reposo inflacionario es u = un (π constante en cualquier "
                    "nivel). Fuera de ahí, π sigue una escalera sin techo ni piso: el "
                    "proceso es inestable por diseño — esa inestabilidad ES el mensaje."),
        limitaciones=[
            "Las expectativas adaptativas son mecánicas: si la política es sistemática, agentes racionales la anticipan y el trade-off desaparece aún más rápido (Lucas, m42; Sargent sobre el fin de hiperinflaciones).",
            "un no es observable ni tiene por qué ser fija; el modelo la toma como dada.",
            "Con inflación casi nula o deflación la relación puede debilitarse o desaparecer (Blanchard, 1093, p. 221); aquí es lineal en todo el rango.",
        ],
        evolucion=("De aquí salen tres rutas del currículo: la crítica de expectativas "
                   "racionales (m42), la curva de Phillips nuevo keynesiana con "
                   "expectativas FORWARD-looking (m55), y la maquinaria de "
                   "desinflación con credibilidad (m40-m41)."),
        fuentes=[Fuente(1052, "565", 566, "que establece que la inflación depende de la inflación pasada, del paro cíclico",
                        "π = π(−1) − β(u − un): la versión con inercia"),
                 Fuente(1052, "571", 572, "A largo plazo, se cumple la dicotomía clásica: el paro retorna a su tasa",
                        "la curva de largo plazo vertical")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "570", 571, "Los desplazamientos de la disyuntiva a corto plazo",
                                       "la curva es más alta con más inflación esperada"),
                                "Figura 14.5",
                                ejes="paro u en abscisas; inflación π en ordenadas",
                                como="Las dos curvas de corto plazo (inflación esperada baja y alta); se añaden la "
                                     "vertical de largo plazo en un y la trayectoria.")],
    ),
    escenarios=[
        Escenario("espiral_de_los_70", "mantener u=4.5% (1.5 pp bajo la natural) 10 períodos",
                  {"u_mantenida": 4.5, "T": 10.0},
                  "la inflación sube 2.25 pp CADA período: de 2% a 24.5% en 10 — no es un "
                  "punto del menú, es una inflación que crece mientras u < un.",
                  cadena=["u < un sostenido", "π sorprende a πe", "πe = π_{t−1} se revisa al alza",
                          "la curva de CP se desplaza", "π acelera α(un−u) CADA período"],
                  fuente=Fuente(1093, "230", 263, "Cuando el desempleo es inferior a la tasa natural, la inflación aumenta",
                                "u < un: la inflación sube cada período")),
        Escenario("volcker", "recesión deliberada: u=7% durante 5 períodos",
                  {"u_mantenida": 7.0, "pi0": 10.0, "T": 5.0},
                  "π baja 1.5 pp por período, de 10% a 2.5%: la desinflación funciona, pero su "
                  "precio en desempleo acumulado es la tasa de sacrificio.",
                  cadena=["u > un sostenido", "π queda bajo πe", "expectativas se revisan a la baja",
                          "desinflación de α(u−un) por período", "costo acumulado = sacrificio"],
                  fuente=Fuente(1052, "568", 569, "la Reserva Federal siguió obstinadamente una política monetaria destinada a reducir la inflación",
                                "la desinflación con paro alto de 1982-1983")),
        Escenario("en_la_natural", "la política respeta un: u = 6%",
                  {"u_mantenida": 6.0},
                  "π se queda exactamente en π0 para siempre: cualquier inflación es "
                  "estable en un — por eso el largo plazo es vertical.",
                  cadena=["u = un", "sin sorpresas de precios", "πe alcanza a π",
                          "π constante en π0", "Phillips de largo plazo VERTICAL"],
                  fuente=Fuente(1052, "565", 566, "la continua subida del nivel de precios ni se acelera ni se desacelera",
                                "en la NAIRU la inflación no cambia")),
    ],
    verificaciones=[
        Verificacion("aceleración constante α(un−u)", _v_aceleracion),
        Verificacion("en u=un la inflación no se mueve (LP vertical)", _v_natural_estable),
        Verificacion("desinflación simétrica a la inflación", _v_desinflacion_simetrica),
    ],
    notas="Modelo DINÁMICO: el tiempo no está en un eje, sino en la trayectoria que salta de una curva de corto plazo a la siguiente.",
)

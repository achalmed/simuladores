"""simuladores/macro/modelos/nivel_08/m58_shock_tecnologico.py — el choque tecnológico: la IRF del RBC (nivel 8).

Las respuestas de Romer (2011, figuras 5.2 y 5.3) a un choque de 1 % en la tecnología: Ã decae con (5.9), el capital se
mueve con (5.53), consumo y trabajo con (5.43) y (5.44), y el producto con (5.54). Los coeficientes los resuelve _rbc.py.

Procedencia: Romer (2011, pp. 207-213), en la biblioteca; calibración de la p. 211.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_08 import _rbc
import config


def _sol(p):
    return _rbc.resolver(p["alpha_n"], p["eta"], p["rho_a"], delta=p["delta"], g_y=p["g_y"])


def _irfs(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    a = p["a0"] * p["rho_a"] ** np.arange(T + 1)
    y, l, c, i, k = _rbc.sendas(a, 0.0, _sol(p))
    return np.arange(T + 1), a, y, l, c, i, k


def _curvas(p):
    t, a, y, l, c, i, k = _irfs(p)
    return {"lineas": {"producto $y_t$": (t, y, config.AZUL2),
                       "consumo $c_t$": (t, c, config.VERDE),
                       "capital $k_t$": (t, k, config.DORADO),
                       "trabajo $l_t$": (t, l, config.ROJO)},
            "anotacion": (f"impacto: $y={float(y[0]):.2f}$, $c={float(c[0]):.2f}$, "
                          f"$l={float(l[0]):.2f}$ (por $a_0={p['a0']:.2f}$)\n"
                          f"el consumo llega al máximo en $t={int(np.argmax(c))}$\n"
                          f"el capital, en $t={int(np.argmax(k))}$")}


def _resultados(p):
    t, a, y, l, c, i, k = _irfs(p, T=400)
    return {"impacto en el producto": float(y[0]),
            "impacto en el consumo (aCA·a0)": float(c[0]),
            "impacto en el trabajo (aLA·a0)": float(l[0]),
            "impacto en la inversión": float(i[0]),
            "consumo máximo": float(np.max(c)),
            "trimestre del máximo del consumo": float(np.argmax(c)),
            "capital máximo": float(np.max(k))}


def _ecuaciones_calibradas(p):
    s = _sol(p)
    return [f"$\\tilde A_t = {p['a0']:.2f} \\times {p['rho_a']:.2f}^{{\\,t}}$",
            f"$\\tilde K_{{t+1}} = {s['bKK']:.2f}\\,\\tilde K_t + {s['bKA']:.2f}\\,\\tilde A_t$",
            f"$\\tilde C_t = {s['aCK']:.2f}\\,\\tilde K_t + {s['aCA']:.2f}\\,\\tilde A_t$",
            f"$\\tilde L_t = {s['aLK']:.2f}\\,\\tilde K_t + {s['aLA']:.2f}\\,\\tilde A_t$"]


_P0 = {"a0": 1.0, "rho_a": 0.95, "eta": 2.0, "alpha_n": 0.67,
       "g_y": 0.2, "delta": 0.025, "T": 40.0}
_OBRA = dict(_P0, alpha_n=2 / 3)


def _v_impacto():
    t, a, y, l, c, i, k = _irfs(_OBRA)
    ok = abs(y[0] - 0.90) < 0.005 and abs(l[0] - 0.35) < 0.005 and abs(c[0] - 0.38) < 0.005 and k[0] == 0
    return ok, (f"en el trimestre del choque: trabajo {l[0]:.2f}, consumo {c[0]:.2f} y producto {y[0]:.2f}, "
                "los 0,35, 0,38 y 0,90 de la p. 211")


def _v_segundo():
    t, a, y, l, c, i, k = _irfs(_OBRA)
    ok = abs(k[1] - 0.08) < 0.005 and abs(l[1] - 0.31) < 0.005 and abs(c[1] - 0.41) < 0.005 and abs(y[1] - 0.86) < 0.006
    return ok, (f"un trimestre después: capital {k[1]:.2f}, trabajo {l[1]:.2f}, consumo {c[1]:.2f} y producto {y[1]:.3f}, "
                "los 0,08, 0,31, 0,41 y 0,86 de las pp. 211-212")


def _v_jorobas():
    t, a, y, l, c, i, k = _irfs(_OBRA)
    ok = 10 <= int(np.argmax(c)) <= 15 and 17 <= int(np.argmax(k)) <= 22 and int(np.argmax(y)) == 0
    return ok, (f"el consumo tiene joroba (máximo en t={int(np.argmax(c))}) y el capital también (t={int(np.argmax(k))}); "
                "el producto es máximo al impacto: las figuras 5.2 y 5.3")


def _v_intratemporal():
    s = _sol(_P0)
    t, a, y, l, c, i, k = _irfs(_P0)
    alpha = s["alpha"]
    res = np.max(np.abs(c + l / _P0["eta"] - ((1 - alpha) * a + alpha * k - alpha * l)))
    return res < 1e-12, f"la senda cumple la condición intratemporal (5.46) en todos los trimestres (residuo {res:.1e})"


MODELO = Modelo(
    id="m58", nivel=8,
    nombre="Shock tecnológico (IRF del RBC)",
    xlabel="Trimestre $t$", ylabel="Respuesta (%)",
    parametros=[
        Parametro("rho_a", _P0["rho_a"], 0.0, 1.0, 0.05, "Persistencia ρ_a", grupo="impulso",
                  definicion="ρ=1: el shock es PERMANENTE (conecta con m29)"),
        Parametro("a0", _P0["a0"], 0.5, 3, 0.25, "Tamaño del shock a0 (%)", grupo="impulso", unidad="%",
                  definicion="alza de la productividad en el período 0"),
        Parametro("eta", _P0["eta"], 0.2, 3, 0.1, "Elasticidad del trabajo η", grupo="propagación",
                  definicion="(1 − ℓ*)/ℓ*: cuánto responde el trabajo al salario, con el consumo dado"),
        Parametro("alpha_n", _P0["alpha_n"], 0.5, 0.8, 0.01, "Participación del trabajo α_n", grupo="tecnología",
                  definicion="1 − α, elasticidad del producto respecto del trabajo"),
        Parametro("T", _P0["T"], 8, 60, 1, "Trimestres simulados", grupo="experimento", unidad="trimestres",
                  definicion="cuántos trimestres se simulan"),
        Parametro("g_y", _P0["g_y"], 0.0, 0.4, 0.05, "Gasto público en el producto G/Y", grupo="estructura",
                  definicion="participación del gasto público en la senda equilibrada"),
        Parametro("delta", _P0["delta"], 0.01, 0.1, 0.005, "Depreciación δ", grupo="estructura",
                  definicion="fracción del capital que se desgasta por trimestre"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo se lee la 'huella digital' de un modelo — y qué dice la del RBC ante su propio shock?",
        variables=[("Ã", "la tecnología: un solo golpe que decae a ρ"),
                   ("L̃, Ỹ, C̃, I", "las respuestas — cada una con su tamaño y su forma"),
                   ("K̃", "el capital: no se mueve al impacto y hace joroba")],
        derivacion=["\\tilde A_t = \\rho_A\\tilde A_{t-1} + \\varepsilon_{A,t} \\;\\;(5.9)",
                    "\\tilde K_{t+1} = b_{KK}\\tilde K_t + b_{KA}\\tilde A_t \\;\\;(5.53)",
                    "\\tilde Y_t = \\alpha\\tilde K_t + (1-\\alpha)(\\tilde L_t + \\tilde A_t) \\;\\;(5.54)"],
        contexto=("El m57 mostró la economía RBC bajo una lluvia de shocks; este modelo enciende UNO solo y "
                  "mira la onda expansiva: la respuesta al impulso (IRF). En m56 cada respuesta era el shock "
                  "por un coeficiente (a·ρ^t, b·ρ^t); aquí no, porque el capital tiene su propia dinámica y "
                  "cada variable lleva su reloj. Comparar huellas — modelo contra modelo, modelo contra datos "
                  "— es el método."),
        autores=("Romer (2011, cap. 5), en la biblioteca: las figuras 5.2 y 5.3 y sus cifras."),
        supuestos=[
            "Los del m57 (motor compartido _rbc.py); el choque es conocido y aislado (sin ruido: "
            "es un experimento, no una muestra).",
            "Linealidad: la respuesta escala con a0 y no depende del estado (los modelos con ZLB "
            "o crisis la rompen).",
            "ρ resume TODO el futuro del shock: con ρ=1 el shock es permanente y el 'ciclo' se "
            "vuelve crecimiento (m29).",
        ],
        ecuaciones=[
            Ecuacion("\\tilde A_t = \\rho_A\\tilde A_{t-1} + \\varepsilon_{A,t}",
                     "el impulso",
                     "un choque que se apaga poco a poco; con ρ = 1 no se apaga y la mejora es permanente.",
                     fuente=Fuente(378, "197", 219, "shock to technology disappear gradually over time",
                                   "Ã = ρA Ã(−1) + ε"), numero="(5.9)",
                     relacion="literal",
                     notacion="ρA: la persistencia del choque, ρ_a"),
            Ecuacion("\\tilde C_t = a_{CK}\\tilde K_t + a_{CA}\\tilde A_t, \\quad \\tilde L_t = a_{LK}\\tilde K_t + a_{LA}\\tilde A_t",
                     "las reglas de consumo y trabajo",
                     "el tamaño de cada respuesta: al impacto solo manda la tecnología (aCA y aLA); "
                     "después, también el capital que se acumuló.",
                     fuente=Fuente(378, "207", 229, "the rules for consumption and employment must take",
                                   "C̃ = aCK K̃ + aCA Ã + aCG G̃ y L̃ = aLK K̃ + aLA Ã + aLG G̃"), numero="(5.44)",
                     relacion="literal",
                     notacion="(5.43) y (5.44) juntas, con G̃ = 0"),
            Ecuacion("\\tilde K_{t+1} = b_{KK}\\tilde K_t + b_{KA}\\tilde A_t",
                     "la acumulación de capital",
                     "el capital no se mueve al impacto, sube mientras dura la inversión extra y vuelve "
                     "despacio: de ahí la joroba del consumo.",
                     fuente=Fuente(378, "210", 232, "are complicated functions of the parameters of the model and",
                                   "los b son funciones de los parámetros y de los a"), numero="(5.53)",
                     relacion="literal",
                     notacion="con G̃ = 0"),
            Ecuacion("\\tilde Y_t = \\alpha\\tilde K_t + (1-\\alpha)(\\tilde L_t + \\tilde A_t)",
                     "el producto",
                     "suma lo que aportan el capital, el trabajo y la tecnología.",
                     fuente=Fuente(378, "211", 233, "into the log-linearized version of the production function to find the",
                                   "la función de producción log-lineal"), numero="(5.54)",
                     relacion="literal"),
        ],
        intuicion=(("La respuesta separa dos preguntas que m57 mezclaba: cuánto AMPLIFICA el modelo (al "
        "impacto la inversión sobrerreacciona, el consumo apenas sube y el trabajo sube "
        "porque trabajar rinde) y cuánto PROPAGA (la cola: el capital hace joroba y arrastra "
        "al consumo, pero el producto ya es máximo al impacto). Esa segunda carencia es la "
        "puerta de m61.")),
        equilibrio=(("Es la trayectoria de equilibrio ante el impulso: única, lineal en a0 y con las "
        "cifras que publica la obra al impacto y un trimestre después (comprobadas).")),
        limitaciones=[
            "Poca propagación interna: el producto es máximo al impacto y decae casi como el "
            "impulso (m61).",
            "Respuesta lineal e independiente del estado: no distingue expansión de recesión.",
            ("El impulso tecnológico no se observa directamente: el residuo de Solow recoge más que la "
             "tecnología (Romer, p. 227)."),
        ],
        evolucion=("Con la huella del RBC en la mano, m59 compara la respuesta a un shock MONETARIO con "
                   "precios flexibles y con Calvo, m60 hace lo propio con el fiscal, y m61 pregunta por la "
                   "cola: ¿de quién es la persistencia?"),
        fuentes=[Fuente(378, "215", 237, "the larger the elasticity, the more responsive labor supply is to technology",
                        "por qué η amplifica la respuesta"),
                 Fuente(378, "199", 221, "These responses of labor supply to the relative wage and the interest rate",
                        "la sustitución intertemporal del trabajo")],
        graficos=[FuenteGrafica("reproduce", Fuente(378, "212", 234, "The effects of a 1 percent technology shock on the paths of output",
                                       "las sendas de Y y C tras el choque"),
                                "FIGURE 5.3",
                                ejes="trimestre en abscisas; desviación en % en ordenadas",
                                como="Las sendas de producto y consumo de la figura 5.3 y las de capital y trabajo de la "
                                     "figura 5.2, con la misma calibración.")],
    ),
    escenarios=[
        Escenario("shock_transitorio", "ρ = 0.5: la tecnología visita y se va",
                  {"rho_a": 0.5},
                  ("el trabajo responde más al impacto (0.67 en vez de 0.35: se trabaja mientras dura la "
                   "mejora) y el consumo menos (0.11 en vez de 0.38), pero el ciclo es corto: a los tres "
                   "trimestres queda una octava parte del impulso."),
                  cadena=["shock corto", "se trabaja más mientras dura", "se consume poco de una mejora fugaz",
                          "sin propagación propia, el ciclo muere con el impulso"],
                  fuente=Fuente(378, "206", 228, "two-thirds of the initial effect is gone after three periods",
                                "ρ = 1/2: efecto corto")),
        Escenario("shock_persistente", "ρ = 0.98: casi permanente",
                  {"rho_a": 0.98},
                  ("el ciclo hereda la longevidad del impulso y el consumo responde más al impacto (0.49 en "
                   "vez de 0.38): la persistencia se compra en el impulso (la crítica de m61)."),
                  cadena=["↑ρ", "el shock casi no decae", "el ciclo hereda la longevidad",
                          "¿modelo persistente o impulso persistente? (m61)"],
                  fuente=Fuente(378, "206", 228, "Because α is not large, the dynamics of output are determined largely by",
                                "ρ alto: efecto largo")),
        Escenario("mejora_permanente", "ρ = 1: el shock que no se va",
                  {"rho_a": 1.0},
                  ("la tecnología no decae: el consumo salta más (0.63), el trabajo casi no se mueve (0.05) y "
                   "el capital sube hacia un nivel nuevo, 0.8% más alto — el shock permanente ES crecimiento "
                   "(m29). Es menos de 1% porque el gasto público se queda en su senda."),
                  cadena=["ρ = 1", "a queda arriba para siempre", "producto, consumo y capital suben de nivel",
                          "el 'ciclo' se volvió crecimiento (m29)"],
                  fuente=Fuente(378, "215", 237, "One might think that with a permanent shock",
                                "un choque que no decae")),
    ],
    verificaciones=[
        Verificacion("respuestas de impacto publicadas (p. 211)", _v_impacto),
        Verificacion("respuestas del trimestre siguiente (pp. 211-212)", _v_segundo),
        Verificacion("jorobas de las figuras 5.2 y 5.3", _v_jorobas),
        Verificacion("condición intratemporal (5.46) en toda la senda", _v_intratemporal),
    ],
    notas=("La IRF como huella digital: cada variable con su tamaño y su reloj — el producto es máximo al "
           "impacto y el capital, trimestres después (m61)."),
)

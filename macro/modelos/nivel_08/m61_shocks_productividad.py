"""simuladores/macro/modelos/nivel_08/m61_shocks_productividad.py — persistencia y propagación (nivel 8, cierre).

La asignatura pendiente de m57-m58: ¿el modelo AÑADE memoria al choque, o solo la hereda? Las ecuaciones del modelo RBC
de Romer (2011, p. 196) con la tasa de ahorro constante de su caso resoluble (p. 203) y sin trabajo variable:
  Y = K^α·A^(1−α)   (5.1)      K(t+1) = K + I − δK,  I = s·Y   (5.2)      Ã = ρA·Ã(−1) + ε   (5.9)
Se simulan en niveles desde el estado estacionario y se dibujan las desviaciones en %. Sin capital (α = 0), el producto
calca a la tecnología; con capital, la sobrevive y el capital hace joroba.

Procedencia: Romer (2011, pp. 196-206), en la biblioteca.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _sendas(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    t = np.arange(T + 1)
    a = p["a0"] * p["rho_a"] ** t                                   # desviación de ln A en %, (5.9)
    Kss = (p["s"] / p["delta"]) ** (1 / (1 - p["alpha"]))            # K = (1−δ)K + sY con A = 1
    K, Y = np.empty(T + 1), np.empty(T + 1)
    K[0] = Kss
    for j in range(T + 1):
        Y[j] = K[j] ** p["alpha"] * np.exp(a[j] / 100) ** (1 - p["alpha"])
        if j < T:
            K[j + 1] = (1 - p["delta"]) * K[j] + p["s"] * Y[j]
    return t, a, 100 * np.log(Y / Kss ** p["alpha"]), 100 * np.log(K / Kss)


def _semivida(serie):
    """Primer período en que la serie cae a la mitad de su impacto."""
    objetivo = serie[0] / 2
    idx = np.argmax(serie <= objetivo)
    return float(idx) if serie[int(idx)] <= objetivo else float(len(serie))


def _curvas(p):
    t, a, y, k = _sendas(p)
    return {"lineas": {"producto $\\tilde Y_t$": (t, y, config.AZUL2),
                       "capital $\\tilde K_t$ (con joroba)": (t, k, config.DORADO),
                       "tecnología $\\tilde A_t$": (t, a, config.GRIS)},
            "anotacion": (f"semivida del impulso: {_semivida(a):.0f} · "
                          f"semivida del producto: {_semivida(y):.0f}\n"
                          f"pico del capital en $t = {int(np.argmax(k))}$ (joroba)\n"
                          "la diferencia es PROPAGACIÓN interna: la memoria del capital")}


def _resultados(p):
    t, a, y, k = _sendas(p, T=200)
    return {"semivida del impulso a": _semivida(a),
            "semivida del producto y": _semivida(y),
            "propagación (diferencia de semividas)": _semivida(y) - _semivida(a),
            "pico del capital (período)": float(np.argmax(k)),
            "capital máximo alcanzado (%)": float(np.max(k)),
            "impacto en el producto (1−α)a0 (%)": float(y[0]),
            "capital de estado estacionario K*": (p["s"] / p["delta"]) ** (1 / (1 - p["alpha"]))}


def _ecuaciones_calibradas(p):
    return [f"$Y_t = K_t^{{{p['alpha']:.2f}}}\\,A_t^{{{1 - p['alpha']:.2f}}}$",
            f"$K_{{t+1}} = {1 - p['delta']:.2f}\\,K_t + {p['s']:.2f}\\,Y_t$",
            f"$\\tilde A_t = {p['a0']:.2f} \\times {p['rho_a']:.2f}^{{\\,t}}$"]


_P0 = {"a0": 1.0, "rho_a": 0.5, "alpha": 0.33, "s": 0.2, "delta": 0.1, "T": 30.0}


def _v_sin_capital_sin_propagacion():
    p = dict(_P0, alpha=0.0)
    t, a, y, k = _sendas(p, T=100)
    return bool(np.all(np.abs(y - a) < 1e-12)), \
        "con α=0, y ≡ a exacto: sin capital en la producción no hay UN período de memoria"


def _v_capital_propaga():
    r = _resultados(_P0)
    return r["semivida del producto y"] > r["semivida del impulso a"], \
        (f"con capital, el producto sobrevive al impulso (semividas {r['semivida del producto y']:.0f} "
         f"vs {r['semivida del impulso a']:.0f}): la inversión de hoy es capacidad de mañana")


def _v_joroba():
    t, a, y, k = _sendas(_P0, T=100)
    pico = int(np.argmax(k))
    return pico >= 2 and float(k[pico]) > float(k[1]), \
        (f"el capital tiene JOROBA (pico en t={pico}, después del impacto): la firma "
         "de la acumulación")


def _v_estacionario():
    t, a, y, k = _sendas(_P0, T=800)
    return abs(float(y[-1])) < 1e-6 and abs(float(k[-1])) < 1e-6, \
        "todo regresa a cero: la propagación alarga la visita del shock, no lo vuelve permanente"


def _v_caso_de_la_obra():
    # δ = 1: K(t+1) = sY, y (5.42) con α = 1/3 y ρ = 0,9 da 1; 1,23; 1,22; 1,14; 1,03; 0,94; 0,84; 0,76; 0,68 (p. 206)
    p = dict(_P0, alpha=1 / 3, rho_a=0.9, delta=1.0, a0=1.5)
    y = _sendas(p, T=8)[2]
    obra = np.array([1, 1.23, 1.22, 1.14, 1.03, 0.94, 0.84, 0.76, 0.68])
    return float(np.max(np.abs(y - obra))) < 0.0105, \
        f"con δ = 1 reproduce el ejemplo de la p. 206: {', '.join(f'{v:.2f}' for v in y)}"


MODELO = Modelo(
    id="m61", nivel=8,
    nombre="Shocks de productividad (persistencia y propagación)",
    xlabel="Período $t$", ylabel="Respuesta (%)",
    parametros=[
        Parametro("rho_a", _P0["rho_a"], 0.0, 0.9, 0.05, "Persistencia del impulso ρ_a", grupo="impulso",
                  definicion="corta a propósito: para VER lo que propaga el modelo"),
        Parametro("alpha", _P0["alpha"], 0.0, 0.5, 0.01, "Peso del capital α", grupo="propagación",
                  definicion="participación del capital; α=0 apaga la propagación"),
        Parametro("s", _P0["s"], 0.05, 0.3, 0.05, "Tasa de inversión s", grupo="propagación",
                  definicion="parte del producto que se ahorra e invierte cada período"),
        Parametro("delta", _P0["delta"], 0.05, 0.3, 0.05, "Depreciación δ", grupo="propagación",
                  definicion="fracción del capital que se desgasta por período"),
        Parametro("a0", _P0["a0"], 0.5, 3, 0.25, "Tamaño del shock a0", grupo="impulso", unidad="%",
                  definicion="alza de la productividad en el período 0"),
        Parametro("T", _P0["T"], 15, 60, 5, "Períodos simulados", grupo="experimento", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿De quién es la persistencia del ciclo: del shock que llega o del modelo que lo digiere?",
        variables=[("Ã", "la tecnología — un impulso deliberadamente corto (ρ=0.5)"),
                   ("K̃", "el capital — la memoria física de la economía"),
                   ("semivida(y) − semivida(a)", "la PROPAGACIÓN — el número que juzga al modelo")],
        derivacion=["Y_t = K_t^{\\alpha}\\,(A_t L_t)^{1-\\alpha} \\quad (5.1)",
                    "K_{t+1} = K_t + s\\,Y_t - \\delta K_t \\quad (5.2)",
                    ("\\alpha = 0,\\; L_t = 1 \\Rightarrow Y_t = A_t \\Rightarrow \\tilde Y_t = \\tilde A_t \\quad "
                     "(sin\\;propagación)")],
        contexto=("m57 y m58 dejaron una confesión: el modelo RBC hereda casi TODA su persistencia del "
                  "impulso. Cogley y Nason (1995), según Romer (p. 228), la elevaron a acusación: la dinámica "
                  "del producto sigue de cerca a la del choque, y el modelo solo da sendas realistas si las "
                  "pone en el impulso. Este modelo muestra el mecanismo propagador más antiguo del currículo —"
                  " el capital de Solow (m26) — trabajando dentro del ciclo: la inversión de hoy es capacidad "
                  "de mañana, y el producto sobrevive, aunque poco, a su causa."),
        autores=("Romer (2011, cap. 5), en la biblioteca: las ecuaciones, el caso resoluble y la crítica de "
                 "propagación de Cogley y Nason (1995)."),
        supuestos=[
            "El impulso es CORTO a propósito (ρ=0.5): así la cola del producto delata al mecanismo, no al shock.",
            "Tasa de ahorro constante y sin trabajo variable: es lo que resulta en el caso resoluble de la obra (p. 203); aquí se conserva δ < 1 como parámetro.",
            "Se aísla UN mecanismo propagador, la acumulación de capital, para verlo limpio.",
        ],
        ecuaciones=[
            Ecuacion("Y_t = K_t^{\\alpha}\\,(A_t L_t)^{1-\\alpha}",
                     "la función de producción",
                     "el producto de hoy depende del capital que dejó el pasado: ahí entra la memoria.",
                     fuente=Fuente(378, "195", 217, "The production function is Cobb–Douglas; thus output in period",
                                   "función de producción Cobb-Douglas"), numero="(5.1)",
                     relacion="literal",
                     notacion="L = 1, sin trabajo variable"),
            Ecuacion("K_{t+1} = K_t + I_t - \\delta K_t, \\quad I_t = s\\,Y_t",
                     "la memoria física",
                     "cada período de producto alto deja capital que produce MAÑANA: el choque se va, la "
                     "capacidad que financió se queda un tiempo.",
                     fuente=Fuente(378, "196", 218, "capital stock in period",
                                   "K(t+1) = K + I − δK"), numero="(5.2)",
                     relacion="algebra",
                     pasos="en (5.2) se sustituye I = s·Y, la tasa de ahorro constante a la que llega el modelo "
                           "en su caso resoluble (p. 203)"),
            Ecuacion("\\tilde A_t = \\rho_A\\tilde A_{t-1} + \\varepsilon_{A,t}",
                     "el impulso",
                     "un choque corto a propósito: así la cola del producto delata al mecanismo y no al "
                     "choque.",
                     fuente=Fuente(378, "197", 219, "shock to technology disappear gradually over time",
                                   "Ã = ρA Ã(−1) + ε"), numero="(5.9)",
                     relacion="literal",
                     notacion="ρA: la persistencia del choque, ρ_a"),
        ],
        intuicion=("La pregunta '¿de quién es la persistencia?' es la prueba de madurez de un modelo de ciclo:"
                   " cualquiera reproduce datos persistentes ASUMIENDO shocks persistentes (m58 con ρ=0.95); "
                   "el mérito es generar cola con impulsos cortos. El capital lo logra modestamente: la "
                   "semivida del producto pasa de 1 a 2 períodos, y la joroba del capital es su firma."),
        equilibrio=("Retorno global a cero verificado (la propagación alarga la "
                    "visita, no la vuelve permanente); la joroba del capital "
                    "(pico DESPUÉS del impacto) y la brecha de semividas son las "
                    "firmas cuantificadas del mecanismo."),
        limitaciones=[
            "Un solo mecanismo: hábitos de consumo, costos de ajuste, fricciones laborales y financieras añaden colas que aquí no están (menciones).",
            "Con ahorro constante no hay decisión intertemporal: el modelo completo, con consumo y trabajo óptimos, está en m57-m58.",
            "Shocks solo tecnológicos: qué golpea de verdad a la economía es otra pregunta.",
        ],
        evolucion=("Cierra el nivel 8 con su lección metodológica: los modelos se juzgan por sus COLAS y sus "
                   "JOROBAS. El nivel 9 (fiscal) mira otra acumulación, la de pasivos (m63-m64), y el nivel 10"
                   " la de los balances en las crisis."),
        fuentes=[Fuente(378, "228", 250, "the model has no significant propagation mechanisms: the dynamics of output follow the",
                        "la crítica de Cogley y Nason que el modelo ilustra")],
        graficos=[FuenteGrafica("reproduce", Fuente(378, "212", 234, "The effects of a 1 percent technology shock on the paths of tech",
                                       "K con joroba, A que decae"),
                                "FIGURE 5.2",
                                ejes="período en abscisas; desviación en % en ordenadas",
                                como="Las sendas de la tecnología que decae y del capital con joroba; se añade el "
                                     "producto (figura 5.3).")],
    ),
    escenarios=[
        Escenario("con_capital", "el mecanismo encendido con más inversión (α=0.33, s=0.25)",
                  {"alpha": 0.33, "s": 0.25},
                  ("el impulso se reduce a la mitad en un período y el producto en dos; el capital hace joroba"
                   " (máximo en t=4) y sostiene al producto cuando la tecnología ya se fue. Más inversión sube"
                   " K* (de 2.8 a 3.9), no la senda en %."),
                  cadena=["shock corto", "y alto financia inversión", "k se acumula (joroba)",
                          "k produce cuando a ya se fue", "semivida(y) > semivida(a)"],
                  fuente=Fuente(378, "205", 227, "The combination of a positive coef",
                                "la joroba con α positiva")),
        Escenario("esqueleto_desnudo", "α = 0: sin capital en la producción",
                  {"alpha": 0.0},
                  "y calca al impulso, punto a punto: cero propagación — la "
                  "acusación de Cogley y Nason.",
                  cadena=["α=0", "el capital no entra en y", "y ≡ a exacto",
                          "toda la persistencia es prestada"],
                  fuente=Fuente(378, "205", 227, "Thus, departures of log output from its normal path follow a second-order",
                                "α = 0: queda el AR(1) del choque")),
        Escenario("economia_inversora", "más memoria física: s=0.30 con δ=0.12",
                  {"s": 0.30, "delta": 0.12},
                  ("la tasa de ahorro sube el NIVEL del capital (K* de 2.8 a 3.9), no la forma de la respuesta"
                   " en %: lo que cambia la joroba es la depreciación, que aquí también sube (máximo 0.125 en "
                   "t=3, frente a 0.108 en t=4)."),
                  cadena=["↑s",
                          "K* más alto",
                          "la desviación en % no depende de s",
                          "↑δ: la inversión nueva pesa más en el capital",
                          "la joroba es más alta y llega antes"],
                  fuente=Fuente(378, "196", 218, "capital stock in period",
                                "K(t+1) = K + I − δK: más inversión, más capital; más δ, menos")),
        Escenario("capital_fugaz", "δ = 0.25: el capital se renueva rápido",
                  {"delta": 0.25},
                  ("con δ alta el capital se renueva más rápido: la joroba sube más (0.23 en vez de 0.11) y "
                   "llega antes (t=3), pero se disipa antes y a los once períodos queda menos que con δ = 0.1."
                   " La semivida del producto sigue en 2."),
                  cadena=["↑δ",
                          "el capital se renueva más rápido",
                          "la inversión de hoy pesa más en K",
                          "la joroba es más alta y más corta",
                          "el capital acumulado se gasta antes"],
                  fuente=Fuente(378, "196", 218, "capital stock in period",
                                "δ mayor, menos capital que queda")),
    ],
    verificaciones=[
        Verificacion("α=0 ⇒ y≡a exacto (cero propagación)", _v_sin_capital_sin_propagacion),
        Verificacion("con capital: semivida(y) > semivida(a)", _v_capital_propaga),
        Verificacion("la joroba del capital (pico tras el impacto)", _v_joroba),
        Verificacion("retorno global a cero (visita, no mudanza)", _v_estacionario),
        Verificacion("δ = 1: el ejemplo numérico de la p. 206", _v_caso_de_la_obra),
    ],
    notas="Los modelos se juzgan por sus colas y sus jorobas: cierre metodológico del nivel 8.",
)

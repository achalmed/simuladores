"""simuladores/macro/modelos/nivel_08/m59_shock_monetario.py — el shock monetario: RBC vs NK (nivel 8).

EL experimento que separa a los dos mundos. Mismo shock dM con las mismas
ecuaciones y dos valores de θ:
  RBC (precios flexibles):  p_t = dM desde t=0  ⇒  y_t = 0 SIEMPRE
  NK  (Calvo, m53):         p_t = (1−θ^{t+1})·dM  ⇒  y_t = θ^{t+1}·dM
Ambos coinciden en el largo plazo (neutralidad, m35); difieren en TODO el
tránsito. La evidencia VAR que recoge Galí (2008, cap. 1, p. 10) muestra
efectos reales apreciables y persistentes del dinero: punto para el NK.

Procedencia: Romer (2011, pp. 329-330) y Galí (2008, caps. 1 y 3), en la
biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _sendas(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    t = np.arange(T + 1)
    pth = p["theta"] ** (t + 1)
    y_nk = pth * p["dM"]
    p_nk = (1 - pth) * p["dM"]
    y_rbc = np.zeros(T + 1)
    return t, y_nk, p_nk, y_rbc


def _curvas(p):
    t, y_nk, p_nk, y_rbc = _sendas(p)
    return {"lineas": {"producto NK: $y_t = \\theta^{t+1}dM$": (t, y_nk, config.AZUL2),
                       "precios NK: $p_t$": (t, p_nk, config.ROJO),
                       "producto RBC: $y_t = 0$": (t, y_rbc, config.GRIS),
                       "shock $dM$ (destino común)": (t, np.full(len(t), p["dM"]), config.DORADO)},
            "anotacion": (f"mismo shock, dos mundos:\n"
                          f"RBC: neutralidad instantánea (todo a precios en $t=0$)\n"
                          f"NK: un precio dura {1 / (1 - p['theta']):.1f} períodos en promedio "
                          f"(área real = {p['theta'] / (1 - p['theta']) * p['dM']:.1f})")}


def _resultados(p):
    return {"impacto real NK (θ·dM)": p["theta"] * p["dM"],
            "impacto real RBC": 0.0,
            "área real NK (θ/(1−θ)·dM)": p["theta"] / (1 - p["theta"]) * p["dM"],
            "precios RBC en t=0 (=dM)": p["dM"],
            "destino común (largo plazo)": p["dM"]}


def _ecuaciones_calibradas(p):
    return [f"$RBC: \\;p_0 = {p['dM']:.0f}, \\;y_t = 0$",
            f"$NK: \\;y_t = {p['theta']:.2f}^{{\\,t+1}} \\times {p['dM']:.0f}$"]


_P0 = {"theta": 0.7, "dM": 10.0, "T": 12.0}


def _v_rbc_neutral():
    """El mundo RBC es el NK sin rigidez: con θ = 0 las sendas NK son las del RBC, y con θ mayor se apartan de ellas."""
    t, y_nk, p_nk, y_rbc = _sendas(dict(_P0, theta=0.0), T=100)
    igual = np.max(np.abs(y_nk - y_rbc)) < 1e-12 and np.max(np.abs(p_nk - _resultados(_P0)["precios RBC en t=0 (=dM)"])) < 1e-12
    area = [float(np.sum(np.abs(a - d))) for a, d in ((x[1], x[3]) for x in (_sendas(dict(_P0, theta=h), T=400) for h in (0.2, 0.5, 0.8)))]
    return bool(igual) and area[0] < area[1] < area[2], \
        (f"con θ = 0 el NK da las sendas del RBC (todo a precios en t = 0, y = 0); la distancia crece con θ: "
         f"{area[0]:.1f}, {area[1]:.1f}, {area[2]:.1f}")


def _v_nk_trabaja():
    t, y_nk, p_nk, y_rbc = _sendas(_P0)
    razones = y_nk[1:6] / y_nk[0:5]
    ok = abs(float(y_nk[0]) - _P0["theta"] * _P0["dM"]) < 1e-12 \
        and bool(np.all(np.abs(razones - _P0["theta"]) < 1e-12))
    return ok, (f"en el mundo NK el impacto es θ·dM = {_P0['theta'] * _P0['dM']:.0f} y decae a "
                f"razón θ: el dinero trabaja mientras haya precios de Calvo sin reajustar")


def _v_destino_comun():
    t, y_nk, p_nk, y_rbc = _sendas(_P0, T=400)
    ok = abs(float(p_nk[-1]) - _P0["dM"]) < 1e-9 and abs(float(y_nk[-1])) < 1e-9
    return ok, ("ambos mundos terminan igual (p=dM, y=0): la disputa es SOLO por el "
                "tránsito — la neutralidad de largo plazo (m35) es terreno común")


def _v_area_real():
    t, y_nk, p_nk, y_rbc = _sendas(_P0, T=2000)
    area = float(np.sum(y_nk))
    teo = _P0["theta"] / (1 - _P0["theta"]) * _P0["dM"]
    return abs(area - teo) < 1e-6, \
        (f"el efecto real acumulado del dinero = θ/(1−θ)·dM = {teo:.1f} exacto: "
         "lo que la rigidez 'compra' tiene fórmula cerrada")


MODELO = Modelo(
    id="m59", nivel=8,
    nombre="Shock monetario (RBC vs NK)",
    xlabel="Período $t$", ylabel="Respuesta al shock $dM$",
    parametros=[
        Parametro("theta", _P0["theta"], 0.0, 0.9, 0.05, "Rigidez de Calvo θ (mundo NK)", grupo="estructura",
                  definicion="θ=0 colapsa el NK en el RBC: un solo mundo"),
        Parametro("dM", _P0["dM"], 2, 25, 1, "Shock monetario dM", grupo="experimento", unidad="%",
                  definicion="aumento permanente del dinero, en porcentaje"),
        Parametro("T", _P0["T"], 6, 30, 1, "Períodos simulados", grupo="experimento", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿El dinero mueve al producto? El experimento que separa precios flexibles de precios "
                  "rígidos — y lo que dicen los datos."),
        variables=[("y_RBC", "cero con precios flexibles — la neutralidad instantánea"),
                   ("y_NK", "θ^{t+1}·dM — el tránsito que la rigidez compra"),
                   ("θ", "el único parámetro en disputa — y toda la política en juego")],
        derivacion=[
            "\\theta = 0: \\quad p_t = dM,\\; y_t = 0 \\quad (m42)",
            "p_t = (1-\\theta)\\,x_t + \\theta\\,p_{t-1},\\quad x_t = dM \\quad (7.53)",
            "y_t = m_t - p_t = \\theta^{t+1}\\,dM \\to 0",
        ],
        contexto=("Tras m56 y m57, quedan dos esqueletos que comparten método (equilibrio, racionalidad, "
                  "respuestas al impulso) y difieren en la rigidez de precios. Este modelo ejecuta el "
                  "experimento discriminante — un shock monetario idéntico con θ = 0 y con θ > 0. Con precios "
                  "flexibles el producto no se mueve; con Calvo responde θ^{t+1}·dM, máximo al impacto y en "
                  "descenso. La evidencia VAR que recoge Galí (cap. 1, p. 10) va con la rigidez: tras una "
                  "sorpresa monetaria el PIB responde por trimestres, aunque con una joroba que este esqueleto"
                  " no tiene. Aislar la sorpresa en los datos es difícil (Romer, p. 226)."),
        autores=("Romer (2011), el experimento y el nivel de precios; Galí (2008), la neutralidad del modelo "
                 "clásico y la evidencia VAR, ambos en la biblioteca. Christiano, Eichenbaum y Evans (1999), "
                 "según Galí."),
        supuestos=[
            "Los dos mundos comparten TODO salvo θ: el experimento es limpio por construcción.",
            "El shock dM es sorpresivo, único y permanente (los anunciados reactivan a m42).",
            "Sin rigidez real (φ = 1) y con la demanda m = p + y (p. 318): el experimento de "
            "Romer (p. 329).",
        ],
        ecuaciones=[
            Ecuacion("y_t^{flex} = 0",
                     "la predicción de precios flexibles",
                     "sin rigidez, todos reajustan ya: precios y dinero suben a la vez y el producto no se "
                     "entera.",
                     fuente=Fuente(483, "4 (cap. 1)", 5, "predicts neutrality (or near neutrality) of monetary policy with respect to real variables",
                                   "neutralidad del dinero con precios flexibles"), numero="s. n.",
                     relacion="algebra",
                     pasos="es el caso θ = 0 de (7.53) de Romer (2011, p. 330) con φ = 1: p(t) = x(t) = dM, y con "
                           "y = m − p, y = 0; la neutralidad que enuncia la obra",
                     notacion="la obra lo enuncia en palabras"),
            Ecuacion("p_t = (1-\\theta)\\,x_t + \\theta\\,p_{t-1}",
                     "el nivel de precios de Calvo",
                     "el precio medio de hoy junta los precios de quienes pudieron reajustar y los de "
                     "quienes conservan el suyo, que en promedio es el de ayer.",
                     fuente=Fuente(378, "330", 352, "the average price charged by the",
                                   "precio medio: los que reajustan y los que no"), numero="(7.53)",
                     relacion="literal",
                     notacion="α → 1 − θ: la obra llama α a la fracción que reajusta"),
            Ecuacion("y_t = \\theta^{\\,t+1}\\,dM",
                     "el efecto real con reloj",
                     "el dinero trabaja mientras queden precios sin reajustar: cada período sobrevive una "
                     "fracción θ del efecto.",
                     fuente=Fuente(378, "329", 351, "increase in m. Firms that can adjust their prices will want to raise them in",
                                   "el experimento: un alza única y permanente de m"), numero="s. n.",
                     relacion="algebra",
                     pasos="de p* = φm + (1 − φ)p (p. 329) con φ = 1, quien reajusta pone x = dM; (7.53) da p(t) "
                           "− dM = θ[p(t−1) − dM] y, desde p(−1) = 0, p(t) = (1 − θ^(t+1))dM; con la demanda m = "
                           "p + y (p. 318), y(t) = θ^(t+1)·dM"),
            Ecuacion("\\sum_{t=0}^{\\infty} y_t = \\frac{\\theta}{1-\\theta}\\,dM",
                     "el precio de la rigidez",
                     "el efecto real acumulado tiene fórmula cerrada: con θ=0.7, cada punto de dinero "
                     "compra 2.33 puntos-período de producto.",
                     fuente=Fuente(483, "3 (cap. 3)", 56, "in any given period, independently of the",
                                   "cada período conserva su precio una fracción θ"), numero="s. n.",
                     relacion="algebra",
                     pasos="suma geométrica de y(t) = θ^(t+1)·dM: θ·dM·(1 + θ + θ² + …) = θ·dM/(1 − θ)"),
        ],
        intuicion=("La disputa no es teológica: es el valor de UN parámetro con consecuencias de política "
                   "enormes. Si θ≈0, el banco central solo administra inflación (m42) y la estabilización "
                   "sobra; si θ es alto, la ventana de m53 existe y la regla de m56 tiene trabajo real. El "
                   "nuevo keynesianismo es, en su núcleo, un RBC al que se le añaden las rigideces (Galí, cap."
                   " 1, p. 2), no un bando puro."),
        equilibrio=("Ambos mundos convergen al MISMO punto (neutralidad verificada): "
                    "la macro moderna no discute el destino (nivel 6 entero), "
                    "discute el tránsito — su duración 1/(1−θ) y su área θ/(1−θ)·dM, "
                    "ambas verificadas exactas."),
        limitaciones=[
            ("El efecto es máximo al impacto: la joroba y la cola larga de la evidencia piden mecanismos que "
             "aquí no están (m61)."),
            ("La sorpresa monetaria es difícil de aislar en los datos: el banco central responde a lo que ve "
             "venir (Romer, p. 226)."),
            "θ se toma como constante: podría cambiar con la inflación.",
        ],
        evolucion=("m60 repite la comparación con el shock FISCAL (multiplicadores por régimen) y m61 cierra "
                   "el nivel con la asignatura pendiente: la propagación. La relación entre la tasa del BCRP y"
                   " la inflación, con datos, es m101."),
        fuentes=[Fuente(483, "10 (cap. 1)", 11, "response of GDP can be viewed as evidence of sizable persistent real",
                        "la evidencia VAR de efectos reales del dinero"),
                 Fuente(483, "4 (cap. 1)", 5, "predicts neutrality (or near neutrality) of monetary policy with respect to real variables",
                        "la predicción del mundo de precios flexibles")],
        graficos=[FuenteGrafica("deriva", Fuente(378, "330", 352, "the average price charged by the", "precio medio: los que reajustan y los que no"),
                                "(7.53)", ejes="tiempo en abscisas; desviación de producción y precios en ordenadas",
                                como="Precios y producto que salen de iterar (7.53) tras el alza única de m de la p. 329, con φ = 1 e y = m − p; se añade el caso θ = 0, precios flexibles.",
                                busqueda=[378, 483, 1093, 1052])],
    ),
    escenarios=[
        Escenario("el_experimento", "dM = 15 en ambos mundos (θ = 0.7)",
                  {"theta": 0.7, "dM": 15.0},
                  ("con precios flexibles el producto no se inmuta; con Calvo responde 10.5 al impacto y decae"
                   " 30% por período (7.4, 5.1, 3.6…): en tres períodos queda un tercio. La evidencia VAR "
                   "también muestra efecto real, pero con joroba."),
                  cadena=["dM sorpresivo", "RBC: precios saltan ya (y=0)",
                          "NK: 70% de precios anclados", "y = θ·dM al impacto",
                          "reajustes de Calvo período a período", "destino común: neutralidad"],
                  fuente=Fuente(483, "10 (cap. 1)", 11, "response of GDP can be viewed as evidence of sizable persistent real",
                                "la evidencia VAR de efectos reales")),
        Escenario("mundo_unico", "θ = 0: el NK colapsa en el RBC",
                  {"theta": 0.0},
                  "las dos líneas de producto se funden en cero: sin rigidez no hay "
                  "disputa — todo el debate moderno vive dentro de θ.",
                  cadena=["θ = 0", "todos reajustan en t=0", "NK ≡ RBC",
                          "el dinero es velo instantáneo (m42)"],
                  fuente=Fuente(483, "4 (cap. 1)", 5, "predicts neutrality (or near neutrality) of monetary policy with respect to real variables",
                                "θ = 0: neutralidad")),
        Escenario("rigidez_alta", "θ = 0.85: contratos largos",
                  {"theta": 0.85},
                  ("un precio dura 6.7 períodos en promedio y el efecto acumula 57: cuanto más duran los "
                   "precios, más producto mueve el mismo dinero."),
                  cadena=["θ alto: los precios duran más",
                          "el mismo dM rinde más producto",
                          "área θ/(1−θ) crece",
                          "el destino no cambia: neutralidad"],
                  fuente=Fuente(483, "3 (cap. 3)", 56, "the average duration of a price is given by",
                                "θ mayor: efecto más largo")),
    ],
    verificaciones=[
        Verificacion("RBC: neutralidad instantánea exacta (y=0 ∀t)", _v_rbc_neutral),
        Verificacion("NK: impacto θ·dM y decaimiento θ exactos", _v_nk_trabaja),
        Verificacion("destino común: la neutralidad de m35 es terreno compartido", _v_destino_comun),
        Verificacion("área real NK = θ/(1−θ)·dM exacta", _v_area_real),
    ],
    notas="Dos mundos, un parámetro: θ. El destino es común; se discute el tránsito.",
)

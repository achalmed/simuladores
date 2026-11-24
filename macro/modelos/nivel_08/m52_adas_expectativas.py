"""simuladores/macro/modelos/nivel_08/m52_adas_expectativas.py — AD-AS dinámico con expectativas (nivel 8).

El aparato moderno en INFLACIÓN (ya no en niveles de precios, m23):
  AD (vía regla):  Y_t = Y* − α·(π_t − π*) + d_t     (m51 hecho curva)
  AS (Phillips):   π_t = π^e_t + λ·(Y_t − Y*) + s_t
  expectativas adaptativas: π^e_t = π_{t−1}
Forma reducida por período:  π_t·(1+λα) = π_{t−1} + λα·π* + λ·d_t + s_t
Vuelve a la meta SOLO porque la regla (α>0) inclina la AD; con α = 0 la
inflación se queda donde la dejó el shock.

Procedencia: el modelo dinámico de demanda y oferta agregadas de Mankiw (2014,
pp. 605-630), en la biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _simular(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    t = np.arange(T + 1)
    d = np.where(t == int(p["t_shock"]), p["shock_d"], 0.0)
    s = np.where(t == int(p["t_shock"]), p["shock_s"], 0.0)
    pi = np.empty(T + 1); y = np.empty(T + 1)
    pe = p["pi_meta"]
    for j in range(T + 1):
        pi[j] = (pe + p["lam"] * p["alpha"] * p["pi_meta"]
                 + p["lam"] * d[j] + s[j]) / (1 + p["lam"] * p["alpha"])
        y[j] = p["Ystar"] - p["alpha"] * (pi[j] - p["pi_meta"]) + d[j]
        pe = pi[j]
    return t, pi, y


def _curvas(p):
    t, pi, y = _simular(p)
    return {"lineas": {"inflación $\\pi_t$ (%)": (t, pi, config.ROJO),
                       "brecha $Y_t - Y^*$ (%)": (t, y - p["Ystar"], config.AZUL2),
                       "meta $\\pi^*$": (t, np.full(len(t), p["pi_meta"]), config.GRIS)},
            "anotacion": (f"shock en $t={int(p['t_shock'])}$: "
                          f"demanda {p['shock_d']:+.1f}, costos {p['shock_s']:+.1f}\n"
                          f"la AD inclinada por la regla ($\\alpha={p['alpha']:.1f}$) "
                          "trae todo de vuelta")}


def _resultados(p):
    t, pi, y = _simular(p, T=200)
    t0 = int(p["t_shock"])
    return {"π en el impacto (%)": float(pi[t0]),
            "Y en el impacto": float(y[t0]),
            "π de largo plazo (%)": float(pi[-1]),
            "Y de largo plazo": float(y[-1]),
            "períodos con |π−π*| > 0.1": float(np.sum(np.abs(pi - p["pi_meta"]) > 0.1))}


def _ecuaciones_calibradas(p):
    d = 1 + p["lam"] * p["alpha"]
    return [f"$Y_t = {p['Ystar']:.0f} - {p['alpha']:.1f}\\,(\\pi_t - {p['pi_meta']:.1f}) + d_t$",
            f"$\\pi_t = \\pi_{{t-1}} + {p['lam']:.2f}\\,(Y_t - {p['Ystar']:.0f}) + s_t$",
            f"$\\pi_t = {1 / d:.3f}\\,(\\pi_{{t-1}} + {p['lam'] * p['alpha'] * p['pi_meta']:.2f} + {p['lam']:.2f}\\,d_t + s_t)$"]


_P0 = {"Ystar": 100.0, "pi_meta": 2.0, "alpha": 1.0, "lam": 0.5,
       "shock_d": 3.0, "shock_s": 0.0, "t_shock": 3.0, "T": 15.0}


def _v_estado_estacionario():
    p = dict(_P0, shock_d=0.0, shock_s=0.0)
    t, pi, y = _simular(p)
    ok = bool(np.all(np.abs(pi - p["pi_meta"]) < 1e-12)) and bool(np.all(np.abs(y - p["Ystar"]) < 1e-12))
    return ok, "sin shocks el sistema descansa exacto en (Y*, π*): el ancla institucional en reposo"


def _v_convergencia():
    t, pi, y = _simular(_P0, T=300)
    ok = abs(pi[-1] - _P0["pi_meta"]) < 1e-9 and abs(y[-1] - _P0["Ystar"]) < 1e-9
    return ok, "tras el shock, TODO regresa a (Y*, π*): la regla convierte los shocks en visitas"


def _v_regla_estabiliza():
    n_dura = _resultados(dict(_P0, alpha=2.0))["períodos con |π−π*| > 0.1"]
    n_blanda = _resultados(dict(_P0, alpha=0.3))["períodos con |π−π*| > 0.1"]
    return n_dura < n_blanda, (f"con regla dura (α=2) el desvío dura {n_dura:.0f} períodos; con "
                               f"blanda (α=0.3), {n_blanda:.0f}: la pendiente de la AD ES el ancla")


def _v_oferta_estanflacion():
    p = dict(_P0, shock_d=0.0, shock_s=2.0)
    t, pi, y = _simular(p)
    t0 = int(p["t_shock"])
    return pi[t0] > p["pi_meta"] and y[t0] < p["Ystar"], \
        "el shock de costos sube π y baja Y a la vez: la estanflación de m19/m24, ahora en dinámica de inflación"


MODELO = Modelo(
    id="m52", nivel=8,
    nombre="AD-AS dinámico con expectativas",
    xlabel="Período $t$", ylabel="$\\pi_t$ (%) · brecha $Y_t - Y^*$ (%)",
    parametros=[
        Parametro("shock_d", _P0["shock_d"], -5, 5, 0.5, "Shock de demanda d", grupo="experimento",
                  unidad="u. de índice",
                  definicion="desplazamiento de la demanda en el período del shock"),
        Parametro("shock_s", _P0["shock_s"], -3, 3, 0.5, "Shock de costos s", grupo="experimento", unidad="pp",
                  definicion="alza de costos en el período del shock"),
        Parametro("alpha", _P0["alpha"], 0.1, 3, 0.1, "Dureza de la regla α", grupo="régimen",
                  definicion="cuánto Y sacrifica el BC por punto de π (m38 hecho pendiente)"),
        Parametro("lam", _P0["lam"], 0.1, 1.5, 0.05, "Pendiente de Phillips λ", grupo="estructura",
                  definicion="puntos de inflación por unidad de brecha"),
        Parametro("t_shock", _P0["t_shock"], 1, 8, 1, "Período del shock", grupo="experimento", unidad="período",
                  definicion="período en que golpea el shock"),
        Parametro("T", _P0["T"], 8, 40, 1, "Períodos simulados", grupo="experimento", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
        Parametro("pi_meta", _P0["pi_meta"], 1, 4, 0.5, "Meta π* (%)", grupo="régimen", unidad="%",
                  definicion="inflación a la que el banco central quiere volver"),
        Parametro("Ystar", _P0["Ystar"], 90, 110, 1, "Producto potencial Y*", grupo="estructura", unidad="índice",
                  definicion="producto potencial"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Cómo digiere una economía CON regla monetaria un shock — y por qué sin regla la inflación "
                  "no vuelve a la meta?"),
        variables=[("π_t, Y_t", "inflación y producto — endógenos, bailan juntos"),
                   ("π^e = π_{t−1}", "expectativas adaptativas — la inercia del sistema"),
                   ("α", "la regla hecha pendiente — el ancla que trae todo de vuelta")],
        derivacion=["AD: \\;Y_t = Y^* - \\alpha(\\pi_t - \\pi^*) + d_t \\;\\;(m51)",
                    "AS: \\;\\pi_t = \\pi_{t-1} + \\lambda(Y_t - Y^*) + s_t \\;\\;(m14)",
                    "\\Rightarrow\\; \\pi_t = \\frac{\\pi_{t-1} + \\lambda\\alpha\\,\\pi^* + \\lambda d_t + s_t}{1+\\lambda\\alpha}"],
        contexto=("Es el AD-AS de m23-m25 traducido al idioma en que piensan los "
                  "bancos centrales: inflación (no nivel de precios) y una demanda "
                  "cuya pendiente ya no es el efecto Keynes sino la REGLA (m51). El "
                  "sistema entero se vuelve un promedio ponderado entre la inercia "
                  "(π de ayer) y el ancla (π*), con pesos que decide α: la política "
                  "no es un shock más — es la estructura que hace converger a los "
                  "demás."),
        autores=("Mankiw (2014), el modelo dinámico de demanda y oferta agregadas, en la biblioteca: puente "
                 "hacia el modelo nuevo keynesiano de 3 ecuaciones (m56)."),
        supuestos=["Expectativas ADAPTATIVAS: la inercia es aprendizaje rezagado (m54-m55 pondrán racionales y todo cambiará de reloj).",
                   "La regla responde solo a π (α): añadir respuesta a Y no cambia la lógica (m56 la tendrá).",
                   "Shocks de una vez; Y* y π* fijos."],
        ecuaciones=[
            Ecuacion("\\pi_t = \\frac{\\pi_{t-1} + \\lambda\\alpha\\pi^* + \\lambda d_t + s_t}{1+\\lambda\\alpha}",
                     "la forma reducida",
                     "un promedio entre la inflación heredada y la meta: el coeficiente 1/(1+λα) "
                     "es la INERCIA del sistema — la regla dura (α alto) la come rápido.",
                     fuente=Fuente(1052, "608", 609, "En cualquier periodo t, estas ecuaciones determinan conjuntamente dos varia",
                                   "se sustituye (DAD) en (OAD)"), numero="(OAD)",
                     notacion="φ → λ; αθπ/(1 + αθY) → α; ε/(1 + αθY) → d; v → s",
                     relacion="algebra",
                     pasos="se lleva (DAD) a (OAD), π = π(−1) + φ(Y − Ȳ) + v: π = π(−1) − λα(π − π*) + λd + s; "
                           "despejando π queda la fracción"),
            Ecuacion("Y_t = Y^* - \\alpha(\\pi_t - \\pi^*) + d_t", "la AD moderna",
                     "pendiente negativa en (π, Y) POR la regla: con π sobre la meta el BC "
                     "encarece el crédito y compra desinflación con brecha.",
                     fuente=Fuente(1052, "606", 607, "En palabras, establece que la produc",
                                   "Yt = Ȳ − [αθπ/(1 + αθY)](πt − π*) + ε/(1 + αθY)"), numero="(DAD)",
                     notacion="αθπ/(1 + αθY) → α; ε/(1 + αθY) → d",
                     relacion="literal"),
        ],
        intuicion=("La geometría de m23 se vuelve película con un solo fotograma repetido: cada período, la "
                   "economía negocia entre lo que la inflación de ayer exige y lo que la meta promete, y α "
                   "decide quién gana. Tras un shock de demanda favorable la inflación queda sobre la meta y "
                   "la regla abre una brecha negativa que la baja poco a poco; uno de costos obliga al dilema "
                   "de m19. En los dos casos el retorno lo garantiza la regla: sin α, la inflación se queda "
                   "donde la dejó el shock."),
        equilibrio=("(Y*, π*) es el único punto fijo y es globalmente estable con "
                    "α>0 (verificado: reposo exacto y convergencia). La velocidad "
                    "es 1/(1+λα) por período — el análogo dinámico de la semivida "
                    "de m40."),
        limitaciones=[
            ("Adaptativas puras: con expectativas racionales, los shocks ANUNCIADOS actúan antes de llegar "
             "(m54-m56) y la desinflación puede ser barata (m42)."),
            "Sin ZLB ni economía abierta: los pisos (m12) y el canal cambiario (m49) esperan en los escenarios del nivel 11.",
            ("α constante: en la realidad la respuesta del banco central puede depender del estado de la "
             "economía."),
        ],
        evolucion=("Este es el NK 'de entrenamiento': mismas tres piezas que m56 "
                   "(demanda con regla, Phillips, ancla) pero mirando al pasado. "
                   "m54 y m55 voltean la mirada de las dos curvas hacia el FUTURO, "
                   "y m56 resuelve el sistema racional completo."),
        fuentes=[Fuente(1052, "605", 606, "curva de oferta agregada dinámica es una de las dos relaciones entre la producción",
                        "las dos curvas en (Y, π) del modelo dinámico"),
                 Fuente(1052, "626", 627, "Cuánto debe responder el tipo de interés nominal fijado por el banco central a",
                        "que la regla incline la AD: el principio de Taylor")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "618", 619, "La respuesta dinámica a una perturbación de la demanda",
                                       "los paneles b) producción y d) inflación"),
                                "Figura 15.9",
                                ejes="tiempo en abscisas; inflación y producción en ordenadas",
                                como="Las sendas de la producción y de la inflación (paneles b y d) tras un choque "
                                     "de demanda; en un solo eje, con la producción como brecha.")],
    ),
    escenarios=[
        Escenario("visita_de_demanda", "shock de demanda mayor, +4 en t=3",
                  {"shock_d": 4.0, "shock_s": 0.0},
                  ("π e Y saltan JUNTOS en el golpe (3.3% y 102.7) y después la brecha se vuelve negativa "
                   "mientras π baja a la meta: la regla cobra el auge y garantiza el regreso."),
                  cadena=["+d en la AD",
                          "↑Y y ↑π juntos",
                          "pasa el shock y π sigue sobre la meta",
                          "la regla encarece el crédito: brecha negativa",
                          "πe se corrige período a período",
                          "regreso a (Y*, π*)"],
                  fuente=Fuente(1052, "616", 617, "Tanto la producción y como la inflación aumentan",
                                "perturbación de demanda: suben las dos")),
        Escenario("shock_de_costos", "shock de oferta +2 en t=3",
                  {"shock_d": 0.0, "shock_s": 2.0},
                  ("π sube a 3.3% CON Y en 98.7, bajo el potencial (estanflación, m19), y luego ambos vuelven:"
                   " la regla no evita el dilema — evita que se vuelva régimen."),
                  cadena=["+s en la Phillips", "↑π con ↓Y (dilema m19)",
                          "la regla contiene la propagación a πe", "el shock no se hereda (m40)"],
                  fuente=Fuente(1052, "614", 615, "Una perturbación de la oferta provoca una subida de la inflación",
                                "la estanflación del modelo dinámico")),
        Escenario("regla_dura", "α = 2: el banco halcón",
                  {"alpha": 2.0},
                  ("el desvío muere en la mitad del tiempo (3 períodos en vez de 6) y el auge del impacto es "
                   "menor (101.5 en vez de 102): más respuesta, menos inercia."),
                  cadena=["α alto", "más Y sacrificado por punto de π",
                          "la inercia 1/(1+λα) se encoge", "retorno rápido a la meta"],
                  fuente=Fuente(1052, "622", 623, "la curva de demanda agregada dinámica es casi plana, por lo que la perturbación",
                                "DAD plana: poca inflación, más producción")),
        Escenario("regla_blanda", "α = 0.3: el ancla débil",
                  {"alpha": 0.3},
                  ("el desvío dura 19 períodos en vez de 6. En el límite α → 0 la inflación no vuelve: un "
                   "shock de una vez la deja más alta para siempre (m14)."),
                  cadena=["α bajo",
                          "el BC casi no responde",
                          "πe hereda el shock",
                          "el desvío persiste (m14)"],
                  fuente=Fuente(1052, "622", 623, "efecto pequeño en la producción",
                                "DAD inclinada: mucho efecto en la inflación")),
    ],
    verificaciones=[
        Verificacion("reposo exacto en (Y*, π*) sin shocks", _v_estado_estacionario),
        Verificacion("convergencia global tras el shock", _v_convergencia),
        Verificacion("la regla dura acorta el desvío", _v_regla_estabiliza),
        Verificacion("shock de costos ⇒ estanflación dinámica", _v_oferta_estanflacion),
    ],
    notas="El NK de entrenamiento: mismas piezas que m56, mirando todavía al pasado.",
)

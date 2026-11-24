"""simuladores/macro/modelos/nivel_12/m101_tasa_inflacion.py — transmisión tasa de referencia → inflación (nivel 12).

El OTRO lado de la política monetaria (m100 era la regla; esto es su efecto).
El mecanismo de transmisión (m10/m56) predice que subir la tasa hoy enfría la
inflación con REZAGO. La correlación CONTEMPORÁNEA tasa-inflación es positiva
(+0.56) porque el banco central SUBE la tasa CUANDO la inflación sube
(causalidad inversa, m100). Con la tasa rezagada un año es −0.14 y con dos,
−0.61: el signo de la teoría, sin ser todavía el efecto causal. El episodio:
la tasa pasó de 0.8 % (2021) a 7.5 % (2023) y la inflación, de 7.9 % (2022) a
2.4 % (2024), en promedios anuales.

Procedencia: datos BCRP PD04722MM (tasa) y PN01273PM (IPC 12m), muestra
2004-2024. La transmisión con rezago: m10/m56. El análisis de rezagos es
ilustrativo, NO una estimación de VAR estructural.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config


def _corr_por_rezago(rezago_max=4):
    anos_t, tasa = _datos_bcrp.serie("tasa_ref", anual=True)
    anos_p, ipc = _datos_bcrp.serie("ipc_12m", anual=True)
    comun = sorted(set(anos_t) & set(anos_p))
    t = np.array([tasa[list(anos_t).index(a)] for a in comun])
    p = np.array([ipc[list(anos_p).index(a)] for a in comun])
    corr = {}
    for k in range(0, rezago_max + 1):
        if k == 0:
            corr[k] = _datos_bcrp.correlacion(t, p)
        elif len(t) > k:
            # tasa en t-k vs inflación en t: ¿la tasa pasada anticipa menor inflación?
            corr[k] = _datos_bcrp.correlacion(t[:-k], p[k:])
    return corr, t, p, np.array(comun)


def _curvas(p):
    corr, tasa, ipc, anos = _corr_por_rezago()
    rezagos = sorted(corr)
    vals = [corr[k] for k in rezagos]
    return {"lineas": {f"tasa de referencia desplazada {int(p['rezago'])} año(s) (BCRP, %)": (anos + int(p["rezago"]), tasa, config.AZUL2),
                       "inflación 12m (BCRP, %)": (anos, ipc, config.ROJO)},
            "anotacion": (f"correlación contemporánea: {corr[0]:+.2f} "
                          f"(POSITIVA — engañosa)\n"
                          f"correlación a {int(p['rezago'])} año(s): "
                          f"{corr.get(int(p['rezago']), 0):+.2f}\n"
                          "el BCRP sube la tasa CUANDO sube la inflación (m100): causalidad inversa")}


def _resultados(p):
    corr, tasa, ipc, anos = _corr_por_rezago()
    return {"correlación contemporánea (rezago 0)": corr[0],
            "correlación a 1 año": corr.get(1, 0.0),
            "correlación a 2 años": corr.get(2, 0.0),
            "correlación al rezago elegido": corr.get(int(p["rezago"]), 0.0),
            "tasa promedio (%)": float(tasa.mean()),
            "inflación promedio (%)": float(ipc.mean())}


def _ecuaciones_calibradas(p):
    corr, tasa, ipc, anos = _corr_por_rezago()
    k = int(p["rezago"])
    return [f"$r_0 = {corr[0]:+.2f}$ (contemporánea)",
            f"$r_{{{k}}} = corr(i_{{t-{k}}},\\,\\pi_t) = {corr.get(k, 0):+.2f}$"]


_P0 = {"rezago": 1.0}


def _v_correlacion_contemporanea_positiva():
    corr, tasa, ipc, anos = _corr_por_rezago()
    return corr[0] > 0, \
        (f"la correlación CONTEMPORÁNEA tasa-inflación es positiva ({corr[0]:+.2f}): NO significa "
         "que subir la tasa suba la inflación — el BCRP sube la tasa PORQUE la inflación sube (m100)")


def _v_causalidad_inversa():
    """La dirección en el tiempo: la inflación de hace un año acompaña a la tasa de hoy; la tasa de hace un año, no a la inflación."""
    corr, tasa, ipc, anos = _corr_por_rezago()
    adelanta = float(np.corrcoef(ipc[:-1], tasa[1:])[0, 1])
    cambios = float(np.corrcoef(np.diff(ipc), np.diff(tasa))[0, 1])
    return adelanta > 0.3 and adelanta > corr[1] + 0.3 and cambios > 0, \
        (f"corr(inflación de hace un año, tasa de hoy) = {_mas(adelanta)} y corr(tasa de hace un año, inflación de hoy) = "
         f"{_mas(corr[1])}: la tasa va detrás de la inflación, como la regla de m100 (es orden temporal, no prueba)")


def _v_efecto_rezagado():
    """El signo cambia al rezagar la tasa; cada correlación se recalcula aparte con la fórmula (3.20)."""
    corr, tasa, ipc, anos = _corr_por_rezago()

    def r(x, y):
        dx, dy = x - x.mean(), y - y.mean()
        return float((dx * dy).sum() / np.sqrt((dx ** 2).sum() * (dy ** 2).sum()))

    aparte = {0: r(tasa, ipc), 1: r(tasa[:-1], ipc[1:]), 2: r(tasa[:-2], ipc[2:])}
    ok = all(abs(aparte[k] - corr[k]) < 1e-12 for k in aparte) and corr[0] > 0 > corr[1] > corr[2]
    return ok, (f"con la tasa del mismo año, {_mas(corr[0])}; de hace uno, {_mas(corr[1])}; de hace dos, {_mas(corr[2])}: "
                "el signo que espera la teoría (m10/m56), sin ser todavía el efecto")


def _v_2021_episodio():
    corr, tasa, ipc, anos = _corr_por_rezago()
    t = {a: float(tasa[anos == a][0]) for a in (2021, 2022, 2023)}
    i = {a: float(ipc[anos == a][0]) for a in (2022, 2023, 2024)}
    return t[2021] < t[2022] < t[2023] and i[2022] > i[2023] > i[2024] and float(tasa.max()) == t[2023], \
        (f"la tasa subió de {t[2021]:.1f}% en 2021 a {t[2023]:.1f}% en 2023, el máximo, y la inflación bajó "
         f"de {i[2022]:.1f}% en 2022 a {i[2024]:.1f}% en 2024")


def _mas(v, d=2):
    """Con signo y con el menos tipográfico, como va en el texto."""
    return f"{v:+.{d}f}".replace("-", "−")


_C = _corr_por_rezago()[0]


MODELO = Modelo(
    id="m101", nivel=12,
    nombre="Tasa de referencia → inflación (BCRP)",
    xlabel="Año", ylabel="Tasa e inflación (%)",
    parametros=[
        Parametro("rezago", _P0["rezago"], 0, 3, 1, "Rezago para la correlación (años)",
                  grupo="análisis", definicion="el efecto de la tasa tarda; contemporáneo engaña", unidad="años"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si el BCRP sube la tasa para bajar la inflación, ¿por qué los datos muestran tasa e inflación subiendo juntas?",
        variables=[
            ("i_t", "tasa de referencia (PD04722MM)"),
            ("π_t", "inflación (PN01273PM)"),
            ("r_k", "correlación de la tasa de hace k años con la inflación de hoy"),
        ],
        derivacion=[
            "r = \\frac{\\sum (i_t-\\bar i)(\\pi_t-\\bar\\pi)}{\\sqrt{\\sum (i_t-\\bar i)^2 \\sum "
            "(\\pi_t-\\bar\\pi)^2}}",
            "r_k = corr(i_{t-k},\\,\\pi_t), \\quad r_0 = r",
            "\\pi_t = \\beta\\,E_t\\{\\pi_{t+1}\\} + \\kappa\\,x_t \\;\\Rightarrow\\; \\frac{\\partial "
            "\\pi_t}{\\partial x_t} = \\kappa > 0",
        ],
        contexto=("Este modelo enseña, con datos peruanos, un error común al leer datos "
         "macroeconómicos: confundir correlación con efecto causal. La teoría (m10, m56) dice "
         "que subir la tasa de interés ENFRÍA la inflación. Pero en los datos anuales del BCRP"
         f" la tasa y la inflación del mismo año se correlacionan POSITIVAMENTE ({_mas(_C[0])}). "
         "¿Significa que subir la tasa AUMENTA la inflación? No: el banco central sube la tasa"
         " COMO RESPUESTA a la inflación (m100), así que en el mismo período se mueven juntas "
         "(CAUSALIDAD INVERSA), mientras que el efecto de la tasa es negativo y llega con un "
         "rezago largo, como señalan las obras citadas. Al rezagar la tasa, el signo cambia: "
         f"{_mas(_C[1])} con un año y {_mas(_C[2])} con dos. El episodio reciente lo ilustra: en promedios "
         "anuales, la tasa subió de 0.8% en 2021 a 5.5% en 2022 y 7.5% en 2023, y la "
         "inflación, que llegó a 7.9% en 2022, bajó a 6.3% y a 2.4% en 2024. La lección es la "
         "de m100: no leer causalidad en una correlación cruda, pensar en la dirección de la "
         "causa y en los rezagos, y dejar que la teoría guíe la lectura."),
        autores=("Datos: BCRP (PD04722MM, PN01273PM); la transmisión con rezago: m10/m56 y las obras "
         "citadas en las fuentes."),
        supuestos=[
            "El análisis de correlación por rezagos es ILUSTRATIVO, no una estimación de VAR estructural (que separaría los shocks).",
            "La causalidad inversa (política reacciona a inflación, m100) es la explicación de la correlación positiva contemporánea.",
            "El efecto negativo y rezagado de la tasa sobre la inflación es teórico (m10/m56): identificarlo en datos exige un VAR con identificación cuidadosa.",
        ],
        ecuaciones=[
            Ecuacion("r = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sqrt{\\sum (x_i-\\bar x)^2 \\sum (y_i-\\bar y)^2}}",
                     "el coeficiente de correlación",
                     "la tasa y la inflación del mismo año van juntas: el banco sube la tasa PORQUE hay "
                     "inflación (causalidad inversa).",
                     fuente=Fuente(715, "70", 94, "El coeficiente de correlación muestral nos da una medida estandarizada de la relación",
                                   "r = Cov(x, y)/(sx·sy)"), numero="(3.20)",
                     relacion="algebra",
                     pasos="r = Cov(x, y)/(sx·sy) (3.20) con la covarianza de (3.18) y las desviaciones típicas "
                           "de (3.8): los n − 1 se cancelan",
                     notacion="x → i_t; y → π_t"),
            Ecuacion("r_k = corr(i_{t-k},\\,\\pi_t)",
                     "la correlación con rezago",
                     "la tasa de hace k años contra la inflación de hoy: así se busca si la tasa anticipa.",
                     fuente=Fuente(715, "70", 94, "El coeficiente de correlación muestral nos da una medida estandarizada de la relación",
                                   "r = Cov(x, y)/(sx·sy)"), numero="(3.20)",
                     relacion="algebra",
                     pasos="(3.20) aplicada a los pares (i(t−k), π(t))",
                     notacion="k → rezago"),
            Ecuacion("\\pi_t = \\beta\\,E_t\\{\\pi_{t+1}\\} + \\kappa\\,x_t",
                     "el mecanismo",
                     "la tasa baja la brecha y con ella la inflación: el efecto es negativo, aunque la "
                     "correlación cruda sea positiva.",
                     fuente=Fuente(483, "10 (cap. 3)", 63, "constitutes one of the key",
                                   "la NKPC (21)"), numero="(21)",
                     relacion="literal",
                     notacion="ỹ → x; la brecha baja con la tasa real, (22)"),
        ],
        intuicion=("Tasa e inflación suben juntas no porque la tasa cause inflación, sino porque el "
         "banco central sube la tasa cuando ve inflación: la correlación del mismo año refleja"
         " la REGLA (m100), no el MECANISMO DE TRANSMISIÓN (m10). Para acercarse al mecanismo "
         "hay que mirar los rezagos e, idealmente, aislar los cambios de tasa que no responden"
         " a la inflación (un VAR estructural, más allá de este modelo). En 2021-2024 la "
         "secuencia es la esperada: la tasa subió de 0.8% a 7.5% y la inflación bajó de 7.9% a"
         " 2.4%. Pero una secuencia no es un efecto: parte de esa baja pudo venir del fin de "
         f"los choques. Ni la correlación de {_mas(_C[2])} ni el episodio separan ambas cosas."),
        equilibrio=(f"La correlación contemporánea es positiva ({_mas(_C[0])}, verificado) por causalidad inversa;"
         f" la de la tasa rezagada dos años es negativa ({_mas(_C[2])}). El efecto causal negativo lo "
         "da la teoría (m10/m56), no esta correlación."),
        limitaciones=[
            "Correlación por rezagos, no VAR estructural: no separa los cambios de política de los "
            "choques de inflación.",
            "Muestra anual de 21 años (19 pares con dos rezagos): los rezagos de la política se miden "
            "mejor con datos mensuales o trimestrales.",
            "El efecto negativo rezagado se toma de la teoría (m10/m56); aquí no se ESTIMA.",
        ],
        evolucion=("Completa el par con m100 (la regla). Junto con m99 (la inflación) y m100, cierra el "
         "retrato de la política monetaria peruana con datos. Prepara el análisis del tipo de "
         "cambio (m102) y del cobre (m103-m105)."),
        fuentes=[Fuente(10380, "112", 2, "Los resultados para las tasas pasivas confirman que el traspaso no es completo",
                        "el primer eslabón: de la tasa de referencia a las de mercado"),
                 Fuente(1052, "710", 711, "pero tiene un largo retardo externo",
                        "que el efecto de la tasa llega con rezago")],
        graficos=[FuenteGrafica("reproduce", Fuente(574, "154", 154, "Inflación y tasa de interés de referencia del BCRP",
                                       "las dos series en el tiempo"),
                                "Gráfico 4.4",
                                ejes="tiempo en abscisas; tasa e inflación en ordenadas",
                                como="Las dos series, con datos anuales; la tasa, desplazada según el rezago.")],
    ),
    escenarios=[
        Escenario("contemporaneo", "correlación en el mismo año (rezago 0)",
                  {"rezago": 0.0},
                  "correlación positiva: tasa e inflación suben juntas — la lectura "
                  "INGENUA que sugeriría, falsamente, que la tasa causa inflación.",
                  cadena=["mirar el mismo período", "tasa e inflación correlacionadas +",
                          "lectura ingenua: ¿la tasa causa inflación?", "NO: causalidad inversa (m100)",
                          "el BCRP reacciona, no causa"],
                  fuente=Fuente(574, "154", 154, "Las intervenciones del BCRP en la economía no tienen una incidencia inmediata sobre las variables",
                                "sin rezago no se ve el efecto")),
        Escenario("con_rezago", "correlación con la tasa rezagada (2 años)",
                  {"rezago": 2.0},
                  f"al rezagar, la relación cambia (de {_mas(_C[0])} a {_mas(_C[2])}): buscar el efecto de la tasa "
                  "PASADA sobre la inflación PRESENTE se acerca (imperfectamente) al "
                  "mecanismo real — negativo y lento.",
                  cadena=["rezagar la tasa", "buscar efecto de la política pasada",
                          "el mecanismo de transmisión (m10/m56)", "negativo y con rezago",
                          "más cerca del efecto causal (aún imperfecto)"],
                  fuente=Fuente(574, "154", 154, "de referencia sobre la tasa de inflación se produce con un importante rezago",
                                "el efecto llega con rezago")),
    ],
    verificaciones=[
        Verificacion("correlación contemporánea positiva (dato)", _v_correlacion_contemporanea_positiva),
        Verificacion("la tasa va detrás de la inflación, no al revés (m100)", _v_causalidad_inversa),
        Verificacion("el signo se vuelve negativo al rezagar la tasa", _v_efecto_rezagado),
        Verificacion("2021-2024: la tasa subió y la inflación bajó después (m92)", _v_2021_episodio),
    ],
    notas="Correlación ≠ efecto: tasa e inflación suben juntas por la REGLA (m100), no por el mecanismo (m10). Regla del pipeline.",
)

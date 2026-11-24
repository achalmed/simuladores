"""simuladores/macro/modelos/nivel_11/m96_crisis_deuda_soberana.py — crisis de deuda soberana (nivel 11).

La deuda/PIB de De Gregorio (5.9) con dos equilibrios (Romer, (12.43); Blanchard, p. 467): por debajo del umbral nadie
teme un impago y la prima es la base; por encima, el mercado puede pedir la prima de crisis. Esa prima es la de
Blanchard, (1 + i) = (1 − p)(1 + i + x): de ella sale la probabilidad p que teme el mercado, y un respaldo que cubre la
fracción `backstop` de la pérdida la baja a x = (1 + i)q/(1 − q), q = p(1 − backstop). El ajuste contrae el PIB el año
en que se hace (el multiplicador), y una quita reduce la deuda.

Procedencia: las obras citadas en la ficha; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _prima_crisis(p):
    """La prima de crisis con respaldo, en pp: x = (1+i)·q/(1−q) con q = p·(1−backstop)."""
    i = (p["rf"] + p["prima_base"]) / 100
    x0 = p["prima_crisis"] / 100
    q = x0 / (1 + i + x0) * (1 - p["backstop"])
    return 100 * (1 + i) * q / (1 - q)


def _senda_reest(p, T=None):
    """Senda de deuda y prima; con `reestructura`, una quita del `quita`% en t_quita."""
    t_quita = int(round(p["t_quita"]))
    T = int(round(T if T is not None else p["T"]))
    b = np.empty(T + 1); prima = np.empty(T + 1)
    b[0] = p["b0"]
    for t in range(T + 1):
        en_zona = b[t] > p["umbral_zona"]
        prima[t] = p["prima_base"] + (_prima_crisis(p) if en_zona else 0.0)
        if t < T:
            r_ef = p["rf"] + prima[t]
            g_ef = p["g"] - (p["ajuste"] * p["dano_austeridad"] if t == 0 else 0.0)   # el año del ajuste
            b[t + 1] = b[t] * (1 + r_ef / 100) / (1 + g_ef / 100) - p["ajuste"]
            if p["reestructura"] and t + 1 == t_quita:
                b[t + 1] *= (1 - p["quita"] / 100)      # quita
    return np.arange(T + 1), b, prima


def _curvas(p):
    t, b, prima = _senda_reest(p)
    return {"lineas": {"deuda/PIB $b_t$ (%)": (t, b, config.AZUL2),
                       "prima de riesgo (pp)": (t, prima, config.ROJO),
                       "umbral zona de crisis (m76)": (t, np.full(len(t), p["umbral_zona"]), config.GRIS)},
            "puntos": ([(int(round(p["t_quita"])), float(b[int(round(p["t_quita"]))]), "reestructuración")]
                       if p["reestructura"] else []),
            "anotacion": (f"deuda inicial {p['b0']:.0f}%, umbral zona {p['umbral_zona']:.0f}%\n"
                          f"backstop {p['backstop'] * 100:.0f}%, ajuste {p['ajuste']:.1f}\n"
                          f"deuda final: {float(b[-1]):.0f}% "
                          f"({'sostenible' if b[-1] < b[0] else 'divergente'})")}


def _resultados(p):
    t, b, prima = _senda_reest(p)
    return {"deuda inicial (%)": p["b0"],
            "deuda final (%)": float(b[-1]),
            "deuda máxima (%)": float(b.max()),
            "prima máxima (pp)": float(prima.max()),
            "¿en zona de crisis? (máx)": 1.0 if float(b.max()) > p["umbral_zona"] else 0.0,
            "¿converge? (final<inicial)": 1.0 if b[-1] < b[0] else 0.0}


def _ecuaciones_calibradas(p):
    x = _prima_crisis(p)
    r = p["rf"] + p["prima_base"] + (x if p["b0"] > p["umbral_zona"] else 0.0)
    return [f"$x = {x:.2f}$ pp (respaldo {p['backstop']:.1f}); en la zona, $b > {p['umbral_zona']:.0f}$, "
            f"la prima es ${p['prima_base']:.1f} + {x:.2f}$",
            f"$b_{{t+1}} = \\frac{{1+{r / 100:.4f}}}{{1+({p['g'] / 100:.3f})}}\\,b_t - {p['ajuste']:.1f}$ con la tasa del año 0 (el primero, $g$ menos el daño)"]


_P0 = {"b0": 100.0, "umbral_zona": 90.0, "prima_base": 1.0, "prima_crisis": 6.0,
       "rf": 2.0, "g": 1.0, "ajuste": 2.0, "dano_austeridad": 0.4, "backstop": 0.0,
       "reestructura": 0.0, "quita": 40.0, "t_quita": 4, "T": 15.0}


def _v_entra_en_zona():
    t, b, prima = _senda_reest(_P0)
    return float(prima.max()) > _P0["prima_base"] + 1, \
        (f"con deuda de {float(b[0]):.0f}%, sobre el umbral, la prima es {float(prima.max()):.1f} pp "
         f"en vez de {_P0['prima_base']:.1f} (m76)")


def _v_austeridad_no_basta():
    t, b, prima = _senda_reest(dict(_P0, backstop=0.0, reestructura=0.0))
    return float(b[-1]) > 80, \
        (f"solo con un ajuste de {_P0['ajuste']:.0f}, la deuda llega a {float(b[-1]):.0f}% en quince años: "
         "la prima de crisis pesa más (m78)")


def _v_backstop_coordina():
    b_sin = float(_senda_reest(dict(_P0, backstop=0.0))[1][-1])
    b_con = float(_senda_reest(dict(_P0, backstop=0.9))[1][-1])
    return b_con < b_sin, \
        (f"un respaldo de 0.9 baja la prima y la deuda final de {b_sin:.0f}% a {b_con:.0f}% (m76)")


def _v_reestructurar_resetea():
    b_sin = float(_senda_reest(dict(_P0, reestructura=0.0))[1][-1])
    b_con = float(_senda_reest(dict(_P0, reestructura=1.0))[1][-1])
    return b_con < b_sin, \
        (f"una quita del 40% baja la deuda final de {b_sin:.0f}% a {b_con:.0f}%: la saca de la zona (m78)")


MODELO = Modelo(
    id="m96", nivel=11,
    nombre="Crisis de deuda soberana (episodio)",
    xlabel="Año $t$", ylabel="Deuda/PIB (%) y prima (pp)",
    parametros=[
        Parametro("backstop", _P0["backstop"], 0.0, 1.0, 0.1, "Respaldo (backstop)",
                  grupo="resolución", definicion="fracción de la pérdida que cubre: q = p(1 − backstop) (m76)"),
        Parametro("reestructura", _P0["reestructura"], 0, 1, 1, "¿Reestructurar? (quita)",
                  grupo="resolución", definicion="1: hay quita en el año elegido (m78)"),
        Parametro("ajuste", _P0["ajuste"], 0, 5, 0.5, "Ajuste primario (austeridad)", grupo="política",
                  definicion="superávit primario de cada año; contrae el PIB el primero (m69)", unidad="% del PIB"),
        Parametro("b0", _P0["b0"], 40, 160, 10, "Deuda inicial (%)", grupo="posición", unidad="% del PIB",
                  definicion="deuda en el año 0"),
        Parametro("prima_crisis", _P0["prima_crisis"], 2, 12, 1, "Prima de crisis sin respaldo (pp)",
                  grupo="mercado", unidad="pp",
                  definicion="cuánto salta la prima en la zona si nadie respalda"),
        Parametro("dano_austeridad", _P0["dano_austeridad"], 0, 0.8, 0.1, "Daño de la austeridad a g (m69)",
                  grupo="política", unidad="pp por pp",
                  definicion="crecimiento que cuesta, el primer año, cada punto de ajuste"),
        Parametro("quita", _P0["quita"], 20, 70, 5, "Tamaño de la quita (%)", grupo="resolución", unidad="%",
                  definicion="parte de la deuda que se perdona; solo actúa con ¿Reestructurar? en 1 (la base es 0)"),
        Parametro("t_quita", _P0["t_quita"], 2, 10, 1, "Año de la reestructuración", grupo="resolución",
                  unidad="año",
                  definicion="año de la quita; solo actúa con ¿Reestructurar? en 1 (la base es 0)"),
        Parametro("umbral_zona", _P0["umbral_zona"], 60, 130, 5, "Umbral de la zona de crisis (%)",
                  grupo="mercado", definicion="deuda a la que la prima salta (m76)", unidad="% del PIB"),
        Parametro("prima_base", _P0["prima_base"], 0.5, 3, 0.25, "Prima base (pp)", grupo="mercado", unidad="pp",
                  definicion="prima fuera de la zona"),
        Parametro("rf", _P0["rf"], 0.5, 4, 0.25, "Tasa libre de riesgo rf (%)", grupo="mercado", unidad="%",
                  definicion="tasa sin riesgo"),
        Parametro("g", _P0["g"], -2, 4, 0.5, "Crecimiento base g (%)", grupo="fundamentos", unidad="%",
                  definicion="crecimiento sin ajuste"),
        Parametro("T", _P0["T"], 10, 25, 1, "Años simulados", grupo="experimento", unidad="años",
                  definicion="cuántos años se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("Anatomía de una crisis soberana: ¿cómo se entra en la zona y qué hacen el ajuste, el "
         "respaldo y la quita?"),
        variables=[
            ("b_t", "la deuda como parte del PIB"),
            ("umbral", "la deuda desde la que el mercado puede temer un impago (T < R·D con la tasa de crisis)"),
            ("x", "la prima de riesgo; con respaldo, x = (1 + i)q/(1 − q), q = p(1 − backstop)"),
            ("ajuste, quita", "las otras dos salidas: superávit primario o perdón de parte de la deuda"),
        ],
        derivacion=[
            "b_{t+1} = \\frac{1+r}{1+g}\\,b_t - ajuste \\quad (5.9)",
            "T < R\\,D \\Rightarrow impago \\quad (12.43)",
            "x = \\frac{(1+i)\\,q}{1-q}, \\quad q = p\\,(1-backstop)",
        ],
        contexto=("De Gregorio da la aritmética: la deuda como parte del PIB crece con (r − g) y con el "
         "déficit. Romer añade que un gobierno deja de pagar si lo que puede recaudar no alcanza "
         "(T < R·D), y que por eso puede haber impagos que se cumplen solos: si el mercado teme, "
         "pide una tasa más alta, y con ella el impago es más probable. Blanchard traduce ese "
         "temor en una prima y cuenta cómo se sale. Con un ajuste fiscal, que con la tasa en el "
         "piso es peligroso y probablemente contraproducente. Con un respaldo creíble: el 26 de "
         "julio de 2012 el presidente del Banco Central Europeo, Mario Draghi, dijo que haría todo"
         " lo necesario, los inversores le creyeron, Italia volvió al equilibrio bueno y el banco "
         "no tuvo que intervenir. O con una suspensión de pagos parcial, que reduce la deuda y el "
         "ajuste que pide, con altos costos: en Grecia, en 2012, los acreedores privados aceptaron"
         " un recorte de cerca del 50 %. Williamson recuerda que la deuda griega era 109 % del PIB"
         " en 2011, justo antes del impago. El modelo junta las tres salidas sobre la misma deuda."),
        autores=("De Gregorio (la razón deuda-PIB), Romer (el impago que se cumple solo), Blanchard (la "
         "prima y las salidas) y Williamson (el episodio griego). Las piezas son m64, m69, m76 y "
         "m78."),
        supuestos=[
            "Por encima del umbral el mercado pide la prima de crisis entera; por debajo, la base.",
            ("El respaldo paga la fracción backstop de la pérdida: baja la probabilidad de perder, q ="
             " p(1 − backstop), y con ella la prima."),
            "El ajuste es un superávit primario constante y contrae el PIB solo el año en que empieza.",
            "La quita es única, en un año dado; el acceso al crédito no cambia después.",
        ],
        ecuaciones=[
            Ecuacion("b_{t+1} - b_t = \\frac{d_t}{1+g} + \\frac{r-g}{1+g}\\,b_t",
                     "la aritmética de la deuda",
                     "con prima alta, la tasa supera al crecimiento y la deuda crece aunque haya "
                     "superávit.",
                     fuente=Fuente(182, "145", 166, "De esta simple expresión, que relaciona la deuda con el déficit primario y las",
                                   "la restricción en razón del PIB"), numero="(5.9)",
                     relacion="literal",
                     notacion="γ → g; el superávit es ajuste = −d/(1 + g)"),
            Ecuacion("T < R\\,D \\Rightarrow impago",
                     "la zona de crisis",
                     "con deuda alta, lo que se puede recaudar alcanza a la tasa buena y no a la mala: el "
                     "temor se puede cumplir solo.",
                     fuente=Fuente(378, "634", 656, "the government defaults if and only",
                                   "impago si T < RD"), numero="(12.43)",
                     relacion="literal",
                     notacion="el umbral es la deuda desde la que T < RD con la tasa de crisis"),
            Ecuacion("(1+i) = (1-p)(1+i+x)",
                     "la prima de riesgo",
                     "el bono con riesgo paga de más lo justo para compensar la probabilidad de impago.",
                     fuente=Fuente(9910, "116", 140, "rendimiento esperado que el bono sin riesgo, debe cumplirse la siguiente relación",
                                   "la prima y la probabilidad de impago"), numero="s. n.",
                     relacion="literal"),
            Ecuacion("x = \\frac{(1+i)\\,q}{1-q}, \\quad q = p\\,(1-backstop)",
                     "la prima con respaldo",
                     "si alguien creíble cubre parte de la pérdida, el mercado teme menos y la prima cae "
                     "casi sin gastar.",
                     fuente=Fuente(9910, "116", 140, "rendimiento esperado que el bono sin riesgo, debe cumplirse la siguiente relación",
                                   "x = (1 + i)p/(1 − p)"), numero="s. n.",
                     relacion="algebra",
                     pasos="la relación (1 + i) = (1 − q)(1 + i + x) despejada para x; el respaldo paga la "
                           "fracción backstop en el impago, así que la probabilidad de perder es q = p(1 − "
                           "backstop)"),
        ],
        intuicion=("Con la deuda dentro de la zona, la tasa es 9 % y el PIB crece 1 %: la diferencia es casi"
         " 8 puntos por año sobre una deuda de 100, y un ajuste de 2 no la cubre. En la base la "
         "deuda llega a 262 % en quince años; con un ajuste de 3, a 238 %. El respaldo actúa sobre"
         " la tasa: con 0.9 la prima cae de 7 a 1.6 puntos y la deuda llega a 111 %. La quita "
         "actúa sobre la deuda: un 40 % en el año 4 la saca de la zona, la prima vuelve a la base "
         "y la deuda termina en 71 %. Con deuda de 50 % la prima de crisis nunca aparece."),
        equilibrio=("Dentro de la zona la deuda crece mientras (r − g)·b/(1 + g) supere el ajuste; fuera, con"
         " la prima base, baja si el ajuste lo supera (comprobado con el ajuste, el respaldo y la "
         "quita)."),
        limitaciones=[
            ("El umbral es un salto: en la obra hay una zona con dos equilibrios posibles, y aquí el "
             "mercado elige siempre el malo."),
            "Sin política: si el ajuste se sostiene quince años es un supuesto.",
            ("No distingue la moneda de la deuda ni el costo de perder el acceso al crédito, que "
             "Blanchard señala."),
            "Calibración ilustrativa: no es la senda de ningún país.",
        ],
        evolucion=("Integra m64 (aritmética), m76 (zona de crisis), m78 (trampa) y m69 (austeridad). Cierra "
         "el nivel de escenarios; m108 mira la deuda peruana con datos."),
        fuentes=[Fuente(378, "636", 658, "In short, there can be a self-fulfilling element to default",
                        "la zona de crisis"),
                 Fuente(247, "364", 365, "ratio of 109% in 2011 just before its default",
                        "el episodio griego")],
        graficos=[FuenteGrafica("reproduce", Fuente(182, "147", 168, "La figura muestra dos alternativas, según el nivel inicial de deuda",
                                       "la razón deuda-PIB en el tiempo"),
                                "Figura 5.1",
                                ejes="año en abscisas; deuda/PIB en ordenadas",
                                como="La senda de la razón deuda-PIB; se añaden el umbral de la zona de crisis y "
                                     "la prima.")],
    ),
    escenarios=[
        Escenario("grecia_austeridad", "solo ajuste, mayor (3) y más dañino (0.6), sin respaldo",
                  {"ajuste": 3.0, "dano_austeridad": 0.6, "backstop": 0.0, "reestructura": 0.0},
                  ("la deuda pasa de 100 a 238% en quince años: menos que los 262 de la base, pero con una "
                   "tasa 8 puntos sobre el crecimiento, tres puntos de ajuste no bastan. El primer año el "
                   "PIB se contrae y la deuda sube a 107."),
                  cadena=["deuda sobre el umbral: prima de 7",
                          "ajuste de 3% del PIB",
                          "el primer año el PIB cae (m69)",
                          "r − g de 8 puntos: la deuda crece",
                          "238% en quince años (m78)"],
                  fuente=Fuente(9910, "471", 495, "consolidación fiscal, es peligroso y probablemente contraproducente",
                                "austeridad en el piso de la tasa")),
        Escenario("draghi_backstop", "un respaldo creíble que cubre el 90% de la pérdida, con ajuste de 1.5",
                  {"backstop": 0.9, "ajuste": 1.5},
                  ("la prima cae de 7 a 1.6 pp y en 15 años la deuda llega a 120% en vez de 275%: el "
                   "respaldo no paga la deuda, baja el temor. Es el caso de Italia en julio de 2012, cuando "
                   "los inversores creyeron la promesa."),
                  cadena=["deuda sobre el umbral",
                          "respaldo creíble: q = p·0.1",
                          "prima de 7 a 1.6",
                          "la carga de intereses baja",
                          "120% en vez de 275%"],
                  fuente=Fuente(9910, "468", 492, "Los inversores creyeron la promesa e Italia volvió al equilibrio bueno",
                                "julio de 2012")),
        Escenario("argentina_quita", "quita del 40% en el año 4, con ajuste de 1",
                  {"reestructura": 1.0, "quita": 40.0, "ajuste": 1.0},
                  ("la deuda llega a 123% en el año 3 y la quita la deja en 79%, bajo el umbral: la prima "
                   "vuelve a 1 y al final está en 86%. El costo, que el modelo no pone, es la reputación y "
                   "el acceso al crédito."),
                  cadena=["deuda de 123% en el año 3",
                          "quita del 40%",
                          "79%: fuera de la zona",
                          "prima base",
                          "86% al final"],
                  fuente=Fuente(9910, "468", 492, "Tener un menor nivel de deuda tras la suspensión de pagos reduce la magnitud de",
                                "la quita")),
        Escenario("prevencion_peru", "deuda moderada, lejos de la zona (b0=50%)",
                  {"b0": 50.0, "umbral_zona": 90.0},
                  ("nunca entra en la zona: con prima de 1 y ajuste de 2 la deuda baja de 50 a 33%. Con "
                   "deuda baja, la probabilidad de impago es baja y también la tasa."),
                  cadena=["deuda de 50%, bajo el umbral",
                          "prima base de 1",
                          "r − g de 2 puntos: carga de 1% del PIB",
                          "ajuste de 2",
                          "33% en quince años"],
                  fuente=Fuente(378, "635", 657, "the probability of default is low and the interest factor on",
                                "con deuda baja, el equilibrio bueno")),
    ],
    verificaciones=[
        Verificacion("en la zona la prima salta (m76)", _v_entra_en_zona),
        Verificacion("el ajuste solo no basta en la base (m78)", _v_austeridad_no_basta),
        Verificacion("el respaldo baja la prima y la deuda (m76)", _v_backstop_coordina),
        Verificacion("la quita saca la deuda de la zona", _v_reestructurar_resetea),
    ],
    notas=("La prima depende del temor: el ajuste actúa sobre el déficit, el respaldo sobre el temor"
     " y la quita sobre la deuda."),
)

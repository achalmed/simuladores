"""simuladores/macro/modelos/nivel_10/m78_trampa_deuda.py — la trampa de deuda (nivel 10).

La deuda/PIB de De Gregorio (5.9) cuando r > g, con dos lazos publicados:
  r(b) = r + ψ(e^(b − b̄) − 1)      prima que crece con la deuda (Uribe, (4.23) y p. 53; b y b̄ en proporción del PIB)
  ΔY = −mult·Δsp                    el ajuste contrae el PIB el año en que se hace (el multiplicador)
Crecer y reestructurar son escenarios. La deuda no pasa de un tope (300 % del PIB): es un tope del cálculo, no un
resultado.

Procedencia: las obras citadas, en la biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


B_BAR = 60.0        # deuda a la que la prima es cero (b̄), % del PIB
B_TOPE = 300.0      # límite de endeudamiento, % del PIB


def _senda(p, T=None, con_lazos=None):
    T = int(round(T if T is not None else p["T"]))
    con_lazos = p["lazos"] if con_lazos is None else con_lazos
    b = np.empty(T + 1)
    b[0] = p["b0"]
    for t in range(T):
        # el ajuste (de 0 a sp) contrae el PIB una vez, el año en que se hace
        g_ef = p["g"] - (con_lazos * p["austeridad_g"] * p["sp"] if t == 0 else 0.0)
        r_ef = p["r"] + con_lazos * 100 * p["prima"] * (np.exp((b[t] - B_BAR) / 100) - 1)
        b[t + 1] = min(B_TOPE, b[t] * (1 + r_ef / 100) / (1 + g_ef / 100) - p["sp"])
    return np.arange(T + 1), b


def _curvas(p):
    t, b_lazos = _senda(p)
    t2, b_simple = _senda(p, con_lazos=False)
    return {"lineas": {"deuda CON lazos endógenos (m69+m76)": (t, b_lazos, config.ROJO),
                       "deuda con r,g fijos (m64 ingenuo)": (t2, b_simple, config.AZUL2),
                       "nivel inicial $b_0$": (t, np.full(len(t), p["b0"]), config.GRIS)},
            "anotacion": (f"$r-g = {p['r'] - p['g']:+.1f}$ base; con lazos, se AGRANDA solo\n"
                          f"deuda final: ingenua {float(b_simple[-1]):.0f}%, "
                          f"real {float(b_lazos[-1]):.0f}%\n"
                          "la deuda encarece su propia tasa")}


def _resultados(p):
    t, b_lazos = _senda(p)
    t2, b_simple = _senda(p, con_lazos=False)
    return {"deuda final CON lazos (%)": float(b_lazos[-1]),
            "deuda final SIN lazos (%)": float(b_simple[-1]),
            "amplificación de los lazos (pp)": float(b_lazos[-1] - b_simple[-1]),
            "r − g base (pp)": p["r"] - p["g"],
            "¿diverge? (b sube en el horizonte)": 1.0 if b_lazos[-1] > p["b0"] else 0.0}


def _ecuaciones_calibradas(p):
    return [f"$b_{{t+1}} = b_t\\frac{{1+r_{{ef}}}}{{1+g_{{ef}}}} - {p['sp']:.1f}$",
            f"$r_{{ef}} = {p['r']:.1f} + 100 \\times {p['prima']:.3f}\\,(e^{{b - 0.6}} - 1)$",
            f"$\\Delta Y/Y = -{p['austeridad_g']:.2f} \\times {p['sp']:.1f}\\%$ en el año del ajuste"]


_P0 = {"b0": 90.0, "r": 5.0, "g": 2.0, "sp": 1.0, "prima": 0.02,
       "austeridad_g": 0.7, "lazos": 1.0, "T": 25.0}


def _v_diverge_con_rg():
    t, b = _senda(dict(_P0, prima=0.0, austeridad_g=0.0), con_lazos=True)
    # r>g y sp insuficiente: b crece
    return b[-1] > _P0["b0"], \
        (f"con r>g y sp insuficiente, la deuda DIVERGE de {_P0['b0']:.0f}% a {float(b[-1]):.0f}% "
         "aun sin lazos: la trampa base es la aritmética cruel de m64")


def _v_lazos_amplifican():
    b_con = _senda(_P0, con_lazos=True)[1][-1]
    b_sin = _senda(_P0, con_lazos=False)[1][-1]
    return b_con > b_sin, \
        (f"los lazos endógenos amplifican la divergencia ({b_sin:.0f}%→{b_con:.0f}%): "
         "la deuda sube la prima cada año (m76) y el ajuste contrae el PIB una vez (m69)")


def _v_crecer_salva():
    t, b = _senda(dict(_P0, g=7.0), con_lazos=True)     # g > r
    return b[-1] < _P0["b0"], \
        (f"si g sube por encima de r (7%>5%), la deuda CONVERGE hacia abajo ({float(b[-1]):.0f}%): "
         "crecer por encima de la tasa licúa la deuda (m26, m64)")


def _v_reestructurar_resetea():
    # una quita del 40% en t=0: b0 pasa de 90 a 54
    t, b = _senda(dict(_P0, b0=_P0["b0"] * 0.6), con_lazos=True)
    b_sin_quita = _senda(_P0, con_lazos=True)[1][-1]
    return b[-1] < b_sin_quita, \
        (f"una quita del 40% (default, m76) deja la deuda mucho más baja al final "
         f"({float(b[-1]):.0f}% vs {b_sin_quita:.0f}%): la senda parte más abajo, aunque con r > g la deuda vuelve a subir")


MODELO = Modelo(
    id="m78", nivel=10,
    nombre="Trampa de deuda",
    xlabel="Año $t$", ylabel="Deuda/PIB $b_t$ (%)",
    parametros=[
        Parametro("prima", _P0["prima"], 0.0, 0.06, 0.005, "Prima endógena ψ", grupo="lazos",
                  definicion="ψ de p(d) = ψ(e^(d − d̄) − 1): cuánto sube la tasa con la deuda"),
        Parametro("austeridad_g", _P0["austeridad_g"], 0.0, 1.5, 0.1, "Multiplicador del ajuste (m69)",
                  grupo="lazos", definicion="cuánto contrae el PIB cada punto de sp, el año del ajuste"),
        Parametro("sp", _P0["sp"], -1, 4, 0.5, "Esfuerzo primario sp (% PIB)", grupo="decisión", unidad="% del PIB",
                  definicion="superávit primario sostenido"),
        Parametro("g", _P0["g"], 0, 8, 0.5, "Crecimiento base g (%)", grupo="fundamentos", unidad="%",
                  definicion="crecimiento del PIB sin ajuste"),
        Parametro("r", _P0["r"], 2, 10, 0.5, "Tasa base r (%)", grupo="fundamentos", unidad="%",
                  definicion="tasa de la deuda sin prima"),
        Parametro("b0", _P0["b0"], 40, 160, 10, "Deuda inicial b0 (%)", grupo="posición", unidad="% del PIB",
                  definicion="deuda en el año 0"),
        Parametro("lazos", _P0["lazos"], 0, 1, 1, "¿Lazos endógenos activos?", grupo="experimento",
                  definicion="1 = la deuda encarece la tasa y el ajuste frena el crecimiento; 0 = r y g fijos"),
        Parametro("T", _P0["T"], 10, 40, 5, "Años simulados", grupo="experimento", unidad="años",
                  definicion="cuántos años se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Qué pasa con la deuda cuando ella misma encarece la tasa — y qué la estabiliza?",
        variables=[("b_t", "la deuda — diverge cuando la trampa se cierra"),
                   ("r(b)", "la tasa efectiva: sube con la deuda (ψ)"),
                   ("mult·Δsp", "la caída del PIB el año en que se hace el ajuste"),
                   ("sp", "el superávit primario: el que estabiliza b es (r(b) − g)/(1 + g)·b")],
        derivacion=[
            "b_{t+1} = \\frac{1+r}{1+g}\\,b_t - sp \\quad (5.9)",
            "r(b) = r + \\psi\\,(e^{\\,b-\\bar b} - 1) \\quad (4.23)",
            "b_{t+1} - b_t = \\frac{r(b_t)-g}{1+g}\\,b_t - sp > 0 \\iff sp < \\frac{r(b_t)-g}{1+g}\\,b_t",
        ],
        contexto=("La trampa de deuda une la aritmética de m64 (con r>g la deuda "
                  "crece sola) con dos lazos: (1) la deuda alta sube la prima de "
                  "riesgo, que sube r y agranda r−g; (2) el ajuste contrae el PIB "
                  "el año en que se hace (m69). Con el primero, cada año que la "
                  "deuda sube hace falta más superávit para pararla. Un país tiene "
                  "dos formas de reducir su cociente de deuda, superávits o un r−g "
                  "bajo (Blanchard, 9910, p. 461); si no logra estabilizarla, la "
                  "historia muestra dos finales: suspende el pago o la financia "
                  "con dinero (p. 468; m36). Grecia, en 2012, acordó un recorte "
                  "de alrededor del 50 % con los acreedores privados."),
        autores=("De Gregorio (la aritmética); Uribe (la prima que crece con la deuda); Blanchard, las salidas; "
                 "reúne m64, m69 y m76."),
        supuestos=[
            "La prima crece exponencialmente con la deuda desde b̄ = 60 % del PIB; por debajo de b̄ es negativa.",
            "El ajuste (de 0 a sp) contrae el PIB una sola vez, el primer año; después g es la base.",
            "Sin default parcial dentro de la senda: la reestructuración se modela como un reset de b0.",
            "g exógeno salvo ese año: el escenario 'crecer' no dice cómo se consigue.",
        ],
        ecuaciones=[
            Ecuacion("b_{t+1} - b_t = \\frac{d_t}{1+g} + \\frac{r-g}{1+g}\\,b_t",
                     "la aritmética de la deuda",
                     "con r mayor que g, la deuda crece sola salvo que el superávit la frene.",
                     fuente=Fuente(182, "145", 166, "De esta simple expresión, que relaciona la deuda con el déficit primario y las",
                                   "la restricción en razón del PIB"), numero="(5.9)",
                     relacion="literal",
                     notacion="γ → g; el superávit sp es −d/(1 + g)"),
            Ecuacion("r_t = r + \\psi\\,(e^{\\,b_t-\\bar b} - 1)",
                     "la prima que crece con la deuda",
                     "cuanto más se debe, más cara es la tasa: la deuda alimenta su propio crecimiento.",
                     fuente=Fuente(543, "53", 59, "We use the following functional form for the risk premium",
                                   "p(d) = ψ2(e^(d − d̄) − 1), en rt = r + p(d) de (4.23)"), numero="s. n.",
                     relacion="literal",
                     notacion="d → b, en proporción del PIB; ψ2 → ψ (prima)"),
            Ecuacion("\\frac{\\Delta Y}{Y} = -mult\\,\\Delta sp",
                     "el ajuste contrae",
                     "el año del ajuste el PIB cae: el cociente sube por el denominador.",
                     fuente=Fuente(1052, "441", 442, "Esta expresión del multiplicador es un ejemplo de progresión geométrica de infinitos",
                                   "ΔY = multiplicador × ΔG"), numero="s. n.",
                     relacion="algebra",
                     pasos="del multiplicador, ΔY = mult·ΔG: si el superávit sube Δsp por menor gasto, ΔG = "
                           "−Δsp, en proporción del PIB"),
        ],
        intuicion=("Con r > g y un superávit corto, cada año de demora encarece el "
                   "siguiente: en la base (sp = 1) la deuda llega al tope en 24 "
                   "años, cuando sin lazos estaría en 150 %. El esfuerzo sí cuenta: "
                   "con sp = 3.5 termina en 86 % y con sp = 4, en 62 %, aunque el "
                   "ajuste contraiga el PIB el primer año. La trampa no es que "
                   "ajustar sea inútil, sino que el superávit que hace falta crece "
                   "con la deuda: 3.3 % del PIB al empezar, con b = 90 %."),
        equilibrio=("La deuda está quieta cuando sp = (r(b) − g)/(1 + g)·b, y ese punto es "
                    "inestable si r(b) > g: por encima, b sube hasta el tope; por "
                    "debajo, baja. Con g > r(b) la deuda converge. Los lazos amplifican "
                    "la divergencia (verificado)."),
        limitaciones=[
            "Determinista: la trampa real interactúa con las profecías autocumplidas de m76 (el salto al equilibrio malo puede meterte en la trampa de golpe).",
            "Los costos de la quita (bancos, pensiones, acceso al crédito; Blanchard, p. 468) y la inflación como salida no están en el modelo.",
            "Sin moneda extranjera: la inflación no reduce una deuda en dólares (m84).",
        ],
        evolucion=("Une m64, m69 y m76 en una sola dinámica. Siguen m79 (la "
                   "espiral del precio del activo) y m80 (el contagio); la "
                   "sostenibilidad de la deuda peruana es m108."),
        fuentes=[Fuente(182, "146", 167, "es necesario generar un superávit primario en estado estacionario para financiar la deuda",
                        "la aritmética con r > g"),
                 Fuente(378, "637", 659, "one message of the model is that high debt, a high required rate of return",
                        "la deuda alta encarece la propia deuda")],
        graficos=[FuenteGrafica("reproduce", Fuente(182, "147", 168, "La figura muestra dos alternativas, según el nivel inicial de deuda",
                                       "dos sendas de la razón deuda-PIB"),
                                "Figura 5.1",
                                ejes="período en abscisas; deuda/PIB en ordenadas",
                                como="La senda de la razón deuda-PIB; aquí r y g responden a la deuda y al ajuste.")],
        referencias=[],
    ),
    escenarios=[
        Escenario("trampa_cerrada", "r>g, ajuste aún menor (sp=0.5), lazos activos",
                  {"sp": 0.5, "lazos": 1.0},
                  "la deuda llega al tope de 300 % en 22 años, dos antes que en la base; con r y g fijos "
                  "terminaría en 168 %.",
                  cadena=["r>g y sp bajo", "b sube", "la prima sube r (m76)",
                          "el ajuste contrae el PIB el primer año (m69)", "r−g se agranda solo",
                          "sp queda cada vez más corto: divergencia"],
                  fuente=Fuente(182, "148", 169, "altamente endeudadas entren en problemas de pago, y por tanto el",
                                "más deuda, financiamiento más caro")),
        Escenario("salida_crecer", "g sube a 7% (> r)",
                  {"g": 7.0},
                  "la deuda baja a 38 %: cuando g supera a r, el "
                  "denominador de m64 reduce el cociente.",
                  cadena=["g > r (crecimiento, m26)", "el denominador corre más que la deuda",
                          "r−g se vuelve favorable", "b converge a la baja",
                          "la prima también baja con la deuda"],
                  fuente=Fuente(9910, "461", 485, "de reducir su cociente de deuda",
                                "(r − g) bajo por crecimiento")),
        Escenario("salida_reestructurar", "quita del 40% (b0 de 90 a 54)",
                  {"b0": 54.0},
                  "empezar desde 54% deja la deuda en 77 % en vez de 300 %: la quita "
                  "reduce el ajuste requerido, pero con r > g y sp = 1 la deuda vuelve a subir.",
                  cadena=["default/quita negociada", "b0 cae de golpe",
                          "la nueva senda parte más abajo", "menos prima, menos intereses",
                          "costos fuera del modelo: bancos, pensiones, acceso al crédito"],
                  fuente=Fuente(9910, "468", 492, "Tener un menor nivel de deuda tras la suspensión de pagos reduce la magnitud de",
                                "la quita reduce el ajuste requerido")),
        Escenario("sin_lazos", "la misma trampa con r,g fijos (m64 ingenuo)",
                  {"lazos": 0.0},
                  "la deuda diverge pero mucho menos (150 % en vez del tope de 300 %): los lazos "
                  "son lo que convierte una aritmética adversa en una trampa.",
                  cadena=["r,g fijos (sin retroalimentación)", "divergencia aritmética base",
                          "pero sin la aceleración de m76+m69", "la trampa 'ingenua' es más lenta",
                          "los lazos hacen la diferencia"],
                  fuente=Fuente(1093, "491", 524, "crecerá a una tasa igual al tipo de interés real menos la tasa de",
                                "con r y g fijas")),
    ],
    verificaciones=[
        Verificacion("r>g con sp insuficiente ⇒ la deuda diverge", _v_diverge_con_rg),
        Verificacion("los lazos endógenos amplifican la divergencia", _v_lazos_amplifican),
        Verificacion("crecer (g>r) salva: convergencia a la baja", _v_crecer_salva),
        Verificacion("reestructurar resetea la aritmética", _v_reestructurar_resetea),
    ],
    notas="El superávit que estabiliza crece con la deuda: la demora encarece la salida.",
)

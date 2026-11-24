"""simuladores/macro/modelos/nivel_10/m76_crisis_deuda.py — crisis de deuda soberana: la zona de crisis (nivel 10).

La prima de riesgo NO es exógena (contra m64-m65): el mercado cobra r según
el default que ESPERA, y el default depende de si el servicio cabe en la
capacidad de pago κ (% del PIB). Eso crea equilibrios AUTOCUMPLIDOS
(Romer, 378, pp. 633-637; el umbral sale de De Gregorio, 182, (5.10)):
  servicio a tasa segura:  s_safe(b)  = rf·b/100
  servicio a tasa de pánico: s_panic(b) = (rf+spread)·b/100
  equilibrio BUENO existe  ⟺ s_safe(b) ≤ κ  (se puede pagar si nadie entra en pánico)
  equilibrio MALO existe   ⟺ s_panic(b) > κ  (NO se puede pagar si todos entran en pánico)
Tres zonas por umbrales de deuda:
  b < b_panic:            SOLO bueno (hasta el pánico es pagable) — deuda segura
  b_panic < b < b_safe:   AMBOS — la ZONA DE CRISIS (la creencia decide)
  b > b_safe:             SOLO malo — insolvencia (ni la tasa segura cabe)
Procedencia: Romer (378), De Gregorio (182) y Blanchard (9910), en la biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _servicios(b, p):
    s_safe = p["rf"] * b / 100
    s_panic = (p["rf"] + p["spread"]) * b / 100
    return s_safe, s_panic


def _umbrales(p):
    b_safe = p["kappa"] * 100 / p["rf"] if p["rf"] > 0 else float("inf")
    b_panic = p["kappa"] * 100 / (p["rf"] + p["spread"]) if (p["rf"] + p["spread"]) > 0 else float("inf")
    return b_panic, b_safe                             # b_panic < b_safe siempre


def _regimen(p, b=None):
    b = p["b"] if b is None else b
    s_safe, s_panic = _servicios(b, p)
    bueno = s_safe <= p["kappa"]
    malo = s_panic > p["kappa"]
    if bueno and malo:
        return "zona de crisis (múltiples)"
    if bueno and not malo:
        return "seguro (solo bueno)"
    return "insolvente (solo malo)"


def _curvas(p):
    b = np.linspace(10, 200, 300)
    s_safe, s_panic = _servicios(b, p)
    b_panic, b_safe = _umbrales(p)
    return {"lineas": {"servicio a tasa segura $r_f\\,b$": (b, s_safe, config.AZUL2),
                       "servicio a tasa de pánico $(r_f{+}spr)\\,b$": (b, s_panic, config.ROJO),
                       "capacidad de pago $\\kappa$": (b, np.full_like(b, p["kappa"]), config.GRIS)},
            "puntos": [(b_panic, p["kappa"], f"$b_{{pánico}}={b_panic:.0f}\\%$"),
                       (b_safe, p["kappa"], f"$b_{{seguro}}={b_safe:.0f}\\%$"),
                       (p["b"], float(_servicios(p["b"], p)[0]), "tu país")],
            "anotacion": (f"tu deuda $b={p['b']:.0f}\\%$ → {_regimen(p)}\n"
                          f"zona de crisis: $[{b_panic:.0f}\\%, {b_safe:.0f}\\%]$\n"
                          "en la zona, la creencia del mercado decide el destino")}


def _resultados(p):
    b_panic, b_safe = _umbrales(p)
    s_safe, s_panic = _servicios(p["b"], p)
    return {"servicio a tasa segura (% PIB)": s_safe,
            "servicio a tasa de pánico (% PIB)": s_panic,
            "capacidad de pago κ (% PIB)": p["kappa"],
            "umbral inferior b_pánico (%)": b_panic,
            "umbral superior b_seguro (%)": b_safe,
            "régimen (0 seguro,1 crisis,2 insolvente)":
                {"seguro (solo bueno)": 0.0, "zona de crisis (múltiples)": 1.0,
                 "insolvente (solo malo)": 2.0}[_regimen(p)]}


def _ecuaciones_calibradas(p):
    b_panic, b_safe = _umbrales(p)
    return [f"$s_{{safe}} = {p['rf']:.1f}\\times{p['b']:.0f}/100 = {_servicios(p['b'], p)[0]:.2f}$",
            f"$s_{{panic}} = {p['rf'] + p['spread']:.1f}\\times{p['b']:.0f}/100 = {_servicios(p['b'], p)[1]:.2f}$",
            f"zona: $[{b_panic:.0f}, {b_safe:.0f}]$; $\\kappa={p['kappa']:.1f}$"]


_P0 = {"b": 90.0, "rf": 2.0, "spread": 6.0, "kappa": 3.5}


def _v_zona_de_crisis():
    # b=90 con estos parámetros debe caer en la zona múltiple
    reg = _regimen(_P0)
    s_safe, s_panic = _servicios(_P0["b"], _P0)
    return reg == "zona de crisis (múltiples)" and s_safe <= _P0["kappa"] < s_panic, \
        (f"con b=90%: se paga a tasa segura ({s_safe:.2f}≤κ) pero NO a tasa de pánico "
         f"({s_panic:.2f}>κ) — DOS equilibrios con los mismos fundamentos")


def _v_umbrales_ordenados():
    b_panic, b_safe = _umbrales(_P0)
    return b_panic < b_safe, \
        (f"b_pánico ({b_panic:.0f}%) < b_seguro ({b_safe:.0f}%): la zona de crisis es el "
         "intervalo entre 'siempre pagable' e 'insolvente' — un país puede estar sano y frágil a la vez")


def _v_deuda_baja_segura():
    reg = _regimen(dict(_P0, b=30.0))
    return reg == "seguro (solo bueno)", \
        ("con deuda baja (30%) hasta la tasa de pánico es pagable: SOLO el equilibrio bueno — "
         "la deuda baja compra inmunidad al pánico (el premio de m64-m65)")


def _v_deuda_alta_insolvente():
    reg = _regimen(dict(_P0, b=200.0))
    return reg == "insolvente (solo malo)", \
        ("con deuda altísima (200%) ni la tasa segura cabe en κ: SOLO el equilibrio malo — "
         "insolvencia genuina, no pánico")


MODELO = Modelo(
    id="m76", nivel=10,
    nombre="Crisis de deuda soberana (zona de crisis)",
    xlabel="Deuda/PIB $b$ (%)", ylabel="Servicio de deuda / capacidad (% PIB)",
    parametros=[
        Parametro("b", _P0["b"], 20, 220, 10, "Deuda/PIB del país b (%)", grupo="posición",
                  definicion="entre b_pánico y b_seguro = zona de crisis (frágil)", unidad="% del PIB"),
        Parametro("spread", _P0["spread"], 1, 12, 0.5, "Prima de pánico (pp)", grupo="mercado",
                  definicion="cuánto sube la tasa si el mercado teme el default", unidad="pp"),
        Parametro("rf", _P0["rf"], 0.5, 5, 0.25, "Tasa libre de riesgo rf (%)", grupo="mercado", unidad="%",
                  definicion="tasa que paga un deudor sin riesgo"),
        Parametro("kappa", _P0["kappa"], 1.5, 7, 0.25, "Capacidad de pago κ (% PIB)", grupo="fundamentos",
                  definicion="el máximo servicio que el país puede/quiere pagar (m65)", unidad="% del PIB"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué dos países con los mismos fundamentos pueden tener uno tasa baja y el otro una crisis de deuda?",
        variables=[("s_safe, s_panic", "servicio a tasa segura vs de pánico"),
                   ("κ", "la capacidad de pago — el techo de m65"),
                   ("la zona de crisis", "[b_pánico, b_seguro]: donde la creencia decide")],
        derivacion=["impago \\iff T < R\\,D \\;\\;con\\;T = \\kappa,\\;R\\,D = r\\,b/100,\\;\\;r\\in\\{r_f,\\;r_f{+}spr\\}",
                    "bueno \\iff r_f\\,b/100 \\leq \\kappa \\;;\\;\\; malo \\iff (r_f{+}spr)\\,b/100 > \\kappa",
                    "b_{pánico} = \\frac{100\\kappa}{r_f+spr} < b < \\frac{100\\kappa}{r_f} = b_{seguro}"],
        contexto=("m64-m65 supusieron la tasa r exógena; aquí depende de la "
                  "CREENCIA sobre el default — y ese lazo crea "
                  "equilibrios múltiples (Romer, 378, p. 636, que remite a Calvo, "
                  "1988, y a Cole y Kehoe, 2000). Entre los dos umbrales está la "
                  "'zona de crisis': un intervalo de deuda donde el país es a la vez "
                  "solvente (puede pagar a tasa normal) y vulnerable (no puede pagar "
                  "si el mercado entra en pánico y le sube la tasa). Dentro de esa "
                  "zona, la profecía se autocumple: si el mercado cree que no habrá "
                  "default, cobra poco y el país paga; si teme el default, cobra "
                  "mucho y el mayor servicio VUELVE el default real — la corrida de "
                  "m73 aplicada al Tesoro. Blanchard (9910, pp. 467-468) lo cuenta con "
                  "Italia y España en 2012: los inversores temieron que la deuda "
                  "no se sostuviera a tasas más altas y las tasas subieron, hasta "
                  "que el 26 de julio el presidente del BCE, Mario Draghi, "
                  "prometió hacer todo lo necesario y la promesa bastó para "
                  "volver al equilibrio bueno."),
        autores=("Romer (el modelo de impago con equilibrios múltiples); Calvo (1988) y Cole y Kehoe "
                 "(2000), los modelos más ricos a los que remite; Blanchard, el caso de Italia y España."),
        supuestos=[
            "Dos tasas posibles (segura y de pánico) según la creencia: la realidad es un continuo.",
            "κ exógena (m65): el techo de pago es un parámetro.",
            "El modelo dice en qué zona está el país, no cuál de los dos equilibrios ocurre ni con qué probabilidad.",
        ],
        ecuaciones=[
            Ecuacion("b_{pánico} = \\frac{100\\,\\kappa}{r_f + spr} \\;<\\; b_{seguro} = \\frac{100\\,\\kappa}{r_f}",
                     "los dos umbrales",
                     "debajo de b_pánico ni el pánico tumba al país; encima de b_seguro ni la calma lo "
                     "salva; en medio, la ZONA DE CRISIS donde manda la creencia.",
                     fuente=Fuente(182, "145", 166, "De esta simple expresión, que relaciona la deuda con el déficit primario y las",
                                   "d = −(r − γ)b: el superávit que sostiene la deuda"), numero="(5.10)",
                     relacion="algebra",
                     pasos="(5.10) con crecimiento nulo: la deuda se sostiene si el superávit alcanza r·b; con "
                           "el máximo posible κ, b = κ/r (en %, 100κ/r), y r es rf en calma y rf + spr en el "
                           "pánico",
                     notacion="−d → κ; γ = 0"),
            Ecuacion("T < R\\,D \\Rightarrow impago",
                     "la condición de impago",
                     "si lo que se puede recaudar no cubre lo que se debe a la tasa que pide el mercado, "
                     "se impaga: la tasa es parte de la condición.",
                     fuente=Fuente(378, "634", 656, "the government defaults if and only",
                                   "impago si T < RD"), numero="(12.43)",
                     relacion="literal",
                     notacion="T → κ; RD → el servicio r·b"),
            Ecuacion("r_f\\,b \\leq 100\\,\\kappa < (r_f+spr)\\,b",
                     "equilibrios autocumplidos",
                     "el mismo país, con los mismos fundamentos, sostenible o en impago según lo que el "
                     "mercado espere.",
                     fuente=Fuente(378, "636", 658, "two economies can have the same fundamentals",
                                   "un equilibrio con R baja y otro de impago"), numero="s. n.",
                     relacion="algebra",
                     pasos="las dos condiciones a la vez: con la tasa segura no hay impago (T ≥ RD) y con la de "
                           "pánico sí (T < RD); es b entre los dos umbrales"),
        ],
        intuicion=("La deuda soberana en la zona de crisis es un juego de confianza, "
                   "no un problema de aritmética: el mercado que cree que le pagarán "
                   "cobra poco (y le pagan), el que teme el default cobra mucho (y lo "
                   "provoca). Por eso puede bastar con coordinar expectativas: en "
                   "2012 el compromiso del BCE redujo las tasas sin que tuviera que "
                   "intervenir (Blanchard, p. 468), igual que el seguro de m73. Y "
                   "por eso vale tanto una deuda baja: mantiene al país a la "
                   "izquierda de b_pánico, fuera del alcance del pánico."),
        equilibrio=("Tres regímenes por zonas (verificados): seguro (b<b_pánico), "
                    "crisis/múltiple (b_pánico<b<b_seguro) e insolvente (b>b_seguro). "
                    "En la zona de crisis, dos equilibrios con los mismos "
                    "fundamentos, como en m73."),
        limitaciones=[
            "Dos tasas discretas: la prima real es un continuo creciente en el riesgo percibido.",
            "Sin impago parcial: las reestructuraciones aplican recortes, no solo paga-o-no (m78).",
            "El backstop no está modelado: agregarlo (un prestamista que promete comprar) elimina el equilibrio malo.",
        ],
        evolucion=("Con m73 (la corrida bancaria) comparte la coordinación: los "
                   "mismos fundamentos, dos desenlaces. m78 muestra la dinámica "
                   "cuando la deuda encarece su propia tasa (la trampa), y m108 la "
                   "sostenibilidad de la deuda peruana."),
        fuentes=[Fuente(378, "636", 658, "In short, there can be a self-fulfilling element to default",
                        "los equilibrios múltiples con los mismos fundamentos"),
                 Fuente(378, "637", 659, "one message of the model is that high debt, a high required rate of return",
                        "la deuda alta como fundamento de la crisis")],
        graficos=[FuenteGrafica("deriva", Fuente(378, "634", 656, "the government defaults if and only",
                                       "impago si T < RD"),
                                "(12.43)",
                                ejes="deuda/PIB en abscisas; servicio en ordenadas",
                                como="Las rectas RD a tasa segura y a tasa de pánico y la capacidad de pago T; la "
                                     "figura 12.5 de la obra está en el plano (R, probabilidad de impago).",
                                busqueda=[378, 9910, 182])],
    ),
    escenarios=[
        Escenario("zona_de_crisis", "deuda de 120%: solvente PERO vulnerable",
                  {"b": 120.0},
                  "se paga a tasa segura (2.4%≤3.5) pero NO a tasa de pánico "
                  "(9.6%>3.5): dos equilibrios. Italia en 2012, con una deuda superior al 130 % "
                  "del PIB, era frágil pero estaba en el bueno (Blanchard, p. 467).",
                  cadena=["deuda en la zona [b_pánico, b_seguro]", "si el mercado confía: tasa baja, se paga",
                          "si teme: tasa de pánico, el servicio no cabe", "el default se autocumple",
                          "la creencia crea la realidad (como m73)"],
                  fuente=Fuente(9910, "467", 491, "Era más probable que el país cayese en una espiral de deuda",
                                "Italia 2012: del equilibrio bueno al malo")),
        Escenario("grado_de_inversion", "disciplina lleva la deuda a 30%",
                  {"b": 30.0},
                  "hasta la tasa de pánico es pagable: SOLO el equilibrio bueno — "
                  "fuera del alcance del pánico: el servicio es 2.4 % del PIB aun con la prima, "
                  "menos que κ = 3.5.",
                  cadena=["deuda baja (< b_pánico)", "el servicio cabe en κ aun con prima máxima",
                          "el pánico no puede tumbar al país", "equilibrio único bueno",
                          "la credibilidad como domicilio seguro (m41)"],
                  fuente=Fuente(378, "635", 657, "the probability of default is low and the interest factor on",
                                "con poca deuda, el equilibrio bueno")),
        Escenario("insolvencia_genuina", "deuda de 200%: ni la calma salva",
                  {"b": 200.0},
                  "ni siquiera a tasa segura el servicio cabe en κ: SOLO el "
                  "equilibrio malo — insolvencia real, no pánico (4.0 % del PIB > 3.5): hace falta "
                  "reestructurar, como aconsejan los casos de deuda insostenible (Blanchard, p. 471).",
                  cadena=["deuda > b_seguro", "el servicio supera κ hasta a tasa segura",
                          "no hay confianza que alcance", "insolvencia genuina",
                          "la salida es reestructurar (m78), no coordinar"],
                  fuente=Fuente(9910, "471", 495, "deuda es insostenible y, por tanto, se requiere una reestructuración",
                                "Grecia: insostenible aun en calma")),
        Escenario("mercado_nervioso", "el mismo 90% con prima de pánico mayor (spread=10)",
                  {"spread": 10.0},
                  "la zona de crisis se agranda hacia abajo (b_pánico cae de 44 a 29): mercados "
                  "más nerviosos vuelven vulnerables a deudas menores.",
                  cadena=["↑spread (mercado nervioso)", "b_pánico baja",
                          "la zona de crisis se ensancha", "deudas antes seguras entran en zona",
                          "el mismo país queda más cerca del equilibrio malo"],
                  fuente=Fuente(378, "635", 657, "the higher the interest factor investors demand, the",
                                "más tasa exigida, más impago")),
    ],
    verificaciones=[
        Verificacion("b=90%: zona de crisis (dos equilibrios)", _v_zona_de_crisis),
        Verificacion("umbrales ordenados: b_pánico < b_seguro", _v_umbrales_ordenados),
        Verificacion("deuda baja: solo equilibrio bueno (inmune al pánico)", _v_deuda_baja_segura),
        Verificacion("deuda altísima: insolvencia genuina (solo malo)", _v_deuda_alta_insolvente),
    ],
    notas="La corrida de m73 aplicada al Tesoro: en la zona de crisis, el mercado que teme el default lo provoca. El backstop coordina.",
)

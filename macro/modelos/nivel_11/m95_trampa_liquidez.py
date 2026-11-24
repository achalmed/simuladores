"""simuladores/macro/modelos/nivel_11/m95_trampa_liquidez.py — la trampa de liquidez: el menú del límite inferior (nivel 11).

Con la tasa en cero quedan tres palancas, cada una con su ecuación publicada:
  fiscal      ΔY = mult·ΔG, con el multiplicador del límite inferior de Christiano, Eichenbaum y Rebelo (láminas 51-53)
  guidance    x0 = −σ·Σ(r − rn): prometer tasas bajas sube la brecha de hoy (Galí, (24))
  QE          Y = k(A − b(r + x)): comprar activos baja la prima x (Blanchard, (6.5))

Procedencia: las obras citadas en la ficha, en la biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_08 import _gasto_nk
import config


def _brecha(p):
    """La brecha de producto tras cada herramienta (partiendo de recesión)."""
    base = p["recesion"]                                  # brecha inicial negativa
    convencional = 0.0                                    # tasa ya en cero: sin efecto
    qe = p["qe"] * p["efic_qe"]
    guidance = p["guidance"] * p["efic_guidance"]
    fiscal = p["fiscal"] * p["mult_zlb"]                  # multiplicador ALTO (m91)
    cierre = convencional + qe + guidance + fiscal
    brecha_final = base + cierre
    return dict(base=base, convencional=convencional, qe=qe, guidance=guidance,
                fiscal=fiscal, cierre=cierre, final=brecha_final)


def _curvas(p):
    b = _brecha(p)
    cats = ["brecha\ninicial", "convencional\n(tasa=0)", "QE", "forward\nguidance",
            "fiscal\n(mult alto)", "brecha\nfinal"]
    vals = [b["base"], b["convencional"], b["qe"], b["guidance"], b["fiscal"], b["final"]]
    cols = [config.ROJO, config.GRIS, config.AZUL2, config.DORADO, config.VERDE, config.AZUL]
    return {"barras": (cats, vals, cols),
            "anotacion": (f"recesión inicial {p['recesion']:+.0f} con tasa en el ZLB\n"
                          f"convencional: 0 (agotada) · fiscal: multiplicador {p['mult_zlb']:.1f}\n"
                          f"brecha final: {b['final']:+.1f} "
                          f"({'recuperada' if b['final'] > -1 else 'aún deprimida'})")}


def _resultados(p):
    b = _brecha(p)
    return {"brecha inicial (recesión)": b["base"],
            "efecto de bajar la tasa (ZLB)": b["convencional"],
            "efecto QE": b["qe"],
            "efecto forward guidance (m54)": b["guidance"],
            "efecto fiscal (mult alto, m91)": b["fiscal"],
            "brecha final": b["final"]}


def _ecuaciones_calibradas(p):
    b = _brecha(p)
    return [f"convencional $= 0$ (tasa ya en el ZLB, m12)",
            f"fiscal $= {p['fiscal']:.0f}\\times{p['mult_zlb']:.1f} = {b['fiscal']:.1f}$ "
            f"(m91)",
            f"guidance $= {p['efic_guidance']:.1f}\\times{p['guidance']:.1f} = {b['guidance']:.1f}$; "
            f"QE $= {p['efic_qe']:.1f}\\times{p['qe']:.1f} = {b['qe']:.1f}$",
            f"brecha $= {b['base']:.1f} + {b['cierre']:.1f} = {b['final']:+.1f}$"]


_P0 = {"recesion": -6.0, "qe": 2.0, "guidance": 1.5, "fiscal": 2.0,
       "efic_qe": 0.8, "efic_guidance": 1.0, "mult_zlb": 1.8}


def _v_convencional_inutil():
    """En la trampa de m12, resuelta con sus ecuaciones, más dinero no mueve el producto: el cero de la barra; y las barras suman."""
    from modelos.nivel_02 import m12_trampa_liquidez as m12
    base = dict(m12._P0)
    dY = m12._equilibrio(dict(base, MP=base["MP"] + 100))[0] - m12._equilibrio(base)[0]
    vals = _curvas(_P0)["barras"][1]
    nada = [_resultados(dict(_P0, qe=0.0, guidance=0.0, fiscal=0.0, recesion=x))["brecha final"] for x in (-3.0, -6.0, -9.0)]
    ok = abs(dY - vals[1]) < 1e-9 and abs(sum(vals[:5]) - vals[5]) < 1e-12 and nada == [-3.0, -6.0, -9.0]
    return ok, (f"en el equilibrio de m12 con la tasa en cero, 100 de dinero mueven el producto {dY:.0f}: es la barra "
                "convencional; sin las otras tres la brecha no cambia")


def _v_fiscal_potente():
    b = _brecha(_P0)
    mult, _ = _gasto_nk.limite(2.0, 0.03, 0.99, 0.8)
    normal, _ = _gasto_nk.normal(2.0, 0.03, 0.99, 1.5, 0.0, 0.8)
    return b["fiscal"] > b["qe"] and abs(mult - 3.7) < 0.05 and normal < _P0["mult_zlb"] < mult, \
        (f"el multiplicador del límite inferior es {mult:.1f} en la calibración de la obra (3,7 en la lámina 53), "
         f"frente a {normal:.2f} con la regla activa; el {_P0['mult_zlb']} del panel está entre los dos")


def _v_no_convencionales_funcionan():
    b = _brecha(_P0)
    return b["qe"] > 0 and b["guidance"] > 0, \
        (f"la compra de activos aporta {b['qe']:.1f} y el guidance {b['guidance']:.1f} aunque la tasa esté en "
         "cero: actúan sobre la prima de riesgo y las tasas futuras (m54)")


def _v_combinacion_recupera():
    b = _brecha(_P0)
    return b["final"] > b["base"], \
        (f"las tres herramientas llevan la brecha de {b['base']:.0f} a {b['final']:+.1f}")


MODELO = Modelo(
    id="m95", nivel=11,
    nombre="Trampa de liquidez (episodio)",
    xlabel="", ylabel="Brecha del producto y aportes",
    parametros=[
        Parametro("recesion", _P0["recesion"], -10, -2, 0.5, "Profundidad de la recesión inicial",
                  grupo="situación", definicion="la brecha que hay que cerrar con la tasa en cero", unidad="%"),
        Parametro("fiscal", _P0["fiscal"], 0, 5, 0.5, "Tamaño del estímulo fiscal", grupo="herramientas",
                  definicion="aumento del gasto público, ΔG (m91)", unidad="% del PIB"),
        Parametro("mult_zlb", _P0["mult_zlb"], 1, 2.5, 0.1, "Multiplicador fiscal en ZLB",
                  grupo="herramientas", definicion="producto por cada unidad de gasto con la tasa quieta (m60, m91)"),
        Parametro("qe", _P0["qe"], 0, 4, 0.5, "QE: puntos que baja la prima x", grupo="herramientas",
                  definicion="cuánto baja la compra de activos la prima de riesgo"),
        Parametro("guidance", _P0["guidance"], 0, 3, 0.5, "Guidance: −Σ(r − rn) prometido",
                  grupo="herramientas",
                  definicion="puntos-período que la tasa real prometida queda por debajo de la natural"),
        Parametro("efic_qe", _P0["efic_qe"], 0.3, 1, 0.1, "Sensibilidad de la demanda a la prima k·b", grupo="eficacia",
                  definicion="puntos de brecha por cada punto que baja la prima de riesgo x"),
        Parametro("efic_guidance", _P0["efic_guidance"], 0.3, 1.5, 0.1, "Sensibilidad intertemporal σ",
                  grupo="eficacia",
                  definicion="puntos de brecha por cada punto-período de tasa prometida por debajo de la natural"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Cuando la tasa llega a cero y la economía sigue deprimida, ¿qué le queda a la política?",
        variables=[
            ("convencional", "bajar la tasa: ya en cero, sin efecto (m12)"),
            ("fiscal = mult·ΔG", "con el multiplicador del límite inferior"),
            ("guidance = −σ·Σ(r − rn)", "prometer tasas por debajo de la natural"),
            ("QE = −k·b·Δx", "bajar la prima de riesgo comprando activos"),
        ],
        derivacion=[
            "\\Delta Y = mult\\cdot\\Delta G",
            "\\tilde y_0 = -\\sigma\\sum_{k\\geq 0}(r_k - r^n) \\quad (24)",
            "Y = k\\,[A - b(r+x)] \\Rightarrow \\Delta Y = -k\\,b\\,\\Delta x",
        ],
        contexto=("Con la tasa de interés en cero, una política monetaria expansiva no sirve de nada "
         "(Blanchard, Amighini y Giavazzi). Mankiw recuerda que la Reserva Federal llevó su "
         "objetivo a una banda de cero a 0.25 % en diciembre de 2008, prometió en 2011 mantener "
         "los tipos bajos y compró créditos hipotecarios y deuda de sociedades para reducir sus "
         "tipos de interés, lo que se llama relajación cuantitativa; y que los economistas "
         "discrepan sobre cuánto importa la trampa. El modelo pone el menú: el gasto público, que "
         "con la tasa quieta rinde más (3.7 en la calibración de Christiano, Eichenbaum y Rebelo, "
         "frente a 1.05 con la regla activa); el guidance, que sube el gasto de hoy con tasas "
         "futuras (Galí), y la compra de activos, que baja la prima de riesgo (Blanchard). "
         "Blanchard advierte además que consolidar las cuentas con la tasa en el piso es peligroso"
         " y probablemente contraproducente, y que la consolidación europea desde 2011 se "
         "considera hoy excesiva."),
        autores=("Christiano, Eichenbaum y Rebelo (el multiplicador en el límite inferior), Galí (la "
         "brecha y las tasas futuras), Blanchard (la prima de riesgo) y Mankiw (la relajación "
         "cuantitativa)."),
        supuestos=[
            "La tasa está en el límite inferior: bajar la tasa no aporta nada, por construcción (m12).",
            "Los tres aportes se suman: no interactúan entre ellos.",
            ("El multiplicador fiscal es un parámetro entre el de tiempos normales (1.05) y el del "
             "límite inferior de la obra (3.7)."),
        ],
        ecuaciones=[
            Ecuacion("\\hat Y^l = g[\\gamma(\\sigma-1)+1]\\hat G^l + \\frac{1-g}{1-p}\\,(\\beta r^l + p\\,\\pi^l)",
                     "el gasto en el límite inferior",
                     "con la tasa quieta, más gasto sube la inflación esperada, baja la tasa real y el "
                     "producto sube más que el gasto.",
                     fuente=Fuente(4349, "52", 38, "Output:",
                                   "la solución en el límite inferior"), numero="s. n.",
                     relacion="literal"),
            Ecuacion("\\Delta Y_{fiscal} = mult\\cdot\\Delta G",
                     "el estímulo fiscal",
                     "el multiplicador del límite inferior por el tamaño del estímulo.",
                     fuente=Fuente(4349, "53", 39, "multiplier 3.7 at benchmark parameter values",
                                   "el multiplicador es 3,7 con los valores de la obra"), numero="s. n.",
                     relacion="algebra",
                     pasos="de la solución de la lámina 52, dŶ/dĜ = A y mult = dY/dG = A/g; aquí el "
                           "multiplicador es un parámetro entre el de tiempos normales (1,05) y ese 3,7"),
            Ecuacion("\\tilde y_0 = -\\sigma\\sum_{k=0}^{\\infty}(r_k - r^n_k)",
                     "forward guidance",
                     "prometer tasas futuras por debajo de la natural sube el gasto de hoy aunque la tasa "
                     "de hoy no se mueva.",
                     fuente=Fuente(483, "10 (cap. 3)", 63, "output gap is proportional to the sum of current and anticipated deviations",
                                   "(24)"), numero="(24)",
                     relacion="literal",
                     notacion="1/σ → σ, la eficacia del anuncio; la suma de desvíos prometidos → el tamaño del anuncio"),
            Ecuacion("Y = C(Y-T) + I(Y, r+x) + G",
                     "QE: la prima de riesgo",
                     "comprar activos baja la prima x y, con ella, el costo del crédito, aunque r no baje.",
                     fuente=Fuente(9910, "121", 145, "oficial real y reformular las dos ecuaciones del siguiente modo",
                                   "(6.5)"), numero="(6.5)",
                     relacion="literal"),
            Ecuacion("\\Delta Y_{QE} = -k\\,b\\,\\Delta x",
                     "el efecto de la QE",
                     "cada punto que baja la prima rinde lo mismo que un punto de tasa.",
                     fuente=Fuente(9910, "121", 145, "oficial real y reformular las dos ecuaciones del siguiente modo",
                                   "(6.5)"), numero="(6.5)",
                     relacion="algebra",
                     pasos="(6.5) con consumo e inversión lineales, Y = k[A − b(r + x)], como (5) de Dornbusch y "
                           "otros (2010, p. 228); derivada respecto de x",
                     notacion="k·b → la eficacia de la compra de activos; −Δx → cuánto baja la prima"),
        ],
        intuicion=("Con la tasa en cero queda un menú, no un vacío. En la base, una brecha de −6 se vuelve "
         "+0.7: 3.6 puntos vienen del gasto (2 % del PIB con multiplicador 1.8), 1.6 de la prima "
         "que baja y 1.5 del guidance. Sin gasto, con las otras dos, la brecha queda en −2.9. Las "
         "tres actúan por sitios distintos: el gasto sube la demanda directamente y la inflación "
         "esperada; el guidance, las tasas futuras; la compra de activos, la prima. Ninguna "
         "depende de bajar la tasa de hoy."),
        equilibrio=("La brecha final es la inicial más la suma de los aportes (comprobado). La tasa de corto "
         "no entra: ya está en el piso."),
        limitaciones=[
            ("Los aportes se suman sin interactuar; en el modelo de Christiano y otros el gasto y la "
             "inflación esperada se refuerzan."),
            "La eficacia de la compra de activos y del guidance es dada.",
            "Sin costos de las herramientas ni efectos sobre otros países (m87).",
            "Calibración ilustrativa.",
        ],
        evolucion=("Es la aplicación de m12 (trampa), con el menú de m54 (guidance), m91 (fiscal) y m94 "
         "(expectativas). Cierra el bloque de la deflación (m94-m95), opuesto al de m93."),
        fuentes=[Fuente(1052, "493", 494, "política que se denomina a veces relajación cuantitativa",
                        "la respuesta no convencional"),
                 Fuente(1093, "73", 106, "una política monetaria expansiva no sirve de nada",
                        "la impotencia de la convencional con la tasa en cero"),
                 Fuente(9910, "471", 495, "es peligroso y probablemente contraproducente",
                        "consolidar en el piso de la tasa")],
        graficos=[FuenteGrafica("deriva", Fuente(4349, "52", 38, "Output:",
                                       "la solución en el límite inferior"),
                                "s. n. · solución",
                                ejes="herramienta en abscisas; brecha en ordenadas",
                                como="Barras de la brecha inicial, del aporte de cada herramienta según su ecuación y de "
                                     "la brecha final.",
                                busqueda=[4349, 9910, 1052, 483])],
    ),
    escenarios=[
        Escenario("solo_convencional", "intentar solo bajar la tasa (ya en cero)",
                  {"qe": 0.0, "guidance": 0.0, "fiscal": 0.0},
                  "la brecha sigue en −6: con la tasa en cero no hay más que bajar (m12).",
                  cadena=["brecha de −6",
                          "tasa en el límite inferior",
                          "no se puede bajar más",
                          "sin otras herramientas",
                          "brecha de −6"],
                  fuente=Fuente(1093, "73", 106, "una política monetaria expansiva no sirve de nada",
                                "con la tasa en cero no hay más que bajar")),
        Escenario("respuesta_2009", "más gasto (3% del PIB) + compra de activos + guidance",
                  {"fiscal": 3.0, "qe": 2.0, "guidance": 1.5},
                  ("la brecha pasa de −6 a +2.5: el gasto aporta 5.4, la prima 1.6 y el guidance 1.5. El "
                   "menú no solo cierra la brecha, la pasa."),
                  cadena=["brecha de −6",
                          "gasto: 3 × 1.8 = 5.4",
                          "prima de riesgo: +1.6",
                          "guidance: +1.5",
                          "brecha final +2.5"],
                  fuente=Fuente(1052, "493", 494, "política que se denomina a veces relajación cuantitativa",
                                "la respuesta de 2008-2009")),
        Escenario("austeridad_europea", "sin gasto, solo compra de activos y guidance",
                  {"fiscal": 0.0, "qe": 2.0, "guidance": 1.5},
                  ("la brecha queda en −2.9: sin gasto, las otras dos cierran poco más de la mitad. "
                   "Consolidar con la tasa en el piso es peligroso y probablemente contraproducente "
                   "(Blanchard, p. 471)."),
                  cadena=["brecha de −6",
                          "sin estímulo fiscal (m69)",
                          "prima de riesgo: +1.6",
                          "guidance: +1.5",
                          "brecha final −2.9"],
                  fuente=Fuente(9910, "471", 495, "es peligroso y probablemente contraproducente",
                                "consolidar en el piso")),
        Escenario("japon_decadas", "brecha de −9 con herramientas pequeñas",
                  {"recesion": -9.0, "fiscal": 1.0, "qe": 1.0, "guidance": 0.5},
                  ("la brecha queda en −5.9: gasto 1.8, prima 0.8 y guidance 0.5 no alcanzan. De Gregorio "
                   "cuenta que Japón, a fines de los noventa, no pudo reducir la tasa real por la deflación."),
                  cadena=["brecha de −9",
                          "gasto: 1 × 1.8 = 1.8",
                          "prima: +0.8; guidance: +0.5",
                          "brecha final −5.9",
                          "la economía sigue deprimida"],
                  fuente=Fuente(182, "526", 547, "no espera inflación, lo que deprime la demanda agregada",
                                "el caso de Japón")),
    ],
    verificaciones=[
        Verificacion("bajar la tasa es inútil en el ZLB (m12)", _v_convencional_inutil),
        Verificacion("el gasto aporta más que la compra de activos (m91)", _v_fiscal_potente),
        Verificacion("la compra de activos y el guidance aportan (m54)", _v_no_convencionales_funcionan),
        Verificacion("la combinación reduce la brecha", _v_combinacion_recupera),
    ],
    notas="Con la tasa en cero quedan el gasto, el guidance y la prima de riesgo: cada uno con su ecuación.",
)

"""simuladores/macro/modelos/nivel_04/m22_oferta_largo_plazo.py — oferta agregada de largo plazo (LRAS) — nivel 4.

El producto potencial sale de la TECNOLOGÍA y los FACTORES, no de la demanda:
  Y* = A · K^α · L^(1−α)     (Cobb-Douglas; con K=L la base didáctica da Y*=A·K)
La LRAS es vertical en Y*. Frente a ella, la AD (m20) solo elige el nivel de
precios: P_LR = (b/h)·M / (Ac·Y* − F). De ahí la NEUTRALIDAD del dinero:
duplicar M duplica P y no toca Y* (verificable exacto).

Procedencia: Mankiw (1052, pp. 117 y 416) y la ecuación (8) de Dornbusch, Fischer
y Startz (746); calibración: decisión de diseño didáctica.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_04 import _adas
import config


def _ystar(p):
    return p["A"] * p["K"] ** p["alpha"] * p["L"] ** (1 - p["alpha"])


def _p_lr(p, M=None):
    return _adas.precio_largo_plazo(p["F"], p["bh"], p["Ac"], M if M is not None else p["M"], _ystar(p))


def _curvas(p):
    Ys = _ystar(p)
    P = np.linspace(1.0, 4.0, 200)
    ad0 = (p["F"] + p["bh"] * p["M"] / P) / p["Ac"]
    ad1 = (p["F"] + p["bh"] * (p["M"] + p["dM"]) / P) / p["Ac"]
    p0, p1 = _p_lr(p), _p_lr(p, p["M"] + p["dM"])
    return {"lineas": {"LRAS: $Y = Y^*$": (np.full(2, Ys), np.linspace(1.0, 4.0, 2), config.GRIS),
                       "AD con $M$": (ad0, P, config.AZUL2),
                       "AD con $M + dM$": (ad1, P, config.ROJO)},
            "puntos": [(Ys, p0, f"$P = {p0:.2f}$"), (Ys, p1, f"$P' = {p1:.2f}$")],
            "anotacion": (f"$Y^* = A\\,K^{{\\alpha}}L^{{1-\\alpha}} = {Ys:,.1f}$\n"
                          f"neutralidad: $P'/P = {p1 / p0:.3f}$ = $(M{{+}}dM)/M = "
                          f"{(p['M'] + p['dM']) / p['M']:.3f}$\n"
                          "el dinero mueve precios, no producto")}


def _resultados(p):
    Ys = _ystar(p)
    return {"Y* (producto potencial)": Ys,
            "P de largo plazo con M": _p_lr(p),
            "P de largo plazo con M+dM": _p_lr(p, p["M"] + p["dM"]),
            "M/P de largo plazo (constante)": p["M"] / _p_lr(p),
            "participación del capital α": p["alpha"]}


def _ecuaciones_calibradas(p):
    return [f"$Y^* = {p['A']:.2f} \\times {p['K']:.0f}^{{{p['alpha']:.2f}}} \\times {p['L']:.0f}^{{{1 - p['alpha']:.2f}}} = {_ystar(p):,.1f}$",
            f"$P = {p['bh']:.2f} \\times {p['M']:.0f}/({p['Ac']:.2f} \\times {_ystar(p):,.1f} - {p['F']:.0f}) = {_p_lr(p):.3f}$",
            f"$P'/P = {(p['M'] + p['dM']) / p['M']:.3f} = M'/M$"]


_P0 = {"A": 0.7, "K": 1000.0, "L": 1000.0, "alpha": 0.33,
       "M": 590.0, "dM": 118.0, "F": 390.0, "bh": 2.0, "Ac": 1.4}


def _v_neutralidad():
    razon_p = _p_lr(_P0, _P0["M"] + _P0["dM"]) / _p_lr(_P0)
    razon_m = (_P0["M"] + _P0["dM"]) / _P0["M"]
    return abs(razon_p - razon_m) < 1e-12, (f"P escala exactamente con M ({razon_p:.3f}): "
                                            "+20% de dinero = +20% de precios, Y* intacto")


def _v_saldos_constantes():
    mp0 = _P0["M"] / _p_lr(_P0)
    mp1 = (_P0["M"] + _P0["dM"]) / _p_lr(_P0, _P0["M"] + _P0["dM"])
    return abs(mp0 - mp1) < 1e-9, (f"los saldos reales de largo plazo son un ancla: M/P = {mp0:,.1f} "
                                   "con cualquier M (los fija la economía real)")


def _v_elasticidad_capital():
    y0, y1 = _ystar(_P0), _ystar(dict(_P0, K=_P0["K"] * 1.01))
    elast = np.log(y1 / y0) / np.log(1.01)
    return abs(elast - _P0["alpha"]) < 1e-6, (f"elasticidad de Y* respecto a K = α = {elast:.3f}: "
                                              "la puerta al modelo de Solow (m26)")


def _v_tecnologia():
    y0, y1 = _ystar(_P0), _ystar(dict(_P0, A=_P0["A"] * 1.1))
    return abs(y1 / y0 - 1.1) < 1e-12, "+10% de tecnología = +10% de Y*: de A, K y L, solo A lo mueve uno a uno"


def _v_emision_proporcional():
    """Proporcional a M: el mismo +20 % desde otra M sube P lo mismo; y el escenario es un cambio real sobre la base."""
    e = MODELO.escenario("emision_20pct").cambios
    r0, r1 = _resultados(_P0), _resultados(dict(_P0, **e))
    alza = [r["P de largo plazo con M+dM"] / r["P de largo plazo con M"] for r in (r0, r1)]
    nivel = r1["P de largo plazo con M"] / r0["P de largo plazo con M"]
    ok = abs(alza[0] - 1.2) < 1e-12 and abs(alza[1] - 1.2) < 1e-12 and abs(nivel - e["M"] / _P0["M"]) < 1e-12 and nivel != 1 \
        and r0["Y* (producto potencial)"] == r1["Y* (producto potencial)"]
    return ok, (f"con M = 590 y con M = {e['M']:.0f} el +20% sube P {100 * (alza[1] - 1):.0f}%; los precios de partida van "
                f"en la proporción del dinero ({nivel:.3f}) y Y* no cambia")


MODELO = Modelo(
    id="m22", nivel=4,
    nombre="Oferta agregada de largo plazo (LRAS)",
    xlabel="Producto ($Y$)", ylabel="Nivel de precios ($P$)",
    parametros=[
        Parametro("dM", _P0["dM"], 0, 400, 10, "Emisión dM (para ver la neutralidad)",
                  grupo="choque", unidad="u.m.",
                  definicion="aumento del dinero nominal, para ver la neutralidad"),
        Parametro("A", _P0["A"], 0.3, 1.2, 0.05, "Productividad total A", grupo="oferta de largo plazo",
                  definicion="productividad conjunta de los factores"),
        Parametro("K", _P0["K"], 400, 2000, 50, "Stock de capital K", grupo="oferta de largo plazo", unidad="u.m.",
                  definicion="stock de capital"),
        Parametro("L", _P0["L"], 400, 2000, 50, "Trabajo L", grupo="oferta de largo plazo", unidad="trabajadores",
                  definicion="trabajo empleado con pleno empleo"),
        Parametro("alpha", _P0["alpha"], 0.2, 0.5, 0.01, "Participación del capital α",
                  grupo="oferta de largo plazo",
                  definicion="elasticidad del producto respecto del capital"),
        Parametro("M", _P0["M"], 300, 900, 10, "Dinero nominal M", grupo="demanda agregada", unidad="u.m.",
                  definicion="dinero nominal"),
        Parametro("F", _P0["F"], 200, 600, 10, "Gasto autónomo F (de la AD)",
                  grupo="demanda agregada", unidad="u.m.",
                  definicion="gasto autónomo de la AD (c0 − c1·T + I0 + G)"),
        Parametro("bh", _P0["bh"], 0.5, 5.0, 0.25, "Empuje monetario b/h (de la AD)", grupo="demanda agregada",
                  definicion="cociente b/h: cuánto empuja la demanda cada unidad de saldos reales"),
        Parametro("Ac", _P0["Ac"], 0.8, 2.5, 0.05, "Denominador IS-LM Ac (de la AD)", grupo="demanda agregada",
                  definicion="denominador del IS-LM, (1 − c1) + b·k/h"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Qué determina el producto potencial — y por qué el dinero no puede moverlo?",
        contexto=("La otra mitad de la síntesis: a largo plazo, cuando todos los "
                  "contratos se renegociaron y no quedan sorpresas, el producto lo "
                  "determina la CAPACIDAD — tecnología, capital, trabajo — y la "
                  "demanda solo elige a qué precios se compra ese producto. Es la "
                  "dicotomía clásica (variables reales por un lado, nominales por "
                  "otro). Hume ya la matizaba en 1752: más dinero acaba en más precios, "
                  "pero mientras tanto tiene efectos reales (Mankiw, 1052, p. 423)."),
        autores=("Teoría clásica del dinero, que se remonta a Hume, y función Cobb-Douglas, en "
                 "Mankiw (1052, caps. 3 y 5); la AD es la de Dornbusch, Fischer y Startz (746)."),
        supuestos=[
            "Precios y salarios totalmente flexibles: es el estado FINAL del ajuste, no una descripción del período corriente.",
            "Pleno empleo de los factores: L es la fuerza laboral en su tasa natural (m14).",
            "Cobb-Douglas con rendimientos constantes a escala; α constante (0.30 en Estados Unidos: Mankiw, 1052, p. 387).",
        ],
        ecuaciones=[
            Ecuacion("Y^* = A\\,K^{\\alpha}\\,L^{1-\\alpha}", "función de producción agregada",
                     "A mide la productividad conjunta; α es la participación del capital en el ingreso. Es la "
                     "primera aparición de la función que gobierna el nivel 5.",
                     fuente=Fuente(1052, "117", 118, "donde A es un parámetro mayor que cero que mide la productividad",
                                   "Y = AK^αL^(1−α)"), numero="s. n.",
                     relacion="literal"),
            Ecuacion("P_{LR} = \\frac{(b/h)\\,M}{A_c\\,Y^* - F}", "precios de largo plazo",
                     "la AD evaluada en Y*: dado el potencial, el nivel de precios es proporcional a M.",
                     fuente=Fuente(746, "243", 271, "al despejar el nivel de ingreso de equilibrio",
                                   "(8)"), numero="(8)",
                     relacion="algebra",
                     pasos="(8) con Y = Y*, t = 0 y TR = −T, despejada para P: AcY* = F + (b/h)M/P",
                     notacion="Ā → F; 1/γ → Ac"),
            Ecuacion("\\frac{P'}{P} = \\frac{M'}{M}, \\quad Y^* \\text{ fijo}", "neutralidad del dinero",
                     "emitir escala lo nominal y no toca lo real: los saldos reales M/P quedan anclados por la "
                     "economía real (verificado exacto).",
                     fuente=Fuente(746, "243", 271, "al despejar el nivel de ingreso de equilibrio",
                                   "(8)"), numero="(8)",
                     relacion="algebra",
                     pasos="de (8) con Y = Y* fijo: P = (b/h)M/(AcY* − F), proporcional a M",
                     notacion="Ā → F; 1/γ → Ac"),
        ],
        intuicion=("A largo plazo la causalidad se invierte: en el corto plazo la "
                   "demanda arrastraba al producto (niveles 1-3); aquí el producto está "
                   "clavado y la demanda solo empuja precios. Toda la macro de corto "
                   "plazo vive en el TRÁNSITO entre un punto y otro — que es "
                   "exactamente lo que m23-m25 modelan."),
        equilibrio=("(Y*, P_LR): Y* del lado real, P_LR del nominal. Es el punto de "
                    "reposo al que el aparato completo converge cuando las "
                    "expectativas terminan de ajustarse (m25)."),
        limitaciones=[
            "¿Cuánto tarda 'el largo plazo'? La LRAS no lo dice — la velocidad es todo el contenido de m25 y del debate de política.",
            "Histéresis: una recesión puede dejar huella en la tasa natural de paro y mover la propia LRAS (Mankiw, 1052, p. 577).",
            "La neutralidad exige expectativas ajustadas; con inflación alta el señoreaje y sus distorsiones la rompen (m36).",
        ],
        evolucion=("La LRAS abre dos caminos: hacia atrás, cierra el aparato AD-AS "
                   "(m23) como ancla del ajuste; hacia adelante, su interior — qué "
                   "mueve A, K y L — es el nivel 5 completo (Solow m26-m29, "
                   "convergencia m30, crecimiento endógeno m32)."),
        variables=[
            ("Y*", "producto potencial — endógena (tecnología y factores)"),
            ("P", "nivel de precios de largo plazo — endógena"),
            ("M", "dinero nominal — exógena"),
            ("A, K, L, α", "tecnología y factores — exógenas"),
        ],
        derivacion=[
            "Y^* = A\\,K^{\\alpha}L^{1-\\alpha}",
            "Y^* = \\frac{F + \\frac{b}{h}\\frac{M}{P}}{A_c} \\;\\;(AD)",
            "A_c\\,Y^* - F = \\frac{b}{h}\\,\\frac{M}{P}",
            "P_{LR} = \\frac{(b/h)\\,M}{A_c\\,Y^* - F} \\;\\Rightarrow\\; \\frac{P'}{P} = \\frac{M'}{M}",
        ],
        fuentes=[Fuente(1052, "416", 417, "las variaciones de la demanda agregada afectan a los precios, pero no a la producción",
                        "con la LRAS vertical la demanda solo fija los precios"),
                 Fuente(1052, "206", 207, "Esta falta de relevancia del dinero sobre las variables reales se denomina neutralidad monetaria",
                        "la neutralidad del dinero"),
                 Fuente(378, "12", 34, "A specific example of a production function is the Cobb–Douglas function",
                        "la función Cobb-Douglas del producto potencial")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "417", 418, "Desplazamientos de la demanda agregada a largo plazo",
                                       "la OALP vertical y dos DA"),
                                "Figura 10.8",
                                ejes="renta Y en abscisas; nivel de precios P en ordenadas",
                                como="OALP, DA con M y DA con otra M, con los puntos A y B; en la obra M baja y en "
                                     "la base del modelo sube.")],
    ),
    escenarios=[
        Escenario("emision_20pct", "la misma emisión de +20%, desde un dinero menor (M = 500, dM = 100)",
                  {"M": 500.0, "dM": 100.0},
                  "con M = 500 los precios parten de 1.69 en vez de 2.00, y el +20% los lleva a 2.03: la "
                  "proporción es la misma y Y* ni se entera. Es la neutralidad — contrástese con m23, donde "
                  "más dinero sí mueve Y a corto plazo.",
                  cadena=["↑M +20%", "(a corto plazo movería Y: m23)", "expectativas ajustan",
                          "solo ↑P +20%", "M/P y Y* intactos: neutralidad"],
                  fuente=Fuente(1052, "206", 207, "implica que el nivel de precios es proporcional a la cantidad de dinero",
                                "P sube en la misma proporción que M")),
        Escenario("progreso_tecnico", "la productividad A sube 10%",
                  {"A": 0.77},
                  "el potencial sube 10% (700 → 770) y, con M fija, el precio de largo plazo "
                  "BAJA de 2.00 a 1.72: crecer abarata si el dinero no acompaña.",
                  cadena=["↑A", "↑Y* uno a uno", "LRAS → derecha",
                          "con M fija: ↓P de largo plazo"],
                  fuente=Fuente(1052, "117", 118, "donde A es un parámetro mayor que cero que mide la productividad",
                                "Y proporcional a A")),
        Escenario("acumulacion_capital", "el stock de capital sube 20%",
                  {"K": 1200.0},
                  "Y* sube solo 6.2% (1.2 elevado a α = 0.33): acumular un factor rinde "
                  "menos que mejorar la tecnología — el presagio de Solow (m26).",
                  cadena=["↑K +20%", "↑Y* solo 6.2% (1.2^0.33)",
                          "rendimientos decrecientes del factor", "la puerta a Solow (m26)"],
                  fuente=Fuente(1052, "118", 119, "Un aumento de la cantidad de capital eleva el PML y reduce el",
                                "el producto marginal del capital decrece")),
    ],
    verificaciones=[
        Verificacion("neutralidad exacta: P escala con M", _v_neutralidad),
        Verificacion("saldos reales de largo plazo constantes", _v_saldos_constantes),
        Verificacion("elasticidad de Y* respecto a K = α", _v_elasticidad_capital),
        Verificacion("Y* escala uno a uno con la tecnología", _v_tecnologia),
        Verificacion("la misma emisión, otra M: igual proporción, y el escenario mueve la base", _v_emision_proporcional),
    ],
    notas="El dinero es un velo — pero solo a largo plazo: el corto plazo es m23.",
)

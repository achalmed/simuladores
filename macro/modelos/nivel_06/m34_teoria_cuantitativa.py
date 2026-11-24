"""simuladores/macro/modelos/nivel_06/m34_teoria_cuantitativa.py — teoría cuantitativa del dinero (nivel 6).

  M·V = P·Y   (ecuación de cambio, Fisher)
Con V estable e Y de pleno empleo: P = (V/Y)·M — los precios son
proporcionales al dinero. En tasas de crecimiento (exacto):
  1+π = (1+g_M)(1+g_V)/(1+g_Y)   ≈   π ≈ g_M + g_V − g_Y

Procedencia: Mankiw (pp. 175-182), en la biblioteca (las citas, en la ficha);
calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _p(p):
    return p["M"] * p["V"] / p["Y"]


def _pi_exacta(p):
    return (1 + p["gM"] / 100) * (1 + p["gV"] / 100) / (1 + p["gY"] / 100) - 1


def _curvas(p):
    g = np.linspace(-5, max(50.0, 1.2 * p["gM"]), 200)
    pi = 100 * ((1 + g / 100) * (1 + p["gV"] / 100) / (1 + p["gY"] / 100) - 1)
    return {"lineas": {"$\\pi(g_M)$ con $g_V$ y $g_Y$ dados": (g, pi, config.AZUL2)},
            "equilibrio": (p["gM"], 100 * _pi_exacta(p)),
            "anotacion": (f"$P = {p['M']:.0f} \\times {p['V']:.1f} / {p['Y']:.0f} = {_p(p):.2f}$\n"
                          f"$\\pi = {100 * _pi_exacta(p):.2f}\\%$  "
                          f"(≈ $g_M + g_V - g_Y = {p['gM'] + p['gV'] - p['gY']:.1f}\\%$)")}


def _resultados(p):
    return {"nivel de precios P": _p(p),
            "π exacta de los crecimientos (%)": 100 * _pi_exacta(p),
            "π aproximada gM+gV−gY (%)": p["gM"] + p["gV"] - p["gY"],
            "saldos reales M/P": p["M"] / _p(p),
            "velocidad V (dada)": p["V"]}


def _ecuaciones_calibradas(p):
    return [f"${p['M']:.0f} \\times {p['V']:.1f} = {_p(p):.2f} \\times {p['Y']:.0f}$",
            f"$\\pi = \\frac{{(1+{p['gM'] / 100:.2f})(1+{p['gV'] / 100:.2f})}}{{1+{p['gY'] / 100:.2f}}} - 1 "
            f"= {100 * _pi_exacta(p):.2f}\\%$",
            f"$\\pi \\approx {p['gM']:.1f} + {p['gV']:.1f} - {p['gY']:.1f} "
            f"= {p['gM'] + p['gV'] - p['gY']:.1f}\\%$"]


_P0 = {"M": 500.0, "V": 2.0, "Y": 1000.0, "gM": 8.0, "gV": 0.0, "gY": 3.0}


def _v_identidad():
    P = _p(_P0)
    return abs(_P0["M"] * _P0["V"] - P * _P0["Y"]) < 1e-9, \
        f"MV = PY se cumple exacto (P = {P:.3f}): es una identidad, el contenido está en los supuestos"


def _v_proporcionalidad():
    P1, P2 = _p(_P0), _p(dict(_P0, M=2 * _P0["M"]))
    return abs(P2 / P1 - 2.0) < 1e-12, ("duplicar M duplica P exactamente (V, Y fijos): "
                                        "la neutralidad cuantitativa en su forma más pura")


def _v_aproximacion():
    exacta = 100 * _pi_exacta(_P0)
    aprox = _P0["gM"] + _P0["gV"] - _P0["gY"]
    return abs(exacta - aprox) < 0.5, (f"la aproximación gM+gV−gY ({aprox:.1f}%) difiere de la exacta "
                                       f"({exacta:.2f}%) en menos de 0.5 pp con tasas moderadas")


def _v_real_intacto():
    r1 = _resultados(_P0)["saldos reales M/P"]
    r2 = _resultados(dict(_P0, M=3 * _P0["M"]))["saldos reales M/P"]
    return abs(r1 - r2) < 1e-9, ("triplicar M deja M/P intacto: lo nominal escala, "
                                 "lo real no — el ancla de m22, ahora con V explícita")


MODELO = Modelo(
    id="m34", nivel=6,
    nombre="Teoría cuantitativa del dinero",
    xlabel="Crecimiento del dinero ($g_M$, %)", ylabel="Inflación ($\\pi$, %)",
    parametros=[
        Parametro("M", _P0["M"], 100, 1200, 25, "Cantidad de dinero M", grupo="nominal",
                  definicion="lo único que el banco central controla aquí", unidad="u.m."),
        Parametro("gM", _P0["gM"], 0, 60, 1, "Crecimiento del dinero gM (%)", grupo="crecimientos", unidad="%",
                  definicion="crecimiento anual de la cantidad de dinero"),
        Parametro("gY", _P0["gY"], 0, 8, 0.5, "Crecimiento real gY (%)", grupo="crecimientos", unidad="%",
                  definicion="crecimiento anual del producto real"),
        Parametro("gV", _P0["gV"], -5, 10, 0.5, "Cambio de velocidad gV (%)", grupo="crecimientos", unidad="%",
                  definicion="variación anual de la velocidad de circulación"),
        Parametro("V", _P0["V"], 0.5, 5, 0.1, "Velocidad de circulación V", grupo="estructura",
                  definicion="veces que cada sol cambia de manos por período"),
        Parametro("Y", _P0["Y"], 400, 2000, 50, "Producto real Y (pleno empleo)", grupo="estructura", unidad="u.m.",
                  definicion="producto real con pleno empleo"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué imprimir dinero termina en inflación — y cuándo esa relación uno a uno se rompe?",
        variables=[("P", "nivel de precios — endógena (el dinero la determina)"),
                   ("M", "cantidad de dinero — exógena (el banco central)"),
                   ("V", "velocidad — SUPUESTA estable (el talón de Aquiles)"),
                   ("Y", "producto real — anclado en pleno empleo (m22)")],
        derivacion=["M\\,V = P\\,Y \\;\\Rightarrow\\; P = \\frac{V}{Y}\\,M",
                    "1+\\pi = \\frac{P_{t+1}}{P_t} = \\frac{(M_{t+1}/M_t)\\,(V_{t+1}/V_t)}{Y_{t+1}/Y_t} = \\frac{(1+g_M)(1+g_V)}{1+g_Y}",
                    "\\ln(1+x) \\approx x \\;\\Rightarrow\\; \\pi \\approx g_M + g_V - g_Y"],
        contexto=("La teoría cuantitativa viene de los primeros teóricos monetarios, entre ellos David Hume, en el "
                  "siglo XVIII (Mankiw, p. 175). Su forma es MV=PY: si V es estable y el producto lo fija el lado "
                  "real, el dinero determina los precios. Friedman la resumió así: la inflación es siempre y en todo "
                  "lugar un fenómeno monetario (Mankiw, p. 180)."),
        autores=("David Hume y Milton Friedman, por Mankiw (pp. 175 y 180)."),
        supuestos=[
            "V estable: la tecnología de pagos y los hábitos cambian lento (FALLA si cambian los medios de pago o la "
            "demanda de dinero).",
            "Y exógeno al dinero: pleno empleo clásico — válido a largo plazo (m22), falso a corto (m23).",
            "Causalidad M→P: el dinero es exógeno (con banca endógena y metas de tasa, M responde a P — m39).",
        ],
        ecuaciones=[
            Ecuacion("M\\,V \\equiv P\\,Y", "ecuación de cambio",
                     "como identidad es incontestable: todo gasto (P·Y) fue pagado con dinero que circuló (M·V). El "
                     "CONTENIDO teórico está en fijar V e Y.",
                     fuente=Fuente(1052, "177", 178, "La ecuación cuantitativa se convierte en",
                                   "M × V = P × Y"), numero="s. n.",
                     relacion="literal"),
            Ecuacion("\\pi \\approx g_M + g_V - g_Y", "la aritmética de la inflación",
                     "el crecimiento del dinero que excede al del producto (ajustado por velocidad) se hace "
                     "inflación: la regla de dedo de todo banco central.",
                     fuente=Fuente(1052, "179", 180, "La ecuación cuantitativa, expresada en variación porcentual, es",
                                   "%M + %V = %P + %Y"), numero="s. n.",
                     relacion="literal",
                     notacion="variación porcentual de M, V y Y → gM, gV y gY; despejada para la de P, π"),
            Ecuacion("1 + \\pi = \\frac{(1+g_M)(1+g_V)}{1+g_Y}", "la misma aritmética, exacta",
                     "el cociente de dos períodos de MV = PY: la suma de tasas es su aproximación.",
                     fuente=Fuente(1052, "177", 178, "La ecuación cuantitativa se convierte en",
                                   "MV = PY"), numero="s. n.",
                     relacion="algebra",
                     pasos="cociente de MV = PY entre un período y el anterior, con cada tasa definida como "
                           "variación porcentual"),
        ],
        intuicion=("Si hay el doble de billetes persiguiendo los mismos bienes, cada bien cuesta el doble: el dinero "
                   "es un velo sobre lo real. La teoría es más fuerte cuando gM es muy grande frente a gV y gY, y "
                   "más débil en los matices (V inestable, Y que responde a corto plazo)."),
        equilibrio=("P = (V/Y)·M es proporcionalidad pura: sin dinámica interna. La "
                    "versión dinámica (tasas) hereda la misma lógica período a período."),
        limitaciones=[
            "Si la demanda de dinero se desplaza, V es inestable y M deja de predecir P (→ m38-m39, la tasa como "
            "instrumento).",
            "A corto plazo Y responde (m23): la proporcionalidad es de largo plazo.",
            "Con metas de tasa de interés, M es ENDÓGENA: la causalidad de la ecuación se lee al revés.",
        ],
        evolucion=("Es el fundamento del nivel: m35 muestra el tránsito hacia la neutralidad, m36 explota la "
                   "ecuación como máquina fiscal (señoreaje), m37 abre la caja de M (multiplicador), y m38-m40 pasan "
                   "a la tasa de interés como instrumento, con esta ecuación como restricción de largo plazo."),
        fuentes=[Fuente(1052, "177", 178, "La ecuación cuantitativa se convierte en",
                        "M·V = P·Y, con la renta en lugar de las transacciones"),
                 Fuente(1052, "206", 207, "Esta falta de relevancia del dinero sobre las variables reales se denomina neutralidad monetaria",
                        "el límite de la proporcionalidad: largo plazo")],
        graficos=[FuenteGrafica("deriva", Fuente(1052, "179", 180, "La ecuación cuantitativa, expresada en variación porcentual, es", "%M + %V = %P + %Y"),
                                "s. n. · la aritmética de la inflación", ejes="crecimiento del dinero en abscisas; inflación en ordenadas",
                                como="La relación creciente que la figura muestra con países; aquí es la recta de la ecuación en variaciones y tu economía, el punto. No es la curva de Figura 5.2 (Calibre 1052, p. 182): se toma solo su idea.",
                                busqueda=[1052, 182, 9910])],
    ),
    escenarios=[
        Escenario("duplicar_dinero", "el banco central duplica M (500 → 1000)",
                  {"M": 1000.0},
                  "P se duplica exactamente y M/P no se mueve: V e Y no cambiaron.",
                  cadena=["↑M ×2", "mismo Y, misma V", "el doble de dinero persigue lo mismo",
                          "P ×2 exacto", "M/P intacto: neutralidad cuantitativa"],
                  fuente=Fuente(1052, "179", 180, "implica que el nivel de precios es proporcional a la oferta monetaria",
                                "M el doble, P el doble")),
        Escenario("emision_desbocada", "gM = 50% anual con gY = 3%",
                  {"gM": 50.0},
                  "π = 45.6% (la suma de tasas da 47%): el señoreaje (m36) explica POR QUÉ un gobierno llega aquí.",
                  cadena=["gM ≫ gY", "el dinero crece mucho más que los bienes",
                          "π ≈ gM − gY", "inflación alta mientras gM no ceda"],
                  fuente=Fuente(1052, "182", 183, "Los países en los que el crecimiento del dinero es elevado",
                                "mucho crecimiento del dinero, mucha inflación")),
        Escenario("auge_real", "el producto acelera a gY = 6% con gM = 8%",
                  {"gY": 6.0},
                  "π cae a ~1.9%: crecer absorbe dinero, y con el mismo gM hay menos inflación.",
                  cadena=["↑gY", "más bienes para el mismo crecimiento de M",
                          "↓π ≈ gM − gY", "el crecimiento como ancla desinflacionaria"],
                  fuente=Fuente(1052, "179", 180, "La ecuación cuantitativa, expresada en variación porcentual, es",
                                "%Y mayor, %P menor con el mismo %M")),
        Escenario("digitalizacion", "los pagos digitales suben V (gV = +4%)",
                  {"gV": 4.0},
                  "misma emisión, más inflación (π sube de 4.9% a 9.0%): cada sol circula más veces.",
                  cadena=["↑V (innovación de pagos)", "cada sol circula más",
                          "MV sube sin tocar M", "↑π aunque gM no cambió"],
                  fuente=Fuente(1052, "424", 425, "Esta reducción de la demanda de dinero equivale a un aumento de la velocidad del",
                                "medios de pago que suben V: más gasto nominal con el mismo M")),
    ],
    verificaciones=[
        Verificacion("identidad MV = PY exacta", _v_identidad),
        Verificacion("proporcionalidad: 2M ⇒ 2P exacto", _v_proporcionalidad),
        Verificacion("aproximación de tasas válida (error < 0.5 pp)", _v_aproximacion),
        Verificacion("M/P invariante a M (lo real no escala)", _v_real_intacto),
    ],
    notas="Con V e Y dados, el dinero determina los precios; los matices están en V e Y.",
)

"""simuladores/macro/modelos/nivel_10/m72_burbuja_activos.py — burbuja de activos: precio vs fundamento (nivel 10).

El precio fundamental de un activo es el valor presente de sus dividendos:
  P* = d / (r − g_d)      (Gordon; d dividendo, g_d su crecimiento)
Una burbuja es un componente B_t que se aparta del fundamental creciendo
a la tasa que exige el arbitraje (a nadie le conviene tenerla si no):
  B_{t+1} = (1+r)·B_t / prob_supervivencia
Con probabilidad (1−q) de estallar cada período, la burbuja SOBREVIVIENTE
crece a (1+r)/(1−q) — más rápido, para compensar el riesgo de colapso.
Al estallar, el precio vuelve al fundamental: caída = B_t / P_t.

Procedencia: Mishkin (Calibre 4263) para el fundamental y De Gregorio (182,
pp. 471-472) para la burbuja, en la biblioteca; calibración didáctica.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _sendas(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    t = np.arange(T + 1)
    fund = p["d"] / (p["r"] / 100 - p["gd"] / 100)
    g_burbuja = (1 + p["r"] / 100) / (1 - p["q"] / 100)
    B = p["B0"] * g_burbuja ** t
    precio = fund + B
    t_est = int(round(p["t_estallido"]))
    precio_real = precio.copy()
    if t_est <= T:
        precio_real[t_est:] = fund                     # estalla: vuelve al fundamental
    return t, np.full(T + 1, fund), precio, precio_real


def _curvas(p):
    t, fund, precio, precio_real = _sendas(p)
    t_est = int(round(p["t_estallido"]))
    caida = (precio[t_est] - fund[0]) / precio[t_est] * 100 if t_est < len(precio) else 0.0
    return {"lineas": {"precio observado (con estallido)": (t, precio_real, config.AZUL2),
                       "fundamental $P^* = d/(r-g_d)$": (t, fund, config.GRIS),
                       "senda de burbuja (si no estalla)": (t, precio, config.ROJO)},
            "puntos": [(t_est, float(fund[0]), f"estallido: −{caida:.0f}%")] if t_est < len(precio) else [],
            "anotacion": (f"fundamental $P^* = {p['d']:.0f}/({p['r'] / 100:.2f}-{p['gd'] / 100:.2f}) "
                          f"= {float(fund[0]):.0f}$\n"
                          f"la burbuja crece a $(1+r)/(1-q) = "
                          f"{(1 + p['r'] / 100) / (1 - p['q'] / 100):.3f}$\n"
                          "más rápido que r: paga por el riesgo de estallar")}


def _resultados(p):
    t, fund, precio, precio_real = _sendas(p)
    t_est = int(round(p["t_estallido"]))
    return {"precio fundamental P*": float(fund[0]),
            "burbuja al estallar B_t": float(precio[t_est] - fund[0]) if t_est < len(precio) else 0.0,
            "precio pre-estallido": float(precio[t_est]) if t_est < len(precio) else float(precio[-1]),
            "caída al estallar (%)": (float(precio[t_est] - fund[0]) / float(precio[t_est]) * 100)
                if t_est < len(precio) else 0.0,
            "tasa de la burbuja (1+r)/(1−q)": (1 + p["r"] / 100) / (1 - p["q"] / 100),
            "prima de crecimiento sobre r (pp)": ((1 + p["r"] / 100) / (1 - p["q"] / 100) - 1) * 100 - p["r"]}


def _ecuaciones_calibradas(p):
    fund = p["d"] / (p["r"] / 100 - p["gd"] / 100)
    g = (1 + p["r"] / 100) / (1 - p["q"] / 100)
    return [f"$P^* = {p['d']:.0f}/({p['r'] / 100:.2f}-{p['gd'] / 100:.2f}) = {fund:.0f}$",
            f"$B_{{t+1}} = \\frac{{1+{p['r'] / 100:.2f}}}{{1-{p['q'] / 100:.2f}}}\\,B_t "
            f"= {g:.3f}\\,B_t$",
            f"$(1-{p['q'] / 100:.2f})\\times{g:.3f} - 1 = {(1 - p['q'] / 100) * g - 1:.3f} = r$"]


_P0 = {"d": 4.0, "r": 5.0, "gd": 1.0, "B0": 10.0, "q": 10.0, "t_estallido": 12.0, "T": 20.0}


def _v_fundamental_gordon():
    """P* de la senda contra la suma de los dividendos descontados, uno a uno."""
    n = np.arange(1, 4001)
    r, gd = _P0["r"] / 100, _P0["gd"] / 100
    vp = float(np.sum(_P0["d"] * (1 + gd) ** (n - 1) / (1 + r) ** n))
    fund = float(_sendas(_P0)[1][0])
    return abs(fund - vp) < 1e-9, \
        f"P* = d/(r−g_d) = {fund:.0f}: la suma de los 4000 primeros dividendos descontados da {vp:.2f} (Gordon)"


def _v_burbuja_supera_r():
    def crece(q):
        _, fund, precio, _ = _sendas(dict(_P0, q=q))
        B = precio - fund
        return float(np.ptp(B[1:] / B[:-1])), float(B[1] / B[0] - 1)
    disp, g = crece(_P0["q"])
    _, g20 = crece(20.0)
    return disp < 1e-9 and g > _P0["r"] / 100 and g20 > g, \
        (f"la burbuja de la senda crece {g * 100:.1f}% > r={_P0['r']:.0f}% (y {g20 * 100:.1f}% si q = 20%): DEBE superar a r "
         "para compensar la chance de estallar (De Gregorio, (17.24))")


def _v_arbitraje():
    """El retorno esperado del precio dibujado: con 1−q sigue la senda, con q vuelve al fundamental; más el dividendo."""
    _, fund, precio, _ = _sendas(_P0)
    q = _P0["q"] / 100
    B = precio - fund
    esperado = ((1 - q) * precio[1:] + q * fund[1:] - fund[1:]) / B[:-1] - 1     # la parte de burbuja, período a período
    return bool(np.max(np.abs(esperado - _P0["r"] / 100)) < 1e-9), \
        (f"el retorno esperado de la burbuja es {esperado[0] * 100:.1f}% = r en los {len(esperado)} períodos de la senda: "
         "no ofrece almuerzo gratis — solo compensa su propio riesgo")


def _v_estallido_al_fundamental():
    t, fund, precio, precio_real = _sendas(_P0)
    t_est = int(_P0["t_estallido"])
    return abs(float(precio_real[t_est]) - float(fund[0])) < 1e-9, \
        (f"al estallar, el precio vuelve EXACTO al fundamental ({float(fund[0]):.0f}): "
         "la burbuja era todo lo que sobraba — y desaparece de golpe")


MODELO = Modelo(
    id="m72", nivel=10,
    nombre="Burbuja de activos",
    xlabel="Período $t$", ylabel="Precio del activo",
    parametros=[
        Parametro("q", _P0["q"], 1, 30, 1, "Prob. de estallar por período (%)", grupo="riesgo",
                  definicion="cuanto más probable el colapso, MÁS rápido crece la sobreviviente", unidad="%"),
        Parametro("B0", _P0["B0"], 0, 50, 5, "Tamaño inicial de la burbuja B0", grupo="burbuja", unidad="u.m.",
                  definicion="cuánto excede el precio al fundamental en el período 0"),
        Parametro("t_estallido", _P0["t_estallido"], 3, 19, 1, "Período del estallido", grupo="experimento",
                  unidad="período",
                  definicion="período en que estalla la burbuja"),
        Parametro("d", _P0["d"], 1, 10, 0.5, "Dividendo d", grupo="fundamental", unidad="u.m.",
                  definicion="dividendo del período"),
        Parametro("r", _P0["r"], 2, 10, 0.5, "Tasa de descuento r (%)", grupo="fundamental", unidad="%",
                  definicion="retorno que exige el arbitraje"),
        Parametro("gd", _P0["gd"], 0, 1.5, 0.5, "Crecimiento del dividendo g_d (%)", grupo="fundamental",
                  unidad="%",
                  definicion="crecimiento del dividendo"),
        Parametro("T", _P0["T"], 12, 30, 2, "Períodos simulados", grupo="experimento", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Puede un precio despegarse del valor fundamental de un activo sin que nadie sea irracional, y "
                 "qué tan rápido tiene que crecer la burbuja?",
        variables=[("P*", "el fundamental — valor presente de dividendos (Gordon)"),
                   ("B_t", "la burbuja — el sobreprecio que crece para sobrevivir"),
                   ("q", "la prob. de estallar — que se autoimpone la prisa")],
        derivacion=["P^* = \\frac{d}{r - g_d} \\;\\;(Gordon)",
                    "arbitraje: \\;(1-q)\\,g_B\\,B - B = r\\,B",
                    "g_B = \\frac{1+r}{1-q} > 1+r"],
        contexto=("Las burbujas no exigen irracionalidad: mientras se espera que el precio siga subiendo lo "
                  "suficiente, comprar es racional aunque el fundamental valga menos (De Gregorio, 182, p. 471). "
                  "El arbitraje impone la condición: para compensar la probabilidad q de reventar, la burbuja "
                  "debe crecer más rápido que la tasa de interés, de modo que el sobreprecio que se pierde al "
                  "reventar es cada vez mayor. La misma obra nombra el boom de las «puntocom» de fines de los "
                  "años noventa al discutir si la política monetaria debe reaccionar (p. 472)."),
        autores=("El fundamental con dividendos que crecen a tasa constante (Gordon), en Mishkin (4263); la "
                 "burbuja que puede reventar, en De Gregorio (182)."),
        supuestos=[
            "Fundamental con r > g_d (si no, el valor presente diverge).",
            "Burbuja racional: crece exactamente lo que el arbitraje exige.",
            "Estallido exógeno en t dado: en la realidad el gatillo es endógeno (liquidez, crédito, m71) e impredecible.",
        ],
        ecuaciones=[
            Ecuacion("P^* = \\frac{d}{r-g_d}",
                     "el precio fundamental",
                     "el valor del activo si nadie especula: los dividendos futuros, que crecen a tasa "
                     "constante, traídos al presente.",
                     fuente=Fuente(4263, "192", 193, "Dividends are assumed to continue growing at a constant rate forever",
                                   "P0 = D1/(ke − g)"), numero="(5)",
                     relacion="literal",
                     notacion="D1 → d; ke → r; g → gd"),
            Ecuacion("g_B = \\frac{1+r}{1-q}", "la prisa de la burbuja",
                     "cuanto mayor el riesgo de estallar (q), más rápido debe subir la burbuja que sobrevive.",
                     fuente=Fuente(182, "471", 492, "Es decir, una burbuja que pueda explotar crecer",
                                   "q(t) = q0[(1 + r)/p]^t"), numero="(17.24)",
                     notacion="(17.24): q = q0·[(1 + r)/p]^t; p → 1 − q, q0 → B0",
                     relacion="literal"),
            Ecuacion("(1-q)\\,g_B - 1 = r", "el arbitraje sin almuerzo gratis",
                     "el retorno ESPERADO (ganar g_B con prob 1−q, perder todo con q) iguala a r: "
                     "la burbuja racional no promete nada extra — solo paga su riesgo (verificado).",
                     fuente=Fuente(182, "471", 492, "es pqt+1 , y por lo tanto la ecuaci",
                                   "p·q(t+1) = (1 + r)q(t)"), numero="s. n.",
                     notacion="p → 1 − q",
                     relacion="algebra",
                     pasos="de q(t+1) = q(t)(1 + r)/p (p. 471): p·q(t+1)/q(t) − 1 = r, con p = 1 − q y gB = "
                           "q(t+1)/q(t)"),
        ],
        intuicion=("La burbuja racional es una cadena de apuestas donde cada eslabón es sensato: todos saben que "
                   "puede estallar, nadie sabe cuándo, y salir antes cuesta la ganancia. Como crece a tasa "
                   "constante, en nivel sube cada vez más: cuanto más tarde estalla, más alto es el precio y "
                   "mayor la caída al fundamental. El crédito que la financia (m71) puede convertir esa caída en "
                   "crisis."),
        equilibrio=("El fundamental P* es el único precio sin burbuja; con burbuja hay un continuo de sendas "
                    "explosivas, una por cada B0, todas con vuelta al fundamental al reventar (verificado)."),
        limitaciones=[
            "El estallido es exógeno aquí; el crédito y el apalancamiento (m71) quedan fuera.",
            "La obra supone fundamental cero; aquí la burbuja se suma a un fundamental positivo.",
            "Un activo aislado: el contagio entre mercados (inmobiliario→bancario→real) es el nivel sistémico (m80).",
        ],
        evolucion=("Da el detonante que m71 esperaba: la burbuja apalancada que estalla golpea balances frágiles. "
                   "m73 (corrida) y m79 (acelerador) siguen la propagación, y m80 la vuelve sistémica."),
        fuentes=[Fuente(182, "471", 492, "podemos suponer que esta burbuja puede reventar con una",
                        "la burbuja que sobrevive crece a (1 + r)/p, con p = 1 − q"),
                 Fuente(182, "472", 493, "la evolución de los precios de los activos no responde a factores",
                        "precio frente a fundamento")],
        graficos=[FuenteGrafica("deriva", Fuente(182, "471", 492, "Es decir, una burbuja que pueda explotar crecer",
                                       "la senda (17.24)"),
                                "(17.24)",
                                ejes="período en abscisas; precio en ordenadas",
                                como="La senda (17.24) sumada al fundamento d/(r − g), hasta el período en que "
                                     "revienta.",
                                busqueda=[182, 378, 9910, 1093])],
    ),
    escenarios=[
        Escenario("burbuja_racional", "sobreprecio de 30 creciendo con q=10%",
                  {"q": 10.0, "t_estallido": 12.0, "B0": 30.0},
                  "el precio casi triplica al fundamental (291 contra 100) y cae 66% de golpe.",
                  cadena=["expectativa de subida", "comprar caro es óptimo (más tonto)",
                          "la burbuja crece a (1+r)/(1−q)", "acelera hacia el estallido",
                          "colapso al fundamental: −66%"],
                  fuente=Fuente(182, "471", 492, "podemos suponer que esta burbuja puede reventar con una",
                                "crece más que r hasta reventar")),
        Escenario("estallido_tardio", "la misma burbuja estalla en t=18",
                  {"q": 10.0, "t_estallido": 18.0},
                  "seis períodos más llevan el precio de 164 a 260 y la caída de 39% a 62%.",
                  cadena=["la burbuja sigue acelerando", "precio pre-crac mayor",
                          "la distancia al fundamental crece", "el cráter es más profundo"],
                  fuente=Fuente(182, "472", 493, "aumento insostenible que tarde",
                                "más tiempo, más sobreprecio que revertir")),
        Escenario("mercado_nervioso", "alta prob. de estallar: q=25%",
                  {"q": 25.0},
                  "la burbuja crece 40% por período en vez de 16.7%: cuanto más probable es que reviente, más "
                  "exige el arbitraje a la que sobrevive.",
                  cadena=["↑q (más probable el crac)", "el arbitraje exige más crecimiento",
                          "g_B pasa de 1.167 a 1.40", "la burbuja se infla más rápido", "la caída llega a 85%"],
                  fuente=Fuente(182, "471", 492, "Es decir, una burbuja que pueda explotar crecer",
                                "con más probabilidad de reventar, crece más rápido")),
    ],
    verificaciones=[
        Verificacion("fundamental = d/(r−g_d) exacto (Gordon)", _v_fundamental_gordon),
        Verificacion("la burbuja crece más rápido que r", _v_burbuja_supera_r),
        Verificacion("arbitraje: retorno esperado = r (sin almuerzo gratis)", _v_arbitraje),
        Verificacion("al estallar, vuelta exacta al fundamental", _v_estallido_al_fundamental),
    ],
    notas="Cada eslabón es sensato y la burbuja crece más que r: paga el riesgo de reventar.",
)

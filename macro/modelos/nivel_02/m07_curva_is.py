"""simuladores/macro/modelos/nivel_02/m07_curva_is.py — curva IS: todos los equilibrios del mercado de bienes (nivel 2).

Recoge los pares (Y, r) donde el mercado de bienes (m06) está en equilibrio:
  r_IS(Y) = [c0 − c1·T + I0 + G − (1−c1)·Y] / b        (pendiente −(1−c1)/b)
Se grafican DOS curvas IS: la base (G, T, I0) y una alternativa desplazada por
(dG, dT, dI0) — así se VE cuánto y hacia dónde mueve la IS cada shock:
  ΔY|_r = k·dG ,  −c1·k·dT ,  k·dI0   con  k = 1/(1−c1)

Procedencia: De Gregorio (Calibre 182), Mankiw (1052) y Dornbusch, Fischer y Startz (746);
las citas comprobadas están en la ficha.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _r_is(Y, G, T, I0, p):
    return (p["c0"] - p["c1"] * T + I0 + G - (1 - p["c1"]) * Y) / p["b"]


def _curvas(p):
    r = np.linspace(0, 12, 300)
    k = 1 / (1 - p["c1"])
    y_is = lambda G, T, I0: np.maximum(0.0, k * (p["c0"] - p["c1"] * T + I0 + G - p["b"] * r))
    base = y_is(p["G"], p["T"], p["I0"])
    alt = y_is(p["G"] + p["dG"], p["T"] + p["dT"], p["I0"] + p["dI0"])
    dY = k * p["dG"] - p["c1"] * k * p["dT"] + k * p["dI0"]
    return {"lineas": {"IS base": (base, r, config.AZUL2),
                       "IS con shock ($dG,\\,dT,\\,dI_0$)": (alt, r, config.ROJO)},
            "anotacion": (f"pendiente $= -(1-c_1)/b = {-(1 - p['c1']) / p['b']:.3f}$\n"
                          f"desplazamiento horizontal $= {dY:,.1f}$\n"
                          "sin LM no hay equilibrio: la IS es un lugar geométrico")}


def _resultados(p):
    k = 1 / (1 - p["c1"])
    y_en = lambda r, G, T, I0: (p["c0"] - p["c1"] * T + I0 - p["b"] * r + G) / (1 - p["c1"])
    return {"pendiente dr/dY": -(1 - p["c1"]) / p["b"],
            "dY por unidad de G (k)": k,
            "dY por unidad de T (−c1·k)": -p["c1"] * k,
            "dY por unidad de I0 (k)": k,
            "Y sobre IS base en r=5": y_en(5, p["G"], p["T"], p["I0"]),
            "Y sobre IS con shock en r=5": y_en(5, p["G"] + p["dG"], p["T"] + p["dT"],
                                                p["I0"] + p["dI0"])}


def _ecuaciones_calibradas(p):
    F = p["c0"] - p["c1"] * p["T"] + p["I0"] + p["G"]
    dF = p["dG"] - p["c1"] * p["dT"] + p["dI0"]
    return [f"$r_{{IS}} = ({F:.0f} - {1 - p['c1']:.2f}\\,Y)/{p['b']:.0f}$",
            f"$dr/dY = {-(1 - p['c1']) / p['b']:.4f}$",
            f"$\\Delta Y|_r = {dF:.0f}/{1 - p['c1']:.2f} = {dF / (1 - p['c1']):,.1f}$"]


_P0 = {"c0": 100.0, "c1": 0.6, "I0": 150.0, "b": 20.0, "G": 200.0, "T": 100.0,
       "dG": 50.0, "dT": 0.0, "dI0": 0.0}


def _v_desplazamiento_g():
    r = _resultados(_P0)
    obs = r["Y sobre IS con shock en r=5"] - r["Y sobre IS base en r=5"]
    teo = _P0["dG"] / (1 - _P0["c1"])
    return abs(obs - teo) < 1e-9, f"con dG=50 la IS se corre {teo:,.1f} a la derecha (= k·dG)"


def _v_desplazamiento_t():
    p = dict(_P0, dG=0.0, dT=100.0)
    r = _resultados(p)
    obs = r["Y sobre IS con shock en r=5"] - r["Y sobre IS base en r=5"]
    teo = -p["c1"] * 100.0 / (1 - p["c1"])
    return abs(obs - teo) < 1e-9, (f"con dT=100 la IS se corre {teo:,.1f} (los impuestos "
                                   "mueven menos que el gasto: solo c1 de cada sol se gastaba)")


def _v_pendiente():
    Y = np.array([400.0, 600.0])
    r = _r_is(Y, _P0["G"], _P0["T"], _P0["I0"], _P0)
    pend = (r[1] - r[0]) / (Y[1] - Y[0])
    return abs(pend + (1 - _P0["c1"]) / _P0["b"]) < 1e-12, f"pendiente negativa = {pend:.4f}"


def _v_es_equilibrio():
    """Sobre la IS dibujada: la demanda agregada de m06 en cada (Y, r) es Y, y la inversa _r_is devuelve su r."""
    y, r = _curvas(_P0)["lineas"]["IS base"][:2]
    v = y > 0
    da = _P0["c0"] + _P0["c1"] * (y - _P0["T"]) + _P0["I0"] - _P0["b"] * r + _P0["G"]
    inv = _r_is(y, _P0["G"], _P0["T"], _P0["I0"], _P0)
    ok = np.max(np.abs(da - y)[v]) < 1e-9 and np.max(np.abs(inv - r)[v]) < 1e-9
    return bool(ok), f"en los {int(v.sum())} puntos dibujados de la IS la demanda agregada es Y: equilibrio de m06 en cada uno"


MODELO = Modelo(
    id="m07", nivel=2,
    nombre="Curva IS",
    xlabel="Producto ($Y$)", ylabel="Tasa de interés ($r$)",
    parametros=[
        Parametro("dG", _P0["dG"], -150, 150, 10, "Shock de gasto dG (desplaza IS)", grupo="choques", unidad="u.m.",
                  definicion="cambio del gasto público; desplaza la IS en k·dG"),
        Parametro("dT", _P0["dT"], -150, 150, 10, "Shock de impuestos dT", grupo="choques", unidad="u.m.",
                  definicion="cambio de los impuestos; desplaza la IS en −c1·k·dT"),
        Parametro("dI0", _P0["dI0"], -100, 100, 10, "Shock de inversión autónoma dI0",
                  grupo="choques", unidad="u.m.",
                  definicion="cambio de la inversión autónoma; desplaza la IS en k·dI0"),
        Parametro("G", _P0["G"], 0, 500, 10, "Gasto público base G", grupo="política fiscal", unidad="u.m.",
                  definicion="compras del gobierno de bienes y servicios"),
        Parametro("T", _P0["T"], 0, 400, 10, "Impuestos base T", grupo="política fiscal", unidad="u.m.",
                  definicion="impuestos de suma fija netos de transferencias; reducen la renta disponible"),
        Parametro("c1", _P0["c1"], 0.1, 0.9, 0.05, "Propensión a consumir c1", grupo="mercado de bienes",
                  definicion="fracción de cada unidad adicional de renta disponible que se consume"),
        Parametro("b", _P0["b"], 5, 50, 1, "Sensibilidad de I a r (b)",
                  grupo="mercado de bienes", unidad="u.m. por pp",
                  definicion="inversión que se descarta por cada punto más de tasa de interés"),
        Parametro("c0", _P0["c0"], 0, 300, 10, "Consumo autónomo c0", grupo="mercado de bienes", unidad="u.m.",
                  definicion="consumo que no depende del ingreso corriente"),
        Parametro("I0", _P0["I0"], 0, 400, 10, "Inversión autónoma I0", grupo="mercado de bienes", unidad="u.m.",
                  definicion="inversión que no depende de la tasa de interés (expectativas)"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Qué combinaciones de producto y tasa de interés equilibran el "
                  "mercado de bienes — y qué las desplaza?"),
        contexto=("'IS' viene de inversión y ahorro (investment, saving): sobre la curva, la "
                  "inversión iguala al ahorro. Es la mitad 'real' del modelo de Hicks (1937): "
                  "en vez de UN equilibrio del mercado de bienes, TODOS los posibles, uno "
                  "por cada tasa de interés."),
        autores=("Hicks (1937), 'Mr. Keynes and the Classics' (Mankiw, Calibre 1052, p. 435); "
                 "ampliado por Hansen (Blanchard y otros, 1093, cap. 5)."),
        supuestos=[
            "Los mismos de m06 (la IS es m06 barrido sobre r).",
            "Cada punto es un equilibrio de FLUJO del período: no hay dinámica sobre la curva.",
            "G, T, I0, c0, c1, b constantes a lo largo de la curva: cambiarlos DESPLAZA la curva, no mueve sobre ella.",
        ],
        ecuaciones=[
            Ecuacion("r_{IS}(Y) = \\frac{c_0 - c_1 T + I_0 + G - (1-c_1)Y}{b}", "curva IS",
                     "despeje de DA=Y para r: qué tasa haría de cada Y un equilibrio de bienes.",
                     fuente=Fuente(182, "507", 528, "Como en equilibrio son iguales, podemos obtener una",
                                   "(19.8)"), numero="(19.8)",
                     relacion="algebra",
                     pasos="de (19.8) con I(r) = I0 − br (Mankiw, 1052, p. 498), despejada la tasa",
                     notacion="C̄ → c0; c → c1"),
            Ecuacion("\\frac{dr}{dY}\\Big|_{IS} = -\\frac{1-c_1}{b}", "pendiente",
                     "empinada si la inversión responde poco a r (b chico) o si el multiplicador es débil (c1 baja); "
                     "plana en el caso contrario — de esa pendiente dependerá la eficacia relativa de las políticas "
                     "(m10-m12).",
                     fuente=Fuente(182, "508", 529, "El signo se obtiene de asumir que c < 1",
                                   "dr/dY = (1 − c)/I′ < 0"), numero="(19.9)",
                     relacion="literal",
                     notacion="I′ = −b; c → c1"),
            Ecuacion("\\Delta Y\\big|_{r} = k\\,dG - c_1 k\\,dT + k\\,dI_0", "desplazamientos",
                     "a tasa constante, la IS se corre según el multiplicador del nivel 1; los impuestos mueven "
                     "menos que el gasto porque solo la fracción c1 se gastaba.",
                     fuente=Fuente(182, "507", 528, "Como en equilibrio son iguales, podemos obtener una",
                                   "(19.8)"), numero="(19.8)",
                     relacion="algebra",
                     pasos="diferencial de (19.8) con I(r) = I0 − br y dr = 0: (1 − c1)dY = dG − c1dT + dI0; son los "
                           "multiplicadores 1/(1 − c) y −c/(1 − c) de las pp. 502 y 504",
                     notacion="C̄ → c0; c → c1; k = 1/(1 − c1)"),
        ],
        intuicion=("Distinguir MOVERSE SOBRE la curva (cambia r, el mercado de bienes "
                   "re-equilibra vía inversión y multiplicador) de DESPLAZAR la curva "
                   "(cambia el gasto autónomo a cada tasa). Todo el análisis fiscal de "
                   "IS-LM es geometría de desplazamientos de IS; la política monetaria "
                   "nunca toca esta curva — trabaja sobre la LM (m09)."),
        equilibrio=("La IS sola NO determina nada: es un lugar geométrico con una "
                    "incógnita de más (r). Cerrar el sistema exige la otra mitad — el "
                    "mercado de dinero."),
        limitaciones=[
            "Sin la LM queda indeterminada: es una herramienta intermedia, no un modelo completo.",
            "Hereda las limitaciones de m06 (linealidad, sin expectativas, precios fijos).",
            "El desplazamiento fiscal supone que el gasto no altera c1 ni I0 (sin efectos de confianza ni ricardianos, m67).",
        ],
        evolucion=("m08-m09 construyen la curva gemela del dinero (LM) y m10 las cruza. "
                   "La versión moderna reemplaza LM por una regla de política del banco "
                   "central (IS-MP, m51) — pero la IS sobrevive casi intacta hasta el "
                   "modelo nuevo keynesiano (m54, en versión dinámica con expectativas)."),
        variables=[
            ("Y, r", "producto y tasa de interés — a lo largo de la curva (una sola ecuación)"),
            ("G, T, I0 y sus choques", "exógenas: fijan la posición de la IS"),
            ("c1, b", "parámetros: fijan su pendiente"),
        ],
        derivacion=[
            "Y = c_0 + c_1(Y - T) + I_0 - b\\,r + G",
            "b\\,r = c_0 - c_1 T + I_0 + G - (1-c_1)\\,Y",
            "r_{IS}(Y) = \\frac{c_0 - c_1 T + I_0 + G - (1-c_1)\\,Y}{b}",
            "\\frac{dr}{dY} = -\\frac{1-c_1}{b}, \\quad \\Delta Y|_r = \\frac{dG - c_1\\,dT + dI_0}{1-c_1}",
        ],
        fuentes=[Fuente(1052, "447", 448, "Cada punto de la curva IS representa el equilibrio del mercado de bienes",
                        "qué es la IS y por qué depende de r"),
                 Fuente(1052, "498", 499, "reducción de los impuestos de 100 euros o un aumento del gasto público de",
                        "el desplazamiento por impuestos frente al de gasto en la versión lineal"),
                 Fuente(182, "508", 529, "cambios en estas variables significan desplazamientos de la curva IS",
                        "qué desplaza la IS")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "449", 450, "Un aumento de las compras del Estado desplaza la curva IS",
                                       "el panel b): la IS y la IS desplazada"),
                                "Figura 11.8",
                                ejes="renta Y en abscisas; tipo de interés r en ordenadas",
                                como="Las dos IS del panel b), antes y después del choque, con r ≥ 0.")],
    ),
    escenarios=[
        Escenario("expansion_fiscal", "shock de gasto dG = +100",
                  {"dG": 100.0, "dT": 0.0, "dI0": 0.0},
                  "la IS se corre 250 a la derecha (k·dG): a CUALQUIER tasa, el mercado "
                  "de bienes ahora equilibra con más producto.",
                  cadena=["↑dG", "más gasto autónomo a CADA tasa", "IS → derecha en k·dG",
                          "el punto final lo decidirá la LM (m10)"],
                  fuente=Fuente(746, "259", 287, "Así, el esquema IS se desplaza 200 a la derecha",
                                "la IS se corre αG veces el gasto")),
        Escenario("alza_de_impuestos", "shock impositivo dT = +100 (sin tocar G)",
                  {"dG": 0.0, "dT": 100.0, "dI0": 0.0},
                  "la IS se corre 150 a la IZQUIERDA (−c1·k·dT): menos que un recorte de "
                  "gasto igual — base del multiplicador del presupuesto equilibrado.",
                  cadena=["↑dT", "↓ renta disponible", "solo c1 de cada sol se gastaba",
                          "IS → izquierda en c1·k·dT"],
                  fuente=Fuente(182, "508", 529, "T provoca una contracción de la IS, donde el desplazamiento de la misma depende",
                                "un alza de impuestos contrae la IS según su multiplicador")),
        Escenario("pesimismo_inversion", "colapso del ánimo inversor dI0 = −50",
                  {"dG": 0.0, "dT": 0.0, "dI0": -50.0},
                  "un shock privado desplaza la IS exactamente como uno fiscal del mismo "
                  "monto: la demanda agregada no distingue de quién viene el gasto.",
                  cadena=["↓I0", "menos gasto autónomo a cada tasa",
                          "IS → izquierda en k·dI0", "shock privado ≡ shock fiscal"],
                  fuente=Fuente(746, "226", 254, "Los cambios del gasto autónomo en inversión",
                                "la inversión autónoma es parte del gasto autónomo A que ubica la IS")),
    ],
    verificaciones=[
        Verificacion("desplazamiento por dG = k·dG", _v_desplazamiento_g),
        Verificacion("desplazamiento por dT = −c1·k·dT", _v_desplazamiento_t),
        Verificacion("pendiente = −(1−c1)/b < 0", _v_pendiente),
        Verificacion("todo punto de la IS equilibra el mercado de bienes", _v_es_equilibrio),
    ],
    notas="La IS es un lugar geométrico, no un equilibrio: falta el mercado de dinero (m08-m09).",
)

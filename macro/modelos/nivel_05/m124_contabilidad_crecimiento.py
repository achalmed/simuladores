"""simuladores/macro/modelos/nivel_05/m124_contabilidad_crecimiento.py — contabilidad del crecimiento: el residuo de Solow (nivel 5).

El crecimiento del producto se reparte entre lo que aportan el capital, el trabajo y lo que queda sin explicar:
  ĝ = g_Y − α·g_K − (1 − α)·g_L          (10.6)   el residuo de Solow o crecimiento de la productividad total (PTF)
  ĝ = g_y − α·g_k                         (10.7)   lo mismo por trabajador
  ĝ = α·g_R + (1 − α)·g_w                 (10.12)  el cálculo dual, con los precios de los factores
La base es Estados Unidos, 1947-73, y los escenarios son otras filas de la tabla 10.1 de Barro y Sala-i-Martin (el Perú de
1940 a 1990, Japón, Singapur, la desaceleración de la productividad). Los crecimientos de K y L de cada fila se deducen de
su contribución impresa y de α, con dos decimales: por eso el residuo puede diferir de la tabla en una o dos centésimas.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _cuentas(p):
    """(aporte del capital, aporte del trabajo, residuo), en puntos porcentuales al año."""
    ck, cl = p["alpha"] * p["gK"], (1 - p["alpha"]) * p["gL"]
    return ck, cl, p["gY"] - ck - cl


def _resultados(p):
    ck, cl, g = _cuentas(p)
    gy, gk = p["gY"] - p["gL"], p["gK"] - p["gL"]
    return {"aporte del capital (pp)": ck, "aporte del trabajo (pp)": cl, "residuo de Solow, PTF (pp)": g,
            "parte del crecimiento que explica el capital (%)": 100 * ck / p["gY"],
            "parte que explica el trabajo (%)": 100 * cl / p["gY"], "parte que explica la PTF (%)": 100 * g / p["gY"],
            "crecimiento del producto por trabajador (pp)": gy,
            "aporte del capital por trabajador (pp)": p["alpha"] * gk}


def _curvas(p):
    ck, cl, g = _cuentas(p)
    return {"barras": (["capital", "trabajo", "PTF (residuo)", "PBI"], [ck, cl, g, p["gY"]],
                       [config.AZUL2, config.VERDE, config.ROJO, config.DORADO]),
            "anotacion": (f"$\\hat g = {p['gY']:.2f} - {ck:.2f} - {cl:.2f} = {g:.2f}$ pp\n"
                          f"capital {100 * ck / p['gY']:.0f} %, trabajo {100 * cl / p['gY']:.0f} %, "
                          f"PTF {100 * g / p['gY']:.0f} % del crecimiento")}


def _ecuaciones_calibradas(p):
    ck, cl, g = _cuentas(p)
    a = p["alpha"]
    return [f"$\\hat g = {p['gY']:.2f} - {a:.2f} \\cdot {p['gK']:.2f} - {1 - a:.2f} \\cdot {p['gL']:.2f} = {g:.2f}$",
            f"capital: ${a:.2f} \\cdot {p['gK']:.2f} = {ck:.2f}$ pp;  trabajo: ${1 - a:.2f} \\cdot {p['gL']:.2f} = {cl:.2f}$ pp",
            f"por trabajador: $\\hat g = {p['gY'] - p['gL']:.2f} - {a:.2f} \\cdot {p['gK'] - p['gL']:.2f} = {g:.2f}$"]


_P0 = {"gY": 4.02, "gK": 4.28, "gL": 1.58, "alpha": 0.40}

# Tabla 10.1 de Barro y Sala-i-Martin (pp. 439-440): α, crecimiento del PBI, contribución del capital, del trabajo, PTF y su parte (%).
# El panel B (OCDE, 1960-95) no entra: sus filas no suman (véase docs/erratas.md).
_T101 = {"Canadá 1947-73": (.44, .0517, .0254, .0088, .0175, 34), "Francia 1950-73": (.40, .0542, .0225, .0021, .0296, 54),
         "Alemania 1952-73": (.39, .0661, .0269, .0018, .0374, 56), "Italia 1952-73": (.39, .0527, .0180, .0011, .0337, 64),
         "Japón 1952-73": (.39, .0951, .0328, .0221, .0402, 42), "Países Bajos 1951-73": (.45, .0536, .0247, .0042, .0248, 46),
         "Reino Unido 1955-73": (.38, .0373, .0176, .0003, .0193, 52), "Estados Unidos 1947-73": (.40, .0402, .0171, .0095, .0135, 34),
         "Argentina 1940-90": (.54, .0279, .0128, .0097, .0054, 19), "Brasil 1940-90": (.45, .0558, .0294, .0150, .0114, 20),
         "Chile 1940-90": (.52, .0362, .0120, .0103, .0138, 38), "Colombia 1940-90": (.63, .0454, .0219, .0152, .0084, 19),
         "México 1940-90": (.69, .0522, .0259, .0150, .0113, 22), "Perú 1940-90": (.66, .0323, .0252, .0134, -.0062, -19),
         "Venezuela 1940-90": (.55, .0443, .0254, .0179, .0011, 2), "Hong Kong 1966-91": (.37, .073, .030, .020, .023, 32),
         "Singapur 1966-90": (.49, .087, .056, .029, .002, 2), "Corea del Sur 1966-90": (.30, .103, .041, .045, .017, 16),
         "Taiwán 1966-90": (.26, .094, .032, .036, .026, 28)}


def _v_tabla():
    """Con α y los crecimientos de K y L que implica cada fila, el modelo da la PTF impresa y su parte del crecimiento."""
    peor, peor_pct, pais = 0.0, 0.0, ""
    for nombre, (a, gy, ck, cl, ptf, pct) in _T101.items():
        r = MODELO.calcular(gY=100 * gy, gK=100 * ck / a, gL=100 * cl / (1 - a), alpha=a)
        e = abs(r["residuo de Solow, PTF (pp)"] - 100 * ptf)
        if e > peor:
            peor, pais = e, nombre
        peor_pct = max(peor_pct, abs(r["parte que explica la PTF (%)"] - pct))
    return peor < 0.0151 and peor_pct < 1.0, (f"19 filas (paneles A, C y D): diferencia máxima de {peor:.3f} pp ({pais}) y de "
                                              f"{peor_pct:.2f} puntos en la parte de la PTF, el redondeo de la tabla")


def _economia(semilla=124, T=40, a=0.35):
    """Una economía Cobb-Douglas con tecnología conocida: (Y, K, L, T) año a año, con crecimientos que cambian."""
    rng = np.random.default_rng(semilla)
    tec = np.exp(np.cumsum(rng.normal(0.012, 0.01, T)))
    K = 100 * np.exp(np.cumsum(rng.normal(0.045, 0.015, T)))
    L = 50 * np.exp(np.cumsum(rng.normal(0.02, 0.008, T)))
    return tec * K ** a * L ** (1 - a), K, L, tec, a


def _medio(x):
    """Crecimiento medio anual en porcentaje, por diferencias de logaritmos (10.8)."""
    return 100 * float(np.mean(np.diff(np.log(x))))


def _v_recupera():
    """En una economía simulada con tecnología conocida, el residuo del modelo es el crecimiento de esa tecnología."""
    Y, K, L, tec, a = _economia()
    g = MODELO.calcular(gY=_medio(Y), gK=_medio(K), gL=_medio(L), alpha=a)["residuo de Solow, PTF (pp)"]
    return abs(g - _medio(tec)) < 1e-10, f"residuo {g:.4f} pp = crecimiento de la tecnología {_medio(tec):.4f} pp (40 años simulados)"


def _v_dual():
    """Primal = dual (10.12): con R = αY/K y w = (1 − α)Y/L, los precios de los factores dan el mismo residuo."""
    Y, K, L, _tec, a = _economia(semilla=125)
    primal = MODELO.calcular(gY=_medio(Y), gK=_medio(K), gL=_medio(L), alpha=a)["residuo de Solow, PTF (pp)"]
    dual = a * _medio(a * Y / K) + (1 - a) * _medio((1 - a) * Y / L)
    return abs(primal - dual) < 1e-10, f"primal {primal:.4f} pp = dual {dual:.4f} pp"


def _v_por_trabajador():
    """La forma por trabajador (10.7), calculada con las series y = Y/L y k = K/L, da el mismo residuo que (10.6)."""
    Y, K, L, _tec, a = _economia(semilla=126)
    r = MODELO.calcular(gY=_medio(Y), gK=_medio(K), gL=_medio(L), alpha=a)
    aparte = _medio(Y / L) - a * _medio(K / L)
    ok = (abs(r["residuo de Solow, PTF (pp)"] - aparte) < 1e-10
          and abs(r["crecimiento del producto por trabajador (pp)"] - r["aporte del capital por trabajador (pp)"] - aparte) < 1e-10)
    return ok, f"g_y − α·g_k = {aparte:.4f} pp, igual que el residuo agregado"


def _v_suma():
    """Los tres aportes suman el crecimiento del PBI y sus partes, 100 %, en 300 combinaciones del rango."""
    rng, peor = np.random.default_rng(127), 0.0
    for _ in range(300):
        p = {"gY": rng.uniform(0.5, 11), "gK": rng.uniform(0, 14), "gL": rng.uniform(0, 7), "alpha": rng.uniform(0.2, 0.7)}
        r = _resultados(p)
        peor = max(peor, abs(r["aporte del capital (pp)"] + r["aporte del trabajo (pp)"] + r["residuo de Solow, PTF (pp)"] - p["gY"]),
                   abs(r["parte del crecimiento que explica el capital (%)"] + r["parte que explica el trabajo (%)"]
                       + r["parte que explica la PTF (%)"] - 100))
    return peor < 1e-10, f"error máximo {peor:.1e}"


_BS, _AC = 150, 1523

MODELO = Modelo(
    id="m124", nivel=5, nombre="Contabilidad del crecimiento: capital, trabajo y el residuo de Solow",
    xlabel="Fuente del crecimiento", ylabel="Puntos porcentuales al año",
    parametros=[
        Parametro("gY", _P0["gY"], 0.5, 11, 0.01, "Crecimiento del PBI", grupo="producto", unidad="% anual",
                  definicion="tasa media anual de crecimiento del PBI real en el periodo"),
        Parametro("gK", _P0["gK"], 0, 14, 0.01, "Crecimiento del capital", grupo="factores", unidad="% anual",
                  definicion="tasa media anual de crecimiento del insumo de capital, ajustado por calidad"),
        Parametro("gL", _P0["gL"], 0, 7, 0.01, "Crecimiento del trabajo", grupo="factores", unidad="% anual",
                  definicion="tasa media anual de crecimiento del insumo de trabajo (horas y calidad)"),
        Parametro("alpha", _P0["alpha"], 0.2, 0.7, 0.01, "Participación del capital α", grupo="factores", unidad="fracción",
                  definicion="parte del ingreso que remunera al capital; el trabajo recibe 1 − α"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto del crecimiento de un país viene de acumular capital y trabajo, y cuánto de producir más con lo mismo?",
        contexto="Solow (1957) mostró que el crecimiento de los insumos explicaba solo una parte del crecimiento de Estados "
                 "Unidos; al resto, medido por diferencia, se le llamó residuo. Kendrick, Denison y Jorgenson y Griliches "
                 "afinaron la medición de los insumos, y Young (1995) la usó para discutir el «milagro» del este asiático.",
        autores="Solow (1957); Kendrick (1961); Denison (1962); Jorgenson y Griliches (1967); Young (1995); Hsieh (2002) para el dual.",
        supuestos=["Función de producción agregada con rendimientos constantes a escala en capital y trabajo.",
                   "Los factores reciben su producto marginal: sus participaciones en el ingreso miden sus elasticidades.",
                   "Todo el ingreso va al capital o al trabajo: las participaciones suman uno.",
                   "Los insumos están bien medidos, con su calidad; lo que no se mida cae en el residuo."],
        variables=[("ĝ, aportes del capital y del trabajo", "el residuo y lo que explica cada factor — endógenas"),
                   ("g_Y, g_K, g_L, α", "crecimiento observado del producto y de los insumos, y participación del capital — exógenas")],
        ecuaciones=[
            Ecuacion("\\hat g = g_Y - s_K\\,g_K - s_L\\,g_L", "residuo de Solow",
                     "al crecimiento del producto se le resta el de cada insumo, ponderado por su participación en el ingreso",
                     Fuente(_BS, "434", 453, "Using this notation, the estimation of the rate of technological progress can be rewritten as"),
                     "(10.5)", relacion="literal", notacion="Ẏ/Y → g_Y; K̇/K → g_K; L̇/L → g_L"),
            Ecuacion("\\hat g = g_Y - \\alpha\\,g_K - (1-\\alpha)\\,g_L", "con participaciones que suman uno",
                     "si todo el ingreso es de capital o de trabajo, basta la participación del capital",
                     Fuente(_BS, "435", 454, "the computation of the residual simplifies to"), "(10.6)", relacion="literal",
                     notacion="s_K → α, como en la tabla 10.1"),
            Ecuacion("\\hat g = g_y - \\alpha\\,g_k", "por trabajador",
                     "el producto por trabajador crece por más capital por trabajador o por productividad",
                     Fuente(_BS, "435", 454, "can also be rewritten in per capita terms as"), "(10.7)", relacion="literal",
                     notacion="ẏ/y → g_y; k̇/k → g_k; s_K → α"),
            Ecuacion("\\hat g = s_K\\,g_R + s_L\\,g_w", "cálculo dual",
                     "el mismo residuo se obtiene del crecimiento de la renta del capital y del salario",
                     Fuente(_BS, "442", 461, "then the estimated TFP growth rate is given by"), "(10.12)", relacion="literal",
                     notacion="Ṙ/R → g_R; ẇ/w → g_w"),
        ],
        derivacion=["Y = F(T, K, L)",
                    "g_Y = g + \\frac{F_K K}{Y}\\,g_K + \\frac{F_L L}{Y}\\,g_L",
                    "F_K = R, \\; F_L = w \\;\\Rightarrow\\; \\frac{F_K K}{Y} = s_K, \\quad \\frac{F_L L}{Y} = s_L",
                    "\\hat g = g_Y - s_K\\,g_K - s_L\\,g_L",
                    "s_K + s_L = 1 \\;\\Rightarrow\\; \\hat g = (g_Y - g_L) - \\alpha\\,(g_K - g_L) = g_y - \\alpha\\,g_k"],
        intuicion="Si el capital crece 4 % y le corresponde el 40 % del ingreso, explica 1,6 puntos del crecimiento. Hecha "
                  "la misma cuenta con el trabajo, lo que falta para llegar al crecimiento observado no viene de usar más "
                  "insumos: es producir más con los mismos. No se mide; se obtiene por diferencia.",
        equilibrio="No hay equilibrio: es una identidad contable sobre datos observados. El residuo es exacto como resta "
                   "y es una estimación como medida del progreso técnico.",
        limitaciones=["Es una descomposición, no una explicación: no dice por qué creció cada insumo ni la productividad.",
                      "Si los precios de los factores no igualan sus productos marginales, el residuo se desvía del progreso técnico.",
                      "Todo error de medida de los insumos (calidad, utilización del capital) cae en el residuo.",
                      "Un residuo negativo, como el del Perú, no es olvido de técnicas: recoge pérdidas de eficiencia y errores de medida.",
                      "Los crecimientos de K y L de cada escenario se deducen de la tabla con dos decimales; no son las series originales."],
        evolucion="El residuo es la x del Solow con progreso técnico (m29), que lo toma como dado; el capital humano (m33) "
                  "le quita una parte y las ideas (m116) lo explican. La economía dual de Lewis (m122) añade el traslado "
                  "de trabajo entre sectores, que esta cuenta agregada no separa.",
        fuentes=[Fuente(_BS, "434", 453, "is often described as an estimate of total factor productivity (TFP) growth",
                        "el residuo como crecimiento de la PTF"),
                 Fuente(_BS, "439", 458, "Growth Accounting for a Sample of Countries",
                        "la tabla 10.1, de la que salen la base y los escenarios"),
                 Fuente(_AC, "88", 100, "This is the fundamental growth accounting equation",
                        "la misma ecuación, (3.2) de Acemoglu")],
        graficos=[FuenteGrafica("deriva", Fuente(_BS, "435", 454, "the computation of the residual simplifies to",
                                                 "los tres sumandos de (10.6)"),
                                "(10.6)", "los tres sumandos de la ecuación y el crecimiento del PBI, en puntos porcentuales",
                                "una barra por sumando: α·g_K, (1 − α)·g_L y el residuo, y la del PBI, que es su suma; son las "
                                "columnas 2, 3, 4 y 1 de la tabla 10.1. Las obras consultadas dan la descomposición en tablas, no en figuras",
                                busqueda=[150, 1434, 1523, 378])],
    ),
    escenarios=[
        Escenario("peru", "Perú, 1940-90", {"gY": 3.23, "gK": 3.82, "gL": 3.94, "alpha": 0.66},
                  "Capital y trabajo crecieron más que el producto una vez ponderados: sus aportes suman más que el "
                  "crecimiento observado y el residuo es negativo, cerca de −0,6 puntos al año. Se produjo cada vez menos "
                  "con los mismos insumos.",
                  cadena=["g_K y g_L cerca de 3,9 %", "aportes: 2,52 + 1,34 = 3,86 pp", "el PBI creció 3,23 %", "residuo ≈ −0,6 pp",
                          "↓ eficiencia con que se usan los insumos"],
                  fuente=Fuente(_BS, "441", 460, "ranged between −0.6 percent per year for Peru to 1.4 percent")),
        Escenario("singapur", "Singapur, 1966-90", {"gY": 8.7, "gK": 11.43, "gL": 5.69, "alpha": 0.49},
                  "El PBI creció 8,7 % al año y casi todo se explica por acumulación: el capital aporta dos tercios y el "
                  "trabajo un tercio. El residuo es apenas 0,2 puntos.",
                  cadena=["↑↑ g_K y g_L", "aportes: 5,6 + 2,9 pp", "casi igualan al crecimiento del PBI", "residuo ≈ 0,2 pp",
                          "crecimiento por acumulación"],
                  fuente=Fuente(_BS, "441", 460, "the growth performance of these countries could be explained easily")),
        Escenario("japon", "Japón, 1952-73", {"gY": 9.51, "gK": 8.41, "gL": 3.62, "alpha": 0.39},
                  "Creció tanto como los países del este asiático, pero con un residuo de 4 puntos al año: la productividad "
                  "explica más de dos quintos del crecimiento.",
                  cadena=["g_Y = 9,5 %", "aportes: 3,28 + 2,21 pp", "quedan 4 pp sin explicar por insumos", "↑ PTF",
                          "42 % del crecimiento"],
                  fuente=Fuente(_BS, "438", 457, "ranging from 1.4 percent for the United States to 4.0 percent for Japan")),
        Escenario("desaceleracion", "Estados Unidos, 1960-95", {"gY": 3.18, "gK": 3.0, "gL": 2.08, "alpha": 0.39},
                  "Frente a 1947-73, el residuo cae de 1,4 a menos de 0,8 puntos: es la desaceleración de la productividad. "
                  "El trabajo aporta más que antes y el capital, menos.",
                  cadena=["↓ g_Y de 4,0 a 3,2 %", "↑ aporte del trabajo", "↓ aporte del capital", "↓ residuo", "desaceleración de la productividad"],
                  fuente=Fuente(_BS, "438", 457, "reduction in the worldwide growth rate of productivity is known as the")),
    ],
    verificaciones=[
        Verificacion("las 19 filas de los paneles A, C y D de la tabla 10.1", _v_tabla),
        Verificacion("economía simulada: el residuo recupera el crecimiento de la tecnología", _v_recupera),
        Verificacion("primal = dual (10.12)", _v_dual),
        Verificacion("forma por trabajador (10.7) = forma agregada (10.6)", _v_por_trabajador),
        Verificacion("los aportes suman el crecimiento y sus partes, 100 %", _v_suma),
    ],
)

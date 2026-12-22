"""simuladores/micro/modelos/nivel_04/u52_concentracion.py — medir la concentración de un mercado (sección IV).

Las cuotas s_1 ≥ s_2 ≥ … ≥ s_N de un mercado se resumen en un número:
  CR_m = s_1 + … + s_m                 razón de concentración de las m mayores (CR4, CR8)
  HHI = Σ s_i²                          índice de Herfindahl-Hirschman (por 10 000 en la convención de Estados Unidos)
  1/HHI                                 número equivalente de empresas iguales
  Σ s_i·L_i = HHI/ε                     en Cournot, el Lerner medio de la industria sale de la concentración y la elasticidad
Los tamaños siguen una progresión geométrica de razón r (la de las industrias I1, I2 e I4 de la tabla 6.5 de Lipczynski,
Wilson y Goddard) y la empresa mayor puede pesar `m` veces más. Reúne la fusión (la cuota de la fusionada es la suma de
las dos, y el HHI sube 2·s_a·s_b), la entrada y la empresa dominante como escenarios.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _indices(s, eps=1.0):
    """Las medidas de una lista de cuotas (cualquier orden; suman 1)."""
    s = np.sort(np.asarray(s, float))[::-1]
    hhi = float(np.sum(s ** 2))
    return {"s": s, "HHI": hhi, "CR4": float(np.sum(s[:4])), "CR8": float(np.sum(s[:8])), "equivalente": 1 / hhi,
            "Lerner": hhi / eps, "Lerner mayor": float(s[0]) / eps}


def _cuotas(p):
    """(cuotas sin fusión, cuotas con la fusión, puesto fusionado): mayor a menor."""
    N = int(round(p["N"]))
    z = p["r"] ** np.arange(N)
    z[0] *= p["m"]
    antes = np.sort(z / z.sum())[::-1]
    k = min(int(round(p["k"])), N - 1)
    if k < 1:
        return antes, antes, 0
    despues = np.delete(antes, k)                         # la del puesto k absorbe a la del k + 1
    despues[k - 1] = antes[k - 1] + antes[k]
    return antes, np.sort(despues)[::-1], k


def _resultados(p):
    antes, despues, _k = _cuotas(p)
    a, d = _indices(antes, p["eps"]), _indices(despues, p["eps"])
    return {"HHI (0 a 10 000)": 10000 * d["HHI"], "aumento del HHI por la fusión": 10000 * (d["HHI"] - a["HHI"]),
            "CR4 (%)": 100 * d["CR4"], "CR8 (%)": 100 * d["CR8"],
            "número equivalente de empresas (1/HHI)": d["equivalente"], "número de empresas": float(len(despues)),
            "cuota de la empresa mayor (%)": 100 * float(d["s"][0]),
            "índice de Lerner de la industria (HHI/ε)": d["Lerner"],
            "índice de Lerner de la empresa mayor": d["Lerner mayor"]}


def _acumulada(s):
    return np.arange(len(s) + 1), 100 * np.concatenate([[0.0], np.cumsum(s)])


def _curvas(p):
    antes, despues, k = _cuotas(p)
    d = _indices(despues, p["eps"])
    n = len(despues)
    x, y = _acumulada(despues)
    lineas = {"cuota acumulada": (x, y, config.AZUL2),
              "empresas iguales": (np.array([0.0, n]), np.array([0.0, 100.0]), config.GRIS)}
    if k:
        xa, ya = _acumulada(antes)
        lineas["sin la fusión"] = (xa, ya, config.ROJO)
    puntos = [(m, 100 * d[f"CR{m}"], f"$CR_{m}$") for m in (4, 8) if n > m]
    return {"lineas": lineas, "puntos": puntos,
            "anotacion": (f"$HHI = {10000 * d['HHI']:.0f}$,  $1/HHI = {d['equivalente']:.2f}$ empresas iguales\n"
                          f"$CR_4 = {100 * d['CR4']:.1f}\\%$,  $CR_8 = {100 * d['CR8']:.1f}\\%$\n"
                          f"Lerner de la industria $= HHI/\\varepsilon = {d['Lerner']:.3f}$")}


def _ecuaciones_calibradas(p):
    antes, despues, k = _cuotas(p)
    a, d = _indices(antes, p["eps"]), _indices(despues, p["eps"])
    suma = " + ".join(f"{100 * v:.1f}" for v in d["s"][:4])
    lineas = [f"$HHI = \\sum s_i^2 = {d['HHI']:.4f}$  (por 10 000: ${10000 * d['HHI']:.0f}$)",
              f"$CR_4 = {suma} = {100 * d['CR4']:.1f}\\%$",
              f"$1/HHI = {d['equivalente']:.2f}$ empresas iguales, de {len(despues)} que hay",
              f"$\\sum s_i L_i = HHI/\\varepsilon = {d['HHI']:.4f}/{p['eps']:.1f} = {d['Lerner']:.3f}$"]
    if k:
        lineas[2] = (f"$\\Delta HHI = 2 \\cdot {antes[k - 1]:.3f} \\cdot {antes[k]:.3f} = "
                     f"{d['HHI'] - a['HHI']:.4f}$  (por 10 000: ${10000 * (d['HHI'] - a['HHI']):.0f}$)")
    return lineas


_P0 = {"N": 9.0, "r": 0.67, "m": 1.0, "eps": 2.0, "k": 0.0}

# Tabla 6.5 de Lipczynski, Wilson y Goddard (p. 215): ventas de seis industrias hipotéticas; y sus medidas en la tabla 6.6 (p. 216).
_T65 = {"I1": [5066, 3376, 2250, 1500, 1000, 666, 444, 296, 198], "I2": [1644] * 9, "I3": [2466] * 6,
        "I4": [7412, 3706, 1854, 926, 464, 232, 116, 58, 28], "I5": [3564, 3564, 3564, 1500, 1000, 666, 444, 296, 198],
        "I6": [5066, 3376, 2250, 1500, 1000, 666, 938]}
_T66 = {"I1": (.8240, .2108, 4.74), "I2": (.4444, .1111, 9.00), "I3": (.6667, .1667, 6.00), "I4": (.9393, .3346, 2.99),
        "I5": (.8240, .1924, 5.20), "I6": (.8240, .2133, 4.69)}                       # CR4, HH, 1/HH


def _v_tabla():
    """Las seis industrias de la tabla 6.5 dan las medidas impresas en la tabla 6.6 (cuatro decimales; dos en 1/HH)."""
    peor, peor_n = 0.0, 0.0
    for nombre, ventas in _T65.items():
        i = _indices(np.array(ventas) / sum(ventas))
        cr4, hh, neq = _T66[nombre]
        peor = max(peor, abs(i["CR4"] - cr4), abs(i["HHI"] - hh))
        peor_n = max(peor_n, abs(i["equivalente"] - neq))
    return peor < 6e-5 and peor_n < 6e-3, (f"I1 a I6: CR4 y HH con error máximo {peor:.1e}; 1/HH, {peor_n:.1e} "
                                           "(el redondeo de la tabla)")


def _v_ejemplos():
    """Los ejemplos de Church y Ware: cinco iguales; 50, 10, 10, 10, 10, 10; y la fusión de dos de cinco iguales."""
    cinco = MODELO.calcular(N=5.0, r=1.0)
    seis = MODELO.calcular(N=6.0, r=1.0, m=5.0)
    fusion = MODELO.calcular(N=5.0, r=1.0, k=1.0)
    ok = (abs(cinco["CR4 (%)"] - 80) < 1e-9 and abs(cinco["HHI (0 a 10 000)"] - 2000) < 1e-9
          and abs(seis["CR4 (%)"] - 80) < 1e-9 and abs(seis["HHI (0 a 10 000)"] - 3000) < 1e-9
          and abs(fusion["HHI (0 a 10 000)"] - 2800) < 1e-9 and abs(fusion["aumento del HHI por la fusión"] - 800) < 1e-9)
    return ok, (f"cinco iguales: CR4 {cinco['CR4 (%)']:.0f} %, HHI {cinco['HHI (0 a 10 000)']:.0f}; con una dominante: "
                f"CR4 {seis['CR4 (%)']:.0f} %, HHI {seis['HHI (0 a 10 000)']:.0f}; fusión: {fusion['HHI (0 a 10 000)']:.0f} "
                f"(+{fusion['aumento del HHI por la fusión']:.0f})")


def _v_varianza():
    """HHI = 1/N + N·σ² (12.10), con la varianza calculada aparte, en 200 mercados al azar del rango."""
    rng, peor = np.random.default_rng(52), 0.0
    for _ in range(200):
        p = dict(_P0, N=float(rng.integers(2, 16)), r=rng.uniform(0.3, 1.0), m=rng.uniform(1, 10))
        s = _cuotas(p)[0]
        peor = max(peor, abs(_indices(s)["HHI"] - (1 / len(s) + len(s) * float(np.var(s)))))
    return peor < 1e-12, f"error máximo {peor:.1e} en 200 mercados"


def _v_fusion():
    """El aumento del HHI es 2·s_a·s_b, y ninguna fusión baja el HHI ni CR4 (200 mercados al azar)."""
    rng, peor, baja = np.random.default_rng(53), 0.0, 0
    for _ in range(200):
        p = dict(_P0, N=float(rng.integers(2, 16)), r=rng.uniform(0.3, 1.0), m=rng.uniform(1, 10))
        p["k"] = float(rng.integers(1, int(p["N"])))
        antes, despues, k = _cuotas(p)
        a, d = _indices(antes), _indices(despues)
        peor = max(peor, abs(d["HHI"] - a["HHI"] - 2 * antes[k - 1] * antes[k]))
        baja += d["HHI"] <= a["HHI"] or d["CR4"] < a["CR4"] - 1e-12
    return peor < 1e-12 and baja == 0, f"ΔHHI = 2·s_a·s_b con error máximo {peor:.1e}; el HHI sube en las 200 fusiones"


def _v_cournot():
    """Un Cournot de cuatro empresas con costos distintos, resuelto iterando mejores respuestas: márgenes y cuotas medidos."""
    a, b, c = 100.0, 1.0, np.array([10.0, 14.0, 20.0, 26.0])
    q = np.zeros(4)
    for _ in range(4000):                                  # mejora amortiguada hasta el punto fijo
        q = 0.5 * q + 0.5 * np.clip((a - c - b * (q.sum() - q)) / (2 * b), 0, None)
    Q = q.sum()
    P = a - b * Q
    s, eps = q / Q, P / (b * Q)                            # ε = −(dQ/dP)(P/Q) con demanda lineal
    lerner = (P - c) / P
    e1 = float(np.max(np.abs(lerner - s / eps)))
    e2 = abs(float(np.sum(s * lerner)) - _indices(s, eps)["Lerner"])
    return e1 < 1e-9 and e2 < 1e-9, (f"(P − c_i)/P = s_i/ε con error {e1:.1e}; Σ s_i·L_i = {float(np.sum(s * lerner)):.4f} = "
                                     f"HHI/ε (error {e2:.1e})")


def _v_limites():
    """1/N ≤ HHI ≤ 1 y 1 ≤ 1/HHI ≤ N en una malla del rango; con cuotas iguales, HHI = 1/N."""
    ok = True
    for N in range(2, 16):
        for r in np.linspace(0.3, 1.0, 15):
            for m in (1.0, 3.0, 10.0):
                i = _indices(_cuotas(dict(_P0, N=float(N), r=r, m=m))[0])
                ok = ok and 1 / N - 1e-12 <= i["HHI"] <= 1 and 1 <= i["equivalente"] <= N + 1e-9
        ok = ok and abs(_indices(_cuotas(dict(_P0, N=float(N), r=1.0))[0])["HHI"] - 1 / N) < 1e-12
    return ok, "se cumple en 630 mercados; N empresas iguales dan HHI = 1/N"


_CW, _LWG = 1772, 561

MODELO = Modelo(
    id="u52", nivel=4, nombre="Concentración de mercado: HHI, CR4, número equivalente y Lerner",
    xlabel="Empresas, de la mayor a la menor ($n$)", ylabel="Cuota acumulada hasta la empresa $n$ (%)",
    parametros=[
        Parametro("N", _P0["N"], 2, 15, 1, "Número de empresas N", grupo="estructura", unidad="empresas",
                  definicion="empresas que venden en el mercado antes de cualquier fusión"),
        Parametro("r", _P0["r"], 0.3, 1.0, 0.01, "Razón de tamaños r", grupo="estructura", unidad="proporción",
                  definicion="tamaño de cada empresa como fracción de la que la precede; con 1 son todas iguales"),
        Parametro("m", _P0["m"], 1, 10, 0.5, "Ventaja de la empresa mayor m", grupo="estructura", unidad="veces",
                  definicion="por cuánto se multiplica el tamaño de la primera empresa; con más de 1 hay una dominante"),
        Parametro("k", _P0["k"], 0, 14, 1, "Fusión: puesto k con el siguiente", grupo="fusión", unidad="puesto",
                  definicion="la empresa de ese puesto absorbe a la que la sigue; 0 es sin fusión y, si pasa de N − 1, "
                             "se fusionan las dos menores"),
        Parametro("eps", _P0["eps"], 1.0, 5.0, 0.1, "Elasticidad de la demanda ε", grupo="demanda", unidad="valor absoluto",
                  definicion="caída porcentual de la cantidad demandada en el mercado cuando el precio sube 1 %"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo se resume en un número cuánto pesan las mayores empresas de un mercado, y qué dice ese número "
                 "del poder de mercado?",
        contexto="El paradigma de estructura, conducta y resultados (Bain, 1951) necesitaba medir la estructura para "
                 "compararla con los márgenes. Hirschman (1945) y Herfindahl (1950) propusieron, cada uno por su lado, "
                 "la suma de los cuadrados de las cuotas, que desde 1982 usan las guías de fusiones de Estados Unidos.",
        autores="Hirschman (1945); Herfindahl (1950); Lerner (1934) para el margen; Hannah y Kay (1977) para los criterios "
                "que debe cumplir una medida; Cowling y Waterson (1976) para la relación con Cournot.",
        supuestos=["El mercado relevante ya está definido y las cuotas se miden por ventas.",
                   "Los tamaños siguen una progresión geométrica de razón r; es una forma de recorrer distribuciones, no una ley.",
                   "Tras una fusión, la cuota de la empresa fusionada es la suma de las dos (convención de las guías).",
                   "El índice de Lerner se lee de las cuotas solo si las empresas compiten como en Cournot con producto homogéneo."],
        variables=[("s_i, CR_m, HHI, 1/HHI, L_i", "cuotas, razones de concentración, índice, número equivalente y Lerner — endógenas"),
                   ("N, r, m, k, ε", "número de empresas, desigualdad de tamaños, fusión y elasticidad — exógenas")],
        ecuaciones=[
            Ecuacion("CR_m = \\sum_{i=1}^{m} s_i", "razón de concentración",
                     "cuota conjunta de las m mayores; solo mira la cabeza de la distribución",
                     Fuente(_CW, "429", 462, "is the sum of the market shares of the largest m firms"), "(12.11)",
                     relacion="literal"),
            Ecuacion("HHI = \\sum_{i=1}^{N} s_i^2", "índice de Herfindahl-Hirschman",
                     "cada cuota se pondera por sí misma: las grandes cuentan más y todas cuentan",
                     Fuente(_CW, "429", 462, "HHI is simply the sum of the squares of market shares"), "(12.9)",
                     relacion="literal"),
            Ecuacion("HHI = \\frac{1}{N} + N\\,\\sigma^2", "número y desigualdad",
                     "el índice sube si hay menos empresas o si sus tamaños se dispersan más",
                     Fuente(_CW, "429", 462, "This indicates that changes in HHI arise from both"), "(12.10)",
                     relacion="literal"),
            Ecuacion("N_e = \\frac{1}{HHI}", "número equivalente",
                     "cuántas empresas iguales darían el mismo índice",
                     Fuente(_CW, "429", 462, "is the equivalent number of equal-size firms in the market"), "s. n.",
                     relacion="literal", notacion="la obra lo escribe 1/HHI, sin símbolo propio"),
            Ecuacion("\\frac{P - MC_i}{P} = \\frac{s_i}{\\varepsilon}", "Lerner de cada empresa en Cournot",
                     "el margen de una empresa crece con su cuota y cae con la elasticidad de la demanda",
                     Fuente(_CW, "239", 272, "would satisfy the equivalent of (8.14), or"), "(8.15)", relacion="literal",
                     notacion="P(q_i^c, q_{-i}^c) → P; MC_i(q_i^c) → MC_i"),
            Ecuacion("\\sum_{i=1}^{N} s_i\\,\\frac{P - MC_i}{P} = \\frac{HHI}{\\varepsilon}", "Lerner de la industria",
                     "el margen medio ponderado por cuotas es la concentración dividida entre la elasticidad",
                     Fuente(_CW, "239", 272, "If we multiply both sides of (8.15) by si and then sum both sides"), "(8.17)",
                     relacion="literal", notacion="P^c → P"),
            Ecuacion("\\Delta HHI = 2\\,s_a\\,s_b", "aumento por una fusión",
                     "sube más cuanto mayores son las dos que se unen",
                     Fuente(_CW, "719", 752, "market share as the sum of the two premerger market shares"), "s. n.",
                     relacion="algebra",
                     pasos="de H = Σ s_i² con la convención de esa hoja (la cuota de la fusionada es s_a + s_b): "
                           "(s_a + s_b)² − s_a² − s_b² = 2·s_a·s_b; con dos de cinco iguales, 2·0,2·0,2 = 0,08, los 800 puntos del ejemplo",
                     notacion="H → HHI"),
        ],
        derivacion=["\\frac{P - MC_i}{P} = \\frac{s_i}{\\varepsilon}",
                    "s_i\\,\\frac{P - MC_i}{P} = \\frac{s_i^2}{\\varepsilon}",
                    "\\sum_i s_i\\,\\frac{P - MC_i}{P} = \\frac{\\sum_i s_i^2}{\\varepsilon} = \\frac{HHI}{\\varepsilon}",
                    "s_i = \\frac{1}{N} \\;\\Rightarrow\\; HHI = N \\cdot \\frac{1}{N^2} = \\frac{1}{N}",
                    "(s_a + s_b)^2 - s_a^2 - s_b^2 = 2\\,s_a\\,s_b"],
        intuicion="CR4 pregunta cuánto venden las cuatro mayores y no mira nada más: ni cómo se reparten esa cuota ni "
                  "qué hay detrás. El HHI eleva cada cuota al cuadrado, así que una empresa del 50 % pesa veinticinco "
                  "veces lo que una del 10 %. Su inverso lo traduce a algo que se entiende: a cuántas empresas iguales "
                  "equivale el mercado.",
        equilibrio="No hay equilibrio que calcular: son medidas de una distribución dada. Solo el índice de Lerner supone "
                   "un equilibrio, el de Cournot, y por eso es una lectura condicionada.",
        limitaciones=["Todo depende de cómo se defina el mercado relevante; el índice no lo resuelve.",
                      "La relación con el margen es la de Cournot: con otra forma de competir, la misma concentración da otro margen.",
                      "La causalidad no va solo de la concentración al margen: una empresa más eficiente gana cuota y margen a la vez.",
                      "Sumar las cuotas de las fusionadas es una convención: en el equilibrio de Cournot la fusionada no conserva esa suma.",
                      "La progresión geométrica de tamaños y la elasticidad son calibración ilustrativa."],
        evolucion="En Cournot (u17) las cuotas salen de los costos y el HHI es un resultado; el margen del monopolio es el "
                  "caso de una sola empresa (u14); la colusión (u20) explica por qué importa que sean pocas.",
        fuentes=[Fuente(_CW, "429", 462, "Two measures of seller concentration are commonly used in SCP studies",
                        "las dos medidas, el número equivalente y la escala de 10 000"),
                 Fuente(_CW, "240", 273, "the greater the weighted average markup or industry-wide Lerner index",
                        "más HHI, con la misma elasticidad, es más margen medio"),
                 Fuente(_LWG, "218", 249, "known as the numbers equivalent of the HH index",
                        "el inverso del índice y sus cotas, 1 y N"),
                 Fuente(_LWG, "215", 246, "Firm size distribution (sales data): six hypothetical industries",
                        "las seis industrias de la tabla 6.5, con que se comprueba el cálculo")],
        graficos=[FuenteGrafica("reproduce", Fuente(_LWG, "224", 255, "the Lorenz curve is the 45-degree line OCA",
                                                    "la curva de cuotas acumuladas y la recta de empresas iguales"),
                                "Figure 6.1", "empresas de la mayor a la menor en el horizontal y tamaño acumulado en el vertical",
                                "la curva cóncava de cuotas acumuladas (OBA) y la recta de 45 grados de las empresas iguales (OCA); "
                                "se añaden los puntos CR4 y CR8, que son ordenadas de esa curva por (12.11) de Church y Ware, "
                                "y la curva de antes de la fusión")],
    ),
    escenarios=[
        Escenario("fusion_lideres", "se fusionan las dos mayores", {"k": 1.0},
                  "La fusionada suma las dos cuotas más grandes, así que el producto 2·s_a·s_b es el mayor posible: el HHI "
                  "sube mucho, el número equivalente cae y, si compiten como en Cournot, sube el margen medio.",
                  cadena=["se unen las dos mayores", "↑ cuota de la empresa mayor", "↑HHI en 2·s₁·s₂", "↓ número equivalente",
                          "↑ Lerner de la industria"],
                  fuente=Fuente(_CW, "719", 752, "increase of 800 points in H indicates an unacceptable increase in market power")),
        Escenario("fusion_pequenas", "se fusionan las dos menores", {"k": 8.0},
                  "CR4 no se entera, porque las cuatro mayores son las mismas; el HHI sí sube, aunque muy poco: el producto "
                  "de dos cuotas pequeñas es pequeño.",
                  cadena=["se unen las dos menores", "las cuatro mayores no cambian", "CR4 igual", "↑HHI, apenas",
                          "↓ número equivalente, apenas"],
                  fuente=Fuente(_LWG, "217", 248, "have been merged in order to form one larger firm")),
        Escenario("entrada", "entran cinco empresas pequeñas (N de 9 a 14)", {"N": 14.0},
                  "Las entrantes llegan a la cola de la distribución y se llevan muy poca cuota: hay cinco empresas más y "
                  "el HHI casi no cambia. El número de empresas dice poco; el número equivalente, casi lo mismo que antes.",
                  cadena=["↑N con empresas pequeñas", "↓ cuota de todas, muy poco", "↓HHI, apenas", "1/HHI casi igual",
                          "el Lerner de la industria casi no cae"],
                  fuente=Fuente(_LWG, "218", 249, "a reasonable approximation to HH is obtained using data on the larger firms only")),
        Escenario("iguales", "las nueve empresas son iguales", {"r": 1.0},
                  "Sin desigualdad de tamaños el HHI toca su mínimo, 1/N, y el número equivalente coincide con el número "
                  "de empresas; la curva de cuotas acumuladas cae sobre la recta.",
                  cadena=["r = 1", "σ² = 0", "HHI = 1/N", "1/HHI = N", "↓ Lerner de la industria"],
                  fuente=Fuente(_LWG, "218", 249, "The minimum value of HH = 1/N occurs when the industry consists of N")),
        Escenario("dominante", "seis empresas: una con la mitad del mercado y cinco con el 10 %", {"N": 6.0, "r": 1.0, "m": 5.0},
                  "CR4 es 80 %, lo mismo que con cinco empresas iguales, pero el HHI es 3000 en vez de 2000: recoge que una "
                  "sola empresa tiene la mitad del mercado.",
                  cadena=["una empresa cinco veces mayor que las demás", "s₁ = 50 %", "CR4 = 80 %, como con cinco iguales",
                          "HHI = 3000, no 2000", "↑ Lerner de la empresa mayor"],
                  fuente=Fuente(_CW, "429", 462, "would also have a CR4 of 0.80")),
    ],
    verificaciones=[
        Verificacion("las seis industrias de Lipczynski (tabla 6.5) dan su tabla 6.6", _v_tabla),
        Verificacion("ejemplos resueltos de Church y Ware (pp. 429 y 719)", _v_ejemplos),
        Verificacion("HHI = 1/N + N·σ² (12.10)", _v_varianza),
        Verificacion("fusión: ΔHHI = 2·s_a·s_b y el HHI nunca baja", _v_fusion),
        Verificacion("Cournot asimétrico resuelto aparte: L_i = s_i/ε y Σ s_i·L_i = HHI/ε", _v_cournot),
        Verificacion("cotas: 1/N ≤ HHI ≤ 1 y 1 ≤ 1/HHI ≤ N", _v_limites),
    ],
)

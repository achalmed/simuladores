"""simuladores/estadistica/modelos/nivel_02/e242_tasas_crecimiento.py — tasas de crecimiento simple, compuesta y logarítmica (sección II).

Los gastos trimestrales de la tabla 6.3 de Gujarati y Porter (2003-I a 2006-III):
  simple R_t = Y_t/Y_{t−1} − 1      compuesta de k periodos (Y_k/Y_0)^{1/k} − 1      logarítmica r_t = ln(1 + R_t) = ln Y_t − ln Y_{t−1}
  tendencia: ln Y_t = β₁ + β₂ t      β₂ es la tasa instantánea y e^{β₂} − 1, la compuesta
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_SERIES = {
    1: ("servicios", np.array([4143.3, 4161.3, 4190.7, 4220.2, 4268.2, 4308.4, 4341.5, 4377.4, 4395.3, 4420.0, 4454.5, 4476.7, 4494.5, 4535.4, 4566.6])),
    2: ("bienes duraderos", np.array([971.4, 1009.8, 1049.6, 1051.4, 1067.0, 1071.4, 1093.9, 1110.3, 1116.8, 1150.8, 1175.9, 1137.9, 1190.5, 1190.3, 1208.8])),
    3: ("bienes perecederos", np.array([2072.5, 2084.2, 2123.0, 2132.5, 2155.3, 2164.3, 2184.0, 2213.1, 2241.5, 2268.4, 2287.6, 2309.6, 2342.8, 2351.1, 2360.1])),
    4: ("consumo total", np.array([7184.9, 7249.3, 7352.9, 7394.3, 7479.8, 7534.4, 7607.1, 7687.1, 7739.4, 7819.8, 7895.3, 7910.2, 8003.8, 8055.0, 8111.2])),
}


def recta(t, y):
    """(ordenada, pendiente) por mínimos cuadrados."""
    b = float(((t - t.mean()) * (y - y.mean())).sum() / ((t - t.mean()) ** 2).sum())
    return float(y.mean() - b * t.mean()), b


def _leer(p):
    nombre, Y = _SERIES[int(round(p["serie"]))]
    a, b = int(round(p["desde"])), int(round(p["hasta"]))
    t = np.arange(a, b + 1).astype(float)
    return nombre, Y, t, Y[a - 1:b]


def _resultados(p):
    _n, _Y, t, y = _leer(p)
    k = len(y) - 1
    R = y[1:] / y[:-1] - 1
    b1, b2 = recta(t, np.log(y))
    g = p["g"] / 100
    return {"media de las tasas simples": 100 * float(R.mean()), "tasa compuesta": float(100 * ((y[-1] / y[0]) ** (1 / k) - 1)), "media de las tasas logarítmicas": 100 * float(np.log(y[-1] / y[0])) / k,
            "crecimiento total entre periodos": 100 * float(y[-1] / y[0] - 1) / k, "tasa instantánea de la tendencia": 100 * b2, "tasa compuesta de la tendencia": 100 * (math.exp(b2) - 1),
            "tasa logarítmica de g": 100 * math.log(1 + g), "subir g y luego bajar g": 100 * ((1 + g) * (1 - g) - 1)}


def _curvas(p):
    nombre, Y, t, y = _leer(p)
    r = _resultados(p)
    if p["vista"] >= 0.5:
        g = np.linspace(-60, 100, 321)
        x = p["g"]
        return {"lineas": {"tasa simple": (g, g, config.GRIS), "tasa logarítmica": (g, 100 * np.log(1 + g / 100), config.AZUL2)},
                "puntos": [(x, r["tasa logarítmica de g"], f"{r['tasa logarítmica de g']:.2f}%")],
                "anotacion": f"simple {x:g}%: logarítmica {r['tasa logarítmica de g']:.2f}%\nsubir y bajar {x:g}%: queda {r['subir g y luego bajar g']:+.2f}%"}
    b1, b2 = recta(t, np.log(y))
    ext = np.array([t[0] - 0.5, t[-1] + 0.5])
    return {"lineas": {"tendencia del gasto": (ext, b1 + b2 * ext, config.AZUL2)}, "puntos": [(float(a), float(b), "") for a, b in zip(t, np.log(y))],
            "anotacion": (f"gasto en {nombre}\nβ: {100 * b2:.3f}% por trimestre (instantánea)\ncompuesta de la tendencia: {r['tasa compuesta de la tendencia']:.3f}%")}


def _ecuaciones_calibradas(p):
    nombre, Y, t, y = _leer(p)
    r, k = _resultados(p), len(y) - 1
    b1, b2 = recta(t, np.log(y))
    return [f"\\left(\\frac{{{y[-1]:.1f}}}{{{y[0]:.1f}}}\\right)^{{1/{k}}} - 1 = {r['tasa compuesta']:.4f}\\%",
            f"\\frac{{1}}{{{k}}}\\,(\\ln {y[-1]:.1f} - \\ln {y[0]:.1f}) = {r['media de las tasas logarítmicas']:.4f}\\%",
            f"\\widehat{{\\ln Y_t}} = {b1:.4f} + {b2:.5f}\\,t, \\qquad e^{{{b2:.5f}}} - 1 = {r['tasa compuesta de la tendencia']:.4f}\\%",
            f"\\ln(1 + {p['g'] / 100:g}) = {r['tasa logarítmica de g']:.3f}\\%"]


_P0 = {"serie": 1.0, "desde": 1.0, "hasta": 15.0, "g": 25.0, "vista": 0.0}


def _v_gujarati():
    """(6.6.8): ln GES = 8,3226 + 0,00705 t; valor inicial 4115,96; crecimiento anual cercano al 2,82%; y la tendencia lineal (6.6.10), 4111,545 + 30,674 t."""
    t, y = np.arange(1, 16).astype(float), _SERIES[1][1]
    b1, b2 = recta(t, np.log(y))
    c1, c2 = recta(t, y)
    ok = abs(b1 - 8.3226) < 6e-5 and abs(b2 - 0.00705) < 6e-6 and abs(math.exp(b1) - 4115.96) < 0.01 and abs(400 * b2 - 2.82) < 0.005 and abs(c1 - 4111.545) < 1e-3 and abs(c2 - 30.674) < 1e-3
    return ok, f"ln Y = {b1:.4f} + {b2:.5f} t; e^β₁ = {math.exp(b1):.2f}; lineal: {c1:.3f} + {c2:.3f} t"


def _v_tsay():
    """Ejemplo 1.1 y tabla 1.1 de Tsay: 4,46% logarítmico es 4,56% simple; 4,46 − 7,34 + 10,77 = 7,89%; y 10% capitalizado m veces."""
    a = 100 * (math.exp(0.0446) - 1)
    s = 4.46 - 7.34 + 10.77
    R = [math.exp(v / 100) for v in (4.46, -7.34, 10.77)]
    tabla = {1: 1.1, 2: 1.1025, 4: 1.10381, 12: 1.10471, 52: 1.10506, 365: 1.10516}
    ok = abs(a - 4.56) < 0.005 and abs(s - 7.89) < 1e-9 and abs(100 * math.log(R[0] * R[1] * R[2]) - 7.89) < 1e-9
    ok = ok and all(abs((1 + 0.1 / m) ** m - v) < 6e-6 for m, v in tabla.items()) and abs(math.exp(0.1) - 1.10517) < 6e-6
    return ok, f"simple {a:.2f}%; suma de logarítmicas {s:.2f}%; seis frecuencias y el límite {math.exp(0.1):.5f} de la tabla 1.1"


def _v_newbold():
    """Ejemplo 3.16 de Newbold: un 25% en cinco años es un 4,6% anual y no un 5%; y el PBI del Perú 1950-2008 de Jiménez, 3,8%."""
    r = 1.25 ** 0.2 - 1
    pbi = (191479 / 21929) ** (1 / 58) - 1
    return abs(r - 0.046) < 5e-4 and abs(1.05 ** 5 - 1.2763) < 5e-5 and abs(pbi - 0.038) < 5e-4, f"25% en 5 años: {100 * r:.2f}%; 21 929 → 191 479 en 58 años: {100 * pbi:.2f}%"


def _v_suma():
    """Las logarítmicas suman el total exacto en cualquier tramo; las simples, no: su media da de más que la compuesta, siempre."""
    peor, de_mas = 0.0, math.inf
    for s, (_n, Y) in _SERIES.items():
        for a in range(1, 9):
            for b in range(9, 16):
                y = Y[a - 1:b]
                r = np.diff(np.log(y))
                peor = max(peor, abs(r.sum() - math.log(y[-1] / y[0])))
                R = y[1:] / y[:-1] - 1
                de_mas = min(de_mas, float(R.mean() - ((y[-1] / y[0]) ** (1 / (len(y) - 1)) - 1)))
    return peor < 1e-12 and de_mas >= -1e-15, f"224 tramos: la suma de logarítmicas es exacta (error {peor:.0e}) y la media de las simples nunca queda por debajo de la compuesta"


def _v_aproximacion():
    """ln(1 + R) ≈ R solo si R es pequeña: el error es R²/2 a primer orden; y la logarítmica de subir y bajar lo mismo no se anula."""
    R = np.array([0.01, 0.02, 0.05])
    e = R - np.log1p(R)
    return bool(np.all(np.abs(e / (R ** 2 / 2) - 1) < 0.035)) and np.log1p(0.25) - 0.25 < -0.026 and abs(math.log(1.25) + math.log(0.8)) < 1e-15, \
        f"error con 1, 2 y 5%: {', '.join(f'{1e4 * v:.2f}' for v in e)} diezmilésimas, casi R²/2; con 25%, {100 * (0.25 - math.log(1.25)):.1f} puntos"


MODELO = Modelo(
    id="e242", nivel=2, nombre="Tasas de crecimiento: simple, compuesta y logarítmica",
    xlabel="Tiempo $t$ (o tasa simple, %)", ylabel="Logaritmo del gasto (o tasa, %)",
    parametros=[
        Parametro("serie", _P0["serie"], 1, 4, 1, "Serie", grupo="datos", unidad="", definicion="1: gasto en servicios; 2: en bienes duraderos; 3: en bienes perecederos; 4: consumo total"),
        Parametro("desde", _P0["desde"], 1, 8, 1, "Desde el trimestre", grupo="datos", unidad="trimestre", definicion="primer trimestre del tramo (1 = 2003-I)"),
        Parametro("hasta", _P0["hasta"], 9, 15, 1, "Hasta el trimestre", grupo="datos", unidad="trimestre", definicion="último trimestre del tramo (15 = 2006-III)"),
        Parametro("g", _P0["g"], -50, 100, 1, "Tasa simple g", grupo="comparación", unidad="%", definicion="tasa de un periodo que se pasa a logarítmica"),
        Parametro("vista", _P0["vista"], 0, 1, 1, "Gráfico (0 serie, 1 tasas)", grupo="gráfico", unidad="", definicion="con 0, el logaritmo de la serie y su tendencia; con 1, la tasa logarítmica frente a la simple"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿A qué ritmo creció una serie en tres años y medio, y por qué tres cuentas razonables dan tres números distintos?",
        contexto="Una tasa de un periodo es un cociente. Para resumir varios periodos se puede promediar las tasas, buscar la tasa constante que lleva del primero al último valor, o usar "
                 "logaritmos, que convierten los cocientes en diferencias y se suman.",
        autores="Datos y tendencia de Gujarati y Porter (2010), sección 6.6; tasas simples y logarítmicas de Tsay (2001), sección 1.1.",
        supuestos=["Los valores son positivos.", "Los periodos son iguales (trimestres).", "La tendencia supone un crecimiento constante."],
        variables=[("Y_t", "gasto del trimestre t — dato"), ("R_t, r_t", "tasa simple y tasa logarítmica — endógenas"), ("β₂", "pendiente de la tendencia — endógena"), ("g", "tasa simple que se compara — exógena")],
        ecuaciones=[
            Ecuacion("R_t = \\frac{P_t}{P_{t-1}} - 1 = \\frac{P_t - P_{t-1}}{P_{t-1}}", "tasa simple", "cuánto cambió, en proporción de lo que había",
                     Fuente(282, "3", 28, "The corresponding one-period simple net return or simple return is", "tasa simple"), "(1.2)", relacion="literal"),
            Ecuacion("1 + R_t[k] = (1 + R_t)(1 + R_{t-1}) \\cdots (1 + R_{t-k+1})", "tasa de k periodos", "los factores se multiplican",
                     Fuente(282, "3", 28, "Thus, the k-period simple gross return is just the product of the k", "composición"), "s. n.", relacion="literal"),
            Ecuacion("Y_t = Y_0\\,(1+r)^t \\quad \\Rightarrow \\quad r = \\left(\\frac{Y_t}{Y_0}\\right)^{1/t} - 1", "tasa compuesta", "la tasa constante que lleva del primer valor al último",
                     Fuente(865, "162", 186, "es la tasa de crecimiento compuesta de", "tasa compuesta"), "(6.6.1)", relacion="algebra", pasos="se despeja r en (6.6.1): se divide entre Y₀, se saca la raíz t-ésima y se resta uno"),
            Ecuacion("r_t = \\ln(1 + R_t) = \\ln\\frac{P_t}{P_{t-1}} = p_t - p_{t-1}, \\qquad p_t = \\ln P_t", "tasa logarítmica", "la de un crecimiento continuo: una diferencia de logaritmos",
                     Fuente(282, "5", 30, "The natural logarithm of the simple gross return of an asset is called the", "tasa logarítmica"), "(1.6)", relacion="literal"),
            Ecuacion("r_t[k] = r_t + r_{t-1} + \\dots + r_{t-k+1}", "las logarítmicas se suman", "por eso su media sí resume el tramo",
                     Fuente(282, "5", 30, "is simply the sum of con", "suma"), "s. n.", relacion="literal"),
            Ecuacion("\\ln Y_t = \\beta_1 + \\beta_2\\,t + u_t, \\qquad \\beta_2 = \\ln(1+r)", "tendencia logarítmica", "usa todos los trimestres y no solo el primero y el último; β₂ es la tasa instantánea",
                     Fuente(865, "162", 186, "Al agregar el término de perturbación a", "tendencia"), "(6.6.6)", relacion="literal"),
            Ecuacion("r = e^{\\beta_2} - 1", "de instantánea a compuesta", "el antilogaritmo, menos uno",
                     Fuente(865, "164", 188, "Para ello, se obtiene el antilogaritmo de la", "compuesta de la tendencia"), "(6.6.4)", relacion="algebra", pasos="se despeja r en (6.6.4), β₂ = ln(1 + r)")],
        derivacion=["Y_t = Y_0\\,(1+r)^t \\quad \\Rightarrow \\quad \\ln Y_t = \\ln Y_0 + t\\,\\ln(1+r)",
                    "\\frac{1}{k}\\,\\sum_{j=1}^{k} r_j = \\frac{\\ln Y_k - \\ln Y_0}{k} = \\ln\\left(\\frac{Y_k}{Y_0}\\right)^{1/k}",
                    "\\Rightarrow \\quad e^{\\bar r} - 1 = \\left(\\frac{Y_k}{Y_0}\\right)^{1/k} - 1",
                    "\\ln(1+R) = R - \\frac{R^2}{2} + \\dots \\quad \\Rightarrow \\quad \\ln(1+R) \\approx R \\; \\text{ si } R \\text{ es pequeña}"],
        intuicion="Subir un 25% y bajar un 25% no deja donde se estaba, porque la bajada se aplica a una base mayor. En logaritmos subir y volver son cantidades iguales y de signo contrario, "
                  "y por eso se pueden sumar y promediar.",
        equilibrio="Con tasas pequeñas las tres cuentas casi coinciden: aquí se separan en las milésimas. Con tasas grandes, no.",
        limitaciones=["La compuesta solo mira el primer valor y el último del tramo.", "La tendencia supone que la tasa no cambia.",
                      "La obra imprime 0,00743 al pasar a compuesta, que no es la pendiente de su propia regresión (0,00705): aquí se usa la de la regresión.",
                      "El logaritmo no se puede tomar de valores nulos o negativos."],
        evolucion="El promedio que corresponde a las tasas es la media geométrica (e21). El interés con varias capitalizaciones al año, en matemáticas (x13); la elasticidad como cociente de "
                  "logaritmos, en x02; la tendencia y la estación, en e193.",
        fuentes=[Fuente(865, "163", 187, "el gasto en servicios se incrementó con una tasa", "tendencia"),
                 Fuente(865, "161", 185, "La tabla 6.3 presenta datos sobre el gasto de consumo personal total", "los datos"),
                 Fuente(715, "82", 106, "Este resultado es incorrecto porque no tiene en cuenta el efecto", "promediar mal"),
                 Fuente(995, "36", 33, "Si suponemos que", "diferencia de logaritmos")],
        graficos=[FuenteGrafica("deriva", Fuente(865, "162", 186, "Al agregar el término de perturbación a", "tendencia logarítmica"),
                                "(6.6.6)", "tiempo en el horizontal y logaritmo del gasto en el vertical",
                                "la recta de mínimos cuadrados de ln Y sobre t y un punto por trimestre con el logaritmo observado; la figura 6.4 de la obra ilustra solo la recta de los servicios",
                                busqueda=[865, 282, 715, 995]),
                  FuenteGrafica("deriva", Fuente(282, "5", 30, "The natural logarithm of the simple gross return of an asset is called the", "logarítmica y simple"),
                                "(1.6)", "tasa simple en el horizontal y tasa logarítmica en el vertical", "ln(1 + R) frente a R y la diagonal, en porcentaje", busqueda=[282, 865, 715, 995])],
    ),
    escenarios=[
        Escenario("bienes_duraderos", "el gasto en bienes duraderos", {"serie": 2.0},
                  "Crece casi el doble de rápido que los servicios y con más sobresaltos: los puntos se apartan más de la recta y las tres cuentas difieren más.",
                  cadena=["serie más variable", "tasas trimestrales dispersas", "la media simple queda por encima", "la tendencia promedia todo el tramo"],
                  fuente=Fuente(865, "180", 204, "Determine la tasa de crecimiento del gasto en bienes duraderos", "duraderos")),
        Escenario("tasa_grande", "una tasa del 25%: simple y logarítmica", {"vista": 1.0},
                  "Una subida del 25% es un 22,3% logarítmico; para volver basta bajar un 20%, que en logaritmos es justo −22,3%.",
                  cadena=["R grande", "ln(1 + R) < R", "subir y volver suman cero en logaritmos", "en tasas simples, no"],
                  fuente=Fuente(282, "6", 31, "Summary of Relationship", "simple y logarítmica")),
        Escenario("tasa_pequena", "una tasa del 2%: casi no se distinguen", {"vista": 1.0, "g": 2.0},
                  "Con un 2% la logarítmica es 1,98%: por eso se usa la diferencia de logaritmos como si fuera la tasa.",
                  cadena=["R pequeña", "R²/2 despreciable", "ln(1 + R) ≈ R", "diferencia de logaritmos ≈ tasa"],
                  fuente=Fuente(995, "36", 33, "Si suponemos que", "tasas pequeñas")),
    ],
    verificaciones=[
        Verificacion("la regresión de Gujarati y Porter", _v_gujarati),
        Verificacion("los ejemplos de Tsay", _v_tsay),
        Verificacion("un 25% en cinco años y el PBI del Perú", _v_newbold),
        Verificacion("las logarítmicas se suman", _v_suma),
        Verificacion("cuándo se parecen las dos tasas", _v_aproximacion),
    ],
)

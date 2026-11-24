"""simuladores/micro/modelos/nivel_03/u12_costos_envolvente.py — costos de corto y largo plazo y economías de escala (sección III).

Cobb-Douglas q = k^α·l^β (Nicholson, ejemplos 8.2 y 8.5):
  largo plazo:  C = q^(1/(α+β))·B·v^(α/(α+β))·w^(β/(α+β)),  B = (α+β)·α^(−α/(α+β))·β^(−β/(α+β))       (8.25)
  corto plazo:  CTcp = v·k1 + w·q^(1/β)·k1^(−α/β)                                                     (8.58)
Con α + β > 1 el costo crece menos que el producto (economías de escala); con < 1, más. La base es la del ejemplo:
α = β = 0,5, v = 3, w = 12 y k = 80. Reúne costos medio y marginal de corto y largo plazo, envolvente y economías de escala.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _largo(p, q):
    """(costo total, promedio y marginal) de largo plazo."""
    a, b, s = p["alfa"], p["beta"], p["alfa"] + p["beta"]
    B = s * a ** (-a / s) * b ** (-b / s)
    C = q ** (1 / s) * B * p["v"] ** (a / s) * p["w"] ** (b / s)
    return C, C / q, C / (s * q)


def _corto(p, q, k=None):
    """(costo total, promedio y marginal) de corto plazo con el capital k1."""
    k, a, b = (p["k1"] if k is None else k), p["alfa"], p["beta"]
    var = p["w"] * q ** (1 / b) * k ** (-a / b)
    C = p["v"] * k + var
    return C, C / q, var / (b * q)


def _capital(p, q):
    """Capital que minimiza el costo total de q (8.24)."""
    a, b, s = p["alfa"], p["beta"], p["alfa"] + p["beta"]
    return q ** (1 / s) * (a / b) ** (b / s) * (p["w"] / p["v"]) ** (b / s)


def _tangencia(p):
    """Producto para el que k1 es el capital de costo mínimo."""
    a, b, s = p["alfa"], p["beta"], p["alfa"] + p["beta"]
    return (p["k1"] / ((a / b) ** (b / s) * (p["w"] / p["v"]) ** (b / s))) ** s


def _resultados(p):
    q = p["q"]
    (C, m, g), (S, ms, gs) = _largo(p, q), _corto(p, q)
    return {"costo promedio de largo plazo": m, "costo marginal de largo plazo": g, "costo promedio de corto plazo": ms,
            "costo marginal de corto plazo": gs, "capital óptimo para q": _capital(p, q),
            "sobrecosto del capital fijo (%)": 100 * (S / C - 1), "producto para el que k1 es óptimo": _tangencia(p),
            "rendimientos a escala α + β": p["alfa"] + p["beta"]}


def _curvas(p):
    qt = _tangencia(p)
    tope = 1.2 * max(p["q"], min(qt, 2.5 * p["q"]), 40.0)
    q = np.linspace(0.04, 1, 300) * tope
    techo = 2.4 * max(float(_largo(p, p["q"])[1]), float(_largo(p, min(qt, tope))[1]))
    corta = lambda c: np.where(c <= techo, c, np.nan)
    (_, m, g), (_, ms, gs) = _largo(p, q), _corto(p, q)
    puntos = [(p["q"], min(float(_corto(p, p["q"])[1]), techo), "producto vigente")]
    if qt <= tope:
        puntos.append((qt, float(_largo(p, qt)[1]), "$k_1$ es el óptimo"))
    r, s = _resultados(p), p["alfa"] + p["beta"]
    clase = "constantes" if abs(s - 1) < 1e-9 else ("crecientes" if s > 1 else "decrecientes")
    return {"lineas": {"CP": (q, corta(m), config.AZUL2), "CMg": (q, corta(g), config.CIAN),
                       "CPcp ($k_1$)": (q, corta(ms), config.ROJO), "CMgcp ($k_1$)": (q, corta(gs), config.DORADO)},
            "puntos": puntos,
            "anotacion": (f"rendimientos a escala {clase}\n$k_1 = {p['k1']:.0f}$,  óptimo para $q$: {r['capital óptimo para q']:.0f}\n"
                          f"sobrecosto: {r['sobrecosto del capital fijo (%)']:.1f} %")}


def _ecuaciones_calibradas(p):
    a, b = p["alfa"], p["beta"]
    C = _largo(p, 1.0)[0]
    return [f"$q = k^{{{a:.2f}}}\\,l^{{{b:.2f}}}$", f"$C = {C:.2f}\\,q^{{{1 / (a + b):.2f}}}$",
            f"$CT_{{cp}} = {p['v'] * p['k1']:.0f} + {p['w'] * p['k1'] ** (-a / b):.4f}\\,q^{{{1 / b:.2f}}}$",
            f"$CP_{{cp}} = {p['v'] * p['k1']:.0f}/q + {p['w'] * p['k1'] ** (-a / b):.4f}\\,q^{{{1 / b - 1:.2f}}} = "
            f"{float(_corto(p, p['q'])[1]):.2f} \\quad (q = {p['q']:.0f})$"]


_P0 = {"q": 60.0, "k1": 80.0, "alfa": 0.5, "beta": 0.5, "w": 12.0, "v": 3.0}


def _v_tablas():
    """Tablas 8.1 y 8.2 de Nicholson: costos totales y por unidad con k = 80."""
    q = np.array([10.0, 20, 30, 40, 50, 60, 70, 80])
    (C, m, g), (S, ms, gs) = _largo(_P0, q), _corto(_P0, q)
    ok = np.allclose(C, 12 * q) and np.allclose(S, [255, 300, 375, 480, 615, 780, 975, 1200]) \
        and np.allclose(ms, [25.5, 15, 12.5, 12, 12.3, 13, 13.9, 15], atol=.04) and np.allclose(gs, 3 * q / 10)
    return ok, "las ocho filas de las dos tablas, reproducidas"


def _v_envolvente():
    """El costo de largo plazo (8.25) frente al mínimo de (8.58) buscado en una malla de capitales."""
    rng, peor, abajo = np.random.default_rng(2), 0.0, 0.0
    for _ in range(40):
        p = dict(_P0, alfa=rng.uniform(.3, .7), beta=rng.uniform(.3, .7), w=rng.uniform(4, 20), v=rng.uniform(1, 8))
        q = rng.uniform(10, 90)
        k = np.geomspace(_capital(p, q) / 20, _capital(p, q) * 20, 200001)
        S = _corto(p, q, k)[0]
        peor, abajo = max(peor, abs(float(S.min()) / _largo(p, q)[0] - 1)), max(abajo, float(1 - S.min() / _largo(p, q)[0]))
    return peor < 1e-7 and abajo < 1e-9, f"error relativo {peor:.1e}; ningún capital cuesta menos que el de largo plazo"


def _v_tangencia():
    """Donde k1 es el óptimo coinciden los costos promedio y los marginales de corto y de largo plazo."""
    peor = 0.0
    for a, b in ((.5, .5), (.6, .6), (.4, .4)):
        p = dict(_P0, alfa=a, beta=b)
        q = _tangencia(p)
        (_, m, g), (_, ms, gs) = _largo(p, q), _corto(p, q)
        peor = max(peor, abs(m / ms - 1), abs(g / gs - 1), abs(_capital(p, q) / 80 - 1))
    return peor < 1e-10, f"error relativo máximo {peor:.1e} con rendimientos constantes, crecientes y decrecientes"


def _v_escala():
    """Duplicar el producto cuesta menos, igual o más del doble según α + β; elasticidad del costo = 1/(α + β)."""
    f = lambda a: _largo(dict(_P0, alfa=a, beta=a), 80.0)[0] / _largo(dict(_P0, alfa=a, beta=a), 40.0)[0]
    return f(.6) < 2 < f(.4) and abs(f(.5) - 2) < 1e-12 and abs(f(.6) - 2 ** (1 / 1.2)) < 1e-12, \
        f"duplicar q multiplica el costo por {f(.6):.2f}, {f(.5):.2f} y {f(.4):.2f} con α + β = 1,2, 1 y 0,8"


def _v_lineas():
    """Las cuatro curvas dibujadas son C/q, ΔC/Δq, CTcp/q y ΔCTcp/Δq, recalculadas desde los totales del ejemplo."""
    L = _curvas(_P0)["lineas"]
    q, m, _c = L["CP"]
    S = 240 + 3 * q ** 2 / 20
    ms, gs = L["CPcp ($k_1$)"][1], L["CMgcp ($k_1$)"][1]
    v, w = np.isfinite(ms), np.isfinite(gs[1:-1])
    num = ((S[2:] - S[:-2]) / (q[2:] - q[:-2]))[w]
    e = max(np.max(np.abs(m - 12)), np.max(np.abs(L["CMg"][1] - 12)), np.max(np.abs((S / q)[v] - ms[v])), np.max(np.abs(num - gs[1:-1][w])))
    return e < 1e-8, f"error máximo {e:.1e}"


MODELO = Modelo(
    id="u12", nivel=3, nombre="Costos de corto y largo plazo: envolvente y economías de escala",
    xlabel="Producción por periodo ($q$)", ylabel="Costo por unidad",
    parametros=[
        Parametro("q", _P0["q"], 10, 90, 1, "Producto q", grupo="decisiones", unidad="unidades", definicion="cantidad que se produce"),
        Parametro("k1", _P0["k1"], 40, 160, 5, "Capital k1", grupo="decisiones", unidad="unidades",
                  definicion="capital instalado, que a corto plazo no se puede cambiar"),
        Parametro("alfa", _P0["alfa"], 0.4, 0.6, 0.05, "Exponente del capital α", grupo="tecnología",
                  definicion="cuánto crece el producto, en porcentaje, con 1 % más de capital"),
        Parametro("beta", _P0["beta"], 0.4, 0.6, 0.05, "Exponente del trabajo β", grupo="tecnología",
                  definicion="cuánto crece el producto, en porcentaje, con 1 % más de trabajo"),
        Parametro("w", _P0["w"], 4, 20, 0.5, "Salario w", grupo="precios", unidad="dólares", definicion="precio del factor variable"),
        Parametro("v", _P0["v"], 1, 8, 0.5, "Alquiler del capital v", grupo="precios", unidad="dólares",
                  definicion="precio del factor fijo a corto plazo"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto encarece la producción tener un capital del tamaño equivocado, y cuándo producir más abarata cada unidad?",
        contexto="Nicholson recuerda el artículo de Viner (1931), que discutía cómo dibujar las curvas de costo promedio de corto plazo junto a "
                 "la de largo plazo. Para Jehle y Reny es una envolvente. Se usan los ejemplos 8.2 y 8.5 de Nicholson.",
        autores="Viner (1931); ejemplos de Nicholson.",
        supuestos=["A corto plazo el capital está fijo; a largo plazo se ajusta todo.", "Producción Cobb-Douglas.",
                   "Precios de los factores dados.", "La empresa produce q al menor costo posible."],
        variables=[("CP, CMg, k", "costos y capital óptimo — endógenas"), ("q, k_1", "producto y capital instalado — decisiones"),
                   ("w, v, α, β", "precios y tecnología — exógenas")],
        ecuaciones=[
            Ecuacion("C(v, w, q) = q^{1/(\\alpha+\\beta)}\\,B\\,v^{\\alpha/(\\alpha+\\beta)}\\,w^{\\beta/(\\alpha+\\beta)}", "costo de largo plazo",
                     "con B = (α + β)·α^(−α/(α+β))·β^(−β/(α+β))",
                     Fuente(794, "225", 243, "Ahora estamos listos para derivar el costo total como"), "(8.25)", relacion="literal"),
            Ecuacion("CT_{cp}(v, w, q, k_1) = v\\,k_1 + w\\,q^{1/\\beta}\\,k_1^{-\\alpha/\\beta}", "costo de corto plazo",
                     "el capital es un costo fijo y el trabajo suple lo que falte",
                     Fuente(794, "238", 256, "y el costo total estarán determinados por"), "(8.58)", relacion="literal"),
            Ecuacion("CT_{cp}(3, 12, q, k) = 3\\,k_1 + 12\\,q^2\\,k_1^{-1}", "el ejemplo numérico",
                     "α = β = 0,5, v = 3 y w = 12",
                     Fuente(794, "238", 256, "Si de nueva cuenta dejamos que"), "(8.61)", relacion="literal"),
            Ecuacion("CP_{cp} = \\frac{CT_{cp}}{q} = \\frac{240}{q} + \\frac{3q}{20}", "costo promedio de corto plazo con k = 80",
                     "las curvas del gráfico, en la base",
                     Fuente(794, "238", 256, "Podemos calcular los equivalentes a corto"), "(8.63)", relacion="literal")],
        derivacion=["l = q^{1/\\beta}\\,k_1^{-\\alpha/\\beta} \\quad (8.57)",
                    "\\frac{\\partial CT_{cp}}{\\partial k} = v - \\frac{\\alpha}{\\beta}\\,w\\,q^{1/\\beta}\\,k^{-(\\alpha+\\beta)/\\beta} = 0 \\quad (8.59)",
                    "k = q^{1/(\\alpha+\\beta)}\\,(\\frac{\\alpha}{\\beta})^{\\beta/(\\alpha+\\beta)}\\,w^{\\beta/(\\alpha+\\beta)}\\,v^{-\\beta/(\\alpha+\\beta)} \\quad (8.24)",
                    "CT_{cp}(k) = C(v, w, q) \\quad (8.60)"],
        intuicion="Un capital es bueno para un solo producto. Para cualquier otro sobra, y se paga igual, o falta, y hay que suplirlo con trabajo, "
                  "que sale más caro. La curva de largo plazo junta el mejor punto de cada capital. Si α + β > 1, duplicar los factores "
                  "da más del doble: cada unidad cuesta menos cuanto más se produce.",
        equilibrio="El capital k1 es óptimo solo en un producto: ahí coinciden los costos promedio y los marginales de corto y de largo "
                   "plazo. En cualquier otro, el promedio de corto plazo es mayor.",
        limitaciones=["Con Cobb-Douglas el costo promedio de largo plazo es creciente, constante o decreciente, pero no en forma de U.",
                      "La U de las obras pide una tecnología cúbica de la que no dan la ecuación: por eso no se dibuja.",
                      "Los datos de la base son los del ejemplo 8.5."],
        evolucion="u10 y u11 dan la tecnología; u13 decide cuánto producir y cuándo cerrar; el costo promedio decreciente lleva al "
                  "monopolio natural de u14.",
        fuentes=[Fuente(1654, "143", 160, "Long-run total cost is the envelope of short-run total cost", "la envolvente"),
                 Fuente(794, "238", 256, "los costos a corto plazo son superiores a los costos a largo plazo", "el ejemplo 8.5 con k = 80"),
                 Fuente(727, "276", 312, "economías de escala cuando duplica su producción por un coste de menos del", "economías de escala")],
        graficos=[FuenteGrafica("deriva", Fuente(794, "238", 256, "Podemos calcular los equivalentes a corto"), "(8.63)",
                                ejes="producción en el horizontal y costos por unidad en el vertical, como la figura 8.9",
                                como="CP, CMg, CPcp y CMgcp de la tabla 8.2 (en la base) y de (8.25) y (8.58); la figura 8.9 es la del caso cúbico",
                                busqueda=[794, 727, 1654, 263])],
    ),
    escenarios=[
        Escenario("menos_producto", "producir 20 con el mismo capital", {"q": 20.0},
                  "Sobra capital: 300 a corto plazo frente a 240 a largo plazo, 15 por unidad en vez de 12.",
                  cadena=["↓q", "capital mayor que el óptimo", "costo fijo entre pocas unidades", "CPcp > CP"],
                  fuente=Fuente(794, "238", 256, "los costos a corto plazo son superiores a los costos a largo plazo")),
        Escenario("justo", "producir 40: para ese producto 80 es el capital de costo mínimo", {"q": 40.0},
                  "Corto y largo plazo coinciden: 480 en total, 12 por unidad, y los costos marginales también.",
                  cadena=["q = 40", "k = 80 es el óptimo", "CTcp = C = 480", "CPcp = CP y CMgcp = CMg"],
                  fuente=Fuente(794, "238", 256, "minimiza los costos para, por decir, q = 40 era k = 80")),
        Escenario("crecientes", "rendimientos crecientes a escala (α + β = 1,2)", {"alfa": 0.6, "beta": 0.6},
                  "El costo crece menos que el producto: cada unidad cuesta menos cuanto más se produce.",
                  cadena=["α + β > 1", "C cóncava en q", "CMg < CP", "CP decreciente"],
                  fuente=Fuente(794, "225", 243, "esta función será una función convexa, lineal o cóncava de la producción")),
        Escenario("decrecientes", "rendimientos decrecientes a escala (α + β = 0,8)", {"alfa": 0.4, "beta": 0.4},
                  "El costo crece más que el producto: cada unidad cuesta más cuanto más se produce.",
                  cadena=["α + β < 1", "C convexa en q", "CMg > CP", "CP creciente"],
                  fuente=Fuente(794, "225", 243, "esta función será una función convexa, lineal o cóncava de la producción")),
    ],
    verificaciones=[
        Verificacion("tablas 8.1 y 8.2 de Nicholson", _v_tablas),
        Verificacion("largo plazo = mínimo sobre el capital (malla)", _v_envolvente),
        Verificacion("coincidencia de promedios y marginales", _v_tangencia),
        Verificacion("economías de escala según α + β", _v_escala),
        Verificacion("las curvas dibujadas salen de los costos totales", _v_lineas),
    ],
)

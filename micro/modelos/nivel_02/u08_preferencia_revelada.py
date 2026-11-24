"""simuladores/micro/modelos/nivel_02/u08_preferencia_revelada.py — preferencia revelada: WARP, GARP y números índice (sección II).

Dos elecciones observadas (capítulo 7 de Varian): la cesta X a los precios (p1, 2) y la cesta Y a los precios (q1, 1).
  X se revela directamente preferida a Y si  p1·x1 + p2·x2 ≥ p1·y1 + p2·y2
  axioma débil (WARP): si ocurre eso y las cestas difieren, no puede ocurrir que  q1·y1 + q2·y2 ≥ q1·x1 + q2·x2
La base es el par de observaciones 1 y 2 del cuadro 7.1, que lo viola; la observación 3 es un escenario. Los índices de
cantidades de Laspeyres y de Paasche dicen lo mismo con otra cuenta. Reúne preferencia revelada, WARP, GARP e índices.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_P2, _Q2 = 2.0, 1.0                                          # precios del bien 2 en las dos elecciones (cuadro 7.1)


def _costos(p):
    """Cuadro 7.2: costo de cada cesta (columnas X, Y) con los precios de cada elección (filas)."""
    P = np.array([[p["p1"], _P2], [p["q1"], _Q2]])
    Z = np.array([[p["x1"], p["x2"]], [p["y1"], p["y2"]]])
    return P @ Z.T


def _distintas(p):
    return abs(p["x1"] - p["y1"]) + abs(p["x2"] - p["y2"]) > 1e-9


def _warp(p):
    """(X revelada preferida a Y, Y a X, viola el axioma débil)."""
    C = _costos(p)
    a, b = C[0, 0] >= C[0, 1] - 1e-9, C[1, 1] >= C[1, 0] - 1e-9
    d = _distintas(p)
    return a and d, b and d, a and b and d


def _garp(p):
    """Viola GARP: X revelada preferida a Y y Y estrictamente a X, o al revés."""
    C = _costos(p)
    return bool((C[0, 0] >= C[0, 1] - 1e-9 and C[1, 1] > C[1, 0] + 1e-9)
                or (C[1, 1] >= C[1, 0] - 1e-9 and C[0, 0] > C[0, 1] + 1e-9))


def _resultados(p):
    C, (a, b, w) = _costos(p), _warp(p)
    return {"gasto en X a sus precios": C[0, 0], "costo de Y a los precios de X": C[0, 1],
            "gasto en Y a sus precios": C[1, 1], "costo de X a los precios de Y": C[1, 0],
            "X revelada preferida a Y (1 sí)": float(a), "Y revelada preferida a X (1 sí)": float(b),
            "viola el axioma débil (1 sí)": float(w), "índice de cantidades de Laspeyres": C[0, 1] / C[0, 0],
            "índice de cantidades de Paasche": C[1, 1] / C[1, 0]}


def _curvas(p):
    C, (a, b, w) = _costos(p), _warp(p)
    lineas = {}
    for m, pr, p2, n, col in ((C[0, 0], p["p1"], _P2, "recta en que eligió X", config.AZUL2),
                              (C[1, 1], p["q1"], _Q2, "recta en que eligió Y", config.ROJO)):
        x = np.array([0.0, m / pr])
        lineas[n] = (x, (m - pr * x) / p2, col)
    dice = "viola el axioma débil" if w else ("X revelada preferida a Y" if a else
                                              ("Y revelada preferida a X" if b else "no se pueden comparar"))
    return {"lineas": lineas, "puntos": [(p["x1"], p["x2"], "X"), (p["y1"], p["y2"], "Y")],
            "anotacion": (f"{dice}\nLaspeyres: {C[0, 1] / C[0, 0]:.2f},  Paasche: {C[1, 1] / C[1, 0]:.2f}")}


def _ecuaciones_calibradas(p):
    C = _costos(p)
    return [f"$p_1 x_1 + p_2 x_2 = {C[0, 0]:.1f}, \\quad p_1 y_1 + p_2 y_2 = {C[0, 1]:.1f}$",
            f"$q_1 y_1 + q_2 y_2 = {C[1, 1]:.1f}, \\quad q_1 x_1 + q_2 x_2 = {C[1, 0]:.1f}$",
            f"$L_q = {C[0, 1] / C[0, 0]:.2f}, \\quad P_q = {C[1, 1] / C[1, 0]:.2f}$"]


_P0 = {"p1": 1.0, "x1": 1.0, "x2": 2.0, "q1": 2.0, "y1": 2.0, "y2": 1.0}


def _v_varian():
    """Cuadros 7.1 y 7.2: los costos de las observaciones 1, 2 y 3 y qué pares violan el axioma débil."""
    tres = dict(_P0, q1=1.0, y1=2.0, y2=2.0)
    ok = np.allclose(_costos(_P0), [[5, 4], [4, 5]]) and np.allclose(_costos(tres), [[5, 6], [3, 4]])
    return ok and _warp(_P0) == (True, True, True) and _warp(tres) == (False, True, False), \
        "1 y 2 se contradicen; la 3 se revela preferida a la 1, como dice el texto"


def _v_racional():
    """Ningún consumidor que maximiza una utilidad regular viola WARP ni GARP (2.000 pares con demandas CES)."""
    rng, malos = np.random.default_rng(1), 0
    for _ in range(2000):
        rho = float(rng.choice([-2.0, -0.5, 0.3, 0.7]))
        r, z = rho / (rho - 1), []
        for pr, p2 in ((p1 := rng.uniform(.3, 4), _P2), (q1 := rng.uniform(.3, 4), _Q2)):
            m = rng.uniform(2, 10)
            z.append([m * pr ** (r - 1) / (pr ** r + p2 ** r), m * p2 ** (r - 1) / (pr ** r + p2 ** r)])
        p = {"p1": p1, "q1": q1, "x1": z[0][0], "x2": z[0][1], "y1": z[1][0], "y2": z[1][1]}
        malos += _warp(p)[2] or _garp(p)
    return malos == 0, f"{malos} violaciones en 2.000 pares de elecciones óptimas"


def _v_indices():
    """Paasche > 1 implica que el bienestar sube (Y preferida a X) y Laspeyres < 1, que baja: con 2.000 pares al azar."""
    rng, ok, n = np.random.default_rng(2), True, 0
    for _ in range(2000):
        p = {k: float(rng.uniform(.5, 4)) for k in _P0}
        r, (a, b, w) = _resultados(p), _warp(p)
        ok &= (r["índice de cantidades de Paasche"] > 1) <= b and (r["índice de cantidades de Laspeyres"] < 1) <= a
        ok &= w == (r["índice de cantidades de Paasche"] >= 1 and r["índice de cantidades de Laspeyres"] <= 1)
        n += w
    return ok and n > 100, f"se cumple en los 2.000; {n} violan el axioma débil: justo los de Paasche ≥ 1 y Laspeyres ≤ 1"


def _v_afriat():
    """Teorema de Afriat con dos datos: si se cumple GARP hay números u y λ > 0 que cumplen sus desigualdades (búsqueda)."""
    rng, con, ok = np.random.default_rng(4), 0, True
    lam = np.geomspace(1e-3, 1e3, 121)
    for _ in range(400):
        p = {k: float(rng.uniform(.5, 4)) for k in _P0}
        C = _costos(p)
        # u_X − u_Y ≤ λ_Y (C[1,0] − C[1,1]) y u_Y − u_X ≤ λ_X (C[0,1] − C[0,0]), con λ_X = 1
        existe = bool(np.any(lam * (C[1, 0] - C[1, 1]) + (C[0, 1] - C[0, 0]) >= -1e-9))
        ok &= existe != _garp(p)
        con += _garp(p)
    return ok and 10 < con < 390, f"400 pares: {con} violan GARP y ninguno de ellos admite números de Afriat"


def _v_lineas():
    """Las rectas dibujadas cuestan lo gastado y cada cesta está en la suya."""
    c, C = _curvas(_P0), _costos(_P0)
    (x, y, _c), (z, t, _d) = c["lineas"].values()
    e = max(np.max(np.abs(1 * x + 2 * y - C[0, 0])), np.max(np.abs(2 * z + t - C[1, 1])),
            abs(1 * 1 + 2 * 2 - C[0, 0]), abs(2 * 2 + 1 - C[1, 1]))
    return e < 1e-9, f"error {e:.1e}; X cuesta {C[1, 0]:.0f} < {C[1, 1]:.0f} en la otra recta, e Y, {C[0, 1]:.0f} < {C[0, 0]:.0f}"


MODELO = Modelo(
    id="u08", nivel=2, nombre="Preferencia revelada: axioma débil, GARP y números índice",
    xlabel="Cantidad del bien 1 ($x_1$)", ylabel="Cantidad del bien 2 ($x_2$)",
    parametros=[
        Parametro("p1", _P0["p1"], 0.5, 4, 0.25, "Precio p1 cuando eligió X", grupo="elección X", unidad="euros",
                  definicion="precio del bien 1 en la primera elección; el del bien 2 es 2"),
        Parametro("x1", _P0["x1"], 0.5, 4, 0.25, "Cantidad x1", grupo="elección X", unidad="unidades", definicion="bien 1 en la cesta X"),
        Parametro("x2", _P0["x2"], 0.5, 4, 0.25, "Cantidad x2", grupo="elección X", unidad="unidades", definicion="bien 2 en la cesta X"),
        Parametro("q1", _P0["q1"], 0.5, 4, 0.25, "Precio q1 cuando eligió Y", grupo="elección Y", unidad="euros",
                  definicion="precio del bien 1 en la segunda elección; el del bien 2 es 1"),
        Parametro("y1", _P0["y1"], 0.5, 4, 0.25, "Cantidad y1", grupo="elección Y", unidad="unidades", definicion="bien 1 en la cesta Y"),
        Parametro("y2", _P0["y2"], 0.5, 4, 0.25, "Cantidad y2", grupo="elección Y", unidad="unidades", definicion="bien 2 en la cesta Y"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Sin ver las preferencias de nadie, ¿cómo se sabe si dos compras podrían venir de una persona que elige lo mejor que "
                 "puede pagar, y si está mejor o peor que antes?",
        contexto="La preferencia revelada parte de lo observable: precios y cestas compradas. Afriat (1967) introdujo GARP y probó que "
                 "un conjunto finito de datos lo cumple si y solo si alguna utilidad regular los explica.",
        autores="Afriat (1967); Houthakker (1950); presentación de Varian.",
        supuestos=["Se observan dos elecciones, con sus precios y cestas.", "El consumidor gasta todo su presupuesto.",
                   "Las preferencias no cambian entre las dos.", "Para cada presupuesto hay una sola cesta demandada."],
        variables=[("p, q", "precios en cada elección — observados"), ("X, Y", "cestas elegidas — observadas"),
                   ("L_q, P_q", "índices de cantidades — calculados")],
        ecuaciones=[
            Ecuacion("p_1 x_1 + p_2 x_2 \\geq p_1 y_1 + p_2 y_2", "X se revela preferida a Y",
                     "Y se podía pagar y se eligió X",
                     Fuente(263, "123", 149, "cuando podría haber elegido Y; es decir, que"), "s. n.", relacion="literal"),
            Ecuacion("q_1 y_1 + q_2 y_2 \\geq q_1 x_1 + q_2 x_2", "lo que el axioma débil prohíbe",
                     "si vale la anterior, esta no puede ocurrir",
                     Fuente(263, "128", 154, "si puede adquirirse la cesta Y cuando se adquiere la X"), "s. n.", relacion="literal"),
            Ecuacion("x^t\\,R\\,x^s \\quad\\Rightarrow\\quad p^s x^s \\leq p^s x^t", "GARP",
                     "lo revelado preferido no puede ser estrictamente más barato cuando se eligió lo otro",
                     Fuente(2055, "77", 89, "then xs cannot be strictly directly revealed preferred to xt"), "s. n.", relacion="literal"),
            Ecuacion("P_q = \\frac{p_1^t x_1^t + p_2^t x_2^t}{p_1^t x_1^b + p_2^t x_2^b}", "índice de cantidades de Paasche",
                     "mayor que 1: el bienestar es mayor en t",
                     Fuente(263, "134", 160, "si sustituimos los pesos por los precios del periodo t"), "s. n.", relacion="literal",
                     notacion="b → la elección X; t → la elección Y"),
            Ecuacion("L_q = \\frac{p_1^b x_1^t + p_2^b x_2^t}{p_1^b x_1^b + p_2^b x_2^b}", "índice de cantidades de Laspeyres",
                     "menor que 1: el bienestar es mayor en b",
                     Fuente(263, "134", 160, "si los sustituimos por los precios del periodo b"), "s. n.", relacion="literal",
                     notacion="b → la elección X; t → la elección Y")],
        derivacion=["P_q > 1 \\quad\\Rightarrow\\quad p_1^t x_1^t + p_2^t x_2^t > p_1^t x_1^b + p_2^t x_2^b",
                    "\\mathrm{la\\ cesta\\ de\\ b\\ se\\ pod\\acute{i}a\\ comprar\\ en\\ t:\\ el\\ bienestar\\ subi\\acute{o}}",
                    "L_q < 1 \\quad\\Rightarrow\\quad p_1^b x_1^b + p_2^b x_2^b > p_1^b x_1^t + p_2^b x_2^t",
                    "\\mathrm{las\\ dos\\ a\\ la\\ vez:\\ el\\ axioma\\ d\\acute{e}bil\\ se\\ viola}"],
        intuicion="Quien elige X pudiendo comprar Y dice que X le conviene más. Si otro día elige Y y X cabía en su presupuesto, se "
                  "contradice: no maximiza, o algo cambió que no hemos observado.",
        equilibrio="No hay equilibrio: es una prueba. En el gráfico, las cestas se contradicen cuando cada una queda dentro de la recta "
                   "de la otra; si una queda fuera, no hay contradicción.",
        limitaciones=["Cumplir el axioma no prueba que el consumidor maximice, solo que podría hacerlo.",
                      "Con más de dos elecciones hay que mirar también las cadenas (axioma fuerte y GARP).",
                      "El índice de eficiencia de Afriat, que mide cuánto se viola, no está en la biblioteca y no se calcula."],
        evolucion="u05 da elecciones que siempre pasan la prueba; el signo del efecto sustitución de u06 lo prueba "
                  "Varian (8.3) con este mismo argumento: lo asequible y no elegido.",
        referencias=["pendiente: índice de eficiencia de Afriat (Afriat, 1972; Varian, 1990); ninguna obra de la biblioteca lo trae."],
        fuentes=[Fuente(263, "129", 155, "cuánto le costaría al consumidor la adquisición de cada cesta de bienes", "los cuadros 7.1 y 7.2"),
                 Fuente(263, "130", 156, "podría haber elegido la cesta 2 cuando eligió realmente la 1 y viceversa", "la violación"),
                 Fuente(1654, "96", 113, "price and quantity data satisfy GARP if and only if there exists a continuous", "teorema de Afriat")],
        graficos=[FuenteGrafica("reproduce", Fuente(263, "127", 153, "El consumidor que elige tanto (x1, x2), como (y1, y2) viola el axioma"),
                                "Figura 7.4", ejes="x1 en el horizontal y x2 en el vertical",
                                como="las dos rectas presupuestarias y las dos cestas elegidas, con los datos del cuadro 7.1")],
    ),
    escenarios=[
        Escenario("observacion_3", "la segunda elección es la observación 3: (2, 2) a precios (1, 1)", {"q1": 1.0, "y2": 2.0},
                  "Y se revela preferida a X, porque X costaba 3 y se gastaron 4; y a los precios de X no se podía pagar Y: no hay "
                  "contradicción.",
                  cadena=["precios (1, 1)", "X costaba 3 < 4", "Y revelada preferida a X", "Y no cabía en la recta de X", "sin contradicción"],
                  fuente=Fuente(263, "130", 156, "lo que significa que revela que prefiere la 3 a la 1")),
        Escenario("paasche_mayor", "Y con 3 unidades de cada bien", {"y1": 3.0, "y2": 3.0},
                  "El índice de Paasche es mayor que 1: el bienestar es mayor con Y, porque X se podía comprar y no se quiso.",
                  cadena=["↑y₁, ↑y₂", "P_q > 1", "X alcanzable con Y", "Y revelada preferida", "↑ bienestar"],
                  fuente=Fuente(263, "134", 160, "muestra de forma inmediata que el bienestar del consumidor debe ser mayor en")),
        Escenario("laspeyres_menor", "Y con 1 unidad del bien 1 y 1 del bien 2", {"y1": 1.0, "y2": 1.0},
                  "El índice de Laspeyres es menor que 1: Y se podía pagar cuando se eligió X, así que el bienestar es mayor con X.",
                  cadena=["↓y₁", "L_q < 1", "Y alcanzable con X", "X revelada preferida", "↓ bienestar con Y"],
                  fuente=Fuente(263, "135", 161, "el consumidor disfruta de un mayor bienestar en b que en t")),
    ],
    verificaciones=[
        Verificacion("cuadros 7.1 y 7.2 de Varian", _v_varian),
        Verificacion("las elecciones óptimas cumplen WARP y GARP", _v_racional),
        Verificacion("los índices dicen lo mismo que la preferencia revelada", _v_indices),
        Verificacion("teorema de Afriat con dos observaciones", _v_afriat),
        Verificacion("las rectas y las cestas dibujadas", _v_lineas),
    ],
)

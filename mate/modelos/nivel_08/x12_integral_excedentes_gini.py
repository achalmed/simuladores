"""simuladores/mate/modelos/nivel_08/x12_integral_excedentes_gini.py — la integral como área (sección VIII).

Dos preguntas con la misma herramienta. ¿Cuánto ganan compradores y vendedores por comerciar? ¿Cuán desigual es un reparto?
  excedentes   CS = ∫₀^Q* [f(Q) − P*] dQ,   PS = ∫₀^Q* [P* − g(Q)] dQ,   f(Q) = A/(Q + B),  g(Q) = Q + 10
               (con A = 6000 y B = 50 es el ejercicio 10.4.7 de Sydsæter et al.)
  desigualdad  G = área entre la diagonal y la curva de Lorenz / área bajo la diagonal. La curva se conoce solo en cuartiles:
               q₁, q₂, q₃ = % del ingreso del 25, 50 y 75 % más pobre, y el área se aproxima por Simpson (Pemberton y Rau, 19.6)
`vista` elige qué se dibuja; las dos cosas se calculan siempre. `n` es el número de trapecios con que se aproxima CS.
Reúne: integral como área, regla del trapecio y de Simpson, excedentes, curva de Lorenz, Gini.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _f(p, Q):
    return p["A"] / (Q + p["B"])


def _g(Q):
    return Q + 10.0


def _equilibrio(p):
    """(Q*, P*): A/(Q + B) = Q + 10 es una cuadrática con una sola raíz positiva (A/B > 10 en todo el rango)."""
    b = p["B"] + 10
    Q = 0.5 * (-b + np.sqrt(b ** 2 - 4 * (10 * p["B"] - p["A"])))
    return Q, Q + 10


def _excedentes(p):
    """(CS, PS) exactos: la primitiva de A/(Q + B) es A·ln(Q + B)."""
    Q, P = _equilibrio(p)
    return p["A"] * np.log((Q + p["B"]) / p["B"]) - P * Q, Q ** 2 / 2


def _trapecios(f, a, b, n):
    x = np.linspace(a, b, int(n) + 1)
    y = f(x)
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2)


def _cuartiles(p):
    """(q₁, q₂, q₃): porcentaje del ingreso del 25, 50 y 75 % más pobre."""
    q1 = p["s1"]
    return q1, q1 + p["s2"], q1 + p["s2"] + p["s3"]


def _parabolas(q, x):
    """Curva de Simpson con cinco ordenadas: una parábola por (0, 25, 50) y otra por (50, 75, 100)."""
    y = np.array([0.0, *q, 100.0])
    x = np.asarray(x, float)
    sal = np.empty_like(x)
    for k in (0, 2):
        c = np.polyfit([25 * k, 25 * k + 25, 25 * k + 50], y[k:k + 3], 2)
        m = (x >= 25 * k) if k else (x <= 50)
        sal[m] = np.polyval(c, x[m])
    return sal


def _gini_simpson(q):
    return (250 - 2 * q[0] - q[1] - 2 * q[2]) / 300


def _resultados(p):
    n, (Q, P), (cs, ps), q = int(round(p["n"])), _equilibrio(p), _excedentes(p), _cuartiles(p)
    csn = _trapecios(lambda z: _f(p, z) - P, 0, Q, n)
    area = 25 * (sum(q) + 50)
    return {"cantidad de equilibrio": Q, "precio de equilibrio": P, "excedente del consumidor": cs, "excedente del productor": ps,
            "excedente del consumidor con n trapecios": csn, "error de la suma": csn - cs,
            "Gini por Simpson": _gini_simpson(q), "Gini por trapecios": (5000 - area) / 5000,
            "ingreso del 50 % más pobre (%)": q[1]}


def _curvas(p):
    n, r = int(round(p["n"])), _resultados(p)
    if round(p["vista"]) == 1:
        Q, P = _equilibrio(p)
        z, zq = np.linspace(0, 1.6 * Q, 200), np.linspace(0, Q, n + 1)
        return {"lineas": {"demanda inversa $f(Q)$": (z, _f(p, z), config.AZUL2), "oferta inversa $g(Q)$": (z, _g(z), config.ROJO),
                           "cuerdas de los trapecios": (zq, _f(p, zq), config.VERDE),
                           "precio de equilibrio": (np.array([0.0, Q]), np.array([P, P]), config.GRIS)},
                "equilibrio": (Q, P),
                "anotacion": (f"$CS = {r['excedente del consumidor']:.1f}$,  $PS = {r['excedente del productor']:.1f}$\n"
                              f"con {n} trapecio(s): $CS \\approx {r['excedente del consumidor con n trapecios']:.1f}$")}
    z, q = np.linspace(0, 100, 201), _cuartiles(p)
    return {"lineas": {"igualdad perfecta": (z, z, config.GRIS), "curva de Lorenz (Simpson)": (z, _parabolas(q, z), config.MORADO)},
            "puntos": [(25.0, q[0], "$q_1$"), (50.0, q[1], "$q_2$"), (75.0, q[2], "$q_3$")],
            "anotacion": f"Gini por Simpson ${r['Gini por Simpson']:.3f}$\npor trapecios ${r['Gini por trapecios']:.3f}$"}


def _ecuaciones_calibradas(p):
    r, q = _resultados(p), _cuartiles(p)
    Q, P, n = r["cantidad de equilibrio"], r["precio de equilibrio"], int(round(p["n"]))
    y = _f(p, np.linspace(0, Q, n + 1))
    I = Q * (y[0] + 2 * y[1:-1].sum() + y[-1]) / (2 * n)                                     # noqa: E741
    return [f"$f(Q) = {p['A']:.0f}/(Q + {p['B']:.0f}), \\quad g(Q) = Q + 10, \\quad Q^* = {Q:.2f}, \\quad P^* = {P:.2f}$",
            f"$CS = \\int_0^{{{Q:.1f}}} [f(Q) - {P:.1f}]\\,dQ = {r['excedente del consumidor']:.1f}, \\quad PS = {r['excedente del productor']:.1f}$",
            f"$I = {Q:.1f}\\,\\frac{{{y[0]:.1f} + 2({y[1:-1].sum():.1f}) + {y[-1]:.1f}}}{{2({n})}} = {I:.1f}, \\quad CS \\approx I - P^* Q^* = {I - P * Q:.1f}$",
            f"$G \\approx \\frac{{1}}{{300}}\\,(250 - 2({q[0]:.0f}) - {q[1]:.0f} - 2({q[2]:.0f})) = {r['Gini por Simpson']:.3f}$"]


_P0 = {"vista": 1.0, "n": 1.0, "A": 6000.0, "B": 50.0, "s1": 10.0, "s2": 17.0, "s3": 25.0}


def _v_sydsaeter():
    """Ejemplo 10.4.3: f = 50 − 0,1Q y g = 0,2Q + 20 dan CS = 500 y PS = 1000 (con rectas, el trapecio es exacto)."""
    cs = _trapecios(lambda q: 50 - 0.1 * q - 40, 0, 100, 7)
    ps = _trapecios(lambda q: 40 - (0.2 * q + 20), 0, 100, 7)
    return abs(cs - 500) < 1e-9 and abs(ps - 1000) < 1e-9, f"CS = {cs:.1f}, PS = {ps:.1f}"


def _v_ejercicio():
    """Ejercicio 10.4.7: 6000/(Q + 50) = Q + 10 da Q* = 50 y P* = 60; CS = 6000·ln 2 − 3000 y PS = 1250."""
    Q, P = _equilibrio(_P0)
    cs, ps = _excedentes(_P0)
    return np.allclose([Q, P, cs, ps], [50, 60, 6000 * np.log(2) - 3000, 1250]), f"Q* = {Q:.0f}, P* = {P:.0f}, CS = {cs:.2f}, PS = {ps:.0f}"


def _v_primitiva():
    """La primitiva y una suma de 200 000 trapecios dan el mismo excedente en 100 mercados, y el mercado se vacía."""
    rng, peor = np.random.default_rng(14), 0.0
    for _ in range(100):
        p = {"A": rng.uniform(3000, 9000), "B": rng.uniform(30, 100)}
        Q, P = _equilibrio(p)
        peor = max(peor, abs(_excedentes(p)[0] - _trapecios(lambda q: _f(p, q) - P, 0, Q, 200000)), abs(_f(p, Q) - P), -Q)
    return peor < 1e-6, f"diferencia máxima {peor:.1e}"


def _v_orden():
    """El error del trapecio cae con 1/n²: al doblar n queda la cuarta parte."""
    e = [_resultados(dict(_P0, n=float(n)))["error de la suma"] for n in (40, 80, 160)]
    return all(abs(e[i] / e[i + 1] - 4) < 0.02 for i in (0, 1)) and e[0] > 0, f"razones {e[0] / e[1]:.4f} y {e[1] / e[2]:.4f} (→ 4)"


def _v_pemberton():
    """Pemberton y Rau (19.6): con q = 10, 27 y 52 %, G ≈ (250 − 20 − 27 − 104)/300 = 0,33; es el área bajo las dos parábolas."""
    q = _cuartiles(_P0)
    z = np.linspace(0, 100, 200001)
    y = _parabolas(q, z)
    area = float(np.sum((y[1:] + y[:-1]) * np.diff(z)) / 2)
    g = _gini_simpson(q)
    return q == (10.0, 27.0, 52.0) and round(g, 2) == 0.33 and abs((5000 - area) / 5000 - g) < 1e-6, \
        f"G = {g:.4f}; por integración de las parábolas {(5000 - area) / 5000:.4f}"


def _v_figura():
    """Las líneas cumplen f y g y se cortan en E; las cuerdas tocan la curva en sus extremos; Lorenz pasa por los cuartiles."""
    v1, v2 = _curvas(dict(_P0, n=4.0)), _curvas(dict(_P0, vista=2.0))
    (z, f, _a), (zg, g, _b), (zq, fq, _c), _pr = v1["lineas"].values()
    e = max(float(np.max(np.abs(f * (z + 50) - 6000))), float(np.max(np.abs(g - zg - 10))), float(np.max(np.abs(fq * (zq + 50) - 6000))))
    zl, lo, _y = v2["lineas"]["curva de Lorenz (Simpson)"]
    c = float(np.max(np.abs(np.interp([0, 25, 50, 75, 100], zl, lo) - [0, 10, 27, 52, 100])))
    return e < 1e-9 and c < 1e-9 and np.all(lo <= zl + 1e-9), f"vista 1: {e:.0e}; vista 2 en los cuartiles: {c:.0e}"


MODELO = Modelo(
    id="x12", nivel=8, nombre="La integral como área: excedentes del mercado y curva de Lorenz",
    xlabel="Cantidad $Q$ (vista 1), o porcentaje de personas (vista 2)",
    ylabel="Precio (vista 1), o % del ingreso (vista 2)",
    parametros=[
        Parametro("vista", _P0["vista"], 1, 2, 1, "Área que se dibuja", grupo="qué se mira", unidad="",
                  definicion="1: excedentes de un mercado; 2: curva de Lorenz y Gini"),
        Parametro("n", _P0["n"], 1, 40, 1, "Número de trapecios n", grupo="qué se mira", unidad="trapecios",
                  definicion="en cuántos trapecios se parte el área del excedente"),
        Parametro("A", _P0["A"], 3000, 9000, 250, "Tamaño de la demanda A", grupo="mercado", unidad="",
                  definicion="escala de la demanda inversa A/(Q + B)"),
        Parametro("B", _P0["B"], 30, 100, 5, "Desplazamiento B", grupo="mercado", unidad="unidades",
                  definicion="cuanto mayor, más plana es la demanda al principio"),
        Parametro("s1", _P0["s1"], 2, 13, 1, "Primer cuartil", grupo="reparto", unidad="% del ingreso",
                  definicion="parte del ingreso del 25 % más pobre"),
        Parametro("s2", _P0["s2"], 13, 19, 1, "Segundo cuartil", grupo="reparto", unidad="% del ingreso",
                  definicion="parte del ingreso del 25 % siguiente"),
        Parametro("s3", _P0["s3"], 19, 27, 1, "Tercer cuartil", grupo="reparto", unidad="% del ingreso",
                  definicion="parte del ingreso del tercer 25 %; el resto es del 25 % más rico"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo se suma lo que gana cada comprador si todos tienen una disposición a pagar distinta? ¿Y cómo se resume en "
                 "un número lo desigual de un reparto que solo se conoce por cuartiles?",
        contexto="Dupuit, ingeniero del siglo XIX, usó la demanda para calcular los beneficios de construir un puente; el excedente "
                 "del consumidor se debe a Marshall. La curva de Lorenz da la parte del ingreso que reciben los más pobres, y el "
                 "coeficiente que Gini introdujo en 1912 mide el área que la separa de la igualdad.",
        autores="Riemann (1826-1866) la integral; Dupuit y Marshall el excedente; Lorenz y Gini (1912) la desigualdad.",
        supuestos=["Los compradores están ordenados de mayor a menor disposición a pagar, y los vendedores de menor a mayor costo.",
                   "El excedente mide bienestar en soles: el sol vale lo mismo para todos.",
                   "Entre cuartiles, la curva de Lorenz se aproxima con parábolas."],
        variables=[("CS, PS, G", "áreas — endógenas"), ("n", "trapecios de la aproximación"),
                   ("A, B", "demanda — exógenas"), ("s₁, s₂, s₃", "partes del ingreso por cuartil — exógenas")],
        ecuaciones=[Ecuacion(r"CS = \int_0^{Q^*} [f(Q) - P^*]\,dQ", "excedente del consumidor",
                             "lo que se estaba dispuesto a pagar menos lo que se paga",
                             Fuente(9818, "378", 397, "This difference equals the integral"), "(10.4.6)", relacion="literal"),
                    Ecuacion(r"PS = \int_0^{Q^*} [P^* - g(Q)]\,dQ", "excedente del productor", "lo que se recibe menos el costo",
                             Fuente(9818, "379", 398, "Analytically, it is"), "(10.4.7)", relacion="literal"),
                    Ecuacion("I = (b - a)\\,\\frac{f(x_0) + 2\\sum_{i=1}^{n-1} f(x_i) + f(x_n)}{2n}", "regla del trapecio con n tramos",
                             "el ancho por la altura promedio: los puntos interiores pesan el doble que los dos extremos",
                             Fuente(9856, "555", 580, "expresar la ecuación (21.9) en la forma general de la ecuación"), "(21.10)", relacion="literal"),
                    Ecuacion(r"G \approx \frac{1}{300}\,(250 - 2 q_1 - q_2 - 2 q_3)", "Gini por Simpson",
                             "el área que falta para la igualdad, a partir de tres cuartiles",
                             Fuente(9821, "414", 434, "we have the following approximation to the Gini coefficient"), "(19.6)", relacion="literal")],
        derivacion=[r"f(Q) = \frac{A}{Q + B}: \quad \int_0^{Q^*} f(Q)\,dQ = A \ln \frac{Q^* + B}{B}",
                    r"CS = A \ln \frac{Q^* + B}{B} - P^* Q^*, \quad PS = P^* Q^* - \int_0^{Q^*} (Q + 10)\,dQ",
                    r"B_S \approx \frac{25}{3}\,(0 + 4 q_1 + 2 q_2 + 4 q_3 + 100)",
                    r"G = \frac{5000 - B_S}{5000} \approx \frac{250 - 2 q_1 - q_2 - 2 q_3}{300}"],
        intuicion="Cada comprador aporta una barra: lo que le sobra entre lo que pagaría y el precio. Sumar barras cada vez más "
                  "finas es integrar; unir los extremos con cuerdas es la regla del trapecio. La curva de Lorenz es lo mismo con "
                  "ingresos: el área que la separa de la diagonal es la desigualdad.",
        equilibrio="En la vista 1, el cruce de demanda y oferta fija hasta dónde se integra.",
        limitaciones=["Calibración ilustrativa: los ejercicios de Sydsæter et al. y de Pemberton y Rau.",
                      "El excedente marshalliano ignora el efecto ingreso.",
                      "Dos repartos muy distintos pueden tener el mismo Gini; la regla (19.6) nunca puede dar más de 5/6."],
        evolucion="La pérdida de eficiencia de u17 (Cournot) es un área de excedente que desaparece; sumar flujos en el tiempo con "
                  "una tasa de descuento es la suma que hay detrás de x13 y x14.",
        graficos=[FuenteGrafica("reproduce", Fuente(9818, "378", 397, "Consumer and producer surplus, CS and PS"), "Figure 10.4.3",
                                ejes="vista 1: cantidad Q y precio P, como en la obra",
                                como="la demanda inversa f(Q), la oferta inversa g(Q), el equilibrio y la recta del precio"),
                  FuenteGrafica("reproduce", Fuente(9821, "410", 430, "The trapezium rule approximates"), "Figure 19.7",
                                ejes="los de la vista 1", como="la cuerda de la regla del trapecio; con n mayor que 1, una por tramo"),
                  FuenteGrafica("reproduce", Fuente(9821, "414", 434, "Using Simpson’s rule with five ordinates to approximate the"), "Figure 19.10",
                                ejes="vista 2: porcentaje de personas y porcentaje del ingreso",
                                como="la curva de Lorenz por los tres cuartiles y la diagonal")],
        fuentes=[Fuente(9818, "378", 397, "The consumer surplus is deﬁned as the total amount that consumers are willing to pay",
                        "excedente del consumidor como integral (10.4.6)"),
                 Fuente(9818, "380", 399, "Find the equilibrium price and quantity,", "el ejercicio 10.4.7"),
                 Fuente(9821, "413", 433, "This must lie between 0 (complete equality) and 1", "definición del coeficiente de Gini"),
                 Fuente(9821, "415", 435, "We read from the diagram that", "el ejemplo con 10, 27 y 52 %")],
    ),
    escenarios=[
        Escenario("mas_trapecios", "la suma usa 20 trapecios y no uno", {"n": 20.0},
                  "Las cuerdas se confunden con la curva y el error cae más de trescientas veces: la integral es el límite de las sumas.",
                  cadena=["↑n", "tramos más finos", "error ∝ 1/n²", "suma → integral"],
                  fuente=Fuente(9856, "555", 580, "si se duplica el número de segmentos, el error de truncamiento se divide entre")),
        Escenario("lorenz", "se mira la curva de Lorenz con 10, 27 y 52 %", {"vista": 2.0},
                  "El área de Simpson da un Gini de 0,33: es el ejemplo de Pemberton y Rau.",
                  cadena=["tres cuartiles", "dos parábolas", "área entre diagonal y curva", "Gini 0,33"],
                  fuente=Fuente(9821, "415", 435, "We read from the diagram that")),
        Escenario("empleo", "curva de Lorenz del empleo de una industria: 13, 32 y 56 %", {"vista": 2.0, "s1": 13.0, "s2": 19.0, "s3": 24.0},
                  "El ejercicio 19.4.5: los primeros cuartiles pesan más que en el ejemplo del ingreso y el Gini baja a 0,27.",
                  cadena=["↑ parte de los primeros cuartiles", "la curva se acerca a la diagonal", "↓ área", "↓ Gini"],
                  fuente=Fuente(9821, "415", 435, "Use Simpson’s rule to find an approximation to the area under the Lorenz curve")),
    ],
    verificaciones=[
        Verificacion("Sydsæter et al., ejemplo 10.4.3: CS = 500 y PS = 1000", _v_sydsaeter),
        Verificacion("Sydsæter et al., ejercicio 10.4.7", _v_ejercicio),
        Verificacion("primitiva = suma muy fina en 100 mercados", _v_primitiva),
        Verificacion("el error del trapecio cae con 1/n²", _v_orden),
        Verificacion("Pemberton y Rau (19.6): Gini por Simpson", _v_pemberton),
        Verificacion("la figura: las líneas de las dos vistas", _v_figura),
    ],
)

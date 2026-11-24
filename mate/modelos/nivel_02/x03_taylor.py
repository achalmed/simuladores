"""simuladores/mate/modelos/nivel_02/x03_taylor.py — aproximación de Taylor lineal y cuadrática, y su error (sección II).

¿Cuánto más se produce con un poco más de capital, sin recalcular toda la función? Producción f(K) = A·K^α en K₀:
  lineal      f(K₀) + f'(K₀)·ΔK
  cuadrática  f(K₀) + f'(K₀)·ΔK + ½ f''(K₀)·ΔK²
Resto de Lagrange: |error lineal| ≤ ½·máx|f''|·ΔK²  y  |error cuadrático| ≤ (1/6)·máx|f'''|·|ΔK|³. Con α < 1 la curva es
cóncava y la recta exagera lo que se gana; la parábola descuenta los rendimientos decrecientes.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _f(A, alfa, K, orden=0):
    """f y sus tres primeras derivadas."""
    coef = A
    for j in range(orden):
        coef = coef * (alfa - j)
    return coef * K ** (alfa - orden)


def _taylor(p, K):
    """(lineal, cuadrática) alrededor de K₀ evaluadas en K."""
    A, al, K0 = p["A"], p["alfa"], p["K0"]
    lin = _f(A, al, K0) + _f(A, al, K0, 1) * (K - K0)
    return lin, lin + 0.5 * _f(A, al, K0, 2) * (K - K0) ** 2


def _cotas(p, K1):
    """Cotas del resto de Lagrange; |f''| y |f'''| son decrecientes en K si α < 2: el máximo está en el extremo menor."""
    m, d = min(p["K0"], K1), abs(K1 - p["K0"])
    return 0.5 * abs(_f(p["A"], p["alfa"], m, 2)) * d ** 2, abs(_f(p["A"], p["alfa"], m, 3)) * d ** 3 / 6


def _resultados(p):
    K1 = p["K0"] + p["dK"]
    exacto = _f(p["A"], p["alfa"], K1)
    lin, cua = _taylor(p, K1)
    c1, c2 = _cotas(p, K1)
    return {"producción exacta": exacto, "aproximación lineal": lin, "aproximación cuadrática": cua,
            "error lineal": lin - exacto, "error cuadrático": cua - exacto, "cota del error lineal": c1,
            "cota del error cuadrático": c2, "producto marginal f'(K₀)": _f(p["A"], p["alfa"], p["K0"], 1),
            "curvatura f''(K₀)": _f(p["A"], p["alfa"], p["K0"], 2)}


def _curvas(p):
    K0, K1 = p["K0"], p["K0"] + p["dK"]
    z = np.linspace(0.2, 20, 250)
    lin, cua = _taylor(p, z)
    r = _resultados(p)
    tope = 1.35 * _f(p["A"], p["alfa"], 20.0)
    lin, cua = (np.where((v > tope) | (v < -0.2 * tope), np.nan, v) for v in (lin, cua))
    return {"lineas": {"producción $f(K) = A K^{\\alpha}$": (z, _f(p["A"], p["alfa"], z), config.AZUL2),
                       "lineal (primer orden)": (z, lin, config.ROJO),
                       "cuadrática (segundo orden)": (z, cua, config.VERDE)},
            "puntos": [(K0, _f(p["A"], p["alfa"], K0), "$K_0$"), (K1, r["producción exacta"], "$K_0 + \\Delta K$")],
            "anotacion": (f"exacta {r['producción exacta']:.3f}\n"
                          f"lineal {r['aproximación lineal']:.3f} (error {r['error lineal']:+.3f})\n"
                          f"cuadrática {r['aproximación cuadrática']:.3f} (error {r['error cuadrático']:+.3f})")}


def _ecuaciones_calibradas(p):
    r, A, al, K0 = _resultados(p), p["A"], p["alfa"], p["K0"]
    f1, f2 = r["producto marginal f'(K₀)"], r["curvatura f''(K₀)"]
    return [f"$f(K) = {A:.1f}\\,K^{{{al:.2f}}}, \\quad K_0 = {K0:.1f}, \\quad \\Delta K = {p['dK']:.2f}$",
            f"$f(K) \\approx {_f(A, al, K0):.3f} + {f1:.3f}\\,\\Delta K {0.5 * f2:+.4f}\\,\\Delta K^2$",
            f"$|\\mathrm{{error\\ lineal}}| = {abs(r['error lineal']):.4f} \\leq {r['cota del error lineal']:.4f}$"]


_P0 = {"A": 4.0, "alfa": 0.4, "K0": 5.0, "dK": 6.0}


def _v_sydsaeter_raiz():
    """Ejemplo 7.5.1: ∛x ≈ 1 + (1/3)(x − 1) − (1/9)(x − 1)² cerca de 1."""
    p = {"A": 1.0, "alfa": 1 / 3, "K0": 1.0}
    peor = max(abs(_taylor(p, x)[1] - (1 + (x - 1) / 3 - (x - 1) ** 2 / 9)) for x in (0.8, 1.1, 1.5))
    return peor < 1e-12, f"coeficientes 1, 1/3 y −1/9 (diferencia máxima {peor:.0e})"


def _v_sydsaeter_resto():
    """Ejemplo 7.6.1: √25,01 ≈ 5,001 con error lineal menor que 10⁻⁷."""
    r = _resultados({"A": 1.0, "alfa": 0.5, "K0": 25.0, "dK": 0.01})
    ok = abs(r["aproximación lineal"] - 5.001) < 1e-12 and abs(r["error lineal"]) <= r["cota del error lineal"] <= 1e-7 * (1 + 1e-9)
    return ok, f"lineal 5,001; error {abs(r['error lineal']):.3e} ≤ cota {r['cota del error lineal']:.3e} ≤ 10⁻⁷"


def _v_orden():
    """Al dividir ΔK entre dos, el error lineal cae a la cuarta parte y el cuadrático a la octava."""
    e = [_resultados(dict(_P0, dK=d)) for d in (0.02, 0.01)]
    r1 = e[0]["error lineal"] / e[1]["error lineal"]
    r2 = e[0]["error cuadrático"] / e[1]["error cuadrático"]
    return abs(r1 - 4) < 0.02 and abs(r2 - 8) < 0.05, f"razones de error: lineal {r1:.3f} (→ 4), cuadrático {r2:.3f} (→ 8)"


def _v_cotas():
    """El resto de Lagrange acota el error en 2000 combinaciones al azar de todo el rango."""
    rng = np.random.default_rng(7)
    fallos = 0
    for _ in range(2000):
        p = {"A": rng.uniform(1, 8), "alfa": rng.uniform(0.2, 1.8), "K0": rng.uniform(2, 10), "dK": rng.uniform(-1.5, 8)}
        r = _resultados(p)
        fallos += abs(r["error lineal"]) > r["cota del error lineal"] + 1e-9
        fallos += abs(r["error cuadrático"]) > r["cota del error cuadrático"] + 1e-9
    return fallos == 0, f"{fallos} violaciones de la cota en 4000 comparaciones"


def _v_concavidad():
    """Cóncava (α < 1): la tangente queda por encima; convexa (α > 1): por debajo; α = 1: exacta."""
    e = [_resultados(dict(_P0, alfa=a))["error lineal"] for a in (0.4, 1.0, 1.6)]
    return e[0] > 0 and abs(e[1]) < 1e-12 and e[2] < 0, f"error lineal con α = 0,4; 1; 1,6: {e[0]:+.3f}, {e[1]:+.1e}, {e[2]:+.3f}"


def _v_figura():
    """La recta dibujada tiene el valor y la derivada de f en K₀; la parábola, además, la segunda derivada (diferencias)."""
    ln, K0 = _curvas(dict(_P0, K0=5.0))["lineas"], 5.0
    h = 1e-3
    nom = list(ln)
    f2 = (_f(4.0, .4, K0 + h) - 2 * _f(4.0, .4, K0) + _f(4.0, .4, K0 - h)) / h ** 2
    f1 = (_f(4.0, .4, K0 + h) - _f(4.0, .4, K0 - h)) / (2 * h)
    z = ln[nom[0]][0]
    e1 = float(np.nanmax(np.abs(ln[nom[1]][1] - (_f(4.0, .4, K0) + f1 * (z - K0)))))
    e2 = float(np.nanmax(np.abs(ln[nom[2]][1] - (_f(4.0, .4, K0) + f1 * (z - K0) + 0.5 * f2 * (z - K0) ** 2))))
    return e1 < 1e-5 and e2 < 1e-4, f"recta {e1:.0e} y parábola {e2:.0e} frente a derivadas numéricas"


MODELO = Modelo(
    id="x03", nivel=2, nombre="Aproximación de Taylor: la recta, la parábola y lo que falta",
    xlabel="Capital ($K$)", ylabel="Producción ($f$)",
    parametros=[
        Parametro("K0", _P0["K0"], 2, 10, 0.5, "Capital de partida K₀", grupo="punto", unidad="u.m.",
                  definicion="capital donde se conoce la función y sus derivadas"),
        Parametro("dK", _P0["dK"], -1.5, 8, 0.25, "Cambio del capital ΔK", grupo="punto", unidad="u.m.",
                  definicion="cuánto se aleja de K₀ el punto que se quiere aproximar"),
        Parametro("alfa", _P0["alfa"], 0.2, 1.8, 0.05, "Elasticidad α", grupo="tecnología", unidad="",
                  definicion="exponente del capital: menor que 1, rendimientos decrecientes; mayor que 1, crecientes"),
        Parametro("A", _P0["A"], 1, 8, 0.5, "Productividad A", grupo="tecnología", unidad="",
                  definicion="escala de la función de producción"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si solo se conoce el producto marginal de hoy, ¿cuánto se equivoca quien proyecta con una recta, y cuánto "
                 "mejora al añadir la curvatura?",
        contexto="Brook Taylor halló en 1715 polinomios que aproximan una función con sus derivadas en un punto; Lagrange, unos "
                 "cincuenta años después, la fórmula de lo que se deja fuera. Proyectar con el producto marginal de hoy o con "
                 "la duración de un bono (x15) es quedarse en el primer orden.",
        autores="Taylor (1715) los polinomios; Lagrange, unos cincuenta años después, la forma del resto.",
        supuestos=["f es derivable tantas veces como se necesite alrededor de K₀.",
                   "Producción de potencia A·K^α con el trabajo fijo.", "K₀ + ΔK es positivo."],
        variables=[("f(K₀ + ΔK)", "producción exacta y sus dos aproximaciones — endógenas"),
                   ("K₀, ΔK, A, α", "punto de partida, distancia y tecnología — exógenas")],
        ecuaciones=[Ecuacion(r"f(x) \approx f(a) + f'(a)\,(x - a)", "aproximación lineal",
                             "la tangente: proyecta con el producto marginal de hoy",
                             Fuente(9818, "248", 267, "Note that both f (x) and its linear approximation"), "(7.4.1)", relacion="literal",
                             notacion="x → K; a → K₀"),
                    Ecuacion(r"f(x) \approx f(a) + f'(a)\,(x - a) + \frac{1}{2} f''(a)\,(x - a)^2", "aproximación cuadrática",
                             "iguala también la curvatura: descuenta los rendimientos decrecientes",
                             Fuente(9818, "253", 272, "we have simply added the extra term in"), "(7.5.2)", relacion="literal",
                             notacion="x → K; a → K₀"),
                    Ecuacion(r"|R_{n+1}(x)| \leq \frac{M}{(n+1)!}\,|x|^{n+1}", "cota del resto",
                             "el error de la recta (n = 1) o de la parábola (n = 2) no pasa de ahí; M es el máximo de la derivada siguiente",
                             Fuente(9818, "257", 276, "suggests an upper limit for the error that results"), "(7.6.5)", relacion="literal",
                             notacion="la obra desarrolla alrededor de 0: x → K − K₀"),
                    Ecuacion(r"Y = A K^a", "función de producción",
                             "cóncava si el exponente es menor que 1, convexa si es mayor y recta si es 1",
                             Fuente(9818, "313", 332, "Examine the concavity/convexity of the production function"), "s. n.", relacion="literal",
                             notacion="a → α")],
        derivacion=[r"p(x) = c_0 + c_1 (x - a) + c_2 (x - a)^2",
                    r"p(a) = f(a), \quad p'(a) = f'(a), \quad p''(a) = f''(a)",
                    r"c_0 = f(a), \quad c_1 = f'(a), \quad c_2 = \frac{1}{2} f''(a)",
                    r"f = A K^{\alpha}: \quad f' = \alpha A K^{\alpha - 1}, \quad f'' = \alpha(\alpha - 1) A K^{\alpha - 2}",
                    r"n = 1: \quad |R_2| \leq \frac{M}{2}\,\Delta K^2"],
        intuicion="La recta supone que cada máquina más rinde lo mismo que la de hoy; la parábola supone que rinde un poco "
                  "menos cada vez, siempre al mismo ritmo. Cerca de K₀ las dos aciertan. Lejos, la parábola acaba bajando "
                  "aunque la producción nunca baje: ninguna aproximación vale lejos de su punto.",
        equilibrio="No hay equilibrio: se comparan tres formas de calcular un mismo número.",
        limitaciones=["Calibración ilustrativa.", "Más lejos de cierta distancia, la parábola puede ser peor que la recta.",
                      "La cota de Lagrange es una garantía, no el error: suele ser más grande."],
        evolucion="La recta es la derivada de x01; la condición de segundo orden de x04 es un Taylor cuadrático; x15 mide el "
                  "precio de un bono con duración (primer orden) y convexidad (segundo). Solow (m26) se linealiza así para "
                  "hallar su velocidad de convergencia.",
        graficos=[FuenteGrafica("reproduce", Fuente(9818, "248", 267, "Approximation to a function by its tangent"), "Figure 7.4.1",
                                ejes="la obra: x e y = f(x); aquí: capital K y producción f(K)",
                                como="la curva y su tangente en a = K₀; se añade el punto K₀ + ΔK"),
                  FuenteGrafica("deriva", Fuente(9818, "253", 272, "we have simply added the extra term in"), "(7.5.2)",
                                ejes="los mismos", como="la parábola de segundo orden alrededor de K₀, superpuesta a la figura 7.4.1",
                                busqueda=[9818, 313, 9821, 9814, 634, 9823])],
        fuentes=[Fuente(9818, "253", 272, "we have simply added the extra term in",
                        "la aproximación cuadrática frente a la lineal (7.5.2)"),
                 Fuente(9818, "257", 276, "is the error that results if we replace f (x) by its linear",
                        "resto de Lagrange de la aproximación lineal (7.6.4)"),
                 Fuente(9821, "190", 210, "the quadratic approximation to the curve", "la parábola que aproxima la curva")],
    ),
    escenarios=[
        Escenario("cerca", "el cambio de capital es de 0,5 y no de 6", {"dK": 0.5},
                  "Las tres cifras casi coinciden: el error lineal cae con el cuadrado de la distancia.",
                  cadena=["↓ΔK", "error lineal ∝ ΔK²", "error cuadrático ∝ ΔK³", "las tres curvas se confunden"],
                  fuente=Fuente(9818, "257", 276, "and if x is close to 0, then")),
        Escenario("crecientes", "rendimientos crecientes (α = 1,6)", {"alfa": 1.6},
                  "La curva es convexa: la recta se queda corta en lugar de pasarse.",
                  cadena=["α > 1", "f'' > 0", "la tangente queda por debajo", "la recta subestima"],
                  fuente=Fuente(9818, "313", 332, "is a convex function of K")),
        Escenario("constantes", "rendimientos constantes (α = 1)", {"alfa": 1.0},
                  "f es una recta: la aproximación lineal es exacta y la curvatura vale cero.",
                  cadena=["α = 1", "f'' = 0", "recta = parábola = función", "error nulo"],
                  fuente=Fuente(9818, "312", 331, "the function h is identical to its linear approximation about any point")),
    ],
    verificaciones=[
        Verificacion("Sydsæter et al., ejemplo 7.5.1: raíz cúbica", _v_sydsaeter_raiz),
        Verificacion("Sydsæter et al., ejemplo 7.6.1: √25,01 y su cota", _v_sydsaeter_resto),
        Verificacion("orden de los errores: cuadrado y cubo de la distancia", _v_orden),
        Verificacion("el resto de Lagrange acota el error en todo el rango", _v_cotas),
        Verificacion("el signo del error lineal es el de la concavidad", _v_concavidad),
        Verificacion("la figura: la recta es (7.4.1) y la parábola (7.5.2)", _v_figura),
    ],
)

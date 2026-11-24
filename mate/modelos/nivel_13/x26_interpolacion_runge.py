"""simuladores/mate/modelos/nivel_13/x26_interpolacion_runge.py — polinomios, nodos de Chebyshev y splines (sección XIII).

Pasar una curva por n puntos de una función conocida, de tres maneras:
  polinomio de Lagrange en nodos equidistantes   f_{n−1}(x) = Σ L_i(x)·f(x_i)                       (17.22)
  el mismo en los nodos de Chebyshev             x_i = cos((2n − 2i + 1)π/2n)
  spline cúbico natural                          una cúbica por tramo, con primera y segunda derivada continuas (18.27)
Con la función de Runge, f(x) = 1/(1 + 25x²), el primero oscila más cuanto mayor es el grado. Chapra, figuras 17.12 y 17.13.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_FINA = np.linspace(-1, 1, 1001)
_FUNCIONES = {1: lambda x: 1 / (1 + 25 * x ** 2), 2: lambda x: np.exp(-x), 3: lambda x: np.sqrt(np.abs(x))}
_FORMULA = {1: r"1/(1 + 25x^2)", 2: r"e^{-x}", 3: r"|x|^{0.5}"}


def _f(p):
    return _FUNCIONES[int(round(p["fun"]))]


def _uniformes(n):
    return np.linspace(-1, 1, n)


def _chebyshev(n):
    """Los n ceros del polinomio de Chebyshev de grado n, en orden creciente."""
    i = np.arange(1, n + 1)
    return np.cos((2 * n - 2 * i + 1) / (2 * n) * np.pi)


def _lagrange(x, y, z):
    """Polinomio de interpolación de Lagrange (17.22)-(17.23) por los puntos (x, y), evaluado en z."""
    z, s = np.atleast_1d(np.asarray(z, float)), 0.0
    for i in range(len(x)):
        o = np.delete(x, i)
        s = s + y[i] * np.prod((z[:, None] - o) / (x[i] - o), axis=1)
    return s


def _spline(x, y, z):
    """Spline cúbico natural: resuelve el sistema tridiagonal (18.27) y evalúa (18.12) en z."""
    n, h = len(x), np.diff(x)
    A, d = np.eye(n), np.zeros(n)
    for i in range(1, n - 1):
        A[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        d[i] = 3 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    c = np.linalg.solve(A, d)
    b = np.diff(y) / h - h / 3 * (2 * c[:-1] + c[1:])
    dd = np.diff(c) / (3 * h)
    z = np.atleast_1d(np.asarray(z, float))
    k = np.clip(np.searchsorted(x, z, side="right") - 1, 0, n - 2)
    t = z - x[k]
    return y[k] + b[k] * t + c[k] * t ** 2 + dd[k] * t ** 3


def _aproximaciones(p, z):
    f, n = _f(p), int(round(p["n"]))
    u, c = _uniformes(n), _chebyshev(n)
    return _lagrange(u, f(u), z), _lagrange(c, f(c), z), _spline(u, f(u), z)


def _resultados(p):
    f, n = _f(p), int(round(p["n"]))
    v = f(_FINA)
    e = [float(np.max(np.abs(a - v))) for a in _aproximaciones(p, _FINA)]
    en_x = [float(a[0]) for a in _aproximaciones(p, p["x"])]
    return {"grado del polinomio": float(n - 1), "f(x) verdadera": float(f(np.array([p["x"]]))[0]), "polinomio equidistante en x": en_x[0],
            "polinomio de Chebyshev en x": en_x[1], "spline cúbico en x": en_x[2], "error máximo equidistante": e[0],
            "error máximo de Chebyshev": e[1], "error máximo del spline": e[2]}


def _curvas(p):
    z, f = np.linspace(-1, 1, 301), _f(p)
    e, c, s = _aproximaciones(p, z)
    R, n = _resultados(p), int(round(p["n"]))
    return {"lineas": {f"${_FORMULA[int(round(p['fun']))]}$": (z, f(z), config.GRIS), "polinomio, nodos equidistantes": (z, e, config.ROJO),
                       "polinomio, nodos de Chebyshev": (z, c, config.AZUL2), "spline cúbico natural": (z, s, config.VERDE)},
            "anotacion": (f"{n} puntos: grado {n - 1}\nerror máximo: equidistante {R['error máximo equidistante']:.3g},\n"
                          f"Chebyshev {R['error máximo de Chebyshev']:.3g}, spline {R['error máximo del spline']:.3g}")}


def _ecuaciones_calibradas(p):
    n, R = int(round(p["n"])), _resultados(p)
    return [f"$f(x) = {_FORMULA[int(round(p['fun']))]}, \\quad n = {n}$",
            f"equidistantes: $x_i = -1 + 2(i-1)/{n - 1}$",
            f"Chebyshev: $x_i = \\cos\\left(\\frac{{{2 * n} - 2i + 1}}{{{2 * n}}}\\,\\pi\\right), \\quad x_1 = {_chebyshev(n)[0]:.4f}$",
            f"en $x = {p['x']:.2f}$: $f = {R['f(x) verdadera']:.4f}$, equidistante ${R['polinomio equidistante en x']:.4f}$, "
            f"Chebyshev ${R['polinomio de Chebyshev en x']:.4f}$, spline ${R['spline cúbico en x']:.4f}$"]


_P0 = {"n": 11.0, "fun": 1.0, "x": 0.95}


def _v_spline():
    """Ejemplo 18.3: con (3; 2,5), (4,5; 1), (7; 2,5) y (9; 0,5) el spline natural vale 1,102889734 en x = 5."""
    v = float(_spline(np.array([3, 4.5, 7, 9.0]), np.array([2.5, 1, 2.5, 0.5]), 5.0)[0])
    return abs(v - 1.102889734) < 5e-10, f"s₂(5) = {v:.9f}"


def _v_tabla():
    """Tabla de Romero: log₁₀ del error máximo con Chebyshev; e^{−x}, 10 nodos: −9,22; |x|^0,5: −0,47, −0,62 y −0,71."""
    z = np.linspace(-1, 1, 10001)
    e = lambda fun, n: np.log10(np.max(np.abs(_lagrange(_chebyshev(n), _FUNCIONES[fun](_chebyshev(n)), z) - _FUNCIONES[fun](z))))   # noqa: E731
    v = [e(2, 10), e(3, 10), e(3, 20), e(3, 30)]
    return np.allclose(v, [-9.22, -0.47, -0.62, -0.71], atol=0.006), ", ".join(f"{x:.2f}" for x in v)


def _v_pasa():
    """Las tres aproximaciones pasan por sus puntos y las derivadas del spline son continuas en los nudos."""
    u, c, f = _uniformes(11), _chebyshev(11), _FUNCIONES[1]
    e = max(np.max(np.abs(_lagrange(u, f(u), u) - f(u))), np.max(np.abs(_lagrange(c, f(c), c) - f(c))), np.max(np.abs(_spline(u, f(u), u) - f(u))))
    h = 1e-4
    s = lambda z: _spline(u, f(u), z)                                                                                     # noqa: E731
    k = u[1:-1]
    d1 = np.max(np.abs((s(k + h) - s(k)) / h - (s(k) - s(k - h)) / h))
    d2 = np.max(np.abs((s(k + 2 * h) - 2 * s(k + h) + s(k)) / h ** 2 - (s(k) - 2 * s(k - h) + s(k - 2 * h)) / h ** 2))
    ext = abs((s(-1 + 2 * h) - 2 * s(-1 + h) + s(-1.0))[0] / h ** 2)
    return e < 1e-12 and d1 < 5e-3 and d2 < 0.2 and ext < 0.1, f"en los puntos {e:.0e}; saltos de s' {d1:.1e} y de s'' {d2:.1e}; s'' en el extremo {ext:.1e}"


def _v_runge():
    """Al aumentar los puntos (5, 9, 13, 17, 21) el error equidistante crece siempre; el de Chebyshev y el del spline bajan siempre."""
    r = [_resultados(dict(_P0, n=n)) for n in (5.0, 9.0, 13.0, 17.0, 21.0)]
    g = lambda k: np.diff([q[k] for q in r])                                                                              # noqa: E731
    ok = np.all(g("error máximo equidistante") > 0) and np.all(g("error máximo de Chebyshev") < 0) and np.all(g("error máximo del spline") < 0)
    return ok, f"de 5 a 21 puntos: equidistante {r[0]['error máximo equidistante']:.2f} → {r[-1]['error máximo equidistante']:.1f}; " \
               f"Chebyshev {r[0]['error máximo de Chebyshev']:.2f} → {r[-1]['error máximo de Chebyshev']:.3f}"


def _v_vandermonde():
    """El polinomio de Lagrange coincide con el que sale de resolver el sistema de Vandermonde (grado 10)."""
    u = _uniformes(11)
    c = np.linalg.solve(np.vander(u), _FUNCIONES[1](u))
    e = float(np.max(np.abs(np.polyval(c, _FINA) - _lagrange(u, _FUNCIONES[1](u), _FINA))))
    return e < 1e-9, f"diferencia máxima {e:.1e}"


MODELO = Modelo(
    id="x26", nivel=13, nombre="Interpolación: polinomios, nodos de Chebyshev y splines",
    xlabel="$x$", ylabel="$f(x)$",
    parametros=[
        Parametro("n", _P0["n"], 4, 21, 1, "Número de puntos n", grupo="datos", unidad="puntos",
                  definicion="cuántos valores de la función se conocen; el polinomio tiene grado n − 1"),
        Parametro("fun", _P0["fun"], 1, 3, 1, "Función (1: Runge; 2: e⁻ˣ; 3: √|x|)", grupo="datos", unidad="",
                  definicion="la función de la que se conocen los puntos"),
        Parametro("x", _P0["x"], -1, 1, 0.05, "Punto que se interpola x", grupo="lectura", unidad="",
                  definicion="dónde se lee el valor aproximado"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si se conocen más puntos de una función, ¿por qué la curva que pasa por todos puede parecerse menos a ella?",
        contexto="En 1901 Carl Runge mostró que un polinomio por muchos puntos equidistantes puede oscilar cada vez más. Los métodos "
                 "numéricos de la economía, que guardan funciones de valor o de política en unos pocos nodos, dependen de evitarlo.",
        autores="Runge (1901); Chebyshev da nombre a los nodos. El ejemplo es de Chapra; los nodos y la tabla, de Romero Aguilar.",
        supuestos=["Los valores en los nodos se conocen sin error: se interpola, no se ajusta.", "El intervalo es [−1, 1].",
                   "El spline es natural: segunda derivada nula en los extremos."],
        variables=[("x_i, f(x_i)", "nodos y valores — datos"), ("n", "número de nodos — exógeno"), ("f̂(x)", "la curva que pasa por ellos — endógena")],
        ecuaciones=[
            Ecuacion(r"f(x) = \frac{1}{1 + 25 x^2}", "función de Runge", "suave y simple, pero difícil para un polinomio",
                     Fuente(9857, "405", 426, "que ahora se llama función de Runge"), "(17.24)", relacion="literal"),
            Ecuacion(r"f_{n-1}(x) = \sum_{i=1}^{n} L_i(x)\,f(x_i)", "polinomio de Lagrange", "el único polinomio de grado n − 1 por los n puntos",
                     Fuente(9857, "400", 421, "superior se pueden representar de forma concisa como"), "(17.22)", relacion="literal"),
            Ecuacion(r"L_i(x) = \prod_{j \neq i} \frac{x - x_j}{x_i - x_j}", "pesos de Lagrange", "valen 1 en su nodo y 0 en los demás",
                     Fuente(9857, "400", 421, "el número de puntos de datos y"), "(17.23)", relacion="literal"),
            Ecuacion(r"x_i = \frac{a+b}{2} + \frac{b-a}{2}\,\cos\left(\frac{2n - 2i + 1}{2n}\,\pi\right)", "nodos de Chebyshev",
                     "se aprietan hacia los extremos del intervalo", Fuente(8607, "22", 26, "es interpolarlo en los llamados nodos de Chebyshev"), "s. n.",
                     relacion="literal", notacion="a = −1, b = 1"),
            Ecuacion(r"s_i(x) = f_i + b_i (x - x_i) + c_i (x - x_i)^2 + d_i (x - x_i)^3", "spline cúbico", "una cúbica por tramo",
                     Fuente(9857, "419", 440, "debe ser igual al valor de la variable dependiente al"), "(18.12)", relacion="literal"),
            Ecuacion(r"h_{i-1} c_{i-1} + 2(h_{i-1} + h_i)\,c_i + h_i c_{i+1} = 3\,(f[x_{i+1}, x_i] - f[x_i, x_{i-1}])", "continuidad de s' y s''",
                     "sistema tridiagonal; en el spline natural c₁ = c_n = 0",
                     Fuente(9857, "420", 441, "se puede escribir para los nudos interiores"), "(18.25)", relacion="literal")],
        derivacion=[r"f_2(x) = \frac{(x-x_2)(x-x_3)}{(x_1-x_2)(x_1-x_3)} f(x_1) + \frac{(x-x_1)(x-x_3)}{(x_2-x_1)(x_2-x_3)} f(x_2) + \frac{(x-x_1)(x-x_2)}{(x_3-x_1)(x_3-x_2)} f(x_3)",
                    r"f_i + b_i h_i + c_i h_i^2 + d_i h_i^3 = f_{i+1}",
                    r"b_i + 2 c_i h_i + 3 d_i h_i^2 = b_{i+1}, \quad c_i + 3 d_i h_i = c_{i+1}",
                    r"d_i = \frac{c_{i+1} - c_i}{3 h_i}, \quad b_i = \frac{f_{i+1} - f_i}{h_i} - \frac{h_i}{3}\,(2 c_i + c_{i+1})"],
        intuicion="Un polinomio de grado alto es rígido: para pasar por el centro tiene que pagar en los extremos, y ahí se dispara. Apretar los "
                  "nodos hacia los extremos lo sujeta justo donde se escapa. El spline evita el problema de otra manera: usa un polinomio de "
                  "grado bajo en cada tramo y solo pide que se unan sin quiebre.",
        equilibrio="Por n puntos pasa un solo polinomio de grado n − 1; y un solo spline cúbico, una vez fijadas las dos condiciones de los extremos.",
        limitaciones=["Interpolar no es extrapolar: fuera del intervalo ninguna de las curvas es fiable.",
                      "El spline natural paga en los extremos si la segunda derivada verdadera no es cero.",
                      "Con funciones que tienen un pico (√|x|) ni los nodos de Chebyshev ni el spline convergen deprisa."],
        evolucion="Las parábolas de Simpson (x25) son interpolación de grado 2; Taylor (x03) usa un punto y sus derivadas en vez de muchos puntos. "
                  "Guardar la función valor en nodos e interpolarla es la base de la iteración de x21.",
        fuentes=[Fuente(9857, "406", 427, "el ajuste ha empeorado aún más, sobre todo en los extremos", "el grado diez frente al cuarto"),
                 Fuente(8607, "24", 28, "desaparece conforme aumenta el grado del polinomio", "consistencia con nodos de Chebyshev"),
                 Fuente(8607, "54", 60, "los errores de aproximación para funciones suave y con", "la tabla de errores"),
                 Fuente(9857, "419", 440, "conduce a lo que se denomina un spline", "el spline natural")],
        graficos=[FuenteGrafica("reproduce", Fuente(9857, "407", 428, "11 puntos muestreados de la función"), "FIGURA 17.13",
                                ejes="x (−1 a 1) y el valor de la función",
                                como="la función de Runge y el polinomio de décimo orden por 11 puntos equidistantes (con n = 5, la figura 17.12); se "
                                     "añaden el polinomio con nodos de Chebyshev y el spline cúbico natural")],
    ),
    escenarios=[
        Escenario("cinco_puntos", "solo se conocen 5 puntos", {"n": 5.0},
                  "Es el polinomio de cuarto orden: no sigue bien la función, pero se desvía menos en los extremos que el de décimo.",
                  cadena=["↓n", "↓ grado", "curva menos rígida en los extremos", "↓ oscilación", "peor ajuste en el centro"],
                  fuente=Fuente(9857, "406", 427, "el polinomio no sigue bien la función de Runge")),
        Escenario("mas_puntos", "se conocen 15 puntos", {"n": 15.0},
                  "Con más puntos, el polinomio equidistante se aleja más; con nodos de Chebyshev y con spline el error baja.",
                  cadena=["↑n", "↑ grado", "explota en los extremos", "Chebyshev: nodos apretados en los extremos", "↓ error"],
                  fuente=Fuente(9857, "405", 426, "los polinomios y la curva original diferían considerablemente")),
        Escenario("suave", "la función es e⁻ˣ, muy suave", {"fun": 2.0},
                  "Todas se confunden con la función; el polinomio de Chebyshev gana por muchas cifras al spline.",
                  cadena=["función muy suave", "un polinomio la imita bien", "los nodos de Chebyshev reparten el error", "error ínfimo"],
                  fuente=Fuente(8607, "53", 59, "una función muy suave")),
        Escenario("con_pico", "la función es √|x|, con un pico en 0", {"fun": 3.0, "n": 10.0},
                  "La derivada es infinita en 0: ningún método acierta cerca del pico y el spline llega tan lejos como Chebyshev.",
                  cadena=["pico en 0", "derivada discontinua", "Chebyshev pierde su ventaja", "el spline lo iguala"],
                  fuente=Fuente(8607, "53", 59, "o segunda derivadas, las funciones spline a veces se")),
    ],
    verificaciones=[
        Verificacion("spline: el ejemplo 18.3 de Chapra", _v_spline),
        Verificacion("nodos de Chebyshev: la tabla de errores de Romero", _v_tabla),
        Verificacion("pasan por los puntos y el spline une sin quiebre", _v_pasa),
        Verificacion("fenómeno de Runge: el error equidistante crece con n", _v_runge),
        Verificacion("Lagrange = sistema de Vandermonde", _v_vandermonde),
    ],
)

"""simuladores/mate/modelos/nivel_13/x23_raices.py — raíces de f(x) = 0: bisección, falsa posición, secante y Newton (sección XIII).

Cuatro maneras de llegar a la misma raíz y el error relativo verdadero de cada una, iteración a iteración (Chapra y Canale, cap. 5 y 6):
  bisección       x_r = (x_l + x_u)/2                                         el intervalo se parte a la mitad
  falsa posición  x_r = x_u − f(x_u)(x_l − x_u)/(f(x_l) − f(x_u))             la cuerda entre los extremos
  secante         x_{i+1} = x_i − f(x_i)(x_{i−1} − x_i)/(f(x_{i−1}) − f(x_i))  la cuerda entre los dos últimos puntos
  Newton-Raphson  x_{i+1} = x_i − f(x_i)/f'(x_i)                              la tangente
Las funciones son las de los ejemplos de la obra: f(x) = e^{−x} − x (figura 6.9) y f(x) = x¹⁰ − 1 (ejemplos 5.6 y 6.5). Reúne
también la iteración de punto fijo x_{i+1} = g(x_i) con g(x) = f(x) + x.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_N, _TOPE = 20, 500                  # iteraciones de la figura; tope al contar cuántas hacen falta
_PISO = 1e-6                         # la escala de la figura 6.9 llega a 10⁻⁶ por ciento


def _funcion(p):
    """(f, f', raíz) de la función elegida."""
    if int(round(p["fun"])) == 1:
        return (lambda x: np.exp(-x) - x), (lambda x: -np.exp(-x) - 1), 0.567143290409783873
    return (lambda x: x ** 10 - 1), (lambda x: 10 * x ** 9), 1.0


def _cerrado(f, xl, xu, n, falsa):
    """Aproximaciones x_r de la bisección o, con `falsa`, de la falsa posición."""
    s, fl, fu = [], f(xl), f(xu)
    for _ in range(n):
        xr = xu - fu * (xl - xu) / (fl - fu) if falsa else (xl + xu) / 2
        fr = f(xr)
        s.append(xr)
        if fl * fr < 0:
            xu, fu = xr, fr
        elif fl * fr > 0:
            xl, fl = xr, fr
        else:
            break
    return s


def _secante(f, xa, xb, n):
    """[x₋₁, x₀, x₁, …]; se detiene si la cuerda es horizontal o si llega a la raíz."""
    s = [xa, xb]
    for _ in range(n):
        fa, fb = f(s[-2]), f(s[-1])
        if fa == fb or fb == 0 or not np.isfinite(fa - fb):
            break
        s.append(s[-1] - fb * (s[-2] - s[-1]) / (fa - fb))
    return s


def _newton(f, d, x0, n):
    s = [x0]
    for _ in range(n):
        dx = d(s[-1])
        if dx == 0 or f(s[-1]) == 0 or not np.isfinite(dx):
            break
        s.append(s[-1] - f(s[-1]) / dx)
    return s


def _punto_fijo(f, x0, n):
    """x_{i+1} = g(x_i) con g(x) = f(x) + x; se detiene si se dispara."""
    s = [x0]
    for _ in range(n):
        x = f(s[-1]) + s[-1]
        if not abs(x) < 1e6:
            break
        s.append(x)
    return s


def _sendas(p, n):
    """{método: (aproximaciones, iteración de la primera)}."""
    f, d, _r = _funcion(p)
    return {"bisección": (_cerrado(f, p["xl"], p["xu"], n, False), 1),
            "falsa posición": (_cerrado(f, p["xl"], p["xu"], n, True), 1),
            "secante": (_secante(f, p["xl"], p["xu"], n)[2:], 1),
            "Newton-Raphson": (_newton(f, d, p["x0"], n), 0),
            "punto fijo": (_punto_fijo(f, p["x0"], n), 0)}


def _iteraciones(s, primera, es, f, r):
    """Primera iteración con error aproximado |x_i − x_{i−1}|/|x_i| menor que es (%), como en (5.2); el tope si no llega o si para
    lejos de la raíz (más de 1 % de error verdadero): el error aproximado puede ser engañoso."""
    for i in range(1, len(s)):
        if s[i] != 0 and abs((s[i] - s[i - 1]) / s[i]) * 100 < es:
            return float(i + primera) if abs(s[i] - r) / r < 0.01 else float(_TOPE)
    return float(len(s) - 1 + primera) if s and f(s[-1]) == 0 else float(_TOPE)


def _resultados(p):
    f, d, r = _funcion(p)
    s = _sendas(p, _TOPE)
    n = {k: _iteraciones(v, i0, p["es"], f, r) for k, (v, i0) in s.items()}
    h = 1e-4
    f2 = (d(r + h) - d(r - h)) / (2 * h)
    return {"raíz verdadera": r, "iteraciones de la bisección (500: no llega)": n["bisección"],
            "iteraciones de la falsa posición (500: no llega)": n["falsa posición"],
            "iteraciones de la secante (500: no llega)": n["secante"],
            "iteraciones de Newton (500: no llega)": n["Newton-Raphson"],
            "iteraciones del punto fijo (500: no llega)": n["punto fijo"],
            "|g'(raíz)| del punto fijo (menor que 1: converge)": float(abs(d(r) + 1)),
            "factor de Newton |f''/(2f')| en la raíz": float(abs(f2 / (2 * d(r)))),
            "error de la bisección en 5 iteraciones (%)": float(abs(s["bisección"][0][min(4, len(s["bisección"][0]) - 1)] - r) / r * 100)}


def _linea(s, primera, r):
    """log₁₀ del error relativo verdadero (%), iteraciones 0 a 20; por debajo de 10⁻⁶ no se dibuja, como en la figura."""
    y = np.full(_N + 1, np.nan)
    for j, x in enumerate(s):
        if j + primera > _N:
            break
        e = abs(x - r) / r * 100
        if j and e < _PISO:
            break
        y[j + primera] = np.log10(max(e, _PISO))
    if np.isnan(y).all():
        y[primera] = np.log10(_PISO)
    return y


def _curvas(p):
    _f, _d, r = _funcion(p)
    s, it, R = _sendas(p, _N + 1), np.arange(_N + 1.0), _resultados(p)
    color = {"bisección": config.AZUL2, "falsa posición": config.VERDE, "secante": config.DORADO, "Newton-Raphson": config.ROJO}
    n = lambda k: "—" if R[k] >= _TOPE else f"{R[k]:.0f}"                                      # noqa: E731
    return {"lineas": {k: (it, _linea(*s[k], r), c) for k, c in color.items()},
            "anotacion": (f"raíz {r:.6f}; criterio {p['es']:g} %\n"
                          f"bisección {n('iteraciones de la bisección (500: no llega)')}, falsa posición "
                          f"{n('iteraciones de la falsa posición (500: no llega)')},\nsecante "
                          f"{n('iteraciones de la secante (500: no llega)')}, Newton {n('iteraciones de Newton (500: no llega)')} iteraciones")}


def _ecuaciones_calibradas(p):
    f, d, r = _funcion(p)
    x1 = p["x0"] - f(p["x0"]) / d(p["x0"]) if d(p["x0"]) != 0 else None
    a, b = p["xl"], p["xu"]
    return [r"$f(x) = e^{-x} - x$" if int(round(p["fun"])) == 1 else "$f(x) = x^{10} - 1$",
            f"bisección: $x_r = ({a:.2f} + {b:.2f})/2 = {(a + b) / 2:.4f}$",
            f"cuerda: $x_r = {b:.2f} - f(x_u)(x_l - x_u)/(f(x_l) - f(x_u)) = {b - f(b) * (a - b) / (f(a) - f(b)):.5f}$",
            f"Newton: $x_1 = {p['x0']:.2f} - f(x_0)/f'(x_0) = {x1:.6g}$" if x1 is not None
            else f"Newton: $f'({p['x0']:.2f}) = 0$, no hay tangente que seguir"]


_P0 = {"fun": 1.0, "xl": 0.0, "xu": 1.0, "x0": 0.0, "es": 0.01}
_P2 = {"fun": 2.0, "xl": 0.0, "xu": 1.3, "x0": 0.5, "es": 0.01}


def _v_newton():
    """Ejemplo 6.3: 0; 0,5; 0,566311003; 0,567143165; 0,567143290."""
    s = _sendas(_P0, 4)["Newton-Raphson"][0]
    e = float(np.max(np.abs(np.array(s[1:5]) - [0.5, 0.566311003, 0.567143165, 0.567143290])))
    return e < 6e-10, f"cuatro iteraciones del ejemplo 6.3, diferencia máxima {e:.0e}"


def _v_secante():
    """Ejemplo 6.6: 0,61270; 0,56384; 0,56717; y ejemplo 6.7: con ln x desde 0,5 y 5 sale negativo (−0,10438) y diverge."""
    s = _sendas(_P0, 4)["secante"][0]
    e = float(np.max(np.abs(np.array(s[:3]) - [0.61270, 0.56384, 0.56717])))
    ln = _secante(np.log, 0.5, 5.0, 2)
    fp = _cerrado(np.log, 0.5, 5.0, 3, True)
    ok = e < 6e-6 and abs(ln[2] - 1.8546) < 6e-5 and abs(ln[3] + 0.10438) < 6e-6 and np.allclose(fp, [1.8546, 1.2163, 1.0585], atol=6e-5)
    return ok, f"ejemplo 6.6: {e:.0e}; ln x: {ln[2]:.4f} y luego {ln[3]:.5f}, fuera del dominio"


def _v_cerrados():
    """Ejemplo 5.6: x¹⁰ − 1 entre 0 y 1,3; con criterio de 0,01 %, 14 iteraciones de bisección y 39 de falsa posición."""
    s, R = _sendas(_P2, 6), _resultados(_P2)
    b = np.allclose(s["bisección"][0][:5], [0.65, 0.975, 1.1375, 1.05625, 1.015625], atol=1e-12)
    f = np.allclose(s["falsa posición"][0][:5], [0.09430, 0.18176, 0.26287, 0.33811, 0.40788], atol=6e-6)
    n = R["iteraciones de la bisección (500: no llega)"], R["iteraciones de la falsa posición (500: no llega)"]
    return b and f and n == (14.0, 39.0), f"las diez aproximaciones de la tabla; iteraciones {n[0]:.0f} y {n[1]:.0f}"


def _v_lento():
    """Ejemplo 6.5: Newton con x¹⁰ − 1 desde 0,5 salta a 51,65 y baja un 10 % por paso."""
    s = _sendas(_P2, 6)["Newton-Raphson"][0]
    return np.allclose(s[1:6], [51.65, 46.485, 41.8365, 37.65285, 33.887565], rtol=1e-5), f"x₁ = {s[1]:.2f}, x₅ = {s[5]:.4f}"


def _v_punto_fijo():
    """Ejemplo 6.1: diez iteraciones de x = e^{−x}, y el cociente de errores tiende a |g'(raíz)| = 0,567."""
    s = np.array(_sendas(_P0, 30)["punto fijo"][0])
    tabla = [1.000000, 0.367879, 0.692201, 0.500473, 0.606244, 0.545396, 0.579612, 0.560115, 0.571143, 0.564879]
    e = np.abs(s - 0.567143290409784)
    return np.allclose(s[1:11], tabla, atol=6e-7) and abs(e[21] / e[20] - 0.567143) < 1e-3, \
        f"tabla del ejemplo 6.1; cociente de errores {e[21] / e[20]:.4f}"


def _v_orden():
    """Newton: E₁ ≈ 0,18095·E₀² (ejemplo 6.4) y la bisección deja la raíz a menos de Δx⁰/2ⁿ (5.4) en todo paso."""
    R, r = _resultados(_P0), 0.567143290409784
    s = _sendas(_P0, 4)["Newton-Raphson"][0]
    c = (s[3] - r) / (s[2] - r) ** 2
    b = _sendas(_P0, 40)["bisección"][0]
    cota = all(abs(x - r) <= 1 / 2 ** (i + 1) + 1e-15 for i, x in enumerate(b))
    k = R["factor de Newton |f''/(2f')| en la raíz"]
    return abs(k - 0.18095) < 5e-6 and abs(abs(c) - k) < 2e-4 and cota, f"factor {k:.5f}, medido {abs(c):.5f}; la cota 2⁻ⁿ se cumple en 40 pasos"


MODELO = Modelo(
    id="x23", nivel=13, nombre="Raíces de una ecuación: bisección, falsa posición, secante y Newton",
    xlabel="Iteraciones ($i$)", ylabel="Error relativo verdadero: $\\log_{10}$ del porcentaje",
    parametros=[
        Parametro("fun", _P0["fun"], 1, 2, 1, "Función (1: e⁻ˣ − x; 2: x¹⁰ − 1)", grupo="problema", unidad="",
                  definicion="la ecuación f(x) = 0 que se resuelve"),
        Parametro("xl", _P0["xl"], 0, 0.5, 0.05, "Extremo inferior x_l", grupo="arranque", unidad="",
                  definicion="extremo izquierdo del intervalo y primer punto de la secante"),
        Parametro("xu", _P0["xu"], 1, 2, 0.05, "Extremo superior x_u", grupo="arranque", unidad="",
                  definicion="extremo derecho del intervalo y segundo punto de la secante"),
        Parametro("x0", _P0["x0"], 0, 2, 0.05, "Arranque de Newton x₀", grupo="arranque", unidad="",
                  definicion="punto donde se traza la primera tangente (y donde empieza el punto fijo)"),
        Parametro("es", _P0["es"], 0.0001, 1, 0.0001, "Criterio de parada εₛ", grupo="precisión", unidad="%",
                  definicion="cuánto puede cambiar, en porcentaje, la aproximación de una iteración a la siguiente al terminar"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si todos llegan a la misma raíz, ¿por qué un método necesita cuatro pasos y otro catorce, y cuándo el más rápido es "
                 "el peor?",
        contexto="Casi ninguna ecuación se despeja a mano: hay que acercarse. Los métodos cerrados encierran la raíz entre dos puntos "
                 "y nunca la pierden; los abiertos siguen una recta hacia el eje y llegan mucho antes, si llegan.",
        autores="Chapra y Canale reúnen los métodos; la fórmula de la tangente lleva los nombres de Newton y Raphson.",
        supuestos=["f es continua y, para Newton, derivable.", "f(x_l) y f(x_u) tienen signos opuestos: hay una raíz entre ambos.",
                   "El error verdadero se puede medir porque la raíz se conoce; en la práctica solo se ve el error aproximado."],
        variables=[("x_r, x_{i+1}", "la aproximación de cada paso — endógena"), ("x_l, x_u, x_0", "puntos de arranque — exógenos"),
                   ("ε_s", "criterio de parada — exógeno")],
        ecuaciones=[
            Ecuacion(r"x_r = \frac{x_l + x_u}{2}", "bisección", "el punto medio del intervalo que encierra la raíz",
                     Fuente(9856, "114", 139, "Una aproximación de la raíz xr se determina mediante"), "s. n.", relacion="literal"),
            Ecuacion(r"x_r = x_u - \frac{f(x_u)\,(x_l - x_u)}{f(x_l) - f(x_u)}", "falsa posición",
                     "donde la recta que une los dos extremos corta al eje",
                     Fuente(9856, "120", 145, "La intersección de esta línea con el eje de las x"), "(5.7)", relacion="literal"),
            Ecuacion(r"x_{i+1} = x_i - \frac{f(x_i)}{f'(x_i)}", "Newton-Raphson", "donde la tangente corta al eje",
                     Fuente(9856, "135", 160, "la cual se conoce como fórmula de Newton-Raphson"), "(6.6)", relacion="literal"),
            Ecuacion(r"x_{i+1} = x_i - \frac{f(x_i)\,(x_{i-1} - x_i)}{f(x_{i-1}) - f(x_i)}", "secante",
                     "la tangente se sustituye por la cuerda entre los dos últimos puntos",
                     Fuente(9856, "140", 165, "es la fórmula para el método de la secante"), "(6.7)", relacion="literal"),
            Ecuacion(r"x_{i+1} = g(x_i)", "punto fijo", "se despeja x a un lado y se repite",
                     Fuente(9856, "131", 156, "en función del valor anterior de x"), "(6.2)", relacion="literal",
                     notacion="g(x) = f(x) + x: «sumando x a cada lado de la ecuación original»"),
            Ecuacion(r"E_{t,i+1} \cong \frac{-f''(x_r)}{2 f'(x_r)}\,E_{t,i}^2", "convergencia cuadrática de Newton",
                     "el error nuevo es proporcional al cuadrado del anterior",
                     Fuente(9856, "137", 162, "A este comportamiento se le llama convergencia cuadráti"), "(C6.2.6)", relacion="literal"),
            Ecuacion(r"E_a^n = \frac{\Delta x^0}{2^n}", "error de la bisección", "cada paso divide el intervalo en dos",
                     Fuente(9856, "118", 143, "la fórmula general que relaciona el"), "(5.4)",
                     relacion="literal")],
        derivacion=[r"f'(x_i) = \frac{f(x_i) - 0}{x_i - x_{i+1}} \Rightarrow x_{i+1} = x_i - \frac{f(x_i)}{f'(x_i)}",
                    r"f'(x_i) \cong \frac{f(x_{i-1}) - f(x_i)}{x_{i-1} - x_i} \Rightarrow x_{i+1} = x_i - \frac{f(x_i)(x_{i-1} - x_i)}{f(x_{i-1}) - f(x_i)}",
                    r"0 = f(x_i) + f'(x_i)(x_{i+1} - x_i)",
                    r"0 = f(x_i) + f'(x_i)(x_r - x_i) + \frac{f''(\xi)}{2!}(x_r - x_i)^2",
                    r"0 = f'(x_i)\,E_{t,i+1} + \frac{f''(\xi)}{2!}\,E_{t,i}^2",
                    r"x_r - x_{i+1} = g'(\xi)(x_r - x_i) \Rightarrow E_{t,i+1} = g'(\xi)\,E_{t,i}"],
        intuicion="La bisección solo mira el signo de f y gana un bit por paso. Las cuerdas y la tangente miran además cuánto vale f o cómo "
                  "se inclina: aprovechan más información y, si la curva se parece a una recta, llegan antes. La tangente duplica, cerca de la "
                  "raíz, las cifras correctas en cada paso. Lejos de la raíz esa información engaña.",
        equilibrio="El punto fijo de cada iteración es la raíz. Si |g'| es menor que 1 cerca de ella, los errores se encogen; si es mayor, crecen.",
        limitaciones=["Newton puede saltar lejos si la pendiente es casi nula, y se queda sin paso si es cero.",
                      "La falsa posición deja fijo un extremo cuando f se curva mucho, y entonces es más lenta que la bisección.",
                      "La secante no encierra la raíz: puede salirse del dominio, como con ln x en el ejemplo 6.7.",
                      "El error aproximado puede engañar: una parada con más de 1 % de error verdadero se cuenta como no llegar.",
                      "El eje vertical es el logaritmo del porcentaje; los errores menores que una millonésima de 1 % no se dibujan."],
        evolucion="Aplicar Newton a f' = 0 es optimizar (x24). La tangente es la aproximación de primer orden de x03; la tasa interna de "
                  "retorno de x14 se halla así.",
        fuentes=[Fuente(9856, "143", 168, "cuando converge lo hace más rápido que el método de la falsa posición", "secante frente a falsa posición"),
                 Fuente(9856, "123", 148, "ciertos casos donde el método de bisección ofrece mejores resultados", "el ejemplo 5.6"),
                 Fuente(9856, "138", 163, "la técnica converge a la raíz verdadera", "el ejemplo 6.5")],
        graficos=[FuenteGrafica("reproduce", Fuente(9856, "143", 168, "para los métodos que determinan las raíces de"), "FIGURA 6.9",
                                ejes="iteraciones (0 a 20) y error relativo porcentual verdadero en escala logarítmica (aquí, su log₁₀)",
                                como="bisección, falsa posición, secante y Newton-Raphson para f(x) = e^{−x} − x desde 0 y 1, hasta 10⁻⁶ %")],
    ),
    escenarios=[
        Escenario("potencia", "la función es x¹⁰ − 1, entre 0 y 1,3, y Newton empieza en 0,5", dict(_P2),
                  "La curva es casi plana y luego casi vertical: la cuerda deja fijo el extremo derecho y la tangente salta a 51,65. "
                  "La bisección, que solo mira signos, gana a todas.",
                  cadena=["curvatura fuerte", "la cuerda corta siempre cerca de x_l", "x_u no se mueve", "la tangente en 0,5 es casi horizontal",
                          "salto a 51,65", "la bisección llega antes"],
                  fuente=Fuente(9856, "123", 148, "Un caso en el que la bisección es preferible a la falsa posición")),
        Escenario("intervalo_doble", "el intervalo inicial es el doble de ancho (x_u = 2)", {"xu": 2.0},
                  "La bisección paga una sola iteración más por duplicar el intervalo: el error se parte a la mitad en cada paso.",
                  cadena=["↑ Δx⁰ al doble", "error inicial doble", "cada paso lo divide entre 2", "una iteración más"],
                  fuente=Fuente(9856, "118", 143, "Debido a que en cada iteración se reduce el error")),
        Escenario("mas_cifras", "se pide cien veces más precisión (0,0001 %)", {"es": 0.0001},
                  "A Newton le basta, a lo más, un paso extra porque duplica las cifras correctas en cada iteración; la bisección necesita varios.",
                  cadena=["↓ ε_s", "E nuevo ∝ E² en Newton", "cifras correctas al doble por paso", "casi sin costo", "la bisección gana un bit por paso"],
                  fuente=Fuente(9856, "137", 162, "decimales correctas aproximadamente se duplica en cada itera")),
    ],
    verificaciones=[
        Verificacion("Newton: el ejemplo 6.3 de Chapra y Canale", _v_newton),
        Verificacion("secante: los ejemplos 6.6 y 6.7", _v_secante),
        Verificacion("bisección y falsa posición: el ejemplo 5.6, 14 y 39 iteraciones", _v_cerrados),
        Verificacion("Newton lento: el ejemplo 6.5", _v_lento),
        Verificacion("punto fijo: el ejemplo 6.1 y su convergencia lineal", _v_punto_fijo),
        Verificacion("órdenes: cuadrático en Newton, 2⁻ⁿ en la bisección", _v_orden),
    ],
)

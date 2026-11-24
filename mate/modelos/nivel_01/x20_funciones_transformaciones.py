"""simuladores/mate/modelos/nivel_01/x20_funciones_transformaciones.py — las funciones básicas y cómo se mueven sus gráficas (sección I).

Seis funciones (recta, parábola, raíz, hipérbola, exponencial y logaritmo) y las transformaciones de la tabla 5.1.1 de
Sydsæter, Hammond, Strøm y Carvajal, aplicadas una tras otra como en el ejemplo 5.1.2:
  f(x)  →  k·f(x)  →  k·f(x + h)  →  k·f(x + h) + c
k estira o encoge en vertical (y refleja si es negativo), h corre la gráfica h unidades a la izquierda y c la sube c unidades.
Reúne: función, dominio, recta, parábola, potencia, hipérbola, exponencial, logaritmo, inversa, transformaciones y desplazamientos.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_F = {1: lambda x: x, 2: lambda x: x ** 2, 3: np.sqrt, 4: lambda x: 1 / x, 5: np.exp, 6: np.log}
_TEX = {1: "{}", 2: "({})^2", 3: "\\sqrt{{{}}}", 4: "1/({})", 5: "e^{{{}}}", 6: "\\ln({})"}
_VENTANA = 8.0                                        # lo que se sale de la ventana no se dibuja


def _f(p, u):
    """La función elegida en u; fuera de su dominio, o fuera de la ventana al dibujar, no hay valor."""
    n, u = int(round(p["fun"])), np.asarray(u, float)
    with np.errstate(all="ignore"):
        y = _F[n](u)
    if n in (3, 6):
        y = np.where(u > 0, y, 0.0 if n == 3 else np.nan)
        y = np.where(u < 0, np.nan, y)
    return np.where(np.isfinite(y), y, np.nan)


def _y(p, x):
    return p["k"] * _f(p, np.asarray(x, float) + p["h"]) + p["c"]


def _expr(p, dentro):
    """La fórmula con su variable: x² en vez de (x)²."""
    s = _TEX[int(round(p["fun"]))].format(dentro)
    return s.replace("(x)", "x")


def _con_signo(v):
    return f"{v:+g}".replace("+", "+ ").replace("-", "- ")


def _nombres(p):
    k = {1.0: "", -1.0: "-"}.get(p["k"], f"{p['k']:g}\\,")
    f0, f1 = _expr(p, "x"), _expr(p, f"x {_con_signo(p['h'])}" if p["h"] else "x")
    return (f"$y = {f0}$", f"$y = {k}{f0}$", f"$y = {k}{f1}$", f"$y = {k}{f1}" + (f" {_con_signo(p['c'])}$" if p["c"] else "$"))


def _resultados(p):
    f = lambda u: float(_f(p, u))                                                                      # noqa: E731
    return {"f(1), el punto (1, f(1)) de la curva original": f(1.0), "abscisa a la que va: 1 − h": 1.0 - p["h"],
            "ordenada a la que va: k·f(1) + c": p["k"] * f(1.0) + p["c"], "x donde el argumento es cero: −h": 0.0 - p["h"],
            "y cuando el argumento pasa a 2": p["k"] * f(2.0) + p["c"],
            "cambio de y al pasar el argumento de 1 a 2": p["k"] * (f(2.0) - f(1.0)),
            "cambio de y al pasar el argumento de 2 a 3": p["k"] * (f(3.0) - f(2.0)),
            "subida vertical c": p["c"]}


def _curvas(p):
    x = np.linspace(-7, 7, 1401)
    v = lambda y: np.where(np.abs(y) <= _VENTANA, y, np.nan)                                           # noqa: E731
    pasos = (_f(p, x), p["k"] * _f(p, x), p["k"] * _f(p, x + p["h"]), _y(p, x))
    colores = (config.GRIS, config.DORADO, config.VERDE, config.ROJO)
    lineas = {}
    for etq, y, c in zip(_nombres(p), pasos, colores):
        lineas[etq] = (x, v(y), c)                    # si un paso no cambia nada, su curva es la anterior
    R = _resultados(p)
    q = (R["abscisa a la que va: 1 − h"], R["ordenada a la que va: k·f(1) + c"])
    puntos = [(1.0, float(_f(p, 1.0)), "A")] + ([(*q, "A'")] if abs(q[1]) <= _VENTANA and abs(q[0] - 1) + abs(q[1] - _f(p, 1.0)) > 0.4 else [])
    return {"lineas": lineas, "puntos": puntos,
            "anotacion": (f"$A = (1, {float(_f(p, 1.0)):.2f}) \\to A' = ({q[0]:g}, {q[1]:.2f})$\n"
                          f"el argumento es cero en $x = {-p['h'] + 0.0:g}$")}


def _ecuaciones_calibradas(p):
    n = _nombres(p)
    return [n[0], f"{n[3]}, con $k = {p['k']:g}$, $h = {p['h']:g}$, $c = {p['c']:g}$",
            f"$y(1 - h) = {p['k']:g} \\cdot f(1) {_con_signo(p['c'])} = {p['k'] * float(_f(p, 1.0)) + p['c']:.3f}$"]


_P0 = {"fun": 2.0, "k": -1.0, "h": 2.0, "c": 2.0}


def _v_sydsaeter():
    """Ejemplo 5.1.2: y = 2 − (x + 2)² y, con la hipérbola, y = 1/(x − 2) + 3."""
    x = np.linspace(-6, 6, 25)
    a = np.max(np.abs(_y(_P0, x) - (2 - (x + 2) ** 2)))
    x2 = x[x != 2]
    b = np.max(np.abs(_y({"fun": 4.0, "k": 1.0, "h": -2.0, "c": 3.0}, x2) - (1 / (x2 - 2) + 3)))
    return max(a, b) < 1e-12, f"parábola {a:.0e}, hipérbola {b:.0e}"


def _v_reglas():
    """Tabla 5.1.1 sobre las curvas dibujadas: subir c, correr h a la izquierda y estirar k, comparadas punto a punto."""
    peor = 0.0
    for n in range(1, 7):
        p = {"fun": float(n), "k": -1.5, "h": 2.0, "c": 1.0}
        (x, f0, _c0), (_x1, f1, _c1), (_x2, f2, _c2), (_x3, f3, _c3) = _curvas(p)["lineas"].values()
        d = int(round(2.0 / (x[1] - x[0])))                                  # correr 2 a la izquierda = adelantar d puntos
        for a, b in ((f1, -1.5 * f0), (f2[:-d], f1[d:]), (f3, f2 + 1.0)):
            e = np.abs(a - b)
            peor = max(peor, float(np.nanmax(e)))
    return peor < 1e-9, f"seis funciones, tres reglas: diferencia máxima {peor:.0e}"


def _v_inversa():
    """(4.10.2): ln eˣ = x y e^{ln x} = x, y la gráfica de una es la de la otra reflejada: el punto (a, b) pasa a (b, a)."""
    base = {"k": 1.0, "h": 0.0, "c": 0.0}
    x = np.linspace(-1.5, 2.0, 60)
    y = _y(dict(base, fun=5.0), x)
    e = float(np.max(np.abs(_y(dict(base, fun=6.0), y) - x)))
    return e < 1e-12, f"el logaritmo deshace la exponencial: {e:.0e}"


def _v_formas():
    """Al pasar el argumento de 1 a 2 y de 2 a 3: la recta crece lo mismo, la parábola y e^x cada vez más (e^x, por el factor e) y
    la raíz y el logaritmo cada vez menos; en el logaritmo duplicar el argumento suma siempre ln 2."""
    d = {}
    for n in range(1, 7):
        R = _resultados({"fun": float(n), "k": 1.0, "h": 0.0, "c": 0.0})
        d[n] = (R["cambio de y al pasar el argumento de 1 a 2"], R["cambio de y al pasar el argumento de 2 a 3"])
    ln = {"fun": 6.0, "k": 1.0, "h": 0.0, "c": 0.0}
    doble = [float(_y(ln, 2 * u) - _y(ln, u)) for u in (0.5, 1.0, 3.0)]
    ok = abs(d[1][0] - d[1][1]) < 1e-12 and d[2][1] > d[2][0] and abs(d[5][1] / d[5][0] - np.e) < 1e-12 and d[3][1] < d[3][0] and d[6][1] < d[6][0]
    return ok and np.allclose(doble, np.log(2)), f"e^x: cociente de cambios {d[5][1] / d[5][0]:.4f}; ln 2u − ln u = {doble[0]:.4f}"


def _v_dominio():
    """La raíz y el logaritmo solo existen donde el argumento no es negativo: a la izquierda de −h no hay curva."""
    x = np.linspace(-7, 7, 1401)
    ok = all(np.all(np.isnan(_y({"fun": n, "k": 1.0, "h": 2.0, "c": 0.0}, x[x < -2.005]))) and
             np.all(np.isfinite(_y({"fun": n, "k": 1.0, "h": 2.0, "c": 0.0}, x[x > -1.995]))) for n in (3.0, 6.0))
    return ok, "con h = 2, el dominio empieza en x = −2"


MODELO = Modelo(
    id="x20", nivel=1, nombre="Funciones básicas: estirar, reflejar y desplazar una gráfica",
    xlabel="$x$", ylabel="$y$",
    parametros=[
        Parametro("fun", _P0["fun"], 1, 6, 1, "Función: x, x², √x, 1/x, eˣ, ln x", grupo="función", unidad="",
                  definicion="la función de partida: 1 recta, 2 parábola, 3 raíz, 4 hipérbola, 5 exponencial, 6 logaritmo"),
        Parametro("k", _P0["k"], -2, 2, 0.25, "Factor vertical k", grupo="transformación", unidad="",
                  definicion="por cuánto se multiplica la función: estira, encoge y, si es negativo, refleja en el eje x"),
        Parametro("h", _P0["h"], -4, 4, 0.5, "Desplazamiento horizontal h", grupo="transformación", unidad="",
                  definicion="cuánto se suma a x antes de aplicar la función: corre la gráfica h unidades a la izquierda"),
        Parametro("c", _P0["c"], -4, 4, 0.5, "Desplazamiento vertical c", grupo="transformación", unidad="",
                  definicion="cuánto se suma al resultado: sube la gráfica c unidades"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si a x se le suman 2 antes de elevar al cuadrado, ¿por qué la parábola se corre a la izquierda y no a la derecha?",
        contexto="La economía habla con unas pocas formas: la recta de una demanda simple, la parábola de un ingreso, la exponencial de lo que "
                 "crece a tasa fija, el logaritmo que la deshace. Un yacimiento nuevo corre la oferta de petróleo y "
                 "una mejora técnica sube la función de producción y baja la de costos: son curvas que se desplazan.",
        autores="Sydsæter, Hammond, Strøm y Carvajal ordenan las reglas; el símbolo e es de Euler.",
        supuestos=["Funciones de una variable real.", "La raíz se toma para argumentos no negativos y el logaritmo para argumentos positivos.",
                   "Las transformaciones se aplican en orden: primero k, después h y al final c."],
        variables=[("x, y", "variable y valor de la función"), ("k, h, c", "transformación — exógenas")],
        ecuaciones=[
            Ecuacion(r"y = f(x) + c", "subir o bajar", "la gráfica sube c unidades si c es positivo",
                     Fuente(9818, "153", 172, "the graph is moved upwards by c units if"), "(i)", relacion="literal"),
            Ecuacion(r"y = f(x + h)", "correr a los lados", "la gráfica va a la izquierda si lo sumado es positivo",
                     Fuente(9818, "153", 172, "the graph is moved c units to the left if"), "(ii)", relacion="literal", notacion="c → h"),
            Ecuacion(r"y = k f(x)", "estirar o encoger", "si el factor es negativo, además refleja en el eje x",
                     Fuente(9818, "153", 172, "the graph is stretched vertically if"), "(iii)", relacion="literal", notacion="c → k"),
            Ecuacion(r"y = k\,f(x + h) + c", "las tres juntas", "una función compuesta: primero x + h, después f, después el estirón y la subida",
                     Fuente(9818, "153", 172, "Then move this new graph 2 units to the left"), "s. n.", relacion="algebra",
                     pasos="se aplican (iii) con factor k, (ii) con h y (i) con c, una tras otra, como el ejemplo 5.1.2 hace con k = −1, h = 2 y c = 2"),
            Ecuacion(r"\ln e^x = x, \quad x = e^{\ln x}", "funciones inversas", "el logaritmo deshace la exponencial",
                     Fuente(9818, "142", 161, "The box below displays some basic properties"), "(4.10.2)", relacion="literal"),
            Ecuacion(r"f(x) = A a^x", "exponencial", "a es el factor por el que cambia f cuando x aumenta en 1",
                     Fuente(9818, "139", 158, "is the factor by which"), "s. n.", relacion="literal", notacion="aquí A = 1 y a = e")],
        derivacion=[r"y = x^2 \;\to\; y = -x^2 \;\to\; y = -(x+2)^2 \;\to\; y = 2 - (x+2)^2",
                    r"(a,\,f(a)) \;\to\; (a,\,k f(a)) \;\to\; (a - h,\,k f(a)) \;\to\; (a - h,\,k f(a) + c)",
                    r"y = 1/x \;\to\; y = 1/(x-2) \;\to\; y = 1/(x-2) + 3"],
        intuicion="Lo que se suma fuera de la función mueve el resultado: sube o baja. Lo que se suma dentro adelanta la x: el valor que antes "
                  "salía en 2 ahora sale en 0, y la curva entera llega antes, o sea, se corre a la izquierda.",
        equilibrio="Las tres operaciones no cambian la forma de la curva, solo su posición, su escala vertical y su orientación. Cada punto "
                   "(a, f(a)) va al punto (a − h, k·f(a) + c).",
        limitaciones=["No se incluye el cambio de escala horizontal ni la reflexión en el eje vertical, la regla (iv) de la tabla.",
                      "Lo que sale de la ventana (más de 8 unidades hacia arriba o hacia abajo) no se dibuja.",
                      "Si un paso no cambia nada (k = 1, h = 0 o c = 0), su curva queda encima de la anterior."],
        evolucion="La pendiente de estas curvas es la derivada (x01); su curvatura, x03 y x04. La oferta que se desplaza está en u02, el costo "
                  "en u12 y lo que crece a tasa fija, en x13.",
        fuentes=[Fuente(9818, "151", 170, "Adopting an improved technology in the production", "una mejora técnica como desplazamiento"),
                 Fuente(9818, "135", 154, "The shape of the graph depends crucially on", "la forma de la potencia según el exponente"),
                 Fuente(9818, "144", 163, "It can be obtained by reﬂecting the graph of Fig", "el logaritmo como reflejo de la exponencial")],
        graficos=[FuenteGrafica("reproduce", Fuente(9818, "153", 172, "Finally, raise this new graph by 2 units"), "Figure 5.1.6",
                                ejes="x en el horizontal e y en el vertical",
                                como="las cuatro curvas de la figura: x², −x², −(x + 2)² y 2 − (x + 2)²; con otras funciones, los mismos pasos")],
    ),
    escenarios=[
        Escenario("hiperbola", "la función es 1/x, corrida 2 a la derecha y subida 3", {"fun": 4.0, "k": 1.0, "h": -2.0, "c": 3.0},
                  "El 2 que se resta dentro corre la hipérbola a la derecha y el 3 de fuera la sube: la curva se rompe en x = 2 y se acerca a y = 3.",
                  cadena=["h = −2", "todo ocurre 2 unidades después", "c = 3", "todo sube 3", "se rompe en x = 2"],
                  fuente=Fuente(9818, "153", 172, "Moving this graph 2 units to the right")),
        Escenario("raiz_estirada", "la función es √x multiplicada por 2", {"fun": 3.0, "k": 2.0, "h": 0.0, "c": 0.0},
                  "Cada ordenada se duplica: la curva se estira hacia arriba desde el eje y el punto (1, 1) va a (1, 2).",
                  cadena=["k = 2", "y al doble en cada x", "el cero no se mueve", "curva estirada"],
                  fuente=Fuente(9818, "152", 171, "is obtained by stretching the graph of f vertically upwards by a")),
        Escenario("raiz_reflejada", "la función es √x multiplicada por −1", {"fun": 3.0, "k": -1.0, "h": 0.0, "c": 0.0},
                  "El signo refleja la curva en el eje x: lo que crecía ahora decrece, con la misma curvatura al revés.",
                  cadena=["k = −1", "cada y cambia de signo", "reflejo en el eje x"],
                  fuente=Fuente(9818, "152", 171, "about the x-axis")),
        Escenario("raiz_corrida", "la función es √(x + 2)", {"fun": 3.0, "k": 1.0, "h": 2.0, "c": 0.0},
                  "Sumar 2 dentro corre la curva 2 unidades a la izquierda: ahora empieza en x = −2.",
                  cadena=["h = 2", "x + 2 llega antes a cada valor", "dominio desde −2", "curva a la izquierda"],
                  fuente=Fuente(9818, "152", 171, "two units to the left")),
    ],
    verificaciones=[
        Verificacion("el ejemplo 5.1.2 de Sydsæter et al.", _v_sydsaeter),
        Verificacion("las reglas (i) a (iii) sobre las curvas dibujadas", _v_reglas),
        Verificacion("exponencial y logaritmo son inversas", _v_inversa),
        Verificacion("las formas: cambios iguales, crecientes o decrecientes", _v_formas),
        Verificacion("dominio de la raíz y del logaritmo", _v_dominio),
    ],
)

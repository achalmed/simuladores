"""simuladores/mate/modelos/nivel_05/x07_gradiente_hessiana.py — gradiente, curvas de nivel y hessiana (sección V).

¿Hacia dónde conviene mover dos decisiones a la vez, y cuándo el punto crítico es una cima? Beneficio de una empresa que
elige publicidad x y calidad y, medido desde su punto crítico (5, 5):
  f(x, y) = 100 + ½·[A(x−5)² + 2B(x−5)(y−5) + C(y−5)²]
  ∇f = (f_x, f_y): dirección de máximo aumento, perpendicular a la curva de nivel
  H = [[A, B], [B, C]]: cóncava si A < 0 y AC − B² > 0; mínimo si A > 0 y AC − B² > 0; punto silla si AC − B² < 0
Reúne: gradiente, curvas de nivel, forma cuadrática y sus valores propios, concavidad, punto silla.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_CX, _CY, _F0 = 5.0, 5.0, 100.0            # punto crítico y valor en él


def _f(p, x, y):
    u, v = x - _CX, y - _CY
    return _F0 + 0.5 * (p["A"] * u ** 2 + 2 * p["B"] * u * v + p["C"] * v ** 2)


def _gradiente(p, x, y):
    u, v = x - _CX, y - _CY
    return p["A"] * u + p["B"] * v, p["B"] * u + p["C"] * v


def _autovalores(p):
    m, d = (p["A"] + p["C"]) / 2, np.hypot((p["A"] - p["C"]) / 2, p["B"])
    return m - d, m + d


def _tipo(p):
    det, l1, l2 = p["A"] * p["C"] - p["B"] ** 2, *_autovalores(p)
    if det > 1e-9:
        return "máximo (cóncava)" if l2 < 0 else "mínimo (convexa)"
    if det < -1e-9:
        return "punto silla (indefinida)"
    return "semidefinida: la prueba no decide" if max(abs(l1), abs(l2)) > 1e-9 else "plana"


def _nivel(p, k, radio=4.8):
    """Curva f = F0 + k en polares desde el punto crítico: r² = 2k/q(θ), donde tenga sentido."""
    t = np.linspace(0, 2 * np.pi, 1441)
    q = p["A"] * np.cos(t) ** 2 + 2 * p["B"] * np.sin(t) * np.cos(t) + p["C"] * np.sin(t) ** 2
    with np.errstate(all="ignore"):
        r = np.sqrt(np.where(q * k > 0, 2 * k / q, np.nan))
    r = np.where(r <= radio, r, np.nan)
    return _CX + r * np.cos(t), _CY + r * np.sin(t)


def _resultados(p):
    x, y = p["x0"], p["y0"]
    gx, gy = _gradiente(p, x, y)
    l1, l2 = _autovalores(p)
    return {"beneficio en P": _f(p, x, y), "f_x en P": gx, "f_y en P": gy, "rapidez máxima |∇f|": float(np.hypot(gx, gy)),
            "determinante AC − B²": p["A"] * p["C"] - p["B"] ** 2, "valor propio menor": l1, "valor propio mayor": l2,
            "beneficio en el punto crítico": _F0}


def _curvas(p):
    x, y = p["x0"], p["y0"]
    gx, gy = _gradiente(p, x, y)
    n = float(np.hypot(gx, gy))
    k = _f(p, x, y) - _F0
    lineas = {}
    for nombre, kk, color in (("curva de nivel por $P$", k, config.AZUL2), ("otra curva de nivel", k / 3, config.CIAN)):
        xs, ys = _nivel(p, kk)
        if np.isfinite(xs).sum() > 2:
            lineas[nombre] = (xs, ys, color)
    if n > 1e-9:
        ux, uy = gx / n, gy / n
        lineas["gradiente en $P$"] = (np.array([x, x + 1.8 * ux]), np.array([y, y + 1.8 * uy]), config.ROJO)
        lineas["tangente a la curva de nivel"] = (np.array([x - 1.8 * uy, x + 1.8 * uy]),
                                                  np.array([y + 1.8 * ux, y - 1.8 * ux]), config.VERDE)
    if not lineas:
        lineas["punto crítico"] = (np.array([_CX]), np.array([_CY]), config.AZUL2)
    return {"lineas": lineas, "puntos": [(x, y, "$P$"), (_CX, _CY, "crítico")],
            "anotacion": (f"{_tipo(p)}\n$AC - B^2 = {p['A'] * p['C'] - p['B'] ** 2:.2f}$\n"
                          f"$\\nabla f(P) = ({gx:.2f},\\, {gy:.2f})$")}


def _ecuaciones_calibradas(p):
    gx, gy = _gradiente(p, p["x0"], p["y0"])
    l1, l2 = _autovalores(p)
    nivel = f"y' = -\\frac{{{gx:.2f}}}{{{gy:.2f}}} = {-gx / gy:.2f}" if abs(gy) > 1e-9 else "f_y = 0"
    return [f"$f = 100 + \\frac{{1}}{{2}}\\,[{p['A']:.2f}\\,u^2 {2 * p['B']:+.2f}\\,uv {p['C']:+.2f}\\,v^2], \\quad u = x - 5, \\, v = y - 5$",
            f"$\\nabla f({p['x0']:.1f},\\, {p['y0']:.1f}) = ({gx:.2f},\\, {gy:.2f}), \\quad {nivel}$",
            f"$|H| = {p['A'] * p['C'] - p['B'] ** 2:.2f}, \\quad \\lambda_1 = {l1:.2f}, \\quad \\lambda_2 = {l2:.2f}$"]


_P0 = {"A": -2.0, "B": 0.5, "C": -1.0, "x0": 3.0, "y0": 3.5}


def _v_direccion():
    """Entre 3600 direcciones, la de mayor aumento es la del gradiente, con rapidez |∇f|; a 90° el valor no cambia."""
    h, t = 1e-6, np.linspace(0, 2 * np.pi, 3601)
    x, y = 3.0, 3.5
    der = (_f(_P0, x + h * np.cos(t), y + h * np.sin(t)) - _f(_P0, x - h * np.cos(t), y - h * np.sin(t))) / (2 * h)
    gx, gy = _gradiente(_P0, x, y)
    ang = np.arctan2(gy, gx) % (2 * np.pi)
    perp = (_f(_P0, x - h * gy, y + h * gx) - _f(_P0, x + h * gy, y - h * gx)) / (2 * h)
    ok = abs(t[np.argmax(der)] - ang) < 2e-3 and abs(der.max() - np.hypot(gx, gy)) < 1e-5 and abs(perp) < 1e-6
    return ok, f"mejor dirección {np.degrees(t[np.argmax(der)]):.1f}° = gradiente {np.degrees(ang):.1f}°; perpendicular: {perp:.0e}"


def _v_nivel():
    """Los puntos de la curva de nivel dibujada tienen el mismo valor que P, en los tres tipos de punto crítico."""
    peor = 0.0
    for c in ({}, {"B": 2.0}, {"A": 2.0, "C": 1.0}):
        p = dict(_P0, **c)
        k = _f(p, p["x0"], p["y0"]) - _F0
        xs, ys = _nivel(p, k)
        peor = max(peor, float(np.nanmax(np.abs(_f(p, xs, ys) - _F0 - k))))
    return peor < 1e-9, f"diferencia máxima a lo largo de la curva: {peor:.1e}"


def _v_definida():
    """Los signos de los valores propios (numpy) y la prueba A, AC − B² clasifican igual 5000 hessianas."""
    rng, malos = np.random.default_rng(2), 0
    for A, B, C in rng.uniform(-4, 4, (5000, 3)):
        l1, l2 = np.linalg.eigvalsh([[A, B], [B, C]])
        a1, a2 = _autovalores({"A": A, "B": B, "C": C})
        t = _tipo({"A": A, "B": B, "C": C})
        esperado = "máximo (cóncava)" if l2 < 0 else "mínimo (convexa)" if l1 > 0 else "punto silla (indefinida)"
        malos += t != esperado or abs(l1 - a1) > 1e-9 or abs(l2 - a2) > 1e-9
    return malos == 0, f"{malos} discrepancias en 5000 matrices"


def _v_sydsaeter():
    """Ejemplo 17.1.4: π = 12K^½L^¼ − 1,2K − 0,6L; punto crítico K = L = 625 con hessiana definida negativa."""
    f = lambda K, L: 12 * K ** 0.5 * L ** 0.25 - 1.2 * K - 0.6 * L                            # noqa: E731
    h, z = 0.5, 625.0
    g = [(f(z + h, z) - f(z - h, z)) / (2 * h), (f(z, z + h) - f(z, z - h)) / (2 * h)]
    A = (f(z + h, z) - 2 * f(z, z) + f(z - h, z)) / h ** 2
    C = (f(z, z + h) - 2 * f(z, z) + f(z, z - h)) / h ** 2
    B = (f(z + h, z + h) - f(z + h, z - h) - f(z - h, z + h) + f(z - h, z - h)) / (4 * h ** 2)
    return max(map(abs, g)) < 1e-5 and A < 0 and A * C - B ** 2 > 0, \
        f"∇π = ({g[0]:.0e}, {g[1]:.0e}); π_KK = {A:.2e} < 0 y determinante {A * C - B ** 2:.1e} > 0"


def _v_silla():
    """A < 0 y C < 0 no bastan: con B grande hay una dirección por la que el beneficio sube."""
    p = dict(_P0, B=2.0)
    t = np.linspace(0, np.pi, 1801)
    v = _f(p, _CX + np.cos(t), _CY + np.sin(t)) - _F0
    ejes = (_f(p, 6, 5) - _F0, _f(p, 5, 6) - _F0)
    return max(ejes) < 0 < v.max(), f"por los ejes baja ({ejes[0]:.1f}, {ejes[1]:.1f}); en diagonal sube {v.max():.2f}"


def _v_figura():
    """Figura 14.3.10: el segmento rojo es paralelo a ∇f y perpendicular al verde; los puntos de cada curva tienen el mismo valor."""
    ln = _curvas(_P0)["lineas"]
    g, t = (np.array([ln[k][0][1] - ln[k][0][0], ln[k][1][1] - ln[k][1][0]]) for k in ("gradiente en $P$", "tangente a la curva de nivel"))
    gr = np.array(_gradiente(_P0, 3.0, 3.5))
    disp = [float(np.nanmax(v) - np.nanmin(v)) for v in (_f(_P0, ln[k][0], ln[k][1]) for k in ("curva de nivel por $P$", "otra curva de nivel"))]
    ok = abs(g @ t) < 1e-9 and abs(g[0] * gr[1] - g[1] * gr[0]) < 1e-9 and g @ gr > 0 and max(disp) < 1e-9
    return ok, f"producto escalar {g @ t:.0e}; variación del valor en las curvas de nivel {max(disp):.0e}"


MODELO = Modelo(
    id="x07", nivel=5, nombre="Gradiente, curvas de nivel y hessiana: ¿cima, valle o silla?",
    xlabel="Publicidad ($x$)", ylabel="Calidad ($y$)",
    parametros=[
        Parametro("x0", _P0["x0"], 1, 9, 0.25, "Publicidad de partida", grupo="punto P", unidad="miles de S/",
                  definicion="dónde está hoy la empresa en la primera decisión"),
        Parametro("y0", _P0["y0"], 1, 9, 0.25, "Calidad de partida", grupo="punto P", unidad="miles de S/",
                  definicion="dónde está hoy la empresa en la segunda decisión"),
        Parametro("A", _P0["A"], -4, 3, 0.25, "Curvatura en x: A", grupo="hessiana", unidad="",
                  definicion="segunda derivada respecto de x: negativa si rinde cada vez menos"),
        Parametro("B", _P0["B"], -3, 3, 0.25, "Cruce B", grupo="hessiana", unidad="",
                  definicion="cuánto mejora la publicidad el rendimiento de la calidad (complementos si es positivo)"),
        Parametro("C", _P0["C"], -4, 3, 0.25, "Curvatura en y: C", grupo="hessiana", unidad="",
                  definicion="segunda derivada respecto de y"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si subir solo la publicidad baja el beneficio y subir solo la calidad también, ¿está la empresa en la cima?",
        contexto="Con dos decisiones, mirar cada una por separado engaña: las dos pueden reforzarse. La matriz que reúne las "
                 "curvaturas lleva el nombre de Hesse; con ella, Hicks (1939) y Samuelson (1947) demostraron proposiciones generales "
                 "de la microeconomía.",
        autores="Hesse (1811-1874); Hicks (1939) y Samuelson (1947) en economía.",
        supuestos=["f es cuadrática: su hessiana es la misma en todo el plano, y por eso lo local es global.",
                   "El punto crítico se fija en (5, 5) para comparar curvaturas.", "Se puede mover x e y sin restricciones."],
        variables=[("f, ∇f", "beneficio y su gradiente — endógenas"), ("x, y", "decisiones"),
                   ("A, B, C", "curvaturas — exógenas")],
        ecuaciones=[Ecuacion(r"(f_1'(a,b),\; f_2'(a,b))", "gradiente",
                             "apunta hacia donde el beneficio sube más rápido; su largo es esa rapidez",
                             Fuente(9818, "576", 595, "can be written together as the ordered pair"), "(14.3.1)", relacion="literal",
                             notacion="f₁ → A u + B v; f₂ → B u + C v"),
                    Ecuacion(r"y' = -\frac{F_1'(x,y)}{F_2'(x,y)}", "curva de nivel",
                             "los movimientos que no cambian f son perpendiculares al gradiente",
                             Fuente(9818, "624", 643, "This is an important result"), "(15.3.2)", relacion="literal",
                             notacion="F → f"),
                    Ecuacion(r"A = f_{11}'', \quad B = f_{12}'', \quad C = f_{22}''", "hessiana",
                             "las tres segundas derivadas en el punto crítico",
                             Fuente(9818, "701", 720, "SECOND-DERIVATIVE TEST FOR LOCAL EXTREMA"), "17.3.1", relacion="literal"),
                    Ecuacion(r"A < 0, \quad A C - B^2 > 0", "máximo",
                             "la hessiana es definida negativa: se baja en todas las direcciones",
                             Fuente(9818, "701", 720, "is a strict local maximum point"), "17.3.1", relacion="literal")],
        derivacion=[r"f = 100 + \frac{1}{2}\,(A u^2 + 2B u v + C v^2)",
                    r"f_x = A u + B v, \quad f_y = B u + C v",
                    r"A u^2 + 2B u v + C v^2 = A \left(u + \frac{B}{A} v\right)^2 + \frac{AC - B^2}{A}\, v^2",
                    r"A < 0, \; AC - B^2 > 0 \Rightarrow \mathrm{los\ dos\ sumandos\ son\ negativos}"],
        intuicion="La curva de nivel es el camino que no sube ni baja. El gradiente sale de él en ángulo recto, cuesta arriba. "
                  "Alrededor de una cima las curvas de nivel se cierran; alrededor de una silla se abren en ramas: por los ejes "
                  "se baja, pero en diagonal, moviendo las dos decisiones a la vez, se sube.",
        equilibrio="El punto crítico (5, 5) es un óptimo solo si la hessiana es definida negativa.",
        limitaciones=["Calibración ilustrativa.", "La figura no tiene la misma escala en los dos ejes: el ángulo recto entre "
                      "gradiente y curva de nivel se ve oblicuo.", "Con AC − B² = 0 la prueba no decide.",
                      "Si f no es cuadrática, la hessiana cambia de un punto a otro y solo informa de los alrededores."],
        evolucion="La tangencia de curvas de nivel y recta de presupuesto es la elección óptima (u05) y Lagrange (x05); la "
                  "hessiana es la condición de segundo orden de x04 con dos variables.",
        graficos=[FuenteGrafica("reproduce", Fuente(9818, "577", 596, "the tangent to the level curve through (a, b) at that point"),
                                "Figure 14.3.10", ejes="x e y, como en la obra",
                                como="la curva de nivel por el punto, el gradiente que sale de él y la recta perpendicular, tangente"),
                  FuenteGrafica("reproduce", Fuente(9818, "575", 594, "which shows some level curves of a function"), "Figure 14.3.9",
                                ejes="x e y", como="una segunda curva de nivel; los tipos silla y valle salen del teorema 17.3.1")],
        fuentes=[Fuente(9818, "577", 596, "induces the fastest possible increase in the value of the function",
                        "el gradiente y la tangente a la curva de nivel"),
                 Fuente(9818, "701", 720, "B2 < 0, then (x0 , y0 ) is a saddle point", "prueba de la segunda derivada en dos variables"),
                 Fuente(9818, "551", 570, "is often just to consider the signs of the eigenvalues of the associated matrix",
                        "forma cuadrática y valores propios")],
    ),
    escenarios=[
        Escenario("silla", "publicidad y calidad se refuerzan mucho (B = 2)", {"B": 2.0},
                  "A y C siguen siendo negativas, pero AC < B²: subir las dos a la vez compensa y (5, 5) deja de ser óptimo.",
                  cadena=["↑B", "AC − B² < 0", "un valor propio positivo", "en diagonal se sube", "punto silla"],
                  fuente=Fuente(9818, "701", 720, "is a saddle point")),
        Escenario("valle", "rendimientos crecientes en las dos (A = 2, C = 1)", {"A": 2.0, "C": 1.0},
                  "Las curvas de nivel se cierran igual, pero ahora el gradiente apunta hacia fuera: el punto crítico es el peor.",
                  cadena=["A, C > 0", "los dos valores propios positivos", "el gradiente se aleja", "mínimo"],
                  fuente=Fuente(9818, "701", 720, "is a strict local minimum point")),
        Escenario("otro_punto", "la empresa parte de (7,5; 5,5)", {"x0": 7.5, "y0": 5.5},
                  "Hay demasiada publicidad: el gradiente (−4,75; 0,75) apunta a la izquierda, del lado de la cima aunque no derecho a ella.",
                  cadena=["P al otro lado", "f_x < 0", "el gradiente apunta a la izquierda", "conviene bajar x"],
                  fuente=Fuente(9818, "577", 596, "induces the fastest possible increase in the value of the function")),
        Escenario("cresta", "A = C = −1 y B = 1: la prueba no decide", {"A": -1.0, "B": 1.0, "C": -1.0},
                  "El determinante es cero: hay una cresta horizontal, toda una recta de puntos igual de buenos.",
                  cadena=["AC = B²", "un valor propio nulo", "curvas de nivel paralelas", "infinitos óptimos"],
                  fuente=Fuente(9818, "702", 721, "The second-derivative test is inconclusive in this case")),
    ],
    verificaciones=[
        Verificacion("el gradiente es la dirección de máximo aumento", _v_direccion),
        Verificacion("la curva de nivel dibujada tiene valor constante", _v_nivel),
        Verificacion("valores propios y menores clasifican igual", _v_definida),
        Verificacion("Sydsæter et al., ejemplo 17.1.4: K = L = 625 es un máximo", _v_sydsaeter),
        Verificacion("punto silla con A y C negativas", _v_silla),
        Verificacion("la figura: gradiente perpendicular a la tangente y curvas de nivel", _v_figura),
    ],
)

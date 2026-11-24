"""simuladores/mate/modelos/nivel_02/x01_derivada_marginal.py — la derivada como límite y como tasa marginal (sección II).

¿Cuánto cuesta producir un poco más? El cociente de Newton [C(x+h) − C(x)]/h es la pendiente de la secante: el costo
medio de las h unidades siguientes. Su límite cuando h → 0 es la pendiente de la tangente, C'(x): el costo marginal.
  costo   C(x) = F + c·x + d·x²        C'(x) = c + 2d·x       secante = C'(x) + d·h
  ingreso R(x) = (a − b·x)·x           R'(x) = a − 2b·x
Reúne: límite del cociente incremental, tangente, tasa marginal frente a variación de una unidad, y la comparación de
ingreso y costo marginal que decide si conviene producir más.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _costo(p, x):
    return p["F"] + p["c"] * x + p["d"] * x ** 2


def _ingreso(p, x):
    return (p["a"] - p["b"] * x) * x


def _newton(f, x, h):
    """Cociente de Newton: la pendiente de la secante entre x y x + h."""
    return (f(x + h) - f(x)) / h


def _resultados(p):
    x, h = p["x0"], p["h"]
    cm, im = p["c"] + 2 * p["d"] * x, p["a"] - 2 * p["b"] * x
    sec = _newton(lambda z: _costo(p, z), x, h)
    return {"costo marginal C'(x₀)": cm, "pendiente de la secante": sec, "error de la secante": sec - cm,
            "costo de una unidad más": _costo(p, x + 1) - _costo(p, x), "costo medio": _costo(p, x) / x,
            "ingreso marginal R'(x₀)": im, "beneficio marginal R' − C'": im - cm,
            "cantidad con R' = C'": max(0.0, (p["a"] - p["c"]) / (2 * (p["b"] + p["d"])))}


def _curvas(p):
    x0, h = p["x0"], p["h"]
    z = np.linspace(0, 25, 200)
    cm, sec = p["c"] + 2 * p["d"] * x0, _newton(lambda q: _costo(p, q), x0, h)
    c0, c1 = _costo(p, x0), _costo(p, x0 + h)
    return {"lineas": {"costo C(x)": (z, _costo(p, z), config.AZUL2),
                       "secante": (z, c0 + sec * (z - x0), config.ROJO),
                       "tangente": (z, c0 + cm * (z - x0), config.VERDE)},
            "puntos": [(x0, c0, "P"), (x0 + h, c1, "Q")],
            "anotacion": (f"tangente: $C'(x_0) = {cm:.2f}$\n"
                          f"secante ($h = {h:.2f}$): ${sec:.2f}$\n"
                          f"$R'(x_0) = {p['a'] - 2 * p['b'] * x0:.2f}$")}


def _ecuaciones_calibradas(p):
    r = _resultados(p)
    return [f"$C(x) = {p['F']:.0f} + {p['c']:.1f}\\,x + {p['d']:.2f}\\,x^2, \\quad R(x) = {p['a']:.0f}\\,x - {p['b']:.2f}\\,x^2$",
            f"$\\frac{{C({p['x0'] + p['h']:.2f}) - C({p['x0']:.1f})}}{{{p['h']:.2f}}} = {r['pendiente de la secante']:.3f}$",
            f"$C'({p['x0']:.1f}) = {p['c']:.1f} + 2({p['d']:.2f})({p['x0']:.1f}) = {p['c'] + 2 * p['d'] * p['x0']:.3f}$"]


_P0 = {"x0": 6.0, "h": 8.0, "F": 100.0, "c": 3.0, "d": 1.0, "a": 50.0, "b": 1.0}


def _v_sydsaeter():
    """Ejercicio 6.4.1 de Sydsæter et al.: C(x) = x² + 3x + 100 en x = 100; cociente 203 + x y costo marginal 203."""
    p = dict(_P0, F=100.0, c=3.0, d=1.0)
    f = lambda z: _costo(p, z)                                                             # noqa: E731
    peor = max(abs(_newton(f, 100.0, h) - (203 + h)) for h in (10.0, 1.0, 0.5))
    lim = _newton(f, 100.0, 1e-6)
    return peor < 1e-9 and abs(lim - 203) < 1e-2, f"secantes = 203 + h (error {peor:.0e}); con h = 10⁻⁶: {lim:.4f} ≈ 203"


def _v_orden():
    """Una función que no es cuadrática: el error de la secante cae a la décima parte cuando h se divide entre diez."""
    f, d = (lambda z: np.exp(0.2 * z)), 0.2 * np.exp(0.2 * 3)
    e = [abs(_newton(f, 3.0, h) - d) for h in (0.1, 0.01, 0.001)]
    razones = [e[0] / e[1], e[1] / e[2]]
    return all(9.5 < r < 10.6 for r in razones), f"error con h = 0,1; 0,01; 0,001: {e[0]:.1e}, {e[1]:.1e}, {e[2]:.1e}"


def _v_una_unidad():
    """La marginal no es el costo de una unidad más: difieren en d, y coinciden solo si la curva es recta."""
    r, p = _resultados(_P0), _P0
    dif = r["costo de una unidad más"] - r["costo marginal C'(x₀)"]
    return abs(dif - p["d"]) < 1e-9, f"C(x+1) − C(x) − C'(x) = {dif:.3f} = d"


def _v_decision():
    """El beneficio R − C, por búsqueda en malla, es máximo donde R' = C'."""
    q = np.linspace(0, 25, 250001)
    qm = q[np.argmax(_ingreso(_P0, q) - _costo(_P0, q))]
    t = _resultados(_P0)["cantidad con R' = C'"]
    return abs(qm - t) < 2e-4, f"máximo en malla: x = {qm:.4f}; R' = C' da {t:.4f}"


def _v_pemberton():
    """Pemberton y Rau, §6.4: x = 27 − 3p da R(x) = 9x − x²/3 y R'(x) = 9 − (2/3)x."""
    p = dict(_P0, a=9.0, b=1 / 3)
    peor = max(abs((_ingreso(p, x + 1e-5) - _ingreso(p, x - 1e-5)) / 2e-5 - (9 - 2 * x / 3)) for x in (1.0, 5.0, 12.0))
    return peor < 1e-7, f"R'(x) numérica = 9 − (2/3)x (error {peor:.1e})"


def _v_figura():
    """Figura 6.2.2: la recta «secante» pasa por P y Q; la «tangente» toca la curva en P sin cruzarla (curva convexa)."""
    ln = _curvas(_P0)["lineas"]
    z, c = ln["costo C(x)"][0], ln["costo C(x)"][1]
    s, t = ln["secante"][1], ln["tangente"][1]
    x0, h = _P0["x0"], _P0["h"]
    e = max(abs(np.interp(q, z, s) - _costo(_P0, q)) for q in (x0, x0 + h))
    return e < 1e-9 and np.all(t <= c + 1e-9) and abs(np.interp(x0, z, t) - _costo(_P0, x0)) < 1e-9, \
        f"secante en P y Q: error {e:.0e}; la tangente queda bajo la curva y la toca en P"


MODELO = Modelo(
    id="x01", nivel=2, nombre="La derivada: de la secante a la tangente, del costo medio al marginal",
    xlabel="Producción ($x$)", ylabel="Costo $C$, en miles de soles",
    parametros=[
        Parametro("x0", _P0["x0"], 1, 15, 0.5, "Producción x₀", grupo="punto", unidad="unidades",
                  definicion="nivel de producción en que se pregunta cuánto cuesta producir un poco más"),
        Parametro("h", _P0["h"], 0.1, 10, 0.1, "Incremento h", grupo="punto", unidad="unidades",
                  definicion="cuánto más se produce: la distancia entre P y Q; la derivada es el límite cuando se achica"),
        Parametro("F", _P0["F"], 0, 200, 10, "Costo fijo F", grupo="costo", unidad="miles de S/",
                  definicion="lo que se paga aunque no se produzca; no entra en la derivada"),
        Parametro("c", _P0["c"], 0, 20, 1, "Costo inicial c", grupo="costo", unidad="miles de S/ por unidad",
                  definicion="costo marginal en x = 0"),
        Parametro("d", _P0["d"], 0.1, 2, 0.1, "Curvatura del costo d", grupo="costo", unidad="miles de S/ por unidad²",
                  definicion="la mitad de lo que sube el costo marginal con cada unidad"),
        Parametro("a", _P0["a"], 20, 100, 5, "Precio máximo a", grupo="ingreso", unidad="miles de S/",
                  definicion="precio al que la cantidad vendida es cero"),
        Parametro("b", _P0["b"], 0.2, 2, 0.1, "Pendiente de la demanda b", grupo="ingreso", unidad="miles de S/ por unidad",
                  definicion="cuánto baja el precio por cada unidad más que se vende"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si una empresa ya produce x₀ unidades, ¿cuánto le cuesta producir un poco más, y por qué esa respuesta "
                 "no depende de cuánto es «un poco»?",
        contexto="Los marginalistas (Menger, Walras, Jevons) explicaron el valor por la última unidad y no por el total. "
                 "El cálculo diferencial de Newton y Leibniz ya tenía el instrumento: el límite del cociente entre lo que "
                 "cambia el costo y lo que cambia la producción.",
        autores="Newton y Leibniz (siglo XVII) el cálculo; Menger, Walras y Jevons (siglo XIX) su uso económico.",
        supuestos=["La producción varía de forma continua.", "Costo cuadrático y demanda lineal: sus derivadas son rectas.",
                   "La curva no tiene quiebres en x₀ (es derivable)."],
        variables=[("C'(x), R'(x)", "costo e ingreso marginal — endógenas"),
                   ("h", "incremento con que se calcula la secante — lo elige quien mide"),
                   ("F, c, d, a, b", "costo y demanda — exógenas")],
        ecuaciones=[Ecuacion(r"\frac{f(a+h) - f(a)}{h}", "cociente de Newton",
                             "lo que cuesta, en promedio, cada una de las h unidades siguientes: la pendiente de la secante PQ",
                             Fuente(9818, "184", 203, "is called the Newton quotient of f"), "(6.2.1)", relacion="literal",
                             notacion="f → C (costo); a → x₀"),
                    Ecuacion(r"f'(a) = \lim_{h \to 0} \frac{f(a+h) - f(a)}{h}", "derivada",
                             "el límite de las secantes: la pendiente de la tangente en P",
                             Fuente(9818, "184", 203, "The derivative of function f at point a"), "(6.2.2)", relacion="literal",
                             notacion="f → C o R; a → x₀"),
                    Ecuacion(r"f(x) = a x^2 + b x + c \Rightarrow f'(x) = 2 a x + b", "derivada de la cuadrática",
                             "de aquí salen el costo marginal C′ = c + 2d·x y el ingreso marginal R′ = a − 2b·x",
                             Fuente(9818, "187", 206, "The result in (6.2.4) is a special case of the following rule"), "(6.2.6)", relacion="literal",
                             notacion="costo: a → d, b → c, c → F; ingreso: a → −b, b → a, c → 0"),
                    Ecuacion(r"R(x + h) - R(x) \approx h\,R'(x)", "ingreso marginal",
                             "h veces el ingreso marginal es, para h pequeña, lo que aumenta el ingreso",
                             Fuente(9821, "115", 135, "is approximately the increase in revenue when the"), "s. n.", relacion="literal")],
        derivacion=[r"C(x+h) - C(x) = c\,h + d\,(2x\,h + h^2)",
                    r"\frac{C(x+h) - C(x)}{h} = c + 2d\,x + d\,h",
                    r"h \to 0: \quad C'(x) = c + 2d\,x",
                    r"h = 1: \quad C(x+1) - C(x) = C'(x) + d"],
        intuicion="Al acercar Q a P la secante gira hasta confundirse con la tangente. La pendiente ya no habla del tramo "
                  "de P a Q, sino del ritmo en P. Por eso el costo marginal sirve para decidir en el margen: si lo que "
                  "entra por una unidad más supera lo que cuesta, conviene producirla.",
        equilibrio="No hay equilibrio en la figura: la regla R' = C' que da la cantidad óptima es la condición de primer "
                   "orden que estudia x04.",
        limitaciones=["Calibración ilustrativa.", "Con costo cuadrático el error de la secante es exactamente d·h; con otra "
                      "curva solo lo es en primera aproximación.", "Donde la curva tiene un quiebre (un tramo de tarifas) "
                      "no hay derivada: la tasa marginal por la izquierda y por la derecha difieren."],
        evolucion="Medida en porcentajes, la tasa marginal es la elasticidad (x02); sumarle la curvatura es la aproximación "
                  "de Taylor (x03); igualarla a cero es la condición de primer orden (x04). La usan u11 (costos) y u17 (Cournot).",
        graficos=[FuenteGrafica("reproduce", Fuente(9818, "183", 202, "the secant line PQ will rotate around P"), "Figure 6.2.2",
                                ejes="la obra: x y f(x); aquí: producción x y costo C(x)",
                                como="la curva, la tangente PT en P y la secante PQ, que gira al mover h; la curva es el costo "
                                     "cuadrático del ejercicio 6.4.1")],
        fuentes=[Fuente(9818, "184", 203, "the slope of the tangent at P as the limit of the slope",
                        "la derivada como límite de las secantes"),
                 Fuente(9818, "194", 213, "Marginal cost is then approximately equal to the incremental cost",
                        "costo marginal frente al costo de una unidad más"),
                 Fuente(9821, "115", 135, "Marginal revenue is defined to be R", "ingreso marginal como derivada")],
    ),
    escenarios=[
        Escenario("secante_corta", "h baja de 8 a 0,1", {"h": 0.1},
                  "La secante casi coincide con la tangente: el cociente de Newton difiere del costo marginal solo en d·h.",
                  cadena=["↓h", "Q se acerca a P", "la secante gira", "pendiente → C'(x₀)"],
                  fuente=Fuente(9818, "183", 202, "the secant line PQ will rotate around P, as indicated in Fig")),
        Escenario("costo_fijo", "el costo fijo sube a 180", {"F": 180.0},
                  "La curva entera sube, pero su pendiente no cambia: el costo medio aumenta y el marginal queda igual.",
                  cadena=["↑F", "C(x) sube en paralelo", "= C'(x₀)", "↑ costo medio", "la decisión marginal no cambia"],
                  fuente=Fuente(9818, "202", 221, "When taking derivatives, additive constants disappear")),
        Escenario("una_unidad", "h = 1: se calcula el costo de una unidad más", {"h": 1.0},
                  "El costo de una unidad más se acerca al marginal, pero no es igual: difieren en d·h = 1.",
                  cadena=["h = 1", "secante = C(x₀+1) − C(x₀)", "≈ C'(x₀)", "la diferencia es d"],
                  fuente=Fuente(9818, "194", 213, "marginal cost is often deﬁned as the difference C(x + 1) − C(x)")),
    ],
    verificaciones=[
        Verificacion("Sydsæter et al., ejercicio 6.4.1: secante 203 + h y límite 203", _v_sydsaeter),
        Verificacion("el error de la secante es de primer orden en h", _v_orden),
        Verificacion("marginal y «una unidad más» difieren en la curvatura", _v_una_unidad),
        Verificacion("R' = C' en el máximo del beneficio (malla)", _v_decision),
        Verificacion("Pemberton y Rau, §6.4: R' = 9 − (2/3)x", _v_pemberton),
        Verificacion("la figura: secante por P y Q, tangente de pendiente C'(x₀)", _v_figura),
    ],
)

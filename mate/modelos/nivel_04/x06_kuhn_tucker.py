"""simuladores/mate/modelos/nivel_04/x06_kuhn_tucker.py — condiciones de Kuhn-Tucker (sección IV).

¿Qué recurso conviene ampliar cuando uno sobra? Un taller elige x e y para maximizar a·√x + b·√y con dos recursos:
  A₁·x + y ≤ c₁   (horas de máquina)        x + B₂·y ≤ c₂   (materiales)
  Kuhn-Tucker:  a/(2√x) = λA₁ + μ,   b/(2√y) = λ + μB₂,   λ, μ ≥ 0,   λ·(holgura 1) = μ·(holgura 2) = 0
La holgura complementaria dice que un recurso que sobra vale cero. Se resuelve «persiguiendo las restricciones activas»:
se prueba con cada una y con las dos. Con a = b = 2 y c₁ = c₂ = 3 es el ejemplo de Pemberton y Rau (§18.4).
Reúne: restricción activa e inactiva, holgura complementaria, precio sombra con desigualdades.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _una(a, b, A, B, c):
    """Óptimo con una sola restricción activa A·x + B·y = c: (x, y, multiplicador)."""
    lam = 0.5 * np.sqrt((a ** 2 / A + b ** 2 / B) / c)
    return (a / (2 * lam * A)) ** 2, (b / (2 * lam * B)) ** 2, lam


def _resolver(p):
    """(x, y, λ, μ, régimen) que cumplen Kuhn-Tucker."""
    a, b, A1, B2, c1, c2 = (p[k] for k in ("a", "b", "A1", "B2", "c1", "c2"))
    x, y, lam = _una(a, b, A1, 1.0, c1)
    if x + B2 * y <= c2 + 1e-12:
        return x, y, lam, 0.0, "solo activa la de máquina"
    x, y, mu = _una(a, b, 1.0, B2, c2)
    if A1 * x + y <= c1 + 1e-12:
        return x, y, 0.0, mu, "solo activa la de materiales"
    det = A1 * B2 - 1
    x, y = (c1 * B2 - c2) / det, (A1 * c2 - c1) / det
    u, v = a / (2 * np.sqrt(x)), b / (2 * np.sqrt(y))          # λA₁ + μ = u ;  λ + μB₂ = v
    return x, y, (u * B2 - v) / det, (A1 * v - u) / det, "las dos activas"


def _valor(p, x, y):
    return p["a"] * np.sqrt(x) + p["b"] * np.sqrt(y)


def _resultados(p):
    x, y, lam, mu, _r = _resolver(p)
    h1, h2 = max(0.0, p["c1"] - p["A1"] * x - y), max(0.0, p["c2"] - x - p["B2"] * y)
    return {"producción x*": x, "producción y*": y, "valor máximo": _valor(p, x, y), "precio sombra de máquina λ": lam,
            "precio sombra de materiales μ": mu, "holgura de máquina": h1, "holgura de materiales": h2,
            "holgura complementaria λ·h₁ + μ·h₂": lam * h1 + mu * h2}


def _curvas(p):
    x, y, lam, mu, reg = _resolver(p)
    tope = 1.1 * min(max(p["c1"], p["c2"] / p["B2"]), 2.2 * min(p["c1"], p["c2"] / p["B2"]))
    z = np.linspace(0, max(p["c1"] / p["A1"], p["c2"]), 260)
    z1, z2 = z[z <= p["c1"] / p["A1"]], z[z <= p["c2"]]
    V = _valor(p, x, y)
    nivel = ((V - p["a"] * np.sqrt(z)) / p["b"]) ** 2
    nivel = np.where((p["a"] * np.sqrt(z) <= V) & (nivel <= tope), nivel, np.nan)
    l1, l2 = p["c1"] - p["A1"] * z1, (p["c2"] - z2) / p["B2"]
    return {"lineas": {"horas de máquina": (z1, np.where(l1 <= tope, l1, np.nan), config.AZUL2),
                       "materiales": (z2, np.where(l2 <= tope, l2, np.nan), config.ROJO),
                       "curva de nivel del valor": (z, nivel, config.VERDE)},
            "equilibrio": (x, y),
            "anotacion": f"{reg}\n$\\lambda = {lam:.3f}$,  $\\mu = {mu:.3f}$\nvalor ${V:.3f}$"}


def _ecuaciones_calibradas(p):
    x, y, lam, mu, _r = _resolver(p)
    r = _resultados(p)
    return [f"$\\max \\, {p['a']:.1f}\\sqrt{{x}} + {p['b']:.1f}\\sqrt{{y}}$",
            f"${p['A1']:.1f}\\,x + y \\leq {p['c1']:.1f}, \\quad x + {p['B2']:.1f}\\,y \\leq {p['c2']:.1f}$",
            f"$x^* = {x:.3f}, \\quad y^* = {y:.3f}, \\quad \\lambda = {lam:.3f}, \\quad \\mu = {mu:.3f}$",
            f"$\\lambda\\,h_1 = {lam * r['holgura de máquina']:.3f}, \\quad \\mu\\,h_2 = {mu * r['holgura de materiales']:.3f}$"]


_P0 = {"a": 2.0, "b": 2.0, "c1": 3.0, "c2": 3.0, "A1": 2.0, "B2": 2.0}


def _azar(n, semilla):
    rng = np.random.default_rng(semilla)
    for _ in range(n):
        yield {"a": rng.uniform(0.5, 8), "b": rng.uniform(0.5, 8), "c1": rng.uniform(1, 8), "c2": rng.uniform(1, 8),
               "A1": rng.uniform(1.2, 3), "B2": rng.uniform(1.2, 3)}


def _v_pemberton_1():
    """Ejemplo 1 de Pemberton y Rau, §18.4: x = y = 1, valor 4 y las dos restricciones activas (λ = μ = 1/3)."""
    x, y, lam, mu, _r = _resolver(_P0)
    return np.allclose([x, y, _valor(_P0, x, y), lam, mu], [1, 1, 4, 1 / 3, 1 / 3]), \
        f"x = {x:.3f}, y = {y:.3f}, valor {_valor(_P0, x, y):.3f}, λ = {lam:.4f}, μ = {mu:.4f}"


def _v_pemberton_2():
    """Ejemplo 2: con 8√x + 2√y sobra material; x = 4/3, y = 1/3, λ = √3, μ = 0 y valor 6√3."""
    p = dict(_P0, a=8.0)
    x, y, lam, mu, _r = _resolver(p)
    return np.allclose([x, y, lam, mu, _valor(p, x, y)], [4 / 3, 1 / 3, np.sqrt(3), 0, 6 * np.sqrt(3)]), \
        f"x = {x:.4f}, y = {y:.4f}, λ = {lam:.4f} = √3, μ = {mu:.0f}, valor {_valor(p, x, y):.4f} = 6√3"


def _v_kkt():
    """En 2000 problemas al azar: factible, multiplicadores no negativos, primer orden y holgura complementaria."""
    peor, regs = 0.0, set()
    for p in _azar(2000, 5):
        x, y, lam, mu, r = _resolver(p)
        regs.add(r)
        h1, h2 = p["c1"] - p["A1"] * x - y, p["c2"] - x - p["B2"] * y
        peor = max(peor, -h1, -h2, -lam, -mu, abs(lam * h1), abs(mu * h2),
                   abs(p["a"] / (2 * np.sqrt(x)) - lam * p["A1"] - mu), abs(p["b"] / (2 * np.sqrt(y)) - lam - mu * p["B2"]))
    return peor < 1e-8 and len(regs) == 3, f"incumplimiento máximo {peor:.1e}; aparecen los {len(regs)} regímenes"


def _v_malla():
    """El candidato de Kuhn-Tucker no es superado por ningún punto factible de la frontera (objetivo creciente)."""
    peor = 0.0
    for p in _azar(60, 8):
        x = np.linspace(0, min(p["c1"] / p["A1"], p["c2"]), 40001)
        y = np.minimum(p["c1"] - p["A1"] * x, (p["c2"] - x) / p["B2"])
        sol = _resolver(p)
        peor = max(peor, float(np.max(_valor(p, x, np.clip(y, 0, None)))) - _valor(p, sol[0], sol[1]))
    return peor < 1e-9, f"ventaja máxima de la malla: {peor:.1e}"


def _v_precio_sombra():
    """λ y μ son las derivadas del valor respecto de c₁ y c₂, también cuando valen cero."""
    peor, h = 0.0, 1e-5
    for c in ({}, {"a": 8.0}, {"b": 8.0}):
        p = dict(_P0, **c)
        sol = _resolver(p)
        for k, m in (("c1", sol[2]), ("c2", sol[3])):
            v = [(lambda s, q: _valor(q, s[0], s[1]))(_resolver(dict(p, **{k: p[k] + e})), p) for e in (h, -h)]
            peor = max(peor, abs((v[0] - v[1]) / (2 * h) - m))
    return peor < 1e-6, f"derivadas del valor = multiplicadores en los tres regímenes (error {peor:.1e})"


def _v_figura():
    """Figura 18.4: las rectas cumplen 2x + y = 3 y x + 2y = 3 y la curva de nivel vale lo que el óptimo, en P y en Q."""
    peor = 0.0
    for c in ({}, {"a": 8.0}):
        p = dict(_P0, **c)
        (x1, y1, _a), (x2, y2, _b), (xn, yn, _c) = _curvas(p)["lineas"].values()
        s = _resolver(p)
        peor = max(peor, float(np.nanmax(np.abs(2 * x1 + y1 - 3))), float(np.nanmax(np.abs(x2 + 2 * y2 - 3))),
                   float(np.nanmax(np.abs(_valor(p, xn, yn) - _valor(p, s[0], s[1])))))
    return peor < 1e-9, f"desvío máximo de las tres líneas en P y en Q: {peor:.0e}"


MODELO = Modelo(
    id="x06", nivel=4, nombre="Kuhn-Tucker: qué restricción aprieta y cuánto vale aflojarla",
    xlabel="Producción del bien 1 ($x$)", ylabel="Producción del bien 2 ($y$)",
    parametros=[
        Parametro("a", _P0["a"], 0.5, 8, 0.5, "Peso del bien 1", grupo="objetivo", unidad="",
                  definicion="cuánto vale el bien 1 en el objetivo a√x + b√y"),
        Parametro("b", _P0["b"], 0.5, 8, 0.5, "Peso del bien 2", grupo="objetivo", unidad="",
                  definicion="cuánto vale el bien 2 en el objetivo"),
        Parametro("c1", _P0["c1"], 1, 8, 0.5, "Horas de máquina c₁", grupo="recursos", unidad="horas",
                  definicion="cantidad disponible del primer recurso"),
        Parametro("c2", _P0["c2"], 1, 8, 0.5, "Materiales c₂", grupo="recursos", unidad="kg",
                  definicion="cantidad disponible del segundo recurso"),
        Parametro("A1", _P0["A1"], 1.2, 3, 0.1, "Horas por unidad del bien 1", grupo="técnica", unidad="horas",
                  definicion="horas de máquina que usa una unidad del bien 1 (el bien 2 usa una)"),
        Parametro("B2", _P0["B2"], 1.2, 3, 0.1, "Materiales por unidad del bien 2", grupo="técnica", unidad="kg",
                  definicion="materiales que usa una unidad del bien 2 (el bien 1 usa uno)"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si en el mejor plan sobran materiales, ¿cuánto pagaría el taller por tener más? ¿Y por una hora de máquina?",
        contexto="Con desigualdades no se sabe de antemano qué restricciones se cumplen con igualdad. Karush, a fines de los años treinta, y, por "
                 "separado, Kuhn y Tucker (1951) dieron las condiciones que hacen las dos cosas a la vez: hallar el óptimo y "
                 "decir qué recurso es el que aprieta.",
        autores="Karush (fines de los años treinta); Kuhn y Tucker (1951).",
        supuestos=["Objetivo cóncavo y restricciones lineales: las condiciones son necesarias y suficientes.",
                   "x, y ≥ 0; con √x y √y nunca conviene que una sea cero.", "Los recursos no se pueden revender."],
        variables=[("x, y", "producciones — endógenas"), ("λ, μ", "precios sombra — endógenas"),
                   ("c₁, c₂, A₁, B₂, a, b", "recursos, técnica y objetivo — exógenas")],
        ecuaciones=[Ecuacion(r"\frac{\partial L}{\partial x_i} = \frac{\partial f(x)}{\partial x_i} - \sum_{j} \lambda_j\,\frac{\partial g_j(x)}{\partial x_i} = 0", "primer orden",
                             "lo que rinde una unidad más es lo que cuestan sus recursos a precio sombra",
                             Fuente(9818, "805", 824, "Given the m Lagrange multipliers"), "s. n.", relacion="literal",
                             notacion="x₁, x₂ → x, y; λ₁, λ₂ → λ, μ"),
                    Ecuacion(r"\lambda_j \geq 0, \quad g_j(x) \leq c_j, \quad \lambda_j\,[g_j(x) - c_j] = 0", "holgura complementaria",
                             "o el recurso se usa entero o su precio sombra es cero",
                             Fuente(9818, "805", 824, "can be combined into the triple require"), "(20.2.3)", relacion="literal",
                             notacion="g₁ → A₁x + y; g₂ → x + B₂y"),
                    Ecuacion(r"L(x) = f(x) - \sum_{j} \lambda_j\,[g_j(x) - c_j]", "lagrangiano",
                             "el objetivo menos el uso de cada recurso, valorado a su precio sombra",
                             Fuente(9818, "805", 824, "associate a Lagrange multiplier"), "(20.2.2)", relacion="literal",
                             notacion="f → a√x + b√y")],
        derivacion=[r"L = a\sqrt{x} + b\sqrt{y} - \lambda\,(A_1 x + y - c_1) - \mu\,(x + B_2 y - c_2)",
                    r"\frac{a}{2\sqrt{x}} = \lambda A_1 + \mu, \quad \frac{b}{2\sqrt{y}} = \lambda + \mu B_2",
                    r"\mu = 0: \quad x = \left(\frac{a}{2\lambda A_1}\right)^2, \quad y = \left(\frac{b}{2\lambda}\right)^2",
                    r"\lambda = \frac{1}{2}\sqrt{\frac{a^2/A_1 + b^2}{c_1}}"],
        intuicion="La curva verde empuja hacia fuera hasta que la frontera la detiene. Si la detiene en un lado recto, solo "
                  "importa ese recurso y el otro sobra: regalarle más al taller no cambia nada. Si la detiene en la esquina, "
                  "los dos aprietan y los dos tienen precio.",
        equilibrio="El punto marcado cumple las condiciones de Kuhn-Tucker; como el objetivo es cóncavo y las restricciones "
                   "lineales, es el máximo global.",
        limitaciones=["Calibración ilustrativa (la base es el ejemplo de Pemberton y Rau).",
                      "Sin concavidad, las condiciones pueden cumplirse en un mínimo o en un punto silla.",
                      "Con muchas restricciones no se pueden probar todos los casos: hacen falta algoritmos (sección XIII)."],
        evolucion="Con igualdad es Lagrange (x05), el problema de la elección óptima (u05); con una sola variable y x ≥ 0, la "
                  "condición de borde de x04; con objetivo lineal, programación lineal.",
        graficos=[FuenteGrafica("reproduce", Fuente(9821, "389", 409, "The solutions to both examples are depicted in Figure 18.4"),
                                "Figure 18.4", ejes="x e y, como en la obra",
                                como="las dos restricciones, el óptimo y la curva de nivel que pasa por él; la base es P y el escenario "
                                     "«sobra_material» es Q")],
        fuentes=[Fuente(9821, "388", 408, "are sufficient for an optimum when a concave function is maximised subject to linear",
                        "suficiencia con objetivo cóncavo; ejemplos 1 y 2"),
                 Fuente(9818, "798", 817, "Introduce the complementary slackness condition", "la receta de Kuhn-Tucker"),
                 Fuente(9818, "799", 818, "extra value associated with a small increase in c is 0",
                        "un recurso que sobra tiene precio sombra cero")],
    ),
    escenarios=[
        Escenario("sobra_material", "el bien 1 vale cuatro veces más (a = 8)", {"a": 8.0},
                  "El plan se inclina hacia el bien 1, que usa mucha máquina: esta se agota, sobra material y μ = 0.",
                  cadena=["↑a", "↑x*, ↓y*", "máquina agotada", "holgura de materiales > 0", "μ = 0"],
                  fuente=Fuente(9821, "389", 409, "The solution is therefore")),
        Escenario("mas_maquina", "las horas de máquina suben a 6", {"c1": 6.0},
                  "De sobra: la restricción deja de apretar y su precio sombra cae a cero; otra hora ya no sirve de nada.",
                  cadena=["↑c₁", "deja de apretar", "λ = 0", "solo manda materiales", "↑μ"],
                  fuente=Fuente(9818, "799", 818, "extra value associated with a small increase in c is 0")),
        Escenario("mas_material", "los materiales suben de 3 a 3,5", {"c2": 3.5},
                  "La esquina se desplaza: se produce más del bien 2, el valor sube 0,135 (μ·Δc₂ decía 0,167) y el precio sombra "
                  "de los materiales baja de 0,333 a 0,212.",
                  cadena=["↑c₂", "la esquina se mueve", "↑y*, ↓x*", "↑ valor, algo menos que μ·0,5", "↓μ"],
                  fuente=Fuente(9818, "799", 818, "is approximately the gain in the maximized objective function per unit increase in c")),
    ],
    verificaciones=[
        Verificacion("Pemberton y Rau, §18.4, ejemplo 1: las dos activas", _v_pemberton_1),
        Verificacion("Pemberton y Rau, §18.4, ejemplo 2: una sobra", _v_pemberton_2),
        Verificacion("se cumplen todas las condiciones en 2000 problemas", _v_kkt),
        Verificacion("ningún punto factible mejora el candidato (malla)", _v_malla),
        Verificacion("los multiplicadores son derivadas del valor", _v_precio_sombra),
        Verificacion("la figura: restricciones y curva de nivel por el óptimo", _v_figura),
    ],
)

"""simuladores/mate/modelos/nivel_04/x05_lagrange_envolvente.py — multiplicador de Lagrange y envolvente (sección IV).

¿Cuánto vale un sol más de presupuesto? Un hospital reparte m entre médicos (x, a precio p) e insumos (y, a precio q) para
atender f(x, y) = x^α·y^β pacientes.  L = x^α y^β − λ(p x + q y − m)
  x* = α m/[(α+β)p],  y* = β m/[(α+β)q],  V(m) = f(x*, y*),  λ = (α+β)·V/m
  envolvente:  ∂V/∂m = λ (precio sombra),  ∂V/∂p = −λ x*,  ∂V/∂q = −λ y*
En la figura, girada como la 18.1 de Pemberton y Rau (atenciones Q y gasto C), el costo de largo plazo es la envolvente de los
de corto plazo, en que los insumos están fijos: se tocan con la misma pendiente, el costo marginal 1/λ.
Reúne: multiplicador, precio sombra, función valor, teorema de la envolvente, corto y largo plazo.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _optimo(p, m=None):
    """(x*, y*, V, λ) del problema con presupuesto m."""
    m = p["m"] if m is None else m
    s = p["alfa"] + p["beta"]
    x, y = p["alfa"] * m / (s * p["p"]), p["beta"] * m / (s * p["q"])
    V = x ** p["alfa"] * y ** p["beta"]
    return x, y, V, s * V / m


def _corto(p, m, m0=None):
    """Valor con y fijo en el óptimo del presupuesto m0 (el base, si no se da): todo lo demás se gasta en x."""
    _x, y, _V, _l = _optimo(p, m0)
    x = np.clip((m - p["q"] * y) / p["p"], 0, None)
    return x ** p["alfa"] * y ** p["beta"]


def _resultados(p):
    x, y, V, lam = _optimo(p)
    nuevo = _optimo(p, p["m"] + p["dm"])[2]
    return {"médicos x*": x, "insumos y*": y, "atenciones V (cientos)": V, "precio sombra λ": lam, "predicción λ·Δm": lam * p["dm"],
            "cambio exacto de V": nuevo - V, "cambio con insumos fijos": float(_corto(p, p["m"] + p["dm"])) - V,
            "efecto de encarecer x: −λ·x*": -lam * x, "efecto de encarecer y: −λ·y*": -lam * y}


def _curvas(p):
    x, y, V, lam = _optimo(p)
    m1 = p["m"] + p["dm"]
    z = np.linspace(5, 260, 250)
    lineas = {"largo plazo $C = H(Q)$": (_optimo(p, z)[2], z, config.AZUL2)}
    for nombre, m, color in (("corto plazo, $y$ óptimo con $m$", p["m"], config.ROJO),
                             ("corto plazo, $y$ óptimo con $m + \\Delta m$", m1, config.MORADO)):
        zc = np.linspace(p["beta"] * m / (p["alfa"] + p["beta"]) + 0.2, 260, 250)
        lineas[nombre] = (_corto(p, zc, m), zc, color)
    return {"lineas": lineas, "puntos": [(V, p["m"], "$m$"), (_optimo(p, m1)[2], m1, "$m + \\Delta m$")],
            "anotacion": (f"$\\lambda = {lam:.4f}$ por cada mil soles\n"
                          f"costo marginal $1/\\lambda = {1 / lam:.2f}$\n"
                          f"$\\lambda\\,\\Delta m = {lam * p['dm']:.3f}$, exacto ${_optimo(p, m1)[2] - V:.3f}$")}


def _ecuaciones_calibradas(p):
    x, y, V, lam = _optimo(p)
    return [f"$L = x^{{{p['alfa']:.2f}}} y^{{{p['beta']:.2f}}} - \\lambda\\,({p['p']:.1f}\\,x + {p['q']:.1f}\\,y - {p['m']:.0f})$",
            f"$x^* = \\frac{{{p['alfa']:.2f}}}{{{p['alfa'] + p['beta']:.2f}}}\\,\\frac{{{p['m']:.0f}}}{{{p['p']:.1f}}} = {x:.2f}, \\quad y^* = {y:.2f}, \\quad V = {V:.3f}$",
            f"$\\lambda = \\frac{{({p['alfa'] + p['beta']:.2f})({V:.3f})}}{{{p['m']:.0f}}} = {lam:.4f}$",
            f"$\\partial V / \\partial p = -\\lambda x^* = {-lam * x:.4f}$"]


_P0 = {"m": 100.0, "dm": 60.0, "p": 4.0, "q": 2.0, "alfa": 0.5, "beta": 0.3}


def _v_malla():
    """El óptimo de Lagrange es el mejor de 200 001 repartos del presupuesto."""
    peor = 0.0
    for c in ({}, {"alfa": 0.3, "beta": 0.4}, {"p": 7.0, "q": 1.0, "m": 180.0}):
        p = dict(_P0, **c)
        x = np.linspace(1e-6, p["m"] / p["p"] - 1e-6, 200001)
        v = x ** p["alfa"] * ((p["m"] - p["p"] * x) / p["q"]) ** p["beta"]
        peor = max(peor, abs(x[np.argmax(v)] - _optimo(p)[0]), float(np.max(v)) - _optimo(p)[2])
    return peor < 1e-3, f"óptimo de la malla = fórmula (diferencia máxima {peor:.1e})"


def _v_precio_sombra():
    """λ es la derivada de la función valor, calculada por diferencias con el óptimo recalculado."""
    h = 1e-4
    d = (_optimo(_P0, 100 + h)[2] - _optimo(_P0, 100 - h)[2]) / (2 * h)
    lam = _optimo(_P0)[3]
    return abs(d - lam) < 1e-8, f"dV/dm = {d:.8f} = λ = {lam:.8f}"


def _v_envolvente():
    """∂V/∂p = −λx* y ∂V/∂q = −λy*: basta la derivada parcial del lagrangiano, con x e y quietos."""
    x, y, _V, lam = _optimo(_P0)
    h, peor = 1e-5, 0.0
    for k, z in (("p", x), ("q", y)):
        d = (_optimo(dict(_P0, **{k: _P0[k] + h}))[2] - _optimo(dict(_P0, **{k: _P0[k] - h}))[2]) / (2 * h)
        peor = max(peor, abs(d + lam * z))
    return peor < 1e-7, f"derivadas numéricas = −λx*, −λy* (error máximo {peor:.1e})"


def _v_corto_plazo():
    """La curva de corto plazo nunca supera a la de largo y la toca en m con la misma pendiente."""
    _x, y, V, lam = _optimo(_P0)
    z = np.linspace(_P0["q"] * y + 0.5, 260, 5001)
    exceso = float(np.max(_corto(_P0, z) - _optimo(_P0, z)[2]))
    h = 1e-4
    d = (_corto(_P0, 100 + h) - _corto(_P0, 100 - h)) / (2 * h)
    return exceso < 1e-12 and abs(float(d) - lam) < 1e-7, f"exceso máximo {exceso:.1e}; pendiente común {float(d):.6f} = λ"


def _v_sydsaeter():
    """Ejercicio 18.1.1 de Sydsæter et al.: máx xy sujeto a x + 3y = 24 da x = 12, y = 4 (el gasto se reparte a/(a+b))."""
    x, y, V, lam = _optimo({"alfa": 1.0, "beta": 1.0, "p": 1.0, "q": 3.0, "m": 24.0})
    return abs(x - 12) < 1e-12 and abs(y - 4) < 1e-12 and abs(lam - y) < 1e-12, f"x = {x:.0f}, y = {y:.0f}, λ = f₁/p = {lam:.0f}"


def _v_figura():
    """Figura 18.1: para cada producción, el gasto de corto plazo no es menor que el de largo, y se tocan en m y en m + Δm."""
    ln = list(_curvas(_P0)["lineas"].values())
    Ql, Cl = ln[0][0], ln[0][1]
    costo = lambda Q: (Q / _optimo(_P0, 1.0)[2]) ** (1 / (_P0["alfa"] + _P0["beta"]))         # noqa: E731
    e = float(np.max(np.abs(costo(Ql) - Cl) / Cl))
    toca = []
    for (Q, C, _c), m in zip(ln[1:], (_P0["m"], _P0["m"] + _P0["dm"])):
        k = Q > 1e-9
        d = C[k] - costo(Q[k])
        toca.append(float(d.min()))
        if abs(C[k][np.argmin(d)] - m) > 2:
            return False, "no se tocan donde deben"
    return e < 1e-9 and min(toca) > -1e-9 and max(toca) < 1e-2, f"H(Q) = (Q/Q₁)^(1/(α+β)); distancia mínima {min(toca):.1e} y {max(toca):.1e}"


MODELO = Modelo(
    id="x05", nivel=4, nombre="Multiplicador de Lagrange y envolvente: el precio sombra de un presupuesto",
    xlabel="Atenciones, en cientos ($Q$)", ylabel="Gasto, en miles de soles ($C$)",
    parametros=[
        Parametro("m", _P0["m"], 60, 200, 5, "Presupuesto m", grupo="restricción", unidad="miles de S/",
                  definicion="lo que se puede gastar: la constante de la restricción"),
        Parametro("dm", _P0["dm"], -30, 60, 5, "Cambio del presupuesto Δm", grupo="restricción", unidad="miles de S/",
                  definicion="ampliación o recorte que se quiere valorar con λ"),
        Parametro("p", _P0["p"], 1, 10, 0.5, "Precio de x", grupo="precios", unidad="miles de S/",
                  definicion="costo de un médico"),
        Parametro("q", _P0["q"], 1, 10, 0.5, "Precio de y", grupo="precios", unidad="miles de S/",
                  definicion="costo de una unidad de insumos"),
        Parametro("alfa", _P0["alfa"], 0.2, 0.6, 0.05, "Peso de los médicos α", grupo="tecnología", unidad="",
                  definicion="elasticidad de las atenciones respecto de los médicos"),
        Parametro("beta", _P0["beta"], 0.1, 0.4, 0.05, "Peso de los insumos β", grupo="tecnología", unidad="",
                  definicion="elasticidad de las atenciones respecto de los insumos"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si a un hospital le amplían el presupuesto en un sol, ¿cuántas atenciones más da? ¿Hay que volver a "
                 "resolver todo el problema para saberlo?",
        contexto="Lagrange trató las restricciones añadiendo una incógnita, el multiplicador. Los economistas lo llaman precio "
                 "sombra: lo que vale una unidad más del recurso. Con un factor fijo, el costo de largo plazo es la envolvente de "
                 "los de corto plazo, las curvas que discutió Viner (1931).",
        autores="Lagrange (1736-1813); Westergaard, quizá el primero en usarlo en economía; Viner (1931), las curvas de costo.",
        supuestos=["Función objetivo de potencia con rendimientos decrecientes (α + β ≤ 1).",
                   "Todo el presupuesto se gasta: la restricción es una igualdad.",
                   "En el corto plazo los insumos quedan fijos; en el largo, se ajustan."],
        variables=[("x*, y*, V, λ", "elección, valor óptimo y precio sombra — endógenas"),
                   ("m, p, q, α, β", "presupuesto, precios y tecnología — exógenas")],
        ecuaciones=[Ecuacion(r"L(x,y) = f(x,y) - \lambda\,[g(x,y) - c]", "lagrangiano",
                             "al objetivo se le resta el exceso de gasto, valorado a λ",
                             Fuente(9818, "732", 751, "introduce a Lagrange multiplier"), "(18.1.2)", relacion="literal",
                             notacion="g → p x + q y; c → m"),
                    Ecuacion(r"x = \frac{a}{a+b}\,\frac{m}{p}, \quad y = \frac{b}{a+b}\,\frac{m}{q}", "elección óptima",
                             "con f = A xᵃ yᵇ, cada insumo recibe una parte fija del presupuesto",
                             Fuente(9818, "735", 754, "the following demand functions"), "s. n.", relacion="literal",
                             notacion="a → α; b → β"),
                    Ecuacion(r"\frac{df^*(c)}{dc} = \lambda(c)", "precio sombra", "lo que vale una unidad más de presupuesto",
                             Fuente(9818, "739", 758, "Economists call λ a shadow price of the resource"), "(18.2.2)", relacion="literal",
                             notacion="f* → V; c → m"),
                    Ecuacion(r"\frac{\partial f^*(r)}{\partial r_h} = \frac{\partial L(x, r)}{\partial r_h}", "envolvente",
                             "para un cambio pequeño basta el efecto directo: el reajuste de x e y no aporta",
                             Fuente(9818, "761", 780, "Then both the value function"), "(18.7.9)", relacion="literal",
                             notacion="r_h → p o q: ∂V/∂p = −λx*, ∂V/∂q = −λy*")],
        derivacion=[r"\alpha x^{\alpha - 1} y^{\beta} = \lambda p, \quad \beta x^{\alpha} y^{\beta - 1} = \lambda q",
                    r"\alpha V = \lambda p x, \quad \beta V = \lambda q y",
                    r"(\alpha + \beta)\,V = \lambda\,m \Rightarrow \lambda = \frac{(\alpha + \beta)\,V}{m}",
                    r"\frac{\partial L}{\partial p} = -\lambda x, \quad \frac{\partial L}{\partial q} = -\lambda y"],
        intuicion="En el óptimo da igual en qué se gaste el último sol, así que el primer sol adicional vale λ tanto si se "
                  "reajusta todo como si los insumos se quedan quietos. La diferencia aparece después: con los insumos fijos, "
                  "los médicos extra rinden cada vez menos y atender a más gente cuesta más que en el largo plazo.",
        equilibrio="Cada curva de corto plazo toca a la de largo en el presupuesto para el que sus insumos son los óptimos: esa "
                   "coincidencia de pendientes es el teorema de la envolvente.",
        limitaciones=["Calibración ilustrativa.", "λ vale para cambios pequeños: con Δm grande y α + β < 1, λ·Δm exagera lo que se gana y se queda corto con lo que se pierde.",
                      "Si el presupuesto no se agota hace falta Kuhn-Tucker (x06)."],
        evolucion="La elección óptima del consumidor (u05) es este problema con f como utilidad y λ como utilidad marginal del "
                  "ingreso; la envolvente da el costo marginal y las demandas de factores en u11. Con desigualdades, x06.",
        graficos=[FuenteGrafica("reproduce", Fuente(9821, "374", 394, "Total and average cost as a function"), "Figure 18.1",
                                ejes="la obra: Q y C; aquí: atenciones y gasto",
                                como="panel superior: el costo de largo plazo H(Q) como envolvente de los de corto plazo, aquí con dos "
                                     "niveles del factor fijo en vez de tres")],
        fuentes=[Fuente(9818, "739", 758, "Economists call λ a shadow price of the resource", "λ como precio sombra"),
                 Fuente(9821, "375", 395, "is a special case of the envelope theorem",
                        "la lectura marginal de λ es un caso de la envolvente"),
                 Fuente(9818, "761", 780, "Then both the value function f", "teorema de la envolvente (18.7.1)"),
                 Fuente(9821, "376", 396, "marginal cost 0C'/0q is equal to the multiplier", "el multiplicador es el costo marginal")],
    ),
    escenarios=[
        Escenario("recorte", "se recortan 30 en lugar de ampliar 60", {"dm": -30.0},
                  "Con insumos fijos el recorte cae entero sobre los médicos y se atiende menos que reajustando.",
                  cadena=["↓m", "y fijo en el corto plazo", "↓x más que en el largo", "se pierden más pacientes"],
                  fuente=Fuente(9818, "739", 758, "units less in case dc < 0")),
        Escenario("pequeno", "la ampliación es de 5", {"dm": 5.0},
                  "λ·Δm casi acierta y las dos curvas de corto plazo casi coinciden: la envolvente es un resultado de primer orden.",
                  cadena=["↓Δm", "corto plazo ≈ largo plazo", "ambos ≈ λ·Δm"],
                  fuente=Fuente(9818, "739", 758, "In particular, if dc is a small change in c, then")),
        Escenario("medicos_caros", "el precio de los médicos sube de 4 a 8", {"p": 8.0},
                  "Se contrata la mitad de médicos (el gasto en ellos es una parte fija del presupuesto) y baja λ: cada sol "
                  "compra menos atención.",
                  cadena=["↑p", "↓x*", "= gasto en médicos", "↓V", "↓λ"],
                  fuente=Fuente(9818, "736", 755, "the consumer should spend the fraction")),
    ],
    verificaciones=[
        Verificacion("el óptimo de Lagrange es el mejor reparto (malla)", _v_malla),
        Verificacion("λ = dV/dm con el óptimo recalculado", _v_precio_sombra),
        Verificacion("envolvente: ∂V/∂p = −λx* y ∂V/∂q = −λy*", _v_envolvente),
        Verificacion("corto plazo por debajo y tangente al largo plazo", _v_corto_plazo),
        Verificacion("Sydsæter et al., ejercicio 18.1.1", _v_sydsaeter),
        Verificacion("la figura: las curvas de corto plazo nunca bajan de la envolvente", _v_figura),
    ],
)

"""simuladores/mate/modelos/nivel_03/x04_optimizacion_una_variable.py — optimizar en una variable (sección III).

¿Cuánto debe producir un monopolista? Beneficio F(x) = R(x) − C(x) con demanda p = a − b·x y costo
C(x) = x³/3 − β·x² + α·x + k, sujeto a 0 ≤ x ≤ x_máx (capacidad).
  primer orden   F'(x) = 0  ⇔  R' = C'          (candidato interior)
  segundo orden  F''(x) < 0 ⇔  R'' < C''        (máximo local, no mínimo)
  global         comparar el máximo local interior con los extremos x = 0 y x = x_máx (Weierstrass)
Reúne: punto crítico, máximo y mínimo local, máximo de borde y máximo global.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _costo(p, x):
    return x ** 3 / 3 - p["beta"] * x ** 2 + p["alfa"] * x + p["k"]


def _beneficio(p, x):
    return (p["a"] - p["b"] * x) * x - _costo(p, x)


def _marginal(p, x):
    return (p["a"] - p["alfa"]) + 2 * (p["beta"] - p["b"]) * x - x ** 2


def _criticos(p):
    """Raíces reales de F'(x) = 0 dentro de (0, x_máx)."""
    B, C = p["beta"] - p["b"], p["a"] - p["alfa"]
    disc = B ** 2 + C
    if disc <= 0:
        return []
    return [x for x in (B - np.sqrt(disc), B + np.sqrt(disc)) if 0 < x < p["xmax"]]


def _optimo(p):
    """(x*, tipo) del máximo global: se compara cada punto crítico y los dos extremos."""
    cand = [(0.0, "borde x = 0")] + [(x, "interior") for x in _criticos(p)] + [(p["xmax"], "borde: capacidad")]
    return max(cand, key=lambda c: (_beneficio(p, c[0]), -c[0]))


def _resultados(p):
    x, _t = _optimo(p)
    return {"producción óptima x*": x, "precio en x*": p["a"] - p["b"] * x, "beneficio máximo": _beneficio(p, x),
            "beneficio de no producir": _beneficio(p, 0.0), "F'(x*): ingreso − costo marginal": _marginal(p, x),
            "F''(x*)": 2 * (p["beta"] - p["b"]) - 2 * x, "puntos críticos interiores": float(len(_criticos(p))),
            "beneficio a plena capacidad": _beneficio(p, p["xmax"])}


def _curvas(p):
    x, tipo = _optimo(p)
    z = np.linspace(0, p["xmax"], 250)
    cr = [c for c in _criticos(p) if abs(c - x) > 1e-9]
    puntos = [(c, _beneficio(p, c), "mínimo local" if 2 * (p["beta"] - p["b"]) - 2 * c > 0 else "máximo local") for c in cr]
    return {"lineas": {"beneficio $F(x)$": (z, _beneficio(p, z), config.AZUL2)},
            "equilibrio": (x, _beneficio(p, x)), "puntos": puntos,
            "anotacion": f"máximo global: {tipo}\n$F(x^*) = {_beneficio(p, x):.1f}$,  $F(0) = {_beneficio(p, 0.0):.1f}$\n"
                         f"$F'(x^*) = {_marginal(p, x):.2f}$"}


def _ecuaciones_calibradas(p):
    x, _t = _optimo(p)
    B, C = 2 * (p["beta"] - p["b"]), p["a"] - p["alfa"]
    return [f"$C(x) = x^3/3 - {p['beta']:.2f}\\,x^2 + {p['alfa']:.0f}\\,x + {p['k']:.0f}, \\quad R(x) = {p['a']:.0f}\\,x - {p['b']:.1f}\\,x^2$",
            f"$F'(x) = {C:.1f} {B:+.2f}\\,x - x^2$", f"$F''(x) = {B:.2f} - 2x, \\quad F''({x:.2f}) = {B - 2 * x:.2f}$",
            f"$x^* = {x:.2f}, \\quad F(x^*) = {_beneficio(p, x):.2f}, \\quad F(0) = {_beneficio(p, 0.0):.2f}$"]


_P0 = {"a": 100.0, "b": 1.0, "alfa": 111.0, "beta": 7.0, "k": 50.0, "xmax": 18.0}


def _v_pemberton():
    """El ejemplo numérico de Pemberton y Rau, §8.3: mínimo local en 1, máximo en 11, beneficio 334/3 y precio 89."""
    r, c = _resultados(_P0), _criticos(_P0)
    ok = (np.allclose(c, [1.0, 11.0]) and abs(r["beneficio máximo"] - 334 / 3) < 1e-9 and abs(r["precio en x*"] - 89) < 1e-9
          and abs(_beneficio(_P0, 1.0) + 166 / 3) < 1e-9)
    return ok, f"críticos {c[0]:.0f} y {c[1]:.0f}; F(11) = {r['beneficio máximo']:.4f} = 334/3; precio {r['precio en x*']:.0f}"


def _v_malla():
    """En 400 calibraciones al azar, el máximo elegido entre candidatos es el de una malla fina."""
    rng, peor = np.random.default_rng(3), 0.0
    for _ in range(400):
        p = {"a": rng.uniform(85, 120), "b": rng.uniform(0.5, 1.5), "alfa": rng.uniform(100, 120),
             "beta": rng.uniform(5, 9), "k": rng.uniform(0, 100), "xmax": rng.uniform(5, 20)}
        z = np.linspace(0, p["xmax"], 20001)
        peor = max(peor, float(np.max(_beneficio(p, z))) - _beneficio(p, _optimo(p)[0]))
    return peor < 1e-9, f"ninguna malla supera al candidato elegido (ventaja máxima {peor:.1e})"


def _v_segundo_orden():
    """Con F'' < 0 el ingreso marginal corta al costo marginal desde arriba; en el mínimo local, desde abajo."""
    R1 = lambda x: _P0["a"] - 2 * _P0["b"] * x                                               # noqa: E731
    C1 = lambda x: x ** 2 - 2 * _P0["beta"] * x + _P0["alfa"]                                 # noqa: E731
    signos = [(R1(x - 0.1) - C1(x - 0.1) > 0, R1(x + 0.1) - C1(x + 0.1) > 0) for x in (1.0, 11.0)]
    return signos == [(False, True), (True, False)], "x = 1: de abajo arriba (mínimo); x = 11: de arriba abajo (máximo)"


def _v_sydsaeter():
    """Ejemplo 9.5.2 de Sydsæter et al.: p = 121 y C(Q) = 0,02Q³ − 3Q² + 175Q + 500 en [0, 110]; F' = 0 da 10 y 90."""
    g = lambda q: 121 * q - (0.02 * q ** 3 - 3 * q ** 2 + 175 * q + 500)                      # noqa: E731
    raices = np.sort(np.roots([-0.06, 6, 121 - 175]))
    z = np.linspace(0, 110, 110001)
    return np.allclose(raices, [10, 90]) and abs(z[np.argmax(g(z))] - 90) < 1e-3, \
        f"críticos {raices[0]:.0f} y {raices[1]:.0f}; el máximo en la malla es {z[np.argmax(g(z))]:.0f}"


def _v_borde():
    """En un máximo de borde no se cumple F' = 0, sino F'(0) ≤ 0 o F'(x_máx) ≥ 0."""
    cierre, tope = dict(_P0, a=85.0, beta=6.5), dict(_P0, xmax=8.0)
    x1, x2 = _optimo(cierre)[0], _optimo(tope)[0]
    return x1 == 0 and _marginal(cierre, x1) < 0 and x2 == 8 and _marginal(tope, x2) > 0, \
        f"cierre: F'(0) = {_marginal(cierre, 0.0):.1f} < 0; capacidad: F'(8) = {_marginal(tope, 8.0):.1f} > 0"


def _v_figura():
    """Figura 8.9: la curva base es F(x) = −x³/3 + 6x² − 11x − 50 y pasa por (0, −50), (1, −166/3) y (11, 334/3)."""
    z, F, _c = _curvas(_P0)["lineas"]["beneficio $F(x)$"]
    e = float(np.max(np.abs(F - (-z ** 3 / 3 + 6 * z ** 2 - 11 * z - 50))))
    return e < 1e-9 and z[0] == 0 and abs(F[0] + 50) < 1e-9, f"desvío máximo respecto de la ecuación impresa: {e:.0e}"


MODELO = Modelo(
    id="x04", nivel=3, nombre="Optimizar en una variable: punto crítico, máximo local y máximo global",
    xlabel="Producción ($x$)", ylabel="Beneficio, en soles",
    parametros=[
        Parametro("a", _P0["a"], 85, 120, 1, "Precio máximo a", grupo="demanda", unidad="S/",
                  definicion="precio al que no se vende nada"),
        Parametro("b", _P0["b"], 0.5, 1.5, 0.1, "Pendiente de la demanda b", grupo="demanda", unidad="S/ por unidad",
                  definicion="cuánto baja el precio por unidad vendida"),
        Parametro("alfa", _P0["alfa"], 100, 120, 1, "Costo marginal inicial α", grupo="costo", unidad="S/",
                  definicion="costo marginal en x = 0: si supera al precio máximo, empezar a producir pierde"),
        Parametro("beta", _P0["beta"], 5, 9, 0.25, "Abaratamiento β", grupo="costo", unidad="S/ por unidad²",
                  definicion="la mitad de lo que baja el costo marginal por unidad cerca de x = 0, antes de empezar a subir"),
        Parametro("k", _P0["k"], 0, 100, 5, "Costo fijo k", grupo="costo", unidad="S/",
                  definicion="se paga aunque no se produzca"),
        Parametro("xmax", _P0["xmax"], 5, 20, 1, "Capacidad x_máx", grupo="restricción", unidad="unidades",
                  definicion="lo más que se puede producir: cierra el intervalo y asegura que el máximo existe"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Igualar ingreso y costo marginal, ¿basta para saber cuánto producir? ¿Y si hay dos cantidades que lo cumplen?",
        contexto="Cournot fue, en el siglo XIX, el primero en usar el cálculo diferencial para maximizar en economía. Que un punto crítico puede ser el peor de los alrededores, "
                 "y que el mejor puede estar en un extremo, es lo que resuelven las condiciones de segundo orden y la "
                 "comparación de candidatos.",
        autores="Weierstrass, la existencia del máximo; Cournot (siglo XIX), su uso económico; el ejemplo es de Pemberton y Rau.",
        supuestos=["Beneficio derivable en el intervalo [0, x_máx].", "Demanda lineal y costo cúbico: costo marginal en U.",
                   "Se puede no producir y perder solo el costo fijo."],
        variables=[("x*, F(x*)", "producción y beneficio óptimos — endógenas"), ("a, b", "demanda — exógenas"),
                   ("α, β, k, x_máx", "costo y capacidad — exógenas")],
        ecuaciones=[Ecuacion(r"R'(Q^*) = C'(Q^*)", "primer orden",
                             "en un máximo interior, lo que entra por la última unidad es lo que cuesta",
                             Fuente(9818, "341", 360, "production should be adjusted to a point where the marginal revenue is equal to the"), "(9.5.1)", relacion="literal",
                             notacion="Q → x"),
                    Ecuacion(r"f'(c) = 0,\; f''(c) < 0", "segundo orden",
                             "el punto crítico es un máximo local estricto: el ingreso marginal corta al costo marginal desde arriba",
                             Fuente(9818, "348", 367, "is a strict local maximum point"), "9.6.2", relacion="literal",
                             notacion="f → F (beneficio); c → x*"),
                    Ecuacion(r"F'(0) < 0", "máximo de borde", "condición suficiente para que no producir sea un máximo local",
                             Fuente(9821, "150", 170, "sufficient condition for a local maximum of this kind is"), "s. n.", relacion="literal"),
                    Ecuacion(r"C(x) = \frac{1}{3} x^3 - 7 x^2 + 111 x + 50, \quad R(x) = 100 x - x^2", "el ejemplo",
                             "costo e ingreso de la base; los deslizadores cambian sus coeficientes",
                             Fuente(9821, "150", 170, "Suppose the monopolist faces the demand function"), "s. n.", relacion="literal",
                             notacion="7 → β, 111 → α, 50 → k, 100 → a, 1 → b")],
        derivacion=[r"F(x) = a x - b x^2 - x^3/3 + \beta x^2 - \alpha x - k",
                    r"F'(x) = (a - \alpha) + 2(\beta - b)\,x - x^2 = 0",
                    r"x = (\beta - b) \pm \sqrt{(\beta - b)^2 + (a - \alpha)}",
                    r"F''(x) = 2(\beta - b) - 2x < 0 \Rightarrow x > \beta - b"],
        intuicion="Donde el beneficio marginal pasa de negativo a positivo hay un valle; donde pasa de positivo a negativo, una cima. "
                  "Pero el terreno no acaba en la cima: hay que mirar también los bordes. Con poca demanda, la cima queda "
                  "por debajo de no producir, y cumplir R' = C' sería un error.",
        equilibrio="El punto marcado es el máximo global. Si está en un borde, F' no vale cero: en x = 0 es negativo y en la "
                   "capacidad es positivo.",
        limitaciones=["Calibración ilustrativa (la base es el ejemplo numérico de Pemberton y Rau).",
                      "Con F'' = 0 la prueba no decide: hay que mirar el signo de F' a los lados.",
                      "Una sola variable: con dos hace falta la hessiana (x07)."],
        evolucion="La condición de borde con su desigualdad es el caso más simple de Kuhn-Tucker (x06); con una restricción de "
                  "igualdad aparece el multiplicador de Lagrange (x05). Es la regla de decisión de u11 (costos) y u17 (Cournot).",
        graficos=[FuenteGrafica("reproduce", Fuente(9821, "151", 171, "Monopolist’s profit as a function of output"), "Figure 8.9",
                                ejes="producción en el horizontal y beneficio en el vertical, como en la obra",
                                como="la curva de beneficio con su mínimo local y su máximo; con la base es la misma figura")],
        fuentes=[Fuente(9821, "150", 170, "the marginal revenue curve cuts the marginal cost curve from above",
                        "condición de segundo orden del monopolista"),
                 Fuente(9821, "151", 171, "the classification of critical points to the global maximum",
                        "el ejemplo numérico: mínimo en 1, máximo en 11, 334/3"),
                 Fuente(9818, "341", 360, "the maximum proﬁt occurs at that point", "varias soluciones de R' = C'"),
                 Fuente(9818, "348", 367, "is a strict local maximum point", "prueba de la segunda derivada")],
    ),
    escenarios=[
        Escenario("cierre", "demanda débil y menos abaratamiento (a = 85, β = 6,5)", {"a": 85.0, "beta": 6.5},
                  "Sigue habiendo una cantidad con R' = C' y F'' < 0, pero su beneficio es menor que el de no producir.",
                  cadena=["↓a, ↓β", "la cima baja", "F(cima) < F(0)", "máximo global en x = 0", "cerrar"],
                  fuente=Fuente(9821, "150", 170, "The other possibility is where we have a boundary local maximum")),
        Escenario("capacidad", "la capacidad cae a 8", {"xmax": 8.0},
                  "El óptimo sin restricción (11) ya no cabe: se produce a tope y F' queda positivo (21), más o menos lo que valdría una unidad más.",
                  cadena=["↓x_máx", "11 no es factible", "x* = 8", "F'(8) > 0", "ampliar capacidad vale F'"],
                  fuente=Fuente(9818, "341", 360, "that maximum might occur")),
        Escenario("sin_minimo", "el precio máximo supera al costo inicial (a = 105, α = 100)", {"a": 105.0, "alfa": 100.0},
                  "F'(0) es positivo: desaparecen el mínimo local y el máximo de borde, y solo queda la cima.",
                  cadena=["a > α", "F'(0) > 0", "ya no hay valle", "un solo máximo", "↑x*"],
                  fuente=Fuente(9821, "150", 170, "necessary condition for such a boundary local maximum is")),
    ],
    verificaciones=[
        Verificacion("Pemberton y Rau, §8.3: el monopolista con dos puntos críticos", _v_pemberton),
        Verificacion("el máximo global coincide con una malla en 400 calibraciones", _v_malla),
        Verificacion("segundo orden: cómo corta el ingreso marginal al costo marginal", _v_segundo_orden),
        Verificacion("Sydsæter et al., ejemplo 9.5.2", _v_sydsaeter),
        Verificacion("en el borde vale la desigualdad, no F' = 0", _v_borde),
        Verificacion("la figura: la curva es la del ejemplo de Pemberton y Rau", _v_figura),
    ],
)

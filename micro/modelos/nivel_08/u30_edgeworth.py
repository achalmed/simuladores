"""simuladores/micro/modelos/nivel_08/u30_edgeworth.py — economía de intercambio en la caja de Edgeworth (sección VIII).

Dos consumidores y dos bienes; preferencias Cobb-Douglas de exponentes α (el 1) y β (el 2) —ejercicio 21 de Vial y
Zurita— y dotaciones e¹, e². Precio relativo p = p1/p2:
  demandas            x1ⁱ = αⁱ(p·e1ⁱ + e2ⁱ)/p            (α es la fracción del ingreso gastada en el bien 1)
  vaciado del bien 1  p* = (α·e2¹ + β·e2²)/[(1−α)·e1¹ + (1−β)·e1²];  el bien 2 se vacía por la ley de Walras
  curva de contrato   tangencia de las curvas de indiferencia; el núcleo es su tramo dentro de la lente de e
Reúne intercambio, equilibrio walrasiano, ley de Walras, núcleo, eficiencia de Pareto y los dos teoremas del bienestar.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _totales(p):
    return p["e11"] + p["e21"], p["e12"] + p["e22"]


def _precio(p):
    return (p["alfa"] * p["e12"] + p["beta"] * p["e22"]) / ((1 - p["alfa"]) * p["e11"] + (1 - p["beta"]) * p["e21"])


def _demanda(a, e1, e2, pr):
    m = pr * e1 + e2
    return a * m / pr, (1 - a) * m


def _wea(p):
    pr = _precio(p)
    return (*_demanda(p["alfa"], p["e11"], p["e12"], pr), pr)


def _contrato(p, x1):
    """x2 del consumidor 1 sobre la curva de contrato para cada x1."""
    (W1, W2), a, b = _totales(p), p["alfa"], p["beta"]
    return b * (1 - a) * x1 * W2 / (a * (1 - b) * (W1 - x1) + b * (1 - a) * x1)


def _u(a, x1, x2):
    return np.maximum(x1, 0) ** a * np.maximum(x2, 0) ** (1 - a)


def _nucleo(p):
    """(x1 mínimo, x1 máximo) de la curva de contrato que nadie rechaza frente a su dotación (bisección)."""
    W1, W2 = _totales(p)
    f1 = lambda x: _u(p["alfa"], x, _contrato(p, x)) - _u(p["alfa"], p["e11"], p["e12"])
    f2 = lambda x: _u(p["beta"], W1 - x, W2 - _contrato(p, x)) - _u(p["beta"], p["e21"], p["e22"])

    def raiz(f, crece):
        lo, hi = 0.0, W1
        for _ in range(80):
            m = (lo + hi) / 2
            if (f(m) > 0) == crece:
                hi = m
            else:
                lo = m
        return (lo + hi) / 2
    return raiz(f1, True), raiz(f2, False)


def _resultados(p):
    x1, x2, pr = _wea(p)
    W1, W2 = _totales(p)
    lo, hi = _nucleo(p)
    return {"precio relativo p*": pr, "bien 1 del consumidor 1": x1, "bien 2 del consumidor 1": x2,
            "bien 1 del consumidor 2": W1 - x1, "bien 2 del consumidor 2": W2 - x2,
            "bien 1 que vende el consumidor 1": p["e11"] - x1,
            "núcleo: menos bien 1 para el consumidor 1": lo, "núcleo: más bien 1 para el consumidor 1": hi}


def _indiferencia(a, u, total):
    """(x1, x2) de la curva de indiferencia de nivel u dentro de una caja."""
    W1, W2 = total
    x = np.linspace(W1 / 400, W1, 400)
    y = (u / x ** a) ** (1 / (1 - a))
    y[y > W2] = np.nan
    return x, y


def _curvas(p):
    W1, W2 = W = _totales(p)
    x1, x2, pr = _wea(p)
    a, b = p["alfa"], p["beta"]
    c = np.linspace(0, W1, 300)
    xr = np.linspace(0, W1, 300)
    yr = p["e12"] + pr * (p["e11"] - xr)
    yr[(yr < 0) | (yr > W2)] = np.nan

    def par(a, dotacion, asignacion, invertida):
        xs, ys = [], []
        for q in (dotacion, asignacion):
            x, y = _indiferencia(a, float(_u(a, *q)), W)
            xs += [W1 - x if invertida else x, [np.nan]]
            ys += [W2 - y if invertida else y, [np.nan]]
        return np.concatenate(xs), np.concatenate(ys)
    i1 = par(a, (p["e11"], p["e12"]), (x1, x2), False)
    i2 = par(b, (p["e21"], p["e22"]), (W1 - x1, W2 - x2), True)
    lo, hi = _nucleo(p)
    return {"lineas": {"curva de contrato": (c, _contrato(p, c), config.VERDE), "recta de precios por e": (xr, yr, config.GRIS),
                       "indiferencia del consumidor 1": (*i1, config.AZUL2), "indiferencia del consumidor 2": (*i2, config.ROJO)},
            "puntos": [(p["e11"], p["e12"], "e"), (lo, float(_contrato(p, lo)), "c"), (hi, float(_contrato(p, hi)), "c")],
            "equilibrio": (x1, x2),
            "anotacion": f"$p^* = {pr:.3f}$;  caja de {W1:.1f} por {W2:.1f}\nnúcleo: tramo c–c de la curva de contrato"}


def _ecuaciones_calibradas(p):
    x1, x2, pr = _wea(p)
    a, b = p["alfa"], p["beta"]
    return [f"$x_1^1 = {a:.2f}\\,\\frac{{{p['e11']:.1f}\\,p + {p['e12']:.1f}}}{{p}}, \\quad x_1^2 = {b:.2f}\\,\\frac{{{p['e21']:.1f}\\,p + {p['e22']:.1f}}}{{p}}$",
            f"$p^* = \\frac{{{a:.2f}\\cdot {p['e12']:.1f} + {b:.2f}\\cdot {p['e22']:.1f}}}{{{1 - a:.2f}\\cdot {p['e11']:.1f} + {1 - b:.2f}\\cdot {p['e21']:.1f}}} = {pr:.3f}$",
            f"$(x_1^1, x_2^1) = ({x1:.2f},\\ {x2:.2f})$"]


# Ejercicio 5.11 de Jehle y Reny: u1 = (x1·x2)² (α = 1/2), u2 = ln x1 + 2 ln x2 (β = 1/3), e1 = (18, 4), e2 = (3, 6).
_P0 = {"alfa": 0.5, "beta": 1 / 3, "e11": 18.0, "e12": 4.0, "e21": 3.0, "e22": 6.0}
_E2 = 10 / 3 - (10 / 3) / 10.5 * 7.5                    # bien 2 que deja a e* en la recta de apoyo de x̄ = (10,5; 10/3)


def _v_walras():
    """El mercado del bien 2, que no se usó para hallar p*, también se vacía; y Σ p·z = 0 a cualquier precio."""
    rng, peor = np.random.default_rng(3), 0.0
    for _ in range(200):
        p = dict(zip(_P0, [*rng.uniform(.1, .9, 2), *rng.uniform(1, 30, 4)]))
        W1, W2 = _totales(p)
        for pr in (_precio(p), 0.3, 2.0):
            d1, d2 = _demanda(p["alfa"], p["e11"], p["e12"], pr), _demanda(p["beta"], p["e21"], p["e22"], pr)
            peor = max(peor, abs(pr * (d1[0] + d2[0] - W1) + d1[1] + d2[1] - W2))
        d1, d2 = (_demanda(p[k], p[e1], p[e2], _precio(p)) for k, e1, e2 in (("alfa", "e11", "e12"), ("beta", "e21", "e22")))
        peor = max(peor, abs(d1[1] + d2[1] - W2))
    return peor < 1e-9, f"exceso de demanda valorado y exceso del bien 2: máximo {peor:.1e} en 200 economías"


def _v_utilidad():
    """La demanda es el óptimo: búsqueda en malla sobre la recta presupuestaria de cada consumidor."""
    peor = 0.0
    pr = _precio(_P0)
    for a, e1, e2 in ((_P0["alfa"], 18.0, 4.0), (_P0["beta"], 3.0, 6.0)):
        m = pr * e1 + e2
        x = np.linspace(0, m / pr, 200001)
        peor = max(peor, abs(x[np.argmax(_u(a, x, m - pr * x))] - _demanda(a, e1, e2, pr)[0]))
    return peor < 1e-3, f"p* = {pr:.4f} = 4/11; error máximo de la demanda {peor:.1e}"


def _v_primero():
    """Primer teorema y núcleo: ninguna asignación de una malla de la caja mejora a los dos frente al equilibrio."""
    x1, x2, _ = _wea(_P0)
    W1, W2 = _totales(_P0)
    X, Y = np.meshgrid(np.linspace(0, W1, 1201), np.linspace(0, W2, 1201))
    g1, g2 = _u(.5, X, Y) - _u(.5, x1, x2), _u(1 / 3, W1 - X, W2 - Y) - _u(1 / 3, W1 - x1, W2 - x2)
    lo, hi = _nucleo(_P0)
    ok = float(np.minimum(g1, g2).max()) < 1e-9 and lo < x1 < hi and abs(float(_contrato(_P0, x1)) - x2) < 1e-9
    return ok, f"nadie mejora sin que otro pierda; x1 = {x1:.2f} dentro del núcleo [{lo:.2f}, {hi:.2f}]"


def _v_segundo():
    """Segundo teorema: con cualquier asignación de la curva de contrato como dotación no hay comercio."""
    peor = 0.0
    W1, W2 = _totales(_P0)
    for x in np.linspace(1, W1 - 1, 15):
        y = float(_contrato(_P0, x))
        q = dict(_P0, e11=x, e12=y, e21=W1 - x, e22=W2 - y)
        peor = max(peor, abs(_wea(q)[0] - x), abs(_wea(q)[1] - y))
    q = dict(_P0, e12=_E2, e22=10 - _E2)
    ok = peor < 1e-9 and abs(_wea(q)[0] - 10.5) < 1e-9 and abs(_wea(q)[1] - 10 / 3) < 1e-9
    return ok, f"15 asignaciones eficientes se sostienen como equilibrio (error {peor:.1e}); la transferencia lleva a (10,5; 3,33)"


def _v_precio():
    """p* por bisección del exceso de demanda frente a la fórmula, y solo importan los precios relativos."""
    lo, hi = 1e-6, 1e3
    z = lambda pr: sum(_demanda(_P0[k], _P0[a], _P0[b], pr)[0] for k, a, b in (("alfa", "e11", "e12"), ("beta", "e21", "e22"))) - 21
    for _ in range(100):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if z(m) > 0 else (lo, m)
    return abs(lo - 4 / 11) < 1e-9, f"p* por bisección = {lo:.6f}; fórmula = {_precio(_P0):.6f} (4/11)"


MODELO = Modelo(
    id="u30", nivel=8, nombre="Caja de Edgeworth: equilibrio walrasiano, núcleo y teoremas del bienestar",
    xlabel="Bien 1 del consumidor 1 ($x_1^1$)", ylabel="Bien 2 del consumidor 1 ($x_2^1$)",
    parametros=[
        Parametro("alfa", _P0["alfa"], 0.1, 0.9, 0.05, "Gusto del consumidor 1 por el bien 1 (α)", grupo="preferencias",
                  definicion="fracción de su ingreso que el consumidor 1 gasta en el bien 1", unidad="fracción"),
        Parametro("beta", _P0["beta"], 0.1, 0.9, 0.05, "Gusto del consumidor 2 por el bien 1 (β)", grupo="preferencias",
                  definicion="fracción de su ingreso que el consumidor 2 gasta en el bien 1", unidad="fracción"),
        Parametro("e11", _P0["e11"], 1, 30, 0.5, "Dotación de bien 1 del consumidor 1", grupo="dotaciones", unidad="unidades",
                  definicion="bien 1 que tiene el consumidor 1 antes de comerciar"),
        Parametro("e12", _P0["e12"], 0.5, 30, 0.5, "Dotación de bien 2 del consumidor 1", grupo="dotaciones", unidad="unidades",
                  definicion="bien 2 que tiene el consumidor 1 antes de comerciar"),
        Parametro("e21", _P0["e21"], 1, 30, 0.5, "Dotación de bien 1 del consumidor 2", grupo="dotaciones", unidad="unidades",
                  definicion="bien 1 que tiene el consumidor 2 antes de comerciar"),
        Parametro("e22", _P0["e22"], 0.5, 30, 0.5, "Dotación de bien 2 del consumidor 2", grupo="dotaciones", unidad="unidades",
                  definicion="bien 2 que tiene el consumidor 2 antes de comerciar"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si dos personas comercian lo que ya tienen y solo miran los precios, ¿acaban en un reparto que no se puede "
                 "mejorar para uno sin empeorar para el otro? ¿Y se puede llegar así a cualquier reparto eficiente?",
        contexto="Edgeworth estudió en 1881 a qué acuerdos puede llegar un trueque entre dos; Walras, qué precios vacían a la "
                 "vez todos los mercados. La caja junta las dos preguntas en un dibujo: cada punto es un reparto posible.",
        autores="Edgeworth (1881), Walras (1874), Pareto (1906); Arrow y Debreu demuestran los teoremas generales.",
        supuestos=["Dos consumidores y dos bienes; no hay producción.",
                   "Los dos toman los precios como dados.",
                   "Preferencias Cobb-Douglas, propias de cada uno, y dotaciones positivas.",
                   "Cada uno solo se preocupa de lo que consume."],
        variables=[("p, x_1^1, x_2^1", "precio relativo del bien 1 y consumo del consumidor 1 — endógenas"),
                   ("α, β", "gusto de cada uno por el bien 1 — exógenas"), ("e¹, e²", "dotaciones — exógenas")],
        ecuaciones=[Ecuacion("u^1 = (x_1^1)^{\\alpha}\\,(x_2^1)^{1-\\alpha}, \\quad u^2 = (x_1^2)^{\\beta}\\,(x_2^2)^{1-\\beta}", "preferencias",
                             "α y β dicen cuánto pesa el bien 1 para cada uno",
                             Fuente(1557, "225", 233, "dores, A y B, con preferencias representadas por"), "s. n.", relacion="literal",
                             notacion="A → 1; B → 2 (superíndices)"),
                    Ecuacion("x_1^i = \\alpha^i\\, \\frac{p\\, e_1^i + e_2^i}{p}", "demanda del bien 1",
                             "cada uno gasta en el bien 1 la fracción α de lo que vale su dotación",
                             Fuente(1557, "60", 68, "ingreso que se dedica al pago del bien 1 es"), "s. n.", relacion="algebra",
                             pasos="el gasto en el bien 1 es la fracción α del ingreso, p·x1 = α·m; el ingreso es el valor de la dotación, m = p·e1 + e2 (Jehle y Reny, p. 211), y se divide entre p"),
                    Ecuacion("x_1^1 + x_1^2 = e_1^1 + e_1^2", "vaciado del mercado del bien 1",
                             "lo que los dos quieren consumir es lo que hay; el bien 2 se vacía por la ley de Walras",
                             Fuente(1654, "212", 229, "where total quantity demanded equals total quantity supplied"), "s. n.", relacion="literal"),
                    Ecuacion("p^* = \\frac{\\alpha\\, e_2^1 + \\beta\\, e_2^2}{(1-\\alpha)\\, e_1^1 + (1-\\beta)\\, e_1^2}", "precio de equilibrio",
                             "el único precio relativo que vacía los dos mercados",
                             Fuente(1654, "212", 229, "where total quantity demanded equals total quantity supplied"), "s. n.", relacion="algebra",
                             pasos="se ponen las dos demandas en el vaciado del bien 1, se multiplica por p y se despeja p"),
                    Ecuacion("\\frac{\\alpha}{1-\\alpha}\\, \\frac{x_2^1}{x_1^1} = \\frac{\\beta}{1-\\beta}\\, \\frac{x_2^2}{x_1^2}", "curva de contrato",
                             "los repartos en que las dos relaciones de sustitución son iguales: los eficientes",
                             Fuente(1557, "225", 233, "en las soluciones interiores, como se ilustra con la línea gruesa"), "s. n.", relacion="algebra",
                             pasos="la tangencia de las curvas de indiferencia que define la curva de contrato, escrita con la relación marginal de sustitución de cada Cobb-Douglas")],
        derivacion=["p\\,(x_1^i - e_1^i) + (x_2^i - e_2^i) = 0",
                    "x_1^i = \\alpha^i\\,\\frac{p\\,e_1^i + e_2^i}{p}",
                    "\\alpha\\,(p\\,e_1^1 + e_2^1) + \\beta\\,(p\\,e_1^2 + e_2^2) = p\\,(e_1^1 + e_1^2)",
                    "p^* = \\frac{\\alpha\\, e_2^1 + \\beta\\, e_2^2}{(1-\\alpha)\\, e_1^1 + (1-\\beta)\\, e_1^2}",
                    "\\frac{\\alpha}{1-\\alpha}\\,\\frac{x_2^1}{x_1^1} = p^* = \\frac{\\beta}{1-\\beta}\\,\\frac{x_2^2}{x_1^2}"],
        intuicion="Los dos ven el mismo precio, así que los dos ajustan su consumo hasta valorar una unidad del bien 1 en lo "
                  "mismo: ya no queda cambio que convenga a ambos. Por eso el mercado llega a la curva de contrato. A qué punto "
                  "llega depende de lo que cada uno traía.",
        equilibrio="Con estas preferencias y dotaciones positivas hay un solo precio relativo de equilibrio. El reparto queda en "
                   "el núcleo: dentro de la lente que forman las dos curvas de indiferencia de la dotación y sobre la curva de contrato.",
        limitaciones=["Eficiente no es justo: el equilibrio depende del reparto inicial.",
                      "Dos personas que toman el precio como dado es una figura: la obra lo lee como dos tipos con muchos consumidores.",
                      "Con otras preferencias puede haber varios equilibrios.",
                      "Las preferencias y dotaciones de la base son las de un ejercicio de la obra; no son datos."],
        evolucion="Las demandas son las del consumidor (u05, u07); con producción y bienes públicos o externalidades el primer "
                  "teorema falla (u32, u33).",
        fuentes=[Fuente(1654, "252", 269, "(c) Find a Walrasian equilibrium and compute the WEA.", "la economía de la base: ejercicio 5.11"),
                 Fuente(1654, "217", 234, "Under the hypotheses of Theorem 5.6, every Walrasian equilibrium allocation is Pareto", "primer teorema del bienestar"),
                 Fuente(1557, "226", 234, "menor que el inicial (antes de intercambiar), le llamaremos curva de con", "curva de contrato restringida")],
        graficos=[FuenteGrafica("reproduce", Fuente(1654, "213", 230, "Walrasian equilibrium in the Edgeworth box.", "la caja con su equilibrio"),
                                "Figure 5.4", "x1 en el horizontal y x2 en el vertical; el origen del consumidor 2 es la esquina noreste",
                                "la curva de contrato CC con el tramo c–c del núcleo, las dos curvas de indiferencia de cada uno (por e y por el "
                                "equilibrio), la recta de precios por e y el equilibrio")],
    ),
    escenarios=[
        Escenario("segundo_teorema", "se quiere el reparto eficiente (10,5; 3,33): se transfiere bien 2 y se deja comerciar",
                  {"e12": _E2, "e22": 10 - _E2},
                  "Se pasan unas 3 unidades del bien 2 del consumidor 1 al 2. La dotación queda en la recta que sostiene el reparto deseado, y el "
                  "comercio libre lleva exactamente a él.",
                  cadena=["reparto eficiente elegido", "su recta de apoyo", "transferencia de bien 2 hasta esa recta", "comercio a precio p*", "se llega al reparto elegido"],
                  fuente=Fuente(1654, "218", 235, "If initial endowments could be redistributed to")),
        Escenario("sin_comercio", "la dotación ya es eficiente", {"e11": 10.5, "e12": 10 / 3, "e21": 10.5, "e22": 10 - 10 / 3},
                  "Si lo que tiene cada uno ya está en la curva de contrato, el equilibrio es quedarse como están: las curvas de indiferencia se "
                  "tocan en la dotación, la lente desaparece y el núcleo se reduce a ese punto.",
                  cadena=["e en la curva de contrato", "las relaciones de sustitución ya son iguales", "p* = esa relación", "nadie comercia", "c, c y x* coinciden"],
                  fuente=Fuente(1654, "218", 235, "is a Walrasian equilibrium allocation of the resulting exchange")),
    ],
    verificaciones=[
        Verificacion("ley de Walras en 200 economías", _v_walras),
        Verificacion("la demanda es el óptimo del consumidor (malla)", _v_utilidad),
        Verificacion("precio de equilibrio por bisección: 4/11", _v_precio),
        Verificacion("primer teorema y núcleo: nada en la caja lo mejora", _v_primero),
        Verificacion("segundo teorema: toda asignación eficiente se sostiene", _v_segundo),
    ],
)

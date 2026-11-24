"""simuladores/mate/modelos/nivel_07/x11_funcion_implicita.py — función implícita y estática comparativa (sección VII).

Si sube el ingreso, ¿cuánto sube el precio, aunque no se pueda despejar? El equilibrio define p como función implícita de y:
  E(p, y, t) = D(p + t, y) − S(p) = 0,   D = 100·(y/100)^η·((p+t)/10)^(−a),   S = 100·(p/10)^b
  dp/dy = −E_y/E_p = D_y/(S' − D_p),      dp/dt = D_p/(S' − D_p)
p es lo que recibe el vendedor y p + t lo que paga el comprador. Condición: E_p ≠ 0 (aquí E_p < 0 siempre).
Reúne: regla de derivación implícita, estática comparativa, reparto de un impuesto, y su aproximación local.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _demanda(p, precio, y):
    return 100 * (y / 100) ** p["eta"] * (precio / 10) ** (-p["a"])


def _oferta(p, precio):
    return 100 * (precio / 10) ** p["b"]


def _precio(p, y, t=None):
    """Precio del vendedor que vacía el mercado, por bisección (E es decreciente en p); admite y vectorial."""
    t = p["t"] if t is None else t
    y = np.asarray(y, float)
    lo, hi = np.full_like(y, 1e-9), np.full_like(y, 1e4)
    for _ in range(90):
        m = 0.5 * (lo + hi)
        exceso = _demanda(p, m + t, y) - _oferta(p, m) > 0
        lo, hi = np.where(exceso, m, lo), np.where(exceso, hi, m)
    return 0.5 * (lo + hi)


def _derivadas(p, pr, y, t):
    """(D_p, D_y, S') en el equilibrio."""
    D, S = _demanda(p, pr + t, y), _oferta(p, pr)
    return -p["a"] * D / (pr + t), p["eta"] * D / y, p["b"] * S / pr


def _resultados(p):
    pr = float(_precio(p, p["y"]))
    Dp, Dy, Sp = _derivadas(p, pr, p["y"], p["t"])
    dpdy, dpdt = Dy / (Sp - Dp), Dp / (Sp - Dp)
    nuevo = float(_precio(p, p["y"] + p["dy"]))
    return {"precio del vendedor p*": pr, "precio del comprador p* + t": pr + p["t"], "cantidad q*": float(_oferta(p, pr)),
            "dp/dy (función implícita)": dpdy, "predicción (dp/dy)·Δy": dpdy * p["dy"], "cambio exacto de p": nuevo - pr,
            "dp/dt del vendedor": dpdt, "parte del impuesto que paga el comprador (%)": 100 * (1 + dpdt),
            "E_p (pendiente del exceso)": Dp - Sp}


def _curvas(p):
    r = _resultados(p)
    pr, q = r["precio del vendedor p*"], r["cantidad q*"]
    y1 = p["y"] + p["dy"]
    p1 = float(_precio(p, y1))
    z = np.linspace(0.35 * min(pr, p1), 1.7 * max(pr, p1), 150)
    tope = 1.9 * max(q, float(_oferta(p, p1)))
    corta = lambda v: np.where(v <= tope, v, np.nan)                                         # noqa: E731
    return {"lineas": {"oferta $S$": (corta(_oferta(p, z)), z, config.ROJO),
                       "demanda $D_0$ (ingreso $y$)": (corta(_demanda(p, z + p["t"], p["y"])), z, config.AZUL2),
                       "demanda $D_1$ (ingreso $y + \\Delta y$)": (corta(_demanda(p, z + p["t"], y1)), z, config.CIAN)},
            "puntos": [(q, pr, "$p_0$"), (float(_oferta(p, p1)), p1, "$p_1$")],
            "anotacion": (f"$dp/dy = -E_y / E_p = {r['dp/dy (función implícita)']:.4f}$\n"
                          f"$\\Delta p$: predicción {r['predicción (dp/dy)·Δy']:+.3f}, exacto {r['cambio exacto de p']:+.3f}\n"
                          f"de un sol más de impuesto, {r['parte del impuesto que paga el comprador (%)']:.0f} % lo paga el comprador")}


def _ecuaciones_calibradas(p):
    pr = float(_precio(p, p["y"]))
    Dp, Dy, Sp = _derivadas(p, pr, p["y"], p["t"])
    return [f"$E(p, y) = 100\\,(y/100)^{{{p['eta']:.2f}}}\\,\\left(\\frac{{p + {p['t']:.1f}}}{{10}}\\right)^{{-{p['a']:.2f}}} - "
            f"100\\,(p/10)^{{{p['b']:.2f}}} = 0$", f"$p^* = {pr:.3f}, \\quad E_y = {Dy:.3f}, \\quad E_p = {Dp - Sp:.3f}$",
            f"$\\frac{{dp}}{{dy}} = -\\frac{{{Dy:.3f}}}{{{Dp - Sp:.3f}}} = {Dy / (Sp - Dp):.4f}$",
            f"$\\frac{{dp}}{{dt}} = \\frac{{{Dp:.3f}}}{{{Sp:.3f} - ({Dp:.3f})}} = {Dp / (Sp - Dp):.4f}$"]


_P0 = {"y": 100.0, "dy": 50.0, "t": 0.0, "a": 1.0, "eta": 0.8, "b": 0.6}


def _v_cerrada():
    """Sin impuesto el precio se puede despejar: p = 10·(y/100)^(η/(a+b)); la bisección da lo mismo."""
    peor = max(abs(float(_precio(_P0, y)) - 10 * (y / 100) ** (0.8 / 1.6)) for y in (40.0, 100.0, 170.0))
    return peor < 1e-9, f"error máximo {peor:.1e}"


def _v_implicita():
    """dp/dy y dp/dt por la regla implícita frente a resolver de nuevo el mercado (200 calibraciones)."""
    rng, peor, h = np.random.default_rng(12), 0.0, 1e-4
    for _ in range(200):
        p = {"y": rng.uniform(50, 150), "dy": 0.0, "t": rng.uniform(0, 5), "a": rng.uniform(.3, 2.5),
             "eta": rng.uniform(.2, 1.5), "b": rng.uniform(.2, 2)}
        r = _resultados(p)
        ny = float(_precio(p, p["y"] + h) - _precio(p, p["y"] - h)) / (2 * h)
        nt = float(_precio(p, p["y"], p["t"] + h) - _precio(p, p["y"], p["t"] - h)) / (2 * h)
        peor = max(peor, abs(ny - r["dp/dy (función implícita)"]), abs(nt - r["dp/dt del vendedor"]))
    return peor < 1e-5, f"diferencia máxima {peor:.1e}"


def _v_lineal():
    """Con D = α − βp + γy y S = δ + εp, la fórmula implícita es γ/(β + ε): la (15.6) de Pemberton y Rau, exacta."""
    al, be, ga, de, ep = 50.0, 2.0, 0.5, 5.0, 1.5
    p = lambda y: (al - de + ga * y) / (be + ep)                                             # noqa: E731
    return abs((p(140) - p(100)) - ga / (be + ep) * 40) < 1e-12, f"Δp = {p(140) - p(100):.4f} = [γ/(β+ε)]·Δy"


def _v_impuesto():
    """El reparto del impuesto lo decide la elasticidad: en t = 0, el comprador paga b/(a + b)."""
    peor = 0.0
    for a, b in ((1.0, 0.6), (0.3, 2.0), (2.5, 0.2)):
        r = _resultados(dict(_P0, a=a, b=b))
        peor = max(peor, abs(r["parte del impuesto que paga el comprador (%)"] / 100 - b / (a + b)))
    return peor < 1e-9, f"parte del comprador = b/(a+b) (error {peor:.1e})"


def _v_optimo():
    """Estática comparativa de un óptimo: dx*/dw = N'/(R'' − wN'') < 0 (Pemberton y Rau, §15.2), con R = 100x − x², N = x²/2 + x."""
    x = lambda w: (100 - w) / (2 + w)                                                        # noqa: E731
    w, h = 4.0, 1e-5
    regla = (x(w) + 1) / (-2 - w)
    num = (x(w + h) - x(w - h)) / (2 * h)
    return abs(regla - num) < 1e-7 and regla < 0, f"regla {regla:.6f} = numérica {num:.6f} < 0"


def _v_sistema():
    """Con dos incógnitas el jacobiano hace de E_p: en IS-LM, dY/dG = L_r/|J| coincide con resolver dos veces."""
    c, i1, k, l1 = 0.75, 20.0, 0.25, 50.0                  # Y = cY + G + 100 − i1·r ;  kY − l1·r = M
    sol = lambda G: np.linalg.solve([[1 - c, i1], [k, -l1]], [100 + G, 100.0])[0]            # noqa: E731
    det = (1 - c) * (-l1) - i1 * k
    return abs((sol(201) - sol(200)) - (-l1) / det) < 1e-9, f"dY/dG = {-l1 / det:.4f} en los dos cálculos"


def _v_figura():
    """Figura 15.3: las líneas cumplen D y S, y los puntos están a la vez en la oferta y en su demanda."""
    d = _curvas(_P0)
    (qs, zs, _a), (q0, z0, _b), (q1, z1, _c) = d["lineas"].values()
    e = max(float(np.nanmax(np.abs(qs - 100 * (zs / 10) ** 0.6))), float(np.nanmax(np.abs(q0 - 100 * (z0 / 10) ** -1.0))),
            float(np.nanmax(np.abs(q1 - 100 * 1.5 ** 0.8 * (z1 / 10) ** -1.0))))
    c = max(abs(q - 100 * (y / 100) ** 0.8 * (v / 10) ** -1.0) + abs(q - 100 * (v / 10) ** 0.6) for (q, v, _n), y in zip(d["puntos"], (100, 150)))
    return e < 1e-9 and c < 1e-6, f"desvío de las curvas {e:.0e}; de los cruces {c:.0e}"


MODELO = Modelo(
    id="x11", nivel=7, nombre="Función implícita: estática comparativa sin despejar",
    xlabel="Cantidad ($q$)", ylabel="Precio del vendedor ($p$)",
    parametros=[
        Parametro("y", _P0["y"], 50, 150, 5, "Ingreso y", grupo="exógenas", unidad="miles de S/",
                  definicion="ingreso de los consumidores en el equilibrio de partida"),
        Parametro("dy", _P0["dy"], -10, 50, 5, "Cambio del ingreso Δy", grupo="exógenas", unidad="miles de S/",
                  definicion="cuánto cambia el ingreso: la derivada solo acierta si es pequeño"),
        Parametro("t", _P0["t"], 0, 5, 0.25, "Impuesto por unidad t", grupo="exógenas", unidad="S/",
                  definicion="diferencia entre lo que paga el comprador y lo que recibe el vendedor"),
        Parametro("a", _P0["a"], 0.3, 2.5, 0.1, "Elasticidad de la demanda a", grupo="respuesta", unidad="",
                  definicion="en valor absoluto: caída porcentual de la demanda por cada 1 % de precio"),
        Parametro("eta", _P0["eta"], 0.2, 1.5, 0.1, "Elasticidad ingreso η", grupo="respuesta", unidad="",
                  definicion="aumento porcentual de la demanda por cada 1 % de ingreso"),
        Parametro("b", _P0["b"], 0.2, 2, 0.1, "Elasticidad de la oferta b", grupo="respuesta", unidad="",
                  definicion="aumento porcentual de la oferta por cada 1 % de precio"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si el equilibrio solo se conoce como E(p, y, t) = 0, ¿cómo se sabe cuánto mueve el precio un cambio del "
                 "ingreso, y quién paga un impuesto?",
        contexto="Muchos modelos no se pueden despejar. La estática comparativa pregunta cómo responden las variables de equilibrio "
                 "a un cambio de las exógenas, y el teorema de la función implícita lo contesta con derivadas. Hicks (1939) y "
                 "Samuelson (1947) fundaron así buena parte de la microeconomía.",
        autores="Hicks (1939) y Samuelson (1947); el equilibrio de mercado es de Pemberton y Rau, y el impuesto, de Sydsæter et al.",
        supuestos=["Demanda decreciente y oferta creciente en el precio: E_p < 0 y el equilibrio es único.",
                   "Elasticidades constantes.", "El bien es normal (η > 0)."],
        variables=[("p, q", "precio y cantidad de equilibrio — endógenas"), ("y, t", "ingreso e impuesto — exógenas"),
                   ("a, η, b", "elasticidades — exógenas")],
        ecuaciones=[Ecuacion(r"E(p, y) = f(p, y) - g(p) = 0", "equilibrio",
                             "exceso de demanda nulo: define p como función implícita de y",
                             Fuente(9821, "303", 323, "Observe that E(p, y) is equal to"), "s. n.", relacion="literal",
                             notacion="f → D; g → S; aquí D depende de p + t"),
                    Ecuacion(r"\frac{dp}{dy} = \frac{\partial f / \partial y}{(-\partial f / \partial p) + g'(p)}", "regla implícita",
                             "cuánto tiene que moverse p para compensar el efecto de y sobre el exceso",
                             Fuente(9821, "304", 324, "the equilibrium price p depends on income y"), "s. n.", relacion="literal",
                             notacion="f → D; g → S"),
                    Ecuacion(r"\frac{dP}{dt} = \frac{f_t'(t,P)}{g'(P) - f_P'(t,P)}", "impuesto",
                             "entre −1 y 0: lo que deja de recibir el vendedor por cada sol de impuesto",
                             Fuente(9818, "625", 644, "Find an expression for dP/dt"), "s. n.", relacion="literal",
                             notacion="f → D(P + t), con f_t = f_P = D′; g → S")],
        derivacion=[r"E_p\,dp + E_y\,dy = 0 \Rightarrow \frac{dp}{dy} = -\frac{E_y}{E_p}",
                    r"E_p = D_p - S' < 0, \quad E_y = D_y > 0 \Rightarrow \frac{dp}{dy} > 0",
                    r"\frac{d(p + t)}{dt} = 1 + \frac{D_p}{S' - D_p} = \frac{S'}{S' - D_p}",
                    r"t = 0: \quad \frac{S'}{S' - D_p} = \frac{b}{a + b}"],
        intuicion="Al subir el ingreso aparece un exceso de demanda E_y. El precio sube y lo va cerrando a razón de |E_p| por sol. "
                  "El cociente dice cuánto tiene que subir. Cuanto menos responden los dos lados al precio, más tiene que "
                  "moverse este.",
        equilibrio="Cada cruce de la oferta con una demanda es el equilibrio para un ingreso; la regla implícita dice cuánto sube el "
                   "cruce por cada unidad de ingreso.",
        limitaciones=["Calibración ilustrativa.", "Es una derivada: con Δy grande la predicción se aparta del cambio exacto, y la parte del impuesto "
                      "que paga el comprador es la de un sol más, no la media.",
                      "Si E_p = 0 la regla no vale: la curva puede tener tangente vertical y el equilibrio dejar de existir.",
                      "Compara equilibrios; no dice si el mercado llega a ellos (x16, x19)."],
        evolucion="Con varias ecuaciones, E_p se sustituye por el jacobiano y la división por la regla de Cramer (x08): así se "
                  "hallan los multiplicadores de IS-LM (m10). Aplicada a una condición de primer orden (x04) da la respuesta de "
                  "una empresa a los precios (u11) o a sus rivales (u17).",
        graficos=[FuenteGrafica("reproduce", Fuente(9821, "302", 322, "Supply and demand: comparative statics"), "Figure 15.3",
                                ejes="cantidad q en el horizontal y precio p en el vertical, como en la obra",
                                como="la oferta S y las demandas D₀ y D₁ de dos ingresos, con los dos equilibrios; aquí con elasticidades "
                                     "constantes, y la demanda vista por el vendedor, D(p + t)")],
        fuentes=[Fuente(9821, "303", 323, "this equation for p as a function of y,", "el equilibrio como función implícita de y"),
                 Fuente(9821, "304", 324, "the equilibrium price p depends on income y", "la fórmula (15.7)"),
                 Fuente(9821, "308", 328, "This result is called the implicit function theorem", "el caso general con jacobiano invertible"),
                 Fuente(9818, "626", 645, "Thus the suppliers, as well as the", "dP/dt < 0: el impuesto afecta a ambos lados"),
                 Fuente(9818, "613", 632, "addresses the question of how these variables respond to changes",
                        "qué es la estática comparativa")],
    ),
    escenarios=[
        Escenario("impuesto", "se pone un impuesto de 4 por unidad", {"t": 4.0},
                  "El precio del vendedor baja y el del comprador sube: cada lado paga una parte, la mayor el menos elástico.",
                  cadena=["↑t", "↓D a cada precio del vendedor", "↓p", "↑p + t", "↓q"],
                  fuente=Fuente(9818, "626", 645, "implying that the pre-tax price P faced by suppliers decreases as the tax t increases")),
        Escenario("oferta_rigida", "la oferta casi no responde (b = 0,2)", {"b": 0.2},
                  "Un mismo aumento del ingreso mueve más el precio, y de un impuesto pequeño el vendedor pagaría el 83 %.",
                  cadena=["↓b", "↓S'", "↓|E_p|", "↑ dp/dy", "↑ parte del vendedor"],
                  fuente=Fuente(9821, "303", 323, "is large, the change in price will be small")),
        Escenario("cambio_chico", "el ingreso sube 5 y no 50", {"dy": 5.0},
                  "La predicción de la derivada y el cambio exacto casi coinciden.",
                  cadena=["↓Δy", "D₁ ≈ D₀", "predicción ≈ exacto"],
                  fuente=Fuente(9821, "304", 324, "(15.7) tells us only about the effect of small changes in y")),
        Escenario("bien_de_lujo", "la elasticidad ingreso sube a 1,5", {"eta": 1.5},
                  "Más ingreso mueve más la demanda y con ella el precio, aunque los dos lados respondan igual al precio.",
                  cadena=["↑η", "↑E_y", "= E_p", "↑ dp/dy"],
                  fuente=Fuente(9821, "303", 323, "is large, the change in price will be large")),
    ],
    verificaciones=[
        Verificacion("sin impuesto, la bisección da la solución despejada", _v_cerrada),
        Verificacion("dp/dy y dp/dt = resolver el mercado otra vez", _v_implicita),
        Verificacion("caso lineal: Pemberton y Rau (15.6)", _v_lineal),
        Verificacion("reparto del impuesto: b/(a + b)", _v_impuesto),
        Verificacion("estática comparativa de un óptimo: dx*/dw < 0", _v_optimo),
        Verificacion("dos incógnitas: el jacobiano en lugar de E_p", _v_sistema),
        Verificacion("la figura: las tres curvas y los dos cruces", _v_figura),
    ],
)

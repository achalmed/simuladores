"""simuladores/estadistica/modelos/nivel_12/e148_regresion_robusta.py — mínimos cuadrados frente a estimadores resistentes (sección XII).

Sesenta datos alrededor de una recta y un grupo de atípicos (la situación de la figura 8.2 de Knight). Se minimiza Σ ρ(y − b₀ − b₁x):
  cuadrática  e²        absoluta (L₁)  |e|        Huber  e² si |e| ≤ δ, 2δ|e| − δ² si no
y, aparte, la mínima mediana de cuadrados (LMS): la recta que hace mínima la mediana de |e|.
L₁ y LMS se buscan entre las rectas que pasan por dos datos (para L₁ el mínimo está siempre en una de ellas); Huber, por mínimos
cuadrados reponderados con pesos ψ(e)/e.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_N, _B0, _B1, _S = 60, 4.0, 0.6, 0.5                                # tamaño y recta verdadera


def _datos(k, xo, yo, semilla):
    """Los 60 datos: los k últimos, si los hay, son los atípicos alrededor de (xo, yo)."""
    g = np.random.default_rng(semilla)
    x = g.normal(10, 1, _N)
    y = _B0 + _B1 * x + _S * g.standard_normal(_N)
    u = g.normal(0, 0.15, (2, _N))
    if k:
        x[-k:], y[-k:] = xo + u[0, -k:], yo + u[1, -k:]
    return x, y


def mco(x, y, w=None):
    w = np.ones_like(x) if w is None else w
    mx, my = float(w @ x) / w.sum(), float(w @ y) / w.sum()
    b1 = float(w @ ((x - mx) * (y - my))) / float(w @ (x - mx) ** 2)
    return my - b1 * mx, b1


def huber(x, y, d, vueltas=200):
    """(b0, b1) con mínimos cuadrados reponderados: peso 1 si |e| ≤ δ y δ/|e| si no."""
    b = mco(x, y)
    for _ in range(vueltas):
        e = np.abs(y - b[0] - b[1] * x)
        nuevo = mco(x, y, np.minimum(1.0, d / np.maximum(e, 1e-12)))
        if abs(nuevo[0] - b[0]) + abs(nuevo[1] - b[1]) < 1e-10:
            return nuevo
        b = nuevo
    return b


def por_pares(x, y):
    """((b0, b1) de L₁, (b0, b1) de LMS): la mejor recta de las que pasan por dos datos."""
    i, j = np.triu_indices(len(x), 1)
    b1 = (y[j] - y[i]) / (x[j] - x[i])
    b0 = y[i] - b1 * x[i]
    e = np.abs(y[None, :] - b0[:, None] - b1[:, None] * x[None, :])
    a = int(np.argmin(e.sum(1)))
    m = int(np.argmin(np.median(e, axis=1)))
    return (float(b0[a]), float(b1[a])), (float(b0[m]), float(b1[m]))


@lru_cache(maxsize=128)
def _rectas(k, xo, yo, d, semilla):
    x, y = _datos(k, xo, yo, semilla)
    l1, lms = por_pares(x, y)
    return mco(x, y), l1, huber(x, y, d), lms


def _leer(p):
    return int(round(p["k"])), round(p["xo"], 6), round(p["yo"], 6), round(p["delta"], 6), int(round(p["semilla"]))


def _resultados(p):
    k, xo, yo, d, s = _leer(p)
    c, l1, h, lms = _rectas(k, xo, yo, d, s)
    x, y = _datos(k, xo, yo, s)
    w = np.minimum(1.0, d / np.maximum(np.abs(y - h[0] - h[1] * x), 1e-12))
    return {"pendiente verdadera": _B1, "pendiente de mínimos cuadrados": c[1], "pendiente de L₁": l1[1], "pendiente de Huber": h[1],
            "pendiente de LMS": lms[1], "peso medio de Huber a los últimos datos": float(w[-max(k, 1):].mean()),
            "datos con peso menor que 1 en Huber": float((w < 1).sum())}


def _curvas(p):
    k, xo, yo, d, s = _leer(p)
    r = _resultados(p)
    nota = (f"{k} atípicos entre {_N} datos;  pendiente verdadera {_B1}\n"
            f"mínimos cuadrados {r['pendiente de mínimos cuadrados']:.2f},  L₁ {r['pendiente de L₁']:.2f}\n"
            f"Huber (δ = {d:g}) {r['pendiente de Huber']:.2f},  LMS {r['pendiente de LMS']:.2f}").replace("L₁", "$L_1$")
    if p["perdidas"] >= 0.5:
        e = np.linspace(-3, 3, 301)
        return {"lineas": {"error cuadrático": (e, e ** 2, config.DORADO), "error absoluto": (e, np.abs(e), config.AZUL2),
                           f"Huber, δ = {d:g}": (e, np.where(np.abs(e) <= d, e ** 2, 2 * d * np.abs(e) - d ** 2), config.VERDE)}, "anotacion": nota}
    x, y = _datos(k, xo, yo, s)
    c, l1, h, lms = _rectas(k, xo, yo, d, s)
    g = np.array([min(x.min(), 7.0), max(x.max(), 12.5)])
    tercera = ("Huber", h) if p["tercera"] < 0.5 else ("LMS", lms)
    return {"lineas": {"mínimos cuadrados": (g, c[0] + c[1] * g, config.ROJO), "$L_1$": (g, l1[0] + l1[1] * g, config.AZUL2),
                       tercera[0]: (g, tercera[1][0] + tercera[1][1] * g, config.VERDE)},
            "puntos": [(float(u), float(v), "") for u, v in zip(x, y)],
            "anotacion": nota}


def _ecuaciones_calibradas(p):
    k, xo, yo, d, s = _leer(p)
    c, l1, h, lms = _rectas(k, xo, yo, d, s)
    return [f"\\text{{mínimos cuadrados:}} \\quad \\hat y = {c[0]:.2f} + {c[1]:.3f}\\,x",
            f"L_1: \\quad \\hat y = {l1[0]:.2f} + {l1[1]:.3f}\\,x",
            f"\\text{{Huber, }} \\delta = {d:g}: \\quad \\hat y = {h[0]:.2f} + {h[1]:.3f}\\,x",
            f"\\text{{LMS:}} \\quad \\hat y = {lms[0]:.2f} + {lms[1]:.3f}\\,x \\qquad (\\text{{verdadera: }} 4 + 0.6\\,x)"]


_P0 = {"k": 6.0, "xo": 12.3, "yo": 7.5, "delta": 1.0, "semilla": 9.0, "tercera": 1.0, "perdidas": 0.0}


def _v_l1():
    """L₁: la recta hallada frente a 20 000 rectas vecinas y a su condición de óptimo (subgradiente)."""
    x, y = _datos(6, 12.3, 7.5, 4)
    (b0, b1), _l = por_pares(x, y)
    obj = float(np.abs(y - b0 - b1 * x).sum())
    g = np.random.default_rng(1)
    da, db = g.normal(0, 0.3, 20000), g.normal(0, 0.03, 20000)
    vec = np.abs(y[None] - (b0 + da - 10 * db)[:, None] - (b1 + db)[:, None] * x[None]).sum(1)
    e = y - b0 - b1 * x
    cero = np.abs(e) < 1e-9
    s0, s1 = float(np.sign(e[~cero]).sum()), float((np.sign(e) * x)[~cero].sum())
    lam = np.linalg.solve(np.vstack([np.ones(int(cero.sum())), x[cero]]), [-s0, -s1]) if cero.sum() == 2 else [9, 9]
    return vec.min() >= obj - 1e-9 and bool(np.all(np.abs(lam) <= 1 + 1e-9)), f"Σ|e| = {obj:.3f}; ninguna de 20 000 vecinas lo mejora y los dos multiplicadores están en [−1, 1]"


def _v_huber():
    """Huber: Σψ(e) = Σψ(e)x = 0; δ grande es mínimos cuadrados y δ pequeño se acerca a L₁; la pérdida es lisa en δ."""
    x, y = _datos(6, 12.3, 7.5, 4)
    h = huber(x, y, 1.0)
    e = y - h[0] - h[1] * x
    psi = np.clip(e, -1, 1)
    a, c = huber(x, y, 1e6), mco(x, y)
    l1, peq = por_pares(x, y)[0], huber(x, y, 1e-3, 5000)
    suma = lambda b: float(np.abs(y - b[0] - b[1] * x).sum())
    d, t = 1.345, 1e-6
    lisa = abs((2 * d * (d + t) - d * d) - d * d - 2 * d * t) < 1e-9
    return max(abs(psi.sum()), abs(float(psi @ x))) < 1e-6 and abs(a[1] - c[1]) < 1e-9 and suma(peq) - suma(l1) < 0.02 and lisa, \
        f"ecuaciones normales a {max(abs(psi.sum()), abs(float(psi @ x))):.0e}; δ → ∞ da mínimos cuadrados; δ = 0,001: Σ|e| = {suma(peq):.3f} (L₁: {suma(l1):.3f})"


def _v_ruptura():
    """Con más atípicos mínimos cuadrados cede enseguida; y si se llevan al infinito, LMS no se mueve con 24 de 60: es su punto de ruptura."""
    err = {n: [] for n in ("mco", "l1", "lms")}
    for k in (0, 6, 12):
        v = np.array([[abs(b[1] - _B1) for b in (mco(*_datos(k, 12.3, 7.5, s)), *por_pares(*_datos(k, 12.3, 7.5, s)))] for s in range(1, 16)])
        for n, m in zip(err, np.median(v, axis=0)):
            err[n].append(float(m))
    lejos = np.array([[b[1] for b in (mco(*_datos(24, 12.3, -5000.0, s)), *por_pares(*_datos(24, 12.3, -5000.0, s)))] for s in range(1, 9)])
    ok = err["mco"][1] > 0.4 > err["l1"][1] > err["lms"][1] and err["lms"][2] < 0.2 < err["l1"][2]
    return ok and np.all(np.abs(lejos[:, 0]) > 500) and np.all(np.abs(lejos[:, 2] - _B1) < 1.0), \
        ("error mediano de la pendiente con 0, 6 y 12 atípicos: " + "; ".join(f"{n} {', '.join(f'{v:.2f}' for v in e)}" for n, e in err.items())
         + f". Con 24 a altura −5000: mínimos cuadrados {np.median(lejos[:, 0]):.0f}, L₁ {np.median(lejos[:, 1]):.0f}, LMS {np.median(lejos[:, 2]):.2f}")


def _v_eficiencia():
    """Con errores normales gana mínimos cuadrados; con colas pesadas (t de 2 gl), los M-estimadores; LMS es muy ineficiente."""
    g, reps = np.random.default_rng(148), 250
    x = g.normal(10, 1, 40)
    v = {}
    for nom, gen in (("normal", lambda: g.standard_normal(40)), ("colas pesadas", lambda: g.standard_t(2, 40))):
        b = []
        for _ in range(reps):
            y = 4 + 0.6 * x + gen()
            l1, lms = por_pares(x, y)
            b.append([mco(x, y)[1], l1[1], huber(x, y, 1.345)[1], lms[1]])
        v[nom] = np.median(np.abs(np.array(b) - 0.6), axis=0)
    n, t = v["normal"], v["colas pesadas"]
    return n[0] < 1.05 * n[2] < 1.3 * n[0] and t[2] < t[0] and n[3] > 1.5 * n[0], \
        f"error mediano de la pendiente (MCO, L₁, Huber, LMS): normal {', '.join(f'{a:.3f}' for a in n)}; colas pesadas {', '.join(f'{a:.3f}' for a in t)}"


def _v_media_mediana():
    """Sin regresor, L₁ es la mediana y la cuadrática la media: la que cede ante un atípico es la media."""
    y = np.array([1.0, 2.0, 2.5, 3.0, 100.0])
    c = np.linspace(0, 100, 100001)
    a1 = float(c[int(np.argmin(np.abs(y[None] - c[:, None]).sum(1)))])
    a2 = float(c[int(np.argmin(((y[None] - c[:, None]) ** 2).sum(1)))])
    return abs(a1 - 2.5) < 1e-3 and abs(a2 - 21.7) < 1e-3, f"mínimo de Σ|y − c| en {a1:.2f} (mediana) y de Σ(y − c)² en {a2:.2f} (media)"


_KN = "sec. 8.4"                                                  # la edición de Knight de la biblioteca no imprime folio

MODELO = Modelo(
    id="e148", nivel=12, nombre="Regresión robusta: valor absoluto, Huber y mínima mediana",
    xlabel="$x$ (o residuo $y - f$)", ylabel="$y$ (o pérdida)",
    parametros=[
        Parametro("k", _P0["k"], 0, 25, 1, "Atípicos entre los 60 datos", grupo="datos", unidad="datos", definicion="cuántos datos se sacan de la tendencia y se ponen juntos en otro sitio"),
        Parametro("xo", _P0["xo"], 7, 14, 0.1, "x de los atípicos", grupo="datos", unidad="", definicion="posición horizontal del grupo de atípicos; los demás rondan 10"),
        Parametro("yo", _P0["yo"], 4, 16, 0.1, "y de los atípicos", grupo="datos", unidad="", definicion="altura del grupo de atípicos; la recta verdadera pasa por 4 + 0,6x"),
        Parametro("delta", _P0["delta"], 0.1, 3, 0.05, "Umbral δ de Huber", grupo="método", unidad="", definicion="tamaño del residuo a partir del cual la pérdida deja de ser cuadrática y pasa a ser lineal"),
        Parametro("semilla", _P0["semilla"], 1, 60, 1, "Muestra (semilla)", grupo="datos", unidad="", definicion="qué datos al azar se usan"),
        Parametro("tercera", _P0["tercera"], 0, 1, 1, "Tercera recta (0 Huber, 1 LMS)", grupo="gráfico", unidad="", definicion="qué estimador resistente se dibuja junto a mínimos cuadrados y L₁"),
        Parametro("perdidas", _P0["perdidas"], 0, 1, 1, "Funciones de pérdida (0 = no, 1 = sí)", grupo="gráfico", unidad="", definicion="con 0, los datos y las rectas; con 1, las tres funciones de pérdida"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué unos pocos datos raros tuercen la recta de mínimos cuadrados, y qué se pierde al usar un método que les haga menos caso?",
        contexto="Elevar al cuadrado multiplica la importancia de los residuos grandes: un solo dato puede tener una influencia sin límite. Los estimadores resistentes cambian "
                 "la función que se minimiza por otra que crece más despacio.",
        autores="Huber (1964) propuso la pérdida que lleva su nombre; la mínima mediana de cuadrados es de Rousseeuw (1984), según Knight.",
        supuestos=["La mayoría de los datos sigue la recta; los atípicos, no.", "δ se fija antes (no se estima la escala).", "LMS se busca solo entre las rectas que pasan por dos datos."],
        variables=[("ρ, ψ", "pérdida y su derivada"), ("e", "residuo"), ("δ", "umbral de Huber — exógena"), ("k, x₀, y₀", "atípicos — exógenas"), ("b₀, b₁", "recta — endógena")],
        ecuaciones=[
            Ecuacion("\\min_\\beta \\sum_{i=1}^{n} \\rho(Y_i - x_i^\\top\\beta)", "M-estimadores", "con ρ(e) = e² son mínimos cuadrados; con |e|, L₁",
                     Fuente(733, _KN, 429, "penalizes large deviations less severely", "M-estimadores"), "s. n.", relacion="literal"),
            Ecuacion("L(y, f) = [y - f]^2 \\;\\text{ si } |y-f| \\leq \\delta, \\qquad 2\\,\\delta\\,|y-f| - \\delta^2 \\;\\text{ si no}", "pérdida de Huber", "cuadrática cerca de cero y lineal lejos",
                     Fuente(9796, "349", 368, "One such criterion is the Huber loss criterion used for", "Huber"), "(10.23)", relacion="literal"),
            Ecuacion("\\psi(e) = e \\;\\text{ si } |e| \\leq \\delta, \\qquad \\delta\\,signo(e) \\;\\text{ si no}", "gradiente", "lo que cada dato tira de la recta: con Huber, nunca más que δ",
                     Fuente(9796, "360", 379, "Gradients for commonly used loss functions", "gradientes"), "s. n.", relacion="literal",
                     notacion="y − f → e; δ_m → δ, que la obra toma como un cuantil de los residuos y aquí es fijo. Es la mitad de la derivada de (10.23), y el factor no cambia la recta"),
            Ecuacion("\\sum_i w_i\\,(y_i - b_0 - b_1 x_i) = 0, \\quad \\sum_i w_i\\,x_i\\,(y_i - b_0 - b_1 x_i) = 0, \\qquad w_i = \\frac{\\psi(e_i)}{e_i}", "mínimos cuadrados reponderados", "Huber es una regresión en la que los residuos grandes pesan δ/|e|",
                     Fuente(9796, "360", 379, "Gradients for commonly used loss functions", "condición de primer orden"), "s. n.", relacion="algebra",
                     pasos="se iguala a cero el gradiente de la pérdida total respecto de b₀ y b₁: Σψ(e_i) = 0 y Σψ(e_i)x_i = 0; al escribir ψ(e_i) = w_i e_i quedan las ecuaciones normales ponderadas"),
            Ecuacion("\\hat\\beta = \\arg\\min_\\beta \\; median\\{|Y_i - x_i^\\top\\beta| : 1 \\leq i \\leq n\\}", "mínima mediana de cuadrados (LMS)", "le basta que la mitad de los datos esté cerca de la recta",
                     Fuente(733, _KN, 431, "The LMS estimator has a breakdown point", "LMS"), "s. n.", relacion="literal")],
        derivacion=["\\frac{\\partial}{\\partial b}\\,\\sum_i \\rho(e_i) = -\\sum_i \\psi(e_i)\\,x_i = 0, \\qquad \\psi = \\rho'",
                    "\\rho(e) = e^2: \\;\\; \\psi = 2e \\quad \\text{(influencia sin límite)}",
                    "\\rho(e) = |e|: \\;\\; \\psi = signo(e) \\quad \\text{(solo cuenta de qué lado está)}",
                    "\\psi(e_i) = w_i\\,e_i \\quad \\Rightarrow \\quad \\sum_i w_i\\,e_i\\,x_i = 0, \\qquad w_i = \\min\\{1,\\, \\delta/|e_i|\\}"],
        intuicion="En mínimos cuadrados cada dato tira de la recta con fuerza proporcional a su distancia; en L₁, todos con la misma; en Huber, con la distancia hasta un tope. LMS ni "
                  "siquiera mira a la mitad más alejada.",
        equilibrio="Con δ muy grande Huber es mínimos cuadrados; con δ muy pequeño, L₁. Sin atípicos, los cuatro dan casi la misma recta.",
        limitaciones=["Los M-estimadores resisten errores de cola pesada, no un grupo de atípicos con apalancamiento: su punto de ruptura es prácticamente 0.", "LMS no se va al infinito mientras los atípicos no lleguen a la mitad, pero puede equivocarse antes, y con errores normales es muy ineficiente.",
                      "Un atípico puede ser el dato más interesante: robustez no es borrar.", "Los datos son simulados con una recta conocida (calibración ilustrativa); la figura de Knight tampoco publica los suyos."],
        evolucion="Qué dato mueve la recta lo mide la influencia (e150). La robustez de la media y la mediana es e32.",
        fuentes=[Fuente(9796, "349", 368, "emphasis on observations with large absolute residuals", "por qué no es robusta"),
                 Fuente(733, _KN, 430, "Notice how the least squares line is pulled more towards the 10", "la figura"),
                 Fuente(733, _KN, 431, "it is extremely inefficient when the classical model", "el costo de LMS")],
        referencias=["Los pasajes de Knight se citan por sección: la edición de la biblioteca no imprime número de página."],
        graficos=[FuenteGrafica("reproduce", Fuente(733, _KN, 430, "Estimated regression lines; the solid line is the least squares line, the dotted line", "las tres rectas"),
                                "Figure 8.2", "x en el horizontal e y en el vertical",
                                "la nube con su grupo de atípicos y las rectas de mínimos cuadrados, de valor absoluto y LMS, con datos simulados; con tercera = 0, Huber en lugar de LMS"),
                  FuenteGrafica("reproduce", Fuente(9796, "350", 369, "A comparison of three loss functions for regression, plotted as a function of", "las pérdidas"),
                                "FIGURE 10.5", "margen y − f en el horizontal y pérdida en el vertical",
                                "con perdidas = 1: las pérdidas cuadrática, absoluta y de Huber")],
    ),
    escenarios=[
        Escenario("sin_atipicos", "ningún atípico", {"k": 0.0},
                  "Las rectas casi coinciden con la verdadera: con errores normales no hace falta defenderse, y la más precisa es mínimos cuadrados.",
                  cadena=["errores normales", "todos los métodos aciertan", "mínimos cuadrados es el más eficiente", "LMS, el que más varía"],
                  fuente=Fuente(733, _KN, 431, "it is extremely inefficient when the classical model", "modelo clásico")),
        Escenario("huber", "Huber en lugar de LMS", {"tercera": 0.0},
                  "Huber da menos peso a los atípicos y queda más cerca de la verdadera que mínimos cuadrados, pero cede: están lejos en x y tiran de la recta hacia ellos.",
                  cadena=["pesos δ/|e|", "los atípicos tiran menos", "pero tienen apalancamiento", "Huber cede en parte"],
                  fuente=Fuente(733, _KN, 431, "estimators are less robust against more general outliers", "M-estimadores")),
        Escenario("muchos_atipicos", "doce atípicos de sesenta", {"k": 12.0},
                  "Con una quinta parte de atípicos, mínimos cuadrados y Huber bajan ya hacia ellos y L₁ se tumba; LMS sigue a la mayoría.",
                  cadena=["↑ atípicos", "Σρ queda dominada por ellos", "mínimos cuadrados y L₁ giran", "LMS aguanta hasta la mitad"],
                  fuente=Fuente(733, _KN, 431, "roughly defined to be the fraction of", "punto de ruptura")),
        Escenario("perdidas", "las tres funciones de pérdida", {"perdidas": 1.0},
                  "Cerca de cero Huber es la cuadrática; lejos crece en línea recta, como la absoluta: por eso un residuo enorme no lo domina todo.",
                  cadena=["|e| ≤ δ: e²", "|e| > δ: 2δ|e| − δ²", "gradiente acotado", "influencia limitada"],
                  fuente=Fuente(9796, "350", 369, "The Huber loss function combines the good properties", "pérdidas")),
    ],
    verificaciones=[
        Verificacion("L₁: óptimo frente a rectas vecinas y subgradiente", _v_l1),
        Verificacion("Huber: ecuaciones normales y límites", _v_huber),
        Verificacion("resistencia según el número de atípicos", _v_ruptura),
        Verificacion("eficiencia con errores normales y de cola pesada", _v_eficiencia),
        Verificacion("sin regresor: media y mediana", _v_media_mediana),
    ],
)

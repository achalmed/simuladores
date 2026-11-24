"""simuladores/mate/modelos/nivel_13/x24_optimizacion_numerica.py — descenso de gradiente, paso óptimo y Newton (sección XIII).

La función cuadrática del ejemplo 7.1 de Deisenroth, Faisal y Ong, f(x) = ½·x'Qx − b'x con Q = [[2, 1], [1, 20]] y b = (5, 3):
  gradiente          x_{i+1} = x_i − γ·∇f(x_i) + α·Δx_i        (7.6) y, con impulso, (7.11)
  descenso óptimo    el paso que minimiza f sobre la recta del gradiente (Chapra y Canale, ejemplo 14.4)
  Newton             x_{i+1} = x_i − H⁻¹·∇f                    (14.14): en una cuadrática, un solo paso
La curva f es un valle largo y estrecho: el gradiente zigzaguea. Reúne gradiente, descenso de gradiente y optimización numérica.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_Q, _B = np.array([[2.0, 1.0], [1.0, 20.0]]), np.array([5.0, 3.0])          # (7.7)
_X = np.linalg.solve(_Q, _B)                                                  # ∇f = 0
_NIVELES, _TOPE, _CERCA = (0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0), 500, 0.01      # niveles rotulados en la figura 7.3


def _f(x):
    return 0.5 * x @ _Q @ x - _B @ x


def _gradiente(p, n):
    """Trayectoria con paso fijo γ e impulso α; se detiene si se dispara."""
    x, d, s = np.array([p["x01"], p["x02"]], float), np.zeros(2), []
    s.append(x)
    for _ in range(n):
        d = p["alfa"] * d - p["gamma"] * (_Q @ x - _B)
        x = x + d
        if not np.max(np.abs(x)) < 1e6:
            break
        s.append(x)
    return np.array(s)


def _optimo(p, n, Q=_Q, b=_B, x0=None):
    """Trayectoria con el paso h* que anula la derivada de f a lo largo del gradiente."""
    x = np.array([p["x01"], p["x02"]], float) if x0 is None else np.array(x0, float)
    s = [x]
    for _ in range(n):
        g = Q @ x - b
        c = g @ Q @ g
        if abs(c) < 1e-18:
            break
        x = x - (g @ g) / c * g
        s.append(x)
    return np.array(s)


def _llega(s):
    """Iteraciones hasta quedar a 0,01 del mínimo; el tope si no llega."""
    c = np.where(np.linalg.norm(s - _X, axis=1) < _CERCA)[0]
    return float(c[0]) if len(c) else float(_TOPE)


def _resultados(p):
    n, g, o = int(round(p["n"])), _gradiente(p, _TOPE), _optimo(p, _TOPE)
    fin, lam = g[min(n, len(g) - 1)], np.linalg.eigvalsh(_Q)
    return {"mínimo x₁*": float(_X[0]), "mínimo x₂*": float(_X[1]), "valor mínimo f*": float(_f(_X)),
            "f del gradiente tras n pasos": float(_f(fin)), "distancia del gradiente al mínimo": float(np.linalg.norm(fin - _X)),
            "pasos del gradiente hasta 0,01 (500: no llega)": _llega(g),
            "pasos del descenso óptimo hasta 0,01": _llega(o), "pasos de Newton": 1.0 if np.any(g[0] != _X) else 0.0,
            "factor de error por paso sin impulso": float(np.max(np.abs(1 - p["gamma"] * lam))),
            "número de condición κ": float(lam[1] / lam[0])}


def _contornos():
    """Las curvas de nivel rotuladas de la figura 7.3, recortadas a su ventana: elipses x* + √(2(c − f*))·Q^(−½)·(cos t, sen t)."""
    w, V = np.linalg.eigh(_Q)
    raiz, t = V @ np.diag(w ** -0.5) @ V.T, np.linspace(0, 2 * np.pi, 161)
    xs, ys = [], []
    for c in _NIVELES:
        e = _X[:, None] + np.sqrt(2 * (c - _f(_X))) * raiz @ np.array([np.cos(t), np.sin(t)])
        fuera = (np.abs(e[0]) > 4) | (np.abs(e[1]) > 2)
        xs += list(np.where(fuera, np.nan, e[0])) + [np.nan]
        ys += list(np.where(fuera, np.nan, e[1])) + [np.nan]
    return np.array(xs), np.array(ys)


def _curvas(p):
    n = int(round(p["n"]))
    g, o, R = _gradiente(p, n), _optimo(p, n), _resultados(p)
    k = R["pasos del gradiente hasta 0,01 (500: no llega)"]
    return {"lineas": {"curvas de nivel de $f$: 0, 10, …, 80": (*_contornos(), config.GRIS),
                       "gradiente, paso fijo": (g[:, 0], g[:, 1], config.DORADO),
                       "descenso óptimo": (o[:, 0], o[:, 1], config.AZUL2),
                       "Newton": (np.array([g[0, 0], _X[0]]), np.array([g[0, 1], _X[1]]), config.ROJO)},
            "puntos": [(float(g[0, 0]), float(g[0, 1]), "$x_0$"), (float(_X[0]), float(_X[1]), "mínimo")],
            "anotacion": (f"$\\gamma = {p['gamma']:.3f}$, $\\alpha = {p['alfa']:.1f}$; pasos hasta 0.01 del mínimo:\n"
                          + (f"gradiente {k:.0f}" if k < _TOPE else "gradiente no llega")
                          + f", óptimo {R['pasos del descenso óptimo hasta 0,01']:.0f}, Newton 1")}


def _ecuaciones_calibradas(p):
    g = _gradiente(p, 1)
    d = _Q @ g[0] - _B
    return [r"$f(x) = x_1^2 + x_1 x_2 + 10 x_2^2 - 5 x_1 - 3 x_2$",
            f"$\\nabla f(x_0) = ({d[0]:.3f},\\; {d[1]:.3f})$ en $x_0 = ({g[0, 0]:.2f},\\; {g[0, 1]:.2f})$",
            f"$x_1 = x_0 - {p['gamma']:.3f}\\,\\nabla f(x_0) = ({g[-1, 0]:.3f},\\; {g[-1, 1]:.3f})$",
            f"Newton: $x_0 - H^{{-1}}\\nabla f(x_0) = ({_X[0]:.4f},\\; {_X[1]:.4f})$"]


_P0 = {"gamma": 0.085, "alfa": 0.0, "x01": -3.0, "x02": -1.0, "n": 20.0}


def _v_ejemplo():
    """Ejemplo 7.1: con γ = 0,085 desde (−3, −1) se pasa a (−1,98, 1,21) y a (−1,32, −0,42)."""
    g = _gradiente(_P0, 2)
    e = float(np.max(np.abs(g[1:] - [[-1.98, 1.21], [-1.32, -0.42]])))
    return e < 0.006, f"x₁ = ({g[1, 0]:.3f}, {g[1, 1]:.3f}), x₂ = ({g[2, 0]:.3f}, {g[2, 1]:.3f})"


def _v_chapra():
    """Ejemplo 14.4: 2xy + 2x − x² − 2y² desde (−1, 1): (0,2, −0,2), (1,4, 1) y, al final, (2, 1)."""
    Q, b = np.array([[2.0, -2.0], [-2.0, 4.0]]), np.array([2.0, 0.0])        # se minimiza el opuesto
    s = _optimo(None, 60, Q, b, (-1.0, 1.0))
    return np.allclose(s[1:3], [[0.2, -0.2], [1.4, 1.0]]) and np.allclose(s[-1], [2, 1], atol=1e-6), \
        f"({s[1, 0]:.1f}, {s[1, 1]:.1f}), ({s[2, 0]:.1f}, {s[2, 1]:.1f}) y al final ({s[-1, 0]:.4f}, {s[-1, 1]:.4f})"


def _v_newton():
    """Newton con gradiente y hessiana por diferencias finitas llega al mínimo en un paso desde 50 puntos al azar."""
    rng, h, peor = np.random.default_rng(3), 1e-3, 0.0
    I = np.eye(2) * h
    for x in rng.uniform([-4, -2], [4, 2], (50, 2)):
        g = np.array([(_f(x + I[i]) - _f(x - I[i])) / (2 * h) for i in range(2)])
        H = np.array([[(_f(x + I[i] + I[j]) - _f(x + I[i] - I[j]) - _f(x - I[i] + I[j]) + _f(x - I[i] - I[j])) / (4 * h * h)
                       for j in range(2)] for i in range(2)])
        peor = max(peor, float(np.linalg.norm(x - np.linalg.solve(H, g) - _X)))
    return peor < 1e-6, f"distancia máxima al mínimo tras un paso: {peor:.1e}"


def _v_paso():
    """El gradiente converge si y solo si |1 − γλ| < 1 para los dos valores propios: γ = 0,099 sí, γ = 0,1 no."""
    r = [_resultados(dict(_P0, gamma=g)) for g in (0.099, 0.1)]
    d = [np.linalg.norm(_gradiente(dict(_P0, gamma=g), 400)[-1] - _X) for g in (0.099, 0.1)]
    ok = r[0]["factor de error por paso sin impulso"] < 1 < r[1]["factor de error por paso sin impulso"] and d[0] < 0.01 and d[1] > 1
    return ok, f"a los 400 pasos, distancia {d[0]:.4f} con γ = 0,099 y {d[1]:.2f} con γ = 0,1; 2/λ = {2 / np.linalg.eigvalsh(_Q)[1]:.4f}"


def _v_perpendicular():
    """En el descenso óptimo cada gradiente nuevo es perpendicular al anterior (Chapra y Canale, p. 352)."""
    s = _optimo(_P0, 12)
    g = s @ _Q - _B
    c = max(abs(g[i] @ g[i + 1]) / np.linalg.norm(g[i]) / np.linalg.norm(g[i + 1]) for i in range(10))
    return c < 1e-9, f"coseno máximo entre gradientes sucesivos: {c:.1e}"


def _v_contornos():
    """En los puntos dibujados de cada curva de nivel, f vale lo rotulado."""
    x, y = _contornos()
    f = np.array([_f(np.array(q)) for q in zip(x, y)]).reshape(len(_NIVELES), -1)
    e = max(float(np.nanmax(np.abs(f[i] - c))) for i, c in enumerate(_NIVELES))
    return e < 1e-9, f"diferencia máxima {e:.0e}"


MODELO = Modelo(
    id="x24", nivel=13, nombre="Optimización numérica: gradiente, paso óptimo y Newton",
    xlabel="$x_1$", ylabel="$x_2$",
    parametros=[
        Parametro("gamma", _P0["gamma"], 0.005, 0.105, 0.005, "Tamaño de paso γ", grupo="algoritmo", unidad="",
                  definicion="cuánto se avanza contra el gradiente en cada iteración; también se llama tasa de aprendizaje"),
        Parametro("alfa", _P0["alfa"], 0, 0.9, 0.05, "Impulso α", grupo="algoritmo", unidad="",
                  definicion="fracción del movimiento anterior que se conserva; con 0 es el gradiente simple"),
        Parametro("x01", _P0["x01"], -4, 4, 0.5, "Arranque, coordenada x₁", grupo="arranque", unidad="",
                  definicion="primera coordenada del punto de partida"),
        Parametro("x02", _P0["x02"], -2, 2, 0.5, "Arranque, coordenada x₂", grupo="arranque", unidad="",
                  definicion="segunda coordenada del punto de partida"),
        Parametro("n", _P0["n"], 1, 25, 1, "Iteraciones dibujadas n", grupo="arranque", unidad="pasos",
                  definicion="cuántos pasos se dibujan de cada método"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si el gradiente señala la bajada más empinada, ¿por qué seguirlo lleva a zigzaguear, y qué sabe Newton que el gradiente "
                 "no sabe?",
        contexto="Cuando el óptimo no se puede despejar, se baja paso a paso. El gradiente solo conoce la pendiente donde está; el método de "
                 "Newton conoce además la curvatura. Entrenar un modelo estadístico grande es, casi siempre, descender por el gradiente.",
        autores="Deisenroth, Faisal y Ong, el ejemplo y la figura; Chapra y Canale, el paso óptimo y Newton; Rumelhart y otros (1986), el impulso.",
        supuestos=["f es derivable y convexa: hay un solo mínimo.", "El paso γ y el impulso α son los mismos en todas las iteraciones.",
                   "El gradiente y la hessiana se conocen sin error."],
        variables=[("x_i", "punto de cada iteración — endógeno"), ("γ, α", "paso e impulso — exógenos"), ("x_0", "punto de partida — exógeno")],
        ecuaciones=[
            Ecuacion(r"f(x) = \frac{1}{2}\,x^{\top}\begin{pmatrix}2 & 1\\1 & 20\end{pmatrix}x - (5 \quad 3)\,x", "función objetivo",
                     "un valle: muy curvado en x₂ y casi plano en x₁",
                     Fuente(9797, "228", 234, "Consider a quadratic function in two dimensions"), "(7.7)", relacion="literal"),
            Ecuacion(r"x_{i+1} = x_i - \gamma_i\,((\nabla f)(x_i))^{\top}", "descenso de gradiente", "un paso contra el gradiente",
                     Fuente(9797, "228", 234, "we start with an initial guess x0 of the parameters we wish"), "(7.6)", relacion="literal",
                     notacion="γ_i = γ, constante"),
            Ecuacion(r"x_{i+1} = x_i - \gamma_i\,((\nabla f)(x_i))^{\top} + \alpha\,\Delta x_i", "con impulso",
                     "se añade una parte del movimiento anterior", Fuente(9797, "231", 237, "remembers the update"), "(7.11)",
                     relacion="literal"),
            Ecuacion(r"h^* = \frac{g^{\top} g}{g^{\top} Q\, g}, \quad g = \nabla f", "paso óptimo",
                     "el avance que deja de bajar f en esa dirección",
                     Fuente(9856, "349", 374, "el método se llama ascenso óptimo de máxima incli"), "s. n.", relacion="algebra",
                     pasos="la obra maximiza g(h) = f(x₀ + ∂f/∂x·h, y₀ + ∂f/∂y·h) con g'(h*) = 0; con f(x) = ½x'Qx − b'x y minimizando, "
                           "f(x − h·g) = f(x) − h·g'g + ½h²·g'Qg y su derivada se anula en h* = g'g/(g'Qg)",
                     notacion="ascenso → descenso (la obra avisa en la p. 347 que también sirve para minimizar)"),
            Ecuacion(r"x_{i+1} = x_i - H_i^{-1}\,\nabla f", "Newton", "el mínimo de la parábola que tiene la misma pendiente y curvatura",
                     Fuente(9856, "352", 377, "Escriba una serie de Taylor de segundo orden para"), "(14.14)", relacion="literal")],
        derivacion=[r"\nabla f(x) = Q\,x - b, \quad H = Q",
                    r"x_{i+1} - x^* = (I - \gamma Q)\,(x_i - x^*)",
                    r"|1 - \gamma\,\lambda| < 1 \;\Rightarrow\; 0 < \gamma < \frac{2}{\lambda_{\max}} = 0.0997",
                    r"\nabla f = \nabla f(x_i) + H_i\,(x - x_i) = 0 \;\Rightarrow\; x_{i+1} = x_i - H_i^{-1}\,\nabla f",
                    r"x_i - Q^{-1}(Q\,x_i - b) = Q^{-1} b = x^*"],
        intuicion="En un valle largo y angosto la bajada más empinada apunta a la pared de enfrente, no al fondo del valle. Un paso grande cruza de "
                  "pared a pared; uno pequeño no cruza, pero avanza poco a lo largo. Newton divide la pendiente entre la curvatura de cada "
                  "dirección y por eso apunta al fondo.",
        equilibrio="El mínimo es el único punto con gradiente nulo, (2,487; 0,026). El gradiente de paso fijo llega a él si γ es menor que "
                   "2/λ, con λ el mayor valor propio de la hessiana.",
        limitaciones=["En una cuadrática Newton acierta a la primera; en otras funciones, quizá no converja si se empieza lejos.",
                      "Newton exige calcular e invertir la hessiana: con muchas variables es caro.",
                      "Con funciones no convexas el gradiente puede acabar en un mínimo local.",
                      "Los contornos se dibujan solo en la ventana de la figura: x₁ entre −4 y 4, x₂ entre −2 y 2."],
        evolucion="El gradiente y la hessiana son los de x07; hallar f' = 0 con Newton es el método de x23. Con restricciones, x05 y x06.",
        fuentes=[Fuente(9797, "229", 235, "gradient descent increasingly", "el zigzag en problemas mal condicionados"),
                 Fuente(9797, "230", 236, "The condition number essentially measures the ratio", "número de condición"),
                 Fuente(9856, "352", 377, "porque el nuevo gradiente en cada punto máximo será perpendicular", "gradientes sucesivos perpendiculares"),
                 Fuente(9856, "353", 378, "intentan la búsqueda a lo largo de una trayectoria directa", "Newton va directo")],
        graficos=[FuenteGrafica("reproduce", Fuente(9797, "229", 235, "Repeating that argument"), "Figure 7.3",
                                ejes="x₁ en el horizontal (−4 a 4) y x₂ en el vertical (−2 a 2)",
                                como="las curvas de nivel rotuladas y la trayectoria del gradiente con γ = 0,085 desde (−3, −1); se añaden el "
                                     "descenso óptimo (ejemplo 14.4 de Chapra y Canale) y el paso de Newton (14.14)")],
    ),
    escenarios=[
        Escenario("paso_corto", "el paso se reduce a 0,02", {"gamma": 0.02},
                  "Ya no cruza de pared a pared, pero avanza tan poco a lo largo del valle que necesita muchas más iteraciones.",
                  cadena=["↓γ", "sin rebotes en x₂", "avance mínimo en x₁", "↑ iteraciones"],
                  fuente=Fuente(9797, "229", 235, "If the step-size is too small, gradient descent can be slow")),
        Escenario("paso_largo", "el paso sube a 0,105 (se dibujan 12 pasos)", {"gamma": 0.105, "n": 12.0},
                  "Cada salto cae más arriba en la pared de enfrente que el anterior: el método diverge, porque γ pasa de 2/λ = 0,0997.",
                  cadena=["↑γ", "γ > 2/λ", "|1 − γλ| > 1", "cada rebote es mayor", "diverge"],
                  fuente=Fuente(9797, "229", 235, "chosen too large, gradient descent can overshoot")),
        Escenario("impulso", "se conserva la mitad del movimiento anterior (α = 0,5)", {"alfa": 0.5},
                  "Los rebotes opuestos se compensan y el avance a lo largo del valle se acumula: menos iteraciones con el mismo paso.",
                  cadena=["↑α", "memoria del paso anterior", "los zigzags se cancelan", "se acelera el avance en x₁", "↓ iteraciones"],
                  fuente=Fuente(9797, "230", 236, "This memory dampens oscillations and smoothes out")),
    ],
    verificaciones=[
        Verificacion("gradiente: el ejemplo 7.1 de Deisenroth, Faisal y Ong", _v_ejemplo),
        Verificacion("descenso óptimo: el ejemplo 14.4 de Chapra y Canale", _v_chapra),
        Verificacion("Newton llega en un paso (derivadas por diferencias)", _v_newton),
        Verificacion("el paso fijo converge solo si γ < 2/λ", _v_paso),
        Verificacion("descenso óptimo: gradientes sucesivos perpendiculares", _v_perpendicular),
        Verificacion("las curvas de nivel dibujadas tienen el valor rotulado", _v_contornos),
    ],
)

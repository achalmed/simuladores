"""simuladores/mate/modelos/nivel_11/x19_sistemas_2x2.py — sistema 2×2 y clasificación de equilibrios (sección XI).

¿Vuelve un mercado a su equilibrio, y lo hace directo o dando vueltas? Desvíos de dos variables respecto del equilibrio:
  ẋ = a·x + b·y,   ẏ = c·x + d·y,   tr = a + d,   |A| = ad − bc,   λ = [tr ± √(tr² − 4|A|)]/2
  |A| < 0: silla;  |A| > 0 y tr < 0: estable;  tr > 0: inestable;  tr² ≥ 4|A|: nodo;  tr² < 4|A|: foco;  tr = 0: centro
La base y los escenarios son los ejemplos de Pemberton y Rau (§28.3). Su aplicación económica, p' = α[D(p) − S(v)] y
v' = β(p − v) (§28.4), se linealiza en una verificación: es siempre estable.
Reúne: isoclinas, valores propios, criterio de traza y determinante, plano de fase, linealización.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_R = 10.0                                  # ventana del plano de fase


def _matriz(p):
    return np.array([[p["a"], p["b"]], [p["c"], p["d"]]])


def _expm(M):
    """Exponencial de una matriz por Taylor con escalado y cuadrados (vale también si no es diagonalizable)."""
    k = max(0, int(np.ceil(np.log2(max(np.abs(M).sum(), 1e-12)))) + 4)
    X, S, t = M / 2 ** k, np.eye(len(M)), np.eye(len(M))
    for j in range(1, 14):
        t = t @ X / j
        S = S + t
    for _ in range(k):
        S = S @ S
    return S


def _autov(A):
    tr, det = A[0, 0] + A[1, 1], A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    d = np.sqrt(complex(tr ** 2 - 4 * det))
    return (tr + d) / 2, (tr - d) / 2


def _clase(A, tol=1e-9):
    tr, det = A[0, 0] + A[1, 1], A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    if det < -tol:
        return "punto silla"
    if abs(det) <= tol:
        return "degenerado: recta de equilibrios"
    if abs(tr) <= tol:
        return "centro"
    return ("nodo " if tr ** 2 >= 4 * det - tol else "foco ") + ("estable" if tr < 0 else "inestable")


def _trayectoria(A, z0, T=10.0, n=2000):
    """Órbita exacta desde z0 (paso a paso con la exponencial), cortada al salir de la ventana."""
    E, z, filas = _expm(A * T / n), np.array(z0, float), [np.array(z0, float)]
    for _ in range(n):
        z = E @ z
        if np.max(np.abs(z)) > _R:
            break
        filas.append(z)
    return np.array(filas)


def _isoclina(u, v):
    """Recta u·x + v·y = 0 dentro de la ventana; si u = v = 0, el origen."""
    m = max(abs(u), abs(v))
    s = np.array([-1.0, 1.0]) * 6 / m if m > 0 else np.zeros(1)
    return -v * s, u * s


def _resultados(p):
    A = _matriz(p)
    l1, l2 = _autov(A)
    zT = _expm(A * p["T"]) @ np.array([p["x0"], p["y0"]])
    return {"traza": float(A.trace()), "determinante": float(np.linalg.det(A)), "discriminante tr² − 4|A|": float(A.trace() ** 2 - 4 * (A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0])),
            "parte real de λ₁": l1.real, "parte real de λ₂": l2.real, "parte imaginaria": abs(l1.imag),
            "vuelta completa (años; 0: no gira)": 2 * np.pi / abs(l1.imag) if abs(l1.imag) > 1e-9 else 0.0,
            "distancia al equilibrio en T": float(min(np.hypot(*zT), 1e12))}


def _curvas(p):
    A, z0 = _matriz(p), (p["x0"], p["y0"])
    s1, s2 = _trayectoria(A, z0), _trayectoria(A, (-z0[0] * 0.6, z0[1]))
    i1, i2 = _isoclina(p["a"], p["b"]), _isoclina(p["c"], p["d"])
    return {"lineas": {"$\\dot{x} = 0$": (i1[0], i1[1], config.GRIS), "$\\dot{y} = 0$": (i2[0], i2[1], config.CIAN),
                       "trayectoria desde $P$": (s1[:, 0], s1[:, 1], config.AZUL2),
                       "otra trayectoria": (s2[:, 0], s2[:, 1], config.ROJO)},
            "equilibrio": (0.0, 0.0), "puntos": [(z0[0], z0[1], "$P$")],
            "anotacion": (f"{_clase(A)}\n$\\mathrm{{tr}} = {A.trace():.2f}$,  $|A| = {float(np.linalg.det(A)):.2f}$\n"
                          + (lambda l: f"$\\lambda = {l[0].real:.2f} \\pm {abs(l[0].imag):.2f}\\,i$" if abs(l[0].imag) > 1e-9
                             else f"$\\lambda_1 = {l[0].real:.2f}$,  $\\lambda_2 = {l[1].real:.2f}$")(_autov(A)))}


def _ecuaciones_calibradas(p):
    A = _matriz(p)
    tr, det = A.trace(), A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    return [f"$\\dot{{x}} = {p['a']:.2f}\\,x {p['b']:+.2f}\\,y, \\quad \\dot{{y}} = {p['c']:.2f}\\,x {p['d']:+.2f}\\,y$",
            f"$\\lambda_{{1,2}} = \\frac{{1}}{{2}}({tr:.2f}) \\pm \\sqrt{{\\frac{{1}}{{4}}({tr:.2f})^2 - ({det:.2f})}}$", f"$\\mathrm{{tr}}^2 - 4|A| = {tr ** 2 - 4 * det:.2f}$: {_clase(A)}"]


_P0 = {"a": -1.0, "b": -5.0, "c": 5.0, "d": -1.0, "x0": 4.0, "y0": 3.0, "T": 2.0}


def _v_pemberton():
    """Pemberton y Rau, §28.3-28.4: foco inestable (1 ± 5i), centro (±2i) y foco estable (−1 ± 5i)."""
    c = [_clase(np.array(m, float)) for m in ([[1, 5], [-5, 1]], [[0, 4], [-1, 0]], [[-1, -5], [5, -1]])]
    l1 = _autov(np.array([[1.0, 5.0], [-5.0, 1.0]]))[0]
    ok = c == ["foco inestable", "centro", "foco estable"] and abs(l1 - (1 + 5j)) < 1e-12
    return ok, f"ẋ = x + 5y, ẏ = −5x + y: {c[0]} ({l1.real:.0f} ± {l1.imag:.0f}i); ẋ = 4y, ẏ = −x: {c[1]}"


def _v_chiang():
    """Chiang y Wainwright, ejercicio 19.6.1: nodo inestable, nodo inestable y silla, foco estable, silla."""
    ms = [[[1, 0], [0, 1]], [[1, 2], [0, 1]], [[1, 2], [1, 1]], [[0, -1], [5, -1]], [[0, 1], [1, 0]]]
    c = [_clase(np.array(m, float)) for m in ms]
    return c == ["nodo inestable", "nodo inestable", "punto silla", "foco estable", "punto silla"], "; ".join(c)


def _v_traza():
    """Estable si y solo si tr < 0 < |A|: coincide con la parte real de los valores propios en 20 000 matrices."""
    rng = np.random.default_rng(20)
    M = rng.uniform(-3, 3, (20000, 2, 2))
    re = np.real(np.linalg.eigvals(M)).max(axis=1)
    tr, det = M[:, 0, 0] + M[:, 1, 1], M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
    malos = int(np.sum((re < 0) != ((tr < 0) & (det > 0))))
    return malos == 0, f"{malos} discrepancias"


def _v_orbita():
    """La órbita por exponencial coincide con Runge-Kutta, y el equilibrio de un sistema estable se alcanza."""
    A, z = _matriz(_P0), np.array([4.0, 3.0])
    n, dt = 5000, 5.0 / 5000
    for _ in range(n):
        k1 = A @ z
        k2 = A @ (z + dt * k1 / 2)
        k3 = A @ (z + dt * k2 / 2)
        k4 = A @ (z + dt * k3)
        z = z + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    e = float(np.max(np.abs(z - _expm(A * 5.0) @ [4.0, 3.0])))
    lejos = float(np.hypot(*(_expm(A * 60.0) @ [4.0, 3.0])))
    return e < 1e-9 and lejos < 1e-6, f"diferencia en T = 5: {e:.1e}; distancia en T = 60: {lejos:.1e}"


def _v_silla():
    """En una silla, solo se llega al origen por la recta del vector propio negativo."""
    A = np.array([[1.0, 2.0], [1.0, 1.0]])
    w, V = np.linalg.eig(A)
    v = V[:, int(np.argmin(w))]
    d = [float(np.hypot(*(_expm(A * 8.0) @ z))) for z in (v, v + np.array([1e-2, 0.0]))]
    return d[0] < 0.1 < 10 < d[1], f"por la rama estable, distancia {d[0]:.3f}; con un desvío de 0,01, {d[1]:.0f}"


def _v_mercado():
    """El mercado linealizado p' = α(D − S), v' = β(p − v) es siempre estable: 5000 casos con D' < 0 < S'."""
    rng, malos = np.random.default_rng(21), 0
    for al, be, D1, S1 in rng.uniform(0.05, 4, (5000, 4)):
        A = np.array([[-al * D1, -al * S1], [be, -be]])
        malos += max(l.real for l in _autov(A)) >= 0
    return malos == 0, f"{malos} inestables: tr = αD' − β < 0 y |A| = αβ(S' − D') > 0"


def _v_figura():
    """Figura 28.5: en las isoclinas la derivada correspondiente es cero y cada tramo de la órbita sigue el campo A·z."""
    ln = list(_curvas(_P0)["lineas"].values())
    A = _matriz(_P0)
    e = max(float(np.max(np.abs(A[0] @ np.array(ln[0][:2])))), float(np.max(np.abs(A[1] @ np.array(ln[1][:2])))))
    z = np.column_stack(ln[2][:2])
    dt = 10.0 / 2000
    v = (z[2:] - z[:-2]) / (2 * dt)
    c = float(np.max(np.abs(v - z[1:-1] @ A.T)))
    return e < 1e-9 and c < 0.02, f"isoclinas {e:.0e}; velocidad de la órbita frente al campo {c:.0e}"


MODELO = Modelo(
    id="x19", nivel=11, nombre="Sistemas 2×2: nodo, foco, silla y centro en el plano de fase",
    xlabel="Primera variable ($x$)", ylabel="Segunda variable ($y$)",
    parametros=[
        Parametro("a", _P0["a"], -6, 6, 0.5, "a: efecto de x sobre ẋ", grupo="matriz", unidad="por año",
                  definicion="negativo si x se frena a sí misma"),
        Parametro("b", _P0["b"], -6, 6, 0.5, "b: efecto de y sobre ẋ", grupo="matriz", unidad="por año",
                  definicion="cuánto empuja y a x"),
        Parametro("c", _P0["c"], -6, 6, 0.5, "c: efecto de x sobre ẏ", grupo="matriz", unidad="por año",
                  definicion="cuánto empuja x a y"),
        Parametro("d", _P0["d"], -6, 6, 0.5, "d: efecto de y sobre ẏ", grupo="matriz", unidad="por año",
                  definicion="negativo si y se frena a sí misma"),
        Parametro("x0", _P0["x0"], -6, 6, 0.5, "Desvío inicial de x", grupo="punto P", unidad="S/",
                  definicion="cuánto se aparta hoy x de su equilibrio"),
        Parametro("y0", _P0["y0"], -6, 6, 0.5, "Desvío inicial de y", grupo="punto P", unidad="S/",
                  definicion="cuánto se aparta hoy y de su equilibrio"),
        Parametro("T", _P0["T"], 1, 10, 0.5, "Plazo T", grupo="tiempo", unidad="años", definicion="a qué plazo se mide la distancia al equilibrio"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Cuando dos variables se empujan una a otra, ¿cómo se sabe, con solo dos números, si vuelven al equilibrio y si dan vueltas?",
        contexto="Poincaré (1890) estudió la estabilidad de las soluciones del sistema solar. En un sistema lineal de dos variables la "
                 "respuesta cabe en dos números, la traza y el determinante. En una silla solo una senda lleva al equilibrio.",
        autores="Poincaré (1890) sobre la estabilidad; los ejemplos y el ajuste de mercado son de Pemberton y Rau.",
        supuestos=["Sistema lineal con coeficientes constantes (o linealizado cerca del equilibrio).",
                   "Equilibrio en el origen: x e y son desvíos.", "Sin choques después del inicial."],
        variables=[("x(t), y(t)", "desvíos — endógenas"), ("a, b, c, d", "respuestas — exógenas"), ("tr, |A|", "traza y determinante")],
        ecuaciones=[Ecuacion(r"\lambda_1 + \lambda_2 = \mathrm{tr}\,A, \quad \lambda_1 \lambda_2 = |A|", "traza y determinante",
                             "la suma y el producto de los valores propios",
                             Fuente(9818, "538", 557, "This is also called the trace of the matrix"), "(13.10.5)", relacion="literal"),
                    Ecuacion(r"\lambda_{1,2} = \frac{1}{2}\,\mathrm{tr}\,A \pm \sqrt{\frac{1}{4}\,(\mathrm{tr}\,A)^2 - |A|}", "valores propios",
                             "reales si tr² ≥ 4|A|; complejos, y entonces se gira, si no",
                             Fuente(9818, "538", 557, "These two roots are real if and only if"), "(13.10.6)", relacion="literal"),
                    Ecuacion(r"\mathrm{tr}\,A < 0 < \det A", "estabilidad", "las dos raíces tienen parte real negativa",
                             Fuente(9821, "630", 650, "have negative real parts if and only if"), "s. n.", relacion="literal"),
                    Ecuacion(r"\dot{p} = \alpha\,(D(p) - S(v)), \quad \dot{v} = \beta\,(p - v)", "el mercado",
                             "el precio sube con el exceso de demanda y la expectativa se corrige hacia el precio",
                             Fuente(9821, "644", 664, "concerned with supply and demand, we had the autonomous system"), "s. n.", relacion="literal",
                             notacion="p → x; v → y, en desvíos")],
        derivacion=[r"|A - \lambda I| = \lambda^2 - (a + d)\,\lambda + (ad - bc) = 0",
                    r"\lambda_{1,2} = \frac{1}{2}\,\mathrm{tr}\,A \pm \sqrt{\frac{1}{4}\,(\mathrm{tr}\,A)^2 - |A|}",
                    r"|A| < 0 \Rightarrow \lambda_1 < 0 < \lambda_2: \mathrm{\ silla}",
                    r"\mathrm{mercado:\ } \mathrm{tr} = \alpha D' - \beta < 0, \quad |A| = \alpha\beta\,(S' - D') > 0"],
        intuicion="Las dos rectas reparten el plano en sectores; en cada uno se sabe hacia dónde se mueve cada variable. Si los "
                  "empujones se frenan a sí mismos (traza negativa) y no se arrastran demasiado (determinante positivo), se vuelve. Si "
                  "además se empujan en sentidos opuestos y con bastante fuerza (tr² < 4|A|), se vuelve girando.",
        equilibrio="El origen, único si |A| ≠ 0. Para un sistema no lineal, la misma cuenta con el jacobiano vale cerca del equilibrio, salvo "
                   "si alguna parte real es cero (centro).",
        limitaciones=["Las matrices son los ejemplos de Pemberton y Rau: calibración ilustrativa.", "Lo lineal es global; lo linealizado, solo local.",
                      "La figura corta las trayectorias al salir de la ventana."],
        evolucion="Con una variable es el diagrama de fase de x18; en tiempo discreto, las raíces de x17; los valores propios son los de "
                  "x10. La silla reaparece en el crecimiento óptimo, que extiende a Solow (m26), en la optimización dinámica (sección XII).",
        graficos=[FuenteGrafica("reproduce", Fuente(9821, "634", 654, "Phase diagram and phase portrait: spiral sink"), "Figure 28.5",
                                ejes="las dos variables, como en la obra",
                                como="las rectas L y M en que una variable no cambia y la espiral que cae al equilibrio; allí en dos paneles"),
                  FuenteGrafica("reproduce", Fuente(9821, "633", 653, "Phase diagram and phase portrait: saddle point"), "Figure 28.3",
                                ejes="los mismos", como="las trayectorias de una silla (escenario «silla»)")],
        fuentes=[Fuente(9821, "630", 650, "negative trace and positive determinant", "criterio de estabilidad 2×2"),
                 Fuente(9821, "634", 654, "The fixed point is said to be a spiral sink or stable focus", "foco estable"),
                 Fuente(634, "138", 140, "E is locally an unstable node", "el ejercicio 19.6.1 de clasificación"),
                 Fuente(9818, "539", 558, "they have opposite signs if and only if", "signos de los valores propios por traza y determinante"),
                 Fuente(9821, "644", 664, "The fixed point is then called a saddle",
                        "linealización y silla local")],
    ),
    escenarios=[
        Escenario("nodo", "x se frena despacio e y deprisa: ẋ = −x, ẏ = −2y", {"a": -1.0, "b": 0.0, "c": 0.0, "d": -2.0},
                  "Raíces reales negativas: se vuelve sin dar vueltas, pegado al eje x, que es el lento (figura 28.2).",
                  cadena=["b = c = 0", "raíces −1 y −2", "tr² > 4|A|", "nodo estable"],
                  fuente=Fuente(9821, "631", 651, "In this case the fixed point is stable, and there are no oscillations")),
        Escenario("silla", "ẋ = x, ẏ = −y", {"a": 1.0, "b": 0.0, "c": 0.0, "d": -1.0},
                  "El determinante es negativo: solo quien parte del eje y llega al origen; los demás se van a lo largo del eje x.",
                  cadena=["|A| < 0", "raíces 1 y −1", "rama estable: el eje y", "silla"],
                  fuente=Fuente(9821, "632", 652, "The fixed point is the origin, which is a saddle point")),
        Escenario("foco_inestable", "ẋ = x + 5y, ẏ = −5x + y", {"a": 1.0, "b": 5.0, "c": -5.0, "d": 1.0},
                  "Es la base con el tiempo al revés: se gira igual de rápido, pero cada vuelta es más amplia.",
                  cadena=["tr > 0", "raíces 1 ± 5i", "parte real positiva", "foco inestable"],
                  fuente=Fuente(9821, "633", 653, "trajectories diverge from the fixed point in spirals of ever-increasing size")),
        Escenario("centro", "ẋ = 4y, ẏ = −x", {"a": 0.0, "b": 4.0, "c": -1.0, "d": 0.0},
                  "Traza nula: órbitas cerradas, elipses. Es un caso límite: un cambio mínimo de la traza lo rompe.",
                  cadena=["tr = 0", "|A| = 4", "raíces ±2i", "órbitas cerradas"],
                  fuente=Fuente(9821, "635", 655, "Solution paths take the form of concentric circles or ellipses")),
    ],
    verificaciones=[
        Verificacion("Pemberton y Rau: foco inestable, centro y foco estable", _v_pemberton),
        Verificacion("Chiang y Wainwright, ejercicio 19.6.1", _v_chiang),
        Verificacion("estable ⇔ tr < 0 < |A| en 20 000 matrices", _v_traza),
        Verificacion("órbita exacta = Runge-Kutta; convergencia", _v_orbita),
        Verificacion("silla: una sola rama estable", _v_silla),
        Verificacion("el mercado de Pemberton y Rau es estable siempre", _v_mercado),
        Verificacion("la figura: isoclinas y trayectorias", _v_figura),
    ],
)

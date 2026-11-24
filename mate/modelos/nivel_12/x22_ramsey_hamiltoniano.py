"""simuladores/mate/modelos/nivel_12/x22_ramsey_hamiltoniano.py — control óptimo: el hamiltoniano del modelo de Ramsey (sección XII).

La exposición de Barro y Sala-i-Martin (cap. 2). Hamiltoniano del hogar, condición de Euler y sistema en (k̂, ĉ):
  J = u(c)·e^{−(ρ−n)t} + ν·{w + (r − n)a − c},  ∂J/∂c = 0,  ν̇ = −∂J/∂a,  lím ν·a = 0
  dk̂/dt = f(k̂) − ĉ − (x + n + δ)k̂                      (2.24)
  (dĉ/dt)/ĉ = (1/θ)[f'(k̂) − δ − ρ − θx]                 (2.25)
con f(k̂) = k̂^α. El brazo estable se calcula eliminando el tiempo: dĉ/dk̂ = (dĉ/dt)/(dk̂/dt) desde el estado estacionario.
Reúne hamiltoniano, control óptimo, condición de Euler, transversalidad y el modelo de Ramsey.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _estado(p):
    """(k*, c*, k de la regla de oro)."""
    a, g = p["alfa"], p["x"] + p["n"] + p["delta"]
    k = (a / (p["delta"] + p["rho"] + p["theta"] * p["x"])) ** (1 / (1 - a))
    return k, k ** a - g * k, (a / g) ** (1 / (1 - a))


def _dk(p, k, c):
    return k ** p["alfa"] - c - (p["x"] + p["n"] + p["delta"]) * k


def _dc(p, k, c):
    return c / p["theta"] * (p["alfa"] * k ** (p["alfa"] - 1) - p["delta"] - p["rho"] - p["theta"] * p["x"])


def _jacobiano(p):
    """Derivadas de (dk/dt, dc/dt) en el estado estacionario."""
    k, c, _g = _estado(p)
    a = p["alfa"]
    return np.array([[a * k ** (a - 1) - (p["x"] + p["n"] + p["delta"]), -1.0],
                     [c / p["theta"] * a * (a - 1) * k ** (a - 2), 0.0]])


def _velocidad(p):
    """Velocidad de convergencia β, fórmula (2.41)."""
    a, r = p["alfa"], p["rho"] + p["delta"] + p["theta"] * p["x"]
    z = p["rho"] - p["n"] - (1 - p["theta"]) * p["x"]
    return float(0.5 * (np.sqrt(z * z + 4 * (1 - a) / p["theta"] * r * (r / a - (p["n"] + p["x"] + p["delta"]))) - z))


def _brazo(p, hasta, n=160):
    """Brazo estable entre k = hasta y k*: (k, c) por Runge-Kutta, saliendo de k* con la pendiente del vector propio estable."""
    k, c, _g = _estado(p)
    J = _jacobiano(p)
    lam = np.min(np.linalg.eigvals(J).real)
    pend = (J[0, 0] - lam)                                         # (J − λI)v = 0 con v = (1, pend)
    z0, sg = np.log(k), np.sign(np.log(hasta / k))
    w, fin = np.log(1e-4), np.log(abs(np.log(hasta / k)))          # ln|ln k − ln k*|: pasos pequeños junto al estado estacionario
    h = (fin - w) / n

    def der(v, y):
        d = sg * np.exp(v)
        u = np.exp(z0 + d)
        return _dc(p, u, y) / _dk(p, u, y) * u * d
    y = c + pend * (np.exp(z0 + sg * 1e-4) - k)
    ks, cs = [k, np.exp(z0 + sg * 1e-4)], [c, y]
    for _ in range(n):
        a1 = der(w, y)
        a2 = der(w + h / 2, y + h / 2 * a1)
        a3 = der(w + h / 2, y + h / 2 * a2)
        a4 = der(w + h, y + h * a3)
        y, w = y + h * (a1 + 2 * a2 + 2 * a3 + a4) / 6, w + h
        ks.append(np.exp(z0 + sg * np.exp(w)))
        cs.append(y)
    return np.array(ks), np.array(cs)


def _c0(p):
    """Consumo inicial sobre el brazo estable."""
    k = _estado(p)[0]
    if abs(p["k0"] - 1) < 1e-9:
        return _estado(p)[1]
    return float(_brazo(p, p["k0"] * k)[1][-1])


def _senda(p, c0, kmax, T=200.0, n=1200):
    """Trayectoria en el tiempo desde (k0, c0) hasta salirse de la ventana."""
    k, c, dt, s = p["k0"] * _estado(p)[0], c0, T / n, []
    for _ in range(n):
        s.append((k, c))
        f = lambda u, v: (_dk(p, u, v), _dc(p, u, v))                                                 # noqa: E731
        a = f(k, c)
        m = (k + dt / 2 * a[0], c + dt / 2 * a[1])
        if m[0] <= 0.02 * _estado(p)[0]:
            break
        b = f(*m)
        k, c = k + dt * b[0], c + dt * b[1]
        if not (0.02 * _estado(p)[0] < k < kmax and 0 < c):
            break
    return np.array(s)


def _resultados(p):
    k, c, g = _estado(p)
    c0, b = _c0(p), _velocidad(p)
    return {"capital estacionario k̂*": k, "consumo estacionario ĉ*": c, "capital de la regla de oro": g,
            "interés estacionario ρ + θx (%)": 100 * (p["rho"] + p["theta"] * p["x"]), "consumo inicial ĉ₀ sobre el brazo": c0,
            "tasa de ahorro inicial (%)": 100 * (1 - c0 / (p["k0"] * k) ** p["alfa"]), "tasa de ahorro estacionaria (%)": 100 * (1 - c / k ** p["alfa"]),
            "velocidad de convergencia β (% por año)": 100 * b, "años para cerrar la mitad de la brecha": float(np.log(2) / b)}


def _curvas(p):
    k, c, g = _estado(p)
    R, kmax = _resultados(p), 2.6 * k
    z = np.linspace(1e-3 * k, kmax, 200)
    a = _brazo(p, 0.03 * k)
    b = _brazo(p, kmax)
    br = (np.concatenate([a[0][::-1], b[0][1:]]), np.concatenate([a[1][::-1], b[1][1:]]))
    tope = 1.35 * max(c, float(np.max(br[1])))
    alta, baja = _senda(p, 1.15 * R["consumo inicial ĉ₀ sobre el brazo"], kmax), _senda(p, 0.85 * R["consumo inicial ĉ₀ sobre el brazo"], kmax)
    alta = alta[alta[:, 1] <= tope]
    otras = np.vstack([alta, [[np.nan, np.nan]], baja])
    return {"lineas": {"$d\\hat{k}/dt = 0$": (z, z ** p["alfa"] - (p["x"] + p["n"] + p["delta"]) * z, config.AZUL2),
                       "$d\\hat{c}/dt = 0$": (np.array([k, k]), np.array([0.0, tope]), config.VERDE),
                       "brazo estable": (br[0], br[1], config.ROJO),
                       "sendas con $\\hat{c}_0$ mayor o menor": (otras[:, 0], otras[:, 1], config.GRIS)},
            "equilibrio": (k, c), "puntos": [(p["k0"] * k, R["consumo inicial ĉ₀ sobre el brazo"], "$\\hat{c}_0$")] if abs(p["k0"] - 1) > 0.03 else [],
            "anotacion": (f"$\\hat{{k}}^* = {k:.2f}$, $\\hat{{c}}^* = {c:.2f}$, regla de oro {g:.2f}\n"
                          f"$\\hat{{c}}_0 = {R['consumo inicial ĉ₀ sobre el brazo']:.3f}$, convergencia {R['velocidad de convergencia β (% por año)']:.1f} % al año")}


def _ecuaciones_calibradas(p):
    g = p["x"] + p["n"] + p["delta"]
    k, c, _o = _estado(p)
    return [f"$d\\hat{{k}}/dt = \\hat{{k}}^{{{p['alfa']:.2f}}} - \\hat{{c}} - {g:.3f}\\,\\hat{{k}}$",
            f"$(d\\hat{{c}}/dt)/\\hat{{c}} = \\frac{{1}}{{{p['theta']:.2f}}}\\,[{p['alfa']:.2f}\\,\\hat{{k}}^{{{p['alfa'] - 1:.2f}}} - {p['delta'] + p['rho'] + p['theta'] * p['x']:.3f}]$",
            f"$f'(\\hat{{k}}^*) = {p['delta']:.3f} + {p['rho']:.3f} + {p['theta']:.2f} \\cdot {p['x']:.3f} \\Rightarrow \\hat{{k}}^* = {k:.3f}$",
            f"$\\rho = {p['rho']:.3f} > n + (1-\\theta)x = {p['n'] + (1 - p['theta']) * p['x']:.3f}$ (transversalidad)"]


_P0 = {"alfa": 0.3, "theta": 3.0, "rho": 0.02, "delta": 0.05, "x": 0.02, "n": 0.01, "k0": 0.3}


def _v_barro():
    """Velocidad de convergencia publicada con los parámetros de referencia: 0,082 con α = 0,3 y 0,015 con α = 0,75."""
    b = _velocidad(_P0), _velocidad(dict(_P0, alfa=0.75))
    return abs(b[0] - 0.082) < 5e-4 and abs(b[1] - 0.015) < 5e-4, f"β = {b[0]:.4f} y {b[1]:.4f}"


def _v_eigen():
    """(2.41) es el valor propio estable del sistema, con el signo cambiado; los dos tienen signos opuestos: punto de silla."""
    peor, silla = 0.0, True
    for q in ({}, {"theta": 1.0}, {"alfa": 0.5, "rho": 0.04}, {"x": 0.0, "n": 0.0}):
        p = dict(_P0, **q)
        lam = np.sort(np.linalg.eigvals(_jacobiano(p)).real)
        peor, silla = max(peor, abs(lam[0] + _velocidad(p))), silla and lam[0] < 0 < lam[1]
    return peor < 1e-12 and silla, f"diferencia máxima {peor:.0e}"


def _v_ahorro_constante():
    """Con α = 0,3 la tasa de ahorro es constante en todo el brazo si θ es tal que s* = 1/θ: 17,5 (la obra, p. 113, redondea a 17)."""
    th = (0.02 + 0.05) / (0.3 * 0.08 - 0.02)                                  # α(x + n + δ)/(δ + ρ + θx) = 1/θ
    p = dict(_P0, theta=th)
    k, c = _brazo(p, 0.05 * _estado(p)[0], 600)
    s = 1 - c / k ** 0.3
    return abs(th - 17.5) < 1e-9 and float(np.max(np.abs(s - 1 / th))) < 2e-6, f"θ = {th:.1f}; s entre {s.min():.6f} y {s.max():.6f}; 1/θ = {1 / th:.6f}"


def _v_beta_lejos():
    """Lejos del estado estacionario, β = −d(tasa de crecimiento de k)/d ln k sobre el brazo: 0,474 con k = 0,1·k* (p. 114)."""
    ks = _estado(_P0)[0]
    g = []
    for q in (0.1 * np.exp(-0.01), 0.1 * np.exp(0.01)):
        k, c = _brazo(_P0, q * ks, 400)
        g.append(_dk(_P0, k[-1], c[-1]) / k[-1])
    b = -(g[1] - g[0]) / 0.02
    return abs(b - 0.474) < 2e-3, f"β numérico en 0,1·k*: {b:.4f}"


def _v_camino():
    """El brazo es una solución: siguiéndolo en el tiempo desde ĉ₀ se llega cerca de (k*, c*); con un 1 % más o menos, no."""
    k, c, _g = _estado(_P0)
    c0 = _c0(_P0)
    d = []
    for m in (1.0, 1.01, 0.99):
        s = _senda(_P0, m * c0, 5 * k, T=70.0, n=7000)
        d.append(float(min(np.hypot((s[:, 0] - k) / k, (s[:, 1] - c) / c))))
    return d[0] < 0.02 and min(d[1:]) > 3 * d[0], f"distancia mínima al estado estacionario: {d[0]:.3f}; con ±1 %: {d[1]:.3f} y {d[2]:.3f}"


MODELO = Modelo(
    id="x22", nivel=12, nombre="Control óptimo: el hamiltoniano y el modelo de Ramsey",
    xlabel="Capital por trabajador efectivo ($\\hat{k}$)", ylabel="Consumo por trabajador efectivo ($\\hat{c}$)",
    parametros=[
        Parametro("rho", _P0["rho"], 0.015, 0.06, 0.005, "Impaciencia ρ", grupo="preferencias", unidad="por año",
                  definicion="tasa a la que el hogar descuenta la utilidad futura"),
        Parametro("theta", _P0["theta"], 1, 6, 0.25, "Aversión a variar el consumo θ", grupo="preferencias", unidad="",
                  definicion="cuánto cae la utilidad marginal al subir el consumo; 1/θ es la disposición a posponerlo"),
        Parametro("alfa", _P0["alfa"], 0.25, 0.5, 0.05, "Participación del capital α", grupo="tecnología", unidad="",
                  definicion="exponente del capital en la producción"),
        Parametro("delta", _P0["delta"], 0.02, 0.1, 0.005, "Depreciación δ", grupo="tecnología", unidad="por año",
                  definicion="fracción del capital que se gasta cada año"),
        Parametro("x", _P0["x"], 0, 0.04, 0.005, "Progreso técnico x", grupo="tecnología", unidad="por año",
                  definicion="tasa a la que crece la eficiencia del trabajo"),
        Parametro("n", _P0["n"], 0, 0.0125, 0.0025, "Crecimiento de la población n", grupo="tecnología", unidad="por año",
                  definicion="tasa a la que crece el tamaño de la familia"),
        Parametro("k0", _P0["k0"], 0.1, 2, 0.05, "Capital inicial (veces k̂*)", grupo="arranque", unidad="veces",
                  definicion="capital con que se empieza, como proporción del estacionario"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="De todos los consumos iniciales posibles, ¿por qué solo uno es el correcto, y quién descarta los demás?",
        contexto="Ramsey preguntó en 1928 cuánto debería ahorrar una nación. La respuesta es una trayectoria entera, no un número: el "
                 "hamiltoniano la reduce a dos ecuaciones diferenciales y la condición de transversalidad elige, entre sus infinitas "
                 "soluciones, la única que no desperdicia ni se queda sin capital.",
        autores="Ramsey (1928); Cass (1965) y Koopmans (1965) lo completan. La exposición es de Barro y Sala-i-Martin.",
        supuestos=["Hogares iguales que viven para siempre y prevén el futuro sin error.", "Competencia perfecta; producción k^α por trabajador efectivo.",
                   "Utilidad con elasticidad constante; ρ cumple la condición (2.31)."],
        variables=[("k̂", "capital por trabajador efectivo — variable de estado"), ("ĉ", "consumo por trabajador efectivo — variable de control"),
                   ("ν", "precio sombra del ingreso"), ("ρ, θ, α, δ, x, n", "preferencias y tecnología — exógenas")],
        ecuaciones=[
            Ecuacion(r"J = u[c(t)]\,e^{-(\rho-n)t} + \nu(t)\,\{w(t) + [r(t) - n]\,a(t) - c(t)\}", "hamiltoniano",
                     "la utilidad de hoy más el valor, al precio sombra, de lo que se ahorra",
                     Fuente(150, "89", 108, "Begin with the present-value Hamiltonian"), "(2.5)", relacion="literal"),
            Ecuacion(r"\frac{\partial J}{\partial c} = 0 \Rightarrow \nu = u'(c)\,e^{-(\rho-n)t}", "condición del control",
                     "lo que vale un sol es la utilidad marginal que daría consumirlo",
                     Fuente(150, "90", 109, "The first-order conditions for a maximum of"), "(2.6)", relacion="literal"),
            Ecuacion(r"\dot{\nu} = -\frac{\partial J}{\partial a} = -(r - n)\,\nu", "condición del estado", "el precio sombra cae al ritmo del interés neto",
                     Fuente(150, "90", 109, "The first-order conditions for a maximum of"), "(2.7)", relacion="literal"),
            Ecuacion(r"\mathrm{lim}_{t \to \infty}\,[\nu(t)\,a(t)] = 0", "transversalidad", "no se llega al final con riqueza que aún vale algo",
                     Fuente(150, "90", 109, "The transversality condition is"), "(2.8)", relacion="literal"),
            Ecuacion(r"\frac{\dot{c}}{c} = \frac{1}{\theta}\,(r - \rho)", "ecuación de Euler", "se pospone consumo si el interés supera a la impaciencia",
                     Fuente(150, "91", 110, "implies that the optimality condition from equa"), "(2.11)", relacion="literal"),
            Ecuacion(r"\dot{\hat{k}} = f(\hat{k}) - \hat{c} - (x + n + \delta)\,\hat{k}", "acumulación", "lo que se produce y no se consume ni repone capital",
                     Fuente(150, "97", 116, "and the conditions for r and w in equations"), "(2.24)", relacion="literal", notacion="f(k̂) = k̂^α"),
            Ecuacion(r"\frac{\dot{\hat{c}}}{\hat{c}} = \frac{1}{\theta}\,[f'(\hat{k}) - \delta - \rho - \theta x]", "Euler por trabajador efectivo",
                     "la de Euler con r = f' − δ, descontado el progreso técnico",
                     Fuente(150, "97", 116, "we do know from household optimization that"), "(2.25)", relacion="literal"),
            Ecuacion(r"f'(\hat{k}^*) = \delta + \rho + \theta x", "estado estacionario", "la regla de oro modificada",
                     Fuente(150, "100", 119, "This equation says that the steady-state interest rate"), "(2.29)", relacion="literal"),
            Ecuacion(r"2\beta = \left\{\zeta^2 + 4\,\frac{1-\alpha}{\theta}(\rho + \delta + \theta x)\left[\frac{\rho + \delta + \theta x}{\alpha} - (n + x + \delta)\right]\right\}^{1/2} - \zeta",
                     "velocidad de convergencia", "qué fracción de la brecha se cierra por año",
                     Fuente(150, "111", 130, "the formula for the convergence coefficient"), "(2.41)", relacion="literal", notacion="ζ = ρ − n − (1 − θ)x")],
        derivacion=[r"\nu = u'(c)\,e^{-(\rho-n)t}, \quad \dot{\nu} = -(r-n)\,\nu",
                    r"r = \rho - \left[\frac{u''(c)\,c}{u'(c)}\right]\,\frac{\dot{c}}{c}",
                    r"u(c) = \frac{c^{1-\theta} - 1}{1-\theta} \Rightarrow \frac{\dot{c}}{c} = \frac{1}{\theta}\,(r - \rho)",
                    r"\hat{c} = c\,e^{-xt},\; r = f'(\hat{k}) - \delta \Rightarrow \frac{\dot{\hat{c}}}{\hat{c}} = \frac{1}{\theta}\,[f'(\hat{k}) - \delta - \rho - \theta x]",
                    r"\hat{c}^* = f(\hat{k}^*) - (x + n + \delta)\,\hat{k}^*",
                    r"\frac{d\hat{c}}{d\hat{k}} = \frac{\dot{\hat{c}}}{\dot{\hat{k}}} \quad \mathrm{(brazo\ estable)}"],
        intuicion="Ahorrar más hoy da más capital, pero el capital rinde cada vez menos. El hogar sube su consumo mientras el capital rinda más que su "
                  "impaciencia. Si empieza consumiendo de más, se come el capital; si empieza consumiendo de menos, acumula un capital que no "
                  "le sirve de nada: la transversalidad prohíbe lo segundo.",
        equilibrio="Un punto de silla: solo el brazo estable lleva a (k̂*, ĉ*), que queda siempre a la izquierda de la regla de oro.",
        limitaciones=["La ventana llega a 2,6 veces k̂*; el tercer cruce de la figura, con consumo cero, queda fuera.",
                      "Las sendas grises empiezan con 15 % más o menos de consumo que el brazo: ninguna es un equilibrio.",
                      "Parámetros de referencia de la obra, no de un país.", "Sin incertidumbre ni hogares distintos."],
        evolucion="Es Solow (m26) con el ahorro elegido; en tiempo discreto, la ecuación de Bellman de x21. Con familias que no viven para siempre, "
                  "m117. El diagrama de fase de una variable está en x18 y el punto de silla, en x19.",
        fuentes=[Fuente(150, "103", 122, "is saddle-path stable", "el punto de silla"),
                 Fuente(150, "104", 123, "leaves the stable", "por qué las otras sendas no son equilibrio"),
                 Fuente(150, "114", 133, "values of", "velocidades de convergencia de referencia")],
        graficos=[FuenteGrafica("reproduce", Fuente(150, "100", 119, "The phase diagram of the Ramsey model"), "Figure 2.1",
                                ejes="k̂ en el horizontal y ĉ en el vertical",
                                como="los dos lugares de movimiento nulo, el brazo estable y las dos trayectorias que no son equilibrio")],
    ),
    escenarios=[
        Escenario("paciencia", "el hogar es más paciente (ρ baja a 0,015)", {"rho": 0.015},
                  "La recta vertical se corre a la derecha y la otra curva no se mueve: más capital y más consumo a la larga.",
                  cadena=["↓ρ", "el hogar acepta un rendimiento menor", "ċ = 0 a la derecha", "↑k̂*", "↑ĉ*"],
                  fuente=Fuente(150, "102", 121, "an increased willingness to save—represented by a reduction in")),
        Escenario("suavizar", "al hogar le cuesta más variar su consumo (θ = 6)", {"theta": 6.0},
                  "Quiere traer consumo del futuro al presente: el brazo se acerca a la curva de capital constante, ahorra poco y tarda más. Como "
                  "además sube θx, la recta vertical va a la izquierda.",
                  cadena=["↑θ", "consumo más parejo", "brazo cerca de la curva k̂ constante", "↓ inversión", "↓ velocidad de convergencia"],
                  fuente=Fuente(150, "105", 124, "imply that households have a strong preference for smoothing")),
        Escenario("menos_depreciacion", "el capital dura más (δ baja a 0,03)", {"delta": 0.03},
                  "Sube la curva de capital constante y la vertical va a la derecha: crecen el capital, el consumo y el producto.",
                  cadena=["↓δ", "cuesta menos reponer", "curva k̂ constante hacia arriba", "ċ = 0 a la derecha", "↑k̂*, ↑ĉ*"],
                  fuente=Fuente(150, "102", 121, "a proportional upward shift of the production function or a reduction of the")),
        Escenario("progreso", "el progreso técnico se acelera (x = 0,03)", {"x": 0.03},
                  "Sube el descuento efectivo ρ + θx: bajan k̂* y ĉ*, medidos por trabajador efectivo, aunque el consumo por persona crece más deprisa.",
                  cadena=["↑x", "↑ρ + θx", "ċ = 0 a la izquierda", "curva k̂ constante hacia abajo", "↓k̂*, ↓ĉ*"],
                  fuente=Fuente(150, "102", 121, "raises the effective time-preference")),
    ],
    verificaciones=[
        Verificacion("velocidad de convergencia: 0,082 y 0,015 de Barro y Sala-i-Martin", _v_barro),
        Verificacion("(2.41) es el valor propio estable; punto de silla", _v_eigen),
        Verificacion("brazo estable: ahorro constante cuando s* = 1/θ", _v_ahorro_constante),
        Verificacion("velocidad lejos del estado estacionario: 0,474", _v_beta_lejos),
        Verificacion("solo el brazo lleva al estado estacionario", _v_camino),
    ],
)

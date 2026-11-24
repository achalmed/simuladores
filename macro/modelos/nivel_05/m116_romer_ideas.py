"""simuladores/macro/modelos/nivel_05/m116_romer_ideas.py — ideas e investigación: el crecimiento del conocimiento (nivel 5).

El modelo de I+D sin capital de Romer (§3.1 y 3.2), versión simple de P. Romer (1990), Grossman y Helpman y Aghion y Howitt:
  Y = A(1 − a_L)L                          (3.5)   las ideas no se gastan: las usan a la vez todos los sectores
  Ȧ = B(a_L·L)^γ·A^θ                       (3.6)   θ mide cuánto ayuda lo ya sabido a descubrir más
  ġ_A = γ·n·g_A + (θ − 1)·g_A²             (3.9)
Con θ < 1, g_A* = γn/(1 − θ) y más investigadores solo elevan el nivel; con θ = 1 y n = 0, elevan el crecimiento; con θ > 1, explota.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_T, _TOPE = 20.0, 1.0                                 # años del camino dibujado; tope del crecimiento (100 % al año)


def _dg(p, g):
    return p["gamma"] * p["n"] / 100 * g + (p["theta"] - 1) * g ** 2


def _g(p, g0, t):
    """Solución de (3.9) desde g0: 1/g cumple una ecuación lineal; con el tope si ya explotó."""
    a, b, t = p["gamma"] * p["n"] / 100, 1 - p["theta"], np.asarray(t, float)
    z = 1 / g0 + b * t if a < 1e-12 else (1 / g0 - b / a) * np.exp(-a * t) + b / a
    return np.where(z > 1 / _TOPE, 1 / np.maximum(z, 1 / _TOPE), _TOPE)


def _saltos(p):
    """(g_A antes, g_A justo después) del cambio de a_L, por (3.7)."""
    g0 = p["g0"] / 100
    return g0, min(g0 * (p["a1"] / p["a0"]) ** p["gamma"], _TOPE)


def _estrella(p):
    return p["gamma"] * p["n"] / 100 / (1 - p["theta"]) if p["theta"] < 1 - 1e-9 else 0.0


def _ganancia(p, T):
    """ln A con el cambio menos ln A sin él, a los T años (integral de la diferencia de tasas)."""
    g0, g1 = _saltos(p)
    t = np.linspace(0, T, 2001)
    d = _g(p, g1, t) - _g(p, g0, t)
    return float(np.sum((d[1:] + d[:-1]) / 2) * (t[1] - t[0]))


def _explota(p, g):
    """Años hasta que el crecimiento se hace infinito (0: nunca)."""
    a, b = p["gamma"] * p["n"] / 100, 1 - p["theta"]
    if b > -1e-12:
        return 0.0
    return float(-1 / (g * b)) if a < 1e-12 else float(np.log(1 - a / (g * b)) / a)


def _resultados(p):
    g0, g1 = _saltos(p)
    return {"crecimiento sostenido g_A* (%; 0: no hay)": 100 * _estrella(p), "crecimiento antes del cambio (%)": 100 * g0,
            "crecimiento justo después (%)": 100 * g1, "crecimiento a los 20 años (%)": float(100 * _g(p, g1, _T)),
            "crecimiento a los 20 años sin cambio (%)": float(100 * _g(p, g0, _T)),
            "producción de bienes al cambiar, frente a antes (%)": 100 * ((1 - p["a1"]) / (1 - p["a0"]) - 1),
            "conocimiento ganado a los 20 años (%)": 100 * (np.exp(_ganancia(p, _T)) - 1).item(),
            "conocimiento ganado a la larga (%; 0: crece sin límite)": 100 * ((p["a1"] / p["a0"]) ** (p["gamma"] / (1 - p["theta"])) - 1) if p["theta"] < 0.95 else 0.0,
            "años hasta el crecimiento infinito (0: nunca)": _explota(p, g1)}


def _curvas(p):
    g0, g1 = _saltos(p)
    e, fin = _estrella(p), float(_g(p, g1, _T))
    tope = 1.25 * max(g0, g1, e, min(fin, 3 * g1))
    z = np.linspace(0, tope, 200)
    c = np.linspace(g1, min(fin, tope), 60)
    puntos = [(100 * g0, 1e4 * _dg(p, g0), "antes")]
    if abs(g1 - g0) > 0.03 * tope:
        puntos.append((100 * g1, 1e4 * _dg(p, g1), "tras el cambio"))
    if e and min(abs(e - g0), abs(e - g1)) > 0.05 * tope:
        puntos.append((100 * e, 0.0, "$g_A^*$"))
    R = _resultados(p)
    return {"lineas": {"$\\dot{g}_A$ en función de $g_A$": (100 * z, 1e4 * _dg(p, z), config.AZUL2),
                       "$\\dot{g}_A = 0$": (np.array([0, 100 * tope]), np.array([0.0, 0.0]), config.GRIS),
                       "camino en 20 años": (100 * c, 1e4 * _dg(p, c), config.ROJO)},
            "puntos": puntos,
            "anotacion": ((f"$g_A^* = {100 * e:.2f}$ %" if e else "sin crecimiento sostenido estable")
                          + f"\nal pasar $a_L$ de {p['a0']:.3f} a {p['a1']:.3f}: {100 * g0:.2f} % → {100 * g1:.2f} %\n"
                          f"a los 20 años: {R['crecimiento a los 20 años (%)']:.2f} %")}


def _ecuaciones_calibradas(p):
    g0, g1 = _saltos(p)
    a = p["gamma"] * p["n"] / 100
    return [f"$\\dot{{g}}_A = {a:.4f}\\,g_A {p['theta'] - 1:+.2f}\\,g_A^2$",
            f"$g_A^* = \\frac{{{p['gamma']:.2f}}}{{1 - {p['theta']:.2f}}} \\cdot {p['n']:.2f}$ % $= {100 * _estrella(p):.3f}$ %" if p["theta"] < 1 - 1e-9
            else f"$\\theta = {p['theta']:.2f} \\geq 1$: no hay $g_A^*$ estable",
            f"$g_A = {100 * g0:.2f} \\cdot ({p['a1']:.3f}/{p['a0']:.3f})^{{{p['gamma']:.2f}}} = {100 * g1:.2f}$ %"]


_P0 = {"theta": 0.5, "gamma": 1.0, "n": 1.0, "a0": 0.03, "a1": 0.06, "g0": 2.0}


def _v_numerica():
    """La solución cerrada de (3.9) coincide con integrar (3.6) y (3.4) directamente: A y L por Runge-Kutta, sin usar (3.9)."""
    peor = 0.0
    for q in ({}, {"theta": 1.0, "n": 0.5}, {"theta": -0.5, "gamma": 0.7}, {"theta": 1.1, "n": 0.0}):
        p = dict(_P0, **q)
        g0, g1 = _saltos(p)
        dt, lnA, s = 0.01, 0.0, []
        f = lambda x, t: g1 * np.exp(p["gamma"] * p["n"] / 100 * t + (p["theta"] - 1) * x)              # g_A = B(a_L L)^γ A^(θ−1)   # noqa: E731
        for i in range(2000):
            t = i * dt
            k1 = f(lnA, t)
            k2 = f(lnA + dt / 2 * k1, t + dt / 2)
            k3 = f(lnA + dt / 2 * k2, t + dt / 2)
            k4 = f(lnA + dt * k3, t + dt)
            lnA += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            s.append(f(lnA, t + dt))
        peor = max(peor, float(np.max(np.abs(np.array(s) / _g(p, g1, np.arange(1, 2001) * dt) - 1))))
    return peor < 1e-8, f"cuatro casos, diferencia relativa máxima {peor:.0e}"


def _v_estrella():
    """Con θ < 1, desde cualquier arranque se llega a γn/(1 − θ), y cambiar a_L no lo mueve (3.10)."""
    ok, d = True, 0.0
    for g in (0.5, 2.0, 6.0):
        for a1 in (0.03, 0.12):
            p = dict(_P0, g0=g, a1=a1)
            d = max(d, abs(float(_g(p, _saltos(p)[1], 2000.0)) - 0.02))
    return ok and d < 1e-8, f"crecimiento a muy largo plazo 2 % en los seis casos (diferencia {d:.0e})"


def _v_nivel():
    """Efecto nivel: a la larga A sube en la proporción (a₁/a₀)^(γ/(1−θ)), y nunca más (comparación con la integral a 600 años)."""
    e = [abs(np.exp(_ganancia(dict(_P0, theta=th, gamma=g), 3000.0)) / 2 ** (g / (1 - th)) - 1) for th, g in ((0.5, 1.0), (0.0, 0.8), (-0.5, 1.0))]
    # la regla del trapecio con 2001 puntos en 3000 años es gruesa al comienzo: se admite 1 %
    return max(e) < 1e-2, "desvíos relativos " + ", ".join(f"{x:.4f}" for x in e)


def _v_lineal():
    """Con θ = 1 y n = 0 el crecimiento es B·a_L^γ·L^γ: constante, y sube en la proporción de a_L para siempre (3.11)."""
    p = dict(_P0, theta=1.0, n=0.0)
    g0, g1 = _saltos(p)
    t = np.array([0.0, 10.0, 500.0])
    return np.allclose(_g(p, g1, t), 2 * g0) and np.allclose(_g(p, g0, t), g0), f"{100 * g0:.0f} % antes y {100 * g1:.0f} % después, en todo momento"


def _v_explosion():
    """Nota 4 de la página 109: con θ > 1 y n = 0, A explota en el año 1/[(θ − 1)·g_A(0)]."""
    p = dict(_P0, theta=1.2, n=0.0)
    g1 = _saltos(p)[1]
    c = _explota(p, g1)
    cerca = float(_g(p, g1, c * 0.75))
    return abs(c - 1 / (0.2 * g1)) < 1e-9 and abs(cerca - g1 / 0.25) < 1e-9, f"explota a los {c:.0f} años; a las tres cuartas partes crece al {100 * cerca:.0f} %"


MODELO = Modelo(
    id="m116", nivel=5, nombre="Ideas e investigación: el crecimiento endógeno de Romer",
    xlabel="Crecimiento del conocimiento, % al año ($g_A$)", ylabel="Cambio de ese crecimiento, centésimas de punto por año",
    parametros=[
        Parametro("theta", _P0["theta"], -0.5, 1.2, 0.1, "Cuánto ayuda lo ya sabido θ", grupo="producción de ideas", unidad="",
                  definicion="efecto del conocimiento acumulado en los descubrimientos: negativo si lo fácil ya se halló, 1 si se reproduce a sí mismo"),
        Parametro("gamma", _P0["gamma"], 0.5, 1.2, 0.1, "Rendimiento de los investigadores γ", grupo="producción de ideas", unidad="",
                  definicion="cuánto suben los descubrimientos al sumar investigadores"),
        Parametro("n", _P0["n"], 0, 2, 0.25, "Crecimiento de la población n", grupo="economía", unidad="% al año",
                  definicion="a qué ritmo crece el número de personas, y con él el de investigadores"),
        Parametro("a0", _P0["a0"], 0.02, 0.1, 0.005, "Fracción en I+D, antes", grupo="economía", unidad="",
                  definicion="parte de la fuerza de trabajo que investigaba antes del cambio"),
        Parametro("a1", _P0["a1"], 0.02, 0.15, 0.005, "Fracción en I+D, después", grupo="economía", unidad="",
                  definicion="parte de la fuerza de trabajo que investiga desde el cambio"),
        Parametro("g0", _P0["g0"], 0.5, 4, 0.25, "Crecimiento antes del cambio", grupo="economía", unidad="% al año",
                  definicion="a qué ritmo crecía el conocimiento justo antes"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    notas="Calibración ilustrativa.",
    ficha=Ficha(
        pregunta="Si un país duplica sus investigadores, ¿crecerá más deprisa para siempre?",
        contexto="Solow dejó el progreso técnico fuera del modelo. Los modelos de investigación lo meten dentro: una parte de la gente produce ideas, "
                 "y una idea, a diferencia de una máquina, la pueden usar todos a la vez. Lo que pasa después depende de cuánto ayude lo ya "
                 "descubierto a seguir descubriendo.",
        autores="P. Romer (1990), Grossman y Helpman (1991) y Aghion y Howitt (1992); la versión simple es la del manual de D. Romer.",
        supuestos=["Sin capital: las ideas y el trabajo producen todo.", "La fracción de trabajadores que investiga es exógena.",
                   "El conocimiento no es rival: los dos sectores usan todo el que hay.", "La población crece a ritmo constante."],
        variables=[("A, g_A", "conocimiento y su crecimiento — endógenas"), ("Y/L", "producto por trabajador, proporcional a A — endógena"),
                   ("a_L, n, γ, θ", "investigación, población y tecnología de las ideas — exógenas")],
        ecuaciones=[
            Ecuacion(r"Y(t) = A(t)\,(1 - a_L)\,L(t)", "producción de bienes", "todo el conocimiento, con los que no investigan",
                     Fuente(378, "104", 126, "When there is no capital in the model, the production function for output"), "(3.5)", relacion="literal"),
            Ecuacion(r"\dot{A}(t) = B\,[a_L L(t)]^{\gamma}\,A(t)^{\theta}", "producción de ideas", "investigadores por lo ya sabido",
                     Fuente(378, "104", 126, "the production function for new knowledge"), "(3.6)", relacion="literal"),
            Ecuacion(r"g_A(t) = B\,a_L^{\gamma}\,L(t)^{\gamma}\,A(t)^{\theta-1}", "crecimiento del conocimiento", "salta con a_L; el resto cambia poco a poco",
                     Fuente(378, "104", 126, "equation implies that the growth rate of"), "(3.7)", relacion="literal"),
            Ecuacion(r"\dot{g}_A(t) = \gamma n\,g_A(t) + (\theta - 1)\,[g_A(t)]^2", "dinámica del crecimiento", "a_L no aparece: la curva no se mueve",
                     Fuente(378, "105", 127, "Multiplying both sides of this expression by"), "(3.9)", relacion="literal"),
            Ecuacion(r"g_A^* = \frac{\gamma}{1-\theta}\,n", "crecimiento sostenido", "con θ < 1, lo fijan la población y la tecnología de las ideas",
                     Fuente(378, "105", 127, "to denote the unique"), "(3.10)", relacion="literal"),
            Ecuacion(r"g_A(t) = B\,a_L^{\gamma}\,L(t)^{\gamma}", "caso θ = 1", "el conocimiento se reproduce a sí mismo",
                     Fuente(378, "108", 130, "In this case, expressions (3.7) and (3.9) for"), "(3.11)", relacion="literal")],
        derivacion=[r"g_A \equiv \frac{\dot{A}}{A} = B\,a_L^{\gamma} L^{\gamma} A^{\theta - 1}",
                    r"\frac{\dot{g}_A}{g_A} = \gamma n + (\theta - 1)\,g_A",
                    r"\gamma n + (\theta - 1)\,g_A^* = 0 \Rightarrow g_A^* = \frac{\gamma}{1-\theta}\,n",
                    r"g_A^* = B\,a_L^{\gamma} L^{\gamma} A^{\theta-1} \Rightarrow A = \left(\frac{B\,a_L^{\gamma} L^{\gamma}}{g_A^*}\right)^{\frac{1}{1-\theta}}",
                    r"\frac{d(1/g_A)}{dt} = -\gamma n\,\frac{1}{g_A} + (1 - \theta)"],
        intuicion="Más investigadores descubren más desde el primer día. Pero si las ideas nuevas son cada vez más difíciles (θ menor que 1), el "
                  "impulso se apaga: el país queda con más conocimiento, no con más crecimiento. Solo si lo sabido se reproduce a sí mismo, "
                  "el crecimiento queda más alto para siempre.",
        equilibrio="Con θ < 1, g_A* es estable: a la izquierda el crecimiento sube y a la derecha baja. Con θ > 1 no hay equilibrio.",
        limitaciones=["La fracción que investiga se toma dada; no se modela quién paga la investigación ni con qué ganancia.",
                      "El crecimiento sostenido depende del de la población, algo que no se ve comparando países.",
                      "El crecimiento se corta en 100 % al año cuando θ > 1; con θ cercano a 1 el efecto de largo plazo es enorme y no se muestra.",
                      "Calibración ilustrativa."],
        evolucion="En m32 el crecimiento endógeno viene del capital (caso θ = 1 con otro nombre); en m29 el progreso técnico es exógeno. La diferencia "
                  "entre nivel y crecimiento es la misma del ahorro en m27.",
        fuentes=[Fuente(378, "106", 128, "does not affect long-run growth", "los investigadores y el largo plazo"),
                 Fuente(378, "107", 129, "it has a level effect but not a growth effect", "efecto nivel"),
                 Fuente(378, "103", 125, "both sectors use the full stock of knowledge", "el conocimiento no es rival")],
        graficos=[FuenteGrafica("reproduce", Fuente(378, "106", 128, "The effects of an increase in"), "FIGURE 3.2",
                                ejes="crecimiento del conocimiento en el horizontal y su cambio en el vertical",
                                como="la curva de (3.9), el salto de g_A al subir a_L y la vuelta por la curva; con θ > 1 es la figura 3.4")],
    ),
    escenarios=[
        Escenario("lineal", "el conocimiento se reproduce a sí mismo (θ = 1) y la población no crece", {"theta": 1.0, "n": 0.0},
                  "La curva es la propia recta de cero: el crecimiento se queda donde lo pone la investigación, al doble y para siempre.",
                  cadena=["θ = 1, n = 0", "ġ_A = 0 en todas partes", "↑a_L", "↑g_A", "permanente"],
                  fuente=Fuente(378, "109", 131, "affect the long-run growth rate of the economy")),
        Escenario("explosivo", "lo sabido ayuda más que proporcionalmente (θ = 1,2)", {"theta": 1.2},
                  "Cada idea trae más ideas: el crecimiento crece, y tanto más deprisa cuanto mayor es.",
                  cadena=["θ > 1", "ġ_A > 0 siempre", "↑g_A", "↑ġ_A", "crecimiento cada vez mayor"],
                  fuente=Fuente(378, "108", 130, "ever-increasing growth rather than convergence to a balanced")),
        Escenario("mas_poblacion", "la población crece al doble (2 % al año)", {"n": 2.0},
                  "La curva sube y su cruce va a la derecha: más gente son más investigadores, y el crecimiento sostenido se duplica.",
                  cadena=["↑n", "↑ investigadores cada año", "la curva sube", "↑g_A* = γn/(1 − θ)"],
                  fuente=Fuente(378, "106", 128, "is an increasing function of the rate of population growth")),
        Escenario("ideas_agotadas", "lo fácil ya se descubrió (θ = −0,5)", {"theta": -0.5},
                  "Cuanto más se sabe, más cuesta avanzar: el crecimiento sostenido es menor y el impulso de los investigadores dura poco.",
                  cadena=["θ < 0", "lo más fácil primero", "↓g_A*", "el salto se apaga pronto"],
                  fuente=Fuente(378, "104", 126, "it is harder to make new")),
    ],
    verificaciones=[
        Verificacion("solución de (3.9) frente a integrar (3.6)", _v_numerica),
        Verificacion("θ < 1: se llega a γn/(1 − θ) y a_L no lo mueve", _v_estrella),
        Verificacion("efecto nivel de los investigadores", _v_nivel),
        Verificacion("θ = 1 y n = 0: efecto permanente", _v_lineal),
        Verificacion("θ > 1: el año de la explosión", _v_explosion),
    ],
)

"""simuladores/mate/modelos/nivel_11/x18_edo_diagrama_fase.py — ecuación diferencial y diagrama de fase (sección XI).

¿Cuánto se puede pescar al año sin acabar con el recurso? Crecimiento logístico del recurso menos una cuota fija:
  ẋ = F(x) = r·x·(1 − x/K) − h
  estados estacionarios F(x) = 0: x = (K/2)·[1 ± √(1 − 4h/(rK))];  estable si F' < 0 (el mayor), inestable si F' > 0
  con h > rK/4 (el rendimiento máximo sostenible) no hay ninguno: el recurso se agota
El signo de F da la dirección del movimiento sin resolver la ecuación. Con h = 0 es la logística; el mismo dibujo es el de Solow.
Reúne: estado estacionario, estabilidad, diagrama de fase, bifurcación, solución numérica (Runge-Kutta 4).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _F(p, x):
    return p["r"] * x * (1 - x / p["K"]) - p["h"]


def _estados(p):
    """(inestable, estable), o None si la captura supera al rendimiento máximo sostenible."""
    d = 1 - 4 * p["h"] / (p["r"] * p["K"])
    if d < 0:
        return None
    return p["K"] / 2 * (1 - np.sqrt(d)), p["K"] / 2 * (1 + np.sqrt(d))


def _rk4(f, x0, T, n):
    """Trayectoria de ẋ = f(x) por Runge-Kutta de cuarto orden."""
    dt, x, s = T / n, float(x0), [float(x0)]
    for _ in range(n):
        k1 = f(x)
        k2 = f(x + dt * k1 / 2)
        k3 = f(x + dt * k2 / 2)
        k4 = f(x + dt * k3)
        x = x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        s.append(x)
    return np.array(s)


def _senda(p, n=300):
    """Biomasa de 0 a T; cuando se agota se queda en cero (ya no hay qué pescar)."""
    s = _rk4(lambda x: _F(p, x) if x > 0 else 0.0, p["x0"], p["T"], n)
    malo = np.where(s <= 0)[0]
    if len(malo):
        s[malo[0]:] = 0.0
    return s


def _resultados(p):
    e, s = _estados(p), _senda(p)
    inest, est = e if e else (0.0, 0.0)
    pend = -p["r"] * np.sqrt(max(0.0, 1 - 4 * p["h"] / (p["r"] * p["K"])))
    agota = np.where(s <= 0)[0]
    return {"rendimiento máximo sostenible rK/4": p["r"] * p["K"] / 4, "biomasa estable (0: se agota)": est,
            "biomasa crítica inestable": inest, "pendiente F' en el estable": pend, "crecimiento neto hoy F(x₀)": _F(p, p["x0"]),
            "biomasa al final": float(s[-1]), "años hasta agotarse (0: no se agota)": float(agota[0]) * p["T"] / 300 if len(agota) else 0.0,
            "años para cerrar la mitad del desvío": float(np.log(2) / -pend) if pend < -1e-6 else 0.0}


def _curvas(p):
    e, x0, s = _estados(p), p["x0"], _senda(p)
    g = lambda x: p["r"] * x * (1 - x / p["K"])                                              # noqa: E731
    z = np.linspace(0, p["K"], 200)
    r = _resultados(p)
    puntos = [(e[0], p["h"], "A (inestable)"), (e[1], p["h"], "B (estable)")] if e and e[1] - e[0] > 1e-9 else ([(e[1], p["h"], "A = B")] if e else [])
    if 0 < x0 <= p["K"]:
        puntos.append((x0, float(g(x0)), "$x_0$"))
    return {"lineas": {"crecimiento natural $g(x)$": (z, g(z), config.AZUL2),
                       "captura $h$": (z, np.full_like(z, p["h"]), config.ROJO)},
            "puntos": puntos,
            "anotacion": (f"máximo sostenible ${r['rendimiento máximo sostenible rK/4']:.2f}$, cuota ${p['h']:.2f}$\n"
                          + (f"biomasa a los {p['T']:.0f} años: ${r['biomasa al final']:.2f}$" if s[-1] > 0 else
                             f"se agota a los ${r['años hasta agotarse (0: no se agota)']:.1f}$ años"))}


def _ecuaciones_calibradas(p):
    e = _estados(p)
    pend = -p["r"] * np.sqrt(max(0.0, 1 - 4 * p["h"] / (p["r"] * p["K"])))
    lin = [f"$\\dot{{x}} = {p['r']:.2f}\\,x\\,(1 - x/{p['K']:.0f}) - {p['h']:.2f}$",
           f"$F'(x) = {p['r']:.2f}\\,(1 - 2x/{p['K']:.0f})$"]
    return lin + ([f"$x^* = {e[0]:.3f}$ (inestable), $x^* = {e[1]:.3f}$ (estable), $F' = {pend:.3f}$"]
                  if e else [f"$h = {p['h']:.2f} > rK/4 = {p['r'] * p['K'] / 4:.2f}$: sin estado estacionario"])


_P0 = {"r": 0.6, "K": 10.0, "h": 1.0, "x0": 4.0, "T": 20.0}


def _v_logistica():
    """Con h = 0 la trayectoria es la logística x = K/(1 + Ae^(−rt)) (Sydsæter et al., 11.9.10)."""
    p = dict(_P0, h=0.0, x0=1.0)
    t = np.linspace(0, p["T"], 301)
    f = p["K"] / (1 + (p["K"] - 1.0) * np.exp(-p["r"] * t))
    e = float(np.max(np.abs(_senda(p) - f)))
    return e < 1e-6, f"Runge-Kutta frente a la fórmula: {e:.1e}"


def _v_cosecha():
    """Con cuota, la solución cerrada por fracciones simples entre los dos estados estacionarios coincide con la numérica."""
    peor = 0.0
    for x0 in (2.6, 4.0, 14.0):
        p = dict(_P0, x0=x0)
        a, b = _estados(p)
        t = np.linspace(0, p["T"], 301)
        C = (x0 - b) / (x0 - a) * np.exp(-p["r"] / p["K"] * (b - a) * t)
        peor = max(peor, float(np.max(np.abs((b - a * C) / (1 - C) - _senda(p)))))
    return peor < 1e-6, f"desde 2,6, 4 y 14: diferencia máxima {peor:.1e}"


def _v_estabilidad():
    """Partiendo un poco por encima o por debajo: del estable se vuelve, del inestable se huye."""
    a, b = _estados(_P0)
    q = lambda x0: _senda(dict(_P0, x0=x0, T=60.0))[-1]                                       # noqa: E731
    return abs(q(b + 0.5) - b) < 1e-3 and abs(q(b - 0.5) - b) < 1e-3 and q(a - 0.05) == 0 and abs(q(a + 0.05) - b) < 1e-2, \
        f"estable {b:.3f}: se vuelve; inestable {a:.3f}: −0,05 agota el recurso y +0,05 lleva a {q(a + 0.05):.3f}"


def _v_bifurcacion():
    """Los dos estados se juntan en K/2 cuando h = rK/4 y desaparecen después (búsqueda de ceros de F en malla)."""
    z = np.linspace(0, 12, 120001)
    ceros = [int(np.sum(np.diff(np.sign(_F(dict(_P0, h=h), z))) != 0)) for h in (1.0, 1.49, 1.51)]
    e = _estados(dict(_P0, h=1.5))
    return ceros == [2, 2, 0] and abs(e[0] - 5) < 1e-6 and abs(e[1] - 5) < 1e-6, f"ceros con h = 1; 1,49; 1,51: {ceros}; en 1,5 ambos valen K/2"


def _v_solow():
    """De la Hoz y González, ejemplo 11.14: η' + 0,02η = 0,2η^½ con η(0) = 25 tiene solución √η = 10 − 5e^(−0,01t)."""
    s = _rk4(lambda x: 0.2 * np.sqrt(x) - 0.02 * x, 25.0, 100.0, 400)
    t = np.linspace(0, 100, 401)
    e = float(np.max(np.abs(np.sqrt(s) - (10 - 5 * np.exp(-0.01 * t)))))
    return e < 1e-8, f"capital por trabajador de Solow: error máximo {e:.1e}; estado estacionario 100"


def _v_figura():
    """La curva es r·x(1 − x/K), su máximo es rK/4 en K/2 y A y B están en la curva y en la recta de captura."""
    d = _curvas(_P0)
    z, g, _c = d["lineas"]["crecimiento natural $g(x)$"]
    e = float(np.max(np.abs(g - 0.6 * z * (1 - z / 10))))
    c = max(abs(0.6 * x * (1 - x / 10) - 1.0) + abs(y - 1.0) for x, y, _n in d["puntos"][:2])
    return e < 1e-12 and c < 1e-9 and abs(g.max() - 1.5) < 1e-3, f"curva {e:.0e}; cruces {c:.0e}; máximo {g.max():.3f} = rK/4"


MODELO = Modelo(
    id="x18", nivel=11, nombre="Ecuación diferencial y diagrama de fase: la cuota de pesca",
    xlabel="Biomasa ($x$)", ylabel="Crecimiento y captura, por año ($g$)",
    parametros=[
        Parametro("h", _P0["h"], 0, 2.5, 0.05, "Cuota de captura h", grupo="política", unidad="millones de t al año",
                  definicion="lo que se permite pescar cada año, haya lo que haya"),
        Parametro("x0", _P0["x0"], 0.5, 15, 0.25, "Biomasa de hoy x₀", grupo="recurso", unidad="millones de t",
                  definicion="cuánto recurso hay al empezar"),
        Parametro("r", _P0["r"], 0.2, 1.5, 0.05, "Tasa de reproducción r", grupo="recurso", unidad="por año",
                  definicion="a qué ritmo crece el recurso cuando es escaso"),
        Parametro("K", _P0["K"], 5, 15, 0.5, "Capacidad del mar K", grupo="recurso", unidad="millones de t",
                  definicion="biomasa a la que llegaría sin pesca"),
        Parametro("T", _P0["T"], 5, 40, 1, "Años T", grupo="tiempo", unidad="años", definicion="cuántos años se siguen"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Con la misma cuota, ¿por qué un cardumen grande se recupera y uno pequeño desaparece?",
        contexto="El crecimiento logístico, o de Verhulst, frena la reproducción al acercarse a la capacidad del mar. Al restarle la pesca "
                 "aparece un tamaño de la población con el que el crecimiento es máximo: el rendimiento máximo sostenible.",
        autores="Verhulst, el crecimiento logístico; la lámina de la pesca es de Xabadia (Universidad de Girona).",
        supuestos=["El crecimiento depende solo de la biomasa: ecuación autónoma.", "La cuota se pesca entera mientras quede recurso.",
                   "Sin clima, edades ni especies que compitan."],
        variables=[("x(t)", "biomasa — endógena"), ("h", "cuota — política"), ("r, K", "biología — exógenas")],
        ecuaciones=[Ecuacion(r"\dot{x} = g(x) = \gamma\,x\,\left(1 - \frac{x}{k}\right)", "crecimiento logístico",
                             "reproducción que se frena al acercarse a la capacidad del mar",
                             Fuente(2311, "6", 6, "El modelo de crecimiento logístico de una población"), "s. n.", relacion="literal",
                             notacion="γ → r; k → K; con pesca, ẋ = g(x) − h"),
                    Ecuacion(r"g = y, \quad dx/dt = 0", "estado estacionario", "se pesca exactamente lo que el recurso repone",
                             Fuente(2311, "11", 11, "En el aprovechamiento en estado estacionario"), "s. n.", relacion="literal",
                             notacion="y → h"),
                    Ecuacion(r"F(a) = 0,\; F'(a) < 0", "estabilidad",
                             "el estado estacionario es estable si F decrece al cruzar cero, e inestable si crece",
                             Fuente(313, "628", 642, "tiva en el punto estable"), "(21.14)", relacion="literal",
                             notacion="F → g − h; a → x*"),
                    Ecuacion(r"x(t) = \frac{K}{1 + A e^{-r t}}", "solución sin pesca", "la curva logística",
                             Fuente(9818, "432", 451, "is called a logistic function"), "(11.9.10)", relacion="literal")],
        derivacion=[r"F(x) = r x \left(1 - \frac{x}{K}\right) - h = 0 \Rightarrow x^* = \frac{K}{2}\,\left[1 \pm \sqrt{1 - \frac{4h}{rK}}\right]",
                    r"F'(x) = r\,\left(1 - \frac{2x}{K}\right) \Rightarrow F'(x^*) = \mp\, r\,\sqrt{1 - \frac{4h}{rK}}",
                    r"g'(x) = 0 \Rightarrow x = K/2, \quad g(K/2) = \frac{r K}{4}",
                    r"x - x^* \approx (x_0 - x^*)\,e^{F'(x^*)\,t}"],
        intuicion="La distancia vertical entre la curva y la recta es la velocidad. Donde la curva está por encima se repone más de lo que se "
                  "pesca y la biomasa sube; donde está por debajo, baja. No hace falta resolver nada para ver que B atrae y A repele: "
                  "A es el umbral de la extinción.",
        equilibrio="Dos estados estacionarios si la cuota no pasa de rK/4: el mayor es estable y el menor, inestable. Al subir h se acercan, se "
                   "funden en K/2 y desaparecen.",
        limitaciones=["Calibración ilustrativa: no son cifras de ninguna pesquería.", "Una ecuación autónoma de primer orden nunca oscila.",
                      "El máximo sostenible no es el óptimo económico: falta el costo de pescar y la tasa de descuento (sección XII)."],
        evolucion="El diagrama de Solow (m26) es este mismo, con inversión en lugar de reproducción y depreciación en lugar de pesca. Con dos "
                  "variables hace falta el plano de fase (x19). En tiempo discreto sí puede alternar (x16).",
        graficos=[FuenteGrafica("reproduce", Fuente(2311, "10", 10, "Equilibrio inestable Equilibrio estable"), "El equilibrio estacionario",
                                ejes="biomasa x y crecimiento g(x), como en la obra (lámina sin número de figura)",
                                como="la curva logística g(x), la recta de captura y sus cruces A (inestable) y B (estable)")],
        fuentes=[Fuente(313, "627", 641, "es útil estudiar su diagrama de fase", "diagrama de fase y estado estacionario"),
                 Fuente(9818, "432", 451, "is called a logistic function", "solución logística (11.9.10)"),
                 Fuente(9818, "436", 455, "This is a special case of the Solow", "Solow como ecuación diferencial"),
                 Fuente(9814, "376", 387, "la llamada ecuación fundamental del modelo de crecimiento", "el ejemplo 11.14 de Solow")],
    ),
    escenarios=[
        Escenario("sobrepesca", "la cuota sube a 1,8, por encima del máximo sostenible", {"h": 1.8},
                  "La recta queda por encima de toda la curva: la biomasa cae siempre y el recurso se agota (la recta y₁ de la lámina).",
                  cadena=["↑h", "h > rK/4", "ẋ < 0 para todo x", "agotamiento"],
                  fuente=Fuente(2311, "10", 10, "El equilibrio estacionario g(x) y1 y2")),
        Escenario("bajo_umbral", "se parte de 1,5, por debajo del umbral", {"x0": 1.5},
                  "La misma cuota que un cardumen de 4 soporta acaba con uno de 1,5: la historia importa.",
                  cadena=["x₀ < x inestable", "F(x₀) < 0", "↓x", "agotamiento"],
                  fuente=Fuente(2311, "10", 10, "Equilibrio inestable")),
        Escenario("veda", "se prohíbe pescar (h = 0)", {"h": 0.0},
                  "Es la logística: la biomasa sube hasta la capacidad del mar desde cualquier punto positivo.",
                  cadena=["h = 0", "inestable en 0", "estable en K", "recuperación logística"],
                  fuente=Fuente(9818, "433", 452, "logistic growth up to the level")),
        Escenario("limite", "la cuota es exactamente el máximo sostenible (1,5) y hay 9", {"h": 1.5, "x0": 9.0},
                  "Los dos estados se funden en K/2: se llega desde arriba muy despacio, y cualquier mal año por debajo lo hunde.",
                  cadena=["h = rK/4", "un solo estado, en K/2", "F' = 0", "estable solo por arriba"],
                  fuente=Fuente(2311, "11", 11, "Este es un estado estable de rendimiento máximo sostenible")),
    ],
    verificaciones=[
        Verificacion("sin pesca: la logística de Sydsæter et al.", _v_logistica),
        Verificacion("con cuota: solución cerrada por fracciones simples", _v_cosecha),
        Verificacion("del estable se vuelve, del inestable se huye", _v_estabilidad),
        Verificacion("bifurcación en h = rK/4", _v_bifurcacion),
        Verificacion("Solow: ejemplo 11.14 de De la Hoz y González", _v_solow),
        Verificacion("la figura: la curva logística y los dos cruces con la captura", _v_figura),
    ],
)

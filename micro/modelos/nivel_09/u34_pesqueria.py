"""simuladores/micro/modelos/nivel_09/u34_pesqueria.py — recurso común: la pesquería de Gordon y Schaefer (sección IX).

Apuntes de Xabadia (tema 5): el recurso crece g(x) = γ·x·(1 − x/k) y la captura es y = e·E·x (E: esfuerzo). En estado
estacionario g(x) = y:  x(E) = k·(1 − e·E/γ). Con precio p y costo c por unidad de esfuerzo:
  propiedad privada  E* = ½·[γ/e − c·γ/(p·e²·k)]        (ingreso marginal = costo marginal)
  libre acceso       E0 = γ/e − c·γ/(p·e²·k) = 2·E*     (ingreso total = costo total: la renta se disipa)
Impuestos: por captura, (p − t)·y; por esfuerzo, (c + t'')·E.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _stock(p, E):
    return np.maximum(0.0, p["k"] * (1 - p["e"] * np.asarray(E, float) / p["gam"]))


def _captura(p, E):
    return p["e"] * E * _stock(p, E)


def _E0(p, t=None, tt=None):
    """Esfuerzo de libre acceso con los impuestos dados (los del modelo si no se dicen)."""
    t, tt = p["t"] if t is None else t, p["tt"] if tt is None else tt
    neto = p["p"] - t
    if neto <= 0:
        return 0.0
    return max(0.0, p["gam"] / p["e"] - (p["c"] + tt) * p["gam"] / (neto * p["e"] ** 2 * p["k"]))


def _E_priv(p):
    return _E0(p, 0.0, 0.0) / 2


def _renta(p, E):
    r = float(p["p"] * _captura(p, E) - p["c"] * E)
    return r if abs(r) > 1e-9 else 0.0


def _resultados(p):
    E, Ep = _E0(p), _E_priv(p)
    return {"esfuerzo en libre acceso": E, "esfuerzo de propiedad privada": Ep, "esfuerzo de captura máxima sostenible": p["gam"] / (2 * p["e"]),
            "existencias en libre acceso": float(_stock(p, E)), "captura en libre acceso": float(_captura(p, E)),
            "captura de propiedad privada": float(_captura(p, Ep)), "renta en libre acceso (con lo recaudado)": _renta(p, E),
            "renta de propiedad privada": _renta(p, Ep)}


def _curvas(p):
    Emax = p["gam"] / p["e"]
    x = np.linspace(0, Emax, 300)
    IT = p["p"] * _captura(p, x)
    tope = 1.5 * max(IT)
    E, Ep = _E0(p), _E_priv(p)

    def recta(c):
        fin = min(Emax, tope / c)
        return np.array([0, fin]), np.array([0, c * fin])
    lineas = {"ingreso total $IT = p\\,y$": (x, IT, config.AZUL2), "costo total $CT = c\\,E$": (*recta(p["c"]), config.ROJO)}
    if p["t"] > 1e-12:
        lineas["$IT' = (p-t)\\,y$"] = (x, max(0.0, p["p"] - p["t"]) * _captura(p, x), config.VERDE)
    if p["tt"] > 1e-12:
        lineas["$CT'' = (c+t'')\\,E$"] = (*recta(p["c"] + p["tt"]), config.DORADO)
    return {"lineas": lineas, "puntos": [(Ep, float(p["p"] * _captura(p, Ep)), "$E^*$: propiedad privada")] if Ep > 0 else [],
            "equilibrio": (E, float(p["p"] * _captura(p, E))),
            "anotacion": f"libre acceso: E = {E:.1f}, x = {float(_stock(p, E)):.1f} de {p['k']:.0f}\nrenta: {_renta(p, E):.2f};  con propiedad: {_renta(p, Ep):.2f}"}


def _ecuaciones_calibradas(p):
    E = _E0(p)
    return [f"$x(E) = {p['k']:.0f}\\,\\left(1 - \\frac{{{p['e']:.3f}\\,E}}{{{p['gam']:.2f}}}\\right)$",
            f"$E^* = \\frac{{1}}{{2}}\\left({p['gam'] / p['e']:.1f} - {p['c'] * p['gam'] / (p['p'] * p['e'] ** 2 * p['k']):.1f}\\right) = {_E_priv(p):.2f}$",
            f"$E^0 = {E:.2f}, \\quad x = {float(_stock(p, E)):.2f}, \\quad y = {float(_captura(p, E)):.2f}$"]


_P0 = {"gam": 0.5, "k": 100.0, "e": 0.01, "p": 1.0, "c": 0.2, "t": 0.0, "tt": 0.0}


def _v_estacionario():
    """La dinámica de acceso abierto (dx/dt y dE/dt de los apuntes), integrada con Runge-Kutta, llega a x(E0) y E0."""
    f = lambda v: np.array([0.5 * v[0] * (1 - v[0] / 100) - 0.01 * v[1] * v[0], 2.0 * (0.01 * v[1] * v[0] - 0.2 * v[1])])
    v, h = np.array([60.0, 5.0]), 0.02
    for _ in range(20000):
        k1 = f(v)
        k2 = f(v + h / 2 * k1)
        k3 = f(v + h / 2 * k2)
        v = v + h / 6 * (k1 + 2 * k2 + 2 * k3 + f(v + h * k3))
    return abs(v[0] - _stock(_P0, _E0(_P0))) < 1e-3 and abs(v[1] - _E0(_P0)) < 1e-3, f"tras 400 periodos: x = {v[0]:.3f}, E = {v[1]:.3f} (20 y 40)"


def _v_optimo():
    """E* maximiza la renta (malla) y E0 = 2E* la deja en cero, en 200 pesquerías."""
    rng, peor = np.random.default_rng(15), 0.0
    for _ in range(200):
        p = dict(_P0, gam=rng.uniform(.2, 1), k=rng.uniform(50, 200), e=rng.uniform(.005, .02), p=rng.uniform(.5, 2), c=rng.uniform(.05, .25))
        E = np.linspace(0, p["gam"] / p["e"], 40001)
        r = p["p"] * _captura(p, E) - p["c"] * E
        peor = max(peor, abs(E[r.argmax()] - _E_priv(p)) / E[-1], abs(_renta(p, _E0(p))) / r.max() if r.max() > 0 else 0.0)
    return peor < 1e-4, f"diferencia relativa máxima: {peor:.1e}"


def _v_impuestos():
    """Los dos impuestos que llevan el libre acceso a E*: por esfuerzo, (pek − c)/2; por captura, el que da la misma recta."""
    tt = (_P0["p"] * _P0["e"] * _P0["k"] - _P0["c"]) / 2
    t = _P0["p"] * (1 - _P0["c"] / (_P0["c"] + tt))
    a, b = _E0(_P0, 0.0, tt), _E0(_P0, t, 0.0)
    rec = (tt * a, t * float(_captura(_P0, b)))
    return abs(a - 20) < 1e-9 and abs(b - 20) < 1e-9 and np.allclose(rec, _renta(_P0, 20.0)), f"t'' = {tt:.2f} y t = {t:.4f} dejan E = 20; recaudan {rec[0]:.2f}, toda la renta"


def _v_msy():
    """La captura máxima sostenible es γk/4 con la mitad de k (malla)."""
    E = np.linspace(0, 50, 50001)
    y = _captura(_P0, E)
    return abs(y.max() - 12.5) < 1e-6 and abs(_stock(_P0, E[y.argmax()]) - 50) < 1e-2, f"captura máxima {y.max():.3f} = γk/4 con x = {float(_stock(_P0, E[y.argmax()])):.1f}"


MODELO = Modelo(
    id="u34", nivel=9, nombre="Recursos comunes: la pesquería de Gordon y Schaefer",
    xlabel="Esfuerzo pesquero, $E$", ylabel="Ingresos y costos totales",
    parametros=[
        Parametro("gam", _P0["gam"], 0.2, 1.0, 0.05, "Tasa de crecimiento del recurso (γ)", grupo="recurso", unidad="por periodo",
                  definicion="cuánto crece la población cuando es pequeña"),
        Parametro("k", _P0["k"], 50, 200, 10, "Capacidad de carga (k)", grupo="recurso", unidad="toneladas",
                  definicion="población máxima que el medio sostiene sin pesca"),
        Parametro("e", _P0["e"], 0.005, 0.02, 0.001, "Facilidad de captura (e)", grupo="pesca", unidad="por unidad de esfuerzo",
                  definicion="qué parte de la población captura una unidad de esfuerzo"),
        Parametro("p", _P0["p"], 0.5, 2.5, 0.1, "Precio del pescado (p)", grupo="pesca", unidad="S/ por tonelada",
                  definicion="lo que se recibe por cada tonelada"),
        Parametro("c", _P0["c"], 0.05, 1.0, 0.05, "Costo del esfuerzo (c)", grupo="pesca", unidad="S/ por unidad de esfuerzo",
                  definicion="lo que cuesta una unidad de esfuerzo"),
        Parametro("t", _P0["t"], 0, 1.5, 0.05, "Impuesto sobre la captura (t)", grupo="política", unidad="S/ por tonelada",
                  definicion="lo que se paga por cada tonelada capturada"),
        Parametro("tt", _P0["tt"], 0, 1.0, 0.05, "Impuesto sobre el esfuerzo (t'')", grupo="política", unidad="S/ por unidad de esfuerzo",
                  definicion="lo que se paga por cada unidad de esfuerzo"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si cualquiera puede pescar, ¿por qué acaban pescando demasiados barcos y sin ganar nada?",
        contexto="Gordon (1954) explicó por qué un recurso de todos se sobreexplota: cada quien entra mientras gana algo, aunque con ello deje menos "
                 "pescado a los demás. Schaefer aportó la biología: cuánto pescado repone la población según su tamaño.",
        autores="Gordon (1954) y Schaefer (1954); exposición de los apuntes de Xabadia.",
        supuestos=["La población crece de forma logística y se mira su estado estacionario.",
                   "La captura es proporcional al esfuerzo y a la población.",
                   "El precio y el costo del esfuerzo son constantes.",
                   "En libre acceso se entra mientras el barco gana y se sale si pierde."],
        variables=[("E, x, y", "esfuerzo, existencias y captura — endógenas"), ("γ, k, e", "biología y técnica — exógenas"),
                   ("p, c, t, t''", "precio, costo e impuestos — exógenos")],
        ecuaciones=[Ecuacion("g(x) = \\gamma\\, x\\left(1 - \\frac{x}{k}\\right)", "crecimiento del recurso",
                             "máximo con la mitad de la capacidad de carga",
                             Fuente(2311, "6", 6, "El modelo de crecimiento logístico de una población"), "s. n.", relacion="literal"),
                    Ecuacion("y = e\\,E\\,x", "captura",
                             "más esfuerzo o más peces, más captura",
                             Fuente(2311, "15", 15, "facilidad para capturar peces e>0"), "s. n.", relacion="literal"),
                    Ecuacion("x(E) = k\\left(1 - \\frac{e\\,E}{\\gamma}\\right)", "existencias sostenibles",
                             "donde la captura es justo lo que el recurso repone",
                             Fuente(2311, "15", 15, "c=coste de una unidad de esfuerzo"), "s. n.", relacion="literal"),
                    Ecuacion("E^* = \\frac{1}{2}\\left(\\frac{\\gamma}{e} - \\frac{c\\,\\gamma}{p\\,e^2\\,k}\\right)", "propiedad privada",
                             "el esfuerzo que hace máxima la renta",
                             Fuente(2311, "17", 17, "Ingresos marginales=costes marginales"), "s. n.", relacion="literal"),
                    Ecuacion("E^0 = \\frac{\\gamma}{e} - \\frac{c\\,\\gamma}{p\\,e^2\\,k} = 2E^*", "libre acceso",
                             "se entra hasta que no queda renta",
                             Fuente(2311, "20", 20, "el esfuerzo pesquero bajo libre acceso es el doble"), "s. n.", relacion="literal"),
                    Ecuacion("E^0 = \\frac{\\gamma}{e} - \\frac{(c + t'')\\,\\gamma}{(p-t)\\,e^2\\,k}", "libre acceso con impuestos",
                             "el impuesto sube el costo o baja el ingreso que ve cada barco",
                             Fuente(2311, "20", 20, "Ingresos totales=costes totales"), "s. n.", relacion="algebra",
                             pasos="se escribe IT' = (p − t)·y (p. 31) y CT'' = (c + t'')·E (p. 32) en ingresos totales = costos totales y se despeja E como en la p. 20")],
        derivacion=["\\gamma\\,x\\left(1-\\frac{x}{k}\\right) = e\\,E\\,x \\;\\Rightarrow\\; x(E) = k\\left(1 - \\frac{e\\,E}{\\gamma}\\right)",
                    "\\pi = p\\,e\\,E\\,k\\left(1 - \\frac{e\\,E}{\\gamma}\\right) - c\\,E",
                    "\\frac{d\\pi}{dE} = p\\,e\\,k - \\frac{2\\,p\\,e^2 E\\,k}{\\gamma} - c = 0 \\;\\Rightarrow\\; E^*",
                    "\\pi = 0 \\;\\Rightarrow\\; E^0 = 2E^*"],
        intuicion="Quien entra a pescar cuenta lo que gana él y no que deja menos peces para todos. Mientras la renta sea positiva entran más "
                  "barcos, hasta que el ingreso apenas paga el costo: el esfuerzo es el doble del que convendría y la renta se pierde.",
        equilibrio="El libre acceso está donde el ingreso total corta al costo total; la propiedad privada, donde las pendientes de las dos son iguales.",
        limitaciones=["Estado estacionario: el camino hacia él y la paciencia del dueño (el descuento) no entran.",
                      "Precio constante: la captura de esta pesquería no mueve el mercado.",
                      "Una sola especie, sin umbral de extinción.",
                      "La calibración es ilustrativa (los apuntes no dan cifras); que E⁰ = 2E* no depende de ella."],
        evolucion="Es la externalidad (u32) de quien usa lo que es de todos; el recurso que no se repone es el de Hotelling (u46).",
        fuentes=[Fuente(2311, "21", 21, "La entrada continúa hasta que se disipen todas las rentas", "disipación de la renta"),
                 Fuente(2009, "14", 32, "mo en el tiempo fueron formuladas inicialmente por Gordon (1954)", "el origen en Gordon")],
        graficos=[FuenteGrafica("reproduce", Fuente(2311, "19", 19, "La captura óptima bajo libre acceso", "el panel de ingresos y costos totales"),
                                "La captura óptima bajo libre acceso", "esfuerzo E en el horizontal; ingresos y costos totales en el vertical",
                                "la curva IT = p·y y la recta CT = c·E, con E* y E0; con impuestos, IT' o CT'' de las páginas 31 y 32")],
    ),
    escenarios=[
        Escenario("impuesto_esfuerzo", "un impuesto de 0,40 por unidad de esfuerzo", {"tt": 0.4},
                  "La recta de costo se empina hasta cortar al ingreso justo en E*: salen barcos, se recuperan los peces y el Estado recauda toda la renta.",
                  cadena=["↑ costo del esfuerzo", "salen barcos", "↓E hasta E*", "↑ existencias", "la renta se recauda"],
                  fuente=Fuente(2311, "32", 32, "Impuesto sobre el esfuerzo pesquero")),
        Escenario("impuesto_captura", "un impuesto de dos tercios del precio por tonelada", {"t": 2 / 3},
                  "La curva de ingreso que ven los barcos baja y corta al costo en E*: el mismo resultado que gravando el esfuerzo.",
                  cadena=["↓ ingreso por tonelada", "salen barcos", "↓E hasta E*", "↑ existencias"],
                  fuente=Fuente(2311, "31", 31, "Impuesto sobre la captura")),
        Escenario("precio", "se duplica el precio del pescado", {"p": 2.0},
                  "Pescar da más y entran barcos, pero el recurso ya estaba agotándose: con más esfuerzo se captura menos. La oferta de libre acceso se "
                  "dobla hacia atrás.",
                  cadena=["↑p", "entran barcos", "↑E", "↓ existencias", "↓ captura"],
                  fuente=Fuente(2311, "22", 22, "La derivación de la oferta: libre acceso")),
    ],
    verificaciones=[
        Verificacion("la dinámica de acceso abierto llega a E0 (Runge-Kutta)", _v_estacionario),
        Verificacion("E* maximiza la renta y E0 la disipa (200 pesquerías)", _v_optimo),
        Verificacion("los dos impuestos que llevan a E*", _v_impuestos),
        Verificacion("captura máxima sostenible", _v_msy),
    ],
)

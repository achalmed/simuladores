"""simuladores/mate/modelos/nivel_09/x28_opciones.py — opción de compra: árbol binomial, Black-Scholes y griegas (sección IX).

Cuánto vale el derecho a comprar una acción en E dentro de T años:
  Black-Scholes   C = S·N(d₁) − E·e^(−R_f·T)·N(d₂)                              (4.11) de Kolb y Overdahl
  binomial        u = e^(σ√(T/n)), d = e^(−σ√(T/n)), p = (R − d)/(u − d)        Forner, tema 7
  delta           la pendiente de la curva del precio en S                       Neftci, figura 8-3
Reúne valor intrínseco, valor del tiempo, paridad put-call y las cinco griegas.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_ERF = np.frompyfunc(math.erf, 1, 1)


def _N(x):
    """Distribución normal acumulada."""
    return 0.5 * (1 + np.asarray(_ERF(np.asarray(x, float) / math.sqrt(2)), float))


def _n(x):
    return np.exp(-np.asarray(x, float) ** 2 / 2) / math.sqrt(2 * math.pi)


def _d(p, S):
    d1 = (np.log(np.asarray(S, float) / p["E"]) + (p["r"] + p["sigma"] ** 2 / 2) * p["T"]) / (p["sigma"] * math.sqrt(p["T"]))
    return d1, d1 - p["sigma"] * math.sqrt(p["T"])


def _call(p, S):
    d1, d2 = _d(p, S)
    return np.asarray(S, float) * _N(d1) - p["E"] * math.exp(-p["r"] * p["T"]) * _N(d2)


def _binomial(p, S, n=None):
    """Precio de la opción de compra europea con un árbol de n pasos, para cada S."""
    n = int(round(p["n"])) if n is None else n
    S = np.atleast_1d(np.asarray(S, float))
    h = p["T"] / n
    u, R = math.exp(p["sigma"] * math.sqrt(h)), math.exp(p["r"] * h)
    d = 1 / u
    q = (R - d) / (u - d)
    j = np.arange(n + 1)
    v = np.maximum(S[:, None] * u ** j * d ** (n - j) - p["E"], 0.0)
    for _ in range(n):
        v = (q * v[:, 1:] + (1 - q) * v[:, :-1]) / R
    return v[:, 0]


def _griegas(p):
    """(delta, gamma, vega, theta, rho) de la opción de compra."""
    d1, d2 = _d(p, p["S"])
    rT, f, S = math.exp(-p["r"] * p["T"]), float(_n(d1)), p["S"]
    return (float(_N(d1)), f / (S * p["sigma"] * math.sqrt(p["T"])), S * math.sqrt(p["T"]) * f,
            -S * f * p["sigma"] / (2 * math.sqrt(p["T"])) - p["r"] * p["E"] * rT * float(_N(d2)), p["E"] * p["T"] * rT * float(_N(d2)))


def _resultados(p):
    c, g = float(_call(p, p["S"])), _griegas(p)
    vi = max(p["S"] - p["E"], 0.0)
    return {"precio de la opción de compra": c, "precio binomial con n pasos": float(_binomial(p, p["S"])[0]), "valor intrínseco": vi,
            "valor del tiempo de vida": c - vi, "precio de la opción de venta": c - p["S"] + p["E"] * math.exp(-p["r"] * p["T"]),
            "delta": g[0], "gamma": g[1], "vega": g[2], "theta (por año)": g[3]}


def _curvas(p):
    S = np.linspace(50, 150, 151)
    c, delta = float(_call(p, p["S"])), _griegas(p)[0]
    t = np.linspace(p["S"] - 15, p["S"] + 15, 2)

    R = _resultados(p)
    return {"lineas": {"pago en la expiración": (S, np.maximum(S - p["E"], 0), config.GRIS),
                       "valor de la call (Black-Scholes)": (S, _call(p, S), config.AZUL2),
                       f"binomial, {int(round(p['n']))} pasos": (S, _binomial(p, S), config.VERDE),
                       "tangente (delta)": (t, c + delta * (t - p["S"]), config.ROJO)},
            "equilibrio": (p["S"], c),
            "anotacion": (f"$C = {c:.2f}$, binomial {R['precio binomial con n pasos']:.2f}\n"
                          f"delta {delta:.3f}, gamma {R['gamma']:.4f}, vega {R['vega']:.1f}\n"
                          f"valor intrínseco {R['valor intrínseco']:.2f}, del tiempo {R['valor del tiempo de vida']:.2f}")}


def _ecuaciones_calibradas(p):
    d1, d2 = (float(v) for v in _d(p, p["S"]))
    n = int(round(p["n"]))
    h = p["T"] / n
    u, R = math.exp(p["sigma"] * math.sqrt(h)), math.exp(p["r"] * h)
    return [f"$d_1 = {d1:.4f}, \\quad d_2 = d_1 - {p['sigma']:.2f}\\sqrt{{{p['T']:.2f}}} = {d2:.4f}$",
            f"$C = {p['S']:.0f} \\cdot {float(_N(d1)):.4f} - {p['E']:.0f} \\cdot {math.exp(-p['r'] * p['T']):.4f} \\cdot {float(_N(d2)):.4f} = {float(_call(p, p['S'])):.2f}$",
            f"$u = {u:.4f}, \\quad d = {1 / u:.4f}, \\quad R = {R:.4f}, \\quad p = {(R - 1 / u) / (u - 1 / u):.4f}$"]


_P0 = {"S": 100.0, "E": 100.0, "T": 1.0, "r": 0.12, "sigma": 0.10, "n": 4.0}


def _v_kolb():
    """Ejemplo del capítulo 4 y tabla 5.2: C = 11,84; N(d₁) = 0,8944, N(d₂) = 0,8749; vega, theta, rho y gamma."""
    d1, d2 = _d(_P0, 100.0)
    g = _griegas(_P0)
    ok = abs(float(_call(_P0, 100.0)) - 11.84) < 5e-3 and abs(float(d1) - 1.25) < 1e-12 and abs(float(_N(d2)) - 0.8749) < 6e-5 \
        and np.allclose(g, [0.8944, 0.0183, 18.2649, -10.2251, 77.5992], atol=6e-5)
    return ok, f"C = {float(_call(_P0, 100.0)):.4f}; griegas " + ", ".join(f"{v:.4f}" for v in g)


def _v_griegas():
    """Cada griega coincide con la derivada numérica del precio (diferencias centrales) en tres casos."""
    peor = 0.0
    for q in ({}, {"S": 80.0, "sigma": 0.4}, {"S": 120.0, "T": 0.25, "r": 0.02, "sigma": 0.25}):
        p = dict(_P0, **q)
        f = lambda k, h: float(_call(dict(p, **({} if k == "S" else {k: p[k] + h})), p["S"] + (h if k == "S" else 0)))      # noqa: E731
        der = lambda k, h: (f(k, h) - f(k, -h)) / (2 * h)                                              # noqa: E731
        g = _griegas(p)
        num = (der("S", 1e-3), (f("S", 1e-2) - 2 * f("S", 0) + f("S", -1e-2)) / 1e-4, der("sigma", 1e-5), -der("T", 1e-5), der("r", 1e-5))
        peor = max(peor, max(abs(a - b) / (1 + abs(a)) for a, b in zip(g, num)))
    return peor < 1e-4, f"diferencia relativa máxima {peor:.1e}"


def _v_convergencia():
    """El árbol converge a Black-Scholes: con 10, 100 y 1000 pasos el error cae cerca de diez veces por tramo."""
    p = dict(_P0, sigma=0.3, r=0.05)
    c = float(_call(p, 100.0))
    e = [abs(float(_binomial(p, 100.0, n)[0]) - c) for n in (10, 100, 1000)]
    return e[0] > 5 * e[1] > 25 * e[2] and e[2] < 5e-3, "errores " + ", ".join(f"{x:.4f}" for x in e)


def _v_replica():
    """El ejemplo de Neftci, (75) a (78): 140Δ + 1,1B = 47,40 y 80Δ + 1,1B = 0 dan Δ = 0,79 y B = −57,5. Y el árbol del laboratorio, con
    uno y con dos pasos, cuesta lo que la cartera réplica que se obtiene resolviendo esas dos ecuaciones en cada nodo."""
    D, B = np.linalg.solve([[140.0, 1.1], [80.0, 1.1]], [47.40, 0.0])
    peor = 0.0
    for q in ({}, {"sigma": 0.3, "E": 90.0, "r": 0.05}):
        p = dict(_P0, **q)
        for n in (1, 2):
            u, R = math.exp(p["sigma"] * math.sqrt(p["T"] / n)), math.exp(p["r"] * p["T"] / n)
            v = [max(p["S"] * u ** (2 * j - n) - p["E"], 0.0) for j in range(n + 1)]
            for m in range(n, 0, -1):
                s = [p["S"] * u ** (2 * j - m) for j in range(m + 1)]
                car = [np.linalg.solve([[s[j + 1], R], [s[j], R]], [v[j + 1], v[j]]) for j in range(m)]
                v = [c[0] * p["S"] * u ** (2 * j - m + 1) + c[1] for j, c in enumerate(car)]
            peor = max(peor, abs(v[0] - float(_binomial(p, p["S"], n)[0])))
    return abs(D - 0.79) < 5e-3 and abs(B + 57.5) < 0.06 and peor < 1e-10, \
        f"Δ = {D:.2f}, B = {B:.1f}; diferencia máxima entre la réplica y el árbol {peor:.0e}"


def _v_limites():
    """La opción vale al menos S − E·e^(−rT) y cero, y a lo más S; crece con la volatilidad y con el plazo (4.9 de Kolb y Overdahl)."""
    S = np.linspace(50, 150, 101)
    c = _call(_P0, S)
    ok = np.all(c >= np.maximum(S - 100 * math.exp(-0.12), 0) - 1e-9) and np.all(c <= S) and np.all(np.diff(c, 2) > -1e-9)
    m = all(float(_call(dict(_P0, **{k: v + 0.1}), 100.0)) > float(_call(dict(_P0, **{k: v}), 100.0)) for k in ("sigma", "T") for v in (0.2, 0.4, 0.8))
    return bool(ok) and m, "límites, convexidad y monotonía en σ y T"


MODELO = Modelo(
    id="x28", nivel=9, nombre="Opción de compra: árbol binomial, Black-Scholes y griegas",
    xlabel="Precio de la acción ($S$)", ylabel="Valor de la opción de compra ($C$)",
    parametros=[
        Parametro("S", _P0["S"], 60, 140, 1, "Precio de la acción S", grupo="contrato", unidad="u.m.",
                  definicion="a cuánto se negocia hoy la acción"),
        Parametro("E", _P0["E"], 80, 120, 1, "Precio de ejercicio E", grupo="contrato", unidad="u.m.",
                  definicion="a cuánto da derecho a comprar la opción"),
        Parametro("T", _P0["T"], 0.1, 1, 0.05, "Plazo T", grupo="contrato", unidad="años",
                  definicion="tiempo que falta para que la opción expire"),
        Parametro("sigma", _P0["sigma"], 0.1, 0.6, 0.01, "Volatilidad σ", grupo="mercado", unidad="por año",
                  definicion="desviación anual del rendimiento de la acción"),
        Parametro("r", _P0["r"], 0, 0.15, 0.01, "Tasa libre de riesgo R_f", grupo="mercado", unidad="por año",
                  definicion="tasa continua sin riesgo"),
        Parametro("n", _P0["n"], 3, 60, 1, "Pasos del árbol n", grupo="método", unidad="pasos",
                  definicion="en cuántos saltos hacia arriba o hacia abajo se divide el plazo"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si hoy no conviene ejercer la opción, ¿por qué vale algo, y por qué vale más cuanto más incierta es la acción?",
        contexto="Fischer Black y Myron Scholes hallaron el precio de una opción sin preguntar a dónde irá la acción: basta que se pueda "
                 "imitar con acciones y deuda. El árbol binomial cuenta la misma historia con saltos, paso a paso.",
        autores="Black y Scholes, la fórmula; el ejemplo es de Kolb y Overdahl, la figura de Neftci y el árbol de Forner.",
        supuestos=["Opción europea sobre una acción que no paga dividendos.", "Volatilidad y tasa de interés constantes.",
                   "Se puede comprar y vender sin costos y prestar a la tasa libre de riesgo.", "El precio sigue un recorrido aleatorio continuo."],
        variables=[("C", "valor de la opción de compra — endógena"), ("S, E, T", "acción, ejercicio y plazo"), ("σ, R_f", "volatilidad y tasa — exógenas")],
        ecuaciones=[
            Ecuacion(r"C = S\,N(d_1) - E\,e^{-R_f T}\,N(d_2)", "Black-Scholes", "lo que se espera recibir en acciones menos lo que se espera pagar, descontado",
                     Fuente(707, "118", 131, "The formula for the Black-Scholes OPM is given by"), "(4.11)", relacion="literal"),
            Ecuacion(r"d_1 = \frac{\ln(S/E) + [R_f + \frac{1}{2}\sigma^2]\,T}{\sigma\sqrt{T}}, \quad d_2 = d_1 - \sigma\sqrt{T}", "d₁ y d₂",
                     "cuán lejos está la acción del precio de ejercicio, en desviaciones", Fuente(707, "118", 131, "cumulative normal probability values of"), "s. n.",
                     relacion="literal"),
            Ecuacion(r"p = \frac{R - d}{u - d}", "probabilidad neutral al riesgo", "la que hace que la acción rinda lo mismo que el activo sin riesgo",
                     Fuente(4428, "4", 4, "Probabilidad neutral al riesgo"), "s. n.", relacion="literal"),
            Ecuacion(r"C = \frac{p\,C_u + (1-p)\,C_d}{R}", "un nodo del árbol", "valor esperado descontado de los dos nodos siguientes",
                     Fuente(4428, "6", 6, "El esquema del árbol de decisión de la opción es el mismo"), "s. n.", relacion="algebra",
                     pasos="la obra la escribe para la opción de venta, Put = [p·Put_u + (1 − p)·Put_d]/R; el mismo nodo con los pagos máx(0; P − K) da la de compra",
                     notacion="P → S; K → E"),
            Ecuacion(r"u = e^{\sigma\sqrt{(T-t)/n}}, \quad d = \frac{1}{u}, \quad R = e^{R_f (T-t)/n}", "paso a Black-Scholes",
                     "con estos saltos, el árbol converge a la fórmula", Fuente(4428, "9", 9, "El modelo Binomial converge a"), "s. n.", relacion="literal",
                     notacion="r_c → R_f; el plazo T − t de la lámina es aquí T"),
            Ecuacion(r"S - C + P = E\,e^{-R_f T}", "paridad put-call", "acción más venta menos compra es un bono sin riesgo",
                     Fuente(707, "123", 136, "relationship to calculate P"), "(4.13)", relacion="algebra",
                     pasos="la obra descuenta con (1 + R_f)^T; con la tasa continua de (4.11) el valor presente de E es E·e^{−R_f·T}"),
            Ecuacion(r"\Delta = N(d_1)", "delta", "cuánto cambia la opción si la acción sube 1; la pendiente de la curva",
                     Fuente(707, "141", 154, "For calls, delta is equal to"), "s. n.", relacion="literal")],
        derivacion=[r"\Delta\,u S + R\,B = C_u, \quad \Delta\,d S + R\,B = C_d \Rightarrow \Delta = \frac{C_u - C_d}{S(u - d)}",
                    r"\Delta\,S + B = \frac{p\,C_u + (1-p)\,C_d}{R}, \quad p = \frac{R-d}{u-d}",
                    r"\Gamma = \frac{\partial \Delta}{\partial S} = \frac{n(d_1)}{S\,\sigma\sqrt{T}}, \quad \mathrm{vega} = \frac{\partial C}{\partial \sigma} = S\sqrt{T}\,n(d_1)",
                    r"\mathrm{theta} = -\frac{\partial C}{\partial T} = -\frac{S\,n(d_1)\,\sigma}{2\sqrt{T}} - R_f E\,e^{-R_f T} N(d_2), \quad \mathrm{rho} = E\,T\,e^{-R_f T} N(d_2)"],
        intuicion="Quien tiene la opción gana si la acción sube y no pierde más si baja: es un seguro, y un seguro vale más cuanto mayor es el "
                  "peligro. La curva del precio queda por encima del pago; esa distancia es el valor del tiempo, y es mayor cuando la "
                  "acción está justo en el precio de ejercicio.",
        equilibrio="El precio es el costo de imitar la opción con acciones y deuda; con otro precio habría ganancia sin riesgo.",
        limitaciones=["La volatilidad no es constante ni se observa: hay que estimarla.", "No vale para opciones que se ejercen antes de expirar ni con dividendos.",
                      "El ejemplo (σ = 10 %, interés de 12 %) es el de la obra; con esa tasa la delta en el dinero está lejos de 0,5.",
                      "La curva converge al pago cuando el plazo se acaba."],
        evolucion="La cartera réplica es un sistema de dos ecuaciones (x08); la delta, una derivada (x01); la gamma, la convexidad que x15 mide en los bonos. "
                  "Simular la acción en vez de ramificarla es Monte Carlo (x25).",
        fuentes=[Fuente(1993, "187", 203, "se necesita solicitar en préstamo 57.5 dólares y posteriormente comprar", "la cartera réplica"),
                 Fuente(707, "143", 156, "The sensitivity measures for our call option from Chapter 4", "las griegas del ejemplo"),
                 Fuente(1993, "201", 217, "del precio de la opción y el pago en la expiración se conoce como", "valor intrínseco y valor del tiempo"),
                 Fuente(707, "116", 129, "riskier the stock, the more the option will be worth", "la opción como seguro")],
        graficos=[FuenteGrafica("reproduce", Fuente(1993, "200", 216, "diagrama típico de precios de una call vainilla europea"), "FIGURA 8-3",
                                ejes="precio de la acción S en el horizontal y valor de la call en el vertical",
                                como="el pago en la expiración, la curva del valor y su tangente en el punto; se añade la curva del árbol binomial")],
    ),
    escenarios=[
        Escenario("fuera", "la acción cae a 70 y su volatilidad es 0,2: la opción queda muy fuera del dinero", {"S": 70.0, "sigma": 0.2},
                  "La curva es casi horizontal: la delta se acerca a cero y el valor, casi nulo, es todo valor del tiempo.",
                  cadena=["S muy por debajo de E", "poca probabilidad de ejercer", "delta cerca de 0", "valor intrínseco 0"],
                  fuente=Fuente(1993, "201", 217, "profundamente fuera del dinero")),
        Escenario("dentro", "la acción sube a 130: la opción queda muy dentro del dinero", {"S": 130.0},
                  "La opción se mueve uno a uno con la acción: la delta es casi 1 y la gamma, casi nula.",
                  cadena=["S muy por encima de E", "se ejercerá casi seguro", "delta cerca de 1", "gamma cerca de 0"],
                  fuente=Fuente(1993, "201", 217, "Ahora considere el caso representado por el punto B")),
        Escenario("volatil", "la acción es tres veces más volátil (σ = 0,3)", {"sigma": 0.3},
                  "Las subidas grandes se cobran y las bajadas grandes no cuestan más: la opción vale más.",
                  cadena=["↑σ", "↑ peligro de bajadas y subidas", "el seguro vale más", "↑C"],
                  fuente=Fuente(707, "115", 128, "a call option on a riskier good will be worth at least as")),
        Escenario("poco_plazo", "falta poco para expirar (T = 0,1)", {"T": 0.1},
                  "El valor del tiempo se gasta: la curva se pega a la línea del pago.",
                  cadena=["↓T", "menos tiempo para moverse", "theta negativa", "↓ valor del tiempo", "C → pago"],
                  fuente=Fuente(707, "142", 155, "Option values decline at an accelerating rate as they approach expiration")),
    ],
    verificaciones=[
        Verificacion("el ejemplo y las griegas de Kolb y Overdahl", _v_kolb),
        Verificacion("griegas = derivadas numéricas del precio", _v_griegas),
        Verificacion("el árbol binomial converge a Black-Scholes", _v_convergencia),
        Verificacion("cartera réplica: el ejemplo de Neftci y el árbol nodo a nodo", _v_replica),
        Verificacion("límites, convexidad y monotonía", _v_limites),
    ],
)

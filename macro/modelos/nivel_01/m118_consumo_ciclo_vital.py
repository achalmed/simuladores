"""simuladores/macro/modelos/nivel_01/m118_consumo_ciclo_vital.py — ciclo vital y renta permanente (nivel 1).

El consumidor de Mankiw (§16.3 y 16.4): le quedan T años, trabajará R de ellos ganando Y al año, tiene W y quiere un consumo parejo.
  ciclo vital          C = (W + R·Y)/T = (1/T)·W + (R/T)·Y
  riqueza              acumula Y − C mientras trabaja y gasta C después
  renta permanente     un ingreso extra de D años sube el consumo en (extra)·D/T cada año: poco si es pasajero, mucho si dura
El tipo de interés es cero, como en la obra. El ingreso extra es el de su ejemplo: 10 mil al año.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_EXTRA = 10.0                                         # miles: el premio y la subida del ejemplo de la obra (10.000)


def _planes(p):
    """(años T, años de trabajo R ≤ T, años con ingreso extra D ≤ R)."""
    T = int(round(p["T"]))
    R = min(int(round(p["R"])), T)
    return T, R, min(int(round(p["D"])), R)


def _consumo(p):
    T, R, D = _planes(p)
    return (p["W"] + R * p["Y"] + D * _EXTRA) / T


def _sendas(p):
    """(años 0…T, renta de cada año, riqueza al comenzar cada año y al final)."""
    T, R, D = _planes(p)
    y = np.where(np.arange(T) < R, p["Y"], 0.0) + np.where(np.arange(T) < D, _EXTRA, 0.0)
    return np.arange(T + 1), y, np.concatenate([[p["W"]], p["W"] + np.cumsum(y - _consumo(p))])


def _resultados(p):
    T, R, D = _planes(p)
    c, (_t, y, w) = _consumo(p), _sendas(p)
    c0 = (p["W"] + R * p["Y"]) / T
    return {"consumo de cada año C (miles)": c, "propensión a consumir la riqueza 1/T": 1 / T, "propensión a consumir la renta R/T": R / T,
            "ahorro del primer año (miles)": float(y[0] - c), "riqueza al jubilarse (miles)": float(w[R]),
            "gasto de la riqueza por año de jubilado (miles)": float(c if R < T else 0.0),
            "propensión media al consumo, primer año": float(c / y[0]), "consumo que añade el ingreso extra (miles al año)": c - c0,
            "parte del extra del primer año que se consume": (c - c0) / _EXTRA if D else 0.0}


def _curvas(p):
    T, R, D = _planes(p)
    t, y, w = _sendas(p)
    c = _consumo(p)
    escal = lambda v: (np.repeat(np.arange(T + 1), 2)[1:-1].astype(float), np.repeat(v, 2))            # noqa: E731
    R_ = _resultados(p)
    return {"lineas": {"renta": (*escal(y), config.VERDE), "consumo": (np.array([0.0, T]), np.array([c, c]), config.AZUL2),
                       "riqueza, dividida entre 10": (t.astype(float), w / 10, config.ROJO)},
            "puntos": [(float(R), float(w[R]) / 10, "jubilación")] if R < T else [],
            "anotacion": (f"$C = ({p['W']:.0f} + {R} \\cdot {p['Y']:.0f}" + (f" + {D} \\cdot {_EXTRA:.0f}" if D else "") + f")/{T} = {c:.2f}$ mil\n"
                          f"riqueza al jubilarse: {R_['riqueza al jubilarse (miles)']:.0f} mil")}


def _ecuaciones_calibradas(p):
    T, R, D = _planes(p)
    c = _consumo(p)
    return [f"$C = \\frac{{1}}{{{T}}}\\,W + \\frac{{{R}}}{{{T}}}\\,Y = {1 / T:.3f}\\,W + {R / T:.3f}\\,Y = {(p['W'] + R * p['Y']) / T:.2f}$",
            f"$\\Delta C = {_EXTRA:.0f} \\cdot {D}/{T} = {_EXTRA * D / T:.2f}$ mil al año",
            f"$C/Y = \\frac{{1}}{{{T}}}\\,\\frac{{{p['W']:.0f}}}{{{p['Y']:.0f}}} + {R / T:.2f} = {(p['W'] + R * p['Y']) / T / p['Y']:.3f}$"]


_P0 = {"T": 50.0, "R": 30.0, "Y": 40.0, "W": 0.0, "D": 0.0}


def _v_mankiw():
    """El ejemplo de la página 656: T = 50, R = 30 → C = 0,02W + 0,6Y; un euro más de renta o de riqueza."""
    f = lambda **q: _resultados(dict(_P0, **q))["consumo de cada año C (miles)"]                       # noqa: E731
    a, b = f(W=1.0) - f(), f(Y=41.0) - f()
    return abs(a - 0.02) < 1e-12 and abs(b - 0.6) < 1e-12 and abs(f() - 24) < 1e-12, f"0,02 = {a:.2f} y 0,6 = {b:.2f}; con Y = 40, C = {f():.0f}"


def _v_loteria():
    """Página 661: con cincuenta años de vida, un premio de 10.000 sube el consumo 200 al año; y si la renta sube para siempre, T/T·10.000."""
    a = _resultados(dict(_P0, D=1.0))["consumo que añade el ingreso extra (miles al año)"]
    b = _resultados(dict(_P0, R=50.0, D=50.0))["consumo que añade el ingreso extra (miles al año)"]
    return abs(a - 0.2) < 1e-12 and abs(b - 10) < 1e-12, f"premio: {1000 * a:.0f} al año; subida de por vida: {1000 * b:.0f} al año"


def _v_presupuesto():
    """La riqueza acaba en cero, nunca es negativa si se empieza con W ≥ 0 y se suma como ahorro menos desahorro (300 casos al azar)."""
    rng, peor, menor = np.random.default_rng(2), 0.0, 0.0
    for _ in range(300):
        T = rng.integers(30, 71)
        p = {"T": float(T), "R": float(rng.integers(10, T)), "Y": rng.uniform(10, 80), "W": rng.uniform(0, 500), "D": float(rng.integers(0, 10))}
        w = _sendas(p)[2]
        peor, menor = max(peor, abs(w[-1])), min(menor, w.min())
    return peor < 1e-9 and menor > -1e-9, f"riqueza final máxima {peor:.0e}; mínima en vida {menor:.0e}"


def _v_parejo():
    """(3.19): el consumo parejo que agota justo los recursos, buscado por bisección sobre la riqueza final simulada año a año, es C."""
    peor = 0.0
    for q in ({}, {"D": 1.0}, {"D": 30.0, "W": 120.0}, {"T": 62.0, "R": 25.0, "Y": 33.0, "D": 4.0}):
        p = dict(_P0, **q)
        lo, hi = 0.0, 200.0
        for _ in range(60):
            c, w = (lo + hi) / 2, p["W"]
            for t in range(int(p["T"])):
                w += (p["Y"] if t < p["R"] else 0.0) + (10.0 if t < p["D"] else 0.0) - c
            lo, hi = (c, hi) if w > 0 else (lo, c)
        peor = max(peor, abs(lo - _consumo(p)))
    return peor < 1e-10, f"cuatro vidas, diferencia máxima {peor:.0e}"


def _v_enigma():
    """Enigma del consumo: con W fija, C/Y baja al subir Y; si W y Y crecen a la par, C/Y no cambia."""
    f = lambda Y, W: _resultados(dict(_P0, Y=Y, W=W))["propensión media al consumo, primer año"]       # noqa: E731
    corto = [f(y, 400.0) for y in (20.0, 40.0, 80.0)]
    largo = [f(y, 10 * y) for y in (20.0, 40.0, 80.0)]
    return corto[0] > corto[1] > corto[2] and np.ptp(largo) < 1e-12, f"corto plazo {corto[0]:.2f}, {corto[1]:.2f}, {corto[2]:.2f}; largo plazo {largo[0]:.2f}"


MODELO = Modelo(
    id="m118", nivel=1, nombre="Consumo: ciclo vital y renta permanente",
    xlabel="Años desde hoy", ylabel="Miles por año (riqueza: decenas de miles)",
    parametros=[
        Parametro("Y", _P0["Y"], 10, 80, 1, "Renta anual del trabajo Y", grupo="renta", unidad="miles",
                  definicion="lo que se gana cada año mientras se trabaja"),
        Parametro("W", _P0["W"], 0, 500, 10, "Riqueza inicial W", grupo="renta", unidad="miles",
                  definicion="lo que ya se tiene al empezar"),
        Parametro("D", _P0["D"], 0, 30, 1, "Años con 10 mil extra D", grupo="renta", unidad="años",
                  definicion="cuántos años seguidos, desde el primero, se ganan 10 mil de más: 1 es un premio, 30 una subida hasta jubilarse"),
        Parametro("R", _P0["R"], 10, 50, 1, "Años de trabajo R", grupo="vida", unidad="años",
                  definicion="cuántos años faltan para jubilarse"),
        Parametro("T", _P0["T"], 30, 70, 1, "Años de vida T", grupo="vida", unidad="años",
                  definicion="cuántos años espera vivir"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si alguien gana 10 mil en la lotería y otro consigue un aumento de 10 mil, ¿consumirán lo mismo este año?",
        contexto="La función de consumo de Keynes acertaba año a año y fallaba a lo largo de las décadas. Modigliani y Friedman dieron la misma "
                 "respuesta: la gente no mira la renta de hoy, sino la de toda su vida, y ahorra para que su consumo no salte.",
        autores="Modigliani, con Ando y Brumberg (años cincuenta); Friedman (1957). La exposición es de Mankiw.",
        supuestos=["Se quiere un consumo parejo toda la vida y no se deja herencia.", "El tipo de interés es cero.",
                   "Se sabe cuánto se vivirá y cuánto se ganará, y se puede pedir prestado."],
        variables=[("C", "consumo de cada año — endógena"), ("W, Y", "riqueza y renta — exógenas"), ("R, T", "años de trabajo y de vida — exógenas")],
        ecuaciones=[
            Ecuacion(r"C = (W + R\,Y)/T", "consumo del ciclo vital", "los recursos de toda la vida, repartidos por igual",
                     Fuente(1052, "656", 657, "reparte por igual este total"), "s. n.", relacion="literal"),
            Ecuacion(r"C = (1/T)\,W + (R/T)\,Y", "función de consumo", "cuánto se consume de cada unidad de riqueza y de renta",
                     Fuente(1052, "656", 657, "La función de consumo de esta persona puede expresarse de la forma siguiente"), "s. n.", relacion="literal"),
            Ecuacion(r"C/Y = \alpha\,(W/Y) + \beta", "propensión media al consumo", "baja al subir la renta si la riqueza no cambia",
                     Fuente(1052, "657", 658, "la propensión media al consumo es"), "s. n.", relacion="literal", notacion="α = 1/T; β = R/T"),
            Ecuacion(r"Y = Y^P + Y^T", "renta permanente y transitoria", "lo que se espera que dure y lo que no",
                     Fuente(1052, "660", 661, "la suma de dos componentes"), "s. n.", relacion="literal"),
            Ecuacion(r"C = \alpha\,Y^P", "consumo de Friedman", "se gasta la renta permanente y se ahorra la mayor parte de la transitoria",
                     Fuente(1052, "661", 662, "el consumo es proporcional a la renta permanente"), "s. n.", relacion="literal"),
            Ecuacion(r"\bar{C} = \frac{A_1 + \sum_{s=1}^{N} (Y_{\ell,s} - T_s)}{N}", "lo mismo con renta variable",
                     "un ingreso de x por un periodo sube el consumo en x/N",
                     Fuente(182, "85", 106, "de interés r es 0. Denotando por"), "(3.19)", relacion="literal", notacion="A₁ → W; N → T; sin impuestos")],
        derivacion=[r"\sum_{t=1}^{T} C = W + R\,Y \Rightarrow C = (W + R\,Y)/T",
                    r"\Delta C = \frac{D \cdot 10}{T}",
                    r"W_{t+1} = W_t + Y_t - C, \quad W_T = 0",
                    r"C/Y = \frac{1}{T}\,\frac{W}{Y} + \frac{R}{T}"],
        intuicion="El consumo es plano porque a nadie le gusta un año de abundancia y otro de hambre. Para que sea plano hay que ahorrar mientras se gana y "
                  "gastar lo ahorrado después. Un premio se reparte entre todos los años que quedan; un aumento vuelve cada año: se puede gastar entero si dura toda la "
                  "vida y, si acaba con la jubilación, la parte R/T.",
        equilibrio="La riqueza sube mientras la renta supera al consumo y baja a cero al final de la vida.",
        limitaciones=["La gente mayor gasta su riqueza más despacio de lo que dice el modelo: hay herencias y ahorro por precaución.",
                      "Con crédito restringido no se puede gastar hoy lo que se ganará mañana.",
                      "Con interés cero no hay recompensa por esperar; la renta de 40 mil es ilustrativa y los años son los del ejemplo de la obra.",
                      "Los años de trabajo no pasan de los de vida, ni los de renta extra de los de trabajo."],
        evolucion="Es la elección de dos periodos (u09) alargada a una vida; explica por qué la función de m03 se desplaza. Que el consumo mire al futuro "
                  "es lo que hace neutral a la deuda en m67 y da la ecuación de Euler de m54.",
        fuentes=[Fuente(1052, "657", 658, "un aumento de la riqueza desplaza la fun", "la riqueza desplaza la función de consumo"),
                 Fuente(1052, "659", 660, "Parece que los jubilados no", "el límite empírico"),
                 Fuente(182, "85", 106, "veces más que cuando el aumento es transitorio", "transitorio y permanente")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "658", 659, "El consumo, la renta y la riqueza a lo largo del ciclo vital"), "Figura 16.12",
                                ejes="edad (años desde hoy) en el horizontal y dinero en el vertical",
                                como="renta, consumo y riqueza, con la jubilación y el final de la vida; la riqueza va dividida entre 10 para que quepa (la figura no "
                                     "lleva escala)")],
    ),
    escenarios=[
        Escenario("premio", "gana 10 mil en la lotería, una sola vez", {"D": 1.0},
                  "Casi todo se ahorra: el consumo sube 200 al año durante los cincuenta años que quedan.",
                  cadena=["↑ renta transitoria", "los recursos de toda la vida suben poco", "se reparte entre T años", "↑C en 10/50 = 0,2 mil"],
                  fuente=Fuente(1052, "661", 662, "el consumo solo aumentaría en 200 dólares al año")),
        Escenario("aumento", "un aumento: gana 10 mil más todos los años hasta jubilarse", {"D": 30.0},
                  "El mismo aumento del primer año que el premio, pero treinta veces: el consumo sube treinta veces más, 6 mil al año.",
                  cadena=["↑ renta que dura", "los recursos de toda la vida suben mucho", "↑C en 10·30/50 = 6 mil"],
                  fuente=Fuente(1052, "661", 662, "si una persona recibiera una subida permanente de 10.000 dólares")),
        Escenario("riqueza", "se empieza con 200 mil de riqueza", {"W": 200.0},
                  "La función de consumo se desplaza hacia arriba: con la misma renta se consume más cada año y se ahorra menos.",
                  cadena=["↑W", "↑ ordenada en el origen W/T", "↑C", "↓ ahorro mientras se trabaja"],
                  fuente=Fuente(1052, "657", 658, "Si el consumo depende de la riqueza, un aumento de la riqueza desplaza la")),
    ],
    verificaciones=[
        Verificacion("el ejemplo de Mankiw: C = 0,02W + 0,6Y", _v_mankiw),
        Verificacion("el premio de 10.000: 200 al año", _v_loteria),
        Verificacion("restricción de toda la vida", _v_presupuesto),
        Verificacion("(3.19): el consumo parejo que agota los recursos", _v_parejo),
        Verificacion("el enigma del consumo, resuelto", _v_enigma),
    ],
)

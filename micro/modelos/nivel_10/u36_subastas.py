"""simuladores/micro/modelos/nivel_10/u36_subastas.py — subastas de primer y segundo precio (sección X).

Jehle y Reny, capítulo 9: N postores con valores privados independientes en [0, 1], F(v) = v^a (a = 1 uniforme; a = 2, la
del ejercicio 9.22), y precio de reserva ρ. Con m = a(N − 1):
  segundo precio   pujar el propio valor es estrategia dominante: b(v) = v
  primer precio    b(v) = m·v/(m+1) + ρ^{m+1}/[(m+1)·v^m]   (uniforme sin reserva: v − v/N)
  ingreso esperado, el mismo en las dos;  reserva óptima: ρ* − (1 − F(ρ*))/f(ρ*) = 0   (uniforme: 1/2)
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_SUBASTAS = 20_000


def _m(p):
    return p["a"] * (round(p["N"]) - 1)


def _puja(p, v):
    """Puja de equilibrio en primer precio de quien valora v ≥ ρ."""
    m, v = _m(p), np.asarray(v, float)
    return m * v / (m + 1) + p["rho"] ** (m + 1) / ((m + 1) * v ** m)


def _ingreso(p):
    """Ingreso esperado del vendedor: N·∫ b(v)·f(v)·F^{N−1}(v) dv entre ρ y 1."""
    m, a, r, N = _m(p), p["a"], p["rho"], round(p["N"])
    return N * a * (m / (m + 1) * (1 - r ** (m + a + 1)) / (m + a + 1) + r ** (m + 1) / (m + 1) * (1 - r ** a) / a)


def _reserva(p):
    return (1 / (1 + p["a"])) ** (1 / p["a"])


def _simula(p, n=_SUBASTAS, semilla=21):
    """(ingresos de primer precio, ingresos de segundo precio) de n subastas con los mismos valores."""
    N = round(p["N"])
    v = np.sort(np.random.default_rng(semilla).random((n, N)) ** (1 / p["a"]), axis=1)
    alto, segundo = v[:, -1], v[:, -2]
    vende = alto > p["rho"]
    uno = np.where(vende, _puja(p, np.maximum(alto, max(p["rho"], 1e-9))), 0.0)
    return uno, np.where(vende, np.maximum(segundo, p["rho"]), 0.0)


def _resultados(p):
    uno, dos = _simula(p)
    return {"puja en primer precio": float(_puja(p, p["v"])) if p["v"] >= p["rho"] else 0.0,
            "puja en segundo precio": p["v"] if p["v"] >= p["rho"] else 0.0,
            "probabilidad de ganar": p["v"] ** _m(p) if p["v"] >= p["rho"] else 0.0,
            "ingreso esperado del vendedor": _ingreso(p),
            "ingreso medio simulado, primer precio": float(uno.mean()), "ingreso medio simulado, segundo precio": float(dos.mean()),
            "desviación del ingreso, primer precio": float(uno.std()), "desviación del ingreso, segundo precio": float(dos.std()),
            "probabilidad de no vender": p["rho"] ** (p["a"] * round(p["N"])), "reserva óptima ρ*": _reserva(p)}


def _curvas(p):
    v = np.linspace(max(p["rho"], 0.001), 1, 300)
    b = _puja(p, v)
    b = np.where(v >= p["rho"], b, np.nan)
    puntos = [(p["v"], float(_puja(p, p["v"])), f"quien valora {p['v']:.2f} puja {float(_puja(p, p['v'])):.3f}")] if p["v"] >= p["rho"] else []
    return {"lineas": {"segundo precio: $b(v) = v$": (v, v, config.GRIS), "primer precio: $\\hat{b}(v)$": (v, b, config.AZUL2)},
            "puntos": puntos,
            "anotacion": (f"N = {round(p['N'])},  reserva {p['rho']:.2f} (óptima {_reserva(p):.2f})\n"
                          f"ingreso esperado en las dos: {_ingreso(p):.4f}")}


def _ecuaciones_calibradas(p):
    m, N = _m(p), round(p["N"])
    F = "v" if p["a"] == 1 else f"v^{{{p['a']:.0f}}}"
    reserva = f" + \\frac{{{p['rho'] ** (m + 1):.4f}}}{{{m + 1:.0f}\\,v^{{{m:.0f}}}}}" if p["rho"] > 0 else ""
    return [f"$F(v) = {F}, \\quad N = {N}$", f"$\\hat{{b}}(v) = \\frac{{{m:.0f}}}{{{m + 1:.0f}}}\\,v{reserva}$",
            f"$R = {_ingreso(p):.4f}, \\quad \\rho^* = {_reserva(p):.4f}$"]


_P0 = {"N": 5.0, "rho": 0.0, "a": 1.0, "v": 0.8}


def _v_ejemplos():
    """Ejemplos 9.1 y 9.2 de Jehle y Reny: b = v − v/N y R = (N − 1)/(N + 1)."""
    v, peor = np.linspace(0.01, 1, 50), 0.0
    for N in (2, 3, 5, 10, 20):
        p = dict(_P0, N=float(N))
        peor = max(peor, np.abs(_puja(p, v) - (v - v / N)).max(), abs(_ingreso(p) - (N - 1) / (N + 1)))
    return peor < 1e-12, f"b(v) = v − v/N y R = (N−1)/(N+1) para N = 2, 3, 5, 10, 20 (error {peor:.1e})"


def _v_equilibrio():
    """Nadie gana imitando otra puja: (9.1), u(r, v) = F^{N−1}(r)(v − b(r)), es máxima en r = v (malla), con y sin reserva."""
    peor = 0.0
    for p in (_P0, dict(_P0, rho=0.5), dict(_P0, a=2.0, N=3.0, rho=0.3)):
        r = np.linspace(max(p["rho"], 1e-3), 1, 20001)
        u = lambda r, v: r ** _m(p) * (v - _puja(p, r))
        for v in (0.55, 0.8, 1.0):
            peor = max(peor, (u(r, v).max() - u(v, v)) / u(v, v))
    return peor < 1e-9, f"ganancia relativa máxima de fingir otro valor: {peor:.1e}"


def _v_dominante():
    """En segundo precio ninguna puja distinta del valor gana más, sea cual sea la mejor puja ajena (malla)."""
    b, d = np.meshgrid(np.linspace(0, 1, 401), np.linspace(0, 1, 401) + 1e-4)
    v = 0.6
    pago = np.where(b > d, v - d, 0.0)
    sincero = np.where(v > d, v - d, 0.0)
    return float((pago - sincero).max()) < 1e-12, "para 160 801 pares (puja, mejor puja ajena), pujar el valor nunca es peor"


def _v_equivalencia():
    """Monte Carlo con 200 000 subastas: los dos ingresos medios caen a menos de 4 errores estándar del teórico."""
    peor = 0.0
    for p in (_P0, dict(_P0, rho=0.5), dict(_P0, a=2.0, N=3.0, rho=0.4)):
        for x in _simula(p, 200_000, 22):
            peor = max(peor, abs(x.mean() - _ingreso(p)) / (x.std() / np.sqrt(x.size)))
    return peor < 4, f"distancia máxima al ingreso teórico: {peor:.2f} errores estándar (6 casos)"


def _v_reserva():
    """El ingreso es máximo en ρ* (malla), que cumple (9.19) y no depende de N."""
    r, peor = np.linspace(0, 0.99, 9901), 0.0
    for a in (1.0, 2.0):
        for N in (2, 5, 12):
            p = dict(_P0, a=a, N=float(N))
            R = np.array([_ingreso(dict(p, rho=x)) for x in r])
            peor = max(peor, abs(r[R.argmax()] - _reserva(p)))
        cond = _reserva(p) - (1 - _reserva(p) ** a) / (a * _reserva(p) ** (a - 1))
        peor = max(peor, abs(cond))
    return peor < 1.1e-4, f"ρ* = 0,5 (uniforme) y {_reserva(dict(_P0, a=2.0)):.4f} (f = 2v) para N = 2, 5 y 12 (error {peor:.1e})"


MODELO = Modelo(
    id="u36", nivel=10, nombre="Subastas: primer y segundo precio, ingresos equivalentes y reserva óptima",
    xlabel="Valor del objeto para el postor ($v$)", ylabel="Puja ($b$)",
    parametros=[
        Parametro("N", _P0["N"], 2, 20, 1, "Número de postores (N)", grupo="subasta", unidad="postores",
                  definicion="cuántos compiten por el objeto"),
        Parametro("rho", _P0["rho"], 0, 0.9, 0.05, "Precio de reserva (ρ)", grupo="subasta", unidad="fracción del valor máximo",
                  definicion="precio por debajo del cual el vendedor se queda con el objeto"),
        Parametro("a", _P0["a"], 1, 2, 1, "Distribución de los valores (1: uniforme; 2: f = 2v)", grupo="valores",
                  definicion="F(v) = v^a: con 2 los valores altos son más probables"),
        Parametro("v", _P0["v"], 0.05, 1, 0.05, "Valor de un postor (v)", grupo="valores", unidad="fracción del valor máximo",
                  definicion="cuánto vale el objeto para el postor que se sigue en el gráfico"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Con qué reglas gana más quien subasta: cobrando al ganador su propia puja o la del segundo? ¿Y cuánto conviene exigir como mínimo?",
        contexto="Vickrey (1961) analizó las subastas como juegos en que cada quien sabe solo lo que vale el objeto para sí. Myerson (1981) halló "
                 "el mecanismo que da más ingreso al vendedor: con postores iguales, una subasta corriente con precio de reserva.",
        autores="Vickrey (1961), Myerson (1981); exposición de Jehle y Reny.",
        supuestos=["Un objeto y N postores neutrales al riesgo.",
                   "Cada postor conoce solo su valor; los valores son independientes y de la misma distribución.",
                   "Se puja una vez y en sobre cerrado.",
                   "El objeto no vale nada para el vendedor."],
        variables=[("b(v)", "puja de equilibrio — endógena"), ("R", "ingreso esperado — endógeno"), ("N, F, ρ", "postores, distribución y reserva — exógenos")],
        ecuaciones=[Ecuacion("u(r, v) = F^{N-1}(r)\\,(v - \\hat{b}(r))", "pago esperado en primer precio",
                             "probabilidad de ganar por lo que se gana si se puja como quien valora r",
                             Fuente(1654, "430", 447, "expected payoff from reporting the value r to his friend when his value is v"), "(9.1)", relacion="literal"),
                    Ecuacion("\\hat{b}(v) = \\frac{1}{F^{N-1}(v)} \\int_0^v x\\, dF^{N-1}(x)", "puja en primer precio sin reserva",
                             "lo que se espera que valga el objeto para el segundo, si uno es el que más lo valora",
                             Fuente(1654, "431", 448, "There are two things to notice about the bidding function in"), "(9.5)", relacion="literal"),
                    Ecuacion("\\hat{b}(v) = \\frac{m}{m+1}\\,v + \\frac{\\rho^{m+1}}{(m+1)\\,v^{m}}, \\quad m = a(N-1)", "puja en primer precio con reserva",
                             "la reserva sube las pujas de todos; sin ella y con a = 1 es v − v/N",
                             Fuente(1654, "430", 447, "Looking closely at the left-hand side of"), "(9.4)", relacion="algebra",
                             pasos="(9.4) con F = v^a es d[v^m·b]/dv = m·v^m; se integra desde ρ con b(ρ) = ρ, porque quien valora ρ no puede ganar pujando menos, y se divide entre v^m"),
                    Ecuacion("R = N \\int_\\rho^1 \\hat{b}(v)\\, f(v)\\, F^{N-1}(v)\\, dv", "ingreso esperado",
                             "lo que paga el ganador, en promedio; el mismo en segundo precio",
                             Fuente(1654, "436", 453, "The expected revenue generated in a first-price auction is"), "s. n.", relacion="algebra",
                             pasos="la integral del ejemplo 9.2 empezando en ρ, porque por debajo no se vende"),
                    Ecuacion("\\rho^* - \\frac{1 - F(\\rho^*)}{f(\\rho^*)} = 0", "reserva óptima",
                             "no depende del número de postores",
                             Fuente(1654, "454", 471, "You are asked to show in an exercise that a unique such"), "(9.19)", relacion="literal")],
        derivacion=["\\frac{d}{dv}\\left[F^{N-1}(v)\\,\\hat{b}(v)\\right] = (N-1)\\,v\\,f(v)\\,F^{N-2}(v)",
                    "F = v:\\; v^{N-1}\\,\\hat{b}(v) = \\frac{N-1}{N}\\,v^N \\;\\Rightarrow\\; \\hat{b}(v) = v - \\frac{v}{N}",
                    "R = N\\int_0^1 \\left(v - \\frac{v}{N}\\right) v^{N-1}\\,dv = \\frac{N-1}{N+1}",
                    "F = v:\\; \\rho^* - (1 - \\rho^*) = 0 \\;\\Rightarrow\\; \\rho^* = \\frac{1}{2}"],
        intuicion="Pagando la propia puja conviene pujar menos que el valor: cuánto menos depende de cuántos compiten. Pagando la segunda puja, "
                  "mentir no baja el precio y solo arriesga a perder o a pagar de más. En promedio el vendedor recibe lo mismo. La reserva es el "
                  "precio del monopolista: a veces no vende, pero vende más caro cuando el segundo valora poco.",
        equilibrio="En segundo precio, pujar el valor es estrategia dominante. En primer precio hay un solo equilibrio simétrico, creciente en el valor.",
        limitaciones=["Si los postores son aversos al riesgo o desiguales, los ingresos dejan de ser iguales.",
                      "Si el objeto vale lo mismo para todos y nadie lo sabe con certeza, aparece la maldición del ganador.",
                      "La reserva exige conocer la distribución de los valores.",
                      "Los valores entre 0 y 1 y las dos distribuciones son los de la obra; el número de postores de la base es ilustrativo."],
        evolucion="Es un juego con información incompleta: cada puja es una mejor respuesta, como en Cournot (u17), pero sin ver el valor ajeno. "
                  "La reserva es el precio de monopolio (u14).",
        fuentes=[Fuente(1654, "432", 449, "each bidder shades his bid, by bidding less than his value.", "pujas por debajo del valor"),
                 Fuente(1654, "455", 472, "price, Dutch, and English – all yield the same revenue under symmetry.", "equivalencia de ingresos")],
        graficos=[FuenteGrafica("deriva", Fuente(1654, "431", 448, "There are two things to notice about the bidding function in", "la función de puja"),
                                "(9.5)", "valor del postor en el horizontal y puja en el vertical",
                                "la función de puja de primer precio, (9.5) o su versión con reserva, y la de segundo precio, b(v) = v (p. 433)",
                                busqueda=[1654, 500, 601, 263, 2055, 4397, 794])],
    ),
    escenarios=[
        Escenario("mas_postores", "compiten quince postores", {"N": 15.0},
                  "Con más rivales, pujar bajo arriesga más: las pujas de primer precio se acercan al valor y sube el ingreso del vendedor.",
                  cadena=["↑N", "↓ probabilidad de ganar con una puja baja", "pujas más cerca del valor", "↑ ingreso esperado"],
                  fuente=Fuente(1654, "432", 449, "Note that as the number of")),
        Escenario("reserva_optima", "el vendedor exige la reserva que más le da (1/2)", {"rho": 0.5},
                  "Exigir la mitad del valor máximo deja a veces el objeto sin vender, pero sube las pujas de los demás; el ingreso esperado es el máximo posible.",
                  cadena=["↑ρ", "algunos quedan fuera", "los que siguen pujan más", "↑ ingreso esperado", "a veces no se vende"],
                  fuente=Fuente(1654, "454", 471, "selling mechanism can be mimicked by running a")),
        Escenario("otra_distribucion", "los valores altos son más probables (f = 2v)", {"a": 2.0},
                  "Los rivales valen más en promedio: se puja más con el mismo valor, sube el ingreso y sube también la reserva óptima, a 0,58.",
                  cadena=["valores más altos", "↑ competencia esperada", "↑ pujas", "↑ ingreso", "↑ρ*"],
                  fuente=Fuente(1654, "489", 506, "from the common density f (v) = 2v, whose cumulative distribution function is F(v)")),
    ],
    verificaciones=[
        Verificacion("ejemplos 9.1 y 9.2 de Jehle y Reny", _v_ejemplos),
        Verificacion("equilibrio en primer precio (malla)", _v_equilibrio),
        Verificacion("pujar el valor es dominante en segundo precio", _v_dominante),
        Verificacion("equivalencia de ingresos por Monte Carlo", _v_equivalencia),
        Verificacion("reserva óptima por malla", _v_reserva),
    ],
)

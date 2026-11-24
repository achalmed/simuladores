"""simuladores/micro/modelos/nivel_11/u40_monopsonio.py — monopsonio y salario mínimo (sección XI).

Varian, 26.2, y Nicholson, 16 (ejemplo 16.3): una sola empresa contrata y enfrenta la oferta de trabajo w = a + b·L; contratar a
uno más le cuesta CM = a + 2b·L. El ingreso del producto marginal es IPM = A − B·L.
  monopsonio    A − B·L = a + 2b·L   →  Lm = (A − a)/(B + 2b),  wm = a + b·Lm
  competencia   A − B·L = a + b·L    →  Lc = (A − a)/(B + b)
Un salario mínimo hace constante el costo de contratar hasta la oferta: puede subir el salario y el empleo a la vez.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _competencia(p):
    L = max(0.0, (p["A"] - p["a"]) / (p["B"] + p["b"]))
    return L, p["a"] + p["b"] * L


def _sin_minimo(p):
    if p["mono"] < 0.5:
        return _competencia(p)
    L = max(0.0, (p["A"] - p["a"]) / (p["B"] + 2 * p["b"]))
    return L, p["a"] + p["b"] * L


def _demanda(p, w):
    """Trabajo que la empresa quiere a un salario fijo w."""
    if w > p["A"] + 1e-12:
        return 0.0
    return (p["A"] - w) / p["B"] if p["B"] > 0 else np.inf


def _oferta(p, w):
    return max(0.0, (w - p["a"]) / p["b"])


def _resultado(p):
    """(empleo, salario) con el salario mínimo vigente."""
    L, w = _sin_minimo(p)
    if p["wmin"] <= w:
        return L, w
    return float(min(_oferta(p, p["wmin"]), _demanda(p, p["wmin"]))), p["wmin"]


def _perdida(p, L):
    Lc, _w = _competencia(p)
    return (p["B"] + p["b"]) * (Lc - L) ** 2 / 2


def _resultados(p):
    L, w = _resultado(p)
    Lc, wc = _competencia(p)
    return {"empleo": L, "salario": w, "empleo competitivo": Lc, "salario competitivo": wc,
            "ingreso del producto marginal": p["A"] - p["B"] * L, "brecha entre el producto marginal y el salario": p["A"] - p["B"] * L - w,
            "trabajadores que querrían y no consiguen empleo": max(0.0, _oferta(p, w) - L),
            "beneficio de la empresa": p["A"] * L - p["B"] * L ** 2 / 2 - w * L, "pérdida de eficiencia": _perdida(p, L)}


def _curvas(p):
    L, w = _resultado(p)
    Lc, wc = _competencia(p)
    fin = 1.35 * Lc if Lc > 0 else 10.0
    x = np.linspace(0, fin, 200)
    tope = 1.3 * max(p["A"], p["wmin"])
    ver = lambda y: np.where((y >= 0) & (y <= tope), y, np.nan)
    lineas = {"oferta de trabajo": (x, ver(p["a"] + p["b"] * x), config.AZUL2), "demanda (producto marginal)": (x, ver(p["A"] - p["B"] * x), config.ROJO)}
    if p["mono"] >= 0.5:
        lineas["costo marginal de contratar"] = (x, ver(p["a"] + 2 * p["b"] * x), config.VERDE)
    if p["wmin"] > _sin_minimo(p)[1] + 1e-9:
        lineas["salario mínimo"] = (np.array([0, fin]), np.full(2, p["wmin"]), config.DORADO)
    puntos = [] if abs(L - Lc) < 1e-6 and abs(w - wc) < 1e-6 else [(Lc, wc, "competencia")]
    return {"lineas": lineas, "puntos": puntos, "equilibrio": (L, w),
            "anotacion": f"{'monopsonio' if p['mono'] >= 0.5 else 'competencia'}: {L:.0f} a {w:.2f}\npérdida de eficiencia {_perdida(p, L):.0f}"}


def _ecuaciones_calibradas(p):
    L, w = _resultado(p)
    return [f"$w = {p['a']:.1f} + {p['b']:.3f}\\,L, \\quad CM = {p['a']:.1f} + {2 * p['b']:.3f}\\,L$",
            f"$IPM = {p['A']:.1f} - {p['B']:.3f}\\,L$", f"$L = {L:.1f}, \\quad w = {w:.2f}$"]


_P0 = {"A": 30.0, "B": 0.02, "a": 0.0, "b": 0.02, "wmin": 0.0, "mono": 1.0}


def _v_mina():
    """Ejemplo 16.3 de Nicholson: con IPM = 20 y l = 50w se contrata a 500 por 10; en competencia, 1000 por 20."""
    p = dict(_P0, A=20.0, B=0.0)
    m, c = _resultado(p), _competencia(p)
    return np.allclose([*m, *c], [500, 10, 1000, 20]), f"monopsonio {m[0]:.0f} a {m[1]:.0f}; competencia {c[0]:.0f} a {c[1]:.0f}"


def _v_optimo():
    """El empleo es el más rentable para la empresa dado el salario mínimo: malla de L, en 300 casos."""
    rng, peor = np.random.default_rng(18), 0.0
    for _ in range(300):
        p = dict(_P0, A=rng.uniform(15, 60), B=rng.uniform(0, .06), a=rng.uniform(0, 8), b=rng.uniform(.005, .06), wmin=rng.uniform(0, 30))
        L = np.linspace(0, 1.5 * _competencia(p)[0], 60001)
        w = np.maximum(p["a"] + p["b"] * L, p["wmin"])                      # para contratar L hay que pagar al menos la oferta y el mínimo
        ben = p["A"] * L - p["B"] * L ** 2 / 2 - w * L
        r = _resultados(p)
        peor = max(peor, (ben.max() - r["beneficio de la empresa"]) / max(1.0, abs(ben.max())))
    return peor < 1e-6, f"ganancia relativa máxima de otro empleo: {peor:.1e}"


def _v_minimo():
    """El salario mínimo igual al competitivo lleva al empleo competitivo; entre wm y wc, empleo y salario suben juntos; sobre wc, el empleo baja."""
    Lc, wc = _competencia(_P0)
    L = [_resultado(dict(_P0, wmin=w))[0] for w in (9.0, 11.0, 13.0, wc, 18.0, 22.0)]
    return abs(L[3] - Lc) < 1e-9 and L[0] < L[1] < L[2] < L[3] > L[4] > L[5], "empleo con mínimo 9, 11, 13, 15, 18 y 22: " + ", ".join(f"{v:.0f}" for v in L)


def _v_elasticidad():
    """CM = w(1 + 1/η) en el monopsonio, con η por diferencias finitas, e IPM = CM."""
    p = dict(_P0, a=4.0)
    L, w = _resultado(p)
    e = 1e-5
    eta = ((_oferta(p, w + e) - _oferta(p, w - e)) / (2 * e)) * w / L
    cm = w * (1 + 1 / eta)
    return abs(cm - (p["A"] - p["B"] * L)) < 1e-6, f"η = {eta:.3f}; w(1 + 1/η) = {cm:.3f} = IPM = {p['A'] - p['B'] * L:.3f}"


MODELO = Modelo(
    id="u40", nivel=11, nombre="Monopsonio y salario mínimo",
    xlabel="Trabajo, $L$ (trabajadores)", ylabel="Salario ($w$)",
    parametros=[
        Parametro("A", _P0["A"], 15, 60, 1, "Producto marginal del primer trabajador (A)", grupo="empresa", unidad="$ por hora",
                  definicion="lo que ingresa la empresa por el primer trabajador"),
        Parametro("B", _P0["B"], 0, 0.06, 0.005, "Cuánto baja con cada trabajador (B)", grupo="empresa", unidad="$ por trabajador",
                  definicion="pendiente del ingreso del producto marginal; con 0 es constante, como en la mina de la obra"),
        Parametro("a", _P0["a"], 0, 8, 0.5, "Salario del primer trabajador (a)", grupo="oferta de trabajo", unidad="$ por hora",
                  definicion="salario al que empieza a ofrecerse trabajo"),
        Parametro("b", _P0["b"], 0.005, 0.06, 0.005, "Pendiente de la oferta (b)", grupo="oferta de trabajo", unidad="$ por trabajador",
                  definicion="cuánto hay que subir el salario para atraer a un trabajador más"),
        Parametro("wmin", _P0["wmin"], 0, 30, 0.5, "Salario mínimo", grupo="mercado y política", unidad="$ por hora",
                  definicion="salario que la ley obliga a pagar como poco; por debajo del vigente no obliga"),
        Parametro("mono", _P0["mono"], 0, 1, 1, "¿Monopsonio? (1 sí, 0 competencia)", grupo="mercado y política", unidad="sí/no",
                  definicion="1 si contrata una sola empresa; 0 si hay muchas"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si en un lugar contrata una sola empresa, ¿cuánto paga y a cuántos emplea? ¿Puede un salario mínimo subir a la vez el salario y el empleo?",
        contexto="Robinson (1933) dio nombre al mercado con un solo comprador. Como quien contrata a uno más tiene que subir el sueldo de todos, "
                 "contrata menos y paga menos de lo que rinde el último trabajador.",
        autores="Robinson (1933); exposición de Varian y de Nicholson.",
        supuestos=["Una sola empresa contrata; vende su producto a un precio dado.",
                   "Oferta de trabajo e ingreso del producto marginal lineales.",
                   "Paga el mismo salario a todos.",
                   "El salario mínimo se cumple."],
        variables=[("L, w", "empleo y salario — endógenos"), ("A, B", "ingreso del producto marginal — exógenos"),
                   ("a, b", "oferta de trabajo — exógenos"), ("salario mínimo", "política — exógena")],
        ecuaciones=[Ecuacion("w(L) = a + b\\,L", "oferta de trabajo",
                             "para atraer a más hay que pagar más",
                             Fuente(263, "509", 535, "es lineal. La curva inversa de oferta tiene la forma siguiente"), "s. n.", relacion="literal",
                             notacion="x → L"),
                    Ecuacion("CM(L) = a + 2b\\,L = w\\left(1 + \\frac{1}{\\eta}\\right)", "costo de contratar a uno más",
                             "su salario y lo que sube el de los demás",
                             Fuente(263, "510", 536, "y, por lo tanto, el coste marginal de una unidad adicional del factor"), "s. n.", relacion="literal",
                             notacion="x → L; la segunda forma, w(1 + 1/η), es la de la p. 509"),
                    Ecuacion("IPM(L) = A - B\\,L", "ingreso del producto marginal",
                             "lo que rinde a la empresa el último trabajador",
                             Fuente(794, "487", 505, "que antes de aplicar un mandato, la oferta y la demanda de trabajo están"), "(16.31)", relacion="algebra",
                             pasos="la demanda de trabajo lineal l = c − d·w de (16.31), despejando w: A = c/d y B = 1/d; con B = 0 es el producto marginal constante de la mina (p. 490)"),
                    Ecuacion("A - B\\,L_m = a + 2b\\,L_m \\;\\Rightarrow\\; L_m = \\frac{A - a}{B + 2b}", "monopsonio",
                             "se contrata hasta que el último rinde lo que cuesta",
                             Fuente(263, "510", 536, "el ingreso marginal derivado de la contratación de una unidad adicional del factor es"), "s. n.", relacion="algebra",
                             pasos="IM = CM con las dos rectas, y se despeja L; el salario se lee en la oferta"),
                    Ecuacion("L_c = \\frac{A - a}{B + b}", "competencia",
                             "donde la oferta corta al producto marginal",
                             Fuente(794, "489", 507, "alcanza al que se contrataría en un mercado de trabajo en competencia perfecta"), "s. n.", relacion="algebra",
                             pasos="se igualan la oferta a + b·L y el producto marginal A − B·L y se despeja L")],
        derivacion=["C(L) = w(L)\\,L = a\\,L + b\\,L^2 \\;\\Rightarrow\\; CM = a + 2b\\,L",
                    "IPM = CM: \\; A - B\\,L = a + 2b\\,L \\;\\Rightarrow\\; L_m = \\frac{A-a}{B+2b}",
                    "w_m = a + b\\,L_m < IPM(L_m)",
                    "\\bar{w} \\in (w_m, w_c): \\; CM = \\bar{w} \\;\\mathrm{hasta}\\; L = \\frac{\\bar{w} - a}{b} > L_m"],
        intuicion="La empresa no para de contratar porque el siguiente trabajador rinda poco, sino porque para atraerlo tendría que subir el sueldo "
                  "de todos. Un salario mínimo le quita ese freno: pague lo que pague, el siguiente cuesta lo mismo que los anteriores, y "
                  "contrata hasta agotar a quienes aceptan ese salario.",
        equilibrio="El empleo está bajo el cruce del producto marginal con el costo marginal de contratar, y el salario, en la oferta. Con un salario "
                   "mínimo, en el menor de lo que se ofrece y lo que se demanda a ese salario.",
        limitaciones=["Un salario mínimo por encima del competitivo reduce el empleo también aquí.",
                      "Si la empresa puede pagar a cada uno lo justo, desaparece la ineficiencia.",
                      "Un mismo salario mínimo no es el adecuado para mercados distintos.",
                      "Las cifras de la oferta son las de la mina de la obra; el producto marginal decreciente de la base es ilustrativo."],
        evolucion="Es el reflejo del monopolio (u14) en el mercado de factores. Con muchas empresas, el equilibrio laboral (u39).",
        fuentes=[Fuente(794, "490", 508, "Nótese que el monopsonista", "precios en un mercado monopsonista"),
                 Fuente(263, "511", 537, "puede contratar trabajadores al salario constante", "salario mínimo y monopsonio")],
        graficos=[FuenteGrafica("reproduce", Fuente(794, "490", 508, "de la contratación adicional", "oferta, gasto marginal y demanda"),
                                "FIGURA 16.4", "factor trabajo en el horizontal y salario en el vertical",
                                "la oferta O, el gasto marginal GM y la demanda D, con l1, w1 y el punto competitivo; con salario mínimo, la horizontal de la "
                                "figura 26.3 de Varian")],
    ),
    escenarios=[
        Escenario("minimo_competitivo", "un salario mínimo igual al competitivo (15)", {"wmin": 15.0},
                  "La empresa puede contratar a todos los que quiera a 15: contrata 750, tantos como en competencia. Suben a la vez el salario y el empleo.",
                  cadena=["salario mínimo entre wm y wc", "contratar a uno más ya no sube el sueldo de todos", "CM = 15", "↑L hasta Lc", "pérdida cero"],
                  fuente=Fuente(263, "511", 537, "tantos trabajadores como en el caso en el que el mercado de trabajo es competitivo.")),
        Escenario("competencia_minimo", "el mismo instrumento en un mercado competitivo, con un mínimo de 20", {"mono": 0.0, "wmin": 20.0},
                  "En competencia, un mínimo por encima del salario de equilibrio deja a más gente queriendo trabajar que puestos: el empleo baja de 750 a 500.",
                  cadena=["salario mínimo sobre wc", "↓ demanda de trabajo", "↑ oferta", "↓L", "hay quien busca y no encuentra"],
                  fuente=Fuente(263, "510", 536, "trabajo al salario mínimo más elevado, como muestra la figura")),
        Escenario("mina", "la mina de carbón: cada minero rinde 20 $ por hora", {"A": 20.0, "B": 0.0},
                  "Con producto marginal constante, la única mina contrata a 500 mineros y les paga 10, la mitad de lo que rinden; en competencia serían 1.000 a 20.",
                  cadena=["IPM = 20 constante", "CM = l/25", "L = 500", "w = 10", "la mitad del producto marginal"],
                  fuente=Fuente(794, "491", 509, "$10 por hora; es decir, sólo la mitad del ingreso del producto marginal de los")),
    ],
    verificaciones=[
        Verificacion("la mina del ejemplo 16.3 de Nicholson", _v_mina),
        Verificacion("el empleo es el más rentable (malla, 300 casos)", _v_optimo),
        Verificacion("salario mínimo: sube y luego baja el empleo", _v_minimo),
        Verificacion("CM = w(1 + 1/η) = IPM", _v_elasticidad),
    ],
)

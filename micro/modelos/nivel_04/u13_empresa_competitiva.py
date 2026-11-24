"""simuladores/micro/modelos/nivel_04/u13_empresa_competitiva.py — empresa competitiva: oferta, cierre y entrada libre (sección IV).

La empresa A del problema 21 de Galarza et al. (Ejercicios de microeconomía intermedia, competencia perfecta):
  CT = 3Q³ − 6Q² + 5Q + 7,   CMg = 9Q² − 12Q + 5,   CVMe = 3Q² − 6Q + 5;   cierre en Q = 1, P = 2
  oferta:  Q = (12 + √(36P − 36))/18  si  P > 2;   demanda del mercado  Q = 285 − 10P;   n empresas iguales
  corto plazo:  n·Q(P) = 285 − 10P          largo plazo (Jehle y Reny, 4.3):  además, beneficio nulo: P = mín CMe
El 5 (c), el 7 (F) y el 285 (D) se pueden mover. Reúne oferta, cierre, excedente del productor y entrada libre.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_B = 10.0                                                    # lo que cae la demanda del mercado por cada unidad de precio


def _costo(p, q):
    return 3 * q ** 3 - 6 * q ** 2 + p["c"] * q + p["F"]


def _cmg(p, q):
    return 9 * q ** 2 - 12 * q + p["c"]


def _cvme(p, q):
    return 3 * q ** 2 - 6 * q + p["c"]


def _cierre(p):
    return p["c"] - 3.0                                      # CVMe en Q = 1


def _oferta(p, P):
    """Producto de una empresa que abre: la raíz con el signo + de P = CMg."""
    return (12 + np.sqrt(np.maximum(0.0, 144 - 36 * (p["c"] - P)))) / 18


def _corto(p):
    """(precio, producto por empresa, empresas abiertas) con n empresas; en el precio de cierre abre solo una parte."""
    n, D, Pc = p["n"], p["D"], _cierre(p)
    if n * 1.0 >= D - _B * Pc:
        return Pc, 1.0, D - _B * Pc
    lo, hi = Pc, D / _B
    for _ in range(100):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if n * _oferta(p, m) < D - _B * m else (lo, m)
    return lo, float(_oferta(p, lo)), n


def _largo(p):
    """(Q, P, n) de beneficio nulo: CMe = CMg, es decir 6Q³ − 6Q² = F."""
    lo, hi = 1.0, 10.0
    for _ in range(100):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if 6 * m ** 3 - 6 * m ** 2 < p["F"] else (lo, m)
    P = float(_costo(p, lo) / lo)
    return lo, P, max(0.0, (p["D"] - _B * P) / lo)


def _resultados(p):
    P, q, abiertas = _corto(p)
    ql, Pl, nl = _largo(p)
    pi = P * q - _costo(p, q)
    return {"precio de corto plazo": P, "producto por empresa": q, "empresas abiertas": abiertas,
            "beneficio por empresa": pi, "excedente del productor por empresa": pi + p["F"], "precio de cierre": _cierre(p),
            "precio de largo plazo": Pl, "empresas de largo plazo": nl, "producto por empresa en el largo plazo": ql}


def _curvas(p):
    P, q, abiertas = _corto(p)
    ql, Pl, nl = _largo(p)
    tope = 1.25 * max(ql, q, 1.6)
    x = np.linspace(0.05, tope, 300)
    techo = 1.8 * max(Pl, P)
    corta = lambda c: np.where(c <= techo, c, np.nan)
    pi = P * q - _costo(p, q)
    hacia = "entran empresas" if pi > 1e-2 else ("salen empresas" if pi < -1e-2 else "nadie entra ni sale")
    return {"lineas": {"CMg": (x, corta(_cmg(p, x)), config.ROJO), "CMe": (x, corta(_costo(p, x) / x), config.AZUL2),
                       "CVMe": (x, _cvme(p, x), config.CIAN), "precio de mercado": (np.array([0, tope]), np.full(2, P), config.VERDE)},
            "equilibrio": (q, P), "puntos": [(ql, Pl, "mínimo del CMe"), (1.0, _cierre(p), "cierre")],
            "anotacion": (f"beneficio por empresa: {pi:.2f}\n{abiertas:.0f} empresas abiertas; largo plazo: {nl:.0f}\n{hacia}")}


def _ecuaciones_calibradas(p):
    P, q, abiertas = _corto(p)
    ql, Pl, nl = _largo(p)
    return [f"$CT = 3\\,Q^3 - 6\\,Q^2 + {p['c']:.1f}\\,Q + {p['F']:.1f}$", f"$9\\,Q^2 - 12\\,Q + {p['c']:.1f} = P, \\quad Q^D = {p['D']:.0f} - 10\\,P$",
            f"$\\mathrm{{corto:}}\\ P = {P:.2f}, \\quad q = {q:.3f}, \\quad n = {abiertas:.0f}$",
            f"$\\mathrm{{largo:}}\\ P = {Pl:.2f}, \\quad q = {ql:.3f}, \\quad n = {nl:.1f}$"]


_P0 = {"D": 285.0, "n": 100.0, "c": 5.0, "F": 7.0}


def _v_galarza():
    """Problema 21: cierre en Q = 1, P = 2, y la oferta de la empresa A, (12 + √(36P − 36))/18."""
    P = np.array([2.0, 3.0, 4.5, 8.0])
    ok = np.allclose(_oferta(_P0, P), (12 + np.sqrt(36 * P - 36)) / 18) and abs(_cierre(_P0) - 2) < 1e-12 \
        and abs(float(_oferta(_P0, 2.0)) - 1) < 1e-12
    return ok, f"cierre Q = {float(_oferta(_P0, 2.0)):.0f}, P = {_cierre(_P0):.0f}; con P = 4,5, Q = {float(_oferta(_P0, 4.5)):.3f}"


def _v_maximo():
    """La oferta maximiza el beneficio: búsqueda en malla por encima y por debajo del precio de cierre."""
    q = np.linspace(0, 4, 400001)
    cv = _costo(_P0, q) - _P0["F"]
    peor = max(abs(float(q[int(np.argmax(P * q - cv))]) - float(_oferta(_P0, P))) for P in (2.01, 3.0, 4.5, 7.4, 12.0))
    cierra = all(int(np.argmax(P * q - cv)) == 0 for P in (0.5, 1.2, 1.99))
    return peor < 2e-5 and cierra, f"error máximo {peor:.1e}; por debajo de 2 conviene no producir"


def _v_mercado():
    """El precio de corto plazo vacía el mercado, también cuando solo abre una parte de las empresas."""
    rng, peor, parcial = np.random.default_rng(5), 0.0, 0
    for _ in range(200):
        p = {"D": rng.uniform(150, 400), "n": rng.uniform(20, 300), "c": rng.uniform(4, 8), "F": rng.uniform(1, 15)}
        P, q, ab = _corto(p)
        peor = max(peor, abs(ab * q - (p["D"] - _B * P)), abs(_cmg(p, q) - P))
        parcial += ab < p["n"] - 1e-9
    return peor < 1e-7 and parcial > 5, f"200 mercados: desequilibrio máximo {peor:.1e}; en {parcial} abre solo una parte"


def _v_entrada():
    """Entrada y salida simuladas: n crece con beneficio y cae con pérdida; converge a la condición de largo plazo."""
    p = dict(_P0, n=40.0)
    for _ in range(3000):
        P, q, ab = _corto(p)
        p["n"] = max(1.0, p["n"] + 0.5 * (P * q - _costo(p, q)))
    P, q, ab = _corto(p)
    ql, Pl, nl = _largo(p)
    return max(abs(P - Pl), abs(q - ql), abs(p["n"] - nl)) < 1e-4, f"n: 40 → {p['n']:.2f} (fórmula {nl:.2f}); P → {P:.3f}"


def _v_excedente():
    """Excedente del productor = beneficio + F = área entre el precio y la curva de oferta desde el cierre."""
    P, q, _ = _corto(_P0)
    m, pc = 200000, _cierre(_P0)
    pr = pc + (np.arange(m) + .5) * (P - pc) / m
    area = float(np.sum(_oferta(_P0, pr))) * (P - pc) / m
    r = _resultados(_P0)["excedente del productor por empresa"]
    return abs(area / r - 1) < 1e-6, f"área {area:.4f}; beneficio + F = {r:.4f}"


def _v_lineas():
    """Las curvas dibujadas son las del problema 21 y el CMg corta a los dos medios en sus mínimos (los puntos)."""
    c = _curvas(_P0)
    x, mg, _c = c["lineas"]["CMg"]
    cm, cv = c["lineas"]["CMe"][1], c["lineas"]["CVMe"][1]
    v, w = np.isfinite(cm), np.isfinite(mg)
    e = max(np.max(np.abs(9 * x ** 2 - 12 * x + 5 - mg)[w]), np.max(np.abs(3 * x ** 2 - 6 * x + 5 + 7 / x - cm)[v]),
            np.max(np.abs(3 * x ** 2 - 6 * x + 5 - cv)))
    (a, b, _l), (s, t, _k) = c["puntos"]
    d = max(abs(a - x[int(np.nanargmin(cm))]), abs(s - x[int(np.argmin(cv))]))
    return e < 1e-9 and d < 0.02 and abs(_cmg(_P0, a) - b) < 1e-6 and abs(_cmg(_P0, s) - t) < 1e-9, \
        f"error {e:.1e}; el CMg pasa por los dos mínimos (Q = {a:.2f} y {s:.0f})"


MODELO = Modelo(
    id="u13", nivel=4, nombre="Empresa competitiva: oferta, cierre y ajuste con entrada libre",
    xlabel="Cantidad de la empresa ($Q$)", ylabel="Precio de mercado y costos ($P$)",
    parametros=[
        Parametro("D", _P0["D"], 150, 400, 5, "Demanda del mercado D", grupo="mercado", unidad="chompas",
                  definicion="cantidad que se compraría con precio cero; cada sol más quita 10"),
        Parametro("n", _P0["n"], 20, 300, 5, "Número de empresas n", grupo="mercado", unidad="empresas",
                  definicion="empresas instaladas a corto plazo"),
        Parametro("c", _P0["c"], 4, 8, 0.25, "Costo variable c", grupo="costos", unidad="S/ por chompa",
                  definicion="coeficiente del término lineal del costo; el precio de cierre es c − 3"),
        Parametro("F", _P0["F"], 1, 15, 0.5, "Costo fijo F", grupo="costos", unidad="S/",
                  definicion="lo que se paga a corto plazo aunque no se produzca"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué una empresa que pierde dinero sigue abierta, y qué pasa en un mercado cuando las que están ganan mucho?",
        contexto="A corto plazo el costo fijo está dado y la empresa decide si produce; a largo plazo entran y salen empresas. Los costos y la "
                 "demanda son los de un problema de Galarza, Galarza y Ruiz sobre una industria de chompas.",
        autores="Problema de Galarza et al.; condición de largo plazo de Jehle y Reny; figura de Nicholson.",
        supuestos=["Empresas iguales (todas del tipo A) y tomadoras de precios; producto homogéneo.",
                   "El costo fijo se paga a corto plazo aunque se cierre; a largo plazo se evita saliendo.",
                   "Entrar no cambia los costos.", "Demanda del mercado lineal."],
        variables=[("P, Q, n", "precio, producto por empresa y número de empresas — endógenas (n, solo a largo plazo)"),
                   ("D, c, F", "demanda y costos — exógenas")],
        ecuaciones=[
            Ecuacion("CV_A = 3\\,Q^3 - 6\\,Q^2 + 5\\,Q", "costo variable",
                     "la parte del costo que depende de la cantidad; el total suma 7",
                     Fuente(366, "183", 184, "Se partirá del costo variable, aquella parte del costo total que depende"), "s. n.", relacion="literal",
                     notacion="5 → c; 7 → F"),
            Ecuacion("CVMe_A = 3\\,Q^2 - 6\\,Q + 5", "costo variable medio", "su mínimo, en Q = 1, es el precio de cierre: 2",
                     Fuente(366, "183", 184, "Para hallar el punto de cierre, se debe usar el costo medio variable"), "s. n.", relacion="literal",
                     notacion="5 → c"),
            Ecuacion("CMg_A = 9\\,Q^2 - 12\\,Q + 5 = P", "oferta de la empresa",
                     "de las dos raíces, la mayor, desde el precio de cierre",
                     Fuente(366, "183", 184, "Se cuenta con dos puntos en los cuales el IMg (P) se iguala con"), "s. n.", relacion="literal",
                     notacion="5 → c"),
            Ecuacion("\\pi^j(\\hat{p}) = 0", "equilibrio de largo plazo",
                     "beneficio nulo para todas: nadie quiere entrar ni salir",
                     Fuente(1654, "168", 185, "so that no firm wishes to enter or exit the industry"), "(4.3)", relacion="literal",
                     notacion="p̂ → P de largo plazo"),
            Ecuacion("\\frac{CT(q)}{q} = CMg", "mínimo del costo promedio",
                     "con beneficio nulo y P = CMg, se produce donde se cortan",
                     Fuente(794, "298", 316, "se produce en el punto en el cual CP = CMg"), "s. n.", relacion="literal",
                     notacion="CP → CT(q)/q; CP → CMe")],
        derivacion=["9\\,Q^2 - 12\\,Q + 5 = P \\quad\\Rightarrow\\quad Q = \\frac{12 + \\sqrt{36\\,P - 36}}{18}",
                    "\\frac{dCVMe}{dQ} = 6\\,Q - 6 = 0 \\quad\\Rightarrow\\quad Q = 1, \\quad P = 2",
                    "CMe = CMg \\quad\\Rightarrow\\quad 6\\,Q^3 - 6\\,Q^2 = F",
                    "n\\,Q = D - 10\\,P"],
        intuicion="El costo fijo ya está pagado: lo que decide si abrir es que cada venta deje algo por encima de lo que cuesta hacerla. "
                  "Por eso se aguanta perdiendo menos que F. A la larga las pérdidas echan empresas y las ganancias las atraen, hasta "
                  "que el precio queda en el mínimo del costo medio.",
        equilibrio="A corto plazo, el cruce de la demanda con n veces la oferta de una empresa; si las empresas son demasiadas, el precio "
                   "queda en el de cierre y solo abre una parte. A largo plazo la demanda no decide el precio, sino cuántas empresas hay.",
        limitaciones=["El problema tiene tres tipos de empresa; aquí todas son del tipo A.",
                      "Si entrar encarece los factores, la oferta de largo plazo tiene pendiente positiva.",
                      "El número de empresas se trata como continuo y la entrada no cuesta."],
        evolucion="u12 estudia los costos; u02 usa la oferta que aquí se deduce; u14 quita la competencia y u17 la limita a pocas empresas.",
        fuentes=[Fuente(727, "317", 353, "Una empresa competitiva debe cerrar si el precio es inferior al CVMe", "condición de cierre"),
                 Fuente(366, "182", 183, "la demanda es Q = 285 – 10P", "los datos del problema"),
                 Fuente(1654, "168", 185, "exit in response to negative long-run profits", "entrada y salida")],
        graficos=[FuenteGrafica("reproduce", Fuente(794, "257", 275, "una empresa tomadora de precios producirá el nivel de producción en el cual"),
                                "FIGURA 9.3", ejes="cantidad de la empresa en el horizontal y precio de mercado en el vertical",
                                como="CMgcp, CPcp, CVPcp (CMg, CMe y CVMe), el precio y el de cierre; el otro punto es el mínimo del CMe")],
    ),
    escenarios=[
        Escenario("mas_demanda", "la demanda sube de 285 a 380", {"D": 380.0},
                  "El precio sube, cada empresa produce más y gana: a la larga entran empresas hasta que el precio vuelve a su nivel.",
                  cadena=["↑D", "↑P a corto plazo", "↑Q y ganancia de cada empresa", "entrada", "P vuelve al mínimo del CMe"],
                  fuente=Fuente(794, "298", 316, "entrada de nuevas empresas desplazará la curva de oferta a corto plazo")),
        Escenario("menos_demanda", "la demanda cae a 200", {"D": 200.0},
                  "El precio no cubre el costo medio, pero sí el variable: las empresas pierden menos que F y siguen abiertas.",
                  cadena=["↓D", "CVMe < P < CMe", "pérdida menor que F", "siguen abiertas", "a la larga salen empresas"],
                  fuente=Fuente(727, "317", 353, "Puede producir a corto plazo si el precio es mayor que el coste variable medio")),
        Escenario("cierre", "200 empresas con una demanda de 200", {"D": 200.0, "n": 200.0},
                  "Hay tantas empresas que el precio cae hasta el de cierre, 2: por debajo ninguna produciría y solo abre una parte.",
                  cadena=["muchas empresas", "P = mín CVMe = 2", "por debajo conviene no producir", "abre solo una parte", "pérdida = F"],
                  fuente=Fuente(794, "256", 274, "la decisión para maximizar las ganancias sería no producir")),
        Escenario("pocas_empresas", "solo 60 empresas", {"n": 60.0},
                  "Con pocas empresas el precio es alto y hay beneficio positivo: a largo plazo entran otras.",
                  cadena=["↓n", "↑P", "beneficio positivo", "entran empresas", "el beneficio vuelve a cero"],
                  fuente=Fuente(1654, "168", 185, "Firms will enter the industry in response to positive long-run economic profits")),
    ],
    verificaciones=[
        Verificacion("cierre y oferta de la empresa A (problema 21)", _v_galarza),
        Verificacion("la oferta maximiza el beneficio y el cierre (malla)", _v_maximo),
        Verificacion("el mercado se vacía a corto plazo", _v_mercado),
        Verificacion("la entrada libre converge al beneficio nulo", _v_entrada),
        Verificacion("excedente del productor = beneficio + F = área", _v_excedente),
        Verificacion("las curvas dibujadas y sus cruces", _v_lineas),
    ],
)

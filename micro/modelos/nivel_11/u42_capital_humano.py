"""simuladores/micro/modelos/nivel_11/u42_capital_humano.py — capital humano y retorno a la educación: Becker y Mincer (sección XI).

Acemoglu, Lectures in Labor Economics, 1.5 (versión del modelo de Mincer): quien estudia S años sale con capital humano η(S) y
después su ingreso crece al ritmo g_h con la experiencia y g_w con los salarios. Elige S para maximizar
  V(S) = η(S)·w(0)·exp[−(r + ν − g_w)·S]/(r + ν − g_h − g_w)                     (1.9)
  óptimo: η'(S)/η(S) = r + ν − g_w                                               (1.10)
η(S) = e^{φ(S)} con φ lineal a tramos, la de Hall y Jones según Romer: pendientes 0,134 (hasta 4 años), 0,101 (hasta 8) y 0,068.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_CORTES = (4.0, 8.0)


def _phi(p, S):
    """ln η(S)."""
    S = np.asarray(S, float)
    return (p["f1"] * np.minimum(S, 4.0) + p["f2"] * np.clip(S - 4.0, 0, 4.0) + p["f3"] * np.maximum(S - 8.0, 0))


def _costo(p):
    return p["r"] + p["nu"] - p["gw"]


def _optimo(p):
    """Los años que maximizan V: se sigue estudiando mientras el rendimiento del tramo supere el costo."""
    c, S = _costo(p), 0.0
    for f, fin in ((p["f1"], 4.0), (p["f2"], 8.0), (p["f3"], p["Smax"])):
        if f > c:
            S = fin
    return min(S, p["Smax"])


def _valor(p, S):
    """V(S)/w(0), la ecuación (1.9)."""
    return np.exp(_phi(p, S) - _costo(p) * np.asarray(S, float)) / (p["r"] + p["nu"] - p["gh"] - p["gw"])


def _resultados(p):
    S = _optimo(p)
    return {"años de estudio S*": S, "costo de un año más (r + ν − g_w)": _costo(p),
            "ingreso al salir, respecto de no estudiar": float(np.exp(_phi(p, S))),
            "aumento medio del ingreso por año estudiado (%)": 100 * float(_phi(p, S)) / S if S > 0 else 0.0,
            "valor de toda la vida, respecto de no estudiar": float(_valor(p, S) / _valor(p, 0.0)),
            "aumento del ingreso por año de experiencia (%)": 100 * p["gh"], "vida esperada (años)": 1 / p["nu"]}


def _curvas(p):
    S, c = _optimo(p), _costo(p)
    fin = p["Smax"]
    x = np.array([0, 4, 4, 8, 8, max(fin, 8.0)])
    y = np.array([p["f1"], p["f1"], p["f2"], p["f2"], p["f3"], p["f3"]])
    return {"lineas": {"rendimiento $\\eta'(S)/\\eta(S)$": (x, y, config.AZUL2),
                       "costo $r + \\nu - g_w$": (np.array([0, x[-1]]), np.array([c, c]), config.ROJO)},
            "equilibrio": (S, c),
            "anotacion": (f"S* = {S:.0f} años;  gana {float(np.exp(_phi(p, S))):.2f} veces lo de no estudiar\n"
                          f"valor de toda la vida: {float(_valor(p, S) / _valor(p, 0.0)):.2f} veces")}


def _ecuaciones_calibradas(p):
    S, c = _optimo(p), _costo(p)
    return [f"$r + \\nu - g_w = {p['r']:.3f} + {p['nu']:.3f} - {p['gw']:.3f} = {c:.3f}$",
            f"$\\frac{{\\eta'(S)}}{{\\eta(S)}} = {p['f1']:.3f} \\;(S<4), \\quad {p['f2']:.3f} \\;(4<S<8), \\quad {p['f3']:.3f} \\;(S>8)$",
            f"$S^* = {S:.1f}, \\quad \\ln \\eta(S^*) = {float(_phi(p, S)):.3f}$"]


_P0 = {"r": 0.10, "nu": 0.02, "gw": 0.02, "gh": 0.02, "f1": 0.134, "f2": 0.101, "f3": 0.068, "Smax": 16.0}


def _v_calibracion():
    """Las cifras de la obra: r = 0,10, ν = 0,02 y g_w = 0,02 dan un costo de 0,10 y 50 años de vida esperada."""
    r = _resultados(_P0)
    return abs(_costo(_P0) - 0.10) < 1e-12 and r["vida esperada (años)"] == 50 and r["años de estudio S*"] == 8, \
        f"costo {_costo(_P0):.2f}, vida {r['vida esperada (años)']:.0f} años; S* = {r['años de estudio S*']:.0f}"


def _v_integral():
    """(1.9) es la integral (1.8): se integra numéricamente exp(−(r+ν)t)·w(t)·h(t) desde S."""
    peor = 0.0
    for S in (0.0, 3.0, 8.0, 14.0):
        t = np.linspace(S, S + 500, 500001)
        f = np.exp(-(_P0["r"] + _P0["nu"]) * t + _P0["gw"] * t + float(_phi(_P0, S)) + _P0["gh"] * (t - S))
        v = float(((f[1:] + f[:-1]) / 2).sum() * (t[1] - t[0]))
        peor = max(peor, abs(v - float(_valor(_P0, S))) / v)
    return peor < 1e-6, f"diferencia relativa máxima {peor:.1e}"


def _v_optimo():
    """S* maximiza V: malla de años en 300 economías al azar."""
    rng, peor = np.random.default_rng(19), 0.0
    for _ in range(300):
        p = dict(_P0, r=rng.uniform(.06, .2), nu=rng.uniform(.01, .05), gw=rng.uniform(0, .03), gh=rng.uniform(0, .03),
                 f1=rng.uniform(.11, .18), f2=rng.uniform(.07, .11), f3=rng.uniform(.03, .07), Smax=float(rng.integers(8, 22)))
        S = np.linspace(0, p["Smax"], 22001)
        peor = max(peor, float(_valor(p, S).max() / _valor(p, _optimo(p))) - 1)
    return peor < 1e-9, f"ganancia relativa máxima de estudiar otros años: {peor:.1e}"


def _v_mincer():
    """La ecuación de Mincer (1.12): con ingresos del modelo, la regresión de ln W en estudios (4 a 8 años) y experiencia da 0,101 y g_h."""
    rng = np.random.default_rng(20)
    S, ex = rng.uniform(4, 8, 5000), rng.uniform(0, 30, 5000)
    y = _phi(_P0, S) + _P0["gh"] * ex
    X = np.column_stack([np.ones(5000), S, ex])
    b = np.linalg.solve(X.T @ X, X.T @ y)
    ruido = y + 0.4 * rng.standard_normal(5000)
    br = np.linalg.solve(X.T @ X, X.T @ ruido)
    ee = np.sqrt(0.16 * np.diag(np.linalg.inv(X.T @ X)))
    return np.allclose(b[1:], [0.101, 0.02]) and np.all(np.abs(br[1:] - [0.101, 0.02]) < 4 * ee[1:]), \
        f"γ_s = {b[1]:.3f} y γ_e = {b[2]:.3f}; con ruido {br[1]:.3f} y {br[2]:.3f} (a menos de 4 errores estándar)"


MODELO = Modelo(
    id="u42", nivel=11, nombre="Capital humano y retorno a la educación (Becker y Mincer)",
    xlabel="Años de estudio ($S$)", ylabel="Rendimiento y costo de un año más",
    parametros=[
        Parametro("r", _P0["r"], 0.06, 0.20, 0.01, "Tasa de interés (r)", grupo="costo de estudiar", unidad="por año",
                  definicion="lo que rinde el dinero que se deja de ganar por estudiar"),
        Parametro("nu", _P0["nu"], 0.01, 0.05, 0.005, "Probabilidad de morir en el año (ν)", grupo="costo de estudiar", unidad="por año",
                  definicion="con 0,02 se esperan 50 años de vida; cuanto mayor, menos tiempo para recuperar lo invertido"),
        Parametro("gw", _P0["gw"], 0, 0.03, 0.005, "Crecimiento de los salarios (g_w)", grupo="costo de estudiar", unidad="por año",
                  definicion="cuánto sube al año el salario de un mismo capital humano"),
        Parametro("gh", _P0["gh"], 0, 0.03, 0.005, "Aprendizaje en el trabajo (g_h)", grupo="rendimiento", unidad="por año",
                  definicion="cuánto crece el capital humano con cada año de experiencia"),
        Parametro("f1", _P0["f1"], 0.11, 0.18, 0.001, "Rendimiento de los primeros 4 años", grupo="rendimiento", unidad="por año",
                  definicion="aumento proporcional del ingreso por cada año hasta el cuarto"),
        Parametro("f2", _P0["f2"], 0.07, 0.11, 0.001, "Rendimiento de los años 5 a 8", grupo="rendimiento", unidad="por año",
                  definicion="aumento proporcional del ingreso por cada año del quinto al octavo"),
        Parametro("f3", _P0["f3"], 0.03, 0.07, 0.001, "Rendimiento desde el año 9", grupo="rendimiento", unidad="por año",
                  definicion="aumento proporcional del ingreso por cada año después del octavo"),
        Parametro("Smax", _P0["Smax"], 8, 22, 1, "Años que ofrece el sistema educativo", grupo="rendimiento", unidad="años",
                  definicion="no se puede estudiar más que esto"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Hasta cuándo conviene estudiar, y por qué el ingreso sube con los años de estudio a un ritmo casi constante?",
        contexto="Schultz, Becker y Mincer trataron la educación como una inversión: cuesta lo que se deja de ganar y rinde mayores ingresos. "
                 "Mincer (1974) obtuvo de ahí la ecuación de salarios más usada en economía laboral.",
        autores="Becker (1964), Mincer (1974); exposición de Acemoglu; las pendientes son de Hall y Jones (1999).",
        supuestos=["Mercado de capitales perfecto: la decisión de estudiar maximiza el valor de los ingresos de toda la vida.",
                   "Se estudia a tiempo completo y después se trabaja; el único costo es lo que se deja de ganar.",
                   "Horizonte infinito con probabilidad constante de morir.",
                   "El rendimiento de cada año cae por tramos y es igual para todos."],
        variables=[("S", "años de estudio — endógena"), ("r, ν, g_w", "interés, mortalidad y crecimiento salarial — exógenos"),
                   ("g_h, φ(S)", "aprendizaje en el trabajo y rendimiento de estudiar — exógenos")],
        ecuaciones=[Ecuacion("\\max_S\\; \\frac{\\eta(S)\\, w(0)\\, e^{-(r + \\nu - g_w) S}}{r + \\nu - g_h - g_w}", "valor de estudiar S años",
                             "más estudio sube el ingreso, pero lo retrasa",
                             Fuente(194, "12", 18, "is strictly concave. There"), "(1.9)", relacion="literal"),
                    Ecuacion("\\frac{\\eta'(S^*)}{\\eta(S^*)} = r + \\nu - g_w", "cuándo dejar de estudiar",
                             "cuando un año más sube el ingreso justo lo que cuesta esperar",
                             Fuente(194, "12", 18, "shows that higher interest rates and higher values of"), "(1.10)", relacion="literal"),
                    Ecuacion("\\eta(S) = e^{\\phi(S)}, \\quad \\phi' = 0.134\\;(S<4),\\; 0.101\\;(4<S<8),\\; 0.068\\;(S>8)", "capital humano según los años",
                             "cada año sube el ingreso, y cada vez menos",
                             Fuente(378, "158", 180, "piecewise linear function with a slope of 0.134 for E below 4 years"), "s. n.", relacion="literal",
                             notacion="E → S; e^{φ(E)} por trabajador → η(S)"),
                    Ecuacion("\\ln W = \\mathrm{constante} + \\gamma_s\\, S + \\gamma_e\\, \\mathrm{experiencia}", "ecuación de Mincer",
                             "en un corte transversal, el logaritmo del ingreso es lineal en los años de estudio y de experiencia",
                             Fuente(194, "13", 19, "Written differently, we have the following cross"), "(1.12)", relacion="literal"),
                    Ecuacion("\\gamma_s = \\phi'(S), \\quad \\gamma_e = g_h", "qué miden sus coeficientes",
                             "el rendimiento de un año en ese tramo y el aprendizaje en el trabajo",
                             Fuente(194, "12", 18, "Taking logs and using equation"), "s. n.", relacion="algebra",
                             pasos="de W = exp(g_w t)·exp(g_h(t − S))·η(S), con η = e^{φ(S)}: ln W = g_w t + φ(S) + g_h·(t − S), y t − S es la experiencia. La obra sigue con (1.11) y "
                                   "escribe r + ν − g_w en el lugar de φ'(S): son lo mismo en el óptimo (1.10)")],
        derivacion=["\\max_S \\int_S^{\\infty} e^{-(r+\\nu)t}\\, w(t)\\, h(t)\\, dt, \\quad w = w(0)e^{g_w t}, \\; h = \\eta(S)e^{g_h(t-S)}",
                    "= \\max_S \\frac{\\eta(S)\\,w(0)\\,e^{-(r+\\nu-g_w)S}}{r+\\nu-g_h-g_w}",
                    "\\eta'(S^*) = (r + \\nu - g_w)\\,\\eta(S^*)",
                    "\\ln W(S, t) = g_w t + g_h\\,(t - S) + \\phi(S)"],
        intuicion="Un año más de estudio cuesta el ingreso de ese año. Solo compensa si sube todos los ingresos futuros en una proporción mayor que "
                  "la tasa a la que se descuentan. Por eso se estudia más si el interés es bajo, si se espera vivir más o si los salarios crecen.",
        equilibrio="Donde la escalera de rendimientos cruza el costo. Si el costo está por debajo de todos los rendimientos, se estudia todo lo que el "
                   "sistema ofrece; si está por encima, nada.",
        limitaciones=["La obra supone η(S) suave y cóncava; con los tramos de Hall y Jones lo que cae es el rendimiento η'/η, y el óptimo está en el salto en que cruza al costo.",
                      "Con crédito imperfecto, la decisión depende también de lo que gana la familia.",
                      "Si los más capaces estudian más, la ecuación de Mincer mezcla capacidad y estudio.",
                      "El título puede valer como señal y no por lo que enseña.",
                      "Las pendientes resumen estudios de muchos países; no son datos del Perú, y los años máximos son ilustrativos."],
        evolucion="Si la educación solo informa y no enseña, es una señal (u25). Como factor de la producción agregada está en el modelo de Solow "
                  "ampliado de macroeconomía.",
        fuentes=[Fuente(194, "11", 17, "presented here is a version of Mincer’s (1974) seminal contribution", "el modelo"),
                 Fuente(194, "13", 19, "we should expect an estimate of", "la calibración r = 0,10, ν = 0,02, g_w = 0,02"),
                 Fuente(378, "158", 180, "crease in earnings from an additional year of schooling falls as the amount", "rendimiento decreciente por tramos")],
        graficos=[FuenteGrafica("deriva", Fuente(194, "12", 18, "shows that higher interest rates and higher values of", "las dos partes de la condición"),
                                "(1.10)", "años de estudio en el horizontal; tasas por año en el vertical",
                                "la parte izquierda de (1.10), con la φ(S) a tramos de Hall y Jones, y la derecha, constante; su cruce es S*",
                                busqueda=[194, 1523, 378, 794, 727])],
    ),
    escenarios=[
        Escenario("interes_alto", "la tasa de interés sube a 15 %", {"r": 0.15},
                  "Esperar cuesta más de lo que rinde hasta el primer año de estudio: no conviene estudiar.",
                  cadena=["↑r", "↑ costo de retrasar los ingresos", "costo sobre toda la escalera", "S* = 0"],
                  fuente=Fuente(194, "12", 18, "shows that higher interest rates and higher values of")),
        Escenario("vida_corta", "se espera vivir 20 años en vez de 50", {"nu": 0.05},
                  "Con menos tiempo para recuperar lo invertido, solo compensan los primeros cuatro años.",
                  cadena=["↑ν", "menos años para cobrar", "↑ costo", "S* baja de 8 a 4"],
                  fuente=Fuente(194, "12", 18, "shorter planning horizons) reduce human capital investments")),
        Escenario("interes_bajo", "la tasa de interés baja a 6 %", {"r": 0.06},
                  "El costo de esperar queda por debajo de todos los rendimientos: se estudia todo lo que el sistema ofrece.",
                  cadena=["↓r", "↓ costo", "por debajo de toda la escalera", "S* = máximo"],
                  fuente=Fuente(194, "12", 18, "shows that higher interest rates and higher values of")),
    ],
    verificaciones=[
        Verificacion("la calibración de la obra: 0,10 y 50 años", _v_calibracion),
        Verificacion("(1.9) es la integral (1.8)", _v_integral),
        Verificacion("S* maximiza el valor (malla, 300 economías)", _v_optimo),
        Verificacion("la ecuación de Mincer por regresión", _v_mincer),
    ],
)

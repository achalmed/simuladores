"""simuladores/econometria/modelos/nivel_12/r36_regresion_discontinua.py — regresión discontinua nítida y difusa (sección XII).

Diseño de Cameron y Trivedi (25.6) y Wooldridge (21.5): una variable S decide el tratamiento en un corte S̄.
  y = β + αD + k(S) + u,   k(S) = β₁(S − S̄) + β₂(S − S̄)² + β₃(S − S̄)³   (polinomio centrado en el corte; aquí β₂ = 0)
  nítida: D = 1[S ≥ S̄];   difusa: P(D = 1|S) salta de p₀ a p₁ en el corte, y D puede ir con u (ρ).
El efecto en el corte es el salto de la media de y entre el salto de la probabilidad, con una recta a cada lado usando solo
lo que está a menos de h del corte.
"""

import math
from functools import lru_cache
from statistics import NormalDist

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_A, _B, _C = 1.0, 5.4, 2.7                # soporte de S y corte (los de la figura 25.1, a ojo)
_NIVEL, _PEND = 7.2, 1.8                  # y en el corte sin tratamiento y pendiente
_INV = NormalDist().inv_cdf


def _muestras(p, R, n, semilla):
    """(S, D, y) de R × n: D = 1 si v < Φ⁻¹(p_lado), con Corr(v, u) = −ρ."""
    rng = np.random.default_rng(semilla)
    S = _A + (_B - _A) * rng.random((R, n))
    u, e = rng.standard_normal((2, R, n))
    v = -p["rho"] * u + math.sqrt(1 - p["rho"] ** 2) * e
    z0, z1 = (_INV(min(max(q, 1e-12), 1 - 1e-12)) for q in (p["p0"], p["p1"]))
    D = v < np.where(S >= _C, z1, z0)
    x = S - _C
    return S, D, _NIVEL + p["alfa"] * D + _PEND * x + p["k3"] * x ** 3 + u


def _lado(x, y, w):
    """(constante, pendiente) de la recta de y sobre x con pesos 0/1, por réplica."""
    s = w.sum(axis=1) + 1e-9
    mx, my = (w * x).sum(axis=1) / s, (w * y).sum(axis=1) / s
    dx = (x - mx[:, None]) * w
    b = (dx * y).sum(axis=1) / ((dx * x).sum(axis=1) + 1e-9)
    return my - b * mx, b


def _rd(S, D, y, h):
    """(salto de y, salto de D, efecto, (a₀, b₀, a₁, b₁)) con rectas locales a cada lado."""
    x = S - _C
    wi, wd = ((x < 0) & (x > -h)).astype(float), ((x >= 0) & (x < h)).astype(float)
    a0, b0 = _lado(x, y, wi)
    a1, b1 = _lado(x, y, wd)
    f0, f1 = _lado(x, D.astype(float), wi)[0], _lado(x, D.astype(float), wd)[0]
    prim = f1 - f0
    return a1 - a0, prim, (a1 - a0) / np.where(np.abs(prim) < 0.02, 0.02, prim), (a0, b0, a1, b1)


@lru_cache(maxsize=48)
def _simular(alfa, k3, p0, p1, rho, h, n):
    p = {"alfa": alfa, "k3": k3, "p0": p0, "p1": p1, "rho": rho}
    R = _mc.reps(400, n, 120_000, 200)
    S, D, y = _muestras(p, R, n, _mc.SEMILLA + 36)
    salto, prim, ef, rectas = _rd(S, D, y, h)
    nt = np.maximum(D.sum(axis=1), 1)
    ing = (y * D).sum(axis=1) / nt - (y * ~D).sum(axis=1) / np.maximum((~D).sum(axis=1), 1)
    X = np.column_stack([np.ones(n), D[0], S[0] - _C])
    mco = np.empty(min(R, 200))
    for r in range(len(mco)):
        X[:, 1], X[:, 2] = D[r], S[r] - _C
        mco[r] = np.linalg.solve(X.T @ X, X.T @ y[r])[1]
    q = np.percentile(ef, [25, 50, 75])
    return {"S": S[0], "y": y[0], "rectas": tuple(float(v[0]) for v in rectas), "salto": float(salto[0]), "prim": float(prim[0]), "ef": float(ef[0]),
            "media": float(q[1]), "sd": float((q[2] - q[0]) / 1.349), "ing": float(ing.mean()), "mco": float(mco.mean()),
            "enh": float(np.mean(np.abs(S - _C) < h) * n)}


def _sim(p):
    return _simular(*(float(p[k]) for k in ("alfa", "k3", "p0", "p1", "rho", "h")), int(round(p["n"])))


def _resultados(p):
    s = _sim(p)
    return {"efecto verdadero en el corte α": p["alfa"], "efecto estimado (centro de las muestras)": s["media"],
            "dispersión del efecto estimado": s["sd"], "efecto estimado en esta muestra": s["ef"], "salto de y en esta muestra": s["salto"],
            "salto de la probabilidad en esta muestra": s["prim"], "diferencia de medias ingenua": s["ing"], "MCO con S lineal en toda la muestra": s["mco"],
            "observaciones dentro de la ventana": s["enh"]}


def _curvas(p):
    s = _sim(p)
    a0, b0, a1, b1 = s["rectas"]
    h = p["h"]
    xi, xd = np.linspace(max(_A, _C - h), _C, 20), np.linspace(_C, min(_B, _C + h), 20)
    g = np.linspace(_A, _B, 221)
    x = g - _C
    m = _NIVEL + p["alfa"] * np.where(g >= _C, p["p1"], p["p0"]) + _PEND * x + p["k3"] * x ** 3
    m = np.where(np.abs(x) < (_B - _A) / 440, np.nan, m)
    muestra = slice(None, None, max(1, len(s["S"]) // 200))
    nube = [(float(u), float(v), "") for u, v in zip(s["S"][muestra], s["y"][muestra])]
    return {"lineas": {"recta por debajo del corte": (xi, a0 + b0 * (xi - _C), config.ROJO), "recta por encima del corte": (xd, a1 + b1 * (xd - _C), config.VERDE),
                       "media verdadera de y": (g, m, config.GRIS)},
            "puntos": nube,
            "anotacion": (f"salto de y {s['salto']:.2f};  salto de la probabilidad {s['prim']:.2f}\n"
                          f"efecto estimado {s['ef']:.2f} (verdadero {p['alfa']:.1f})\n"
                          f"ventana h = {h:.1f}:  centro {s['media']:.2f}, dispersión {s['sd']:.2f}")}


def _ecuaciones_calibradas(p):
    s = _sim(p)
    return [f"y = {_NIVEL:.1f} + {p['alfa']:.1f}\\,D + {_PEND:.1f}\\,(S - {_C:.1f}) + {p['k3']:.2f}\\,(S - {_C:.1f})^3 + u",
            f"P(D=1|S): \\quad {p['p0']:.2f} \\; (S < {_C:.1f}), \\quad {p['p1']:.2f} \\; (S \\geq {_C:.1f})",
            f"\\hat\\tau_c = \\frac{{{s['salto']:.3f}}}{{{s['prim']:.3f}}} = {s['ef']:.3f}"]


_P0 = {"alfa": 4.0, "k3": 0.0, "h": 1.5, "n": 200.0, "p0": 0.0, "p1": 1.0, "rho": 0.0}


def _v_nitida():
    """Nítida con k lineal: insesgada con cualquier ventana, y menos dispersa cuanto más ancha."""
    d = [_simular(4.0, 0.0, 0.0, 1.0, 0.0, h, 400) for h in (0.6, 1.2, 2.4)]
    return all(abs(v["media"] - 4) < 4 * 1.25 * v["sd"] / math.sqrt(300) for v in d) and d[0]["sd"] > d[1]["sd"] > d[2]["sd"], \
        "ventana 0,6; 1,2; 2,4: " + "; ".join(f"{v['media']:.3f} (± {v['sd']:.2f})" for v in d)


def _v_sesgo():
    """Con el polinomio de orden 3, el estimador de ventana h se centra en el salto de las dos rectas poblacionales (proyección numérica), no en α."""
    det, peor = [], 0.0
    for h in (0.6, 1.0, 1.6):
        s = _simular(4.0, 0.5, 0.0, 1.0, 0.0, h, 600)
        x = np.linspace(0, h, 20001)
        m = lambda q: _PEND * q + 0.5 * q ** 3                               # noqa: E731
        arriba, abajo = (np.polynomial.polynomial.polyfit(g * x, m(g * x), 1)[0] for g in (1.0, -1.0))
        teo = float(arriba - abajo)
        peor = max(peor, abs(s["media"] - 4 - teo) / (1.25 * s["sd"] / math.sqrt(200)))
        det.append(f"h = {h}: sesgo {s['media'] - 4:+.3f} (proyección {teo:+.3f})")
    return peor < 4, "; ".join(det)


def _v_vi_local():
    """(21.107) es numéricamente la variable instrumental local de (21.108)."""
    p = dict(_P0, p0=0.2, p1=0.8, rho=0.5)
    S, D, y = _muestras(p, 1, 2000, 361)
    h = 1.2
    ef = float(_rd(S, D, y, h)[2][0])
    x = S[0] - _C
    k = (x > -h) & (x < h)
    x, d, yy, z = x[k], D[0][k].astype(float), y[0][k], (x[k] >= 0).astype(float)
    X, Z = np.column_stack([np.ones_like(x), d, x, z * x]), np.column_stack([np.ones_like(x), z, x, z * x])
    b = np.linalg.solve(Z.T @ X, Z.T @ yy)
    return abs(b[1] - ef) < 1e-6, f"cociente de saltos {ef:.6f} = VI local {b[1]:.6f}"


def _v_difusa():
    """Difusa con D relacionado con u: el cociente de saltos acierta; la diferencia de medias y MCO, no."""
    s = _simular(4.0, 0.0, 0.2, 0.8, 0.6, 1.7, 600)
    return abs(s["media"] - 4) < 4 * 1.25 * s["sd"] / math.sqrt(200) and s["mco"] - 4 > 0.3 and s["ing"] - 4 > 0.5, \
        f"RD {s['media']:.3f} (± {s['sd']:.2f}); MCO {s['mco']:.2f}; diferencia {s['ing']:.2f}; verdadero 4"


def _v_recta():
    """Las rectas por sumas, contra MCO con matrices; y la regresión conjunta (21.102) da el mismo salto."""
    S, D, y = _muestras(_P0, 2, 300, 362)
    sal, _pr, _ef, (a0, b0, a1, b1) = _rd(S, D, y, 1.4)
    x = S[1] - _C
    k = np.abs(x) < 1.4
    w = (x[k] >= 0).astype(float)
    X = np.column_stack([np.ones(k.sum()), w, x[k], w * x[k]])
    b = np.linalg.solve(X.T @ X, X.T @ y[1][k])
    return abs(b[1] - sal[1]) < 1e-6 and abs(b[0] - a0[1]) < 1e-6 and abs(b[2] - b0[1]) < 1e-6, f"salto {sal[1]:.6f} = coeficiente de w {b[1]:.6f}"


_F251 = Fuente(726, "880", 904, "sample generated by the RD design", "la figura del diseño")

MODELO = Modelo(
    id="r36", nivel=12, nombre="Regresión discontinua: lo que salta en el umbral",
    xlabel="Variable de selección (S)", ylabel="Resultado (y)",
    parametros=[
        Parametro("h", _P0["h"], 0.4, 2.7, 0.1, "Ventana h", grupo="estimación", unidad="u. de S", definicion="solo se usan las observaciones a menos de h del corte"),
        Parametro("k3", _P0["k3"], -0.5, 0.5, 0.05, "Curvatura β₃", grupo="proceso generador", unidad="—",
                  definicion="coeficiente del término cúbico del polinomio de S centrado en el corte; con 0 la relación es recta"),
        Parametro("p0", _P0["p0"], 0.0, 0.4, 0.05, "Probabilidad de tratarse por debajo, p₀", grupo="asignación", unidad="proporción",
                  definicion="con 0, nadie por debajo del corte recibe el tratamiento"),
        Parametro("p1", _P0["p1"], 0.6, 1.0, 0.05, "Probabilidad de tratarse por encima, p₁", grupo="asignación", unidad="proporción",
                  definicion="con 1, todos por encima lo reciben (diseño nítido si p₀ = 0)"),
        Parametro("rho", _P0["rho"], -0.8, 0.8, 0.1, "Autoselección ρ", grupo="asignación", unidad="—",
                  definicion="en el diseño difuso, correlación entre querer tratarse y el error del resultado"),
        Parametro("alfa", _P0["alfa"], -2, 6, 0.5, "Efecto α", grupo="proceso generador", unidad="u. de y", definicion="efecto del tratamiento, el mismo para todos"),
        Parametro("n", _P0["n"], 200, 1000, 50, "Observaciones n", grupo="muestra", unidad="observaciones", definicion="tamaño de cada muestra simulada"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si una beca se da a quien pasa de cierto puntaje, ¿qué se aprende comparando a quienes quedaron justo por debajo con los "
                 "que quedaron justo por encima, y cuánto hay que acercarse al corte?",
        contexto="La idea es antigua en psicología y educación y volvió a la economía con Van der Klaauw (2002) y Hahn, Todd y Van der "
                 "Klaauw (2001): cerca del corte, quién queda a cada lado es casi un sorteo.",
        autores="Hahn, Todd y Van der Klaauw (2001); Van der Klaauw (2002); Imbens y Lemieux (2008); según Cameron y Trivedi y Wooldridge.",
        supuestos=["Sin tratamiento, el resultado medio es continuo en el corte.", "Nadie controla con exactitud de qué lado queda.",
                   "El efecto es el mismo para todos; en el diseño difuso, la probabilidad salta en el corte."],
        variables=[("y, D, \\hat\\tau_c", "resultado, tratamiento y efecto estimado en el corte — endógenos"), ("S", "variable de selección — exógena"),
                   ("\\alpha, \\beta_3, p_0, p_1, \\rho", "efecto, curvatura y asignación — exógenos"), ("h", "ventana — la elige quien estima")],
        ecuaciones=[
            Ecuacion("D_i = 1[S_i \\geq \\bar S]", "diseño nítido", "la regla decide por completo quién se trata",
                     Fuente(726, "880", 904, "Because S is the only systematic"), "s. n.", relacion="literal"),
            Ecuacion("y_i = \\beta + \\alpha D_i + k(S_i) + \\varepsilon_i", "resultado", "si se conoce k, la regresión estima α",
                     Fuente(726, "880", 904, "is correctly speciﬁed, the regression will consis"), "(25.57)", relacion="literal"),
            Ecuacion("E[Y_{0i}|X_i] = \\alpha + \\beta_{01}\\tilde X_i + \\beta_{02}\\tilde X_i^2 + \\cdots + \\beta_{0p}\\tilde X_i^p, \\quad \\tilde X_i = X_i - \\bar x", "k(S) no lineal",
                     "un polinomio centrado en el corte, el mismo a los dos lados: aquí p = 3 con el término cuadrático en cero",
                     Fuente(3582, "16", 8, "si modelamos ambas funciones con polinomios de orden p tenemos"), "s. n.", relacion="literal",
                     notacion="X → S; x̄ → S̄; β₀₁ = β₁₁ → β₁; β₀₃ = β₁₃ → β₃"),
            Ecuacion("\\tau_c = \\mu^+(c) - \\mu^-(c)", "efecto en el corte", "el salto de la media al pasar el umbral",
                     Fuente(1203, "956", 987, "Because we can generally estimate"), "(21.98)", relacion="literal", notacion="m⁺(c) → μ⁺(c); c → S̄"),
            Ecuacion("y_i \\; sobre \\; 1, w_i, (x_i - c), w_i(x_i - c), \\quad c - h < x_i < c + h", "regresión lineal local", "una recta a cada lado, solo cerca",
                     Fuente(1203, "956", 987, "We could use the entire data set to run the regression"), "(21.102)", relacion="literal"),
            Ecuacion("\\tau_c = \\frac{\\mu^+(c) - \\mu^-(c)}{F^+(c) - F^-(c)}", "diseño difuso", "el salto del resultado entre el salto de la probabilidad de tratarse",
                     Fuente(1203, "958", 989, "take limits from the right and left and use continuity of"), "(21.106)", relacion="literal", notacion="m → μ"),
        ],
        derivacion=["\\mu^+(c) = \\lim_{x \\downarrow c} E(y|x) = \\mu_0(c) + F^+(c)\\,\\tau_c",
                    "\\mu^-(c) = \\lim_{x \\uparrow c} E(y|x) = \\mu_0(c) + F^-(c)\\,\\tau_c",
                    "\\mu^+(c) - \\mu^-(c) = [F^+(c) - F^-(c)]\\,\\tau_c"],
        intuicion="Quien sacó 2,69 y quien sacó 2,71 son prácticamente iguales; que uno reciba el tratamiento y el otro no es cuestión de "
                  "suerte. Cuanto más se abre la ventana, más datos hay y menos iguales son los comparados. Si al pasar el corte no todos "
                  "se tratan, el salto del resultado se reparte entre los que sí cambiaron.",
        equilibrio="Con k lineal, cualquier ventana es insesgada y conviene la más ancha; con curvatura, abrir la ventana sesga el salto y reduce la dispersión. "
                   "En el diseño nítido de la base la autoselección no cambia nada: la regla decide y S recoge todo (25.56).",
        limitaciones=["Solo mide el efecto en el corte: lejos de él puede ser otro.",
                      "Si la gente manipula la variable de selección, el diseño se rompe.",
                      "En el difuso, si el salto de la probabilidad es pequeño, el cociente es muy impreciso (instrumento débil, r17).",
                      "Corte, niveles y pendiente se leen a ojo de la figura, que no imprime el proceso generador; los coeficientes del polinomio son ilustrativos."],
        evolucion="Es el experimento de r33 en un punto; el difuso es una variable instrumental (r16). Si no hay corte sino antes y después, r35.",
        fuentes=[_F251, Fuente(726, "881", 905, "The main intuition is that the sample of individuals in the small neighborhood", "por qué vale cerca del corte"),
                 Fuente(1203, "958", 989, "is numerically identical to the local IV estimator of", "la variable instrumental local"),
                 Fuente(3582, "15", 7, "incluyendo términos cuadráticos, cúbicos, etc", "la relación no lineal")],
        graficos=[FuenteGrafica("reproduce", _F251, "Figure 25.1", "variable de selección S en el horizontal y resultado en el vertical",
                                "los puntos, la recta de los no tratados y la de los tratados a cada lado del corte; se añade la media verdadera (25.57)")],
    ),
    escenarios=[
        Escenario("difusa", "diseño difuso: p₀ = 0,2 y p₁ = 0,8, con autoselección (ρ = 0,6)", {"p0": 0.2, "p1": 0.8, "rho": 0.6},
                  "El salto de y es solo el 60 % del efecto; al dividir entre el salto de la probabilidad se recupera. La comparación de tratados con no tratados exagera, porque se tratan los que iban a salir mejor.",
                  cadena=["p₁ − p₀ = 0,6", "salto de y = 0,6·α", "cociente de saltos = α", "MCO sesgado por la autoselección"],
                  fuente=Fuente(726, "882", 906, "We can still exploit the discontinuity in the selection rule to identify the treat")),
        Escenario("ventana_ancha", "hay curvatura (β₃ = 0,5) y la ventana es muy ancha", {"k3": 0.5, "h": 2.7},
                  "Las rectas no siguen la curva y el salto estimado se aleja del verdadero, aunque parezca muy preciso.",
                  cadena=["β₃ ≠ 0", "↑h", "recta mal ajustada en el borde", "↑ sesgo, ↓ dispersión"],
                  fuente=Fuente(726, "881", 905, "Increasing the interval around the cutoff will bias the estimate of the treat")),
        Escenario("ventana_estrecha", "la misma curvatura con una ventana de 0,6", {"k3": 0.5, "h": 0.6},
                  "El sesgo casi desaparece, pero quedan pocas observaciones y la dispersión se multiplica.",
                  cadena=["↓h", "casi lineal dentro de la ventana", "↓ sesgo", "↓ observaciones, ↑ dispersión"],
                  fuente=Fuente(1203, "956", 987, "bias when h is large versus a smaller variance")),
        Escenario("no_linealidad", "el tratamiento no hace nada, pero la relación es curva y la ventana, ancha (α = 0; β₃ = 0,5; h = 2,7)",
                  {"alfa": 0.0, "k3": 0.5, "h": 2.7},
                  "Las dos rectas dan un salto grande donde la media verdadera es continua: lo que parece una discontinuidad es solo una relación no lineal.",
                  cadena=["α = 0", "media continua y curva", "rectas mal ajustadas en el borde", "salto aparente"],
                  fuente=Fuente(3582, "18", 10, "se observa que lo que parece una discontinuidad no es mas que simplemente un")),
    ],
    verificaciones=[
        Verificacion("nítida con k lineal: insesgada", _v_nitida),
        Verificacion("sesgo con curvatura = salto de las rectas poblacionales", _v_sesgo),
        Verificacion("cociente de saltos = VI local (21.108)", _v_vi_local),
        Verificacion("difusa con autoselección", _v_difusa),
        Verificacion("rectas por sumas = regresión (21.102)", _v_recta),
    ],
)

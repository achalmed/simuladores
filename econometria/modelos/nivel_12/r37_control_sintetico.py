"""simuladores/econometria/modelos/nivel_12/r37_control_sintetico.py — control sintético (sección XII).

Datos simulados de Adams (11.2.3): modelo de factores convexo, Y = FΛ + E, con tres factores uniformes en (0, 3), cargas
positivas que suman uno y ruido normal. La unidad 1 recibe el tratamiento desde T0 + 1. El control sintético resuelve (11.8):
  min Σ_{t ≤ T0} (y_1t − Σ_j ω_j·y_jt)²   sujeto a ω_j ≥ 0, Σ ω_j = 1
y el efecto es τ̂_1t = Y_1t − Σ_j w_j*·Y_jt. Se compara con el promedio de los donantes y con MCO sin restricciones (11.6); la
inferencia es por placebos: cada donante se trata como si fuera la unidad tratada.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_POST, _K, _JMAX, _TMAX = 5, 3, 40, 35


@lru_cache(maxsize=32)
def _crudo(semilla):
    """(F, Λ, E estándar) del diseño: 35 periodos, 3 factores, 41 unidades (la 0 es la tratada)."""
    rng = np.random.default_rng(_mc.SEMILLA + 3700 + semilla)
    F = 3 * rng.random((_TMAX, _K))
    L = np.exp(rng.standard_normal((_K, _JMAX + 1)))
    return F, L / L.sum(0), rng.standard_normal((_TMAX, _JMAX + 1))


def _datos(p):
    J, T0 = int(round(p["J"])), int(round(p["T0"]))
    F, L, E = _crudo(int(round(p["muestra"])))
    Y = (F @ L + p["sigma"] * E)[_TMAX - _POST - T0:, :J + 1].copy()
    Y[:, 0] += p["fuera"]
    Y[T0:, 0] += p["tau"]
    return Y, T0, J


def _simplex(X, y):
    """Pesos no negativos que suman uno y minimizan ||y − Xw||², por conjuntos activos sobre las condiciones de Kuhn y Tucker."""
    n = X.shape[1]
    G = X.T @ X
    G[np.diag_indices(n)] += 1e-9 * np.trace(G) / n
    c = X.T @ y
    P = [int(np.argmin(np.diag(G) - 2 * c))]
    w = np.zeros(n)
    w[P[0]] = 1.0
    for _ in range(20 * n):
        while True:
            m = len(P)
            A = np.ones((m + 1, m + 1))
            A[:m, :m], A[m, m] = G[np.ix_(P, P)], 0.0
            s = np.linalg.solve(A, np.append(c[P], 1.0))[:m]
            if s.min() > -1e-12:
                w[:] = 0.0
                w[P] = np.maximum(s, 0.0)
                break
            v = w[P]
            neg = s < 0
            a = float(np.min(v[neg] / (v[neg] - s[neg])))
            v = v + a * (s - v)
            w[P] = np.maximum(v, 0.0)
            malos = [P[i] for i in range(m) if neg[i] and v[i] < 1e-12]
            for j in malos or [P[int(np.argmin(v))]]:
                w[j] = 0.0
                P.remove(j)
        g = G @ w - c
        mu = float(np.mean(g[P]))
        libre = [j for j in range(n) if j not in P]
        if not libre:
            break
        j = libre[int(np.argmin(g[libre]))]
        if g[j] >= mu - 1e-9 * (1 + abs(mu)):
            break
        P.append(j)
    return w / w.sum()


def _rmspe(e):
    return math.sqrt(float(np.mean(e ** 2)))


@lru_cache(maxsize=64)
def _analisis(tau, sigma, J, T0, fuera, muestra):
    Y, T0, J = _datos(dict(tau=tau, sigma=sigma, J=J, T0=T0, fuera=fuera, muestra=muestra))
    D = Y[:, 1:]
    w = _simplex(D[:T0], Y[:T0, 0])
    sint = D @ w
    b = np.linalg.lstsq(np.column_stack([np.ones(T0), D[:T0]]), Y[:T0, 0], rcond=None)[0]
    mco = np.column_stack([np.ones(len(Y)), D]) @ b
    brecha = Y[:, 0] - sint
    razon = [_rmspe(brecha[T0:]) / max(_rmspe(brecha[:T0]), 1e-3)]
    for j in range(J):
        otros = np.delete(D, j, axis=1)
        e = D[:, j] - otros @ _simplex(otros[:T0], D[:T0, j])
        razon.append(_rmspe(e[T0:]) / max(_rmspe(e[:T0]), 1e-3))
    return Y, w, sint, mco, np.array(razon)


def _de(p):
    return _analisis(float(p["tau"]), float(p["sigma"]), int(round(p["J"])), int(round(p["T0"])), float(p["fuera"]), int(round(p["muestra"])))


def _resultados(p):
    Y, w, sint, mco, razon = _de(p)
    T0, y = int(round(p["T0"])), Y[:, 0]
    prom = Y[:, 1:].mean(1)
    return {"efecto medio: control sintético": float(np.mean((y - sint)[T0:])),
            "efecto medio: frente al promedio de donantes": float(np.mean((y - prom)[T0:])),
            "efecto medio: MCO sin restricciones": float(np.mean((y - mco)[T0:])),
            "RMSPE antes": _rmspe((y - sint)[:T0]), "RMSPE después": _rmspe((y - sint)[T0:]), "razón después/antes": float(razon[0]),
            "valor-p por placebos": float(np.mean(razon >= razon[0] - 1e-12)), "donantes con peso": float(np.sum(w > 0.01))}


def _curvas(p):
    Y, w, sint, mco, razon = _de(p)
    T0 = int(round(p["T0"]))
    t = np.arange(1, len(Y) + 1.0)
    r = _resultados(p)
    lo, hi = min(Y[:, 0].min(), sint.min()) - 0.05, max(Y[:, 0].max(), sint.max()) + 0.05
    return {"lineas": {"unidad tratada": (t, Y[:, 0], config.AZUL2), "unidad sintética": (t, sint, config.ROJO),
                       "intervención": (np.full(2, T0 + 0.5), np.array([lo, hi]), config.GRIS)},
            "anotacion": (f"efecto: sintético {r['efecto medio: control sintético']:.2f}; MCO {r['efecto medio: MCO sin restricciones']:.2f};"
                          f" verdadero {p['tau']:.2f}\n"
                          f"RMSPE antes {r['RMSPE antes']:.3f}; {r['donantes con peso']:.0f} donantes con peso\n"
                          f"valor-p por placebos {r['valor-p por placebos']:.3f}")}


def _ecuaciones_calibradas(p):
    Y, w, sint, mco, razon = _de(p)
    r = _resultados(p)
    top = np.argsort(-w)[:3]
    return ["\\hat Y_{1t}^N = " + " + ".join(f"{w[j]:.2f}\\,Y_{{{j + 2},t}}" for j in top if w[j] > 0.005) + " + \\ldots",
            f"RMSPE = {r['RMSPE antes']:.3f} \\; (antes), \\quad {r['RMSPE después']:.3f} \\; (después)",
            f"\\hat\\tau = {r['efecto medio: control sintético']:.3f} \\quad (\\tau = {p['tau']:.2f})"]


_P0 = {"tau": -0.4, "sigma": 0.1, "J": 20.0, "T0": 30.0, "fuera": 0.0, "muestra": 1.0}


def _v_optimo():
    """Los pesos cumplen Kuhn-Tucker y ninguna de 20 000 combinaciones al azar mejora el ajuste; con la tratada igual a un donante, peso 1."""
    peor, gana = 0.0, -np.inf
    rng = np.random.default_rng(371)
    for s in (1, 2, 3):
        Y, T0, J = _datos(dict(_P0, muestra=float(s), J=12.0))
        X, y = Y[:T0, 1:], Y[:T0, 0]
        w = _simplex(X, y)
        g = X.T @ (X @ w - y)
        mu = float(g @ w)
        peor = max(peor, abs(w.sum() - 1), -w.min(), float((mu - g).max()), float(np.abs((g - mu)[w > 1e-8]).max()))
        W = rng.dirichlet(np.full(J, 0.3), 20000)
        gana = max(gana, float(np.sum((y - X @ w) ** 2) - np.min(np.sum((y - W @ X.T) ** 2, axis=1))))
    w = _simplex(X, X[:, 4])
    return peor < 1e-5 and gana <= 1e-9 and w[4] > 1 - 1e-6, f"Kuhn-Tucker: {peor:.1e}; mejor sorteo − óptimo ≥ {-gana:.4f}; peso propio {w[4]:.6f}"


def _v_formula_factores():
    """Sin ruido y con los pesos de los factores conocidos, ŷ₁ = Y₋₁Λ′(ΛΛ′)⁻¹λ₁ (11.17) reproduce la unidad, y el sintético también."""
    F, L, E = _crudo(2)
    Y = F @ L
    w = L[:, 1:].T @ np.linalg.solve(L[:, 1:] @ L[:, 1:].T, L[:, 0])
    a = float(np.abs(Y[:, 1:] @ w - Y[:, 0]).max())
    s = _simplex(Y[:30, 1:], Y[:30, 0])
    b = float(np.abs(Y[:, 1:] @ s - Y[:, 0]).max())
    return a < 1e-12 and b < 0.02, f"(11.17): error {a:.1e}; sintético: {b:.1e} en los 35 periodos"


def _v_insesgado():
    """En 20 muestras con buen ajuste, el efecto medio estimado es −0,4 con su error estándar; el promedio de donantes falla más."""
    r = [_resultados(dict(_P0, muestra=float(s))) for s in range(1, 21)]
    v = np.array([k["efecto medio: control sintético"] for k in r])
    u = np.array([k["efecto medio: frente al promedio de donantes"] for k in r])
    z = abs(v.mean() + 0.4) / (v.std(ddof=1) / math.sqrt(20))
    return z < 4 and _rmspe(v + 0.4) < 0.5 * _rmspe(u + 0.4), f"media {v.mean():.3f} (|z| {z:.1f}); error cuadrático: sintético {_rmspe(v + 0.4):.3f}, promedio {_rmspe(u + 0.4):.3f}"


def _v_sobreajuste():
    """Con T0 = 5, 40 donantes y ruido, el ajuste previo es mucho mejor que el error posterior de los placebos."""
    a = np.median([_de(dict(_P0, tau=0.0, T0=5.0, J=40.0, sigma=0.3, muestra=float(s)))[4] for s in range(1, 9)])
    b = np.median([_de(dict(_P0, tau=0.0, T0=30.0, J=10.0, sigma=0.3, muestra=float(s)))[4] for s in range(1, 9)])
    return a > 2 and b < a / 1.5, f"razón posterior/anterior mediana sin efecto: T0 = 5 y J = 40: {a:.1f}; T0 = 30 y J = 10: {b:.2f}"


_F7 = Fuente(3585, "7", 7, "California vs. California Sintético (Abadie, Diamond, and", "la unidad tratada y la sintética")

MODELO = Modelo(
    id="r37", nivel=12, nombre="Control sintético: un contrafactual hecho de retazos",
    xlabel="Periodo", ylabel="Resultado ($Y$)",
    parametros=[
        Parametro("tau", _P0["tau"], -1, 1, 0.05, "Efecto verdadero τ", grupo="proceso generador", unidad="u. de Y",
                  definicion="lo que cambia el resultado de la unidad tratada desde la intervención"),
        Parametro("sigma", _P0["sigma"], 0.02, 0.6, 0.02, "Desviación del ruido σ", grupo="proceso generador", unidad="u. de Y",
                  definicion="dispersión de lo que no explican los factores comunes"),
        Parametro("fuera", _P0["fuera"], 0.0, 3.0, 0.1, "Distancia al grupo de donantes", grupo="proceso generador", unidad="u. de Y",
                  definicion="cuánto más alto está siempre el resultado de la unidad tratada: la saca del promedio de los donantes"),
        Parametro("J", _P0["J"], 3, 40, 1, "Donantes J", grupo="muestra", unidad="unidades", definicion="unidades sin tratar que pueden formar la sintética"),
        Parametro("T0", _P0["T0"], 4, 30, 1, "Periodos previos T₀", grupo="muestra", unidad="periodos",
                  definicion="periodos anteriores a la intervención; después hay cinco"),
        Parametro("muestra", _P0["muestra"], 1, 20, 1, "Muestra simulada", grupo="muestra", unidad="número", definicion="qué sorteo de factores, cargas y ruido se usa"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si una política se aplica en un solo lugar, y ningún otro se le parece del todo, ¿con qué se compara?",
        contexto="Abadie y Gardeazabal (2003) midieron el costo del terrorismo en el País Vasco con una mezcla de otras regiones; Abadie, Diamond y "
                 "Hainmueller (2010), el de una ley contra el tabaco en California. En vez de un grupo de control, una unidad sintética.",
        autores="Abadie y Gardeazabal (2003); Abadie, Diamond y Hainmueller (2010); exposición de Daza y de Adams.",
        supuestos=["Los resultados sin tratamiento siguen un modelo de factores comunes.", "Los donantes no reciben el tratamiento ni sus efectos.",
                   "Los pesos se eligen con todos los resultados previos, con igual importancia."],
        variables=[("w_j, \\hat\\tau", "pesos y efecto estimado — endógenos"), ("\\tau, \\sigma, distancia", "proceso generador — exógenos"), ("J, T_0", "muestra — exógenos")],
        ecuaciones=[
            Ecuacion("\\tau_{1t} = Y_{1t}^I - Y_{1t}^N", "efecto de la política", "lo que pasó menos lo que habría pasado, que no se observa",
                     Fuente(3585, "8", 8, "El efecto en la unidad tratada que se busca estimar"), "s. n.", relacion="literal"),
            Ecuacion("Y = F\\Lambda + E", "modelo de factores", "todo resultado es una mezcla de unos pocos factores comunes, con pesos propios y ruido",
                     Fuente(669, "263", 294, "represented by following approximate matrix factorization problem"), "(11.13)", relacion="literal"),
            Ecuacion("\\min_{\\omega}\\;\\sum_{t=1}^{T_0}\\left(y_{1t} - \\sum_{j=2}^{J+1}\\omega_j\\,y_{jt}\\right)^2, \\quad \\sum_{j=2}^{J+1}\\omega_j = 1, \\; \\omega_j \\geq 0", "pesos de Abadie",
                     "la mezcla de donantes que mejor imita el pasado de la unidad tratada, sin extrapolar",
                     Fuente(669, "258", 289, "estimator solves the following constrained least"), "(11.8)", relacion="literal", notacion="N → J + 1; ω₁ⱼ → ωⱼ"),
            Ecuacion("\\hat\\tau_{1t} = Y_{1t} - \\sum_{j=2}^{J+1}w_j^*\\,Y_{jt}", "estimador", "la brecha entre la unidad y su sintética después de la intervención",
                     Fuente(3585, "10", 10, "El estimador por control sintético es entonces"), "s. n.", relacion="literal"),
            Ecuacion("RMSPE = \\left(\\frac{1}{T_0}\\sum_{t=1}^{T_0}\\left(Y_{1t} - \\sum_{j=2}^{J+1}w_j^*\\,Y_{jt}\\right)^2\\right)^{1/2}", "bondad del ajuste",
                     "si antes no se parecen, la comparación posterior no vale", Fuente(3585, "12", 12, "Bondad del ajuste"), "s. n.", relacion="literal"),
            Ecuacion("\\hat\\omega = (Y_{-1}'Y_{-1})^{-1}Y_{-1}'y_1", "MCO, sin restricciones", "pesos de cualquier signo: ajusta mejor el pasado y puede extrapolar",
                     Fuente(669, "254", 285, "OLS determines the weights we should use for our synthetic control"), "(11.6)", relacion="literal"),
        ],
        derivacion=["y_1 = F\\lambda_1 + \\epsilon_1, \\quad Y_{-1} = F\\Lambda_{-1} + E_{-1}",
                    "E = 0: \\quad F = Y_{-1}\\Lambda_{-1}'(\\Lambda_{-1}\\Lambda_{-1}')^{-1}",
                    "\\hat y_1 = Y_{-1}\\Lambda_{-1}'(\\Lambda_{-1}\\Lambda_{-1}')^{-1}\\lambda_1",
                    "G = Y_{-1}'Y_{-1}: \\quad (G\\omega - Y_{-1}'y_1)_j = \\mu \\; si \\; \\omega_j > 0, \\quad \\geq \\mu \\; si \\; \\omega_j = 0"],
        intuicion="Ningún donante se parece a la unidad tratada, pero una mezcla sí puede. Si la mezcla la sigue de cerca muchos años con los "
                  "mismos choques, es razonable creer que la habría seguido también después. Los pesos positivos que suman uno impiden inventar "
                  "lugares que no existen.",
        equilibrio="Con buen ajuste previo y poco ruido, la brecha antes es casi cero y después es el efecto. La regla de los placebos: el efecto "
                   "se cree si la razón entre el error posterior y el previo es rara entre los donantes.",
        limitaciones=["Si la unidad está fuera de lo que pueden formar los donantes, el ajuste previo es malo y no debe usarse.",
                      "Con pocos periodos previos y muchos donantes se ajusta el ruido.", "El valor-p más pequeño posible es 1/(J + 1).",
                      "Sin predictores adicionales ni pesos por predictor. Con más donantes que periodos, MCO es el de mínima norma.",
                      "El diseño (tres factores, σ = 0,1, 30 + 5 periodos) es de Adams; el efecto y la distancia son ilustrativos."],
        evolucion="Sustituye el supuesto de tendencias paralelas de r35 por un ajuste previo que se ve; los donantes hacen de vecinos como en r34.",
        fuentes=[_F7, Fuente(669, "252", 283, "The synthetic data is generated according to a factor model", "el diseño simulado"),
                 Fuente(3585, "18", 18, "La credibilidad del control sintético recae en la capacidad de predecir", "cuándo creerle"),
                 Fuente(3571, "53", 53, "En cada iteración, tratamiento es asignado a unidad", "los placebos")],
        graficos=[FuenteGrafica("reproduce", _F7, "Ventas de cigarrillos per-capita: California vs. California Sintético", "el tiempo en el horizontal y el resultado en el vertical",
                                "la unidad tratada, su sintética y la línea de la intervención; con los datos simulados de Adams en lugar de las ventas de cigarrillos")],
    ),
    escenarios=[
        Escenario("sin_efecto", "la política no hace nada (τ = 0)", {"tau": 0.0},
                  "Es el diseño original: sin efecto, la sintética sigue a la unidad también después y la razón de errores no es rara entre los placebos.",
                  cadena=["τ = 0", "la brecha sigue en torno a cero", "razón posterior/anterior normal", "valor-p grande"],
                  fuente=Fuente(669, "253", 284, "Note there is no policy effect in the simulated data")),
        Escenario("sobreajuste", "solo cinco periodos previos, cuarenta donantes y mucho ruido", {"T0": 5.0, "J": 40.0, "sigma": 0.3},
                  "La mezcla imita cinco datos, ruido incluido: el ajuste previo parece excelente y no dice nada de lo que sigue.",
                  cadena=["↓T₀, ↑J, ↑σ", "se ajusta el ruido", "RMSPE previo engañoso", "efecto poco fiable"],
                  fuente=Fuente(3585, "18", 18, "Riesgo de sobre ajuste: T0 pequeño, largo J , mucho ruido")),
        Escenario("fuera_del_alcance", "la unidad tratada está siempre 1,5 por encima", {"fuera": 1.5},
                  "Ninguna mezcla con pesos positivos llega tan alto: el RMSPE previo es enorme y la brecha ya existía. MCO, con constante y sin restricciones, sí la alcanza.",
                  cadena=["unidad fuera del rango", "ajuste previo malo", "la brecha es anterior a la política", "no usar el método"],
                  fuente=Fuente(3585, "18", 18, "No hay garantı́as ex-ante del ajuste")),
        Escenario("muchos_donantes", "veintinueve donantes para treinta periodos previos", {"J": 29.0},
                  "MCO ya casi no tiene datos para tantos pesos: ajusta el pasado a la perfección y pronostica mal. El control sintético, con sus restricciones, apenas cambia.",
                  cadena=["J cerca de T₀", "MCO interpola", "↑ error fuera de la muestra", "los pesos restringidos aguantan"],
                  fuente=Fuente(669, "255", 286, "We are running into a problem brought up in Chapter 2")),
        Escenario("mucho_ruido", "el ruido es cinco veces mayor (σ = 0,5)", {"sigma": 0.5},
                  "La cota del sesgo crece con la escala del ruido: el ajuste previo empeora y el efecto se vuelve difícil de distinguir de los placebos.",
                  cadena=["↑σ", "↑RMSPE previo", "↓ razón de errores", "↑ valor-p"],
                  fuente=Fuente(3585, "18", 18, "La cota del sesgo, bajo buen ajuste, depende de la escala")),
    ],
    verificaciones=[
        Verificacion("pesos óptimos: Kuhn-Tucker y sorteos", _v_optimo),
        Verificacion("modelo de factores sin ruido (11.17)", _v_formula_factores),
        Verificacion("efecto recuperado en 20 muestras", _v_insesgado),
        Verificacion("sobreajuste con pocos periodos", _v_sobreajuste),
    ],
)

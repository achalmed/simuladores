"""simuladores/econometria/modelos/nivel_07/r54_supervivencia.py — duración y supervivencia: Weibull, censura y heterogeneidad (sección VII).

Mezcla de Weibull y gamma de Cameron y Trivedi (18.2.3), con censura de tipo I en C:
  S(t|ν) = exp(−μ·t^α·ν),   ν ~ gamma de media 1 y varianza 1/δ,   μ = γ·exp(β·x)
  S(t) = [1 + μt^α/δ]^(−δ),   λ(t) = μαt^(α−1)/[1 + μt^α/δ]     (18.12 y 18.14)
γ = 0,01 y α = 1,5 son los de la figura 17.2. Se estima el riesgo por tramos (17.12), la supervivencia de Kaplan y Meier (17.13) y
un Weibull por máxima verosimilitud (17.19) que ignora la heterogeneidad.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_TRAMOS = 12


def _supervivencia(t, mu, alpha, v):
    """S(t) de la mezcla Weibull-gamma con varianza v = 1/δ (18.12); con v = 0, la de Weibull."""
    L = mu * np.asarray(t, float) ** alpha
    return np.exp(-L) if v < 1e-9 else (1 + v * L) ** (-1 / v)


def _riesgo(t, mu, alpha, v):
    """λ(t) de la mezcla (18.14)."""
    t = np.asarray(t, float)
    return mu * alpha * t ** (alpha - 1) / (1 + v * mu * t ** alpha)


def _muestra(p, semilla=None):
    """(t observado, δ, x): x = 1 para la mitad de los individuos; censura en C."""
    N = int(round(p["N"]))
    rng = np.random.default_rng(_mc.SEMILLA + 5400 + (int(round(p["muestra"])) if semilla is None else semilla))
    x = (np.arange(N) % 2).astype(float)
    e, u = rng.standard_exponential(N), rng.standard_gamma(1 / max(p["v"], 1e-9), N) * p["v"] if p["v"] > 1e-9 else np.ones(N)
    T = (e / (p["gamma"] * np.exp(p["beta"] * x) * np.maximum(u, 1e-300))) ** (1 / p["alpha"])
    return np.minimum(T, p["C"]), (T < p["C"]).astype(float), x


def _kaplan_meier(t, d):
    """(tiempos de salida, r_j, d_j, S) de Kaplan y Meier (17.13)."""
    tj, dj = np.unique(t[d > 0], return_counts=True)
    orden = np.sort(t)
    r = len(t) - np.searchsorted(orden, tj, side="left")
    return tj, r, dj, np.cumprod(1 - dj / r)


def _tramos(t, d, C):
    """Riesgo por tramos iguales de ancho h: d_j/r_j (17.12) llevado a riesgo por unidad de tiempo, −ln(1 − d_j/r_j)/h."""
    b = np.linspace(0, C, _TRAMOS + 1)
    h = b[1]
    r = np.array([(t >= a).sum() for a in b[:-1]])
    s = np.array([((t >= b[i]) & (t < b[i + 1]) & (d > 0)).sum() for i in range(_TRAMOS)])
    ok = r >= 10
    q = np.where(ok, s / np.maximum(r, 1), 0.0)
    return (0.5 * (b[1:] + b[:-1]))[ok], (-np.log(np.maximum(1 - q, 1e-3)) / h)[ok]


def _weibull(t, d, x):
    """(α̂, γ̂, β̂) por máxima verosimilitud (17.19) con un regresor binario: dado α, exp(b_g) = d_g/Σt^α en cada grupo."""
    lt = np.log(t)
    g = [x == 0, x == 1]
    D = [max(float(d[k].sum()), 0.5) for k in g]
    m = [float(lt[k].max()) for k in g]

    def punt(a):
        s = sum(D) / a + float(d @ lt)
        for k, n, c in zip(g, D, m):
            w = np.exp(a * (lt[k] - c))
            s -= n * float(w @ lt[k]) / float(w.sum())
        return s
    lo, hi = 0.02, 12.0
    for _ in range(60):
        a = 0.5 * (lo + hi)
        lo, hi = (a, hi) if punt(a) > 0 else (lo, a)
    b = [math.log(n) - math.log(float(np.exp(a * (lt[k] - c)).sum())) - a * c for k, n, c in zip(g, D, m)]
    return a, math.exp(b[0]), b[1] - b[0]


def _media(mu, alpha):
    """Media de Weibull (tabla 17.4)."""
    return mu ** (-1 / alpha) * math.gamma(1 / alpha + 1)


@lru_cache(maxsize=64)
def _ajuste(gamma, alpha, beta, v, C, N, muestra):
    t, d, x = _muestra(dict(gamma=gamma, alpha=alpha, beta=beta, v=v, C=C, N=N, muestra=muestra))
    return t, d, x, _weibull(t, d, x)


def _de(p):
    return _ajuste(float(p["gamma"]), float(p["alpha"]), float(p["beta"]), float(p["v"]), float(p["C"]), int(round(p["N"])), int(round(p["muestra"])))


def _resultados(p):
    t, d, x, (a, g, b) = _de(p)
    k = x == 0
    tj, r, dj, S = _kaplan_meier(t[k], d[k])
    medio = p["C"] / 2
    i = int(np.searchsorted(tj, medio, side="right"))
    return {"α estimado (Weibull)": a, "β estimado (Weibull)": b, "duración media estimada (x = 0)": min(_media(g, a), 1e6),
            "duración media de un individuo típico (x = 0)": _media(p["gamma"], p["alpha"]),
            "supervivencia a C/2: Kaplan-Meier": float(S[i - 1]) if i else 1.0,
            "supervivencia a C/2: verdadera": float(_supervivencia(medio, p["gamma"], p["alpha"], p["v"])),
            "duración media de los episodios completos": float(t[k & (d > 0)].mean()) if (k & (d > 0)).any() else 0.0,
            "episodios censurados (%)": 100 * float(1 - d.mean())}


def _curvas(p):
    t, d, x, (a, g, b) = _de(p)
    s = np.linspace(p["C"] / 60, p["C"], 120)
    k = x == 0
    tm, lm = _tramos(t[k], d[k], p["C"])
    return {"lineas": {"un individuo típico ($\\nu = 1$)": (s, _riesgo(s, p["gamma"], p["alpha"], 0.0), config.AZUL2),
                       "la población que queda": (s, _riesgo(s, p["gamma"], p["alpha"], p["v"]), config.ROJO),
                       "Weibull estimado": (s, g * a * s ** (a - 1), config.VERDE), "por tramos": (tm, lm, config.DORADO)},
            "anotacion": (f"$\\hat\\alpha$ = {a:.2f} (individual {p['alpha']:.2f}); $\\hat\\beta$ = {b:.2f} (individual {p['beta']:.2f})\n"
                          f"{100 * (1 - d.mean()):.0f} % censurado en {p['C']:.0f}\n"
                          f"varianza de lo no observado {p['v']:.2f}")}


def _ecuaciones_calibradas(p):
    t, d, x, (a, g, b) = _de(p)
    cola = "" if p["v"] < 1e-9 else f"\\,[1 + {p['v'] * p['gamma']:.4f}\\,t^{{{p['alpha']:.2f}}}]^{{-1}}"
    return [f"\\lambda(t|\\nu = 1) = {p['gamma'] * p['alpha']:.4f}\\,t^{{{p['alpha'] - 1:.2f}}}",
            f"\\lambda(t) = {p['gamma'] * p['alpha']:.4f}\\,t^{{{p['alpha'] - 1:.2f}}}" + cola,
            f"\\hat\\lambda(t) = {g * a:.4f}\\,t^{{{a - 1:.2f}}} \\quad (Weibull)"]


_P0 = {"alpha": 1.5, "gamma": 0.01, "v": 0.5, "beta": 0.5, "C": 60.0, "N": 1000.0, "muestra": 5.0}


def _v_km_publicado():
    """Kaplan y Meier: la tabla 17.2 y las ocho primeras filas de la de las huelgas (17.3), con el error de Greenwood."""
    dias, d = np.arange(1, 9), np.array([10, 21, 16, 17, 18, 9, 12, 12])
    t = np.concatenate([np.repeat(dias, d), np.full(566 - d.sum(), 99)]).astype(float)
    tj, r, dj, S = _kaplan_meier(t, (t < 99).astype(float))
    ee = S * np.sqrt(np.cumsum(dj / (r * (r - dj))))
    e1 = np.abs(S - [0.9823, 0.9452, 0.9170, 0.8869, 0.8551, 0.8392, 0.8180, 0.7968]).max()
    e2 = np.abs(ee - [0.0055, 0.0096, 0.0116, 0.0133, 0.0148, 0.0154, 0.0162, 0.0169]).max()
    t2 = np.concatenate([np.full(6, 1.0), np.full(4, 1.5), np.full(5, 2.0), np.full(3, 2.5), np.full(2, 3.0), np.full(60, 3.5)])
    S2 = _kaplan_meier(t2, np.isin(t2, [1.0, 2.0, 3.0]).astype(float))
    e3 = abs(S2[3][-1] - (1 - 6 / 80) * (1 - 5 / 70) * (1 - 2 / 62)) + abs(int(S2[1][2]) - 62)
    return e1 < 6e-5 and e2 < 6e-5 and e3 < 1e-12, f"huelgas: S ± {e1:.0e}, error estándar ± {e2:.0e}; tabla 17.2: S(t₃) = {S2[3][-1]:.4f}"


def _v_mezcla_dos_tipos():
    """La mezcla de rápidos (0,4) y lentos (0,1): 0,25, 0,22 y 0,192; y (18.12)-(18.14) contra la integral sobre ν y la derivada de S."""
    q = np.array([0.4, 0.1])
    vivos, sal = np.array([100.0, 100.0]), []
    for _ in range(3):
        sal.append(float((vivos * q).sum() / vivos.sum()))
        vivos = vivos * (1 - q)
    mu, al, v = 0.01, 1.5, 0.5
    u = np.linspace(1e-6, 40, 400001)
    dens = u ** (1 / v - 1) * np.exp(-u / v) / (math.gamma(1 / v) * v ** (1 / v))
    peor = 0.0
    for t in (5.0, 20.0, 50.0):
        S = float(np.sum(np.exp(-mu * t ** al * u) * dens) * (u[1] - u[0]))
        h = 1e-4
        lam = -(math.log(float(_supervivencia(t + h, mu, al, v))) - math.log(float(_supervivencia(t - h, mu, al, v)))) / (2 * h)
        peor = max(peor, abs(S - float(_supervivencia(t, mu, al, v))), abs(lam - float(_riesgo(t, mu, al, v))))
    return np.abs(np.array(sal) - [0.25, 0.22, 0.192]).max() < 5e-4 and peor < 1e-5, \
        "salidas: " + ", ".join(f"{s:.4f}" for s in sal) + f"; S y λ de la mezcla: error {peor:.1e}"


def _v_mv():
    """El máximo hallado anula las dos condiciones de primer orden (17.19) y ningún vecino lo mejora."""
    t, d, x = _muestra(dict(_P0, v=0.0), 7)
    a, g, b = _weibull(t, d, x)
    X = np.column_stack([np.ones(len(t)), x])

    def L(al, b0, b1):
        m = np.exp(b0 + b1 * x)
        return float(np.sum(d * (b0 + b1 * x + math.log(al) + (al - 1) * np.log(t)) - m * t ** al))
    m = g * np.exp(b * x) * t ** a
    cpo = max(np.abs((d - m) @ X).max(), abs(float(np.sum(d * (1 / a + np.log(t)) - np.log(t) * m))))
    L0 = L(a, math.log(g), b)
    vec = max(L(a + i, math.log(g) + j, b + k) for i in (-0.02, 0.02) for j in (-0.05, 0.05) for k in (-0.05, 0.05))
    return cpo < 1e-5 and vec < L0, f"condiciones de primer orden {cpo:.1e}; lnL = {L0:.2f} > {vec:.2f}"


def _v_montecarlo():
    """Sin heterogeneidad, α̂ y β̂ se centran en los verdaderos aun con censura; con heterogeneidad los dos caen y Kaplan-Meier no falla."""
    R = 120
    f = lambda p: np.array([_weibull(*_muestra(p, 1000 + s)) for s in range(R)])                  # noqa: E731
    a = f(dict(_P0, v=0.0, C=25.0))
    b = f(dict(_P0, v=0.5))
    z = [abs(a[:, i].mean() - c) / (a[:, i].std() / math.sqrt(R)) for i, c in ((0, 1.5), (2, 0.5))]
    km = []
    for s in range(R):
        t, d, x = _muestra(_P0, 2000 + s)
        k = x == 0
        tj, _r, _d, S = _kaplan_meier(t[k], d[k])
        km.append(S[np.searchsorted(tj, 30.0, side="right") - 1])
    zk = abs(np.mean(km) - float(_supervivencia(30.0, 0.01, 1.5, 0.5))) / (np.std(km) / math.sqrt(R))
    return max(z) < 4 and zk < 4 and b[:, 0].mean() < 1.3 and b[:, 2].mean() < 0.45, \
        f"sin heterogeneidad α {a[:, 0].mean():.3f}, β {a[:, 2].mean():.3f}; con ella α {b[:, 0].mean():.3f}, β {b[:, 2].mean():.3f}; Kaplan-Meier |z| {zk:.1f}"


_F_MZ = Fuente(726, "616", 640, "which tends to the Weibull hazard as the variance", "el riesgo de la mezcla Weibull-gamma")
_F_172 = Fuente(726, "585", 609, "presents properties of the", "el Weibull con γ = 0,01 y α = 1,5")

MODELO = Modelo(
    id="r54", nivel=7, nombre="Duración: el riesgo de salir, la censura y lo que no se observa",
    xlabel="Tiempo en el estado ($t$)", ylabel="Riesgo de salida ($\\lambda$)",
    parametros=[
        Parametro("alpha", _P0["alpha"], 0.7, 2.0, 0.05, "Dependencia de la duración α", grupo="proceso generador", unidad="—",
                  definicion="mayor que 1: cada quien sale más fácil cuanto más lleva; menor que 1: al revés; 1: riesgo constante"),
        Parametro("gamma", _P0["gamma"], 0.01, 0.06, 0.002, "Escala del riesgo γ", grupo="proceso generador", unidad="por periodo^α", definicion="nivel del riesgo con x = 0"),
        Parametro("v", _P0["v"], 0.0, 1.5, 0.05, "Varianza de lo no observado 1/δ", grupo="proceso generador", unidad="—",
                  definicion="dispersión del multiplicador ν del riesgo de cada persona (su media es 1); con 0 todos son iguales"),
        Parametro("beta", _P0["beta"], -1, 1, 0.1, "Efecto del regresor β", grupo="proceso generador", unidad="logaritmo del riesgo",
                  definicion="el riesgo de quienes tienen x = 1 se multiplica por exp(β)"),
        Parametro("C", _P0["C"], 15, 100, 5, "Tiempo de censura C", grupo="muestra", unidad="periodos", definicion="cuánto dura la observación: quien no salió antes queda censurado"),
        Parametro("N", _P0["N"], 200, 2000, 100, "Individuos N", grupo="muestra", unidad="individuos", definicion="la mitad con x = 0 y la mitad con x = 1"),
        Parametro("muestra", _P0["muestra"], 1, 20, 1, "Muestra simulada", grupo="muestra", unidad="número", definicion="qué sorteo se usa"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Quienes llevan más tiempo sin empleo salen cada vez menos: ¿es porque el tiempo los perjudica o porque los que salían fácil ya salieron?",
        contexto="Los datos de duración llegaron a la economía con el desempleo. Lancaster (1979) mostró que ignorar diferencias no observadas entre "
                 "personas hace creer que el riesgo cae con el tiempo; Heckman y Singer (1984) y Salant (1977) siguieron la pista.",
        autores="Kaplan y Meier (1958); Cox (1972); Salant (1977); Lancaster (1979, 1990); exposición de Cameron y Trivedi.",
        supuestos=["Censura de tipo I, independiente de la duración.", "Lo no observado es una gamma de media uno, independiente de x.",
                   "Un regresor binario que no cambia en el tiempo.", "El Weibull que se estima no incluye lo no observado."],
        variables=[("\\lambda(t), S(t), \\hat\\alpha, \\hat\\beta", "riesgo, supervivencia y estimadores — endógenos"), ("\\alpha, \\gamma, \\beta, 1/\\delta", "proceso — exógenos"), ("C, N", "muestra — exógenos")],
        ecuaciones=[
            Ecuacion("\\lambda(t) = \\gamma\\,\\alpha\\,t^{\\alpha-1}, \\quad S(t) = \\exp(-\\gamma\\,t^\\alpha)", "Weibull", "riesgo que sube (α > 1), baja (α < 1) o no cambia (α = 1)",
                     Fuente(726, "584", 608, "Table 17.4. Exponential and Weibull Distributions"), "s. n.", relacion="literal"),
            Ecuacion("S(t) = [1 + (\\mu t^\\alpha/\\delta)]^{-\\delta}, \\quad \\lambda(t) = \\mu\\alpha t^{\\alpha-1}[1 + (\\mu t^\\alpha/\\delta)]^{-1}", "mezcla Weibull-gamma",
                     "lo que se ve en la población cuando las personas difieren en lo no observado", _F_MZ, "(18.12)", relacion="literal", notacion="(18.12) y (18.14) juntas"),
            Ecuacion("\\hat\\lambda_j = \\frac{d_j}{r_j}", "riesgo estimado", "los que salen entre los que quedaban", Fuente(726, "581", 605, "divided by the number at risk of failure at time"),
                     "(17.12)", relacion="literal"),
            Ecuacion("\\hat S(t) = \\prod_{j|t_j \\leq t}\\frac{r_j - d_j}{r_j}", "Kaplan y Meier", "encadena las probabilidades de seguir; los censurados cuentan mientras se les vio",
                     Fuente(726, "581", 605, "estimator of the survivor function is the sample analogue"), "(17.13)", relacion="literal"),
            Ecuacion("\\ln L = \\sum_i[\\delta_i(x_i'\\beta + \\ln\\alpha + (\\alpha-1)\\ln t_i - \\exp(x_i'\\beta)t_i^\\alpha) - (1-\\delta_i)\\exp(x_i'\\beta)t_i^\\alpha]", "verosimilitud con censura",
                     "los episodios completos aportan la densidad; los censurados, la supervivencia", Fuente(726, "589", 613, "Regressors can be introduced in many possible ways, but the usual"), "(17.19)", relacion="literal"),
            Ecuacion("\\lambda(t) = \\alpha\\mu t^{\\alpha-1}\\,E[\\nu|T \\geq t]", "selección por permanencia", "los de riesgo alto salen antes: el promedio de ν entre los que quedan baja",
                     Fuente(726, "617", 641, "is the average of ν over those surviving at time"), "s. n.", relacion="algebra",
                     pasos="de la última igualdad de la página, con la μ de S(t) = ∫exp(−μt^αν)g(ν)dν que allí se omite"),
        ],
        derivacion=["S(t) = E_\\nu[\\exp(-\\mu t^\\alpha\\nu)] = \\int_0^\\infty \\exp(-\\mu t^\\alpha\\nu)\\,g(\\nu)\\,d\\nu",
                    "g \\; gamma, \\; k = \\delta: \\quad S(t) = \\delta^\\delta(\\mu t^\\alpha + \\delta)^{-\\delta} = [1 + \\mu t^\\alpha/\\delta]^{-\\delta}",
                    "\\lambda(t) = -\\frac{\\partial\\ln S(t)}{\\partial t} = \\frac{\\mu\\alpha t^{\\alpha-1}}{1 + \\mu t^\\alpha/\\delta}",
                    "E[\\nu|T \\geq t] = \\frac{1}{1 + \\mu t^\\alpha/\\delta}: \\; decrece \\; con \\; t",
                    "\\alpha = 1: \\; riesgo \\; individual \\; constante, \\; riesgo \\; agregado \\; decreciente"],
        intuicion="Es como mirar una fila: los más rápidos se van primero, y los que quedan son cada vez más lentos. El riesgo medio de los que quedan "
                  "baja aunque el de nadie haya bajado. Quien ajusta un Weibull a la fila concluye que esperar perjudica.",
        equilibrio="El riesgo de la población está siempre por debajo del del individuo típico y se separa más con el tiempo. Sin diferencias no observadas, coinciden.",
        limitaciones=["Una sola muestra por persona no permite separar sin supuestos la dependencia de la duración y la heterogeneidad.",
                      "La censura debe ser independiente: si se van del estudio los de riesgo alto, Kaplan-Meier falla.",
                      "El riesgo por tramos es ruidoso al final, cuando quedan pocos.", "La parte de Cox y las salidas a varios destinos no están simuladas.",
                      "γ = 0,01 y α = 1,5 son de la figura de la obra; la varianza, β, C y N son ilustrativos."],
        evolucion="La censura es la del Tobit (r21) y la selección por permanencia, prima de la de Heckman (r22).",
        fuentes=[_F_MZ, _F_172, Fuente(726, "611", 635, "This shows that the de", "la mezcla de rápidos y lentos"),
                 Fuente(726, "583", 607, "Strike Duration: Kaplan", "la tabla de las huelgas"),
                 Fuente(1203, "1003", 1034, "One way to obtain more general duration models is to introduce unobserved", "los supuestos sobre lo no observado")],
        graficos=[FuenteGrafica("deriva", _F_MZ, "(18.14)", "el tiempo en el horizontal y el riesgo en el vertical",
                                "el riesgo de Weibull (el panel de la figura 17.2 con los mismos γ y α) y el de la mezcla (18.14); de una muestra simulada, el Weibull "
                                "estimado con (17.19) y el riesgo por tramos con (17.12)", busqueda=[726, 1203, 955])],
    ),
    escenarios=[
        Escenario("todos_iguales", "no hay diferencias no observadas (varianza 0)", {"v": 0.0},
                  "Las curvas coinciden y el Weibull estimado acierta α y β salvo error muestral, aun con censura.",
                  cadena=["varianza 0", "riesgo de la población = individual", "Weibull correcto", "α y β bien estimados"],
                  fuente=Fuente(726, "616", 640, "which tends to the Weibull hazard as the variance")),
        Escenario("riesgo_constante", "cada persona tiene un riesgo constante (α = 1; γ = 0,05)", {"alpha": 1.0, "gamma": 0.05},
                  "Nadie empeora con el tiempo, pero el riesgo de la población cae: el Weibull estima α < 1 y sugiere una dependencia negativa que no existe.",
                  cadena=["riesgo individual constante", "los rápidos salen antes", "↓ riesgo medio de los que quedan", "α estimado < 1"],
                  fuente=Fuente(726, "617", 641, "This does not mean that there is negative duration dependence")),
        Escenario("mas_heterogeneidad", "el doble de diferencias no observadas (varianza 1)", {"v": 1.0},
                  "El riesgo de la población sube y luego se aplana o baja; el Weibull subestima la pendiente del riesgo y encoge β hacia cero.",
                  cadena=["↑ varianza de ν", "más selección por permanencia", "↓ α estimado", "↓ β estimado"],
                  fuente=Fuente(726, "617", 641, "lead to underestimation of the slope of the hazard function")),
        Escenario("censura_fuerte", "solo se observa hasta t = 15", {"C": 15.0},
                  "La mayoría queda censurada. La media de los episodios completos engaña, porque solo incluye los cortos; Kaplan-Meier y la verosimilitud usan también los incompletos.",
                  cadena=["↓C", "↑ censura", "los completos son los cortos", "su media subestima la duración"],
                  fuente=Fuente(726, "579", 603, "Some spells will have ended by this time anyway")),
    ],
    verificaciones=[
        Verificacion("Kaplan-Meier publicado (tablas 17.2 y 17.3)", _v_km_publicado),
        Verificacion("mezcla de dos tipos y mezcla gamma", _v_mezcla_dos_tipos),
        Verificacion("máxima verosimilitud de Weibull", _v_mv),
        Verificacion("sesgos por Monte Carlo", _v_montecarlo),
    ],
)

"""simuladores/econometria/modelos/nivel_03/r11_dicotomas_interacciones.py — variables dicótomas e interacciones (sección III).

y = β₀ + δ₀D + β₁x + δ₁(D·x) + u, con D = 1 en el grupo 1 (x: años de educación; y: logaritmo del salario).
  grupo 0: β₀ + β₁x        grupo 1: (β₀ + δ₀) + (β₁ + δ₁)x
δ₀ cambia la ordenada y δ₁ la pendiente. El contraste de Chow (F de δ₀ = δ₁ = 0) compara una recta común con dos rectas;
equivale a estimar cada grupo por separado. La figura muestra una muestra con sus dos rectas; los resultados dan, por Monte
Carlo, con qué frecuencia se detectan las diferencias.
"""

from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_B0, _B1, _REPS = 1.0, 0.08, 4000
_DIBUJADA = 165                   # la réplica que se dibuja: con n = 100, una muestra cercana a lo verdadero


def _diseno(p):
    """x en [4, 18] igualmente espaciada y D repartida por todo el rango (secuencia áurea): diseño fijo sin azar."""
    n = int(round(p["n"]))
    x = np.linspace(4.0, 18.0, n)
    orden = np.argsort(np.mod(np.arange(n) * 0.6180339887498949, 1.0))
    D = np.zeros(n)
    D[orden[:int(round(p["p"] * n))]] = 1.0
    return x, D


def _X(x, D):
    return np.column_stack([np.ones_like(x), D, x, D * x])


def _media(p, x, D):
    return _B0 + p["d0"] * D + _B1 * x + p["d1"] * D * x


@lru_cache(maxsize=16)
def _errores(n, reps=None, semilla=_mc.SEMILLA + 11):
    reps = reps or _mc.reps(_REPS, n, 400_000)
    return np.random.default_rng(semilla).standard_normal((reps, n))


def _contrastes(p, reps=None, semilla=_mc.SEMILLA + 11):
    """Por réplica: (δ̂₁, rechazo del t de δ₁ = 0, rechazo del F de Chow)."""
    x, D = _diseno(p)
    n = len(x)
    X = _X(x, D)
    E = p["sigma"] * _errores(n, reps, semilla)
    Q, R = np.linalg.qr(np.column_stack([X[:, [0, 2]], X[:, [1, 3]]]))        # primero constante y x; después D y D·x
    c = E @ Q + _media(p, x, D) @ Q
    s2 = (np.einsum("ij,ij->i", E, E) - np.sum((E @ Q) ** 2, axis=1)) / (n - 4)
    d1 = c[:, 3] / R[3, 3]
    t = np.abs(c[:, 3]) / np.sqrt(s2)
    f = (c[:, 2] ** 2 + c[:, 3] ** 2) / 2 / s2
    return d1, t > _mc.t_critico(n - 4), f > _mc.f_critico(2, n - 4)


def _muestra(p):
    x, D = _diseno(p)
    return x, D, _media(p, x, D) + p["sigma"] * _errores(len(x))[_DIBUJADA]


def _ajuste(p):
    """Estimación con la muestra dibujada: (b, matriz de varianzas, SSR, SSR de la recta común)."""
    x, D, y = _muestra(p)
    X = _X(x, D)
    XX = np.linalg.inv(X.T @ X)
    b = XX @ (X.T @ y)
    e = y - X @ b
    Xr = X[:, [0, 2]]
    er = y - Xr @ np.linalg.solve(Xr.T @ Xr, Xr.T @ y)
    ssr = float(e @ e)
    return b, XX * ssr / (len(y) - 4), ssr, float(er @ er)


def _resultados(p):
    b, V, ssr, ssr_r = _ajuste(p)
    n = int(round(p["n"]))
    x, D = _diseno(p)
    f = (ssr_r - ssr) / 2 / (ssr / (n - 4))
    g = np.array([0, 1, 0, x.mean()])
    _d1, rt, rf = _contrastes(p)
    return {"δ̂₀ (diferencia con x = 0)": float(b[1]), "error estándar de δ̂₀": float(np.sqrt(V[1, 1])),
            "diferencia en la media de x": float(g @ b), "error estándar en la media de x": float(np.sqrt(g @ V @ g)),
            "δ̂₁ (diferencia de pendientes)": float(b[3]), "F de Chow de la muestra": f,
            "p-valor de Chow": 1 - _mc.cdf_f(f, 2, n - 4),
            "rechazo del t de δ₁ = 0 (%)": 100 * float(rt.mean()), "rechazo del F de Chow (%)": 100 * float(rf.mean())}


def _curvas(p):
    x, D, y = _muestra(p)
    b, V, ssr, ssr_r = _ajuste(p)
    r = _resultados(p)
    m = np.array([x.min(), x.max()])
    alto = float(np.ptp(y))
    nube = lambda g: _mc.cruces(x[D == g], y[D == g], 0.07, 0.009 * alto)  # noqa: E731
    lineas = {"grupo 0 ($D = 0$)": (*nube(0), config.AZUL2), "grupo 1 ($D = 1$)": (*nube(1), config.ROJO),
              "recta del grupo 0": (m, b[0] + b[2] * m, config.AZUL),
              "recta del grupo 1": (m, b[0] + b[1] + (b[2] + b[3]) * m, config.DORADO)}
    return {"lineas": lineas,
            "anotacion": (f"$\\hat\\delta_0 = {b[1]:.2f}$ ({np.sqrt(V[1, 1]):.2f}),  $\\hat\\delta_1 = {b[3]:.3f}$ ({np.sqrt(V[3, 3]):.3f})\n"
                          f"Chow: $F = {r['F de Chow de la muestra']:.2f}$,  p = {r['p-valor de Chow']:.3f}\n"
                          f"en muchas muestras rechazan: $t$ de $\\delta_1$ {r['rechazo del t de δ₁ = 0 (%)']:.0f} %, Chow {r['rechazo del F de Chow (%)']:.0f} %")}


def _ecuaciones_calibradas(p):
    b, V, ssr, ssr_r = _ajuste(p)
    n = int(round(p["n"]))
    return [f"\\hat y = {b[0]:.3f} + ({b[1]:.3f})\\,D + {b[2]:.4f}\\,x + ({b[3]:.4f})\\,D\\,x",
            f"\\mathrm{{grupo\\ 1:}}\\; {b[0] + b[1]:.3f} + {b[2] + b[3]:.4f}\\,x",
            f"F = \\frac{{({ssr_r:.3f} - {ssr:.3f})/2}}{{{ssr:.3f}/{n - 4}}} = {(ssr_r - ssr) / 2 / (ssr / (n - 4)):.2f}"]


_P0 = {"d0": -0.2, "d1": -0.02, "p": 0.5, "n": 100.0, "sigma": 0.4}


def _v_chow():
    """SSR sin restricciones = SSR₁ + SSR₂ de las dos regresiones por separado (Wooldridge 7.24), y las mismas rectas."""
    peor = 0.0
    for d1 in (-0.05, 0.0, 0.05):
        p = dict(_P0, d1=d1, p=0.3)
        x, D, y = _muestra(p)
        b, _V, ssr, _r = _ajuste(p)
        total, rectas = 0.0, []
        for g in (0, 1):
            Xg = np.column_stack([np.ones(int(np.sum(D == g))), x[D == g]])
            bg = np.linalg.solve(Xg.T @ Xg, Xg.T @ y[D == g])
            total += float(np.sum((y[D == g] - Xg @ bg) ** 2))
            rectas.append(bg)
        peor = max(peor, abs(total - ssr), np.abs(rectas[0] - b[[0, 2]]).max(), np.abs(rectas[1] - [b[0] + b[1], b[2] + b[3]]).max())
    return peor < 1e-9, f"SSR₀ + SSR₁ = SSR y las mismas cuatro cifras de las rectas (error máximo {peor:.0e})"


def _v_trampa():
    """Con constante y las dos dicótomas X'X es singular (trampa); cambiar el grupo base no cambia el ajuste."""
    x, D, y = _muestra(dict(_P0, d1=0.03))
    rango = np.linalg.matrix_rank(np.column_stack([np.ones_like(x), D, 1 - D, x]))
    X, Z = _X(x, D), _X(x, 1 - D)
    b, g = np.linalg.solve(X.T @ X, X.T @ y), np.linalg.solve(Z.T @ Z, Z.T @ y)
    ok = np.abs(X @ b - Z @ g).max() < 1e-9 and abs(g[1] + b[1]) < 1e-9 and abs(g[0] - b[0] - b[1]) < 1e-9
    return rango == 3 and ok, f"rango {rango} con 4 columnas; con base cambiada: mismo ajuste, δ₀ cambia de signo ({b[1]:.3f} y {g[1]:.3f})"


def _v_tamano():
    R = 40000
    _d, rt, rf = _contrastes(dict(_P0, d0=0.0, d1=0.0, n=40.0, p=0.3), R, 121)
    ee = _mc.ee_prop(0.05, R)
    return abs(rt.mean() - 0.05) < 4 * ee and abs(rf.mean() - 0.05) < 4 * ee, f"sin diferencias: t {rt.mean():.4f}, Chow {rf.mean():.4f} (0,05 ± {4 * ee:.4f})"


def _v_insesgado():
    """δ̂₁ insesgado con la desviación exacta; la potencia de Chow es la de una F no central (Λ = δ'Sδ/σ²)."""
    from modelos.nivel_02.r05_inferencia_t_f import _potencia_f
    R, p = 20000, dict(_P0, d0=-0.2, d1=0.02, n=60.0)
    d1, _t, rf = _contrastes(p, R, 122)
    x, D = _diseno(p)
    X = _X(x, D)
    inv = np.linalg.inv(X.T @ X)
    de = p["sigma"] * np.sqrt(inv[3, 3])
    d = np.array([-0.2, 0.02])
    Lam = float(d @ np.linalg.inv(inv[np.ix_([1, 3], [1, 3])]) @ d) / p["sigma"] ** 2
    teo = _potencia_f(Lam, 2, 56, _mc.f_critico(2, 56))
    z = abs(d1.mean() - 0.02) / (de / np.sqrt(R))
    return z < 4 and abs(d1.std() / de - 1) < 4 / np.sqrt(2 * R) and abs(rf.mean() - teo) < 4 * _mc.ee_prop(teo, R), \
        f"δ̂₁: media {d1.mean():.4f}, desviación {d1.std():.5f} (exacta {de:.5f}); potencia de Chow {rf.mean():.3f} (F no central {teo:.3f})"


def _v_medias():
    """Sin x, la dicótoma es una diferencia de medias y su t es el t de dos muestras con varianza común."""
    x, D, y = _muestra(_P0)
    X = np.column_stack([np.ones_like(x), D])
    b = np.linalg.solve(X.T @ X, X.T @ y)
    dif = y[D == 1].mean() - y[D == 0].mean()
    e = y - X @ b
    t = b[1] / np.sqrt(e @ e / (len(y) - 2) * np.linalg.inv(X.T @ X)[1, 1])
    s2 = (np.sum((y[D == 1] - y[D == 1].mean()) ** 2) + np.sum((y[D == 0] - y[D == 0].mean()) ** 2)) / (len(y) - 2)
    t2 = dif / np.sqrt(s2 * (1 / np.sum(D) + 1 / np.sum(1 - D)))
    return abs(b[1] - dif) < 1e-12 and abs(t - t2) < 1e-10, f"coeficiente {b[1]:.4f} = diferencia de medias {dif:.4f}; t = {t:.3f} por las dos vías"


MODELO = Modelo(
    id="r11", nivel=3, nombre="Dicótomas e interacciones: dos rectas en una regresión",
    xlabel="Años de educación ($x$)", ylabel="Logaritmo del salario ($y$)",
    parametros=[
        Parametro("d0", _P0["d0"], -1, 1, 0.05, "Cambio de ordenada δ₀", grupo="diferencia entre grupos", unidad="log-puntos",
                  definicion="diferencia del grupo 1 respecto del 0 cuando x = 0"),
        Parametro("d1", _P0["d1"], -0.08, 0.08, 0.005, "Cambio de pendiente δ₁", grupo="diferencia entre grupos",
                  unidad="log-puntos por año", definicion="cuánto más (o menos) rinde un año de educación en el grupo 1"),
        Parametro("p", _P0["p"], 0.1, 0.9, 0.05, "Proporción del grupo 1", grupo="muestra", unidad="—",
                  definicion="parte de la muestra con D = 1"),
        Parametro("n", _P0["n"], 40, 200, 10, "Tamaño de la muestra n", grupo="muestra", unidad="observaciones",
                  definicion="observaciones de los dos grupos juntos"),
        Parametro("sigma", _P0["sigma"], 0.1, 1, 0.05, "Desviación del error σ", grupo="muestra", unidad="log-puntos",
                  definicion="desviación del error, igual en los dos grupos"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿La diferencia entre dos grupos es la misma en todos los niveles de x, o un grupo aprovecha más cada "
                 "unidad de x?",
        contexto="Meter una característica cualitativa en una regresión es añadir una columna de ceros y unos. La "
                 "interacción con una variable continua permite que cambie también la pendiente, y el contraste de Chow "
                 "(1960) pregunta si hacen falta dos regresiones o basta una.",
        autores="Chow (1960).",
        supuestos=["Dentro de cada grupo la relación es lineal.",
                   "Errores normales con la misma varianza en los dos grupos (lo exige el F de Chow).",
                   "La pertenencia al grupo no se correlaciona con el error."],
        variables=[("D", "1 si la observación es del grupo 1 — exógena"), ("\\delta_0, \\delta_1", "cambio de ordenada y de pendiente"),
                   ("SSR_P, \\; SSR_1 + SSR_2", "suma de residuos con una recta común (agrupada) y con las dos rectas"), ("p, n, \\sigma", "diseño y ruido — exógenos")],
        ecuaciones=[
            Ecuacion("\\log(wage) = \\beta_0 + \\delta_0\\,female + \\beta_1\\,educ + \\delta_1\\,female \\cdot educ + u", "modelo con interacción",
                     "una sola regresión que contiene dos rectas",
                     Fuente(1208, "218", 242, "we must write the model with an interaction between female and educ"), "(7.17)", relacion="literal",
                     notacion="log(wage) → y; female → D; educ → x"),
            Ecuacion("\\log(wage) = (\\beta_0 + \\delta_0\\,female) + (\\beta_1 + \\delta_1\\,female)\\,educ + u", "las dos rectas",
                     "δ₀ cambia la ordenada y δ₁ la pendiente",
                     Fuente(1208, "218", 242, "measures the difference in the return to education between women and men"), "(7.16)", relacion="literal",
                     notacion="log(wage) → y; female → D; educ → x"),
            Ecuacion("F = \\frac{SSR_P - (SSR_1 + SSR_2)}{SSR_1 + SSR_2} \\cdot \\frac{n - 2(k+1)}{k+1}", "contraste de Chow",
                     "cuánto empeora obligar a una sola recta",
                     Fuente(1208, "223", 247, "This particular F statistic is usually called the Chow statistic in econometrics"), "(7.24)", relacion="literal",
                     notacion="k = 1"),
        ],
        derivacion=["D = 0: \\; E(y|x) = \\beta_0 + \\beta_1 x",
                    "D = 1: \\; E(y|x) = (\\beta_0 + \\delta_0) + (\\beta_1 + \\delta_1)x",
                    "\\mathrm{cada\\ grupo\\ con\\ su\\ ordenada\\ y\\ su\\ pendiente} \\;\\Rightarrow\\; \\mathrm{dos\\ MCO\\ separados}",
                    "SSR = SSR_1 + SSR_2, \\quad k = 1: \\; F = \\frac{(SSR_P - SSR)/2}{SSR/(n - 4)}",
                    "x^* = -\\delta_0/\\delta_1 \\; \\mathrm{(las\\ rectas\\ se\\ cruzan)}"],
        intuicion="La dicótoma sube o baja la recta de un grupo; la interacción la gira. Con interacción, δ₀ es la "
                  "diferencia en x = 0, que aquí no está en los datos (x va de 4 a 18): por eso su error estándar es casi "
                  "el triple que el de la diferencia en la media de x (0,23 y 0,08) y dice poco por sí solo. La diferencia que interesa se lee en un x con sentido, como la media.",
        equilibrio="Dos grupos y una constante admiten una sola dicótoma: con las dos hay colinealidad perfecta (trampa).",
        limitaciones=["Si las varianzas difieren entre grupos, el F de Chow no tiene el tamaño correcto: hace falta la "
                      "versión robusta (r12).",
                      "Una diferencia entre grupos no es un efecto causal de pertenecer al grupo.",
                      "Coeficientes de una dicótoma en un modelo en logaritmos son log-puntos, no porcentajes exactos.",
                      "Calibración ilustrativa: ordenada 1 y pendiente de 0,08 log-puntos por año; se dibuja una sola muestra, elegida "
                      "entre las cercanas a lo verdadero con n = 100."],
        evolucion="Los contrastes son los de r05. Con una dicótoma por período y grupo se llega a diferencias en "
                  "diferencias (r35, previsto) y, con una por individuo, a efectos fijos (r23, previsto).",
        fuentes=[Fuente(1208, "219", 243, "the return to education is the same for women and men",
                        "modelo (7.17): hipótesis sobre la pendiente y sobre ambas"),
                 Fuente(1208, "208", 232, "Using two dummy variables would introduce perfect collinearity",
                        "la trampa y el grupo base"),
                 Fuente(1208, "223", 247, "This particular F statistic is usually called the Chow statistic in econometrics",
                        "ecuación (7.24): SSR = SSR₁ + SSR₂"),
                 Fuente(865, "287", 311, "indica cuánto difiere el coeficiente de la pendiente",
                        "la pendiente diferencial")],
        graficos=[
            FuenteGrafica("reproduce", Fuente(1208, "219", 243, "The parameters can now be estimated from the regression of"), "Figure 7.2",
                          "educ en el horizontal, log(wage) en el vertical",
                          "las dos rectas de (7.16), hombres (D = 0) y mujeres (D = 1), estimadas con la muestra simulada "
                          "que se dibuja; la base es el panel (a), con δ₀ y δ₁ negativos, y el primer escenario, el panel (b)"),
        ],
    ),
    escenarios=[
        Escenario("panel_b", "menor ordenada y mayor pendiente (δ₀ = −0,6; δ₁ = 0,05)", {"d0": -0.6, "d1": 0.05},
                  "El grupo 1 gana menos con poca educación, pero la brecha se cierra; a partir de 12 años (−δ₀/δ₁)"
                  " gana más. Decir «gana tanto por ciento menos» ya no tiene sentido sin decir para qué educación.",
                  cadena=["δ₁ > 0", "pendiente del grupo 1 mayor", "diferencia δ₀ + δ₁x", "cambia de signo en x* = 12"],
                  fuente=Fuente(1208, "218", 242, "but the gap narrows as education increases")),
        Escenario("misma_pendiente", "la pendiente es la misma (δ₁ = 0)", {"d1": 0.0},
                  "La hipótesis δ₁ = 0 es cierta y el t la rechaza cerca del 5 % de las veces; sigue habiendo una "
                  "diferencia, igual en todos los niveles de educación.",
                  cadena=["δ₁ = 0", "rectas paralelas", "t de δ₁ rechaza el 5 %", "Chow rechaza por δ₀"],
                  fuente=Fuente(1208, "219", 243, "A wage differential between men and women is allowed under this null")),
        Escenario("sin_diferencias", "los dos grupos son iguales (δ₀ = δ₁ = 0)", {"d0": 0.0, "d1": 0.0},
                  "Los dos contrastes rechazan cerca del 5 % de las veces: es su tamaño.",
                  cadena=["δ₀ = δ₁ = 0", "una sola recta verdadera", "F de Chow sigue F(2, n−4)", "rechazo del 5 %"],
                  fuente=Fuente(1208, "219", 243, "must both be zero under the null hypothesis")),
    ],
    verificaciones=[
        Verificacion("Chow: SSR = SSR₁ + SSR₂ y las mismas rectas", _v_chow),
        Verificacion("trampa de la dicótoma y cambio de grupo base", _v_trampa),
        Verificacion("tamaño de t y Chow sin diferencias", _v_tamano),
        Verificacion("δ̂₁ insesgado y potencia de Chow = F no central", _v_insesgado),
        Verificacion("dicótoma sola = diferencia de medias", _v_medias),
    ],
)

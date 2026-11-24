"""simuladores/estadistica/modelos/nivel_17/e202_arima_estacional.py — diferencias, ARIMA estacional y pronóstico (sección XVII).

El beneficio trimestral por acción de Johnson y Johnson, 1960-1980 (Tsay, sección 2.8), en logaritmos x_t:
  diferencia Δx_t = (1 − B)x_t       diferencia estacional Δ₄x_t = (1 − B⁴)x_t
  modelo de las aerolíneas, ARIMA(0, 1, 1)(0, 1, 1)₄:   (1 − B)(1 − B⁴)x_t = (1 − θB)(1 − ΘB⁴)a_t
  ρ₁ = −θ/(1 + θ²), ρ₄ = −Θ/(1 + Θ²), ρ₃ = ρ₅ = ρ₁ρ₄
Reúne los temas e202 (ARIMA y Box-Jenkins) y SARIMA del temario.
"""

from functools import lru_cache
import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
from modelos import _marcas as M
import config

# Serie JohnsonJohnson de la base de R, que la obra dibuja y no imprime: se comprueba con la estimación que publica.
_Y = np.array([.71, .63, .85, .44, .61, .69, .92, .55, .72, .77, .92, .60, .83, .80, 1.00, .77, .92, 1.00, 1.24, 1.00, 1.16, 1.30, 1.45, 1.25, 1.26, 1.38, 1.86, 1.56,
               1.53, 1.59, 1.83, 1.86, 1.53, 2.07, 2.34, 2.25, 2.16, 2.43, 2.70, 2.25, 2.79, 3.42, 3.69, 3.60, 3.60, 4.32, 4.32, 4.05, 4.86, 5.04, 5.04, 4.41, 5.58, 5.85,
               6.57, 5.31, 6.03, 6.39, 6.93, 5.85, 6.93, 7.74, 7.83, 6.12, 7.74, 8.91, 8.28, 6.84, 9.54, 10.26, 9.54, 8.73, 11.88, 12.06, 12.15, 8.91, 14.04, 12.96, 14.85,
               9.99, 16.20, 14.67, 16.02, 11.61])
_XL = np.log(_Y)
_H = 8


def diferenciar(x, d, s):
    """(1 − B)^d (1 − B⁴)^s x."""
    for _ in range(d):
        x = x[1:] - x[:-1]
    for _ in range(s):
        x = x[4:] - x[:-4]
    return x


def autocov(th, Th, n):
    """γ_0 … γ_{n−1} de w = (1 − θB)(1 − ΘB⁴)a con varianza de a igual a 1."""
    g = np.zeros(max(n, 6))
    g[0], g[1], g[4] = (1 + th * th) * (1 + Th * Th), -th * (1 + Th * Th), -Th * (1 + th * th)
    g[3] = g[5] = th * Th
    return g[:n]


def _toeplitz(th, Th, n):
    return autocov(th, Th, n)[np.abs(np.subtract.outer(np.arange(n), np.arange(n)))]


def verosimilitud(w, th, Th):
    """(log-verosimilitud concentrada, σ_a, innovaciones tipificadas) exactas."""
    n = len(w)
    L = np.linalg.cholesky(_toeplitz(th, Th, n))
    u = np.linalg.solve(L, w)
    s2 = float(u @ u) / n
    return -n / 2 * math.log(s2) - float(np.log(np.diag(L)).sum()), math.sqrt(s2), u


def acf(y, n=16):
    d = y - y.mean()
    return np.array([float(d[s:] @ d[:-s]) for s in range(1, n + 1)]) / float(d @ d)


def ljung_box(r, n, m):
    return n * (n + 2) * float((r[:m] ** 2 / (n - np.arange(1, m + 1))).sum())


@lru_cache(maxsize=128)
def _pronostico(th, Th, origen):
    """Media y desviación de x en los ocho trimestres siguientes, condicionadas a las `origen` primeras observaciones."""
    x = _XL[:origen]
    w = diferenciar(x, 1, 1)
    n = len(w)
    S = _toeplitz(th, Th, n + _H)
    A = np.linalg.solve(S[:n, :n], S[:n, n:]).T
    m, V = A @ w, S[n:, n:] - A @ S[:n, n:]
    sa = verosimilitud(w, th, Th)[1]
    # x_t = w_t + x_{t−1} + x_{t−4} − x_{t−5}: se suman los cambios; C lleva las w futuras a las x futuras
    z, C = list(x), np.zeros((_H, _H))
    for h in range(_H):
        z.append(m[h] + z[-1] + z[-4] - z[-5])
        C[h, h] = 1
        for j, s in ((h - 1, 1), (h - 4, 1), (h - 5, -1)):
            if j >= 0:
                C[h] += s * C[j]
    return np.array(z[origen:]), sa * np.sqrt(np.diag(C @ V @ C.T)), sa


def _leer(p):
    return int(round(p["d"])), int(round(p["s"])), round(p["th"], 6), round(p["Th"], 6), int(round(p["origen"]))


def _resultados(p):
    d, s, th, Th, o = _leer(p)
    y = diferenciar(_XL, d, s)
    r = acf(y)
    f, e, sa = _pronostico(th, Th, o)
    g = autocov(th, Th, 6)
    real = _XL[o:o + _H]
    k = len(real)
    return {"r₁ de la serie elegida": float(r[0]), "r₄ de la serie elegida": float(r[3]), "r₈ de la serie elegida": float(r[7]), "Q(12) de la serie elegida": ljung_box(r, len(y), 12),
            "ρ₁ del modelo": float(g[1] / g[0]), "ρ₄ del modelo": float(g[4] / g[0]), "desviación σ de las perturbaciones": sa,
            "error típico a un trimestre": float(e[0]), "error del pronóstico (RMSE, en logaritmos)": float(np.sqrt(np.mean((f[:k] - real) ** 2)))}


def _curvas(p):
    d, s, th, Th, o = _leer(p)
    r = _resultados(p)
    if p["vista"] < 0.5:
        y = diferenciar(_XL, d, s)
        a, b = acf(y), 2 / math.sqrt(len(y))
        px, py = [], []
        for k, h in enumerate(a, 1):
            px += [k - 0.3, k - 0.3, k + 0.3, k + 0.3, np.nan]
            py += [0.0, float(h), float(h), 0.0, np.nan]
        e = np.array([0.5, 16.5])
        return {"lineas": {"ACF de la muestra": (np.array(px[:-1]), np.array(py[:-1]), config.AZUL2), "dos errores estándar": (*M.unir((e, [b, b]), (e, [-b, -b])), config.ROJO),
                           "cero": (e, np.zeros(2), config.GRIS)},
                "anotacion": f"d = {d}, D = {s}\n$r_1$ = {a[0]:.2f},  $r_4$ = {a[3]:.2f},  $r_8$ = {a[7]:.2f}"}
    f, e, sa = _pronostico(th, Th, o)
    t = 1960 + np.arange(len(_Y)) / 4
    tf = 1960 + (o + np.arange(_H)) / 4
    i0, i1 = max(0, o - 12), min(len(_Y), o + _H)
    media = np.exp(f + e * e / 2)
    return {"lineas": {"observado": (t[i0:i1], _Y[i0:i1], config.AZUL2), "límites del 95%": (*M.unir((tf, np.exp(f - 1.96 * e)), (tf, np.exp(f + 1.96 * e))), config.ROJO)},
            "puntos": [(float(a), float(b), "") for a, b in zip(tf, media)],
            "anotacion": f"θ = {th:g},  Θ = {Th:g}\nσ = {sa:.3f}\nRMSE (logaritmos): {r['error del pronóstico (RMSE, en logaritmos)']:.3f}"}


def _ecuaciones_calibradas(p):
    d, s, th, Th, o = _leer(p)
    r = _resultados(p)
    f, e, sa = _pronostico(th, Th, o)
    return [f"w_t = (1-B)^{{{d}}}\\,(1-B^4)^{{{s}}}\\,x_t, \\qquad r_1 = {r['r₁ de la serie elegida']:.3f}, \\quad r_4 = {r['r₄ de la serie elegida']:.3f}",
            f"(1-B)(1-B^4)\\,x_t = (1 - {th:g}\\,B)(1 - {Th:g}\\,B^4)\\,a_t, \\qquad \\hat\\sigma_a = {sa:.4f}",
            f"\\rho_1 = {r['ρ₁ del modelo']:.3f}, \\quad \\rho_4 = {r['ρ₄ del modelo']:.3f}, \\quad \\rho_3 = \\rho_5 = {r['ρ₁ del modelo'] * r['ρ₄ del modelo']:.3f}",
            f"\\hat x_{{{o}}}(1) = {f[0]:.3f} \\pm 1.96\\,({e[0]:.3f})"]


_P0 = {"d": 1.0, "s": 1.0, "th": 0.68, "Th": 0.31, "origen": 76.0, "vista": 0.0}


def _v_tsay():
    """Ejemplo 2.3: la máxima verosimilitud exacta da θ = 0,678, Θ = 0,314, σ = 0,089 y Q(12) = 10,0 (p = 0,44)."""
    w = diferenciar(_XL, 1, 1)
    a, b = 0.678, 0.314
    mejor = max((verosimilitud(w, u, v)[0], u, v) for u in np.arange(0.50, 0.86, 0.02) for v in np.arange(0.10, 0.54, 0.02))
    l0, s, u = verosimilitud(w, a, b)
    Q = ljung_box(acf(u, 12), len(w), 12)
    ok = abs(mejor[1] - a) <= 0.02 and abs(mejor[2] - b) <= 0.02 and l0 > mejor[0] - 0.02 and abs(s - 0.089) < 5e-4 and abs(Q - 10) < 0.4
    return bool(ok), f"máximo en θ = {mejor[1]:.2f}, Θ = {mejor[2]:.2f}; σ = {s:.4f}; Q(12) = {Q:.2f}, p = {1 - D.cdf_chi2(Q, 10):.2f}"


def _v_autocov():
    """Las autocovarianzas impresas frente a las de los pesos de la media móvil 1, −θ, 0, 0, −Θ, θΘ y a una serie simulada."""
    g, peor, sim = np.random.default_rng(282), 0.0, 0.0
    for th, Th in ((0.68, 0.31), (-0.5, 0.8), (0.9, -0.9)):
        c = np.array([1, -th, 0, 0, -Th, th * Th])
        peor = max(peor, max(abs(float(c[k:] @ c[:6 - k]) - autocov(th, Th, 6)[k]) for k in range(6)))
        a = g.standard_normal(200005)
        w = sum(c[k] * a[5 - k:len(a) - k] for k in range(6))
        r = acf(w, 6)
        sim = max(sim, float(np.abs(r[:5] - autocov(th, Th, 6)[1:] / autocov(th, Th, 6)[0]).max()))
    th, Th = 0.68, 0.31
    q = autocov(th, Th, 6) / autocov(th, Th, 6)[0]
    ok = abs(q[1] + th / (1 + th * th)) < 1e-12 and abs(q[4] + Th / (1 + Th * Th)) < 1e-12 and abs(q[3] - q[1] * q[4]) < 1e-12
    return ok and peor < 1e-12 and sim < 0.012, f"tres modelos: autocovarianzas exactas (error {peor:.0e}); ACF simulada a {sim:.3f}; ρ₃ = ρ₅ = ρ₁ρ₄"


def _v_diferencias():
    """El orden de las diferencias no importa, el producto da x_t − x_{t−1} − x_{t−4} + x_{t−5}, y se deshace sumando."""
    x = _XL
    a = diferenciar(x, 1, 1)
    b = np.diff(x[4:] - x[:-4])
    c = x[5:] - x[4:-1] - x[1:-4] + x[:-5]
    z = list(x[:5])
    for v in a:
        z.append(v + z[-1] + z[-4] - z[-5])
    return float(max(np.abs(a - b).max(), np.abs(a - c).max(), np.abs(np.array(z) - x).max())) < 1e-12, "las tres formas coinciden y al sumar los cambios se recupera la serie"


def _v_acf():
    """Lo que la obra lee en su figura 2.14: con una diferencia, ACF fuerte en 4, 8 y 12; con las dos, negativa en 1 y marginal en 4."""
    r1, r2, r0 = acf(diferenciar(_XL, 1, 0)), acf(diferenciar(_XL, 1, 1)), acf(_XL)
    b = 2 / math.sqrt(79)
    ok = min(r1[3], r1[7], r1[11]) > 0.45 and r2[0] < -b and -0.3 < r2[3] < -0.15 and r0[15] > 0.3
    return bool(ok), f"Δx: r₄ = {r1[3]:.2f}, r₈ = {r1[7]:.2f}, r₁₂ = {r1[11]:.2f}; ΔΔ₄x: r₁ = {r2[0]:.2f}, r₄ = {r2[3]:.2f} (banda {b:.2f})"


def _v_pronostico():
    """El pronóstico exacto frente a la recurrencia con perturbaciones, y la varianza frente a los pesos ψ; y los ocho valores reales caen en sus límites."""
    th, Th = 0.68, 0.31
    f, e, sa = _pronostico(th, Th, 76)
    w = diferenciar(_XL[:76], 1, 1)
    a = np.zeros(len(w) + _H)
    for t in range(len(w)):
        a[t] = w[t] + th * (a[t - 1] if t > 0 else 0) + Th * (a[t - 4] if t > 3 else 0) - th * Th * (a[t - 5] if t > 4 else 0)
    z = list(_XL[:76])
    for h in range(_H):
        t = len(w) + h
        z.append(-th * a[t - 1] - Th * a[t - 4] + th * Th * a[t - 5] + z[-1] + z[-4] - z[-5])
    c = np.array([1, -th, 0, 0, -Th, th * Th, 0, 0])
    psi = np.zeros(_H)
    for j in range(_H):
        psi[j] = c[j] + (psi[j - 1] if j > 0 else 0) + (psi[j - 4] if j > 3 else 0) - (psi[j - 5] if j > 4 else 0)
    v = sa * np.sqrt(np.cumsum(psi ** 2))
    dentro = int(np.sum(np.abs(_XL[76:] - f) < 1.96 * e))
    return float(np.abs(np.array(z[76:]) - f).max()) < 0.02 and float(np.abs(v / e - 1).max()) < 0.01 and dentro == 8, \
        f"media a {np.abs(np.array(z[76:]) - f).max():.3f} de la recurrencia; desviación a {100 * np.abs(v / e - 1).max():.2f}% de la de los pesos ψ; {dentro} de 8 dentro de los límites"


MODELO = Modelo(
    id="e202", nivel=17, nombre="ARIMA estacional: diferencias, modelo de las aerolíneas y pronóstico",
    xlabel="Retardo (o año)", ylabel="Autocorrelación (o beneficio por acción)",
    parametros=[
        Parametro("d", _P0["d"], 0, 1, 1, "Diferencias d", grupo="identificación", unidad="", definicion="cuántas veces se resta el trimestre anterior"),
        Parametro("s", _P0["s"], 0, 1, 1, "Diferencias estacionales D", grupo="identificación", unidad="", definicion="cuántas veces se resta el mismo trimestre del año anterior"),
        Parametro("th", _P0["th"], -0.9, 0.9, 0.01, "Coeficiente θ", grupo="modelo", unidad="", definicion="media móvil regular del modelo de las aerolíneas"),
        Parametro("Th", _P0["Th"], -0.9, 0.9, 0.01, "Coeficiente estacional Θ", grupo="modelo", unidad="", definicion="media móvil estacional del modelo de las aerolíneas"),
        Parametro("origen", _P0["origen"], 40, 76, 4, "Último trimestre usado", grupo="pronóstico", unidad="trimestre", definicion="cuántos trimestres se usan; se pronostican los ocho siguientes (76 = cuarto de 1978)"),
        Parametro("vista", _P0["vista"], 0, 1, 1, "Gráfico (0 ACF, 1 pronóstico)", grupo="gráfico", unidad="", definicion="con 0, la ACF de la serie diferenciada; con 1, el pronóstico y sus límites"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Una serie crece y repite un dibujo cada año: ¿qué hay que restar para poder modelarla, y cómo se vuelve después al nivel para pronosticar?",
        contexto="Los procesos ARMA son estacionarios y una serie económica casi nunca lo es. Box y Jenkins la diferencian hasta que lo sea, con una diferencia regular para la tendencia y otra "
                 "estacional para el dibujo del año, modelan lo que queda y suman los cambios para volver.",
        autores="Box y Jenkins; exposición y ejemplo de Tsay (2001), sección 2.8, y de Enders (2015), sección 2.11.",
        supuestos=["El logaritmo hace lineal el crecimiento y estable la variación.", "Las perturbaciones son normales, independientes y de varianza constante.", "La estación tiene periodo 4."],
        variables=[("x_t", "logaritmo del beneficio por acción — dato"), ("d, D", "diferencias regulares y estacionales — exógenas"), ("θ, Θ", "coeficientes de media móvil — exógenos"),
                   ("w_t", "serie diferenciada — endógena"), ("σ", "desviación de las perturbaciones — endógena")],
        ecuaciones=[
            Ecuacion("\\Delta x_t = (1-B)\\,x_t = x_t - x_{t-1}, \\qquad \\Delta_s y_t = (1-B^s)\\,y_t = y_t - y_{t-s}", "diferencia regular y estacional", "una quita la tendencia; la otra compara con el mismo trimestre del año anterior",
                     Fuente(282, "74", 99, "The conventional difference", "diferencias"), "s. n.", relacion="literal"),
            Ecuacion("\\Delta_4\\,\\Delta x_t = x_t - x_{t-1} - x_{t-4} + x_{t-5}", "las dos a la vez", "el cambio del trimestre menos el cambio del mismo trimestre un año antes",
                     Fuente(282, "74", 99, "we take another difference of the data", "las dos"), "s. n.", relacion="literal"),
            Ecuacion("(1-B^s)(1-B)\\,x_t = (1-\\theta\\,B)(1-\\Theta\\,B^s)\\,a_t", "modelo de las aerolíneas", "ARIMA(0, 1, 1)(0, 1, 1): dos diferencias y dos medias móviles que se multiplican",
                     Fuente(282, "75", 100, "This model is referred to as the airline model in the literature", "modelo"), "(2.41)", relacion="literal"),
            Ecuacion("Var(w_t) = (1+\\theta^2)(1+\\Theta^2)\\,\\sigma_a^2, \\qquad \\rho_1 = \\frac{-\\theta}{1+\\theta^2}, \\qquad \\rho_s = \\frac{-\\Theta}{1+\\Theta^2}", "varianza y autocorrelaciones", "solo hay memoria de un trimestre y de un año",
                     Fuente(282, "75", 100, "Consequently, the ACF of the", "ACF"), "s. n.", relacion="literal"),
            Ecuacion("\\rho_{s-1} = \\rho_{s+1} = \\rho_1\\,\\rho_s = \\frac{\\theta\\,\\Theta}{(1+\\theta^2)(1+\\Theta^2)}", "interacción", "los retardos vecinos del año heredan el producto: la huella del modelo multiplicativo",
                     Fuente(282, "75", 100, "Consequently, the ACF of the", "interacción"), "s. n.", relacion="literal"),
            Ecuacion("x_{t} = w_{t} + x_{t-1} + x_{t-4} - x_{t-5}", "volver al nivel", "se suman los cambios y los cambios estacionales",
                     Fuente(9609, "101", 113, "The first 12 of the forecasted", "volver al nivel"), "s. n.", relacion="literal", notacion="m → w; ln(M1) → x")],
        derivacion=["w_t = a_t - \\theta\\,a_{t-1} - \\Theta\\,a_{t-4} + \\theta\\,\\Theta\\,a_{t-5}",
                    "\\gamma_0 = (1 + \\theta^2 + \\Theta^2 + \\theta^2\\Theta^2)\\,\\sigma_a^2 = (1+\\theta^2)(1+\\Theta^2)\\,\\sigma_a^2",
                    "\\gamma_1 = (-\\theta - \\theta\\,\\Theta^2)\\,\\sigma_a^2, \\quad \\gamma_4 = (-\\Theta - \\theta^2\\,\\Theta)\\,\\sigma_a^2, \\quad \\gamma_3 = \\gamma_5 = \\theta\\,\\Theta\\,\\sigma_a^2",
                    "\\rho_1 = \\frac{-\\theta}{1+\\theta^2}, \\qquad \\rho_4 = \\frac{-\\Theta}{1+\\Theta^2}, \\qquad \\rho_3 = \\rho_5 = \\rho_1\\,\\rho_4"],
        intuicion="Sin diferenciar, cada trimestre se parece al anterior y la ACF apenas baja. Con una diferencia asoma la estación, con barras altas en 4, 8 y 12. Con las dos queda una serie de "
                  "memoria corta, que se modela con dos números.",
        equilibrio="El pronóstico repite el dibujo del año y crece; sus límites se ensanchan porque los errores se acumulan al sumar los cambios.",
        limitaciones=["Diferenciar de más introduce memoria que no había.", "Si la estación es fija, bastan variables ficticias.", "Los límites suponen que el modelo es el verdadero.",
                      "La obra reestima el modelo con 76 datos y no imprime esos coeficientes: aquí se usan los de la muestra entera, a dos cifras.",
                      "La serie es la de la base de R; la obra la dibuja y no la imprime."],
        evolucion="La ACF y la PACF de los procesos sin diferenciar están en e199; las variables ficticias y los índices, en e193. Contrastar si hace falta la diferencia es la raíz unitaria "
                  "(econometría, r26).",
        fuentes=[Fuente(282, "72", 97, "cyclical pattern repeats itself every year so that the periodicity of the series is", "los datos"),
                 Fuente(282, "76", 101, "Based on the exact likelihood method", "estimación"),
                 Fuente(9609, "102", 114, "the latter is called the airline model", "notación ARIMA"),
                 Fuente(9609, "190", 202, "first difference of a unit root process is stationary", "por qué diferenciar")],
        graficos=[FuenteGrafica("reproduce", Fuente(282, "74", 99, "Sample ACF of the log series of quarterly earning per share of Johnson and Johnson", "ACF"),
                                "Figure 2.14", "retardo en el horizontal y autocorrelación en el vertical",
                                "la ACF con sus bandas para d y D elegidas: los cuatro paneles son las cuatro combinaciones (la obra dibuja también el retardo 0)"),
                  FuenteGrafica("reproduce", Fuente(282, "77", 102, "Out-of-sample point and interval forecasts for the quarterly earning of Johnson and John", "pronóstico"),
                                "Figure 2.15", "año en el horizontal y beneficio por acción en el vertical", "lo observado, los pronósticos como puntos y los límites del 95%, con origen en el cuarto trimestre de 1978")],
    ),
    escenarios=[
        Escenario("sin_diferenciar", "la serie en logaritmos, sin diferenciar", {"d": 0.0, "s": 0.0},
                  "La ACF empieza en 0,96 y baja muy despacio: la serie tiene tendencia y así no se puede modelar con un ARMA.",
                  cadena=["tendencia", "cada dato se parece al anterior", "ACF que no decae", "hay que diferenciar"],
                  fuente=Fuente(282, "73", 98, "which indicates that the quarterly log earning per share has strong", "sin diferenciar")),
        Escenario("una_diferencia", "una diferencia regular", {"s": 0.0},
                  "Se va la tendencia y queda el dibujo del año: barras altas en los retardos 4, 8, 12 y 16.",
                  cadena=["se resta el trimestre anterior", "queda la estación", "ACF alta en múltiplos de 4", "falta la diferencia estacional"],
                  fuente=Fuente(282, "74", 99, "when the lag is a multiple of periodicity 4", "una diferencia")),
        Escenario("pronostico", "pronóstico de 1979 y 1980", {"vista": 1.0},
                  "Los ocho pronósticos repiten la estación, quedan cerca de lo observado y todos los valores reales caen dentro de los límites.",
                  cadena=["modelo con 76 trimestres", "se pronostican los cambios", "se suman para volver al nivel", "límites que se ensanchan"],
                  fuente=Fuente(282, "76", 101, "The forecasts show a strong seasonal pattern and are close", "pronóstico")),
        Escenario("estacion_fija", "pronóstico con Θ = 0,9: estación casi fija", {"vista": 1.0, "Th": 0.9},
                  "Con Θ cerca de uno el modelo trata la estación como fija: cada año nuevo apenas la corrige.",
                  cadena=["Θ → 1", "estación casi determinista", "el último año pesa poco", "parecido a variables ficticias"],
                  fuente=Fuente(282, "76", 101, "deterministic seasonality is a", "estación fija")),
    ],
    verificaciones=[
        Verificacion("la estimación de Tsay con verosimilitud exacta", _v_tsay),
        Verificacion("autocovarianzas del modelo", _v_autocov),
        Verificacion("diferenciar y volver", _v_diferencias),
        Verificacion("lo que se lee en la figura 2.14", _v_acf),
        Verificacion("pronóstico y límites", _v_pronostico),
    ],
)

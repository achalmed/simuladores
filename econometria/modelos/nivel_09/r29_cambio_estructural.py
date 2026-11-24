"""simuladores/econometria/modelos/nivel_09/r29_cambio_estructural.py — cambio estructural: Chow, QLR, Bai-Perron y Zivot-Andrews (sección IX).

La serie simulada de Enders (figura 2.10), con un cambio de régimen:
  y_t = 1 + 0,5·y_{t−1} + ε_t  (t ≤ τ);   y_t = (1 + d0) + (0,5 + d1)·y_{t−1} + ε_t  (t > τ)
y, si se quiere, un segundo cambio del intercepto a mitad de lo que resta. Para cada fecha del 70 % central se calcula el F de
Chow (2.70); el mayor es el QLR de Stock y Watson (14.36), que se compara con sus propios valores críticos (figura 14.5). El
número de cambios se elige con el SBC entre todas las combinaciones de fechas (Bai y Perron) y la raíz unitaria se contrasta
con la fecha desconocida (Zivot y Andrews, modelo A).
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_T, _A0, _A1 = 150, 1.0, 0.5
_Q5, _Q1 = 5.86, 7.78                       # Stock y Watson, tabla 14.6, dos restricciones y 15 % de reducción (5 % y 1 %)
_ZA = -4.80                                 # Zivot y Andrews, modelo A, 5 % (Romero)
_H = int(0.15 * _T)                         # 22 observaciones como mínimo en cada tramo


def _segundo(t1):
    return int(t1 + (_T - t1) // 2)


def _serie(d0, d1, t1, d2, semilla, T=_T, a0=_A0, a1=_A1):
    """y_1…y_T; el primer valor es la media del primer régimen."""
    e = np.random.default_rng(_mc.SEMILLA + 2900 + semilla).standard_normal(T)
    t2 = _segundo(t1)
    y = np.empty(T)
    y[0] = a0 / (1 - a1)
    for i in range(1, T):
        t = i + 1
        y[i] = a0 + d0 * (t > t1) + d2 * (t > t2) + (a1 + d1 * (t > t1)) * y[i - 1] + e[i]
    return y


def _ssr_tramos(y):
    """SSR[i, j]: suma de cuadrados de residuos de regresar y_t en constante y y_{t−1} con las observaciones i…j−1 (de n = T − 1)."""
    z, x = y[1:] - y.mean(), y[:-1] - y.mean()
    S = [np.concatenate([[0.0], np.cumsum(v)]) for v in (np.ones(len(z)), x, z, x * x, x * z, z * z)]
    n, sx, sz, sxx, sxz, szz = (s[None, :] - s[:, None] for s in S)
    k = np.maximum(n, 1.0)
    vx, vxz, vz = sxx - sx ** 2 / k, sxz - sx * sz / k, szz - sz ** 2 / k
    return np.where(n >= 3, vz - np.where(vx > 1e-9, vxz ** 2 / np.where(vx > 1e-9, vx, 1.0), 0.0), np.inf)


def _chow(y):
    """(fechas τ, F de Chow en cada una): τ es la última observación del primer régimen."""
    A = _ssr_tramos(y)
    n = len(y) - 1
    tau = np.arange(_H + 1, n - _H + 2)
    m = tau - 1
    s12 = A[0, m] + A[m, n]
    return tau, (A[0, n] - s12) / 2 / (s12 / (n - 4))


def _bai_perron(y, kmax=3):
    """[(SSR, fechas)] del mejor ajuste con 0…kmax cambios (programación dinámica sobre los tramos admisibles)."""
    A = _ssr_tramos(y)
    n = len(y) - 1
    i, j = np.indices(A.shape)
    A = np.where(j - i >= _H, A, np.inf)
    mejor, ant, sal = A[0].copy(), [], [(float(A[0, n]), [])]
    for _ in range(kmax):
        c = mejor[:, None] + A
        ant.append(np.argmin(c, axis=0))
        mejor = np.min(c, axis=0)
        fechas, f = [], n
        for a in reversed(ant):
            f = int(a[f])
            fechas.insert(0, f + 1)
        sal.append((float(mejor[n]), fechas))
    return sal


def _sbc(ssr, k, n):
    """SBC por observación de un AR(1) con k cambios en sus dos coeficientes."""
    return math.log(ssr / n) + 2 * (k + 1) * math.log(n) / n


def _zivot_andrews(y):
    """(t mínima, fecha) del modelo A sin rezagos, y la t de Dickey-Fuller con constante (4.39), sin cambio ni tendencia."""
    n = len(y) - 1
    z, x, t = y[1:], y[:-1], np.arange(2, n + 2.0)
    Q = np.linalg.qr(np.column_stack([np.ones(n), t]))[0]
    zq, xq = z - Q @ (Q.T @ z), x - Q @ (Q.T @ x)
    x0, z0 = x - x.mean(), z - z.mean()
    b = x0 @ z0 / (x0 @ x0)
    e = z0 - b * x0
    df = (b - 1) / math.sqrt(e @ e / (n - 2) / (x0 @ x0))
    tau = np.arange(_H + 1, n - _H + 2)
    D = (t[None, :] > tau[:, None]).astype(float)
    D = D - (D @ Q) @ Q.T
    dd = np.einsum("ij,ij->i", D, D)
    xx = xq @ xq - (D @ xq) ** 2 / dd
    xz = xq @ zq - (D @ xq) * (D @ zq) / dd
    zz = zq @ zq - (D @ zq) ** 2 / dd
    b = xz / xx
    tt = (b - 1) / np.sqrt((zz - b * xz) / (n - 4) / xx)
    i = int(np.argmin(tt))
    return float(tt[i]), int(tau[i]), float(df)


@lru_cache(maxsize=64)
def _analisis(d0, d1, t1, d2, semilla):
    y = _serie(d0, d1, t1, d2, semilla)
    tau, F = _chow(y)
    bp = _bai_perron(y)
    n = len(y) - 1
    sbc = [_sbc(s, k, n) for k, (s, _) in enumerate(bp)]
    k = int(np.argmin(sbc))
    return y, tau, F, bp, sbc, k, _zivot_andrews(y)


def _de(p):
    return _analisis(float(p["d0"]), float(p["d1"]), int(round(p["t1"])), float(p["d2"]), int(round(p["muestra"])))


def _resultados(p):
    y, tau, F, bp, sbc, k, za = _de(p)
    n, i = len(y) - 1, int(np.argmax(F))
    j = int(np.argmin(np.abs(tau - int(round(p["t1"])))))
    s0, s2 = bp[0][0], bp[2][0]
    return {"QLR: mayor F": float(F[i]), "fecha del mayor F": float(tau[i]), "F de Chow en la fecha verdadera": float(F[j]),
            "F de ningún cambio contra dos": (s0 - s2) / 4 / (s2 / (n - 6)), "cambios que elige el SBC": float(k),
            "Zivot-Andrews: t mínima": za[0], "Zivot-Andrews: fecha": float(za[1]), "Dickey-Fuller con constante: t": za[2]}


def _curvas(p):
    y, tau, F, bp, sbc, k, za = _de(p)
    i = int(np.argmax(F))
    r = np.array([1.0, _T])
    fechas = ", ".join(str(f) for f in bp[k][1]) or "ninguna"
    return {"lineas": {"estadístico F": (tau, F, config.AZUL2), "valor crítico al 1 %": (r, np.full(2, _Q1), config.ROJO),
                       "valor crítico al 5 %": (r, np.full(2, _Q5), config.DORADO)},
            "puntos": [(float(tau[i]), float(F[i]), f"QLR = {F[i]:.1f}")],
            "anotacion": (f"fecha estimada: {tau[i]} (verdadera: {int(round(p['t1']))})\n"
                          f"el SBC elige {k} cambio(s): {fechas}\n"
                          f"Zivot-Andrews t = {za[0]:.2f} (crítico {_ZA:.2f}); D-F t = {za[2]:.2f}")}


def _ecuaciones_calibradas(p):
    y, tau, F, bp, sbc, k, za = _de(p)
    t1 = int(round(p["t1"]))
    return [f"y_t = {_A0:.1f} + {_A1:.2f}\\,y_{{t-1}} + \\varepsilon_t \\quad (t \\leq {t1})",
            f"y_t = {_A0 + p['d0']:.2f} + {_A1 + p['d1']:.2f}\\,y_{{t-1}} + \\varepsilon_t \\quad (t > {t1})",
            f"QLR = \\max F(\\tau) = {F.max():.2f} \\quad (5\\%: {_Q5}; \\; 1\\%: {_Q1})",
            "SBC = " + ", ".join(f"{s:.3f}" for s in sbc) + f" \\Rightarrow {k} \\; cambio(s)"]


_P0 = {"d0": 1.5, "d1": 0.15, "t1": 100.0, "d2": 0.0, "muestra": 3.0}


def _v_publicados():
    """F de Enders (p. 104) y su tabla de Bai y Perron (p. 469): del supF(k; 2) publicado se obtiene el SBC publicado."""
    f = ((49.692 - 27.564 - 21.414) / 5) / ((27.564 + 21.414) / 181)
    n, peor = 149, 0.0
    for k, (sf, sb) in enumerate(((29.57, 0.062), (16.40, 0.094), (12.51, 0.112), (10.13, 0.146), (9.16, 0.161)), 1):
        razon = 1 + sf * 2 * k / (n - 2 * (k + 1))                      # SSR_0/SSR_k
        peor = max(peor, abs(_sbc(1.0 / razon, k, n) - _sbc(1.0, 0, n) + 0.337 - sb))
    return abs(f - 0.527) < 1e-3 and peor < 2e-3, f"F = {f:.3f} (0,527); SBC con 1 a 5 cambios: error máximo {peor:.4f}"


def _v_regresion():
    """F de Chow por sumas acumuladas, contra la regresión con variables ficticias (14.35)."""
    y = _serie(1.5, 0.15, 100, 0.0, 7)
    tau, F = _chow(y)
    z, x, t = y[1:], y[:-1], np.arange(2, _T + 1)
    peor = 0.0
    for k in (0, 30, 77, len(tau) - 1):
        D = (t > tau[k]).astype(float)
        X1, X0 = np.column_stack([np.ones(_T - 1), x, D, D * x]), np.column_stack([np.ones(_T - 1), x])
        s1, s0 = (float(np.sum((z - X @ np.linalg.lstsq(X, z, rcond=None)[0]) ** 2)) for X in (X1, X0))
        peor = max(peor, abs((s0 - s1) / 2 / (s1 / (_T - 5)) / F[k] - 1))
    return peor < 1e-8, f"cuatro fechas, error relativo máximo {peor:.1e}"


def _v_bai_perron():
    """La programación dinámica, contra la búsqueda exhaustiva con dos cambios; con uno, coincide con el mayor F."""
    y = _serie(3.0, 0.0, 50, -3.0, 5)
    A, n = _ssr_tramos(y), _T - 1
    mejor = min((A[0, a] + A[a, b] + A[b, n], a + 1, b + 1) for a in range(_H, n - 2 * _H + 1) for b in range(a + _H, n - _H + 1))
    bp = _bai_perron(y)
    tau, F = _chow(y)
    return abs(bp[2][0] - mejor[0]) < 1e-8 and bp[2][1] == list(mejor[1:]) and bp[1][1] == [int(tau[np.argmax(F)])], \
        f"dos cambios: {bp[2][1]} = {list(mejor[1:])}; uno: {bp[1][1]} = {int(tau[np.argmax(F)])}"


def _v_za():
    """t de Zivot y Andrews y de Dickey-Fuller, contra mínimos cuadrados con todas las columnas."""
    y = _serie(3.0, 0.0, 75, 0.0, 4)
    n, t = _T - 1, np.arange(2, _T + 1.0)
    m, f, df = _zivot_andrews(y)

    def tt(X):
        b = np.linalg.solve(X.T @ X, X.T @ y[1:])
        e = y[1:] - X @ b
        return (b[0] - 1) / math.sqrt(e @ e / (n - X.shape[1]) * np.linalg.inv(X.T @ X)[0, 0])
    base = [y[:-1], np.ones(n), t]
    ts = {k: tt(np.column_stack(base + [(t > k).astype(float)])) for k in range(_H + 1, n - _H + 2)}
    k = min(ts, key=ts.get)
    return abs(ts[k] - m) < 1e-7 and k == f and abs(tt(np.column_stack(base[:2])) - df) < 1e-8, f"t = {m:.4f} en {f}; Dickey-Fuller {df:.4f}"


def _v_tamano():
    """Sin cambio, el QLR rechaza ≈ 5 % con su valor crítico y muchas más veces con el de la F corriente; Z-A, ≈ 5 % en un paseo aleatorio."""
    R = 600
    q = np.array([_chow(_serie(0.0, 0.0, 100, 0.0, 10000 + s))[1].max() for s in range(R)])
    a, b = float(np.mean(q > _Q5)), float(np.mean(q > _mc.f_critico(2, _T - 5)))
    z = np.array([_zivot_andrews(np.cumsum(np.random.default_rng(29000 + s).standard_normal(_T)))[0] for s in range(R)])
    c, d = float(np.percentile(z, 5)), float(np.mean(z < _ZA))
    return abs(a - 0.05) < 4 * _mc.ee_prop(0.05, R) and b > 0.25 and abs(d - 0.05) < 0.045, \
        f"QLR: {100 * a:.1f} %; con la F corriente: {100 * b:.1f} %; Zivot-Andrews: {100 * d:.1f} % (percentil 5: {c:.2f})"


_F145 = Fuente(319, "406", 441, "Los estadísticos F de Chow para contrastar la hipótesis de que el término", "los F de Chow por fecha y sus valores críticos")

MODELO = Modelo(
    id="r29", nivel=9, nombre="Cambio estructural: buscar la fecha en que cambió la relación",
    xlabel="Punto de ruptura ($\\tau$)", ylabel="Estadístico $F$",
    parametros=[
        Parametro("d0", _P0["d0"], -3, 3, 0.1, "Cambio del intercepto", grupo="proceso generador", unidad="desviaciones del error",
                  definicion="cuánto cambia el intercepto después de la fecha de ruptura (antes es 1)"),
        Parametro("d1", _P0["d1"], -0.4, 0.4, 0.05, "Cambio del coeficiente autorregresivo", grupo="proceso generador", unidad="—",
                  definicion="cuánto cambia la persistencia después de la fecha de ruptura (antes es 0,5)"),
        Parametro("t1", _P0["t1"], 10, 140, 1, "Fecha del cambio", grupo="proceso generador", unidad="periodo",
                  definicion="última observación del primer régimen; la serie tiene 150"),
        Parametro("d2", _P0["d2"], -3, 3, 0.1, "Segundo cambio del intercepto", grupo="proceso generador", unidad="desviaciones del error",
                  definicion="cambio adicional a mitad de camino entre la fecha del primero y el final de la muestra"),
        Parametro("muestra", _P0["muestra"], 1, 20, 1, "Muestra simulada", grupo="muestra", unidad="número",
                  definicion="qué sorteo de errores se usa; cambia la serie, no el proceso"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si una relación cambió en algún momento y no se sabe cuándo, ¿cómo se halla la fecha, y por qué no vale usar después la "
                 "tabla F de siempre?",
        contexto="Chow (1960) contrastó un cambio en fecha conocida. Quandt (1960) propuso buscar el mayor F, pero su distribución llegó con "
                 "Andrews (1993). Bai y Perron (1998) lo llevaron a varios cambios; Perron (1989) y Zivot y Andrews (1992), a la raíz unitaria.",
        autores="Chow (1960); Quandt (1960); Perron (1989); Zivot y Andrews (1992); Andrews (1993); Bai y Perron (1998, 2003).",
        supuestos=["Serie autorregresiva de orden uno, con errores normales de varianza uno y constante.", "Los cambios son de golpe.",
                   "Las fechas candidatas están en el 70 % central de la muestra.", "Al elegir el número de cambios se dejan variar los dos coeficientes."],
        variables=[("F(\\tau), QLR, t", "estadísticos — endógenos"), ("d_0, d_1, \\tau, d_2", "los cambios del proceso — exógenos")],
        ecuaciones=[
            Ecuacion("F = \\frac{(SSR - SSR_1 - SSR_2)/n}{(SSR_1 + SSR_2)/(T - 2n)}", "contraste de Chow",
                     "compara estimar una vez con toda la muestra y por separado antes y después; n son los coeficientes",
                     Fuente(9609, "103", 115, "Intuitively, if the restriction is not binding"), "(2.70)", relacion="literal"),
            Ecuacion("Y_t = \\beta_0 + \\beta_1Y_{t-1} + \\gamma_0D_t(\\tau) + \\gamma_1[D_t(\\tau) \\times Y_{t-1}] + u_t", "con variables ficticias",
                     "si no hay cambio, los dos últimos coeficientes son cero",
                     Fuente(319, "403", 438, "los términos de interacción es"), "(14.35)", relacion="algebra",
                     pasos="de (14.35), el modelo sin el otro predictor: δ₁ = γ₂ = 0"),
            Ecuacion("QLR = \\max[F(\\tau_0), F(\\tau_0 + 1), \\ldots, F(\\tau_1)]", "QLR",
                     "el mayor de los F: tiene muchas oportunidades de ser grande y necesita valores críticos mayores",
                     Fuente(319, "405", 440, "El estadístico de contraste QLR (o de sup Wald) es el mayor de los"), "(14.36)", relacion="literal"),
            Ecuacion("SBC = T\\,\\ln(SSR) + n\\,\\ln(T)", "cuántos cambios", "el número de cambios que más lo reduce; los coeficientes de cada tramo cuentan en n",
                     Fuente(9609, "69", 81, "In the text, we use the following formulas"), "s. n.", relacion="literal",
                     notacion="«sum of squared residuals» → SSR; el programa lo calcula por observación, que ordena igual"),
            Ecuacion("y_t = \\alpha_0 + \\alpha_1y_{t-1} + \\alpha_2t + \\mu_2D^L_t(\\lambda) + \\varepsilon_t, \\quad D^L_t(\\lambda) = I(t > \\lambda T)", "Zivot y Andrews, modelo A",
                     "se estima con cada fecha y se toma la t de α₁ = 1 más negativa",
                     Fuente(8616, "32", 41, "Para implementar la prueba de Zivot y Andrews se siguen estos"), "s. n.", relacion="algebra",
                     pasos="del modelo A con p = 0: sin rezagos de la diferencia"),
            Ecuacion("\\hat\\lambda = argmin_\\lambda\\; t_{\\alpha_1}(\\lambda)", "fecha de Zivot y Andrews", "la que hace más plausible la serie estacionaria con un salto",
                     Fuente(8616, "33", 42, "Paso 3 Se define el punte de quiebre"), "s. n.", relacion="literal"),
        ],
        derivacion=["SSR \\geq SSR_1 + SSR_2 \\Rightarrow F \\geq 0",
                    "F(\\tau) \\text{ es mayor cuando } SSR_1 + SSR_2 \\text{ es menor: } \\hat\\tau = argmax\\,F(\\tau) = argmin\\,(SSR_1 + SSR_2)",
                    "t \\leq \\tau: \\; E(y) = \\frac{1}{1 - 0.5} = 2, \\qquad t > \\tau: \\; E(y) = \\frac{1 + d_0}{1 - 0.5 - d_1}",
                    "SBC_k = T\\,\\ln(SSR_k) + 2(k+1)\\,\\ln(T), \\quad k = 0, 1, 2, 3"],
        intuicion="Se parte la muestra en cada fecha posible y se mira cuánto mejora el ajuste. La fecha en que más mejora es la estimada. "
                  "Pero quien prueba cien fechas y se queda con la mejor siempre encuentra algo: por eso hay que exigir más.",
        equilibrio="Con un cambio grande y centrado, F sube hasta la fecha verdadera y baja después. Sin cambio, F vaga por debajo de 5,86 en "
                   "diecinueve de cada veinte muestras.",
        limitaciones=["Cerca de los extremos no se busca: un cambio reciente queda fuera.",
                      "Dos cambios que se compensan pueden dejar pequeño el F de uno solo.",
                      "Un salto de la media se parece a una raíz unitaria y al revés: ninguna prueba los separa siempre.",
                      "La varianza del error no cambia aquí; si cambiara, el F de Chow no valdría.",
                      "El proceso es el que simula Enders; el segundo cambio y el tamaño de los deslizadores son ilustrativos."],
        evolucion="Generaliza la prueba de Chow de r11 a fecha desconocida y explica uno de los fallos de las pruebas de raíz unitaria (r26).",
        fuentes=[_F145, Fuente(9609, "106", 118, "In order to illustrate a breaking series, the first panel of Figure", "la serie simulada con un cambio en la observación 101"),
                 Fuente(9609, "469", 481, "Notice that the", "la tabla de Bai y Perron de la serie simulada"),
                 Fuente(8616, "34", 43, "Se compara el valor mínimo", "los valores críticos de Zivot y Andrews")],
        graficos=[FuenteGrafica("reproduce", _F145, "FIGURA 14.5", "la fecha de ruptura en el horizontal y el estadístico F en el vertical",
                                "el F de Chow de cada fecha del 70 % central, los valores críticos al 5 % y al 1 % y el punto más alto (QLR); con la serie "
                                "simulada de Enders (su figura 2.11 trae la misma curva de F)")],
    ),
    escenarios=[
        Escenario("sin_cambio", "la relación no cambió nunca", {"d0": 0.0, "d1": 0.0},
                  "F se mueve al azar y queda por debajo del valor crítico, aunque alguna fecha siempre sea la mayor. La fecha estimada no significa nada.",
                  cadena=["sin cambio", "F pequeño en todas las fechas", "QLR < 5,86", "el SBC elige 0"],
                  fuente=Fuente(319, "405", 440, "hipótesis nula, lo que conlleva que los valores críticos del QLR sean mayores")),
        Escenario("salto_de_media", "el intercepto salta 3 a mitad de la muestra y la persistencia no cambia", {"d0": 3.0, "d1": 0.0, "t1": 75.0},
                  "Es el salto que simula Enders: el intercepto sube 3 y la media, 6 (en su figura 4.9, de 0 a 6; aquí, de 2 a 8). Dickey-Fuller, que no sabe del salto, da una t mayor que −2,86 y no rechaza la raíz unitaria; Zivot-Andrews "
                  "la rechaza y acierta la fecha.",
                  cadena=["salto de la media", "valores bajos siguen a bajos y altos a altos", "Dickey-Fuller sesgado hacia la raíz unitaria", "Zivot-Andrews rechaza"],
                  fuente=Fuente(9609, "229", 241, "test is biased toward accepting the null hypothesis of a unit root")),
        Escenario("cambios_que_se_compensan", "el intercepto sube 3 en 50 y vuelve a bajar en 100", {"d0": 3.0, "d1": 0.0, "t1": 50.0, "d2": -3.0},
                  "Con una sola fecha, ninguna partición separa bien los regímenes y el F es mucho menor que con un salto único. Al buscar dos fechas a la vez, el SBC encuentra las dos.",
                  cadena=["sube y baja", "una sola fecha mezcla regímenes", "↓ F de un cambio", "dos fechas a la vez: SBC elige 2"],
                  fuente=Fuente(9609, "468", 480, "The sequential method can work poorly if the series is highly persistent or if the")),
        Escenario("cambio_al_final", "el cambio ocurre en la observación 140", {"t1": 140.0},
                  "La fecha verdadera está fuera del 70 % central y no se examina: con diez datos del régimen nuevo no hay cómo estimarlo, y la fecha estimada es otra.",
                  cadena=["cambio reciente", "fecha fuera del rango", "pocos datos del régimen nuevo", "fecha mal estimada"],
                  fuente=Fuente(319, "404", 439, "no pueden estar demasiado cerca del principio o del final")),
    ],
    verificaciones=[
        Verificacion("F y SBC publicados por Enders", _v_publicados),
        Verificacion("F por sumas = variables ficticias", _v_regresion),
        Verificacion("Bai-Perron contra búsqueda exhaustiva", _v_bai_perron),
        Verificacion("Zivot-Andrews contra MCO", _v_za),
        Verificacion("tamaño de QLR y de Zivot-Andrews", _v_tamano),
    ],
)

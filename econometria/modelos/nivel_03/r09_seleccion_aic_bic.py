"""simuladores/econometria/modelos/nivel_03/r09_seleccion_aic_bic.py — selección de modelos: AIC, BIC y R² ajustado (III).

Diez regresores ordenados y ortogonales (x_j'x_j = n, x_j'x_k = 0); los k₀ primeros importan, con coeficientes β_j = b·d^(j−1).
Se ajustan los once modelos anidados k = 0, 1, …, 10 (más la constante) y cada criterio elige el suyo:
  AIC = ln(SSR/n) + 2(k+1)/n     BIC = ln(SSR/n) + (k+1)·ln n/n     R² ajustado: máximo de 1 − (n−1)/(n−k−1)·SSR/SST
Con diseño ortogonal b_j ~ N(β_j, σ²/n) independientes y SSR_k = SSR₁₀ + n·Σ_{j>k} b_j²: la simulación es exacta con esos
estadísticos suficientes, sin generar las n filas (se comprueba contra el ajuste con datos).
"""

from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_K, _REPS = 10, 6000
_NOMBRES = ("AIC", "BIC", "R² ajustado")


def _betas(p):
    k0 = int(round(p["k0"]))
    b = p["b"] * p["d"] ** np.arange(_K)
    b[k0:] = 0.0
    return b


def _elegir(ssr, sst, n):
    """Orden elegido por cada criterio: ssr es (réplicas × 11) y sst (réplicas)."""
    k = np.arange(_K + 1)
    lg = np.log(ssr / n)
    return (np.argmin(lg + 2 * (k + 1) / n, axis=1), np.argmin(lg + (k + 1) * np.log(n) / n, axis=1),
            np.argmax(1 - (n - 1) / (n - k - 1) * ssr / sst[:, None], axis=1))


@lru_cache(maxsize=32)
def _simular(n, k0, b, d, sigma, reps=_REPS, semilla=_mc.SEMILLA + 9):
    """({criterio: órdenes elegidos}, {criterio: riesgo de predicción por réplica})."""
    rng = np.random.default_rng(semilla)
    be = _betas({"k0": k0, "b": b, "d": d})
    bh = be + sigma / np.sqrt(n) * rng.standard_normal((reps, _K))
    full = sigma ** 2 * rng.chisquare(n - _K - 1, reps)
    resto = n * np.cumsum(bh[:, ::-1] ** 2, axis=1)[:, ::-1]
    ssr = full[:, None] + np.column_stack([resto, np.zeros(reps)])
    orden = dict(zip(_NOMBRES, _elegir(ssr, ssr[:, 0], n)))
    # riesgo: Σ_{j≤k}(b_j − β_j)² + Σ_{j>k} β_j², el error medio al predecir E(y) con x de la misma escala
    err = np.column_stack([np.zeros(reps), np.cumsum((bh - be) ** 2, axis=1)])
    falta = np.concatenate([np.cumsum(be[::-1] ** 2)[::-1], [0.0]])
    riesgo = {c: err[np.arange(reps), k] + falta[k] for c, k in orden.items()}
    return orden, riesgo


@lru_cache(maxsize=32)
def _logs(n, k0, b, d, sigma):
    rng = np.random.default_rng(_mc.SEMILLA + 99)
    bh = _betas({"k0": k0, "b": b, "d": d}) + sigma / np.sqrt(n) * rng.standard_normal((_REPS, _K))
    resto = n * np.cumsum(bh[:, ::-1] ** 2, axis=1)[:, ::-1]
    ssr = (sigma ** 2 * rng.chisquare(n - _K - 1, _REPS))[:, None] + np.column_stack([resto, np.zeros(_REPS)])
    return np.log(ssr / n).mean(axis=0)


def _medias_log(p):
    """Media de ln(SSR_k/n) en las réplicas, para k = 0 … 10."""
    return _logs(int(round(p["n"])), int(round(p["k0"])), p["b"], p["d"], p["sigma"])


def _sim(p):
    return _simular(int(round(p["n"])), int(round(p["k0"])), p["b"], p["d"], p["sigma"])


def _resultados(p):
    orden, riesgo = _sim(p)
    k0 = int(round(p["k0"]))
    r = {}
    for c in _NOMBRES:
        r[f"{c}: acierta el orden (%)"] = 100 * float(np.mean(orden[c] == k0))
    for c in _NOMBRES:
        r[f"{c}: regresores de más o de menos (media)"] = float(np.mean(orden[c]) - k0)
    for c in _NOMBRES:
        r[f"{c}: error de predicción (×100)"] = 100 * float(riesgo[c].mean())
    return r


def _curvas(p):
    """Valor medio de cada criterio según el número de regresores (5.125), (5.126) y ln s² (el que ordena como R² ajustado)."""
    orden, riesgo = _sim(p)
    n, k0, k = int(round(p["n"])), int(round(p["k0"])), np.arange(_K + 1)
    lg = _medias_log(p)
    crit = {"AIC": lg + 2 * (k + 1) / n, "SBIC (BIC)": lg + (k + 1) * np.log(n) / n, "$\\ln s^2$ (ordena como $\\bar R^2$)": lg + np.log(n / (n - k - 1))}
    col = (config.AZUL2, config.ROJO, config.VERDE)
    lineas = {"$\\ln \\hat\\sigma^2$ (sin castigo)": (k, lg, config.GRIS)}
    lineas.update({c: (k, v, col[i]) for i, (c, v) in enumerate(crit.items())})
    a, b = int(np.argmin(crit["AIC"])), int(np.argmin(crit["SBIC (BIC)"]))
    return {"lineas": lineas,
            "puntos": [(a, float(crit["AIC"][a]), f"mínimo de AIC: $k = {a}$"), (b, float(crit["SBIC (BIC)"][b]), f"mínimo de SBIC: $k = {b}$")],
            "anotacion": (f"orden verdadero $k_0 = {k0}$,  n = {n}\n"
                          f"lo acierta: AIC {100 * np.mean(orden['AIC'] == k0):.0f} %,  BIC {100 * np.mean(orden['BIC'] == k0):.0f} %,  $\\bar R^2$ {100 * np.mean(orden['R² ajustado'] == k0):.0f} %\n"
                          f"regresores en promedio: {orden['AIC'].mean():.1f},  {orden['BIC'].mean():.1f},  {orden['R² ajustado'].mean():.1f}")}


def _ecuaciones_calibradas(p):
    n, k0 = int(round(p["n"])), int(round(p["k0"]))
    be = _betas(p)
    t = be[max(k0 - 1, 0)] * np.sqrt(n) / p["sigma"] if k0 else 0.0
    lg = float(_medias_log(p)[k0])
    return [f"k_0 = {k0}, \\quad \\beta_1 = {be[0]:.2f}, \\quad \\beta_j = {p['d']:.2f}\\,\\beta_{{j-1}}",
            f"\\mathrm{{castigo\\ por\\ regresor:}}\\; AIC\\; 2/n = {2 / n:.4f}, \\quad BIC\\; \\ln n/n = {np.log(n) / n:.4f}",
            f"k = {k0}: \\; AIC = {lg:.3f} + \\frac{{2 \\times {k0 + 1}}}{{{n}}} = {lg + 2 * (k0 + 1) / n:.3f}, \\quad SBIC = {lg:.3f} + \\frac{{{k0 + 1}}}{{{n}}}\\ln {n} = {lg + (k0 + 1) * np.log(n) / n:.3f}",
            f"\\beta_{{k_0}}\\sqrt{{n}}/\\sigma \\;\\mathrm{{(t\\ del\\ último\\ que\\ importa):}}\\; {t:.2f}"]


_P0 = {"n": 100.0, "k0": 3.0, "b": 0.5, "d": 1.0, "sigma": 1.0}


def _v_suficientes():
    """Los estadísticos suficientes reproducen el ajuste con datos: mismas SSR y las mismas frecuencias de elección."""
    n, R = 60, 3000
    Q = np.linalg.qr(np.column_stack([np.ones(n), np.random.default_rng(101).standard_normal((n, _K))]))[0] * np.sqrt(n)
    be = _betas(dict(_P0, n=n))
    Y = Q[:, 1:] @ be + np.random.default_rng(102).standard_normal((R, n))
    Yc = Y - Y.mean(axis=1, keepdims=True)
    ssr = np.column_stack([np.sum((Y - (Y @ Q[:, :k + 1]) @ Q[:, :k + 1].T / n) ** 2, axis=1) for k in range(_K + 1)])
    ident = np.abs(ssr[:, 0] - np.sum(Yc ** 2, axis=1)).max()
    elegidos = _elegir(ssr, ssr[:, 0], n)
    orden, _r = _simular(n, 3, 0.5, 1.0, 1.0, 20000, 103)
    peor = 0.0
    for k, c in zip(elegidos, _NOMBRES):
        a, b = np.mean(k == 3), np.mean(orden[c] == 3)
        peor = max(peor, abs(a - b) / np.sqrt(b * (1 - b) * (1 / R + 1 / 20000)))
    return peor < 4 and ident < 1e-8, f"frecuencia de acierto con datos y con estadísticos suficientes: diferencia máxima {peor:.1f} errores estándar"


def _v_consistencia():
    """BIC acierta cada vez más al crecer n; AIC se estanca: sobreajusta con probabilidad que no se anula (Brooks, p. 233)."""
    f = {c: [] for c in ("AIC", "BIC")}
    for n in (50, 500, 20000):
        orden, _r = _simular(n, 3, 0.5, 1.0, 1.0, 10000, 104)
        for c in f:
            f[c].append(np.mean(orden[c] == 3))
    tarda = np.mean(_simular(20000, 3, 0.5, 1.0, 1.0, 10000, 104)[0]["AIC"] > 3)
    return f["BIC"][2] > 0.98 and f["BIC"][0] < f["BIC"][1] < f["BIC"][2] and tarda > 0.2, \
        f"BIC: {f['BIC'][0]:.2f} → {f['BIC'][1]:.2f} → {f['BIC'][2]:.3f}; AIC: {f['AIC'][0]:.2f} → {f['AIC'][1]:.2f} → {f['AIC'][2]:.2f} (sobreajusta {tarda:.0%})"


def _v_aic_un_regresor():
    """Con un solo regresor sobrante y n grande, AIC lo incluye si n·b² > 2σ²: P(χ²₁ > 2) = 15,7 %; BIC, P(χ²₁ > ln n)."""
    n, R = 5000, 60000
    rng = np.random.default_rng(105)
    z = rng.standard_normal(R) ** 2
    full = rng.chisquare(n - 2, R)
    dif = np.log(1 + z / full)
    a, b = np.mean(dif > 2 / n), np.mean(dif > np.log(n) / n)
    ta, tb = 1 - _mc.cdf_chi2(2, 1), 1 - _mc.cdf_chi2(np.log(n), 1)
    return abs(a - ta) < 4 * _mc.ee_prop(ta, R) + 1e-3 and abs(b - tb) < 4 * _mc.ee_prop(tb, R) + 1e-3, \
        f"AIC {a:.4f} (P(χ²₁ > 2) = {ta:.4f}); BIC {b:.4f} (P(χ²₁ > ln n) = {tb:.4f})"


def _v_r2_ajustado():
    """R² ajustado sube al añadir un regresor si y solo si |t| > 1 (Greene, p. 139)."""
    rng = np.random.default_rng(106)
    fallos = 0
    for _ in range(400):
        X, z = np.column_stack([np.ones(25), rng.normal(size=(25, 2))]), rng.normal(size=25)
        y = X @ [1, 0.5, 0.2] + 0.15 * z + rng.normal(size=25)
        Xz = np.column_stack([X, z])
        e0, b = y - X @ np.linalg.solve(X.T @ X, X.T @ y), np.linalg.solve(Xz.T @ Xz, Xz.T @ y)
        e1 = y - Xz @ b
        t = b[3] / np.sqrt(e1 @ e1 / 21 * np.linalg.inv(Xz.T @ Xz)[3, 3])
        fallos += ((e1 @ e1) / 21 < (e0 @ e0) / 22) != (abs(t) > 1)
    return fallos == 0, f"400 muestras, {fallos} excepciones"


def _v_exponencial():
    """La forma de Greene, s_y²(1−R²)e^{2K/n}, y el logaritmo de Brooks ordenan igual los modelos."""
    ssr, n, k = np.array([30.0, 22.0, 20.5, 20.4]), 40, np.array([1, 2, 3, 4])
    sst = 30.0
    g_aic = sst / n * (ssr / sst) * np.exp(2 * k / n)
    g_bic = sst / n * (ssr / sst) * n ** (k / n)
    ok = np.allclose(np.log(g_aic), np.log(ssr / n) + 2 * k / n) and np.allclose(np.log(g_bic), np.log(ssr / n) + k * np.log(n) / n)
    return ok, f"ln AIC(K) de Greene = AIC de Brooks; ordenan igual: mejor K = {int(k[np.argmin(g_aic)])} y {int(k[np.argmin(g_bic)])}"


MODELO = Modelo(
    id="r09", nivel=3, nombre="Selección de modelos: AIC, BIC y R² ajustado",
    xlabel="Número de regresores del modelo ($k$)", ylabel="Valor medio del criterio",
    parametros=[
        Parametro("n", _P0["n"], 20, 1000, 10, "Tamaño de la muestra n", grupo="muestra", unidad="observaciones",
                  definicion="observaciones con que se ajustan los once modelos"),
        Parametro("k0", _P0["k0"], 0, 8, 1, "Orden verdadero k₀", grupo="proceso generador", unidad="regresores",
                  definicion="cuántos de los diez regresores tienen coeficiente distinto de cero"),
        Parametro("b", _P0["b"], 0.05, 1, 0.05, "Coeficiente del primero b", grupo="proceso generador", unidad="u. de y",
                  definicion="efecto del primer regresor, en unidades de y por desviación de x"),
        Parametro("d", _P0["d"], 0.3, 1, 0.05, "Decaimiento de los coeficientes d", grupo="proceso generador", unidad="—",
                  definicion="cada coeficiente es d veces el anterior; con 1 son todos iguales"),
        Parametro("sigma", _P0["sigma"], 0.3, 3, 0.1, "Desviación del error σ", grupo="proceso generador", unidad="u. de y",
                  definicion="desviación del error"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si añadir regresores siempre mejora el ajuste, ¿qué castigo hace falta para quedarse con los que "
                 "importan, y es lo mismo acertar el modelo que predecir bien?",
        contexto="Los criterios de Akaike (1974) y de Schwarz (1978, que busca la mayor probabilidad posterior del modelo) "
                 "suman un castigo por parámetro al logaritmo de la varianza residual; el de Schwarz crece con la muestra. El "
                 "R² ajustado, que usa estimadores insesgados de las varianzas, es de Theil (1961).",
        autores="Akaike (1974); Schwarz (1978); Theil (1961) para el R² ajustado.",
        supuestos=["Modelos anidados y ordenados: el k-ésimo contiene a los anteriores.",
                   "Diseño ortogonal y errores normales e independientes.",
                   "El modelo verdadero está entre los candidatos."],
        variables=[("k", "número de regresores elegido — endógeno"), ("SSR_k", "suma de residuos del modelo k"),
                   ("k_0, \\beta_j, \\sigma", "proceso generador — exógenos"), ("n", "tamaño de la muestra")],
        ecuaciones=[
            Ecuacion("AIC = \\ln \\hat\\sigma^2 + \\frac{2k}{T}", "Akaike", "castigo fijo de 2 por parámetro (sobre T)",
                     Fuente(1785, "233", 259, "also equivalent to the residual sum of squares divided by the number of observations"), "(5.125)", relacion="literal",
                     notacion="T → n; k cuenta los parámetros: aquí, k regresores más la constante, k + 1"),
            Ecuacion("SBIC = \\ln \\hat\\sigma^2 + \\frac{k}{T}\\,\\ln T", "Schwarz (BIC)",
                     "castigo que crece con el logaritmo de la muestra",
                     Fuente(1785, "233", 259, "embodies a much stiffer penalty term than AIC"), "(5.126)", relacion="literal",
                     notacion="SBIC → BIC; T → n; k → k + 1"),
            Ecuacion("\\bar R^2 = 1 - \\frac{n-1}{n-K}(1 - R^2)", "R² ajustado",
                     "el castigo más suave; maximizarlo es minimizar s² = SSR/(n − K)",
                     Fuente(955, "139", 181, "penalizes the loss of degrees of freedom that result from adding variables to the model"), "(5-40)", relacion="literal",
                     notacion="K → k + 1"),
        ],
        derivacion=["\\mathrm{añadir\\ el\\ regresor\\ } k: \\; \\frac{SSR_{k-1}}{SSR_k} = 1 + \\frac{t_k^2}{n-k-1} \\;\\Rightarrow\\; \\Delta \\ln \\hat\\sigma^2 \\approx -\\frac{t_k^2}{n}",
                    "AIC\\ \\mathrm{lo\\ incluye\\ si}\\ t_k^2 > 2", "BIC\\ \\mathrm{lo\\ incluye\\ si}\\ t_k^2 > \\ln n",
                    "\\bar R^2\\ \\mathrm{lo\\ incluye\\ si}\\ t_k^2 > 1",
                    "\\beta_k = 0: \\; P(\\chi^2_1 > 2) = 0.157, \\quad P(\\chi^2_1 > \\ln n) \\to 0"],
        intuicion="Los tres criterios son una vara para el estadístico t: 1, √2 y √(ln n). La de AIC no cambia con la "
                  "muestra, así que siempre deja pasar algún regresor inútil; la de BIC sube, y por eso acaba acertando. "
                  "Pero si muchos efectos son pequeños, la severidad de BIC los tira y predice peor.",
        equilibrio="Al crecer n, BIC elige el orden verdadero con probabilidad que tiende a 1 y AIC conserva una "
                   "probabilidad positiva de sobreajustar.",
        limitaciones=["Los errores estándar y contrastes tras elegir el modelo con los mismos datos no son válidos.",
                      "Con regresores sin orden hay que comparar 2^K subconjuntos, y el sobreajuste empeora.",
                      "Los criterios solo comparan modelos con la misma variable dependiente y la misma muestra.",
                      "El error de predicción es el de estimar E(y) con x del mismo diseño. Calibración ilustrativa."],
        evolucion="Alternativa a ir contrastando con t y F (r05). La elección entre muchos regresores vuelve "
                  "en la sección XIII (r38, previsto).",
        fuentes=[Fuente(1785, "233", 259, "SBIC will asymptotically deliver the correct model order, while AIC will deliver on",
                        "fórmulas (5.125) y (5.126); consistencia de uno y no del otro"),
                 Fuente(955, "139", 181, "does not rise when a variable is added to a model unless the t ratio",
                        "R² ajustado y |t| > 1; AIC y BIC (5-41) y (5-42)"),
                 Fuente(955, "140", 182, "heavier penalty for degrees of freedom lost, will lean toward a simpler model",
                        "el castigo mayor de Schwarz"),
                 Fuente(1785, "232", 258, "The three most popular information criteria", "Akaike (1974) y Schwarz (1978)"),
                 Fuente(726, "279", 303, "maximizing the posterior probability", "de dónde sale el criterio de Schwarz")],
        graficos=[
            FuenteGrafica("deriva", Fuente(1785, "233", 259, "The information criteria are actually minimised"), "(5.125)",
                          "número de regresores en el horizontal; valor del criterio en el vertical",
                          "cada curva es la media en las réplicas de AIC (5.125), SBIC (5.126) y ln s² (R̄², 5-40 de "
                          "Greene) según k; los puntos son sus mínimos. Ninguna obra consultada los dibuja (Gujarati, "
                          "figura 13.3, dibuja la Cp de Mallows)",
                          busqueda=[1785, 955, 865, 1208, 1204, 1674, 340, 9824, 866]),
        ],
    ),
    escenarios=[
        Escenario("muestra_grande", "n pasa de 100 a 1000", {"n": 1000.0},
                  "BIC acierta casi siempre (95 % → 99 %); AIC sigue eligiendo mal casi con la misma frecuencia (32 % → 28 %), "
                  "porque su castigo por regresor no crece con ln n.",
                  cadena=["↑n", "↑ln n", "BIC descarta los inútiles", "AIC sigue en t² > 2", "AIC sobreajusta"],
                  fuente=Fuente(1785, "233", 259, "even with an infinite amount of data")),
        Escenario("efectos_pequenos", "ocho efectos pequeños que decaen (b = 0,3; d = 0,8)", {"k0": 8.0, "b": 0.3, "d": 0.8},
                  "El castigo mayor de BIC lo lleva a un modelo más pequeño que el verdadero (2,4 regresores de 8, en promedio); "
                  "AIC se queda con más (5,3) y predice mejor: su error es 9,2, frente a 12,7 (×100).",
                  cadena=["muchos β_j pequeños", "t_j cerca de la vara", "BIC castiga más", "BIC elige pocos"],
                  fuente=Fuente(955, "140", 182, "heavier penalty for degrees of freedom lost, will lean toward a simpler model")),
        Escenario("nada_importa", "ningún regresor importa (k₀ = 0)", {"k0": 0.0},
                  "El R² ajustado elige alguno la mayoría de las veces (74 %): es un criterio demasiado blando. BIC casi "
                  "siempre (96 %) se queda con la constante.",
                  cadena=["β = 0", "t² es χ²₁", "P(t² > 1) alta, P(t² > ln n) baja", "R² ajustado sobreajusta"],
                  fuente=Fuente(1785, "233", 259, "although it is a very soft one, which would typically select the largest models")),
    ],
    verificaciones=[
        Verificacion("simulación exacta: contra el ajuste con datos", _v_suficientes),
        Verificacion("BIC consistente, AIC no", _v_consistencia),
        Verificacion("vara de cada criterio para un regresor sobrante", _v_aic_un_regresor),
        Verificacion("R² ajustado sube si y solo si |t| > 1", _v_r2_ajustado),
        Verificacion("las fórmulas de Greene y de Brooks coinciden", _v_exponencial),
    ],
)

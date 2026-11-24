"""simuladores/econometria/modelos/nivel_06/r19_verosimilitud_trinidad.py — máxima verosimilitud y la trinidad (sección VI).

Muestra de una Poisson con media muestral ȳ (el ejemplo de Greene, 14.3 y 14.6): ln L(θ) = −nθ + ln θ·Σy − Σ ln(y!).
  MV: θ̂ = ȳ;  información I(θ) = n/θ;  hipótesis H₀: θ = θ₀
  RV = 2[ln L(θ̂) − ln L(θ₀)]   Wald = (θ̂ − θ₀)²/(θ̂/n)   LM = g(θ₀)²/I(θ₀)
Los tres miden lo mismo en tres sitios: la altura, la distancia horizontal y la pendiente. Reúne verosimilitud, puntuación,
hessiano, información de Fisher, MV y los contrastes de Wald, razón de verosimilitudes y multiplicador de Lagrange.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
from modelos.nivel_06 import _gama as gm
import config

_CRIT = _mc.chi2_critico(1)


def _lnl(t, n, ym):
    """ln L sin la constante −Σ ln(y!), que no depende de θ."""
    return n * (ym * np.log(t) - t)


def _tres(n, ym, t0):
    """(RV, Wald, LM, Wald de H₀: ln θ = ln θ₀)."""
    return (2 * float(_lnl(ym, n, ym) - _lnl(t0, n, ym)), n * (ym - t0) ** 2 / ym, n * (ym - t0) ** 2 / t0,
            n * ym * math.log(ym / t0) ** 2)


def _tamanos(n, t0):
    """Probabilidad exacta de rechazar al 5 % con H₀ cierta: Σy es Poisson de media n·θ₀."""
    mu = n * t0
    s = np.arange(0, int(mu + 12 * math.sqrt(mu) + 25))
    logp = -mu + s * math.log(mu) - np.array([math.lgamma(k + 1) for k in s])
    pr, ym = np.exp(logp), s / n
    with np.errstate(divide="ignore", invalid="ignore"):
        lr = 2 * n * (np.where(s > 0, ym * np.log(np.maximum(ym, 1e-300) / t0), 0.0) - (ym - t0))
        w = np.where(s > 0, n * (ym - t0) ** 2 / np.maximum(ym, 1e-300), np.inf)
    lm = n * (ym - t0) ** 2 / t0
    return tuple(float(pr[v > _CRIT].sum()) for v in (lr, w, lm))


def _resultados(p):
    n, ym, t0 = int(round(p["n"])), p["ym"], p["t0"]
    lr, w, lm, wl = _tres(n, ym, t0)
    a, b, c = _tamanos(n, t0)
    return {"estimador MV θ̂": ym, "error estándar asintótico de θ̂": math.sqrt(ym / n),
            "razón de verosimilitudes": lr, "Wald": w, "multiplicador de Lagrange": lm, "Wald de H₀: ln θ = ln θ₀": wl,
            "rechazo exacto de RV con H₀ cierta (%)": 100 * a, "rechazo exacto de Wald con H₀ cierta (%)": 100 * b,
            "rechazo exacto de LM con H₀ cierta (%)": 100 * c}


def _curvas(p):
    n, ym, t0 = int(round(p["n"])), p["ym"], p["t0"]
    sd = math.sqrt(ym / n)
    lo = max(0.25 * min(ym, t0), min(ym - 2.4 * sd, t0 - 0.8 * sd))
    hi = max(ym + 2.4 * sd, t0 + 0.8 * sd)
    x = np.linspace(lo, hi, 240)
    l0 = float(_lnl(ym, n, ym))
    caida = l0 - float(np.min(_lnl(x, n, ym)))
    alto = lambda t: 1 + (_lnl(t, n, ym) - l0) / caida                     # noqa: E731  cada curva en su escala
    g = lambda t: 1.1 * (-n + n * ym / t) / (-n + n * ym / lo)             # noqa: E731
    c = lambda t: 0.8 * (t - t0) / max(hi - t0, t0 - lo)                   # noqa: E731
    lr, w, lm, _wl = _tres(n, ym, t0)
    nan = np.nan
    tramos = (np.array([t0, t0, nan, ym, ym, nan, t0, ym, nan, t0, t0]),
              np.array([0.0, g(t0), nan, 0.0, c(ym), nan, 1.0, 1.0, nan, float(alto(t0)), 1.0]))
    nom = "rechaza" if lr > _CRIT else "no rechaza"
    return {"lineas": {"$\\ln L(\\theta)$": (x, alto(x), config.AZUL2), "$d\\ln L/d\\theta$": (x, g(x), config.ROJO),
                       "$c(\\theta) = \\theta - \\theta_0$": (x, c(x), config.VERDE),
                       "las tres distancias": (*tramos, config.DORADO)},
            "puntos": [(t0, 0.0, "$\\theta_0$"), (ym, 0.0, "$\\hat\\theta_{MV}$")],
            "anotacion": (f"RV = {lr:.2f},  Wald = {w:.2f},  LM = {lm:.2f}\n"
                          f"valor crítico al 5 %: {_CRIT:.2f} (RV {nom})\n"
                          "cada curva está en su propia escala vertical")}


def _ecuaciones_calibradas(p):
    n, ym, t0 = int(round(p["n"])), p["ym"], p["t0"]
    lr, w, lm, _wl = _tres(n, ym, t0)
    return [f"\\ln L(\\theta) = -{n}\\,\\theta + {n * ym:.1f}\\,\\ln\\theta - \\sum \\ln(y_i!)",
            f"RV = 2\\left[{n * ym:.1f}\\,\\ln\\frac{{{ym:.2f}}}{{{t0:.2f}}} - {n}\\,({ym:.2f} - {t0:.2f})\\right] = {lr:.3f}",
            f"W = \\frac{{({ym:.2f} - {t0:.2f})^2}}{{{ym:.2f}/{n}}} = {w:.3f}",
            f"LM = \\frac{{(-{n} + {n * ym:.1f}/{t0:.2f})^2}}{{{n}/{t0:.2f}}} = {lm:.3f}"]


_P0 = {"n": 10.0, "ym": 2.0, "t0": 1.8}

def _gama(b, r):
    """(ln L, gradiente, hessiano, gradientes por observación) de la gama de Greene (14-30) y (14-31)."""
    h = 1 / (b + gm.EDUCACION)
    ll = r * np.log(h).sum() - 20 * math.lgamma(r) + (r - 1) * np.log(gm.INGRESO).sum() - (gm.INGRESO * h).sum()
    gi = np.column_stack([-r * h + gm.INGRESO * h ** 2, np.log(h) - gm.digama(r) + np.log(gm.INGRESO)])
    H = np.array([[r * (h ** 2).sum() - 2 * (gm.INGRESO * h ** 3).sum(), -h.sum()], [-h.sum(), -20 * gm.trigama(r)]])
    return ll, gi.sum(axis=0), H, gi


def _mv_gama(restringida):
    b, r = (15.0, 1.0) if restringida else (-4.0, 3.0)
    for _ in range(200):
        _l, g, H, _g = _gama(b, r)
        paso = np.array([g[0] / H[0, 0], 0.0]) if restringida else np.linalg.solve(H, g)
        b, r = b - paso[0], r - paso[1]
        if abs(paso).max() < 1e-12:
            break
    return b, r


def _v_poisson():
    """Ejemplo de Greene: con Σy = 20 y n = 10, −2 ln λ = 0,21072 (verosimilitudes impresas con tres cifras)."""
    lu, lr = (math.exp(float(_lnl(t, 10, 2.0)) - 12.242) for t in (2.0, 1.8))
    rv = _tres(10, 2.0, 1.8)[0]
    return abs(lu * 1e7 - 0.104) < 5e-4 and abs(lr * 1e8 - 0.936) < 6e-4 and abs(rv - 0.21072) < 0.005, \
        f"L(2) = {lu:.4g} (0,104e-7); L(1,8) = {lr:.4g} (0,936e-8); RV = {rv:.4f} (0,21072 con las cifras redondeadas)"


def _v_gama():
    """Tabla 14.1 de Greene: la gama con datos publicados, estimada con y sin la restricción ρ = 1."""
    bu, ru = _mv_gama(False)
    br, rr = _mv_gama(True)
    lu, lr = _gama(bu, ru)[0], _gama(br, rr)[0]
    ok = abs(bu + 4.7185) < 2e-3 and abs(ru - 3.1509) < 3e-4 and abs(br - 15.6027) < 1e-4 and abs(lu + 82.91605) < 2e-4 and abs(lr + 88.43626) < 1e-4
    return ok, f"sin restringir β = {bu:.4f}, ρ = {ru:.4f}, ln L = {lu:.5f}; ρ = 1: β = {br:.4f}, ln L = {lr:.5f}"


def _v_gama_contrastes():
    """RV 11,0404; Wald 7,3384; LM 15,687 (con el producto de gradientes) y 5,1162 (con el hessiano), como en la obra.

    La obra imprime (3,1517 − 1)² en el Wald y 3,1509 en su tabla: con el estimador de la tabla da 7,333; se comprueba a 0,01."""
    bu, ru = _mv_gama(False)
    br, rr = _mv_gama(True)
    lu, _g, Hu, _gi = _gama(bu, ru)
    lr, g, H, gi = _gama(br, rr)
    rv, w = 2 * (lu - lr), (ru - 1) ** 2 / np.linalg.inv(-Hu)[1, 1]
    ml_b, ml_h = float(g @ np.linalg.solve(gi.T @ gi, g)), float(g @ np.linalg.solve(-H, g))
    return abs(rv - 11.0404) < 2e-3 and abs(w - 7.3384) < 1e-2 and abs(ml_b - 15.687) < 2e-2 and abs(ml_h - 5.1162) < 2e-3, \
        f"RV {rv:.4f}; Wald {w:.4f}; LM {ml_b:.3f} con el producto de gradientes y {ml_h:.4f} con el hessiano"


def _v_derivadas():
    """La puntuación y la información, contra derivadas numéricas de ln L; y la igualdad de la información, por enumeración."""
    n, ym, t = 10, 2.3, 1.7
    h = 1e-4
    g = float(_lnl(t + h, n, ym) - _lnl(t - h, n, ym)) / (2 * h)
    H = float(_lnl(t + h, n, ym) - 2 * _lnl(t, n, ym) + _lnl(t - h, n, ym)) / h ** 2
    mu = n * t
    s = np.arange(0, 200)
    pr = np.exp(-mu + s * math.log(mu) - np.array([math.lgamma(k + 1) for k in s]))
    var = float((pr * (-n + s / t) ** 2).sum())
    return abs(g - (-n + n * ym / t)) < 1e-6 and abs(H + n * ym / t ** 2) < 1e-4 and abs(var - n / t) < 1e-9, \
        f"puntuación {g:.4f}, hessiano {H:.4f}; varianza de la puntuación {var:.6f} = I(θ) = {n / t:.6f}"


def _v_orden():
    """Con θ₀ < θ̂: W < RV < LM; con θ₀ > θ̂ se invierte (la información de Poisson baja con θ)."""
    peor = 0
    for t0 in np.r_[np.linspace(0.3, 1.95, 40), np.linspace(2.05, 6, 40)]:
        lr, w, lm, _ = _tres(10, 2.0, float(t0))
        peor += not ((w < lr < lm) if t0 < 2 else (lm < lr < w))
    return peor == 0, "80 hipótesis a los dos lados de θ̂ = 2, sin excepción"


def _v_asintotica():
    """Bajo H₀ los tres tamaños exactos se acercan al 5 % y entre sí al crecer n (máxima distancia, θ₀ = 1,8)."""
    d = [max(abs(a - 0.05) for a in _tamanos(n, 1.8)) for n in (5, 20, 100, 1000)]
    return d[0] > 0.004 and d[-1] < 0.0025 and d[-1] < d[0], "mayor |tamaño − 5 %|: " + ", ".join(f"{v:.4f}" for v in d) + " (n = 5, 20, 100, 1000)"


_FIG = Fuente(955, "525", 567, "testing the hypothesis suggested in the", "la figura de las tres bases")

MODELO = Modelo(
    id="r19", nivel=6, nombre="Máxima verosimilitud: tres maneras de medir la misma distancia",
    xlabel="Parámetro ($\\theta$)", ylabel="$\\ln L$, su derivada y la restricción",
    parametros=[
        Parametro("t0", _P0["t0"], 0.6, 5.0, 0.1, "Hipótesis θ₀", grupo="hipótesis", unidad="sucesos",
                  definicion="valor de la media que afirma la hipótesis nula"),
        Parametro("ym", _P0["ym"], 0.6, 5.0, 0.1, "Media de la muestra ȳ", grupo="muestra", unidad="sucesos",
                  definicion="promedio de la muestra: es el estimador de máxima verosimilitud"),
        Parametro("n", _P0["n"], 5, 200, 5, "Tamaño de la muestra n", grupo="muestra", unidad="observaciones",
                  definicion="observaciones independientes de la Poisson"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si la muestra dice una cosa y la hipótesis otra, ¿cómo se mide cuánto discrepan con una sola función, la de "
                 "verosimilitud, y por qué hay tres respuestas que no coinciden?",
        contexto="Neyman y Pearson compararon verosimilitudes, Wald midió la distancia entre el estimador y la hipótesis y Rao, la "
                 "pendiente en la hipótesis. Los tres contrastes se reparten el trabajo según qué modelo cueste menos estimar: el libre, "
                 "el restringido o los dos.",
        autores="Los contrastes de Wald, de la razón de verosimilitudes y del multiplicador de Lagrange, según los expone Greene; la "
                "figura se atribuye allí a Buse (1982).",
        supuestos=["Observaciones independientes de una distribución de Poisson de media θ.",
                   "Una sola restricción simple, θ = θ₀: un grado de libertad.",
                   "Valores críticos de la ji cuadrado: una aproximación de muestra grande."],
        variables=[("\\hat\\theta, \\ln L, RV, W, LM", "estimador, logaritmo de la verosimilitud y los tres contrastes — endógenas"),
                   ("\\bar y, n, \\theta_0", "la muestra, resumida en su media, y la hipótesis — exógenas")],
        ecuaciones=[
            Ecuacion("\\ln L(\\theta|y) = -n\\theta + \\ln\\theta \\sum y_i - \\sum \\ln(y_i!)", "logaritmo de la verosimilitud",
                     "la probabilidad de haber observado esta muestra, vista como función de θ",
                     Fuente(955, "512", 554, "sampling from a Poisson population"), "s. n.", relacion="literal"),
            Ecuacion("\\frac{\\partial \\ln L(\\theta|y)}{\\partial\\theta} = -n + \\frac{1}{\\theta}\\sum y_i = 0 \\Rightarrow \\hat\\theta = \\bar y",
                     "ecuación de verosimilitud", "la pendiente (puntuación) se anula en el máximo",
                     Fuente(955, "512", 554, "sampling from a Poisson population"), "s. n.", relacion="literal",
                     notacion="θ̂_ML → θ̂; ȳ_n → ȳ"),
            Ecuacion("I(\\theta) = -E[\\partial^2 \\ln L/\\partial\\theta^2] = n/\\theta", "información de Fisher",
                     "la curvatura esperada: cuánta información trae la muestra",
                     Fuente(955, "514", 556, "Under regularity, the maximum likelihood estimator (MLE) has the following"), "s. n.", relacion="algebra",
                     pasos="de la definición de I(θ) del teorema 14.1: la segunda derivada de la Poisson es −Σy/θ² y E[Σy] = nθ"),
            Ecuacion("RV = -2\\ln\\lambda, \\quad \\lambda = \\hat L_R/\\hat L_U", "razón de verosimilitudes",
                     "lo que cae la altura al imponer la hipótesis",
                     Fuente(955, "526", 568, "are the likelihood functions evaluated at these two estimates"), "(14-21)", relacion="literal",
                     notacion="−2 ln λ (teorema 14.5, en la misma página) → RV"),
            Ecuacion("W = \\frac{(\\hat\\theta - \\theta_0)^2}{Asy.Var[\\hat\\theta]} = \\frac{(\\hat\\theta-\\theta_0)^2}{\\hat\\theta/n}", "Wald",
                     "la distancia horizontal en errores estándar; solo necesita el estimador libre",
                     Fuente(955, "529", 571, "Here W has a limiting chi-squared distribution with one degree of freedom"), "(14-26)", relacion="algebra",
                     pasos="en (14-26) se sustituye la varianza asintótica del teorema 14.1, 1/I(θ) = θ/n, evaluada en θ̂"),
            Ecuacion("W_{\\ln} = \\frac{(\\ln\\hat\\theta - \\ln\\theta_0)^2}{(1/\\hat\\theta)^2\\,\\hat\\theta/n} = n\\hat\\theta\\,(\\ln\\hat\\theta - \\ln\\theta_0)^2",
                     "Wald de la misma hipótesis en logaritmos", "otra manera de escribir θ = θ₀ da otro número",
                     Fuente(955, "528", 570, "This result is the variance of a possibly nonlinear function"), "(14-23)", relacion="algebra",
                     pasos="en el teorema 14.6 se toma c(θ) = ln θ y q = ln θ₀; (14-23) con la derivada Ĉ = 1/θ̂ da la varianza (1/θ̂)²·θ̂/n"),
            Ecuacion("LM = \\frac{[\\partial\\ln L(\\theta_0)/\\partial\\theta]^2}{I(\\theta_0)} = \\frac{n(\\bar y - \\theta_0)^2}{\\theta_0}",
                     "multiplicador de Lagrange", "la pendiente en la hipótesis; solo necesita el modelo restringido",
                     Fuente(955, "530", 572, "The Lagrange multiplier test statistic is"), "s. n.", relacion="algebra",
                     pasos="del teorema 14.7 con un parámetro: g(θ₀) = n(ȳ − θ₀)/θ₀ e I(θ₀) = n/θ₀; g²/I = n(ȳ − θ₀)²/θ₀",
                     notacion="θ̂_R → θ₀"),
        ],
        derivacion=["\\ln L(\\theta) = -n\\theta + n\\bar y\\ln\\theta - \\sum\\ln(y_i!)",
                    "g(\\theta) = -n + \\frac{n\\bar y}{\\theta} = 0 \\Rightarrow \\hat\\theta = \\bar y, \\quad \\frac{d^2\\ln L}{d\\theta^2} = -\\frac{n\\bar y}{\\theta^2} < 0",
                    "I(\\theta) = \\frac{n}{\\theta} \\Rightarrow Asy.Var[\\hat\\theta] = \\frac{\\theta}{n}",
                    "RV = 2\\,[\\ln L(\\bar y) - \\ln L(\\theta_0)] = 2n\\left[\\bar y\\ln\\frac{\\bar y}{\\theta_0} - (\\bar y-\\theta_0)\\right]",
                    "W = \\frac{n(\\bar y-\\theta_0)^2}{\\bar y}, \\quad LM = \\frac{n(\\bar y-\\theta_0)^2}{\\theta_0}",
                    "c(\\theta) = \\ln\\theta - \\ln\\theta_0: \\quad W = \\frac{(\\ln\\bar y-\\ln\\theta_0)^2}{(1/\\bar y)^2\\,\\bar y/n} = n\\bar y\\,(\\ln\\bar y-\\ln\\theta_0)^2"],
        intuicion="La verosimilitud es un cerro. Desde la hipótesis se puede medir cuánto falta para la cima (razón de "
                  "verosimilitudes), cuántos pasos horizontales hay hasta ella (Wald) o lo empinado que está el suelo donde se está "
                  "parado (multiplicador de Lagrange). Si el cerro fuera una parábola perfecta, las tres medidas serían la misma.",
        equilibrio="Las tres distancias son cero solo si θ₀ = ȳ. Entre Wald y multiplicador de Lagrange difiere dónde se mide la "
                   "información: en el estimador o en la hipótesis.",
        limitaciones=["La ji cuadrado es una aproximación de muestra grande; con n = 10 el rechazo exacto no es 5 %.",
                      "El Wald cambia si la misma hipótesis se escribe de otra manera (aquí, en logaritmos).",
                      "Con una distribución equivocada, la verosimilitud deja de serlo y los tres contrastes pierden su base.",
                      "La muestra base (n = 10, media 2) es la del ejemplo de Greene; los demás valores son ilustrativos."],
        evolucion="La razón F de r05 es Wald en la regresión lineal. La MV estima logit y probit (r20), tobit (r21) y GARCH (r30); sin "
                  "distribución, quedan los momentos (r18).",
        fuentes=[Fuente(955, "526", 568, "These three tests are asymptotically equivalent under the null hypothesis",
                        "qué mide cada contraste y cuándo conviene"),
                 Fuente(955, "532", 574, "The latter three test statistics have substantially different values",
                        "el ejemplo de la gama, tabla 14.1"),
                 Fuente(955, "529", 571, "The Wald statistic is not invariant to the formulation of the restrictions",
                        "el Wald depende de cómo se escribe la hipótesis")],
        graficos=[FuenteGrafica("reproduce", _FIG, "FIGURE 14.2", "θ en el horizontal; ln L(θ), su derivada y c(θ) en el vertical, cada una en su escala",
                                "las tres curvas con el logaritmo de la verosimilitud de la Poisson, y las tres distancias de la figura: la caída "
                                "de ln L, la pendiente en la hipótesis y c(θ̂)")],
    ),
    escenarios=[
        Escenario("se_contradicen", "la hipótesis se aleja por la izquierda (θ₀ = 1,2)", {"t0": 1.2},
                  "La razón de verosimilitudes (4,43) y el multiplicador de Lagrange (5,33) rechazan; Wald (3,20) no. El multiplicador usa la "
                  "información en θ₀, que es mayor porque la Poisson tiene menos varianza cuanto menor es su media.",
                  cadena=["↓θ₀", "↑ las tres distancias", "I(θ₀) > I(θ̂)", "LM > RV > Wald", "unos rechazan y otro no"],
                  fuente=Fuente(955, "532", 574, "It is possible to reach different conclusions, depending on which one is used")),
        Escenario("wald_grande", "la hipótesis queda a la derecha (θ₀ = 3)", {"t0": 3.0},
                  "El orden se invierte: Wald (5,00) es el mayor y el único que rechaza; RV da 3,78 y LM, 3,33.",
                  cadena=["θ₀ > θ̂", "I(θ₀) < I(θ̂)", "Wald > RV > LM", "solo Wald rechaza"],
                  fuente=Fuente(955, "529", 571, "the test statistic tends to be rather large in applications")),
        Escenario("muestra_grande", "la muestra pasa de 10 a 200 observaciones", {"n": 200.0},
                  "El cerro se estrecha y la misma distancia de 0,2 ya se nota: los tres pasan de unos 0,2 a entre 4,0 y 4,4. Y si la hipótesis fuera "
                  "cierta, los tres la rechazarían casi el mismo 5 % de las veces.",
                  cadena=["↑n", "↑información", "ln L más curvada", "los tres contrastes crecen", "los tres tamaños → 5 %"],
                  fuente=Fuente(955, "526", 568, "These three tests are asymptotically equivalent under the null hypothesis")),
    ],
    verificaciones=[
        Verificacion("ejemplo de Poisson de Greene (RV = 0,21)", _v_poisson),
        Verificacion("tabla 14.1 de Greene: la gama con y sin restricción", _v_gama),
        Verificacion("RV, Wald y LM publicados del ejemplo de la gama", _v_gama_contrastes),
        Verificacion("puntuación, hessiano e información", _v_derivadas),
        Verificacion("orden de los tres contrastes a cada lado de θ̂", _v_orden),
        Verificacion("tamaño exacto y equivalencia asintótica", _v_asintotica),
    ],
)

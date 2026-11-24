"""simuladores/econometria/modelos/nivel_10/r30_arch_garch.py — ARCH, GARCH y asimetría: curvas de impacto de noticias (sección X).

Familia ARCH según Sheppard (7.2): rendimiento ε_t = σ_t·e_t, con e_t normal estándar.
  GARCH:   σ²_t = ω + α ε²_{t−1} + β σ²_{t−1}
  GJR:     σ²_t = ω + α ε²_{t−1} + γ ε²_{t−1} I[ε_{t−1} < 0] + β σ²_{t−1}        (la que mueven los controles)
  TARCH:   σ_t = ω + α|ε_{t−1}| + γ|ε_{t−1}| I[ε_{t−1} < 0] + β σ_{t−1}
  EGARCH:  ln σ²_t = ω + α(|e_{t−1}| − √(2/π)) + γ e_{t−1} + β ln σ²_{t−1}
La curva de impacto de noticias, NIC(e) = n(e) − n(0), dice cuánto sube la varianza de mañana con el choque de hoy. Los
parámetros de referencia son los estimados por Sheppard para el S&P 500 (tabla 7.5).
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_GARCH = (0.012, 0.078, 0.913)               # ω, α, β                    Sheppard, tabla 7.5 (S&P 500)
_TARCH = (0.017, 0.000, 0.123, 0.937)        # ω, α, γ, β
_EGARCH = (0.003, 0.094, -0.119, 0.985)      # ω, α, γ, β
_RAIZ2PI = math.sqrt(2 / math.pi)


def _gjr(p):
    """(ω, α, γ, β) de la GJR: β sale de la persistencia P = α + γ/2 + β y ω, de la varianza incondicional."""
    return p["s2"] * (1 - p["P"]), p["alfa"], p["gamma"], p["P"] - p["alfa"] - p["gamma"] / 2


def _n_gjr(e, s2, par):
    w, a, g, b = par
    return w + (a + g * (e < 0)) * s2 * e ** 2 + b * s2


def _n_tarch(e, s2):
    w, a, g, b = _TARCH
    s = math.sqrt(s2)
    return (w + (a + g * (e < 0)) * s * np.abs(e) + b * s) ** 2


def _n_egarch(e, s2):
    w, a, g, b = _EGARCH
    return np.exp(w + a * (np.abs(e) - _RAIZ2PI) + g * e + b * math.log(s2))


@lru_cache(maxsize=48)
def _simular(alfa, gamma, P, R=150, T=700, semilla=_mc.SEMILLA + 30):
    """(curtosis, autocorrelación de orden 1 de ε², correlación de ε_{t−1} con σ²_t) de R series de una GJR con varianza uno."""
    w, b = 1 - P, P - alfa - gamma / 2
    z = np.random.default_rng(semilla).standard_normal((T + 200, R))
    s2, eps, var = np.ones(R), np.empty((T, R)), np.empty((T, R))
    for t in range(T + 200):
        e = np.sqrt(s2) * z[t]
        if t >= 200:
            eps[t - 200], var[t - 200] = e, s2
        s2 = w + (alfa + gamma * (e < 0)) * e ** 2 + b * s2
    q = eps ** 2
    d = q - q.mean()
    c = lambda a, v: float(np.sum((a - a.mean()) * (v - v.mean())) / math.sqrt(np.sum((a - a.mean()) ** 2) * np.sum((v - v.mean()) ** 2) + 1e-300))  # noqa: E731
    return float(np.mean(eps ** 4) / np.mean(q) ** 2), float(np.sum(d[1:] * d[:-1]) / np.sum(d ** 2)), c(eps[:-1], var[1:])


def _resultados(p):
    par, e, s2 = _gjr(p), p["e"], p["s2"]
    n = float(_n_gjr(e, s2, par))
    k, ac, apal = _simular(float(p["alfa"]), float(p["gamma"]), float(p["P"]))
    return {"varianza de mañana con el choque": n, "impacto del choque, NIC(e)": n - float(_n_gjr(0.0, s2, par)),
            "impacto del choque contrario, NIC(−e)": float(_n_gjr(-e, s2, par) - _n_gjr(0.0, s2, par)),
            "varianza esperada a 20 días": s2 + p["P"] ** 19 * (n - s2), "días para que se borre la mitad": math.log(0.5) / math.log(p["P"]),
            "NIC(e) con el EGARCH del S&P 500": float(_n_egarch(e, s2) - _n_egarch(0.0, s2)), "curtosis simulada (normal = 3)": k, "autocorrelación simulada de ε²": ac,
            "correlación simulada de ε con la varianza siguiente": apal}


def _curvas(p):
    s2, par = p["s2"], _gjr(p)
    x = np.linspace(-3, 3, 241)
    w, a, b = _GARCH
    nic = lambda f: f(x) - f(np.array([0.0]))                                # noqa: E731
    y0 = float(_n_gjr(p["e"], s2, par) - _n_gjr(0.0, s2, par))
    r = _resultados(p)
    return {"lineas": {"GJR-GARCH (controles)": (x, nic(lambda v: _n_gjr(v, s2, par)), config.AZUL2),
                       "GARCH(1,1) del S&P 500": (x, a * s2 * x ** 2, config.GRIS),
                       "TARCH del S&P 500": (x, nic(lambda v: _n_tarch(v, s2)), config.VERDE)},
            "puntos": [(p["e"], y0, f"NIC = {y0:.2f}")],
            "anotacion": (f"mañana: {r['varianza de mañana con el choque']:.2f};  a 20 días: {r['varianza esperada a 20 días']:.2f}\n"
                          f"incondicional: {s2:.2f};  persistencia {p['P']:.3f}\n"
                          f"curtosis simulada {r['curtosis simulada (normal = 3)']:.1f}")}


def _ecuaciones_calibradas(p):
    w, a, g, b = _gjr(p)
    n = float(_n_gjr(p["e"], p["s2"], (w, a, g, b)))
    return [f"\\sigma_t^2 = {w:.4f} + {a:.3f}\\,\\varepsilon_{{t-1}}^2 + {g:.3f}\\,\\varepsilon_{{t-1}}^2 I[\\varepsilon_{{t-1}}<0] + {b:.3f}\\,\\sigma_{{t-1}}^2",
            f"\\alpha + \\gamma/2 + \\beta = {p['P']:.3f}, \\quad \\bar\\sigma^2 = {p['s2']:.2f}",
            f"n({p['e']:.1f}) = {n:.3f}, \\quad E_t[\\sigma_{{t+20}}^2] = {p['s2']:.2f} + {p['P']:.3f}^{{19}}\\,({n:.3f} - {p['s2']:.2f}) = {p['s2'] + p['P'] ** 19 * (n - p['s2']):.3f}"]


_P0 = {"alfa": 0.0, "gamma": 0.126, "P": 0.989, "s2": 1.5, "e": -2.0}


def _v_publicados():
    """Las cifras de Sheppard para la GJR del S&P 500: β = 0,926 sale de P = 0,989 (0 + 0,126/2 + 0,926), y la varianza incondicional del GARCH."""
    w, a, b = _GARCH
    par = _gjr(_P0)
    return abs(par[3] - 0.926) < 1e-12 and abs(0.012 / (1 - 0.079 - 0.913) - 1.5) < 1e-9, \
        f"β = {par[3]:.3f} (0,926); σ̄² del GARCH de la tabla 7.2: 0,012/(1 − 0,079 − 0,913) = {0.012 / (1 - 0.079 - 0.913):.2f}"


def _v_nic():
    """NIC del GARCH (7.40) y del TARCH (7.43), contra la recursión de la varianza calculada directamente."""
    peor = 0.0
    s2 = 1.5
    s = math.sqrt(s2)
    w, a, g, b = _TARCH
    for e in np.linspace(-3, 3, 25):
        I = float(e < 0)
        eps = s * e
        formula = (a + g * I) ** 2 * eps ** 2 + (2 * w + 2 * b * s) * (a + g * I) * abs(eps)
        peor = max(peor, abs(float(_n_tarch(e, s2) - _n_tarch(0.0, s2)) - formula))
        wg, ag, bg = _GARCH
        peor = max(peor, abs(float(_n_gjr(e, s2, (wg, ag, 0.0, bg)) - _n_gjr(0.0, s2, (wg, ag, 0.0, bg))) - ag * s2 * e ** 2))
    return peor < 1e-12, f"error máximo {peor:.1e} en 25 choques"


def _v_asimetria():
    """De (7.27): un choque unitario malo sube ln σ² en α − γ y uno bueno en α + γ (la obra imprime los dos casos de (7.28) al revés)."""
    w, a, g, b = _EGARCH
    d = [math.log(float(_n_egarch(x, 1.5) / _n_egarch(0.0, 1.5))) for x in (-1.0, 1.0)]
    return abs(d[0] - (a - g)) < 1e-12 and abs(d[1] - (a + g)) < 1e-12, \
        f"un choque malo unitario sube ln σ² en α − γ = {d[0]:.3f}; uno bueno, en α + γ = {d[1]:.3f}"


def _v_curtosis():
    """Curtosis (7.25) del GARCH y autocorrelación de ε² = la de una ARMA(1,1), por simulación larga con cuarto momento holgado."""
    a, b = 0.10, 0.50
    k, ac, ap = _simular(a, 0.0, a + b, 2000, 1500, 301)
    teo = 3 * (1 + a + b) * (1 - a - b) / (1 - 2 * a * b - 3 * a ** 2 - b ** 2)
    r1 = a * (1 - a * b - b ** 2) / (1 - 2 * a * b - b ** 2)
    return abs(k / teo - 1) < 0.02 and abs(ac - r1) < 0.01 and abs(ap) < 0.01, \
        f"curtosis {k:.3f} (teórica {teo:.3f}); autocorrelación {ac:.4f} (teórica {r1:.4f}); sin asimetría {ap:+.4f}"


def _v_pronostico():
    """Pronóstico a h pasos (7.82) y GJR con probabilidad ½, contra el promedio de 40 000 trayectorias simuladas."""
    par = _gjr(dict(_P0, gamma=0.2, alfa=0.05, P=0.95))
    w, a, g, b = par
    rng = np.random.default_rng(302)
    s2 = np.full(40000, float(_n_gjr(-2.0, 1.5, par)))
    n0 = s2[0]
    for _ in range(9):
        e = np.sqrt(s2) * rng.standard_normal(40000)
        s2 = w + (a + g * (e < 0)) * e ** 2 + b * s2
    teo = 1.5 + 0.95 ** 9 * (n0 - 1.5)
    ee = float(s2.std() / 200)
    return abs(s2.mean() - teo) < 4 * ee, f"simulado {s2.mean():.4f}; fórmula {teo:.4f} (± {4 * ee:.4f})"


def _v_apalancamiento():
    """Con γ > 0, los rendimientos negativos van con más varianza después; con γ = 0, no."""
    a, b = _simular(0.0, 0.126, 0.989)[2], _simular(0.078, 0.0, 0.989)[2]
    return a < -0.05 and abs(b) < 0.03, f"correlación de ε con la varianza siguiente: {a:+.3f} con asimetría; {b:+.3f} sin ella"


_F74 = Fuente(340, "432", 446, "curves are symmetric, the others show substantial asymmetries to negative news", "la figura de las curvas de impacto")

MODELO = Modelo(
    id="r30", nivel=10, nombre="ARCH y GARCH: cuánto asusta una mala noticia",
    xlabel="Choque estandarizado de hoy ($e$)", ylabel="Aumento de la varianza de mañana",
    parametros=[
        Parametro("e", _P0["e"], -3, 3, 0.1, "Choque de hoy", grupo="noticia", unidad="desviaciones",
                  definicion="rendimiento inesperado de hoy en desviaciones estándar; negativo es mala noticia"),
        Parametro("gamma", _P0["gamma"], 0.0, 0.3, 0.002, "Asimetría γ", grupo="modelo GJR", unidad="—",
                  definicion="cuánto más pesa un choque negativo; con 0 es un GARCH"),
        Parametro("alfa", _P0["alfa"], 0.0, 0.2, 0.002, "Reacción α", grupo="modelo GJR", unidad="—", definicion="peso del choque de ayer al cuadrado"),
        Parametro("P", _P0["P"], 0.5, 0.995, 0.001, "Persistencia α + γ/2 + β", grupo="modelo GJR", unidad="—",
                  definicion="qué parte de una desviación de la varianza queda al día siguiente, en promedio"),
        Parametro("s2", _P0["s2"], 0.5, 4.0, 0.1, "Varianza incondicional", grupo="modelo GJR", unidad="puntos porcentuales²",
                  definicion="varianza de largo plazo, que es también la de hoy antes del choque"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Los días agitados vienen juntos: ¿cuánto sube el riesgo de mañana después de la noticia de hoy, importa si es buena o "
                 "mala, y cuánto tarda en pasar el susto?",
        contexto="Engle (1982) modeló la varianza como función de los choques pasados y Bollerslev (1986) añadió la varianza pasada. Nelson "
                 "(1991), Glosten, Jagannathan y Runkle (1993) y Zakoian (1994) dejaron que las malas noticias pesaran más.",
        autores="Engle (1982); Bollerslev (1986); Nelson (1991); Glosten, Jagannathan y Runkle (1993); Zakoian (1994); según Sheppard.",
        supuestos=["Choques estandarizados normales e independientes.", "Antes del choque, la varianza es la incondicional.",
                   "Media del rendimiento igual a cero."],
        variables=[("\\sigma_t^2, NIC(e)", "varianza condicional y su aumento — endógenas"), ("e_t", "choque de hoy — exógeno"),
                   ("\\alpha, \\gamma, \\beta, \\omega", "parámetros; β y ω salen de la persistencia y de la varianza incondicional")],
        ecuaciones=[
            Ecuacion("\\sigma_t^2 = \\omega + \\alpha_1\\varepsilon_{t-1}^2 + \\beta_1\\sigma_{t-1}^2", "GARCH(1,1)",
                     "la varianza de hoy promedia el susto de ayer, la varianza de ayer y una constante",
                     Fuente(340, "422", 436, "plications, consider a simpler GARCH(1,1) model where the conditional mean is assumed to be"), "(7.17)", relacion="literal"),
            Ecuacion("\\sigma_t^2 = \\omega + \\alpha_1\\varepsilon_{t-1}^2 + \\gamma_1\\varepsilon_{t-1}^2 I_{[\\varepsilon_{t-1}<0]} + \\beta_1\\sigma_{t-1}^2", "GJR-GARCH",
                     "un peso extra para los choques negativos",
                     Fuente(340, "429", 443, "evolve according to"), "(7.30)", relacion="literal"),
            Ecuacion("\\sigma_t = \\omega + \\alpha_1|\\varepsilon_{t-1}| + \\gamma_1|\\varepsilon_{t-1}|I_{[\\varepsilon_{t-1}<0]} + \\beta_1\\sigma_{t-1}", "TARCH",
                     "lo mismo con la desviación en vez de la varianza: reacciona menos a los choques enormes",
                     Fuente(340, "430", 444, "Below is an example of a TARCH(1,1,1) model"), "(7.32)", relacion="literal"),
            Ecuacion("\\ln\\sigma_t^2 = \\omega + \\alpha_1\\left(|e_{t-1}| - \\sqrt{2/\\pi}\\right) + \\gamma_1e_{t-1} + \\beta_1\\ln\\sigma_{t-1}^2", "EGARCH",
                     "en logaritmos: la varianza no puede ser negativa y γ < 0 da más peso a lo malo",
                     Fuente(340, "425", 439, "with a constant mean"), "(7.27)", relacion="literal", notacion="ε/σ → e"),
            Ecuacion("NIC(e_t) = n(e_t) - n(0), \\quad n(e_t) = \\sigma_{t+1}^2(e_t\\,|\\,\\sigma_t^2 = \\bar\\sigma^2)", "curva de impacto de noticias",
                     "lo que añade el choque a la varianza de mañana",
                     Fuente(340, "431", 445, "The news impact curve of an ARCH-family model is"), "(7.38)", relacion="literal"),
            Ecuacion("E_t[\\sigma_{t+h}^2] = \\bar\\sigma^2 + (\\alpha_1 + \\gamma_1/2 + \\beta_1)^{h-1}(\\sigma_{t+1}^2 - \\bar\\sigma^2)", "pronóstico a h días",
                     "el susto se borra a ritmo geométrico",
                     Fuente(340, "448", 462, "Continuing in this manner produces a pattern which can be compactly expressed"), "(7.82)", relacion="algebra",
                     pasos="de (7.82): la suma geométrica de ω es σ̄²[1 − P^(h−1)] con σ̄² = ω/(1 − P) y lo demás es P^(h−1)·σ²_{t+1}; con asimetría y choques simétricos, la obra da la probabilidad ½ del choque negativo, y P = α + γ/2 + β"),
        ],
        derivacion=["n(e) = \\omega + (\\alpha + \\gamma I_{[e<0]})\\,\\bar\\sigma^2e^2 + \\beta\\,\\bar\\sigma^2 \\Rightarrow NIC(e) = (\\alpha + \\gamma I_{[e<0]})\\,\\bar\\sigma^2e^2",
                    "E[\\sigma_t^2] = \\omega + (\\alpha + \\gamma/2 + \\beta)E[\\sigma_{t-1}^2] \\Rightarrow \\bar\\sigma^2 = \\frac{\\omega}{1 - \\alpha - \\gamma/2 - \\beta}",
                    "P = \\alpha + \\gamma/2 + \\beta: \\quad \\omega = \\bar\\sigma^2(1-P), \\quad \\beta = P - \\alpha - \\gamma/2",
                    "\\kappa = \\frac{3(1+\\alpha+\\beta)(1-\\alpha-\\beta)}{1 - 2\\alpha\\beta - 3\\alpha^2 - \\beta^2} > 3 \\quad (\\gamma = 0)"],
        intuicion="Un rendimiento grande hoy anuncia un mañana agitado. En el GARCH da igual que sea subida o bajada: la curva es una "
                  "parábola. En los datos de acciones, la caída asusta mucho más que la subida: la curva se inclina. La persistencia dice "
                  "cuántos días dura el susto.",
        equilibrio="Si α + γ/2 + β < 1 hay varianza incondicional y todo choque acaba borrándose; cuanto más cerca de uno, más lento.",
        limitaciones=["El EGARCH no está en la figura de la obra: su impacto se da solo como cifra, con (7.27) y (7.38).",
                      "Todas las curvas se dibujan con la misma varianza incondicional, para compararlas; cada modelo estimado tendría la suya.",
                      "Con los parámetros redondeados de la tabla, la varianza incondicional es 1,5; la escala de la figura de la obra es mayor (su GARCH llega a 2,5 en e = ±3, lo que pide una varianza de unos 3,6).",
                      "Choques normales: los rendimientos tienen colas más gruesas aún.",
                      "El pronóstico cerrado vale para GARCH y GJR; TARCH y EGARCH requieren simular."],
        evolucion="Es la heterocedasticidad de r12 con memoria, y la autocorrelación de r14 en los cuadrados. Evaluar esos pronósticos es r31.",
        fuentes=[_F74, Fuente(340, "444", 458, "The models estimated in selecting a final model for the conditional variance of the", "los parámetros del S&P 500"),
                 Fuente(340, "424", 438, "The kurtosis can be shown to be", "la curtosis del GARCH")],
        graficos=[FuenteGrafica("reproduce", _F74, "Figure 7.4", "choque estandarizado en el horizontal y aumento de la varianza en el vertical",
                                "las curvas de GARCH, GJR-GARCH y TARCH del S&P 500 (panel de arriba; las de ARCH y APARCH no se dibujan porque la obra no imprime sus coeficientes)")],
    ),
    escenarios=[
        Escenario("buena_noticia", "el mismo choque, pero positivo (e = +2)", {"e": 2.0},
                  "Con los parámetros del S&P 500 la subida no aumenta la varianza de mañana (α = 0): el GARCH simétrico, en cambio, reaccionaría igual que ante la caída.",
                  cadena=["e > 0", "I[ε < 0] = 0", "solo actúa α, que es 0", "NIC = 0"],
                  fuente=Fuente(340, "433", 447, "response to negative shocks than to positive shocks")),
        Escenario("garch", "sin asimetría (γ = 0; α = 0,078; persistencia 0,991)", {"gamma": 0.0, "alfa": 0.078, "P": 0.991},
                  "La curva de los controles es la parábola del GARCH estimado: buenas y malas noticias pesan lo mismo.",
                  cadena=["γ = 0", "NIC = α·σ̄²·e²", "curva simétrica"],
                  fuente=Fuente(340, "432", 446, "curves are symmetric, the others show substantial asymmetries to negative news")),
        Escenario("memoria_corta", "persistencia de 0,90", {"P": 0.90},
                  "El susto es igual de grande mañana, pero a los 20 días la varianza esperada casi ha vuelto a la de siempre; con 0,989 conserva cuatro quintas partes del aumento.",
                  cadena=["↓ persistencia", "mismo NIC", "(0,90)^19 pequeño", "vuelta rápida a σ̄²"],
                  fuente=Fuente(340, "448", 462, "Continuing in this manner produces a pattern which can be compactly expressed")),
    ],
    verificaciones=[
        Verificacion("parámetros publicados del S&P 500", _v_publicados),
        Verificacion("NIC de GARCH (7.40) y TARCH (7.43)", _v_nic),
        Verificacion("efecto de un choque bueno y uno malo en el EGARCH (7.27)", _v_asimetria),
        Verificacion("curtosis (7.25) y autocorrelación de ε²", _v_curtosis),
        Verificacion("pronóstico a h días contra simulación", _v_pronostico),
        Verificacion("la asimetría se ve en los datos simulados", _v_apalancamiento),
    ],
)

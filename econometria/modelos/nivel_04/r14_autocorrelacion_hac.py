"""simuladores/econometria/modelos/nivel_04/r14_autocorrelacion_hac.py — autocorrelación, Durbin-Watson y errores HAC (IV).

y_t = β₀ + β₁x_t + u_t con u_t = ρu_{t−1} + ε_t y x_t = φx_{t−1} + η_t (estacionarias, varianza 1, independientes). MCO es
insesgado, pero con ρφ > 0 su varianza es cerca de (1+ρφ)/(1−ρφ) veces la que dice el error estándar usual. Se comparan el t
clásico y el t con la varianza de Newey y West:
  ν = Σ a_t² + 2·Σ_{h=1}^{g} [1 − h/(g+1)]·Σ a_t·a_{t−h},   a_t = (x_t − x̄)·e_t,   ee = √ν/SST (y el ajuste √(n/(n−2)))
y el contraste de Durbin y Watson, d = Σ(e_t − e_{t−1})²/Σe_t² ≈ 2(1 − ρ̂), con su valor crítico al 5 % obtenido por
simulación bajo ρ = 0 (la distribución de d depende de x). La figura son los residuos de una muestra en el tiempo.
"""

from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_REPS = 2500


def _ar1(eps, rho):
    """AR(1) estacionario de varianza 1 por columnas; eps es (n × réplicas) de N(0, 1)."""
    v = np.empty_like(eps)
    v[0] = eps[0]
    c = np.sqrt(1 - rho * rho)
    for t in range(1, len(eps)):
        v[t] = rho * v[t - 1] + c * eps[t]
    return v


def _hac(a, g):
    """ν de Newey-West (núcleo de Bartlett) para las columnas de a."""
    nu = np.einsum("ij,ij->j", a, a)
    for h in range(1, min(g, len(a) - 1) + 1):
        nu = nu + 2 * (1 - h / (g + 1)) * np.einsum("ij,ij->j", a[h:], a[:-h])
    return nu


def _estadisticos(x, u, g):
    """(b₁ − β₁, ee clásico, ee HAC, d de Durbin-Watson, ρ̂) por réplica; x y u son (n × réplicas)."""
    n = len(u)
    xc = x - x.mean(axis=0)
    sst = np.einsum("ij,ij->j", xc, xc)
    d = np.einsum("ij,ij->j", xc, u) / sst
    e = u - u.mean(axis=0) - d * xc
    sse = np.einsum("ij,ij->j", e, e)
    de = e[1:] - e[:-1]
    dw = np.einsum("ij,ij->j", de, de) / sse
    rho = np.einsum("ij,ij->j", e[1:], e[:-1]) / np.einsum("ij,ij->j", e[:-1], e[:-1])
    nu = _hac(xc * e, g)
    return d, np.sqrt(sse / (n - 2) / sst), np.sqrt(n / (n - 2) * np.maximum(nu, 1e-300)) / sst, dw, rho


@lru_cache(maxsize=32)
def _ruido(n, reps=None, semilla=_mc.SEMILLA + 14):
    reps = reps or _mc.reps(_REPS, n, 130_000)
    rng = np.random.default_rng(semilla)
    return rng.standard_normal((n, reps)), rng.standard_normal((n, reps))


@lru_cache(maxsize=64)
def _critico_dw(n, phi):
    """Cuantil 5 % de d bajo ρ = 0, por simulación (dos veces más réplicas y otra semilla)."""
    ex, eu = _ruido(n, 2 * _mc.reps(_REPS, n, 130_000), _mc.SEMILLA + 15)
    return float(np.quantile(_estadisticos(_ar1(ex, phi), eu, 0)[3], 0.05))


@lru_cache(maxsize=32)
def _simular(n, rho, phi, g):
    ex, eu = _ruido(n)
    return _estadisticos(_ar1(ex, phi), _ar1(eu, rho), g)


def _sim(p):
    return _simular(int(round(p["n"])), p["rho"], p["phi"], int(round(p["g"])))


def _resultados(p):
    n = int(round(p["n"]))
    d, ec, eh, dw, rh = _sim(p)
    c = _mc.t_critico(n - 2)
    rf = p["rho"] * p["phi"]
    return {"desviación de b₁ (simulada)": float(d.std()), "EE clásico / desviación": float(ec.mean() / d.std()),
            "EE HAC / desviación": float(eh.mean() / d.std()), "factor de varianza (1+ρφ)/(1−ρφ)": (1 + rf) / (1 - rf),
            "tamaño del t clásico (%)": 100 * float(np.mean(np.abs(d) > c * ec)),
            "tamaño del t HAC (%)": 100 * float(np.mean(np.abs(d) > c * eh)),
            "d de Durbin-Watson (media)": float(dw.mean()), "2(1 − ρ̂) (media)": float(2 * (1 - rh.mean())),
            "rechazo de Durbin-Watson (ρ > 0) (%)": 100 * float(np.mean(dw < _critico_dw(n, p["phi"])))}


def _curvas(p):
    """Las figuras 4.4, 4.6 y 4.8 de Brooks: los residuos de una muestra a lo largo del tiempo."""
    n, r = int(round(p["n"])), _resultados(p)
    ex, eu = np.random.default_rng(_mc.SEMILLA + 141).standard_normal((2, 200, 1))
    x, u = _ar1(ex[:n], p["phi"])[:, 0], _ar1(eu[:n], p["rho"])[:, 0]
    xc = x - x.mean()
    e = u - u.mean() - (xc @ u) / (xc @ xc) * xc
    t = np.arange(1, n + 1)
    return {"lineas": {"residuos $\\hat u_t$": (t, e, config.AZUL2), "cero": (np.array([1, n]), np.zeros(2), config.GRIS)},
            "anotacion": (f"tamaño nominal 5 %: clásico {r['tamaño del t clásico (%)']:.1f} %, HAC ($g = {int(round(p['g']))}$) {r['tamaño del t HAC (%)']:.1f} %\n"
                          f"factor de varianza $(1+\\rho\\phi)/(1-\\rho\\phi) = {r['factor de varianza (1+ρφ)/(1−ρφ)']:.2f}$\n"
                          f"$DW$ medio {r['d de Durbin-Watson (media)']:.2f};  rechaza {r['rechazo de Durbin-Watson (ρ > 0) (%)']:.0f} %")}


def _ecuaciones_calibradas(p):
    n, g = int(round(p["n"])), int(round(p["g"]))
    rf, r = p["rho"] * p["phi"], _resultados(p)
    return [f"u_t = {p['rho']:.2f}\\,u_{{t-1}} + \\varepsilon_t, \\quad x_t = {p['phi']:.2f}\\,x_{{t-1}} + \\eta_t, \\quad n = {n}",
            f"\\frac{{1 + \\rho\\phi}}{{1 - \\rho\\phi}} = \\frac{{{1 + rf:.3f}}}{{{1 - rf:.3f}}} = {(1 + rf) / (1 - rf):.3f}",
            f"DW = {r['d de Durbin-Watson (media)']:.2f} \\approx 2(1 - \\hat\\rho) = {r['2(1 − ρ̂) (media)']:.2f} \\quad \\mathrm{{(medias\\ de\\ las\\ réplicas)}}",
            f"g = {g}; \\quad 4\\,(n/100)^{{2/9}} = {4 * (n / 100) ** (2 / 9):.2f}, \\quad n^{{1/4}} = {n ** 0.25:.2f}"]


_P0 = {"n": 100.0, "rho": 0.7, "phi": 0.8, "g": 4.0}


def _v_varianza():
    """Var(b₁|x) = x̃'Ωx̃/SST² con Ω_ts = ρ^|t−s|, que es la ecuación (12.4) de Wooldridge: con x fija, frente a 40 000 réplicas."""
    n, rho, R = 40, 0.7, 40000
    x = _ar1(np.random.default_rng(151).standard_normal((n, 1)), 0.8)[:, 0]
    xc = x - x.mean()
    sst = xc @ xc
    O = rho ** np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    teo = float(xc @ O @ xc) / sst ** 2
    suma = 1 / sst + 2 / sst ** 2 * sum(rho ** j * xc[t] * xc[t + j] for t in range(n - 1) for j in range(1, n - t))
    d = _estadisticos(np.repeat(x[:, None], R, axis=1), _ar1(np.random.default_rng(152).standard_normal((n, R)), rho), 0)[0]
    return abs(d.var() / teo - 1) < 4 * np.sqrt(2 / R) and abs(teo - suma) < 1e-12 and abs(d.mean()) < 4 * np.sqrt(teo / R), \
        f"exacta {teo:.5f} = suma (12.4) {suma:.5f}; simulada {d.var():.5f} (±{4 * np.sqrt(2 / R) * teo:.5f}); clásica {1 / sst:.5f}"


def _v_factor():
    """Con n grande, Var(b₁)/(σ²/SST) tiende a (1+ρφ)/(1−ρφ)."""
    R, n = 3000, 600
    rng = np.random.default_rng(153)
    d, ec, _h, _dw, _r = _estadisticos(_ar1(rng.standard_normal((n, R)), 0.8), _ar1(rng.standard_normal((n, R)), 0.7), 0)
    razon = float(d.var() / np.mean(ec ** 2))
    teo = 1.56 / 0.44
    tol = 4 * np.sqrt(2 / R) * teo + 0.08
    return abs(razon - teo) < tol, f"razón {razon:.3f}, teoría {teo:.3f} (±{tol:.2f}, con 0,08 por n finito)"


def _v_newey_west():
    """Pesos de Bartlett: con g = 1 y g = 2 la ν es la de Wooldridge (12.44) y (12.45); y nunca es negativa."""
    a = np.random.default_rng(154).standard_normal((50, 400)) * np.linspace(0.5, 2, 50)[:, None]
    s0, s1, s2 = np.sum(a ** 2, axis=0), np.sum(a[1:] * a[:-1], axis=0), np.sum(a[2:] * a[:-2], axis=0)
    e1, e2 = np.abs(_hac(a, 1) - s0 - s1).max(), np.abs(_hac(a, 2) - s0 - 4 / 3 * s1 - 2 / 3 * s2).max()
    alterna = np.array([[(-1.0) ** t for t in range(60)]]).T
    return max(e1, e2) < 1e-10 and _hac(a, 12).min() > 0 and _hac(alterna, 5)[0] >= 0, \
        f"error {max(e1, e2):.0e}; mínimo de ν con g = 12 en 400 series {_hac(a, 12).min():.2f} > 0"


def _v_dw():
    """d = 2(1 − r) − (e₁² + e_T²)/Σe² exacto (Greene 20-23); el tamaño del contraste simulado es 5 %."""
    rng = np.random.default_rng(155)
    x, u = rng.standard_normal((30, 200)), _ar1(rng.standard_normal((30, 200)), 0.5)
    d, _c, _h, dw, _r = _estadisticos(x, u, 0)
    xc = x - x.mean(axis=0)
    e = u - u.mean(axis=0) - d * xc
    see = np.sum(e * e, axis=0)
    r = np.sum(e[1:] * e[:-1], axis=0) / see
    ident = np.abs(dw - 2 * (1 - r) + (e[0] ** 2 + e[-1] ** 2) / see).max()
    R = 20000
    ex, eu = np.random.default_rng(156).standard_normal((2, 50, R))
    rech = float(np.mean(_estadisticos(_ar1(ex, 0.5), eu, 0)[3] < _critico_dw(50, 0.5)))
    tol = 4 * np.sqrt(0.05 * 0.95 * (1 / R + 1 / (2 * _mc.reps(_REPS, 50, 130_000))))
    return ident < 1e-12 and abs(rech - 0.05) < tol, f"identidad (error {ident:.0e}); tamaño {rech:.4f} (0,05 ± {tol:.4f}, por las réplicas de ambos lados)"


def _v_tamanos():
    """Sin autocorrelación el clásico tiene tamaño 5 %; con ρ = 0,7 y φ = 0,8 HAC lo corrige solo en parte (n = 100)."""
    def tam(rho, n, g, R, s):
        rng = np.random.default_rng(s)
        d, ec, eh, _dw, _r = _estadisticos(_ar1(rng.standard_normal((n, R)), 0.8), _ar1(rng.standard_normal((n, R)), rho), g)
        c = _mc.t_critico(n - 2)
        return float(np.mean(np.abs(d) > c * ec)), float(np.mean(np.abs(d) > c * eh))
    c0, _h0 = tam(0.0, 100, 4, 10000, 157)
    c1, h1 = tam(0.7, 100, 4, 10000, 158)
    _c2, h2 = tam(0.7, 800, 12, 1500, 159)
    return abs(c0 - 0.05) < 4 * _mc.ee_prop(0.05, 10000) and c1 > 0.2 and 0.05 < h1 < 0.7 * c1 and h2 < h1, \
        f"ρ = 0: clásico {c0:.3f}; ρ = 0,7: clásico {c1:.3f}, HAC {h1:.3f} (n = 100) y {h2:.3f} (n = 800)"


MODELO = Modelo(
    id="r14", nivel=4, nombre="Autocorrelación: MCO, Durbin-Watson y errores HAC",
    xlabel="Tiempo ($t$)", ylabel="Residuos ($\\hat u_t$)",
    parametros=[
        Parametro("n", _P0["n"], 20, 200, 10, "Número de períodos n", grupo="muestra", unidad="períodos",
                  definicion="longitud de la serie"),
        Parametro("rho", _P0["rho"], -0.5, 0.95, 0.05, "Autocorrelación del error ρ", grupo="proceso generador", unidad="—",
                  definicion="cuánto del error de un período pasa al siguiente"),
        Parametro("phi", _P0["phi"], -0.5, 0.95, 0.05, "Persistencia de x, φ", grupo="proceso generador", unidad="—",
                  definicion="cuánto del regresor de un período pasa al siguiente"),
        Parametro("g", _P0["g"], 0, 20, 1, "Rezagos de Newey-West g", grupo="error estándar", unidad="rezagos",
                  definicion="cuántas autocovarianzas usa la varianza HAC; 0 es la robusta de White"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si el error de hoy se parece al de ayer, ¿por qué una regresión con series parece mucho más segura de lo "
                 "que es?",
        contexto="Durbin y Watson (1950, 1951) dieron el primer procedimiento formal para contrastar la autocorrelación con "
                 "los residuos de MCO, y Newey y West (1987), una varianza que no puede ser negativa y que no exige conocer "
                 "el proceso del error.",
        autores="Durbin y Watson (1950, 1951); Newey y West (1987).",
        supuestos=["x estrictamente exógena: no depende de errores pasados.",
                   "u y x son AR(1) estacionarios, independientes entre sí, con innovaciones normales.",
                   "Relación estática, sin rezago de y."],
        variables=[("b_1", "estimador de MCO"), ("a_t", "producto (x − x̄)·e"), ("d", "estadístico de Durbin y Watson"),
                   ("\\rho, \\phi", "persistencias — exógenas"), ("g", "rezagos de la varianza HAC, los fija el analista")],
        ecuaciones=[
            Ecuacion("u_t = \\rho u_{t-1} + e_t", "error AR(1)", "parte del error de un período pasa al siguiente",
                     Fuente(1208, "373", 397, "correlation model for the error terms. More precisely, we assume that"), "(12.1)", relacion="literal",
                     notacion="e_t → ε_t"),
            Ecuacion("\\mathrm{Var}(b_1) = \\frac{\\sigma^2}{SST_x} + 2\\,\\frac{\\sigma^2}{SST_x^2}\\sum_{t=1}^{n-1}\\sum_{j=1}^{n-t}\\rho^jx_tx_{t+j}", "varianza verdadera",
                     "el segundo término es lo que el error usual ignora",
                     Fuente(1208, "373", 397, "for the serial correlation in the"), "(12.4)", relacion="literal",
                     notacion="β̂₁ → b₁; x en desviaciones"),
            Ecuacion("\\hat\\nu = \\sum_{t=1}^{n} \\hat a_t^2 + 2\\sum_{h=1}^{g}\\left[1 - \\frac{h}{g+1}\\right]\\left(\\sum_{t=h+1}^{n}\\hat a_t\\hat a_{t-h}\\right)", "Newey-West",
                     "los pesos decrecientes garantizan que no sea negativa",
                     Fuente(1208, "389", 413, "sometimes called heteroskedasticity and autocorrelation consistent, or HAC, standard errors"), "(12.42)", relacion="literal",
                     notacion="â_t = r̂_t û_t, con r̂_t = x_t − x̄; el error estándar es √ν̂/SST (12.43) y aquí se multiplica por √(n/(n − 2)), el ajuste de grados de libertad de HC1"),
            Ecuacion("DW = \\frac{\\sum_{t=2}^{n}(\\hat u_t - \\hat u_{t-1})^2}{\\sum_{t=1}^{n}\\hat u_t^2}", "Durbin-Watson",
                     "cerca de 2 sin autocorrelación; menor si es positiva",
                     Fuente(1208, "378", 402, "statistic is also based on the OLS residuals"), "(12.15)", relacion="literal",
                     notacion="DW → d"),
            Ecuacion("DW \\approx 2(1 - \\hat\\rho)", "relación con ρ̂", "ρ̂ es la autocorrelación estimada de los residuos",
                     Fuente(1208, "378", 402, "Simple algebra shows that DW and"), "(12.16)", relacion="literal"),
        ],
        derivacion=["E(u_tu_{t+j}) = \\rho^j\\sigma^2, \\quad E(x_tx_{t+j}) = \\phi^j\\sigma_x^2",
                    "\\mathrm{Var}\\left(\\sum x_tu_t\\right) \\approx n\\sigma^2\\sigma_x^2\\left(1 + 2\\sum_{j \\geq 1}(\\rho\\phi)^j\\right)",
                    "1 + 2\\,\\frac{\\rho\\phi}{1 - \\rho\\phi} = \\frac{1 + \\rho\\phi}{1 - \\rho\\phi}",
                    "\\mathrm{Var}(b_1) \\approx \\frac{\\sigma^2}{n\\sigma_x^2}\\;\\frac{1 + \\rho\\phi}{1 - \\rho\\phi}",
                    "d = 2(1 - r) - \\frac{e_1^2 + e_n^2}{\\sum e_t^2}"],
        intuicion="Cien períodos con errores persistentes no son cien datos independientes: con ρ = 0,7 y φ = 0,8 la varianza es "
                  "3,5 veces mayor, como si fueran 28. Pero "
                  "solo importa si x también persiste; con un regresor sin memoria los productos x·u no se correlacionan "
                  "y el error usual acierta. HAC suma esas correlaciones, con pocos datos para estimarlas.",
        equilibrio="Si ρφ = 0 el error usual es correcto en promedio; si ρφ > 0, se queda corto; si ρφ < 0, se pasa.",
        limitaciones=["Con persistencia alta y n pequeño, HAC todavía rechaza de más: estimar autocovarianzas cuesta datos.",
                      "No hay un g correcto: pocos rezagos dejan correlación fuera y muchos añaden ruido.",
                      "Con y rezagada como regresor, MCO es inconsistente si u se autocorrelaciona y d no sirve.",
                      "El valor crítico de d se simula con hasta 5000 réplicas. Calibración ilustrativa."],
        evolucion="Es r12 en el tiempo. Si se modela el AR(1), MCG (Prais-Winsten) es más preciso (r13). Con ρ = 1 el "
                  "problema es otro: raíz unitaria (r26) y regresión espuria (r27), previstos en la sección IX.",
        fuentes=[Fuente(1208, "373", 397, "the usual OLS standard errors and test statistics are not valid, even asymptotically",
                        "ecuación (12.4): varianza con AR(1)"),
                 Fuente(1208, "389", 413, "sometimes called heteroskedasticity and autocorrelation consistent, or HAC, standard errors", "Newey-West (12.42) a (12.45): los pesos aseguran ν ≥ 0"),
                 Fuente(955, "923", 965, "formal procedure developed for testing for autocorrelation using the least squares residuals",
                        "estadístico d (20-23)"),
                 Fuente(1208, "390", 414, "can be poorly behaved when there is substantial serial correlation and the sample size",
                        "elección de g y límites de los errores robustos")],
        graficos=[
            FuenteGrafica("reproduce", Fuente(1785, "142", 168, "over time, showing positive autocorrelation"), "Figure 4.4",
                          "tiempo en el horizontal, residuos û_t en el vertical",
                          "los residuos de una muestra simulada con ρ > 0; con ρ < 0 es la figura 4.6 y con ρ = 0 la 4.8, "
                          "con los mismos ejes"),
            FuenteGrafica("reproduce", Fuente(1785, "143", 169, "over time, showing negative autocorrelation"), "Figure 4.6",
                          "tiempo en el horizontal, residuos û_t en el vertical",
                          "el escenario con ρ = −0,5"),
            FuenteGrafica("reproduce", Fuente(1785, "144", 170, "over time, showing no autocorrelation"), "Figure 4.8",
                          "tiempo en el horizontal, residuos û_t en el vertical",
                          "el escenario con ρ = 0"),
        ],
    ),
    escenarios=[
        Escenario("sin_autocorrelacion", "errores independientes (ρ = 0)", {"rho": 0.0},
                  "Los residuos no dibujan nada: no cruzan el eje ni demasiado ni demasiado poco. El clásico es exacto"
                  " y DW ronda 2; HAC rechaza algo de más (9,6 %), porque estima correlaciones que no existen.",
                  cadena=["ρ = 0", "residuos sin patrón", "clásico correcto", "DW cerca de 2"],
                  fuente=Fuente(1785, "142", 168, "show no pattern in residuals at all: this is what is desirable to see")),
        Escenario("autocorrelacion_negativa", "el error cambia de signo (ρ = −0,5)", {"rho": -0.5},
                  "Los residuos alternan y cruzan el eje a menudo; con x persistente el error usual exagera la "
                  "varianza: el t clásico rechaza menos del 5 %.",
                  cadena=["ρ < 0", "residuos alternantes", "ρφ < 0", "EE clásico exagerado", "tamaño < 5 %"],
                  fuente=Fuente(1208, "374", 398, "overstates the true variance of")),
        Escenario("x_sin_memoria", "el regresor no persiste (φ = 0)", {"phi": 0.0},
                  "El error sigue muy autocorrelacionado y Durbin-Watson lo detecta, pero el t clásico tiene casi "
                  "el tamaño correcto: lo que importa es la autocorrelación de los productos a_t = r̂_t û_t.",
                  cadena=["φ = 0", "ρφ = 0", "a_t sin memoria", "t clásico correcto", "DW ≪ 2 igualmente"],
                  fuente=Fuente(1208, "390", 414, "that determine the robust standard error for")),
        Escenario("persistencia_extrema", "ρ = φ = 0,95", {"rho": 0.95, "phi": 0.95},
                  "El t clásico rechaza la mayor parte de las veces (60 %) una hipótesis cierta y HAC, con cuatro rezagos,"
                  " corrige poco (39 %): con cien períodos y tanta persistencia se comporta mal.",
                  cadena=["ρφ cerca de 1", "↑factor de varianza", "↓información efectiva", "t clásico disparatado", "HAC insuficiente"],
                  fuente=Fuente(1208, "390", 414, "can be poorly behaved when there is substantial serial correlation and the sample size")),
    ],
    verificaciones=[
        Verificacion("varianza exacta con AR(1) (Wooldridge 12.4)", _v_varianza),
        Verificacion("factor (1+ρφ)/(1−ρφ) con n grande", _v_factor),
        Verificacion("pesos de Newey-West y positividad", _v_newey_west),
        Verificacion("Durbin-Watson: identidad y tamaño", _v_dw),
        Verificacion("tamaños del t clásico y del HAC", _v_tamanos),
    ],
)

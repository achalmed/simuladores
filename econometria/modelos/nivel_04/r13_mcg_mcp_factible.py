"""simuladores/econometria/modelos/nivel_04/r13_mcg_mcp_factible.py — MCG, mínimos cuadrados ponderados y MCG factible (IV).

y = β₀ + β₁x + u, Var(u_i) = σ²·h_i con ln h_i = γ·[(1−m)·x_i + m·(x_i² − 1)/√2] y x fijo (cuantiles normales). Estimadores:
  MCO    pesos iguales                         MCG   pesos 1/h_i (infactible: h conocida)
  MCP    pesos 1/ĥ con ln ĥ = γ_s·x (un γ supuesto, quizá equivocado)
  MCGF   MCG factible de Wooldridge: ln e² sobre x, ĥ = exp(ajustado), y MCP con 1/ĥ
Todos son consistentes; difieren en la precisión y en si su error estándar usual dice la verdad.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_BETA, _REPS = 1.0, 2500


def _diseno(n, gamma, m):
    x = _mc.cuantiles_normales(n)
    x = x / x.std()
    h = np.exp(np.clip(gamma * ((1 - m) * x + m * (x * x - 1) / math.sqrt(2)), -30, 30))
    return x, h / h.mean()


def _mcp(x, U, w):
    """Pendiente ponderada de U (réplicas × n) y su varianza usual; w es (n) o (réplicas × n)."""
    w = np.broadcast_to(w, U.shape)
    sw = w.sum(axis=1)
    xm, um = (w @ x) / sw, np.einsum("ij,ij->i", w, U) / sw
    wx = w * x
    sxx = wx @ x - sw * xm ** 2
    d = (np.einsum("ij,ij->i", wx, U) - sw * xm * um) / sxx
    wuu = np.einsum("ij,ij,ij->i", w, U, U) - sw * um ** 2
    s2 = (wuu - d * d * sxx) / (len(x) - 2)
    return d, s2 / sxx


@lru_cache(maxsize=32)
def _simular(n, gamma, m, gs, reps=None, semilla=_mc.SEMILLA + 13):
    """{estimador: ((b₁ − β₁)/σ, varianza usual/σ²)} por réplica."""
    reps = reps or _mc.reps(_REPS, n, 200_000)
    x, h = _diseno(n, gamma, m)
    U = np.random.default_rng(semilla).standard_normal((reps, n)) * np.sqrt(h)
    mco = _mcp(x, U, np.ones(n))
    e = U - U.mean(axis=1, keepdims=True) - mco[0][:, None] * x
    l = np.log(np.maximum(e * e, 1e-300))
    g1 = (l @ x) / float(x @ x)                                       # ln e² sobre x (con constante: x tiene media 0)
    return {"MCO": mco, "MCG": _mcp(x, U, 1 / h), "MCP": _mcp(x, U, np.exp(-gs * x)),
            "MCGF": _mcp(x, U, np.exp(-np.clip(g1[:, None] * x, -30, 30)))}


def _sim(p):
    return _simular(int(round(p["n"])), p["gamma"], p["m"], p["gs"])


def _exactas(p):
    """Desviaciones exactas de los tres de pesos fijos: b = Σc_i·y_i, Var = σ²Σc_i²h_i."""
    x, h = _diseno(int(round(p["n"])), p["gamma"], p["m"])
    r = {}
    for k, w in (("MCO", np.ones_like(x)), ("MCG", 1 / h), ("MCP", np.exp(-p["gs"] * x))):
        xc = x - (w @ x) / w.sum()
        c = w * xc / float(w * xc @ xc)
        r[k] = p["sigma"] * math.sqrt(float(c * c @ h))
    return r


def _cobertura(p):
    c = _mc.t_critico(int(round(p["n"])) - 2)
    return {k: float(np.mean(np.abs(d) <= c * np.sqrt(v))) for k, (d, v) in _sim(p).items()}


def _resultados(p):
    ex, cob, sim = _exactas(p), _cobertura(p), _sim(p)
    df = p["sigma"] * float(sim["MCGF"][0].std())
    return {"desviación de MCO": ex["MCO"], "desviación de MCG (infactible)": ex["MCG"],
            "desviación de MCP con γ supuesto": ex["MCP"], "desviación de MCG factible": df,
            "eficiencia de MCGF frente a MCO (%)": 100 * (ex["MCO"] / df) ** 2,
            "cobertura de MCO con error clásico (%)": 100 * cob["MCO"], "cobertura de MCP con γ supuesto (%)": 100 * cob["MCP"],
            "cobertura de MCGF (%)": 100 * cob["MCGF"], "cobertura de MCG (%)": 100 * cob["MCG"]}


def _curvas(p):
    sim, ex, cob, r = _sim(p), _exactas(p), _cobertura(p), _resultados(p)
    a = 3.6 * max(ex["MCO"], min(ex["MCP"], 1.5 * ex["MCO"]))
    xs = np.linspace(_BETA - a, _BETA + a, 240)
    d = {k: _BETA + p["sigma"] * v[0] for k, v in sim.items()}
    return {"lineas": {"MCO": (xs, _mc.densidad(d["MCO"], xs), config.ROJO),
                       "MCG (conoce $h$)": (xs, _mc.densidad(d["MCG"], xs), config.DORADO),
                       "MCG factible": (xs, _mc.densidad(d["MCGF"], xs), config.AZUL2),
                       f"MCP con $\\gamma_s = {p['gs']:.1f}$": (xs, _mc.densidad(d["MCP"], xs), config.VERDE)},
            "puntos": [(_BETA, 0.0, f"$\\beta_1 = {_BETA:.0f}$")],
            "anotacion": (f"desviación: MCO {ex['MCO']:.3f}, MCG {ex['MCG']:.3f}, MCGF {r['desviación de MCG factible']:.3f}, MCP {ex['MCP']:.3f}\n"
                          f"cobertura del 95 %: MCO {100 * cob['MCO']:.0f} %, MCGF {100 * cob['MCGF']:.0f} %, MCP {100 * cob['MCP']:.0f} %\n"
                          f"MCGF iguala la precisión de MCO con el {(r['desviación de MCG factible'] / ex['MCO']) ** 2 * 100:.0f} % de los datos")}


def _ecuaciones_calibradas(p):
    ex = _exactas(p)
    return [f"\\ln h_i = c + {p['gamma'] * (1 - p['m']):.2f}\\,x_i + {p['gamma'] * p['m'] / math.sqrt(2):.2f}\\,x_i^2",
            f"\\hat\\beta = (X'\\Omega^{{-1}}X)^{{-1}}X'\\Omega^{{-1}}y, \\quad \\Omega = \\mathrm{{diag}}(h_i): \\; \\mathrm{{de}}(\\hat\\beta_1) = {ex['MCG']:.4f}",
            f"\\mathrm{{pesos\\ de\\ MCP:}}\\; w_i = e^{{-{p['gs']:.2f}\\,x_i}}",
            f"\\mathrm{{de}}: \\; MCO\\ {ex['MCO']:.4f}, \\; MCG\\ {ex['MCG']:.4f}, \\; MCP\\ {ex['MCP']:.4f}"]


_P0 = {"n": 80.0, "gamma": 0.8, "m": 0.0, "gs": 0.4, "sigma": 1.0}


def _v_transformacion():
    """MCP = MCO de las variables divididas por √h (8.26) = (X'Ω⁻¹X)⁻¹X'Ω⁻¹y (Greene 9-12)."""
    x, h = _diseno(30, 1.5, 0.3)
    X = np.column_stack([np.ones(30), x])
    y = X @ [1.0, 0.5] + np.sqrt(h) * np.random.default_rng(141).standard_normal(30)
    Xs, ys = X / np.sqrt(h)[:, None], y / np.sqrt(h)
    b1 = np.linalg.solve(Xs.T @ Xs, Xs.T @ ys)
    Oi = np.diag(1 / h)
    b2 = np.linalg.solve(X.T @ Oi @ X, X.T @ Oi @ y)
    b3, v3 = _mcp(x, y[None, :], 1 / h)
    e = ys - Xs @ b1
    v = float(e @ e) / 28 * np.linalg.inv(Xs.T @ Xs)[1, 1]
    return np.abs(b1 - b2).max() < 1e-10 and abs(b3[0] - b1[1]) < 1e-10 and abs(v3[0] - v) < 1e-12, \
        f"b₁ = {b1[1]:.6f} por las tres vías; varianza usual {v:.6f} = {v3[0]:.6f}"


def _v_exactas():
    R = 20000
    p = dict(_P0, n=40.0, m=0.4, gamma=1.5, gs=0.7)
    sim, ex = _simular(40, 1.5, 0.4, 0.7, R, 142), _exactas(p)
    razon = {k: float(sim[k][0].std() / ex[k]) for k in ex}
    z = max(abs(sim[k][0].mean()) / (ex[k] / np.sqrt(R)) for k in ex)
    tol = 4 / np.sqrt(2 * R)
    return max(abs(v - 1) for v in razon.values()) < tol and z < 4, \
        "simulada/exacta: " + ", ".join(f"{k} {v:.3f}" for k, v in razon.items()) + f" (±{tol:.3f}); sesgo máximo {z:.1f} errores estándar"


def _v_aitken():
    """MCG es el mínimo: ningún juego de pesos e^{−gx} (malla de g) ni MCO mejora su desviación; con γ_s = γ y m = 0 lo iguala."""
    ex = _exactas(_P0)
    malla = [_exactas(dict(_P0, gs=g))["MCP"] for g in np.linspace(-1, 3, 41)]
    igual = _exactas(dict(_P0, gs=0.8))
    return min(malla) >= ex["MCG"] - 1e-12 and abs(igual["MCP"] - ex["MCG"]) < 1e-12 and abs(np.linspace(-1, 3, 41)[int(np.argmin(malla))] - 0.8) < 1e-9, \
        f"MCG {ex['MCG']:.5f}; el mejor peso de la malla es g = {np.linspace(-1, 3, 41)[int(np.argmin(malla))]:.1f} con {min(malla):.5f}; MCO {ex['MCO']:.5f}"


def _v_factible():
    """MCGF es asintóticamente equivalente a MCG: su desviación relativa cae hacia 1 al crecer n."""
    r = []
    for n, R in ((20, 8000), (80, 6000), (600, 2000)):
        s = _simular(n, 0.8, 0.0, 0.4, R, 143)
        r.append(float(s["MCGF"][0].std() / s["MCG"][0].std()))
    tol = 4 * np.sqrt(2 / (2 * 2000)) * np.sqrt(1 - 0.95 ** 2)        # correlación alta entre ambos (> 0,95)
    return r[0] > r[1] > r[2] - tol and abs(r[2] - 1) < 0.03 + tol, f"de(MCGF)/de(MCG): n = 20 {r[0]:.3f}, n = 80 {r[1]:.3f}, n = 600 {r[2]:.3f}"


def _v_cobertura():
    """MCG cubre 95 % exacto; MCP con pesos equivocados y MCO, con su varianza usual, no tienen por qué."""
    R = 20000
    s = _simular(80, 0.8, 0.0, 2.0, R, 144)
    c = _mc.t_critico(78)
    cob = {k: float(np.mean(np.abs(d) <= c * np.sqrt(v))) for k, (d, v) in s.items()}
    ee = _mc.ee_prop(0.95, R)
    return abs(cob["MCG"] - 0.95) < 4 * ee and cob["MCP"] < 0.95 - 4 * ee, \
        f"MCG {cob['MCG']:.4f} (0,95 ± {4 * ee:.4f}); MCP con γ_s = 2 (verdadero 0,8) {cob['MCP']:.4f}; MCO {cob['MCO']:.4f}"


MODELO = Modelo(
    id="r13", nivel=4, nombre="MCG, mínimos cuadrados ponderados y MCG factible",
    xlabel="Valor estimado de $\\beta_1$", ylabel="Densidad en el muestreo",
    parametros=[
        Parametro("n", _P0["n"], 20, 200, 10, "Tamaño de la muestra n", grupo="muestra", unidad="observaciones",
                  definicion="observaciones de cada muestra simulada"),
        Parametro("gamma", _P0["gamma"], 0, 1.5, 0.1, "Heterocedasticidad verdadera γ", grupo="varianza del error", unidad="—",
                  definicion="cuánto cambia el logaritmo de la varianza con x (con m = 0, por cada desviación de x)"),
        Parametro("m", _P0["m"], 0, 1, 0.1, "Forma de la varianza m", grupo="varianza del error", unidad="—",
                  definicion="0: log-lineal en x, la forma que MCG factible supone; 1: mayor en los dos extremos"),
        Parametro("gs", _P0["gs"], -1, 2.5, 0.1, "γ que supones al ponderar, γ_s", grupo="tus pesos", unidad="—",
                  definicion="exponente de los pesos que fija el analista; 0 es MCO"),
        Parametro("sigma", _P0["sigma"], 0.3, 3, 0.1, "Escala del error σ", grupo="varianza del error", unidad="u. de y",
                  definicion="raíz de la varianza media del error"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si se sospecha qué observaciones son más ruidosas, ¿cuánto se gana dándoles menos peso, y qué pasa si "
                 "los pesos están mal?",
        contexto="El estimador de Aitken (1935) pondera por la inversa de la matriz de varianzas y es el mejor lineal insesgado. "
                 "El obstáculo es que esa matriz no se conoce: hay que suponerla (ponderados) o estimarla con los "
                 "residuos (MCG factible).",
        autores="Aitken (1935); la receta del estimador factible es la de Wooldridge.",
        supuestos=["Modelo lineal correcto, E(u|x) = 0.",
                   "Errores independientes y normales con varianza σ²h(x).",
                   "MCG conoce h; MCG factible supone ln h lineal en x."],
        variables=[("b_{MCO}, b_{MCG}, b_{MCP}, b_{MCGF}", "estimadores"), ("h_i", "forma de la varianza — exógena"),
                   ("w_i", "pesos"), ("\\gamma_s", "lo que el analista supone")],
        ecuaciones=[
            Ecuacion("\\sum (y_i - b_0 - b_1x_{i1} - \\ldots - b_kx_{ik})^2/h_i", "criterio ponderado",
                     "los residuos de las observaciones ruidosas cuentan menos",
                     Fuente(1208, "256", 280, "less weight is given to observations with a higher error variance"), "(8.27)", relacion="literal"),
            Ecuacion("\\hat\\beta = (X'\\Omega^{-1}X)^{-1}X'\\Omega^{-1}y", "MCG",
                     "MCO de las variables divididas por la raíz de h",
                     Fuente(955, "264", 306, "In the classical model, ordinary least squares is efficient"), "s. n.", relacion="literal",
                     notacion="Ω = diag(h)"),
            Ecuacion("\\mathrm{Var}(u|x) = \\sigma^2\\exp(\\delta_0 + \\delta_1x_1 + \\ldots + \\delta_kx_k)", "modelo de la varianza",
                     "la exponencial asegura varianzas positivas",
                     Fuente(1208, "259", 283, "are the independent variables appearing in the regression model"), "(8.30)", relacion="literal",
                     notacion="δ₁ = γ con m = 0"),
            Ecuacion("\\hat h_i = \\exp(\\hat g_i)", "pesos estimados",
                     "ĝ son los valores ajustados de regresar log(û²) sobre los regresores (8.32)",
                     Fuente(1208, "259", 283, "what we need from this regression are the fitted values"), "(8.33)", relacion="literal"),
        ],
        derivacion=["\\frac{y_i}{\\sqrt{h_i}} = \\beta_0\\frac{1}{\\sqrt{h_i}} + \\beta_1\\frac{x_i}{\\sqrt{h_i}} + \\frac{u_i}{\\sqrt{h_i}}",
                    "\\mathrm{Var}(u_i/\\sqrt{h_i}) = \\sigma^2 \\;\\Rightarrow\\; \\mathrm{vale\\ Gauss-Markov}",
                    "\\hat\\beta = (X'\\Omega^{-1}X)^{-1}X'\\Omega^{-1}y, \\quad \\mathrm{Var}(\\hat\\beta) = \\sigma^2(X'\\Omega^{-1}X)^{-1}",
                    "\\hat h \\to_p c\\,h \\;\\Rightarrow\\; MCGF \\approx MCG \\quad (n \\to \\infty)"],
        intuicion="Dos termómetros, uno bueno y uno malo: nadie promediaría sus lecturas por igual. MCG escucha más al "
                  "bueno. Si los pesos supuestos se equivocan el estimador sigue centrado, pero su error estándar usual, "
                  "que se fía de los pesos, miente; un peso exagerado puede ser peor que no ponderar.",
        equilibrio="de(MCG) ≤ de(cualquier otro lineal insesgado); MCO coincide con MCG solo si γ = 0.",
        limitaciones=["MCG factible no es insesgado en general ni lineal, porque los pesos dependen de los datos.",
                      "Si la forma de la varianza está mal (m > 0), conviene usar errores robustos también tras ponderar.",
                      "Cuando ponderar cambia mucho los coeficientes, suele fallar E(u|x) = 0, no la varianza.",
                      "Calibración ilustrativa."],
        evolucion="Sigue a r12 (errores robustos, sin ponderar) y realiza la cota de r03. Con errores correlacionados, la "
                  "misma transformación da Prais-Winsten (r14).",
        fuentes=[Fuente(1208, "256", 280, "less weight is given to observations with a higher error variance",
                        "mínimos cuadrados ponderados (8.27)"),
                 Fuente(1208, "260", 284, "the FGLS estimator is consistent and asymptotically more efficient than OLS",
                        "el procedimiento factible en cinco pasos"),
                 Fuente(955, "264", 306, "the classical regression model applies to this transformed model",
                        "la transformación y MCG (9-11)"),
                 Fuente(955, "265", 307, "This estimator is the generalized least squares", "el estimador de Aitken (1935)"),
                 Fuente(1674, "218", 227, "A feasible GLS (FGLS) estimator replaces the unknown",
                        "qué es un MCG factible")],
        graficos=[
            FuenteGrafica("reproduce", Fuente(1208, "679", 703, "The sampling distributions of two unbiased estimators of"), "Figure C.2",
                          "valor del estimador en el horizontal, densidad en el vertical",
                          "W1, el estimador más concentrado, es MCG y W2, MCO: los dos insesgados; se añaden MCG factible "
                          "(8.33) y MCP con los pesos supuestos (8.27)"),
        ],
    ),
    escenarios=[
        Escenario("sin_heterocedasticidad", "la varianza es constante (γ = 0)", {"gamma": 0.0},
                  "MCO y MCG son lo mismo: dar el mismo peso a todas es lo mejor si todas tienen la misma varianza."
                  " MCG factible paga un pequeño precio por estimar pesos que no hacían falta.",
                  cadena=["γ = 0", "h constante", "MCG = MCO", "MCGF algo más disperso"],
                  fuente=Fuente(1208, "256", 280, "because it is best when the error variance is identical for all partitions of the")),
        Escenario("pesos_exagerados", "supones γ_s = 2 y el verdadero es 0,8", {"gs": 2.0},
                  "El intervalo de MCP cubre mucho menos de lo que dice (62 %): su error estándar usual se calcula "
                  "creyendo los pesos, y los pesos están mal. Además es menos preciso que MCO (0,147 frente a 0,139).",
                  cadena=["γ_s > γ", "pocas observaciones deciden", "↑desviación de MCP", "EE usual ↓", "cobertura < 95 %"],
                  fuente=Fuente(1208, "263", 287, "standard errors and test statistics, computed under the assumption that")),
        Escenario("forma_equivocada", "la varianza crece en los dos extremos (m = 1)", {"m": 1.0},
                  "MCG factible busca una tendencia log-lineal que no existe y no mejora a MCO (0,213 frente a 0,201); MCG, que "
                  "conoce h, muestra cuánto se podía ganar (0,115).",
                  cadena=["m = 1", "ln h no lineal en x", "ĥ mal especificada", "MCGF no más eficiente que MCO", "cobertura < 95 %"],
                  fuente=Fuente(1208, "264", 288, "it is not guaranteed to be more efficient than OLS")),
    ],
    verificaciones=[
        Verificacion("MCP = MCO transformado = fórmula matricial de MCG", _v_transformacion),
        Verificacion("insesgadez y desviaciones exactas", _v_exactas),
        Verificacion("MCG alcanza el mínimo (Aitken)", _v_aitken),
        Verificacion("MCG factible se acerca a MCG al crecer n", _v_factible),
        Verificacion("cobertura exacta de MCG y falla de los pesos equivocados", _v_cobertura),
    ],
)

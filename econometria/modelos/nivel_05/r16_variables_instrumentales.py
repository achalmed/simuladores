"""simuladores/econometria/modelos/nivel_05/r16_variables_instrumentales.py — variables instrumentales y 2SLS (sección V).

El experimento de Monte Carlo de Sheppard (§3.12.3): (x, z, ε) normales de varianza 1, Corr(x, z) = ρ_xz, Corr(x, ε) = ρ_xε,
Corr(z, ε) = 0, y = β₁x + ε con β₁ = 1 y n = 200. MCO converge a 1 + ρ_xε; VI = (Z'X)⁻¹(Z'y), a 1. La figura es la 3.5: la
densidad de VI para ρ_xz de 0,2, 0,4, 0,6 y 0,8. Se añaden ρ_zε (un instrumento que no es exógeno) y L, el número de
instrumentos con que se reparte la misma fuerza (dos etapas, 2SLS); con L > 1, el contraste de sobreidentificación n·R².
"""

from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_BETA, _REPS = 1.0, 1500
_REFERENCIA = (0.4, 0.6, 0.8)                                        # las otras tres curvas de la figura 3.5


def _cargas(rxz, rxe, rze, L):
    """x = ρ_xz·s + √(1−ρ_xz²)·w, s = Σz/√L; ε = ρ_zε·z₁ + c·w + d·e, con las correlaciones pedidas y varianza 1."""
    c = (rxe - rxz * rze / np.sqrt(L)) / np.sqrt(1 - rxz ** 2)
    return c, np.sqrt(max(0.0, 1 - rze ** 2 - c ** 2))


@lru_cache(maxsize=32)
def _normales(n, L, reps, semilla):
    rng = np.random.default_rng(semilla)
    return rng.standard_normal((L, reps, n)), rng.standard_normal((2, reps, n))


@lru_cache(maxsize=64)
def _simular(n, rxz, rxe, rze, L, reps=None, semilla=_mc.SEMILLA + 18):
    """dict por réplica: MCO, VI/2SLS, EE correcto, EE de la segunda etapa, F de primera etapa y n·R² de sobreidentificación."""
    reps = reps or _mc.reps(_REPS, (L + 2) * n, 800_000, 600)
    Z, (w, e) = _normales(n, L, reps, semilla)
    c, d = _cargas(rxz, rxe, rze, L)
    x = rxz / np.sqrt(L) * Z.sum(axis=0) + np.sqrt(1 - rxz ** 2) * w
    y = _BETA * x + rze * Z[0] + c * w + d * e
    s = lambda a, b: np.einsum("ij,ij->i", a, b)  # noqa: E731
    xx, xy, yy = s(x, x), s(x, y), s(y, y)
    if L == 1:                                                       # el caso de la figura: VI = (Z'X)⁻¹(Z'y)
        zz, zx, zy = s(Z[0], Z[0]), s(Z[0], x), s(Z[0], y)
        xPx, xPy, yPy = zx * zx / zz, zx * zy / zz, zy * zy / zz
    else:
        ZZ = np.einsum("aij,bij->iab", Z, Z)
        zx, zy = np.einsum("aij,ij->ia", Z, x), np.einsum("aij,ij->ia", Z, y)
        gx, gy = np.linalg.solve(ZZ, zx[..., None])[..., 0], np.linalg.solve(ZZ, zy[..., None])[..., 0]
        xPx, xPy, yPy = np.sum(gx * zx, 1), np.sum(gx * zy, 1), np.sum(gy * zy, 1)
    b = xPy / xPx
    sse = yy - 2 * b * xy + b * b * xx                               # residuos con la x observada
    sse2 = yy - b * xPy                                              # residuos de la segunda etapa (con x̂): no sirven
    uPu = yPy - 2 * b * xPy + b * b * xPx
    return {"MCO": xy / xx, "VI": b, "ee": np.sqrt(sse / (n - 1) / xPx), "ee2": np.sqrt(np.maximum(sse2, 0) / (n - 1) / xPx),
            "F": (xPx / L) / ((xx - xPx) / (n - L)), "nR2": n * uPu / sse}


def _enteros(p):
    return int(round(p["n"])), int(round(p["L"]))


def _sim(p, rxz=None, reps=None):
    n, L = _enteros(p)
    return _simular(n, p["rxz"] if rxz is None else rxz, p["rxe"], p["rze"], L, reps)


def _teoria(p):
    """(plim de MCO, plim de VI, desviación asintótica de VI con instrumento válido)."""
    n, L = _enteros(p)
    return _BETA + p["rxe"], _BETA + p["rze"] / (np.sqrt(L) * p["rxz"]), 1 / (np.sqrt(n) * p["rxz"])


def _rechazo(p):
    n, L = _enteros(p)
    return float(np.mean(_sim(p)["nR2"] > _mc.chi2_critico(L - 1))) if L > 1 else 0.0


def _resultados(p):
    s, (pm, pv, de) = _sim(p), _teoria(p)
    ric = float(np.subtract(*np.percentile(s["VI"], [75, 25])))
    return {"plim de MCO (1 + ρ_xε)": float(pm), "media de MCO": float(s["MCO"].mean()), "plim de VI": float(pv),
            "mediana de VI": float(np.median(s["VI"])), "desviación asintótica σ/(√n·σ_x·ρ_xz)": float(de),
            "RIC/1,349 de VI": ric / 1.349, "cobertura del intervalo del 95 % de VI (%)": 100 * float(np.mean(np.abs(s["VI"] - _BETA) <= 1.96 * s["ee"])),
            "F de la primera etapa (mediana)": float(np.median(s["F"])),
            "rechazo del contraste de sobreidentificación (%; 0 si L = 1)": 100 * _rechazo(p)}


def _curvas(p):
    r, (pm, pv, de) = _resultados(p), _teoria(p)
    xs = np.linspace(-1, 2.5, 320)
    nombre = lambda v: f"$\\rho_{{xz}} = {v:.2f}$"  # noqa: E731
    lineas = {nombre(p["rxz"]): (xs, _mc.densidad(_sim(p)["VI"], xs), config.AZUL2)}
    for v, col in zip(_REFERENCIA, (config.VERDE, config.MORADO, config.DORADO)):
        if abs(v - p["rxz"]) > 1e-9:
            lineas[nombre(v)] = (xs, _mc.densidad(_sim(p, v)["VI"], xs), col)
    return {"lineas": lineas,
            "puntos": [(_BETA, 0.0, f"$\\beta_1 = {_BETA:.0f}$"), (pm, 0.0, f"plim de MCO {pm:.2f}")],
            "anotacion": (f"con $\\rho_{{xz}} = {p['rxz']:.2f}$: mediana de VI {r['mediana de VI']:.2f},  límite {pv:.2f}\n"
                          f"cobertura del 95 %: {r['cobertura del intervalo del 95 % de VI (%)']:.0f} %;  F {r['F de la primera etapa (mediana)']:.1f}\n"
                          f"sobreidentificación: rechaza {r['rechazo del contraste de sobreidentificación (%; 0 si L = 1)']:.0f} %")}


def _ecuaciones_calibradas(p):
    n, L = _enteros(p)
    pm, pv, de = _teoria(p)
    return [f"\\rho_{{xz}} = {p['rxz']:.2f}, \\quad \\rho_{{x\\varepsilon}} = {p['rxe']:.2f}, \\quad \\rho_{{z\\varepsilon}} = {p['rze']:.2f}, \\quad n = {n}, \\; L = {L}",
            f"\\mathrm{{plim}}\\, b_{{MCO}} = {pm:.3f}, \\quad \\mathrm{{plim}}\\, b_{{VI}} = 1 + {p['rze']:.2f}/({np.sqrt(L):.2f} \\times {p['rxz']:.2f}) = {pv:.3f}",
            f"\\mathrm{{AVar}}(b_{{VI}}) = \\frac{{1}}{{{n} \\times {p['rxz'] ** 2:.4f}}} = {de * de:.5f}"]


_P0 = {"rxz": 0.2, "rxe": 0.4, "rze": 0.0, "L": 1.0, "n": 200.0}


def _v_sheppard():
    """El experimento publicado (ρ_xε = 0,4, n = 200): MCO centrado en 1,4; VI en 1 con las cuatro ρ_xz, y máximos de la figura."""
    R, det, ok = 6000, [], True
    xs = np.linspace(-1, 2.5, 320)
    for r, alto in ((0.2, 1.2), (0.4, 2.3), (0.6, 3.4), (0.8, 4.5)):
        s = _simular(200, r, 0.4, 0.0, 1, R, 171)
        ee = 1.2533 * float(np.subtract(*np.percentile(s["VI"], [75, 25]))) / 1.349 / np.sqrt(R)
        pico = float(_mc.densidad(s["VI"], xs).max())
        ok = ok and abs(np.median(s["VI"]) - 1) < 4 * ee + 0.02 and abs(pico / alto - 1) < 0.08
        ok = ok and abs(s["MCO"].mean() - 1.4) < 4 * s["MCO"].std() / np.sqrt(R)
        det.append(f"ρ = {r:.1f}: mediana {np.median(s['VI']):.3f}, máximo {pico:.2f} (figura {alto:.1f})")
    return ok, "; ".join(det)


def _v_dos_etapas():
    """Las dos etapas a mano = Cov(z,y)/Cov(z,x) con L = 1 = fórmula matricial con L = 3."""
    rng = np.random.default_rng(172)
    Z = np.column_stack([np.ones(80), rng.normal(size=(80, 3))])
    v = rng.normal(size=80)
    x = Z @ [0.5, 0.6, 0.3, 0.2] + v
    y = 1 + x + 0.5 * v + rng.normal(size=80)
    X = np.column_stack([np.ones(80), x])

    def dos(Q):
        xh = Q @ np.linalg.solve(Q.T @ Q, Q.T @ x)
        H = np.column_stack([np.ones(80), xh])
        return np.linalg.solve(H.T @ H, H.T @ y)[1]
    P = Z @ np.linalg.solve(Z.T @ Z, Z.T)
    mat = np.linalg.solve(X.T @ P @ X, X.T @ P @ y)[1]
    zc = Z[:, 1] - Z[:, 1].mean()
    return abs(dos(Z) - mat) < 1e-10 and abs(dos(Z[:, :2]) - float(zc @ y / (zc @ x))) < 1e-10, \
        f"tres instrumentos {dos(Z):.6f} = {mat:.6f}; uno {dos(Z[:, :2]):.6f} = {float(zc @ y / (zc @ x)):.6f}"


def _v_plims():
    """Medias con n = 4000 frente a (15.19) y (15.20), con instrumento válido e inválido."""
    det, peor = [], 0.0
    for k, L in ((0.0, 3), (0.2, 1), (0.2, 3)):
        s = _simular(4000, 0.6, 0.4, k, L, 200, 173)
        pm, pv, _de = _teoria({"rxz": 0.6, "rxe": 0.4, "rze": k, "L": L, "n": 4000})
        peor = max(peor, abs(s["MCO"].mean() - pm) / (s["MCO"].std() / np.sqrt(200)), abs(s["VI"].mean() - pv) / (s["VI"].std() / np.sqrt(200)))
        det.append(f"ρ_zε = {k:.1f}, L = {L}: VI {s['VI'].mean():.3f}/{pv:.3f}")
    return peor < 4, "; ".join(det) + f" (máximo {peor:.1f} errores estándar)"


def _v_varianza():
    """Desviación de VI con n = 1000 frente a (15.12), y cobertura con el error estándar correcto y con el de la segunda etapa."""
    R = 2500
    s = _simular(1000, 0.6, 0.4, 0.0, 2, R, 174)
    de = 1 / (np.sqrt(1000) * 0.6)
    cob, cob2 = (float(np.mean(np.abs(s["VI"] - 1) <= 1.96 * s[k])) for k in ("ee", "ee2"))
    return abs(s["VI"].std() / de - 1) < 4 / np.sqrt(2 * R) and abs(cob - 0.95) < 4 * _mc.ee_prop(0.95, R) and abs(cob2 - 0.95) > 0.02, \
        f"desviación {s['VI'].std():.4f} (teoría {de:.4f}); cobertura {cob:.3f}; con el EE de la segunda etapa {cob2:.3f}"


def _v_sobreidentificacion():
    """Tamaño 5 % con instrumentos válidos; p-valor publicado (Wooldridge, p. 484): 428·0,0009 = 0,3852 con χ²₁ → 0,535."""
    R = 2500
    r = float(np.mean(_simular(800, 0.6, 0.4, 0.0, 3, R, 175)["nR2"] > _mc.chi2_critico(2)))
    m = float(np.mean(_simular(800, 0.6, 0.4, 0.2, 3, R, 176)["nR2"] > _mc.chi2_critico(2)))
    pv = 1 - _mc.cdf_chi2(428 * 0.0009, 1)
    return abs(r - 0.05) < 4 * _mc.ee_prop(0.05, R) + 0.003 and m > 0.9 and abs(pv - 0.535) < 5e-4, \
        f"tamaño {r:.3f}; potencia con un instrumento inválido {m:.2f}; p(0,3852; χ²₁) = {pv:.3f}"


def _v_mco_gana():
    """Sin endogeneidad (ρ_xε = 0) MCO es más preciso: Var(MCO)/Var(VI) → ρ_xz² (Wooldridge, p. 466)."""
    s = _simular(1000, 0.6, 0.0, 0.0, 1, 2500, 177)
    r = float(s["MCO"].var() / s["VI"].var())
    return abs(r / 0.36 - 1) < 4 * np.sqrt(4 / 2500), f"razón de varianzas {r:.3f} (ρ_xz² = 0,360)"


MODELO = Modelo(
    id="r16", nivel=5, nombre="Variables instrumentales: la fuerza y la validez del instrumento",
    xlabel="Valor estimado de $\\beta_1$ por VI", ylabel="Densidad en el muestreo",
    parametros=[
        Parametro("rxz", _P0["rxz"], 0.05, 0.8, 0.05, "Correlación de x con el instrumento", grupo="instrumento", unidad="—",
                  definicion="relevancia: correlación entre la variable endógena y el instrumento (o la suma de los L)"),
        Parametro("rxe", _P0["rxe"], 0, 0.55, 0.05, "Correlación de x con el error", grupo="proceso generador", unidad="—",
                  definicion="endogeneidad de x: con varianzas 1 es el sesgo límite de MCO"),
        Parametro("rze", _P0["rze"], 0, 0.3, 0.02, "Correlación de z₁ con el error", grupo="instrumento", unidad="—",
                  definicion="cuánto falla la exogeneidad del primer instrumento; 0 es un instrumento válido"),
        Parametro("L", _P0["L"], 1, 5, 1, "Número de instrumentos L", grupo="instrumento", unidad="instrumentos",
                  definicion="instrumentos que se reparten la misma correlación conjunta con x"),
        Parametro("n", _P0["n"], 50, 400, 10, "Tamaño de la muestra n", grupo="muestra", unidad="observaciones",
                  definicion="observaciones de cada muestra simulada; la figura usa 200"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si x se correlaciona con lo que no se observa, ¿cómo se puede estimar su efecto, y qué pasa cuando el "
                 "instrumento apenas se relaciona con x o no es tan inocente como se creía?",
        contexto="Philip Wright (1928) usó factores externos para separar oferta y demanda. Theil (1953) y Basmann (1957) "
                 "dieron la forma de dos etapas, y Sargan (1958) el contraste de las restricciones sobrantes. El "
                 "experimento de Monte Carlo es el de las notas de Sheppard.",
        autores="P. G. Wright (1928); Theil (1953); Basmann (1957); Sargan (1958).",
        supuestos=["Relevancia: Corr(z, x) ≠ 0.", "Exogeneidad: Corr(z, u) = 0 (el deslizador ρ_zε la rompe).",
                   "(x, z, ε) normales de varianza 1; errores homocedásticos.",
                   "Con varios instrumentos, son independientes y con la misma fuerza."],
        variables=[("x, y", "endógenas"), ("z", "instrumento — exógeno"),
                   ("\\rho_{xz}, \\rho_{x\\varepsilon}, \\rho_{z\\varepsilon}", "correlaciones — exógenas"),
                   ("\\hat x", "parte de x que explican los instrumentos")],
        ecuaciones=[
            Ecuacion("\\beta_1 = \\frac{\\mathrm{Cov}(z,y)}{\\mathrm{Cov}(z,x)}", "identificación",
                     "el efecto total de z sobre y entre su efecto sobre x",
                     Fuente(1208, "465", 489, "is the population covariance between z and y divided by"), "(15.9)", relacion="literal"),
            Ecuacion("b_1 = \\frac{\\sum (z_i - \\bar z)(y_i - \\bar y)}{\\sum (z_i - \\bar z)(x_i - \\bar x)}", "estimador VI",
                     "la versión muestral",
                     Fuente(1208, "465", 489, "we get the instrumental variables (IV) estimator of"), "(15.10)", relacion="literal",
                     notacion="β̂₁ → b_VI; con media conocida cero es (Z'X)⁻¹(Z'y)"),
            Ecuacion("\\mathrm{AVar}(b_1) = \\frac{\\sigma^2}{n\\,\\sigma_x^2\\,\\rho_{x,z}^2}", "varianza asintótica",
                     "cuanto menor la correlación con x, más ancha",
                     Fuente(1208, "466", 490, "This tells us how highly correlated x and z are in the population"), "(15.12)", relacion="literal",
                     notacion="β̂₁ → b_VI; σ = σ_x = 1"),
            Ecuacion("\\mathrm{plim}\\, b_{1,IV} = \\beta_1 + \\frac{\\mathrm{Corr}(z,u)}{\\mathrm{Corr}(z,x)} \\cdot \\frac{\\sigma_u}{\\sigma_x}", "instrumento que no es exógeno",
                     "una correlación pequeña con el error se divide entre la de x",
                     Fuente(1208, "469", 493, "We can see this by studying the probability limit of the IV estimator"), "(15.19)", relacion="literal",
                     notacion="β̂ → b; u → ε"),
            Ecuacion("\\mathrm{plim}\\, b_{1,OLS} = \\beta_1 + \\mathrm{Corr}(x,u) \\cdot \\frac{\\sigma_u}{\\sigma_x}", "límite de MCO",
                     "lo que se quiere corregir",
                     Fuente(1208, "469", 493, "we can write the plim of the OLS estimator"), "(15.20)", relacion="literal",
                     notacion="β̂ → b; u → ε; OLS → MCO"),
        ],
        derivacion=["\\mathrm{Cov}(z,y) = \\beta_1\\mathrm{Cov}(z,x) + \\mathrm{Cov}(z,u)",
                    "\\mathrm{Cov}(z,u) = 0, \\; \\mathrm{Cov}(z,x) \\neq 0 \\;\\Rightarrow\\; \\beta_1 = \\frac{\\mathrm{Cov}(z,y)}{\\mathrm{Cov}(z,x)}",
                    "\\sigma_x = \\sigma_u = 1: \\; \\mathrm{plim}\\, b_{MCO} = \\beta_1 + \\rho_{x\\varepsilon}",
                    "L = 1: \\; \\mathrm{plim}\\, b_{VI} = \\beta_1 + \\frac{\\rho_{z\\varepsilon}}{\\rho_{xz}}, \\quad \\mathrm{AVar}(b_{VI}) = \\frac{1}{n\\,\\rho_{xz}^2}",
                    "L > 1, \\; z = \\frac{1}{\\sqrt{L}}\\sum z_j: \\; \\mathrm{Corr}(z,\\varepsilon) = \\frac{\\rho_{z\\varepsilon}}{\\sqrt{L}} \\;\\Rightarrow\\; \\mathrm{plim}\\, b = \\beta_1 + \\frac{\\rho_{z\\varepsilon}}{\\sqrt{L}\\,\\rho_{xz}}"],
        intuicion="El instrumento es un experimento pequeño escondido en los datos: mueve x por una razón que nada tiene "
                  "que ver con el error. VI usa solo ese movimiento y tira el resto, contaminado; por eso pierde "
                  "precisión. Y si el instrumento se correlaciona con el error, ese defecto se divide entre ρ_xz: débil e "
                  "inválido es lo peor.",
        equilibrio="Con un instrumento válido y relevante VI es consistente y asintóticamente normal; MCO es más preciso "
                   "pero converge a 1 + ρ_xε.",
        limitaciones=["La exogeneidad no se puede contrastar con un solo instrumento: es un argumento, no un cálculo.",
                      "El contraste de sobreidentificación no nota instrumentos que fallan todos en la misma dirección.",
                      "Con ρ_xz pequeña la distribución de VI no es normal: r17.",
                      "Las densidades usan hasta 1500 réplicas (la obra, 10 000). Con L > 1 y ρ_zε, el límite de 2SLS es β₁ + ρ_zε/(ρ_xz·√L)."],
        evolucion="Resuelve r07 y r15. Cuando ρ_xz es pequeña, la aproximación normal falla: r17. El método generalizado "
                  "de momentos (r18, previsto) lo extiende a errores heterocedásticos.",
        fuentes=[Fuente(340, "189", 203, "To understand this problem, consider a simple Monte Carlo",
                        "el proceso generador y los límites de MCO y VI"),
                 Fuente(1208, "465", 489, "law of large numbers shows that the IV estimator is consistent",
                        "identificación (15.9) y estimador VI (15.10)"),
                 Fuente(319, "304", 339, "debe cumplir dos condiciones, conocidas como condición de relevancia del instrumento",
                        "relevancia y exogeneidad"),
                 Fuente(1208, "470", 494, "small correlation between z and u can be magnified and make IV worse than OLS",
                        "el instrumento inválido y débil"),
                 Fuente(1674, "300", 309, "It was originally proposed by Theil", "dos etapas: Theil (1953) y Basmann (1957)"),
                 Fuente(726, "113", 137, "gives a classic early treatment of IV estimation", "Sargan (1958)"),
                 Fuente(319, "306", 341, "El apéndice ofrece dos deducciones del", "Wright (1928): factores externos"),
                 Fuente(1208, "484", 508, "the parents’ education variables pass the overidentification test",
                        "contraste de sobreidentificación y su p-valor publicado")],
        graficos=[
            FuenteGrafica("reproduce", Fuente(340, "190", 204, "Kernel density of the instrumental variable estimator"), "Figure 3.5",
                          "valor del estimador VI en el horizontal (de −1 a 2 en la obra; aquí hasta 2,5 por si hay sesgo),"
                          " densidad en el vertical",
                          "las cuatro densidades del experimento, ρ_xz de 0,2 (la que mueve el alumno), 0,4, 0,6 y 0,8; los"
                          " puntos son β₁ y el límite de MCO (15.20)"),
        ],
    ),
    escenarios=[
        Escenario("instrumento_fuerte", "la correlación del instrumento con x sube a 0,7", {"rxz": 0.7},
                  "La varianza cae mucho y la distribución se vuelve casi normal alrededor de 1.",
                  cadena=["↑ρ_xz", "↓AVar = 1/(n·ρ²)", "distribución casi normal", "cobertura cercana a 95 %"],
                  fuente=Fuente(340, "190", 204, "the endogenous variable leads to a large decrease in the variance of the estimated parameter")),
        Escenario("instrumento_invalido", "el instrumento se correlaciona algo con el error (ρ_zε = 0,1)", {"rze": 0.1},
                  "Con ρ_xz = 0,2 la pequeña correlación con el error se multiplica por cinco: VI converge a 1,5 y "
                  "queda más lejos de la verdad que MCO (1,4).",
                  cadena=["ρ_zε ≠ 0", "plim = 1 + ρ_zε/ρ_xz", "0,1/0,2 = 0,5", "VI peor que MCO"],
                  fuente=Fuente(1208, "470", 494, "small correlation between z and u can be magnified and make IV worse than OLS")),
        Escenario("sin_endogeneidad", "x es exógena (ρ_xε = 0)", {"rxe": 0.0},
                  "MCO ya está centrado en β₁ y su varianza es mucho menor (ρ_xz² = 0,04 de la de VI, en el límite): usar VI sin "
                  "necesidad cuesta precisión.",
                  cadena=["ρ_xε = 0", "MCO consistente", "VI usa solo parte de x", "Var(VI) > Var(MCO)"],
                  fuente=Fuente(1208, "466", 490, "the IV variance is always larger than the OLS variance (when OLS is valid)")),
        Escenario("varios_y_uno_invalido", "tres instrumentos, uno inválido y fuertes (L = 3; ρ_xz = 0,6; ρ_zε = 0,2)", {"L": 3.0, "rxz": 0.6, "rze": 0.2},
                  "2SLS converge a otro valor (1,19), pero como sobran instrumentos se puede contrastar si concuerdan: el "
                  "contraste n·R² rechaza a menudo (60 %).",
                  cadena=["L > 1", "z₁ correlacionado con el error", "los instrumentos no concuerdan", "n·R² grande", "se rechaza la exogeneidad"],
                  fuente=Fuente(1208, "484", 508, "conclude that at least some of the IVs are not exogenous")),
    ],
    verificaciones=[
        Verificacion("el experimento publicado de Sheppard (figura 3.5)", _v_sheppard),
        Verificacion("dos etapas = cociente de covarianzas = fórmula matricial", _v_dos_etapas),
        Verificacion("límites de MCO y de VI, válido e inválido", _v_plims),
        Verificacion("varianza asintótica y error estándar correcto", _v_varianza),
        Verificacion("contraste de sobreidentificación: tamaño, potencia y p-valor", _v_sobreidentificacion),
        Verificacion("sin endogeneidad MCO es más preciso", _v_mco_gana),
    ],
)

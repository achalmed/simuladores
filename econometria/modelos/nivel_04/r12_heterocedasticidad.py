"""simuladores/econometria/modelos/nivel_04/r12_heterocedasticidad.py — heterocedasticidad, errores robustos y contrastes (IV).

y = β₀ + β₁x + u con Var(u_i) = h_i, h_i ∝ exp{γ·[(1−m)·z_i + m·(z_i² − 1)/√2]} (media 1) y diseño fijo: x_i = z_i son
los cuantiles normales. MCO sigue insesgado, pero:
  varianza verdadera   Σ x̃²h / SST²       clásica  s²/SST       robusta de White (HC1)  [n/(n−2)]·Σ x̃²e² / SST²
La figura es la 4.2 de Brooks, los residuos de una muestra frente a x; el tamaño de los contrastes t clásico y robusto sale
del Monte Carlo. Los contrastes de Breusch-Pagan (e² sobre x) y de White (e² sobre x y x²) tienen potencia distinta según la forma m de la varianza.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_REPS = 4000


def _diseno(n, gamma, m):
    """(x tipificada, varianzas h_i de media 1)."""
    z = _mc.cuantiles_normales(n)
    x = z / z.std()
    h = np.exp(np.clip(gamma * ((1 - m) * z + m * (z * z - 1) / math.sqrt(2)), -30, 30))
    return x, h / h.mean()


@lru_cache(maxsize=32)
def _simular(n, gamma, m, reps=None, semilla=_mc.SEMILLA + 12):
    """(b₁ − β₁, varianza clásica, varianza HC1, LM de Breusch-Pagan, LM de White) por réplica."""
    reps = reps or _mc.reps(_REPS, n, 320_000)
    x, h = _diseno(n, gamma, m)
    U = np.random.default_rng(semilla).standard_normal((reps, n)) * np.sqrt(h)
    sst = float(x @ x)
    d = U @ x / sst
    e2 = (U - U.mean(axis=1, keepdims=True) - d[:, None] * x) ** 2
    sse = e2.sum(axis=1)
    clas = sse / (n - 2) / sst
    hc1 = n / (n - 2) * (e2 @ (x * x)) / sst ** 2
    Q = np.linalg.qr(np.column_stack([np.ones(n), x, x * x]))[0]
    total = np.einsum("ij,ij->i", e2, e2) - sse ** 2 / n
    c1, c2 = (e2 @ Q[:, 1]) ** 2, (e2 @ Q[:, 2]) ** 2
    return d, clas, hc1, n * c1 / total, n * (c1 + c2) / total


def _sim(p):
    return _simular(int(round(p["n"])), p["gamma"], p["m"])


def _exactas(p):
    """(de(b₁), √E[varianza clásica], √E[HC1]) sin simular: E(e_i²) = Σ_j m_ij²·h_j."""
    n = int(round(p["n"]))
    x, h = _diseno(n, p["gamma"], p["m"])
    sst = float(x @ x)
    M = np.eye(n) - 1 / n - np.outer(x, x) / sst
    ee2 = (M * M) @ h
    return (math.sqrt(float(x * x @ h)) / sst, math.sqrt(float(ee2.sum()) / (n - 2) / sst),
            math.sqrt(n / (n - 2) * float(x * x @ ee2)) / sst)


def _resultados(p):
    n = int(round(p["n"]))
    d, clas, hc1, bp, wh = _sim(p)
    de, ec, er = _exactas(p)
    c = _mc.t_critico(n - 2)
    return {"desviación verdadera de b₁": de, "EE clásico / desviación verdadera": ec / de, "EE robusto / desviación verdadera": er / de,
            "tamaño del t clásico (%)": 100 * float(np.mean(np.abs(d) > c * np.sqrt(clas))),
            "tamaño del t robusto (%)": 100 * float(np.mean(np.abs(d) > c * np.sqrt(hc1))),
            "rechazo de Breusch-Pagan (%)": 100 * float(np.mean(bp > _mc.chi2_critico(1))),
            "rechazo de White (%)": 100 * float(np.mean(wh > _mc.chi2_critico(2))),
            "varianza máxima / varianza mínima": float(np.divide(*np.percentile(_diseno(n, p["gamma"], p["m"])[1], [100, 0])))}


def _curvas(p):
    """La figura 4.2 de Brooks: los residuos de una muestra frente a x; se añade ±√h_i, la desviación verdadera."""
    n, r = int(round(p["n"])), _resultados(p)
    x, h = _diseno(n, p["gamma"], p["m"])
    u = np.random.default_rng(_mc.SEMILLA + 215).standard_normal(200)[:n] * np.sqrt(h)
    e = u - u.mean() - (x @ u) / (x @ x) * x
    return {"lineas": {"$+\\sigma_i$": (x, np.sqrt(h), config.ROJO), "$-\\sigma_i$": (x, -np.sqrt(h), config.ROJO)},
            "puntos": [(float(a), float(c), "") for a, c in zip(x, e)],      # los residuos
            "anotacion": (f"tamaño nominal 5 %: clásico {r['tamaño del t clásico (%)']:.1f} %, robusto {r['tamaño del t robusto (%)']:.1f} %\n"
                          f"EE / desviación verdadera: {r['EE clásico / desviación verdadera']:.2f} y {r['EE robusto / desviación verdadera']:.2f}\n"
                          f"rechazan homocedasticidad: BP {r['rechazo de Breusch-Pagan (%)']:.0f} %, White {r['rechazo de White (%)']:.0f} %")}


def _ecuaciones_calibradas(p):
    de, ec, er = _exactas(p)
    x, h = _diseno(int(round(p["n"])), p["gamma"], p["m"])
    num, sst = float(x * x @ h), float(x @ x)
    g1, g2 = p["gamma"] * (1 - p["m"]), p["gamma"] * p["m"] / math.sqrt(2)
    return [f"\\ln h_i = c + {g1:.2f}\\,z_i + {g2:.2f}\\,z_i^2, \\quad n = {int(round(p['n']))}",
            f"\\mathrm{{Var}}(b_1) = \\frac{{\\sum (x_i - \\bar x)^2 h_i}}{{SST_x^2}} = \\frac{{{num:.2f}}}{{{sst:.2f}^2}} = {num / sst ** 2:.5f}",
            f"\\mathrm{{de}}(b_1) = {de:.4f}, \\quad \\mathrm{{EE\\ clásico}} \\approx {ec:.4f}, \\quad \\mathrm{{EE\\ robusto}} \\approx {er:.4f}",
            f"LM_{{BP}} = nR^2 > {_mc.chi2_critico(1):.2f}, \\quad LM_W = nR^2 > {_mc.chi2_critico(2):.2f}"]


_P0 = {"n": 80.0, "gamma": 0.8, "m": 0.0}


def _v_publicado():
    """Cifras de Wooldridge: LM = 88·0,0392 = 3,45, p = 0,178 con χ²₂ (p. 254); 807·0,040 = 32,28, p < 0,000015 con χ²₆ (p. 261)."""
    lm, p1 = 88 * 0.0392, 1 - _mc.cdf_chi2(88 * 0.0392, 2)
    p2 = 1 - _mc.cdf_chi2(807 * 0.040, 6)
    return abs(p1 - 0.178) < 6e-4 and p2 < 1.5e-5 and p2 > 1e-5, f"LM = {lm:.2f}, p = {p1:.3f}; LM = 32,28, p = {p2:.6f}"


def _v_exactas():
    """Varianza de b₁ y esperanzas de las dos varianzas estimadas: simulación (40 000 réplicas) frente a la fórmula."""
    R, p = 40000, dict(_P0, n=40.0, m=0.5, gamma=1.5)
    d, clas, hc1, _b, _w = _simular(40, 1.5, 0.5, R, 131)
    de, ec, er = _exactas(p)
    z = [abs(d.mean()) / (de / np.sqrt(R)), abs(np.mean(d ** 2) - de ** 2) / (np.std(d ** 2) / np.sqrt(R)),
         abs(clas.mean() - ec ** 2) / (clas.std() / np.sqrt(R)), abs(hc1.mean() - er ** 2) / (hc1.std() / np.sqrt(R))]
    return max(z) < 4, "sesgo, Var(b₁), E[clásica], E[HC1]: " + ", ".join(f"{v:.1f}" for v in z) + " errores estándar de diferencia"


def _v_homocedastica():
    """γ = 0: el t clásico es exacto; BP y White no pasan de su nivel (son asintóticos y algo conservadores)."""
    R = 40000
    d, clas, hc1, bp, wh = _simular(80, 0.0, 0.0, R, 132)
    ee = _mc.ee_prop(0.05, R)
    c = np.mean(np.abs(d) > _mc.t_critico(78) * np.sqrt(clas))
    rb, rw = np.mean(bp > _mc.chi2_critico(1)), np.mean(wh > _mc.chi2_critico(2))
    return abs(c - 0.05) < 4 * ee and 0.03 < rb < 0.05 + 4 * ee and 0.03 < rw < 0.05 + 4 * ee, \
        f"t clásico {c:.4f} (0,05 ± {4 * ee:.4f}); BP {rb:.4f}; White {rw:.4f}"


def _v_convergencia():
    """El error de tamaño del t robusto se reduce con n; el del clásico no (heterocedasticidad fuerte)."""
    R, r = 8000, {}
    for n in (30, 1000):
        d, clas, hc1, _b, _w = _simular(n, 1.5, 0.5, R if n < 100 else 3000, 133)
        c = _mc.t_critico(n - 2)
        r[n] = (float(np.mean(np.abs(d) > c * np.sqrt(clas))), float(np.mean(np.abs(d) > c * np.sqrt(hc1))))
    return abs(r[1000][1] - 0.05) < 4 * _mc.ee_prop(0.05, 3000) + 0.005 and r[1000][0] > 0.15 and r[30][1] > r[1000][1], \
        f"n = 30: clásico {r[30][0]:.3f}, robusto {r[30][1]:.3f}; n = 1000: clásico {r[1000][0]:.3f}, robusto {r[1000][1]:.3f}"


def _v_forma():
    """Varianza simétrica en x (m = 1): h no se correlaciona con x: Breusch-Pagan pierde más de la mitad de los casos y White ninguno."""
    _d, _c, _h, b1, w1 = _simular(150, 0.8, 1.0, 6000, 134)
    _d, _c, _h, b0, w0 = _simular(150, 0.8, 0.0, 6000, 134)
    v = [float(np.mean(q > _mc.chi2_critico(g))) for q, g in ((b0, 1), (w0, 2), (b1, 1), (w1, 2))]
    return v[2] < 0.5 and v[3] > 0.95 and min(v[:2]) > 0.95, f"m = 0: BP {v[0]:.2f}, White {v[1]:.2f}; m = 1: BP {v[2]:.2f}, White {v[3]:.2f}"


MODELO = Modelo(
    id="r12", nivel=4, nombre="Heterocedasticidad: errores clásicos, errores robustos y contrastes",
    xlabel="Regresor ($x$)", ylabel="Residuos ($\\hat u$)",
    parametros=[
        Parametro("n", _P0["n"], 20, 200, 10, "Tamaño de la muestra n", grupo="muestra", unidad="observaciones",
                  definicion="observaciones de cada muestra simulada"),
        Parametro("gamma", _P0["gamma"], 0, 1.5, 0.1, "Intensidad de la heterocedasticidad γ", grupo="varianza del error",
                  unidad="—", definicion="cuánto cambia el logaritmo de la varianza con z; 0 es homocedasticidad"),
        Parametro("m", _P0["m"], 0, 1, 0.1, "Forma de la varianza m", grupo="varianza del error", unidad="—",
                  definicion="0: la varianza crece con x; 1: es mayor en los dos extremos; entre ambos, una mezcla"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si el ruido no es igual para todos, ¿qué parte de mínimos cuadrados se rompe, y se puede arreglar sin "
                 "saber qué forma tiene la varianza?",
        contexto="En un corte transversal la varianza a menudo no es constante: el gasto en ciertos bienes varía más entre "
                 "las familias de ingreso alto que entre las de ingreso bajo. White (1980) mostró que se puede estimar la "
                 "varianza correcta de MCO sin modelar la heterocedasticidad.",
        autores="Eicker (1967); Huber (1967); White (1980); Breusch y Pagan (1979); Koenker (1981).",
        supuestos=["Modelo lineal correcto y E(u|x) = 0: MCO insesgado.",
                   "Errores independientes y normales con varianza h_i.",
                   "Diseño fijo: cuantiles normales tipificados."],
        variables=[("b_1", "estimador de MCO"), ("h_i", "varianza del error i — exógena"),
                   ("HC1", "varianza robusta con corrección n/(n−2)"), ("LM", "n·R² de la regresión auxiliar de e²")],
        ecuaciones=[
            Ecuacion("\\mathrm{Var}(b_1) = \\frac{\\sum (x_i - \\bar x)^2\\sigma_i^2}{SST_x^2}", "varianza verdadera",
                     "solo si σ_i² es constante se reduce a σ²/SST",
                     Fuente(1208, "245", 269, "we can use the same arguments from Chapter 2 to show"), "(8.2)", relacion="literal",
                     notacion="β̂₁ → b₁"),
            Ecuacion("\\frac{\\sum (x_i - \\bar x)^2\\hat u_i^2}{SST_x^2}", "estimador de White",
                     "cada û² es un mal estimador de σ_i², pero el promedio ponderado es bueno",
                     Fuente(1208, "245", 269, "which is easily computed from the data after the OLS regression"), "(8.3)", relacion="literal",
                     notacion="û → e; HC1 lo multiplica por n/(n − 2), la corrección de la p. 246"),
            Ecuacion("\\hat u^2 = \\delta_0 + \\delta_1x_1 + \\delta_2x_2 + \\ldots + \\delta_kx_k + error", "regresión auxiliar",
                     "en Breusch-Pagan, los regresores; White añade sus cuadrados y productos (8.19)",
                     Fuente(1208, "251", 275, "and compute the F or LM statistics for the joint significance of"), "(8.14)", relacion="literal"),
            Ecuacion("LM = n \\cdot R^2_{\\hat u^2}", "estadístico LM",
                     "bajo homocedasticidad sigue una χ² con tantos grados como regresores auxiliares",
                     Fuente(1208, "251", 275, "The LM statistic for heteroskedasticity is just the sample size times the R-squared"), "(8.16)", relacion="literal"),
        ],
        derivacion=["b_1 - \\beta_1 = \\frac{\\sum (x_i-\\bar x)u_i}{SST_x}",
                    "\\mathrm{Var}(b_1) = \\frac{\\sum (x_i-\\bar x)^2\\sigma_i^2}{SST_x^2}",
                    "E(s^2) \\approx \\bar\\sigma^2 \\;\\Rightarrow\\; \\mathrm{clásica} \\approx \\frac{\\bar\\sigma^2}{SST_x}",
                    "\\mathrm{razón} = \\frac{\\sum (x_i-\\bar x)^2\\sigma_i^2}{\\bar\\sigma^2 SST_x} = 1 + \\frac{\\mathrm{Cov}((x-\\bar x)^2, \\sigma^2)}{\\bar\\sigma^2\\,\\mathrm{Var}(x)}",
                    "e_i^2 = \\sigma_i^2 + \\mathrm{ruido} \\;\\Rightarrow\\; \\frac{1}{n}\\sum (x_i-\\bar x)^2e_i^2 \\to_p \\frac{1}{n}\\sum (x_i-\\bar x)^2\\sigma_i^2"],
        intuicion="El error estándar clásico supone que todas las observaciones pesan igual en la incertidumbre. Si las "
                  "ruidosas son justo las que más pesan en la pendiente (los x extremos), subestima el error y se rechaza "
                  "de más. Solo importa la relación entre la varianza y (x − x̄)²: con m = 0 y diseño simétrico la "
                  "varianza crece con x y el clásico yerra menos.",
        equilibrio="Con γ = 0 el t clásico es exacto. Con γ > 0 el tamaño del robusto tiende a 5 % al crecer n; el del "
                   "clásico, a otro número.",
        limitaciones=["Los errores robustos no mejoran a MCO: hay estimadores más precisos si se conoce h (r13).",
                      "Con pocas observaciones HC1 subestima algo; la justificación del error robusto es de muestras grandes.",
                      "Rechazar homocedasticidad puede delatar una forma funcional equivocada (r08).",
                      "BP supone la varianza función lineal de x; White añade los cuadrados. Si la varianza depende solo de "
                      "x², los rechazos que le quedan a BP vienen de que e² es más variable en los extremos.",
                      "Calibración ilustrativa."],
        evolucion="Rompe el supuesto de r03 y r05. MCG y MCG factible (r13) usan la varianza para estimar mejor; con "
                  "errores correlacionados en el tiempo, la misma idea es HAC (r14).",
        fuentes=[Fuente(1208, "245", 269, "the variance formula derived under homoskedasticity is no longer valid when heteroskedasticity is present",
                        "ecuaciones (8.2) y (8.3): varianza verdadera y robusta"),
                 Fuente(1208, "251", 275, "The LM statistic for heteroskedasticity is just the sample size times the R-squared",
                        "contraste de Breusch-Pagan (8.16)"),
                 Fuente(955, "272", 314, "the conventional standard errors may be quite far from the appropriate values",
                        "cuándo el error clásico engaña y cuándo no"),
                 Fuente(955, "268", 310, "greater discretion allowed by higher incomes",
                        "el gasto varía más entre las familias de ingreso alto"),
                 Fuente(955, "275", 317, "in the regression of ei2 on a constant and all unique variables contained in",
                        "contraste general de White")],
        graficos=[
            FuenteGrafica("reproduce", Fuente(1785, "132", 158, "although their mean value is roughly constant, their variance is increasing systematically with"), "Figure 4.2",
                          "x₂ en el horizontal, residuos û en el vertical",
                          "la nube de residuos de MCO frente al regresor, con la muestra simulada; se añade ±σ_i, la "
                          "desviación verdadera de (8.2). Con m = 1 es el patrón cuadrático de las figuras 11.8 d y e de "
                          "Gujarati y Porter"),
        ],
    ),
    escenarios=[
        Escenario("homocedastico", "varianza constante (γ = 0)", {"gamma": 0.0},
                  "La nube tiene el mismo ancho en todas partes; el t clásico es exacto y el robusto, justificado "
                  "solo en muestras grandes, queda cerca.",
                  cadena=["γ = 0", "σ_i² = σ²", "t clásico exacto", "robusto casi igual", "contrastes rechazan cerca del 5 %"],
                  fuente=Fuente(1208, "247", 271, "The robust standard errors and robust t statistics are justified only as the sample size")),
        Escenario("extremos_ruidosos", "la varianza depende del cuadrado de x (m = 1)", {"m": 1.0},
                  "El error clásico se queda muy corto (55 % de la desviación verdadera) y el t rechaza de más (28 %). "
                  "Breusch-Pagan, que busca una tendencia lineal, deja pasar la mayoría de los casos (rechaza el 37 %); "
                  "White, que incluye el cuadrado, casi ninguno (97 %).",
                  cadena=["varianza alta donde (x − x̄)² es alta", "EE clásico ↓", "tamaño ≫ 5 %", "BP mira x: menos potencia", "White mira x²"],
                  fuente=Fuente(1208, "253", 277, "the former includes the squares and cross products of the independent variables")),
        Escenario("mas_fuerte", "heterocedasticidad más fuerte (γ = 1,5)", {"gamma": 1.5},
                  "La varianza ya no es un detalle: cuanto más ligada está a los valores de x, más se aparta el "
                  "error clásico del verdadero y más falsas alarmas da el t.",
                  cadena=["↑γ", "σ_i² más ligada a x", "EE clásico más lejos del verdadero", "↑tamaño del t clásico", "el robusto resiste"],
                  fuente=Fuente(955, "272", 314, "the conventional standard errors may be quite far from the appropriate values")),
        Escenario("pocos_datos", "n baja a 20", {"n": 20.0},
                  "El t robusto rechaza algo de más: su distribución no está tan cerca de la t con muestras "
                  "pequeñas.",
                  cadena=["↓n", "HC1 subestima algo", "t robusto con colas", "tamaño > 5 %"],
                  fuente=Fuente(1208, "247", 271, "the robust t statistics can have distributions that are not very close to the")),
    ],
    verificaciones=[
        Verificacion("cifras publicadas de los contrastes LM (Wooldridge)", _v_publicado),
        Verificacion("varianza verdadera y esperanza de las estimadas", _v_exactas),
        Verificacion("homocedasticidad: tamaños correctos", _v_homocedastica),
        Verificacion("el robusto converge al 5 % y el clásico no", _v_convergencia),
        Verificacion("potencia según la forma de la varianza", _v_forma),
    ],
)

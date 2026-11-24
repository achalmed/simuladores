"""simuladores/econometria/modelos/nivel_08/r23_panel_hausman.py — panel: agrupado, entre, intra, aleatorios y Hausman (sección VIII).

Modelo de componentes del error de Croissant y Millo (2.1 a 2.4), con el efecto individual de Mundlak (4.2.1):
  y_nt = α + β·x_nt + ψ_n + ν_nt,   ψ_n = π·x̄_n + η_n
La variación de x es en parte entre individuos y en parte dentro de cada uno. El intra usa la segunda; el entre, la
primera; MCO y efectos aleatorios (MCG) son promedios ponderados de los dos:
  β_MCG = [x′Wx·β_w + φ²·x′Bx·β_b]/[x′Wx + φ²·x′Bx],   φ = σ_ν/σ_ι,   σ_ι² = σ_ν² + T·σ_η²   (MCO: φ = 1)
Hausman compara β_w con β_MCG: si π ≠ 0, solo el intra es consistente. Aquí el diseño de x reparte su varianza de forma exacta.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_ALFA, _VISTOS = 1.0, 8


@lru_cache(maxsize=32)
def _diseno(N, T, rx, semilla=_mc.SEMILLA + 23):
    """x (N×T) con media 0, varianza 1 y proporción rx exacta de su varianza entre individuos."""
    rng = np.random.default_rng(semilla)
    a = rng.standard_normal(N)
    a = (a - a.mean()) / a.std()
    w = rng.standard_normal((N, T))
    w = w - w.mean(axis=1, keepdims=True)
    w = w / np.sqrt(np.mean(w ** 2))
    return math.sqrt(rx) * a[:, None] + math.sqrt(1 - rx) * w


def _estimadores(x, y):
    """dict: intra, entre, MCO, MCG (Swamy-Arora), φ², varianzas y Hausman, de un panel completo."""
    N, T = x.shape
    xm, ym = x.mean(axis=1, keepdims=True), y.mean(axis=1, keepdims=True)
    xw, yw, xb, yb = x - xm, y - ym, xm - x.mean(), ym - y.mean()
    Sw, Sb = float(np.sum(xw ** 2)), T * float(np.sum(xb ** 2))
    bw, bb = float(np.sum(xw * yw)) / Sw, T * float(np.sum(xb * yb)) / Sb
    s2v = float(np.sum((yw - bw * xw) ** 2)) / (N * (T - 1) - 1)
    s2i = T * float(np.sum((yb - bb * xb) ** 2)) / (N - 2)
    fi2 = min(1.0, s2v / s2i)
    mcg, mco = (Sw * bw + fi2 * Sb * bb) / (Sw + fi2 * Sb), (Sw * bw + Sb * bb) / (Sw + Sb)
    Vw, Vg = s2v / Sw, s2v / (Sw + fi2 * Sb)
    h = (bw - mcg) ** 2 / (Vw - Vg)
    return {"intra": bw, "entre": bb, "mco": mco, "mcg": mcg, "fi2": fi2, "Vw": Vw, "Vg": Vg, "H": h, "Sw": Sw, "Sb": Sb, "s2v": s2v, "s2i": s2i}


def _panel(p, semilla=_mc.SEMILLA + 230):
    N, T = int(round(p["N"])), int(round(p["T"]))
    x = _diseno(N, T, float(p["rx"]))
    rng = np.random.default_rng(semilla)
    y = (_ALFA + p["beta"] * x + p["pi"] * x.mean(axis=1, keepdims=True) + p["s_eta"] * rng.standard_normal((N, 1))
         + p["s_nu"] * rng.standard_normal((N, T)))
    return x, y


def _teoria(p):
    """(β intra, entre, MCO, MCG, φ²) poblacionales, y las sumas Sw, Sb del diseño."""
    N, T, rx = int(round(p["N"])), int(round(p["T"])), p["rx"]
    fi2 = p["s_nu"] ** 2 / (p["s_nu"] ** 2 + T * p["s_eta"] ** 2)
    Sw, Sb = N * T * (1 - rx), N * T * rx
    bw, bb = p["beta"], p["beta"] + p["pi"]
    return bw, bb, (Sw * bw + Sb * bb) / (Sw + Sb), (Sw * bw + fi2 * Sb * bb) / (Sw + fi2 * Sb), fi2, Sw, Sb


@lru_cache(maxsize=128)
def _rechazo(N, T, rx, pi, s_nu, s_eta, R=20000, semilla=_mc.SEMILLA + 231):
    """Frecuencia de rechazo de Hausman al 5 %: con x fija y errores normales, los estimadores y sus varianzas son
    independientes y de distribución conocida (normal y ji cuadrado), así que se simulan directamente."""
    rng = np.random.default_rng(semilla)
    Sw, Sb, s2i = N * T * (1 - rx), N * T * rx, s_nu ** 2 + T * s_eta ** 2
    d = -pi + s_nu / math.sqrt(Sw) * rng.standard_normal(R) - math.sqrt(s2i / Sb) * rng.standard_normal(R)
    g1, g2 = N * (T - 1) - 1, N - 2
    s2v, s2 = s_nu ** 2 * rng.chisquare(g1, R) / g1, s2i * rng.chisquare(g2, R) / g2
    s2 = np.maximum(s2, s2v)
    return float(np.mean(d ** 2 / (s2v / Sw + s2 / Sb) > _mc.chi2_critico(1)))


def _resultados(p):
    e, t = _estimadores(*_panel(p)), _teoria(p)
    return {"intra (efectos fijos)": e["intra"], "entre": e["entre"], "MCO agrupado": e["mco"], "efectos aleatorios (MCG)": e["mcg"],
            "θ: parte de la media individual que quita el MCG": 1 - math.sqrt(e["fi2"]),
            "estadístico de Hausman": e["H"], "valor-p de Hausman": 1 - _mc.cdf_chi2(e["H"], 1),
            "Hausman rechaza (% de las muestras)": 100 * _rechazo(int(round(p["N"])), int(round(p["T"])), p["rx"], p["pi"], p["s_nu"], p["s_eta"]),
            "límite del MCG según la fórmula": t[3]}


def _curvas(p):
    x, y = _panel(p)
    e = _estimadores(x, y)
    orden = np.argsort(x.mean(axis=1))
    vistos = orden[np.linspace(0, len(orden) - 1, _VISTOS).astype(int)]
    xx, yy = x[vistos], y[vistos]
    r = np.array([xx.min() - 0.1, xx.max() + 0.1])
    c, m = float(y.mean()), float(x.mean())
    return {"lineas": {"entre": (r, c + e["entre"] * (r - m), config.ROJO), "MCO agrupado": (r, c + e["mco"] * (r - m), config.DORADO),
                       "efectos aleatorios": (r, c + e["mcg"] * (r - m), config.VERDE), "intra": (r, c + e["intra"] * (r - m), config.AZUL2)},
            "puntos": [(float(a), float(b), "") for a, b in zip(xx.ravel(), yy.ravel())],
            "anotacion": (f"intra {e['intra']:.2f}; aleatorios {e['mcg']:.2f}; MCO {e['mco']:.2f}; entre {e['entre']:.2f}\n"
                          f"$\\theta$ = {1 - math.sqrt(e['fi2']):.2f}\n"
                          f"Hausman = {e['H']:.1f} (crítico {_mc.chi2_critico(1):.2f})")}


def _ecuaciones_calibradas(p):
    t = _teoria(p)
    T = int(round(p["T"]))
    return [f"y_{{nt}} = {_ALFA:.0f} + {p['beta']:.2f}\\,x_{{nt}} + \\psi_n + \\nu_{{nt}}, \\quad \\psi_n = {p['pi']:.2f}\\,\\bar x_n + \\eta_n",
            f"\\phi^2 = \\frac{{{p['s_nu'] ** 2:.3f}}}{{{p['s_nu'] ** 2:.3f} + {T} \\times {p['s_eta'] ** 2:.3f}}} = {t[4]:.3f}, \\quad \\theta = {1 - math.sqrt(t[4]):.3f}",
            f"\\beta_{{MCO}} = {1 - p['rx']:.2f} \\times {t[0]:.2f} + {p['rx']:.2f} \\times {t[1]:.2f} = {t[2]:.3f}",
            f"\\beta_{{MCG}} = {t[5] / (t[5] + t[4] * t[6]):.3f} \\times {t[0]:.2f} + {t[4] * t[6] / (t[5] + t[4] * t[6]):.3f} \\times {t[1]:.2f} = {t[3]:.3f}"]


_P0 = {"pi": 0.35, "beta": 0.5, "rx": 0.85, "s_nu": 0.574, "s_eta": 0.464, "T": 11.0, "N": 50.0}


def _v_publicados():
    """MCO y MCG como promedio ponderado, con las cifras de tres paneles de Croissant y Millo.

    (parte entre de x, θ o ponderación del MCG, intra, entre, MCO y MCG publicados)."""
    peor_o, peor_g, det = 0.0, 0.0, []
    for nom, rb, th, w, b, o, g in (("comercio", 0.982480, 0.942, 0.90236, 0.04871, 0.06366, 0.76816),
                                    ("bancos", 0.84730, 0.651, 0.5064, 0.8531, 0.8007, 0.6471),
                                    ("eléctricas", 0.8234, 0.0808, 2.6325, 0.8689, 1.1804, 1.2260)):
        f2 = (1 - th) ** 2
        ols, gls = (1 - rb) * w + rb * b, ((1 - rb) * w + f2 * rb * b) / ((1 - rb) + f2 * rb)
        peor_o, peor_g = max(peor_o, abs(ols - o)), max(peor_g, abs(gls - g))
        det.append(f"{nom} {ols:.4f}/{o:.4f} y {gls:.4f}/{g:.4f}")
    return peor_o < 1e-3 and peor_g < 3e-3, "MCO y MCG, fórmula/publicado: " + "; ".join(det)


def _v_matrices():
    """Los estimadores por sumas, contra MCO con variables ficticias, MCG con Ω⁻¹ completa y Hausman en sus dos formas."""
    p = dict(_P0, N=12.0, T=5.0)
    x, y = _panel(p)
    e = _estimadores(x, y)
    N, T = x.shape
    X, Y = x.ravel(), y.ravel()
    D = np.kron(np.eye(N), np.ones((T, 1)))
    lsdv = np.linalg.lstsq(np.column_stack([X, D]), Y, rcond=None)[0][0]
    s2e = (e["s2v"] / e["fi2"] - e["s2v"]) / T
    Om = np.kron(np.eye(N), e["s2v"] * np.eye(T) + s2e * np.ones((T, T)))
    Z = np.column_stack([np.ones(N * T), X])
    Oi = np.linalg.inv(Om)
    g = np.linalg.solve(Z.T @ Oi @ Z, Z.T @ Oi @ Y)[1]
    h2 = (e["intra"] - e["entre"]) ** 2 / (e["Vw"] + e["s2v"] / e["fi2"] / e["Sb"])
    return abs(lsdv - e["intra"]) < 1e-10 and abs(g - e["mcg"]) < 1e-9 and abs(h2 - e["H"]) < 1e-8 * max(1, e["H"]), \
        f"intra {e['intra']:.5f} = ficticias {lsdv:.5f}; MCG {e['mcg']:.5f} = Ω⁻¹ {g:.5f}; Hausman {e['H']:.4f} = {h2:.4f}"


def _v_tamano():
    """Hausman rechaza ≈ 5 % con π = 0 (n finito) y casi siempre con π = 0,35; media de los estimadores = fórmula."""
    a, b = _rechazo(50, 11, 0.85, 0.0, 0.574, 0.464), _rechazo(50, 11, 0.85, 0.35, 0.574, 0.464)
    R = [_estimadores(*_panel(_P0, s)) for s in range(200)]
    t = _teoria(_P0)
    z = max(abs(np.mean([r[k] for r in R]) - t[i]) / (np.std([r[k] for r in R]) / math.sqrt(200)) for i, k in enumerate(("intra", "entre", "mco")))
    pot = float(np.mean([r["H"] > _mc.chi2_critico(1) for r in R]))
    return abs(a - 0.05) < 0.015 and z < 4 and abs(pot - b) < 4 * _mc.ee_prop(max(0.05, min(0.95, b)), 200), \
        f"tamaño {a:.4f}; potencia {b:.3f} (200 paneles completos: {pot:.3f}); mayor |z| de las medias {z:.2f}"


def _v_limites():
    """φ → 0: el MCG es el intra; φ → 1: el MCG es MCO."""
    a, b = _teoria(dict(_P0, s_eta=1e4)), _teoria(dict(_P0, s_eta=0.0))
    return abs(a[3] - a[0]) < 1e-6 and abs(b[3] - b[2]) < 1e-12, f"ση enorme: {a[3]:.4f} = {a[0]:.4f}; ση = 0: {b[3]:.4f} = {b[2]:.4f}"


def _v_eficiencia():
    """Con π = 0, la varianza del MCG es menor que la del intra y la del entre (1 − φ conocido)."""
    _w, _b, _o, _g, f2, Sw, Sb = _teoria(_P0)
    s2 = _P0["s_nu"] ** 2
    Vw, Vb, Vg = s2 / Sw, s2 / (f2 * Sb), s2 / (Sw + f2 * Sb)
    R = [_estimadores(*_panel(dict(_P0, pi=0.0), s + 1000)) for s in range(300)]
    v = [np.var([r[k] for r in R]) for k in ("intra", "entre", "mcg")]
    return Vg < min(Vw, Vb) and all(abs(a / b - 1) < 4 * math.sqrt(2 / 300) for a, b in zip(v, (Vw, Vb, Vg))), \
        f"desviaciones: intra {math.sqrt(Vw):.4f}, entre {math.sqrt(Vb):.4f}, MCG {math.sqrt(Vg):.4f} (simuladas {', '.join(f'{math.sqrt(k):.4f}' for k in v)})"


_F21 = Fuente(2083, "43", 64, "Imports in terms of the national product for the ForeignTrade data", "la figura de los cuatro estimadores")

MODELO = Modelo(
    id="r23", nivel=8, nombre="Datos de panel: dentro, entre y el contraste de Hausman",
    xlabel="Variable explicativa (x)", ylabel="Variable explicada (y)",
    parametros=[
        Parametro("pi", _P0["pi"], -1, 1, 0.05, "Relación del efecto individual con x, π", grupo="efecto individual", unidad="u. de y",
                  definicion="cuánto sube el efecto propio de cada individuo con su x promedio; con 0 los efectos no se relacionan con x"),
        Parametro("s_eta", _P0["s_eta"], 0.0, 1.5, 0.002, "Desviación del efecto individual σ_η", grupo="efecto individual", unidad="u. de y",
                  definicion="dispersión de la parte del efecto propio que no depende de x"),
        Parametro("s_nu", _P0["s_nu"], 0.2, 1.5, 0.002, "Desviación del error σ_ν", grupo="proceso generador", unidad="u. de y",
                  definicion="dispersión de lo que cambia en cada periodo"),
        Parametro("rx", _P0["rx"], 0.1, 0.98, 0.01, "Parte de la varianza de x entre individuos", grupo="muestra", unidad="proporción",
                  definicion="el resto varía dentro de cada individuo a lo largo del tiempo"),
        Parametro("T", _P0["T"], 2, 35, 1, "Periodos T", grupo="muestra", unidad="periodos", definicion="observaciones de cada individuo"),
        Parametro("N", _P0["N"], 20, 150, 5, "Individuos N", grupo="muestra", unidad="individuos", definicion="individuos del panel"),
        Parametro("beta", _P0["beta"], -1, 1.5, 0.1, "Efecto β", grupo="proceso generador", unidad="u. de y",
                  definicion="cuánto cambia y cuando x cambia en el mismo individuo: lo que se quiere estimar"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si los individuos difieren en algo que no se observa, ¿conviene comparar entre ellos, mirar a cada uno en el tiempo o "
                 "mezclar las dos cosas, y cómo se decide?",
        contexto="Un panel sigue a los mismos individuos varios periodos. Eso permite quitar lo que cada uno tiene de propio y fijo. "
                 "Mundlak (1978) mostró que todo depende de si ese efecto se relaciona con los regresores y Hausman (1978) dio el contraste.",
        autores="Mundlak (1978); Hausman (1978); Swamy y Arora (1972); exposición de Croissant y Millo.",
        supuestos=["Panel completo: cada individuo tiene T periodos.", "El error de cada periodo no se relaciona con x.",
                   "El efecto individual depende de x solo a través de su media (Mundlak).", "Errores normales y homocedásticos."],
        variables=[("\\hat\\beta_w, \\hat\\beta_b, \\hat\\beta_{MCO}, \\hat\\beta_{MCG}", "intra, entre, agrupado y efectos aleatorios — endógenos"),
                   ("\\pi, \\sigma_\\eta, \\sigma_\\nu", "cómo es lo no observado — exógenos"), ("N, T, r_x", "el diseño de la muestra — exógenos")],
        ecuaciones=[
            Ecuacion("y_{nt} = x_{nt}\\beta + \\psi_n + \\nu_{nt}, \\quad \\psi_n = \\bar x_n\\pi + \\eta_n", "modelo con efecto individual",
                     "cada individuo tiene un nivel propio que puede ir con su x promedio",
                     Fuente(2083, "89", 110, "In order to clarify the relationship between the two estimators"), "s. n.", relacion="literal"),
            Ecuacion("\\hat\\beta_{MCO} = \\frac{x'Wx\\,\\hat\\beta_w + x'\\bar Bx\\,\\hat\\beta_b}{x'Wx + x'\\bar Bx}", "MCO es un promedio",
                     "pondera el intra y el entre por la parte de la varianza de x de cada tipo",
                     Fuente(2083, "39", 60, "estimator, the weights are very intuitive because they are just the shares of the"), "s. n.", relacion="literal",
                     notacion="ols → MCO; un solo regresor"),
            Ecuacion("\\hat\\beta_{MCG} = \\frac{x'Wx\\,\\hat\\beta_w + \\phi^2 x'\\bar Bx\\,\\hat\\beta_b}{x'Wx + \\phi^2 x'\\bar Bx}", "efectos aleatorios",
                     "pesa menos la comparación entre individuos, que es más ruidosa",
                     Fuente(2083, "39", 60, "can then be expressed as a weighted average of the within and"), "s. n.", relacion="literal",
                     notacion="gls → MCG; un solo regresor"),
            Ecuacion("\\theta = 1 - \\phi = 1 - \\frac{\\sigma_\\nu}{\\sqrt{T\\sigma_\\eta^2 + \\sigma_\\nu^2}}", "cuánto se quita de la media",
                     "entre 0 (agrupado) y 1 (intra)",
                     Fuente(2083, "35", 56, "As will be explained in detail below, the importance of the individual eﬀects"), "s. n.", relacion="literal"),
            Ecuacion("H = \\frac{\\hat q^2}{V(\\hat q)}, \\quad \\hat q = \\hat\\beta_w - \\hat\\beta_{MCG}, \\quad V(\\hat q) = V(\\hat\\beta_w) - V(\\hat\\beta_{MCG})",
                     "contraste de Hausman", "si los efectos no van con x, los dos estiman lo mismo y la diferencia es solo azar",
                     Fuente(2083, "90", 111, "The most common version of this test is based on comparing the within and the"), "s. n.", relacion="literal",
                     notacion="q̂′V(q̂)⁻¹q̂ con un solo regresor"),
        ],
        derivacion=["\\bar y_n = \\alpha + (\\beta + \\pi)\\,\\bar x_n + \\eta_n + \\bar\\nu_n \\Rightarrow E(\\hat\\beta_b) = \\beta + \\pi",
                    "y_{nt} - \\bar y_n = \\beta\\,(x_{nt} - \\bar x_n) + \\nu_{nt} - \\bar\\nu_n \\Rightarrow E(\\hat\\beta_w) = \\beta",
                    "\\mathrm{plim}\\,\\hat\\beta_{MCO} = \\beta + r_x\\,\\pi, \\quad r_x = \\frac{x'\\bar Bx}{x'Wx + x'\\bar Bx}",
                    "\\mathrm{plim}\\,\\hat\\beta_{MCG} = \\beta + \\frac{\\phi^2 r_x}{1 - r_x + \\phi^2 r_x}\\,\\pi",
                    "\\hat\\pi = \\hat\\beta_b - \\hat\\beta_w, \\quad V(\\hat\\pi) = V(\\hat\\beta_w) + V(\\hat\\beta_b)"],
        intuicion="Dentro de cada nube de puntos (un individuo) la pendiente es β. Entre nubes, la pendiente mezcla β con lo que los "
                  "individuos de x alta tienen de distinto. El intra solo mira dentro; el entre, solo fuera; MCO y efectos aleatorios están "
                  "en medio, y el segundo se acerca al intra cuando el efecto individual es grande o hay muchos periodos.",
        equilibrio="MCO y MCG quedan siempre entre el intra y el entre. Si π = 0 los cuatro estiman lo mismo y el MCG es el más preciso.",
        limitaciones=["El intra no puede estimar el efecto de lo que no cambia en el tiempo.",
                      "Un efecto que cambia con el tiempo, o una x que responde a errores pasados, lo sesga también (r25).",
                      "Hausman no rechazar no prueba que π = 0: con poca variación interna tiene poca potencia.",
                      "Cuando la varianza estimada del efecto individual sale negativa, se toma cero (θ = 0).",
                      "Calibrado con el panel de bancos turcos de la obra (varianzas, T y pendientes, redondeadas); N y la constante son ilustrativas."],
        evolucion="Es la variable omitida (r06) resuelta con datos repetidos. Los errores de un mismo individuo se relacionan: errores "
                  "agrupados (r24). Con la dependiente rezagada, r25; con dos grupos y dos periodos, r35.",
        fuentes=[_F21, Fuente(2083, "41", 62, "the random eﬀects estimator is more eﬃcient that the ﬁxed eﬀects", "cuándo usar cada uno"),
                 Fuente(2083, "44", 65, "indicates that the individual eﬀects are positively correlated with", "panel de bancos: los cuatro estimadores publicados")],
        graficos=[FuenteGrafica("reproduce", _F21, "Figure 2.1", "el regresor en el horizontal y la dependiente en el vertical",
                                "los puntos de unos pocos individuos y las cuatro rectas: entre, MCO, efectos aleatorios e intra; aquí con un panel "
                                "simulado calibrado con la figura 2.2 (bancos), y en el escenario de comercio, con la 2.1")],
    ),
    escenarios=[
        Escenario("sin_relacion", "los efectos individuales no se relacionan con x (π = 0)", {"pi": 0.0},
                  "Las cuatro rectas casi coinciden y Hausman rechaza solo un 5 % de las veces: efectos aleatorios es consistente y más preciso que el intra.",
                  cadena=["π = 0", "entre e intra estiman β", "los cuatro coinciden", "Hausman no rechaza"],
                  fuente=Fuente(2083, "47", 68, "the 4 estimators are rather close to")),
        Escenario("comercio", "efectos enormes y en contra de x (π = −0,85; parte entre 0,98; σ_η = 1,038; σ_ν = 0,294; T = 24; β = 0,9)",
                  {"pi": -0.85, "rx": 0.98, "s_eta": 1.038, "s_nu": 0.294, "T": 24.0, "beta": 0.9},
                  "Como en el panel de comercio de la obra: casi toda la variación de x es entre países, y los de mayor producto tienen efectos menores. MCO y entre dan "
                  "una pendiente casi nula; efectos aleatorios quita el 94 % de la media (95 % en esta muestra) y se parece al intra.",
                  cadena=["π < 0", "↓ pendiente entre", "MCO pesa 98 % en el entre", "θ ≈ 0,94", "MCG cerca del intra"],
                  fuente=Fuente(2083, "44", 65, "the estimators that do not control for the individual eﬀects are biased")),
        Escenario("efecto_pequeno", "casi no hay efecto individual aparte de x (σ_η = 0,03)", {"s_eta": 0.03},
                  "φ se acerca a 1: efectos aleatorios deja de quitar la media y se convierte en MCO, con todo su sesgo.",
                  cadena=["↓σ_η", "φ → 1", "θ → 0", "MCG → MCO"],
                  fuente=Fuente(2083, "40", 61, "to the ols estimator")),
        Escenario("muchos_periodos", "el panel dura 35 periodos", {"T": 35.0},
                  "Con T grande, Tσ_η² domina a σ_ν² y φ se achica: el MCG quita casi toda la media individual y queda cerca del intra.",
                  cadena=["↑T", "↑σ_ι", "↓φ", "MCG → intra"],
                  fuente=Fuente(2083, "42", 63, "This is mainly due to the fact that T is large (35 years)")),
    ],
    verificaciones=[
        Verificacion("MCO y MCG publicados de tres paneles", _v_publicados),
        Verificacion("por sumas = ficticias = Ω⁻¹ completa", _v_matrices),
        Verificacion("tamaño y potencia de Hausman; medias", _v_tamano),
        Verificacion("límites φ → 0 y φ → 1", _v_limites),
        Verificacion("eficiencia del MCG cuando π = 0", _v_eficiencia),
    ],
)

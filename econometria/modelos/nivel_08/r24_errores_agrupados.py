"""simuladores/econometria/modelos/nivel_08/r24_errores_agrupados.py — errores agrupados por clúster (sección VIII).

Modelo con componente de grupo de Cameron y Trivedi (24.24 a 24.36): y_jc = β₁ + β₂x_jc + α_c + ε_jc, C grupos de M
observaciones. Dentro del grupo los errores se correlacionan ρ = σ_α²/(σ_α² + σ_ε²) y los regresores, ρ_x. Entonces
  Var verdadera = τ · Var convencional,   τ = 1 + ρ_x·ρ·(M − 1)
La fórmula usual cree tener N = C·M datos independientes. La varianza robusta al agrupamiento (24.34) suma dentro de cada
grupo antes de elevar al cuadrado: corrige si hay muchos grupos. El diseño de x fija ρ_x de forma exacta.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
from modelos.nivel_08.r23_panel_hausman import _diseno
import config

_TOPE = 400


def _tau(rho, rx, M):
    return 1 + rx * rho * (M - 1)


@lru_cache(maxsize=32)
def _simular(C, M, rho, rx, R=1500, semilla=_mc.SEMILLA + 24):
    """(b̂₂ − β₂, ee convencional, ee robusto al agrupamiento) por réplica, con σ² = 1.

    Solo se sortea lo que entra en los estimadores: por grupo, α_c, Σε, Σwε (w = x − x̄_c) y lo que queda de Σε²."""
    rng = np.random.default_rng(semilla)
    x = _diseno(C, M, min(1.0, (1 + rx * (M - 1)) / M))
    xc, Swc = x.mean(axis=1), ((x - x.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    xc = xc - xc.mean()
    sa, se, N, S = math.sqrt(rho), math.sqrt(1 - rho), C * M, M * float(np.sum(xc ** 2)) + float(Swc.sum())
    al, E = sa * rng.standard_normal((R, C)), se * math.sqrt(M) * rng.standard_normal((R, C))
    Wn = se * rng.standard_normal((R, C))
    resto = se ** 2 * rng.chisquare(max(1, C * (M - 2)), R)
    Ub = M * al + E                                                          # suma de u en el grupo
    s = xc * Ub + np.sqrt(Swc) * Wn                                          # Σ x·u del grupo
    b = s.sum(axis=1) / S
    um = Ub.sum(axis=1) / N
    suma2 = (M * al ** 2 + 2 * al * E + E ** 2 / M + Wn ** 2).sum(axis=1) + resto
    conv = np.sqrt((suma2 - N * um ** 2 - b ** 2 * S) / (N - 2) / S)
    sr = s - um[:, None] * M * xc - b[:, None] * (M * xc ** 2 + Swc)
    dfc = (N - 1) / (N - 2) * C / (C - 1)
    return b, conv, np.sqrt(dfc * (sr ** 2).sum(axis=1)) / S


def _sim(p):
    C, M = int(round(p["C"])), int(round(p["M"]))
    return C, M, _simular(C, M, p["rho"], p["rx"])


def _resultados(p):
    C, M, (b, conv, rob) = _sim(p)
    t = _tau(p["rho"], p["rx"], M)
    return {"multiplicador de la varianza τ": t, "multiplicador del error estándar √τ": math.sqrt(t),
            "observaciones N": float(C * M), "observaciones independientes equivalentes N/τ": C * M / t,
            "desviación simulada / ee convencional": float(b.std() / conv.mean()), "desviación simulada / ee agrupado": float(b.std() / rob.mean()),
            "rechazo con el ee convencional (%)": 100 * float(np.mean(np.abs(b) > 1.96 * conv)),
            "rechazo con el ee agrupado (%)": 100 * float(np.mean(np.abs(b) > 1.96 * rob)),
            "rechazo con el ee agrupado y t de C − 2 (%)": 100 * float(np.mean(np.abs(b) > _mc.t_critico(C - 2) * rob))}


def _curvas(p):
    C, M, (b, conv, rob) = _sim(p)
    m = np.linspace(2, max(40, 1.15 * M), 160)
    lineas = {"regresor común al grupo ($\\rho_x = 1$)": (m, np.sqrt(_tau(p["rho"], 1.0, m)), config.AZUL2),
              "regresor individual ($\\rho_x = 0.10$)": (m, np.sqrt(_tau(p["rho"], 0.10, m)), config.VERDE),
              "sin agrupamiento": (m, np.ones_like(m), config.GRIS)}
    if abs(p["rx"] - 1) > 1e-9 and abs(p["rx"] - 0.1) > 1e-9:
        lineas[f"$\\rho_x = {p['rx']:.2f}$"] = (m, np.sqrt(_tau(p["rho"], p["rx"], m)), config.ROJO)
    v = math.sqrt(_tau(p["rho"], p["rx"], M))
    return {"lineas": lineas, "puntos": [(float(M), v, f"$\\sqrt{{\\tau}}$ = {v:.2f}")],
            "anotacion": (f"simulado: {b.std() / conv.mean():.2f} veces el convencional\n"
                          f"rechazo al 5 %: convencional {100 * np.mean(np.abs(b) > 1.96 * conv):.0f} %;"
                          f"  agrupado {100 * np.mean(np.abs(b) > 1.96 * rob):.0f} %\n"
                          f"{C} grupos de {M}: {C * M} datos valen por {C * M / v ** 2:.0f}")}


def _ecuaciones_calibradas(p):
    C, M = int(round(p["C"])), int(round(p["M"]))
    t = _tau(p["rho"], p["rx"], M)
    return [f"\\rho = \\frac{{\\sigma_\\alpha^2}}{{\\sigma_\\alpha^2 + \\sigma_\\varepsilon^2}} = {p['rho']:.3f}, \\quad \\rho_x = {p['rx']:.2f}",
            f"\\tau = 1 + {p['rx']:.2f} \\times {p['rho']:.3f} \\times ({M} - 1) = {t:.2f}, \\quad \\sqrt{{\\tau}} = {math.sqrt(t):.2f}",
            f"N/\\tau = {C * M}/{t:.2f} = {C * M / t:.0f}"]


_P0 = {"rho": 0.032, "rx": 1.0, "M": 387.0, "C": 49.0}


def _v_moulton():
    """Las cifras de Moulton que reproduce la obra: τ = 13,3; √τ = 3,7; 18 946/13,3 = 1 425; y 2,23 con ρ_x = 0,10."""
    t, t1 = _tau(0.032, 1.0, 387), _tau(0.032, 0.10, 387)
    return abs(t - 13.3) < 0.06 and abs(math.sqrt(t) - 3.7) < 0.06 and abs(18946 / 13.3 - 1425) < 1 and abs(t1 - 2.23) < 0.006, \
        f"τ = {t:.2f}; √τ = {math.sqrt(t):.2f}; 18 946/13,3 = {18946 / 13.3:.0f}; τ(0,10) = {t1:.3f}"


def _v_matriz():
    """τ contra la varianza (24.36) con matrices completas, en diseños con ρ_x exacta y tres valores."""
    peor = 0.0
    C, M, rho = 8, 6, 0.3
    for rx in (0.0, 0.4, 1.0):
        x = _diseno(C, M, min(1.0, (1 + rx * (M - 1)) / M))
        X = np.column_stack([np.ones(C * M), x.ravel()])
        Om = np.kron(np.eye(C), (1 - rho) * np.eye(M) + rho * np.ones((M, M)))
        B = np.linalg.inv(X.T @ X)
        V = B @ X.T @ Om @ X @ B
        peor = max(peor, abs(V[1, 1] / B[1, 1] - _tau(rho, rx, M)))
        xm = x - x.mean()
        icc = float(np.sum(xm.sum(axis=1) ** 2 - (xm ** 2).sum(axis=1)) / (M - 1) / np.sum(xm ** 2))
        peor = max(peor, abs(icc - rx))
    return peor < 1e-10, f"V₂₂ de (24.36) entre la convencional = 1 + ρ_x·ρ(M − 1), y ρ_x del diseño: error máximo {peor:.1e}"


def _v_resumen():
    """El sorteo por sumas de grupo, contra datos completos: media de ee convencional, agrupado y desviación de b."""
    C, M, rho, rx, R = 20, 10, 0.2, 0.5, 4000
    b, conv, rob = _simular(C, M, rho, rx, R, 3)
    rng = np.random.default_rng(4)
    x = _diseno(C, M, (1 + rx * (M - 1)) / M).ravel()
    u = (math.sqrt(rho) * np.repeat(rng.standard_normal((R, C)), M, axis=1) + math.sqrt(1 - rho) * rng.standard_normal((R, C * M)))
    S = float(x @ x)
    b2 = u @ x / S
    e = u - u.mean(axis=1, keepdims=True) - b2[:, None] * x
    c2 = np.sqrt((e ** 2).sum(axis=1) / (C * M - 2) / S)
    g = (e * x).reshape(R, C, M).sum(axis=2)
    r2 = np.sqrt((C * M - 1) / (C * M - 2) * C / (C - 1) * (g ** 2).sum(axis=1)) / S
    d = [b.std() / b2.std() - 1, conv.mean() / c2.mean() - 1, rob.mean() / r2.mean() - 1]
    return abs(d[0]) < 4 / math.sqrt(R) and abs(d[1]) < 0.02 and abs(d[2]) < 0.03, \
        "diferencias relativas: " + ", ".join(f"{100 * k:+.1f} %" for k in d) + " (desviación, convencional, agrupado)"


def _v_tamano():
    """Con muchos grupos, el agrupado da ≈ 5 %; el convencional, lo que predice τ; con 5 grupos, el agrupado rechaza de más."""
    b, conv, rob = _simular(100, 50, 0.1, 1.0, 4000, 5)
    a = [float(np.mean(np.abs(b) > 1.96 * s)) for s in (conv, rob)]
    pred = 2 * (1 - _mc.cdf_normal(1.96 / math.sqrt(_tau(0.1, 1.0, 50))))
    b5, _c, r5 = _simular(6, 50, 0.1, 1.0, 4000, 6)
    pocos = float(np.mean(np.abs(b5) > 1.96 * r5))
    return abs(a[0] - pred) < 0.03 and abs(a[1] - 0.05) < 0.025 and pocos > 0.12, \
        f"convencional {a[0]:.3f} (predicho {pred:.3f}); agrupado con 100 grupos {a[1]:.3f}; con 6 grupos {pocos:.3f}"


def _v_medias():
    """Wooldridge (20.66): con el regresor común al grupo, MCO agrupado es la regresión de las medias por grupo."""
    rng = np.random.default_rng(7)
    x, u = rng.standard_normal(12), rng.standard_normal((12, 30)) + rng.standard_normal((12, 1))
    y = 2 + 0.7 * x[:, None] + u
    X, Y = np.repeat(x, 30), y.ravel()
    b = [np.sum((v - v.mean()) * w) / np.sum((v - v.mean()) ** 2) for v, w in ((X, Y), (x, y.mean(axis=1)))]
    return abs(b[0] - b[1]) < 1e-12, f"{b[0]:.6f} = {b[1]:.6f}: solo hay C datos útiles"


_FT = Fuente(726, "836", 860, "underestimates the true variance matrix of the OLS estimator, assuming positive", "el multiplicador τ")

MODELO = Modelo(
    id="r24", nivel=8, nombre="Errores agrupados: cuántos datos hay de verdad",
    xlabel="Observaciones por grupo ($M$)", ylabel="Error estándar verdadero / convencional",
    parametros=[
        Parametro("rho", _P0["rho"], 0.0, 0.5, 0.001, "Correlación de los errores en el grupo ρ", grupo="dependencia", unidad="—",
                  definicion="correlación entre los errores de dos observaciones del mismo grupo"),
        Parametro("rx", _P0["rx"], 0.0, 1.0, 0.05, "Correlación del regresor en el grupo ρ_x", grupo="dependencia", unidad="—",
                  definicion="con 1, el regresor es el mismo para todo el grupo (una ley estatal); con 0, varía sin relación con el grupo"),
        Parametro("M", _P0["M"], 2, _TOPE, 1, "Observaciones por grupo M", grupo="muestra", unidad="observaciones",
                  definicion="tamaño de cada grupo (todos iguales)"),
        Parametro("C", _P0["C"], 6, 100, 1, "Número de grupos C", grupo="muestra", unidad="grupos",
                  definicion="grupos independientes entre sí"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si se encuesta a 387 personas de cada estado y la política es estatal, ¿cuántos datos hay para evaluarla: los miles de "
                 "encuestados o los 49 estados?",
        contexto="Kloek (1981) y Moulton (1986, 1990) advirtieron que los errores de un mismo grupo se parecen y que la fórmula usual los "
                 "cuenta como información nueva. Con salarios por estado, Moulton halló errores estándar de tres a cuatro veces mayores.",
        autores="Kloek (1981); Moulton (1986); Scott y Holt (1982); exposición de Cameron y Trivedi y de Wooldridge.",
        supuestos=["Grupos independientes entre sí y del mismo tamaño.", "Efecto de grupo aleatorio que no se relaciona con el regresor.",
                   "Varianza del error constante, igual a uno.", "El número de grupos es grande para la varianza robusta."],
        variables=[("\\tau, N/\\tau", "multiplicador de la varianza y tamaño equivalente — endógenos"),
                   ("\\rho, \\rho_x", "cuánto se parecen errores y regresores dentro del grupo — exógenos"), ("M, C", "tamaño y número de grupos — exógenos")],
        ecuaciones=[
            Ecuacion("\\rho = Cor[\\alpha_c + \\varepsilon_{jc},\\, \\alpha_c + \\varepsilon_{kc}] = \\frac{\\sigma_\\alpha^2}{\\sigma_\\alpha^2 + \\sigma_\\varepsilon^2}",
                     "correlación dentro del grupo", "la parte de la varianza que es común al grupo",
                     Fuente(726, "831", 855, "the intraclass correlation coefﬁcient"), "(24.27)", relacion="literal"),
            Ecuacion("V[\\hat\\beta_{MCO}] = \\left(\\sum X_c'X_c\\right)^{-1} \\sigma^2 \\sum X_c'[(1-\\rho)I_c + \\rho\\, e_ce_c']X_c \\left(\\sum X_c'X_c\\right)^{-1}",
                     "varianza verdadera de MCO", "la información repetida del grupo entra por ρ",
                     Fuente(726, "835", 859, "Provided the intraclass correlation coefﬁcient is constant, this variance matrix estima"), "(24.36)", relacion="literal"),
            Ecuacion("\\tau = 1 + \\rho(M-1)", "multiplicador con regresor común al grupo",
                     "por cuánto hay que multiplicar la varianza usual",
                     _FT, "s. n.", relacion="literal"),
            Ecuacion("\\tau = 1 + \\rho_x\\,\\rho\\,(M-1)", "multiplicador de la pendiente", "si el regresor varía dentro del grupo, el daño es menor",
                     Fuente(726, "836", 860, "slope coefﬁcient it should be multiplied by the smaller factor"), "s. n.", relacion="literal"),
            Ecuacion("\\hat V[\\hat\\beta_{MCO}] = \\left(\\sum X_c'X_c\\right)^{-1} \\sum X_c'\\hat u_c\\hat u_c'X_c \\left(\\sum X_c'X_c\\right)^{-1}",
                     "varianza robusta al agrupamiento", "no supone nada de lo que pasa dentro del grupo; necesita muchos grupos (se multiplica por la corrección [(N − 1)/(N − K)]·[C/(C − 1)] de la misma página)",
                     Fuente(726, "834", 858, "This formula places no restriction"), "(24.34)", relacion="literal"),
        ],
        derivacion=["V[u_c] = \\sigma^2[(1-\\rho)I + \\rho\\,ee'], \\quad \\tilde x_{jc} = x_{jc} - \\bar x",
                    "V(\\hat\\beta_2) = \\frac{\\sigma^2}{S_{xx}^2}\\sum_c\\left[(1-\\rho)\\sum_j \\tilde x_{jc}^2 + \\rho\\,(\\sum_j \\tilde x_{jc})^2\\right]",
                    "\\sum_c(\\sum_j \\tilde x_{jc})^2 = S_{xx}\\,[1 + \\rho_x(M-1)]",
                    "V(\\hat\\beta_2) = \\frac{\\sigma^2}{S_{xx}}\\,[1 + \\rho_x\\,\\rho\\,(M-1)] = \\tau\\,\\frac{\\sigma^2}{S_{xx}}"],
        intuicion="Encuestar al vecino número 387 de un estado casi no dice nada nuevo sobre una ley de ese estado: lo que lo distingue ya "
                  "estaba en los otros 386. La fórmula usual lo cuenta como un dato más. Por eso una correlación de 0,03, que parece nada, "
                  "infla la varianza trece veces cuando los grupos son grandes.",
        equilibrio="No hay daño si ρ = 0 o si el regresor no se parece dentro del grupo (ρ_x = 0). Con ρ_x = 1, la muestra vale como mucho "
                   "C/ρ observaciones por más que crezca M.",
        limitaciones=["Con pocos grupos la varianza robusta se queda corta y el contraste rechaza de más; la t de C − 2 ayuda solo en parte.",
                      "Si el efecto de grupo se relaciona con el regresor, el problema ya no es la varianza sino el sesgo (r23).",
                      "Grupos de tamaños muy distintos alejan las cifras de la fórmula.",
                      "ρ, M y C son los de Moulton; las demás combinaciones son ilustrativas."],
        evolucion="Es la versión con grupos de los errores robustos (r12) y HAC (r14). Sirve para paneles (r23) y para diferencias en "
                  "diferencias con pocas unidades tratadas (r35).",
        fuentes=[_FT, Fuente(726, "837", 861, "The lesson is that there can be great downward bias in the default OLS", "el ejemplo de Moulton y su lección"),
                 Fuente(1203, "886", 917, "estimator obtained from the regression", "con regresor de grupo solo hay G datos útiles")],
        graficos=[FuenteGrafica("deriva", _FT, "s. n.", "observaciones por grupo en el horizontal, √τ en el vertical",
                                "√τ = √(1 + ρ_x·ρ(M − 1)) para un regresor común al grupo, para ρ_x = 0,10 (los dos casos del ejemplo de la obra) y "
                                "para el ρ_x elegido", [726, 1203, 955, 2083, 340, 728])],
    ),
    escenarios=[
        Escenario("regresor_individual", "el regresor varía dentro del grupo (ρ_x = 0,10)", {"rx": 0.10},
                  "El error estándar solo se multiplica por 1,5, frente a 3,7: lo que cambia entre personas del mismo estado sí aporta información nueva.",
                  cadena=["↓ρ_x", "↓τ", "menos información repetida", "↓ rechazo falso del convencional"],
                  fuente=Fuente(726, "837", 861, "individual-varying regressors the bias will be much smaller")),
        Escenario("grupos_de_101", "grupos de 101 personas", {"M": 101.0},
                  "El multiplicador baja a la raíz de 1 + 100ρ: con los mismos grupos y menos personas por grupo, se repite menos información.",
                  cadena=["↓M", "↓ρ(M − 1)", "↓τ"],
                  fuente=Fuente(726, "836", 860, "can be quite large. For example, if the average cluster size is")),
        Escenario("pocos_grupos", "solo 6 grupos", {"C": 6.0},
                  "El error robusto al agrupamiento se queda corto y con la normal rechaza muy por encima del 5 %: necesita que el número de grupos sea grande.",
                  cadena=["↓C", "pocos términos en (24.34)", "varianza robusta sesgada y ruidosa", "↑ rechazo falso"],
                  fuente=Fuente(1203, "886", 917, "even if the Mg are also large, it is not valid when G is small")),
        Escenario("mas_correlacion", "la correlación dentro del grupo sube a 0,10", {"rho": 0.1},
                  "τ llega a 39,6: casi 19 000 observaciones informan como unas 480.",
                  cadena=["↑ρ", "↑τ", "↓N/τ", "el convencional rechaza 3 de cada 4 veces"],
                  fuente=Fuente(726, "836", 860, "true variance matrix of the OLS estimator, assuming positive")),
    ],
    verificaciones=[
        Verificacion("cifras de Moulton", _v_moulton),
        Verificacion("τ contra (24.36) con matrices", _v_matriz),
        Verificacion("sorteo por grupos = datos completos", _v_resumen),
        Verificacion("rechazo: convencional, agrupado y pocos grupos", _v_tamano),
        Verificacion("regresor de grupo: MCO = regresión de medias", _v_medias),
    ],
)

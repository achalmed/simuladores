"""simuladores/econometria/modelos/nivel_03/r10_multicolinealidad.py — multicolinealidad y factor de inflación (sección III).

y = β₀ + β₁x₁ + β₂x₂ + u con X fija, Σx_j² = n y correlación muestral r entre x₁ y x₂:
  Var(b₁) = σ²/(SST₁·(1 − r²)) = (σ²/n)·FIV,   FIV = 1/(1 − r²)
MCO sigue insesgado y sus errores estándar son correctos: lo que falta es información. La figura es la 3.1 de Wooldridge,
Var(b₁) según R₁² = r², con la varianza simulada y el ECM del estimador que elimina x₂ (más preciso, sesgado en β₂·r).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
from modelos.nivel_02.r05_inferencia_t_f import _diseno, _simular
import config

_NMAX = 100


def _estimadores(p, reps=None, semilla=_mc.SEMILLA + 5):
    """(b₁ con r, b₁ con r = 0, b₁ sin x₂) por réplica, con los mismos errores."""
    n, r = int(round(p["n"])), p["r"]
    d, _s = _simular(n, r, 0.0, reps, semilla)
    d0, _s0 = _simular(n, 0.0, 0.0, reps, semilla)
    b1 = p["beta1"] + p["sigma"] * d[:, 0]
    # sin x₂: b̃₁ = b₁ + b₂·r exacto (r es la pendiente muestral de x₂ sobre x₁)
    return b1, p["beta1"] + p["sigma"] * d0[:, 0], b1 + r * (p["beta2"] + p["sigma"] * d[:, 1])


def _teoria(p):
    n, r = int(round(p["n"])), p["r"]
    fiv = 1 / (1 - r * r)
    return fiv, p["sigma"] * np.sqrt(fiv / n), p["sigma"] / np.sqrt(n)


def _var_sim(E, sigma, r):
    """Varianza de b₁ en las réplicas con correlación r: b₁ − β₁ = Σ(residuo de x₁ tras x₂)·u / [n(1 − r²)]."""
    X = _diseno(E.shape[1], r)
    res = X[:, 0] - r * X[:, 1]
    return float(np.var(sigma * (E @ res) / (res @ res)))


def _pruebas(p):
    """(rechazo del t de β₁ = 0, rechazo del F conjunto) con los β elegidos, al 5 %."""
    n = int(round(p["n"]))
    d, s = _simular(n, p["r"], 0.0)
    b = d + np.array([p["beta1"], p["beta2"]]) / p["sigma"]
    ee = s * np.sqrt(1 / (n * (1 - p["r"] ** 2)))
    q = n * (b[:, 0] ** 2 + b[:, 1] ** 2 + 2 * p["r"] * b[:, 0] * b[:, 1])
    return float(np.mean(np.abs(b[:, 0]) > _mc.t_critico(n - 3) * ee)), float(np.mean(q > 2 * _mc.f_critico(2, n - 3) * s * s))


def _resultados(p):
    b1, b10, corto = _estimadores(p)
    fiv, de, de0 = _teoria(p)
    rt, rf = _pruebas(p)
    return {"FIV = 1/(1 − r²)": fiv, "desviación de b₁ (exacta)": float(de), "desviación de b₁ (simulada)": float(b1.std()),
            "desviación de b₁ si r = 0": float(de0), "sesgo al eliminar x₂ (β₂·r)": p["beta2"] * p["r"],
            "raíz del ECM con las dos variables": float(np.sqrt(np.mean((b1 - p["beta1"]) ** 2))),
            "raíz del ECM sin x₂": float(np.sqrt(np.mean((corto - p["beta1"]) ** 2))),
            "potencia del t de β₁ (%)": 100 * rt, "potencia del F conjunto (%)": 100 * rf}


def _curvas(p):
    """La figura 3.1 de Wooldridge: Var(b₁) en función de R₁² (3.51); la simulada, en catorce puntos."""
    n, (fiv, de, de0), (rt, rf) = int(round(p["n"])), _teoria(p), _pruebas(p)
    tope = max(0.95, p["r"] ** 2)
    r2, rs = np.linspace(0, tope, 120), 1 - (1 - tope) ** np.linspace(0, 1, 14)
    E = np.random.default_rng(_mc.SEMILLA + 1010).standard_normal((_mc.reps(5000, n, 200_000), n))
    sim = [_var_sim(E, p["sigma"], float(np.sqrt(v))) for v in rs]
    s2n = p["sigma"] ** 2 / n
    return {"lineas": {"$\\mathrm{Var}(b_1)$, ecuación (3.51)": (r2, s2n / (1 - r2), config.AZUL2),
                       "$\\mathrm{Var}(b_1)$ simulada": (rs, np.array(sim), config.DORADO),
                       "ECM sin $x_2$: $\\sigma^2/SST_1 + \\beta_2^2\\,\\delta_1^2$": (r2, s2n + p["beta2"] ** 2 * r2, config.ROJO)},
            "puntos": [(p["r"] ** 2, de * de, f"$R_1^2 = {p['r'] ** 2:.2f}$")],
            "anotacion": (f"FIV $= {fiv:.2f}$;  desviación {de:.3f} (sin correlación {de0:.3f})\n"
                          f"potencia: $t$ de $\\beta_1$ {100 * rt:.0f} %,  $F$ conjunto {100 * rf:.0f} %\n"
                          f"raíz del ECM: con $x_2$ {de:.3f},  sin $x_2$ {np.sqrt(s2n + (p['beta2'] * p['r']) ** 2):.3f}")}


def _ecuaciones_calibradas(p):
    fiv, de, de0 = _teoria(p)
    n = int(round(p["n"]))
    return [f"FIV_1 = \\frac{{1}}{{1 - {p['r'] ** 2:.4f}}} = {fiv:.2f}",
            f"\\mathrm{{Var}}(b_1) = \\frac{{{p['sigma'] ** 2:.2f}}}{{{n}}} \\times {fiv:.2f} = {de * de:.4f}",
            f"\\mathrm{{Var}}(\\tilde b_1) = \\frac{{{p['sigma'] ** 2:.2f}}}{{{n}}} = {de0 * de0:.4f}",
            f"E(\\tilde b_1) = {p['beta1']:.2f} + ({p['beta2']:.2f})({p['r']:.2f}) = {p['beta1'] + p['beta2'] * p['r']:.3f}"]


_P0 = {"r": 0.9, "n": 40.0, "sigma": 1.0, "beta1": 0.5, "beta2": 0.3}


def _v_tabla():
    """Tabla 10.1 de Gujarati (p. 329): FIV según r₂₃ (la fila 0,90 imprime 5,76 en una columna y 5,26 en las otras: es 5,26)."""
    tabla = {0.0: 1.00, 0.5: 1.33, 0.7: 1.96, 0.8: 2.78, 0.9: 5.26, 0.95: 10.26, 0.97: 16.92, 0.99: 50.25}
    peor = max(abs(_teoria(dict(_P0, r=r))[0] - v) for r, v in tabla.items())
    return peor < 0.006, f"ocho valores de la tabla, diferencia máxima {peor:.4f} (redondeo a dos decimales)"


def _v_varianza():
    """Desviación simulada frente a σ√(FIV/n), y el FIV como R² de la regresión auxiliar de x₁ sobre x₂."""
    R, peor = 20000, 0.0
    for r in (0.0, 0.6, 0.95):
        p = dict(_P0, r=r)
        b1 = _estimadores(p, R, 111)[0]
        peor = max(peor, abs(b1.std() / _teoria(p)[1] - 1))
    X = _diseno(40, 0.95)
    u = np.column_stack([np.ones(40), X[:, 1]])
    e = X[:, 0] - u @ np.linalg.solve(u.T @ u, u.T @ X[:, 0])
    r2 = 1 - e @ e / np.sum((X[:, 0] - X[:, 0].mean()) ** 2)
    inv = np.linalg.inv(np.column_stack([np.ones(40), X]).T @ np.column_stack([np.ones(40), X]))[1, 1] * 40
    tol = 4 / np.sqrt(2 * R)
    return peor < tol and abs(1 / (1 - r2) - _teoria(dict(_P0, r=0.95))[0]) < 1e-9 and abs(inv - 1 / (1 - r2)) < 1e-8, \
        f"simulada/exacta se aparta {peor:.4f} (tolerancia {tol:.4f}); FIV por la auxiliar y por (X'X)⁻¹: {1 / (1 - r2):.4f} y {inv:.4f}"


def _v_insesgado():
    """Insesgado y con cobertura correcta aun con r = 0,99: los errores estándar dicen la verdad."""
    R = 40000
    d, s = _simular(40, 0.99, 0.0, R, 112)
    ee = s * np.sqrt(1 / (40 * (1 - 0.99 ** 2)))
    z = abs(d[:, 0].mean()) / (d[:, 0].std() / np.sqrt(R))
    cob = np.mean(np.abs(d[:, 0]) <= _mc.t_critico(37) * ee)
    return z < 4 and abs(cob - 0.95) < 4 * _mc.ee_prop(0.95, R), f"sesgo {z:.1f} errores estándar; cobertura {cob:.4f} (0,95 ± {4 * _mc.ee_prop(0.95, R):.4f})"


def _v_frontera():
    """Eliminar x₂ reduce el ECM si y solo si |β₂| < de(b₂): se comprueba justo a cada lado de la frontera."""
    de = _teoria(_P0)[1]
    def dif(f):
        b1, _b, c = _estimadores(dict(_P0, beta2=f * de), 40000, 113)
        return float(np.mean((c - 0.5) ** 2) - np.mean((b1 - 0.5) ** 2))
    exacta = lambda f: 0.81 * (f * de) ** 2 + 1 / 40 - de ** 2  # noqa: E731
    return dif(0.7) < 0 < dif(1.3) and abs(exacta(1.0)) < 1e-12, \
        f"ECM(sin x₂) − ECM(con x₂): |β₂| = 0,7·de {dif(0.7):+.4f}; 1,3·de {dif(1.3):+.4f}; en la frontera {exacta(1.0):+.0e}"


def _v_combinacion():
    """La suma b₁ + b₂ se estima bien: Var = 2σ²/(n(1 + r)), menor que con r = 0."""
    R = 20000
    d, _s = _simular(40, 0.95, 0.0, R, 114)
    v, teo = float(np.var(d.sum(axis=1))), 2 / (40 * 1.95)
    return abs(v / teo - 1) < 4 * np.sqrt(2 / R) and teo < 2 / 40, f"Var(b₁ + b₂) = {v:.5f} (exacta {teo:.5f}; con r = 0 sería {2 / 40:.5f})"


MODELO = Modelo(
    id="r10", nivel=3, nombre="Multicolinealidad: el factor de inflación de la varianza",
    xlabel="$R_1^2$ de la regresión de $x_1$ sobre $x_2$", ylabel="Varianza de $b_1$ en el muestreo",
    parametros=[
        Parametro("r", _P0["r"], 0, 0.99, 0.01, "Correlación muestral r", grupo="diseño", unidad="—",
                  definicion="correlación entre x₁ y x₂ en la muestra"),
        Parametro("n", _P0["n"], 8, _NMAX, 1, "Tamaño de la muestra n", grupo="diseño", unidad="observaciones",
                  definicion="observaciones; con regresores de varianza 1, SST₁ = n"),
        Parametro("sigma", _P0["sigma"], 0.2, 3, 0.1, "Desviación del error σ", grupo="proceso generador", unidad="u. de y",
                  definicion="desviación del error"),
        Parametro("beta1", _P0["beta1"], -1, 1.5, 0.1, "Efecto de x₁, β₁", grupo="proceso generador", unidad="u. de y",
                  definicion="efecto que interesa"),
        Parametro("beta2", _P0["beta2"], -1, 1.5, 0.1, "Efecto de x₂, β₂", grupo="proceso generador", unidad="u. de y",
                  definicion="efecto de la variable colineal, que se puede sacar o dejar"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si dos regresores se mueven casi juntos, ¿qué se estropea exactamente en mínimos cuadrados, y conviene "
                 "sacar uno?",
        contexto="El término multicolinealidad se atribuye a Ragnar Frisch. Goldberger (1991) ironizó sobre la preocupación "
                 "por ella llamando micronumerosidad al problema equivalente de tener pocos datos: en ambos casos falta "
                 "información y ninguna técnica la inventa.",
        autores="Ragnar Frisch, el término; Goldberger (1991), micronumerosidad.",
        supuestos=["Modelo bien especificado con X fija y errores normales homocedásticos.",
                   "Colinealidad alta pero no perfecta (|r| < 1).",
                   "Varianza unitaria de los regresores."],
        variables=[("b_1", "estimador — endógeno al muestreo"), ("FIV", "factor de inflación de la varianza"),
                   ("r, n", "diseño — exógenos"), ("\\beta_1, \\beta_2, \\sigma", "proceso generador — exógenos")],
        ecuaciones=[
            Ecuacion("\\mathrm{Var}(b_j) = \\frac{\\sigma^2}{SST_j\\,(1 - R_j^2)}", "varianza de MCO",
                     "ruido entre la variación propia de x_j",
                     Fuente(1208, "82", 106, "is the total sample variation in"), "(3.51)", relacion="literal",
                     notacion="β̂ → b; aquí R₁² = r² y SST₁ = n"),
            Ecuacion("VIF_j = \\frac{1}{1 - R_j^2}", "factor de inflación",
                     "cuántas veces mayor es la varianza que con regresores ortogonales",
                     Fuente(1208, "86", 110, "The VIF for slope coefficient j is simply"), "s. n.", relacion="literal",
                     notacion="VIF → FIV"),
            Ecuacion("\\mathrm{Var}(\\tilde b_1) = \\frac{\\sigma^2}{SST_1}", "varianza al eliminar x₂",
                     "menor que la de b₁, a cambio de sesgo si β₂ ≠ 0",
                     Fuente(1208, "87", 111, "a simple modification of the proof in Chapter 2 for two-variable regression"), "(3.55)", relacion="literal",
                     notacion="β̃₁ → b̃₁"),
            Ecuacion("E(\\tilde b_1) = \\beta_1 + \\beta_2\\,\\tilde\\delta_1", "sesgo al eliminar x₂",
                     "δ̃₁ es la pendiente de x₂ sobre x₁: aquí, r",
                     Fuente(1208, "79", 103, "the bias in this case arises from omitting the explanatory variable x2"), "(3.45)", relacion="literal",
                     notacion="β̃₁ → b̃₁"),
        ],
        derivacion=["(X'X)^{-1} = \\frac{1}{n(1-r^2)} \\left[ 1, \\; -r; \\; -r, \\; 1 \\right]",
                    "\\mathrm{Var}(b_1) = \\frac{\\sigma^2}{n}\\,\\frac{1}{1 - r^2}",
                    "ECM(\\tilde b_1) = \\beta_2^2 r^2 + \\frac{\\sigma^2}{n}",
                    "ECM(\\tilde b_1) < \\mathrm{Var}(b_1) \\; \\Leftrightarrow \\; |\\beta_2| < \\mathrm{de}(b_2)",
                    "\\mathrm{Var}(b_1 + b_2) = \\frac{2\\sigma^2}{n(1 + r)}"],
        intuicion="MCO separa el efecto de x₁ usando solo los casos en que x₁ se movió sin x₂. Si casi nunca pasa, la "
                  "muestra efectiva es diminuta aunque n sea grande. La suma de los dos efectos, en cambio, se estima muy "
                  "bien: lo que no se sabe es cómo repartirla.",
        equilibrio="Insesgadez, errores estándar correctos y cobertura del 95 % se mantienen para todo |r| < 1; solo la "
                   "precisión se degrada: la varianza crece sin límite cuando |r| se acerca a 1.",
        limitaciones=["El FIV mide correlación, no si el error estándar es demasiado grande: también cuentan σ y n.",
                      "Un umbral como FIV > 10 es arbitrario.",
                      "Sacar una variable que pertenece al modelo cambia precisión por sesgo (r06).",
                      "Calibración ilustrativa con varianza unitaria."],
        evolucion="Es el denominador de FWL (r02) y la pérdida de potencia de r05; el sesgo de sacar x₂ es el de r06.",
        fuentes=[Fuente(1208, "86", 110, "is higher because xj is not uncorrelated with the other explanatory variables",
                        "definición del FIV y las reservas sobre el umbral de 10"),
                 Fuente(1208, "85", 109, "dropping a variable that belongs in the population model can lead to bias",
                        "el costo de eliminar una variable; micronumerosidad"),
                 Fuente(865, "328", 352, "muestra la forma como la varianza de un estimador se infla por la presencia",
                        "FIV (10.5.1) y la tabla 10.1"),
                 Fuente(865, "321", 345, "El término multicolinealidad se atribuye a Ragnar Frisch", "el origen del término")],
        graficos=[
            FuenteGrafica("reproduce", Fuente(1208, "84", 108, "the R-squared measures goodness-of-fit, a value of"), "Figure 3.1",
                          "R₁² en el horizontal, Var(b₁) en el vertical",
                          "la curva de (3.51); se añaden la varianza simulada y el ECM sin x₂, suma de (3.55) y el cuadrado"
                          " del sesgo (3.45). Gujarati y Porter la dibujan según r₂₃ (figura 10.2)"),
        ],
    ),
    escenarios=[
        Escenario("ortogonales", "x₁ y x₂ sin correlación (r = 0)", {"r": 0.0},
                  "FIV = 1: es el mejor caso para estimar β₁; incluir o no x₂ no cambia b₁.",
                  cadena=["r = 0", "FIV = 1", "Var(b₁) = σ²/n", "sin x₂ el mismo b₁"],
                  fuente=Fuente(1208, "84", 108, "This is the best case for estimating")),
        Escenario("extrema", "correlación de 0,99", {"r": 0.99},
                  "La varianza se multiplica por 50 y la curva se dispara hacia R₁² = 1: el t de β₁ casi no tiene "
                  "potencia mientras el F conjunto rechaza casi siempre.",
                  cadena=["↑r", "↑FIV a 50", "↑Var(b₁)", "↓potencia del t", "F conjunto alto"],
                  fuente=Fuente(1208, "84", 108, "a high degree of linear relationship between x1 and x2 can lead to large variances")),
        Escenario("pocos_datos", "sin colinealidad, pero con n = 8", {"r": 0.0, "n": 8.0},
                  "Micronumerosidad: sin correlación alguna, b₁ con ocho datos es tan impreciso como con cuarenta y"
                  " FIV = 5. El problema es el mismo: poca información.",
                  cadena=["↓n", "↓SST₁", "↑Var(b₁) = σ²/n", "misma imprecisión que con FIV = 5"],
                  fuente=Fuente(1208, "85", 109, "really no different from worrying about a small sample size")),
        Escenario("sacar_x2_sesga", "x₂ importa mucho (β₂ = 1,2)", {"beta2": 1.2},
                  "El estimador sin x₂ es más preciso, pero está sesgado en β₂·r = 1,08: su ECM (1,19) supera con mucho a "
                  "la varianza de b₁ (0,13).",
                  cadena=["↑β₂", "sesgo β₂r", "menor varianza, mayor sesgo", "↑ECM sin x₂"],
                  fuente=Fuente(1208, "85", 109, "dropping a variable that belongs in the population model can lead to bias")),
    ],
    verificaciones=[
        Verificacion("FIV de la tabla 10.1 de Gujarati", _v_tabla),
        Verificacion("varianza simulada y FIV por la regresión auxiliar", _v_varianza),
        Verificacion("insesgado y con cobertura correcta con r = 0,99", _v_insesgado),
        Verificacion("eliminar x₂ conviene si y solo si |β₂| < de(b₂)", _v_frontera),
        Verificacion("la suma b₁ + b₂ se estima mejor con colinealidad", _v_combinacion),
    ],
)

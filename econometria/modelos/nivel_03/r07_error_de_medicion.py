"""simuladores/econometria/modelos/nivel_03/r07_error_de_medicion.py — error de medición y atenuación (sección III).

Relación verdadera y* = βx* + u, con Var(x*) = 1 y Var(u) = 1. Se observan:
  x = x* + e   (error clásico, desviación s_e)        y = y* + w   (error en y, desviación s_w)
  z = x* + a   (segunda medida de x*, desviación s_a)
MCO de y sobre x se atenúa: plim b = β·λ, con λ = Var(x*)/(Var(x*) + Var(e)). El error en y solo quita precisión. La
segunda medida sirve de instrumento: b_VI = Cov(z, y)/Cov(z, x) es consistente.
"""

from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_REPS = 2500


@lru_cache(maxsize=32)
def _simular(n, beta, se, sw, sa, reps=None, semilla=_mc.SEMILLA + 7):
    """(MCO con x, MCO con x* —infactible—, VI con z, ¿cubre el intervalo de MCO?) por réplica."""
    reps = reps or _mc.reps(_REPS, 5 * n, 1_000_000)
    rng = np.random.default_rng(semilla)
    xv, u, e, w, a = rng.standard_normal((5, reps, n))
    y = beta * xv + u + sw * w
    x, z = xv + se * e, xv + sa * a
    xv, x, z, y = (m - m.mean(axis=1, keepdims=True) for m in (xv, x, z, y))
    s = lambda p, q: np.einsum("ij,ij->i", p, q)  # noqa: E731
    sxx, sxy = s(x, x), s(x, y)
    b = sxy / sxx
    ee = np.sqrt((s(y, y) - b * sxy) / (n - 2) / sxx)
    return b, s(xv, y) / s(xv, xv), s(z, y) / s(z, x), np.abs(b - beta) <= _mc.t_critico(n - 2) * ee


def _sim(p):
    return _simular(int(round(p["n"])), p["beta"], p["se"], p["sw"], p["sa"])


def _lam(p):
    return 1 / (1 + p["se"] ** 2)


def _resultados(p):
    b, bi, vi, cub = _sim(p)
    return {"razón de fiabilidad λ": _lam(p), "plim de MCO (β·λ)": p["beta"] * _lam(p), "media de MCO con x observada": float(b.mean()),
            "media de MCO con x* (infactible)": float(bi.mean()), "mediana de VI con la segunda medida": float(np.median(vi)),
            "MCO corregido b/λ (media)": float(b.mean() / _lam(p)), "desviación de MCO": float(b.std()),
            "rango intercuartílico de VI": float(np.subtract(*np.percentile(vi, [75, 25]))),
            "cobertura del intervalo del 95 % de MCO (%)": 100 * float(cub.mean())}


def _curvas(p):
    b, bi, vi, cub = _sim(p)
    plim = p["beta"] * _lam(p)
    amp = max(np.subtract(*np.percentile(vi, [97.5, 2.5])) / 2, 3.5 * b.std(), 3.5 * bi.std())
    xs = np.linspace(min(plim, p["beta"]) - amp, max(plim, p["beta"]) + amp, 240)
    puntos = [(p["beta"], 0.0, f"$\\beta = {p['beta']:.2f}$")]
    if abs(plim - p["beta"]) > 1e-9:
        puntos.append((plim, 0.0, f"$\\beta\\lambda = {plim:.2f}$"))
    return {"lineas": {"MCO con $x$ mal medida": (xs, _mc.densidad(b, xs), config.ROJO),
                       "MCO con $x^*$ (infactible)": (xs, _mc.densidad(bi, xs), config.GRIS),
                       "VI con una segunda medida": (xs, _mc.densidad(vi, xs), config.VERDE)},
            "puntos": puntos,
            "anotacion": (f"fiabilidad $\\lambda = 1/(1 + {p['se']:.2f}^2) = {_lam(p):.2f}$\n"
                          f"media de MCO {b.mean():.3f};  $\\beta\\lambda = {plim:.3f}$;  mediana de VI {np.median(vi):.3f}\n"
                          f"cobertura del 95 % de MCO: {100 * cub.mean():.0f} %")}


def _ecuaciones_calibradas(p):
    lam = _lam(p)
    return [f"\\lambda = \\frac{{1}}{{1 + {p['se'] ** 2:.3f}}} = {lam:.3f}",
            f"\\mathrm{{plim}}\\, b = {p['beta']:.2f} \\times {lam:.3f} = {p['beta'] * lam:.3f}",
            "\\mathrm{plim}\\, b_{VI} = \\frac{\\mathrm{Cov}(z,y)}{\\mathrm{Cov}(z,x)} = " + f"{p['beta']:.2f}"]


_P0 = {"beta": 1.0, "se": 0.7, "sw": 0.0, "sa": 0.7, "n": 100.0}


def _v_atenuacion():
    peor, det = 0.0, []
    for se in (0.0, 0.5, 1.0, 2.0):
        b = _simular(400, 1.0, se, 0.0, 0.7, 2500, 41)[0]
        lam = 1 / (1 + se * se)
        peor = max(peor, abs(b.mean() - lam) / (b.std() / np.sqrt(2500)))
        det.append(f"s_e = {se:.1f}: {b.mean():.4f}/{lam:.4f}")
    return peor < 4, "media/β·λ: " + "; ".join(det) + f" (máximo {peor:.1f} errores estándar)"


def _v_error_en_y():
    """El error en y no sesga; multiplica la varianza por 1 + s_w² (Var(u) = 1)."""
    b0, b1 = _simular(100, 1.0, 0.0, 0.0, 0.7, 12000, 42)[0], _simular(100, 1.0, 0.0, 1.5, 0.7, 12000, 43)[0]
    razon = b1.var() / b0.var()
    tol = 4 * razon * np.sqrt(4 / 12000)
    return abs(b1.mean() - 1) < 4 * b1.std() / np.sqrt(12000) and abs(razon - 3.25) < tol, \
        f"media con error en y {b1.mean():.4f}; razón de varianzas {razon:.2f} (teoría 1 + 1,5² = 3,25 ± {tol:.2f})"


def _v_vi():
    """VI con la segunda medida: consistente; su desviación asintótica es √[σ²_v·Var(z)/(n·Var(x*)²)]."""
    vi = _simular(1000, 1.0, 1.0, 0.0, 1.0, 1500, 44)[2]
    # error estructural v = u − βe, Var = 2; más el término por z = x* + a: Var(zv) = Var(z)Var(v), z independiente de v
    teo = np.sqrt(2 * 2 / 1000)
    ee = vi.std() / np.sqrt(1500)
    return abs(vi.mean() - 1) < 4 * ee + 0.005 and abs(vi.std() / teo - 1) < 4 / np.sqrt(3000) + 0.02, \
        f"media {vi.mean():.4f} ± {4 * ee:.4f}; desviación {vi.std():.4f} (asintótica {teo:.4f}); MCO va a 0,5"


def _v_con_control():
    """Con un control bien medido la atenuación empeora: plim = β·σ²_r/(σ²_r + s_e²), σ²_r = 1 − ρ² (Wooldridge 9.36)."""
    rng = np.random.default_rng(45)
    n, rho, se = 400_000, 0.8, 0.7
    x2 = rng.standard_normal(n)
    xv = rho * x2 + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    y = xv + 0.5 * x2 + rng.standard_normal(n)
    x = xv + se * rng.standard_normal(n)
    X = np.column_stack([np.ones(n), x, x2])
    b = np.linalg.solve(X.T @ X, X.T @ y)
    teo = (1 - rho ** 2) / (1 - rho ** 2 + se ** 2)
    ee = np.sqrt((1 + se ** 2 * teo) / (n * (1 - rho ** 2 + se ** 2)))
    return abs(b[1] - teo) < 4 * ee, f"con control: {b[1]:.4f} (fórmula {teo:.4f} ± {4 * ee:.4f}); sin control sería {1 / (1 + se ** 2):.4f}"


def _v_cotas():
    """Cotas de la regresión inversa (Cameron y Trivedi, p. 907): la directa y el inverso de la inversa encierran a β (en el límite)."""
    rng = np.random.default_rng(46)
    xv = rng.standard_normal(200_000)
    y, x = 1.3 * xv + rng.standard_normal(200_000), xv + 0.8 * rng.standard_normal(200_000)
    c = np.cov(x, y)
    directa, inversa = c[0, 1] / c[0, 0], c[1, 1] / c[0, 1]
    return directa < 1.3 < inversa and abs(inversa - (1.3 + 1 / 1.3)) < 0.03, \
        f"directa {directa:.3f} < β = 1,3 < inversa {inversa:.3f} (β + Var(u)/β = {1.3 + 1 / 1.3:.3f})"


MODELO = Modelo(
    id="r07", nivel=3, nombre="Error de medición: la atenuación y su remedio",
    xlabel="Valor estimado de $\\beta$", ylabel="Densidad en el muestreo",
    parametros=[
        Parametro("beta", _P0["beta"], -2, 2, 0.1, "Efecto verdadero β", grupo="proceso generador", unidad="u. de y",
                  definicion="efecto de la variable bien medida, x*"),
        Parametro("se", _P0["se"], 0, 2, 0.1, "Error al medir x, s_e", grupo="medición", unidad="desv. de x*",
                  definicion="desviación del error con que se observa x*, cuya desviación es 1"),
        Parametro("sw", _P0["sw"], 0, 2, 0.1, "Error al medir y, s_w", grupo="medición", unidad="u. de y",
                  definicion="desviación del error con que se observa la variable dependiente"),
        Parametro("sa", _P0["sa"], 0.1, 2, 0.1, "Error de la segunda medida, s_a", grupo="medición", unidad="desv. de x*",
                  definicion="desviación del error de la segunda medida de x*, independiente del primero"),
        Parametro("n", _P0["n"], 30, 300, 10, "Tamaño de la muestra n", grupo="muestra", unidad="observaciones",
                  definicion="observaciones de cada muestra simulada"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si una encuesta mide mal el ingreso, ¿el efecto estimado se exagera, se encoge o solo se vuelve más "
                 "ruidoso?",
        contexto="El ingreso declarado, los años de estudio o el capital de una empresa se observan con error. El error "
                 "clásico en un regresor no se promedia: encoge el coeficiente hacia cero. Una segunda medida, con un error "
                 "independiente, lo corrige como instrumento.",
        autores="Tratamiento de libro de texto: Wooldridge y Greene; las cotas de la regresión inversa, de Cameron y Trivedi.",
        supuestos=["Error clásico: independiente de x*, de u y de los demás errores.",
                   "Var(x*) = 1 y Var(u) = 1.",
                   "Las dos medidas de x* yerran por separado.",
                   "Un solo regresor (con controles la atenuación empeora)."],
        variables=[("b, b_{VI}", "estimadores — endógenos al muestreo"), ("x, y, z", "lo observado: x* + e, y* + w y la segunda medida x* + a"),
                   ("\\lambda", "razón de fiabilidad"),
                   ("s_e, s_w, s_a", "desviaciones de los errores de medida — exógenas"), ("\\beta, n", "exógenos")],
        ecuaciones=[
            Ecuacion("y = \\beta_0 + \\beta_1 x_1^* + u", "relación verdadera", "x₁* no se observa",
                     Fuente(1208, "289", 313, "We begin with the simple regression model"), "(9.27)", relacion="literal",
                     notacion="β₁ → β; x₁* → x*"),
            Ecuacion("x_1 = x_1^* + e_1, \\quad \\mathrm{Cov}(x_1^*, e_1) = 0", "error clásico",
                     "lo observado es lo verdadero más ruido",
                     Fuente(1208, "290", 314, "observed measure as the sum of the true explanatory variable"), "(9.31)", relacion="literal",
                     notacion="x₁, e₁ → x, e"),
            Ecuacion("\\mathrm{plim}\\, b_1 = \\beta_1\\,\\frac{\\sigma_{x^*}^2}{\\sigma_{x^*}^2 + \\sigma_{e}^2}", "atenuación",
                     "el estimador se encoge en proporción al ruido de x",
                     Fuente(1208, "291", 315, "This is called the attenuation bias in OLS due to CEV"), "(9.33)", relacion="literal",
                     notacion="β̂₁ → b; el cociente es λ; σ²_x* = 1"),
            Ecuacion("b_1 = \\frac{\\sum (z_i - \\bar z)(y_i - \\bar y)}{\\sum (z_i - \\bar z)(x_i - \\bar x)}", "VI con la segunda medida",
                     "z comparte con x solo la parte verdadera",
                     Fuente(1208, "465", 489, "we get the instrumental variables (IV) estimator of"), "(15.10)", relacion="literal",
                     notacion="β̂₁ → b_VI; z es la segunda medida de la p. 480"),
        ],
        derivacion=["y = \\beta_0 + \\beta x^* + u = \\beta_0 + \\beta x + (u - \\beta e)",
                    "\\mathrm{Cov}(x, u - \\beta e) = -\\beta\\,\\sigma_e^2",
                    "\\mathrm{plim}\\, b = \\beta - \\frac{\\beta\\,\\sigma_e^2}{\\sigma_{x^*}^2 + \\sigma_e^2} = \\beta\\,\\frac{\\sigma_{x^*}^2}{\\sigma_{x^*}^2 + \\sigma_e^2} = \\beta\\,\\lambda",
                    "\\mathrm{error\\ en\\ } y\\mathrm{:\\ se\\ observa\\ } y + w; \\; \\mathrm{Cov}(x, w) = 0, \\; \\mathrm{Var}(u + w) = 1 + s_w^2",
                    "\\mathrm{Cov}(z, u - \\beta e) = 0 \\;\\Rightarrow\\; \\mathrm{plim}\\, b_{VI} = \\beta"],
        intuicion="Los x observados más altos lo son en parte por suerte: su error fue positivo. Su x* verdadero, y por "
                  "tanto su y, no es tan alto. La recta se aplana. El error en y, en cambio, es como un error más: sube "
                  "y baja sin relación con x y solo quita precisión.",
        equilibrio="MCO converge a β·λ, siempre entre 0 y β; VI converge a β mientras las dos medidas yerren por separado.",
        limitaciones=["Si el error depende del valor verdadero (si, por ejemplo, quien gana más declarara menos), el sesgo puede ir en otra dirección.",
                      "En una dicótoma el error de clasificación no puede ser clásico.",
                      "Con varias variables mal medidas los sesgos se contagian a los demás coeficientes.",
                      "VI es más disperso que MCO; con una segunda medida muy mala es un instrumento débil (r17)."],
        evolucion="Es una endogeneidad como la de r06 y r15; el remedio general es VI (r16). El mismo "
                  "ruido encoge también la correlación muestral entre x e y.",
        fuentes=[Fuente(955, "99", 141, "least squares estimator is biased toward zero. The larger is the measurement error variance",
                        "plim b₂ = β₂σ*²/(σ*² + σ_w²)"),
                 Fuente(1208, "291", 315, "This is called the attenuation bias in OLS due to CEV",
                        "ecuación (9.33), y (9.36) con controles"),
                 Fuente(1208, "480", 504, "One possibility is to obtain a second measurement on",
                        "la segunda medida como instrumento"),
                 Fuente(726, "907", 931, "is a downward biased estimate of", "las cotas: regresión directa e inversa")],
        graficos=[
            FuenteGrafica("deriva", Fuente(1208, "291", 315, "This is called the attenuation bias in OLS due to CEV"), "(9.33)",
                          "valor del estimador en el horizontal, densidad en el vertical",
                          "MCO con x* (insesgado) y MCO con x mal medida, sesgado hacia cero según (9.33); se añade VI (15.10). Es la "
                          "forma de la figura C.1 (1208, p. 677), un estimador insesgado y otro sesgado, aunque allí el sesgo "
                          "es positivo y aquí, con β > 0, negativo. Ninguna obra consultada dibuja la atenuación",
                          [1208, 955, 1674, 726, 319, 865]),
        ],
    ),
    escenarios=[
        Escenario("medida_pesima", "el error de x duplica a la señal (s_e = 2)", {"se": 2.0},
                  "λ = 0,2: MCO recoge la quinta parte del efecto y su intervalo casi nunca cubre el verdadero; VI "
                  "sigue centrado pero muy disperso.",
                  cadena=["↑s_e", "↓λ", "b se encoge a βλ", "↓cobertura", "VI consistente pero impreciso"],
                  fuente=Fuente(955, "99", 141, "The larger is the measurement error variance, the worse is the bias")),
        Escenario("error_en_y", "se mide mal y, no x (s_w = 1,5; s_e = 0)", {"sw": 1.5, "se": 0.0},
                  "MCO queda centrado en β: el error en y se suma al error de la regresión y solo ensancha la "
                  "curva.",
                  cadena=["↑s_w", "↑Var del error", "↑desviación de b", "sesgo = 0"],
                  fuente=Fuente(1208, "289", 313, "as is often assumed, then OLS is perfectly appropriate")),
        Escenario("segunda_medida_mala", "la segunda medida es muy ruidosa (s_a = 2)", {"sa": 2.0},
                  "VI sigue siendo consistente, pero se dispersa (su rango intercuartílico pasa de 0,20 a 0,38): la "
                  "correlación del instrumento con x es menor y su varianza es inversa al cuadrado de esa correlación.",
                  cadena=["↑s_a", "↓correlación de z con x", "↑varianza de VI", "mismo centro"],
                  fuente=Fuente(1208, "466", 490, "then the IV variance can be much larger than the OLS")),
        Escenario("muestra_grande", "n pasa de 100 a 300", {"n": 300.0},
                  "MCO se concentra en el valor atenuado: la cobertura cae. VI sí aprovecha los datos.",
                  cadena=["↑n", "↓desviación de MCO", "mismo sesgo", "↓cobertura", "VI se acerca a β"],
                  fuente=Fuente(1208, "153", 177, "any bias persists as the sample size grows")),
    ],
    verificaciones=[
        Verificacion("plim de MCO = β·λ", _v_atenuacion),
        Verificacion("el error en y no sesga", _v_error_en_y),
        Verificacion("VI con la segunda medida es consistente", _v_vi),
        Verificacion("con un control la atenuación empeora (9.36)", _v_con_control),
        Verificacion("la regresión directa y la inversa encierran a β", _v_cotas),
    ],
)

"""simuladores/econometria/modelos/nivel_03/r06_variable_omitida.py — sesgo por variable omitida (sección III).

Modelo verdadero y = β₁x₁ + β₂x₂ + u, con x₂ = ρ·x₁ + √(1−ρ²)·v (varianzas unitarias). La regresión corta omite x₂:
  E(b̃₁) = β₁ + β₂·δ,  δ = Cov(x₁, x₂)/Var(x₁) = ρ        (fórmula de la variable omitida)
La larga es insesgada, pero su varianza crece con la colinealidad. La figura enfrenta las dos distribuciones: el alumno
busca cuándo el sesgo cambia el signo y cuándo, pese al sesgo, la corta tiene menos error cuadrático medio.
"""

from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
from modelos.nivel_01.r01_mco_geometria import _GREENE, _mco
import config

_REPS = 3000


@lru_cache(maxsize=32)
def _simular(n, b1, b2, rho, sigma, reps=None, semilla=_mc.SEMILLA + 6):
    """(b̃₁ corta, b₁ larga, ¿cubre el intervalo de la corta?, ¿cubre el de la larga?) por réplica."""
    reps = reps or _mc.reps(_REPS, 3 * n, 600_000)
    rng = np.random.default_rng(semilla)
    x1, v, e = rng.standard_normal((3, reps, n))
    x2 = rho * x1 + np.sqrt(1 - rho * rho) * v
    y = b1 * x1 + b2 * x2 + sigma * e
    x1, x2, y = (m - m.mean(axis=1, keepdims=True) for m in (x1, x2, y))
    s = lambda a, b: np.einsum("ij,ij->i", a, b)  # noqa: E731
    s11, s22, s12, s1y, s2y, syy = s(x1, x1), s(x2, x2), s(x1, x2), s(x1, y), s(x2, y), s(y, y)
    corta = s1y / s11
    ee_c = np.sqrt((syy - corta * s1y) / (n - 2) / s11)
    det = s11 * s22 - s12 ** 2
    larga = (s22 * s1y - s12 * s2y) / det
    g2 = (s11 * s2y - s12 * s1y) / det
    ee_l = np.sqrt((syy - larga * s1y - g2 * s2y) / (n - 3) * s22 / det)
    return corta, larga, np.abs(corta - b1) <= _mc.t_critico(n - 2) * ee_c, np.abs(larga - b1) <= _mc.t_critico(n - 3) * ee_l


def _sim(p):
    return _simular(int(round(p["n"])), p["beta1"], p["beta2"], p["rho"], p["sigma"])


def _teoria(p):
    """(sesgo, desviación de la corta, desviación de la larga): exactas con regresores normales
    (E[1/Sxx] = 1/(n−3) en la corta; 1/(n−4) en la larga, que gasta un grado de libertad más)."""
    n = int(round(p["n"]))
    return (p["beta2"] * p["rho"], np.sqrt((p["sigma"] ** 2 + p["beta2"] ** 2 * (1 - p["rho"] ** 2)) / (n - 3)),
            np.sqrt(p["sigma"] ** 2 / (1 - p["rho"] ** 2) / (n - 4)))


def _resultados(p):
    corta, larga, cub_c, cub_l = _sim(p)
    sesgo, dc, dl = _teoria(p)
    contrario = np.mean(np.sign(corta) != np.sign(p["beta1"])) if p["beta1"] != 0 else 0.0
    return {"sesgo de la corta (simulado)": float(corta.mean() - p["beta1"]), "sesgo de la corta β₂·δ": sesgo,
            "sesgo de la larga (simulado)": float(larga.mean() - p["beta1"]),
            "desviación de la corta": float(corta.std()), "desviación de la larga": float(larga.std()),
            "raíz del ECM de la corta": float(np.sqrt(np.mean((corta - p["beta1"]) ** 2))),
            "raíz del ECM de la larga": float(np.sqrt(np.mean((larga - p["beta1"]) ** 2))),
            "la corta da el signo contrario (%)": 100 * float(contrario),
            "cobertura del intervalo del 95 % de la corta (%)": 100 * float(cub_c.mean())}


def _curvas(p):
    corta, larga, cub_c, cub_l = _sim(p)
    sesgo, dc, dl = _teoria(p)
    a, b = p["beta1"], p["beta1"] + sesgo
    xs = np.linspace(min(a - 3.6 * dl, b - 3.6 * dc), max(a + 3.6 * dl, b + 3.6 * dc), 240)
    puntos = [(a, 0.0, f"$\\beta_1 = {a:.2f}$")]
    if abs(sesgo) > 1e-9:
        puntos.append((b, 0.0, f"$\\beta_1 + \\beta_2\\delta = {b:.2f}$"))
    return {"lineas": {"regresión corta (omite $x_2$)": (xs, _mc.densidad(corta, xs), config.ROJO),
                       "regresión larga": (xs, _mc.densidad(larga, xs), config.AZUL2),
                       "corta según la fórmula": (xs, _mc.normal(xs, b, dc), config.DORADO)},
            "puntos": puntos,
            "anotacion": (f"sesgo $= \\beta_2\\,\\delta = {p['beta2']:.2f} \\times {p['rho']:.2f} = {sesgo:.2f}$\n"
                          f"raíz del ECM: corta {np.sqrt(np.mean((corta - a) ** 2)):.3f};  larga {np.sqrt(np.mean((larga - a) ** 2)):.3f}\n"
                          f"cobertura del 95 %: corta {100 * cub_c.mean():.0f} %;  larga {100 * cub_l.mean():.0f} %")}


def _ecuaciones_calibradas(p):
    sesgo, dc, dl = _teoria(p)
    return [f"y = {p['beta1']:.2f}\\,x_1 + {p['beta2']:.2f}\\,x_2 + u, \\quad \\delta = {p['rho']:.2f}",
            f"E(\\tilde b_1) = {p['beta1']:.2f} + ({p['beta2']:.2f})({p['rho']:.2f}) = {p['beta1'] + sesgo:.3f}",
            f"\\mathrm{{de}}(\\tilde b_1) = {dc:.3f}, \\quad \\mathrm{{de}}(b_1) = {dl:.3f}"]


_P0 = {"beta1": 0.5, "beta2": 1.0, "rho": 0.6, "n": 60.0, "sigma": 1.0}


def _v_formula():
    peor, det = 0.0, []
    for b2, rho in ((1.0, 0.6), (-1.5, 0.6), (1.0, -0.8), (2.0, 0.0)):
        p = dict(_P0, beta2=b2, rho=rho)
        corta = _simular(60, 0.5, b2, rho, 1.0, 20000, 31)[0]
        sesgo, dc, _ = _teoria(p)
        peor = max(peor, abs(corta.mean() - 0.5 - sesgo) / (dc / np.sqrt(20000)))
        det.append(f"({b2:+.1f}; {rho:+.1f}) {corta.mean() - 0.5:+.3f}/{sesgo:+.3f}")
    return peor < 4, "sesgo simulado/β₂δ: " + ", ".join(det) + f" — máximo {peor:.1f} errores estándar"


def _v_signos():
    """Los cuatro casos de la tabla 3.2 de Wooldridge: el signo del sesgo es el de β₂·Corr(x₁, x₂)."""
    ok = all(np.sign(_simular(60, 0.5, b2, rho, 1.0)[0].mean() - 0.5) == np.sign(b2 * rho)
             for b2 in (-1.0, 1.0) for rho in (-0.5, 0.5))
    return ok, "sesgo positivo si β₂ y la correlación tienen el mismo signo, negativo si no (cuatro casos)"


def _v_greene():
    """Identidad muestral con la tabla 3.1 de Greene: 0,184078 = 0,653723 + b₂·δ, omitiendo la tendencia."""
    y, t, g = _GREENE[:, 0], _GREENE[:, 1], _GREENE[:, 2]
    u = np.ones(15)
    b = _mco(np.column_stack([u, g, t]), y)[0]
    corta, delta = _mco(np.column_stack([u, g]), y)[0][1], _mco(np.column_stack([u, g]), t)[0][1]
    return abs(corta - b[1] - b[2] * delta) < 1e-10 and abs(corta - 0.184078) < 2e-6, \
        f"corta {corta:.6f} = {b[1]:.6f} + ({b[2]:.7f})({delta:.4f})"


def _v_varianzas():
    """Desviaciones simuladas frente a las exactas; error relativo de una desviación con R réplicas: 1/√(2R)."""
    p = dict(_P0, n=20.0, rho=0.9)
    corta, larga, cc, cl = _simular(20, 0.5, 1.0, 0.9, 1.0, 20000, 32)
    _s, dc, dl = _teoria(p)
    r1, r2, tol = corta.std() / dc, larga.std() / dl, 4 * 1.15 / np.sqrt(40000)
    ee = _mc.ee_prop(0.95, 20000)
    return abs(r1 - 1) < tol and abs(r2 - 1) < tol and abs(cl.mean() - 0.95) < 4 * ee, \
        f"simulada/exacta: corta {r1:.3f}, larga {r2:.3f} (±{tol:.3f}); cobertura de la larga {cl.mean():.4f} (0,95 ± {4 * ee:.4f})"


def _v_ecm():
    """Con β₂ pequeño frente a su error estándar, la corta (sesgada) tiene menor ECM; con β₂ grande, la larga."""
    r = []
    for b2 in (0.1, 1.0):
        corta, larga, *_ = _simular(30, 0.5, b2, 0.9, 1.0, 20000, 33)
        r.append((np.mean((corta - 0.5) ** 2), np.mean((larga - 0.5) ** 2)))
    return r[0][0] < r[0][1] and r[1][0] > r[1][1], \
        f"ECM corta/larga: β₂ = 0,1: {r[0][0]:.3f}/{r[0][1]:.3f}; β₂ = 1: {r[1][0]:.3f}/{r[1][1]:.3f}"


MODELO = Modelo(
    id="r06", nivel=3, nombre="Variable omitida: la fórmula del sesgo",
    xlabel="Valor estimado de $\\beta_1$", ylabel="Densidad en el muestreo",
    parametros=[
        Parametro("beta1", _P0["beta1"], -2, 2, 0.1, "Efecto verdadero de x₁, β₁", grupo="proceso generador",
                  unidad="u. de y", definicion="efecto que se quiere estimar"),
        Parametro("beta2", _P0["beta2"], -2, 2, 0.1, "Efecto de la omitida, β₂", grupo="variable omitida",
                  unidad="u. de y", definicion="efecto sobre y de la variable que la regresión corta deja fuera"),
        Parametro("rho", _P0["rho"], -0.95, 0.95, 0.05, "Correlación de x₁ con la omitida", grupo="variable omitida",
                  unidad="—", definicion="con varianzas unitarias es también δ, la pendiente de x₂ sobre x₁"),
        Parametro("n", _P0["n"], 10, 200, 5, "Tamaño de la muestra n", grupo="muestra", unidad="observaciones",
                  definicion="observaciones de cada muestra simulada"),
        Parametro("sigma", _P0["sigma"], 0.2, 3, 0.1, "Desviación del error σ", grupo="proceso generador",
                  unidad="u. de y", definicion="desviación del error del modelo verdadero"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si se deja fuera de la regresión algo que también afecta a y, ¿en qué dirección y cuánto se equivoca "
                 "el coeficiente que queda, y lo arregla una muestra más grande?",
        contexto="Es una objeción habitual a un estudio con datos observados: el rendimiento de la educación sin "
                 "medir la capacidad, el efecto del gasto escolar sin medir la pobreza (los ejemplos son de Wooldridge). La "
                 "fórmula, álgebra de regresiones, permite discutir el signo del sesgo aunque la variable no se observe.",
        autores="Fórmula de libro de texto; aquí, la de Wooldridge y la de Greene.",
        supuestos=["El modelo largo está bien especificado y su error no se correlaciona con x₁ ni x₂.",
                   "x₁ y x₂ normales con varianza 1 (para las varianzas exactas).",
                   "Una sola variable omitida y un solo regresor incluido."],
        variables=[("\\tilde b_1", "pendiente de la regresión corta"), ("b_1", "pendiente de la regresión larga"),
                   ("\\delta", "pendiente de x₂ sobre x₁"),
                   ("\\beta_1, \\beta_2, \\rho, \\sigma, n", "proceso generador y muestra — exógenos")],
        ecuaciones=[
            Ecuacion("y = \\beta_0 + \\beta_1 x_1 + \\beta_2 x_2 + u", "modelo verdadero", "el que la regresión corta ignora",
                     Fuente(1208, "78", 102, "true population model has two explanatory variables and an error term"), "(3.40)", relacion="literal"),
            Ecuacion("\\tilde b_1 = b_1 + b_2\\,\\tilde\\delta_1", "identidad muestral",
                     "vale exacta en cualquier muestra; δ₁ es la pendiente de x₂ sobre x₁",
                     Fuente(1208, "69", 93, "is the slope coefficient from the simple regression of xi2 on xi1"), "(3.23)", relacion="literal",
                     notacion="β̃₁ → b̃₁; β̂ → b"),
            Ecuacion("E(\\tilde b_1) = \\beta_1 + \\beta_2\\,\\tilde\\delta_1", "fórmula de la variable omitida",
                     "lo que x₁ recoge por ir con x₂",
                     Fuente(1208, "79", 103, "the bias in this case arises from omitting the explanatory variable x2"), "(3.45)", relacion="literal",
                     notacion="β̃₁ → b̃₁"),
            Ecuacion("\\mathrm{plim}\\, \\tilde b_1 = \\beta_1 + \\beta_2\\,\\delta_1", "en el límite",
                     "δ₁ = Cov(x₁, x₂)/Var(x₁): el sesgo no desaparece con n",
                     Fuente(1208, "153", 177, "denote the simple regression slope estimator"), "(5.5)", relacion="literal",
                     notacion="β̃₁ → b̃₁"),
            Ecuacion("MSE(W) = \\mathrm{Var}(W) + [\\mathrm{Bias}(W)]^2", "error cuadrático medio",
                     "la corta cambia sesgo por varianza",
                     Fuente(1208, "680", 704, "MSE(W) depends on the variance and bias"), "s. n.", relacion="literal",
                     notacion="MSE → ECM"),
        ],
        derivacion=["\\tilde b_1 = \\frac{\\sum \\hat x_1 y}{\\sum \\hat x_1^2}, \\quad \\hat x_1 = x_1 - \\bar x_1",
                    "y = \\beta_0 + \\beta_1 x_1 + \\beta_2 x_2 + u, \\quad \\sum \\hat x_1 = 0, \\; \\sum \\hat x_1x_1 = \\sum \\hat x_1^2",
                    "\\tilde b_1 = \\beta_1 + \\beta_2 \\frac{\\sum \\hat x_1 x_2}{\\sum \\hat x_1^2} + \\frac{\\sum \\hat x_1 u}{\\sum \\hat x_1^2}",
                    "E(\\tilde b_1 | x_1, x_2) = \\beta_1 + \\beta_2\\,\\tilde\\delta_1",
                    "\\mathrm{plim}\\, \\tilde b_1 = \\beta_1 + \\beta_2\\,\\frac{\\mathrm{Cov}(x_1,x_2)}{\\mathrm{Var}(x_1)}"],
        intuicion="x₁ se lleva el crédito (o la culpa) de lo que hace x₂ en la medida en que van juntas. El sesgo es un "
                  "producto: basta que la omitida no importe, o que no se relacione con x₁, para que desaparezca. No "
                  "depende de n: más datos solo estrechan la curva alrededor del valor equivocado.",
        equilibrio="La corta es insesgada solo si β₂ = 0 o δ = 0. Dados los regresores, si |β₂| es menor que la desviación con "
                   "que se estimaría, omitirla reduce el ECM (se prueba en r10).",
        limitaciones=["Con varios regresores el sesgo depende de correlaciones parciales y su signo no es obvio.",
                      "Incluir de más no sesga, pero infla la varianza (r10).",
                      "Controlar una variable que es consecuencia de x₁ también sesga: la fórmula no elige controles.",
                      "Calibración ilustrativa con varianzas unitarias."],
        evolucion="Es FWL (r02) leído al revés. Si la omitida no se puede observar, hace falta un instrumento (r16), "
                  "datos de panel o un experimento.",
        fuentes=[Fuente(955, "56", 98, "The well-known result is the omitted variable formula",
                        "E[b₁|X] = β₁ + P₁.₂β₂ (4-10)"),
                 Fuente(1208, "79", 103, "the bias in this case arises from omitting the explanatory variable x2",
                        "ecuación (3.46) y los dos casos sin sesgo"),
                 Fuente(1208, "78", 102, "omitting an important variable is an example of misspecification",
                        "el planteamiento del modelo subespecificado")],
        graficos=[
            FuenteGrafica("deriva", Fuente(1208, "79", 103, "the bias in this case arises from omitting the explanatory variable x2"), "(3.45)",
                          "valor del estimador en el horizontal, densidad en el vertical",
                          "las densidades simuladas de la regresión larga y de la corta, y la normal centrada en (3.45); es la forma de la "
                          "figura C.1 (1208, p. 677), que dibuja un estimador insesgado y otro sesgado cualesquiera",
                          [1208, 955, 1674, 319, 865, 455]),
        ],
    ),
    escenarios=[
        Escenario("sin_correlacion", "x₁ y la omitida no se correlacionan (ρ = 0)", {"rho": 0.0},
                  "Las dos distribuciones quedan centradas en β₁; la corta es más ancha, porque el efecto de x₂ "
                  "pasa al error.",
                  cadena=["ρ = 0", "δ = 0", "sesgo = 0", "x₂ queda en el error", "↑varianza de la corta"],
                  fuente=Fuente(1208, "79", 103, "we have the important conclusion that, if x1 and x2 are uncorrelated in the sample")),
        Escenario("efecto_que_no_existe", "el efecto verdadero es nulo (β₁ = 0; β₂ = −1; ρ = −0,6)", {"beta1": 0.0, "beta2": -1.0, "rho": -0.6},
                  "Con los dos signos negativos el sesgo es positivo: la regresión corta halla un efecto de 0,6 "
                  "donde no hay ninguno. Es el caso del gasto por alumno cuando se omite la pobreza del distrito.",
                  cadena=["β₂ < 0 y δ < 0", "sesgo β₂δ > 0", "la corta se centra en 0,6", "efecto aparente de algo que no actúa"],
                  fuente=Fuente(1208, "80", 104, "It could be that the true effect of spending is zero")),
        Escenario("muestra_grande", "n pasa de 60 a 200", {"n": 200.0},
                  "La curva de la corta se estrecha, pero no se mueve: su intervalo cubre menos todavía (del 7 % al 0 %). El "
                  "sesgo no es un problema de tamaño de muestra.",
                  cadena=["↑n", "↓varianza", "mismo sesgo", "↓cobertura"],
                  fuente=Fuente(1208, "154", 178, "not go away by adding more observations to the")),
        Escenario("omitir_conviene", "omitida poco importante y muy colineal, con n pequeño (β₂ = 0,1; ρ = 0,95; n = 30)", {"beta2": 0.1, "rho": 0.95, "n": 30.0},
                  "El sesgo es pequeño y la larga es muy imprecisa: la corta, sesgada, queda más cerca de β₁ en "
                  "promedio.",
                  cadena=["↓β₂", "↓sesgo", "↑ρ", "↑varianza de la larga", "ECM de la corta < ECM de la larga"],
                  fuente=Fuente(340, "186", 200, "there is a justification for omitting a variable to enhance the precision of those remaining")),
    ],
    verificaciones=[
        Verificacion("sesgo simulado = β₂·δ", _v_formula),
        Verificacion("signos de la tabla 3.2 de Wooldridge", _v_signos),
        Verificacion("identidad con los datos de Greene", _v_greene),
        Verificacion("varianzas exactas y cobertura de la larga", _v_varianzas),
        Verificacion("cuándo omitir reduce el ECM", _v_ecm),
    ],
)

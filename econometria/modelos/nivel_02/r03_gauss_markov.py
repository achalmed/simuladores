"""simuladores/econometria/modelos/nivel_02/r03_gauss_markov.py — teorema de Gauss-Markov (sección II).

y_i = β·x_i + u_i (recta por el origen, x_i > 0 fijos), E(u_i) = 0, Var(u_i) = σ²·x_i^(2γ). Cuatro estimadores de β:
  MCO               Σx·y / Σx²            (lineal, insesgado)
  razón de medias   ȳ / x̄                 (lineal, insesgado)
  media de razones  (1/n)·Σ(y/x)          (lineal, insesgado)
  DAM               mediana ponderada de y/x con pesos x (mínimas desviaciones absolutas; NO es lineal)
Con γ = 0 gana MCO (Gauss-Markov). Con γ = ½ el mejor lineal insesgado es la razón de medias y con γ = 1 la media de
razones: cada uno es MCO de las variables ponderadas. Con errores de colas pesadas, un estimador no lineal (DAM) le gana
a MCO aunque se cumplan los supuestos del teorema: «mejor» solo lo es entre los lineales insesgados.
"""

from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_BETA, _REPS, _PCONT = 1.0, 3000, 0.10


def _diseno(p):
    n = int(round(p["n"]))
    x = np.linspace(1.0, p["xmax"], n)
    return x, p["sigma"] * (x / np.sqrt(np.mean(x ** 2))) ** p["gamma"]


def _errores(n, c, reps, semilla=_mc.SEMILLA + 3):
    """Errores de media 0 y varianza 1: normal contaminada (10 % con desviación c veces mayor); c = 1 es la normal."""
    rng = np.random.default_rng(semilla)
    e = rng.standard_normal((reps, n))
    e *= np.where(rng.random((reps, n)) < _PCONT, c, 1.0)
    return e / np.sqrt(1 - _PCONT + _PCONT * c * c)


def _dam(x, Y):
    """Mediana ponderada de y/x con pesos x: minimiza Σ|y − b·x| (recta por el origen)."""
    r = Y / x
    orden = np.argsort(r, axis=1)
    r = np.take_along_axis(r, orden, axis=1)
    acum = np.cumsum(x[orden], axis=1)
    k = np.argmax(acum >= 0.5 * x.sum(), axis=1)
    return r[np.arange(len(r)), k]


def _pesos(x):
    """Pesos c_i de los tres estimadores lineales: b = Σ c_i·y_i."""
    return {"MCO": x / np.sum(x * x), "razón de medias": np.full_like(x, 1 / np.sum(x)), "media de razones": 1 / (len(x) * x)}


@lru_cache(maxsize=32)
def _simular(n, xmax, gamma, sigma, c, reps=_REPS, semilla=_mc.SEMILLA + 3):
    x, s = _diseno({"n": n, "xmax": xmax, "gamma": gamma, "sigma": sigma})
    Y = _BETA * x + s * _errores(int(round(n)), c, reps, semilla)
    est = {k: Y @ w for k, w in _pesos(x).items()}
    est["DAM"] = _dam(x, Y)
    return est


def _sim(p):
    return _simular(p["n"], p["xmax"], p["gamma"], p["sigma"], p["c"])


def _desviaciones(p):
    """Desviaciones exactas de los lineales: √Σ c_i²·σ_i², y la cota de MCG."""
    x, s = _diseno(p)
    return {k: float(np.sqrt(np.sum((w * s) ** 2))) for k, w in _pesos(x).items()}, float(np.sum((x / s) ** 2) ** -0.5)


def _resultados(p):
    de, cota = _desviaciones(p)
    est = _sim(p)
    return {"desviación exacta de MCO": de["MCO"], "desviación exacta de la razón de medias": de["razón de medias"],
            "desviación exacta de la media de razones": de["media de razones"],
            "mínima desviación de un lineal insesgado (MCG)": cota,
            "desviación simulada de MCO": float(np.std(est["MCO"])), "desviación simulada de DAM": float(np.std(est["DAM"])),
            "sesgo simulado de MCO": float(np.mean(est["MCO"]) - _BETA),
            "eficiencia de MCO frente al mejor lineal (%)": 100 * (cota / de["MCO"]) ** 2,
            "eficiencia de DAM frente a MCO (%)": float(100 * np.var(est["MCO"]) / np.var(est["DAM"]))}


def _curvas(p):
    de, cota = _desviaciones(p)
    est = _sim(p)
    a = 3.3 * max(de["MCO"], min(de["media de razones"], 1.6 * de["MCO"]))
    xs = np.linspace(_BETA - a, _BETA + a, 220)
    colores = {"MCO": config.AZUL2, "razón de medias": config.VERDE, "media de razones": config.ROJO, "DAM": config.MORADO}
    nombre = {"DAM": "DAM (no lineal)"}
    gana = min(de, key=de.get)
    return {"lineas": {nombre.get(k, k): (xs, _mc.densidad(v, xs), colores[k]) for k, v in est.items()},
            "puntos": [(_BETA, 0.0, f"$\\beta = {_BETA:.0f}$")],
            "anotacion": (f"mejor lineal de los tres: {gana}\n"
                          f"eficiencia de MCO: {100 * (cota / de['MCO']) ** 2:.0f} % del mejor lineal posible\n"
                          f"DAM frente a MCO: {100 * np.var(est['MCO']) / np.var(est['DAM']):.0f} %")}


def _ecuaciones_calibradas(p):
    de, cota = _desviaciones(p)
    s2, sxx = p["sigma"] ** 2, float(np.sum(_diseno(p)[0] ** 2))
    return [f"y_i = {_BETA:.0f}\\,x_i + u_i, \\quad \\mathrm{{Var}}(u_i) \\propto x_i^{{{2 * p['gamma']:.2f}}}, \\quad n = {int(round(p['n']))}",
            f"\\mathrm{{de}}(b_{{MCO}}) = {de['MCO']:.4f}, \\quad \\mathrm{{de}}(\\bar y/\\bar x) = {de['razón de medias']:.4f}",
            f"\\mathrm{{de}}(\\overline{{y/x}}) = {de['media de razones']:.4f}, \\quad \\mathrm{{de}}_{{min}} = {cota:.4f}",
            f"\\sqrt{{\\sigma^2/\\sum x_i^2}} = \\sqrt{{{s2:.2f}/{sxx:.1f}}} = {np.sqrt(s2 / sxx):.4f} \\quad (\\mathrm{{es}}\\; \\mathrm{{de}}(b_{{MCO}})\\; \\mathrm{{si}}\\; \\gamma = 0)"]


_P0 = {"n": 25.0, "xmax": 8.0, "gamma": 0.0, "sigma": 1.0, "c": 1.0}


def _v_insesgados():
    """Los tres lineales cumplen Σc_i·x_i = 1 (insesgadez exacta) y su media simulada lo confirma."""
    x, _s = _diseno(_P0)
    peor = max(abs(float(w @ x) - 1) for w in _pesos(x).values())
    est, de = _simular(25.0, 8.0, 1.0, 1.0, 4.0, 20000, 5), _desviaciones(dict(_P0, gamma=1.0))[0]
    z = max(abs(est[k].mean() - _BETA) / (de[k] / np.sqrt(20000)) for k in de)
    return peor < 1e-12 and z < 4, f"Σc·x = 1 (error {peor:.0e}); sesgo simulado máximo {z:.1f} errores estándar (20 000 réplicas)"


def _v_varianza():
    """Desviación simulada frente a la exacta √Σc²σ²; tolerancia 4·de/√(2R) ampliada por la curtosis de la contaminación."""
    p = dict(_P0, gamma=0.7, c=3.0)
    est, (de, _cota) = _simular(25.0, 8.0, 0.7, 1.0, 3.0, 20000, 6), _desviaciones(p)
    razon = {k: float(np.std(est[k]) / de[k]) for k in de}
    tol = 4 / np.sqrt(2 * 20000) * 1.15
    return all(abs(v - 1) < tol for v in razon.values()), \
        "simulada/exacta: " + "; ".join(f"{k} {v:.3f}" for k, v in razon.items()) + f" (tolerancia ±{tol:.3f})"


def _v_gauss_markov():
    """Con γ = 0: 2000 estimadores lineales insesgados al azar, c = c_MCO + d con d'x = 0; ninguno tiene menor varianza."""
    x, s = _diseno(_P0)
    w = _pesos(x)["MCO"]
    D = np.random.default_rng(7).standard_normal((2000, len(x))) * w.std()
    D -= np.outer(D @ x / (x @ x), x)
    var = np.sum(((w + D) * s) ** 2, axis=1)
    base = float(np.sum((w * s) ** 2))
    pitagoras = np.abs(var - base - np.sum((D * s) ** 2, axis=1)).max()
    return var.min() > base and pitagoras < 1e-12, \
        f"Var mínima de 2000 lineales insesgados {var.min():.5f} > Var(MCO) = {base:.5f}; Var = Var(MCO) + σ²d'd exacto"


def _v_quien_gana():
    """Con γ = 0, ½ y 1 alcanzan la cota de MCG, en ese orden, MCO, la razón de medias y la media de razones."""
    peor = 0.0
    for g, k in ((0.0, "MCO"), (0.5, "razón de medias"), (1.0, "media de razones")):
        de, cota = _desviaciones(dict(_P0, gamma=g))
        peor = max(peor, abs(de[k] / cota - 1))
    return peor < 1e-12, f"γ = 0: MCO; γ = ½: ȳ/x̄; γ = 1: media de y/x — cada uno iguala la cota (error {peor:.0e})"


def _v_dam():
    """DAM minimiza Σ|y − bx| (malla) y, con normalidad, su eficiencia asintótica es 2/π = 63,7 %; con colas supera el 100 %."""
    x, _s = _diseno(_P0)
    Y = _BETA * x + _errores(25, 5.0, 200, 8)
    d = _dam(x, Y)
    malla = np.linspace(-0.5, 2.5, 3001)
    sup = all(np.abs(Y[i] - d[i] * x).sum() <= np.abs(Y[i][:, None] - x[:, None] * malla).sum(axis=0).min() + 1e-9 for i in range(200))
    R, n = 6000, 201
    xg = np.linspace(1, 8, n)
    def efic(c):
        Yg = _BETA * xg + _errores(n, c, R, 9)
        return float(np.var(Yg @ _pesos(xg)["MCO"]) / np.var(_dam(xg, Yg)))
    en, ec = efic(1.0), efic(5.0)
    teo = 2 / np.pi
    f0 = (1 - _PCONT + _PCONT / 5) * np.sqrt(1 - _PCONT + _PCONT * 25) / np.sqrt(2 * np.pi)
    tol = 4 * np.sqrt(2 * 2 / R)                                   # razón de dos varianzas con R réplicas (cota, sin correlación)
    return sup and abs(en - teo) < tol * teo and abs(ec - 4 * f0 ** 2) < tol * 4 * f0 ** 2 and ec > 1, \
        f"eficiencia de DAM: normal {en:.3f} (2/π = {teo:.3f}); contaminada {ec:.2f} (4σ²f(0)² = {4 * f0 ** 2:.2f}); n = {n}"


MODELO = Modelo(
    id="r03", nivel=2, nombre="Gauss-Markov: cuándo MCO es el mejor y cuándo deja de serlo",
    xlabel="Valor estimado de $\\beta$", ylabel="Densidad en el muestreo",
    parametros=[
        Parametro("n", _P0["n"], 10, 60, 1, "Tamaño de la muestra n", grupo="muestra", unidad="observaciones",
                  definicion="observaciones de cada muestra simulada"),
        Parametro("xmax", _P0["xmax"], 2, 15, 0.5, "Valor más grande de x", grupo="muestra", unidad="u. de x",
                  definicion="los x son fijos e igualmente espaciados entre 1 y este valor"),
        Parametro("gamma", _P0["gamma"], 0, 1.5, 0.1, "Heterocedasticidad γ", grupo="error", unidad="—",
                  definicion="la desviación del error crece como x elevado a γ; 0 es homocedasticidad"),
        Parametro("c", _P0["c"], 1, 8, 0.5, "Colas del error c", grupo="error", unidad="veces",
                  definicion="uno de cada diez errores tiene una desviación c veces mayor; 1 es la normal"),
        Parametro("sigma", _P0["sigma"], 0.3, 3, 0.1, "Desviación del error σ", grupo="error", unidad="u. de y",
                  definicion="desviación del error en el valor cuadrático medio de x"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si hay infinitos estimadores insesgados de una pendiente, ¿por qué usar mínimos cuadrados y bajo qué "
                 "condiciones otro lo hace mejor?",
        contexto="El teorema une dos trabajos: el de Gauss sobre mínimos cuadrados (1821) y el de Markov sobre la "
                 "varianza mínima (1900). Dice que mínimos cuadrados tiene la menor varianza entre los estimadores lineales "
                 "insesgados, sin suponer normalidad. Aitken (1935) dio el estimador general, en que los pesos dependen "
                 "de la matriz de varianzas del error.",
        autores="Gauss (1821); Markov (1900); Aitken (1935).",
        supuestos=["Modelo lineal en β, con x fijos y sin error de medición.",
                   "E(u) = 0 y errores no correlacionados.",
                   "Homocedasticidad (γ = 0): es el supuesto que el deslizador rompe.",
                   "La normalidad no hace falta para el teorema."],
        variables=[("b", "estimador de β, endógeno al muestreo"),
                   ("c_i", "pesos de un estimador lineal"),
                   ("\\gamma, c, \\sigma", "forma, colas y tamaño del error — exógenos"),
                   ("x_i, n", "diseño — exógenos")],
        ecuaciones=[
            Ecuacion("y_i = \\beta\\,x_i + u_i", "regresión a través del origen",
                     "un solo coeficiente: la recta pasa por el origen",
                     Fuente(865, "147", 171, "el término del intercepto está ausente o es cero"), "(6.1.1)", relacion="literal",
                     notacion="β₂ → β; X, Y → x, y"),
            Ecuacion("b = \\frac{\\sum x_iy_i}{\\sum x_i^2}", "MCO", "pesa más las observaciones con x grande",
                     Fuente(865, "149", 173, "Ahora aplicamos el método MCO a"), "(6.1.6)", relacion="literal",
                     notacion="β̂₂ → b"),
            Ecuacion("\\mathrm{var}(b) = \\frac{\\sigma^2}{\\sum x_i^2}", "varianza de MCO", "con errores homocedásticos",
                     Fuente(865, "149", 173, "se obtienen las siguientes fórmulas para"), "(6.1.7)", relacion="literal",
                     notacion="β̂₂ → b"),
            Ecuacion("b = \\frac{\\bar y}{\\bar x}", "razón de medias",
                     "MCO ponderado cuando la varianza del error es proporcional a x",
                     Fuente(865, "394", 418, "simplemente la razón de las medias de las variables dependiente y explicativa"), "(11.6.8b)", relacion="literal"),
            Ecuacion("\\frac{y_i}{x_i} = \\beta_1\\,\\frac{1}{x_i} + \\beta_2 + v_i", "transformación si var(u) es proporcional a x²",
                     "sin ordenada (β₁ = 0), MCO sobre y/x es la media de las razones",
                     Fuente(865, "392", 416, "se puede transformar el modelo original de la siguiente manera"), "(11.6.6)", relacion="literal",
                     notacion="aquí β₁ = 0 y β₂ → β"),
            Ecuacion("\\min_{b} \\sum |y_i - b\\,x_i|", "mínimas desviaciones absolutas (DAM)",
                     "un competidor no lineal: pesa menos los errores grandes",
                     Fuente(1208, "300", 324, "minimize the sum of the absolute values of the residuals"), "(9.45)", relacion="algebra",
                     pasos="de (9.45), el mínimo de Σ|y − b₀ − b₁x₁ − … − b_k x_k|, con un solo regresor y sin ordenada: b₀ = 0 y k = 1",
                     notacion="b₁ → b"),
            Ecuacion("\\mathrm{Var}[b_0|X] = \\sigma^2(X'X)^{-1} + \\sigma^2DD'", "Gauss-Markov",
                     "cualquier desvío D de los pesos de MCO añade varianza",
                     Fuente(955, "60", 102, "the conditional covariance matrix of b0 equals that of b plus"), "s. n.", relacion="literal"),
        ],
        derivacion=["b_0 = \\sum c_i y_i = \\beta \\sum c_i x_i + \\sum c_i u_i \\;\\Rightarrow\\; \\sum c_i x_i = 1",
                    "c_i = \\frac{x_i}{\\sum x^2} + d_i, \\quad \\sum d_i x_i = 0",
                    "\\sum c_i^2 = \\frac{1}{\\sum x^2} + 2\\,\\frac{\\sum d_i x_i}{\\sum x^2} + \\sum d_i^2",
                    "\\mathrm{Var}(b_0) = \\sigma^2\\left(\\frac{1}{\\sum x^2} + \\sum d_i^2\\right) \\geq \\mathrm{Var}(b)",
                    "\\sigma_i^2 \\propto x_i^{2\\gamma}: \\; \\min_c \\sum c_i^2\\sigma_i^2 \\; \\mathrm{con}\\; \\sum c_ix_i = 1 \\;\\Rightarrow\\; c_i \\propto x_i/\\sigma_i^2",
                    "\\gamma = \\frac{1}{2}: \\; b = \\bar y/\\bar x; \\quad \\gamma = 1: \\; c_i = \\frac{1}{n x_i}, \\; b = \\frac{1}{n}\\sum y_i/x_i"],
        intuicion="MCO da más peso a las observaciones con x grande porque ahí la recta se ve mejor. Es lo justo si todas "
                  "son igual de ruidosas. Si el ruido crece con x, confía demasiado en las peores; y si de vez en cuando "
                  "aparece un error enorme, cualquier promedio lineal lo absorbe entero, mientras la mediana lo ignora.",
        equilibrio="Entre los lineales insesgados el mejor es siempre único: MCO con errores esféricos, MCG en general. "
                   "Fuera de esa clase el teorema no elige.",
        limitaciones=["El teorema compara varianzas de estimadores insesgados: uno sesgado puede tener menor error medio.",
                      "La eficiencia de DAM depende de la forma del error; la contaminación del 10 % es ilustrativa.",
                      "MCG exige conocer γ; estimarlo lleva a MCG factible (r13).",
                      "Un solo regresor y recta por el origen, para que los tres pesos se vean a mano."],
        evolucion="Parte de r01. El error heterocedástico se trata con errores robustos en r12 y con MCG en r13; la "
                  "distribución normal que usa la inferencia está en r04 y r05.",
        fuentes=[Fuente(955, "60", 102, "is the minimum variance linear unbiased estimator of",
                        "teorema 4.2 y su prueba con C = (X'X)⁻¹X' + D"),
                 Fuente(1208, "90", 114, "OLS no longer has the smallest variance among linear unbiased",
                        "qué pasa si falla la homocedasticidad"),
                 Fuente(1674, "91", 100, "is the best choice among linear unbiased",
                        "el mejor lineal con errores homocedásticos y, con D, el de MCG"),
                 Fuente(955, "71", 113, "least squares is not the only available estimator",
                        "DAM frente a MCO (ejemplo 4.5) y su razón de varianzas"),
                 Fuente(865, "71", 95, "el método de Gauss de mínimos cuadrados antecede (1821) al de Markov",
                        "los años de Gauss y de Markov"),
                 Fuente(955, "265", 307, "This estimator is the generalized least squares", "el estimador de Aitken (1935)")],
        graficos=[
            FuenteGrafica("reproduce", Fuente(865, "72", 96, "Distribución muestral del estimador de MCO"), "FIGURA 3.7",
                          "valor del estimador en el horizontal, densidad en el muestreo en el vertical",
                          "el panel c: la densidad de MCO y las de estimadores alternos centradas en el mismo valor; los "
                          "alternos son la razón de medias (11.6.8b), la media de razones (11.6.6) y DAM (9.45)"),
        ],
    ),
    escenarios=[
        Escenario("heterocedastico", "la desviación crece en proporción a x (γ = 1)", {"gamma": 1.0},
                  "El mejor lineal pasa a ser la media de razones: pondera por igual cada y/x, que ahora tienen "
                  "todas la misma precisión. MCO sigue insesgado pero desperdicia información.",
                  cadena=["var(u) ∝ x²", "x grande = observación ruidosa", "MCO le da mucho peso", "↑Var(MCO)", "gana la media de razones"],
                  fuente=Fuente(865, "392", 416, "podemos aplicar MCO a la ecuación transformada")),
        Escenario("raiz", "la varianza crece en proporción a x (γ = 0,5)", {"gamma": 0.5},
                  "La razón de medias, ȳ/x̄, es el mejor lineal: es MCO sobre las variables divididas por la raíz "
                  "de x.",
                  cadena=["var(u) ∝ x", "pesos óptimos 1/x", "Σy/Σx", "gana la razón de medias"],
                  fuente=Fuente(865, "393", 417, "La varianza del error es proporcional a Xi. La transformación de raíz cuadrada")),
        Escenario("colas_pesadas", "uno de cada diez errores tiene cinco veces más desviación (c = 5)", {"c": 5.0},
                  "Se cumplen todos los supuestos de Gauss-Markov y MCO es el mejor de los tres lineales, pero DAM,"
                  " que no es lineal, tiene menos varianza: las colas pesadas son su terreno.",
                  cadena=["↑c", "errores enormes ocasionales", "un promedio los absorbe", "la mediana no", "DAM más eficiente que MCO"],
                  fuente=Fuente(955, "71", 113, "has thicker tails than the normal")),
    ],
    verificaciones=[
        Verificacion("los tres lineales son insesgados", _v_insesgados),
        Verificacion("desviación simulada = √Σc²σ²", _v_varianza),
        Verificacion("Gauss-Markov: ningún lineal insesgado mejora a MCO (γ = 0)", _v_gauss_markov),
        Verificacion("quién alcanza la cota de MCG según γ", _v_quien_gana),
        Verificacion("DAM: mínimo por búsqueda y eficiencia asintótica", _v_dam),
    ],
)

"""simuladores/estadistica/modelos/nivel_02/e31_curtosis.py — la curtosis (sección II, tema 31).

La segunda medida de forma: cuán PESADAS son las colas de la distribución —es
decir, cuán frecuentes son los valores extremos—. Es el cuarto momento
estandarizado, κ = E[(X−μ)⁴]/σ⁴; se resta 3 (el de la normal) para obtener el
EXCESO de curtosis γ₂ = κ − 3, que algunos textos (Blitzstein y Hwang, Larsen y
Marx) llaman curtosis a secas. Exceso > 0 = colas PESADAS (leptocúrtica); exceso
< 0 = colas ligeras (platicúrtica). El modelo compara una t de Student
estandarizada a varianza 1 con la normal: el exceso de la t es 6/(ν − 4) y solo
existe si ν > 4 (con ν ≤ 4 el cuarto momento es infinito y la curtosis de una
muestra no estima nada: crece con la muestra). Por eso ν empieza en 4,5.
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

_N = 20000                                           # muestra fija, para ver lo inestable que es la curtosis muestral


def _escala(df):
    """Desviación de la t con df grados de libertad: √(df/(df−2)); dividir entre ella deja la varianza en 1."""
    return math.sqrt(df / (df - 2))


def _kappa(df):
    """Curtosis exacta de la t (df > 4): 3 + 6/(df − 4)."""
    return 3 + 6 / (df - 4)


def _cola(df, k=3.0):
    """P(|X| > k) de la t estandarizada (k en desviaciones), exacta."""
    return 2 * D.cdf_t(-k * _escala(df), df)


def _muestral(df, n=_N, semilla=11):
    x = np.random.default_rng(semilla).standard_t(float(df), n)
    z = (x - x.mean()) / x.std()
    return float(np.mean(z ** 4))


def _densidad(x, df):
    return _escala(df) * D.pdf_t(np.asarray(x, float) * _escala(df), df)


_P_NORMAL = 2 * D.cdf_normal(-3.0)                   # 0,0027


def _curvas(p):
    df = float(p["df"])
    x = np.linspace(-6, 6, 321)
    return {"lineas": {f"t de Student, ν = {df:g} (varianza 1)": (x, _densidad(x, df), config.AZUL2),
                       "normal (referencia, κ = 3)": (x, D.normal(x), config.GRIS)},
            "puntos": [(3.0, float(_densidad(3.0, df)), "+3σ"), (-3.0, float(_densidad(-3.0, df)), "−3σ")],
            "anotacion": (f"κ = {_kappa(df):.2f}  (exceso {_kappa(df) - 3:+.2f})\n"
                          f"P(|X| > 3σ) = {100 * _cola(df):.2f}%  (normal: 0.27%)\n"
                          f"κ de una muestra de {_N}: {_muestral(df):.1f}")}


def _resultados(p):
    df = float(p["df"])
    return {"grados de libertad ν": df,
            "curtosis κ = E[(X−μ)⁴]/σ⁴": _kappa(df),
            "exceso de curtosis γ₂ = κ − 3": _kappa(df) - 3,
            f"curtosis de una muestra de {_N}": _muestral(df),
            "P(|z| > 3) en la t estandarizada (%)": 100 * _cola(df),
            "P(|z| > 3) en una normal (%)": 100 * _P_NORMAL,
            "veces más eventos extremos que la normal": _cola(df) / _P_NORMAL}


def _ecuaciones_calibradas(p):
    df = float(p["df"])
    return [f"\\kappa = \\frac{{E[(X-\\mu)^4]}}{{\\sigma^4}} = 3 + \\frac{{6}}{{{df:g}-4}} = {_kappa(df):.2f}",
            f"\\gamma_2 = \\kappa - 3 = {_kappa(df) - 3:+.2f} > 0 \\Rightarrow \\text{{colas más pesadas que la normal}}"]


_P0 = {"df": 5.0}


def _momento4(df, M):
    """∫ z⁴ f(z) dz en [−M, M] de la t estandarizada, por Simpson tras el cambio z = sinh(u) (densa en las colas)."""
    u = np.linspace(0, math.asinh(M), 40001)
    y = np.sinh(u) ** 4 * _densidad(np.sinh(u), df) * np.cosh(u)
    h = u[1] - u[0]
    return 2 * float(h / 3 * (y[0] + y[-1] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum()))


def _v_normal_curtosis_tres():
    z = np.linspace(-12, 12, 24001)
    k_n = float(np.sum(z ** 4 * D.normal(z)) * (z[1] - z[0]))
    return abs(k_n - 3) < 1e-9 and abs(_kappa(200.0) - 3) < 0.04, \
        (f"la integral de z⁴φ(z) da {k_n:.6f} = 3 y la t con ν = 200 da {_kappa(200.0):.3f}: la NORMAL es la referencia; "
         "el exceso mide cuánto más pesadas son las colas que las de una normal")


def _v_colas_pesadas():
    peor = max(abs(_momento4(df, 1e7 if df < 8 else 1e5) / _kappa(df) - 1) for df in (6.0, 8.0, 12.0, 30.0))
    return peor < 1e-4, \
        (f"el exceso de la t es 6/(ν−4): la integral numérica del cuarto momento coincide con la fórmula en ν = 6, 8, 12 "
         f"y 30 (error relativo máximo {peor:.0e})")


def _v_no_existe():
    crece = [_momento4(3.0, M) for M in (1e2, 1e3, 1e4)]
    razon = crece[2] / crece[1]
    return crece[0] < crece[1] < crece[2] and 8 < razon < 12, \
        (f"con ν = 3 el cuarto momento NO existe: truncado en 10², 10³ y 10⁴ vale {crece[0]:.0f}, {crece[1]:.0f} y "
         f"{crece[2]:.0f} (se multiplica por {razon:.1f}, como M) — la «curtosis» de una muestra de esa t no estima nada")


def _v_mas_eventos_extremos():
    x = np.random.default_rng(12).standard_t(5.0, 200000) / _escala(5.0)
    f = float(np.mean(np.abs(x) > 3))
    ee = math.sqrt(_cola(5.0) * (1 - _cola(5.0)) / len(x))
    return abs(f - _cola(5.0)) < 4 * ee and _cola(5.0) > 3 * _P_NORMAL, \
        (f"con ν = 5, P(|X| > 3σ) = {100 * _cola(5.0):.2f}% (simulado {100 * f:.2f}%) frente a 0,27% en la normal "
         f"({_cola(5.0) / _P_NORMAL:.1f} veces): suponer normalidad SUBESTIMA los eventos extremos")


def _v_cuarto_momento():
    # valores publicados del exceso: uniforme −6/5, exponencial 6 (Blitzstein y Hwang, fig. 6.6)
    u = (np.arange(200000) + 0.5) / 200000
    def exceso(x):
        z = (x - x.mean()) / x.std()
        return float(np.mean(z ** 4)) - 3
    e_u, e_e = exceso(u), exceso(-np.log(u))
    return abs(e_u + 1.2) < 1e-6 and abs(e_e - 6) < 0.05, \
        (f"la definición reproduce los excesos conocidos: uniforme {e_u:.3f} (−6/5, colas ligeras) y exponencial "
         f"{e_e:.2f} (6, cola pesada)")


MODELO = Modelo(
    id="e31", nivel=2,
    nombre="La curtosis (colas pesadas)",
    xlabel="valor (en desviaciones)", ylabel="densidad",
    parametros=[
        Parametro("df", _P0["df"], 4.5, 200.0, 0.5, "Grados de libertad de la t (colas)", grupo="descriptiva",
                  definicion="ν cerca de 4 → colas muy pesadas (κ alta); ν grande → normal (κ = 3); con ν ≤ 4 la curtosis no existe"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Dos distribuciones con la misma media y desviación, ¿pueden diferir en algo peligroso? (Sí: en cuántos extremos producen.)",
        variables=[("κ", "curtosis = E[(X−μ)⁴]/σ⁴ (cuarto momento estandarizado)"),
                   ("γ₂ = κ − 3", "exceso de curtosis: cuánto más pesadas que las de la normal"),
                   ("colas", "pesadas (leptocúrtica) o ligeras (platicúrtica)")],
        derivacion=["\\kappa = \\frac{E[(X-\\mu)^4]}{\\sigma^4} \\;(\\text{4º momento estandarizado})",
                    "\\text{normal: } \\kappa = 3 \\Rightarrow \\gamma_2 = \\kappa - 3",
                    "\\text{t de Student (integrando } f_T\\text{): } E[T^2] = \\frac{\\nu}{\\nu-2}, \\quad E[T^4] = \\frac{3\\nu^2}{(\\nu-2)(\\nu-4)} \\;\\text{ si } \\nu > 4",
                    "\\kappa = \\frac{E[T^4]}{E[T^2]^2} = \\frac{3(\\nu-2)}{\\nu-4} = 3 + \\frac{6}{\\nu-4} \\;\\Rightarrow\\; \\gamma_2 = \\frac{6}{\\nu-4}",
                    "\\text{exceso} > 0 : \\text{colas PESADAS (más extremos)}",
                    "\\text{exceso} < 0 : \\text{colas ligeras}"],
        contexto=("La curtosis mide algo que ni el centro, ni la dispersión, ni la asimetría capturan: cuán PESADAS son"
                  " las colas, es decir, con qué frecuencia aparecen valores extremos. Para una misma varianza, ¿la "
                  "variabilidad viene de unos pocos eventos raros y enormes o de muchas desviaciones moderadas? La "
                  "curtosis es el cuarto momento estandarizado, κ = E[(X−μ)⁴]/σ⁴; elevar las desviaciones a la CUARTA "
                  "potencia amplifica los valores lejanos todavía más que el cuadrado de la varianza, así que la "
                  "dominan los extremos. La normal tiene κ = 3, y por eso se define el EXCESO γ₂ = κ − 3: cuánto más (o"
                  " menos) pesadas son las colas que las de una normal. Un exceso positivo (distribución LEPTOCÚRTICA) "
                  "significa colas pesadas: los eventos extremos son más frecuentes de lo que la normal predice. Un "
                  "exceso negativo (platicúrtica) significa colas ligeras: la uniforme, que no tiene colas. La lección "
                  "práctica es de gestión de riesgo: los retornos de muchos activos financieros tienen una cola "
                  "izquierda pesada, por crisis raras y severas, y no contar con ellas puede ser desastroso; Blitzstein"
                  " y Hwang ponen como ejemplo la crisis de 2008. Por eso se usan distribuciones de colas pesadas, como"
                  " la t de Student, en lugar de la cómoda normal. Nota: no todos los textos leen igual la curtosis. "
                  "Larsen y Marx la presentan, para ciertas densidades, como medida de apuntamiento; pero la cuarta "
                  "potencia la domina el peso de los extremos, y así la leen Blitzstein y Hwang."),
        autores="El exceso y su lectura por las colas: Blitzstein y Hwang; la lectura clásica como apuntamiento: Larsen y Marx.",
        supuestos=[
            "Datos cuantitativos; la curtosis usa el cuarto momento, dominado por los extremos, así que necesita MUCHOS datos para estimarse con fiabilidad.",
            "El exceso se define respecto a la normal (curtosis 3): 'colas pesadas' significa 'más pesadas que una gaussiana', no en abstracto.",
            "La curtosis mide el peso de las COLAS (frecuencia de extremos), no la altura del centro: así la leen Blitzstein y Hwang; Larsen y Marx la presentan como apuntamiento.",
        ],
        ecuaciones=[
            Ecuacion("\\mathrm{Kurt}(X) = E\\left(\\frac{X-\\mu}{\\sigma}\\right)^4 - 3", "exceso de curtosis",
                     "se resta 3 para que la normal tenga 0; mide el peso de las colas",
                     Fuente(9802, "275", 292, "reason for subtracting 3 is that this makes any Normal distribution have kurtosis 0", "definición"), "Definition 6.2.7", relacion="literal",
                     notacion="Kurt → γ₂ = κ − 3"),
            Ecuacion("\\gamma_2 = \\frac{E[(W-\\mu)^4]}{\\sigma^4} - 3", "coeficiente de curtosis",
                     "la misma cantidad; Larsen y Marx la leen como apuntamiento",
                     Fuente(542, "161", 172, "which involves the fourth moment about the mean", "el coeficiente γ₂"), "s. n.", relacion="literal",
                     notacion="W → X"),
            Ecuacion("f_T(t) = \\frac{\\Gamma((n+1)/2)}{\\sqrt{n\\pi}\\,\\Gamma(n/2)}\\left(1 + \\frac{t^2}{n}\\right)^{-(n+1)/2}", "densidad t",
                     "se estandariza dividiendo entre √(n/(n−2)); su exceso 6/(n−4) se obtiene integrando t⁴ f(t)",
                     Fuente(9802, "479", 496, "except with heavier tails", "la t y sus colas"), "s. n.", relacion="literal",
                     notacion="n → ν")],
        intuicion=("La curtosis avisa de «lo que puede salir muy mal». Dos inversiones con el mismo retorno promedio y "
                   "la misma volatilidad (desviación) pueden ser muy distintas si una tiene colas pesadas: esa "
                   "producirá, de vez en cuando, una caída que la otra casi nunca vería. En la base del modelo (ν = 5) "
                   "las dos curvas tienen media 0 y varianza 1, pero la t deja fuera de 3σ el 1,17% y la normal el "
                   "0,27%: 4,3 veces más. La desviación estándar dice cómo se mueven las cosas en un día corriente; la "
                   "curtosis advierte sobre los otros. Y la curtosis muestral es traicionera: depende de unos pocos "
                   "extremos, y una muestra de 20000 datos de esa t da 6,3 cuando la verdadera es 9."),
        equilibrio=("La curtosis κ es 3 para la normal (exceso 0); mayor para colas "
                    "pesadas (leptocúrtica: t de Student), "
                    "menor para colas ligeras (platicúrtica: uniforme). Domina por "
                    "los extremos (cuarta potencia). No es robusta y necesita muchos "
                    "datos. No hay 'equilibrio': es un descriptor del peso de las "
                    "colas."),
        limitaciones=[
            "Muy poco robusta y ávida de datos: al elevar a la cuarta, unos pocos outliers dominan la curtosis muestral, que con n pequeño es sumamente inestable.",
            "Una lectura en disputa: como apuntamiento (Larsen y Marx, «para ciertas densidades») o como peso de las colas (Blitzstein y Hwang); este modelo usa la segunda.",
            "Un solo número global: no distingue si las colas pesadas están a la izquierda, a la derecha o en ambas (para eso, mirar la distribución completa y la asimetría e30).",
        ],
        evolucion=("Completa las medidas de FORMA con la asimetría (e30): asimetría "
                   "(3er momento) para la dirección de la cola, curtosis (4º momento) "
                   "para su peso. Motiva las distribuciones de colas pesadas frente "
                   "a la normal (e58): la t de Student (e62), las leyes de potencia, "
                   "y la gestión de riesgo. Su lección —no confiar en la "
                   "normalidad— reaparece en las pruebas de normalidad (e120-e122) y "
                   "en el riesgo financiero (los percentiles extremos, e24). Con e30-e31, la "
                   "descriptiva describe la distribución completa: centro, "
                   "dispersión, forma y rarezas — lista para la probabilidad (sección III)."),
        fuentes=[Fuente(9802, "275", 292, "reason for subtracting 3 is that this makes any Normal distribution have kurtosis 0",
                        "definición, exceso y lectura por las colas"),
                 Fuente(542, "161", 172, "which involves the fourth moment about the mean",
                        "la lectura clásica como apuntamiento, con notación γ₂")],
        referencias=["el exceso 6/(ν−4) no se cita: se deduce integrando la densidad publicada de la t y se comprueba por integración numérica"],
        graficos=[FuenteGrafica("reproduce", Fuente(9802, "272", 289, "Both have mean 0 and variance 1",
                                           "la normal y la t estandarizada, con colas más pesadas"),
                                "FIGURE 6.4", ejes="x (x) y densidad PDF (y)",
                                como="la N(0, 1) y la t escalada a varianza 1 (la obra, con 3 grados; aquí con ν > 4, para que exista la curtosis)")],
    ),
    escenarios=[
        Escenario("colas_pesadas", "colas casi en el límite (ν = 4,5)",
                  {"df": 4.5},
                  "con ν = 4,5 el exceso es 6/0,5 = 12 y la curtosis de una muestra de 20000 datos "
                  "(7,4) se queda muy lejos de 15: el cuarto momento lo deciden unos pocos datos enormes que "
                  "casi nunca salen. P(|X| > 3σ) es 4,6 veces la de la normal.",
                  cadena=["↓ν de 5 a 4,5", "exceso de 6 a 12", "más masa más allá de 3σ",
                          "la curtosis de la muestra (7,4) se queda corta"],
                  fuente=Fuente(9802, "272", 289, "Both have mean 0 and variance 1", "la t escalada con pocas g. l.")),
        Escenario("moderada", "colas moderadas (ν = 10)",
                  {"df": 10.0},
                  "con ν = 10 el exceso es 1: a simple vista la curva es casi la normal, pero más allá de 3σ todavía "
                  "hay 2,7 veces más masa. Las colas se ven en las colas, no en el centro.",
                  cadena=["↑ν de 5 a 10", "exceso de 6 a 1", "centro casi normal",
                          "las colas siguen siendo más pesadas"],
                  fuente=Fuente(9802, "481", 498, "PDFs of Student-t distribution with (light to dark) n = 1, 2, 3, 5, 10", "la t con 10 g. l.")),
        Escenario("casi_normal", "colas casi normales (ν = 100)",
                  {"df": 100.0},
                  "con ν grande la t es casi una normal: κ ≈ 3, exceso 6/96 = 0,06, "
                  "y los eventos a más de 3σ (0,31%) casi igualan a los de la normal (0,27%). Con colas así, la campana "
                  "es una buena aproximación.",
                  cadena=["ν = 100 (colas casi normales)", "curtosis → 3 (exceso → 0)",
                          "eventos a más de 3σ: 0,31% frente a 0,27%", "la normal es una buena aproximación"],
                  fuente=Fuente(9802, "480", 497, "the heavy tails become lighter, and the PDF approaches the standard Normal PDF", "la t con muchas g. l.")),
    ],
    verificaciones=[
        Verificacion("la normal tiene curtosis 3 (exceso 0)", _v_normal_curtosis_tres),
        Verificacion("exceso de la t = 6/(ν−4)", _v_colas_pesadas),
        Verificacion("con ν ≤ 4 la curtosis no existe", _v_no_existe),
        Verificacion("colas pesadas → muchos más eventos extremos", _v_mas_eventos_extremos),
        Verificacion("curtosis = cuarto momento estandarizado", _v_cuarto_momento),
    ],
    notas="Curtosis κ=E[(X−μ)⁴]/σ⁴ (4º momento): peso de las COLAS. Normal=3; exceso γ₂=κ−3 (en la t, 6/(ν−4), solo si ν>4). Exceso>0 = colas pesadas (leptocúrtica): más eventos extremos. Muchos retornos financieros tienen colas pesadas: suponer la normal subestima los eventos extremos.",
)

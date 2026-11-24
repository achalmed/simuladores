"""simuladores/estadistica/modelos/nivel_02/e30_asimetria.py — la asimetría (sesgo / skewness) (sección II, tema 30).

La FORMA de la distribución más allá del centro y la dispersión: ¿es simétrica
o tiene una cola larga hacia un lado? La asimetría es el tercer momento
estandarizado, γ₁ = E[(X−μ)³]/σ³. Positiva = cola a la DERECHA (pocos valores
muy altos: ingresos, precios, tiempos de espera); negativa = cola a la
izquierda; cero en las simétricas (aunque γ₁ = 0 no prueba la simetría). Su huella práctica, ya vista en e18, es el orden
de las medidas de centro: con sesgo positivo la media por lo general supera a la mediana. El modelo usa la gamma(k, 1),
cuya asimetría es 2/√k: la moda k − 1, la mediana y la media k se separan, en proporción a σ, al crecer la asimetría.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

_RNG_SEMILLA = 9
_N = 60000


def _datos(k):
    """Gamma(forma=k): muy sesgada si k chico, ~simétrica si k grande. Asimetría = 2/√k."""
    rng = np.random.default_rng(_RNG_SEMILLA)
    return rng.gamma(float(k), 1.0, _N)


def _asimetria(x):
    z = (x - x.mean()) / x.std()
    return float(np.mean(z ** 3))


def _moda(k):
    """La moda de la gamma(k, 1) es k − 1 (k ≥ 1): exacta, sin depender del ancho de un histograma."""
    return float(k) - 1.0


def _curvas(p):
    x = _datos(p["k"])
    k = float(p["k"])
    cx = np.linspace(max(1e-6, k - 4.5 * np.sqrt(k)), k + 6.5 * np.sqrt(k), 240)
    cy = D.pdf_gamma(cx, k)
    media, mediana, moda = float(x.mean()), float(np.median(x)), _moda(k)
    g = _asimetria(x)
    return {"lineas": {f"densidad gamma (k = {k:.0f})": (cx, cy, config.AZUL2)},
            "puntos": [(moda, 0.0, f"moda={moda:.1f}"), (mediana, 0.0, f"mediana={mediana:.1f}"),
                       (media, 0.0, f"media={media:.1f}")],
            "anotacion": (f"asimetría γ₁ = {g:+.2f}  ({'cola a la DERECHA' if g > 0.1 else 'simétrica' if abs(g)<=0.1 else 'cola a la izquierda'})\n"
                          f"orden: moda ({moda:.1f}) < mediana ({mediana:.1f}) < media ({media:.1f})\n"
                          "la cola larga lleva la media por encima de la mediana")}


def _resultados(p):
    x = _datos(p["k"])
    return {"forma k (Gamma)": float(p["k"]),
            "asimetría γ₁ = E[(X−μ)³]/σ³": _asimetria(x),
            "asimetría teórica 2/√k": 2 / np.sqrt(p["k"]),
            "moda (k − 1)": _moda(p["k"]),
            "mediana": float(np.median(x)),
            "media": float(x.mean()),
            "media − mediana (huella del sesgo)": float(x.mean() - np.median(x))}


def _ecuaciones_calibradas(p):
    x = _datos(p["k"])
    return [f"\\gamma_1 = E\\left(\\frac{{X-\\mu}}{{\\sigma}}\\right)^3 = \\frac{{2}}{{\\sqrt{{{p['k']:.0f}}}}} = {2 / np.sqrt(p['k']):.2f}",
            f"\\mathrm{{Sesgo}} = \\frac{{1}}{{n}}\\,\\frac{{\\sum (x_i-\\bar x)^3}}{{s^3}} = {_asimetria(x):.2f}\\ \\text{{(muestra de {_N})}}",
            f"\\text{{sesgo derecho}}:\\ \\text{{moda}} < \\text{{mediana}} < \\text{{media}}\\ ({_moda(p['k']):.1f} < {np.median(x):.1f} < {x.mean():.1f})"]


_P0 = {"k": 2.0}


def _v_signo_indica_cola():
    x = _datos(2.0)                                    # muy sesgada a la derecha
    return _asimetria(x) > 0.5, \
        (f"la asimetría de una Gamma(k=2) es {_asimetria(x):+.2f} > 0: POSITIVA = cola larga a la DERECHA "
         "(pocos valores muy altos, como los ingresos). El SIGNO indica hacia dónde se estira la distribución")


def _v_simetrica_cero():
    x = _datos(60.0)                                   # k grande → casi simétrica
    return abs(_asimetria(x)) < 0.35, \
        (f"al aumentar la forma (k=60), la Gamma se vuelve casi simétrica y la asimetría → 0 ({_asimetria(x):+.2f}): "
         "una distribución simétrica tiene sesgo cero (la normal, e58, es el caso perfecto)")


def _v_orden_medidas():
    x = _datos(2.0)
    moda, mediana, media = _moda(2.0), float(np.median(x)), float(x.mean())
    # contraejemplo: asimétrica con γ₁ = 0 (Blitzstein y Hwang avisan de que existen)
    v, pr = np.array([-4.0, 1.0, 5.0]), np.array([1 / 3, 1 / 2, 1 / 6])
    mu = float(np.sum(v * pr))
    g0 = float(np.sum(pr * (v - mu) ** 3))
    return moda < mediana < media and abs(mu) < 1e-12 and abs(g0) < 1e-12, \
        (f"con sesgo a la derecha: moda ({moda:.1f}) < mediana ({mediana:.1f}) < media ({media:.1f}) — la media "
         "se va tras la cola larga (e17), la mediana resiste (e18): por eso media≫mediana sugiere sesgo. Pero γ₁ = 0 no "
         "prueba simetría: P(−4)=1/3, P(1)=1/2, P(5)=1/6 tiene tercer momento 0 y no es simétrica")


def _v_coincide_teorica():
    # integral numérica de (x−k)³ f(x), independiente de la simulación; la muestral queda cerca (no es robusta)
    k = 4.0
    u = np.linspace(1e-9, 80, 160001)
    integral = float(np.sum((u - k) ** 3 * D.pdf_gamma(u, k)) * (u[1] - u[0])) / k ** 1.5
    x = _datos(k)
    return abs(integral - 2 / np.sqrt(k)) < 1e-6 and abs(_asimetria(x) - 2 / np.sqrt(k)) < 0.1, \
        (f"la asimetría medida ({_asimetria(x):+.2f}) coincide con la teórica de la Gamma, 2/√k = {2/np.sqrt(4.0):+.2f}: "
         "el tercer momento estandarizado captura exactamente cuánto se estira una cola respecto a la otra")


MODELO = Modelo(
    id="e30", nivel=2,
    nombre="La asimetría (sesgo)",
    xlabel="valor", ylabel="densidad",
    parametros=[
        Parametro("k", _P0["k"], 1.0, 60.0, 1.0, "Forma de la distribución (k)",
                  grupo="descriptiva", definicion="k chico → muy sesgada a la derecha; k grande → casi simétrica (asimetría→0)"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Cuando la media es mucho mayor que la mediana, ¿qué le pasa a la forma de los datos — y por qué?",
        variables=[("γ₁", "asimetría = E[(X−μ)³]/σ³ (tercer momento estandarizado)"),
                   ("cola", "el lado hacia el que se estira la distribución"),
                   ("moda, mediana, media", "con sesgo positivo, la media por lo general supera a la mediana")],
        derivacion=["\\text{momentos centrales: } \\mu_r = E[(X-\\mu)^r]",
                    "\\text{estandarizar (sin unidades): } \\gamma_1 = \\mu_3/\\sigma^3",
                    "\\gamma_1 > 0 : \\text{cola derecha} \\;;\\; \\gamma_1 < 0 : \\text{cola izquierda}",
                    "\\gamma_1 > 0 \\;\\Rightarrow\\; \\text{media} > \\text{mediana (por lo general)}"],
        contexto=("La media y la desviación describen el centro y el ancho de una distribución, pero no su FORMA: dos "
                  "distribuciones con la misma media y desviación pueden verse completamente distintas. La asimetría es"
                  " la primera medida de forma: dice si la distribución es simétrica o si tiene una COLA más larga "
                  "hacia un lado. Es el tercer momento estandarizado, γ₁ = E[(X−μ)³]/σ³: las desviaciones se elevan al "
                  "CUBO (no al cuadrado, como en la varianza) y el cubo conserva el signo. En una distribución "
                  "simétrica las de un lado se cancelan con las del otro; si hay más peso lejos hacia la derecha, gana "
                  "ese lado y γ₁ sale positivo. Una asimetría positiva significa cola a la derecha: la mayoría de los "
                  "datos se apiña a la izquierda y unos pocos valores muy altos estiran la distribución, como en la "
                  "renta o en los tiempos de espera. Una asimetría negativa es lo contrario. Las simétricas (la normal,"
                  " e58) tienen γ₁ = 0, pero la recíproca no vale: hay distribuciones asimétricas con γ₁ = 0. La "
                  "consecuencia práctica más importante es el orden de las medidas de centro, que ya asomó en e18: con "
                  "sesgo positivo la media por lo general supera a la mediana, porque la cola larga la arrastra. Por "
                  "eso reportar solo la media de una variable sesgada engaña: la renta media normalmente es mucho más "
                  "alta que la mediana. En la gamma de este modelo el orden es moda < mediana < media, sea cual sea k. "
                  "La asimetría también importa para elegir métodos: muchas técnicas suponen simetría o normalidad, y "
                  "un remedio usual ante el sesgo positivo es el logaritmo (e142), que comprime la cola derecha."),
        autores="La definición y sus cautelas: Blitzstein y Hwang; el sesgo muestral: Newbold, Carlson y Thorne.",
        supuestos=[
            "Datos cuantitativos; la asimetría usa el tercer momento, que exige distancias y magnitudes.",
            "Es una medida GLOBAL de forma: resume la asimetría en un número; hay distribuciones asimétricas con γ₁ = 0 (los rasgos se compensan), así que γ₁ = 0 no prueba la simetría.",
            "No es robusta: el cubo de las desviaciones amplifica los extremos, así que la asimetría muestral es muy sensible a los outliers (el cubo también vuelve ruidosa la estimación).",
        ],
        ecuaciones=[
            Ecuacion("\\mathrm{Skew}(X) = E\\left(\\frac{X-\\mu}{\\sigma}\\right)^3", "asimetría",
                     "tercer momento estandarizado: el cubo conserva el signo",
                     Fuente(9802, "273", 290, "is the third standardized moment of X", "definición"), "Definition 6.2.2", relacion="literal",
                     notacion="Skew → γ₁"),
            Ecuacion("\\mathrm{Sesgo} = \\frac{1}{n}\\,\\frac{\\sum (x_i-\\bar x)^3}{s^3}", "asimetría muestral",
                     "positiva con cola a la derecha, negativa a la izquierda, cero en la simétrica",
                     Fuente(715, "82", 106, "La parte importante de esta expresión es el numerador", "sesgo muestral"), "(3.26)", relacion="literal"),
            Ecuacion("\\text{sesgo positivo: media} > \\text{mediana (por lo general)}", "media y mediana",
                     "con sesgo positivo la media por lo general supera a la mediana",
                     Fuente(896, "103", 137, "la media por lo general será mayor que la mediana", "media y mediana según el sesgo"), "s. n.", relacion="literal")],
        intuicion=("La asimetría explica por qué «el promedio» puede engañar: con una cola de valores enormes, la media"
                   " queda por encima de lo típico. Si lees que el sueldo promedio de una industria es X y sospechas "
                   "que casi nadie gana X, tu intuición está detectando asimetría: unos pocos sueldos muy altos suben "
                   "la media, y la mediana (lo que gana la persona del medio) es menor. La regla mental es simple, "
                   "aunque no infalible: media > mediana sugiere cola a la derecha; media < mediana, cola a la "
                   "izquierda. Y es una advertencia metodológica: el sesgo fuerte rompe los supuestos de muchas "
                   "herramientas, y el remedio usual es transformar; el logaritmo comprime la cola derecha y convierte "
                   "a la lognormal (e59) en una normal. Ver la forma antes de resumir, y elegir la medida y la "
                   "transformación según esa forma, es lo que distingue el análisis honesto del automático."),
        equilibrio=("γ₁ es cero en las distribuciones simétricas, positiva con cola derecha y negativa con cola "
                    "izquierda. Con sesgo positivo la media por lo general supera a la mediana; en la gamma, además, la"
                    " moda k − 1 queda debajo de las dos. No es robusta (el cubo amplifica los extremos). No hay "
                    "«equilibrio»: es un descriptor de forma."),
        limitaciones=[
            "No robusta: el cubo de las desviaciones magnifica los extremos, así que un outlier puede dominar la asimetría muestral.",
            "Medida global: distribuciones distintas pueden compartir γ₁, y γ₁ = 0 no prueba la simetría.",
            "Sensible al tamaño de muestra: con pocos datos, la asimetría muestral es muy variable y poco fiable (los momentos altos necesitan muchos datos).",
        ],
        evolucion=("Añade la primera medida de FORMA (tras centro, e17-e19, y "
                   "dispersión, e27-e29), formalizando el orden moda-mediana-media "
                   "de e18. Su compañera es la CURTOSIS (e31, cuarto momento: colas "
                   "y pico). Motiva la transformación logarítmica (e142) y la "
                   "distribución lognormal (e59). La detección de asimetría es clave "
                   "para elegir entre media y mediana (e18), para leer distribuciones "
                   "de ingreso (e25) y para verificar supuestos de normalidad "
                   "(e122, Shapiro-Wilk) antes de aplicar métodos paramétricos."),
        fuentes=[Fuente(9802, "273", 290, "is the third standardized moment of X",
                        "definición de la asimetría"),
                 Fuente(9802, "275", 292, "there exist asymmetric distributions whose odd central moments are all 0",
                        "γ₁ = 0 no prueba la simetría"),
                 Fuente(715, "53", 77, "la media de esas distribuciones normalmente es mucho más alta que la mediana",
                        "la renta: cola derecha y media sobre la mediana")],
        graficos=[FuenteGrafica("reproduce", Fuente(9802, "389", 406, "Gamma PDFs for various values of a and",
                                           "densidades gamma de varias formas"),
                                "FIGURE 8.7", ejes="x (x) y densidad PDF (y)",
                                como="la densidad gamma(k, 1) —la obra dibuja a = 3, 5 y 10—; se marcan la moda k − 1, la mediana y la media k")],
    ),
    escenarios=[
        Escenario("muy_sesgada", "el sesgo máximo del modelo (k = 1, la exponencial)",
                  {"k": 1.0},
                  "con k=1 la gamma es la exponencial: la moda está en 0, la mediana en 0,69 y la media en 1, "
                  "con asimetría 2. La mayoría de los datos abajo y unos pocos muy altos — el patrón de los "
                  "tiempos de espera y, parecido, el de los ingresos.",
                  cadena=["↓k de 2 a 1", "cola más larga a la derecha (γ₁ de 1,41 a 2)",
                          "los valores altos estiran la media", "moda 0 < mediana 0,69 < media 1"],
                  fuente=Fuente(9802, "276", 293, "Left: Expo(1) PDF, skewness = 2", "la exponencial")),
        Escenario("intermedia", "sesgo moderado: la Gamma(10, 1)",
                  {"k": 10.0},
                  "con k = 10 la asimetría es 2/√10 = 0,63: la campana ya se adivina, pero la media (10) sigue 0,33 por "
                  "encima de la mediana (9,67) y 1 por encima de la moda (k − 1 = 9).",
                  cadena=["↑k de 2 a 10", "γ₁ = 0,63", "moda 9 < mediana ≈ 9,67 < media 10",
                          "las tres medidas se acercan en proporción a σ"],
                  fuente=Fuente(9802, "389", 406, "Gamma PDFs for various values of a and", "la Gamma(10, 1)")),
        Escenario("casi_simetrica", "casi simétrica (k = 50)",
                  {"k": 50.0},
                  "con k = 50 la gamma se acerca a una normal: la asimetría baja a 2/√50 = 0,28 y las tres medidas de centro "
                  "(49; 49,67; 50) caben en 0,14 desviaciones (σ = √50 = 7,07): casi da igual cuál reportar.",
                  cadena=["↑k de 2 a 50", "γ₁ de 1,41 a 0,28 (la gamma se acerca a la normal: TCL, e67)",
                          "moda 49 < mediana 49,67 < media 50: muy juntas frente a σ", "casi simétrica: las tres medidas casi coinciden"],
                  fuente=Fuente(9802, "475", 492, "Gamma convergence to Normal", "la gamma con forma grande es casi normal")),
    ],
    verificaciones=[
        Verificacion("el signo indica la cola (sesgo derecho → γ₁>0)", _v_signo_indica_cola),
        Verificacion("simétrica → asimetría ≈ 0", _v_simetrica_cero),
        Verificacion("sesgo derecho: moda < mediana < media", _v_orden_medidas),
        Verificacion("γ₁ coincide con la teórica (2/√k de la Gamma)", _v_coincide_teorica),
    ],
    notas="Asimetría γ₁=E[(X−μ)³]/σ³ (3er momento): +cola derecha (ingresos), −izquierda, 0 simétrica. El cubo conserva el signo. Huella: con sesgo positivo la media por lo general supera a la mediana. γ₁=0 no prueba simetría. No robusta. Remedio usual: log (e142).",
)

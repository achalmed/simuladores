"""simuladores/estadistica/modelos/nivel_01/e02_poblacion_muestra.py — población y muestra (sección I, tema 2).

EL modelo fundacional del laboratorio de estadística: toda la inferencia
descansa en una idea — que una MUESTRA bien extraída lleva información sobre la
POBLACIÓN entera. El modelo genera una población artificial (bimodal, NO
normal, con μ y σ conocidos), extrae miles de muestras aleatorias de tamaño n,
y muestra que la media muestral x̄ (1) se centra en μ (insesgada) y (2) se
acerca a μ al crecer n (precisión ∝ σ/√n). Es la semilla del muestreo (sec. VI),
del TCL (sec. V, e67) y de toda la inferencia (sec. VII).

Aleatoriedad reproducible (semilla fija, convención del lab): las
verificaciones dan el mismo número cada corrida.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

# --- Población artificial conocida (bimodal → claramente no normal) ---
_RNG_POB = np.random.default_rng(7)
_POBLACION = np.concatenate([
    _RNG_POB.normal(50, 8, 60000),      # grupo mayoritario
    _RNG_POB.normal(76, 6, 40000),      # segundo grupo → dos modas
])
_MU = float(_POBLACION.mean())          # parámetro poblacional (fijo, "desconocido")
_SIGMA = float(_POBLACION.std())
_N_REF = 25                             # el tamaño de la curva de comparación (la de la figura 7.3 de Newbold)


def _muestrear(n, reps=4000, semilla=2024):
    """Distribución muestral de x̄: `reps` medias de muestras aleatorias de n."""
    rng = np.random.default_rng(semilla)
    idx = rng.integers(0, len(_POBLACION), size=(reps, int(n)))
    return _POBLACION[idx].mean(axis=1)


def _densidad(datos, rango, bins=36):
    d, bordes = np.histogram(datos, bins=bins, range=rango, density=True)
    return (bordes[:-1] + bordes[1:]) / 2, d


def _curvas(p):
    n = int(p["n"])
    medias = _muestrear(n)
    se_teo = _SIGMA / np.sqrt(n)
    ancho = 4.2 * max(se_teo, _SIGMA / np.sqrt(_N_REF))
    rango = (_MU - ancho, _MU + ancho)
    xr, yr = _densidad(_muestrear(_N_REF, semilla=77), rango)
    xm, ym = _densidad(medias, rango)
    return {"lineas": {f"medias de n = {_N_REF} (referencia)": (xr, yr, config.GRIS),
                       f"medias de n = {n}": (xm, ym, config.AZUL2)},
            "puntos": [(_MU, 0.0, f"μ = {_MU:.1f}")],
            "anotacion": (f"E[x̄] = {float(medias.mean()):.2f} ≈ μ = {_MU:.2f} (insesgada)\n"
                          f"SD(x̄) = {float(medias.std()):.2f} ≈ σ/√n = {se_teo:.2f}\n"
                          "más n → más estrecha (más precisa)")}


def _resultados(p):
    n = int(p["n"])
    medias = _muestrear(n)
    return {"μ poblacional (parámetro)": _MU,
            "σ poblacional": _SIGMA,
            "E[x̄]: media de las medias muestrales": float(medias.mean()),
            "SD(x̄): error estándar empírico": float(medias.std()),
            "σ/√n: error estándar teórico": _SIGMA / np.sqrt(n),
            "error medio |x̄− μ|": float(np.abs(medias - _MU).mean())}


def _ecuaciones_calibradas(p):
    n = int(p["n"])
    return [f"\\bar x = \\frac{{1}}{{{n}}}\\sum_{{i=1}}^{{{n}}} x_i\\ \\text{{(estadístico, varía)}}",
            f"E[\\bar x] = \\mu = {_MU:.1f}\\ \\text{{(parámetro, fijo)}},\\quad "
            f"\\mathrm{{Var}}(\\bar x) = \\frac{{{_SIGMA**2:.1f}}}{{{n}}} = {_SIGMA**2/n:.2f}",
            f"\\sigma_{{\\bar x}} = \\frac{{{_SIGMA:.2f}}}{{\\sqrt{{{n}}}}} = {_SIGMA/np.sqrt(n):.2f}"]


_P0 = {"n": 100}


def _v_insesgada():
    medias = _muestrear(30)
    err = abs(float(medias.mean()) - _MU)
    ee = _SIGMA / np.sqrt(30 * len(medias))           # error estándar de la media de las 4000 medias
    return err < 4 * ee, \
        (f"la media de las medias muestrales E[x̄]={float(medias.mean()):.2f} coincide con μ={_MU:.2f} "
         f"(error {err:.3f}, menos de 4 errores de simulación = {4 * ee:.3f}): x̄ es un estimador INSESGADO de μ — no se equivoca en promedio")


def _v_error_estandar():
    n = 30
    medias = _muestrear(n)
    se_emp, se_teo = float(medias.std()), _SIGMA / np.sqrt(n)
    tol = 4 / np.sqrt(2 * len(medias))                # error relativo de una desviación estimada con 4000 réplicas
    return abs(se_emp - se_teo) / se_teo < tol, \
        (f"la dispersión de x̄ (SD={se_emp:.3f}) coincide con σ/√n={se_teo:.3f}: el ERROR ESTÁNDAR "
         "mide cuánto varía la media muestral de muestra a muestra — la fórmula de la precisión")


def _v_mas_n_mas_preciso():
    se_n = float(_muestrear(30).std())
    se_4n = float(_muestrear(120).std())    # 4× el tamaño → mitad del error
    razon = se_n / se_4n
    return 1.8 < razon < 2.2, \
        (f"cuadruplicar n (30→120) reduce el error estándar a la MITAD (razón {razon:.2f}≈2): la precisión "
         "crece con √n — para el doble de precisión hacen falta 4× datos (rendimientos decrecientes)")


def _v_representatividad():
    # con n grande, una sola muestra ya representa muy bien a la población
    una_muestra_media = float(_muestrear(500, reps=1, semilla=99)[0])
    return abs(una_muestra_media - _MU) < 4 * _SIGMA / np.sqrt(500), \
        (f"con n=500 una SOLA muestra da x̄={una_muestra_media:.2f}, a menos de 4 errores estándar de μ={_MU:.2f}: una muestra "
         "grande y aleatoria REPRESENTA a la población — probar la sopa con una cucharada (bien revuelta)")


MODELO = Modelo(
    id="e02", nivel=1,
    nombre="Población y muestra",
    xlabel="media muestral  x̄", ylabel="densidad  f(x̄)",
    parametros=[
        Parametro("n", _P0["n"], 5, 500, 5, "Tamaño de muestra n",
                  grupo="muestreo", definicion="cuántas observaciones se extraen; la precisión crece con √n"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Una muestra pequeña puede representar a toda una población — y cuánto nos equivocamos al usar la parte por el todo?",
        variables=[("N, μ, σ", "población: su tamaño y sus PARÁMETROS (fijos, desconocidos)"),
                   ("n", "tamaño de la muestra"),
                   ("x̄, s", "ESTADÍSTICOS de la muestra (aleatorios: cambian con cada muestra)"),
                   ("σ/√n", "error estándar (error típico) de x̄: cuánto varía de muestra a muestra")],
        derivacion=["\\text{población } \\{x_1,\\dots,x_N\\} \\text{ con media } \\mu, \\text{ desviación } \\sigma",
                    "\\bar x = \\frac{1}{n}\\sum_{i=1}^{n} x_i, \\quad E[\\bar x] = \\frac{1}{n}\\sum_{i=1}^{n} E[x_i] = \\mu",
                    "\\mathrm{Var}(\\bar x) = \\frac{1}{n^2}\\sum_{i=1}^{n} \\mathrm{Var}(x_i) = \\frac{\\sigma^2}{n} \\quad (\\text{observaciones independientes})",
                    "\\sigma_{\\bar x} = \\sqrt{\\mathrm{Var}(\\bar x)} = \\frac{\\sigma}{\\sqrt n}"],
        contexto=("La inferencia parte de una idea: no hace falta medir a TODOS para saber algo confiable "
                  "sobre el conjunto, porque una MUESTRA bien extraída (al azar) lleva información sobre la "
                  "POBLACIÓN entera. Este modelo lo muestra con una población artificial que conocemos por "
                  "completo: es BIMODAL (dos grupos, claramente NO normal), con media μ = 60,4 y desviación "
                  "σ = 14,7. De ella se extraen 4000 muestras aleatorias de tamaño n y se calcula la media "
                  "muestral x̄ de cada una. Aparecen dos hechos que fundan todo lo que sigue. Primero, x̄ "
                  "se CENTRA en μ: en promedio no se equivoca (es INSESGADA). Segundo, x̄ no es exacta "
                  "—cada muestra da un valor algo distinto—, pero su variabilidad es medible: el error "
                  "estándar σ/√n, que encoge al crecer n. Con n pequeño, x̄ se aleja mucho de μ; con n "
                  "grande, se pega a μ. La distinción central: μ es un PARÁMETRO (fijo, propio de la "
                  "población, que casi nunca conocemos) y x̄ es un ESTADÍSTICO (que se calcula con la "
                  "muestra y ESTIMA a μ). Y aunque la población sea bimodal, la distribución de x̄ ya se ve "
                  "acampanada: es el teorema central del límite (e67)."),
        autores=("Las obras citadas: Newbold, Carlson y Thorne (2008), para el parámetro, el estadístico y "
                 "el error típico de la media; Blitzstein y Hwang (2019), para su media y su varianza; "
                 "Larsen y Marx (2011), para el efecto del tamaño de la muestra en la precisión."),
        supuestos=[
            "Muestreo ALEATORIO simple: cada unidad de la población tiene la misma probabilidad de ser elegida (sin sesgo de selección).",
            "La población es fija y conocida SOLO en este laboratorio (para poder comparar x̄ con μ); en la práctica μ y σ son desconocidos — por eso se estiman.",
            "Las observaciones se extraen de forma independiente; aquí se muestrea con reemplazo de 100 000 valores, mucho más que n.",
        ],
        ecuaciones=[
            Ecuacion("\\bar x = \\frac{1}{n}\\sum_{i=1}^n x_i", "media muestral (estadístico)",
                     "el promedio de la muestra: varía de una muestra a otra, a diferencia de μ",
                     Fuente(715, "50", 74, "Si el conjunto de datos procede de una muestra, entonces la media muestral", "media muestral"), "(3.2)", relacion="literal"),
            Ecuacion("E[\\bar x] = \\mu, \\quad \\mathrm{Var}(\\bar x) = \\frac{\\sigma^2}{n}", "media y varianza de la media",
                     "en promedio acierta μ y su dispersión cae con n",
                     Fuente(9802, "467", 484, "The sample mean is itself an r.v., with mean µ and variance σ2/n", "momentos de la media"), "s. n.", relacion="literal",
                     notacion="X̄ₙ → x̄"),
            Ecuacion("\\sigma_{\\bar x} = \\frac{\\sigma}{\\sqrt n}", "error estándar (error típico)",
                     "cuánto se dispersa x̄ alrededor de μ: para la mitad, cuatro veces más datos",
                     Fuente(715, "257", 281, "Se llama error típico de", "el error típico de la media"), "(7.3)", relacion="literal",
                     notacion="error típico → error estándar")],
        intuicion=("La imagen es la de probar una olla de sopa: si está BIEN REVUELTA, una cucharada basta "
                   "para saber si le falta sal. 'Bien revuelta' significa ALEATORIA: si la cuchara siempre "
                   "toma del mismo rincón (muestreo sesgado), la cucharada engaña por más grande que sea. El "
                   "error estándar σ/√n pone número a la imperfección de una muestra aleatoria, y su forma "
                   "—dividir por √n, no por n— tiene una consecuencia práctica: para DUPLICAR la precisión "
                   "hacen falta CUATRO veces más datos. Aquí, con σ = 14,7, pasar de n = 100 a n = 400 baja "
                   "el error estándar de 1,47 a 0,73; pasar de 400 a 1600 solo lo baja a 0,37. El tamaño de "
                   "la muestra importa muchísimo al principio y después poco. Grabar la diferencia entre el "
                   "PARÁMETRO que buscamos (μ) y el ESTADÍSTICO que calculamos (x̄) es el primer paso."),
        equilibrio=("No hay equilibrio: hay convergencia. La media muestral x̄ es "
                    "insesgada (E[x̄]=μ) y su error estándar σ/√n → 0 cuando n → ∞; "
                    "es decir, x̄ converge a μ (ley de los grandes números, e64). La "
                    "distribución de x̄ además tiende a la normal (TCL, e67)."),
        limitaciones=[
            "Todo se apoya en la ALEATORIEDAD del muestreo: un muestreo sesgado (no aleatorio) rompe la insesgadez —x̄ deja de estimar μ— sin importar cuán grande sea n (sesgo de selección, sec. VI).",
            "μ y σ son conocidos SOLO aquí (para poder comparar); en la práctica se estiman de la propia muestra, lo que añade incertidumbre (la 's' en vez de σ lleva a la t de Student, e62).",
            "El error estándar σ/√n mide variabilidad aleatoria, NO sesgo: reduce el error por azar, jamás el error por mala medición o por una muestra torcida.",
        ],
        evolucion=("Es la raíz del laboratorio. La sec. II (descriptiva, e17+) "
                   "calcula x̄, s y compañía; la sec. V (e64 LGN, e67 TCL) explica "
                   "POR QUÉ x̄ converge a μ y por qué se vuelve normal; la sec. VI "
                   "(muestreo) estudia cómo extraer bien la muestra; y la sec. VII "
                   "(inferencia) usa el error estándar para construir intervalos de "
                   "confianza y pruebas de hipótesis. Todo cuelga de aquí."),
        fuentes=[Fuente(715, "50", 74, "Un parámetro se refiere a una característica poblacional específica",
                        "parámetro (población) frente a estadístico (muestra)"),
                 Fuente(9802, "467", 484, "The sample mean is itself an r.v., with mean µ and variance σ2/n",
                        "E[x̄] = μ y Var(x̄) = σ²/n")],
        graficos=[FuenteGrafica("reproduce", Fuente(715, "258", 282, "Las dos distribuciones están centradas en la media",
                                           "dos distribuciones de medias, más estrecha la de n mayor"),
                                "Figura 7.3", ejes="media muestral (x) y densidad f(x̄) (y)",
                                como="densidad de las medias de n = 25 y la de las de n; la obra las dibuja con n = 25 y 100 de una normal, aquí se simulan de una población bimodal")],
    ),
    escenarios=[
        Escenario("muestra_pequena", "muestra pequeña (n = 10): x̄ baila mucho",
                  {"n": 10},
                  "con n=10 la distribución de x̄ es ancha: cada muestra puede caer "
                  "bastante lejos de μ. Poca información, mucha incertidumbre — el "
                  "error estándar σ/√n es grande.",
                  cadena=["n pequeño (10)", "error estándar σ/√n grande",
                          "x̄ varía mucho de muestra a muestra", "una sola muestra puede engañar"],
                  fuente=Fuente(542, "313", 324, "the larger sample size produces a more precise estimator", "con n = 10 el estimador se aleja mucho más que con n = 100")),
        Escenario("muestra_grande", "muestra grande (n = 200): x̄ se pega a μ",
                  {"n": 200},
                  "con n=200 la distribución de x̄ es estrecha y acampanada, muy "
                  "concentrada en μ: la muestra representa fielmente a la población. "
                  "El error estándar cayó por el factor √n.",
                  cadena=["n grande (200)", "error estándar σ/√n pequeño",
                          "x̄ se concentra en μ (representativa)", "poca incertidumbre — y ya casi normal (TCL)"],
                  fuente=Fuente(715, "258", 282, "Las dos distribuciones están centradas en la media", "al crecer n las medias se concentran en torno a μ")),
    ],
    verificaciones=[
        Verificacion("x̄ es insesgada: E[x̄] = μ", _v_insesgada),
        Verificacion("error estándar SD(x̄) = σ/√n", _v_error_estandar),
        Verificacion("cuadruplicar n reduce el error a la mitad (√n)", _v_mas_n_mas_preciso),
        Verificacion("una muestra grande representa a la población", _v_representatividad),
    ],
    notas="El modelo fundacional: x̄ estima μ, es insesgada (E[x̄]=μ) y su precisión es σ/√n. Parámetro (μ, fijo) ≠ estadístico (x̄, aleatorio). Todo el resto del currículo cuelga de aquí.",
)

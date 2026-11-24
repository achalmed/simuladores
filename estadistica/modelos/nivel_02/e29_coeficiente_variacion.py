"""simuladores/estadistica/modelos/nivel_02/e29_coeficiente_variacion.py — el coeficiente de variación (sección II, tema 29).

La dispersión RELATIVA. La desviación estándar (e27-e28) mide la dispersión en
las unidades de los datos, así que NO permite comparar variables de escalas
distintas: ¿qué varía más, el peso de los elefantes (σ enorme) o el de los
ratones (σ minúsculo)? Comparar sus desviaciones no tiene sentido. El
coeficiente de variación CV = σ/μ (a menudo ×100 como %) resuelve esto:
expresa la desviación como FRACCIÓN de la media, sin unidades, y es INVARIANTE
A LA ESCALA. El modelo escala los datos y muestra que σ crece pero el CV no se
mueve — por eso el CV, no la desviación, compara dispersión entre variables.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_BASE = np.array([42, 48, 50, 51, 55, 47, 53, 49, 46, 52], float)   # datos base (μ≈49.3)


def _cv(x):
    return float(x.std() / x.mean())


def _curvas(p):
    c = p["escala"]
    grid = np.linspace(0.2, 5.0, 160)
    sigmas = np.array([(_BASE * g).std() for g in grid])
    cvs = np.array([_cv(_BASE * g) for g in grid])
    return {"lineas": {"desviación estándar σ: CRECE con la escala": (grid, sigmas, config.ROJO),
                       "coeficiente de variación CV=σ/μ: INVARIANTE": (grid, cvs * 100, config.AZUL2)},
            "puntos": [(c, _cv(_BASE * c) * 100, f"escala ×{c:.1f} → CV {_cv(_BASE*c)*100:.1f}%")],
            "anotacion": (f"escalar los datos ×{c:.1f}: σ = {(_BASE*c).std():.1f} (cambia)\n"
                          f"CV = σ/μ = {_cv(_BASE*c)*100:.1f}% (NO cambia)\n"
                          "el CV es adimensional: compara dispersión entre escalas")}


def _resultados(p):
    c = p["escala"]
    x = _BASE * c
    return {"escala c": float(c),
            "media μ": float(x.mean()),
            "desviación σ (cambia con la escala)": float(x.std()),
            "coeficiente de variación CV = σ/μ (%)": _cv(x) * 100,
            "CV de los datos base (%)": _cv(_BASE) * 100,
            "¿CV invariante? (base vs escalado)": 1.0 if abs(_cv(x) - _cv(_BASE)) < 1e-9 else 0.0}


def _ecuaciones_calibradas(p):
    c = p["escala"]
    x = _BASE * c
    return [f"\\mathrm{{CV}} = \\frac{{\\sigma}}{{\\mu}} = \\frac{{{x.std():.2f}}}{{{x.mean():.2f}}} = {_cv(x)*100:.1f}\\%\\ \\text{{(dispersión relativa)}}",
            f"\\frac{{c\\,\\sigma}}{{c\\,\\mu}} = \\frac{{{c:.1f} \\times {_BASE.std():.2f}}}{{{c:.1f} \\times {_BASE.mean():.2f}}} = {_cv(_BASE)*100:.1f}\\%\\ \\text{{(no depende de }}c\\text{{)}}"]


_P0 = {"escala": 1.0}


def _v_definicion():
    cv = _cv(_BASE)
    # sin media ni desviación: CV² = E[X²]/(E[X])² − 1
    return abs(cv - np.sqrt(np.mean(_BASE ** 2) / np.mean(_BASE) ** 2 - 1)) < 1e-12, \
        (f"el coeficiente de variación es σ/μ = {_BASE.std():.1f}/{_BASE.mean():.1f} = {cv*100:.1f}%: la "
         "desviación expresada como fracción de la media — la dispersión RELATIVA al tamaño de lo que se mide")


def _v_invariante_escala():
    valores = [_cv(_BASE * c) for c in (0.5, 1, 2, 10)]
    return max(valores) - min(valores) < 1e-9, \
        (f"el CV es INVARIANTE a la escala: multiplicar todos los datos por cualquier c no lo cambia "
         f"({valores[0]*100:.1f}% en los cuatro casos) — porque σ y μ escalan igual, y su cociente se cancela")


def _v_compara_escalas():
    # elefantes (μ grande, σ grande) vs ratones (μ chico, σ chico): mismo CV si son proporcionales
    elefantes = _BASE * 100                            # ~kg
    ratones = _BASE * 0.5                              # ~g
    return abs(_cv(elefantes) - _cv(ratones)) < 1e-9, \
        (f"el CV compara entre escalas: elefantes (σ={elefantes.std():.0f}) y ratones (σ={ratones.std():.1f}) "
         f"tienen desviaciones incomparables, pero el MISMO CV ({_cv(elefantes)*100:.1f}%) — igual de variables en términos relativos")


def _v_indefinido_media_cero():
    # si la media se acerca a 0, el CV explota / pierde sentido
    # trasladar el origen cambia el CV aunque la dispersión sea la misma: CV(X − c) = σ/(μ − c) → ∞ cuando c → μ
    cvs = [_cv(_BASE - c) for c in (0.0, 40.0, 49.0)]
    grados = np.array([10.0, 15.0, 20.0])               # la misma temperatura en °C y en °F tiene CV distinto
    distinto = abs(_cv(grados) - _cv(32 + 1.8 * grados)) > 0.05
    return cvs[0] < cvs[1] < cvs[2] and cvs[2] > 5 and distinto, \
        ("el CV pierde sentido si μ ≈ 0 (explota) o μ < 0: solo es interpretable para variables POSITIVAS con "
         "media lejos de cero (pesos, precios, tiempos) — no para temperaturas en °C ni para diferencias centradas")


MODELO = Modelo(
    id="e29", nivel=2,
    nombre="El coeficiente de variación",
    xlabel="escala de los datos  (×c)", ylabel="σ  y  CV(%)",
    parametros=[
        Parametro("escala", _P0["escala"], 0.2, 5.0, 0.1, "Escala de los datos (×c)",
                  grupo="descriptiva", definicion="multiplica todos los datos; σ cambia pero el CV (dispersión relativa) no"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Qué varía más: el peso de los elefantes o el de los ratones? (Comparar sus desviaciones no sirve — ¿entonces?)",
        variables=[("CV", "coeficiente de variación = σ/μ (dispersión relativa, sin unidades)"),
                   ("σ", "desviación estándar (absoluta, con unidades)"),
                   ("μ", "la media (la escala respecto a la que se relativiza)")],
        derivacion=["CV = \\frac{\\sigma}{\\mu} \\times 100\\% \\quad (\\mu > 0)",
                    "\\text{al multiplicar los datos por } c > 0: \\quad \\mu \\to c\\,\\mu, \\quad \\sigma \\to c\\,\\sigma",
                    "\\frac{c\\,\\sigma}{c\\,\\mu} = \\frac{\\sigma}{\\mu} \\;\\Rightarrow\\; CV(cX) = CV(X)"],
        contexto=("El coeficiente de variación resuelve un problema que la "
                  "desviación estándar no puede: comparar la dispersión de cosas "
                  "medidas en escalas distintas. La desviación del peso de los "
                  "elefantes será de cientos de kilos, y la del peso de los ratones "
                  "de unos pocos gramos —comparar esos dos números es absurdo, no "
                  "porque los elefantes 'varíen más', sino porque son más grandes en "
                  "todo—. Lo que tiene sentido es preguntar por la variabilidad "
                  "RELATIVA al tamaño típico: ¿se aparta el peso de un elefante de "
                  "su media, en proporción, más o menos que el de un ratón? Eso es "
                  "el CV = σ/μ, la desviación estándar expresada como fracción "
                  "(o porcentaje) de la media. Al dividir dos cantidades en las "
                  "mismas unidades, el CV queda ADIMENSIONAL —un número puro— y, por "
                  "lo tanto, INVARIANTE A LA ESCALA: si mides las mismas cosas en "
                  "gramos o en kilos, en soles o en dólares, la desviación cambia "
                  "pero el CV no. Esa invariancia es exactamente lo que lo hace "
                  "comparable entre variables. Se usa para todo lo que exige comparar "
                  "variabilidades: en finanzas, para comparar la variabilidad de los "
                  "precios de acciones que cotizan a niveles distintos; en control de calidad, para comparar la "
                  "precisión de procesos que producen piezas de tamaños distintos; "
                  "en biología, para comparar cuán variable es un rasgo entre "
                  "especies. Un CV bajo indica un proceso o rasgo "
                  "consistente; uno alto, muy variable. Pero el CV tiene una "
                  "trampa importante: solo tiene sentido para variables POSITIVAS "
                  "con media lejos de cero. Si la media se acerca a cero, el CV "
                  "explota (dividir por casi nada); si la variable puede ser "
                  "negativa o su cero es arbitrario (temperaturas en Celsius, "
                  "diferencias, retornos que pueden ser negativos), el CV pierde "
                  "sentido —relativizar a una media que no es un 'tamaño' genuino no "
                  "significa nada—. Usado donde corresponde (pesos, precios, "
                  "tiempos, conteos), es la medida correcta de 'cuán disperso "
                  "relativo a su tamaño'."),
        autores=("Las obras citadas: Newbold, Carlson y Thorne (2008), para la definición y el ejemplo de "
                 "las acciones; Pérez López, que lo llama coeficiente de variación de Pearson, para la "
                 "falta de unidades."),
        supuestos=[
            "Variable POSITIVA con media claramente mayor que cero y con un cero ABSOLUTO significativo (razón/ratio scale, e05): pesos, precios, tiempos, conteos — no temperaturas en °C ni diferencias centradas.",
            "Se compara dispersión RELATIVA: dos variables con el mismo CV son 'igual de variables' en proporción a su tamaño, aunque sus desviaciones absolutas difieran.",
            "Hereda la no robustez de σ y μ (e32): outliers distorsionan tanto el numerador como el denominador.",
        ],
        ecuaciones=[
            Ecuacion("CV = \\frac{\\sigma}{\\mu} \\times 100\\% \\quad (\\mu > 0)", "coeficiente de variación",
                     "la desviación típica en porcentaje de la media",
                     Fuente(715, "61", 85, "una medida de la dispersión relativa que expresa la desviación típica en porcentaje", "definición"), "(3.10)", relacion="literal"),
            Ecuacion("V = \\frac{\\sigma}{\\bar x}: \\quad \\frac{c\\,\\sigma}{c\\,\\bar x} = V", "adimensional",
                     "al hacer el cociente se eliminan las unidades: cambiar la escala no lo cambia",
                     Fuente(608, "84", 92, "al efectuar el cociente eliminamos las unidades, y por tanto V es", "sin unidades"), "s. n.", relacion="algebra",
                     pasos="de V = σ/x̄: al multiplicar los datos por c > 0, σ y x̄ se multiplican por c, que se cancela («al efectuar el cociente eliminamos las unidades»)",
                     notacion="V → CV")],
        intuicion=("El coeficiente de variación es la respuesta a '¿mucho respecto a "
                   "qué?'. Una desviación de 10 es enorme si la media es 20 (CV=50%, "
                   "los datos están por todos lados) e insignificante si la media es "
                   "10.000 (CV=0.1%, un proceso de relojería). El CV pone la "
                   "dispersión en perspectiva de tamaño, que es como el mundo real "
                   "la juzga: un error de un centímetro es catastrófico al fabricar "
                   "un chip y trivial al construir una carretera. Por eso es la "
                   "medida correcta para preguntas de CONSISTENCIA relativa: qué "
                   "proceso es más preciso, qué activo es más arriesgado por unidad "
                   "de valor, qué rasgo es más estable entre especies. Su lección "
                   "más útil es también su advertencia: solo funciona cuando "
                   "'relativo a la media' significa algo, es decir, cuando la media "
                   "es un tamaño genuino y positivo. Aplicarlo a temperaturas en "
                   "Celsius (donde el cero es arbitrario) o a retornos que pueden ser "
                   "negativos da números sin sentido —el CV de una variable centrada "
                   "en cero explota o cambia con solo mover el origen—. Saber cuándo "
                   "una medida aplica y cuándo no es, en el fondo, la competencia "
                   "central de la estadística: no hay medida universal, hay medidas "
                   "correctas para preguntas concretas."),
        equilibrio=("El CV = σ/μ es adimensional e invariante a la escala "
                    "(CV(cX)=CV(X)), lo que lo hace comparable entre variables. "
                    "Explota si μ→0 y pierde sentido si la variable puede ser "
                    "negativa o su cero es arbitrario. Bajo = consistente; alto = "
                    "muy variable. Solo para variables positivas de razón."),
        limitaciones=[
            "Solo para variables positivas con cero absoluto: sin sentido para temperaturas en °C, retornos que pueden ser negativos, o diferencias centradas (donde μ puede ser 0 o el origen es arbitrario).",
            "Inestable si la media es pequeña: al dividir por μ, un μ cercano a cero dispara el CV, volviéndolo poco fiable.",
            "No robusto: usa σ y μ, que los outliers distorsionan; una dispersión relativa robusta usaría los cuartiles.",
        ],
        evolucion=("Lleva la dispersión (desviación, e27-e28) a su forma RELATIVA e "
                   "invariante a la escala, permitiendo comparar variabilidad entre "
                   "variables distintas —lo que la desviación absoluta no puede—. Es "
                   "pariente del índice D9/D1 (e25, desigualdad relativa). Junto con la "
                   "estandarización (e28, que relativiza cada dato) completa la idea "
                   "de 'dispersión en contexto'. Sigue la FORMA de la distribución: "
                   "asimetría (e30) y curtosis (e31)."),
        fuentes=[Fuente(715, "61", 85, "una medida de la dispersión relativa que expresa la desviación típica en porcentaje",
                        "definición del CV (solo si la media es positiva)"),
                 Fuente(715, "61", 85, "El coeficiente de variación resuelve este problema teniendo en cuenta la escala",
                        "por qué compara variables de escalas distintas")],
        graficos=[FuenteGrafica("deriva", Fuente(715, "61", 85, "una medida de la dispersión relativa que expresa la desviación típica en porcentaje",
                                           "el coeficiente de variación"),
                                "(3.10)", ejes="factor de escala c (x); σ y CV en % (y)",
                                como="σ(cX) = cσ y CV(cX) = CV por la ecuación 3.10",
                                busqueda=[715, 896, 723, 11084, 11085])],
    ),
    escenarios=[
        Escenario("a_la_mitad", "unidades el doble de grandes (×0,5)",
                  {"escala": 0.5},
                  "si cada dato se expresa en una unidad el doble de grande, la desviación y la media "
                  "caen a la mitad y el CV queda igual: no depende de la vara.",
                  cadena=["multiplicar los datos por 0,5", "σ cae a la mitad", "μ cae a la mitad",
                          "CV = σ/μ no cambia"],
                  fuente=Fuente(608, "84", 92, "al efectuar el cociente eliminamos las unidades, y por tanto V es", "no depende de las unidades")),
        Escenario("reescalado", "cambiar de unidades (×3)",
                  {"escala": 3.0},
                  "al multiplicar los datos por 3 (p.ej. cambiar de unidades), la "
                  "desviación se triplica pero el CV NO cambia: la variabilidad "
                  "relativa es la misma, solo cambió la vara. Esa invariancia es "
                  "todo el punto del CV.",
                  cadena=["multiplicar los datos ×3 (cambio de unidades)", "σ se triplica (cambia con la escala)",
                          "μ también se triplica", "CV = σ/μ NO cambia (invariante)"],
                  fuente=Fuente(715, "61", 85, "El coeficiente de variación resuelve este problema teniendo en cuenta la escala", "no depende de la escala")),
    ],
    verificaciones=[
        Verificacion("CV = σ/μ (dispersión relativa)", _v_definicion),
        Verificacion("el CV es invariante a la escala (CV(cX)=CV(X))", _v_invariante_escala),
        Verificacion("el CV compara variables de escalas distintas", _v_compara_escalas),
        Verificacion("el CV pierde sentido si μ ≈ 0 o μ < 0", _v_indefinido_media_cero),
    ],
    notas="CV=σ/μ: dispersión RELATIVA, adimensional, invariante a la escala (CV(cX)=CV(X)). Compara variabilidad entre variables de escalas distintas (elefantes vs ratones) algo que las desviaciones no permiten. Solo para variables positivas con media lejos de 0; explota si μ→0.",
)

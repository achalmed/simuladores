"""simuladores/estadistica/modelos/nivel_02/e22_media_armonica.py — la media armónica (sección II, tema 22).

El promedio correcto para RAZONES y TASAS sobre un numerador común: velocidades
sobre distancias iguales, precios por unidad, densidades. HM = n/Σ(1/xᵢ) =
recíproco de la media de los recíprocos. El caso clásico: ir 60 km a 30 km/h y
volver 60 km a 60 km/h NO promedia 45 km/h (aritmética), sino 40 —porque se
pasa MÁS TIEMPO a la velocidad lenta—, y eso es la media armónica. Cierra la
familia de promedios y la desigualdad completa: HM ≤ GM ≤ AM.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_A = 30.0                                             # primera velocidad (fija), km/h


def _medias(v2):
    x = np.array([_A, float(v2)])
    am = float(x.mean())
    gm = float(np.exp(np.mean(np.log(x))))
    hm = float(len(x) / np.sum(1.0 / x))
    return x, am, gm, hm


def _curvas(p):
    v2 = p["v2"]
    grid = np.linspace(10, 90, 180)
    am = np.array([_medias(v)[1] for v in grid])
    gm = np.array([_medias(v)[2] for v in grid])
    hm = np.array([_medias(v)[3] for v in grid])
    _, a0, g0, h0 = _medias(v2)
    return {"lineas": {"aritmética AM (la ingenua)": (grid, am, config.ROJO),
                       "geométrica GM": (grid, gm, config.DORADO),
                       "armónica HM (la correcta para tasas)": (grid, hm, config.AZUL2)},
            "puntos": [(v2, h0, f"v₂={v2:.0f} → HM {h0:.1f}")],
            "anotacion": (f"velocidades [30, {v2:.0f}] km/h sobre distancias iguales\n"
                          f"HM = {h0:.1f} ≤ GM = {g0:.1f} ≤ AM = {a0:.1f}\n"
                          "la velocidad media es la ARMÓNICA (más tiempo a la lenta)")}


def _resultados(p):
    v2 = p["v2"]
    x, am, gm, hm = _medias(v2)
    return {"segunda velocidad v₂": float(v2),
            "media aritmética (respuesta INGENUA)": am,
            "media geométrica": gm,
            "media armónica (velocidad media REAL)": hm,
            "HM ≤ GM ≤ AM (ordenadas)": 1.0 if hm <= gm <= am else 0.0,
            "error de usar AM en vez de HM": am - hm}


def _ecuaciones_calibradas(p):
    v2 = p["v2"]
    x, am, gm, hm = _medias(v2)
    return [f"\\mathrm{{HM}} = \\frac{{n}}{{\\sum 1/x_i}} = \\frac{{2}}{{1/30 + 1/{v2:.0f}}} = {hm:.1f}",
            f"\\mathrm{{HM}} \\leq \\mathrm{{GM}} \\leq \\mathrm{{AM}}:\\ {hm:.1f} \\leq {gm:.1f} \\leq {am:.1f}"]


_P0 = {"v2": 60.0}


def _v_formula_reciproca():
    x, am, gm, hm = _medias(60.0)
    hm_directa = float(1.0 / np.mean(1.0 / x))
    return abs(hm - hm_directa) < 1e-12, \
        (f"la media armónica = recíproco de la media de los recíprocos = 1/media(1/x) = {hm:.1f}: se promedia "
         "'al revés' porque la magnitud que se conserva (el tiempo, sobre distancia fija) es inversa a la tasa")


def _v_cadena_desigualdades():
    ok = all(_medias(v)[3] <= _medias(v)[2] + 1e-9 <= _medias(v)[1] + 2e-9 for v in (20, 45, 80))
    x, am, gm, hm = _medias(20.0)
    return ok, \
        (f"HM ≤ GM ≤ AM SIEMPRE (la cadena completa de las medias): {hm:.1f} ≤ {gm:.1f} ≤ {am:.1f} — las tres "
         "coinciden solo si los valores son iguales; la armónica es la más 'pesimista', la aritmética la más 'optimista'")


def _v_ejemplo_velocidad():
    x, am, gm, hm = _medias(60.0)                     # 30 y 60 km/h
    return abs(am - 45.0) < 1e-9 and abs(hm - 40.0) < 1e-9, \
        (f"ir a 30 y volver a 60 km/h (distancias iguales): la velocidad media NO es {am:.0f} (aritmética) sino "
         f"{hm:.0f} (armónica) — se tarda el doble a 30 que a 60, así que el tiempo total pesa hacia la velocidad lenta")


def _v_correcta_para_tasas():
    # el viaje hecho cuenta: distancia total / tiempo total con tramos iguales; y con TIEMPOS iguales, la aritmética
    v = np.array([30.0, 60.0, 90.0])
    por_distancia = 3 * 60.0 / np.sum(60.0 / v)
    por_tiempo = float(np.sum(v * 2.0) / (3 * 2.0))
    hm, am = len(v) / np.sum(1 / v), float(v.mean())
    return abs(por_distancia - hm) < 1e-12 and abs(por_tiempo - am) < 1e-12, \
        (f"tres tramos de igual DISTANCIA a 30, 60 y 90 km/h: distancia/tiempo = {por_distancia:.2f} = HM; tres tramos de "
         f"igual TIEMPO: {por_tiempo:.0f} = AM — la media correcta depende de qué se mantiene constante")


MODELO = Modelo(
    id="e22", nivel=2,
    nombre="La media armónica",
    xlabel="segunda velocidad  v₂ (km/h)", ylabel="media (km/h)",
    parametros=[
        Parametro("v2", _P0["v2"], 10.0, 90.0, 5.0, "Segunda velocidad v₂ (km/h)",
                  grupo="descriptiva", definicion="la primera es 30; la velocidad media del viaje ida-vuelta es la armónica"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si vas a 30 km/h y vuelves a 60 km/h por el mismo camino, ¿tu velocidad media es 45? (No, es 40.) ¿Por qué?",
        variables=[("xᵢ", "las tasas o razones (velocidades, precios por unidad)"),
                   ("HM", "media armónica = n / Σ(1/xᵢ)"),
                   ("HM ≤ GM ≤ AM", "la cadena completa de las medias")],
        derivacion=["\\frac{1}{\\mathrm{HM}} = \\frac{1}{n}\\sum \\frac{1}{x_i} \\;\\Rightarrow\\; \\mathrm{HM} = \\frac{n}{\\sum 1/x_i}",
                    "\\text{tramos de igual distancia } d \\text{ a velocidades } x_i: \\text{ el tiempo de cada uno es } d/x_i",
                    "\\text{velocidad media} = \\frac{\\text{distancia total}}{\\text{tiempo total}} = \\frac{n\\,d}{\\sum d/x_i} = \\frac{n}{\\sum 1/x_i} = \\mathrm{HM}",
                    "\\mathrm{HM} \\leq \\mathrm{GM} \\leq \\mathrm{AM}"],
        contexto=("La media armónica es la tercera y menos conocida de las medias "
                  "clásicas, y la que atrapa a casi todos con el problema de la "
                  "velocidad promedio. Si recorres 60 km a 30 km/h y vuelves los "
                  "mismos 60 km a 60 km/h, la tentación es promediar 30 y 60 y decir "
                  "45 km/h. Está mal: la velocidad media del viaje completo es 40 "
                  "km/h. La razón es que pasas MÁS TIEMPO a la velocidad lenta —2 "
                  "horas a 30, solo 1 hora a 60—, así que la velocidad baja domina "
                  "el promedio. Formalmente, la velocidad media es la distancia "
                  "total sobre el tiempo total, y al hacer esa cuenta aparece la "
                  "media armónica: HM = n / Σ(1/xᵢ), el recíproco de la media de los "
                  "recíprocos. La clave conceptual es que la media armónica es la "
                  "correcta cuando lo que se promedia son TASAS o razones y lo que "
                  "se mantiene constante es el NUMERADOR (la distancia, no el "
                  "tiempo). Aparece en muchos lugares: el precio promedio por unidad "
                  "cuando compras cantidades iguales de dinero (no de producto), el "
                  "promedio de productividades, rendimientos o tipos de cambio (Pérez López) y el "
                  "F1, que combina precisión y exhaustividad (e236). Y completa la desigualdad de las medias en "
                  "su forma total: HM ≤ GM ≤ AM, siempre, con igualdad solo si todos "
                  "los valores coinciden. Las tres son promedios legítimos, pero "
                  "cada uno es el correcto para un tipo distinto de dato: la "
                  "aritmética para cantidades que se suman, la geométrica para "
                  "factores que se multiplican, la armónica para tasas sobre un "
                  "numerador común. Usar la que no toca no es un error menor: da la "
                  "respuesta equivocada, como los 45 km/h que no fueron."),
        autores=("Las obras citadas: Pérez López, para la definición y la relación entre los promedios "
                 "(fórmula de Foster), y Martínez Bencardino (2012), para la velocidad media."),
        supuestos=[
            "Datos POSITIVOS: la media armónica exige valores positivos (hay recíprocos).",
            "Apropiada para TASAS/razones con numerador común constante (distancia fija, dinero fijo): si lo constante es el denominador, la correcta es la aritmética.",
            "Es la más sensible a los valores PEQUEÑOS (los recíprocos grandes dominan): un valor cercano a cero la arrastra hacia abajo.",
        ],
        ecuaciones=[
            Ecuacion("\\frac{1}{\\mathrm{HM}} = \\frac{1}{n}\\sum_{i=1}^n \\frac{1}{x_i}", "media armónica",
                     "su inversa es la media aritmética de los inversos",
                     Fuente(608, "77", 85, "la inversa de la media armónica es la media aritmética de los inversos", "definición"), "s. n.", relacion="literal",
                     notacion="H → HM; con frecuencias n_i = 1 y N = n; la obra imprime H = N/Σ(n_i/x_i) y lo dice al revés con palabras"),
            Ecuacion("\\mathrm{HM} \\leq \\mathrm{GM} \\leq \\mathrm{AM}", "la cadena de las medias",
                     "se demuestra para una misma distribución; iguales solo si los datos coinciden",
                     Fuente(608, "80", 88, "Relación entre promedios y fórmula de Foster", "H ≤ G ≤ X̄"), "s. n.", relacion="literal",
                     notacion="H, G, X̄ → HM, GM, AM")],
        intuicion=("La media armónica es la que 'sabe' que a velocidad lenta se "
                   "tarda más, y por eso le da más peso —no porque haya más datos "
                   "lentos, sino porque cada dato lento ocupa más de la magnitud que "
                   "importa (el tiempo)—. Es el promedio pesimista de la familia: "
                   "siempre el más bajo de los tres, arrastrado por los valores "
                   "pequeños. La intuición para saber cuál media usar es preguntar "
                   "'¿qué se mantiene constante?': si sumo cosas (notas, ingresos), "
                   "aritmética; si multiplico factores (tasas de crecimiento), "
                   "geométrica; si promedio tasas sobre algo fijo (velocidad sobre "
                   "distancia, precio sobre dinero), armónica. La "
                   "moraleja del error de los 45 km/h excede a la velocidad: al promediar razones "
                   "con el mismo numerador, la aritmética nunca da menos que la armónica, "
                   "y solo coinciden si todas las razones son iguales. El F1 (e236) "
                   "combina precisión y exhaustividad con media armónica: si una de las "
                   "dos es baja, el promedio es bajo."),
        equilibrio=("La media armónica es única (para datos positivos), la más "
                    "pequeña de las tres (HM ≤ GM ≤ AM), con igualdad solo si todos "
                    "los valores coinciden. Es la más sensible a los valores "
                    "pequeños. No hay 'equilibrio' que resolver: es el promedio "
                    "correcto de tasas sobre numerador común."),
        limitaciones=[
            "Solo datos positivos: ceros o negativos la indefinen o rompen (recíprocos).",
            "Muy sensible a valores pequeños: un dato cercano a cero domina y la desploma — poco robusta hacia abajo.",
            "Fácil de usar mal: es correcta solo cuando el numerador es constante; si lo constante es el denominador, la respuesta correcta es la aritmética — distinguir el caso exige pensar en qué se conserva.",
        ],
        evolucion=("Cierra la familia de promedios —aritmética (e17), geométrica "
                   "(e21), armónica (e22)— y la desigualdad completa HM ≤ GM ≤ AM, "
                   "cada una óptima para su tipo de dato (sumas, factores, tasas). "
                   "Reaparece en el F1 (e236, media armónica de precisión y "
                   "exhaustividad) y en cualquier promedio de razones. Con la mediana (e18), la "
                   "moda (e19) y las cuatro medias, la tendencia central queda completa; sigue la "
                   "DISPERSIÓN (cuartiles e23, rango e26, varianza e27)."),
        fuentes=[Fuente(608, "77", 85, "la inversa de la media armónica es la media aritmética de los inversos",
                        "definición y uso (velocidades, tiempos, rendimientos)"),
                 Fuente(608, "80", 88, "Media armónica :s Media geométrica :s Media aritmética",
                        "H ≤ G ≤ A (el texto de la hoja lee «:s» por ≤)"),
                 Fuente(716, "116", 138, "En este caso en particular, debe aplicarse la media armónica",
                        "el ejemplo de la velocidad media")],
        graficos=[FuenteGrafica("deriva", Fuente(608, "80", 88, "Media armónica :s Media geométrica :s Media aritmética",
                                           "las tres medias y su orden"),
                                "fórmula de Foster", ejes="segunda velocidad (x) y media (y)",
                                como="las medias M(−1), M(0) y M(1) de la fórmula de Foster para 30 y v₂ km/h",
                                busqueda=[715, 896, 723, 11084, 11085, 608, 716, 9578])],
    ),
    escenarios=[
        Escenario("valor_pequeno", "un valor pequeño (v₂ = 10)",
                  {"v2": 10.0},
                  "con un tramo a 10 km/h la armónica cae a 15, muy por debajo de la "
                  "aritmética (20): los recíprocos de los valores pequeños dominan, y por eso "
                  "no se aconseja con datos cercanos a cero.",
                  cadena=["v₂ = 10 (muy lenta)", "su recíproco domina la suma", "HM = 15",
                          "lejos de AM = 20"],
                  fuente=Fuente(608, "77", 85, "No es aconsejable en distribuciones de variables con valores pequeños", "los valores pequeños")),
        Escenario("muy_distintas", "velocidades muy distintas (v₂ = 90)",
                  {"v2": 90.0},
                  "con 30 y 90 km/h, la aritmética diría 60, pero la velocidad "
                  "media real es la armónica, 45: el tiempo a 30 (mucho) pesa más "
                  "que el tiempo a 90 (poco). Cuanto más distintas las tasas, mayor "
                  "el error de la aritmética.",
                  cadena=["v₂ = 90 (muy distinta de 30)", "se tarda 3× más a 30 que a 90",
                          "el tiempo total pesa hacia la lenta", "HM = 45 (no 60): la armónica acierta"],
                  fuente=Fuente(716, "116", 138, "En este caso en particular, debe aplicarse la media armónica", "la velocidad media no es la aritmética")),
    ],
    verificaciones=[
        Verificacion("HM = 1/media(1/x) (recíproco de recíprocos)", _v_formula_reciproca),
        Verificacion("HM ≤ GM ≤ AM siempre (la cadena completa)", _v_cadena_desigualdades),
        Verificacion("velocidad 30/60: media 40 (armónica), no 45", _v_ejemplo_velocidad),
        Verificacion("es la correcta para tasas sobre numerador común", _v_correcta_para_tasas),
    ],
    notas="Media armónica HM = n/Σ(1/xᵢ): el promedio de TASAS sobre numerador común. Ir a 30 y volver a 60 da 40 km/h (no 45): más tiempo a la lenta. Cierra HM ≤ GM ≤ AM. Solo datos positivos; sensible a valores pequeños. También el F1 (e236).",
)

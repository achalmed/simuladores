"""simuladores/estadistica/modelos/nivel_02/e19_moda.py — la moda (sección II, tema 19).

El valor más FRECUENTE. Es la tercera medida de tendencia central (con media
e17 y mediana e18), y la única que sirve para datos CUALITATIVOS/nominales
—donde "promediar" u "ordenar" no tienen sentido (¿el color promedio? ¿la
religión mediana?)—. Puede no existir (todos distintos), no ser única
(bimodal, multimodal), y en general no coincide con media y mediana. El
modelo muestra una distribución de frecuencias como barras y deja añadir copias
de un valor retador para ver cómo la moda cambia o empata.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_VALORES = np.arange(1, 9)                            # 1..8
_BASE = np.array([1, 2, 4, 3, 7, 3, 2, 1])           # frecuencias base; moda = valor 5 (7 veces)
_RETADOR = 3                                          # el valor cuya frecuencia sube el parámetro


def _frecuencias(extra):
    f = _BASE.copy()
    f[_RETADOR - 1] += int(extra)
    return f


def _moda(f):
    top = f.max()
    return [int(_VALORES[i]) for i in range(len(f)) if f[i] == top]


def _curvas(p):
    f = _frecuencias(p["extra"])
    modas = _moda(f)
    colores = [config.DORADO if v in modas else config.AZUL2 for v in _VALORES]
    return {"barras": ([str(v) for v in _VALORES], list(f), colores),
            "anotacion": (f"moda = {', '.join(map(str, modas))} (valor más frecuente, {int(f.max())} veces)\n"
                          f"{'BIMODAL: dos valores empatan en el máximo' if len(modas) > 1 else 'una sola moda'}\n"
                          "la moda sirve para datos nominales (media y mediana, no)")}


def _resultados(p):
    f = _frecuencias(p["extra"])
    datos = np.repeat(_VALORES, f)
    modas = _moda(f)
    return {"moda (la menor si hay varias)": float(modas[0]),
            "moda mayor": float(modas[-1]),
            "frecuencia de la moda": float(f.max()),
            "número de modas": float(len(modas)),
            "media (comparación)": float(datos.mean()),
            "mediana (comparación)": float(np.median(datos))}


def _ecuaciones_calibradas(p):
    f = _frecuencias(p["extra"])
    modas = _moda(f)
    return [f"\\text{{moda}} = \\arg\\max_v \\ \\mathrm{{frecuencia}}(v) = {{{', '.join(map(str, modas))}}}",
            f"\\mathrm{{frec}}(3) = {int(f[2])},\\quad \\mathrm{{frec}}(5) = {int(f[4])}"]


_P0 = {"extra": 0}


def _v_es_el_mas_frecuente():
    f = _frecuencias(0)
    modas = _moda(f)
    return modas == [5] and f[4] == f.max(), \
        (f"la moda es el valor MÁS FRECUENTE (5, con {int(f.max())} apariciones): el pico de la distribución — "
         "argmax de las frecuencias, no un promedio ni una posición")


def _v_sirve_nominal():
    # recodificar las categorías (cambiarles el número) no cambia la categoría más común; sí la media y la mediana
    datos = np.repeat(_VALORES, _BASE)
    permutadas = np.random.default_rng(3).permutation(_VALORES)
    nuevos = permutadas[datos - 1]
    cambia_media = abs(nuevos.mean() - permutadas[int(round(datos.mean())) - 1]) > 1e-9
    v, c = np.unique(nuevos, return_counts=True)
    misma = int(v[np.argmax(c)]) == int(permutadas[_moda(_BASE)[0] - 1])
    return misma and cambia_media, \
        ("la moda es la única medida de centro que no cambia al reetiquetar las categorías: con códigos permutados "
         "la categoría más común es la misma y la media de los códigos ya es otra — por eso sirve para datos nominales")


def _v_bimodal():
    # al igualar la frecuencia del retador (3) con la de la moda (5), hay dos modas
    extra = _BASE[4] - _BASE[_RETADOR - 1]           # cuánto falta para empatar en el pico
    modas = _moda(_frecuencias(extra))
    return len(modas) == 2 and set(modas) == {3, 5}, \
        (f"al empatar las frecuencias aparecen DOS modas ({', '.join(map(str, modas))}): la moda puede no ser "
         "única (bimodal, multimodal) — puede ser señal de dos grupos mezclados")


def _v_difiere_de_media():
    f = _frecuencias(0)
    datos = np.repeat(_VALORES, f)
    moda = _moda(f)[0]
    return abs(moda - datos.mean()) > 0.3, \
        (f"la moda ({moda}) y la mediana ({np.median(datos):.0f}) coinciden aquí, pero la media ({datos.mean():.1f}) no: "
         "las tres medidas de centro solo tienen por qué coincidir en una distribución simétrica de un pico")


MODELO = Modelo(
    id="e19", nivel=2,
    nombre="La moda",
    xlabel="valor", ylabel="frecuencia",
    parametros=[
        Parametro("extra", _P0["extra"], 0, 8, 1, f"Copias extra del valor {_RETADOR}",
                  grupo="descriptiva", definicion="sube la frecuencia del retador; con 3 copias más empata con el 5 (bimodal); con más de 3, la moda pasa a ser el 3"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuál es el valor 'típico' cuando ni siquiera se puede promediar — por ejemplo, el color o la marca más común?",
        variables=[("moda", "el valor (o categoría) más frecuente"),
                   ("frecuencia", "cuántas veces aparece cada valor"),
                   ("unimodal / bimodal", "un valor o dos con la frecuencia máxima")],
        derivacion=["\\text{contar la frecuencia de cada valor: } \\mathrm{frec}(v)",
                    "\\text{moda} = \\arg\\max_v \\ \\mathrm{frec}(v) \\quad(\\text{el pico})",
                    "\\text{si dos valores empatan en el máximo} \\Rightarrow \\text{dos modas (bimodal)}"],
        contexto=("La moda es el valor que más se repite. Su virtud aparece cuando los datos NO son "
                  "numéricos: no tiene sentido preguntar por el color 'promedio' de los autos ni por la "
                  "religión 'mediana' de un país, pero sí por el color o la religión MÁS COMÚN. Es la única "
                  "de las tres medidas de centro que se aplica a datos nominales (e05). Para datos "
                  "numéricos conviene mirarla junto a la media y la mediana: en una distribución simétrica "
                  "de un pico las tres coinciden; en una sesgada se separan (con sesgo a la derecha, la "
                  "media suele ser la mayor). Puede NO EXISTIR (si ningún valor se repite más que otro) y "
                  "puede NO SER ÚNICA (si dos o más valores empatan en el máximo). Dos picos son a veces la "
                  "pista de que en los datos conviven DOS POBLACIONES distintas (Mendenhall y otros): en "
                  "ese caso la media de todos cae entre los dos grupos y no describe a ninguno, como en la "
                  "población de e02."),
        autores=("Las obras citadas: Anderson, Sweeney y Williams (2012), Newbold, Carlson y Thorne "
                 "(2008), Illowsky y Dean (2023) y Diez, Çetinkaya-Rundel y Barr (2019)."),
        supuestos=[
            "Para datos NOMINALES la moda es la única medida de centro válida; los ORDINALES admiten además la mediana (se pueden ordenar, no promediar).",
            "Para datos CONTINUOS la moda depende del agrupamiento (ancho de los intervalos/bins): distintas particiones pueden dar picos distintos — es la menos estable.",
            "Se reporta junto a media y mediana: su relación revela la forma (simétrica ⇒ coinciden; sesgada ⇒ se separan; bimodal ⇒ quizá dos grupos).",
        ],
        ecuaciones=[
            Ecuacion("\\mathrm{moda} = \\arg\\max_v \\; \\mathrm{frec}(v)", "el valor más frecuente",
                     "un conteo: no promedia ni ordena",
                     Fuente(896, "89", 123, "La moda es el valor que ocurre con mayor frecuencia", "definición de moda"), "s. n.", relacion="literal",
                     notacion="la obra lo dice con palabras: «el valor que ocurre con mayor frecuencia»"),
            Ecuacion("\\text{simétrica y unimodal: moda} = \\text{mediana} = \\text{media}", "cuándo coinciden",
                     "en una distribución simétrica de un pico las tres son iguales; con dos picos, las modas difieren",
                     Fuente(11084, "104", 116, "and the mode is the same as the mean and median", "las tres medidas en la simétrica"), "s. n.", relacion="literal")],
        intuicion=("La moda responde a '¿qué es lo más común?': 'el auto más vendido', 'la talla más "
                   "pedida'. Su poder está en que no necesita números: funciona con categorías puras, donde "
                   "media y mediana son mudas. Su debilidad es que ignora casi toda la información —solo "
                   "mira qué valor gana en frecuencia— y que en datos continuos cambia con el ancho de los "
                   "intervalos. Su lección más útil es la de los picos: si una muestra mezcla salarios de "
                   "jornada completa y de media jornada, el promedio cae entre los dos grupos; las dos modas "
                   "lo delatan. Mezclar dos grupos no siempre da dos modas (si están cerca, se funden en un "
                   "solo pico), y dos picos no siempre son dos grupos. Por eso conviene mirar el histograma "
                   "antes de resumir los datos con UN número: si los grupos existen, se separan (clustering, "
                   "e186) antes de hablar de 'el promedio'."),
        equilibrio=("La moda es el argmax de la frecuencia: única si hay un pico "
                    "claro, múltiple si hay empates, inexistente si todo es "
                    "distinto. Coincide con media y mediana en distribuciones "
                    "simétricas unimodales; se separa de ellas con la asimetría."),
        limitaciones=[
            "Ignora las magnitudes: solo cuenta frecuencias, así que desperdicia información cuando los datos son numéricos (media y mediana la aprovechan).",
            "Inestable en datos continuos: depende del ancho de los intervalos; con pocos datos o bins mal elegidos el 'pico' es artefacto del agrupamiento.",
            "Puede no existir o no ser única: cómodo conceptualmente pero incómodo operativamente; no siempre da 'un número' para resumir.",
        ],
        evolucion=("Completa las tres medidas de tendencia central (media e17, "
                   "mediana e18, moda e19), cada una óptima en su terreno: media "
                   "para simétricas limpias, mediana para sesgadas/robustez, moda "
                   "para nominales y para detectar multimodalidad. Su relación con "
                   "media y mediana anticipa la ASIMETRÍA (e30). La multimodalidad "
                   "que revela motiva el clustering (e186) y recuerda la lección de "
                   "e02: no promediar poblaciones mezcladas."),
        fuentes=[Fuente(896, "89", 123, "La moda es el valor que ocurre con mayor frecuencia",
                        "definición de la moda"),
                 Fuente(715, "51", 75, "es la medida preferida para describir datos numéricos, pero no datos categóricos",
                        "la media no sirve para datos categóricos")],
        graficos=[FuenteGrafica("reproduce", Fuente(11085, "52", 52, "Counting only prominent peaks, the distributions are (left to right)",
                                           "histogramas de uno, dos y varios picos"),
                                "Figure 2.7", ejes="valor (x) y frecuencia (y)",
                                como="las barras de frecuencia de una distribución de un pico y, al subir el retador, de dos (datos propios)")],
    ),
    escenarios=[
        Escenario("sin_empate", "el retador se acerca sin empatar (2 copias más)",
                  {"extra": 2},
                  "con 6 apariciones del 3 frente a 7 del 5 la moda sigue siendo 5, "
                  "aunque ya se ven dos picos: una moda única no garantiza un solo grupo.",
                  cadena=["↑frecuencia del 3 (de 4 a 6)", "aún no alcanza a la del 5 (7)",
                          "moda única = 5", "pero la distribución ya muestra dos picos"],
                  fuente=Fuente(11085, "52", 52, "with a second less prominent peak that was not counted", "un segundo pico menor no cuenta como moda")),
        Escenario("bimodal", "empatar los picos (retador iguala a la moda)",
                  {"extra": 3},
                  "al reforzar el valor 3 hasta empatar con el 5 (7 y 7), aparecen DOS "
                  "modas: la distribución se vuelve bimodal. La media (4,3) y la "
                  "mediana (4,5) caen en el valle entre las dos.",
                  cadena=["subir la frecuencia del retador (3)", "empata el pico con la moda original (5)",
                          "aparecen dos modas (3 y 5)", "la media, 4,3, cae entre las dos"],
                  fuente=Fuente(715, "51", 75, "Ahora vemos que los datos son bimodales", "un empate da dos modas")),
    ],
    verificaciones=[
        Verificacion("la moda es el valor más frecuente (argmax)", _v_es_el_mas_frecuente),
        Verificacion("la moda sirve para datos nominales (media/mediana no)", _v_sirve_nominal),
        Verificacion("la moda puede ser múltiple (bimodal)", _v_bimodal),
        Verificacion("la moda no tiene por qué coincidir con la media", _v_difiere_de_media),
    ],
    notas="La moda = valor más frecuente (argmax de la frecuencia). Única medida de centro para datos NOMINALES. Puede no existir o ser múltiple: la bimodalidad puede delatar dos poblaciones mezcladas. Con media (e17) y mediana (e18) completa la tendencia central.",
)

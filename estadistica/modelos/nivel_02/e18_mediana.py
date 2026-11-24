"""simuladores/estadistica/modelos/nivel_02/e18_mediana.py — la mediana (sección II, tema 18).

La contraparte robusta de la media. Si la media (e17) minimiza el error
CUADRÁTICO (Σ(xᵢ−a)²) y es su talón de Aquiles ante outliers, la mediana
minimiza el error ABSOLUTO (Σ|xᵢ−a|) y es inmune a ellos: parte los datos en
dos mitades y no le importa CUÁNTO de lejos está el valor extremo, solo de qué
lado. Punto de ruptura 50% (hay que corromper la mitad de los datos para
moverla; con n datos, (n−1)/2 de ellos: 43% en la muestra de 7 del modelo). El modelo deja mover un candidato `a` y ver que el error absoluto es
mínimo en la mediana: una función convexa y quebrada, frente a la parábola de la media.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_DATOS = np.array([4, 5, 6, 7, 8, 9, 40], float)    # n=7, mediana=7, media≈11.3 (un outlier: 40)
_MEDIANA = float(np.median(_DATOS))
_MEDIA = float(_DATOS.mean())
_N = len(_DATOS)


def _l1(a):
    return float(np.sum(np.abs(_DATOS - a)))


def _curvas(p):
    a = p["a"]
    grid = np.linspace(1, 15, 200)
    l1 = np.array([_l1(x) for x in grid])
    return {"lineas": {"error absoluto total  $\\sum |x_i-a|$": (grid, l1, config.ROJO)},
            "puntos": [(_MEDIANA, _l1(_MEDIANA), f"mínimo en mediana = {_MEDIANA:.0f}"),
                       (a, _l1(a), f"tu a = {a:.1f}")]
                      + [(float(x), 0.0, "") for x in _DATOS if x <= 15],
            "anotacion": (f"datos: {', '.join(str(int(x)) for x in _DATOS)}\n"
                          f"mediana = {_MEDIANA:.0f} parte en dos mitades; media = {_MEDIA:.1f} (arrastrada por el 40)\n"
                          f"la mediana MINIMIZA el error absoluto: |·| en {_MEDIANA:.0f}, no {_MEDIA:.1f}")}


def _resultados(p):
    a = p["a"]
    return {"mediana": _MEDIANA,
            "media (comparación)": _MEDIA,
            "datos por debajo de la mediana": float(np.sum(_DATOS < _MEDIANA)),
            "datos por encima": float(np.sum(_DATOS > _MEDIANA)),
            "error absoluto en tu a: Σ|xᵢ−a|": _l1(a),
            "error absoluto en la mediana (mínimo)": _l1(_MEDIANA),
            "|media − mediana| (efecto del outlier)": abs(_MEDIA - _MEDIANA)}


def _ecuaciones_calibradas(p):
    a = p["a"]
    return [f"\\text{{mediana}} = x_{{(({_N}+1)/2)}} = x_{{({(_N + 1) // 2})}} = {_MEDIANA:.0f}\\qquad \\text{{media}} = {_MEDIA:.1f}",
            f"\\text{{mediana}} = \\arg\\min_a \\sum |x_i-a|:\\quad \\sum |x_i-{_MEDIANA:.0f}| = {_l1(_MEDIANA):.0f} \\leq "
            f"\\sum |x_i-{a:.1f}| = {_l1(a):.1f}"]


_P0 = {"a": 7.0}


def _v_parte_en_dos():
    debajo = int(np.sum(_DATOS < _MEDIANA))
    encima = int(np.sum(_DATOS > _MEDIANA))
    return debajo == encima, \
        (f"la mediana ({_MEDIANA:.0f}) parte los datos en dos mitades iguales: {debajo} por debajo y {encima} "
         "por encima — es el valor central, el que deja la mitad a cada lado (percentil 50, e24)")


def _v_minimiza_l1():
    grid = np.linspace(1, 20, 3801)
    argmin = grid[int(np.argmin([_l1(x) for x in grid]))]
    return abs(argmin - _MEDIANA) < 0.02, \
        (f"la mediana MINIMIZA el error absoluto: argmin_a Σ|xᵢ−a| = {argmin:.2f} = mediana = {_MEDIANA:.0f}. "
         "Igual que la media minimiza el error CUADRÁTICO (e17), pero con |·| en vez de (·)² — otra pérdida, otro óptimo")


def _v_robusta():
    # mover el outlier 40 → 400 no cambia la mediana (punto de ruptura 50%)
    datos_peor = _DATOS.copy(); datos_peor[-1] = 400.0
    med_peor = float(np.median(datos_peor))
    # y el límite: con 3 de 7 datos corrompidos la mediana sigue entre los sanos; con 4 de 7 ya no
    tres = np.concatenate([_DATOS[:4], [1e6] * 3])
    cuatro = np.concatenate([_DATOS[:3], [1e6] * 4])
    return med_peor == _MEDIANA and np.median(tres) <= _DATOS.max() and np.median(cuatro) == 1e6, \
        (f"llevar el outlier de 40 a 400 NO mueve la mediana (sigue en {_MEDIANA:.0f}); resiste 3 de 7 datos "
         "corrompidos y cede con 4: ROBUSTA, punto de ruptura (n−1)/2n → 50% — a la mediana solo le importa de qué LADO está el dato, no cuán lejos (a la media sí, e17)")


def _v_vs_media_sesgo():
    return abs(_MEDIA - _MEDIANA) > 3, \
        (f"con un outlier, media ({_MEDIA:.1f}) y mediana ({_MEDIANA:.0f}) DIVERGEN: la media se va tras el 40, "
         "la mediana se queda con el grueso — con valores extremos, la mediana describe mejor lo típico")


MODELO = Modelo(
    id="e18", nivel=2,
    nombre="La mediana",
    xlabel="candidato de centro  a", ylabel="error absoluto total",
    parametros=[
        Parametro("a", _P0["a"], 1.0, 15.0, 0.5, "Candidato de centro a",
                  grupo="descriptiva", definicion="valor de prueba; el error absoluto Σ|xᵢ−a| es mínimo en la mediana"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Cuando hay un dato extremo, ¿por qué la mediana describe mejor 'lo típico' que el promedio?",
        variables=[("x₍₁₎…x₍ₙ₎", "los datos ordenados"),
                   ("mediana", "el valor central: parte la muestra en dos mitades"),
                   ("a", "candidato de centro (para ver qué minimiza la mediana)"),
                   ("Σ|xᵢ−a|", "error absoluto total respecto a a")],
        derivacion=["x_{(1)} \\leq \\dots \\leq x_{(n)}, \\quad n \\text{ impar}: \\; \\text{mediana} = x_{((n+1)/2)}",
                    "n \\text{ par}: \\; \\text{mediana} = \\tfrac{1}{2}\\big(x_{(n/2)} + x_{(n/2+1)}\\big)",
                    "\\text{mediana} = \\arg\\min_c E|X-c| \\;\\text{ con los datos como distribución: }\\; \\arg\\min_a \\tfrac{1}{n}\\sum |x_i-a| = \\arg\\min_a \\sum |x_i-a|",
                    "\\text{entre datos, la pendiente de } \\sum |x_i-a| \\text{ es } \\#\\{x_i < a\\} - \\#\\{x_i > a\\}: \\text{ cambia de signo en la mediana}"],
        contexto=("La mediana responde a la misma pregunta que la media —¿cuál es el 'centro' de estos "
                  "datos?— con otra regla del juego, y esa diferencia importa cuando hay valores extremos. "
                  "La media minimiza el error al CUADRADO, y elevar al cuadrado hace que un dato lejano "
                  "pese enormemente: aquí el 40 lleva la media a 11,3 cuando seis de los siete datos están "
                  "entre 4 y 9. La mediana, en cambio, minimiza el error ABSOLUTO: no castiga la magnitud "
                  "de la distancia sino el LADO, y es indiferente a cuán lejos esté el dato extremo. "
                  "Operativamente parte los datos ordenados en dos mitades. Su virtud es la ROBUSTEZ: hay "
                  "que corromper cerca de la mitad de las observaciones para moverla sin límite, mientras "
                  "que a la media le basta un solo dato. Por eso, con datos que tienen valores extremos "
                  "—ingresos, valores de propiedades—, suele preferirse la mediana (Anderson y otros). El "
                  "precio de esa robustez es que ignora información (no le importa si el dato de arriba es "
                  "10 o 10 000): si la población es normal, la media es más eficiente (la varianza de la "
                  "mediana es 1,57 veces la suya con n grande, Newbold y otros). Media y mediana no "
                  "compiten: resuelven problemas distintos (pérdida cuadrática y absoluta)."),
        autores=("Blitzstein y Hwang (2019), para el error absoluto mínimo; Anderson, Sweeney y Williams "
                 "(2012), para la definición y los valores extremos; Koenker (2006), para la pérdida "
                 "absoluta y el punto de ruptura."),
        supuestos=[
            "Datos al menos ORDINALES: la mediana solo necesita poder ordenar (no requiere distancias, a diferencia de la media) — sirve para variables ordinales donde la media no.",
            "Con n impar la mediana es un dato; con n par es el promedio de los dos centrales (una convención).",
            "El interés es el centro bajo pérdida ABSOLUTA (o la robustez ante atípicos); si la población es normal, la media es más eficiente.",
        ],
        ecuaciones=[
            Ecuacion("\\mathrm{mediana} = x_{((n+1)/2)} \\;\\;(n\\text{ impar}), \\quad \\frac{x_{(n/2)}+x_{(n/2+1)}}{2} \\;\\;(n\\text{ par})", "el valor central",
                     "deja la mitad de las observaciones a cada lado; con n par, el promedio de las dos centrales",
                     Fuente(896, "88", 122, "Para un número par de observaciones, la mediana es el promedio de los dos", "la definición de mediana"), "s. n.", relacion="literal",
                     notacion="la obra lo dice con palabras: «el valor de en medio» o el promedio de «los dos valores de en medio»; x₍ᵢ₎ es el i-ésimo dato ordenado"),
            Ecuacion("\\mathrm{mediana} = \\arg\\min_c \\; E|X - c|", "minimiza el error absoluto",
                     "de todos los centros posibles, el que deja menos distancia absoluta total",
                     Fuente(9802, "269", 286, "A value of c that minimizes the mean absolute error", "la mediana y el error absoluto"), "Theorem 6.1.4", relacion="literal",
                     notacion="c → a, con la distribución empírica de los datos")],
        intuicion=("La imagen es una fila de personas ordenadas por estatura: la mediana es la persona del "
                   "medio, y da igual si el más alto mide 2 metros o 3. La media, en cambio, sube si al más "
                   "alto lo reemplaza un gigante, aunque nadie más haya cambiado. La mediana cuenta "
                   "POSICIONES (¿de qué lado caes?); la media pesa MAGNITUDES (¿cuán lejos estás?). Por eso "
                   "es la medida preferida para ingresos y valores de propiedad, donde unos pocos casos muy "
                   "grandes inflan el promedio: el promedio sube cuando los ricos se hacen más ricos aunque "
                   "el resto no cambie; la mediana solo se mueve si cambia quien está en el medio. La "
                   "contracara: al ignorar magnitudes, la mediana tira información. La regla práctica: si "
                   "media ≈ mediana, suele dar igual cuál reportar (aunque la igualdad no prueba la "
                   "simetría); si media ≫ mediana, hay valores altos que arrastran la media y, para "
                   "describir lo típico, conviene la mediana. Si lo que importa es el total (cuánto dinero "
                   "presupuestar), la media sigue siendo la medida."),
        equilibrio=("La mediana es el argmin de Σ|xᵢ−a| (único si n impar; un "
                    "intervalo si n par). Parte los datos 50/50 y tiene punto de "
                    "ruptura 50% — el centro robusto. Diverge de la media cuando los "
                    "datos son asimétricos: media≫mediana señala valores altos que arrastran la media."),
        limitaciones=[
            "Ignora magnitudes: no distingue un dato de arriba en 10 de uno en 10.000 — esa robustez cuesta información; si la población es normal, la media es más eficiente.",
            "Menos tratable algebraicamente: no tiene una fórmula suave como la media (no se deriva igual), lo que complica su teoría de muestreo (aunque hay resultados asintóticos).",
            "Con n par la 'mediana' es una convención (promedio de los dos centrales); y en variables muy discretas puede caer entre valores sin sentido sustantivo.",
        ],
        evolucion=("Completa el par con la media (e17): misma pregunta, pérdidas "
                   "distintas (absoluta vs cuadrática), robustez opuesta (50% vs "
                   "0%). Generaliza a los CUANTILES —cuartiles (e23), percentiles "
                   "(e24), deciles (e25)—, siendo la mediana el percentil 50. Su "
                   "robustez es el tema de las medidas robustas (e32) y la detección "
                   "de atípicos (e33), donde se une con el RIC (rango "
                   "intercuartílico). Con la moda (e19) completa las medidas de tendencia "
                   "central."),
        fuentes=[Fuente(9802, "269", 286, "A value of c that minimizes the mean absolute error",
                        "la mediana minimiza el error absoluto"),
                 Fuente(896, "89", 123, "siempre que un conjunto de datos contiene valores extremos, la mediana suele ser la medida",
                        "la mediana ante valores extremos")],
        graficos=[FuenteGrafica("deriva", Fuente(9802, "269", 286, "A value of c that minimizes the mean absolute error",
                                           "la mediana minimiza E|X − c|"),
                                "Theorem 6.1.4", ejes="candidato c (x) y error absoluto total (y)",
                                como="la función convexa y quebrada Σ|xᵢ − a| con su mínimo en la mediana",
                                busqueda=[715, 896, 723, 11084, 11085, 9802, 250, 542, 383, 733])],
    ),
    escenarios=[
        Escenario("candidato_bajo", "probar un centro bajo (a = 4)",
                  {"a": 4.0},
                  "con a=4 el error absoluto sube respecto al mínimo: mover el "
                  "candidato por debajo de la mediana deja más distancia total. La "
                  "curva de Σ|xᵢ−a| pasa de 42 a 51.",
                  cadena=["elegir a = 4 (< mediana)", "más datos quedan a la derecha que a la izquierda",
                          "el error absoluto Σ|xᵢ−a| aumenta", "solo la mediana lo minimiza"],
                  fuente=Fuente(9802, "269", 286, "A value of c that minimizes the mean absolute error", "otro centro no mejora el error absoluto")),
        Escenario("candidato_en_media", "probar un centro cercano a la MEDIA (a = 11)",
                  {"a": 11.0},
                  "poner el candidato junto a la media (11.3, arrastrada por el outlier) da MÁS "
                  "error absoluto que la mediana (56 frente a 42): para la pérdida absoluta, la media "
                  "es un mal centro justamente por dejarse llevar por el 40.",
                  cadena=["elegir a = 11 (junto a la media, 11.3)", "la media está lejos del grueso de los datos",
                          "el error absoluto es mayor que en la mediana", "confirma: para |·|, la mediana gana"],
                  fuente=Fuente(9802, "269", 286, "A value of c that minimizes the mean absolute error", "la media no minimiza el error absoluto")),
    ],
    verificaciones=[
        Verificacion("la mediana parte los datos en dos mitades", _v_parte_en_dos),
        Verificacion("la mediana minimiza el error absoluto Σ|xᵢ−a|", _v_minimiza_l1),
        Verificacion("la mediana es robusta (punto de ruptura 50%)", _v_robusta),
        Verificacion("con outlier, media y mediana divergen", _v_vs_media_sesgo),
    ],
    notas="La mediana minimiza el error ABSOLUTO Σ|xᵢ−a| (la media minimiza el cuadrático, e17) y es ROBUSTA (ruptura 50% vs 0%). Cuenta posiciones, no magnitudes: describe lo típico. media≫mediana ⇒ valores altos que arrastran la media.",
)

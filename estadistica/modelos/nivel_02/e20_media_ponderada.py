"""simuladores/estadistica/modelos/nivel_02/e20_media_ponderada.py — la media ponderada (sección II, tema 20).

La media cuando las observaciones NO pesan igual. La media simple (e17) da a
cada dato el mismo peso 1/n; la ponderada le da a cada uno un peso wᵢ y calcula
Σwᵢxᵢ/Σwᵢ. Es el promedio correcto cuando los datos representan cantidades
distintas: el promedio ponderado de notas por créditos (el "promedio
ponderado" académico), el rendimiento de una cartera por monto invertido, un
índice de precios por participación. El modelo deja subir el peso de un valor
y ver la media desplazarse hacia él, siempre entre el mínimo y el máximo.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_X = np.array([4.0, 6.0, 10.0])                      # tres valores (p.ej. notas)
_W12 = np.array([1.0, 1.0])                          # pesos fijos de los dos primeros
_SIMPLE = float(_X.mean())                           # media simple = 20/3 ≈ 6.67


def _ponderada(w3):
    w = np.array([_W12[0], _W12[1], float(w3)])
    return float(np.sum(w * _X) / np.sum(w))


def _curvas(p):
    w3 = p["w3"]
    grid = np.linspace(0.2, 10, 160)
    mp = np.array([_ponderada(w) for w in grid])
    return {"lineas": {"media ponderada (según el peso del 10)": (grid, mp, config.AZUL2),
                       f"media simple = {_SIMPLE:.2f}": (grid, np.full(len(grid), _SIMPLE), config.GRIS),
                       "máximo = 10": (grid, np.full(len(grid), 10.0), config.ROJO)},
            "puntos": [(w3, _ponderada(w3), f"peso={w3:.1f} → media {_ponderada(w3):.2f}")],
            "anotacion": (f"valores {[int(v) for v in _X]}, pesos [1, 1, {w3:.1f}]\n"
                          f"media ponderada = Σwᵢxᵢ/Σwᵢ = {_ponderada(w3):.2f}\n"
                          "más peso al 10 la acerca al 10; siempre entre el mín y el máx")}


def _resultados(p):
    w3 = p["w3"]
    w = np.array([_W12[0], _W12[1], float(w3)])
    return {"media ponderada": _ponderada(w3),
            "media simple (pesos iguales)": _SIMPLE,
            "peso del valor 10 (w₃)": float(w3),
            "suma de pesos Σwᵢ": float(np.sum(w)),
            "mínimo de los datos": float(_X.min()),
            "máximo de los datos": float(_X.max())}


def _ecuaciones_calibradas(p):
    w3 = p["w3"]
    return [f"\\bar x_w = \\frac{{\\sum w_i x_i}}{{\\sum w_i}} = \\frac{{4+6+10\\cdot {w3:.1f}}}{{2+{w3:.1f}}} = {_ponderada(w3):.2f}",
            f"\\text{{pesos iguales}} \\Rightarrow \\bar x_w = \\bar x = \\frac{{4+6+10}}{{3}} = {_SIMPLE:.2f}\\ \\text{{(media simple)}}"]


_P0 = {"w3": 1.0}


def _v_reduce_a_simple():
    return abs(_ponderada(1.0) - _SIMPLE) < 1e-9, \
        (f"con pesos iguales (w₃=1) la media ponderada = media simple ({_SIMPLE:.2f}): la media simple es el "
         "caso particular de pesos todos iguales — no son dos fórmulas distintas, una contiene a la otra")


def _v_entre_min_y_max():
    valores = [_ponderada(w) for w in (0.2, 1, 3, 10)]
    return all(_X.min() <= v <= _X.max() for v in valores), \
        (f"la media ponderada SIEMPRE cae entre el mínimo ({_X.min():.0f}) y el máximo ({_X.max():.0f}) de los "
         "datos, sea cual sea el peso: es un promedio (combinación convexa), no puede salirse del rango")


def _v_monotona():
    return _ponderada(10.0) > _ponderada(1.0) > _ponderada(0.2), \
        (f"más peso al valor alto (10) sube la media: {_ponderada(0.2):.2f} → {_ponderada(1.0):.2f} → "
         f"{_ponderada(10.0):.2f} — la media ponderada se mueve hacia los datos que más pesan (créditos, montos, participación)")


def _v_formula():
    # un peso entero equivale a repetir el dato: media simple de 4, 6, 10, 10, 10
    w3 = 3.0
    w = np.array([1.0, 1.0, w3])
    directa = float(np.repeat(_X, w.astype(int)).mean())
    return abs(directa - _ponderada(w3)) < 1e-12 and abs(directa - 8.0) < 1e-12, \
        (f"media ponderada = Σwᵢxᵢ/Σwᵢ = {np.sum(w*_X):.0f}/{np.sum(w):.0f} = {directa:.2f}, la media simple de 4, 6, "
         f"10, 10, 10 (el peso 3 repite el dato): cada dato aporta "
         "proporcional a su peso — el promedio 'justo' cuando las observaciones representan cantidades distintas")


MODELO = Modelo(
    id="e20", nivel=2,
    nombre="La media ponderada",
    xlabel="peso del valor 10  (w₃)", ylabel="valor de la media",
    parametros=[
        Parametro("w3", _P0["w3"], 0.2, 10.0, 0.2, "Peso del valor 10 (w₃)",
                  grupo="descriptiva", definicion="cuánto pesa la observación alta; a más peso, la media se acerca a 10"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Cuando unas observaciones cuentan más que otras (créditos, montos, participación), ¿cómo se promedia?",
        variables=[("xᵢ", "los valores"),
                   ("wᵢ", "el peso de cada valor (créditos, monto, importancia)"),
                   ("x̄_w", "media ponderada = Σwᵢxᵢ / Σwᵢ")],
        derivacion=["\\bar x_w = \\frac{\\sum w_i x_i}{\\sum w_i} = \\sum \\frac{w_i}{\\sum w_j}\\, x_i \\quad (\\text{la fracción de peso de cada dato suma 1})",
                    "\\text{con } w_i \\geq 0: \\quad x_{\\min} \\leq \\bar x_w \\leq x_{\\max}",
                    "w_i = 1 \\;\\Rightarrow\\; \\sum w_i = n \\;\\Rightarrow\\; \\bar x_w = \\frac{\\sum x_i}{n} = \\bar x"],
        contexto=("Muchas veces las observaciones no son intercambiables: unas "
                  "representan más que otras, y promediarlas por igual engaña. El "
                  "ejemplo que todo estudiante conoce es el promedio PONDERADO de "
                  "notas: un curso de 5 créditos debe pesar más en tu promedio que "
                  "uno de 2, porque representa más horas de trabajo; promediar las "
                  "notas 'a secas' (media simple) trataría ambos igual y "
                  "distorsionaría el resultado. La media ponderada resuelve esto "
                  "dándole a cada dato un peso wᵢ y calculando Σwᵢxᵢ/Σwᵢ: la suma de "
                  "los valores multiplicados por sus pesos, dividida por la suma de "
                  "los pesos. Aparece en todas partes: el rendimiento de una cartera "
                  "de inversión (cada activo pesa según el monto invertido), un "
                  "índice de precios como el IPC (cada bien pesa según su "
                  "participación en el gasto, macro/m120), el promedio de "
                  "satisfacción de una empresa (cada sucursal pesa según su número "
                  "de clientes). La relación con la media simple es esclarecedora: "
                  "la media simple NO es una fórmula distinta, es el caso particular "
                  "de la ponderada cuando todos los pesos son iguales —cada dato "
                  "pesa 1/n—. Y como es un promedio genuino (una combinación "
                  "convexa), la media ponderada siempre cae entre el mínimo y el "
                  "máximo de los datos, por más desiguales que sean los pesos: "
                  "ponderar redistribuye la influencia, no inventa valores fuera de "
                  "rango. La clave práctica está en elegir bien los pesos: con otros "
                  "pesos el 'promedio' es otro, así que hay que decir CÓMO se pondera."),
        autores=("Las obras citadas: Newbold, Carlson y Thorne (2008) y Anderson, Sweeney y Williams "
                 "(2012)."),
        supuestos=[
            "Los pesos wᵢ son no negativos y representan la 'importancia' o 'cantidad' de cada observación (créditos, monto, frecuencia, fiabilidad).",
            "Datos cuantitativos (se multiplican por pesos y se promedian): la ponderación exige distancias con sentido.",
            "La elección de los pesos es sustantiva, no estadística: cambiar los pesos cambia el resultado, así que deben justificarse y ser transparentes.",
        ],
        ecuaciones=[
            Ecuacion("\\bar x_w = \\frac{\\sum w_i x_i}{\\sum w_i}", "media ponderada", "cada dato influye según su peso",
                     Fuente(715, "64", 88, "Algunas situaciones requieren un tipo especial de media llamado media ponderada", "la media ponderada"), "(3.12)", relacion="literal"),
            Ecuacion("w_i = 1 \\;\\Rightarrow\\; \\bar x_w = \\frac{\\sum x_i}{n}", "la media simple es el caso de pesos iguales",
                     "la media simple supone que todos los datos tienen la misma importancia",
                     Fuente(715, "65", 89, "Para calcular la media simple, suponemos que cada asignatura tiene la misma importancia", "la media simple como caso particular"), "s. n.", relacion="algebra",
                     pasos="de (3.12) con w_i = 1: Σw_i = n y queda Σx_i/n, la (3.2), que en la p. 65 se aplica a las cuatro notas")],
        intuicion=("La media ponderada es la media 'con sentido de proporción': "
                   "reconoce que no todos los datos representan lo mismo. La imagen "
                   "es la del balancín de e17, pero ahora los pesos que cuelgan de "
                   "cada punto son distintos —un dato con peso 5 tira cinco veces "
                   "más fuerte que uno con peso 1—, y el punto de equilibrio se "
                   "corre hacia donde están los pesos grandes. Por eso tu promedio "
                   "sube más si sacas buena nota en el curso de muchos créditos que "
                   "en el de pocos, y por eso el rendimiento de tu cartera lo "
                   "domina el activo donde pusiste más plata. La lección de fondo, "
                   "que reaparecerá en toda la estadística, es que 'promediar' "
                   "esconde una decisión: la de cómo pesar. La media simple parece "
                   "neutral, pero solo es un caso particular —el de decidir que todo "
                   "pesa igual—, que a menudo NO es lo correcto. Elegir los pesos "
                   "con honestidad (por créditos, por monto, por población) es lo "
                   "que separa un promedio informativo de uno engañoso."),
        equilibrio=("La media ponderada es una combinación convexa de los datos: "
                    "única, y siempre en [mín, máx]. Se reduce a la media simple con "
                    "pesos iguales, y se desplaza monótonamente hacia los datos de "
                    "mayor peso. No hay 'equilibrio' que resolver: es un promedio "
                    "con influencia redistribuida."),
        limitaciones=[
            "Depende críticamente de los pesos: con pesos mal elegidos el promedio engaña — la transparencia sobre la ponderación es esencial.",
            "Como la media simple, NO es robusta: un dato extremo con peso grande la arrastra (hereda la fragilidad de e17; la mediana ponderada sería la versión robusta).",
            "Exige datos cuantitativos y pesos con sentido: no aplica a categorías, y pesos negativos romperían la interpretación de promedio.",
        ],
        evolucion=("Generaliza la media simple (e17) reconociendo que las "
                   "observaciones pueden pesar distinto; la media simple es su caso "
                   "de pesos iguales. Es la base de los índices de precios (macro/m120), la "
                   "esperanza matemática (E[X]=Σ p(x)·x es una media ponderada por "
                   "probabilidades, e49) y la probabilidad total (e43), y la regresión ponderada (e145, "
                   "heterocedasticidad). Junto con las medias geométrica (e21) y "
                   "armónica (e22) completa la familia de promedios."),
        fuentes=[Fuente(715, "64", 88, "Algunas situaciones requieren un tipo especial de media llamado media ponderada",
                        "definición Σwᵢxᵢ/Σwᵢ (ec. 3.12) y su uso en calificaciones"),
                 Fuente(715, "66", 90, "se calcula por medio de una media ponderada, utilizando las poblaciones de los estados",
                        "renta per cápita: los pesos son las poblaciones")],
        graficos=[FuenteGrafica("deriva", Fuente(715, "64", 88, "Algunas situaciones requieren un tipo especial de media llamado media ponderada",
                                           "la media ponderada"),
                                "(3.12)", ejes="peso de una observación (x) y media ponderada (y)",
                                como="x̄_w de la ecuación 3.12 al variar un peso, con la media simple (pesos iguales) y el máximo como referencias",
                                busqueda=[715, 896, 723, 11084, 11085, 608])],
    ),
    escenarios=[
        Escenario("curso_de_tres_creditos", "el 10 es la nota del curso de 3 créditos (w₃ = 3)",
                  {"w3": 3.0},
                  "dos cursos de 1 crédito (4 y 6) y uno de 3 (10): el promedio ponderado es 8, "
                  "no 6,67. Es la cuenta del promedio académico por créditos.",
                  cadena=["↑peso del 10 (3 créditos)", "aporta 30 de los 40 puntos ponderados",
                          "media ponderada = 40/5 = 8", "la simple (6,67) lo subestimaría"],
                  fuente=Fuente(715, "65", 89, "la calificación media correcta es 2,267 y no 2,5", "el promedio por créditos")),
        Escenario("mucho_peso_alto", "mucho peso al valor alto (w₃=10)",
                  {"w3": 10.0},
                  "al darle peso 10 al valor 10, la media ponderada se acerca a 10 "
                  "(≈9.2): el dato de mayor peso domina el promedio, como el activo "
                  "donde invertiste más domina el rendimiento de la cartera.",
                  cadena=["subir el peso del valor 10 (w₃=10)", "ese dato tira diez veces más fuerte",
                          "la media se desplaza hacia el 10 (≈9.2)", "pero sin pasarse de 10 (combinación convexa)"],
                  fuente=Fuente(896, "125", 159, "La opción de los pesos para el cálculo de una media ponderada en particular", "el resultado depende de los pesos")),
    ],
    verificaciones=[
        Verificacion("con pesos iguales se reduce a la media simple", _v_reduce_a_simple),
        Verificacion("siempre cae entre el mínimo y el máximo", _v_entre_min_y_max),
        Verificacion("más peso a un valor la desplaza hacia él", _v_monotona),
        Verificacion("fórmula Σwᵢxᵢ/Σwᵢ", _v_formula),
    ],
    notas="Media ponderada = Σwᵢxᵢ/Σwᵢ: cada dato influye según su peso (créditos, monto, participación). Contiene a la media simple (pesos iguales) y siempre cae en [mín,máx]. La elección de pesos es una decisión sustantiva, no estadística.",
)

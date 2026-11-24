"""simuladores/macro/modelos/nivel_06/m36_senoreaje.py — señoreaje: la curva de Laffer de la inflación (nivel 6).

El gobierno que emite recauda un "impuesto inflación" sobre los saldos reales:
  s(π) = (π/100) · L(π),   con demanda de dinero tipo Cagan  L(π) = a·e^{−bπ}
La base del impuesto HUYE cuando la tasa sube (la gente escapa del dinero):
s(π) tiene forma de Laffer con máximo en π* = 1/b. Más allá del pico, MÁS
inflación recauda MENOS (en el estado estacionario).

Procedencia: Romer (pp. 569-572), con la demanda de Cagan (1956), en la
biblioteca (las citas, en la ficha); calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _s(pi, p):
    return (pi / 100) * p["a"] * np.exp(-p["b"] * pi)


def _curvas(p):
    pi = np.linspace(0, 160, 300)
    pico = 1 / p["b"]
    return {"lineas": {"señoreaje $s(\\pi) = \\frac{\\pi}{100}\\,a\\,e^{-b\\pi}$": (pi, _s(pi, p), config.AZUL2)},
            "equilibrio": (p["pi"], float(_s(p["pi"], p))),
            "puntos": [(pico, float(_s(pico, p)), f"pico: $\\pi = 1/b = {pico:.0f}\\%$")],
            "anotacion": (f"tu inflación: $\\pi = {p['pi']:.0f}\\%$ → "
                          f"$s = {float(_s(p['pi'], p)):.2f}\\%$ del PIB\n"
                          f"máximo posible: {float(_s(pico, p)):.2f}% del PIB\n"
                          "más allá del pico, MÁS inflación recauda MENOS")}


def _resultados(p):
    pico = 1 / p["b"]
    return {"señoreaje en tu π (% del PIB)": float(_s(p["pi"], p)),
            "π del máximo (= 1/b, %)": pico,
            "señoreaje máximo (% del PIB)": float(_s(pico, p)),
            "saldos reales L(π) (% del PIB)": float(p["a"] * np.exp(-p["b"] * p["pi"])),
            "saldos con π=0 (% del PIB)": p["a"]}


def _ecuaciones_calibradas(p):
    return [f"$L(\\pi) = {p['a']:.0f}\\,e^{{-{p['b']:.3f}\\,\\pi}}$",
            f"$s({p['pi']:.0f}) = {p['pi'] / 100:.2f} \\times {float(p['a'] * np.exp(-p['b'] * p['pi'])):.1f} "
            f"= {float(_s(p['pi'], p)):.2f}\\%\\;PIB$",
            f"$\\pi^{{max}} = 1/b = {1 / p['b']:.0f}\\%$"]


_P0 = {"a": 15.0, "b": 0.025, "pi": 30.0}


def _v_laffer():
    pi = np.linspace(0.1, 200, 8001)
    s = _s(pi, _P0)
    pico_num = float(pi[int(np.argmax(s))])
    return abs(pico_num - 1 / _P0["b"]) < 0.1, \
        f"el máximo numérico cae en π = {pico_num:.1f}% = 1/b: la Laffer del impuesto inflación"


def _v_mas_alla_del_pico():
    s40, s120 = float(_s(40, _P0)), float(_s(120, _P0))
    return s120 < s40, (f"con π=120% se recauda {s120:.2f}% del PIB, MENOS que con π=40% "
                        f"({s40:.2f}%): la base huye más rápido de lo que la tasa sube")


def _v_extremos():
    return abs(float(_s(0, _P0))) < 1e-12 and float(_s(1000, _P0)) < 0.01, \
        "sin inflación no hay impuesto; con hiperinflación tampoco (nadie sostiene dinero)"


def _v_base_huye():
    """La base cae con elasticidad −b·π (Cagan): la exponencial contra la derivada numérica del señoreaje."""
    L = [_resultados(dict(_P0, pi=x))["saldos reales L(π) (% del PIB)"] for x in (30.0, 90.0)]
    h = 1e-4
    elast = [(np.log(_s(x + h, _P0)) - np.log(_s(x - h, _P0))) / (np.log(x + h) - np.log(x - h)) for x in (30.0, 90.0)]
    ok = L[1] < L[0] / 2 and all(abs(e - (1 - _P0["b"] * x)) < 1e-6 for e, x in zip(elast, (30.0, 90.0)))
    return bool(ok), (f"triplicar π (30→90%) reduce los saldos reales de {L[0]:.1f}% a {L[1]:.1f}% del PIB; la elasticidad "
                      f"del señoreaje es 1 − bπ: {elast[0]:.2f} y {elast[1]:.2f}, negativa pasado el pico")


MODELO = Modelo(
    id="m36", nivel=6,
    nombre="Señoreaje (impuesto inflación)",
    xlabel="Inflación $\\pi$ (%)", ylabel="Señoreaje (% del PIB)",
    parametros=[
        Parametro("pi", _P0["pi"], 0, 150, 5, "Inflación elegida π (%)", grupo="política",
                  definicion="la 'tasa' del impuesto inflación", unidad="%"),
        Parametro("a", _P0["a"], 5, 30, 1, "Saldos reales con π=0 (% del PIB)", grupo="estructura",
                  definicion="cuánto dinero sostiene la economía sin inflación", unidad="% del PIB"),
        Parametro("b", _P0["b"], 0.005, 0.06, 0.005, "Semielasticidad b (fuga)", grupo="estructura",
                  definicion="cuán rápido huye la gente del dinero al subir π", unidad="por pp"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto puede financiarse un gobierno imprimiendo — y por qué, desde cierto punto, más inflación "
                 "recauda menos?",
        variables=[("s(π)", "recaudación por emisión — la Laffer del dinero"),
                   ("L(π)", "saldos reales — la BASE del impuesto, que huye"),
                   ("π", "la tasa del impuesto — igual al crecimiento del dinero en el estado estacionario")],
        derivacion=["s(\\pi) = \\frac{\\pi}{100}\\,L(\\pi), \\quad L(\\pi) = a\\,e^{-b\\pi}",
                    "\\frac{ds}{d\\pi} = \\frac{a}{100}\\,(1 - b\\,\\pi)\\,e^{-b\\pi}",
                    "\\frac{ds}{d\\pi} = 0 \\;\\Rightarrow\\; \\pi^{max} = \\frac{1}{b}"],
        contexto=("Cuando un gobierno no cubre su gasto con impuestos ni deuda, queda la imprenta: emitir es cobrar "
                  "un impuesto a quienes sostienen dinero (Mankiw, p. 183). Con la demanda de dinero de Cagan "
                  "(1956), que cae exponencialmente con la inflación, el impuesto tiene curva de Laffer: pasado el "
                  "pico, más inflación recauda menos (Romer, pp. 569-570)."),
        autores=("Cagan (1956), por Romer (pp. 569-572)."),
        supuestos=["Demanda de Cagan: L(π)=a·e^{−bπ} con expectativas cumplidas (π esperada = efectiva).",
                   "Estado estacionario: gM = π (todo el crecimiento del dinero es inflación, m34 con gY=0).",
                   "La única razón para emitir es financiar el gasto."],
        ecuaciones=[
            Ecuacion("s(\\pi) = \\frac{\\pi}{100}\\,a\\,e^{-b\\pi}", "la Laffer del dinero",
                     "tasa (π) por base (L): la base se encoge exponencialmente — a diferencia de casi cualquier "
                     "otro impuesto, aquí la fuga es comprarse cualquier cosa.",
                     fuente=Fuente(378, "570", 592, "Converting (11.67) from logs to levels and substituting the resulting",
                                   "S = C·gM·e^(−b·gM)"), numero="(11.68)",
                     relacion="literal",
                     notacion="gM → π; C → a; π en puntos porcentuales"),
            Ecuacion("\\pi^{max} = \\frac{1}{b}", "el pico",
                     "pasada esa inflación, cada punto adicional DESTRUYE recaudación: los últimos meses de toda "
                     "hiperinflación viven en esa pendiente.",
                     fuente=Fuente(378, "570", 592, "This expression is positive for",
                                   "dS/dgM = 0 en gM = 1/b"), numero="(11.69)",
                     relacion="algebra", pasos="(11.69), dS/dgM = (1 − bgM)Ce^{−bgM}, igualada a cero",
                     notacion="gM → π"),
        ],
        intuicion=("El impuesto inflación se recauda sin recaudador: basta imprimir. Pero su base — la disposición a "
                   "sostener dinero — se encoge al subir la tasa. Por eso el señoreaje sostenible tiene un techo "
                   "(2.2% del PIB con esta calibración). Romer (p. 572) explica las hiperinflaciones como el intento "
                   "de obtener más que ese techo: mientras la gente no ajusta de inmediato sus saldos, emitir más "
                   "rápido recauda más por un tiempo."),
        equilibrio=("Cada π define un EE con s(π); el máximo interior es 1/b (verificado numéricamente). La espiral "
                    "hiperinflacionaria es dinámica y queda fuera: aquí se comparan estados estacionarios."),
        limitaciones=[
            "Estático entre EEs: el ajuste gradual de los saldos o de las expectativas, que vuelve explosivo el "
            "proceso (Romer, p. 572), no está en el modelo.",
            "b y a son constantes; una fuga duradera a otra moneda los cambiaría (escenario fuga_facil).",
            "La salida no está en el modelo: el fin de una hiperinflación suele ser también fiscal (Mankiw, p. 202).",
        ],
        evolucion=("Es el puente dinero-fisco del currículo: adelanta la restricción presupuestaria del nivel 9 "
                   "(m62-m63: cuando la deuda no cierra, aparece la imprenta) y da una razón para las metas y la "
                   "credibilidad (m40-m41)."),
        fuentes=[Fuente(378, "570", 592, "This implies that the peak of the inflation-tax Laffer curve occurs when",
                        "el máximo del impuesto inflación en 1/b con la demanda de Cagan"),
                 Fuente(378, "569", 591, "further increases in the rate reduce revenue",
                        "por qué hay una curva de Laffer del dinero")],
        graficos=[FuenteGrafica("reproduce", Fuente(378, "570", 592, "The inflation-tax Laffer curve",
                                       "S frente a gM"),
                                "FIGURE 11.7",
                                ejes="crecimiento del dinero (= π en el estado estacionario) en abscisas; "
                                     "señoreaje en ordenadas",
                                como="La curva con su máximo en 1/b, con la demanda de Cagan de (11.67).")],
    ),
    escenarios=[
        Escenario("financiamiento_moderado", "π = 10%: el impuesto discreto",
                  {"pi": 10.0},
                  "recauda ~1.2% del PIB, algo más de la mitad del techo, con saldos reales de 11.7% del PIB.",
                  cadena=["déficit sin financiamiento", "emisión moderada", "π = 10%",
                          "s ≈ 1.2% del PIB", "queda margen hasta el pico"],
                  fuente=Fuente(378, "569", 591, "at low tax rates, seignorage is increasing in the tax rate",
                                "el tramo creciente")),
        Escenario("en_el_pico", "π = 40% = 1/b: el máximo teórico",
                  {"pi": 40.0},
                  "≈2.2% del PIB, el TECHO del impuesto inflación en el estado estacionario.",
                  cadena=["π = 1/b", "tasa y fuga se equilibran al margen",
                          "s máximo ≈ 2.2% PIB", "de aquí en adelante todo es pérdida"],
                  fuente=Fuente(378, "570", 592, "This implies that the peak of the inflation-tax Laffer curve occurs when",
                                "π = 1/b")),
        Escenario("lado_malo_de_la_laffer", "π = 120%: la zona hiperinflacionaria",
                  {"pi": 120.0},
                  "recauda 0.9% del PIB, MENOS que con 40% (2.2%): los saldos reales caen de 15% a 0.7% del PIB.",
                  cadena=["π ≫ 1/b", "fuga del dinero",
                          "la base se evapora", "s cae pese a π creciente",
                          "en el estado estacionario, más π ya no ayuda"],
                  fuente=Fuente(378, "569", 591, "further increases in the rate reduce revenue",
                                "el tramo decreciente")),
        Escenario("fuga_facil", "la gente huye más fácil del dinero: b sube a 0.045",
                  {"b": 0.045},
                  "el pico baja a π=22% y el techo de recaudación cae de 2.2% a 1.2% del PIB.",
                  cadena=["otra moneda o activos a mano", "↑b (fuga más fácil)",
                          "pico más bajo y más pobre", "el impuesto inflación recauda menos"],
                  fuente=Fuente(378, "570", 592, "This implies that the peak of the inflation-tax Laffer curve occurs when",
                                "b mayor, pico 1/b menor")),
    ],
    verificaciones=[
        Verificacion("pico numérico = 1/b (Laffer verificada)", _v_laffer),
        Verificacion("más allá del pico: más π, menos recaudación", _v_mas_alla_del_pico),
        Verificacion("extremos: s(0)=0 y s(∞)→0", _v_extremos),
        Verificacion("la base huye exponencialmente", _v_base_huye),
    ],
    notas="El impuesto sin recaudador: su base se encoge al subir la tasa.",
)

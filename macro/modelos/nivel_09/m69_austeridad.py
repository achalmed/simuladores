"""simuladores/macro/modelos/nivel_09/m69_austeridad.py — austeridad: la aritmética del denominador (nivel 9).

Un ajuste primario dA (% del PIB) busca bajar la deuda/PIB… pero el ajuste
CONTRAE el denominador vía el multiplicador (m60/m70):
  b₁ = (b₀ − dA) / (1 − mult·dA/100)
El numerador baja dA; el denominador baja mult·dA%. ¿Quién gana?
  multiplicador crítico:  mult* = 100/b₀   (exacto, independiente de dA)
  mult < mult*: la austeridad FUNCIONA (b cae)
  mult > mult*: la PARADOJA — ajustar SUBE el ratio (autodestructiva)
Con b₀=120% basta mult>0.83 (el de una recesión, m70) para la paradoja;
con b₀=40% haría falta mult>2.5.

Procedencia: Blanchard (Calibre 1093 y 9910), en la biblioteca; mult* se deduce de
la aritmética del cociente. Calibración didáctica.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _b1(p, mult=None):
    mult = p["mult"] if mult is None else mult
    return (p["b0"] - p["dA"]) / (1 - mult * p["dA"] / 100)


def _mult_critico(p):
    return 100 / p["b0"]


def _curvas(p):
    m = np.linspace(0, 2.5, 200)
    b1 = (p["b0"] - p["dA"]) / (1 - m * p["dA"] / 100)
    mc = _mult_critico(p)
    return {"lineas": {"deuda tras el ajuste $b_1(mult)$": (m, b1, config.AZUL2),
                       "deuda inicial $b_0$": (m, np.full_like(m, p["b0"]), config.GRIS)},
            "equilibrio": (p["mult"], float(_b1(p))),
            "puntos": [(mc, p["b0"], f"crítico: $mult^* = 100/b_0 = {mc:.2f}$")],
            "anotacion": (f"ajuste dA = {p['dA']:.1f}% del PIB con mult = {p['mult']:.2f}\n"
                          f"$b_1 = ({p['b0']:.0f}-{p['dA']:.1f})/(1-{p['mult'] * p['dA'] / 100:.3f}) "
                          f"= {float(_b1(p)):.1f}\\%$\n"
                          + ("la austeridad FUNCIONA (mult < mult*)" if p["mult"] < mc
                             else "PARADOJA: el ajuste SUBIÓ el ratio"))}


def _resultados(p):
    return {"deuda/PIB tras el ajuste b1 (%)": float(_b1(p)),
            "cambio del ratio (pp)": float(_b1(p)) - p["b0"],
            "multiplicador crítico 100/b0": _mult_critico(p),
            "caída del PIB (%)": p["mult"] * p["dA"],
            "ahorro fiscal directo (pp de b)": p["dA"]}


def _ecuaciones_calibradas(p):
    return [f"$b_1 = \\frac{{{p['b0']:.0f} - {p['dA']:.1f}}}{{1 - {p['mult']:.2f}\\times"
            f"{p['dA']:.1f}/100}} = {float(_b1(p)):.1f}$",
            f"$mult^* = 100/{p['b0']:.0f} = {_mult_critico(p):.2f}$"]


_P0 = {"b0": 120.0, "dA": 2.0, "mult": 1.2}


def _v_critico_exacto():
    mc = _mult_critico(_P0)
    return abs(float(_b1(_P0, mult=mc)) - _P0["b0"]) < 1e-9, \
        (f"en mult* = 100/b0 = {mc:.3f}, el ajuste deja b EXACTAMENTE donde estaba: "
         "numerador y denominador se anulan — y mult* no depende del tamaño del ajuste")


def _v_paradoja():
    b1 = float(_b1(_P0))
    return b1 > _P0["b0"], \
        (f"con b0=120% y mult=1.2 (recesión), ajustar 2% del PIB SUBE el ratio a "
         f"{b1:.1f}%: la austeridad autodestructiva — el denominador perdió más que el numerador")


def _v_funciona_con_mult_bajo():
    b1 = float(_b1(dict(_P0, mult=0.5)))
    return b1 < _P0["b0"], \
        (f"el MISMO ajuste con mult=0.5 (expansión) baja b a {b1:.1f}%: "
         "no es la austeridad — es el CUÁNDO")


def _v_deuda_baja_inmune():
    p = dict(_P0, b0=40.0)
    mc = _mult_critico(p)
    b1 = float(_b1(p, mult=1.2))
    return mc > 2 and b1 < p["b0"], \
        (f"con b0=40%, el crítico es {mc:.1f} y el mismo ajuste en recesión "
         f"SÍ baja b: la paradoja necesita una deuda alta")


MODELO = Modelo(
    id="m69", nivel=9,
    nombre="Austeridad (la aritmética del denominador)",
    xlabel="Multiplicador fiscal vigente", ylabel="Deuda/PIB tras el ajuste (%)",
    parametros=[
        Parametro("mult", _P0["mult"], 0.1, 2.5, 0.05, "Multiplicador vigente (m60/m70)", grupo="régimen",
                  definicion="alto en recesión/ZLB, bajo en expansión: el CUÁNDO"),
        Parametro("b0", _P0["b0"], 20, 180, 5, "Deuda/PIB inicial b0 (%)", grupo="posición",
                  definicion="fija el crítico: mult* = 100/b0", unidad="% del PIB"),
        Parametro("dA", _P0["dA"], 0.5, 5, 0.25, "Ajuste primario dA (% del PIB)", grupo="decisión",
                  unidad="% del PIB",
                  definicion="recorte del déficit primario"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Puede el ajuste fiscal SUBIR la deuda/PIB — y qué decide si la austeridad sana o se muerde la cola?",
        variables=[("b1", "el ratio tras el ajuste — numerador Y denominador se mueven"),
                   ("mult", "el multiplicador VIGENTE — el régimen de m60/m70"),
                   ("mult* = 100/b0", "la frontera — elegante, exacta e independiente de dA")],
        derivacion=["numerador: \\;B/Y_0 \\to (b_0 - dA)",
                    "denominador: \\;Y_0 \\to Y_0\\,(1 - mult\\cdot dA/100)",
                    "b_1 = \\frac{b_0 - dA}{1 - mult\\,dA/100}; \\quad b_1 = b_0 \\iff mult^* = \\frac{100}{b_0}"],
        contexto=("En 2010 la zona del euro discutió cuándo y a qué ritmo consolidar. Los partidarios de hacerlo "
                  "de inmediato sostenían que los multiplicadores fiscales eran negativos, por el efecto sobre "
                  "las expectativas; la evidencia mostró que eran positivos y mayores de lo supuesto: donde más "
                  "se consolidó, peores fueron los errores de previsión, sobre todo en Grecia (Blanchard, 9910, "
                  "p. 343). Este modelo toma ese multiplicador y lo lleva al cociente deuda/PIB: de él depende de "
                  "qué lado de mult* = 100/b0 cae el ajuste."),
        autores=("Blanchard (9910), el debate sobre los multiplicadores fiscales y la consolidación con la tasa "
                 "en el piso; Blanchard (1093), el cociente deuda/PIB; Mancilla (11064), la eficacia de la "
                 "austeridad según la deuda inicial."),
        supuestos=[
            "Efecto de una vez sobre el PIB (mult·dA) sin dinámica posterior: la versión completa añade la persistencia de m61 y la reacción de r (m65).",
            "El multiplicador es EXÓGENO al ajuste: en realidad depende del estado que el propio ajuste empeora — la paradoja puede autoalimentarse.",
            "Sin efecto confianza: si el ajuste baja la prima r, actuaría vía m65; aquí se aísla el denominador.",
        ],
        ecuaciones=[
            Ecuacion("b_1 = \\frac{b_0 - dA}{1 - mult\\,dA/100}", "la doble contracción",
                     "el ajuste resta arriba (menos deuda) y resta abajo (menos PIB): el ratio — "
                     "que es lo que los mercados miran (m65) — puede ir en cualquier dirección.",
                     fuente=Fuente(1093, "489", 522, "que expresa la evolución del cociente entre la deuda y el PIB o de la",
                                   "B/Y con (G − T)/Y"), numero="[21.5]",
                     notacion="r = g = 0 en el año del ajuste; G − T baja dA y Y cae mult·dA",
                     relacion="algebra",
                     pasos="de [21.3], B1 = (1 + r)B0 + (G − T): con r = 0, el ajuste baja el déficit en dA·Y0 y "
                           "B1 = (b0 − dA)·Y0; el producto cae mult·dA (ΔY = mult·ΔG, el multiplicador) y Y1 = "
                           "(1 − mult·dA/100)·Y0; el cociente es b1"),
            Ecuacion("mult^* = \\frac{100}{b_0}", "la frontera de la paradoja",
                     "exacta e independiente del tamaño del ajuste: con deuda de 120%, cualquier "
                     "multiplicador sobre 0.83 vuelve el ajuste contraproducente.",
                     fuente=Fuente(11064, "16", 21, "The effectiveness of fiscal austerity depends on the relative strength of the nominal growth",
                                   "la eficacia depende del multiplicador y de la deuda inicial"), numero="s. n.",
                     notacion="álgebra de la anterior: b1 = b0 da mult* = 100/b0",
                     relacion="algebra",
                     pasos="en la anterior, b1 = b0 exige (b0 − dA) = b0(1 − mult·dA/100), es decir, 1 = "
                           "b0·mult/100"),
        ],
        intuicion=("La austeridad es una dieta medida en un espejo que se encoge: si el cuerpo (PIB) se contrae "
                   "más rápido que el peso (deuda), la medida relativa empeora. La frontera 100/b0 da la regla: "
                   "con b0 = 40% haría falta un multiplicador de 2.5 para fallar; con b0 = 120% basta 0.83, y m70 "
                   "da multiplicadores mayores que uno con la tasa en el piso. Corolario de m68: el momento de "
                   "ajustar era el boom."),
        equilibrio=("Estática comparativa exacta: mult* verificado como cruce. Las verificaciones cubren deuda "
                    "alta con multiplicador alto y bajo y deuda baja con multiplicador alto; el cuarto caso es el "
                    "segundo escenario."),
        limitaciones=[
            "Un período: los efectos posteriores sobre el PIB y la prima pueden cambiar el veredicto en ambas "
            "direcciones.",
            "La composición importa y aquí no está: recortar inversión vs gasto corriente vs subir impuestos tienen multiplicadores distintos (m70).",
            "El canal de la confianza y la prima (m65) puede compensar parte de la caída: queda fuera.",
        ],
        evolucion=("Es el m68 leído al revés: quien no ahorró el boom termina ajustando en la recesión, del lado "
                   "malo de mult*. De qué depende el multiplicador es m70."),
        fuentes=[Fuente(9910, "471", 495, "es peligroso y probablemente contraproducente",
                        "consolidar con la política monetaria en el piso puede ser contraproducente"),
                 Fuente(9910, "343", 367, "El debate terminó conociéndose como el debate sobre los multiplicadores fiscales",
                        "el debate que decide el signo del efecto")],
        graficos=[FuenteGrafica("deriva", Fuente(1093, "489", 522, "que expresa la evolución del cociente entre la deuda y el PIB o de la",
                                       "el cociente deuda/PIB"),
                                "[21.5]",
                                ejes="multiplicador en abscisas; deuda/PIB tras el ajuste en ordenadas",
                                como="El cociente de [21.5] con r = g = 0, déficit primario menor en dA y producto "
                                     "menor en mult·dA.",
                                busqueda=[1093, 9910, 11064, 182])],
        referencias=["pendiente: el multiplicador crítico 100/b0 se deduce de la aritmética del cociente; ninguna "
                     "obra de la biblioteca lo escribe así"],
    ),
    escenarios=[
        Escenario("paradoja_griega", "b0=160%, ajuste en recesión (mult=1.4)",
                  {"b0": 160.0, "mult": 1.4},
                  "el crítico es 0.63 y el multiplicador 1.4: ajustar 2% del PIB sube el ratio de 160% a 162.6%.",
                  cadena=["deuda altísima ⇒ mult* bajo", "recesión ⇒ mult alto",
                          "mult ≫ mult*", "el PIB cae más que la deuda",
                          "b sube: más ajuste pedido — la espiral"],
                  fuente=Fuente(9910, "343", 367, "Este resultado fue especialmente notable en el caso de",
                                "errores de previsión grandes donde más se consolidó")),
        Escenario("austeridad_que_funciona", "b0=40% con mult=0.7",
                  {"b0": 40.0, "mult": 0.7},
                  "crítico 2.5, multiplicador 0.7: el ajuste de 2 puntos baja b 1.5 puntos, a 38.5%.",
                  cadena=["deuda baja ⇒ mult* alto", "el denominador apenas se mueve",
                          "b baja 1.5 de los 2 puntos del ajuste", "el margen de m65 abarata consolidar"],
                  fuente=Fuente(11064, "16", 21, "ratio, compared with 0.67% when the initial ratio is 25%",
                                "con deuda baja el ajuste reduce más el ratio")),
        Escenario("el_mismo_pais_dos_momentos", "b0=120%: mult 0.5 (boom) vs 1.2 (recesión)",
                  {"mult": 0.5},
                  "con mult=0.5 el ajuste baja b a 119.2%; con 1.2 la sube a 120.9%: el mismo país y el mismo "
                  "ajuste, en otro momento (m68).",
                  cadena=["mismo b0, mismo dA", "el régimen fija el mult (m60/m70)",
                          "boom: mult<mult* ⇒ funciona", "recesión: mult>mult* ⇒ paradoja",
                          "la austeridad es una pregunta de calendario"],
                  fuente=Fuente(9910, "471", 495, "es peligroso y probablemente contraproducente",
                                "en el piso de la tasa; después, con tasas positivas, no")),
    ],
    verificaciones=[
        Verificacion("mult* = 100/b0 exacto (e independiente de dA)", _v_critico_exacto),
        Verificacion("la paradoja: ajustar sube el ratio (b0 alto, mult alto)", _v_paradoja),
        Verificacion("el mismo ajuste funciona con mult bajo (el CUÁNDO)", _v_funciona_con_mult_bajo),
        Verificacion("la deuda baja es inmune a la paradoja", _v_deuda_baja_inmune),
    ],
    notas="La dieta en un espejo que se encoge: mult* = 100/b0 decide si la báscula relativa mejora.",
)

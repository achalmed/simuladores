"""simuladores/macro/modelos/nivel_02/m09_curva_lm.py — curva LM: todos los equilibrios del mercado de dinero (nivel 2).

Recoge los pares (Y, r) donde el mercado monetario (m08) está en equilibrio:
  r_LM(Y) = (k·Y − M/P) / h        (pendiente k/h > 0)
Se grafican DOS curvas LM: la base (M/P) y una alternativa con M/P + dMP:
  desplazamiento horizontal = dMP / k   (a r constante)

Procedencia: Dornbusch, Fischer y Startz (Calibre 746), De Gregorio (182) y Mankiw (1052);
las citas comprobadas están en la ficha.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _r_lm(Y, MP, p):
    return (p["k"] * Y - MP) / p["h"]


def _curvas(p):
    r = np.linspace(0, 12, 300)
    y_lm = lambda MP: np.maximum(0.0, (MP + p["h"] * r) / p["k"])
    return {"lineas": {"LM base": (y_lm(p["MP"]), r, config.ROJO),
                       "LM con dinero extra ($dMP$)": (y_lm(p["MP"] + p["dMP"]), r, config.VERDE)},
            "anotacion": (f"pendiente $= k/h = {p['k'] / p['h']:.3f}$\n"
                          f"desplazamiento horizontal $= dMP/k = {p['dMP'] / p['k']:,.1f}$\n"
                          "sin IS no hay equilibrio: la LM es un lugar geométrico")}


def _resultados(p):
    return {"pendiente dr/dY (k/h)": p["k"] / p["h"],
            "desplazamiento por dMP (dMP/k)": p["dMP"] / p["k"],
            "r sobre LM base en Y=700": _r_lm(700.0, p["MP"], p),
            "r sobre LM con dMP en Y=700": _r_lm(700.0, p["MP"] + p["dMP"], p),
            "caída de r a Y fijo (dMP/h)": p["dMP"] / p["h"]}


def _ecuaciones_calibradas(p):
    return [f"$r_{{LM}} = ({p['k']:.2f}\\,Y - {p['MP']:.0f})/{p['h']:.0f}$",
            f"$r'_{{LM}} = ({p['k']:.2f}\\,Y - {p['MP'] + p['dMP']:.0f})/{p['h']:.0f}$",
            f"$\\Delta Y|_r = {p['dMP']:.0f}/{p['k']:.2f} = {p['dMP'] / p['k']:,.1f}$"]


_P0 = {"k": 0.5, "h": 10.0, "MP": 300.0, "dMP": 50.0}


def _v_pendiente():
    pend = (_r_lm(800.0, _P0["MP"], _P0) - _r_lm(600.0, _P0["MP"], _P0)) / 200.0
    return abs(pend - _P0["k"] / _P0["h"]) < 1e-12, f"pendiente positiva k/h = {pend:.3f}"


def _v_desplazamiento():
    L = _curvas(_P0)["lineas"]
    (y0, r0), (y1, r1) = L["LM base"][:2], L["LM con dinero extra ($dMP$)"][:2]
    teo = _resultados(_P0)["desplazamiento por dMP (dMP/k)"]
    vuelve = _r_lm(y1, _P0["MP"] + _P0["dMP"], _P0)
    ok = np.max(np.abs(y1 - y0 - teo)) < 1e-9 and np.max(np.abs(vuelve - r1)) < 1e-9
    return bool(ok), f"a cada r la LM dibujada se corre {teo:,.1f} a la derecha (dMP/k)"


def _v_es_equilibrio():
    Y = 750.0
    r = _r_lm(Y, _P0["MP"], _P0)
    L = _P0["k"] * Y - _P0["h"] * r
    return abs(L - _P0["MP"]) < 1e-9, "cada punto de la LM equilibra el mercado de dinero (m08)"


MODELO = Modelo(
    id="m09", nivel=2,
    nombre="Curva LM",
    xlabel="Producto ($Y$)", ylabel="Tasa de interés ($r$)",
    parametros=[
        Parametro("dMP", _P0["dMP"], -150, 150, 10, "Inyección de dinero dMP (desplaza LM)",
                  grupo="choques", unidad="u.m.",
                  definicion="cambio de los saldos reales; desplaza la LM en dMP/k"),
        Parametro("MP", _P0["MP"], 100, 600, 10, "Oferta real de dinero base M/P",
                  grupo="mercado de dinero", unidad="u.m.",
                  definicion="saldos reales que ofrece el banco central; desplaza la LM"),
        Parametro("k", _P0["k"], 0.1, 1.0, 0.05, "Sensibilidad de L a Y (k)", grupo="mercado de dinero",
                  definicion="dinero que se demanda por cada unidad de ingreso, para transacciones"),
        Parametro("h", _P0["h"], 2, 30, 1, "Sensibilidad de L a r (h)",
                  grupo="mercado de dinero", unidad="u.m. por pp",
                  definicion="dinero que se deja de demandar por cada punto más de tasa de interés"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Qué combinaciones de producto y tasa equilibran el mercado de "
                  "dinero — y cómo las mueve la emisión?"),
        contexto=("La otra mitad del modelo de Hicks (1937): LM, por liquidez y dinero. Si m08 "
                  "encontraba la tasa que vacía el mercado de dinero para UN ingreso "
                  "dado, la LM repite el ejercicio para todos los ingresos posibles: a "
                  "más actividad, más demanda de liquidez, y con oferta monetaria fija "
                  "la tasa tiene que subir para que las cuentas cuadren."),
        autores=("Hicks (1937), ampliado por Hansen (Blanchard y otros, Calibre 1093, cap. 5)."),
        supuestos=[
            "Los mismos de m08 (la LM es m08 barrido sobre Y).",
            "M y P fijos a lo largo de la curva: cambiar M/P DESPLAZA la LM (no se mueve sobre ella).",
            "La demanda de dinero es estable: k y h no cambian.",
        ],
        ecuaciones=[
            Ecuacion("r_{LM}(Y) = \\frac{k\\,Y - M/P}{h}", "curva LM",
                     "despeje del equilibrio monetario para r: qué tasa vacía el mercado de dinero en cada nivel de "
                     "actividad.",
                     fuente=Fuente(746, "235", 263, "es la curva LM",
                                   "i = (1/h)(kY − M/P)"), numero="(7a)",
                     relacion="literal",
                     notacion="i → r"),
            Ecuacion("\\frac{dr}{dY}\\Big|_{LM} = \\frac{k}{h}", "pendiente",
                     "empinada si la demanda de dinero es sensible a Y (k alto) o insensible a r (h chico: con h = 0, "
                     "el caso clásico); plana si h es enorme (antesala de la trampa de liquidez, m12).",
                     fuente=Fuente(182, "511", 532, "la pendiente de la LM es menor, es decir, la LM es más plana",
                                   "di/dY = −LY/Li > 0"), numero="(19.12)",
                     relacion="literal",
                     notacion="LY = k; Li = −h, con la demanda lineal L = kY − hi"),
            Ecuacion("\\Delta Y\\big|_{r} = \\frac{dMP}{k}", "desplazamiento",
                     "a tasa constante, el dinero extra sostiene dMP/k más de transacciones: la LM entera se corre a "
                     "la derecha.",
                     fuente=Fuente(746, "235", 263, "la demanda tiene que ser igual a la oferta",
                                   "de M/P = kY − hi con i fija, dY = d(M/P)/k"), numero="(7)",
                     relacion="algebra",
                     pasos="diferencial de (7), M/P = kY − hi, con di = 0: d(M/P) = k dY",
                     notacion="MP = M/P"),
        ],
        intuicion=("La LM es la restricción de liquidez de la economía: recorrerla hacia "
                   "la derecha es aceptar que crecer con la misma cantidad de dinero "
                   "encarece el crédito. El banco central 'afloja' esa restricción "
                   "desplazándola con emisión; si fija directamente la tasa, es M la que se "
                   "acomoda."),
        equilibrio=("Igual que la IS, la LM sola no determina nada: es la segunda "
                    "ecuación del sistema. Su intersección con la IS (m10) resuelve las "
                    "dos incógnitas (Y, r) a la vez."),
        limitaciones=[
            "Supone M exógena y P fijo: con precios flexibles la 'LM' se mueve sola vía M/P (puerta a AD-AS, m20).",
            "Si el banco central fija r y no M, la 'LM' es una regla de política (IS-MP m51, Taylor m38).",
            "La demanda de dinero se consideraba estable, pero la de M1 se ha movido y no hay acuerdo sobre su forma (Dornbusch y otros, Calibre 746, p. 384).",
        ],
        evolucion=("Con IS (m07) y LM (m09) sobre la mesa, m10 las cruza y produce el "
                   "modelo completo. Los casos límite de su pendiente son m11 (LM "
                   "empinada → expulsión fuerte) y m12 (LM plana → trampa de liquidez); "
                   "su reemplazo moderno por una regla de tasa es m51."),
        variables=[
            ("Y, r", "producto y tasa de interés — a lo largo de la curva (una sola ecuación)"),
            ("M/P, dMP", "oferta real de dinero y su cambio — exógenas"),
            ("k, h", "sensibilidades de la demanda de dinero: fijan la pendiente"),
        ],
        derivacion=[
            "\\frac{M}{P} = k\\,Y - h\\,r",
            "r_{LM}(Y) = \\frac{k\\,Y - M/P}{h}",
            "\\frac{dr}{dY} = \\frac{k}{h}, \\quad \\Delta Y|_r = \\frac{dMP}{k}",
        ],
        fuentes=[Fuente(1052, "455", 456, "Cada punto de la curva LM representa el equilibrio del mercado de dinero",
                        "qué es la LM y por qué es creciente"),
                 Fuente(1052, "498", 499, "averigüe si la curva LM es más inclinada en los valores altos de f",
                        "la pendiente de la LM lineal y la sensibilidad h (f en la obra)")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "456", 457, "Una reducción de la oferta monetaria desplaza la curva LM",
                                       "el panel b): la LM y la LM desplazada"),
                                "Figura 11.12",
                                ejes="renta Y en abscisas; tipo de interés r en ordenadas",
                                como="Las dos LM del panel b), con r ≥ 0; en la obra la oferta se reduce y en la "
                                     "base del modelo aumenta.")],
    ),
    escenarios=[
        Escenario("expansion_monetaria", "inyección dMP = +100",
                  {"dMP": 100.0},
                  "la LM se corre 200 a la derecha (dMP/k): a cada tasa, el dinero extra "
                  "sostiene más transacciones.",
                  cadena=["↑dMP", "sobra liquidez a cada Y", "↓r para cada Y",
                          "LM → derecha en dMP/k"],
                  fuente=Fuente(182, "512", 533, "masa monetaria desplaza la LM hacia la derecha",
                                "más dinero, LM a la derecha")),
        Escenario("contraccion_monetaria", "retiro de liquidez dMP = −100",
                  {"dMP": -100.0},
                  "la LM a la izquierda: el mismo nivel de actividad exige ahora una tasa "
                  "mayor para racionar la liquidez.",
                  cadena=["↓dMP", "falta liquidez a cada Y", "↑r para cada Y",
                          "LM → izquierda"],
                  fuente=Fuente(182, "512", 533, "en la cantidad real de dinero implica un desplazamiento de la LM hacia la",
                                "menos dinero real, LM a la izquierda")),
        Escenario("demanda_muy_sensible", "h sube de 10 a 25 (dinero y bonos casi sustitutos)",
                  {"h": 25.0},
                  "la LM se aplana: cambios de Y casi no mueven r — cuando h→∞ la curva "
                  "es horizontal y la política monetaria pierde tracción (trampa, m12). Con h = 25 la "
                  "pendiente baja de 0.05 a 0.02.",
                  cadena=["↑h", "dinero y bonos casi sustitutos", "pendiente k/h cae",
                          "LM se aplana (antesala de m12)"],
                  fuente=Fuente(182, "511", 532, "Cuando la demanda por dinero es muy sensible a la tasa de inter",
                                "LM más plana con Li grande; con Li → ∞, p. 526")),
    ],
    verificaciones=[
        Verificacion("pendiente = k/h > 0", _v_pendiente),
        Verificacion("desplazamiento por dMP = dMP/k", _v_desplazamiento),
        Verificacion("todo punto de la LM equilibra el mercado de dinero", _v_es_equilibrio),
    ],
    notas="Gemela de la IS: juntas (m10) resuelven (Y*, r*). Su pendiente decide qué política es potente.",
)

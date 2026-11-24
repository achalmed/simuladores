"""simuladores/macro/modelos/nivel_01/m03_funcion_consumo.py — función de consumo keynesiana (nivel 1).

  C = C0 + c·Yd     con 0 < c < 1  ("ley psicológica fundamental")
  S = Yd − C = −C0 + (1−c)·Yd
Punto de nivelación (C = Yd, S = 0):  Yd_niv = C0 / (1−c)

Procedencia: la función de Keynes (1936) por De Gregorio (Calibre 182), Jiménez (997) y Mankiw (1052);
las citas comprobadas están en la ficha.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _curvas(p):
    C0, c = p["C0"], p["c"]
    tope = p["Yd_max"]
    Yd = np.linspace(0, tope, 300)
    C = C0 + c * Yd
    S = Yd - C
    niv = C0 / (1 - c)
    return {"lineas": {"$C = C_0 + c\\,Y_d$": (Yd, C, config.AZUL2),
                       "recta de 45° ($C = Y_d$)": (Yd, Yd, config.GRIS),
                       "$S = Y_d - C$": (Yd, S, config.ROJO)},
            "equilibrio": (niv, niv),
            "puntos": [(niv, 0.0, "$S = 0$")],
            "anotacion": (f"nivelación: $Y_d = C_0/(1-c) = {niv:,.1f}$\n"
                          f"$PMC = {c:.2f}$,  $PMS = {1 - c:.2f}$")}


def _resultados(p):
    C0, c = p["C0"], p["c"]
    niv = C0 / (1 - c)
    yd = 0.8 * p["Yd_max"]                      # punto de evaluación ilustrativo
    C = C0 + c * yd
    return {"PMC (propensión marginal a consumir)": c,
            "PMS (propensión marginal a ahorrar)": 1 - c,
            "Yd de nivelación (S=0)": niv,
            "C con Yd = 0.8 del máximo": C,
            "S con Yd = 0.8 del máximo": yd - C,
            "PMeC con Yd = 0.8 del máximo": C / yd}


def _ecuaciones_calibradas(p):
    niv = p["C0"] / (1 - p["c"])
    return [f"$C = {p['C0']:.0f} + {p['c']:.2f}\\,Y_d$",
            f"$S = -{p['C0']:.0f} + {1 - p['c']:.2f}\\,Y_d$",
            f"$Y_d^{{niv}} = {p['C0']:.0f}/(1-{p['c']:.2f}) = {niv:,.1f}$",
            f"$PMeC = {p['C0']:.0f}/Y_d + {p['c']:.2f}$"]


_P0 = {"C0": 100.0, "c": 0.8, "Yd_max": 1000.0}


def _lineas(**cambios):
    """(Yd, C) y (Yd, S) tal como se dibujan."""
    L = _curvas(dict(_P0, **cambios))["lineas"]
    return L["$C = C_0 + c\\,Y_d$"][:2], L["$S = Y_d - C$"][:2]


def _v_pendiente():
    (yd, c), _ = _lineas()
    pend = np.diff(c) / np.diff(yd)
    return float(np.max(np.abs(pend - _P0["c"]))) < 1e-9, f"la pendiente de la recta dibujada es la PMC = {pend[0]:.4f}"


def _v_ordenada():
    (yd, c), (_, s) = _lineas()
    return yd[0] == 0 and abs(c[0] - 100.0) < 1e-12 and abs(s[0] + 100.0) < 1e-12, \
        "en Yd = 0 la recta dibujada arranca en C0 = 100 y el ahorro en −100: se desahorra"


def _v_identidad():
    (yd, c), (_, s) = _lineas()
    pms = -_P0["C0"] + (1 - _P0["c"]) * yd            # la función de ahorro de la obra, aparte
    r = _resultados(_P0)
    ok = np.max(np.abs(s - pms)) < 1e-9 and np.max(np.abs(c + s - yd)) < 1e-9 \
        and abs(r["PMC (propensión marginal a consumir)"] + r["PMS (propensión marginal a ahorrar)"] - 1) < 1e-12
    return bool(ok), "el ahorro dibujado es −C0 + (1−c)·Yd y C + S = Yd en toda la malla; PMC + PMS = 1"


def _v_pmec_decreciente():
    (yd, c), _ = _lineas()
    pmec = c[1:] / yd[1:]
    fija = [_resultados(dict(_P0, Yd_max=m))["PMeC con Yd = 0.8 del máximo"] for m in (600.0, 1000.0, 2000.0)]
    return bool(np.all(np.diff(pmec) < 0)) and fija[0] > fija[1] > fija[2] > _P0["c"], ("la propensión MEDIA decrece con Yd (C0>0): "
                                             "predicción clave, luego cuestionada por Kuznets")


def _v_nivelacion():
    (yd, c), (_, s) = _lineas()
    k = int(np.argmax(s > 0))                         # donde el ahorro dibujado cambia de signo
    cruce = yd[k - 1] - s[k - 1] * (yd[k] - yd[k - 1]) / (s[k] - s[k - 1])
    niv = _resultados(_P0)["Yd de nivelación (S=0)"]
    return abs(cruce - niv) < 1e-9, f"en Yd={niv:,.1f} el consumo iguala a la renta (S=0)"


MODELO = Modelo(
    id="m03", nivel=1,
    nombre="Función de consumo keynesiana",
    xlabel="Renta disponible ($Y_d$)", ylabel="Consumo / Ahorro",
    parametros=[
        Parametro("C0", _P0["C0"], 0, 300, 10, "Consumo autónomo C0", grupo="función de consumo", unidad="u.m.",
                  definicion="consumo con renta disponible nula; se financia desahorrando"),
        Parametro("c", _P0["c"], 0.1, 0.95, 0.05, "Propensión marginal a consumir c", grupo="función de consumo",
                  definicion="fracción de cada unidad adicional de renta disponible que se consume"),
        Parametro("Yd_max", _P0["Yd_max"], 400, 3000, 100, "Rango de renta graficado",
                  grupo="gráfico", unidad="u.m.",
                  definicion="renta disponible máxima que muestra el gráfico; el punto evaluado es el 80 %"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿De qué depende el consumo de los hogares y cuánto se re-gasta de "
                  "cada sol adicional de ingreso?"),
        variables=[("Yd", "renta disponible — exógena en este modelo"),
                   ("C", "consumo — endógena"),
                   ("S", "ahorro — endógena (el residuo Yd − C)"),
                   ("C0, c", "conducta de los hogares — parámetros")],
        derivacion=["C = C_0 + c\\,Y_d",
                    "S = Y_d - C = -C_0 + (1-c)\\,Y_d",
                    "C = Y_d \\;\\Rightarrow\\; Y_d^{niv} = \\frac{C_0}{1-c}"],
        contexto=("Keynes hizo de la función de consumo la pieza fundamental de su teoría de "
                  "las fluctuaciones (Mankiw, Calibre 1052, p. 638). Su conjetura: la gente "
                  "gasta una parte, y solo una parte, de cada unidad adicional de ingreso "
                  "('ley psicológica fundamental'). De ella sale el multiplicador (m04)."),
        autores=("Keynes, Teoría General (1936). Críticas y reformulaciones: Kuznets (series "
                 "largas) y Duesenberry (ingreso relativo, 1949), en Jiménez (Calibre 997, "
                 "p. 14); Modigliani y Brumberg (ciclo de vida) y Friedman (renta permanente), "
                 "en los años cincuenta, en Mankiw (1052, pp. 643 y 655)."),
        supuestos=[
            "El consumo corriente depende del ingreso disponible CORRIENTE (no de la riqueza ni del ingreso futuro esperado).",
            "0 < c < 1: cada unidad adicional de ingreso aumenta el consumo, pero menos que uno a uno.",
            "C0 > 0: existe consumo de subsistencia aun con ingreso nulo (desahorro).",
            "Parámetros estables en el corto plazo (la 'ley psicológica' no cambia con el ciclo).",
        ],
        ecuaciones=[
            Ecuacion("C = C_0 + c\\,Y_d", "función de consumo",
                     "C0 es el consumo autónomo (independiente del ingreso); c es la propensión marginal a consumir: "
                     "cuántos céntimos de cada unidad adicional de Yd se gastan.",
                     fuente=Fuente(182, "500", 521, "El consumo de los hogares depende solo del ingreso disponible",
                                   "C = C̄ + c(Y − T)"), numero="(19.2)",
                     relacion="literal",
                     notacion="C̄ → C0; Y − T → Yd"),
            Ecuacion("S = Y_d - C = -C_0 + (1-c)\\,Y_d", "función de ahorro",
                     "el ahorro es el espejo del consumo: con ingresos bajos es negativo (se desahorra para "
                     "subsistir) y crece con pendiente 1−c (PMS).",
                     fuente=Fuente(997, "12", 12, "La contraparte de la función consumo es la función ahorro",
                                   "S = −C0 + (1 − c)Y"), numero="s. n.",
                     relacion="literal",
                     notacion="Y → Yd (sin gobierno, en la obra)"),
            Ecuacion("Y_d^{niv} = \\frac{C_0}{1-c}", "punto de nivelación",
                     "renta a la cual C = Yd: por debajo los hogares desahorran, por encima ahorran.",
                     fuente=Fuente(997, "12", 12, "El intercepto de la función ahorro es",
                                   "S = −C0 + (1 − c)Y"), numero="s. n.",
                     relacion="algebra", pasos="de S = −C0 + (1 − c)Y con S = 0",
                     notacion="Y → Yd (sin gobierno, en la obra)"),
            Ecuacion("PMeC = \\frac{C}{Y_d} = \\frac{C_0}{Y_d} + c", "propensión media",
                     "con C0 > 0 la PMeC cae al crecer Yd: los hogares ricos consumirían una fracción menor de su "
                     "renta, la predicción que las series largas de Kuznets no confirman.",
                     fuente=Fuente(997, "11", 11, "la propensión media a consumir decrece a medida que el ingreso aumenta",
                                   "PMEC = C0/Y + c"), numero="s. n.",
                     relacion="literal",
                     notacion="Y → Yd"),
        ],
        intuicion=("La pendiente c gobierna toda la macro keynesiana de corto plazo: si "
                   "los hogares re-gastan 80 céntimos de cada sol adicional, cualquier "
                   "inyección de gasto se propaga en cadena (m04). La distinción "
                   "marginal/media importa: la marginal es la pendiente; la media, la "
                   "posición relativa de la recta respecto al origen."),
        equilibrio=("No es un modelo de equilibrio del producto (eso llega en m05/m06): "
                    "describe una conducta. Su 'punto notable' es la nivelación S=0."),
        limitaciones=[
            "Kuznets encontró una PMeC aproximadamente ESTABLE en series largas, no decreciente (Jiménez, Calibre 997, p. 14): la función simple no reconcilia corto y largo plazo.",
            "Ignora riqueza, crédito y expectativas: dos hogares con igual Yd y distinta riqueza consumen igual aquí.",
            "Friedman (renta permanente) y Modigliani (ciclo de vida) proponen que el consumo depende de la renta de toda la vida, no solo de la corriente: los choques transitorios se suavizan.",
            "Agregación: 'el hogar representativo' esconde la distribución del ingreso (la PMC de pobres y ricos difiere).",
        ],
        evolucion=("Con la PMC en mano, m04 construye el multiplicador y m05 la paradoja "
                   "del ahorro. Las críticas empíricas (Kuznets) y teóricas (Friedman, "
                   "Modigliani) llevan a los modelos intertemporales con expectativas del "
                   "nivel 8; la función simple queda como aproximación de corto plazo."),
        referencias=[],
        fuentes=[Fuente(1093, "47", 80, "El parámetro c1 se denomina propensión marginal a consumir",
                        "la función lineal C = c0 + c1·Yd y el significado de c1"),
                 Fuente(182, "64", 85, "plantea que el principal determinante del consumo en el",
                        "el consumo depende del ingreso disponible corriente")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "639", 640, "La función de consumo keynesiana",
                                       "la recta de consumo con pendiente PMC"),
                                "Figura 16.1",
                                ejes="renta en abscisas (aquí, disponible); consumo en ordenadas",
                                como="La recta C = C0 + c·Yd de la figura; la recta de 45° y la de ahorro son las "
                                     "del gráfico 1.6 de Jiménez (Calibre 997, p. 21).")],
    ),
    escenarios=[
        Escenario("optimismo_autonomo", "el consumo autónomo sube de 100 a 150",
                  {"C0": 150.0},
                  "la recta se desplaza en paralelo hacia arriba: se consume más a "
                  "CUALQUIER nivel de renta y la nivelación se aleja (750).",
                  cadena=["↑C0", "la recta de consumo sube en paralelo",
                          "más consumo a toda renta", "nivelación S=0 más lejos (500 → 750)"],
                  fuente=Fuente(997, "11", 11, "para niveles de ingreso nulos, el consumo será positivo e igual a",
                                "un C0 mayor sube la ordenada de la recta")),
        Escenario("prudencia", "la PMC cae de 0.80 a 0.70",
                  {"c": 0.70},
                  "la recta gira: menos pendiente, nivelación más cercana (500 → 333) — y en "
                  "m04 significará un multiplicador mucho menor (5 → 3.3).",
                  cadena=["↓c", "la recta gira (menos pendiente)", "↓ re-gasto marginal",
                          "nivelación más cerca", "en m04: ↓k"],
                  fuente=Fuente(997, "12", 12, "las propensiones marginales a consumir y ahorrar suman la unidad",
                                "con menos c sube 1 − c, la propensión a ahorrar")),
    ],
    verificaciones=[
        Verificacion("pendiente numérica = PMC", _v_pendiente),
        Verificacion("C(0) = C0", _v_ordenada),
        Verificacion("identidad C + S = Yd", _v_identidad),
        Verificacion("PMeC decreciente en Yd", _v_pmec_decreciente),
        Verificacion("nivelación: C(Yd_niv) = Yd_niv", _v_nivelacion),
    ],
    notas="La PMC (c) es el parámetro más importante del nivel 1: gobierna multiplicador y paradoja.",
)

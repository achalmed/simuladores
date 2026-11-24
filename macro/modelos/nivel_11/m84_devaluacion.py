"""simuladores/macro/modelos/nivel_11/m84_devaluacion.py — devaluación: expansiva o contractiva (nivel 11).

Mendoza (2015, (12.13)): el efecto de una elevación del tipo de cambio real sobre la demanda es (a1 − r*·B*g):
  competitividad   a1·dev            exportar es más rentable e importar más caro (Marshall-Lerner)
  hoja de balance  r*·B*g·dev        los intereses de la deuda externa cuestan más soles y baja el gasto primario
El signo cambia en B*g = a1/r*. `balance` es r* (en %) y `dolar` es B*g, la deuda externa (en % del PIB).

Procedencia: Mendoza Bellido, Macroeconomía intermedia para América Latina, en la biblioteca (Calibre 75).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _efectos(p):
    comp = p["competitividad"] * (p["dev"] / 100)          # efecto expansivo
    balance = p["balance"] * (p["dev"] / 100) * (p["dolar"] / 100)  # efecto contractivo
    neto = comp - balance
    return comp, balance, neto


def _curvas(p):
    dolar = np.linspace(0, 100, 200)
    comp = p["competitividad"] * (p["dev"] / 100) * np.ones_like(dolar)
    balance = p["balance"] * (p["dev"] / 100) * (dolar / 100)
    neto = comp - balance
    d0 = 100 * p["competitividad"] / p["balance"]           # deuda externa de cruce
    return {"lineas": {"efecto competitividad (+, m46/m49)": (dolar, comp, config.VERDE),
                       "efecto hoja de balance (−, m71/m74)": (dolar, balance, config.ROJO),
                       "efecto NETO sobre el producto": (dolar, neto, config.AZUL2),
                       "cero": (dolar, np.zeros_like(dolar), config.GRIS)},
            "puntos": [(d0, 0.0, f"cruce: {d0:.0f}% del PIB"),
                       (p["dolar"], float(_efectos(p)[2]), "tu economía")],
            "anotacion": (f"devaluación {p['dev']:.0f}% con deuda externa de {p['dolar']:.0f}% del PIB\n"
                          f"neto: {float(_efectos(p)[2]):+.2f} "
                          f"({'EXPANSIVA' if _efectos(p)[2] > 0 else 'CONTRACTIVA'})\n"
                          "por encima del cruce, devaluar es recesivo")}


def _resultados(p):
    comp, balance, neto = _efectos(p)
    return {"efecto competitividad (+)": comp,
            "efecto hoja de balance (−)": balance,
            "efecto NETO sobre Y": neto,
            "deuda externa de cruce (% del PIB)": 100 * p["competitividad"] / p["balance"],
            "¿expansiva? (1 sí)": 1.0 if neto > 0 else 0.0}


def _ecuaciones_calibradas(p):
    comp, balance, neto = _efectos(p)
    return [f"$comp = {p['competitividad']:.1f}\\times{p['dev'] / 100:.2f} = {comp:.2f}$",
            f"$bal = {p['balance']:.1f}\\times{p['dev'] / 100:.2f}\\times{p['dolar'] / 100:.2f} = {balance:.2f}$",
            f"$neto = {comp:.2f} - {balance:.2f} = {neto:+.2f}$"]


_P0 = {"dev": 20.0, "dolar": 30.0, "competitividad": 3.0, "balance": 5.0}


def _v_baja_dolar_expansiva():
    _, _, neto = _efectos(dict(_P0, dolar=10.0))
    return neto > 0, \
        (f"con poca deuda externa (10% del PIB), la devaluación es EXPANSIVA (neto {neto:+.2f}): "
         "domina la competitividad (m49)")


def _v_alta_dolar_contractiva():
    _, _, neto = _efectos(dict(_P0, dolar=80.0))
    return neto < 0, \
        (f"con mucha deuda externa (80% del PIB), la devaluación es CONTRACTIVA (neto {neto:+.2f}): "
         "los intereses en soles suben más que las exportaciones netas")


def _v_cruce_exacto():
    d0 = 100 * _P0["competitividad"] / _P0["balance"]
    _, _, neto = _efectos(dict(_P0, dolar=d0))
    return abs(neto) < 1e-9, \
        (f"en la deuda externa de cruce ({d0:.0f}% del PIB) el efecto neto es EXACTAMENTE cero: "
         "el umbral entre devaluación expansiva y recesiva")


def _v_fear_of_floating():
    _, _, neto = _efectos(_P0)
    return _P0["dolar"] > 0 and neto < _efectos(dict(_P0, dolar=0.0))[2], \
        ("con deuda externa el neto es menor que sin ella: cada punto de deuda resta r*·dev")


MODELO = Modelo(
    id="m84", nivel=11,
    nombre="Devaluación (expansiva o contractiva)",
    xlabel="Deuda externa $B^{*g}$ (% del PIB)", ylabel="Efecto sobre el producto",
    parametros=[
        Parametro("dolar", _P0["dolar"], 0, 100, 5, "Deuda externa B* (% del PIB)", grupo="vulnerabilidad",
                  definicion="deuda pública externa; por encima de a1/r*, devaluar es recesivo", unidad="% del PIB"),
        Parametro("dev", _P0["dev"], 5, 50, 5, "Magnitud de la devaluación (%)", grupo="shock", unidad="%",
                  definicion="alza del tipo de cambio"),
        Parametro("competitividad", _P0["competitividad"], 1, 6, 0.5, "Efecto competitividad a1",
                  grupo="canales", definicion="cuánto sube la demanda con el tipo de cambio real (Marshall-Lerner, m46)"),
        Parametro("balance", _P0["balance"], 1, 8, 0.5, "Tasa de la deuda externa r*", grupo="canales", unidad="%",
                  definicion="tasa de interés de la deuda pública externa"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Devaluar estimula la economía o la hunde? Depende de UNA cosa: cuánta deuda externa hay.",
        variables=[("a1", "el efecto BUENO: exportaciones más baratas (m46/m49)"),
                   ("r*·B*", "el efecto MALO: los intereses de la deuda externa en soles"),
                   ("B*", "la deuda externa: decide cuál gana")],
        derivacion=[
            "Y = k\\{\\ldots + (a_1 - r^*B^{*g})E^e - \\ldots\\} \\quad (12.13)",
            "competitividad: a_1\\,dev; \\quad balance: r^*B^{*g}\\,dev",
            "B^{*g}_{cruce} = a_1/r^*",
        ],
        contexto=("La teoría de manual (Mundell-Fleming, m49) dice que devaluar es "
                  "expansivo: con Marshall-Lerner mejora la balanza comercial y "
                  "estimula el producto. Mendoza (75, p. 448) añade el efecto hoja "
                  "de balance del sector público: cuando sube el tipo de cambio "
                  "real aumentan los intereses de la deuda externa, baja el gasto "
                  "primario y con él la demanda. El signo depende de a1 − r*·B*g, "
                  "y la obra lo deja como un tema empírico pendiente. Dancourt "
                  "(1145, p. 7) sostiene que en el Perú, en el corto plazo, el "
                  "efecto hoja de balance (el de los endeudados en dólares que "
                  "ganan en soles) predomina sobre el de competitividad."),
        autores=("Mendoza Bellido (el modelo); Dancourt, y Dancourt y Mendoza, el efecto hoja de balance en el Perú."),
        supuestos=[
            "La deuda que importa es la pública externa: al devaluar, sus intereses cuestan más "
            "soles y, con la meta de déficit, baja el gasto primario (Mendoza).",
            "Efecto sobre la demanda antes del multiplicador k, que no cambia el signo.",
            "Las firmas endeudadas en dólares (Dancourt y Mendoza, m115) son otro canal del mismo "
            "signo, que aquí no se suma.",
        ],
        ecuaciones=[
            Ecuacion("neto = (a_1 - r^* B^{*g})\\cdot\\Delta(E-P)",
                     "los dos efectos",
                     "una devaluación real es expansiva o recesiva según cuál gane: la competitividad o el "
                     "mayor costo de la deuda externa.",
                     fuente=Fuente(75, "448", 448, "recesivo o expansivo de la elevación del tipo de cambio real depende del valor",
                                   "a1 − r*B*g"), numero="(12.13)",
                     relacion="algebra",
                     notacion="a1 → competitividad; r* → balance; B*g → dolar; E − P → dev; sin el multiplicador k",
                     pasos="en (12.13) el tipo de cambio real entra multiplicado por a1 − r*·B*g: por un cambio "
                           "Δ(E − P), ese es el efecto en la demanda; se omite el multiplicador k"),
            Ecuacion("B^{*g}_{cruce} = \\frac{a_1}{r^*}",
                     "la deuda de cruce",
                     "con esa deuda externa, devaluar ni ayuda ni perjudica; por encima, hunde.",
                     fuente=Fuente(75, "448", 448, "si el efecto competitividad es mayor o menor que el efecto hoja de balance",
                                   "iguales en el cruce"), numero="(12.13)",
                     relacion="algebra",
                     pasos="a1 − r*·B*g = 0"),
        ],
        intuicion=("Devaluar encarece a la vez lo importado y los intereses de la "
                   "deuda externa. Con poca deuda gana lo primero: la demanda se "
                   "desvía a lo nacional. Con mucha, el gobierno paga más soles en "
                   "intereses, recorta su gasto primario para cumplir la meta de "
                   "déficit y la demanda baja. La base (30 % del PIB) está en la "
                   "mitad del cruce (60 %): el neto es +0.30."),
        equilibrio=("El efecto neto cruza cero en B*g = a1/r* (verificado exacto): "
                    "expansiva por debajo, neutra en el cruce y "
                    "recesiva por encima."),
        limitaciones=[
            "Estático: si un efecto tarda más que el otro, el corto plazo difiere del neto.",
            "Solo la deuda pública externa: la privada en dólares (m115) no se suma.",
            "Sin respuesta de política: intervenir o subir la tasa (m48) cambia el resultado.",
            "Calibración ilustrativa: a1, r* y la deuda no son datos de un país.",
        ],
        evolucion=("Reúne m46 (competitividad), m49 (Mundell-Fleming) y el efecto "
                   "hoja de balance. Conecta "
                   "con m85 (la devaluación como fuente de inflación importada), "
                   "m87 (la salida de capitales) y m115 (el efecto en las firmas "
                   "endeudadas en dólares)."),
        fuentes=[Fuente(1145, "7", 12, "el efecto hoja de balance predomina en la economía peruana sobre el efecto competitividad",
                        "los dos efectos y cuál domina en el Perú"),
                 Fuente(1159, "5", 10, "porque la carga de la deuda en moneda extranjera se eleva",
                        "el efecto hoja de balance en la inversión")],
        graficos=[FuenteGrafica("deriva", Fuente(75, "448", 448, "recesivo o expansivo de la elevación del tipo de cambio real depende del valor",
                                       "a1 − r*B*g"),
                                "(12.13)",
                                ejes="deuda externa en abscisas; efecto sobre la demanda en ordenadas",
                                como="Los dos términos de (12.13), a1·dev y r*·B*·dev, y su diferencia, para cada deuda "
                                     "externa.",
                                busqueda=[75, 574, 1159, 1145, 182])],
    ),
    escenarios=[
        Escenario("moneda_propia", "poca deuda externa: 10% del PIB",
                  {"dolar": 10.0},
                  "devaluación expansiva, neto +0.50: domina la competitividad, como en el "
                  "manual (m49).",
                  cadena=["devaluación", "exportaciones más baratas (m46)",
                          "poca deuda externa: pocos intereses más", "domina competitividad",
                          "efecto neto expansivo"],
                  fuente=Fuente(1145, "7", 12, "estimula la producción de bienes y servicios peruana",
                                "sin deuda en dólares queda el efecto competitividad")),
        Escenario("economia_dolarizada", "deuda externa de 80% del PIB",
                  {"dolar": 80.0},
                  "devaluación recesiva, neto −0.20: los intereses de la deuda externa en soles "
                  "superan el estímulo de las exportaciones netas.",
                  cadena=["devaluación", "los intereses de la deuda externa cuestan más soles",
                          "con la meta de déficit, baja el gasto primario", "la demanda cae",
                          "el balance domina: efecto neto recesivo"],
                  fuente=Fuente(1145, "7", 12, "el efecto hoja de balance predomina en la economía peruana sobre el efecto competitividad",
                                "domina el efecto hoja de balance")),
        Escenario("umbral_exacto", "en la deuda de cruce (60% del PIB)",
                  {"dolar": 60.0},
                  "los dos efectos se cancelan (0.60 y 0.60): devaluar no ayuda ni "
                  "perjudica.",
                  cadena=["deuda externa = a1/r*", "competitividad = balance",
                          "efecto neto cero", "el umbral crítico"],
                  fuente=Fuente(1159, "7", 12, "efectos competitividad y hoja de balance del tipo de cambio son iguales",
                                "los dos efectos se anulan")),
        Escenario("desdolarizar", "menos deuda externa: 20% del PIB",
                  {"dolar": 20.0},
                  "el neto sube de +0.30 a +0.40: con menos deuda externa, devaluar estimula más.",
                  cadena=["menos deuda externa", "menos intereses en moneda extranjera",
                          "el balance pesa menos (0.20 en vez de 0.30)",
                          "la devaluación es más expansiva"],
                  fuente=Fuente(1159, "5", 10, "porque la carga de la deuda en moneda extranjera se eleva",
                                "menos deuda en dólares, menos efecto hoja de balance")),
    ],
    verificaciones=[
        Verificacion("poca deuda externa ⇒ expansiva", _v_baja_dolar_expansiva),
        Verificacion("mucha deuda externa ⇒ recesiva", _v_alta_dolar_contractiva),
        Verificacion("efecto neto cero en la deuda de cruce", _v_cruce_exacto),
        Verificacion("cualquier deuda externa reduce el efecto neto", _v_fear_of_floating),
    ],
    notas="Expansiva o recesiva según la deuda externa: el signo es el de a1 − r*·B*g.",
)

"""simuladores/macro/modelos/nivel_07/m43_balanza_pagos.py — balanza de pagos: la contabilidad externa (nivel 7).

Doble partida con el resto del mundo:
  CC = X − M + RN + TR        (bienes/servicios + rentas + transferencias)
  CC + CF = ΔRIN              (lo que no financia el capital, lo ponen —
                               o lo pierden — las reservas del banco central)
Con flotación pura ΔRIN = 0 y la cuenta financiera es el espejo exacto de
la corriente: TODO déficit se financia. La calibración tiene rentas netas
negativas y remesas.

Procedencia: De Gregorio (182, cap. 2) y Dornbusch y otros (746, p. 282);
calibración didáctica.
"""

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _cuentas(p):
    cc = p["X"] - p["M"] + p["RN"] + p["TR"]
    return cc, p["CF"], cc + p["CF"]


def _curvas(p):
    cc, cf, drin = _cuentas(p)
    cats = ["$X$", "$-M$", "$RN$", "$TR$", "$CC$", "$CF$", "$\\Delta RIN$"]
    vals = [p["X"], -p["M"], p["RN"], p["TR"], cc, cf, drin]
    cols = [config.AZUL2, config.ROJO, config.ROJO, config.VERDE,
            config.AZUL, config.VERDE, config.DORADO]
    return {"barras": (cats, vals, cols),
            "anotacion": (f"$CC = {p['X']:.0f} - {p['M']:.0f} {p['RN']:+.0f} {p['TR']:+.0f} = {cc:+.0f}$\n"
                          f"$CC + CF = \\Delta RIN = {drin:+.0f}$\n"
                          "todo se financia: es doble partida")}


def _resultados(p):
    cc, cf, drin = _cuentas(p)
    return {"cuenta corriente CC": cc,
            "balanza comercial X−M": p["X"] - p["M"],
            "rentas netas RN": p["RN"], "transferencias TR (remesas)": p["TR"],
            "cuenta financiera CF (entrada neta)": cf,
            "ΔRIN (reservas del banco central)": drin,
            "CF que exigiría flotación pura": -cc}


def _ecuaciones_calibradas(p):
    cc, cf, drin = _cuentas(p)
    return [f"$CC = {p['X']:.0f} - {p['M']:.0f} + ({p['RN']:.0f}) + {p['TR']:.0f} = {cc:+.0f}$",
            f"$\\Delta RIN = {cc:+.0f} {cf:+.0f} = {drin:+.0f}$"]


_P0 = {"X": 250.0, "M": 240.0, "RN": -30.0, "TR": 15.0, "CF": 20.0}


def _v_identidad():
    v = dict(zip(*_curvas(_P0)["barras"][:2]))
    suma = v["$X$"] + v["$-M$"] + v["$RN$"] + v["$TR$"] + v["$CF$"]
    return abs(suma - v["$\\Delta RIN$"]) < 1e-12, \
        f"las cinco barras de partidas suman la de ΔRIN ({suma:+.0f}): la doble partida no perdona"


def _v_flotacion_espejo():
    exige = _resultados(_P0)["CF que exigiría flotación pura"]
    r = _resultados(dict(_P0, CF=exige))
    return abs(r["ΔRIN (reservas del banco central)"]) < 1e-12 and abs(exige + r["cuenta corriente CC"]) < 1e-12, \
        (f"con CF = {exige:+.0f}, el que exige la flotación pura, ΔRIN = 0: la cuenta financiera es el espejo "
         "exacto de la corriente")


def _v_descomposicion():
    cc, _, _ = _cuentas(_P0)
    suma = _P0["X"] - _P0["M"] + _P0["RN"] + _P0["TR"]
    return abs(cc - suma) < 1e-12, "CC = comercial + rentas + transferencias, sin residuo"


def _v_defensa_gasta_reservas():
    _, _, drin = _cuentas(dict(_P0, CF=-60.0))
    return drin < 0, (f"si el capital huye (CF=−60) y nadie ajusta, ΔRIN = {drin:+.0f}: "
                      "el banco central financia la salida con reservas — el reloj de m50 y m74")


MODELO = Modelo(
    id="m43", nivel=7,
    nombre="Balanza de pagos",
    xlabel="", ylabel="Flujos externos (u.m.)",
    parametros=[
        Parametro("X", _P0["X"], 100, 400, 10, "Exportaciones X", grupo="cuenta corriente",
                  definicion="ventas de bienes y servicios al exterior (el cobre, en m103)", unidad="u.m."),
        Parametro("M", _P0["M"], 100, 400, 10, "Importaciones M", grupo="cuenta corriente", unidad="u.m.",
                  definicion="gasto interno en bienes y servicios del exterior"),
        Parametro("RN", _P0["RN"], -80, 20, 5, "Rentas netas RN", grupo="cuenta corriente",
                  definicion="intereses y utilidades; negativa si el capital es extranjero", unidad="u.m."),
        Parametro("TR", _P0["TR"], 0, 60, 5, "Transferencias TR (remesas)", grupo="cuenta corriente", unidad="u.m.",
                  definicion="envíos del exterior sin contrapartida, sobre todo remesas"),
        Parametro("CF", _P0["CF"], -100, 100, 5, "Cuenta financiera CF", grupo="financiamiento",
                  definicion="entrada neta de capitales (IED, cartera, deuda)", unidad="u.m."),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Quién paga el déficit externo de un país — y por qué las reservas son el amortiguador de última instancia?",
        variables=[("CC", "cuenta corriente — el ahorro externo que se usa (o se presta)"),
                   ("CF", "cuenta financiera — el financiamiento que entra o huye"),
                   ("ΔRIN", "reservas — el residuo que absorbe lo que nadie financió")],
        derivacion=["CC = X - M + RN + TR",
                    "CC + CF = \\Delta RIN \\;\\;(doble\\;partida)",
                    "flotación\\;pura: \\;\\Delta RIN = 0 \\Rightarrow CF = -CC"],
        contexto=("Toda transacción con el exterior tiene dos patas: el bien que "
                  "cruza la frontera y el pago que la cruza en sentido contrario. La "
                  "balanza de pagos es esa doble partida elevada a país, y su "
                  "identidad central — CC + CF = ΔRIN — es el tablero donde se leen "
                  "los booms de materias primas, las fugas de capital y las defensas "
                  "cambiarias. La calibración, ilustrativa, tiene "
                  "superávit comercial, rentas negativas (utilidades que se "
                  "van) y remesas que suman."),
        autores=("La cuenta corriente y la financiera, por De Gregorio (182, cap. 2); la "
                 "identidad con reservas, por Dornbusch y otros (746). La lectura como "
                 "ahorro menos inversión es m44."),
        supuestos=["Es CONTABILIDAD ex post (como m02): se cumple siempre; el comportamiento llega en m44-m49.",
                   "Errores y omisiones se omiten (en los datos se registran aparte: De Gregorio, 182, p. 43).",
                   "CF agregada: no distingue IED estable de cartera volátil (la distinción importa en m75)."],
        ecuaciones=[
            Ecuacion("CC = X - M + RN + TR", "cuenta corriente",
                     "más que comercio: las rentas del capital (negativas si el capital es "
                     "extranjero) y las remesas de los migrantes también son ingreso corriente.",
                     fuente=Fuente(182, "40", 61, "que mandan familiares que viven en el extranjero",
                                   "CC = X − (M + F), más las transferencias"), numero="(2.30)",
                     notacion="−F → RN; las transferencias TR, de la nota 19",
                     relacion="algebra",
                     pasos="de (2.30), CC = X − (M + F), con F = −RN (pago neto de factores con el signo "
                           "cambiado), y sumando las transferencias TR que la nota 19 incluye en la cuenta y el "
                           "texto deja de lado"),
            Ecuacion("CC + CF = \\Delta RIN", "la identidad de financiamiento",
                     "un déficit corriente lo financia el capital (CF>0) o lo pagan las reservas "
                     "(ΔRIN<0): no hay tercera opción — de ahí el reloj de las crisis (m74).",
                     fuente=Fuente(746, "282", 310, "El aumento de las reservas oficiales se llama también superávit general de la balanza de",
                                   "aumento de reservas = cuenta corriente + entradas netas de capital"), numero="(2)",
                     relacion="literal",
                     notacion="superávit de la cuenta corriente → CC; entradas netas de capital privado → CF; "
                              "aumento de reservas → ΔRIN"),
        ],
        intuicion=("El 'déficit externo' no es un pecado sino una transacción: alguien "
                   "de afuera está financiando gasto interno. La pregunta correcta "
                   "nunca es '¿hay déficit?' sino '¿quién lo financia y qué compra?' "
                   "(m44). Y cuando el financiamiento se corta de golpe, la identidad "
                   "se cobra en reservas o en ajuste brusco: el sudden stop (m75)."),
        equilibrio=("No hay equilibrio que encontrar (identidad); el 'equilibrio' "
                    "económico — qué CC es sostenible — es el tema de m44 y del "
                    "nivel de deuda externa (nivel 9)."),
        limitaciones=[
            "Sin precios ni tipo de cambio: los FLUJOS responden a E (m45-m46) y a ingresos (m49) — aquí son perillas.",
            "CF homogénea: la composición (IED vs cartera) decide la fragilidad (m75).",
            "Las RIN parecen gratis: tienen costo de oportunidad y un piso crítico (m50, m74).",
        ],
        evolucion=("m44 le pone teoría a la CC (ahorro−inversión y los déficits "
                   "gemelos); m45-m48 le ponen precio (tipos de cambio y paridades); "
                   "m49 junta todo en el Mundell-Fleming; y m109-m110 miran con datos "
                   "del BCRP las exportaciones y el shock externo del Perú."),
        fuentes=[Fuente(182, "42", 63, "Es importante destacar que la cuenta financiera incluye la variación de reservas del banco central",
                        "la contrapartida del saldo corriente, con las reservas aparte"),
                 Fuente(182, "43", 64, "la suma de la cuenta corriente y la cuenta financiera, corrigiendo por errores y omisiones",
                        "CC + CF = ΔRIN, la identidad de financiamiento")],
        graficos=[FuenteGrafica("deriva", Fuente(746, "282", 310, "El aumento de las reservas oficiales se llama también superávit general de la balanza de",
                                       "la identidad con reservas"),
                                "(2)",
                                ejes="partidas en abscisas; flujo en ordenadas",
                                como="Las partidas de (2.30) de De Gregorio y de (2), una barra por término; la "
                                     "obra las presenta en un cuadro (De Gregorio, cuadro 2.8).",
                                busqueda=[182, 746, 200, 1052])],
    ),
    escenarios=[
        Escenario("boom_del_cobre", "las exportaciones saltan de 250 a 310",
                  {"X": 310.0},
                  "la CC pasa de −5 a +55 y las reservas aumentan 75: la fase amable del "
                  "ciclo de materias primas (m88, m103).",
                  cadena=["↑precio del cobre", "↑X", "CC → superávit",
                          "entra más de lo que sale", "ΔRIN > 0: el BCRP acumula"],
                  fuente=Fuente(746, "282", 310, "La cuenta corriente está en superávit si las exportaciones superan a las importaciones",
                                "más exportaciones: superávit corriente y más reservas")),
        Escenario("fuga_de_capitales", "el financiamiento se revierte: CF = −60",
                  {"CF": -60.0},
                  "con la CC intacta, ΔRIN = −65: las reservas pagan la salida — el "
                  "primer acto de toda crisis cambiaria (m74) y el reloj del trilema (m50).",
                  cadena=["sube el riesgo o la FED (m48)", "CF se hace negativa",
                          "nadie financia la CC", "ΔRIN < 0: el BC vende reservas",
                          "si persiste: ajuste o crisis (m74-m75)"],
                  fuente=Fuente(182, "42", 63, "no alcanza a ser cubierto con la entrada de capitales, el banco central deberá vender",
                                "sin capitales, el banco central vende divisas")),
        Escenario("remesas_al_alza", "las transferencias suben de 15 a 35",
                  {"TR": 35.0},
                  "la CC pasa de −5 a +15 sin exportar más: las transferencias son "
                  "ingreso corriente.",
                  cadena=["migrantes envían más", "↑TR", "CC mejora",
                          "menos necesidad de financiamiento externo"],
                  fuente=Fuente(182, "40", 61, "que mandan familiares que viven en el extranjero",
                                "las transferencias son ingreso corriente")),
        Escenario("factura_minera", "las utilidades remesadas suben: RN = −60",
                  {"RN": -60.0},
                  "el superávit comercial de 10 convive con un déficit corriente de 35: "
                  "exportar mucho no basta si la renta del capital se va.",
                  cadena=["boom con capital extranjero", "↑ utilidades remesadas",
                          "RN más negativa", "CC empeora pese al superávit comercial"],
                  fuente=Fuente(182, "40", 61, "en la cuenta corriente mide el exceso de gasto sobre ingreso",
                                "F, el pago a factores externos, resta en la cuenta corriente")),
    ],
    verificaciones=[
        Verificacion("identidad CC + CF = ΔRIN exacta", _v_identidad),
        Verificacion("flotación pura: CF = −CC (espejo exacto)", _v_flotacion_espejo),
        Verificacion("descomposición de la CC sin residuo", _v_descomposicion),
        Verificacion("la fuga se paga con reservas (reloj de m74)", _v_defensa_gasta_reservas),
    ],
    notas="La doble partida del país: todo déficit tiene financista — o funeral de reservas.",
)

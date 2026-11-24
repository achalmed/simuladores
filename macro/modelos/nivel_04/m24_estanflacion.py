"""simuladores/macro/modelos/nivel_04/m24_estanflacion.py — estanflación en el aparato completo (nivel 4).

Un shock de costos como los de los setenta en el AD-AS de m23, leído en el
tablero del banco central: producto, precios (π), tasa implícita y desempleo
(vía Okun). Compara las tres respuestas posibles:
  nada / acomodar (dM>0) / resistir (dM<0).

Procedencia: Mankiw (1052, pp. 426-429 y 568) y Dornbusch, Fischer y Startz
(746, pp. 137-138); Okun con el β = 0.4 de Blanchard (1093; m15).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_04 import _adas
import config


def _equilibrio(p, ds, dM, dG):
    F, bh, Ac = _adas.estructura(p)
    Y, P = _adas.equilibrio_corto(F + dG, bh, Ac, p["M"] + dM,
                                  p["Pe"] + ds, p["lam"], p["Ystar"])
    return Y, P, (p["k"] * Y - (p["M"] + dM) / P) / p["h"]


def _curvas(p):
    F, bh, Ac = _adas.estructura(p)
    Y = np.linspace(550, 850, 200)
    ad0 = bh * p["M"] / (Ac * Y - F)
    ad1 = bh * (p["M"] + p["dM"]) / (Ac * Y - (F + p["dG"]))
    sras0 = p["Pe"] + p["lam"] * (Y - p["Ystar"])
    sras1 = p["Pe"] + p["ds"] + p["lam"] * (Y - p["Ystar"])
    (Y0, P0, _), (Y1, P1, _) = _equilibrio(p, 0, 0, 0), _equilibrio(p, p["ds"], p["dM"], p["dG"])
    pi = 100 * (P1 / P0 - 1)
    du = -0.4 * (100 * (Y1 - Y0) / Y0)
    return {"lineas": {"AD (con respuesta $dM,\\,dG$)": (Y, ad1, config.AZUL2),
                       "AD original": (Y, ad0, config.GRIS),
                       "SRAS con costos ($ds$)": (Y, sras1, config.ROJO),
                       "SRAS original": (Y, sras0, config.VERDE)},
            "puntos": [(Y0, P0, "antes"), (Y1, P1, "después")],
            "anotacion": (f"tablero del policymaker:\n"
                          f"$\\pi = {pi:+.1f}\\%$,  $\\Delta u \\approx {du:+.1f}$ pp (Okun)\n"
                          f"brecha $= {Y1 - p['Ystar']:+.1f}$")}


def _resultados(p):
    (Y0, P0, r0), (Y1, P1, r1) = _equilibrio(p, 0, 0, 0), _equilibrio(p, p["ds"], p["dM"], p["dG"])
    return {"Y antes": Y0, "Y después": Y1,
            "π del episodio (%)": 100 * (P1 / P0 - 1),
            "Δu vía Okun β=0.4 (pp)": -0.4 * (100 * (Y1 - Y0) / Y0),
            "r antes": r0, "r después": r1,
            "brecha final": Y1 - p["Ystar"]}


def _ecuaciones_calibradas(p):
    F, bh, Ac = _adas.estructura(p)
    Y, P, r = _equilibrio(p, p["ds"], p["dM"], p["dG"])
    return [f"$Y = ({F + p['dG']:.0f} + {bh:.2f} \\times {p['M'] + p['dM']:.0f}/P)/{Ac:.2f}$",
            f"$P = {p['Pe'] + p['ds']:.2f} + {p['lam']:.3f}\\,(Y - {p['Ystar']:.0f})$",
            f"$Y = {Y:,.1f}, \\quad P = {P:.2f}, \\quad r = {r:.2f}$",
            f"$\\Delta u = -0.4 \\times 100 \\times ({Y - _equilibrio(p, 0, 0, 0)[0]:+.1f})/{_equilibrio(p, 0, 0, 0)[0]:,.1f}"
            f" = {_resultados(p)['Δu vía Okun β=0.4 (pp)']:+.2f}$"]


_P0 = {"ds": 0.4, "dM": 0.0, "dG": 0.0,
       "c0": 100.0, "c1": 0.6, "I0": 150.0, "b": 20.0, "G": 200.0, "T": 100.0,
       "k": 0.5, "h": 10.0, "M": 590.0, "Pe": 2.0, "lam": 0.004, "Ystar": 700.0}


def _v_tablero_imposible():
    r = _resultados(_P0)
    ok = r["π del episodio (%)"] > 0 and r["Δu vía Okun β=0.4 (pp)"] > 0
    return ok, (f"π={r['π del episodio (%)']:+.1f}% Y Δu={r['Δu vía Okun β=0.4 (pp)']:+.1f} pp "
                "SUBEN a la vez: el punto que la Phillips original (m13) declaraba imposible")


def _v_acomodo_inflacionario():
    _, P_nada, _ = _equilibrio(_P0, _P0["ds"], 0.0, 0.0)
    Y_aco, P_aco, _ = _equilibrio(_P0, _P0["ds"], 100.0, 0.0)
    Y_nada, _, _ = _equilibrio(_P0, _P0["ds"], 0.0, 0.0)
    return (Y_aco > Y_nada and P_aco > P_nada), \
        (f"acomodar (dM=100) recupera producto ({Y_nada:,.0f}→{Y_aco:,.0f}) pagando más "
         f"inflación (P {P_nada:.2f}→{P_aco:.2f})")


def _v_resistencia_recesiva():
    Y_nada, P_nada, _ = _equilibrio(_P0, _P0["ds"], 0.0, 0.0)
    Y_res, P_res, _ = _equilibrio(_P0, _P0["ds"], -80.0, 0.0)
    return (Y_res < Y_nada and P_res < P_nada), \
        (f"resistir (dM=−80) contiene precios ({P_nada:.2f}→{P_res:.2f}) profundizando la "
         f"recesión ({Y_nada:,.0f}→{Y_res:,.0f})")


def _v_sin_shock_sin_drama():
    Y, P, _ = _equilibrio(_P0, 0.0, 0.0, 0.0)
    return abs(Y - _P0["Ystar"]) < 1e-9 and abs(P - _P0["Pe"]) < 1e-9, \
        "sin shock de costos el sistema descansa en (Y*, Pe): el drama lo trae ds"


MODELO = Modelo(
    id="m24", nivel=4,
    nombre="Estanflación (episodio en el aparato completo)",
    xlabel="Producto ($Y$)", ylabel="Nivel de precios ($P$)",
    parametros=[
        Parametro("ds", _P0["ds"], 0.0, 0.8, 0.05, "Shock de costos ds (petróleo)",
                  grupo="choque y respuesta", unidad="índice",
                  definicion="alza de costos que desplaza la SRAS hacia arriba"),
        Parametro("dM", _P0["dM"], -150, 150, 10, "Respuesta monetaria dM",
                  grupo="choque y respuesta", unidad="u.m.",
                  definicion="cambio del dinero nominal con que responde el banco central"),
        Parametro("dG", _P0["dG"], -80, 80, 10, "Respuesta fiscal dG", grupo="choque y respuesta", unidad="u.m.",
                  definicion="cambio del gasto público con que responde el gobierno"),
        Parametro("lam", _P0["lam"], 0.001, 0.012, 0.001, "Pendiente de la SRAS λ",
                  grupo="oferta agregada", unidad="índice por u.m.",
                  definicion="cuánto suben los precios por unidad de producto sobre el potencial (menos λ, más "
                             "rigidez)"),
        Parametro("Pe", _P0["Pe"], 1.5, 2.8, 0.1, "Precio esperado Pe", grupo="oferta agregada", unidad="índice",
                  definicion="nivel de precios que esperaban los contratos; posición de la SRAS"),
        Parametro("Ystar", _P0["Ystar"], 620, 780, 10, "Producto potencial Y*",
                  grupo="oferta agregada", unidad="u.m.",
                  definicion="producto potencial: ancla de largo plazo"),
        Parametro("M", _P0["M"], 450, 750, 10, "Dinero nominal M", grupo="mercado de dinero", unidad="u.m.",
                  definicion="dinero nominal que fija el banco central; el real es M/P"),
        Parametro("G", _P0["G"], 120, 300, 10, "Gasto público G", grupo="política fiscal", unidad="u.m.",
                  definicion="compras del gobierno de bienes y servicios"),
        Parametro("T", _P0["T"], 20, 250, 10, "Impuestos T", grupo="política fiscal", unidad="u.m.",
                  definicion="impuestos de suma fija netos de transferencias; reducen la renta disponible"),
        Parametro("c1", _P0["c1"], 0.3, 0.85, 0.05, "Propensión a consumir c1", grupo="mercado de bienes",
                  definicion="fracción de cada unidad adicional de renta disponible que se consume"),
        Parametro("b", _P0["b"], 8, 35, 1, "Sensibilidad de I a r (b)",
                  grupo="mercado de bienes", unidad="u.m. por pp",
                  definicion="inversión que se descarta por cada punto más de tasa de interés"),
        Parametro("k", _P0["k"], 0.25, 0.9, 0.05, "Demanda de dinero por Y (k)", grupo="mercado de dinero",
                  definicion="dinero que se demanda por cada unidad de ingreso, para transacciones"),
        Parametro("h", _P0["h"], 5, 22, 1, "Demanda de dinero por r (h)",
                  grupo="mercado de dinero", unidad="u.m. por pp",
                  definicion="dinero que se deja de demandar por cada punto más de tasa de interés"),
        Parametro("c0", _P0["c0"], 60, 180, 10, "Consumo autónomo c0", grupo="mercado de bienes", unidad="u.m.",
                  definicion="consumo que no depende del ingreso corriente"),
        Parametro("I0", _P0["I0"], 80, 260, 10, "Inversión autónoma I0", grupo="mercado de bienes", unidad="u.m.",
                  definicion="inversión que no depende de la tasa de interés (expectativas)"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Ante un shock petrolero, ¿acomodar o resistir — y quién paga cada opción?",
        contexto=("La OPEP subió el precio del petróleo a comienzos y a fines de los setenta, "
                  "y las dos veces subieron a la vez la inflación y el desempleo (Mankiw, "
                  "1052, pp. 428-429). Este modelo lleva un shock así al AD-AS completo y "
                  "pone al usuario en el sillón del banquero central: puede no responder, "
                  "acomodar o resistir, como la Reserva Federal de Volcker, que redujo la "
                  "inflación con el paro más alto en cuarenta años (p. 568)."),
        autores=("Mankiw (1052) y Dornbusch, Fischer y Startz (746), sobre el aparato de m23; las "
                 "expectativas que aquí quedan fijas son las de Friedman y Phelps (m14)."),
        supuestos=[
            "Los del AD-AS completo (m23), con el shock entrando por costos (ds).",
            "Pe fijo durante el episodio: si el shock contamina las expectativas, la SRAS sigue subiendo sola (el mecanismo de m25).",
            "Okun con el β = 0.4 de Estados Unidos para leer el desempleo (m15).",
        ],
        ecuaciones=[
            Ecuacion("P = P^e + ds + \\lambda\\,(Y - Y^*)", "oferta con choque de costos",
                     "en la Phillips original π y u no podían subir juntos; con la SRAS desplazándose, sí — ds > 0 "
                     "mueve la oferta, no la demanda, y el producto cae con los precios al alza.",
                     fuente=Fuente(1052, "563", 564, "sumamos al segundo miembro de la ecuación una perturbación de la oferta",
                                   "P = EP + (1/α)(Y − Ȳ) + v"), numero="s. n.",
                     relacion="literal",
                     notacion="1/α → λ; EP → Pe; v → ds"),
            Ecuacion("Y = \\frac{F + dG + \\frac{b}{h}\\,\\frac{M + dM}{P}}{A_c}",
                     "demanda con la respuesta de política",
                     "acomodar (dM > 0) sube Y y sube más P; resistir (dM < 0) baja P y hunde Y: no hay respuesta "
                     "que recupere las dos cosas, el shock de oferta solo se REPARTE.",
                     fuente=Fuente(746, "243", 271, "al despejar el nivel de ingreso de equilibrio",
                                   "(8)"), numero="(8)",
                     relacion="algebra", pasos="de (8) con t = 0 y TR = −T",
                     notacion="Ā → F + dG; 1/γ → Ac = (1 − c1) + bk/h"),
            Ecuacion("\\Delta u = -0.4\\,\\frac{\\Delta Y}{Y}", "ley de Okun",
                     "el cambio del producto se lee como desempleo: por cada punto que cae Y, el desempleo sube 0.4 "
                     "puntos.",
                     fuente=Fuente(1093, "230", 263, "Un crecimiento de la producción mayor de lo normal provoca una disminución de la",
                                   "ut − ut−1 = −β(gyt − ḡy); β = 0,4 en Estados Unidos"), numero="[10.3]",
                     relacion="algebra",
                     pasos="de [10.3] con ḡy = 0 (el modelo no tiene tendencia), gy = ΔY/Y y β = 0,4",
                     notacion="en puntos porcentuales"),
        ],
        intuicion=("La estanflación es una transferencia forzada: el insumo caro "
                   "empobrece a la economía y la política solo decide en qué moneda "
                   "pagar — inflación o desempleo. Lo que mejora ese menú es anclar las "
                   "expectativas (m40-m41)."),
        equilibrio=("Estática comparativa del AD-AS con desplazamiento de SRAS y "
                    "respuesta opcional de AD; el tablero (π, Δu, r, brecha) resume "
                    "cada equilibrio para leerlo como episodio de política."),
        limitaciones=[
            "Un solo período: no hay persistencia; para verla las expectativas tienen que moverse (m14, m25).",
            "El paso del producto al desempleo (β) depende del país y de la época (m15).",
            "El shock ds es exógeno: en economías importadoras es tipo de cambio × precio internacional — inflación importada (m113).",
        ],
        evolucion=("Cierra el arco teórico del nivel 3-4: lo que m13 no podía "
                   "explicar, m14 predijo y m23-m24 representan con fundamento. La "
                   "pregunta pendiente — ¿cómo DEBE responder el banco central? — es "
                   "el corazón del nivel 6 (m38-m41) y del modelo de 3 ecuaciones (m56)."),
        variables=[
            ("Y, P, r", "producto, nivel de precios y tasa implícita — endógenas"),
            ("π, Δu", "inflación del episodio y cambio del desempleo (Okun) — endógenas"),
            ("ds", "choque de costos — exógena"),
            ("dM, dG", "respuesta de política — exógenas"),
        ],
        derivacion=[
            "Y = \\frac{F + dG + \\frac{b}{h}\\frac{M+dM}{P}}{A_c}",
            "P = P^e + ds + \\lambda\\,(Y - Y^*)",
            "A_c\\,Y\\,[P^e + ds + \\lambda(Y-Y^*)] = (F+dG)\\,[P^e + ds + \\lambda(Y-Y^*)] + \\frac{b}{h}(M+dM)",
            "\\pi = 100\\,\\Big(\\frac{P_1}{P_0} - 1\\Big), \\quad \\Delta u = -0.4 \\times 100\\,\\frac{Y_1-Y_0}{Y_0}",
        ],
        fuentes=[Fuente(1052, "427", 428, "una subida de los precios junto con una disminución de la producción",
                        "el choque sin respuesta: del punto A al B"),
                 Fuente(1052, "428", 429, "se dice que el banco central acomoda la perturbación de la oferta",
                        "la respuesta de acomodo")],
        graficos=[FuenteGrafica("reproduce", Fuente(746, "138", 166, "TRASTORNO ADVERSO DE LA OFERTA POR UN AUMENTO DEL PRECIO DEL PETRÓLEO",
                                       "OA, OA′, DA y DA′"),
                                "FIGURA 6-10",
                                ejes="producción en abscisas; nivel de precios en ordenadas",
                                como="OA y OA′ (con costos), DA y DA′ (con la respuesta de política) y los puntos "
                                     "antes y después.")],
    ),
    escenarios=[
        Escenario("opep_sin_respuesta", "un shock mayor, ds=0.6, con política pasiva",
                  {"ds": 0.6, "dM": 0.0, "dG": 0.0},
                  "la tripleta en el tablero: π = 17.5%, Δu = +3.6 pp, brecha de −63.",
                  cadena=["↑ds", "SRAS → arriba", "↓Y con ↑P", "Okun: ↑u",
                          "π y u suben JUNTOS: estanflación"],
                  fuente=Fuente(1052, "426", 427, "es mantener constante la demanda agregada",
                                "la primera opción: sin respuesta")),
        Escenario("fed_de_burns", "acomodar con dM=+100",
                  {"ds": 0.4, "dM": 100.0},
                  "el producto casi vuelve (brecha de −43 a −6)… y la inflación del episodio "
                  "sube de 11% a 19%.",
                  cadena=["shock + ↑dM", "AD → derecha", "Y casi vuelve",
                          "P sube más (19%)"],
                  fuente=Fuente(1052, "428", 429, "se dice que el banco central acomoda la perturbación de la oferta",
                                "la segunda opción: acomodar")),
        Escenario("volcker", "resistir con dM=−80",
                  {"ds": 0.4, "dM": -80.0},
                  "la inflación cede de 11% a 5%, pero la brecha se ahonda de −43 a −75 y el "
                  "desempleo sube 4.3 pp en vez de 2.5.",
                  cadena=["shock + ↓dM", "AD → izquierda", "P cede",
                          "brecha más honda", "Δu mayor: 4.3 pp"],
                  fuente=Fuente(746, "137", 165, "una política monetaria rígida para combatir la inflación",
                                "resistir: la recesión de 1980-1982")),
        Escenario("doble_shock", "un segundo shock encima del primero, como en 1979 (ds=0.8)",
                  {"ds": 0.8, "dM": 0.0},
                  "con el doble de shock la inflación más que se duplica (11% → 24%) y la brecha "
                  "casi se duplica (−43 → −81): la AD es convexa en P (M/P) y reparte el golpe "
                  "un poco más hacia los precios.",
                  cadena=["ds ×2 (1979 sobre 1973)", "SRAS mucho más arriba",
                          "la AD hiperbólica reparte más hacia P"],
                  fuente=Fuente(1052, "428", 429, "La OPEP subió los precios del petróleo, provocando una nueva estanflación",
                                "el segundo choque, encima del primero")),
    ],
    verificaciones=[
        Verificacion("π y Δu suben a la vez (imposible para m13)", _v_tablero_imposible),
        Verificacion("acomodar recupera Y pagando inflación", _v_acomodo_inflacionario),
        Verificacion("resistir contiene P profundizando la recesión", _v_resistencia_recesiva),
        Verificacion("sin ds el sistema descansa en (Y*, Pe)", _v_sin_shock_sin_drama),
    ],
    notas="El usuario en el sillón del banquero central: no hay salida gratis, solo repartos.",
)

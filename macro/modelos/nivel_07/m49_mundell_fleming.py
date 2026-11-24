"""simuladores/macro/modelos/nivel_07/m49_mundell_fleming.py — modelo Mundell-Fleming (nivel 7, ANCLA).

El IS-LM de la economía abierta pequeña con movilidad perfecta (r = r*):
  IS abierta:  Y = c0 + c1(Y−T) + I0 − b·r + G + XN,  XN = x0 + v·E − m1·Y
  LM:          M/P = k·Y − h·r
  movilidad:   r = r*   (la UIP de m48 sin prima y sin expectativas)

RÉGIMEN FLEXIBLE (E ajusta, M manda):   Y = (M/P + h·r*)/k
  → la política FISCAL no mueve Y (¡expulsión TOTAL vía apreciación!)
  → la política MONETARIA es superpotente (dY/dM = 1/k)
RÉGIMEN FIJO (E dado, M endógena):      Y = A(G, Ē)/(1−c1+m1)
  → la política FISCAL es potente (sin freno de r NI de E)
  → la política MONETARIA es IMPOSIBLE (la M vuelve sola defendiendo Ē)
La calibración hace coincidir la base de ambos regímenes (Y=660, E=100,
M=300): los experimentos parten del MISMO mundo.

Procedencia: De Gregorio (182, cap. 20), Mankiw (1052, cap. 13), Dornbusch y otros
(746) y Mendoza (1149); calibración didáctica.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _s(p):
    return 1 - p["c1"] + p["m1"]


def _autonomo(p, G=None, E=None):
    """Gasto autónomo con r = r* incluido y XN(E) dentro."""
    G = p["G"] if G is None else G
    E = p["E_fijo"] if E is None else E
    return (p["c0"] - p["c1"] * p["T_imp"] + p["I0"] - p["b"] * p["r_star"]
            + G + p["x0"] + p["v"] * E)


def _equilibrio(p):
    """(Y, E, M_efectiva) según el régimen."""
    if p["regimen"] >= 0.5:                       # FLEXIBLE: M manda, E ajusta
        Y = (p["M"] + p["h"] * p["r_star"]) / p["k"]
        E = (_s(p) * Y - _autonomo(p, E=0.0)) / p["v"]
        return Y, E, p["M"]
    Y = _autonomo(p) / _s(p)                      # FIJO: Ē manda, M endógena
    M_end = p["k"] * Y - p["h"] * p["r_star"]
    return Y, p["E_fijo"], M_end


def _curvas(p):
    Y_eq, E, M_ef = _equilibrio(p)
    r = np.linspace(0, max(2.2 * p["r_star"], 2.0), 300)   # el cuadrante de la obra
    A_sin_rs = _autonomo(p, E=E) + p["b"] * p["r_star"]   # autónomo sin el −b·r*
    y_is = np.maximum(0.0, (A_sin_rs - p["b"] * r) / _s(p))
    y_lm = np.maximum(0.0, (M_ef + p["h"] * r) / p["k"])
    Y = np.array([min(y_is.min(), y_lm.min()), max(y_is.max(), y_lm.max())])
    reg = "FLEXIBLE" if p["regimen"] >= 0.5 else "FIJO"
    return {"lineas": {"IS abierta (con $E$ del régimen)": (y_is, r, config.AZUL2),
                       "LM (con $M$ del régimen)": (y_lm, r, config.ROJO),
                       "movilidad perfecta: $r = r^*$": (Y, np.full_like(Y, p["r_star"]), config.GRIS)},
            "equilibrio": (Y_eq, p["r_star"]),
            "anotacion": (f"régimen {reg}\n"
                          f"$Y = {Y_eq:,.1f}$,  $E = {E:,.1f}$,  $M = {M_ef:,.1f}$\n"
                          + ("la IS se recoloca sola vía $E$" if p["regimen"] >= 0.5
                             else "la LM se recoloca sola vía $M$"))}


def _resultados(p):
    Y, E, M_ef = _equilibrio(p)
    xn = p["x0"] + p["v"] * E - p["m1"] * Y
    dG = 25.0
    p2 = dict(p); p2["G"] = p["G"] + dG
    dYdG = (_equilibrio(p2)[0] - Y) / dG
    return {"producto Y": Y, "tipo de cambio E (índice)": E,
            "dinero efectivo M": M_ef, "tasa r = r*": p["r_star"],
            "exportaciones netas XN": xn,
            "multiplicador fiscal del régimen": dYdG}


def _ecuaciones_calibradas(p):
    Y, E, M_ef = _equilibrio(p)
    return [f"$r = r^* = {p['r_star']:.1f}$",
            f"$XN = {p['x0']:.0f} + {p['v']:.1f}\\,E - {p['m1']:.2f}\\,Y$",
            (f"$Y = ({p['M']:.0f} + {p['h']:.0f} \\times {p['r_star']:.2f})/{p['k']:.2f} = {Y:,.1f}$" if p["regimen"] >= 0.5
             else f"$Y = {_autonomo(p):,.1f}/{_s(p):.2f} = {Y:,.1f}$"),
            f"$E = {E:,.1f}, \\quad M = {M_ef:,.1f}$"]


_P0 = {"regimen": 1.0, "G": 200.0, "M": 300.0, "r_star": 3.0, "E_fijo": 100.0,
       "c0": 100.0, "c1": 0.6, "T_imp": 100.0, "I0": 150.0, "b": 20.0,
       "k": 0.5, "h": 10.0, "x0": -167.0, "v": 2.0, "m1": 0.15}


def _v_fiscal_impotente_flexible():
    Y0 = _equilibrio(_P0)[0]
    Y1, E1, _ = _equilibrio(dict(_P0, G=250.0))
    ok = abs(Y1 - Y0) < 1e-9 and E1 < 100.0
    return ok, (f"con cambio FLEXIBLE, ΔG=50 deja Y EXACTAMENTE igual ({Y0:,.0f}) y aprecia "
                f"E de 100 a {E1:,.1f}: la expulsión ya no es parcial (m11) — es TOTAL, vía XN")


def _v_monetaria_potente_flexible():
    Y0 = _equilibrio(_P0)[0]
    Y1, E1, _ = _equilibrio(dict(_P0, M=360.0))
    ok = abs((Y1 - Y0) / 60.0 - 1 / _P0["k"]) < 1e-12 and E1 > 100.0
    return ok, (f"dY/dM = 1/k = {1 / _P0['k']:.1f} exacto: la monetaria es superpotente en "
                f"flexible — Y {Y0:,.0f}→{Y1:,.0f} con E depreciándose a {E1:,.1f}")


def _v_fiscal_potente_fijo():
    p = dict(_P0, regimen=0.0)
    Y0 = _equilibrio(p)[0]
    Y1 = _equilibrio(dict(p, G=250.0))[0]
    mult = (Y1 - Y0) / 50.0
    return abs(mult - 1 / _s(_P0)) < 1e-12, \
        (f"con cambio FIJO el multiplicador fiscal es 1/(1−c1+m1) = {1 / _s(_P0):.3f} exacto: "
         "sin freno de r (movilidad) ni de E (fijo), la fiscal manda")


def _v_monetaria_imposible_fijo():
    p = dict(_P0, regimen=0.0)
    Y0, _, M0 = _equilibrio(p)
    Y1, _, M1 = _equilibrio(dict(p, M=360.0))
    ok = abs(Y1 - Y0) < 1e-9 and abs(M1 - M0) < 1e-9
    return ok, (f"con cambio FIJO, 'subir M a 360' no hace nada: la M efectiva vuelve a "
                f"{M0:,.0f} defendiendo Ē — la autonomía monetaria NO EXISTE (trilema, m50)")


def _v_base_coherente():
    Yf, Ef, Mf = _equilibrio(_P0)
    Yj, Ej, Mj = _equilibrio(dict(_P0, regimen=0.0))
    ok = abs(Yf - Yj) < 1e-9 and abs(Ef - Ej) < 1e-9 and abs(Mf - Mj) < 1e-9
    return ok, (f"la base es el MISMO mundo en ambos regímenes (Y={Yf:,.0f}, E={Ef:,.0f}, "
                f"M={Mf:,.0f}): los experimentos comparan políticas, no calibraciones")


MODELO = Modelo(
    id="m49", nivel=7,
    nombre="Modelo Mundell-Fleming",
    xlabel="Producto ($Y$)", ylabel="Tasa de interés ($r$)",
    parametros=[
        Parametro("regimen", _P0["regimen"], 0, 1, 1, "Régimen (1 flexible, 0 fijo)",
                  grupo="régimen", definicion="LA elección: quién ajusta, ¿E o M?"),
        Parametro("G", _P0["G"], 100, 320, 10, "Gasto público G", grupo="políticas", unidad="u.m.",
                  definicion="compras del gobierno"),
        Parametro("M", _P0["M"], 200, 420, 10, "Dinero M (intento, si fijo)", grupo="políticas", unidad="u.m.",
                  definicion="dinero nominal; con cambio fijo el banco central lo pierde"),
        Parametro("r_star", _P0["r_star"], 1, 6, 0.25, "Tasa mundial r*", grupo="mundo",
                  definicion="la FED de m48: exógena para el país pequeño", unidad="%"),
        Parametro("E_fijo", _P0["E_fijo"], 70, 130, 5, "Paridad Ē (si fijo)", grupo="régimen", unidad="índice",
                  definicion="tipo de cambio que se defiende; solo actúa con régimen fijo (0): con el flexible, el de la base, E sale del modelo"),
        Parametro("v", _P0["v"], 0.5, 4, 0.25, "Sensibilidad de XN a E (v)", grupo="estructura",
                  definicion="cuánto mejoran las exportaciones netas por cada punto de E"),
        Parametro("m1", _P0["m1"], 0.05, 0.35, 0.05, "Propensión a importar m1", grupo="estructura",
                  definicion="fracción del ingreso que se importa"),
        Parametro("c1", _P0["c1"], 0.3, 0.85, 0.05, "Propensión a consumir c1", grupo="estructura",
                  definicion="fracción de la renta disponible adicional que se consume"),
        Parametro("b", _P0["b"], 8, 35, 1, "Sensibilidad de I a r (b)", grupo="estructura",
                  definicion="inversión que se descarta por cada punto de tasa"),
        Parametro("k", _P0["k"], 0.25, 0.9, 0.05, "Demanda de dinero por Y (k)", grupo="estructura",
                  definicion="dinero que se demanda por unidad de ingreso"),
        Parametro("h", _P0["h"], 5, 22, 1, "Demanda de dinero por r (h)", grupo="estructura",
                  definicion="dinero que se deja de demandar por punto de tasa"),
        Parametro("c0", _P0["c0"], 60, 180, 10, "Consumo autónomo c0", grupo="estructura", unidad="u.m.",
                  definicion="consumo autónomo"),
        Parametro("I0", _P0["I0"], 80, 260, 10, "Inversión autónoma I0", grupo="estructura", unidad="u.m.",
                  definicion="inversión autónoma"),
        Parametro("T_imp", _P0["T_imp"], 20, 250, 10, "Impuestos T", grupo="estructura", unidad="u.m.",
                  definicion="impuestos de suma fija"),
        Parametro("x0", _P0["x0"], -220, -100, 5, "XN autónoma x0", grupo="estructura", unidad="u.m.",
                  definicion="exportaciones netas que no dependen de E ni de Y"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="En una economía abierta al capital, ¿qué política funciona — y por qué la respuesta se INVIERTE con el régimen cambiario?",
        variables=[("Y", "producto — endógeno"),
                   ("E", "tipo de cambio — endógeno en flexible, ancla en fijo"),
                   ("M", "dinero — instrumento en flexible, ENDÓGENO en fijo"),
                   ("r = r*", "la tasa — ya no es tuya: la fija el mundo (m48)")],
        derivacion=["movilidad\\;perfecta: \\;r = r^* \\;(UIP\\;sin\\;prima)",
                    "flexible: \\;LM\\;en\\;r^* \\Rightarrow Y = \\frac{M/P + h\\,r^*}{k};\\;\\;E\\;ajusta\\;la\\;IS",
                    "fijo: \\;IS\\;en\\;(\\bar{E}, r^*) \\Rightarrow Y = \\frac{A(G,\\bar{E})}{1-c_1+m_1};\\;\\;M\\;endógena"],
        contexto=("Robert Mundell y Marcus Fleming extendieron el IS-LM a la economía "
                  "abierta (De Gregorio, 182, cap. 20) y encontraron un resultado "
                  "que reordenó la política económica: la eficacia de CADA política depende del régimen "
                  "cambiario. Lo que la fiscal gana con cambio fijo lo pierde con "
                  "flexible (la apreciación se la come entera), y lo que la "
                  "monetaria no puede hacer con cambio fijo (nada) lo hace con "
                  "creces flotando. La primera "
                  "pregunta ante cualquier país es: ¿quién ajusta aquí, E o M?"),
        autores=("Mundell (1960 y 1963; premio Nobel en 1999) y Fleming (1962), según "
                 "De Gregorio (182, cap. 20). Es el IS-LM (m10) + la UIP (m48) + la "
                 "XN(E) de m45-m46."),
        supuestos=[
            "País PEQUEÑO con movilidad PERFECTA: r = r* siempre (sin prima ni expectativas cambiarias — m48 completo las añadiría).",
            "Precios fijos (corto plazo estricto): el RER se mueve 1:1 con E (m46 sin passthrough).",
            "En fijo, el banco central compra/vende divisas SIN esterilizar: M es endógena por definición del régimen.",
            "XN lineal en E e Y (v y m1 constantes: una depreciación mejora XN).",
        ],
        ecuaciones=[
            Ecuacion("C = c_0 + c_1(Y-T), \\quad I = I_0 - b\\,r^*",
                     "consumo e inversión lineales",
                     "el gasto privado depende de la renta disponible y de la tasa, que aquí es la "
                     "mundial.",
                     fuente=Fuente(1052, "498", 499, "es una función lineal de la renta disponible",
                                   "C(Y − T) = a + b(Y − T); I(r) = c − dr"), numero="s. n.",
                     relacion="literal",
                     notacion="a → c0; b → c1; c → I0; d → b; r = r*"),
            Ecuacion("XN = x_0 + v\\,E - m_1\\,Y",
                     "el canal cambiario",
                     "con E alto, el bien nacional es barato y las exportaciones netas suben; con ingreso "
                     "alto, se importa más.",
                     fuente=Fuente(1149, "5", 9, "competitiveness of the economy; and are inversely dependent on",
                                   "XN = a0 Y* + a1(E + P* − P) − m(1 − t)Y"), numero="(5)",
                     relacion="algebra",
                     pasos="en (5) se agrupan los términos dados, x0 = a0·Y* + a1(P* − P), y se renombran a1 → v "
                           "y m(1 − t) → m1",
                     notacion="a1 → v; m(1 − t) → m1"),
            Ecuacion("\\frac{M}{P} = k\\,Y - h\\,r^*",
                     "la LM con la tasa mundial",
                     "la demanda de dinero sube con el ingreso y baja con la tasa.",
                     fuente=Fuente(746, "234", 262, "Los parámetros k y h muestran la sensibilidad de la demanda de saldos",
                                   "L = kY − hi"), numero="(6)",
                     relacion="literal",
                     notacion="L = M/P; i = r*, la condición de (20.2) de De Gregorio"),
            Ecuacion("Y^{flex} = \\frac{M/P + h\\,r^*}{k}",
                     "flexible: la LM manda",
                     "con cambio flexible, el dinero y la tasa mundial fijan el producto; el tipo de "
                     "cambio acomoda la IS.",
                     fuente=Fuente(182, "541", 562, "A partir de lo anterior, las ecuaciones que describen el mercado de bienes",
                                   "M/P = L(i*, Y)"), numero="(20.2)",
                     relacion="algebra",
                     pasos="(20.2) con L = kY − hi, de (6) de Dornbusch y otros (2010, p. 234), despejada para Y"),
            Ecuacion("Y^{fijo} = \\frac{c_0 - c_1 T + I_0 - b r^* + G + x_0 + v\\bar{E}}{1-c_1+m_1}",
                     "fijo: la IS manda",
                     "con la paridad fija, el gasto manda y el banco central entrega el dinero que haga "
                     "falta.",
                     fuente=Fuente(182, "549", 570, "ramente determinado en el mercado de bienes",
                                   "Y = C(Y − T) + I(i*) + G + XN(ē, Y, Y*)"), numero="(20.3)",
                     relacion="algebra",
                     pasos="(20.3) con las funciones lineales de consumo e inversión de Mankiw (2014, p. 498) y "
                           "la de exportaciones netas de Mendoza (2019, (5)), despejada para Y"),
        ],
        intuicion=("La movilidad perfecta convierte a r en un espejo de r*: ya no "
                   "hay tasa propia que subir o bajar. Queda UNA válvula de ajuste "
                   "— el tipo de cambio o el dinero — y el régimen decide cuál está "
                   "soldada. Flexible: E libre absorbe los shocks fiscales "
                   "(apreciación = expulsión total) y deja a M todo el poder. Fijo: "
                   "E soldado convierte a M en rehén de la paridad y deja a G todo "
                   "el poder. No hay régimen 'bueno': hay una elección de qué "
                   "política conservar — el trilema (m50) en versión operativa."),
        equilibrio=("(Y, r*, E, M) coherentes por régimen; la base coincide en "
                    "ambos (verificado): los cuatro resultados de eficacia — fiscal "
                    "nula/potente, monetaria potente/imposible — están verificados "
                    "como igualdades exactas, no aproximaciones."),
        limitaciones=[
            "Movilidad perfecta sin prima: con riesgo país (m48) la r local se despega de r* y los resultados se suavizan.",
            "Precios fijos: a mediano plazo el passthrough (m46) erosiona la ganancia real de las depreciaciones.",
            "Expectativas cambiarias estáticas: con Ee endógena aparecen el overshooting (De Gregorio, 182, §20.3) y las crisis autocumplidas (m74).",
            "Fijo perfectamente creíble: si el mercado duda, el modelo correcto es el de crisis (m74), no este.",
        ],
        evolucion=("Es la síntesis del nivel: m43-m44 (cuentas), m45-m46 (precios) "
                   "y m48 (arbitraje) caben en un solo aparato de política. m50 lo "
                   "condensa en el trilema; el nivel 11 lo usará para la FED (m86), "
                   "la devaluación (m84) y la salida de capitales (m87); y el nivel "
                   "12 lo lleva al Perú (m110-m111)."),
        fuentes=[Fuente(1052, "539", 540, "la política fiscal no influye en la renta agregada en un sistema de tipos de",
                        "el resultado con cambio flexible"),
                 Fuente(182, "549", 570, "bajo un régimen de tipo de cambio fijo la",
                        "con cambio fijo la política monetaria es inefectiva")],
        graficos=[FuenteGrafica("reproduce", Fuente(182, "541", 562, "IS y LM en econom",
                                       "el panel izquierdo: IS, LM y la horizontal i*"),
                                "Figura 20.1",
                                ejes="producto en abscisas; tasa de interés en ordenadas",
                                como="Las tres curvas del panel izquierdo: IS, LM y la horizontal de la tasa "
                                     "internacional.")],
    ),
    escenarios=[
        Escenario("fiscal_en_flexible", "ΔG=+50 con cambio flexible",
                  {"G": 250.0, "regimen": 1.0},
                  "Y no se mueve NI UN CENTAVO: la entrada de capital aprecia E de "
                  "100 a 75 y las XN caen exactamente lo que G subió — la expulsión "
                  "total que m11 solo insinuaba.",
                  cadena=["↑G", "presión sobre r", "entra capital (r no puede subir de r*)",
                          "E se aprecia", "↓XN exactamente = ↑G", "ΔY = 0: expulsión TOTAL"],
                  fuente=Fuente(182, "542", 563, "expansión fiscal aprecia el tipo de cambio",
                                "crowding out de las exportaciones netas")),
        Escenario("monetaria_en_flexible", "ΔM=+60 con cambio flexible",
                  {"M": 360.0, "regimen": 1.0},
                  "Y salta 120 (dY/dM = 1/k): el dinero presiona r a la baja, sale "
                  "capital, E se deprecia a 133 y las XN suben de −66 a −18 — la "
                  "política reina del régimen flotante.",
                  cadena=["↑M", "presión a la baja sobre r", "sale capital",
                          "E se deprecia", "↑XN refuerza", "ΔY = ΔM/k: superpotente"],
                  fuente=Fuente(182, "543", 564, "En el panel de la derecha se ve que el tipo de cambio se deprecia",
                                "la monetaria es la efectiva")),
        Escenario("fiscal_en_fijo", "ΔG=+50 con cambio fijo",
                  {"G": 250.0, "regimen": 0.0},
                  "Y sube 91 (multiplicador 1.82, muy por encima del 0.71 del IS-LM "
                  "cerrado, m10): el banco central, defendiendo Ē, emite la M que el "
                  "impulso necesita — el acomodo monetario de m11 es automático.",
                  cadena=["↑G", "presión sobre r y sobre E (entraría capital)",
                          "el BC compra divisas para sostener Ē", "M endógena crece",
                          "ni r ni E frenan", "multiplicador pleno abierto 1/(1−c1+m1)"],
                  fuente=Fuente(182, "550", 571, "El efecto final es un aumento del producto, a diferencia del caso de tipo de",
                                "la fiscal es la efectiva")),
        Escenario("monetaria_en_fijo", "intento de ΔM=+60 con cambio fijo",
                  {"M": 360.0, "regimen": 0.0},
                  "NADA cambia: el dinero extra presiona E, el BC lo recompra "
                  "vendiendo reservas y M vuelve a 300 — la autonomía monetaria "
                  "murió con la paridad (m50).",
                  cadena=["↑M (intento)", "presión de depreciación sobre Ē",
                          "el BC vende divisas y recompra su moneda", "M regresa sola",
                          "ΔY = 0: el trilema cobra (m50)"],
                  fuente=Fuente(182, "549", 570, "bajo un régimen de tipo de cambio fijo la",
                                "la monetaria es inefectiva")),
    ],
    verificaciones=[
        Verificacion("flexible: fiscal impotente (ΔY=0 exacto)", _v_fiscal_impotente_flexible),
        Verificacion("flexible: monetaria dY/dM = 1/k exacto", _v_monetaria_potente_flexible),
        Verificacion("fijo: multiplicador fiscal 1/(1−c1+m1) exacto", _v_fiscal_potente_fijo),
        Verificacion("fijo: monetaria imposible (M vuelve sola)", _v_monetaria_imposible_fijo),
        Verificacion("base idéntica entre regímenes", _v_base_coherente),
    ],
    notas="La pregunta previa a toda política en economía abierta: ¿quién ajusta aquí — E o M?",
)

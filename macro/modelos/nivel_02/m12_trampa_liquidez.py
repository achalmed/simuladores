"""simuladores/macro/modelos/nivel_02/m12_trampa_liquidez.py — trampa de liquidez / límite inferior cero (nivel 2).

IS-LM con un piso en la tasa: r no puede bajar de 0 (nadie presta a tasa
negativa pudiendo guardar efectivo). LM efectiva = max(0, (kY − M/P)/h).
Si la demanda es tan débil que la IS corta en el tramo plano:
  - la política monetaria pierde tracción: ↑M/P no mueve Y (el dinero se atesora);
  - la política fiscal recupera el multiplicador PLENO del nivel 1 (Δr = 0).
Calibración base: demanda deliberadamente débil (c0=60, I0=80) para nacer
dentro de la trampa.

Procedencia: Blanchard y otros (Calibre 1093), Dornbusch, Fischer y Startz (746) y De Gregorio (182);
las citas comprobadas están en la ficha.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _equilibrio(p):
    """Resuelve IS-LM con piso r ≥ 0. Si la solución no restringida da r<0,
    el equilibrio cae en el tramo plano: r=0 e Y sale de la IS sola."""
    A = (1 - p["c1"]) + p["b"] * p["k"] / p["h"]
    B = p["c0"] - p["c1"] * p["T"] + p["I0"] + p["G"] + p["b"] * p["MP"] / p["h"]
    Y_u = B / A
    r_u = (p["k"] * Y_u - p["MP"]) / p["h"]
    if r_u >= 0:
        return Y_u, r_u, False
    autonomo = p["c0"] - p["c1"] * p["T"] + p["I0"] + p["G"]
    return autonomo / (1 - p["c1"]), 0.0, True


def _curvas(p):
    Y = np.linspace(200, 900, 400)
    Y_is0 = max(0.0, (p["c0"] - p["c1"] * p["T"] + p["I0"] + p["G"]) / (1 - p["c1"]))    # corte de la IS con r = 0
    Y_is = np.linspace(min(200.0, 0.4 * Y_is0), Y_is0, 400)
    r_is = (1 - p["c1"]) * (Y_is0 - Y_is) / p["b"]
    lm0 = np.maximum(0.0, (p["k"] * Y - p["MP"]) / p["h"])
    lm1 = np.maximum(0.0, (p["k"] * Y - (p["MP"] + p["dMP"])) / p["h"])
    Ye, re, trampa = _equilibrio(p)
    return {"lineas": {"IS": (Y_is, r_is, config.AZUL2),
                       "LM (piso $r=0$)": (Y, lm0, config.ROJO),
                       "LM con más dinero ($dMP$)": (Y, lm1, config.VERDE)},
            "equilibrio": (Ye, re),
            "anotacion": (f"{'EN LA TRAMPA: la IS corta el tramo plano' if trampa else 'fuera de la trampa'}\n"
                          f"$Y^* = {Ye:,.1f}$,  $r^* = {re:.2f}\\%$\n"
                          f"el dinero extra ($dMP={p['dMP']:.0f}$) {'NO mueve Y' if trampa else 'sí opera'}")}


def _resultados(p):
    Ye, re, trampa = _equilibrio(p)
    Y_dinero, _, _ = _equilibrio(dict(p, MP=p["MP"] + 100))
    Y_gasto, _, _ = _equilibrio(dict(p, G=p["G"] + 1))
    return {"Y*": Ye, "r*": re, "en la trampa (1=sí)": 1.0 if trampa else 0.0,
            "efecto de +100 de dinero sobre Y": Y_dinero - Ye,
            "multiplicador fiscal local (dY/dG)": Y_gasto - Ye,
            "multiplicador simple 1/(1−c1)": 1 / (1 - p["c1"])}


def _ecuaciones_calibradas(p):
    Ye, re, trampa = _equilibrio(p)
    k = 1 / (1 - p["c1"])
    F = p["c0"] - p["c1"] * p["T"] + p["I0"] + p["G"]
    lm = f"$r_{{LM}} = \\max(0,\\; ({p['k']:.2f}\\,Y - {p['MP']:.0f})/{p['h']:.0f})$"
    if trampa:
        return [lm, f"$r^* = 0 \\;\\;(piso)$",
                f"$Y^* = ({p['c0']:.0f} - {p['c1']:.2f} \\times {p['T']:.0f} + {p['I0']:.0f} + {p['G']:.0f})"
                f"/(1-{p['c1']:.2f}) = {F:.0f}/{1 - p['c1']:.2f} = {Ye:,.1f}$",
                f"$dY/dG = 1/(1-c_1) = {k:.2f}$"]
    return [lm, f"$Y^* = {Ye:,.1f}, \\quad r^* = {re:.2f} > 0$",
            f"$dY/dG < {k:.2f}$"]


_P0 = {"c0": 60.0, "c1": 0.6, "I0": 80.0, "b": 20.0, "G": 150.0, "T": 100.0,
       "k": 0.5, "h": 10.0, "MP": 300.0, "dMP": 100.0}


def _v_en_trampa():
    Ye, re, trampa = _equilibrio(_P0)
    return trampa and re == 0.0, f"calibración base dentro de la trampa (Y*={Ye:,.1f}, r*=0)"


def _v_dinero_impotente():
    Y0, _, _ = _equilibrio(_P0)
    Y1, _, _ = _equilibrio(dict(_P0, MP=_P0["MP"] + 100))
    return abs(Y1 - Y0) < 1e-9, "en la trampa, +100 de dinero deja Y exactamente igual (se atesora)"


def _v_fiscal_pleno():
    r = _resultados(_P0)
    return abs(r["multiplicador fiscal local (dY/dG)"] - r["multiplicador simple 1/(1−c1)"]) < 1e-9, \
        "en la trampa el multiplicador fiscal es el PLENO del nivel 1 (Δr=0 → sin expulsión)"


def _v_salida_fiscal():
    Ye, re, trampa = _equilibrio(dict(_P0, G=200.0))
    r_local = _resultados(dict(_P0, G=200.0))["multiplicador fiscal local (dY/dG)"]
    ok = (not trampa) and re > 0 and r_local < 1 / (1 - _P0["c1"])
    return ok, (f"con G=200 la IS sale del tramo plano (r*={re:.2f}>0) y el multiplicador "
                f"vuelve a ser el amortiguado del IS-LM ({r_local:.2f})")


MODELO = Modelo(
    id="m12", nivel=2,
    nombre="Trampa de liquidez",
    xlabel="Producto ($Y$)", ylabel="Tasa de interés ($r$)",
    parametros=[
        Parametro("dMP", _P0["dMP"], 0, 300, 10, "Dinero extra dMP (para ver su impotencia)",
                  grupo="políticas", unidad="u.m.",
                  definicion="aumento de los saldos reales que se ensaya"),
        Parametro("G", _P0["G"], 50, 350, 10, "Gasto público G", grupo="políticas", unidad="u.m.",
                  definicion="compras del gobierno"),
        Parametro("I0", _P0["I0"], 20, 200, 10, "Ánimo inversor I0 (bajo = demanda débil)",
                  grupo="mercado de bienes", unidad="u.m.",
                  definicion="inversión que no depende de la tasa de interés (expectativas)"),
        Parametro("c0", _P0["c0"], 20, 200, 10, "Consumo autónomo c0", grupo="mercado de bienes", unidad="u.m.",
                  definicion="consumo que no depende del ingreso corriente"),
        Parametro("MP", _P0["MP"], 100, 600, 10, "Oferta real de dinero M/P",
                  grupo="mercado de dinero", unidad="u.m.",
                  definicion="saldos reales que ofrece el banco central; desplaza la LM"),
        Parametro("c1", _P0["c1"], 0.1, 0.9, 0.05, "Propensión a consumir c1", grupo="mercado de bienes",
                  definicion="fracción de cada unidad adicional de renta disponible que se consume"),
        Parametro("b", _P0["b"], 5, 50, 1, "Sensibilidad de I a r (b)",
                  grupo="mercado de bienes", unidad="u.m. por pp",
                  definicion="inversión que se descarta por cada punto más de tasa de interés"),
        Parametro("k", _P0["k"], 0.1, 1.0, 0.05, "Demanda de dinero por Y (k)", grupo="mercado de dinero",
                  definicion="dinero que se demanda por cada unidad de ingreso, para transacciones"),
        Parametro("h", _P0["h"], 2, 30, 1, "Demanda de dinero por r (h)",
                  grupo="mercado de dinero", unidad="u.m. por pp",
                  definicion="dinero que se deja de demandar por cada punto más de tasa de interés"),
        Parametro("T", _P0["T"], 0, 300, 10, "Impuestos T", grupo="política fiscal", unidad="u.m.",
                  definicion="impuestos de suma fija netos de transferencias; reducen la renta disponible"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Por qué con tasas en cero el dinero deja de funcionar y el gasto "
                  "público recupera toda su potencia?"),
        variables=[("Y, r", "producto y tasa — endógenas"),
                   ("régimen", "dentro/fuera de la trampa — ENDÓGENO (frontera r=0)"),
                   ("dMP, G", "instrumentos monetario y fiscal — exógenos"),
                   ("c0, I0", "el 'ánimo' de la demanda — deciden si se cae en la trampa")],
        derivacion=["r_u = \\frac{k\\,Y_u - M/P}{h} \\;\\;(solución\\;sin\\;piso)",
                    "r_u < 0 \\;\\Rightarrow\\; r^* = 0 \\;(el\\;piso\\;ata)",
                    "Y^*\\big|_{r=0} = \\frac{c_0 - c_1 T + I_0 + G}{1-c_1}"],
        contexto=("Keynes señaló el problema: con la tasa en el suelo, la gente está "
                  "dispuesta a tener más dinero a la misma tasa y el aumento del dinero no "
                  "sirve de nada (Blanchard y otros, Calibre 1093, p. 73). Él mismo dijo no "
                  "conocer ningún caso (Dornbusch y otros, 746, p. 253). Se discutió para "
                  "Japón en el cambio de siglo (746, p. 253; De Gregorio, 182, p. 526) y para "
                  "Estados Unidos, con la tasa entre 0 y 0.25 % desde diciembre de 2008 "
                  "(Mankiw, 1052, p. 492)."),
        autores=("Keynes, Teoría General (1936); Krugman (1998) sobre Japón (Mankiw, Calibre "
                 "1052, p. 493); Blanchard y otros (1093, caps. 4 y 5)."),
        supuestos=[
            "El efectivo rinde 0: nadie acepta bonos con rendimiento negativo, así que r ≥ 0 (piso nominal).",
            "Demanda agregada débil: la IS corta a la LM en (o bajo) el piso — la trampa es un ESTADO, no un parámetro.",
            "Los del IS-LM en lo demás (precios fijos: la deflación, que agrava la trampa vía tasa real, llega en m94).",
        ],
        ecuaciones=[
            Ecuacion("r_{LM}^{efectiva}(Y) = \\max\\!\\left(0, \\frac{kY - M/P}{h}\\right)", "LM con piso",
                     "el tramo plano en r=0: allí el público absorbe cualquier cantidad de dinero sin exigir "
                     "compensación — dinero y bonos se vuelven sustitutos perfectos.",
                     fuente=Fuente(1093, "103", 136, "Intuitivamente, el tipo de interés nominal no puede ser inferior a cero",
                                   "la LM con tramo plano en i = 0"), numero="s. n.",
                     relacion="algebra",
                     pasos="la LM de la obra tiene pendiente positiva para Y mayor que Y″ y es plana en i = 0 por "
                           "debajo; con M/P = kY − hr (7 de Dornbusch y otros, 746, p. 235), Y″ = (M/P)/k y el tramo "
                           "creciente es (kY − M/P)/h",
                     notacion="i → r"),
            Ecuacion("Y^*\\big|_{trampa} = \\frac{c_0 - c_1 T + I_0 + G}{1-c_1}", "equilibrio en la trampa",
                     "con r clavada en 0, la LM desaparece del problema: manda la IS sola y el multiplicador vuelve "
                     "a ser el simple del nivel 1.",
                     fuente=Fuente(182, "507", 528, "la IS estará definida por la siguiente",
                                   "Y = C̄ + c(Y − T) + I(r) + G"), numero="(19.8)",
                     relacion="algebra",
                     pasos="de (19.8), Y = C̄ + c(Y − T) + I(r) + G, con I(r) = I0 − br y r = 0",
                     notacion="C̄ → c0; c → c1"),
        ],
        intuicion=("La trampa invierte los veredictos del m11: la política monetaria, "
                   "normalmente potente, se vuelve inocua (el dinero extra se guarda); "
                   "la fiscal, normalmente amortiguada por la expulsión, recupera toda "
                   "su fuerza porque la tasa no sube. Fuera del modelo quedan los otros "
                   "instrumentos que se usaron desde 2008: comprar otros activos y prometer "
                   "tasas bajas (Mankiw, Calibre 1052, pp. 492-493)."),
        equilibrio=("Dos regímenes con frontera endógena: si la solución no restringida "
                    "del IS-LM da r≥0, vale m10; si da r<0, el equilibrio efectivo está "
                    "en el tramo plano (r=0, Y de la IS). Los shocks pueden cruzar la "
                    "frontera — salir de la trampa es un cambio de régimen."),
        limitaciones=[
            "Con precios flexibles la deflación SUBE la tasa real aunque la nominal esté en 0 — con deflación la trampa es peor que en esta versión (m94).",
            "El piso es exactamente 0 por supuesto: guardar efectivo no cuesta nada aquí.",
            "No modela las salidas no convencionales (QE, forward guidance): aquí 'dinero' es un solo activo.",
            "Expectativas ausentes: comprometerse a una expansión futura elevaría la inflación esperada y bajaría la tasa real (Mankiw, Calibre 1052, pp. 492-493).",
        ],
        evolucion=("Cierra el nivel 2 mostrando que las pendientes del IS-LM no son "
                   "tecnicismos: deciden qué política funciona. La versión con precios y "
                   "deflación es m94; el multiplicador nuevo keynesiano en el límite inferior, "
                   "m60; y el episodio aplicado, m95."),
        fuentes=[Fuente(1093, "73", 106, "una política monetaria expansiva no sirve de nada",
                        "con la tasa en cero el dinero extra no mueve nada: la trampa"),
                 Fuente(746, "253", 281, "el público está preparado, a una tasa de interés dada, para",
                        "el tramo horizontal de la LM")],
        graficos=[FuenteGrafica("reproduce", Fuente(1093, "103", 136, "Una política monetaria expansiva ya no influye en la producción",
                                       "la LM con tramo plano y sus desplazamientos"),
                                "Figura 5.11",
                                ejes="producción en abscisas; tipo de interés en ordenadas",
                                como="La IS y la LM con tramo horizontal en r = 0, y la LM desplazada por más "
                                     "dinero.")],
    ),
    escenarios=[
        Escenario("mas_dinero_aun", "duplicar la inyección monetaria (dMP = 200)",
                  {"dMP": 200.0},
                  "la LM verde se corre más a la derecha y el equilibrio no se mueve: Y = 575 y "
                  "r = 0, con o sin el dinero extra.",
                  cadena=["↑↑M/P", "r ya está en 0 (piso)", "el dinero se atesora",
                          "el tramo plano se alarga pero no baja", "ΔY = 0"],
                  fuente=Fuente(746, "253", 281, "En la trampa de la liquidez, la política monetaria es incapaz de afectar la tasa",
                                "más dinero no mueve tasa ni ingreso")),
        Escenario("rescate_fiscal", "el gasto sube de 150 a 200",
                  {"G": 200.0},
                  "Y sube con multiplicador pleno (2.5) hasta Y = 600, donde acaba el tramo plano "
                  "(G = 160); desde ahí reaparece la expulsión (0.71) y Y llega a 629 con r = 1.43.",
                  cadena=["↑G", "IS → derecha SOBRE el tramo plano", "Δr = 0 hasta Y = 600",
                          "sin expulsión", "multiplicador pleno", "salida de la trampa: r > 0"],
                  fuente=Fuente(746, "245", 273, "es igual a αG si h se acerca al infinito",
                                "LM horizontal: el multiplicador fiscal es αG")),
        Escenario("depresion_profunda", "el ánimo inversor se hunde (I0: 80→60)",
                  {"I0": 60.0},
                  "más adentro de la trampa: Y cae de 575 a 525 y la brecha que la política "
                  "monetaria no puede cerrar se agranda.",
                  cadena=["↓I0 (pesimismo)", "IS → izquierda", "más hondo en el tramo plano",
                          "la brecha que el dinero no puede cerrar crece"],
                  fuente=Fuente(182, "526", 547, "no espera inflación, lo que deprime la demanda agregada",
                                "el caso de Japón: demanda deprimida sin poder bajar la tasa")),
    ],
    verificaciones=[
        Verificacion("la calibración base cae en la trampa (r*=0)", _v_en_trampa),
        Verificacion("dinero impotente: +100 de M/P no mueve Y", _v_dinero_impotente),
        Verificacion("multiplicador fiscal pleno dentro de la trampa", _v_fiscal_pleno),
        Verificacion("salida fiscal: con G=200 se abandona la trampa", _v_salida_fiscal),
    ],
    notas="La trampa invierte el m11: monetaria impotente, fiscal a plena potencia.",
)

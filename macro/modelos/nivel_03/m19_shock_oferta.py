"""simuladores/macro/modelos/nivel_03/m19_shock_oferta.py — shock de oferta y estanflación (nivel 3).

El mismo aparato AD-SRAS de m18, pero el shock golpea la OFERTA (costos):
  AD:    Y = A + dA − b·P            (Mendoza Bellido, 75, ec. 9.12; dA: posible respuesta de política)
  SRAS:  P = Pe + ds + λ·(Y − Y*)    (ds: shock de costos — petróleo, clima)
Firma del shock de OFERTA: P sube e Y cae — direcciones OPUESTAS.
Dilema del banco central: acomodar (dA>0, recupera Y pagando más inflación)
o resistir (dA<0, contiene P profundizando la recesión).

Procedencia: Mankiw (1052) y Mendoza Bellido (75); episodios de la OPEP:
Mankiw, p. 428-429; calibración: decisión de diseño didáctica.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _eq(p, ds, dA):
    Y = (p["A"] + dA - p["b"] * (p["Pe"] + ds) + p["b"] * p["lam"] * p["Ystar"]) / (1 + p["b"] * p["lam"])
    P = p["Pe"] + ds + p["lam"] * (Y - p["Ystar"])
    return Y, P


def _curvas(p):
    Y = np.linspace(400, 800, 200)
    ad = (p["A"] + p["dA"] - Y) / p["b"]
    sras0 = p["Pe"] + p["lam"] * (Y - p["Ystar"])
    sras1 = p["Pe"] + p["ds"] + p["lam"] * (Y - p["Ystar"])
    (Y0, P0), (Y1, P1) = _eq(p, 0.0, 0.0), _eq(p, p["ds"], p["dA"])
    return {"lineas": {"AD (con respuesta $dA$)": (Y, ad, config.AZUL2),
                       "SRAS base": (Y, sras0, config.VERDE),
                       "SRAS con shock de costos ($ds$)": (Y, sras1, config.ROJO)},
            "puntos": [(Y0, P0, f"antes $({Y0:,.0f},\\,{P0:.2f})$"),
                       (Y1, P1, f"después $({Y1:,.0f},\\,{P1:.2f})$")],
            "anotacion": (f"$\\Delta Y = {Y1 - Y0:+.1f}$,  $\\Delta P = {P1 - P0:+.2f}$\n"
                          "direcciones opuestas: ESTANFLACIÓN")}


def _resultados(p):
    (Y0, P0), (Y1, P1) = _eq(p, 0.0, 0.0), _eq(p, p["ds"], p["dA"])
    du = -0.4 * (100 * (Y1 - Y0) / Y0)
    return {"Y antes": Y0, "Y después": Y1, "ΔY": Y1 - Y0,
            "P antes": P0, "P después": P1, "ΔP": P1 - P0,
            "Δu vía Okun β=0.4 (pp)": du,
            "brecha final (Y−Y*)": Y1 - p["Ystar"]}


def _ecuaciones_calibradas(p):
    Y, P = _eq(p, p["ds"], p["dA"])
    return [f"$Y = {p['A'] + p['dA']:.0f} - {p['b']:.0f}\\,P$",
            f"$P = {p['Pe'] + p['ds']:.2f} + {p['lam']:.3f}\\,(Y - {p['Ystar']:.0f})$",
            f"$Y = {Y:,.1f}, \\quad P = {P:.2f}, \\quad dA^{{acomodo}} = {p['b']:.0f} \\times {p['ds']:.2f} = {p['b'] * p['ds']:.1f}$",
            f"$\\Delta u = -0.4 \\times 100 \\times ({Y - _eq(p, 0.0, 0.0)[0]:+.1f})/{_eq(p, 0.0, 0.0)[0]:,.1f}"
            f" = {_resultados(p)['Δu vía Okun β=0.4 (pp)']:+.2f}$"]


_P0 = {"A": 700.0, "b": 50.0, "Pe": 2.0, "lam": 0.02, "Ystar": 600.0,
       "ds": 0.5, "dA": 0.0}


def _v_equilibrio():
    Y1, P1 = _eq(_P0, _P0["ds"], _P0["dA"])
    ad = _P0["A"] + _P0["dA"] - _P0["b"] * P1
    sras = _P0["Pe"] + _P0["ds"] + _P0["lam"] * (Y1 - _P0["Ystar"])
    return abs(ad - Y1) < 1e-9 and abs(sras - P1) < 1e-9, "el equilibrio satisface AD y SRAS con shock"


def _v_estanflacion():
    (Y0, P0), (Y1, P1) = _eq(_P0, 0.0, 0.0), _eq(_P0, _P0["ds"], 0.0)
    ok = (Y1 - Y0) < 0 and (P1 - P0) > 0
    return ok, f"ΔY={Y1 - Y0:+.1f} y ΔP={P1 - P0:+.2f}: signos OPUESTOS — la firma que rompió a m13"


def _v_acomodo():
    Y_sin, P_sin = _eq(_P0, _P0["ds"], 0.0)
    Y_con, P_con = _eq(_P0, _P0["ds"], 25.0)
    ok = abs(Y_con - _P0["Ystar"]) < 1e-9 and P_con > P_sin
    return ok, (f"acomodo dA=25: recupera Y=Y* exacto, pero P sube a {P_con:.2f} "
                f"(vs {P_sin:.2f} sin acomodar) — el dilema en números")


def _v_resistencia():
    Y_sin, P_sin = _eq(_P0, _P0["ds"], 0.0)
    Y_res, P_res = _eq(_P0, _P0["ds"], -25.0)
    ok = P_res < P_sin and Y_res < Y_sin
    return ok, (f"resistir dA=−25: contiene P ({P_res:.2f}) al precio de hundir más Y "
                f"({Y_res:,.0f}) — no hay respuesta gratis a un shock de oferta")


MODELO = Modelo(
    id="m19", nivel=3,
    nombre="Shock de oferta (estanflación)",
    xlabel="Producto ($Y$)", ylabel="Nivel de precios ($P$)",
    parametros=[
        Parametro("ds", _P0["ds"], -0.6, 1.2, 0.1, "Shock de costos ds (petróleo, clima)",
                  grupo="choque", unidad="índice",
                  definicion="alza de costos que desplaza la SRAS hacia arriba"),
        Parametro("dA", _P0["dA"], -60, 60, 5, "Respuesta de demanda dA (política)",
                  grupo="política", unidad="u.m.",
                  definicion="respuesta de la demanda agregada al choque"),
        Parametro("lam", _P0["lam"], 0.005, 0.06, 0.005, "Pendiente de la SRAS (λ)",
                  grupo="oferta agregada", unidad="índice por u.m.",
                  definicion="cuánto suben los precios por unidad de producto sobre el potencial; con 0 son fijos"),
        Parametro("b", _P0["b"], 20, 100, 5, "Sensibilidad de la AD a P (b)",
                  grupo="demanda agregada", unidad="u.m. por índice",
                  definicion="cuánto cae la demanda por cada unidad más de nivel de precios"),
        Parametro("A", _P0["A"], 500, 900, 10, "Demanda autónoma A", grupo="demanda agregada", unidad="u.m.",
                  definicion="demanda que no depende del nivel de precios: reúne el gasto autónomo y el dinero"),
        Parametro("Pe", _P0["Pe"], 1.0, 4.0, 0.1, "Precio esperado Pe", grupo="oferta agregada", unidad="índice",
                  definicion="nivel de precios que esperaban los contratos; posición de la SRAS"),
        Parametro("Ystar", _P0["Ystar"], 450, 750, 10, "Producto potencial Y*",
                  grupo="oferta agregada", unidad="u.m.",
                  definicion="producto cuando los precios son los esperados"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Por qué un shock de costos crea inflación Y recesión a la vez — y "
                  "qué puede hacer la política?"),
        contexto=("A comienzos de los setenta la reducción del suministro de la OPEP casi "
                  "duplicó el precio del petróleo y en la mayoría de los países industriales "
                  "subieron a la vez la inflación y el desempleo (Mankiw, 1052, p. 428). La "
                  "Phillips original (m13) no tenía casilla para eso; el aparato AD-AS "
                  "sí: basta que el shock golpee los COSTOS y no el gasto."),
        autores=("Aparato AD-AS de Mankiw (1052, caps. 10 y 14), con la demanda lineal de Mendoza "
                 "Bellido (75, cap. 9) y la figura de Dornbusch, Fischer y Startz (746)."),
        supuestos=[
            "El shock ds encarece producir CUALQUIER nivel de Y (petróleo, insumos, clima, salarios exógenos).",
            "Pe fijo dentro del período: si el shock contamina expectativas, la espiral es peor (m14, m24).",
            "Y* intacto: un shock persistente que destruye capacidad también recorta el potencial (limitación).",
        ],
        ecuaciones=[
            Ecuacion("P = P^e + ds + \\lambda\\,(Y - Y^*)", "SRAS desplazada",
                     "ds sube el precio al que las empresas ofrecen cada Y: la curva entera se traslada hacia arriba "
                     "— no es un movimiento SOBRE la curva.",
                     fuente=Fuente(1052, "563", 564, "sumamos al segundo miembro de la ecuación una perturbación de la oferta",
                                   "P = EP + (1/α)(Y − Ȳ) + v"), numero="s. n.",
                     relacion="literal",
                     notacion="1/α → λ; EP → Pe; v → ds"),
            Ecuacion("Y = A + dA - b\\,P", "demanda agregada",
                     "la misma de m18: dA es la respuesta de la política al choque.",
                     fuente=Fuente(75, "321", 321, "reordenamos la ecuación (9.10) y obtenemos la curva de demanda",
                                   "P = (b1/b)A0 + Ms − [(b1 + kbb0)/(kb)]Y"), numero="(9.12)",
                     relacion="algebra",
                     pasos="(9.12) despejada para Y: Y = [kb/(b1 + kbb0)]·[(b1/b)A0 + Ms − P]; con b = kb/(b1 + "
                           "kbb0) y A = b·[(b1/b)A0 + Ms]; dA es el cambio de A que trae un cambio de A0 o de Ms",
                     notacion="kb/(b1 + kbb0) de la obra → b"),
            Ecuacion("\\Delta Y = \\frac{-b\\,ds}{1+b\\lambda} < 0, \\quad \\Delta P = \\frac{ds}{1+b\\lambda} > 0",
                     "estanflación",
                     "el mismo shock reparte signos opuestos: la demanda, al encarecerse todo, compra menos producto "
                     "— inflación con recesión.",
                     fuente=Fuente(1052, "563", 564, "sumamos al segundo miembro de la ecuación una perturbación de la oferta",
                                   "P = EP + (1/α)(Y − Ȳ) + v"), numero="s. n.",
                     relacion="algebra",
                     pasos="se sustituye la oferta con v en la demanda (9.12 de Mendoza Bellido, 75, p. 321, Y = A − "
                           "bP) y se toma la diferencia: (1 + bλ)ΔY = −b ds y ΔP = ds + λΔY",
                     notacion="1/α → λ; v → ds"),
            Ecuacion("\\Delta u = -0.4\\,\\frac{\\Delta Y}{Y}", "ley de Okun",
                     "el cambio del producto se lee como desempleo: por cada punto que cae Y, el desempleo sube 0.4 "
                     "puntos.",
                     fuente=Fuente(1093, "230", 263, "Un crecimiento de la producción mayor de lo normal provoca una disminución de la",
                                   "ut − ut−1 = −β(gyt − ḡy); β = 0,4 en Estados Unidos"), numero="[10.3]",
                     relacion="algebra",
                     pasos="de [10.3] con ḡy = 0 (el modelo no tiene tendencia), gy = ΔY/Y y β = 0,4",
                     notacion="en puntos porcentuales"),
            Ecuacion("dA^{acomodo} = b\\,ds", "acomodo exacto",
                     "la expansión de demanda que devuelve Y a su nivel anterior (Y*, en la base): funciona, pero "
                     "convalida TODO el shock en precios (ΔP = ds).",
                     fuente=Fuente(75, "321", 321, "reordenamos la ecuación (9.10) y obtenemos la curva de demanda",
                                   "P = (b1/b)A0 + Ms − [(b1 + kbb0)/(kb)]Y"), numero="(9.12)",
                     relacion="algebra",
                     pasos="de Y = A + dA − bP (9.12) y P = Pe + ds en Y = Y*: dA = b ds deja Y en su nivel anterior "
                           "y ΔP = ds",
                     notacion="kb/(b1 + kbb0) de la obra → b"),
        ],
        intuicion=("Con shocks de demanda la política no enfrenta dilema (m18); con "
                   "shocks de oferta elige entre dos males: acomodar (recuperar "
                   "producto convalidando inflación) o resistir (defender precios "
                   "profundizando la recesión). En 1980-1982 la Reserva Federal resistió, "
                   "y el precio fue una recesión más honda. No hay tercera opción dentro de "
                   "este aparato — solo mejores anclas de expectativas (m40-m41)."),
        equilibrio=("Intersección AD-SRAS'. La estática comparativa respecto de ds y dA "
                    "contiene todo el menú de política; el caso dA=b·ds (acomodo "
                    "exacto) es verificable numéricamente."),
        limitaciones=[
            "Pe fijo esconde lo peor: si las expectativas siguen a los precios, eso convierte un shock transitorio en inflación persistente (m14; el ajuste completo es m24-m25).",
            "Shock permanente ≠ transitorio: si ds recorta Y* (energía estructuralmente más cara), acomodar persigue un potencial que ya no existe.",
            "Sin sector externo: la inflación importada y el shock climático del Perú se ven en m113 y m114.",
        ],
        evolucion=("Completa la pareja de firmas: demanda = mismo signo (m18), oferta = "
                   "signos opuestos. El nivel 4 monta ambos en el AD-AS completo con "
                   "ajuste de expectativas (m23-m25), y el nivel 6 pregunta cómo "
                   "DEBERÍA responder el banco central (m38-m41)."),
        variables=[
            ("Y, P", "producto y nivel de precios — endógenas"),
            ("ds", "choque de costos — exógena"),
            ("dA", "respuesta de política — exógena"),
            ("b, λ", "pendientes de la AD y la SRAS — parámetros"),
        ],
        derivacion=[
            "P = P^e + ds + \\lambda(Y - Y^*)",
            "Y = \\frac{A + dA - b\\,(P^e + ds) + b\\lambda\\,Y^*}{1 + b\\lambda}",
            "\\Delta Y = \\frac{dA - b\\,ds}{1+b\\lambda}, \\quad \\Delta P = ds + \\lambda\\,\\Delta Y",
            "\\Delta Y = 0 \\;\\Rightarrow\\; dA = b\\,ds",
        ],
        fuentes=[Fuente(1052, "426", 427, "el nivel de precios sube y la cantidad de producción disminuye por debajo de la",
                        "la firma del choque de oferta: estanflación"),
                 Fuente(1052, "428", 429, "se dice que el banco central acomoda la perturbación de la oferta",
                        "el acomodo y su costo en precios")],
        graficos=[FuenteGrafica("reproduce", Fuente(746, "138", 166, "TRASTORNO ADVERSO DE LA OFERTA POR UN AUMENTO DEL PRECIO DEL PETRÓLEO",
                                       "OA, OA′, DA y DA′"),
                                "FIGURA 6-10",
                                ejes="producción en abscisas; nivel de precios en ordenadas",
                                como="OA y OA′ con la DA; en la obra la DA′ es la respuesta que acomoda, aquí dA.")],
    ),
    escenarios=[
        Escenario("opep_1973", "un shock de costos mayor, ds = +0.8, sin respuesta de política",
                  {"ds": 0.8, "dA": 0.0},
                  "producto cae 20, precios suben 0.40, desempleo sube 1.3 pp (Okun): la "
                  "tripleta de la estanflación que la Phillips original no admite.",
                  cadena=["↑ds (costos)", "SRAS → arriba", "sobre la AD: ↑P con ↓Y",
                          "Okun: ↑u", "estanflación"],
                  fuente=Fuente(1052, "428", 429, "Esta subida de los precios del petróleo provocó una estanflación en la mayoría",
                                "1973-1975: más inflación y más paro")),
        Escenario("acomodo_monetario", "el banco central expande demanda (dA = +25)",
                  {"ds": 0.5, "dA": 25.0},
                  "Y vuelve exactamente a Y*... y el alza de precios se duplica (0.25 → 0.50): "
                  "acomodar convalida el shock.",
                  cadena=["shock ds + ↑dA", "AD → derecha", "Y vuelve a Y*",
                          "P sube el DOBLE (0.50)", "shock convalidado en precios"],
                  fuente=Fuente(1052, "428", 429, "se dice que el banco central acomoda la perturbación de la oferta",
                                "Y se sostiene y P queda más alto")),
        Escenario("resistencia", "contracción para defender precios (dA = −25)",
                  {"ds": 0.5, "dA": -25.0},
                  "P vuelve a 2.00 a costa de una recesión doble (ΔY = −25 en vez de −12.5).",
                  cadena=["shock ds + ↓dA", "AD → izquierda", "P contenido",
                          "recesión doble: el precio de resistir"],
                  fuente=Fuente(746, "137", 165, "una política monetaria rígida para combatir la inflación",
                                "la respuesta de 1980-1982: una recesión más honda")),
        Escenario("shock_favorable", "abaratamiento de costos ds = −0.3 (como el petróleo en 1986)",
                  {"ds": -0.3, "dA": 0.0},
                  "el espejo virtuoso: más producto (+7.5) CON precios más bajos (−0.15).",
                  cadena=["↓ds", "SRAS → abajo", "↑Y con ↓P",
                          "desempleo a la baja (Okun)"],
                  fuente=Fuente(1052, "426", 427, "reduce los costes y los precios",
                                "una perturbación favorable de la oferta")),
    ],
    verificaciones=[
        Verificacion("equilibrio satisface AD y SRAS con shock", _v_equilibrio),
        Verificacion("firma de oferta: ΔY<0 con ΔP>0", _v_estanflacion),
        Verificacion("acomodo exacto: Y=Y* pero P convalida el shock", _v_acomodo),
        Verificacion("resistir: menos inflación, más recesión", _v_resistencia),
    ],
    notas="El dilema que no existe con shocks de demanda: acomodar o resistir, nunca gratis.",
)

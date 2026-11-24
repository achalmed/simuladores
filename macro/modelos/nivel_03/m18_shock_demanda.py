"""simuladores/macro/modelos/nivel_03/m18_shock_demanda.py — shock de demanda agregada en AD-SRAS (nivel 3).

Versión lineal del aparato precio-producto (Mendoza Bellido, 75, cap. 9), como ANTICIPO del nivel 4:
  AD:    Y = A + dA − b·P          (ec. 9.12 despejada; la derivación desde IS-LM llega en m20)
  SRAS:  P = Pe + λ·(Y − Y*)       (ec. 9.17)
Equilibrio:  Y_eq = [A + dA − b·Pe + b·λ·Y*] / (1 + b·λ)
Firma del shock de DEMANDA: P e Y se mueven en la MISMA dirección.
Empleo: lectura vía Okun (m15), Δu ≈ −β_okun · %ΔY.

Calibración didáctica.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _eq(p, dA):
    Y = (p["A"] + dA - p["b"] * p["Pe"] + p["b"] * p["lam"] * p["Ystar"]) / (1 + p["b"] * p["lam"])
    P = p["Pe"] + p["lam"] * (Y - p["Ystar"])
    return Y, P


def _curvas(p):
    Y = np.linspace(400, 800, 200)
    ad0 = (p["A"] - Y) / p["b"]
    ad1 = (p["A"] + p["dA"] - Y) / p["b"]
    sras = p["Pe"] + p["lam"] * (Y - p["Ystar"])
    (Y0, P0), (Y1, P1) = _eq(p, 0.0), _eq(p, p["dA"])
    return {"lineas": {"AD base": (Y, ad0, config.AZUL2),
                       "AD con shock ($dA$)": (Y, ad1, config.ROJO),
                       "SRAS": (Y, sras, config.VERDE)},
            "puntos": [(Y0, P0, f"antes $({Y0:,.0f},\\,{P0:.2f})$"),
                       (Y1, P1, f"después $({Y1:,.0f},\\,{P1:.2f})$")],
            "anotacion": (f"$\\Delta Y = {Y1 - Y0:+.1f}$,  $\\Delta P = {P1 - P0:+.2f}$\n"
                          "misma dirección: firma del shock de DEMANDA")}


def _resultados(p):
    (Y0, P0), (Y1, P1) = _eq(p, 0.0), _eq(p, p["dA"])
    du = -0.4 * (100 * (Y1 - Y0) / Y0)          # lectura Okun didáctica (β=0.4)
    return {"Y antes": Y0, "Y después": Y1, "ΔY": Y1 - Y0,
            "P antes": P0, "P después": P1, "ΔP": P1 - P0,
            "reparto del shock hacia Y (%)": 100 * (Y1 - Y0) / p["dA"] if p["dA"] else 0.0,
            "Δu vía Okun β=0.4 (pp)": du}


def _ecuaciones_calibradas(p):
    Y, P = _eq(p, p["dA"])
    return [f"$Y = {p['A'] + p['dA']:.0f} - {p['b']:.0f}\\,P$",
            f"$P = {p['Pe']:.2f} + {p['lam']:.3f}\\,(Y - {p['Ystar']:.0f})$",
            f"$Y = {Y:,.1f}, \\quad P = {P:.2f}$",
            f"$\\Delta u = -0.4 \\times 100 \\times ({Y - _eq(p, 0.0)[0]:+.1f})/{_eq(p, 0.0)[0]:,.1f}"
            f" = {_resultados(p)['Δu vía Okun β=0.4 (pp)']:+.2f}$"]


_P0 = {"A": 700.0, "b": 50.0, "Pe": 2.0, "lam": 0.02, "Ystar": 600.0, "dA": 60.0}


def _v_equilibrio():
    Y1, P1 = _eq(_P0, _P0["dA"])
    ad = _P0["A"] + _P0["dA"] - _P0["b"] * P1
    sras = _P0["Pe"] + _P0["lam"] * (Y1 - _P0["Ystar"])
    return abs(ad - Y1) < 1e-9 and abs(sras - P1) < 1e-9, "el equilibrio satisface AD y SRAS a la vez"


def _v_misma_direccion():
    (Y0, P0), (Y1, P1) = _eq(_P0, 0.0), _eq(_P0, _P0["dA"])
    ok = (Y1 - Y0) > 0 and (P1 - P0) > 0
    return ok, f"ΔY={Y1 - Y0:+.1f} y ΔP={P1 - P0:+.2f}: mismo signo (a diferencia de m19)"


def _v_sras_plana():
    p = dict(_P0, lam=0.0)
    (Y0, _), (Y1, _) = _eq(p, 0.0), _eq(p, p["dA"])
    return abs((Y1 - Y0) - p["dA"]) < 1e-9, ("con SRAS plana (λ=0) TODO el shock va a cantidades: "
                                             "ΔY = dA exacto — el mundo keynesiano del nivel 1")


def _v_reparto():
    p = dict(_P0, lam=0.05)
    base = _resultados(_P0)["reparto del shock hacia Y (%)"]
    duro = _resultados(p)["reparto del shock hacia Y (%)"]
    return duro < base, (f"con oferta más rígida (λ↑) el reparto hacia Y cae "
                         f"({base:.0f}% → {duro:.0f}%): más precio, menos producto")


MODELO = Modelo(
    id="m18", nivel=3,
    nombre="Shock de demanda agregada",
    xlabel="Producto ($Y$)", ylabel="Nivel de precios ($P$)",
    parametros=[
        Parametro("dA", _P0["dA"], -120, 120, 10, "Shock de demanda dA", grupo="choque", unidad="u.m.",
                  definicion="cambio de la demanda a precios dados; desplaza la AD"),
        Parametro("lam", _P0["lam"], 0.0, 0.06, 0.005, "Pendiente de la SRAS (λ)",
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
        pregunta="¿Cómo se reparte un shock de gasto entre más producto y más precios?",
        contexto=("El nivel 2 mantuvo los precios congelados; el nivel 3 los despierta. "
                  "Este modelo introduce el plano (Y, P) con el que la síntesis "
                  "neoclásica junta a Keynes con los clásicos: una demanda "
                  "agregada decreciente en P y una oferta de corto plazo creciente. Un "
                  "shock de demanda — gasto o dinero — desplaza la "
                  "AD y se reparte entre producto y precios según la pendiente de la "
                  "oferta."),
        autores=("Aparato AD-AS de la síntesis neoclásica, en la versión lineal de Mendoza "
                 "Bellido (75, cap. 9) y la de Mankiw (1052, cap. 14)."),
        supuestos=[
            "AD lineal, con la oferta real de dinero aproximada por Ms − P (9.7 de Mendoza Bellido); m20 usa M/P.",
            "SRAS lineal con Pe fijo: los contratos se firmaron esperando Pe y no se renegocian dentro del período.",
            "Y* dado (lo explica el nivel 5); sin dinámica de expectativas (llega en m25).",
        ],
        ecuaciones=[
            Ecuacion("Y = A + dA - b\\,P", "demanda agregada",
                     "todo lo que mueve el gasto a precios dados vive en A (gasto autónomo y dinero); b resume por "
                     "qué precios altos deprimen la demanda: menos saldos reales, más tasa de interés.",
                     fuente=Fuente(75, "321", 321, "reordenamos la ecuación (9.10) y obtenemos la curva de demanda",
                                   "P = (b1/b)A0 + Ms − [(b1 + kbb0)/(kb)]Y"), numero="(9.12)",
                     relacion="algebra",
                     pasos="(9.12) despejada para Y: Y = [kb/(b1 + kbb0)]·[(b1/b)A0 + Ms − P]; con b = kb/(b1 + "
                           "kbb0) y A = b·[(b1/b)A0 + Ms]; dA es el cambio de A que trae un cambio de A0 o de Ms",
                     notacion="kb/(b1 + kbb0) de la obra → b"),
            Ecuacion("P = P^e + \\lambda\\,(Y - Y^*)", "oferta de corto plazo",
                     "producir sobre el potencial tensiona costos y precios; λ dice cuánto responden los precios: "
                     "λ=0 es el mundo keynesiano de precios fijos, λ→∞ el clásico de pleno empleo.",
                     fuente=Fuente(75, "325", 325, "semejante a la que se presenta en los libros de texto de Macroeconomía",
                                   "P = Pe + λ(Y − Ȳ)"), numero="(9.17)",
                     relacion="literal",
                     notacion="Ȳ → Y*"),
            Ecuacion("\\Delta Y = \\frac{dA}{1+b\\lambda}, \\quad \\Delta P = \\frac{\\lambda\\,dA}{1+b\\lambda}",
                     "reparto del shock",
                     "el mismo dA se divide: una oferta más inelástica (λ alto) → más inflación y menos producto. El "
                     "multiplicador del nivel 1 era el caso λ=0.",
                     fuente=Fuente(75, "328", 328, "Donde los multiplicadores fiscales y monetarios sobre el producto y sobre los precios vienen dados",
                                   "(9.20) y (9.21)"), numero="(9.20)",
                     relacion="algebra",
                     pasos="se sustituye (9.17) en (9.12) y se toma la diferencia con Pe e Ȳ fijos: (1 + bλ)ΔY = dA "
                           "y ΔP = λΔY; es el multiplicador de (9.20)",
                     notacion="kb/(b1 + kbb0) de la obra → b"),
            Ecuacion("\\Delta u = -0.4\\,\\frac{\\Delta Y}{Y}", "ley de Okun",
                     "el cambio del producto se lee como desempleo: por cada punto que sube Y, el desempleo baja "
                     "0.4 puntos.",
                     fuente=Fuente(1093, "230", 263, "Un crecimiento de la producción mayor de lo normal provoca una disminución de la",
                                   "ut − ut−1 = −β(gyt − ḡy); β = 0,4 en Estados Unidos"), numero="[10.3]",
                     relacion="algebra",
                     pasos="de [10.3] con ḡy = 0 (el modelo no tiene tendencia), gy = ΔY/Y y β = 0,4",
                     notacion="en puntos porcentuales"),
        ],
        intuicion=("La firma del shock de demanda es su SIMETRÍA: producto y precios "
                   "suben (o caen) juntos. Por eso estabilizar demanda no plantea "
                   "dilema: enfriar una economía sobrecalentada baja la inflación Y la "
                   "brecha a la vez. El dilema de política nace con los shocks de "
                   "oferta (m19), que rompen esa simetría."),
        equilibrio=("Intersección AD-SRAS, única y estable con pendientes estándar. La "
                    "estática comparativa respecto de dA es todo el contenido: el "
                    "denominador 1+bλ es el 'impuesto' que los precios cobran al "
                    "multiplicador."),
        limitaciones=[
            "A y b resumen los coeficientes del IS-LM lineal, b = kb/(b1 + kbb0) en la obra (m20 los deja a la vista).",
            "Pe fijo: tras el shock las expectativas se ajustarían y la SRAS se desplazaría (el ajuste al largo plazo es m25).",
            "Lectura de empleo vía Okun con el β = 0.4 de Estados Unidos: en otros países y épocas es otro (m15).",
        ],
        evolucion=("Es el prólogo del nivel 4: m20-m23 derivan AD y las dos ofertas con "
                   "fundamento, m24 usa este mismo plano para la estanflación y m25 "
                   "añade el ajuste de expectativas que aquí falta. La regla de política "
                   "frente al shock es m38/m56."),
        variables=[
            ("Y, P", "producto y nivel de precios — endógenas"),
            ("dA", "choque de demanda — exógena"),
            ("A, Pe, Y*", "posición de la AD y de la SRAS — exógenas"),
            ("b, λ", "pendientes — parámetros"),
        ],
        derivacion=[
            "Y = A + dA - b\\,[P^e + \\lambda(Y - Y^*)]",
            "(1 + b\\lambda)\\,Y = A + dA - b\\,P^e + b\\lambda\\,Y^*",
            "Y = \\frac{A + dA - b\\,P^e + b\\lambda\\,Y^*}{1 + b\\lambda}",
            "\\Delta Y = \\frac{dA}{1+b\\lambda}, \\quad \\Delta P = \\lambda\\,\\Delta Y",
        ],
        fuentes=[Fuente(1052, "552", 553, "Ese destino final es una ecuación de oferta agregada a corto plazo de la forma",
                        "la SRAS Y = Ȳ + α(P − EP), aquí despejada en P con λ = 1/α"),
                 Fuente(1052, "561", 562, "Los desplazamientos de la demanda agregada provocan fluctuaciones a corto plazo",
                        "un choque de demanda mueve Y y P en la misma dirección")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "561", 562, "la producción aumenta temporalmente por encima",
                                       "del punto A al B"),
                                "Figura 14.2",
                                ejes="renta Y en abscisas; nivel de precios P en ordenadas",
                                como="DA1, DA2 y OA1 con los puntos A y B; sin el ajuste de largo plazo a C (ese "
                                     "es m25).")],
    ),
    escenarios=[
        Escenario("estimulo", "impulso de demanda mayor, dA = +90",
                  {"dA": 90.0},
                  "con λ=0.02 solo el 50% del impulso se hace producto (ΔY = 45); el alza de "
                  "precios (+0.90) ahoga el resto: ya no es el multiplicador del nivel 1.",
                  cadena=["↑dA", "AD → derecha", "sobre la SRAS: ↑Y y ↑P juntos",
                          "reparto según 1/(1+bλ)"],
                  fuente=Fuente(1052, "560", 561, "El aumento de la demanda agregada eleva el nivel efectivo de precios",
                                "suben precios y producción a corto plazo")),
        Escenario("colapso_demanda", "desplome dA = −80",
                  {"dA": -80.0},
                  "Y cae 40 y P baja de 2.00 a 1.20: recesión CON precios a la baja, la firma "
                  "de demanda en reversa.",
                  cadena=["↓dA", "AD → izquierda", "↓Y y ↓P juntos",
                          "recesión con precios a la baja"],
                  fuente=Fuente(1052, "562", 563, "cuando contraen la demanda agregada",
                                "baja la demanda: más paro y menos inflación")),
        Escenario("oferta_rigida", "el mismo estímulo con λ = 0.05",
                  {"lam": 0.05},
                  "con una oferta más empinada el estímulo rinde 29% en "
                  "producto y el resto se evapora en precios (+0.86).",
                  cadena=["↑λ", "SRAS más empinada",
                          "el mismo dA rinde menos Y", "y más P: el peaje sube"],
                  fuente=Fuente(1052, "559", 560, "Los países de inflación elevada tienen unas curvas de oferta agregada a corto plazo inclinadas",
                                "con la oferta inclinada, más precios y menos producto")),
    ],
    verificaciones=[
        Verificacion("equilibrio satisface AD y SRAS", _v_equilibrio),
        Verificacion("firma de demanda: ΔY y ΔP mismo signo", _v_misma_direccion),
        Verificacion("λ=0 → multiplicador pleno (ΔY=dA)", _v_sras_plana),
        Verificacion("más λ → menos producto, más precios", _v_reparto),
    ],
    notas="Firma de demanda: P e Y juntos. m19 rompe la simetría y crea el dilema de política.",
)

"""simuladores/micro/modelos/nivel_09/u53_costo_beneficio.py — análisis costo-beneficio de un proyecto público (sección IX).

Un proyecto con inversión en el año 0 y beneficios y costos anuales constantes durante n años, valorado desde la sociedad:
  VANE = Σ_t S_t/(1 + r)^t          valor actual neto económico, con la tasa social de descuento r
  TIRE: la tasa que anula el VANE;  B/C = VA(beneficios)/VA(costos)
  valor de conmutación: cuánto puede cambiar una variable antes de que el VANE sea cero
La inversión entra a precios sombra (precio de mercado por su factor de conversión) y los beneficios suman la disposición
a pagar y las externalidades. El cálculo financiero del valor actual es el de x14; aquí importan la tasa social, los
precios sombra y la sensibilidad, que es lo que distingue la evaluación social.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _flujos(p):
    """(beneficios, costos) año a año, de 0 a n, a precios sombra."""
    n = int(round(p["n"]))
    ben, cos = np.zeros(n + 1), np.zeros(n + 1)
    cos[0] = p["fc"] * p["I"]
    ben[1:], cos[1:] = p["B"] + p["E"], p["C"]
    return ben, cos


def _va(flujo, r):
    return float(np.sum(flujo / (1 + r) ** np.arange(len(flujo))))


def _vane(p, r=None):
    ben, cos = _flujos(p)
    return _va(ben - cos, p["tsd"] / 100 if r is None else r)


def _tire(p):
    """La tasa que anula el VANE, por bisección; existe y es única porque el flujo neto cambia de signo una sola vez."""
    a, b = -0.9, 10.0
    for _ in range(200):
        m = (a + b) / 2
        a, b = (m, b) if _vane(p, m) > 0 else (a, m)
    return (a + b) / 2


def _resultados(p):
    ben, cos = _flujos(p)
    r = p["tsd"] / 100
    vab, vac, van = _va(ben, r), _va(cos, r), _vane(p)
    base = van if abs(van) > 1e-6 else 1e-6               # un VANE nulo hace infinita la variación relativa: se acota
    return {"VAN económico": van, "TIR económica (%)": 100 * _tire(p), "relación beneficio-costo": vab / vac,
            "valor actual de los beneficios": vab, "valor actual de los costos": vac,
            "sobrecosto de inversión que anula el VAN (%)": float(100 * van / cos[0]),
            "caída de beneficios que anula el VAN (%)": 100 * van / vab,
            "variación del VAN por 1 % más de beneficios (%)": vab / base,
            "variación del VAN por 1 % más de inversión (%)": float(-cos[0] / base)}


def _curvas(p):
    res = _resultados(p)
    tire = res["TIR económica (%)"]
    tope = float(min(60.0, max(20.0, 1.25 * tire)))
    x = np.linspace(0, tope, 160)
    y = np.array([_vane(p, v / 100) for v in x])
    puntos = [(p["tsd"], res["VAN económico"], "TSD")]
    if tire <= tope:
        puntos.append((tire, 0.0, "TIRE"))
    return {"lineas": {"VAN económico": (x, y, config.AZUL2), "VAN = 0": (np.array([0.0, tope]), np.zeros(2), config.GRIS)},
            "puntos": puntos,
            "anotacion": (f"VANE $= {res['VAN económico']:.1f}$ con $r = {p['tsd']:.1f}\\%$;  TIRE $= {tire:.1f}\\%$\n"
                          f"B/C $= {res['relación beneficio-costo']:.2f}$\n"
                          f"el VANE se anula con {res['sobrecosto de inversión que anula el VAN (%)']:.0f} % más de inversión "
                          f"o {res['caída de beneficios que anula el VAN (%)']:.0f} % menos de beneficios")}


def _ecuaciones_calibradas(p):
    res = _resultados(p)
    n, neto = int(round(p["n"])), p["B"] + p["E"] - p["C"]
    return [f"inversión a precios sombra: ${p['fc']:.2f} \\cdot {p['I']:.0f} = {p['fc'] * p['I']:.1f}$",
            f"$VANE = -{p['fc'] * p['I']:.1f} + \\sum_{{t=1}}^{{{n}}} \\frac{{{neto:.1f}}}{{(1 + {p['tsd'] / 100:.3f})^t}} = {res['VAN económico']:.1f}$",
            f"$B/C = {res['valor actual de los beneficios']:.1f} / {res['valor actual de los costos']:.1f} = {res['relación beneficio-costo']:.2f}$",
            f"TIRE $= {res['TIR económica (%)']:.2f}\\%$"]


_P0 = {"I": 100.0, "fc": 0.97, "B": 10.0, "E": 2.0, "C": 3.0, "tsd": 5.0, "n": 30.0}


def _azar(rng):
    return {"I": rng.uniform(50, 200), "fc": rng.uniform(0.6, 1.2), "B": rng.uniform(4, 30), "E": rng.uniform(0, 10),
            "C": rng.uniform(0, 3.5), "tsd": rng.uniform(1, 15), "n": float(rng.integers(10, 51))}


def _v_anualidad():
    """La suma año a año frente a la fórmula cerrada de la anualidad: −I' + (B + E − C)·[1 − (1 + r)^(−n)]/r."""
    rng, peor = np.random.default_rng(53), 0.0
    for _ in range(200):
        p = _azar(rng)
        r, n = p["tsd"] / 100, int(p["n"])
        cerrada = -p["fc"] * p["I"] + (p["B"] + p["E"] - p["C"]) * (1 - (1 + r) ** -n) / r
        peor = max(peor, abs(MODELO.calcular(**p)["VAN económico"] - cerrada))
    return peor < 1e-9, f"error máximo {peor:.1e} en 200 proyectos"


def _v_tire():
    """La TIRE anula el VANE, y el VANE es positivo exactamente cuando la TIRE supera a la tasa social (y B/C a 1)."""
    rng, peor, coincide = np.random.default_rng(54), 0.0, True
    for _ in range(200):
        p = _azar(rng)
        r = MODELO.calcular(**p)
        peor = max(peor, abs(_vane(p, r["TIR económica (%)"] / 100)))
        positivo = r["VAN económico"] > 0
        coincide = coincide and positivo == (r["TIR económica (%)"] > p["tsd"]) == (r["relación beneficio-costo"] > 1)
    return peor < 1e-7 and coincide, f"VANE en la TIRE: {peor:.1e} como máximo; las tres reglas deciden igual en los 200 proyectos"


def _v_conmutacion():
    """Recalculado con la variable en su valor de conmutación, el VANE es cero."""
    rng, peor = np.random.default_rng(55), 0.0
    for _ in range(200):
        p = _azar(rng)
        r = MODELO.calcular(**p)
        si, sb = r["sobrecosto de inversión que anula el VAN (%)"] / 100, r["caída de beneficios que anula el VAN (%)"] / 100
        con_i = _vane(dict(p, I=p["I"] * (1 + si)))
        con_b = _vane(dict(p, B=p["B"] * (1 - sb), E=p["E"] * (1 - sb)))
        peor = max(peor, abs(con_i), abs(con_b))
    return peor < 1e-9, f"VANE en los dos valores de conmutación: {peor:.1e} como máximo"


def _v_criticidad():
    """La variación del VANE por 1 % de cada variable, medida moviendo la variable y recalculando."""
    p = dict(_P0)
    r = MODELO.calcular()
    van = r["VAN económico"]
    por_b = 100 * (_vane(dict(p, B=p["B"] * 1.01, E=p["E"] * 1.01)) - van) / van
    por_i = 100 * (_vane(dict(p, I=p["I"] * 1.01)) - van) / van
    e = max(abs(por_b - r["variación del VAN por 1 % más de beneficios (%)"]),
            abs(por_i - r["variación del VAN por 1 % más de inversión (%)"]))
    return e < 1e-9, (f"1 % más de beneficios: {por_b:+.2f} %; 1 % más de inversión: {por_i:+.2f} %; las dos variables son "
                      "críticas con el criterio de la guía (más de 1 %)")


def _v_tasa():
    """Con costos al inicio y beneficios después, el VANE cae al subir la tasa social, en todo el rango."""
    rng, ok = np.random.default_rng(56), True
    for _ in range(100):
        p = _azar(rng)
        v = [_vane(p, t / 100) for t in np.linspace(1, 15, 29)]
        ok = ok and all(a > b for a, b in zip(v, v[1:]))
    return ok, "decreciente en la tasa en 100 proyectos: la tasa social decide cuánto pesan los beneficios lejanos"


_CE, _MEF = 11044, 11308

MODELO = Modelo(
    id="u53", nivel=9, nombre="Análisis costo-beneficio: VAN económico, tasa social de descuento y sensibilidad",
    xlabel="Tasa de descuento (%)", ylabel="VAN económico",
    parametros=[
        Parametro("I", _P0["I"], 50, 200, 1, "Inversión a precios de mercado", grupo="costos", unidad="millones",
                  definicion="costo de inversión del proyecto en el año 0, a precios de mercado"),
        Parametro("fc", _P0["fc"], 0.6, 1.2, 0.01, "Factor de conversión de la inversión", grupo="costos", unidad="factor",
                  definicion="lleva la inversión de precios de mercado a precios sombra; menor que 1 si el mercado sobrevalora los insumos"),
        Parametro("C", _P0["C"], 0, 3.5, 0.1, "Costo anual de operación", grupo="costos", unidad="millones al año",
                  definicion="costo de operar y mantener el proyecto cada año, a precios sombra"),
        Parametro("B", _P0["B"], 4, 30, 0.5, "Beneficio anual (disposición a pagar)", grupo="beneficios", unidad="millones al año",
                  definicion="lo que los usuarios están dispuestos a pagar cada año por el servicio"),
        Parametro("E", _P0["E"], 0, 10, 0.5, "Externalidades positivas anuales", grupo="beneficios", unidad="millones al año",
                  definicion="beneficios para terceros que no pasan por el mercado: menos ruido, menos contaminación"),
        Parametro("tsd", _P0["tsd"], 1, 15, 0.5, "Tasa social de descuento", grupo="descuento", unidad="% anual",
                  definicion="cuánto vale para la sociedad un beneficio futuro frente a uno presente"),
        Parametro("n", _P0["n"], 10, 50, 1, "Horizonte de evaluación", grupo="descuento", unidad="años",
                  definicion="años de operación que se cuentan en la evaluación"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Conviene a la sociedad un proyecto que cuesta hoy y rinde durante décadas, y qué tan firme es esa conclusión?",
        contexto="El análisis costo-beneficio nació en la ingeniería pública (Dupuit, 1844) y se volvió norma con las obras "
                 "hidráulicas de Estados Unidos en los años treinta. Little y Mirrlees y la ONUDI le dieron en los setenta los "
                 "precios sombra. Hoy lo exigen los sistemas de inversión pública, como Invierte.pe, y los fondos europeos.",
        autores="Dupuit (1844); Little y Mirrlees (1974); Comisión Europea (guía de 2014); MEF (parámetros de evaluación social).",
        supuestos=["Los beneficios y los costos se pueden valorar en dinero, incluidas las externalidades.",
                   "Flujos anuales constantes y toda la inversión en el año 0: es un proyecto estilizado.",
                   "Una sola tasa social de descuento, constante en el tiempo.",
                   "Los impuestos y subsidios son transferencias: no cuentan como costo ni como beneficio social."],
        variables=[("VANE, TIRE, B/C, valores de conmutación", "indicadores de rentabilidad social y de riesgo — endógenos"),
                   ("I, fc, B, E, C, r, n", "inversión, factor de conversión, beneficios, externalidades, costos, tasa y horizonte — exógenos")],
        ecuaciones=[
            Ecuacion(r"VAN = \sum_{t=0}^{n} \frac{S_t}{(1+i)^t}", "valor actual neto",
                     "cada saldo anual se divide entre lo que habría crecido un sol puesto a la tasa de descuento",
                     Fuente(_CE, "48", 50, "are deducted from the discounted value of the expected revenues"), "s. n.",
                     relacion="literal", notacion="la obra la da para el análisis financiero (FNPV); en el económico, i es la tasa social"),
            Ecuacion(r"VANE(TIRE) = 0", "tasa interna de retorno económica",
                     "la tasa de descuento a la que el proyecto ni gana ni pierde",
                     Fuente(_CE, "65", 67, "the rate that produces a zero value for the ENPV"), "s. n.", relacion="algebra",
                     pasos="la definición de la obra escrita como ecuación", notacion="ENPV → VANE; ERR → TIRE"),
            Ecuacion(r"B/C = \frac{VA(B)}{VA(C)}", "relación beneficio-costo",
                     "beneficios descontados por cada sol de costo descontado",
                     Fuente(_CE, "335", 337, "is the present value of project benefits divided by the present value of project costs"),
                     "s. n.", relacion="algebra", pasos="la definición de la obra escrita como cociente"),
            Ecuacion(r"VANE(v^*) = 0", "valor de conmutación",
                     "el valor de una variable que vuelve indiferente el proyecto",
                     Fuente(_CE, "68", 70, "would have to take in order for the NPV of the project to become zero"), "s. n.",
                     relacion="algebra", pasos="la definición de la obra escrita como ecuación; v es la variable analizada"),
        ],
        derivacion=[r"VANE = -f_c\,I + \sum_{t=1}^{n} \frac{B + E - C}{(1+r)^t}",
                    r"\sum_{t=1}^{n} \frac{1}{(1+r)^t} = \frac{1 - (1+r)^{-n}}{r}",
                    r"VANE = VA(B) - VA(C), \quad VA(C) = f_c\,I + VA(C_{op})",
                    r"VANE((1 + \sigma)\,I) = 0 \;\Rightarrow\; \sigma = \frac{VANE}{f_c\,I}",
                    r"VANE((1 - \beta)\,B) = 0 \;\Rightarrow\; \beta = \frac{VANE}{VA(B)}"],
        intuicion="La inversión se paga hoy y entera; los beneficios llegan después y descontados. Por eso la tasa social "
                  "decide casi todo en proyectos largos: con 8 % un beneficio a 30 años vale la décima parte, y con 3 %, "
                  "más de la tercera. El valor de conmutación dice cuánto puede equivocarse la estimación antes de que "
                  "cambie la decisión.",
        equilibrio="No hay equilibrio: es una regla de decisión. Se acepta el proyecto si el VANE es positivo, que es lo "
                   "mismo que una TIRE mayor que la tasa social y una relación beneficio-costo mayor que uno.",
        limitaciones=["Flujos constantes y una sola variable de inversión: un proyecto real se evalúa con su flujo año a año.",
                      "La relación B/C cambia si un efecto se clasifica como beneficio o como menor costo; el VANE, no.",
                      "La sensibilidad mueve una variable a la vez; no da probabilidades (para eso, el análisis de riesgo).",
                      "No dice quién gana y quién pierde: un VANE positivo es compatible con perdedores sin compensar.",
                      "Las cifras del proyecto son una calibración ilustrativa; las tasas de los escenarios sí son las oficiales."],
        evolucion="El valor actual y la TIR de un flujo cualquiera están en x14; las externalidades que aquí se suman, en "
                  "u32; el criterio de compensación que justifica sumar ganancias y pérdidas, en u31.",
        fuentes=[Fuente(_CE, "55", 57, "reflects the social view on how future benefits and costs should be valued against",
                        "qué es la tasa social de descuento"),
                 Fuente(_CE, "65", 67, "The ENPV is the most important and reliable social CBA indicator",
                        "los tres indicadores y cuál manda"),
                 Fuente(_CE, "67", 69, "The analysis is carried out by varying one variable at a time",
                        "el análisis de sensibilidad y el criterio del 1 %"),
                 Fuente(_MEF, "sec. 1.1", 1, "representa el costo de oportunidad en que incurre el",
                        "la tasa social de descuento del Perú")],
        graficos=[FuenteGrafica("reproduce", Fuente(_CE, "334", 336, "net present value as a function of the discount rate",
                                                    "el VAN como función de la tasa y su corte con el eje"),
                                "Figure VII.3", "tasa de descuento en el horizontal y VAN en el vertical",
                                "la curva decreciente del VAN y su corte con el eje, que es la TIR; se añade el punto de la "
                                "tasa social, cuya ordenada es el VANE")],
    ),
    escenarios=[
        Escenario("tasa_3", "tasa social de 3 %, la de los países europeos de mayor ingreso", {"tsd": 3.0},
                  "Con una tasa menor los beneficios lejanos pesan más: el VANE casi se duplica sin que cambie nada del "
                  "proyecto. La TIRE es la misma, porque no depende de la tasa social.",
                  cadena=["↓ tasa social", "↑ valor actual de cada beneficio futuro", "↑ VA de los beneficios", "↑ VANE y B/C", "TIRE igual"],
                  fuente=Fuente(_CE, "55", 57, "in Cohesion countries and 3 % for the other Member States")),
        Escenario("tasa_peru", "tasa social de 8 %, la general del Perú", {"tsd": 8.0},
                  "El mismo proyecto, evaluado con la tasa del Perú, queda apenas por encima de cero: un sobrecosto pequeño "
                  "lo vuelve inconveniente. La tasa no es un detalle técnico; decide qué proyectos largos se hacen.",
                  cadena=["↑ tasa social a 8 %", "↓ valor actual de los beneficios lejanos", "↓ VANE, casi a cero",
                          "↓ sobrecosto que el proyecto tolera", "decisión frágil"],
                  fuente=Fuente(_MEF, "sec. 1.1", 1, "Tasa Social de Descuento General")),
        Escenario("sobrecosto", "la inversión cuesta 40 % más", {"I": 140.0},
                  "El sobrecosto está cerca del valor de conmutación de la base (43 %): el VANE cae casi a cero. La pregunta "
                  "que deja es si un sobrecosto de ese tamaño es probable en este tipo de obra.",
                  cadena=["↑ inversión 40 %", "↑ VA de los costos", "↓ VANE, casi a cero", "↓ B/C hacia 1", "↓ TIRE hacia la tasa social"],
                  fuente=Fuente(_CE, "68", 70, "one must assess if a 19 % investment cost increase which would")),
        Escenario("sin_externalidades", "no se cuentan los beneficios para terceros", {"E": 0.0},
                  "Sin las externalidades el VANE cae a la cuarta parte y la TIRE queda apenas sobre la tasa social. Es lo "
                  "que vería una evaluación que solo mira lo que pasa por el mercado.",
                  cadena=["E = 0", "↓ beneficio anual", "↓ VA de los beneficios", "↓ VANE", "↓ TIRE y B/C"],
                  fuente=Fuente(_CE, "65", 67, "it includes as far as possible any social and environmental externalities")),
        Escenario("precio_sombra", "los insumos de la inversión valen para la sociedad 80 % de su precio", {"fc": 0.8},
                  "Si el mercado sobrevalora los insumos (por impuestos o porque emplea trabajo que estaba desocupado), el "
                  "costo social de la inversión es menor que su costo de mercado y el proyecto mejora.",
                  cadena=["↓ factor de conversión", "↓ costo social de la inversión", "↓ VA de los costos", "↑ VANE", "↑ TIRE y B/C"],
                  fuente=Fuente(_CE, "65", 67, "the former uses accounting prices or the opportunity cost of goods and")),
    ],
    verificaciones=[
        Verificacion("suma año a año = fórmula de la anualidad", _v_anualidad),
        Verificacion("la TIRE anula el VANE; VANE > 0 ⇔ TIRE > tasa social ⇔ B/C > 1", _v_tire),
        Verificacion("en los valores de conmutación el VANE es cero", _v_conmutacion),
        Verificacion("criticidad: variación del VANE por 1 % de cada variable", _v_criticidad),
        Verificacion("el VANE cae al subir la tasa social", _v_tasa),
    ],
)

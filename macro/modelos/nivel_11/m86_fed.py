"""simuladores/macro/modelos/nivel_11/m86_fed.py — la FED sube la tasa (nivel 11).

El dilema del emergente con las ecuaciones de Mendoza: la paridad descubierta E = Ee + (r* − r) (2015, (12.12)), que
iterada `sensib_e` años da ΔE = sensib_e·(Δr* − Δr); la IS, ΔY = −k·b·Δr (2019, (6)); y el traspaso, Δπ = pt·ΔE.
`defensa` es la parte de la subida externa que se copia: Δr = defensa·Δr*.

Procedencia: Mendoza Bellido (2015, 2019) y Dancourt (2016), en la biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _respuesta(p):
    # dilema: cuánto de la subida de la FED se pasa a tasa local (defensa) vs
    # a depreciación (flotar). `defensa` en [0,1]: 1=defender, 0=flotar
    subida_local = p["defensa"] * p["subida_fed"]
    depreciacion = (1 - p["defensa"]) * p["subida_fed"] * p["sensib_e"]
    inflacion_imp = depreciacion * p["passthrough"]
    recesion = subida_local * p["sensib_y"]                # costo interno de subir la tasa
    return dict(subida_local=subida_local, depreciacion=depreciacion,
                inflacion_imp=inflacion_imp, recesion=recesion)


def _curvas(p):
    defensa = np.linspace(0, 1, 200)
    dep = (1 - defensa) * p["subida_fed"] * p["sensib_e"]
    rec = defensa * p["subida_fed"] * p["sensib_y"]
    infl = dep * p["passthrough"]
    return {"lineas": {"depreciación del sol (%)": (dep[::-1] * 0 + dep, defensa, config.ROJO),
                       "recesión interna (−ΔY)": (rec, defensa, config.AZUL2)},
            "anotacion": (f"la FED sube {p['subida_fed']:.1f} pp\n"
                          f"tu defensa: {p['defensa'] * 100:.0f}% → tasa local "
                          f"+{float(_respuesta(p)['subida_local']):.1f}, "
                          f"E +{float(_respuesta(p)['depreciacion']):.1f}%\n"
                          "defender = recesión · flotar = inflación importada (m85)")}


def _resultados(p):
    r = _respuesta(p)
    return {"subida de la tasa local (pp)": r["subida_local"],
            "depreciación del sol (%)": r["depreciacion"],
            "inflación importada (pp, m85)": r["inflacion_imp"],
            "recesión interna (−ΔY)": r["recesion"]}


def _ecuaciones_calibradas(p):
    r = _respuesta(p)
    return [f"$\\Delta r = {p['defensa']:.2f}\\times{p['subida_fed']:.1f} = {r['subida_local']:.1f}$, "
            f"$\\Delta E = {p['sensib_e']:.2f}\\,({p['subida_fed']:.1f} - {r['subida_local']:.1f}) = {r['depreciacion']:.1f}\\%$",
            f"$\\Delta Y = -{p['sensib_y']:.2f}\\times{r['subida_local']:.1f} = {-r['recesion']:.1f}$",
            f"$\\Delta\\pi = {p['passthrough']:.2f}\\times{r['depreciacion']:.1f} = {r['inflacion_imp']:.1f}$"]


_P0 = {"subida_fed": 4.0, "defensa": 0.5, "sensib_e": 2.0, "sensib_y": 1.0,
       "passthrough": 0.15}


def _v_no_hay_salida_gratis():
    r = _respuesta(_P0)
    return r["recesion"] > 0 and r["inflacion_imp"] > 0, \
        (f"defender a medias trae los dos costos (recesión {r['recesion']:.1f} e inflación "
         f"{r['inflacion_imp']:.1f}): no hay respuesta sin costo")


def _v_defender_recesa():
    r_def = _respuesta(dict(_P0, defensa=1.0))
    r_flot = _respuesta(dict(_P0, defensa=0.0))
    return r_def["recesion"] > r_flot["recesion"] and r_def["depreciacion"] < r_flot["depreciacion"], \
        (f"defender del todo: recesión {r_def['recesion']:.1f} y depreciación {r_def['depreciacion']:.1f}; flotar: "
         f"{r_flot['recesion']:.1f} y {r_flot['depreciacion']:.1f} (el trilema, m50)")


def _v_ancla_abarata_flotar():
    infl_anclado = _respuesta(dict(_P0, defensa=0.0, passthrough=0.15))["inflacion_imp"]
    infl_desanclado = _respuesta(dict(_P0, defensa=0.0, passthrough=0.8))["inflacion_imp"]
    return infl_anclado < infl_desanclado, \
        (f"con traspaso 0.15 flotar cuesta {infl_anclado:.1f} puntos de inflación y con 0.8, "
         f"{infl_desanclado:.1f}: la credibilidad (m85) amplía las opciones")


def _v_reservas_dan_margen():
    """La paridad (12.12) año a año, con el tipo de cambio final dado: la depreciación que deja un diferencial de varios años."""
    malos, dep = [], {}
    for anios in (1, 2, 3):
        for defensa in (0.0, 0.5, 1.0):
            p = dict(_P0, sensib_e=float(anios), defensa=defensa)
            E = 0.0                                                # al final del diferencial
            for _ in range(anios):
                E = E + (p["subida_fed"] - defensa * p["subida_fed"])   # E = Ee + (r* − r)
            dep[anios, defensa] = E
            if abs(E - _resultados(p)["depreciación del sol (%)"]) > 1e-9:
                malos.append((anios, defensa))
    r = _respuesta(_P0)
    frontera = r["recesion"] / (_P0["sensib_y"] * _P0["subida_fed"]) + r["depreciacion"] / (_P0["sensib_e"] * _P0["subida_fed"])
    return not malos and abs(frontera - 1) < 1e-12, \
        (f"la paridad sumada año a año da la misma depreciación en nueve casos ({dep[2, 0.5]:.0f}% en la base); lo que se gana "
         "en un costo se paga en el otro, sobre una recta" if not malos else f"no coincide en {malos}")


MODELO = Modelo(
    id="m86", nivel=11,
    nombre="Alza de tasas de la FED",
    xlabel="Depreciación / recesión", ylabel="Grado de defensa cambiaria",
    parametros=[
        Parametro("defensa", _P0["defensa"], 0.0, 1.0, 0.05, "Grado de defensa cambiaria",
                  grupo="dilema", definicion="1=subir tasa local (defender); 0=dejar flotar"),
        Parametro("subida_fed", _P0["subida_fed"], 1, 6, 0.5, "Subida de la FED (pp)", grupo="shock",
                  definicion="alza de la tasa de interés externa", unidad="pp"),
        Parametro("passthrough", _P0["passthrough"], 0.05, 0.8, 0.05, "Passthrough (m85)",
                  grupo="credibilidad", definicion="parte de la depreciación que llega a la inflación; bajo = flotar cuesta menos"),
        Parametro("sensib_e", _P0["sensib_e"], 1, 3, 0.25, "Años que dura el diferencial",
                  grupo="estructura", unidad="% por pp",
                  definicion="puntos de depreciación por cada punto de tasa externa no seguido"),
        Parametro("sensib_y", _P0["sensib_y"], 0.5, 2, 0.25, "Sensibilidad de Y a la tasa",
                  grupo="estructura", unidad="pp por pp",
                  definicion="puntos de producto que cuesta cada punto de tasa local"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("Cuando la FED sube la tasa, ¿un emergente debe subir la suya (menos producto) o dejar "
         "caer su moneda (inflación)?"),
        variables=[
            ("defensa", "parte de la subida externa que se copia: Δr = defensa·Δr*"),
            ("depreciación, recesión", "los dos costos: con un diferencial, al menos uno es positivo"),
            ("passthrough", "lo que abarata la opción de flotar (m85)"),
        ],
        derivacion=[
            "E = E^e + (r^* - r) \\quad (12.12)",
            "\\Delta r = defensa\\cdot\\Delta r^* \\Rightarrow \\Delta E = "
            "sensib_E\\,(1-defensa)\\,\\Delta r^*",
            "\\Delta Y = -k\\,b\\,\\Delta r, \\quad \\Delta\\pi = traspaso\\cdot\\Delta E",
        ],
        contexto=("Las alzas de la tasa de interés externa son un choque adverso para una economía como la "
         "peruana (Dancourt y Mendoza, 2016), y los ajustes de la política monetaria "
         "norteamericana han cortado el crédito en dólares: Dancourt (2016) vincula a uno de ellos"
         " el episodio que empezó en 2013. Con la paridad descubierta (m48), si la tasa de fuera "
         "sube y la de casa no, la moneda se deprecia hoy. El banco central tiene entonces dos "
         "salidas y sus mezclas: copiar la subida, que enfría la inversión y el producto, o dejar "
         "depreciar, que trae inflación importada (m85). El modelo mide las dos con las ecuaciones"
         " de Mendoza y el coeficiente de traspaso de Dancourt. La credibilidad cuenta porque baja"
         " el traspaso: con ella, flotar cuesta menos inflación."),
        autores=("Mendoza Bellido (2015, la paridad; 2019, la IS), Dancourt y Mendoza (2016) y Dancourt "
         "(2016). La paridad es m48 y el trilema, m50."),
        supuestos=[
            ("La defensa es un continuo entre subir la tasa (0 % de depreciación) y flotar (0 de "
             "subida local)."),
            "Sin salida de capitales desordenada: la flotación es ordenada (la salida es m87).",
            "El tipo de cambio esperado al final del diferencial está dado.",
            ("El traspaso (m85) es un parámetro: depende de la credibilidad (m40-m41), que aquí no se "
             "calcula."),
        ],
        ecuaciones=[
            Ecuacion("E = E^e + (r^* - r)",
                     "la paridad",
                     "si la tasa de fuera sube más que la de casa, el sol se deprecia hoy para que se "
                     "espere su recuperación.",
                     fuente=Fuente(75, "448", 448, "se obtiene la ecuación que relaciona el nivel de actividad económica con sus determinantes",
                                   "(12.12)"), numero="(12.12)",
                     relacion="literal"),
            Ecuacion("\\Delta E = sensib_E\\,(\\Delta r^* - \\Delta r), \\quad \\Delta r = defensa\\cdot\\Delta r^*",
                     "la depreciación",
                     "lo que no se copia con la tasa lo absorbe el tipo de cambio, tantas veces como años "
                     "dure el diferencial.",
                     fuente=Fuente(75, "448", 448, "se obtiene la ecuación que relaciona el nivel de actividad económica con sus determinantes",
                                   "E = Ee + (r* − r)"), numero="(12.12)",
                     relacion="algebra",
                     pasos="(12.12) para cada año, E(t) = E(t+1) + (r* − r), sumada los sensib_E años que dura "
                           "el diferencial, con el tipo de cambio final dado"),
            Ecuacion("\\Delta Y = -k\\,b\\,\\Delta r",
                     "la recesión de defender",
                     "subir la tasa local enfría la inversión y, con el multiplicador, el producto.",
                     fuente=Fuente(1149, "6", 10, "is the Keynesian multiplier, whose value is greater than the unit",
                                   "Y = k[… − b·r …]"), numero="(6)",
                     relacion="algebra",
                     pasos="derivada de (6) respecto de r, lo demás dado",
                     notacion="k·b → la recesión por punto de tasa local"),
            Ecuacion("\\Delta\\pi = traspaso\\cdot\\Delta E",
                     "la inflación de flotar",
                     "la depreciación llega a los precios según el traspaso; con credibilidad, llega poco.",
                     fuente=Fuente(1145, "11", 16, "si el coeficiente de traspaso es de 0.2, una depreciación de la moneda nacional",
                                   "0,2 × 30 % = 6 puntos"), numero="s. n.",
                     relacion="literal",
                     notacion="coeficiente de traspaso → passthrough"),
        ],
        intuicion=("El alza de la FED enseña que la respuesta tiene siempre un costo, y que la credibilidad "
         "decide cuánto vale uno de ellos. En la base, copiar la mitad de una subida de 4 puntos "
         "cuesta 2 puntos de producto y 4 % de depreciación, que son 0.6 puntos de inflación. "
         "Copiarla entera cuesta 4 puntos de producto; no copiar nada, 8 % de depreciación, que "
         "son 1.2 puntos de inflación con un traspaso de 0.15 y 6.4 con uno de 0.8. Por eso un "
         "traspaso bajo amplía las opciones: flotar sale barato. Las reservas (m50, m87) son el "
         "otro colchón, y aquí no están."),
        equilibrio=("Cada grado de defensa da un par (recesión, depreciación) y, mientras la tasa externa "
         "suba, nunca los dos son cero (comprobado). Un traspaso menor baja la inflación de cada "
         "opción salvo la de defender del todo, que no deprecia."),
        limitaciones=[
            "El ciclo financiero global no está: la respuesta de los flujos de capital es m87.",
            "Sin reservas: la venta de dólares, que Dancourt (2016) pide ante el choque, no entra.",
            "Traspaso constante: Dancourt (2016) señala que el impacto es mayor cuando el dólar sube.",
            "Calibración ilustrativa: k·b, los años del diferencial y el traspaso no están estimados.",
        ],
        evolucion=("Aplica m48, m50 y m85 al choque de tasa externa. Conecta con m87 (cuando flotar se "
         "vuelve salida de capitales) y con m88-m89 (los precios de las materias primas). La "
         "versión peruana con datos, de la FED a los flujos hacia el Perú, es m111."),
        fuentes=[Fuente(1159, "17", 22, "alzas de la tasa de interés externa son",
                        "el alza externa como choque de demanda adverso"),
                 Fuente(1145, "5", 10, "ajustes en la política monetaria norteamericana",
                        "el crédito en dólares se corta cuando ajusta la Reserva Federal")],
        graficos=[FuenteGrafica("deriva", Fuente(75, "448", 448, "se obtiene la ecuación que relaciona el nivel de actividad económica con sus determinantes",
                                       "la paridad"),
                                "(12.12)",
                                ejes="costo en abscisas; grado de defensa en ordenadas",
                                como="De (12.12) y (6): para cada grado de defensa, la parte de la subida externa que se "
                                     "vuelve tasa local (y recesión) y la que se vuelve depreciación.",
                                busqueda=[75, 1149, 1159, 1145, 200])],
    ),
    escenarios=[
        Escenario("defender_el_sol", "subir la tasa local para frenar la salida",
                  {"defensa": 1.0},
                  ("depreciación cero y 4.0 puntos menos de producto, el doble que en la base: se copia el "
                   "apretón de la FED para proteger la moneda."),
                  cadena=["FED sube i*",
                          "se copia entera la subida: +4 puntos",
                          "paridad: cero depreciación",
                          "baja la inversión",
                          "producto −4.0"],
                  fuente=Fuente(1159, "8", 13, "pendiente negativa, como en el libro de texto, porque la inversión privada es una función",
                                "la tasa más alta baja la inversión y el empleo")),
        Escenario("dejar_flotar", "aceptar la depreciación con traspaso bajo (0.15)",
                  {"defensa": 0.0, "passthrough": 0.15},
                  ("la moneda se deprecia 8% y, con traspaso de 0.15, la inflación importada es de 1.2 "
                   "puntos; la tasa local no se mueve y el producto tampoco."),
                  cadena=["FED sube i*",
                          "la tasa local no se mueve",
                          "paridad: depreciación de 8% (m48)",
                          "traspaso de 0.15",
                          "inflación +1.2, producto igual"],
                  fuente=Fuente(1145, "9", 14, "muestran empíricamente, con un panel de países que incluye a Perú, que este efecto credibilidad",
                                "traspaso bajo: flotar cuesta poco")),
        Escenario("emergente_fragil", "flotar con traspaso alto (0.8)",
                  {"defensa": 0.0, "passthrough": 0.8},
                  ("la misma depreciación de 8% trae 6.4 puntos de inflación: sin credibilidad, flotar "
                   "cambia recesión por inflación alta."),
                  cadena=["FED sube i*",
                          "la tasa local no se mueve",
                          "depreciación de 8%",
                          "traspaso de 0.8 (m85)",
                          "inflación +6.4"],
                  fuente=Fuente(1145, "11", 16, "si el coeficiente de traspaso es de 0.2, una depreciación de la moneda nacional",
                                "más traspaso, más inflación")),
        Escenario("taper_tantrum", "una subida mayor, de 6 pp, con la misma defensa",
                  {"subida_fed": 6.0, "defensa": 0.5},
                  ("la tasa local sube 3 puntos, el producto cae 3.0 y la moneda se deprecia 6%: los dos "
                   "costos crecen en proporción al choque, que el país no controla."),
                  cadena=["FED sube 6 puntos",
                          "se copia la mitad: +3 puntos",
                          "producto −3.0",
                          "depreciación de 6%",
                          "inflación +0.9"],
                  fuente=Fuente(1145, "5", 10, "ajustes en la política monetaria norteamericana",
                                "el ajuste de la Reserva Federal")),
    ],
    verificaciones=[
        Verificacion("no hay salida gratis (recesión e inflación)", _v_no_hay_salida_gratis),
        Verificacion("defender recesa, flotar deprecia (trilema)", _v_defender_recesa),
        Verificacion("el ancla abarata la opción de flotar (m85)", _v_ancla_abarata_flotar),
        Verificacion("la depreciación es la paridad (12.12) sumada año a año", _v_reservas_dan_margen),
    ],
    notas="Copiar la subida cuesta producto; no copiarla, depreciación e inflación. El traspaso decide cuánto.",
)

"""simuladores/micro/modelos/nivel_09/u57_incidencia_deciles.py — incidencia de la mezcla tributaria por deciles (sección IX).

Una población sintética de 2000 hogares con ingresos lognormales (ingreso medio 100) paga dos impuestos:
  uno al consumo (como el IGV), a la tasa efectiva v sobre su gasto, que el modelo carga entero al consumidor
  uno a la renta, a la tasa t sobre el ingreso que excede un tramo exento E
El gasto es una proporción del ingreso que cae al subir el ingreso (elasticidad e): por eso el impuesto al consumo es
proporcional al gasto y regresivo respecto del ingreso. Se mide la carga de cada decil como porcentaje de su ingreso,
y la progresividad de cada impuesto y de la mezcla. La reforma de la tabla del impuesto a la renta, sola, está en u54.
Es una simulación: no usa una encuesta de hogares ni estima la incidencia de ningún país.
"""

from statistics import NormalDist

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_N, _MEDIA, _K = 2000, 100.0, 0.9                     # hogares, ingreso medio y proporción gastada por el hogar mediano
_Z = np.array([NormalDist().inv_cdf((i + 0.5) / _N) for i in range(_N)])


def _ingresos(sigma):
    y = np.exp(sigma * _Z)
    return _MEDIA * y / y.mean()


def _gasto(y, e):
    """Gasto de cada hogar: 90 % del ingreso en el hogar mediano, más en los pobres (hasta todo) y menos en los ricos."""
    return y * np.minimum(1.0, _K * (y / np.median(y)) ** -e)


def _renta(y, exento, tasa):
    """Impuesto a la renta: la tasa sobre lo que excede el tramo exento."""
    return tasa * np.clip(y - exento, 0, None)


def _gini(v):
    L = np.concatenate([[0.0], np.cumsum(v) / v.sum()])
    return float(1 - np.sum(L[1:] + L[:-1]) / len(v))


def _cargas(y, t, grupos=10):
    """Impuesto de cada grupo como porcentaje de su ingreso, con los hogares ordenados por ingreso y grupos de igual tamaño."""
    return np.array([100 * a.sum() / b.sum() for a, b in zip(np.array_split(t, grupos), np.array_split(y, grupos))])


def _kakwani(y, t):
    return _gini(t) - _gini(y) if t.sum() > 0 else 0.0


def _simular(p):
    y = _ingresos(p["sigma"])
    g = _gasto(y, p["e"])
    return y, g, p["v"] / 100 * g, _renta(y, p["E"] * _MEDIA, p["t"] / 100)


def _resultados(p):
    y, g, igv, renta = _simular(p)
    total = igv + renta
    c, ci = _cargas(y, total), _cargas(y, igv)
    orden = np.argsort(g, kind="stable")              # los hogares ordenados por gasto, para medir el IGV como lo hace la obra
    return {"carga del decil 1 (% de su ingreso)": float(c[0]), "carga del decil 5 (% de su ingreso)": float(c[4]),
            "carga del decil 10 (% de su ingreso)": float(c[9]),
            "IGV del decil 1 (% de su ingreso)": float(ci[0]), "IGV del decil 10 (% de su ingreso)": float(ci[9]),
            "recaudación total (% del ingreso)": 100 * float(total.sum() / y.sum()),
            "parte de la recaudación que es IGV (%)": 100 * float(igv.sum() / total.sum()) if total.sum() > 0 else 0.0,
            "Kakwani del IGV, respecto del ingreso": _kakwani(y, igv),
            "Kakwani del IGV, respecto del gasto": _kakwani(g[orden], igv[orden]) + 0.0,
            "Kakwani del impuesto a la renta": _kakwani(y, renta), "Kakwani de la mezcla": _kakwani(y, total),
            "Gini antes de impuestos": _gini(y), "Gini del ingreso neto": _gini(np.sort(y - total))}


def _curvas(p):
    y, _g, igv, renta = _simular(p)
    r = _resultados(p)
    cargas = _cargas(y, igv + renta)
    return {"barras": ([str(i) for i in range(1, 11)], [float(v) for v in cargas], [config.AZUL2] * 10),
            "anotacion": (f"recaudación: {r['recaudación total (% del ingreso)']:.1f} % del ingreso, "
                          f"{r['parte de la recaudación que es IGV (%)']:.0f} % por IGV\n"
                          f"Kakwani: IGV {r['Kakwani del IGV, respecto del ingreso']:+.3f}; renta {r['Kakwani del impuesto a la renta']:+.3f}; "
                          f"mezcla {r['Kakwani de la mezcla']:+.3f}\n"
                          f"Gini: {r['Gini antes de impuestos']:.3f} → {r['Gini del ingreso neto']:.3f}")}


def _ecuaciones_calibradas(p):
    r = _resultados(p)
    return [f"IGV: ${p['v']:.1f}\\%$ del gasto; renta: ${p['t']:.0f}\\%$ sobre lo que excede ${p['E'] * _MEDIA:.0f}$",
            f"carga: decil 1, ${r['carga del decil 1 (% de su ingreso)']:.1f}\\%$; decil 5, ${r['carga del decil 5 (% de su ingreso)']:.1f}\\%$; "
            f"decil 10, ${r['carga del decil 10 (% de su ingreso)']:.1f}\\%$",
            f"$K_{{IGV}} = {r['Kakwani del IGV, respecto del ingreso']:+.3f}$,  $K_{{renta}} = {r['Kakwani del impuesto a la renta']:+.3f}$,  "
            f"$K = {r['Kakwani de la mezcla']:+.3f}$"]


_P0 = {"sigma": 0.8, "v": 7.3, "e": 0.2, "t": 15.0, "E": 1.5}


def _azar(rng):
    return {"sigma": rng.uniform(0.4, 1.2), "v": rng.uniform(1, 15), "e": rng.uniform(0, 0.4), "t": rng.uniform(1, 40),
            "E": rng.uniform(0, 3)}


def _v_tabla():
    """Las columnas «porcentaje del ingreso» de la tabla 15.1 de la obra, con sus cinco grupos, y el ejemplo del impuesto al salario."""
    y = np.array([1200.0, 2000, 3200, 4400, 9200])
    libro = {"progresivo": ([80.0, 150, 270, 450, 1050], [6.7, 7.5, 8.4, 10.2, 11.4]),
             "proporcional": ([120.0, 200, 320, 440, 920], [10.0] * 5),
             "regresivo": ([200.0, 300, 400, 500, 600], [16.7, 15.0, 12.5, 11.4, 6.5])}
    peor = max(float(np.max(np.abs(_cargas(y, np.array(t), 5) - np.array(c)))) for t, c in libro.values())
    ejemplo = float(_renta(np.array([12000.0]), 5000.0, 0.08)[0]) + 0.10 * 800       # 8 % del salario sobre 5000 y 10 % del interés
    return peor < 0.051 and abs(ejemplo - 640) < 1e-9, (f"diferencia máxima {peor:.3f} puntos (la tabla redondea a un decimal); "
                                                         f"el ejemplo del hogar da {ejemplo:.0f}, como en la obra")


def _v_gasto():
    """El IGV es proporcional al gasto (Kakwani cero con los hogares ordenados por gasto) y regresivo respecto del ingreso si e > 0."""
    rng, peor, ok = np.random.default_rng(57), 0.0, True
    for _ in range(100):
        p = _azar(rng)
        r = MODELO.calcular(**p)
        peor = max(peor, abs(r["Kakwani del IGV, respecto del gasto"]))
        ok = ok and (r["Kakwani del IGV, respecto del ingreso"] < 0) == (p["e"] > 1e-9)
    r0 = MODELO.calcular(e=0.0)
    return peor < 1e-12 and ok and abs(r0["Kakwani del IGV, respecto del ingreso"]) < 1e-12, (
        f"Kakwani respecto del gasto: {peor:.1e} como máximo en 100 casos; respecto del ingreso, negativo siempre que e > 0 y cero con e = 0")


def _v_suma():
    """La carga media ponderada de los deciles es la recaudación, y la del Kakwani de la mezcla es el promedio de los dos impuestos."""
    rng, peor = np.random.default_rng(58), 0.0
    for _ in range(100):
        p = _azar(rng)
        y, _g, igv, renta = _simular(p)
        r = MODELO.calcular(**p)
        pesos = np.array([b.sum() for b in np.array_split(y, 10)]) / y.sum()
        a = r["parte de la recaudación que es IGV (%)"] / 100
        mezcla = a * r["Kakwani del IGV, respecto del ingreso"] + (1 - a) * r["Kakwani del impuesto a la renta"]
        peor = max(peor, abs(float(pesos @ _cargas(y, igv + renta)) - r["recaudación total (% del ingreso)"]),
                   abs(mezcla - r["Kakwani de la mezcla"]))
    return peor < 1e-10, f"diferencia máxima {peor:.1e} en 100 sistemas"


def _v_signo():
    """El Gini del ingreso neto baja cuando la mezcla es progresiva y sube cuando es regresiva."""
    rng, ok = np.random.default_rng(59), True
    for _ in range(200):
        r = MODELO.calcular(**_azar(rng))
        k, dif = r["Kakwani de la mezcla"], r["Gini antes de impuestos"] - r["Gini del ingreso neto"]
        ok = ok and (abs(k) < 1e-4 or (k > 0) == (dif > 0))
    return ok, "el signo de la redistribución coincide con el de la progresividad en 200 sistemas"


def _v_renta():
    """El impuesto a la renta con tramo exento es progresivo, y sin tramo exento es proporcional."""
    rng, ok = np.random.default_rng(60), True
    for _ in range(100):
        p = _azar(rng)
        ok = ok and MODELO.calcular(**dict(p, E=max(p["E"], 0.2)))["Kakwani del impuesto a la renta"] > 0
        ok = ok and abs(MODELO.calcular(**dict(p, E=0.0))["Kakwani del impuesto a la renta"]) < 1e-12
    return ok, "Kakwani positivo con tramo exento y cero sin él, en 100 casos"


_HK = 10421
_F302 = lambda pasaje, afirma="": Fuente(_HK, "302", 326, pasaje, afirma)      # noqa: E731
_F301 = lambda pasaje, afirma="": Fuente(_HK, "301", 325, pasaje, afirma)      # noqa: E731

MODELO = Modelo(
    id="u57", nivel=9, nombre="Incidencia por deciles: impuesto al consumo e impuesto a la renta",
    xlabel="Decil de ingreso", ylabel="Impuestos pagados (% del ingreso del decil)",
    parametros=[
        Parametro("sigma", _P0["sigma"], 0.4, 1.2, 0.05, "Dispersión del ingreso", grupo="población", unidad="σ del logaritmo",
                  definicion="desviación estándar del logaritmo del ingreso; con 0,8 el Gini es cercano a 0,43"),
        Parametro("e", _P0["e"], 0, 0.4, 0.02, "Caída de la proporción gastada", grupo="población", unidad="elasticidad",
                  definicion="cuánto cae la parte del ingreso que se gasta cuando el ingreso sube 1 %; con 0 todos gastan 90 %"),
        Parametro("v", _P0["v"], 1, 15, 0.1, "Tasa efectiva del impuesto al consumo", grupo="impuestos", unidad="% del gasto",
                  definicion="lo que el impuesto al consumo recauda como porcentaje del gasto de los hogares"),
        Parametro("t", _P0["t"], 0, 40, 1, "Tasa del impuesto a la renta", grupo="impuestos", unidad="%",
                  definicion="tasa sobre el ingreso que excede el tramo exento"),
        Parametro("E", _P0["E"], 0, 3, 0.1, "Tramo exento del impuesto a la renta", grupo="impuestos", unidad="veces el ingreso medio",
                  definicion="ingreso por debajo del cual no se paga impuesto a la renta"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si la recaudación descansa más en el consumo o más en la renta, ¿qué decil paga una parte mayor de su ingreso?",
        contexto="El análisis de incidencia pregunta quién carga de verdad con cada impuesto. Musgrave lo volvió práctica "
                 "corriente en los años cincuenta con cuadros por tramos de ingreso; con las encuestas de hogares se hace "
                 "hogar por hogar. En América Latina la recaudación descansa sobre todo en impuestos al consumo, y por eso "
                 "la mezcla importa tanto como la tabla del impuesto a la renta.",
        autores="Musgrave (1959); Kakwani (1977); Reynolds y Smolensky (1977); Haughton y Khandker (2009).",
        supuestos=["Población sintética de 2000 hogares con ingresos lognormales; no es una encuesta.",
                   "El impuesto al consumo se traslada entero al consumidor; el impuesto a la renta lo carga quien percibe el ingreso.",
                   "La proporción del ingreso que se gasta cae con el ingreso según una elasticidad constante; el hogar mediano gasta 90 %.",
                   "Tasa efectiva única sobre todo el gasto: sin exoneraciones por producto ni compras en el sector informal.",
                   "Sin respuesta de conducta, evasión ni informalidad en el impuesto a la renta."],
        variables=[("carga por decil, Kakwani de cada impuesto y de la mezcla, Gini del ingreso neto", "endógenos"),
                   ("σ, e", "dispersión del ingreso y caída de la proporción gastada — exógenos"),
                   ("v, t, E", "tasa efectiva del impuesto al consumo, tasa y tramo exento del impuesto a la renta — exógenos")],
        ecuaciones=[
            Ecuacion(r"b_d = 100\,\frac{\sum_{i \in d} T_i}{\sum_{i \in d} y_i}", "carga del decil",
                     "los impuestos que paga el decil como porcentaje de su ingreso",
                     Fuente(_HK, "295", 319, "we compute the tax paid as a percentage of income"), "s. n.", relacion="algebra",
                     pasos="la columna (5) de la tabla 15.1 de la obra escrita como cociente, con d el grupo de hogares"),
            Ecuacion(r"K = C_T - G_Y", "progresividad de Kakwani",
                     "positiva si el impuesto está más concentrado que el ingreso; negativa si es regresivo",
                     Fuente(_HK, "298", 322, "Compute the Kakwani measure as"), "s. n.", relacion="literal"),
            Ecuacion(r"T_i = t\,(y_i - E)^+", "impuesto a la renta con tramo exento",
                     "la tasa se aplica solo a lo que excede el tramo exento",
                     _F302("8 percent on wages (after the first $5,000 annually)"), "s. n.", relacion="algebra",
                     pasos="la regla del ejemplo de la obra escrita con símbolos: t es la tasa y E el tramo exento"),
        ],
        derivacion=[r"g_i = y_i \min\{1,\ 0{,}9\,(y_i / y_{med})^{-e}\}",
                    r"T_i = v\,g_i + t\,(y_i - E)^+",
                    r"\frac{v\,g_i}{y_i} = 0{,}9\,v\,(y_i / y_{med})^{-e} \quad \text{cae al subir } y_i \text{ si } e > 0",
                    r"K = \alpha\,K_{IGV} + (1 - \alpha)\,K_{renta}, \quad \alpha = \text{parte del IGV en la recaudación}"],
        intuicion="El impuesto al consumo cobra lo mismo por cada sol gastado. Como los hogares pobres gastan casi todo lo "
                  "que ganan y los ricos ahorran una parte, medido contra el ingreso pesa más abajo que arriba. El impuesto "
                  "a la renta con tramo exento hace lo contrario. La progresividad del sistema es el promedio de las dos, "
                  "ponderado por cuánto recauda cada impuesto.",
        equilibrio="No hay equilibrio: es una contabilidad hogar por hogar del efecto de primera vuelta, antes de "
                   "cualquier reacción de los contribuyentes.",
        limitaciones=["Medido contra el gasto, el impuesto al consumo es proporcional: la conclusión depende de con qué se compara, y la obra lo advierte.",
                      "Sin exoneraciones ni informalidad: en un país con mucho consumo informal, los hogares pobres pagan menos impuesto al consumo del que aquí resulta.",
                      "No mide el gasto público que la recaudación financia, que suele redistribuir más que los impuestos.",
                      "La relación entre gasto e ingreso es un supuesto con un parámetro; en una encuesta se observa.",
                      "Población sintética: los resultados indican el sentido y el orden de magnitud bajo los supuestos, no la incidencia del Perú."],
        evolucion="La reforma de la tabla del impuesto a la renta, con Lorenz y Reynolds-Smolensky, está en u54; la "
                  "incidencia de un impuesto en un mercado, en u02; la regla de Ramsey para repartir la carga entre "
                  "bienes, en u50. El paso siguiente es la misma cuenta con la encuesta de hogares, que es un estudio de datos.",
        fuentes=[Fuente(_HK, "293", 317, "The pattern of tax incidence can", "la incidencia cambia según se ordene por ingreso o por gasto"),
                 _F301("Shifted onto consumers", "el supuesto de incidencia del impuesto al valor agregado"),
                 _F302("actual collections represented just 7.3", "la tasa efectiva del IGV del Perú en 2000, base del modelo"),
                 _F302("this tax appears to be highly regressive", "el IGV medido contra el ingreso")],
        graficos=[FuenteGrafica("reproduce", Fuente(_HK, "297", 321, "Histograms for Income Tax as a Percentage of Income",
                                                    "el impuesto como porcentaje del ingreso, por grupos"),
                                "Figure 15.1", "grupos de hogares de menor a mayor ingreso en el horizontal e impuesto como "
                                               "porcentaje del ingreso en el vertical",
                                "una barra por grupo, como los histogramas de la obra; aquí son diez deciles y la barra suma "
                                "el impuesto al consumo y el impuesto a la renta")],
    ),
    escenarios=[
        Escenario("solo_consumo", "sin impuesto a la renta: toda la recaudación viene del consumo", {"t": 0.0},
                  "La carga cae de decil en decil: el más pobre paga una parte de su ingreso mayor que el más rico, y el "
                  "Gini del ingreso neto sube.",
                  cadena=["solo impuesto al consumo", "la proporción gastada cae con el ingreso", "↓ carga al subir el decil", "K < 0",
                          "↑ Gini del ingreso neto"],
                  fuente=_F302("this tax appears to be highly regressive")),
        Escenario("sube_el_consumo", "la tasa efectiva del impuesto al consumo sube de 7,3 % a 10 %", {"v": 10.0},
                  "Se recauda más y de todos los deciles, pero la carga adicional es mayor abajo: la mezcla se vuelve menos "
                  "progresiva.",
                  cadena=["↑ v", "↑ carga de todos los deciles", "sube más en los deciles bajos", "↓ Kakwani de la mezcla", "↑ recaudación"],
                  fuente=_F301("Shifted onto consumers")),
        Escenario("sube_la_renta", "la tasa del impuesto a la renta sube de 15 % a 25 %", {"t": 25.0},
                  "La carga adicional recae en los deciles altos, que son los que superan el tramo exento. La mezcla se "
                  "vuelve más progresiva y el Gini del ingreso neto baja.",
                  cadena=["↑ t", "↑ carga de los deciles sobre el tramo exento", "deciles bajos sin cambio", "↑ Kakwani de la mezcla",
                          "↓ Gini del ingreso neto"],
                  fuente=_F301("Borne by earners")),
        Escenario("canje", "menos consumo y más renta: 5 % y 22 %", {"v": 5.0, "t": 22.0},
                  "La recaudación queda cerca de la inicial, pero cambia quién la paga: baja la carga de los nueve primeros "
                  "deciles y sube la del décimo.",
                  cadena=["↓ v y ↑ t", "↓ carga de los deciles bajos y medios", "↑ carga del decil 10", "recaudación parecida",
                          "↑ Kakwani de la mezcla"],
                  fuente=_F302("potential for making the tax system more progressive by lowering")),
        Escenario("gasto_proporcional", "todos los hogares gastan la misma proporción de su ingreso (e = 0)", {"e": 0.0},
                  "Si el gasto fuera proporcional al ingreso, el impuesto al consumo sería proporcional también respecto del "
                  "ingreso. Su regresividad sale entera de que los hogares de mayor ingreso gastan una parte menor.",
                  cadena=["e = 0", "gasto proporcional al ingreso", "carga del IGV igual en todos los deciles", "K del IGV = 0",
                          "la mezcla es más progresiva"],
                  fuente=_F302("the VAT appears to be roughly pro")),
    ],
    verificaciones=[
        Verificacion("tabla 15.1 y ejemplo del impuesto al salario de la obra", _v_tabla),
        Verificacion("el IGV es proporcional al gasto y regresivo respecto del ingreso", _v_gasto),
        Verificacion("cargas por decil y Kakwani de la mezcla suman lo que deben", _v_suma),
        Verificacion("progresividad y redistribución tienen el mismo signo", _v_signo),
        Verificacion("el tramo exento hace progresivo al impuesto a la renta", _v_renta),
    ],
)

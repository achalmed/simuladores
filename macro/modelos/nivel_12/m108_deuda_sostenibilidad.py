"""simuladores/macro/modelos/nivel_12/m108_deuda_sostenibilidad.py — deuda pública y sostenibilidad (nivel 12).

La aritmética de la deuda (m64) aplicada a la trayectoria del Perú con datos del BCRP:
  b_{t+1} − b_t = d/(1+g) + (r−g)/(1+g)·b_t          (5.9)
La deuda bruta cayó de 44.7% del PBI en 2004 a un mínimo de 19.2% en 2013: el PBI nominal creció 10.4% al año, por
encima del costo de la deuda (5.5%), y el resultado primario fue un superávit de 2.6% del PBI en promedio (BCRP,
Reporte de Inflación, junio de 2026, p. 99, 2003-2013). Subió a 26% en 2019 y saltó a 34% en 2020 con la pandemia
(más déficit y menos PBI); en 2023 estaba en 32%. Es el contraste con los episodios de m96.

Procedencia: datos BCRP PN03371FQ (saldo de deuda pública del SPNF, millones S/, fin de año) y PM04946AA (PBI nominal,
millones S/), muestra 2004-2023; la razón se calcula como deuda/PBI nominal. Análisis descriptivo, no pronóstico.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config


def _serie():
    anos, deuda, pbin = _datos_bcrp.alinear("deuda_publica_soles", "pbi_nominal")
    b = deuda / pbin * 100                            # deuda como % del PBI
    return anos, b


REGLA = 30.0        # límite de la deuda pública, % del PBI: la regla fiscal, por el BCRP (Calibre 10175, p. 98)


def _idx(anos, p):
    a = int(p["anio_foco"])
    return int(list(anos).index(a)) if a in anos else len(anos) - 1


def _curvas(p):
    anos, b = _serie()
    i = _idx(anos, p)
    imin = int(b.argmin())
    puntos = [(float(anos[imin]), float(b[imin]), f"mínimo {b[imin]:.0f}% ({int(anos[imin])})"),
              (2020.0, float(b[anos == 2020][0]), "2020: COVID (salto)")]
    if int(anos[i]) not in (int(anos[imin]), 2020):
        puntos.append((float(anos[i]), float(b[i]), f"{int(anos[i])}: {b[i]:.0f}% del PBI"))
    return {"lineas": {"deuda pública (% del PBI)": (anos, b, config.ROJO),
                       f"regla fiscal ({REGLA:.0f}% del PBI)": (anos, np.full(len(anos), REGLA), config.GRIS)},
            "puntos": puntos,
            "anotacion": (f"deuda pública del Perú (PN03371FQ / PM04946AA)\n"
                          f"{b[0]:.0f}% (2004) → {b.min():.0f}% (2013, disciplina) → {b[-1]:.0f}% (2023)\n"
                          "superávit en el boom → espacio para el COVID (m64)")}


def _resultados(p):
    anos, b = _serie()
    i = _idx(anos, p)
    return {"deuda/PBI inicial 2004 (%)": float(b[0]),
            "deuda/PBI mínima (%)": float(b.min()),
            "año de la deuda mínima": float(anos[int(b.argmin())]),
            "deuda/PBI 2020 COVID (%)": float(b[anos == 2020][0]),
            "deuda/PBI final 2023 (%)": float(b[-1]),
            "años con la deuda sobre la regla de 30%": float(np.sum(b > REGLA)),
            "caída en el boom 2004-2013 (pp)": float(b[0] - b[anos == 2013][0]),
            "deuda/PBI del año elegido (%)": float(b[i])}


def _ecuaciones_calibradas(p):
    anos, b = _serie()
    i = _idx(anos, p)
    ak, bk, yk = _datos_bcrp.alinear("deuda_publica_soles", "pbi_nominal")
    return [f"$b_{{{int(anos[i])}}} = B/Y = {bk[i]:,.0f}/{yk[i]:,.0f} = {b[i]:.1f}\\%$",
            f"$b$: ${b[0]:.0f}\\%$ (2004) $\\to {b.min():.0f}\\%$ (2013) $\\to {b[-1]:.0f}\\%$ (2023)",
            "2003-13: $\\Delta b = \\frac{-2.6}{1.104} + \\frac{0.055-0.104}{1.104}\\,b$ (5.9, promedios del BCRP)"]


_P0 = {"anio_foco": 2013.0}


def _v_disciplina_boom():
    anos, b = _serie()
    b04 = float(b[0])
    b13 = float(b[anos == 2013][0])
    return b04 > 40 and b13 < 22 and b13 < b04, \
        (f"el Perú usó el superciclo para pagar deuda: {b04:.0f}% del PBI (2004) → {b13:.0f}% (2013): "
         "con g > r y superávit primario la deuda cae (m64)")


def _v_covid_salto():
    anos, b = _serie()
    b19 = float(b[anos == 2019][0])
    b20 = float(b[anos == 2020][0])
    return b20 > b19 + 5, \
        (f"2020: la deuda saltó {b19:.0f}%→{b20:.0f}% del PBI con el COVID: déficit por el estímulo + caída del PBI "
         "(numerador arriba, denominador abajo) — la dinámica de crisis de m64, pero desde una base baja")


def _v_sostenible():
    """Contra la regla de 30 % del PBI (BCRP, 2026, p. 98): de 2007 a 2019 por debajo, antes y después por encima."""
    anos, b = _serie()
    bajo = {int(a) for a, x in zip(anos, b) if x <= REGLA}
    return bajo == set(range(2007, 2020)) and _resultados(_P0)["años con la deuda sobre la regla de 30%"] == len(b) - 13, \
        (f"la deuda estuvo bajo el límite de {REGLA:.0f}% de 2007 a 2019 y sobre él desde 2020 (máximo {b[anos >= 2020].max():.0f}%, "
         f"{b[-1]:.0f}% en 2023): la razón no explota, pero la regla no se cumple")


def _v_espacio_fiscal():
    anos, b = _serie()
    b13 = float(b[anos == 2013][0])
    b20 = float(b[anos == 2020][0])
    return b20 - b13 > 10 and b20 < 40, \
        (f"el ahorro del boom dio ESPACIO: desde el mínimo de {b13:.0f}% (2013) el Perú pudo subir a {b20:.0f}% (2020) "
         "para financiar la respuesta al COVID: el superávit de los años buenos deja espacio para los malos (m64, m68)")


def _v_dinamica_bcrp():
    """(5.9) desde 2004 con r = 5,5 %, g = 10,4 % y primario de 2,6 % (BCRP, 2026, p. 99): la baja observada queda entre no
    tener superávit y usarlo todo en deuda; la parte que falta se guardó (la deuda neta llegó a 2,7 %, p. 98)."""
    anos, b = _serie()
    b13 = float(b[anos == 2013][0])
    senda = {}
    for d in (0.0, -2.6):
        x = float(b[0])
        for _ in range(9):
            x = x + d / 1.104 + (0.055 - 0.104) / 1.104 * x
        senda[d] = x
    return senda[-2.6] < b13 < senda[0.0] < b[0], \
        (f"de {b[0]:.1f}% la deuda habría llegado a {senda[0.0]:.1f}% solo con g > r y a {senda[-2.6]:.1f}% con el superávit entero; "
         f"llegó a {b13:.1f}%: parte del superávit se guardó en activos")


MODELO = Modelo(
    id="m108", nivel=12,
    nombre="Deuda pública → sostenibilidad (BCRP)",
    xlabel="Año", ylabel="Deuda pública (% del PBI)",
    parametros=[
        Parametro("anio_foco", _P0["anio_foco"], 2004, 2023, 1, "Año a destacar en la trayectoria",
                  grupo="análisis", definicion="año a inspeccionar; 2013 es el mínimo de la muestra",
                  unidad="año"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Es sostenible la deuda pública del Perú — y qué la bajó entre 2004 y 2013?",
        variables=[
                      ("b_t", "deuda pública como % del PBI (PN03371FQ / PM04946AA)"),
                      ("2004→2013", "la fase de desendeudamiento: 45% → 19%"),
                      ("2020", "el salto del COVID: 26% (2019) → 34% (más déficit y menos PBI)"),
                  ],
        derivacion=[
                       "b_t = B_t / Y_t",
                       "b_{t+1} - b_t = \\frac{d_t}{1+g} + \\frac{r-g}{1+g}\\,b_t \\quad (5.9)",
                       ("2004\\text{-}13: \\; g > r,\\; d < 0 \\Rightarrow b \\downarrow; \\quad "
                        "2020: \\; d > 0,\\; g < 0 \\Rightarrow b \\uparrow"),
                   ],
        contexto=("Este modelo aplica la aritmética de la deuda de m64 a la trayectoria del "
                  "Perú. La razón de deuda sobre PBI sube con el déficit primario y con la "
                  "diferencia entre la tasa de la deuda y el crecimiento. En 2004 la deuda "
                  "pública era 44.7% del PBI. Entre ese año y 2013 cayó hasta 19.2%, menos de "
                  "la mitad. El BCRP lo descompone (Reporte de Inflación, junio de 2026): "
                  "entre 2003 y 2013 el PBI nominal creció 10.4% al año y la deuda costó 5.5%, "
                  "de modo que la razón bajaba sola, y el resultado primario fue un superávit "
                  "de 2.6% del PBI en promedio, con los precios de los metales en alza. "
                  "Después el signo cambió: entre 2013 y 2019 hubo un déficit primario medio "
                  "de 0.7% y la razón subió a 26.2%. En 2020 la pandemia llevó la deuda a 34%: "
                  "el gasto extraordinario subió el numerador y la caída del PBI encogió el "
                  "denominador. El salto partió de un nivel bajo. En 2023 la razón estaba en "
                  "32.3%. La lección es de m64: una deuda es sostenible si la razón no "
                  "explota, y la baja de los años buenos es el espacio de los malos."),
        autores=("Datos: BCRP (PN03371FQ deuda pública del SPNF, PM04946AA PBI nominal) y su "
                 "análisis de los determinantes (Reporte de Inflación, junio de 2026, pp. "
                 "98-99); la aritmética de la deuda: m64; la política contracíclica: m68; los "
                 "episodios de crisis: m96."),
        supuestos=[
                      ("b = deuda del SPNF / PBI nominal (fin de año): la razón estándar; la "
                       "deuda es un saldo a fin de período y el PBI un flujo anual."),
                      ("La lectura por episodios es descriptiva: los promedios de r, g y "
                       "resultado primario son los que publica el BCRP (2026, p. 99), no se "
                       "estiman aquí."),
                      ("'Sostenible' se usa en el sentido de m64 (la razón no explota). La recta "
                       "del gráfico es el límite a la deuda de la regla fiscal, 30% del PBI "
                       "(BCRP, 2026, p. 98): cumplir la regla no es lo mismo que ser "
                       "sostenible, y desde 2020 la razón está por encima."),
                  ],
        ecuaciones=[
            Ecuacion("b_t = \\frac{B_t}{Y_t}",
                     "la razón deuda/PBI",
                     "la deuda en soles sobre el PBI en soles: sube si sube la deuda o si cae el PBI.",
                     fuente=Fuente(182, "145", 166, "De esta simple expresión, que relaciona la deuda con el déficit primario y las",
                                   "la deuda en razón del PIB, b"), numero="s. n.",
                     relacion="literal",
                     notacion="B: deuda del SPNF en soles; Y: PBI nominal"),
            Ecuacion("b_{t+1} - b_t = \\frac{d_t}{1+g} + \\frac{r-g}{1+g}\\,b_t",
                     "por qué cae o salta",
                     "con crecimiento alto y superávit la razón cae sola; en 2020 el déficit y el PBI "
                     "menor la hicieron saltar.",
                     fuente=Fuente(182, "145", 166, "De esta simple expresión, que relaciona la deuda con el déficit primario y las",
                                   "la restricción en razón del PIB"), numero="(5.9)",
                     relacion="literal",
                     notacion="γ → g"),
        ],
        intuicion=("La imagen es una curva que baja fuerte y luego sube: de 45% a 19% entre "
                   "2004 y 2013, 26% en 2019 y 34% con el COVID. La aritmética de m64 la "
                   "explica con dos fuerzas. Una es la bola de nieve al revés: si el PBI crece "
                   "más que el costo de la deuda, la razón cae sola; con los promedios de "
                   "2003-2013, cada punto de deuda pierde 0.044 al año. La otra es el "
                   "resultado primario: un superávit de 2.6% del PBI la baja 2.4 puntos más "
                   "cada año. En 2020 las dos se invirtieron a la vez. Partir de 26% y no de "
                   "45% es lo que dejó margen. La pregunta hacia adelante es aritmética: con "
                   "déficit primario (2.0% del PBI en promedio entre 2020 y 2025), la razón "
                   "solo se estabiliza si el crecimiento lo compensa."),
        equilibrio=("La razón deuda/PBI no explota en la muestra: cayó a 19%, saltó a 34% con "
                    "el COVID y estaba en 32% en 2023. El 'equilibrio' es dinámico: depende de "
                    "mantener g > r y de que el déficit primario no supere lo que esa "
                    "diferencia compensa."),
        limitaciones=[
                         ("Descomposición con promedios: no se separa año a año el efecto "
                          "(r−g) del resultado primario, lo que exige las dos series. Y (5.9) "
                          "con los promedios bajaría la razón más de lo que bajó, porque parte "
                          "del superávit se guardó en activos (comprobado)."),
                         ("Deuda bruta del SPNF, no neta de activos: en 2013 la bruta era "
                          "19.2% y la neta, 2.7% (BCRP, 2026, p. 98)."),
                         "Muestra 2004-2023: no incluye las crisis de deuda anteriores.",
                     ],
        evolucion=("Aplica la aritmética de m64 y cierra el bloque fiscal (m106-m108): la baja "
                   "de la deuda en los años de precios altos (m105) deja margen para el gasto "
                   "de m106 y m107 en la crisis. Conecta con el déficit estructural (m66) y la "
                   "política contracíclica (m68), contrasta con m96 y prepara los shocks "
                   "externos (m110-m111)."),
        fuentes=[Fuente(1093, "491", 524, "crecerá a una tasa igual al tipo de interés real menos la tasa de",
                        "la aritmética de la deuda"),
                 Fuente(182, "146", 167, "es necesario generar un superávit primario en estado estacionario para financiar la deuda",
                        "el primario que estabiliza"),
                 Fuente(10175, "98", 98, "pública (30 por ciento del PBI) y la creación del Consejo Fiscal",
                        "el límite de la deuda en la regla fiscal: 30 % del PBI"),
                 Fuente(10175, "99", 99, "costo promedio de la deuda fue de 5,5 por ciento, mientras que el PBI nominal",
                        "2003-2013: r = 5,5 %, g = 10,4 % y primario medio de 2,6 % del PBI")],
        graficos=[FuenteGrafica("reproduce", Fuente(10175, "98", 98, "SALDO DE DEUDA DEL SPNF",
                                       "la deuda bruta en % del PBI, 2003-2025"),
                                "SALDO DE DEUDA DEL SPNF",
                                ejes="año en abscisas; % del PBI en ordenadas",
                                como="La deuda bruta (línea, desde 2004, sin la neta); se añade el límite de 30 % del PBI que "
                                     "la misma página da a la regla fiscal.")],
    ),
    escenarios=[
        Escenario("covid_2020", "el salto del COVID (2020)",
                  {"anio_foco": 2020.0},
                  ("2020: la deuda salta de 26% a 34% del PBI: más déficit por los gastos de "
                   "la pandemia y menos PBI. El salto partió de una razón baja (m64, m68)."),
                  cadena=[
                            "COVID: el PBI cae 10.9%",
                            "más gasto: el déficit primario sube",
                            "la deuda salta 26%→34% (Δb>0, m64)",
                            "parte de una base baja",
                            "el margen que dejó la baja de 2004-2013",
                        ],
                  fuente=Fuente(10175, "98", 98, "el impacto de la pandemia de COVID-19 generó un aumento significativo tanto de",
                                "el salto a 34,0 %")),
        Escenario("inicio_2004", "el punto de partida (2004)",
                  {"anio_foco": 2004.0},
                  ("2004: la deuda era 45% del PBI. En los nueve años siguientes bajó 25.5 "
                   "puntos: el PBI nominal creció más que el costo de la deuda y hubo "
                   "superávit primario."),
                  cadena=[
                            "2004: deuda de 45% del PBI",
                            "el PBI nominal crece más que el costo de la deuda (g > r)",
                            "superávit primario, 2.6% del PBI en promedio",
                            "la razón baja hasta 19% en 2013",
                        ],
                  fuente=Fuente(10175, "98", 98, "Los niveles de deuda pública bruta y neta respecto del PBI disminuyeron de forma significativa",
                                "44,7 % en 2004 y la baja que sigue")),
    ],
    verificaciones=[
        Verificacion("el Perú se desendeudó en el boom (45%→19%, m64)", _v_disciplina_boom),
        Verificacion("2020: la deuda saltó con el COVID (m64 crisis)", _v_covid_salto),
        Verificacion("bajo la regla de 30 % de 2007 a 2019; sobre ella desde 2020", _v_sostenible),
        Verificacion("ahorrar en el boom dio espacio fiscal (vs m96)", _v_espacio_fiscal),
        Verificacion("(5.9) con los promedios del BCRP y lo que se guardó en activos", _v_dinamica_bcrp),
    ],
    notas=("La aritmética de m64 en el Perú: deuda 45%→19% del PBI en 2004-2013 (g > r y "
           "superávit primario), salto a 34% con el COVID desde una base baja. El superávit de "
           "los años buenos deja espacio para los malos."),
)

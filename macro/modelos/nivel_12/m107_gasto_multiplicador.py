"""simuladores/macro/modelos/nivel_12/m107_gasto_multiplicador.py — gasto público y el multiplicador fiscal (nivel 12).

El multiplicador fiscal (m04: ¿cuánto PBI genera un sol de gasto público?) con datos peruanos, y por qué cuesta
medirlo. El gasto no financiero del gobierno general pasó de 17% del PBI (2006) a 24% en 2020 (COVID) y a cerca de
21% después. La regresión del crecimiento del PBI sobre el del gasto da una pendiente de 0.05: no es el multiplicador,
porque gasto y ciclo se mueven juntos (m106; en 2020 el gasto real creció 10% y el PBI cayó 11%). La estimación
identificada para el Perú es de Sánchez y Galindo (2013, p. 27): 0.48-0.62 con brecha de producto positiva,
1.25-1.35 con brecha negativa y 1.20 en el modelo lineal. No hay un número único.

Procedencia: datos BCRP PN02207FM (gasto no financiero del gobierno general, mensual→anual) y PM04946AA (PBI nominal);
crecimiento real deflactando por el deflactor implícito (PBI nominal/PBI real 2007). Los rangos del multiplicador son
de Sánchez y Galindo (2013), no se estiman aquí; la pendiente 0.05 sí es del dato.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config


def _series():
    anos, gasto, pbin = _datos_bcrp.alinear("gasto_gg", "pbi_nominal")
    _, _, pbisoles = _datos_bcrp.alinear("gasto_gg", "pbi_soles")
    gasto_real = gasto / (pbin / pbisoles)              # deflactor implícito (base 2007)
    gg = np.diff(gasto_real) / gasto_real[:-1] * 100     # crecimiento real del gasto
    share = gasto / pbin * 100                           # gasto como % del PBI
    ax = anos[1:].astype(int)
    gmap = dict(zip(*[[int(a) for a in _datos_bcrp.serie("pbi_var", anual=True)[0]],
                      list(_datos_bcrp.serie("pbi_var", anual=True)[1])]))
    gpbi = np.array([gmap[a] for a in ax])
    return anos, share, ax, gg, gpbi


def _naive(gg, gpbi):
    _, b, _ = _datos_bcrp.ols(gg, gpbi)
    return b


def _impulso20():
    """Impulso fiscal directo de 2020: (G/Y)·Δ%G con G/Y de 2019, el año del que parte la variación."""
    anos, share, ax, gg, gpbi = _series()
    return float(share[list(anos).index(2019)] / 100 * gg[list(ax).index(2020)])


def _curvas(p):
    anos, share, ax, gg, gpbi = _series()
    b = _naive(gg, gpbi)
    k = p["multiplicador"]
    return {"lineas": {"gasto público (% del PBI)": (anos, share, config.VERDE),
                       "crecimiento del PBI (%)": (ax.astype(float), gpbi, config.AZUL2)},
            "puntos": [(2020.0, float(share[list(anos).index(2020)]),
                        "2020: gasto 24% del PBI (estímulo COVID)")],
            "anotacion": (f"gasto (PN02207FM) vs PBI (PN01728AM)\n"
                          f"multiplicador ingenuo (regresión) = {b:.2f} — sesgado (m106)\n"
                          f"identificado (Sánchez y Galindo): 0.48-0.62 y 1.25-1.35; supuesto k = {k:.1f}")}


def _resultados(p):
    anos, share, ax, gg, gpbi = _series()
    b = _naive(gg, gpbi)
    k = p["multiplicador"]
    impulso20 = _impulso20()
    return {"multiplicador ingenuo (regresión, sesgado)": float(b),
            "gasto público 2006 (% PBI)": float(share[0]),
            "gasto público máximo (% PBI)": float(share.max()),
            "gasto público 2020 COVID (% PBI)": float(share[list(anos).index(2020)]),
            "multiplicador supuesto k": float(k),
            "impulso fiscal directo 2020 (pp de demanda)": float(impulso20),
            "efecto total 2020 bajo k (pp)": float(k * impulso20)}


def _ecuaciones_calibradas(p):
    anos, share, ax, gg, gpbi = _series()
    b = _naive(gg, gpbi)
    i20 = list(ax).index(2020)
    s19 = share[list(anos).index(2019)] / 100
    return [f"$b_1 = {b:.2f}$ (la regresión: sesgada, no es el multiplicador)",
            f"$k = dY/dG = {p['multiplicador']:.1f}$",
            f"efecto 2020 $= k\\,(G/Y)\\,\\Delta\\%G = {p['multiplicador']:.1f}\\times{s19:.2f}\\times{gg[i20]:.1f} "
            f"= {p['multiplicador'] * s19 * gg[i20]:.1f}$ pp"]


_P0 = {"multiplicador": 1.2}      # el modelo lineal de la obra (Sánchez y Galindo, 2013, p. 27)


def _v_estado_crecio():
    anos, share, ax, gg, gpbi = _series()
    s20 = float(share[list(anos).index(2020)])
    return share[0] < 18 and s20 > 23, \
        (f"el gasto público pasó de {share[0]:.0f}% del PBI (2006) a {s20:.0f}% en 2020 (estímulo COVID): "
         "el máximo de la muestra, porque el gasto real subió y el PBI cayó")


def _v_naive_sesgado():
    anos, share, ax, gg, gpbi = _series()
    b = _naive(gg, gpbi)
    return b < 0.35, \
        (f"el multiplicador ingenuo (regresión cruda) es {b:.2f}, casi nulo: está sesgado por la "
         "endogeneidad (gasto y ciclo se mueven juntos, m106; en 2020 el gasto subió mientras el PBI caía) — NO es el multiplicador")


_OBRA = {"positiva": (0.48, 0.62), "negativa": (1.25, 1.35), "lineal": 1.20}      # Sánchez y Galindo (2013, p. 27, tabla 8)


def _v_identificado_modesto():
    """La pendiente cruda, con y sin 2020, queda fuera de todos los rangos de la obra; los escenarios, dentro del suyo."""
    anos, share, ax, gg, gpbi = _series()
    cruda = [_naive(gg, gpbi), _naive(gg[ax != 2020], gpbi[ax != 2020])]
    normal = MODELO.escenario("identificado_normal").cambios["multiplicador"]
    a, b = _OBRA["positiva"]
    return max(cruda) < a <= normal <= b < 1, \
        (f"la regresión da {cruda[0]:.2f} ({cruda[1]:.2f} sin 2020), por debajo de {a}-{b}, lo que Sánchez y Galindo (2013, "
         f"p. 27) estiman con brecha positiva; el escenario usa {normal}")


def _v_condicional():
    """El efecto de 2020 por otra cuenta (soles de 2007: ΔG sobre el PBI de 2019, por k) y los dos rangos, que no se tocan."""
    anos, gasto, pbin = _datos_bcrp.alinear("gasto_gg", "pbi_nominal")
    _, _, real = _datos_bcrp.alinear("gasto_gg", "pbi_soles")
    G = gasto * real / pbin
    i = list(anos).index(2020)
    directo = 100 * float(G[i] - G[i - 1]) / float(real[i - 1])
    efecto = {k: _resultados({"multiplicador": k})["efecto total 2020 bajo k (pp)"] for k in (0.48, 0.62, 1.20, 1.25, 1.35)}
    recesion = MODELO.escenario("recesion_zlb").cambios["multiplicador"]
    a, b = _OBRA["negativa"]
    ok = all(abs(v - k * directo) < 1e-9 for k, v in efecto.items()) and efecto[0.62] < efecto[1.20] < efecto[1.25] \
        and a <= recesion <= b
    return ok, (f"el impulso de 2020, {directo:.1f} pp, suma {efecto[0.48]:.1f}-{efecto[0.62]:.1f} con brecha positiva y "
                f"{efecto[1.25]:.1f}-{efecto[1.35]:.1f} con negativa; el lineal, {efecto[1.20]:.1f}, queda entre los dos")


def _cifras():
    """Las cifras del texto, del dato."""
    anos, share, ax, gg, gpbi = _series()
    return {"b": _naive(gg, gpbi), "imp": _impulso20(), "s19": float(share[list(anos).index(2019)]) / 100,
            "gg20": float(gg[list(ax).index(2020)])}


_C = _cifras()


MODELO = Modelo(
    id="m107", nivel=12,
    nombre="Gasto público → multiplicador fiscal (BCRP)",
    xlabel="Año", ylabel="Porcentaje (%)",
    parametros=[
        Parametro("multiplicador", _P0["multiplicador"], 0.0, 2.0, 0.1, "Multiplicador fiscal supuesto (k)",
                  grupo="análisis", definicion=("¿cuánto PBI por sol de gasto? El ingenuo, 0.05; con brecha positiva "
                         "0.48-0.62, con brecha negativa 1.25-1.35")),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Cuánto PBI genera un sol de gasto público en el Perú — y por qué la "
                  f"respuesta ingenua ({_C['b']:.2f}) es tan errada?"),
        variables=[
                      ("G_t", "gasto no financiero del gobierno general, % del PBI (BCRP PN02207FM)"),
                      ("k", "multiplicador fiscal: PBI generado por sol de gasto (m04)"),
                      ("ingenuo e identificado", f"{_C['b']:.2f} (sesgado) vs 0.48-0.62 y 1.25-1.35 según la brecha"),
                  ],
        derivacion=[
                       "b_1 = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sum (x_i-\\bar x)^2} = " + f"{_C['b']:.2f}",
                       "k = dY/dG \\;\\Rightarrow\\; dY = k\\,dG",
                       "\\frac{dY}{Y} = k\\,\\frac{G}{Y}\\,\\frac{dG}{G}",
                       "2020: \\;\\frac{G}{Y}\\,\\Delta\\%G = " + f"{_C['s19']:.3f}\\times {_C['gg20']:.1f} = {_C['imp']:.1f}" + "\\;pp",
                   ],
        contexto=("El multiplicador fiscal —cuánto producto genera cada sol de gasto público "
                  "(m04)— es difícil de medir, y este modelo muestra por qué con datos "
                  "peruanos. El gasto no financiero del gobierno general creció de 17% del PBI "
                  "en 2006 a un pico de 24% en 2020, el año del COVID, y bajó a cerca de 21%. "
                  "La tentación es medir el multiplicador directamente: regresar el "
                  f"crecimiento del PBI sobre el del gasto. Se obtiene {_C['b']:.2f}, como si un sol de "
                  "gasto generara cinco céntimos de producto. Ese número no es el "
                  "multiplicador: está sesgado por la misma endogeneidad de m106, porque el "
                  "gasto y el ciclo se mueven juntos y la regresión no los separa. El caso "
                  "extremo es 2020: el gasto real creció 10% mientras el PBI caía 11%; el "
                  "gasto respondía a la caída, no la causaba. Para medirlo hay que encontrar "
                  "cambios del gasto que no respondan al ciclo (un SVAR, m70). Sánchez y "
                  "Galindo (2013) lo hacen para el Perú de 1980 a 2011 y encuentran que "
                  "depende del estado de la economía: 0.48-0.62 con brecha de producto "
                  "positiva, 1.25-1.35 con brecha negativa y 1.20 en el modelo lineal. La "
                  "misma obra reúne los factores que lo mueven: es menor con más apertura "
                  "comercial y financiera, y mayor en recesión, con tasas bajas y con acomodo "
                  "monetario. No existe un solo multiplicador: existe un rango que depende del "
                  "estado de la economía."),
        autores=("Datos: BCRP (PN02207FM gasto no financiero, PM04946AA PBI nominal, PN01728AM "
                 "PBI var%); el multiplicador: m04; su medición en el Perú: Sánchez y Galindo "
                 "(2013); la identificación: m70. Los rangos son de la obra, no se estiman "
                 "aquí."),
        supuestos=[
                      ("El multiplicador ingenuo (regresión de g sobre Δgasto) se muestra para "
                       "REFUTARLO: está sesgado por endogeneidad (m106), no es una estimación "
                       "válida."),
                      ("Los rangos 0.48-0.62 y 1.25-1.35 son de Sánchez y Galindo (2013, p. "
                       "27); estimarlos exige variación exógena del gasto y un diseño de "
                       "identificación."),
                      ("El impulso fiscal y el efecto bajo k son ILUSTRATIVOS (share × "
                       "crecimiento real del gasto, × k): dan orden de magnitud, no una "
                       "contabilidad estructural del multiplicador."),
                  ],
        ecuaciones=[
            Ecuacion("b_1 = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sum (x_i-\\bar x)^2}, \\quad b_0 = \\bar y - b_1\\bar x",
                     "la regresión por mínimos cuadrados",
                     f"el crecimiento contra el del gasto: {_C['b']:.2f}, un número que no es el multiplicador.",
                     fuente=Fuente(715, "443", 467, "Utilizamos el cálculo diferencial para obtener los estimadores de los coeficientes que minimizan",
                                   "b1 = Σ(xi − x̄)(yi − ȳ)/Σ(xi − x̄)²"), numero="s. n.",
                     relacion="literal",
                     notacion="x → crecimiento real del gasto; y → crecimiento del PBI"),
            Ecuacion("k = \\frac{dY_t}{dG_t}",
                     "el multiplicador de impacto",
                     "cuántos soles sube el PBI por cada sol más de gasto, con el resto igual.",
                     fuente=Fuente(11067, "7", 7, "cambio del nivel del gasto de gobierno y",
                                   "dY/dG, multiplicador de impacto"), numero="s. n.",
                     relacion="literal",
                     notacion="k: el multiplicador supuesto"),
            Ecuacion("efecto = k\\cdot\\frac{G}{Y}\\cdot\\Delta\\%G",
                     "del gasto al PBI",
                     "el impulso es lo que pesa el gasto por lo que crece; el multiplicador lo vuelve PBI.",
                     fuente=Fuente(11067, "7", 7, "cambio del nivel del gasto de gobierno y",
                                   "dY/dG"), numero="s. n.",
                     relacion="algebra",
                     pasos="dY = k·dG; dividiendo entre Y, dY/Y = k·(G/Y)·(dG/G)"),
        ],
        intuicion=("Este modelo es una advertencia y una calibración. La advertencia: quien "
                   "dice que el gasto público no sirve porque no correlaciona con el "
                   "crecimiento está midiendo mal; la respuesta del gasto al ciclo (m106) "
                   "sesga la correlación cruda. La calibración: el multiplicador peruano "
                   f"estimado no es {_C['b']:.2f}, y tampoco es uno solo. Con la economía por encima de "
                   "su potencial, cada sol de gasto suma unos 0.5 soles; con la economía por "
                   "debajo, unos 1.3. El gasto rinde más cuando hay recursos ociosos. En 2020 "
                   f"el impulso directo fue de {_C['imp']:.1f} puntos del PBI y, con k = 1.2, el del modelo lineal, aporta {1.2 * _C['imp']:.1f}: "
                   "mucho, y aun así pequeño frente a una caída de 11%. El deslizador k deja "
                   "poner el multiplicador que se crea y ver el efecto: el número correcto "
                   "depende del estado, y la correlación cruda no lo da."),
        equilibrio=("No hay equilibrio que resolver: es el contraste entre la pendiente cruda "
                    f"({_C['b']:.2f}, sesgada, m106) y el multiplicador identificado, que depende del "
                    "estado (0.48-0.62 con brecha positiva, 1.25-1.35 con brecha negativa). El "
                    "deslizador k deja explorar el supuesto."),
        limitaciones=[
                         ("No se ESTIMA el multiplicador: se refuta el ingenuo (sesgado) y se "
                          "cita el rango identificado de Sánchez y Galindo (2013) — estimarlo "
                          "exige un diseño de identificación fuera de este modelo ilustrativo."),
                         ("Muestra corta y anual (gasto desde 2006): la obra usa datos "
                          "trimestrales de 1980 a 2011; aquí se ilustra el concepto, no se "
                          "produce una cifra oficial."),
                         ("El multiplicador agregado esconde heterogeneidad: este nivel no "
                          "separa la inversión de las transferencias ni de las remuneraciones."),
                     ],
        evolucion=("Cierra el corazón del bloque fiscal: m106 mostró la endogeneidad con la "
                   "inversión pública, m107 la lleva al multiplicador y su rango condicional "
                   "(m70), y m108 pasa a la deuda que financia este gasto y su sostenibilidad "
                   "(m64). Junto con m91 (gasto productivo) y m70 (cómo se mide), completa la "
                   "política fiscal del laboratorio con datos peruanos."),
        fuentes=[Fuente(9910, "343", 367, "El debate terminó conociéndose como el debate sobre los multiplicadores fiscales",
                        "que el multiplicador no es un número único"),
                 Fuente(11067, "9", 9, "Factores que inciden en la magnitud del multiplicador fiscal",
                        "menor con apertura; mayor en recesión y con acomodo monetario"),
                 Fuente(11067, "26", 26, "tamaño del multiplicador es más grande en épocas de bajo crecimiento",
                        "el multiplicador depende del estado"),
                 Fuente(247, "438", 439, "multiplier of one is about right. This requires",
                        "una lectura del multiplicador en otra economía")],
        graficos=[FuenteGrafica("reproduce", Fuente(10258, "95", 97, "GASTO NO FINANCIERO Y FORMACIÓN BRUTA DE CAPITAL DEL GOBIERNO GENERAL",
                                       "el gasto en % del PBI"),
                                "Gráfico 46",
                                ejes="año en abscisas; % del PBI en ordenadas",
                                como="La serie del gasto en % del PBI (línea, desde 2004); se añade el crecimiento "
                                     "del PBI y no va la formación de capital.")],
        referencias=[],
    ),
    escenarios=[
        Escenario("naive_enganoso", f"un multiplicador casi nulo (k=0.1), como el que sugiere la regresión ({_C['b']:.2f})",
                  {"multiplicador": 0.1},
                  (f"la regresión cruda da {_C['b']:.2f}: con k = 0.1 el impulso de 2020 casi no movería "
                   f"el PBI ({0.1 * _C['imp']:.1f} pp). No mide el efecto del gasto: mezcla la respuesta del "
                   "gasto al ciclo (m106). El error de leer causalidad en una correlación."),
                  cadena=[
                            "regresar PBI sobre gasto (crudo)",
                            f"sale {_C['b']:.2f}, casi nulo",
                            "es endogeneidad: en 2020 el gasto sube y el PBI cae (m106)",
                            "NO es el multiplicador — es sesgo",
                        ],
                  fuente=Fuente(11067, "9", 9, "autoridad fiscal no puede reaccionar contemporáneamente a movimientos en el PBI",
                                "sin identificar, la regresión no mide el efecto")),
        Escenario("identificado_normal", "el multiplicador con brecha de producto positiva (k=0.5)",
                  {"multiplicador": 0.5},
                  ("Sánchez y Galindo (2013) estiman 0.48-0.62 para el Perú cuando la brecha "
                   f"es positiva: con k = 0.5, el impulso de {_C['imp']:.1f} puntos suma {0.5 * _C['imp']:.1f} al PBI. "
                   "Positivo pero menor que uno."),
                  cadena=[
                            "identificar el gasto que no responde al ciclo (m70)",
                            "con brecha positiva, k entre 0.48 y 0.62",
                            f"{_C['imp']:.1f} pp de impulso suman {0.5 * _C['imp']:.1f} pp de PBI",
                            "positivo pero menor que uno",
                        ],
                  fuente=Fuente(11067, "27", 27, "Multiplicador Fiscal Asimétrico en el Perú",
                                "0,48-0,62 con brecha positiva")),
        Escenario("recesion_zlb", "el multiplicador en recesión (k>1)",
                  {"multiplicador": 1.3},
                  ("con brecha negativa la obra estima 1.25-1.35: el gasto rinde más justo "
                   "cuando más se necesita. Con k = 1.3, dentro de ese rango, el "
                   f"impulso de 2020 suma {1.3 * _C['imp']:.1f} puntos."),
                  cadena=[
                            "recesión: brecha de producto negativa",
                            "hay recursos ociosos",
                            "el multiplicador sube por encima de 1 (1.25-1.35)",
                            "el mismo gasto rinde más del doble que con brecha positiva",
                        ],
                  fuente=Fuente(11067, "27", 27, "Multiplicador Fiscal Asimétrico en el Perú",
                                "1,25-1,35 con brecha negativa")),
    ],
    verificaciones=[
        Verificacion("el gasto público creció y saltó en el COVID (24%)", _v_estado_crecio),
        Verificacion("el multiplicador ingenuo (casi nulo) está sesgado (m106)", _v_naive_sesgado),
        Verificacion("el crudo queda bajo el rango de la obra; el escenario, dentro", _v_identificado_modesto),
        Verificacion("el efecto depende del estado: los dos rangos no se tocan (m70)", _v_condicional),
    ],
    notas=(f"El multiplicador ingenuo ({_C['b']:.2f}) está sesgado por endogeneidad (m106); el "
           "identificado depende del estado: 0.48-0.62 con brecha positiva y 1.25-1.35 con "
           "brecha negativa (Sánchez y Galindo, 2013). No hay número único."),
)

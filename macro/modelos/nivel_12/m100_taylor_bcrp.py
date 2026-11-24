"""simuladores/macro/modelos/nivel_12/m100_taylor_bcrp.py — regla de Taylor del BCRP, estimada con datos (nivel 12).

m38 (regla de Taylor) CONTRASTADA con la conducta del BCRP. Se regresa la tasa
de referencia (PD04722MM) sobre la inflación (PN01273PM): una regla de Taylor
CRUDA. El coeficiente sobre la inflación es 0.55, MENOR que 1, y parece violar
el principio de Taylor (m38: 1+φ_π>1). Esa regresión no identifica la regla:
OMITE la brecha del producto (m16/m98) y la inflación ESPERADA, usa promedios
anuales y solo 21 años. Un control simple no basta para corregirla: al añadir
la brecha de m98 el coeficiente queda en 0.51. El modelo enseña a no leer un
coeficiente crudo como si fuera la regla.

Procedencia: datos BCRP PD04722MM (tasa referencia) y PN01273PM (IPC 12m),
muestra 2004-2024. La regla de Taylor: m38. La regresión es OLS descriptivo, NO
una estimación estructural (regla del pipeline: nunca causalidad automática).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config


def _regresion():
    anos, ipc, tasa = _datos_bcrp.alinear("ipc_12m", "tasa_ref")
    a, b, r2 = _datos_bcrp.ols(ipc, tasa)
    return anos, ipc, tasa, a, b, r2


def _curvas(p):
    anos, ipc, tasa, a, b, r2 = _regresion()
    xs = np.linspace(ipc.min(), ipc.max(), 50)
    # la regla teórica con principio de Taylor (pendiente 1+φ_π>1) para contraste
    b_teorico = 1 + p["phi_pi"]
    a_teorico = p["r_nat"] + (1 - b_teorico) * 2.0            # cruza en la meta
    return {"lineas": {f"regla estimada (pendiente {b:.2f})": (xs, a + b * xs, config.AZUL2),
                       f"principio de Taylor (pendiente {b_teorico:.2f}>1)":
                           (xs, a_teorico + b_teorico * xs, config.ROJO)},
            "puntos": [(float(ipc[i]), float(tasa[i]), "") for i in range(len(ipc))],
            "anotacion": (f"tasa = {a:.2f} + {b:.2f}·inflación (BCRP, R²={r2:.2f})\n"
                          f"pendiente {b:.2f} < 1: parece violar el principio de Taylor;\n"
                          "la regresión cruda omite brecha y expectativas (m38)")}


def _resultados(p):
    anos, ipc, tasa, a, b, r2 = _regresion()
    return {"intercepto estimado (%)": a,
            "coeficiente sobre inflación": b,
            "R² de la regresión cruda": r2,
            "¿aparenta violar Taylor? (b<1)": 1.0 if b < 1 else 0.0,
            "correlación tasa-inflación": _datos_bcrp.correlacion(ipc, tasa),
            "tasa promedio (%)": float(tasa.mean())}


def _ecuaciones_calibradas(p):
    anos, ipc, tasa, a, b, r2 = _regresion()
    return [f"$i_t = {a:.2f} + {b:.2f}\\,\\pi_t$ (OLS crudo, BCRP)",
            f"$R^2 = {r2:.2f}$; la regla de m38: $i_t = \\pi_t + {p['r_nat']:.2f} + {p['phi_pi']:.2f}(\\pi_t - 2)$, pendiente ${1 + p['phi_pi']:.2f}$"]


_P0 = {"phi_pi": 0.5, "r_nat": 2.0}


def _v_regresion_cruda_menor_uno():
    anos, ipc, tasa, a, b, r2 = _regresion()
    return b < 1, \
        (f"la regresión cruda tasa~inflación da pendiente {b:.2f} < 1: parece VIOLAR el "
         "principio de Taylor (m38), pero la regresión cruda no identifica la regla")


def _v_omite_brecha():
    """Con la brecha de m98 en la regresión: el coeficiente múltiple contra el de residuos (Frisch y Waugh), por otra cuenta."""
    from modelos.nivel_12.m98_pib_potencial import _potencial
    c = _cifras()
    _, ipc, tasa, *_ = _regresion()
    _, indice = _datos_bcrp.serie("pbi_indice", anual=True)
    pot = _potencial(indice, 100.0)
    brecha = 100 * (indice - pot) / pot

    def residuo(y):
        a, b, _ = _datos_bcrp.ols(brecha, y)
        return y - a - b * brecha

    fw = _datos_bcrp.ols(residuo(ipc), residuo(tasa))[1]
    return abs(fw - c["b_pi"]) < 1e-9 and abs(c["b_pi"] - c["b"]) < 0.1, \
        (f"con la brecha de m98 la pendiente pasa de {c['b']:.2f} a {c['b_pi']:.2f} (la misma por Frisch y Waugh): la brecha "
         f"omitida no explica la pendiente baja; se correlaciona {_mas(c['corr'])} con la inflación")


def _v_bcrp_mira_adelante():
    """La regresión no es la regla: dos años la sostienen. Se quitan 2022 y 2023, y se quita cada par de años posible."""
    c = _cifras()
    anos, ipc, tasa, *_ = _regresion()
    n = len(anos)
    b = []
    for i in range(n):
        for j in range(i):
            k = np.ones(n, bool)
            k[[i, j]] = False
            b.append(_datos_bcrp.ols(ipc[k], tasa[k])[1])
    ok = c["b_sin"] < c["b"] and c["r2_sin"] < c["r2"] / 2 and max(b) < 1
    return ok, (f"sin 2022 y 2023 la pendiente es {c['b_sin']:.2f} y el R², {c['r2_sin']:.2f} (con ellos, {c['b']:.2f} y "
                f"{c['r2']:.2f}); quitando dos años cualesquiera va de {min(b):.2f} a {max(b):.2f}, siempre menor que 1")


def _v_correlacion_positiva():
    anos, ipc, tasa, a, b, r2 = _regresion()
    return b > 0, \
        (f"pese a todo, la relación es POSITIVA (b={b:.2f}>0): la tasa sube con la "
         "inflación, aunque menos que uno a uno")


def _cifras():
    """Las cifras del texto, del dato: la regresión cruda, la que añade la brecha de m98 y la que quita 2022 y 2023."""
    from modelos.nivel_12.m98_pib_potencial import _potencial
    anos, ipc, tasa, a, b, r2 = _regresion()
    _, indice = _datos_bcrp.serie("pbi_indice", anual=True)
    pot = _potencial(indice, 100.0)
    brecha = 100 * (indice - pot) / pot
    con = np.linalg.lstsq(np.column_stack([np.ones(len(anos)), ipc, brecha]), tasa, rcond=None)[0]
    sin = (anos != 2022) & (anos != 2023)
    _, b_sin, r2_sin = _datos_bcrp.ols(ipc[sin], tasa[sin])
    return {"b": b, "r2": r2, "b_pi": con[1], "b_brecha": con[2], "corr": _datos_bcrp.correlacion(ipc, brecha),
            "b_sin": b_sin, "r2_sin": r2_sin}


def _mas(v, d=2):
    """Con signo y con el menos tipográfico, como va en el texto."""
    return f"{v:+.{d}f}".replace("-", "−")


_C = _cifras()


MODELO = Modelo(
    id="m100", nivel=12,
    nombre="Regla de Taylor del BCRP (datos)",
    xlabel="Inflación (%)", ylabel="Tasa de referencia (%)",
    parametros=[
        Parametro("phi_pi", _P0["phi_pi"], 0.1, 1.5, 0.1, "φ_π teórico (contraste)", grupo="teoría",
                  definicion="el principio de Taylor exige 1+φ_π>1 (m38)"),
        Parametro("r_nat", _P0["r_nat"], 1, 4, 0.25, "Tasa natural r* (contraste)", grupo="teoría", unidad="%",
                  definicion="tasa real neutral de la regla de contraste"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Sigue el BCRP una regla de Taylor — y qué se puede concluir de una regresión cruda "
         "que da una pendiente menor que uno?"),
        variables=[
            ("i_t", "tasa de referencia del BCRP (PD04722MM)"),
            ("π_t", "inflación (PN01273PM)"),
            ("b_1 < 1", "el resultado crudo que PARECE violar el principio de Taylor"),
        ],
        derivacion=[
            "b_1 = \\frac{\\sum(\\pi_t-\\bar\\pi)(i_t-\\bar i)}{\\sum(\\pi_t-\\bar\\pi)^2}, \\quad b_0 = \\bar i - "
            "b_1\\bar\\pi",
            "i_t = \\pi_t + r^* + \\phi_\\pi(\\pi_t-\\pi^*) + \\phi_y\\,brecha_t \\quad (m38)",
            "\\frac{\\partial i_t}{\\partial \\pi_t} = 1+\\phi_\\pi > 1 \\quad si\\; \\phi_\\pi > 0",
        ],
        contexto=("La regla de Taylor (m38) dice que un buen banco central sube la tasa MÁS que uno a "
         "uno con la inflación (el principio de Taylor: el coeficiente sobre π supera 1, para "
         "que la tasa REAL suba y estabilice). Cuando regresamos la tasa de referencia del "
         f"BCRP sobre la inflación con datos anuales de 2004-2024, la pendiente es {_C['b']:.2f}, con R²"
         f" de {_C['r2']:.2f}: menor que 1, como si el BCRP violara el principio. Concluirlo sería "
         "apresurado, porque la regresión cruda no es la regla: (1) omite la brecha del "
         "producto (m16/m98), a la que la regla de m38 también responde; (2) usa la inflación "
         "observada, y en un régimen de metas la tasa mira a la esperada (m40); (3) son "
         "promedios anuales y 21 observaciones. ¿Basta corregir lo primero? No: al añadir la "
         f"brecha de m98 (λ = 100), el coeficiente de la inflación queda en {_C['b_pi']:.2f} y el de la "
         f"brecha en {_C['b_brecha']:.2f}; la brecha omitida no explica aquí la pendiente baja, porque casi no "
         f"se correlaciona con la inflación anual ({_mas(_C['corr'])}). Las otras dos quedan sin probar. La "
         "lección es la del pipeline de datafw: no leer un coeficiente crudo como causal ni "
         "como la regla, preguntar qué se omitió y, cuando se puede, probarlo."),
        autores=("Datos: BCRP (PD04722MM, PN01273PM); la regla: Taylor (m38), por Blanchard; la figura"
         " de la tasa contra la inflación, por la obra citada en el gráfico."),
        supuestos=[
            "La regresión es OLS DESCRIPTIVO de tasa sobre inflación: NO es una estimación estructural "
            "de la regla del BCRP.",
            "El coeficiente crudo puede estar SESGADO por omitir la brecha (m98) y usar la inflación "
            "observada en vez de la esperada (m40).",
            "La regla de contraste se dibuja con brecha cero y meta de 2%.",
        ],
        ecuaciones=[
            Ecuacion("b_1 = \\frac{\\sum (x_i-\\bar x)(y_i-\\bar y)}{\\sum (x_i-\\bar x)^2}, \\quad b_0 = \\bar y - b_1\\bar x",
                     "la regresión por mínimos cuadrados",
                     f"la recta de mejor ajuste entre la inflación y la tasa de referencia: pendiente {_C['b']:.2f}, "
                     "menor que uno.",
                     fuente=Fuente(715, "443", 467, "Utilizamos el cálculo diferencial para obtener los estimadores de los coeficientes que minimizan",
                                   "b1 = Σ(xi − x̄)(yi − ȳ)/Σ(xi − x̄)²"), numero="s. n.",
                     relacion="literal",
                     notacion="x → π_t; y → i_t"),
            Ecuacion("R^2 = 1 - \\frac{SCE}{STC}",
                     "el coeficiente de determinación",
                     "qué parte de los movimientos de la tasa acompaña a la inflación.",
                     fuente=Fuente(715, "451", 475, "El coeficiente de determinación de una ecuación de regresión es",
                                   "R² = 1 − SCE/STC"), numero="(12.12)",
                     relacion="literal"),
            Ecuacion("i_t = \\pi_t + r^* + \\phi_\\pi(\\pi_t-\\pi^*) + \\phi_y\\,brecha_t",
                     "la regla bien especificada",
                     "la regla de Taylor: la tasa sube más que la inflación y también responde a la "
                     "brecha; omitirla puede sesgar la pendiente de la regresión.",
                     fuente=Fuente(1052, "600", 601, "una sencilla regla para establecer el tipo de los fondos federales",
                                   "la regla de John Taylor"), numero="s. n.",
                     relacion="literal",
                     notacion="2,0 → r* y π*; 0,5 → φπ y φy; la obra define la brecha con el signo opuesto"),
        ],
        intuicion=("Un coeficiente crudo puede contar una historia falsa si la especificación está mal, "
         f"y también puede ser verdadero: la regresión sola no lo distingue. El {_C['b']:.2f} dice que, "
         "en promedios anuales, un punto más de inflación vino con poco más de medio punto más"
         " de tasa. No dice cuánto habría subido la tasa ante un punto más de inflación "
         "ESPERADA, ni con la brecha dada. Lo primero que pide la regla del pipeline es "
         "nombrar lo omitido; lo segundo, medir si importa. Con la brecha de m98 importa poco "
         f"({_C['b_pi']:.2f}). Por eso este modelo no concluye que el BCRP sea laxo ni que cumpla el "
         "principio: muestra por qué esta regresión no puede decidirlo. La teoría (niveles 6 y"
         " 8) dice qué regresión haría falta."),
        equilibrio=("La regresión cruda da una relación positiva de pendiente menor que uno (verificado):"
         " la tasa sube con la inflación, pero menos que uno a uno en promedios anuales. La "
         "regla de m38 tiene pendiente 1 + φ_π."),
        limitaciones=[
            "Regresión ilustrativa, NO estructural: no estima la regla del BCRP (eso exige brecha, "
            "expectativas y un modelo como m56).",
            "El sesgo de variable omitida se nombra y no se corrige; con la brecha de m98 la pendiente "
            f"apenas cambia ({_C['b_pi']:.2f}).",
            "Muestra anual corta, de 21 observaciones, y dos pesan mucho: sin 2022 y 2023 la pendiente "
            f"es {_C['b_sin']:.2f} y el R², {_C['r2_sin']:.2f}.",
        ],
        evolucion=("Lleva m38 (Taylor) a los datos peruanos y enseña a desconfiar de las correlaciones "
         "crudas. Prepara m101 (la relación entre tasa e inflación con rezagos) y conecta con "
         "m56 (la regla dentro del modelo completo)."),
        fuentes=[Fuente(1052, "600", 601, "una sencilla regla para establecer el tipo de los fondos federales",
                        "la regla de referencia"),
                 Fuente(1052, "626", 627, "Cuánto debe responder el tipo de interés nominal fijado por el banco central a",
                        "el principio de Taylor del contraste")],
        graficos=[FuenteGrafica("reproduce", Fuente(247, "468", 469, "The Nominal Interest Rate versus Inflation",
                                       "nube de puntos y recta de ajuste"),
                                "Figure 12.1",
                                ejes="inflación en abscisas; tasa nominal en ordenadas",
                                como="La nube de puntos y la recta de mejor ajuste, con datos del Perú; se añade "
                                     "la regla con pendiente mayor que 1.")],
    ),
    escenarios=[
        Escenario("principio_de_taylor", "lo mínimo que pide el principio: φ_π=0.1, pendiente 1.1",
                  {"phi_pi": 0.1},
                  "basta que la pendiente pase de uno para que la tasa real suba con la inflación: aun "
                   f"esa regla mínima (1.1) es el doble de empinada que la regresión cruda ({_C['b']:.2f}).",
                  cadena=[
                      "regla teórica de Taylor (m38)",
                      "pendiente 1+φ_π > 1",
                      "estabiliza (tasa real sube con π)",
                      f"vs la regresión cruda ({_C['b']:.2f})",
                      "la diferencia es lo que falta explicar",
                  ],
                  fuente=Fuente(1052, "629", 630, "debe responder a un aumento de la inflación con una subida incluso mayor del tipo",
                                "pendiente mayor que 1")),
        Escenario("halcon_teorico", "un banco muy duro (φ_π=1.5, pendiente 2.5)",
                  {"phi_pi": 1.5},
                  "una regla muy dura responde 2.5 puntos por cada punto de inflación: más de cuatro "
                   "veces la pendiente de la regresión cruda.",
                  cadena=[
                      "regla dura (φ_π = 1.5)",
                      "pendiente 2.5",
                      "respuesta fuerte a la inflación",
                      "la recta estimada queda muy por debajo",
                      "qué se omite al estimarla importa",
                  ],
                  fuente=Fuente(1052, "598", 599, "el banco central a la desviación de la inflación",
                                "más respuesta a la inflación")),
    ],
    verificaciones=[
        Verificacion("la regresión cruda da pendiente < 1 (dato real)", _v_regresion_cruda_menor_uno),
        Verificacion("la brecha omitida (m98) apenas mueve la pendiente", _v_omite_brecha),
        Verificacion("dos años sostienen el ajuste; la pendiente no llega a 1", _v_bcrp_mira_adelante),
        Verificacion("la relación es positiva (dirección correcta)", _v_correlacion_positiva),
    ],
    notas=(f"Coeficiente {_C['b']:.2f} < 1 en la regresión cruda: no identifica la regla del BCRP. Con la "
     f"brecha de m98, {_C['b_pi']:.2f}."),
)

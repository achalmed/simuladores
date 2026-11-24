"""simuladores/macro/modelos/nivel_11/m82_shock_petrolero.py — shock petrolero (nivel 11).

Un salto del precio del petróleo encarece producir: una perturbación de la oferta
(m19, m24). El país es importador; para un exportador el alza es ingreso (m88).
Compara tres respuestas (acomodar, resistir, nada) sobre el modelo DA-OA
dinámico (m52).

Procedencia: Mankiw (1052, pp. 426-429 y cap. 15), en la biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_11 import _episodio
import config


def _episodio_petroleo(p):
    T = int(round(p["T"]))
    # el shock de costos entra por la oferta, con persistencia
    s = _episodio.pulso(T, 2, p["shock_precio"], decae=p["decae"])
    # la respuesta de política entra por la demanda (acomodar>0, resistir<0)
    d = _episodio.pulso(T, 2, p["respuesta"], decae=p["decae"])
    t, pi, Y = _episodio.simular(d, s, p["alpha"], p["lam"])
    return t, pi, Y, d, s


def _curvas(p):
    t, pi, Y, d, s = _episodio_petroleo(p)
    return {"lineas": {"brecha $Y_t - Y^*$ (%)": (t, Y - 100.0, config.AZUL2),
                       "inflación $\\pi_t$ (%)": (t, pi, config.ROJO),
                       "cero": (t, np.zeros(len(t)), config.GRIS)},
            "anotacion": (f"shock de precio {p['shock_precio']:+.1f} desde $t{{=}}2$\n"
                          f"respuesta {p['respuesta']:+.1f} "
                          f"({'acomodar' if p['respuesta'] > 0 else 'resistir' if p['respuesta'] < 0 else 'pasiva'})\n"
                          f"π pico {float(pi.max()):.1f}% · Y mín {float(Y.min()):.1f}: estanflación")}


def _resultados(p):
    t, pi, Y, d, s = _episodio_petroleo(p)
    return {"pico de inflación (%)": float(pi.max()),
            "caída de producto (índice)": float(Y.min()) - 100,
            "desempleo Okun (Δu máx)": float(_episodio.okun(Y).max()),
            "π final": float(pi[-1]),
            "Y final": float(Y[-1]),
            "área de estanflación (π×|ΔY|)": float(pi.max() * abs(Y.min() - 100))}


def _ecuaciones_calibradas(p):
    return [f"$s_t = {p['shock_precio']:+.1f}$ (costos energía) decae a {1 - p['decae']:.2f}",
            f"respuesta $d_t = {p['respuesta']:+.1f}$"]


_P0 = {"shock_precio": 3.0, "respuesta": 0.0, "decae": 0.25, "alpha": 1.0, "lam": 0.5, "T": 16.0}


def _v_estanflacion():
    t, pi, Y, d, s = _episodio_petroleo(_P0)
    return float(pi.max()) > 2.0 and float(Y.min()) < 100, \
        (f"π sube ({float(pi.max()):.1f}%) Y Y cae ({float(Y.min()):.1f}): la estanflación "
         "arquetípica del shock de oferta (m19/m24)")


def _v_acomodar_infla():
    p_nada = dict(_P0, respuesta=0.0)
    p_acom = dict(_P0, respuesta=3.0)
    pi_nada = float(_episodio_petroleo(p_nada)[1].max())
    pi_acom = float(_episodio_petroleo(p_acom)[1].max())
    # "recuperar producto" = elevar el PATH de Y (media), no el mínimo puntual,
    # que la inflación acumulada puede desplazar de período
    Y_acom = float(_episodio_petroleo(p_acom)[2].mean())
    Y_nada = float(_episodio_petroleo(p_nada)[2].mean())
    return pi_acom > pi_nada and Y_acom > Y_nada, \
        (f"acomodar casi no eleva el producto medio ({Y_nada:.2f}→{Y_acom:.2f}): solo retrasa la caída; y la "
         f"inflación sube (π {pi_nada:.1f}→{pi_acom:.1f}%)")


def _v_resistir_recesa():
    p_res = dict(_P0, respuesta=-3.0)
    Y_res = float(_episodio_petroleo(p_res)[2].mean())
    Y_nada = float(_episodio_petroleo(_P0)[2].mean())
    pi_res = float(_episodio_petroleo(p_res)[1].max())
    return Y_res < Y_nada and pi_res < float(_episodio_petroleo(_P0)[1].max()), \
        (f"resistir contiene la inflación (pico {pi_res:.1f}%) y adelanta la recesión (Y medio "
         f"{Y_nada:.2f}→{Y_res:.2f}): no hay respuesta gratis")


def _v_transitorio_vs_persistente():
    pi_trans = float(_episodio_petroleo(dict(_P0, decae=0.6))[1].sum())
    pi_pers = float(_episodio_petroleo(dict(_P0, decae=0.1))[1].sum())
    return pi_pers > pi_trans, \
        (f"la inflación, sumada en los 17 trimestres, es {pi_pers:.0f} puntos si el choque persiste (decae 0.1) y "
         f"{pi_trans:.0f} si se apaga pronto (0.6)")


MODELO = Modelo(
    id="m82", nivel=11,
    nombre="Shock petrolero",
    xlabel="Período $t$ (trimestres)", ylabel="Brecha e inflación (%)",
    parametros=[
        Parametro("shock_precio", _P0["shock_precio"], 0, 6, 0.5, "Salto del precio (costos)",
                  grupo="shock", definicion="alza de costos desde el trimestre 2 (m19)", unidad="pp"),
        Parametro("respuesta", _P0["respuesta"], -4, 4, 0.5, "Respuesta de política",
                  grupo="política", definicion=">0 acomodar (sube la demanda); <0 resistir (la baja)", unidad="u. de índice"),
        Parametro("decae", _P0["decae"], 0.05, 0.7, 0.05, "Velocidad de reversión del shock",
                  grupo="shock", definicion="transitorio (alto) vs persistente (bajo)"),
        Parametro("alpha", _P0["alpha"], 0.3, 2, 0.1, "Dureza de la regla α", grupo="estructura",
                  definicion="cuánto baja la demanda por cada punto de inflación sobre la meta"),
        Parametro("lam", _P0["lam"], 0.2, 1, 0.05, "Pendiente de Phillips λ", grupo="estructura",
                  definicion="puntos de inflación por cada punto de brecha"),
        Parametro("T", _P0["T"], 10, 24, 1, "Trimestres simulados", grupo="experimento", unidad="trimestres",
                  definicion="cuántos trimestres se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué un salto del petróleo sube la inflación Y hunde el producto a la vez — y qué puede hacer la política?",
        variables=[("s_t", "shock de costos energéticos — el insumo universal"),
                   ("Y, π", "estanflación: caen y suben juntos (m24)"),
                   ("respuesta", "acomodar (d>0) o resistir (d<0): el dilema")],
        derivacion=["Y_t = Y^* - \\alpha(\\pi_t-\\pi^*) + d_t, \\qquad \\pi_t = \\pi_{t-1} + \\lambda(Y_t-Y^*) + s_t",
                    "\\pi_t = \\frac{\\pi_{t-1} + \\lambda\\alpha\\pi^* + \\lambda d_t + s_t}{1+\\lambda\\alpha}",
                    "impacto\\;(\\pi_{t-1}=\\pi^*):\\;\\; \\pi_t-\\pi^* = \\frac{s_t + \\lambda d_t}{1+\\lambda\\alpha},"
                    "\\quad Y_t-Y^* = \\frac{d_t - \\alpha s_t}{1+\\lambda\\alpha}"],
        contexto=("El choque petrolero es el ejemplo de perturbación de la oferta "
                  "de los manuales: sube los costos, la oferta agregada se "
                  "desplaza (m19) y llega la estanflación — inflación con "
                  "recesión. Mankiw (1052, pp. 428-429) da los datos de Estados "
                  "Unidos: con el alza del petróleo de 68 % en 1974, la inflación "
                  "pasó de 6.2 a 11.0 % y el paro, de 4.9 % en 1973 a 8.5 % en "
                  "1975; las subidas de 1979 a 1981 repitieron la historia. El "
                  "dilema: acomodar (subir la demanda para sostener el empleo) "
                  "deja más inflación, y resistir profundiza la recesión. Antes "
                  "de Volcker la Fed no subió lo suficiente la tasa (p. 630)."),
        autores=("Mankiw (el modelo DA-OA dinámico y el caso de la OPEP)."),
        supuestos=[
            "El país es IMPORTADOR neto de energía: el shock es puro costo (para exportadores es ingreso, m88).",
            "El shock entra por la oferta (m19); `decae` es cuánto se apaga cada trimestre.",
            "La respuesta de política se resume en un shock de demanda (acomodar/resistir) — el detalle es m56.",
        ],
        ecuaciones=[
            Ecuacion("Y_t = \\bar Y - \\frac{\\alpha\\theta_\\pi}{1+\\alpha\\theta_Y}(\\pi_t-\\pi^*) + \\frac{1}{1+\\alpha\\theta_Y}\\,\\varepsilon_t",
                     "la demanda agregada dinámica",
                     "más inflación lleva al banco central a subir la tasa real y la demanda baja; ε es el "
                     "choque de demanda.",
                     fuente=Fuente(1052, "606", 607, "En palabras, establece que la produc",
                                   "(DAD)"), numero="(DAD)",
                     relacion="literal",
                     notacion="αθπ/(1 + αθY) → α; ε/(1 + αθY) → d"),
            Ecuacion("\\pi_t = \\pi_{t-1} + \\phi\\,(Y_t-\\bar Y) + v_t",
                     "la oferta agregada dinámica",
                     "la inflación de ayer se hereda; la brecha y el choque de costos la mueven.",
                     fuente=Fuente(1052, "608", 609, "En cualquier periodo t, estas ecuaciones determinan conjuntamente dos varia",
                                   "(OAD)"), numero="(OAD)",
                     relacion="literal",
                     notacion="φ → λ; v → s"),
            Ecuacion("\\pi_t = \\frac{\\pi_{t-1} + \\lambda\\alpha\\pi^* + \\lambda d_t + s_t}{1+\\lambda\\alpha}",
                     "la inflación del período",
                     "cada período salen juntas la inflación y la producción: los costos suben π y bajan "
                     "Y; la demanda las mueve en el mismo sentido.",
                     fuente=Fuente(1052, "608", 609, "En cualquier periodo t, estas ecuaciones determinan conjuntamente dos varia",
                                   "(DAD) y (OAD) juntas"), numero="(OAD)",
                     relacion="algebra",
                     pasos="se lleva (DAD) a (OAD): π = π(−1) − λα(π − π*) + λd + s, y se despeja π"),
            Ecuacion("u_t - u_{t-1} = -\\beta\\,(g_{yt}-\\bar g_y)",
                     "la ley de Okun",
                     "si el producto crece menos de lo normal, el desempleo sube.",
                     fuente=Fuente(1093, "230", 263, "Un crecimiento de la producción mayor de lo normal provoca una disminución de la",
                                   "ley de Okun"), numero="[10.3]",
                     relacion="literal",
                     notacion="aquí, en niveles: Δu = −β·brecha, sumando [10.3] desde el potencial, β = 0,4"),
        ],
        intuicion=("El choque encarece producir y la política solo elige entre "
                   "más inflación o menos producto. Como la inflación esperada es "
                   "la de ayer, acomodar solo gana un trimestre: la caída llega "
                   "después, igual de honda (−3.0), y con 6.5 % de inflación en vez "
                   "de 5.0 %. Resistir la deja en 3.5 % y la caída llega a −4.0."),
        equilibrio=("Trayectoria de estanflación que revierte al disiparse el "
                    "choque; la persistencia (decae) decide la inflación acumulada "
                    "(verificado)."),
        limitaciones=[
            "Importador puro: no captura el efecto ingreso de los exportadores (m88).",
            "Un solo canal: el petróleo también afecta vía tipo de cambio y balanza comercial (m43-m46), aquí resumidos en el costo.",
            "Sin efectos de segunda ronda explícitos: la indexación salarial queda resumida en π(t−1) y λ.",
        ],
        evolucion=("Es el choque de oferta puro del nivel. m83 lo repite con "
                   "alimentos, m85 añade el canal "
                   "cambiario (inflación importada), y m88-m89 muestran la cara "
                   "exportadora. El episodio de los 70 completo "
                   "es m93."),
        fuentes=[Fuente(1052, "428", 429, "provocó tanto un aumento de la inflación como un aumento del paro",
                        "el episodio de 1973-1975"),
                 Fuente(1052, "428", 429, "se dice que el banco central acomoda la perturbación de la oferta",
                        "las respuestas de política")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "613", 614, "La respuesta dinámica a una perturbación de la oferta",
                                       "paneles b) y d)"),
                                "Figura 15.7",
                                ejes="tiempo en abscisas; producción e inflación en ordenadas",
                                como="La producción que cae y la inflación que sube y vuelven, en un eje y con la "
                                     "producción como brecha.")],
    ),
    escenarios=[
        Escenario("opep_1973", "shock mayor, de 4, sin respuesta (política pasiva)",
                  {"shock_precio": 4.0, "respuesta": 0.0},
                  "estanflación: la inflación llega a 6.0 % y el producto cae 4.0 %, sin que la "
                  "política elija bando.",
                  cadena=["precio del petróleo salta", "costos de todo suben (m19)",
                          "SRAS a la izquierda", "π↑ con Y↓", "estanflación"],
                  fuente=Fuente(1052, "428", 429, "La subida del precio del petróleo de un 68 por ciento registrada en 1974 fue",
                                "más inflación y más paro")),
        Escenario("acomodar_burns", "el banco central sube la demanda para sostener el empleo",
                  {"shock_precio": 3.0, "respuesta": 3.0},
                  "el producto aguanta el impacto (la caída llega un trimestre después, igual "
                  "de honda) y la inflación sube de 5.0% a 6.5%: acomodar "
                  "deja más inflación.",
                  cadena=["choque + acomodo monetario", "la demanda sube",
                          "Y no cae ese trimestre", "π sube más", "Y cae un trimestre después"],
                  fuente=Fuente(1052, "428", 429, "se dice que el banco central acomoda la perturbación de la oferta",
                                "sube la demanda para sostener el empleo")),
        Escenario("resistir_volcker", "el banco central baja la demanda para frenar los precios",
                  {"shock_precio": 3.0, "respuesta": -3.0},
                  "la inflación llega solo a 3.5 % (5.0 % en la base) al precio de una caída de 4.0 % "
                  "en vez de 3.0 %.",
                  cadena=["shock + apretón monetario", "la demanda se contrae",
                          "π contenida", "Y cae más y antes", "el precio de frenar la inflación"],
                  fuente=Fuente(746, "137", 165, "una política monetaria rígida para combatir la inflación",
                                "la respuesta de 1980-1982")),
        Escenario("shock_transitorio", "salto que revierte rápido (decae 0.6)",
                  {"decae": 0.6},
                  "si el choque se apaga pronto, la inflación sube a 4.1 % en vez de 5.0 % y vuelve antes "
                  "a la meta, sin respuesta de política.",
                  cadena=["choque que se apaga 60 % por trimestre", "los costos bajan enseguida",
                          "π sube menos", "Y cae 2.1 % en vez de 3.0 %", "la regla devuelve π a la meta"],
                  fuente=Fuente(1052, "614", 615, "t y retorna a cero en los periodos posteriores",
                                "un choque de un período y la vuelta a la meta")),
    ],
    verificaciones=[
        Verificacion("estanflación: π↑ y Y↓ juntos", _v_estanflacion),
        Verificacion("acomodar sube algo Y pagando inflación", _v_acomodar_infla),
        Verificacion("resistir contiene π con menos producto", _v_resistir_recesa),
        Verificacion("persistente cuesta más que transitorio", _v_transitorio_vs_persistente),
    ],
    notas="La perturbación de la oferta de manual: la política solo elige entre inflación y producto.",
)

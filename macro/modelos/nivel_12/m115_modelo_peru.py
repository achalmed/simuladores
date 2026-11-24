"""simuladores/macro/modelos/nivel_12/m115_modelo_peru.py — modelo macroeconómico simplificado del Perú (nivel 12).

El cierre del currículo: un modelo estilizado que junta los canales del nivel 12 para que un shock se propague por
todos a la vez.
  • canal externo real (m103/m105/m109/m110): el cobre mueve el crecimiento (IS de Dancourt y Mendoza) y, más aún, el
    ingreso (efecto términos de intercambio, m105);
  • canal externo financiero (m104/m111): el cobre y la FED mueven el sol, por la balanza de pagos (10);
  • precios (m113): el dólar pasa a precios con un traspaso de 0.2 (OA), y la inflación queda cerca de la meta;
  • canal fiscal (m107/m108): el impulso empuja el crecimiento con un multiplicador de 1.2 y mueve la deuda (5.9).
El usuario aplica un shock (cobre, FED, fiscal) y ve responder el crecimiento, el ingreso, la inflación, el sol y la
deuda.

Procedencia: las ecuaciones, de Dancourt y Mendoza (2016) y de los textos citados en la ficha. Tres elasticidades se
calculan del dato (pendientes anuales 2005-2024 del BCRP): cobre→crecimiento (m103), cobre→efecto términos de
intercambio (m105) y cobre→sol (m104); la deuda de partida es la de 2023 (m108). El traspaso, 0.2, es de Dancourt (2016,
p. 11) y el multiplicador, 1.20, el del modelo lineal de Sánchez y Galindo (2013, p. 27). Son ILUSTRATIVOS el
crecimiento tendencial, 4, y la respuesta del sol a la FED, 0.6: el dato anual no la da (pendiente de signo contrario y
R² de 0.01, m111) y (10) solo dice que está entre 0 y 1.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_12 import _datos_bcrp
import config



def _pendientes():
    """Pendientes anuales del dato (2005-2024) sobre la variación del cobre: crecimiento, efecto términos de intercambio y sol."""
    _, cobre, pbi = _datos_bcrp.alinear("cobre", "pbi_var")
    _, real, eti = _datos_bcrp.alinear("pbi_soles", "efecto_ti")
    _, _, sol = _datos_bcrp.alinear("cobre", "tipo_cambio")
    dcobre = 100 * np.diff(cobre) / cobre[:-1]
    ti = 100 * np.diff(eti) / real[:-1]                  # lo que el efecto suma al ingreso, en % del PBI anterior
    dsol = 100 * np.diff(sol) / sol[:-1]
    _, deuda, pbin = _datos_bcrp.alinear("deuda_publica_soles", "pbi_nominal")
    return (_datos_bcrp.ols(dcobre, pbi[1:])[1], _datos_bcrp.ols(dcobre, ti)[1], _datos_bcrp.ols(dcobre, dsol)[1],
            deuda[-1] / pbin[-1])


_G0 = 4.0        # crecimiento tendencial (%) — ilustrativo: el potencial de m97; el medio de 2004-2024 es 4.5 %
_PI0 = 2.0       # inflación meta (%) — m40/m99
_B_COBRE, _INGRESO_TI, _SOL_COBRE, _B0 = (float(v) for v in _pendientes())   # del dato: m103, m105, m104 y m108
_MULT = 1.2      # multiplicador del modelo lineal — Sánchez y Galindo (2013, p. 27; m107): este modelo no distingue estados
_PASS = 0.2      # coeficiente de traspaso — Dancourt (2016, p. 11)
_SOL_FED = 0.6   # FED↑ → sol se deprecia — ilustrativo: en (10) es α18/(α11+α16+α18), entre 0 y 1; el dato no lo da (m111)


def _responder(cobre, fed, fiscal):
    """La economía peruana estilizada responde a tres shocks (síntesis del nivel)."""
    g = _G0 + _B_COBRE * cobre + _MULT * fiscal              # crecimiento (m103, m107)
    ingreso = g + _INGRESO_TI * cobre                         # ingreso: + efecto TdI (m105)
    dsol = _SOL_COBRE * cobre + _SOL_FED * fed                # tipo de cambio (m104, m111)
    inflacion = _PI0 + _PASS * dsol                           # inflación anclada (m113)
    # deuda/PBI: cae con el crecimiento (denominador, m64/m108), sube con déficit
    delta_deuda = (fiscal - _B0 * (g - _G0)) / (1 + _G0 / 100)   # (5.9): déficit extra menos el efecto del crecimiento
    return g, ingreso, inflacion, dsol, delta_deuda


def _curvas(p):
    cobre = np.linspace(-40, 40, 81)                          # barrido del shock de cobre
    g, ing, infl, dsol, _ = _responder(cobre, p["shock_fed"], p["impulso_fiscal"])
    c0 = p["shock_cobre"]
    g0, ing0, infl0, dsol0, _ = _responder(c0, p["shock_fed"], p["impulso_fiscal"])
    return {"lineas": {"crecimiento (%)": (cobre, g, config.AZUL2),
                       "ingreso nacional (%)": (cobre, ing, config.DORADO),
                       "inflación (%)": (cobre, infl, config.ROJO),
                       "depreciación del sol (%)": (cobre, dsol, config.VERDE)},
            "puntos": [(float(c0), float(g0), f"shock cobre {c0:+.0f}%: crecimiento {g0:+.1f}%"),
                       (float(c0), float(ing0), f"ingreso {ing0:+.1f}% (efecto TdI, m105)")],
            "anotacion": ("modelo simplificado del Perú (síntesis m97-m114)\n"
                          "cobre↑ → crecimiento e ingreso ↑ (m103/m105), sol se aprecia (m104)\n"
                          "traspaso 0.2 (m113): la inflación queda cerca de la meta")}


def _resultados(p):
    g, ing, infl, dsol, ddeuda = _responder(p["shock_cobre"], p["shock_fed"], p["impulso_fiscal"])
    return {"crecimiento (%)": float(g),
            "ingreso nacional (%)": float(ing),
            "inflación (%)": float(infl),
            "depreciación del sol (%)": float(dsol),
            "cambio en deuda/PBI (pp)": float(ddeuda),
            "brecha ingreso-crecimiento (pp, efecto TdI)": float(ing - g)}


def _ecuaciones_calibradas(p):
    g, ing, infl, dsol, ddeuda = _responder(p["shock_cobre"], p["shock_fed"], p["impulso_fiscal"])
    c, i, d = p["shock_cobre"], p["shock_fed"], p["impulso_fiscal"]
    return [f"$g = {_G0:.0f} + {_B_COBRE:.3f}\\times({c:.0f}) + {_MULT:.1f}\\times({d:.0f}) = {g:.1f}\\%$; "
            f"$ingreso = {g:.1f} + {_INGRESO_TI:.3f}\\times({c:.0f}) = {ing:.1f}\\%$",
            f"$\\Delta E = {_SOL_COBRE:.3f}\\times({c:.0f}) + {_SOL_FED:.1f}\\times({i:.1f}) = {dsol:+.1f}\\%$",
            f"$\\pi = {_PI0:.0f} + {_PASS:.1f}\\,\\Delta E = {infl:.1f}\\%$",
            f"$\\Delta b = [{d:.0f} - {_B0:.2f}\\,({g:.1f}-{_G0:.0f})]/{1 + _G0 / 100:.2f} = {ddeuda:+.1f}$ pp"]


_P0 = {"shock_cobre": 0.0, "shock_fed": 0.0, "impulso_fiscal": 0.0}


def _v_cobre_crecimiento_ingreso():
    g_boom, ing_boom, _, _, _ = _responder(30, 0, 0)
    g_base, ing_base, _, _, _ = _responder(0, 0, 0)
    return g_boom > g_base and (ing_boom - g_boom) > (ing_base - g_base), \
        (f"un boom del cobre (+30%) sube el crecimiento ({g_base:.1f}→{g_boom:.1f}%) y AÚN MÁS el ingreso "
         f"(brecha ingreso-PBI {ing_boom-g_boom:+.1f}pp): el canal de m103 más el efecto términos de intercambio de m105")


def _v_ancla_inflacion():
    _, _, infl_boom, _, _ = _responder(40, 0, 0)
    _, _, infl_fed, dsol_fed, _ = _responder(0, 3, 0)
    return abs(infl_boom - _PI0) < 0.5 and abs(infl_fed - _PI0) < 0.5 and abs(dsol_fed) > 1, \
        (f"con un traspaso de 0.2, un alza de la FED de 3 pp deprecia el sol {dsol_fed:+.1f}% y deja la "
         f"inflación en {infl_fed:.1f}%; un boom del cobre de 40% la deja en {infl_boom:.1f}%: menos de 0.5 pp de la meta")


def _v_coeficientes_del_dato():
    """Las pendientes contra una regresión por otra vía (polyfit), y la razón de que 0.6 sea ilustrativo: el dato no lo da."""
    anos, cobre, pbi = _datos_bcrp.alinear("cobre", "pbi_var")
    dc = 100 * np.diff(cobre) / cobre[:-1]
    b = float(np.polyfit(dc, pbi[1:], 1)[0])
    _, real, eti = _datos_bcrp.alinear("pbi_soles", "efecto_ti")
    ti = float(np.polyfit(dc, 100 * np.diff(eti) / real[:-1], 1)[0])
    from modelos.nivel_12 import m111_fed_capitales as m111
    _, fed, _, sol = m111._series()
    _, b_fed, r2_fed = _datos_bcrp.ols(np.diff(fed), 100 * np.diff(sol) / sol[:-1])
    ok = abs(b - _B_COBRE) < 1e-9 and abs(ti - _INGRESO_TI) < 1e-9 and r2_fed < 0.05 and 0 < _SOL_FED < 1
    return ok, (f"cobre→crecimiento {b:.3f}, cobre→ingreso {ti:.3f} y cobre→sol {_SOL_COBRE:.3f}, del dato; la pendiente anual "
                f"del sol en la FED es {b_fed:+.2f} con R² de {r2_fed:.2f}: no sirve para fijar 0.6, que es ilustrativo")


def _v_fed_deprecia_sol():
    _, _, _, dsol_fed, _ = _responder(0, 3, 0)
    _, _, _, dsol_cobre, _ = _responder(30, 0, 0)
    return dsol_fed > 1 and dsol_cobre < 0, \
        (f"+3pp de la FED deprecian el sol {dsol_fed:+.1f}% (m111) y +30% de cobre lo mueven {dsol_cobre:+.1f}% "
         f"(m104): los signos de (10), con 0.6 ilustrativo")


def _v_disciplina_deuda():
    _, _, _, _, dd_crece = _responder(30, 0, 0)          # boom sin gastarlo: deuda baja
    _, _, _, _, dd_gasta = _responder(0, 0, 5)           # impulso fiscal: deuda sube
    return dd_crece < 0 and dd_gasta > 0, \
        (f"la aritmética de m64/m108: crecer sin gastar el boom BAJA la deuda ({dd_crece:+.1f}pp), gastar la SUBE "
         f"({dd_gasta:+.1f}pp) — la baja de los años buenos deja margen para los malos (m108)")


# las respuestas que cita el texto: (g, ingreso, inflación, sol, deuda) de cada escenario
_S, _F, _E, _T = _responder(30, 0, 0), _responder(0, 3, 0), _responder(0, 0, 4), _responder(-30, 2, 2)


MODELO = Modelo(
    id="m115", nivel=12,
    nombre="Modelo macroeconómico simplificado del Perú (síntesis)",
    xlabel="Shock del precio del cobre (%)", ylabel="Respuesta (%)",
    parametros=[
        Parametro("shock_cobre", _P0["shock_cobre"], -40, 40, 5, "Shock del precio del cobre (%)",
                  grupo="shock externo", definicion="cambio del precio del cobre (m103/m105/m110)", unidad="%"),
        Parametro("shock_fed", _P0["shock_fed"], -3, 3, 0.5, "Shock de la tasa de la FED (pp)",
                  grupo="shock externo", definicion="cambio de la tasa de la FED (m111): + deprecia el sol",
                  unidad="pp"),
        Parametro("impulso_fiscal", _P0["impulso_fiscal"], -3, 5, 1, "Impulso fiscal (pp del PBI)",
                  grupo="política", definicion="gasto público extra: empuja el crecimiento (m107) y la deuda (m108)",
                  unidad="% del PIB"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si tuvieras que explicar la macroeconomía del Perú en un solo modelo, ¿cuál sería — y qué shocks lo mueven?",
        variables=[
                      ("shock de cobre", "el cambio del precio del cobre (m103/m105/m110)"),
                      ("shock de la FED", "el cambio de la tasa externa (m111)"),
                      ("impulso fiscal", "la política doméstica (m107/m108)"),
                      ("g, ingreso, π, sol, deuda", "las respuestas"),
                  ],
        derivacion=[
                       ("L = k\\,[\\beta_0 + \\beta_1 P^* - \\alpha_4 i - (\\alpha_1-\\alpha_4)i^* + "
                        "DF^M] \\quad (IS)"),
                       ("i\\;dada,\\; \\alpha_1=\\alpha_4: \\; \\Delta L = k\\beta_1\\,\\Delta P^* + "
                        "k\\,\\Delta DF^M \\Rightarrow g = g_0 + " + f"{_B_COBRE:.3f}" + "\\,\\Delta cobre + " + f"{_MULT:.1f}" + "\\,fiscal"),
                       "ingreso = g + ti = g + " + f"{_INGRESO_TI:.3f}" + "\\,\\Delta cobre",
                       "\\Delta E = " + f"{_SOL_COBRE:.3f}" + "\\,\\Delta cobre + 0.6\\,\\Delta i^*",
                       ("P = \\alpha_{14}E + \\alpha_{15}(L-L_P),\\; brecha\\;dada \\Rightarrow \\pi "
                        "= \\pi_0 + 0.2\\,\\Delta E"),
                       "\\Delta b = \\frac{d - b\\,(g-g_0)}{1+g_0} \\quad (5.9)",
                   ],
        contexto=("Este modelo cierra el currículo macro: junta en un sistema los canales que "
                  "el nivel 12 trabajó con datos. Las ecuaciones de la actividad, los precios "
                  "y el tipo de cambio son las de Dancourt y Mendoza (2016) para el Perú. El "
                  "canal externo REAL (m103, m105, m109, m110): el precio del cobre mueve el "
                  "crecimiento y, más aún, el INGRESO nacional, porque una mejora de los "
                  "términos de intercambio eleva el poder de compra por encima de la "
                  "producción. El canal externo FINANCIERO (m104, m111): el cobre trae dólares "
                  "y aprecia el sol; un alza de la tasa externa los saca y lo deprecia. Los "
                  "PRECIOS (m113): el dólar pasa a precios con un traspaso de 0.2, de modo que "
                  "una depreciación de 2% suma 0.4 puntos de inflación. El canal FISCAL (m106, "
                  "m107, m108): el gasto empuja el crecimiento con el multiplicador del "
                  "modelo lineal (1.2) y mueve la deuda según la aritmética de m64. Y la ESTRUCTURA (m112): un "
                  "sector de mucho valor y poco empleo, que hace que el corto plazo dependa de "
                  "precios que el país no controla. Al mover los tres shocks emerge el "
                  "diagnóstico de la obra: un choque externo adverso —cae el precio de las "
                  "materias primas o sube la tasa externa— es a la vez de demanda y de oferta, "
                  "y la política fiscal puede contrarrestar el primero a costa de deuda. El "
                  "reto que el modelo no resuelve es diversificar (m112)."),
        autores=("Dancourt y Mendoza (2016) para la IS, la OA y la balanza de pagos; Dancourt "
                 "(2016) para el traspaso; las ecuaciones del ingreso y de la deuda, de "
                 "Calibre 182. Integra las relaciones de m97-m114 con calibración didáctica, "
                 "no con una estimación conjunta."),
        supuestos=[
                      ("Modelo de SÍNTESIS, no una estimación conjunta: las pendientes del "
                       "cobre son las del dato anual, sin controles (m103-m105), y el "
                       "multiplicador (1.2) y el traspaso (0.2), los de las obras citadas."),
                      ("ILUSTRATIVOS: el crecimiento tendencial (4) y la respuesta del sol a la "
                       "FED (0.6). En (10) esa respuesta es α18/(α11+α16+α18), entre 0 y 1, y el "
                       "dato no la da: año a año el sol no sigue a la FED (m111)."),
                      "Relaciones lineales y estáticas: sin dinámicas, rezagos ni no-linealidades.",
                      ("La tasa de interés local y la brecha de los precios se toman como "
                       "dadas: la inflación solo se mueve por el dólar."),
                  ],
        ecuaciones=[
            Ecuacion("L = k\\,[\\beta_0 + \\beta_1 P^* - \\alpha_4 i - (\\alpha_1-\\alpha_4)i^* + DF^M]",
                     "la actividad: la IS",
                     "el precio de las materias primas y el déficit mueven la actividad, con el "
                     "multiplicador.",
                     fuente=Fuente(1159, "7", 12, "económica, medida por el empleo agregado, depende de un multiplicador keynesiano",
                                   "la IS y sus determinantes"), numero="(IS)",
                     relacion="literal"),
            Ecuacion("g = g_0 + k\\beta_1\\,\\Delta cobre + k\\,fiscal",
                     "el crecimiento (m103, m107)",
                     "la misma IS en cambios, con los coeficientes de los modelos del nivel.",
                     fuente=Fuente(1159, "7", 12, "económica, medida por el empleo agregado, depende de un multiplicador keynesiano",
                                   "la IS y sus determinantes"), numero="(IS)",
                     relacion="algebra",
                     pasos="diferencias de la IS con i dada y α1 = α4 (el crédito local es el que cuenta): ΔL = "
                           "kβ1ΔP* + kΔDFM, sumado al crecimiento tendencial",
                     notacion=f"kβ1 → {_B_COBRE:.3f} (m103); k → {_MULT:.1f} (modelo lineal de Sánchez y Galindo, 2013, p. 27); P* → cobre; ΔDFM → fiscal"),
            Ecuacion("\\Delta E = \\frac{-\\alpha_{17}\\Delta P^* + \\alpha_{18}\\Delta i^*}{\\alpha_{11}+\\alpha_{16}+\\alpha_{18}}",
                     "el sol (m104, m111)",
                     "el cobre trae dólares y aprecia; la FED los saca y deprecia.",
                     fuente=Fuente(1159, "10", 15, "Respecto a la balanza de capitales, enfocamos nuestra atención en la entrada neta de",
                                   "(10), la balanza de pagos"), numero="(10)",
                     relacion="algebra",
                     pasos="en (10) con flotación (ΔRIN = 0) y lo demás dado, se despeja E y se diferencia",
                     notacion=f"coeficientes → {f"{_SOL_COBRE:.3f}".replace("-", "−")} por punto de cobre (m104) y 0.6 por punto de la FED (ilustrativo)"),
            Ecuacion("P = \\alpha_{14}E + \\alpha_{15}(L-L_P)",
                     "los precios: la OA",
                     "el dólar pasa a precios según el traspaso; con la brecha dada, la inflación queda "
                     "cerca de la meta.",
                     fuente=Fuente(1159, "9", 14, "porque la canasta de consumo incluye el bien importado",
                                   "(OA)"), numero="(OA)",
                     relacion="literal",
                     notacion="α14 → 0,2, el coeficiente de traspaso de Dancourt (2016, p. 11); la brecha se toma "
                              "dada"),
            Ecuacion("ingreso = g + ti, \\quad ti = \\widehat{TI}\\,M",
                     "el ingreso (m105)",
                     "con el cobre alto, el ingreso crece más que el producto.",
                     fuente=Fuente(182, "36", 57, "agregar al PNB real el ajuste de t",
                                   "inb = pib − f + ti"), numero="s. n.",
                     relacion="literal",
                     notacion=f"TI·M → {_INGRESO_TI:.3f} por punto de cobre, del dato (m105)"),
            Ecuacion("\\Delta b = \\frac{d - b\\,(g-g_0)}{1+g_0}",
                     "la deuda (m64, m108)",
                     "el déficit la sube y el crecimiento la baja.",
                     fuente=Fuente(182, "145", 166, "De esta simple expresión, que relaciona la deuda con el déficit primario y las",
                                   "la restricción en razón del PIB"), numero="(5.9)",
                     relacion="algebra",
                     pasos="(5.9) menos su valor en la tendencia: cambia d (el impulso) y g, con r dada y 1 + γ "
                           "en su valor de tendencia",
                     notacion="γ → g"),
        ],
        intuicion=("Un tablero con tres palancas. Se sube el cobre 30%: el crecimiento pasa de "
                   f"4.0 a {_S[0]:.1f}%, el ingreso a {_S[1]:.1f}%, el sol se aprecia {-_S[3]:.1f}% y la inflación baja "
                   f"a {_S[2]:.1f}%. Se sube la FED 3 puntos: el sol se deprecia {_F[3]:.1f}% y la inflación "
                   f"llega a {_F[2]:.1f}%; el crecimiento no se mueve, porque en esta síntesis la tasa "
                   "externa solo actúa por el dólar. Se mete un impulso fiscal de 4 puntos: el "
                   f"crecimiento sube a {_E[0]:.1f}% y la deuda, {_E[4]:.1f} puntos del PBI. Lo que el tablero "
                   "no tiene es una palanca de productividad ni de diversificación: no se "
                   "deciden en un trimestre (m26, m90, m112). Los tres shocks son del corto "
                   "plazo; esas dos, del largo."),
        equilibrio=("El modelo tiene una referencia (g₀ = 4, π₀ = 2, deuda estable) de la que "
                    "los shocks lo desvían: más cobre, más crecimiento e ingreso; más tasa de "
                    "la FED, un sol más débil y algo más de inflación; un impulso fiscal, más "
                    "crecimiento y más deuda."),
        limitaciones=[
                         ("Síntesis estilizada: reproduce signos, no predice magnitudes; cada "
                          "canal está mejor modelado en su propio archivo."),
                         "Estático y lineal: sin dinámicas, rezagos ni umbrales.",
                         ("La tasa externa no mueve la actividad (se toma α1 = α4) y la brecha "
                          "no mueve la inflación: en la obra un choque externo adverso también "
                          "baja la demanda por ahí."),
                         ("Toma las instituciones como dadas: un cambio en la credibilidad del "
                          "banco central (m41) cambiaría el traspaso."),
                     ],
        evolucion=("Cierra el currículo macro integrando el nivel 12 en un modelo del Perú. El "
                   "laboratorio sigue en micro (cómo deciden hogares y empresas), econometría "
                   "(cómo se prueban estas hipótesis con datos) y mate."),
        fuentes=[Fuente(11067, "27", 27, "Multiplicador Fiscal Asimétrico en el Perú",
                        "1.20, el multiplicador del modelo lineal"),
                 Fuente(1145, "11", 16, "una salida de capitales constituyen un choque de demanda negativo y también un choque de",
                        "los dos canales del choque externo"),
                 Fuente(1159, "17", 22, "alzas de la tasa de interés externa son",
                        "materias primas y tasa externa como choques de demanda")],
        graficos=[FuenteGrafica("deriva", Fuente(1159, "7", 12, "económica, medida por el empleo agregado, depende de un multiplicador keynesiano",
                                       "la IS y sus determinantes"),
                                "(IS)",
                                ejes="choque del precio del cobre en abscisas; respuesta en ordenadas",
                                como="Las respuestas lineales de actividad, ingreso, inflación y tipo de cambio a "
                                     "P*, de (IS), (10) y (OA), con los coeficientes de los modelos del nivel.",
                                busqueda=[1159, 1145, 182])],
        referencias=[],
    ),
    escenarios=[
        Escenario("superciclo", "un boom del cobre (superciclo)",
                  {"shock_cobre": 30.0, "shock_fed": 0.0, "impulso_fiscal": 0.0},
                  (f"el cobre sube 30%: el crecimiento pasa de 4.0 a {_S[0]:.1f}% y el INGRESO a {_S[1]:.1f}% "
                   f"(m103/m105); el sol se aprecia {-_S[3]:.1f}% (m104), la inflación baja a {_S[2]:.1f}% "
                   f"(m113) y la deuda cae {-_S[4]:.1f} puntos del PBI."),
                  cadena=[
                            "el cobre sube 30% (m88)",
                            f"crecimiento {_S[0]:.1f}% e ingreso {_S[1]:.1f}% (m103, m105)",
                            f"el sol se aprecia {-_S[3]:.1f}% (m104)",
                            f"la inflación baja a {_S[2]:.1f}% (traspaso 0.2, m113)",
                            "auge que depende de fuera (m112)",
                        ],
                  fuente=Fuente(1159, "17", 22, "constituyen choques de demanda positivos",
                                "un alza del precio de las materias primas es un choque de demanda positivo")),
        Escenario("giro_fed", "la FED sube 3 puntos",
                  {"shock_cobre": 0.0, "shock_fed": 3.0, "impulso_fiscal": 0.0},
                  ("la FED sube 3pp: el sol se deprecia 1.8% (m111) y la inflación llega a "
                   "2.4%: con un traspaso de 0.2, el sol absorbe el shock con poco efecto en "
                   "los precios (m113)."),
                  cadena=[
                            "la FED sube 3pp",
                            "salen dólares y el sol se deprecia 1.8% (m111)",
                            "el traspaso es 0.2 (m113)",
                            "la inflación llega a 2.4%",
                            "la flotación (m102) absorbe el golpe",
                        ],
                  fuente=Fuente(1159, "17", 22, "alzas de la tasa de interés externa son",
                                "un alza de la tasa externa es un choque de demanda adverso")),
        Escenario("estimulo", "un impulso fiscal (estímulo)",
                  {"shock_cobre": 0.0, "shock_fed": 0.0, "impulso_fiscal": 4.0},
                  (f"un estímulo de 4pp sube el crecimiento de 4.0 a {_E[0]:.1f}% —multiplicador de {_MULT:.1f} "
                   f"(m107)— y la deuda, {_E[4]:.1f} puntos del PBI (m108): el crecimiento extra solo "
                   "compensa una parte del déficit."),
                  cadena=[
                            "impulso fiscal de 4pp del PBI",
                            f"el crecimiento sube {_E[0] - _G0:.1f} puntos (multiplicador {_MULT:.1f}, m107)",
                            "el déficit sube la deuda",
                            "el crecimiento la baja un poco",
                            f"deuda: {_E[4]:+.1f} puntos (m108)",
                        ],
                  fuente=Fuente(1159, "17", 22, "constituyen choques de demanda positivos (negativos), igual que en el libro de texto",
                                "el gasto público es un choque de demanda positivo")),
        Escenario("tormenta_perfecta", "shock adverso combinado",
                  {"shock_cobre": -30.0, "shock_fed": 2.0, "impulso_fiscal": 2.0},
                  ("el cobre cae 30%, la FED sube 2pp y el fisco responde con 2pp: el "
                   f"crecimiento baja de 4.0 a {_T[0]:.1f}% y el ingreso a {_T[1]:.1f}%; el sol se deprecia "
                   f"{_T[3]:.1f}%, la inflación llega a {_T[2]:.1f}% y la deuda sube {_T[4]:.1f} puntos. Sin el impulso "
                   f"fiscal, el crecimiento sería {_T[0] - 2 * _MULT:.1f}%."),
                  cadena=[
                            "cobre −30% y FED +2pp (m110/m111)",
                            "el crecimiento y el ingreso bajan, el sol se deprecia",
                            f"la inflación sube a {_T[2]:.1f}% (traspaso 0.2)",
                            "el fisco responde con 2pp (m107)",
                            f"crecimiento {_T[0]:.1f}%, deuda {_T[4]:+.1f} puntos (m108)",
                        ],
                  fuente=Fuente(1159, "17", 22, "está compuesto por un choque de demanda negativo",
                                "el choque externo adverso baja la demanda y sube los costos")),
    ],
    verificaciones=[
        Verificacion("cobre↑ → crecimiento e INGRESO ↑ (m103, m105)", _v_cobre_crecimiento_ingreso),
        Verificacion("la inflación queda a menos de 0.5 pp de la meta (m113)", _v_ancla_inflacion),
        Verificacion("la FED deprecia el sol y el cobre lo aprecia (m111, m104)", _v_fed_deprecia_sol),
        Verificacion("crecer baja la deuda, gastar la sube (m64/m108)", _v_disciplina_deuda),
        Verificacion("las elasticidades del cobre son las del dato; la de la FED, no", _v_coeficientes_del_dato),
    ],
    notas=("El cierre del currículo macro: el Perú en un modelo. Economía abierta y "
           "exportadora de materias primas (m103/m110), con traspaso bajo (m113) y deuda "
           "moderada (m108); el reto pendiente es diversificar (m112)."),
)

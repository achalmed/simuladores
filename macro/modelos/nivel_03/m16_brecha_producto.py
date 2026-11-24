"""simuladores/macro/modelos/nivel_03/m16_brecha_producto.py — brecha del producto (output gap) — nivel 3.

  brecha_t = ln Y_t − ln Y*_t ,  con ln Y*_t = α + β·t (senda tendencial).
Simulación: una recesión abre una brecha de tamaño `shock` en t_shock y la
producción regresa a su senda (Romer, 377, ec. 4.54, con b = −λ):
  brecha_{t+1} = (1−λ)·brecha_t.
Métricas: semivida de la brecha y PIB-años perdidos (el costo acumulado).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _simular(p):
    T, t0 = int(round(p["T"])), int(round(p["t_shock"]))
    t = np.arange(T + 1)
    Ypot = p["Y0"] * np.exp(p["g_pot"] / 100 * t)            # ln Y* = α + β·t
    brecha = np.zeros(T + 1)
    for i in range(t0, T + 1):
        brecha[i] = p["shock"] * (1 - p["lam"]) ** (i - t0)
    Y = Ypot * np.exp(brecha / 100)                          # brecha = 100·(ln Y − ln Y*)
    return t, Ypot, Y, brecha


def _curvas(p):
    t, Ypot, Y, brecha = _simular(p)
    i_max = int(np.argmax(np.abs(brecha)))
    return {"lineas": {"PIB potencial $Y^*$": (t, Ypot, config.GRIS),
                       "PIB observado $Y$": (t, Y, config.AZUL2)},
            "puntos": [(float(t[i_max]), float(Y[i_max]),
                        f"brecha ${brecha[i_max]:+.1f}\\%$")],
            "anotacion": (f"shock de ${p['shock']:+.1f}\\%$ en $t={int(p['t_shock'])}$\n"
                          f"velocidad de cierre $\\lambda = {p['lam']:.2f}$\n"
                          f"PIB-años perdidos $= {np.sum(brecha):+.1f}$ puntos de $Y^*$")}


def _resultados(p):
    t, Ypot, Y, brecha = _simular(p)
    semivida = np.log(0.5) / np.log(1 - p["lam"])
    abiertos = np.where(np.abs(brecha) >= 0.5)[0]
    return {"brecha máxima (%)": float(brecha[int(round(p['t_shock']))]),
            "semivida de la brecha (períodos)": semivida,
            "períodos con |brecha| ≥ 0.5%": float(len(abiertos)),
            "PIB-años perdidos (Σ brechas, %)": float(np.sum(brecha)),
            "Y potencial final": float(Ypot[-1]), "Y observado final": float(Y[-1])}


def _ecuaciones_calibradas(p):
    _t, _Yp, _Y, brecha = _simular(p)
    return [f"$b_{{t+1}} = {1 - p['lam']:.2f}\\,b_t, \\quad b_{{{int(round(p['t_shock']))}}} = {p['shock']:+.1f}$",
            f"$\\ln 0.5/\\ln {1 - p['lam']:.2f} = {np.log(0.5) / np.log(1 - p['lam']):.2f}$",
            f"$\\sum b_t = {np.sum(brecha):+.1f}$"]


_P0 = {"g_pot": 3.0, "shock": -6.0, "t_shock": 5.0, "lam": 0.3, "T": 20.0, "Y0": 100.0}


def _v_geometrico():
    _, _, _, brecha = _simular(_P0)
    t0 = int(_P0["t_shock"])
    razones = brecha[t0 + 1:t0 + 6] / brecha[t0:t0 + 5]
    return bool(np.all(np.abs(razones - (1 - _P0["lam"])) < 1e-12)), \
        f"la brecha decae geométricamente a razón (1−λ) = {1 - _P0['lam']:.2f}"


def _v_identidad():
    _, Ypot, Y, brecha = _simular(_P0)
    return bool(np.all(np.abs(100 * (np.log(Y) - np.log(Ypot)) - brecha) < 1e-9)), \
        "identidad brecha = 100·(ln Y − ln Y*) en toda la trayectoria"


def _v_semivida():
    _, _, _, brecha = _simular(dict(_P0, T=60))
    t0 = int(_P0["t_shock"])
    semivida = np.log(0.5) / np.log(1 - _P0["lam"])
    idx = t0 + int(np.ceil(semivida))
    ok = abs(brecha[idx]) <= abs(_P0["shock"]) / 2 + 1e-9
    return ok, f"a los {semivida:.1f} períodos la brecha ya cayó a la mitad (fórmula = simulación)"


MODELO = Modelo(
    id="m16", nivel=3,
    nombre="Brecha del producto (output gap)",
    xlabel="Período $t$", ylabel="PIB (índice, $Y_0=100$)",
    parametros=[
        Parametro("shock", _P0["shock"], -12.0, 6.0, 0.5, "Tamaño del shock (% de Y*)",
                  grupo="choque", unidad="% de Y*",
                  definicion="brecha que abre el choque, en porcentaje del potencial"),
        Parametro("lam", _P0["lam"], 0.05, 0.8, 0.05, "Velocidad de cierre λ", grupo="propagación",
                  definicion="fracción de la brecha que se cierra cada período"),
        Parametro("g_pot", _P0["g_pot"], 0.0, 6.0, 0.25, "Crecimiento potencial g* (%)",
                  grupo="potencial", unidad="%",
                  definicion="crecimiento del producto potencial por período"),
        Parametro("t_shock", _P0["t_shock"], 1, 10, 1, "Período del shock", grupo="choque", unidad="período",
                  definicion="período en que golpea el choque"),
        Parametro("T", _P0["T"], 10, 40, 1, "Horizonte simulado", grupo="simulación", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
        Parametro("Y0", _P0["Y0"], 50, 200, 10, "PIB inicial (índice)", grupo="potencial", unidad="índice",
                  definicion="producto potencial en el período 0"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuán honda y cuán larga es una recesión — y cuánto PIB cuesta en total?",
        contexto=("Si el PIB potencial es lo que la economía produce con pleno empleo "
                  "de sus recursos, la brecha mide cuán lejos está de él. Es el "
                  "termómetro de la macro de corto plazo: entra en la regla de Taylor "
                  "(m38) y separa el déficit estructural del cíclico (m66)."),
        autores=("Definición de la brecha: Dornbusch, Fischer y Startz (746, p. 15); el regreso "
                 "a la tendencia, Romer (377, ec. 4.54). La ley de Okun, m15."),
        supuestos=[
            "Y* observable y creciendo a tasa constante g* (en la realidad se estima).",
            "La producción regresa a su tendencia: cada período recorre una fracción λ = −b de la brecha (4.54 de Romer).",
            "El shock no daña a Y*: la recesión es puramente cíclica (la histéresis viola esto — ver limitaciones).",
        ],
        ecuaciones=[
            Ecuacion("\\text{brecha}_t = \\ln Y_t - \\ln Y^*_t", "definición",
                     "negativa en recesión (capacidad ociosa, presión desinflacionaria), positiva en "
                     "sobrecalentamiento (presión inflacionaria).",
                     fuente=Fuente(377, "207", 229, "es la diferencia entre el logaritmo de la producción",
                                   "Δln y = a + b{ln y(−1) − [α + β(t − 1)]} + ε"), numero="(4.54)",
                     relacion="literal",
                     notacion="ln y − [α + βt] → brecha; la senda tendencial α + βt es aquí ln Y*; en la simulación, "
                              "por 100"),
            Ecuacion("\\text{brecha}_{t+1} = (1-\\lambda)\\,\\text{brecha}_t", "cierre",
                     "λ resume la eficacia de todos los estabilizadores: mercados que ajustan, política "
                     "contracíclica, expectativas. Semivida = ln(0.5)/ln(1−λ).",
                     fuente=Fuente(377, "207", 229, "es la diferencia entre el logaritmo de la producción",
                                   "Δln y = a + b{ln y(−1) − [α + β(t − 1)]} + ε"), numero="(4.54)",
                     relacion="algebra",
                     pasos="en (4.54) con a = β (la brecha media es cero) se resta β a los dos lados: ln yt − (α + "
                           "βt) = (1 + b){ln yt−1 − [α + β(t − 1)]} + εt; con λ = −b y sin más perturbación que la "
                           "inicial queda el cierre",
                     notacion="b → −λ; b < 0: la producción regresa a su tendencia"),
        ],
        intuicion=("Dos números resumen una recesión: cuán honda (brecha máxima) y cuán "
                   "larga (λ). El costo acumulado es la suma de las brechas — los "
                   "PIB-años perdidos —, que tiende a shock/λ: pesa tanto partir λ por la "
                   "mitad como duplicar el golpe. Por eso una recesión moderada pero lenta "
                   "de cerrar puede costar más que un desplome con rebote rápido."),
        equilibrio=("El 'equilibrio' es la propia senda potencial (brecha 0); es "
                    "globalmente estable por construcción con 0<λ<1. Toda la discusión "
                    "económica seria está en qué determina λ — que aquí es un parámetro "
                    "y en los niveles 4 y 8 será un resultado."),
        limitaciones=[
            "Y* NO es observable: se estima, y la brecha hereda el error de esa estimación (m98).",
            "El cierre geométrico es una caja negra: no dice POR QUÉ se cierra (precios, políticas, expectativas — eso es AD-AS, m20-m25).",
            "Ignora la histéresis: recesiones largas pueden destruir capacidad y BAJAR Y* (el shock deja de ser puramente cíclico).",
        ],
        evolucion=("Da el insumo que faltaba para operacionalizar el nivel 3: la brecha "
                   "alimenta la Phillips moderna y la regla de Taylor (m38). m17 la hace "
                   "estocástica (ciclos como shocks repetidos) y m98 la estimará con el "
                   "PBI peruano real del BCRP."),
        variables=[
            ("Y, brecha", "producto observado y brecha — endógenas"),
            ("Y*", "producto potencial — exógeno (crece a g*)"),
            ("shock, λ", "tamaño del choque y velocidad de cierre — parámetros"),
        ],
        derivacion=[
            "b_{t_0} = \\mathrm{shock}",
            "b_{t+1} = (1-\\lambda)\\,b_t \\;\\Rightarrow\\; b_{t_0+n} = \\mathrm{shock}\\,(1-\\lambda)^n",
            "\\sum_{n=0}^{\\infty} b_{t_0+n} = \\frac{\\mathrm{shock}}{\\lambda}",
            "(1-\\lambda)^n = \\frac{1}{2} \\;\\Rightarrow\\; n = \\frac{\\ln 0.5}{\\ln(1-\\lambda)}",
        ],
        fuentes=[Fuente(336, "301", 320, "will eventually die out and output will return to its trend rate of growth",
                        "el caso en que la producción regresa a su tendencia"),
                 Fuente(746, "15", 43, "La brecha de producción mide la diferencia entre la producción efectiva y la producción",
                        "la definición de la brecha"),
                 Fuente(746, "15", 43, "Estas desviaciones se llaman brecha de producción",
                        "la brecha como desviación respecto de la tendencia")],
        graficos=[FuenteGrafica("deriva", Fuente(377, "207", 229, "es la diferencia entre el logaritmo de la producción",
                                "Δln y = a + b{ln y(−1) − [α + β(t − 1)]} + ε"),
                                "(4.54)",
                                ejes="tiempo en abscisas; producción efectiva y potencial en ordenadas",
                                como="La tendencia ln Y* = α + βt y la producción que sale de (4.54) tras una sola "
                                     "perturbación. La obra 336 (p. 302, Figure 6.1) dibuja el mismo caso con un "
                                     "regreso recto y con la perturbación al alza: se toma la idea, no la curva.",
                                busqueda=[336, 746, 377, 378])],
    ),
    escenarios=[
        Escenario("recesion_profunda", "desplome de −10% (estilo crisis mayor)",
                  {"shock": -10.0},
                  "la brecha máxima es 67% mayor que en el caso base y los PIB-años perdidos "
                  "crecen en la misma proporción (−19.9 → −33.2): la pérdida es lineal en el golpe.",
                  cadena=["shock −10%", "brecha máxima −10", "cierre geométrico a razón (1−λ)",
                          "PIB-años perdidos ∝ shock/λ"],
                  fuente=Fuente(746, "15", 43, "Se emplean menos recursos y la producción efectiva se rezaga de la potencial",
                                "una recesión honda (10 % en 1982)")),
        Escenario("recuperacion_lenta", "cierre lento λ = 0.1 (semivida ~6.6 períodos)",
                  {"lam": 0.1},
                  "el mismo golpe cuesta unas dos veces y media más en PIB-años dentro del "
                  "horizonte (el triple, shock/λ, hasta el final): la velocidad de cierre "
                  "pesa tanto como la profundidad.",
                  cadena=["↓λ", "la semivida ln2/(−ln(1−λ)) se alarga",
                          "la misma herida queda abierta más años", "costo acumulado ×2.5 (×3 en el límite)"],
                  fuente=Fuente(377, "207", 229, "la diferencia entre el logaritmo de la producción",
                                "un b más cercano a cero en (4.54): la producción tarda más en regresar")),
        Escenario("sobrecalentamiento", "brecha POSITIVA de +4%",
                  {"shock": 4.0},
                  "producir sobre el potencial no es gratis: es la antesala de la "
                  "inflación (m18) — la brecha positiva es el caso que Taylor castiga (m38).",
                  cadena=["shock +4%", "Y sobre el potencial", "recursos exprimidos",
                          "presión inflacionaria (m18)", "Taylor responderá (m38)"],
                  fuente=Fuente(746, "15", 43, "Una brecha positiva significa que hay exceso de empleo y tiempo extra",
                                "la brecha positiva")),
    ],
    verificaciones=[
        Verificacion("decaimiento geométrico exacto (1−λ)", _v_geometrico),
        Verificacion("identidad brecha = ln Y − ln Y*", _v_identidad),
        Verificacion("semivida teórica = simulada", _v_semivida),
    ],
    notas="El costo de una recesión es la suma de sus brechas: profundidad × duración (shock/λ).",
)

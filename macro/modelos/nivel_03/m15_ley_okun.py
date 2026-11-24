"""simuladores/macro/modelos/nivel_03/m15_ley_okun.py — ley de Okun: crecimiento y desempleo (nivel 3).

  Δu = −β (g − g*)     β: coeficiente de Okun; g*: crecimiento "de equilibrio"
Regla EMPÍRICA (no ley estructural): traduce crecimiento en variación del desempleo. Cierra el
triángulo del nivel 3: demanda → producto (niveles 1-2), producto → desempleo
(Okun), desempleo → inflación (Phillips).

Procedencia: Okun (1962, "Potential GNP", citado en Mankiw, 1052, p. 403);
β = 0.4 es el de Estados Unidos (Blanchard, 1093, p. 230) y g* = 3.5 es
calibración didáctica: no hay estimación peruana en el laboratorio.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _du(g, p):
    return -p["beta"] * (g - p["g_pot"])


def _curvas(p):
    g = np.linspace(-4, 8, 200)
    du = _du(g, p)
    return {"lineas": {"$\\Delta u = -\\beta\\,(g - g^*)$": (g, du, config.AZUL2),
                       "$\\Delta u = 0$": (g, np.zeros_like(g), config.GRIS)},
            "puntos": [(p["g_pot"], 0.0, f"$g^* = {p['g_pot']:.1f}\\%$"),
                       (p["g_actual"], _du(p["g_actual"], p), "situación elegida")],
            "anotacion": (f"con $g = {p['g_actual']:.1f}\\%$: $\\Delta u = "
                          f"{_du(p['g_actual'], p):+.2f}$ pp/año\n"
                          f"$u$ pasaría de ${p['u0']:.1f}\\%$ a "
                          f"${p['u0'] + p['anios'] * _du(p['g_actual'], p):.1f}\\%$ "
                          f"en {p['anios']:.0f} años")}


def _resultados(p):
    du = _du(p["g_actual"], p)
    return {"Δu por año (pp)": du,
            "u inicial (%)": p["u0"],
            "u al final del período proyectado (%)": p["u0"] + p["anios"] * du,
            "g que mantiene u constante (%)": p["g_pot"],
            "g para bajar u 1 pp/año (%)": p["g_pot"] + 1 / p["beta"]}


def _ecuaciones_calibradas(p):
    du = _du(p["g_actual"], p)
    return [f"$\\Delta u = -{p['beta']:.2f}\\,(g - {p['g_pot']:.2f})$",
            f"$g = {p['g_actual']:.1f} \\;\\Rightarrow\\; \\Delta u = {du:+.2f}$",
            f"$u_{{{p['anios']:.0f}}} = {p['u0']:.1f} {p['anios'] * du:+.2f} = {p['u0'] + p['anios'] * du:.2f}$"]


_P0 = {"beta": 0.4, "g_pot": 3.5, "g_actual": 1.0, "u0": 6.0, "anios": 5.0}


def _v_neutral():
    return abs(_du(_P0["g_pot"], _P0)) < 1e-12, "crecer exactamente a g* deja el desempleo quieto"


def _v_pendiente():
    pend = (_du(5.0, _P0) - _du(3.0, _P0)) / 2.0
    return abs(pend + _P0["beta"]) < 1e-12, f"pendiente = −β = {pend:.2f}"


def _v_proyeccion():
    r = _resultados(_P0)
    a_mano = _P0["u0"] + _P0["anios"] * (-_P0["beta"] * (_P0["g_actual"] - _P0["g_pot"]))
    return abs(r["u al final del período proyectado (%)"] - a_mano) < 1e-12, \
        f"proyección lineal exacta: u llega a {a_mano:.1f}%"


MODELO = Modelo(
    id="m15", nivel=3,
    nombre="Ley de Okun",
    xlabel="Crecimiento del PIB $g$ (%)", ylabel="Variación del desempleo $\\Delta u$ (pp/año)",
    parametros=[
        Parametro("g_actual", _P0["g_actual"], -4.0, 8.0, 0.5, "Crecimiento efectivo g",
                  grupo="situación", unidad="%",
                  definicion="crecimiento anual efectivo del PIB"),
        Parametro("beta", _P0["beta"], 0.1, 1.0, 0.05, "Coeficiente de Okun β",
                  grupo="ley de Okun", unidad="pp por pp",
                  definicion="puntos de desempleo por cada punto de crecimiento bajo g*"),
        Parametro("g_pot", _P0["g_pot"], 1.0, 6.0, 0.25, "Crecimiento que estabiliza u (g*)",
                  grupo="ley de Okun", unidad="%",
                  definicion="crecimiento que mantiene constante el desempleo (productividad más fuerza laboral)"),
        Parametro("u0", _P0["u0"], 3.0, 12.0, 0.5, "Desempleo inicial u0", grupo="situación", unidad="%",
                  definicion="desempleo en el año 0"),
        Parametro("anios", _P0["anios"], 1, 10, 1, "Años proyectados", grupo="situación", unidad="años",
                  definicion="años que se mantiene el crecimiento elegido"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto crecimiento hace falta para bajar el desempleo en un punto?",
        contexto=("Arthur Okun fue el primero en estudiar la relación negativa entre el "
                  "paro y el PIB (Mankiw, 1052, p. 403). En su versión en diferencias, cada "
                  "punto de crecimiento por encima del normal recorta el desempleo en β "
                  "puntos: es el puente entre las cuentas nacionales y el mercado de trabajo."),
        autores=("Okun (1962, 'Potential GNP: Its Measurement and Significance', "
                 "citado en Mankiw, 1052). Es una REGULARIDAD EMPÍRICA, no un modelo estructural: "
                 "cada país y cada época tienen su β."),
        supuestos=[
            "Relación lineal y estable entre crecimiento y Δu en el horizonte analizado.",
            "g* constante: crecer a g* absorbe justo la nueva fuerza laboral y la productividad tendencial.",
            "El ajuste del empleo se ve en el DESEMPLEO ABIERTO, no en horas, subempleo ni informalidad (ver limitaciones).",
        ],
        ecuaciones=[
            Ecuacion("\\Delta u = -\\beta\\,(g - g^*)", "ley de Okun (versión en diferencias)",
                     "β < 1 porque el empleo amortigua: ante más demanda las empresas primero intensifican horas y "
                     "productividad, y la participación laboral también responde.",
                     fuente=Fuente(1093, "230", 263, "Un crecimiento de la producción mayor de lo normal provoca una disminución de la",
                                   "ut − ut−1 = −β(gyt − ḡy)"), numero="[10.3]",
                     relacion="literal",
                     notacion="gyt → g; ḡy → g*"),
        ],
        intuicion=("Crecer no basta: hay que crecer MÁS que g*, porque la población "
                   "activa y la productividad ya absorben ese ritmo. Con β = 0.4, un año de "
                   "recesión de −2% (5.5 puntos bajo g*) sube el desempleo 2.2 pp; "
                   "creciendo al 6% (2.5 sobre g*) toma 2.2 años deshacerlo. La regla es "
                   "simétrica: lo que cuenta es la distancia a g*, no a cero."),
        equilibrio=("No es un modelo de equilibrio sino una regla de traducción: su "
                    "'punto fijo' es g = g*, donde u se estabiliza en el nivel que "
                    "tenga (la TASA de desempleo estable la determina m14, no Okun)."),
        limitaciones=[
            "β varía por país y época: 0.39 y 0.41 en EE.UU., 0.02 y 0.11 en Japón, 0.18 y 0.72 en Dinamarca en 1960-1980 y 1981-2007 (Blanchard, 1093, p. 232).",
            "Para el Perú no hay aquí un β estimado: si el ajuste va por subempleo, informalidad u horas, el desempleo abierto no lo recoge.",
            "No es causal ni invertible: subir u no 'genera' crecimiento, y estimular g sin oferta acaba en inflación (m18).",
            "g* no es observable y se mueve (demografía, productividad): mismo problema que la brecha (m16).",
        ],
        evolucion=("Cierra el triángulo demanda-producto-empleo-inflación del nivel 3: "
                   "con Okun y Phillips, un shock de demanda (m18) ya se puede leer en "
                   "las tres variables; m24 la usa para leer el desempleo de una estanflación."),
        procedencia=("ley de Okun en diferencias de Blanchard (1093, p. 230), con su β = 0.4 de EE.UU.; "
                     "g* = 3.5: calibración didáctica, NO estimación peruana"),
        variables=[
            ("Δu", "variación anual del desempleo — endógena"),
            ("g", "crecimiento del PIB — exógena"),
            ("g*, β", "crecimiento que estabiliza el desempleo y coeficiente de Okun — parámetros"),
        ],
        derivacion=[
            "\\Delta u = -\\beta\\,(g - g^*)",
            "\\Delta u = 0 \\;\\Rightarrow\\; g = g^*",
            "u_N = u_0 - N\\,\\beta\\,(g - g^*)",
            "\\Delta u = -1 \\;\\Rightarrow\\; g = g^* + \\frac{1}{\\beta}",
        ],
        fuentes=[Fuente(1093, "230", 263, "en Estados Unidos es igual a 0,4",
                        "la ley en diferencias, ut − ut−1 = −β(gyt − ḡy), y β = 0,4"),
                 Fuente(1052, "404", 405, "La ley de Okun es un recordatorio de q",
                        "el uso de la ley en una recesión")],
        graficos=[FuenteGrafica("reproduce", Fuente(1093, "229", 262, "tasa de desempleo frente al crecimiento de la",
                                       "la recta de Δu frente a g"),
                                "Figura 10.1",
                                ejes="crecimiento de la producción en abscisas; variación del desempleo en "
                                     "ordenadas",
                                como="La recta de pendiente −β que corta el eje en el crecimiento normal g*.")],
    ),
    escenarios=[
        Escenario("recesion", "la economía cae 2% un año",
                  {"g_actual": -2.0},
                  "Δu = +2.2 pp en un solo año: caer al −2% deja el crecimiento 5.5 puntos "
                  "por debajo de g*, y cada punto cuesta β = 0.4.",
                  cadena=["g < g*", "capacidad ociosa y despidos",
                          "Δu = −β(g−g*) > 0", "u sube 2.2 pp en un año"],
                  fuente=Fuente(1093, "230", 263, "Un crecimiento de la producción mayor de lo normal provoca una disminución de la",
                                "con g por debajo de lo normal, el desempleo sube")),
        Escenario("auge", "crecimiento de 6% sostenido",
                  {"g_actual": 6.0},
                  "Δu = −1 pp/año: al 6% hacen falta 2.2 años para deshacer el año de "
                  "recesión de −2%, porque solo cuenta lo que se crece sobre g*.",
                  cadena=["g > g*", "la contratación supera a demografía+productividad",
                          "Δu = −1 pp/año", "2.2 años para deshacer +2.2 pp"],
                  fuente=Fuente(1093, "230", 263, "Un crecimiento de la producción mayor de lo normal provoca una disminución de la",
                                "con g por encima de lo normal, el desempleo baja")),
        Escenario("empleo_rigido", "empleo poco sensible al ciclo: β = 0.15",
                  {"beta": 0.15},
                  "el desempleo abierto casi no responde al ciclo: es el orden de los coeficientes "
                  "europeos de 1960-1980, con mucha protección del empleo.",
                  cadena=["↓β (empleo muy protegido)", "las empresas ajustan poco el empleo",
                          "u casi no responde a g"],
                  fuente=Fuente(1093, "232", 265, "El elevado grado de protección del empleo",
                                "β bajo donde el empleo está protegido (Reino Unido 0,15 en 1960-1980)")),
    ],
    verificaciones=[
        Verificacion("crecer a g* deja u constante", _v_neutral),
        Verificacion("pendiente = −β", _v_pendiente),
        Verificacion("proyección lineal de u exacta", _v_proyeccion),
    ],
    notas="Puente producto↔empleo del nivel 3; el β es el de Estados Unidos, no uno peruano.",
)

"""simuladores/macro/modelos/nivel_04/m25_ajuste_largo_plazo.py — ajuste dinámico hacia el largo plazo (nivel 4).

La película que m23 no mostraba. Tras un shock PERMANENTE de demanda (dG, dM),
las expectativas se revisan período a período (adaptativas, como m14):
  Pe_{t+1} = P_t  →  la SRAS sube  →  el equilibrio de corto plazo se desliza
  por la AD hasta aterrizar en la LRAS:  Y → Y*  y  P → P_LR (cerrado).
Teorema verificable: a largo plazo la política de DEMANDA no deja producto,
solo precios (ΔY_LP = 0 exacto; ΔP_LP > 0).

Procedencia: Mendoza Bellido (75, pp. 333-334), con Pe_{t+1} = P_t, y Mankiw
(1052, p. 561); la demanda es la de Dornbusch, Fischer y Startz (746).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_04 import _adas
import config


def _trayectoria(p, T=None):
    # ojo: en este modelo "T" son períodos; los impuestos van en "T_imp"
    F, bh, Ac = _adas.estructura(dict(p, T=p["T_imp"]))
    F1, M1 = F + p["dG"], p["M"] + p["dM"]
    T = int(round(T if T is not None else p["T"]))
    pe = p["Pe0"]
    Ys, Ps = [], []
    for _ in range(T + 1):
        Y, P = _adas.equilibrio_corto(F1, bh, Ac, M1, pe, p["lam"], p["Ystar"])
        Ys.append(Y); Ps.append(P)
        pe = P                                   # Pe_{t+1} = P_t
    p_lr = _adas.precio_largo_plazo(F1, bh, Ac, M1, p["Ystar"])
    return np.array(Ys), np.array(Ps), p_lr


def _curvas(p):
    F, bh, Ac = _adas.estructura(dict(p, T=p["T_imp"]))
    Ys, Ps, p_lr = _trayectoria(p)
    Y = np.linspace(600, 820, 200)
    ad = bh * (p["M"] + p["dM"]) / (Ac * Y - (F + p["dG"]))
    sras0 = p["Pe0"] + p["lam"] * (Y - p["Ystar"])
    sras_f = p_lr + p["lam"] * (Y - p["Ystar"])
    ad0 = bh * p["M"] / (Ac * Y - F)
    return {"lineas": {"AD inicial": (Y, ad0, config.GRIS),
                       "AD (tras el shock)": (Y, ad, config.AZUL2),
                       "SRAS inicial ($P^e_0$)": (Y, sras0, config.VERDE),
                       "SRAS final ($P^e = P_{LR}$)": (Y, sras_f, config.DORADO),
                       "LRAS ($Y=Y^*$)": (np.full(2, p["Ystar"]), np.linspace(1.6, 2.6, 2), config.GRIS),
                       "trayectoria $(Y_t, P_t)$": (Ys, Ps, config.ROJO)},
            "puntos": [(float(Ys[0]), float(Ps[0]), "corto plazo ($t=0$)"),
                       (p["Ystar"], p_lr, f"largo plazo $({p['Ystar']:,.0f},\\,{p_lr:.2f})$")],
            "anotacion": (f"$P^e_{{t+1}} = P_t$: la SRAS sube sola\n"
                          f"$\\Delta Y$ de largo plazo $= 0$ (neutralidad del impulso)\n"
                          f"$P$: ${p['Pe0']:.2f} \\to {p_lr:.2f}$")}


def _resultados(p):
    Ys, Ps, p_lr = _trayectoria(p)
    dentro = np.where(np.abs(Ys - p["Ystar"]) < 1.0)[0]
    return {"Y de corto plazo (t=0)": float(Ys[0]),
            "P de corto plazo (t=0)": float(Ps[0]),
            "Y de largo plazo": p["Ystar"],
            "P de largo plazo (cerrado)": p_lr,
            "sobre-reacción inicial de Y": float(Ys[0]) - p["Ystar"],
            "períodos hasta |Y−Y*| < 1": float(dentro[0]) if len(dentro) else float(p["T"]),
            "ganancia de Y a largo plazo": 0.0}


def _ecuaciones_calibradas(p):
    Ys, Ps, p_lr = _trayectoria(p)
    return [f"$P_t = P^e_t + {p['lam']:.3f}\\,(Y_t - {p['Ystar']:.0f}), \\quad P^e_0 = {p['Pe0']:.2f}$",
            f"$t = 0: \\quad Y = {Ys[0]:,.1f}, \\quad P = {Ps[0]:.2f}$",
            f"$t \\to \\infty: \\quad Y = {p['Ystar']:,.0f}, \\quad P = {p_lr:.2f}$"]


_P0 = {"dG": 50.0, "dM": 0.0, "T": 15.0,
       "c0": 100.0, "c1": 0.6, "I0": 150.0, "b": 20.0, "G": 200.0, "T_imp": 100.0,
       "k": 0.5, "h": 10.0, "M": 590.0, "Pe0": 2.0, "lam": 0.004, "Ystar": 700.0}


def _v_neutralidad_demanda():
    p = dict(_P0)
    Ys, Ps, p_lr = _trayectoria(p, T=400)
    return abs(Ys[-1] - p["Ystar"]) < 1e-6, ("tras el ajuste completo el impulso de demanda NO deja "
                                             f"producto: Y_∞ = {Ys[-1]:,.2f} = Y* (solo quedan precios)")


def _v_convergencia_p():
    Ys, Ps, p_lr = _trayectoria(dict(_P0), T=400)
    return abs(Ps[-1] - p_lr) < 1e-6, (f"P converge exactamente al P de largo plazo cerrado "
                                       f"({p_lr:.3f}): la iteración y la fórmula coinciden")


def _v_monotonia():
    Ys, Ps, _ = _trayectoria(dict(_P0), T=100)
    ok = bool(np.all(np.diff(Ys) < 1e-12)) and bool(np.all(np.diff(Ps) > -1e-12))
    return ok, "la brecha se cierra sin oscilar: Y baja y P sube monótonamente hacia la LRAS"


def _v_corto_plazo_reacciona():
    Ys, _, _ = _trayectoria(dict(_P0), T=2)
    return Ys[0] > _P0["Ystar"], (f"en t=0 el impulso SÍ mueve producto (Y={Ys[0]:,.1f} > Y*): "
                                  "keynesiano a corto, clásico a largo — la síntesis completa")


MODELO = Modelo(
    id="m25", nivel=4,
    nombre="Ajuste hacia el largo plazo",
    xlabel="Producto ($Y$)", ylabel="Nivel de precios ($P$)",
    parametros=[
        Parametro("dG", _P0["dG"], -100, 100, 10, "Shock permanente de gasto dG", grupo="choque", unidad="u.m.",
                  definicion="cambio permanente del gasto público"),
        Parametro("dM", _P0["dM"], -150, 150, 10, "Shock permanente de dinero dM", grupo="choque", unidad="u.m.",
                  definicion="cambio permanente del dinero nominal"),
        Parametro("T", 15.0, 3, 40, 1, "Períodos de ajuste simulados", grupo="simulación", unidad="períodos",
                  definicion="cuántos períodos de ajuste se simulan"),
        Parametro("lam", _P0["lam"], 0.001, 0.012, 0.001, "Pendiente de la SRAS λ (velocidad del ajuste)",
                  grupo="oferta agregada", unidad="índice por u.m.",
                  definicion="cuánto suben los precios por unidad de producto sobre el potencial (menos λ, más "
                             "rigidez)"),
        Parametro("Pe0", _P0["Pe0"], 1.5, 2.8, 0.1, "Expectativa inicial Pe0",
                  grupo="oferta agregada", unidad="índice",
                  definicion="precio esperado cuando llega el choque"),
        Parametro("Ystar", _P0["Ystar"], 620, 780, 10, "Producto potencial Y*",
                  grupo="oferta agregada", unidad="u.m.",
                  definicion="producto potencial: ancla de largo plazo"),
        Parametro("M", _P0["M"], 450, 750, 10, "Dinero nominal M", grupo="mercado de dinero", unidad="u.m.",
                  definicion="dinero nominal que fija el banco central; el real es M/P"),
        Parametro("G", _P0["G"], 120, 300, 10, "Gasto público base G", grupo="política fiscal", unidad="u.m.",
                  definicion="compras del gobierno de bienes y servicios"),
        Parametro("T_imp", _P0["T_imp"], 20, 250, 10, "Impuestos T", grupo="política fiscal", unidad="u.m.",
                  definicion="impuestos de suma fija netos de transferencias; reducen la renta disponible"),
        Parametro("c1", _P0["c1"], 0.3, 0.85, 0.05, "Propensión a consumir c1", grupo="mercado de bienes",
                  definicion="fracción de cada unidad adicional de renta disponible que se consume"),
        Parametro("b", _P0["b"], 8, 35, 1, "Sensibilidad de I a r (b)",
                  grupo="mercado de bienes", unidad="u.m. por pp",
                  definicion="inversión que se descarta por cada punto más de tasa de interés"),
        Parametro("k", _P0["k"], 0.25, 0.9, 0.05, "Demanda de dinero por Y (k)", grupo="mercado de dinero",
                  definicion="dinero que se demanda por cada unidad de ingreso, para transacciones"),
        Parametro("h", _P0["h"], 5, 22, 1, "Demanda de dinero por r (h)",
                  grupo="mercado de dinero", unidad="u.m. por pp",
                  definicion="dinero que se deja de demandar por cada punto más de tasa de interés"),
        Parametro("c0", _P0["c0"], 60, 180, 10, "Consumo autónomo c0", grupo="mercado de bienes", unidad="u.m.",
                  definicion="consumo que no depende del ingreso corriente"),
        Parametro("I0", _P0["I0"], 80, 260, 10, "Inversión autónoma I0", grupo="mercado de bienes", unidad="u.m.",
                  definicion="inversión que no depende de la tasa de interés (expectativas)"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo y cuán rápido vuelve la economía al potencial tras un impulso de demanda?",
        contexto=("La síntesis neoclásica dice que 'a largo plazo' la economía "
                  "vuelve sola al potencial — pero ¿cómo y cuán rápido? Este modelo "
                  "muestra el mecanismo: cada período con brecha positiva sorprende "
                  "los precios al alza, los contratos siguientes incorporan la "
                  "sorpresa (Pe sube), la SRAS se desplaza y el producto extra se "
                  "evapora en precios. Keynes respondía que el largo plazo es una guía "
                  "confusa para la coyuntura (citado en Mendoza Bellido, 75, p. 85): si el "
                  "ajuste es lento, la demanda importa aunque su efecto final sea nulo."),
        autores=("Mendoza Bellido (75, cap. 9) y Mankiw (1052, cap. 14); la dinámica de "
                 "expectativas es la adaptativa de m14 aplicada al nivel de precios."),
        supuestos=[
            "Shock de demanda PERMANENTE (dG o dM se quedan); las expectativas se revisan con un período de rezago (adaptativas).",
            "Y* y λ constantes durante el ajuste (sin histéresis).",
            "Con expectativas RACIONALES el tránsito se corta: el salto a la LRAS puede ser inmediato si el shock es anticipado (m42) — este modelo es el caso 'aprendiendo del pasado'.",
        ],
        ecuaciones=[
            Ecuacion("P^e_{t+1} = P_t", "el motor del ajuste",
                     "la sorpresa de hoy es el contrato de mañana: mientras Y>Y* los precios efectivos superan a los "
                     "esperados y la SRAS sube sin que nadie decida nada.",
                     fuente=Fuente(75, "333", 333, "proyecta sus expectativas solo en base a la observación de los precios del periodo anterior",
                                   "Pe = P(t−1)"), numero="(9.25)",
                     relacion="literal",
                     notacion="Pe = Pt−1, adelantada un período"),
            Ecuacion("P_t = P_{t-1} + \\lambda\\,(Y_t - Y^*)", "la oferta que sube sola",
                     "mientras Y > Y* el precio supera al de ayer, que es el esperado: la SRAS de mañana está más "
                     "arriba.",
                     fuente=Fuente(75, "334", 334, "en el equilibrio estacionario, el nivel de precios debe mantenerse",
                                   "P = P(t−1) + λ(Y − Ȳ)"), numero="(9.26)",
                     relacion="literal",
                     notacion="Ȳ → Y*"),
            Ecuacion("Y_t \\to Y^*, \\quad P_t \\to P_{LR} = \\frac{(b/h)\\,M'}{A_c Y^* - F'}", "el destino",
                     "el punto fijo de la iteración es exactamente AD∩LRAS: la fórmula cerrada de m22, ahora "
                     "alcanzada por una trayectoria verificable.",
                     fuente=Fuente(746, "243", 271, "al despejar el nivel de ingreso de equilibrio",
                                   "(8)"), numero="(8)",
                     relacion="algebra",
                     pasos="(8) con Y = Y*, t = 0 y TR = −T, despejada para P; en reposo P = P(t−1) y (9.26 de "
                           "Mendoza Bellido, 75, p. 334) da Y = Y*",
                     notacion="Ā → F; 1/γ → Ac"),
            Ecuacion("\\Delta Y_{LP} = 0, \\quad \\Delta P_{LP} > 0", "neutralidad del impulso de demanda",
                     "el teorema del nivel 4: la demanda elige cuándo y a qué precios se produce, pero no CUÁNTO se "
                     "produce de forma permanente.",
                     fuente=Fuente(75, "334", 334, "en el equilibrio estacionario, el nivel de precios debe mantenerse",
                                   "Y = Ȳ"), numero="(9.22)",
                     relacion="algebra",
                     pasos="(9.26) con P = P(t−1) da Y = Ȳ, (9.22), para cualquier demanda: ΔY = 0; y P_LR crece con "
                           "M y con F",
                     notacion="Ȳ → Y*"),
        ],
        intuicion=("El corto y el largo plazo no son dos teorías sino dos fotogramas "
                   "de la misma película, y λ decide la velocidad de proyección: con "
                   "precios rígidos el impulso fiscal dura muchos períodos; con precios "
                   "ágiles, pocos. ¿Intervenir o esperar? depende de la velocidad de esta "
                   "película y del costo de la brecha mientras dura (m16)."),
        equilibrio=("Punto fijo de la iteración Pe_{t+1}=P_t: la trayectoria llega a la LRAS sin "
                    "oscilar (verificado en la calibración base). La sobre-reacción inicial "
                    "de Y es exactamente lo que el ajuste posterior devuelve."),
        limitaciones=[
            "Expectativas adaptativas: agentes racionales que ENTIENDEN el shock saltan directo al largo plazo (crítica de Lucas, m42) — la película se vuelve un corte.",
            "Sin costos de la transición: la brecha positiva parece gratis; con Phillips (m14) el tránsito deja inflación heredada.",
            "Un shock de OFERTA que se repite cada período no converge así: con P_t = P_{t−1} + ds + λ(Y − Y*), los precios solo reposan en Y = Y* − ds/λ, bajo el potencial."],
        evolucion=("Cierra el nivel 4 y el arco corto-largo plazo del currículo: la "
                   "cruz keynesiana (m05) y la dicotomía clásica (m22) son "
                   "la MISMA economía vista a distinto plazo. El "
                   "interior de Y* (por qué crece) es el nivel 5 (Solow, m26); la "
                   "política durante el tránsito es el nivel 6 (m38-m41)."),
        variables=[
            ("Y_t, P_t", "producto y nivel de precios de cada período — endógenas"),
            ("Pe_t", "precio esperado — predeterminada (P del período anterior)"),
            ("dG, dM", "choques permanentes de demanda — exógenas"),
            ("Y*", "producto potencial — exógena"),
        ],
        derivacion=[
            "Y_t = \\frac{F' + \\frac{b}{h}\\frac{M'}{P_t}}{A_c}, \\quad P_t = P^e_t + \\lambda\\,(Y_t - Y^*)",
            "P^e_{t+1} = P_t",
            "P_t - P_{t-1} = \\lambda\\,(Y_t - Y^*) \\;\\Rightarrow\\; P_t = P_{t-1} \\;\\mathrm{solo\\;si}\\; Y_t = Y^*",
            "P_{LR} = \\frac{(b/h)\\,M'}{A_c\\,Y^* - F'}",
        ],
        fuentes=[Fuente(1052, "561", 562, "A largo plazo, el nivel esperado de precios sube",
                        "el motor del ajuste: Pe sube y la SRAS se desplaza"),
                 Fuente(1052, "416", 417, "las variaciones de la demanda agregada afectan a los precios, pero no a la producción",
                        "el resultado de largo plazo")],
        graficos=[FuenteGrafica("reproduce", Fuente(1052, "561", 562, "La economía retorna a un nuevo equilibrio a largo",
                                       "los puntos A, B y C"),
                                "Figura 14.2",
                                ejes="renta Y en abscisas; nivel de precios P en ordenadas",
                                como="DA1, DA2, OA1, OA2 y la vertical, con la trayectoria de B (corto plazo) a C "
                                     "(largo plazo).")],
    ),
    escenarios=[
        Escenario("fiscal_permanente", "dG=+80 para siempre",
                  {"dG": 80.0, "dM": 0.0},
                  "t=0: Y salta a 732 (keynesiano); t→∞: Y de vuelta en 700 y P 16% "
                  "más alto (clásico) — la síntesis en una trayectoria.",
                  cadena=["↑G permanente", "t=0: ↑Y (SRAS dada)", "brecha ⇒ P > Pe",
                          "Pe(t+1)=P(t): SRAS sube", "Y regresa a Y*", "ΔY_LP = 0, solo precios"],
                  fuente=Fuente(1052, "416", 417, "El desplazamiento de la demanda agregada afecta solamente a los precios",
                                "a largo plazo solo queda el alza de precios")),
        Escenario("monetario_permanente", "dM=+60 para siempre",
                  {"dG": 0.0, "dM": 60.0},
                  "misma película con motor monetario: a largo plazo solo P sube "
                  "(~10%) — la neutralidad de m22 alcanzada dinámicamente.",
                  cadena=["↑M permanente", "t=0: ↑Y", "sorpresas de precios",
                          "la SRAS sube período a período", "neutralidad alcanzada DINÁMICAMENTE"],
                  fuente=Fuente(1052, "560", 561, "la neutralidad monetaria a largo plazo y la ausencia de neu",
                                "a corto plazo mueve Y; a largo plazo, solo P")),
        Escenario("precios_agiles", "λ alta (0.01): el ajuste corre",
                  {"lam": 0.01},
                  "Y sube a 712 y no a 720, y la brecha baja de 1 en 3 períodos y no en 6: con "
                  "precios ágiles el largo plazo llega antes.",
                  cadena=["↑λ", "cada brecha genera más sorpresa de precios",
                          "Pe converge rápido", "el 'largo plazo' llega en pocos períodos"],
                  fuente=Fuente(1052, "559", 560, "Los países de inflación elevada tienen unas curvas de oferta agregada a corto plazo inclinadas",
                                "oferta inclinada: el ajuste pasa antes a los precios")),
        Escenario("austeridad_permanente", "dG=−50: la película en reversa",
                  {"dG": -50.0},
                  "recesión transitoria (Y cae a 681) y un nivel de precios 8% menor para "
                  "siempre (2.00 → 1.84): el ajuste también funciona hacia abajo.",
                  cadena=["↓G permanente", "t=0: ↓Y (recesión)", "P < Pe",
                          "la SRAS baja período a período", "Y vuelve a Y* con P menor"],
                  fuente=Fuente(1052, "479", 480, "reducción de la oferta monetaria, una disminución de las compras del Estado",
                                "la DA a la izquierda; el ajuste, en sentido contrario")),
    ],
    verificaciones=[
        Verificacion("neutralidad de largo plazo: Y_∞ = Y* exacto", _v_neutralidad_demanda),
        Verificacion("P converge al P_LR cerrado (iteración = fórmula)", _v_convergencia_p),
        Verificacion("convergencia monótona (sin oscilaciones)", _v_monotonia),
        Verificacion("a corto plazo el impulso SÍ mueve Y", _v_corto_plazo_reacciona),
    ],
    notas="La película completa: keynesiano en t=0, clásico en t=∞, y λ decide cuánto dura el tránsito.",
)

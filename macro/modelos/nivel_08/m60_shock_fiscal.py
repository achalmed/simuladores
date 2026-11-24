"""simuladores/macro/modelos/nivel_08/m60_shock_fiscal.py — el choque fiscal: un multiplicador POR RÉGIMEN (nivel 8).

La misma pregunta (¿cuánto producto por sol de gasto?) en CINCO modelos publicados; cada barra es la fórmula de su obra:
  keynesiano simple:         1/(1−c1)                        Mankiw, p. 441
  Mundell-Fleming fijo:      1/(1−c1+m1)                     De Gregorio, (20.3)
  IS-LM:                     h·αG/(h+k·b·αG)                 Dornbusch y otros, (10)
  nuevo keynesiano + Taylor: IS, Phillips y regla            Christiano, lámina 33 (_gasto_nk.py)
  Mundell-Fleming flexible:  0                               De Gregorio, (20.2)

Procedencia: las obras citadas en la ficha, todas en la biblioteca.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_08 import _gasto_nk
import config


def _multiplicadores(p):
    simple = 1 / (1 - p["c1"])
    mf_fijo = 1 / (1 - p["c1"] + p["m1"])
    islm = 1 / ((1 - p["c1"]) + p["b"] * p["k_d"] / p["h"])
    nk = _gasto_nk.normal(p["sigma"], p["kappa"], p["beta"], p["phi_pi"], p["phi_x"], p["rho_g"])[0]
    mf_flex = 0.0
    return simple, mf_fijo, islm, nk, mf_flex


def _curvas(p):
    simple, mf_fijo, islm, nk, mf_flex = _multiplicadores(p)
    cats = ["simple\n(m04)", "MF fijo\n(m49)", "NK+Taylor\n(m56)",
            "IS-LM\n(m10)", "MF flexible\n(m49)"]
    vals = [simple, mf_fijo, nk, islm, mf_flex]
    cols = [config.GRIS, config.VERDE, config.AZUL2, config.AZUL, config.ROJO]
    return {"barras": (cats, vals, cols),
            "anotacion": ("la MISMA expansión de gasto, cinco respuestas:\n"
                          "el multiplicador ES el régimen — no un número\n"
                          "(cada barra se recalcula con la fórmula de su modelo)")}


def _resultados(p):
    simple, mf_fijo, islm, nk, mf_flex = _multiplicadores(p)
    return {"multiplicador simple (m04)": simple,
            "Mundell-Fleming fijo (m49)": mf_fijo,
            "NK con Taylor activo (m56)": nk,
            "IS-LM (m10)": islm,
            "Mundell-Fleming flexible (m49)": mf_flex}


def _ecuaciones_calibradas(p):
    simple, mf_fijo, islm, nk, mf_flex = _multiplicadores(p)
    return [f"$k = \\frac{{1}}{{1-{p['c1']:.2f}}} = {simple:.2f}$",
            f"$k^{{fijo}} = \\frac{{1}}{{1-{p['c1']:.2f}+{p['m1']:.2f}}} = {mf_fijo:.2f}, \\;\\; k^{{flex}} = 0$",
            f"$k^{{ISLM}} = \\frac{{1}}{{(1-{p['c1']:.2f})+{p['b']:.0f}\\times{p['k_d']:.2f}/{p['h']:.0f}}} = {islm:.2f}$",
            f"$[\\gamma(1-\\sigma)-1]\\,g = [{_gasto_nk.GAMMA:.2f}(1-{p['sigma']:.1f})-1]\\,{_gasto_nk.G:.1f} "
            f"= {_gasto_nk._coeficientes(p['sigma'], _gasto_nk.G)[0]:.3f}, \\;\\; k^{{NK}} = A/g = {nk:.2f}$"]


_P0 = {"c1": 0.6, "m1": 0.15, "b": 20.0, "k_d": 0.5, "h": 10.0,
       "sigma": 2.0, "kappa": 0.03, "beta": 0.99, "phi_pi": 1.5,
       "phi_x": 0.0, "rho_g": 0.8}


def _v_formulas_fuente():
    simple, mf_fijo, islm, nk, mf_flex = _multiplicadores(_P0)
    ok = (abs(simple - 2.5) < 1e-12 and abs(mf_fijo - 1 / 0.55) < 1e-12
          and abs(islm - 1 / 1.4) < 1e-12 and abs(mf_flex) < 1e-12)
    return ok, ("cada barra reproduce exactamente la fórmula de su modelo fuente "
                f"(2.50, {mf_fijo:.3f}, {islm:.3f}, {nk:.3f}, 0): un comparador auditable")


def _v_orden():
    simple, mf_fijo, islm, nk, mf_flex = _multiplicadores(_P0)
    return simple > mf_fijo > max(nk, islm) >= min(nk, islm) > mf_flex, \
        ("el orden cuenta la historia del currículo: cada freno nuevo (r de m10, "
         "regla de m56, apreciación de m49) recorta el k del nivel 1")


def _v_nk_publicado():
    nk = _multiplicadores(_P0)[3]
    zlb = _gasto_nk.limite(2.0, 0.03, 0.99, 0.8)[0]
    guarda = _gasto_nk.GAMMA, _gasto_nk.N
    try:                                               # la otra calibración impresa, la de la lámina 38: γ = N = 0,23
        _gasto_nk.GAMMA = _gasto_nk.N = 0.23
        nk38 = _gasto_nk.normal(2.0, 0.035, 0.99, 1.5, 0.0, 0.8)[0]
    finally:
        _gasto_nk.GAMMA, _gasto_nk.N = guarda
    return abs(nk - 1.05) < 0.005 and abs(nk38 - 1.05) < 0.005 and abs(zlb - 3.7) < 0.05, \
        (f"con la calibración de la obra, el multiplicador NK es {nk:.3f} con la regla activa (1,05 en las láminas 38 y 39) "
         f"(con la de la 38, {nk38:.3f}) y {zlb:.2f} en el límite inferior (3,7 en la lámina 53)")


def _v_flexible_cero():
    """Los regímenes resueltos como sistemas de ecuaciones, sin sus fórmulas: en el flexible la LM fija Y y el gasto se va en E."""
    p, v = _P0, 2.0                                    # v: cuánto sube XN por punto de E; no cambia los multiplicadores
    fuga = 1 - p["c1"] + p["m1"]

    def dy(A):                                         # efecto de una unidad de gasto en la 1.ª incógnita (Y)
        return float(np.linalg.solve(np.array(A), np.eye(len(A))[0])[0])

    flex = dy([[fuga, -v], [p["k_d"], 0.0]])           # (Y, E): IS abierta; LM con r = r*
    fijo = dy([[fuga, 0.0], [p["k_d"], -1.0]])         # (Y, M): IS abierta con E fijo; LM con M endógena
    islm = dy([[1 - p["c1"], p["b"]], [p["k_d"], -p["h"]]])   # (Y, r)
    _, mf_fijo, k_islm, _, mf_flex = _multiplicadores(p)
    ok = abs(flex - mf_flex) < 1e-12 and abs(fijo - mf_fijo) < 1e-12 and abs(islm - k_islm) < 1e-12
    return ok, (f"resolviendo cada sistema: flexible {flex:.2f}, fijo {fijo:.3f}, IS-LM {islm:.3f}; en el flexible con "
                "movilidad perfecta todo el gasto se va en apreciación (m49)")


def _v_nk_residuos():
    """A y B en las tres ecuaciones de la lámina 33, sin despejar: los residuos son cero en todo el rango."""
    peor, n = 0.0, 0
    for phi1 in (1.1, 1.5, 3.0):
        for phi2 in (0.0, 0.5):
            for rho in (0.0, 0.8, 0.9):
                for kappa in (0.01, 0.03, 0.2):
                    a = (2.0, kappa, 0.99, phi1, phi2, rho)
                    m, B = _gasto_nk.normal(*a)
                    peor, n = max(peor, *map(abs, _gasto_nk.residuos(*a, m * _gasto_nk.G, B))), n + 1
    return peor < 1e-12, f"en {n} combinaciones de φ1, φ2, ρ y κ los residuos de la IS y de la Phillips con la regla no pasan de {peor:.0e}"


MODELO = Modelo(
    id="m60", nivel=8,
    nombre="Shock fiscal (un multiplicador por régimen)",
    xlabel="", ylabel="Multiplicador dY/dG",
    parametros=[
        Parametro("c1", _P0["c1"], 0.3, 0.85, 0.05, "Propensión a consumir c1", grupo="compartidos",
                  definicion="fracción de la renta disponible adicional que se consume"),
        Parametro("m1", _P0["m1"], 0.05, 0.35, 0.05, "Propensión a importar m1", grupo="compartidos",
                  definicion="fracción del ingreso que se importa"),
        Parametro("phi_pi", _P0["phi_pi"], 1.1, 3, 0.1, "Respuesta de Taylor φ_π (NK)", grupo="regla NK",
                  definicion="puntos de tasa nominal por cada punto de inflación"),
        Parametro("phi_x", _P0["phi_x"], 0.0, 1.5, 0.05, "Respuesta al producto φ_x (NK)", grupo="regla NK",
                  definicion="puntos de tasa nominal por cada punto de producto"),
        Parametro("rho_g", _P0["rho_g"], 0.0, 0.9, 0.05, "Persistencia del gasto ρ_g (NK)", grupo="regla NK",
                  definicion="fracción del impulso fiscal que pasa al período siguiente"),
        Parametro("kappa", _P0["kappa"], 0.01, 0.2, 0.01, "Pendiente NKPC κ", grupo="regla NK",
                  definicion="puntos de inflación por cada punto de costo marginal"),
        Parametro("sigma", _P0["sigma"], 1, 3, 0.1, "Aversión al riesgo σ", grupo="regla NK",
                  definicion="curvatura de la utilidad: con más σ, consumo y trabajo son más complementarios"),
        Parametro("beta", _P0["beta"], 0.90, 0.99, 0.01, "Descuento β", grupo="regla NK",
                  definicion="peso de la inflación esperada en la de hoy"),
        Parametro("b", _P0["b"], 8, 35, 1, "Sensibilidad de I a r (IS-LM)", grupo="compartidos",
                  definicion="inversión que se descarta por cada punto de tasa"),
        Parametro("k_d", _P0["k_d"], 0.25, 0.9, 0.05, "Demanda de dinero por Y (IS-LM)", grupo="compartidos",
                  definicion="dinero que se demanda por unidad de ingreso"),
        Parametro("h", _P0["h"], 5, 22, 1, "Demanda de dinero por r (IS-LM)", grupo="compartidos",
                  definicion="dinero que se deja de demandar por punto de tasa"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto vale un sol de gasto público? Depende — y el 'depende' tiene cinco fórmulas exactas.",
        variables=[("dY/dG", "el multiplicador — la variable dependiente del REGIMEN"),
                   ("régimen", "monetario (regla, M fija) y cambiario (fijo, flexible)"),
                   ("las 5 barras", ("m04, m49-fijo, NK con regla (m56), m10, m49-flexible: el currículo "
                                     "compitiendo"))],
        derivacion=[
            "k = \\frac{1}{1-c_1} \\quad (nada\\;frena)",
            "\\gamma = \\frac{h\\,\\alpha_G}{h + k\\,b\\,\\alpha_G} = \\frac{1}{(1-c_1)+bk/h} \\quad "
            "(la\\;tasa\\;frena)",
            "\\hat Y_t = A\\,\\hat G_t,\\; \\pi_t = B\\,\\hat G_t \\Rightarrow \\frac{dY}{dG} = "
            "\\frac{A}{g} \\quad (la\\;regla\\;frena)",
            "\\frac{1}{1-c_1+m_1}\\;(fijo) \\quad vs \\quad 0\\;(flexible)",
        ],
        contexto=("Los debates fiscales giran sobre un número: el multiplicador. Este modelo muestra por qué "
                  "el debate no se cierra: el número NO es un parámetro de la naturaleza sino una propiedad "
                  "del RÉGIMEN. La misma expansión rinde 2.5 si nada responde, 1.8 con paridad fija que obliga"
                  " al banco central a acomodar, 1.05 si el banco central sigue una regla de Taylor, 0.7 si la"
                  " cantidad de dinero está fija y CERO en flotación con capital libre. Y con la tasa en el "
                  "límite inferior, la regla dormida, el mismo modelo nuevo keynesiano da 3.7 (lámina 53)."),
        autores=(("Keynes y Hicks (los multiplicadores simple e IS-LM); Mundell (1963) y Fleming (1962) "
        "para los regímenes cambiarios; Christiano, Eichenbaum y Rebelo (2011) para el nuevo "
        "keynesiano.")),
        supuestos=[
            ("Parámetros COMPARTIDOS entre los modelos keynesianos: las diferencias entre barras son de "
             "RÉGIMEN; el nuevo keynesiano lleva los suyos."),
            "El nuevo keynesiano usa la calibración de su obra (σ = 2, κ = 0,03, β = 0,99, φ1 = "
            "1,5, φ2 = 0, ρ = 0,8; γ = 0,29, N = 1/3 y g = 0,2).",
            ("Cada fórmula hereda los supuestos de su fuente (expectativas racionales y Calvo en el nuevo "
             "keynesiano; precios fijos en las otras cuatro)."),
        ],
        ecuaciones=[
            Ecuacion("\\frac{\\Delta Y}{\\Delta G} = \\frac{1}{1-c_1}",
                     "multiplicador simple",
                     "solo se filtra el ahorro: cada sol gastado se vuelve a gastar en la proporción c1.",
                     fuente=Fuente(1052, "441", 442, "Esta expresión del multiplicador es un ejemplo de progresión geométrica de infinitos",
                                   "ΔY/ΔG = 1/(1 − PMC)"), numero="s. n.",
                     relacion="literal",
                     notacion="PMC → c1"),
            Ecuacion("\\frac{\\Delta Y}{\\Delta G} = \\frac{1}{1-c_1+m_1}",
                     "Mundell-Fleming con cambio fijo",
                     "la tasa no sube (el banco central acomoda para sostener la paridad): solo se filtran "
                     "ahorro e importaciones.",
                     fuente=Fuente(182, "549", 570, "ramente determinado en el mercado de bienes",
                                   "con cambio fijo el producto sale del mercado de bienes"), numero="(20.3)",
                     relacion="algebra",
                     pasos="de (20.3), Y = C(Y − T) + I(r*) + G + XN(e, Y), diferenciando con e, r* y T dados: "
                           "dY(1 − C′ − XN_Y) = dG, con C′ = c1 y XN_Y = −m1"),
            Ecuacion("\\frac{\\Delta Y}{\\Delta G} = \\frac{1}{(1-c_1) + b\\,k/h}",
                     "IS-LM",
                     "el mayor ingreso sube la demanda de dinero y la tasa, que expulsa inversión.",
                     fuente=Fuente(746, "244", 272, "El efecto del cambio de G está dado por",
                                   "el multiplicador de la política fiscal"), numero="(10)",
                     relacion="algebra",
                     pasos="(10) es γ = αG·h/(h + k·b·αG); se divide numerador y denominador entre h·αG, con αG "
                           "= 1/(1 − c1)"),
            Ecuacion("\\hat Y_t + [\\gamma(1-\\sigma)-1]g\\hat G_t = \\hat Y_{t+1} + [\\gamma(1-\\sigma)-1]g\\hat G_{t+1} - (1-g)[\\beta dR_{t+1} - \\pi_{t+1}]",
                     "nuevo keynesiano: la IS",
                     "el gasto entra en la ecuación de Euler; con la curva de Phillips y la regla de "
                     "Taylor da Ŷ = A·Ĝ y el multiplicador A/g.",
                     fuente=Fuente(4349, "33", 20, "Pulling All the Equations Together",
                                   "IS, Phillips y regla"), numero="s. n.",
                     relacion="literal"),
            Ecuacion("\\pi_t = \\beta\\,\\pi_{t+1} + \\kappa\\left[\\left(\\frac{1}{1-g}+\\frac{N}{1-N}\\right)\\hat Y_t - \\frac{g}{1-g}\\hat G_t\\right]",
                     "nuevo keynesiano: la curva de Phillips",
                     "el corchete es el costo marginal: sube con el producto y baja con el gasto, que empobrece al hogar y lo "
                     "hace trabajar más.",
                     fuente=Fuente(4349, "33", 20, "Phillips curve:",
                                   "la curva de Phillips con gasto público"), numero="s. n.",
                     relacion="literal"),
            Ecuacion("\\beta\\,dR_{t+1} = \\phi_1\\,\\pi_t + \\phi_2\\,\\hat Y_t",
                     "nuevo keynesiano: la regla de la tasa",
                     "el banco central sube la tasa con la inflación y con el producto: es lo que recorta el impulso.",
                     fuente=Fuente(4349, "32", 19, "Monetary policy rule (after linearization)",
                                   "la regla de la tasa con inercia ρR"), numero="s. n.",
                     relacion="algebra",
                     pasos="la regla, dR(+1) = ρR·dR + (1 − ρR)[(φ1/β)π(t+k) + (φ2/β)Ŷ(t+l)], con ρR = 0 y "
                           "k = l = 0, multiplicada por β",
                     notacion="φ1 → φ_π; φ2 → φ_x; dR: variación de la tasa"),
            Ecuacion("\\frac{\\Delta Y}{\\Delta G} = \\frac{A}{g}, \\quad \\hat Y_t = A\\,\\hat G_t,\\; \\pi_t = B\\,\\hat G_t",
                     "nuevo keynesiano: el multiplicador",
                     "A y B son los números que cumplen a la vez la IS, la Phillips y la regla.",
                     fuente=Fuente(4349, "35", 22, "Undetermined coefficients, A and B:",
                                   "la solución por coeficientes indeterminados"), numero="s. n.",
                     relacion="algebra",
                     pasos="con ρR = 0 la matriz que multiplica al pasado es cero y la solución es proporcional al gasto: Ŷ = A·Ĝ y "
                           "π = B·Ĝ, con Ĝ(+1) = ρĜ. La Phillips da B(1 − βρ) = κ[(1/(1−g) + N/(1−N))A − g/(1−g)] y la IS con la regla, (1−ρ)(A + [γ(1−σ)−1]g) = "
                           "−(1−g)[φ1·B + φ2·A − ρB]; dY/dG = Ŷ·Y/(Ĝ·G) = A/g",
                     notacion="A y B son aquí dos números; en la obra, dos matrices"),
            Ecuacion("\\frac{\\Delta Y}{\\Delta G} = 0",
                     "Mundell-Fleming con cambio flexible",
                     "la apreciación expulsa exportaciones netas en la misma cuantía: la LM sola fija el "
                     "producto.",
                     fuente=Fuente(182, "541", 562, "A partir de lo anterior, las ecuaciones que describen el mercado de bienes",
                                   "M/P = L(Y, r*): G no aparece"), numero="(20.2)",
                     relacion="algebra",
                     pasos="en (20.2), M/P = L(r*, Y), G no está: con M/P y r* dados, dY = 0"),
        ],
        intuicion=("Preguntar '¿cuál es EL multiplicador?' es como preguntar cuánto corre UN auto: depende del"
                   " terreno. La pregunta bien hecha — la de m70 — es '¿en qué régimen está mi economía HOY?':"
                   " ¿el banco central acomodará o responderá (m56)?, ¿la moneda flota (m49)?, ¿la cantidad de"
                   " dinero está fija (m10)?"),
        equilibrio=("No hay equilibrio propio: reúne las fórmulas de cinco modelos. Su verificación es de "
                    "CONSISTENCIA: cada barra reproduce exactamente la fórmula fuente, y la nueva keynesiana, "
                    "las cifras publicadas."),
        limitaciones=[
            ("Multiplicadores de impacto, no acumulados: la dinámica completa (rezagos, reversiones) los "
             "cambia (m68-m70)."),
            "El financiamiento importa y aquí no está: deuda vs impuestos vs emisión (nivel 9, m67).",
            ("El límite inferior de la tasa, donde el multiplicador crece porque la regla duerme (m12), no es "
             "una barra: la verificación lo calcula (3.7) y m95 lo trabaja."),
        ],
        evolucion=("Cierra la trilogía de shocks del nivel 8 (tecnológico m58, monetario m59, fiscal m60) y "
                   "deja armada la pregunta del nivel 9: si el multiplicador depende del régimen, ¿y la "
                   "SOSTENIBILIDAD del gasto? (m62-m70)."),
        fuentes=[Fuente(1052, "441", 442, "Esta expresión del multiplicador es un ejemplo de progresión geométrica de infinitos",
                        "el multiplicador simple"),
                 Fuente(1052, "539", 540, "la política fiscal no influye en la renta agregada en un sistema de tipos de",
                        "el multiplicador nulo con cambio flexible")],
        graficos=[FuenteGrafica("deriva", Fuente(182, "550", 571, "Un importante aporte del modelo de Mundell-Fleming es que los efectos",
                                       "efectos opuestos por régimen"),
                                "(20.3)",
                                ejes="modelo en abscisas; multiplicador en ordenadas",
                                como="Una barra por el multiplicador de cada modelo: 1/(1 − c) de Mankiw, γ de (10) de "
                                     "Dornbusch, (20.2) y (20.3) de De Gregorio y el nuevo keynesiano de la lámina 33 de "
                                     "Christiano; De Gregorio los compara en el cuadro 20.1.",
                                busqueda=[182, 746, 1052, 4349])],
    ),
    escenarios=[
        Escenario("regla_dura", "el banco central NK endurece: φ_π = 2.5",
                  {"phi_pi": 2.5},
                  ("el multiplicador NK baja de 1.05 a 0.92: cuanto más responde el banco central a la "
                   "inflación, menos rinde el gasto."),
                  cadena=["↑G",
                          "el producto y π suben",
                          "la regla dicta más tasa",
                          "la IS recoge la senda entera (m54)",
                          "el impulso llega recortado"],
                  fuente=Fuente(4349, "39", 25, "the less monetary policy allows R to rise",
                                "multiplicador mayor cuanto menos sube la tasa")),
        Escenario("economia_cerrada_keynesiana", "sin importaciones: m1 = 0.05",
                  {"m1": 0.05},
                  ("el MF-fijo sube de 1.8 a 2.2 y se acerca al simple (2.5): la fuga externa era la única "
                   "diferencia — el multiplicador de economía cerrada es una cota superior."),
                  cadena=["↓m1", "menos filtración importadora",
                          "k fijo → k simple", "las economías cerradas multiplican más"],
                  fuente=Fuente(997, "40", 40, "debido a la presencia, en el denominador, de la propensión marginal a importar",
                                "sin importaciones, multiplicador mayor")),
        Escenario("gasto_persistente", "el impulso NK dura más: ρ_g = 0.9",
                  {"rho_g": 0.9},
                  ("el multiplicador NK baja de 1.05 a 0.89 con la persistencia: más impuestos futuros "
                   "empobrecen al hogar y consume menos. CUÁNTO dura el gasto importa tanto como cuánto es."),
                  cadena=["gasto anunciado como persistente", "más impuestos futuros",
                          "efecto ingreso negativo en el consumo", "multiplicador de impacto menor"],
                  fuente=Fuente(4349, "42", 28, "the smaller the negative income effect on consumption",
                                "menos persistencia, menos efecto ingreso negativo")),
    ],
    verificaciones=[
        Verificacion("cada barra = fórmula exacta de su modelo fuente", _v_formulas_fuente),
        Verificacion("la escalera de frenos ordena el currículo", _v_orden),
        Verificacion("el NK reproduce 1,05 y 3,7, las cifras de la obra", _v_nk_publicado),
        Verificacion("cada régimen resuelto como sistema; en flotación, cero", _v_flexible_cero),
        Verificacion("el NK cumple la IS, la Phillips y la regla de la obra", _v_nk_residuos),
    ],
    notas=("No existe EL multiplicador: existe uno por régimen. m70 reúne la comparación y m95 lo lleva al "
           "límite inferior de la tasa."),
)

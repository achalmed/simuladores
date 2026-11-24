"""simuladores/macro/modelos/nivel_09/m65_sostenibilidad.py — sostenibilidad fiscal: ¿cuánta deuda cabe?

(nivel 9).

La ecuación de m64 convertida en DIAGNÓSTICO. Tres números:
  sp*  = b·(r−g)/(1+g)     el primario REQUERIDO para estabilizar
  sp_max                    el primario FACTIBLE (techo político-económico)
  b_max = sp_max·(1+g)/(r−g)   la deuda máxima sostenible (donde se cruzan)
Diagnóstico: sostenible si sp* ≤ sp_max (equivale a b ≤ b_max). La prueba
de ESTRÉS repite el cálculo con r+Δr y g−Δg: las crisis no avisan con los
parámetros de tiempos de paz.

Procedencia: De Gregorio (Calibre 182) y Jiménez (11061), en la biblioteca;
calibración didáctica.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _sp_req(b, r, g):
    return b * (r / 100 - g / 100) / (1 + g / 100)


def _b_max(p, r=None, g=None):
    r = p["r"] if r is None else r
    g = p["g"] if g is None else g
    if r <= g:
        return float("inf")
    return p["sp_max"] * (1 + g / 100) / (r / 100 - g / 100)


def _curvas(p):
    b = np.linspace(0, 160, 200)
    req = _sp_req(b, p["r"], p["g"])
    req_estres = _sp_req(b, p["r"] + p["dr"], p["g"] - p["dg"])
    bmax = _b_max(p)
    lineas = {"$sp^*(b)$ requerido": (b, req, config.AZUL2),
              "$sp^*(b)$ bajo ESTRÉS": (b, req_estres, config.ROJO),
              "techo factible $sp_{max}$": (b, np.full_like(b, p["sp_max"]), config.GRIS)}
    puntos = [(p["b0"], float(_sp_req(p["b0"], p["r"], p["g"])), "tu país (base)")]
    if np.isfinite(bmax):
        puntos.append((bmax, p["sp_max"], f"$b_{{max}} = {bmax:.0f}\\%$"))
    return {"lineas": lineas, "puntos": puntos,
            "anotacion": (f"margen en base: {p['sp_max'] - _sp_req(p['b0'], p['r'], p['g']):+.2f}% del PIB\n"
                          f"margen bajo estrés: "
                          f"{p['sp_max'] - _sp_req(p['b0'], p['r'] + p['dr'], p['g'] - p['dg']):+.2f}%\n"
                          "sostenible = el requerido cabe bajo el techo")}


def _resultados(p):
    req = _sp_req(p["b0"], p["r"], p["g"])
    req_s = _sp_req(p["b0"], p["r"] + p["dr"], p["g"] - p["dg"])
    bmax = _b_max(p)
    bmax_s = _b_max(p, r=p["r"] + p["dr"], g=p["g"] - p["dg"])
    return {"sp* requerido (base, % PIB)": req,
            "sp* requerido (estrés)": req_s,
            "margen base (sp_max − sp*)": p["sp_max"] - req,
            "margen bajo estrés": p["sp_max"] - req_s,
            "deuda sobre su máximo b0/b_max (base, %)": 100 * p["b0"] / bmax,
            "deuda sobre su máximo b0/b_max (estrés, %)": 100 * p["b0"] / bmax_s}


def _ecuaciones_calibradas(p):
    bmax = _b_max(p)
    return [f"$sp^* = {p['b0']:.0f} \\times \\frac{{{(p['r'] - p['g']) / 100:.3f}}}{{{1 + p['g'] / 100:.2f}}} "
            f"= {_sp_req(p['b0'], p['r'], p['g']):.2f}\\%$",
            (f"$b_{{max}} = {p['sp_max']:.1f} \\times \\frac{{{1 + p['g'] / 100:.2f}}}"
             f"{{{(p['r'] - p['g']) / 100:.3f}}} = {bmax:.0f}\\%$" if np.isfinite(bmax)
             else "$r \\leq g$: no hay deuda máxima"),
            f"$margen = {p['sp_max']:.2f} - {_sp_req(p['b0'], p['r'], p['g']):.2f} "
            f"= {p['sp_max'] - _sp_req(p['b0'], p['r'], p['g']):+.2f}\\%$"]


_P0 = {"b0": 60.0, "r": 5.0, "g": 3.0, "sp_max": 1.5, "dr": 2.0, "dg": 1.0}


def _v_cruce():
    bmax = _b_max(_P0)
    req_en_bmax = _sp_req(bmax, _P0["r"], _P0["g"])
    return abs(req_en_bmax - _P0["sp_max"]) < 1e-12, \
        (f"en b_max = {bmax:.1f}% el requerido iguala EXACTO al techo: la deuda máxima "
         "es el cruce de dos rectas — aritmética, no opinión")


def _v_base_sostenible():
    margen = _P0["sp_max"] - _sp_req(_P0["b0"], _P0["r"], _P0["g"])
    return margen > 0, (f"en la base el margen es +{margen:.2f}% del PIB: sostenible — "
                        "el requerido cabe bajo el techo político")


def _v_estres_voltea():
    req_s = _sp_req(_P0["b0"], _P0["r"] + _P0["dr"], _P0["g"] - _P0["dg"])
    return req_s > _P0["sp_max"], \
        (f"bajo estrés (r+2, g−1) el requerido salta a {req_s:.2f}% > techo {_P0['sp_max']}%: "
         "el MISMO país es insostenible con los parámetros de crisis — por eso se estresa")


def _v_linealidad():
    r1 = _sp_req(_P0["b0"], _P0["r"], _P0["g"])
    r2 = _sp_req(2 * _P0["b0"], _P0["r"], _P0["g"])
    return abs(r2 - 2 * r1) < 1e-12, \
        "sp*(2b) = 2·sp*(b): el esfuerzo requerido es lineal en la herencia (m64)"


def _v_razon_finita():
    """b0/b_max es finito también con r ≤ g (0 %: no hay máximo) y pasa del 100 % justo cuando el margen es negativo."""
    clave = "deuda sobre su máximo b0/b_max (base, %)"
    sin_techo = _resultados(dict(_P0, r=2.0, g=3.0))[clave]
    malos = []
    for b0 in (20.0, 60.0, 77.0, 78.0, 120.0):
        r = _resultados(dict(_P0, b0=b0))
        if (r[clave] > 100) != (r["margen base (sp_max − sp*)"] < 0):
            malos.append(b0)
    return sin_techo == 0.0 and not malos, \
        (f"con r < g la razón es {sin_techo:.0f}% (ninguna deuda es el máximo); con r > g pasa del 100% exactamente "
         f"cuando el superávit requerido no cabe bajo el techo" if not malos else f"no coincide con el margen en b0 = {malos}")


MODELO = Modelo(
    id="m65", nivel=9,
    nombre="Sostenibilidad fiscal",
    xlabel="Deuda/PIB $b$ (%)", ylabel="Primario requerido $sp^*$ (% PIB)",
    parametros=[
        Parametro("b0", _P0["b0"], 10, 150, 5, "Deuda/PIB del país b0 (%)", grupo="posición", unidad="% del PIB",
                  definicion="deuda como porcentaje del PIB"),
        Parametro("sp_max", _P0["sp_max"], 0.5, 4, 0.25, "Primario factible sp_max", grupo="techo",
                  definicion="el máximo esfuerzo político-económicamente creíble", unidad="% del PIB"),
        Parametro("r", _P0["r"], 1, 10, 0.25, "Tasa real r (%)", grupo="la carrera", unidad="%",
                  definicion="tasa real de la deuda"),
        Parametro("g", _P0["g"], 0, 8, 0.25, "Crecimiento g (%)", grupo="la carrera", unidad="%",
                  definicion="crecimiento real del PIB"),
        Parametro("dr", _P0["dr"], 0, 5, 0.5, "Estrés de tasas +Δr (pp)", grupo="estrés", unidad="pp",
                  definicion="alza de la tasa en la prueba de estrés"),
        Parametro("dg", _P0["dg"], 0, 4, 0.5, "Estrés de crecimiento −Δg (pp)", grupo="estrés", unidad="pp",
                  definicion="caída del crecimiento en la prueba de estrés"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánta deuda cabe en un país — y por qué la respuesta cambia justo cuando más importa?",
        variables=[("sp*(b)", "el esfuerzo requerido — recta creciente en la herencia"),
                   ("sp_max", "el techo — economía política hecha número"),
                   ("b_max", "la deuda máxima — el cruce; más allá, la aritmética no cierra")],
        derivacion=["sp^*(b) = \\frac{b\\,(r-g)}{1+g} \\;\\;(m64)",
                    "sostenible \\iff sp^*(b_0) \\le sp_{max}",
                    "b_{max} = \\frac{sp_{max}\\,(1+g)}{r-g}"],
        contexto=("La sostenibilidad es aquí un cruce de dos rectas: el superávit que la deuda exige (m64) contra "
                  "el que el país puede entregar, un techo que resume capacidad tributaria y política. De "
                  "Gregorio (182, pp. 146-147) hace la cuenta y deja variar el crecimiento y la tasa de interés: "
                  "con r más alta y g más baja el mismo país que cabía en tiempos normales puede dejar de caber."),
        autores=("De Gregorio (182), la deuda que un superávit sostiene; Jiménez (11061), el superávit que hace "
                 "sostenible la política fiscal."),
        supuestos=[
            "sp_max exógeno y conocido: en la realidad es difuso y se descubre en las malas (los mercados lo estiman antes, m76).",
            "r y g independientes de b: el círculo vicioso (más b ⇒ más prima ⇒ más r) queda como lectura — es el corazón de m76.",
            "Estrés paramétrico simple: r + Δr y g − Δg, sin distribuciones de probabilidad.",
        ],
        ecuaciones=[
            Ecuacion("b_{max} = \\frac{sp_{max}(1+g)}{r-g}", "la deuda máxima",
                     "con techo 1.5% y r−g=2pp: cabe hasta 77% del PIB; si el estrés lleva r−g a "
                     "5pp, el máximo se desploma a 31% — el espacio fiscal es HIJO de la carrera.",
                     fuente=Fuente(182, "146", 167, "dado un superávit primario, las econom",
                                   "b = −d/(r − γ), la deuda que se puede sostener"), numero="s. n.",
                     notacion="−d → el primario máximo, sp máx; γ → g; con el 1 + g de (5.9), p. 145",
                     relacion="algebra",
                     pasos="de (5.9) con b(t+1) = b(t): d = −(r − γ)b; con el superávit −d/(1 + γ) medido en el "
                           "mismo período, sp = b(r − γ)/(1 + γ), y se despeja b con sp igual al máximo factible"),
            Ecuacion("margen = sp_{max} - sp^*(b_0)", "el espacio fiscal",
                     "positivo: colchón para contracíclica (m68); negativo: ajuste, licuación o "
                     "default en el horizonte (m36, m76).",
                     fuente=Fuente(11061, "18", 18, "Se estima el superávit primario que hace sostenible la política fiscal",
                                   "sp* = (i − g)/(1 + g)·b, aquí contra el primario máximo"), numero="(25)",
                     notacion="margen: diferencia entre el superávit máximo factible y (25)",
                     relacion="algebra",
                     pasos="(25) da el superávit que estabiliza la deuda, sp*(b0); el margen es el superávit máximo menos sp*(b0)"),
        ],
        intuicion=("El gráfico es un juicio en dos actos: la recta azul (requerido en tiempos normales) deja al "
                   "país bajo el techo; la roja (estrés) lo pone por encima sin que nada haya pasado todavía. El "
                   "margen fiscal es un seguro que se compra en las buenas: cuanto menos se debe, más cabe cuando "
                   "r − g empeora."),
        equilibrio=("No hay dinámica aquí: es el diagnóstico ESTÁTICO sobre la "
                    "dinámica de m64. El cruce b_max está verificado exacto; la "
                    "linealidad sp*(b) hace todo el análisis transparente."),
        limitaciones=[
            "El techo sp_max es la variable más incierta del modelo: depende de la política.",
            "Sin retroalimentación b→r: la sostenibilidad REAL es un equilibrio múltiple (creído sostenible ⇒ r baja ⇒ sostenible) — m76.",
            "La deuda óptima no aparece: el modelo acota el máximo, no recomienda un nivel.",
        ],
        evolucion=("Cierra la aritmética del bloque (m62-m65) y arma el tablero para los debates: ¿el ajuste "
                   "ayuda o se autodestruye? (m69), ¿los hogares neutralizan la deuda? (m67), ¿y cuándo el "
                   "mercado deja de creer? (m76). La trayectoria peruana es m108."),
        fuentes=[Fuente(182, "148", 169, "un escenario de estabilidad en la relación deuda-producto parece razonable",
                        "estabilizar el cociente como criterio de sostenibilidad"),
                 Fuente(182, "146", 167, "es necesario generar un superávit primario en estado estacionario para financiar la deuda",
                        "el primario requerido sp*")],
        graficos=[FuenteGrafica("deriva", Fuente(182, "145", 166, "De esta simple expresión, que relaciona la deuda con el déficit primario y las",
                                       "d = −(r − γ)b"),
                                "(5.10)",
                                ejes="deuda/PIB en abscisas; primario requerido en ordenadas",
                                como="La recta (5.10) con el 1 + γ de (5.9), en el caso base y con r y g de "
                                     "estrés, y el techo de superávit.",
                                busqueda=[182, 9910, 1093, 11061])],
    ),
    escenarios=[
        Escenario("pais_holgado", "menos deuda: b0=45% con techo de 1.5% y r−g=2pp",
                  {"b0": 45.0},
                  "requerido 0.87% < techo 1.5%: sostenible con margen de 0.63% — "
                  "pero la línea roja ya muestra el veredicto del estrés.",
                  cadena=["b moderada", "sp* bajo el techo", "margen positivo",
                          "espacio para contracíclica (m68)", "…mientras r−g no salte"],
                  fuente=Fuente(182, "146", 167, "es necesario generar un superávit primario en estado estacionario para financiar la deuda",
                                "el requerido es creciente con la deuda: con menos, cabe")),
        Escenario("prueba_de_estres", "r+3pp y g−1pp (un estrés más duro)",
                  {"dr": 3.0, "dg": 1.0},
                  "el requerido salta a 3.53% > 1.5%: el mismo país, insostenible bajo estrés (b_max baja a "
                  "25.5%).",
                  cadena=["↑r y ↓g a la vez", "sp* se triplica (1.17 → 3.53)", "supera al techo",
                          "la prima puede subir antes del impago: m76"],
                  fuente=Fuente(182, "146", 167, "miten hacer variar el perfil de crecimiento y tasas de interés en el tiempo",
                                "r y g adversas en el ejercicio de sostenibilidad")),
        Escenario("herencia_pesada", "b0 = 120%: una deuda heredada muy alta",
                  {"b0": 120.0},
                  "el requerido (2.33%) ya supera al techo sin estrés: quedan crecer más (g), licuar con "
                  "inflación (m36) o reestructurar (m76).",
                  cadena=["b alta", "sp* > sp_max sin estrés", "el ajuste factible no alcanza",
                          "las salidas restantes no son fiscales: g, inflación o default"],
                  fuente=Fuente(182, "147", 168, "la deuda está por encima de este valor, la situación fiscal se hace insostenible",
                                "deuda por encima de la sostenible")),
        Escenario("techo_fragil", "capacidad de ajuste baja: sp_max = 0.8%",
                  {"sp_max": 0.8},
                  "b_max cae a 41%: con menos superávit posible cabe menos deuda, y la de 60% queda por encima.",
                  cadena=["↓sp_max (economía política)", "b_max se desploma",
                          "el mismo b0 queda sobre el máximo", "la fragilidad es el techo, no la deuda"],
                  fuente=Fuente(182, "146", 167, "dado un superávit primario, las econom",
                                "b = −d/(r − γ): con menos superávit, menos deuda sostenible")),
    ],
    verificaciones=[
        Verificacion("b_max = cruce exacto de requerido y techo", _v_cruce),
        Verificacion("la base es sostenible (margen > 0)", _v_base_sostenible),
        Verificacion("el estrés voltea el diagnóstico", _v_estres_voltea),
        Verificacion("sp* lineal en b (el costo de esperar)", _v_linealidad),
        Verificacion("la deuda sobre su máximo es finita y coincide con el margen", _v_razon_finita),
    ],
    notas="Sostenibilidad = el requerido cabe bajo el techo. El estrés hace la cuenta que las crisis harán.",
)

"""simuladores/macro/modelos/nivel_02/m11_efecto_expulsion.py — efecto expulsión (crowding out) — nivel 2.

Descompone qué pasa con un impulso fiscal ΔG dentro del IS-LM (m10):
  ΔY_simple = ΔG/(1−c1)            (nivel 1: sin respuesta de r)
  ΔY_ISLM   = (ΔG + (b/h)·dMP) / A,  A = (1−c1) + b·k/h     (dMP: acomodo monetario, 0 en la base)
  Δr = (k·ΔY − dMP)/h  →  ΔI = −b·Δr      (inversión expulsada)
Identidad de cierre (verificable):  ΔY_ISLM = (ΔG + ΔI)/(1−c1)
Grado de expulsión = −ΔI/ΔG, en [0,1] si dMP = 0; sus límites:
  h→∞ (LM plana):  Δr=0, expulsión nula, ΔY→ΔG/(1−c1) (trampa de la liquidez)
  h→0 (LM vertical): ΔY→0, ΔI→−ΔG (expulsión total: caso clásico)

Procedencia: Dornbusch, Fischer y Startz (Calibre 746, caps. 10 y 11) y De Gregorio (182);
las citas comprobadas están en la ficha.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _efectos(p):
    k_simple = 1 / (1 - p["c1"])
    A = (1 - p["c1"]) + p["b"] * p["k"] / p["h"]
    dY = (p["dG"] + p["b"] * p["dMP"] / p["h"]) / A
    dr = (p["k"] * dY - p["dMP"]) / p["h"]
    dI = -p["b"] * dr
    return {"k_simple": k_simple, "dY_simple": k_simple * p["dG"],
            "dY": dY, "dr": dr, "dI": dI,
            "grado": -dI / p["dG"] if p["dG"] else 0.0}


def _curvas(p):
    e = _efectos(p)
    dY = np.linspace(-0.3 * e["dY_simple"], 1.4 * e["dY_simple"], 400)
    tope = 1.6 * p["dG"] / p["b"]                                      # el tramo de la figura: hasta 1,6 veces la subida de la IS
    lm = (p["k"] * dY - p["dMP"]) / p["h"]
    v = np.abs(lm) <= tope
    return {"lineas": {"IS": (dY, -(1 - p["c1"]) * dY / p["b"], config.GRIS),
                       "IS' (con $\\Delta G$)": (dY, (p["dG"] - (1 - p["c1"]) * dY) / p["b"], config.AZUL2),
                       "LM": (dY[v], lm[v], config.ROJO)},
            "puntos": [(0.0, 0.0, "E"), (e["dY"], e["dr"], "E'"), (e["dY_simple"], 0.0, "E''")],
            "anotacion": (f"$\\Delta r = {e['dr']:+.2f}$ pp\n"
                          f"grado de expulsión $= {100 * e['grado']:.0f}\\%$\n"
                          f"$\\Delta Y = (\\Delta G+\\Delta I)/(1-c_1) = "
                          f"{e['k_simple'] * (p['dG'] + e['dI']):,.1f}$")}


def _resultados(p):
    e = _efectos(p)
    return {"ΔY sin respuesta de r (k·ΔG)": e["dY_simple"],
            "ΔY efectivo (IS-LM)": e["dY"],
            "Δr (puntos)": e["dr"],
            "ΔI (inversión expulsada)": e["dI"],
            "grado de expulsión −ΔI/ΔG (%)": 100 * e["grado"],
            "identidad k·(ΔG+ΔI)": e["k_simple"] * (p["dG"] + e["dI"])}


def _ecuaciones_calibradas(p):
    e = _efectos(p)
    A = (1 - p["c1"]) + p["b"] * p["k"] / p["h"]
    return [f"$\\Delta Y = ({p['dG']:.0f} + {p['b'] / p['h']:.2f} \\times {p['dMP']:.0f})/{A:.2f} = {e['dY']:,.1f}$",
            f"$\\Delta I = -{p['b']:.0f} \\times ({p['k']:.2f} \\times {e['dY']:,.1f} - {p['dMP']:.0f})/{p['h']:.1f} = {e['dI']:+,.1f}$",
            f"$\\Delta Y = {e['k_simple']:.2f} \\times ({p['dG']:.0f} {e['dI']:+,.1f}) = {e['k_simple'] * (p['dG'] + e['dI']):,.1f}$"]


_P0 = {"dG": 100.0, "dMP": 0.0, "c1": 0.6, "b": 20.0, "k": 0.5, "h": 10.0}


def _v_identidad():
    e = _efectos(_P0)
    lhs, rhs = e["dY"], e["k_simple"] * (_P0["dG"] + e["dI"])
    return abs(lhs - rhs) < 1e-9, ("ΔY = (ΔG + ΔI)/(1−c1): el impulso neto (gasto público "
                                   "menos inversión expulsada) se multiplica como en m04")


def _v_limite_keynesiano():
    e = _efectos(dict(_P0, h=1e9))
    return abs(e["dY"] - e["dY_simple"]) < 1e-3, ("con LM plana (h→∞): Δr≈0 y ΔY→ΔG/(1−c1) — "
                                                  "el multiplicador pleno del nivel 1")


def _v_limite_clasico():
    e = _efectos(dict(_P0, h=1e-9))
    ok = abs(e["dY"]) < 1e-3 and abs(e["dI"] + _P0["dG"]) < 1e-3
    return ok, "con LM vertical (h→0): ΔY→0 y ΔI→−ΔG — expulsión total, el gasto solo desplaza"


def _v_acomodo():
    e = _efectos(dict(_P0, dMP=125.0))
    ok = abs(e["dr"]) < 1e-9 and abs(e["dY"] - e["dY_simple"]) < 1e-9
    return ok, ("con acomodo monetario dMP = k·ΔG/(1−c1) = 125: Δr=0 exacto y ΔY=ΔG/(1−c1) — "
                "financiar el impulso evita la expulsión (a costa de emitir)")


MODELO = Modelo(
    id="m11", nivel=2,
    nombre="Efecto expulsión (crowding out)",
    xlabel="Variación del producto ($\\Delta Y$)", ylabel="Variación de la tasa ($\\Delta r$, pp)",
    parametros=[
        Parametro("dG", _P0["dG"], 10, 200, 10, "Impulso fiscal ΔG", grupo="políticas", unidad="u.m.",
                  definicion="aumento del gasto público que se analiza"),
        Parametro("dMP", _P0["dMP"], 0, 200, 5, "Acomodo monetario dMP (0 = sin acomodo)",
                  grupo="políticas", unidad="u.m.",
                  definicion="aumento de los saldos reales que acompaña al gasto"),
        Parametro("c1", _P0["c1"], 0.1, 0.9, 0.05, "Propensión a consumir c1", grupo="mercado de bienes",
                  definicion="fracción de cada unidad adicional de renta disponible que se consume"),
        Parametro("b", _P0["b"], 5, 50, 1, "Sensibilidad de I a r (b)",
                  grupo="mercado de bienes", unidad="u.m. por pp",
                  definicion="inversión que se descarta por cada punto más de tasa de interés"),
        Parametro("k", _P0["k"], 0.1, 1.0, 0.05, "Demanda de dinero por Y (k)", grupo="mercado de dinero",
                  definicion="dinero que se demanda por cada unidad de ingreso, para transacciones"),
        Parametro("h", _P0["h"], 0.5, 30, 0.5, "Demanda de dinero por r (h)",
                  grupo="mercado de dinero", unidad="u.m. por pp",
                  definicion="dinero que se deja de demandar por cada punto más de tasa de interés"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("¿Cuánto del impulso fiscal se pierde porque la tasa de interés "
                  "expulsa inversión privada?"),
        contexto=("¿El gasto público crea demanda o solo desplaza a la privada? El IS-LM "
                  "responde que depende del mercado de dinero: con la LM horizontal la "
                  "expulsión es nula y con la LM vertical (el caso clásico) es total "
                  "(Dornbusch y otros, Calibre 746, cap. 11). Los keynesianos ponían el "
                  "acento en la política fiscal; Friedman y los monetaristas lo discutieron "
                  "desde los años cincuenta (746, p. 468)."),
        autores=("Dornbusch, Fischer y Startz (Calibre 746, caps. 10 y 11); De Gregorio (182, "
                 "cap. 19)."),
        supuestos=[
            "Todos los del IS-LM (m10): precios fijos, economía cerrada, M exógena.",
            "El impulso ΔG no se financia con impuestos corrientes (déficit): el canal es solo la tasa de interés.",
            "Sin expectativas: nadie anticipa impuestos futuros (esa crítica es la equivalencia ricardiana, m67).",
        ],
        ecuaciones=[
            Ecuacion("\\Delta Y = \\frac{\\Delta G}{(1-c_1) + b\\,k/h}", "efecto fiscal en IS-LM",
                     "el denominador suma la filtración por ahorro (1−c1) y la filtración NUEVA por tasa de interés "
                     "(bk/h): el ingreso extra demanda dinero, sube r y descarta inversión.",
                     fuente=Fuente(746, "244", 272, "es el multiplicador del gasto fiscal o gubernamental cuando se toma en cuenta el ajuste",
                                   "ΔY/ΔG = γ = hαG/(h + kbαG)"), numero="(10)",
                     relacion="algebra",
                     pasos="de (10), ΔY/ΔG = hαG/(h + kbαG), con αG = 1/(1 − c1) (t = 0) y numerador y denominador "
                           "divididos entre hαG",
                     notacion="c → c1"),
            Ecuacion("\\Delta I = -b\\,\\Delta r = -b\\,\\frac{k\\,\\Delta Y}{h}", "inversión expulsada",
                     "la cadena completa: ΔG → ΔY → ΔL → Δr → ΔI<0.",
                     fuente=Fuente(746, "235", 263, "Si se despeja la tasa de interés",
                                   "(7a); la (1) está en la p. 225"), numero="(7a)",
                     relacion="algebra",
                     pasos="de (1), I = Ī − bi: ΔI = −bΔi; y de (7a), i = (1/h)(kY − M/P) con M/P fija: Δi = kΔY/h",
                     notacion="i → r"),
            Ecuacion("\\Delta Y = \\frac{1}{1-c_1}\\,(\\Delta G + \\Delta I)", "identidad de cierre",
                     "el multiplicador simple sigue operando — pero sobre el impulso NETO de la expulsión. El nivel "
                     "1 no estaba mal: estaba incompleto.",
                     fuente=Fuente(182, "507", 528, "la IS estará definida por la siguiente",
                                   "Y = C̄ + c(Y − T) + I(r) + G"), numero="(19.8)",
                     relacion="algebra",
                     pasos="(19.8) en variaciones con T y C̄ fijos: ΔY = c1ΔY + ΔI + ΔG",
                     notacion="c → c1"),
        ],
        intuicion=("La expulsión no es un 'fracaso' de la política fiscal sino su costo "
                   "de financiamiento implícito: sin dinero nuevo, el ingreso adicional "
                   "compite por la misma liquidez y el crédito se encarece. El grado de "
                   "expulsión lo deciden dos pendientes: cuán sensible es la inversión a "
                   "r (b) y cuán sensible es la demanda de dinero a r (h)."),
        equilibrio=("Estática comparativa entre dos equilibrios IS-LM. Los límites h→∞ "
                    "(expulsión nula) y h→0 (expulsión total) reproducen la trampa "
                    "de la liquidez y el caso clásico como casos particulares del mismo "
                    "modelo."),
        limitaciones=[
            "En recesión profunda (r≈0) la expulsión desaparece — pero eso es la trampa de liquidez (m12), no este modelo.",
            "En economía abierta con cambio flexible la expulsión opera por la apreciación, no solo por r (m49).",
            "Con expectativas racionales y hogares previsores, el canal ricardiano (m67) puede expulsar consumo además de inversión.",
            "El grado de expulsión depende del régimen (tasa normal o en el piso): los multiplicadores por régimen son m70.",
        ],
        evolucion=("El caso límite de la LM plana es m12; la versión en economía abierta es "
                   "m49; los multiplicadores por régimen son m70."),
        variables=[
            ("ΔY, Δr, ΔI", "cambios del producto, la tasa y la inversión — endógenas"),
            ("ΔG, dMP", "impulso fiscal y acomodo monetario — exógenas"),
            ("c1, b, k, h", "parámetros de las curvas IS y LM"),
        ],
        derivacion=[
            "\\Delta Y = c_1\\,\\Delta Y - b\\,\\Delta r + \\Delta G",
            "k\\,\\Delta Y - h\\,\\Delta r = dMP",
            "\\Delta r = \\frac{k\\,\\Delta Y - dMP}{h}",
            "\\Delta Y = \\frac{\\Delta G + \\frac{b}{h}\\,dMP}{(1-c_1) + b\\,k/h}",
            "dMP = 0 \\;\\Rightarrow\\; \\Delta Y = \\frac{\\Delta G}{(1-c_1) + b\\,k/h}",
            "\\Delta I = -b\\,\\Delta r, \\quad \\Delta Y = \\frac{\\Delta G + \\Delta I}{1-c_1}",
        ],
        fuentes=[Fuente(746, "260", 288, "vemos que el aumento del gasto gubernamental eleva tanto el",
                        "el nuevo equilibrio IS-LM: suben el ingreso y la tasa"),
                 Fuente(746, "263", 291, "pueden acomodar la expansión fiscal elevando el circulante",
                        "el acomodo monetario que evita la expulsión")],
        graficos=[FuenteGrafica("reproduce", Fuente(746, "260", 288, "vemos que el aumento del gasto gubernamental eleva tanto el",
                                       "la IS se desplaza y la tasa sube: puntos E, E′ y E″"),
                                "FIGURA 11-4",
                                ejes="ingreso en abscisas; tasa de interés en ordenadas (aquí, en variaciones "
                                     "desde E)",
                                como="Las mismas IS, IS′ y LM con los puntos E, E′ y E″; el tramo E′–E″ es la "
                                     "expulsión.")],
    ),
    escenarios=[
        Escenario("mundo_monetarista", "demanda de dinero insensible a r (h = 2)",
                  {"h": 2.0},
                  "LM casi vertical: el 93% del impulso se expulsa y ΔY es 18.5 en vez de 250: el "
                  "gasto público casi solo cambia la composición de la demanda (caso clásico).",
                  cadena=["h pequeño ⇒ LM casi vertical", "↑G", "fuerte ↑r", "↓↓I",
                          "expulsión ≈ total"],
                  fuente=Fuente(746, "245", 273, "es casi cero si h es muy pequeña",
                                "LM casi vertical: el multiplicador fiscal es casi cero")),
        Escenario("mundo_keynesiano", "dinero muy sensible a r y poca b (h=30, b=5)",
                  {"h": 30.0, "b": 5.0},
                  "LM plana e inversión poco sensible: expulsión del 17% y ΔY = 207, cerca de los "
                  "250 del multiplicador pleno.",
                  cadena=["h grande, b chico ⇒ LM plana", "↑G", "r casi no sube",
                          "I casi intacta", "expulsión pequeña", "ΔY cerca de ΔG/(1−c1)"],
                  fuente=Fuente(746, "245", 273, "un valor grande de b o k sirve para reducir el efecto del gasto gubernamental",
                                "h grande y b chica: multiplicador casi αG")),
        Escenario("acomodo_monetario", "el banco central emite dMP=125 junto al impulso",
                  {"dMP": 125.0},
                  "Δr = 0: emitir junto al gasto recupera el multiplicador del nivel 1 (ΔY = 250); "
                  "el costo en precios llega en el nivel 3.",
                  cadena=["↑G + emisión calibrada dMP", "la mayor demanda de dinero se abastece",
                          "Δr = 0 exacto", "sin expulsión", "ΔY = ΔG/(1−c1) (m04)"],
                  fuente=Fuente(746, "263", 291, "pueden acomodar la expansión fiscal elevando el circulante",
                                "el banco central evita el alza de la tasa")),
    ],
    verificaciones=[
        Verificacion("identidad ΔY = (ΔG+ΔI)/(1−c1)", _v_identidad),
        Verificacion("límite keynesiano (h→∞): expulsión nula", _v_limite_keynesiano),
        Verificacion("límite clásico (h→0): expulsión total", _v_limite_clasico),
        Verificacion("acomodo monetario: Δr=0 y multiplicador pleno", _v_acomodo),
    ],
    notas="La expulsión la deciden h y b: con h grande es pequeña; con h cerca de 0, total. Aquí k es la demanda de dinero por Y, no el multiplicador.",
)

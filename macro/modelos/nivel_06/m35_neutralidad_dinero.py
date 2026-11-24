"""simuladores/macro/modelos/nivel_06/m35_neutralidad_dinero.py — neutralidad del dinero: la síntesis dinámica (nivel 6).

El experimento monetario definitivo sobre el aparato AD-AS dinámico (m25):
una emisión permanente dM y DOS relojes en el mismo gráfico (índices base=100):
  Y_t  sube de impacto (no-neutralidad de corto plazo, m23)…
       …y regresa exactamente a Y* (neutralidad de largo plazo, m22)
  P_t  sube y se queda: al final, TODO el dinero se hizo precios.
La duración del tránsito (que gobierna λ) es el espacio vital de la política
monetaria: neutral al final, potente mientras tanto.

Procedencia: Mendoza Bellido (9.26), Dornbusch y otros (8) y Mankiw, en la
biblioteca (las citas, en la ficha), sobre la maquinaria de m20-m25.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_04 import _adas
import config


def _trayectoria(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    F, bh, Ac = _adas.estructura(dict(p, T=p["T_imp"]))
    M1 = p["M"] + p["dM"]
    pe = p["Pe0"]
    Ys, Ps = [], []
    for _ in range(T + 1):
        Y, P = _adas.equilibrio_corto(F, bh, Ac, M1, pe, p["lam"], p["Ystar"])
        Ys.append(Y); Ps.append(P)
        pe = P
    return np.array(Ys), np.array(Ps)


def _curvas(p):
    Ys, Ps = _trayectoria(p)
    t = np.arange(len(Ys))
    iY = 100 * Ys / p["Ystar"]
    iP = 100 * Ps / p["Pe0"]
    razon_m = 100 * (p["M"] + p["dM"]) / p["M"]
    return {"lineas": {"producto $Y_t$ (índice, $Y^*{=}100$)": (t, iY, config.AZUL2),
                       "precios $P_t$ (índice, $P_0{=}100$)": (t, iP, config.ROJO),
                       "neutralidad: $100 \\cdot M'/M$": (t, np.full(len(t), razon_m), config.GRIS)},
            "anotacion": (f"impacto: $Y$ sube a {iY[0]:.1f} — corto plazo NO neutral\n"
                          f"final: $Y \\to 100$ y $P \\to {razon_m:.1f}$ — largo plazo neutral\n"
                          f"el tránsito dura lo que $\\lambda$ permita")}


def _resultados(p):
    Ys, Ps = _trayectoria(p, T=400)
    Ys0, Ps0 = _trayectoria(p)
    return {"Y de impacto (t=0)": float(Ys0[0]),
            "Y de largo plazo": float(Ys[-1]),
            "P inicial": p["Pe0"], "P de largo plazo": float(Ps[-1]),
            "razón P_∞/P_0": float(Ps[-1]) / p["Pe0"],
            "razón M'/M": (p["M"] + p["dM"]) / p["M"],
            "períodos con brecha > 0.5": float(np.sum(np.abs(Ys0 - p["Ystar"]) > 0.5))}


def _ecuaciones_calibradas(p):
    Ys, Ps = _trayectoria(p)
    F, bh, Ac = _adas.estructura(dict(p, T=p["T_imp"]))
    return [f"$P_t = P_{{t-1}} + {p['lam']:.3f}\\,(Y_t - {p['Ystar']:.0f})$",
            f"$Y_t = ({F:.0f} + {bh:.2f} \\times {p['M'] + p['dM']:.0f}/P_t)/{Ac:.2f}$",
            f"$t = 0: \\quad Y = {Ys[0]:,.1f}, \\quad P = {Ps[0]:.2f}$",
            f"$P_\\infty/P_0 = M'/M = {(p['M'] + p['dM']) / p['M']:.3f}$"]


_P0 = {"dM": 60.0, "T": 15.0, "lam": 0.004,
       "c0": 100.0, "c1": 0.6, "I0": 150.0, "b": 20.0, "G": 200.0, "T_imp": 100.0,
       "k": 0.5, "h": 10.0, "M": 590.0, "Pe0": 2.0, "Ystar": 700.0}


def _v_neutral_largo():
    r = _resultados(_P0)
    razon_p, razon_m = r["razón P_∞/P_0"], r["razón M'/M"]
    ok = (abs(r["Y de largo plazo"] - _P0["Ystar"]) < 1e-6
          and abs(razon_p - razon_m) < 1e-6)
    return ok, (f"al final Y = Y* y P escala EXACTAMENTE con M "
                f"(razón P {razon_p:.4f} = razón M {razon_m:.4f})")


def _v_no_neutral_corto():
    r = _resultados(_P0)
    return r["Y de impacto (t=0)"] > _P0["Ystar"] + 1, \
        (f"de impacto Y = {r['Y de impacto (t=0)']:,.1f} > Y*: el mismo dinero que al final "
         "es velo, al principio es demanda")


def _v_rigidez_alarga():
    p_rigido = dict(_P0, lam=0.002)
    n1 = _resultados(_P0)["períodos con brecha > 0.5"]
    n2 = _resultados(p_rigido)["períodos con brecha > 0.5"]
    return n2 > n1, (f"con precios más rígidos (λ 0.004→0.002) la no-neutralidad dura más "
                     f"({n1:.0f} → {n2:.0f} períodos): λ es la vida útil de la política monetaria")


def _v_dosis_no_cambia_destino():
    r1 = _resultados(_P0)
    r2 = _resultados(dict(_P0, dM=120.0))
    ok = abs(r2["Y de largo plazo"] - _P0["Ystar"]) < 1e-6 and r2["P de largo plazo"] > r1["P de largo plazo"]
    return ok, "el doble de emisión NO deja más producto final — solo más precios: la dosis cambia P, no Y"


MODELO = Modelo(
    id="m35", nivel=6,
    nombre="Neutralidad del dinero",
    xlabel="Período $t$", ylabel="Índices (base = 100)",
    parametros=[
        Parametro("dM", _P0["dM"], 10, 200, 10, "Emisión permanente dM", grupo="experimento", unidad="u.m.",
                  definicion="aumento permanente del dinero nominal"),
        Parametro("lam", _P0["lam"], 0.001, 0.012, 0.001, "Pendiente de la SRAS λ (velocidad del ajuste)", grupo="estructura",
                  definicion="cuánto suben los precios por unidad de producto sobre el potencial (menos λ, más "
                             "rigidez)"),
        Parametro("T", _P0["T"], 5, 60, 1, "Períodos mostrados", grupo="experimento", unidad="períodos",
                  definicion="cuántos períodos se muestran"),
        Parametro("M", _P0["M"], 400, 800, 10, "Dinero inicial M", grupo="estructura", unidad="u.m.",
                  definicion="dinero nominal antes de la emisión"),
        Parametro("Ystar", _P0["Ystar"], 620, 780, 10, "Producto potencial Y*", grupo="estructura", unidad="u.m.",
                  definicion="producto potencial"),
        Parametro("Pe0", _P0["Pe0"], 1.5, 2.8, 0.1, "Precio inicial P0", grupo="estructura", unidad="índice",
                  definicion="precio esperado y vigente antes de la emisión"),
        Parametro("c1", _P0["c1"], 0.3, 0.85, 0.05, "Propensión a consumir c1", grupo="estructura",
                  definicion="fracción de la renta disponible adicional que se consume"),
        Parametro("b", _P0["b"], 8, 35, 1, "Sensibilidad de I a r (b)", grupo="estructura",
                  definicion="inversión que se descarta por cada punto de tasa"),
        Parametro("k", _P0["k"], 0.25, 0.9, 0.05, "Demanda de dinero por Y (k)", grupo="estructura",
                  definicion="dinero que se demanda por unidad de ingreso"),
        Parametro("h", _P0["h"], 5, 22, 1, "Demanda de dinero por r (h)", grupo="estructura",
                  definicion="dinero que se deja de demandar por punto de tasa"),
        Parametro("c0", _P0["c0"], 60, 180, 10, "Consumo autónomo c0", grupo="estructura", unidad="u.m.",
                  definicion="consumo autónomo"),
        Parametro("I0", _P0["I0"], 80, 260, 10, "Inversión autónoma I0", grupo="estructura", unidad="u.m.",
                  definicion="inversión autónoma"),
        Parametro("G", _P0["G"], 120, 300, 10, "Gasto público G", grupo="estructura", unidad="u.m.",
                  definicion="gasto público"),
        Parametro("T_imp", _P0["T_imp"], 20, 250, 10, "Impuestos T", grupo="estructura", unidad="u.m.",
                  definicion="impuestos de suma fija"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si a largo plazo el dinero es neutral, ¿por qué la política monetaria mueve el producto — y por "
                 "cuánto tiempo?",
        variables=[("Y_t, P_t", "producto y precios en el tránsito — endógenos"),
                   ("dM", "la emisión permanente — el experimento"),
                   ("λ", "pendiente de la SRAS: con menos λ los precios son más rígidos y la no-neutralidad dura más")],
        derivacion=["P_t = P_{t-1} = P_\\infty \\;\\Rightarrow\\; \\lambda\\,(Y_\\infty - Y^*) = 0 \\;\\Rightarrow\\; Y_\\infty = Y^*",
                    "A_c\\,Y^* = F + \\frac{b}{h}\\,\\frac{M}{P_\\infty} \\;\\Rightarrow\\; P_\\infty = \\frac{(b/h)\\,M}{A_c\\,Y^* - F}",
                    "\\frac{P_\\infty}{P_0} = \\frac{(b/h)\\,M'/(A_c Y^* - F)}{(b/h)\\,M/(A_c Y^* - F)} = \\frac{M'}{M}"],
        contexto=("Hume (1752) sabía que el dinero acaba en los precios y también que, antes, aumenta la actividad "
                  "(Mankiw, p. 423). Esa es la idea del modelo: EN EL TRÁNSITO, según la rigidez de precios, el "
                  "dinero mueve la producción; al final, solo los precios. La política monetaria vive en esa ventana."),
        autores=("Hume (1752), por Mankiw (p. 423); la ecuación de precios es de Mendoza Bellido (9.26) y la demanda "
                 "agregada, de Dornbusch y otros (8)."),
        supuestos=["Todo el aparato AD-AS dinámico (m20-m25): expectativas adaptativas, Y* fijo, dinero exógeno.",
                   "La emisión es PERMANENTE y de una vez (nivel, no tasa): la superneutralidad — que cambiar la TASA de emisión tampoco afecte lo real — es otra pregunta (m36 la matiza).",
                   "Sin costos de la inflación en sí (menú, redistribución): solo el mecanismo de ajuste."],
        ecuaciones=[
            Ecuacion("P_t = P_{t-1} + \\lambda\\,(Y_t - Y^*)", "no-neutralidad transitoria",
                     "el impacto es real porque el precio esperado es el de ayer: con más dinero Y supera a Y*, los "
                     "precios suben período a período y el producto vuelve.",
                     fuente=Fuente(75, "334", 334, "en el equilibrio estacionario, el nivel de precios debe mantenerse",
                                   "P = P(t−1) + λ(Y − Ȳ)"), numero="(9.26)",
                     relacion="literal",
                     notacion="Ȳ → Y*"),
            Ecuacion("Y_t = \\frac{F + \\frac{b}{h}\\,\\frac{M}{P_t}}{A_c}", "demanda agregada",
                     "la misma de m20: el dinero real mueve la demanda mientras los precios no se ajustan.",
                     fuente=Fuente(746, "243", 271, "al despejar el nivel de ingreso de equilibrio",
                                   "(8)"), numero="(8)",
                     relacion="algebra", pasos="de (8) con t = 0 y TR = −T",
                     notacion="Ā → F; 1/γ → Ac = (1 − c1) + bk/h"),
            Ecuacion("\\frac{P_\\infty}{P_0} = \\frac{M'}{M}", "neutralidad de largo plazo",
                     "la proporcionalidad cuantitativa (m34), ahora ALCANZADA por una trayectoria verificable en vez "
                     "de postulada.",
                     fuente=Fuente(746, "243", 271, "al despejar el nivel de ingreso de equilibrio",
                                   "(8)"), numero="(8)",
                     relacion="algebra",
                     pasos="en reposo Pt = Pt−1 y (9.26 de Mendoza Bellido, 75, p. 334) da Y = Y*; (8) con Y = Y* da "
                           "P = (b/h)M/(AcY* − F), proporcional a M",
                     notacion="Ā → F; 1/γ → Ac"),
        ],
        intuicion=("El gráfico cuenta la historia en dos líneas: el producto sube y regresa (una comba); los precios "
                   "suben y se quedan (una escalera). El área bajo la comba es lo que la política monetaria puede "
                   "'comprar'; la altura de la escalera, lo que siempre paga."),
        equilibrio=("El punto fijo del tránsito es (Y*, P0·M'/M); la simulación llega a él (verificado con precisión "
                    "1e-6) si la partida es el reposo de M, como en la base."),
        limitaciones=[
            "Con expectativas RACIONALES y anuncio previo, el tránsito se comprime o desaparece (m42): esta duración "
            "es la de precios que miran al período anterior.",
            "Superneutralidad no incluida: inflaciones permanentes distorsionan saldos reales y recaudan señoreaje (m36) — el dinero no es velo para la TASA.",
            "Y* fijo: si una recesión dañara el producto potencial, el dinero no sería neutral ni al final.",
        ],
        evolucion=("Cierra la trilogía cuantitativa (m22 estático, m23 corto plazo, "
                   "m35 la película completa) y plantea LA pregunta operativa: si solo "
                   "el tránsito es real, ¿cómo usarlo bien? m38 (regla), m40 (metas) y "
                   "m41 (credibilidad) son tres respuestas institucionales."),
        fuentes=[Fuente(1052, "561", 562, "A largo plazo, el nivel esperado de precios sube",
                        "el tránsito: las expectativas suben hasta que el producto vuelve a su nivel natural"),
                 Fuente(1052, "206", 207, "Esta falta de relevancia del dinero sobre las variables reales se denomina neutralidad monetaria",
                        "la neutralidad de largo plazo")],
        graficos=[FuenteGrafica("deriva", Fuente(75, "334", 334, "en el equilibrio estacionario, el nivel de precios debe mantenerse",
                                "P = P(t−1) + λ(Y − Ȳ)"),
                                "(9.26)",
                                ejes="tiempo en abscisas; producción y precios en ordenadas (índices con base 100)",
                                como="La senda de la producción que sube y vuelve a su nivel y la de los precios que "
                                     "sube hasta M′/M, de (9.26) y la demanda (8) de 746. No es la curva de Figura "
                                     "8.10 (Calibre 1093, p. 190): se toma solo su idea.",
                                busqueda=[1093, 1052, 182, 75])],
    ),
    escenarios=[
        Escenario("experimento_de_hume", "emisión permanente dM = 90 (≈15%)",
                  {"dM": 90.0},
                  "Y sube ~4.8% de impacto y regresa; P termina exactamente 15.3% "
                  "arriba: la comba y la escalera.",
                  cadena=["↑M permanente", "M/P sube (Pe contratado)", "↓r ⇒ ↑I ⇒ ↑Y (impacto real)",
                          "brecha ⇒ sorpresas de precios", "SRAS sube período a período",
                          "Y→Y*, P escala con M: velo al final"],
                  fuente=Fuente(1052, "423", 424, "los precios suben gradualmente, primero el de una mercancía",
                                "la cita de Hume: primero la industria, después los precios")),
        Escenario("doble_dosis", "emisión del doble (dM = 120)",
                  {"dM": 120.0},
                  "más impacto transitorio (744.4 en vez de 722.7) y MISMO producto final: P termina 20.3% arriba en "
                  "vez de 10.2%.",
                  cadena=["↑↑M", "impacto real mayor", "el mismo mecanismo de ajuste",
                          "destino real idéntico (Y*)", "solo P termina más arriba"],
                  fuente=Fuente(1052, "179", 180, "implica que el nivel de precios es proporcional a la oferta monetaria",
                                "el doble de dinero, el doble de alza final de precios")),
        Escenario("precios_de_hielo", "rigidez extrema (λ = 0.001)",
                  {"lam": 0.001},
                  "la comba se estira: la brecha tarda 24 períodos en bajar de 0.5, en vez de 7 (con 15 períodos "
                  "mostrados no termina); el efecto real es mayor y dura más.",
                  cadena=["↓λ", "las sorpresas de precios corrigen lento",
                          "la brecha sobrevive muchos períodos", "ventana de política larga"],
                  fuente=Fuente(1052, "559", 560, "la curva de oferta agregada a corto plazo es relativamente plana",
                                "los precios responden lentamente: el efecto real dura más")),
        Escenario("precios_de_mercurio", "flexibilidad alta (λ = 0.010)",
                  {"lam": 0.010},
                  "el impacto es menor (Y sube a 713.5 en vez de 722.7) y la brecha se cierra en 4 períodos en vez "
                  "de 7.",
                  cadena=["↑λ", "los precios absorben antes el dinero",
                          "comba menor", "la neutralidad llega antes"],
                  fuente=Fuente(1052, "559", 560, "Los países de inflación elevada tienen unas curvas de oferta agregada a corto plazo inclinadas",
                                "precios flexibles: el efecto real se apaga pronto")),
    ],
    verificaciones=[
        Verificacion("neutralidad de largo plazo exacta (Y=Y*, P∝M)", _v_neutral_largo),
        Verificacion("no-neutralidad de impacto (Y0 > Y*)", _v_no_neutral_corto),
        Verificacion("más rigidez ⇒ tránsito más largo", _v_rigidez_alarga),
        Verificacion("la dosis cambia P, nunca el Y final", _v_dosis_no_cambia_destino),
    ],
    notas="La comba (Y) y la escalera (P): toda la política monetaria vive en la comba.",
)

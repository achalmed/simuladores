"""simuladores/macro/modelos/nivel_09/m63_deuda_publica.py — la deuda pública: la bola de nieve (nivel 9).

La identidad de m62 iterada en el tiempo:
  B_{t+1} = (1+r)·B_t − SP_t        (SP: superávit primario; déficit si <0)
Sin crecimiento del PIB todavía (m64 lo trae), la aritmética es cruel:
  con SP = 0, la deuda crece EXACTAMENTE a tasa r (interés compuesto);
  el único SP que congela la deuda es  SP* = r·B_0  (servirla completa);
  con déficit primario, la bola acelera: intereses sobre intereses.

Procedencia: Blanchard (Calibre 1093 y 9910) y De Gregorio (182), en la
biblioteca; calibración didáctica.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _senda(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    B = np.empty(T + 1)
    B[0] = p["B0"]
    for t in range(T):
        B[t + 1] = (1 + p["r"] / 100) * B[t] - p["SP"]
    return np.arange(T + 1), B


def _curvas(p):
    t, B = _senda(p)
    sp_estrella = p["r"] / 100 * p["B0"]
    return {"lineas": {"deuda $B_t$": (t, B, config.ROJO),
                       "deuda inicial $B_0$": (t, np.full(len(t), p["B0"]), config.GRIS)},
            "anotacion": (f"$B_{{t+1}} = {1 + p['r'] / 100:.3f}\\,B_t {-p['SP']:+.1f}$\n"
                          f"$SP^*$ que congela la deuda $= r\\,B_0 = {sp_estrella:.1f}$\n"
                          f"tu $SP = {p['SP']:.0f}$: "
                          f"{'la bola crece' if p['SP'] < sp_estrella else 'la deuda cede o se congela'}")}


def _resultados(p):
    t, B = _senda(p)
    return {"deuda final B_T": float(B[-1]),
            "crecimiento total (%)": 100 * (float(B[-1]) / p["B0"] - 1),
            "SP* que congela (= r·B0)": p["r"] / 100 * p["B0"],
            "intereses del primer año": p["r"] / 100 * p["B0"],
            "años para duplicar (sin SP)": float(np.log(2) / np.log(1 + p["r"] / 100))}


def _ecuaciones_calibradas(p):
    t, B = _senda(p)
    r, T = p["r"] / 100, len(t) - 1
    return [f"$B_{{{T}}} = {p['B0']:.0f}\\times{1 + r:.3f}^{{{T}}} - ({p['SP']:.1f})\\,"
            f"\\frac{{{1 + r:.3f}^{{{T}}} - 1}}{{{r:.3f}}} = {float(B[-1]):,.0f}$",
            f"$SP^* = {p['r'] / 100:.2f} \\times {p['B0']:.0f} = {p['r'] / 100 * p['B0']:.1f}$"]


_P0 = {"B0": 200.0, "r": 5.0, "SP": -10.0, "T": 30.0}


def _v_recursion():
    t, B = _senda(_P0)
    res = np.max(np.abs(B[1:] - ((1 + _P0["r"] / 100) * B[:-1] - _P0["SP"])))
    return res < 1e-9, f"la recursión de m62 se cumple exacta en toda la senda (residuo {res:.1e})"


def _v_congelamiento():
    sp = _P0["r"] / 100 * _P0["B0"]
    t, B = _senda(dict(_P0, SP=sp), T=100)
    return bool(np.all(np.abs(B - _P0["B0"]) < 1e-6)), \
        (f"con SP = r·B0 = {sp:.0f}, la deuda queda EXACTAMENTE congelada para siempre: "
         "servir los intereses es correr para quedarse en el sitio")


def _v_interes_compuesto():
    t, B = _senda(dict(_P0, SP=0.0), T=50)
    teo = _P0["B0"] * (1 + _P0["r"] / 100) ** 50
    return abs(float(B[-1]) - teo) < 1e-6, \
        (f"con SP=0 la deuda crece exactamente a (1+r)^t: B_50 = {float(B[-1]):,.0f}, "
         "solo con los intereses")


def _v_duplicacion():
    t, B = _senda(dict(_P0, SP=0.0), T=60)
    teo = np.log(2) / np.log(1 + _P0["r"] / 100)
    idx = int(np.argmax(B >= 2 * _P0["B0"]))
    return abs(idx - np.ceil(teo)) < 1 + 1e-9, \
        f"la deuda se duplica en ⌈{teo:.1f}⌉ años (regla del ln2): simulación = fórmula"


MODELO = Modelo(
    id="m63", nivel=9,
    nombre="Deuda pública (la bola de nieve)",
    xlabel="Año $t$", ylabel="Deuda $B_t$ (u.m.)",
    parametros=[
        Parametro("SP", _P0["SP"], -30, 30, 2.5, "Superávit primario SP", grupo="decisión",
                  definicion="negativo = déficit primario; la ÚNICA perilla de control", unidad="u.m."),
        Parametro("r", _P0["r"], 1, 12, 0.5, "Tasa de interés r (%)", grupo="mercado", unidad="%",
                  definicion="tasa que paga la deuda"),
        Parametro("B0", _P0["B0"], 50, 500, 25, "Deuda inicial B0", grupo="herencia", unidad="u.m.",
                  definicion="deuda en el año 0"),
        Parametro("T", _P0["T"], 10, 60, 5, "Años simulados", grupo="experimento", unidad="años",
                  definicion="cuántos años se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué las deudas 'manejables' se vuelven inmanejables solas — y cuál es el único freno?",
        variables=[("B_t", "la deuda — crece sola a tasa r si nadie la sirve"),
                   ("SP", "el superávit primario — el único control de la política"),
                   ("SP* = r·B0", "el precio de congelar — servir la herencia completa")],
        derivacion=["B_{t+1} = (1+r)\\,B_t - SP \\;\\;(m62\\;iterada)",
                    "SP = 0 \\Rightarrow B_t = B_0\\,(1+r)^t",
                    "B_{t+1} = B_t = B_0 \\Rightarrow SP^* = r\\,B_0"],
        contexto=("El interés compuesto trabaja también contra el fisco. Esta es la mecánica desnuda: sin un "
                  "crecimiento económico que la licúe (m64), toda deuda con déficit primario es una bola de "
                  "nieve, y ni el déficit primario cero la detiene: la deuda sigue creciendo a tasa r. Para "
                  "congelarla hace falta un superávit que pague los intereses, y su tamaño, r·B, lo fijan el "
                  "pasado (B) y el mercado (r)."),
        autores=("La dinámica de la deuda en Blanchard (1093 y 9910) y en De Gregorio (182)."),
        supuestos=["Sin PIB: los niveles absolutos exageran — el ratio deuda/PIB (m64) es la métrica real y trae el gran alivio (g).",
                   "r constante y exógena: sin prima de riesgo creciente con B (el círculo vicioso llega en m65/m76).",
                   "SP constante: la política real ajusta — la pregunta es si ALCANZA (m65)."],
        ecuaciones=[
            Ecuacion("B_t = B_0(1+r)^t - SP\\,\\frac{(1+r)^t - 1}{r}", "la senda cerrada",
                     "interés compuesto contra anualidad: la carrera entre la herencia "
                     "capitalizándose y el esfuerzo primario acumulándose.",
                     fuente=Fuente(1093, "486", 519, "La deuda existente al final del año t es igual a",
                                   "Bt = (1 + r)Bt−1 + Gt − Tt"), numero="[21.3]",
                     notacion="−(G − T) → SP constante; suma geométrica de la recursión",
                     relacion="algebra",
                     pasos="de [21.3], B(t) = (1 + r)B(t−1) + (G − T), con −(G − T) = SP constante: se itera "
                           "desde B0 y se suma la serie geométrica de (1 + r)"),
            Ecuacion("SP^* = r\\,B_0", "el precio de la paz",
                     "congelar la deuda exige entregar cada año exactamente los intereses: ni un "
                     "sol para nada más — por eso el ratio a PIB (m64) cambia todo.",
                     fuente=Fuente(1093, "489", 522, "mentar un superávit primario igual a los intereses reales pagados por la deuda existente",
                                   "SP = rB"), numero="s. n.",
                     relacion="algebra",
                     notacion="SP* = r·B0",
                     pasos="en [21.2], con Bt = Bt−1, el superávit T − G es r·Bt−1: lo que la obra enuncia en "
                           "palabras, superávit primario igual a los intereses reales"),
        ],
        intuicion=("La trampa psicológica fiscal: 'déficit cero' SUENA a disciplina, "
                   "pero con primario cero la deuda crece a tasa r igual — los "
                   "intereses se pagan con deuda nueva. El gráfico lo hace visible: "
                   "la única línea plana es la de SP = r·B0. Todo lo demás — la "
                   "espera, el 'ya casi', el déficit pequeñito — es la bola "
                   "engordando a interés compuesto."),
        equilibrio=("La deuda se estaciona solo en B* = SP/r, es decir, si SP = r·B0. Ese punto es inestable: si "
                    "SP < r·B0 la deuda crece sin límite y, si SP > r·B0, baja hasta pagarse. A medida que B "
                    "crece, el SP* requerido crece con ella."),
        limitaciones=[
            "Sin PIB ni inflación: el crecimiento nominal licúa deudas — m64 introduce (r−g), la resta que decide todo.",
            "r fija: los mercados suben r cuando B asusta (m48: prima) — la bola real acelera en las malas.",
            "Sin estructura de plazos ni moneda: la deuda en dólares sigue otra aritmética (m84, m110).",
        ],
        evolucion=("m64 divide esta ecuación por el PIB y aparece el término (r−g) "
                   "— la aritmética amable o cruel según quién gane la carrera. m65 "
                   "convierte la mecánica en diagnóstico (¿cuánta deuda cabe?) y "
                   "m76 en drama (¿qué pasa cuando el mercado dice basta?)."),
        fuentes=[Fuente(182, "140", 161, "escribir la restricción presupuestaria del gobierno asumiendo que paga un interés real",
                        "la recursión de la deuda"),
                 Fuente(9910, "459", 483, "estabilizar la deuda significa modificar los",
                        "el superávit que deja la deuda constante")],
        graficos=[FuenteGrafica("deriva", Fuente(1093, "486", 519, "La deuda existente al final del año t es igual a", "Bt = (1 + r)Bt−1 + Gt − Tt"),
                                "[21.3]", ejes="año en abscisas; deuda en ordenadas",
                                como="Las sendas de la deuda de los paneles b) y c): la que crece con los intereses y la estabilizada; en líneas y no en barras, sin los impuestos. No es la curva de Figura 21.2 (Calibre 1093, p. 487): se toma solo su idea.",
                                busqueda=[1093, 9910, 182])],
    ),
    escenarios=[
        Escenario("deficit_cronico", "déficit primario mayor, de 15, por 30 años",
                  {"SP": -15.0},
                  "la deuda pasa de 200 a 1,861: intereses sobre intereses y déficit nuevo cada año (con el "
                  "déficit base de 10 llegaba a 1,529).",
                  cadena=["déficit primario", "se financia con deuda", "más intereses mañana",
                          "que se financian con más deuda", "B crece más rápido que a la tasa r"],
                  fuente=Fuente(9910, "458", 482, "Todos los años el Gobierno debe emitir más deuda para pagar los intereses",
                                "intereses sobre intereses, más el déficit")),
        Escenario("deficit_cero_enganoso", "primario equilibrado (SP = 0)",
                  {"SP": 0.0},
                  "aun sin déficit primario, la deuda crece 332% en 30 años: el "
                  "'déficit cero' no detiene el interés compuesto.",
                  cadena=["SP = 0", "los intereses se pagan con deuda nueva", "B crece exactamente a (1+r)^t",
                          "duplicación cada 14.2 años"],
                  fuente=Fuente(9910, "458", 482, "mientras el Gobierno mantenga un déficit primario igual a cero, la deuda crece a una",
                                "la deuda crece a la tasa r")),
        Escenario("servir_la_deuda", "el superávit exacto: SP = r·B0 = 10",
                  {"SP": 10.0},
                  "la línea perfectamente plana: congelar cuesta TODO el servicio "
                  "de intereses, cada año, para siempre — o hasta que g ayude (m64).",
                  cadena=["SP = r·B0", "los intereses se pagan con primario",
                          "no se emite deuda nueva", "B constante exacta"],
                  fuente=Fuente(9910, "459", 483, "Para eliminar el déficit, el Gobierno debe obtener un superávit primario igual a los",
                                "SP = rB: deuda constante")),
        Escenario("tasas_de_castigo", "el mercado sube r a 9%",
                  {"r": 9.0},
                  "el mismo déficit duplica la deuda en 6 años en vez de 9, y el SP* que congela la deuda pasa de "
                  "10 a 18.",
                  cadena=["↑r (mercado, m48)", "la bola acelera",
                          "SP* = r·B0 salta", "la meta se aleja mientras se corre (m65)"],
                  fuente=Fuente(9910, "459", 483, "cuánto más alto sea el tipo de inte",
                                "r mayor: la deuda crece más y cuesta más pararla")),
    ],
    verificaciones=[
        Verificacion("recursión de m62 exacta en toda la senda", _v_recursion),
        Verificacion("SP = r·B0 congela la deuda exactamente", _v_congelamiento),
        Verificacion("con SP=0, crecimiento (1+r)^t exacto", _v_interes_compuesto),
        Verificacion("duplicación en ln2/ln(1+r) años", _v_duplicacion),
    ],
    notas="El interés compuesto contra el fisco: hasta el 'déficit cero' pierde. El alivio (g) llega en m64.",
)

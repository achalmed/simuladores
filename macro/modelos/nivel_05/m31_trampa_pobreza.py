"""simuladores/macro/modelos/nivel_05/m31_trampa_pobreza.py — trampa de pobreza: equilibrios múltiples (nivel 5).

Solow con una NO-convexidad: la productividad depende del nivel de capital
(umbral de infraestructura/escala/instituciones):
  A(k) = A_baja si k < k_umbral ;  A_alta si k ≥ k_umbral
Resultado: DOS estados estacionarios estables (trampa y prosperidad)
separados por el umbral. La historia (k0) decide el destino — histéresis —
y la ayuda solo sirve si cruza el umbral ("big push").

Procedencia: De Gregorio (p. 314, dos valores de A según el capital) y Barro
y Sala-i-Martin (pp. 74-77), en la biblioteca (las citas, en la ficha);
calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_05 import _solow
import config


def _A(k, p):
    return p["A_alta"] if k >= p["umbral"] else p["A_baja"]


def _ngd(p):
    return p["n"] + p["delta"]


def _tray(k0, p, T):
    k = np.empty(int(T) + 1)
    k[0] = k0
    for t in range(int(T)):
        k[t + 1] = k[t] + p["s"] * _A(k[t], p) * k[t] ** p["alpha"] - _ngd(p) * k[t]
    return k


def _equilibrios(p):
    ngd = _ngd(p)
    k_bajo = _solow.k_estrella(p["s"], p["A_baja"], p["alpha"], ngd)
    k_alto = _solow.k_estrella(p["s"], p["A_alta"], p["alpha"], ngd)
    hay_trampa = k_bajo < p["umbral"] <= k_alto
    return k_bajo, k_alto, hay_trampa


def _curvas(p):
    ngd = _ngd(p)
    k_bajo, k_alto, hay_trampa = _equilibrios(p)
    k1 = np.linspace(0.15 * p["umbral"], p["umbral"], 150)
    k2 = np.linspace(p["umbral"], max(12.0, 1.4 * k_alto), 150)
    k_all = np.linspace(0.15 * p["umbral"], max(12.0, 1.4 * k_alto), 2)
    destino = _tray(p["k0"] + p["ayuda"], p, 800)[-1]
    return {"lineas": {"$s\\,f(k)/k$ con $A_{baja}$ ($k<$ umbral)": (k1, p["s"] * p["A_baja"] * k1 ** (p["alpha"] - 1), config.ROJO),
                       "$s\\,f(k)/k$ con $A_{alta}$ ($k\\geq$ umbral)": (k2, p["s"] * p["A_alta"] * k2 ** (p["alpha"] - 1), config.VERDE),
                       "$n+\\delta$": (k_all, np.full(2, ngd), config.GRIS)},
            "puntos": [(k_bajo, ngd, f"trampa $k^*_b={k_bajo:.1f}$"),
                       (k_alto, ngd, f"prosperidad $k^*_a={k_alto:.1f}$"),
                       (p["umbral"], ngd, "umbral")],
            "anotacion": (f"{'DOS equilibrios estables' if hay_trampa else 'la trampa NO existe con estos parámetros'}\n"
                          f"partida $k_0{{+}}ayuda = {p['k0'] + p['ayuda']:.1f}$ → destino $k = {destino:.1f}$")}


def _resultados(p):
    k_bajo, k_alto, hay_trampa = _equilibrios(p)
    destino = float(_tray(p["k0"] + p["ayuda"], p, 800)[-1])
    return {"k* de la trampa": k_bajo,
            "k* de la prosperidad": k_alto,
            "¿hay trampa? (1=sí)": 1.0 if hay_trampa else 0.0,
            "partida efectiva k0+ayuda": p["k0"] + p["ayuda"],
            "destino de largo plazo": destino,
            "y en el destino": float(_A(destino, p) * destino ** p["alpha"]),
            "razón de ingresos alto/bajo": (_A(k_alto, p) * k_alto ** p["alpha"])
                                           / (_A(k_bajo, p) * k_bajo ** p["alpha"])}


def _ecuaciones_calibradas(p):
    kb, ka, _hay = _equilibrios(p)
    return [f"$A(k) = {p['A_baja']:.2f}\\;(k < {p['umbral']:.2f}), \\quad {p['A_alta']:.2f}\\;(k \\geq {p['umbral']:.2f})$",
            f"$k^*_b = ({p['s']:.2f} \\times {p['A_baja']:.2f}/{_ngd(p):.3f})^{{1/{1 - p['alpha']:.2f}}} = {kb:.2f}$",
            f"$k^*_a = ({p['s']:.2f} \\times {p['A_alta']:.2f}/{_ngd(p):.3f})^{{1/{1 - p['alpha']:.2f}}} = {ka:.2f}$"]


_P0 = {"s": 0.20, "A_baja": 0.6, "A_alta": 1.2, "umbral": 3.0,
       "alpha": 0.33, "n": 0.01, "delta": 0.05, "k0": 1.5, "ayuda": 0.0}


def _v_dos_equilibrios():
    k_bajo, k_alto, hay = _equilibrios(_P0)
    ngd = _ngd(_P0)
    r_b = _P0["s"] * _P0["A_baja"] * k_bajo ** _P0["alpha"] - ngd * k_bajo
    r_a = _P0["s"] * _P0["A_alta"] * k_alto ** _P0["alpha"] - ngd * k_alto
    ok = hay and abs(r_b) < 1e-12 and abs(r_a) < 1e-12
    return ok, (f"coexisten dos EE estables: trampa k*={k_bajo:.2f} (<umbral) y "
                f"prosperidad k*={k_alto:.2f} (≥umbral), ambos puntos fijos exactos")


def _v_ayuda_timida():
    k_bajo, _, _ = _equilibrios(_P0)
    final = _tray(_P0["k0"] + 1.0, _P0, 2000)[-1]
    return abs(final - k_bajo) < 1e-6, ("ayuda de 1.0 (no cruza el umbral): la economía ACABA en la misma "
                                        f"trampa (k={final:.2f}) — la ayuda no cambió el destino")


def _v_gran_empuje():
    _, k_alto, _ = _equilibrios(_P0)
    final = _tray(_P0["k0"] + 2.0, _P0, 2000)[-1]
    return abs(final - k_alto) < 1e-6, ("ayuda de 2.0 (cruza el umbral): despegue permanente hasta "
                                        f"k={final:.2f} — el big push funciona SOLO si es suficiente")


def _v_histeresis():
    k_bajo, k_alto, _ = _equilibrios(_P0)
    f1 = _tray(2.0, _P0, 2000)[-1]
    f2 = _tray(4.0, _P0, 2000)[-1]
    ok = abs(f1 - k_bajo) < 1e-6 and abs(f2 - k_alto) < 1e-6
    return ok, ("mismos parámetros, destinos opuestos según k0 (2.0→trampa, 4.0→prosperidad): "
                "la HISTORIA importa — histéresis, lo que m30 descartaba")


MODELO = Modelo(
    id="m31", nivel=5,
    nombre="Trampa de pobreza",
    xlabel="Capital por trabajador ($k$)", ylabel="$s\\,f(k)/k$  y  $n + \\delta$",
    parametros=[
        Parametro("ayuda", _P0["ayuda"], 0.0, 4.0, 0.25, "Ayuda/inversión externa (Δk0)", grupo="política",
                  definicion="capital inyectado de una vez: ¿cruza el umbral?"),
        Parametro("k0", _P0["k0"], 0.3, 10.0, 0.25, "Capital inicial k0", grupo="historia",
                  definicion="capital por trabajador con que parte la economía"),
        Parametro("umbral", _P0["umbral"], 1.5, 6.0, 0.25, "Umbral de despegue", grupo="tecnología",
                  definicion="escala mínima (infraestructura, instituciones) para A alta"),
        Parametro("A_baja", _P0["A_baja"], 0.3, 1.0, 0.05, "Productividad bajo el umbral", grupo="tecnología",
                  definicion="productividad mientras el capital no llega al umbral"),
        Parametro("A_alta", _P0["A_alta"], 0.8, 2.0, 0.05, "Productividad sobre el umbral", grupo="tecnología",
                  definicion="productividad desde el umbral"),
        Parametro("s", _P0["s"], 0.05, 0.5, 0.01, "Tasa de ahorro s", grupo="estructura",
                  definicion="fracción del ingreso que se ahorra e invierte"),
        Parametro("alpha", _P0["alpha"], 0.2, 0.5, 0.01, "Participación del capital α", grupo="estructura",
                  definicion="elasticidad del producto respecto del capital"),
        Parametro("n", _P0["n"], 0.0, 0.04, 0.005, "Crecimiento poblacional n", grupo="estructura",
                  unidad="por período",
                  definicion="crecimiento de la población, que diluye el capital por trabajador"),
        Parametro("delta", _P0["delta"], 0.02, 0.10, 0.005, "Depreciación δ", grupo="estructura",
                  unidad="por período",
                  definicion="fracción del capital que se desgasta cada período"),
    ],
    curvas=_curvas,
    resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué una economía puede no despegar nunca — y cuándo la ayuda sirve y cuándo no cambia nada?",
        variables=[("k", "capital por trabajador — endógena, con DOS destinos posibles"),
                   ("A(k)", "productividad dependiente de la escala — la no-convexidad"),
                   ("k0, ayuda", "historia y política — deciden el lado del umbral")],
        derivacion=["A(k) = A_b \\;(k<\\bar{k}), \\;\\; A_a \\;(k\\geq\\bar{k})",
                    "s\\,A(k)\\,k^{\\alpha} = (n+\\delta)\\,k \\;\\Rightarrow\\; k^*_b = \\Big(\\frac{s\\,A_b}{n+\\delta}\\Big)^{\\frac{1}{1-\\alpha}}, \\quad k^*_a = \\Big(\\frac{s\\,A_a}{n+\\delta}\\Big)^{\\frac{1}{1-\\alpha}}",
                    "k^*_b < \\bar{k} \\leq k^*_a"],
        contexto=("m30 dijo que la estructura decide el destino; este modelo pregunta ¿y si la estructura DEPENDE "
                  "del nivel? Si la productividad exige una escala mínima, la curva de ahorro salta en el umbral y "
                  "aparecen dos mundos autosostenidos: pobreza que se perpetúa y prosperidad que se financia sola. "
                  "Es la idea del 'gran empuje' (big push): Barro y Sala-i-Martin (p. 74) la remiten a Lewis (1954) "
                  "y, en su forma moderna, a Murphy, Shleifer y Vishny (1989)."),
        autores=("Lewis (1954) y Murphy, Shleifer y Vishny (1989), citados por Barro y Sala-i-Martin (p. 74); la "
                 "variante con dos valores de A es de De Gregorio (p. 314)."),
        supuestos=["No-convexidad: A salta en un umbral de k (escala mínima) — TODO el resultado descansa aquí.",
                   "El umbral es de capital físico por simplicidad (podría ser humano, institucional, de demanda).",
                   "Los demás de Solow (s exógena, economía cerrada: la ayuda externa entra solo como Δk0)."],
        ecuaciones=[
            Ecuacion("A(k) = \\begin{cases} A_b & k < \\bar{k} \\\\ A_a & k \\geq \\bar{k}\\end{cases}",
                     "productividad con umbral",
                     "por debajo del umbral la economía es estructuralmente menos productiva: poca infraestructura, "
                     "mercados ralos, informalidad.",
                     fuente=Fuente(182, "314", 335, "Otra manera análoga de explicar trampas de pobreza es suponer que la",
                                   "dos valores de A según el nivel de capital"), numero="s. n.",
                     relacion="literal",
                     notacion="dos valores de A según el capital; el exponente 1 − α de la obra es aquí α"),
            Ecuacion("k^*_b < \\bar{k} \\leq k^*_a", "condición de existencia de la trampa",
                     "cada régimen debe ser consistente con su lado del umbral: si A_b mejora lo suficiente, k*_b "
                     "cruza el umbral y la trampa DESAPARECE — la reforma estructural como alternativa al big push.",
                     fuente=Fuente(150, "76", 95, "is a stable steady state: it is a poverty trap in",
                                   "k*_low < k̃ y otro estado estacionario alto y estable"), numero="s. n.",
                     relacion="algebra",
                     pasos="cada estado estacionario (1.27), k* = [sA/(n + δ)]^{1/(1 − α)}, queda en su lado del "
                           "umbral: k*_low < k̃ y k*_high > k̃",
                     notacion="k*_low → k*_b; k̃ → umbral; k*_high → k*_a"),
        ],
        intuicion=("En Solow clásico toda ayuda acerca al único k*; aquí hay un punto de quiebre: por debajo del "
                   "umbral, la economía se detiene en la trampa y la ayuda insuficiente solo acorta el camino hasta "
                   "ella (verificado: con +1.0 de capital acaba en el mismo 2.81); por encima, el sistema se "
                   "financia solo. De ahí dos políticas: el gran empuje (cruzar el umbral de una vez) y la reforma "
                   "estructural (subir A_baja hasta que la trampa deje de existir)."),
        equilibrio=("Dos EE estables separados por el umbral (que no es un estado estacionario: ahí salta la curva). "
                    "Histéresis verificada: mismos parámetros, destino según la historia. La convergencia "
                    "condicional de m30 se rompe: aquí ni la estructura basta, importa el punto de partida."),
        limitaciones=[
            "El salto discreto de A es una caricatura: otros modelos derivan el tramo de rendimientos crecientes de "
            "dos tecnologías (Barro y Sala-i-Martin, pp. 74-76).",
            "El modelo no dice cómo distinguir una trampa de unos fundamentos malos que persisten.",
            "La ayuda como Δk0 de una vez ignora incentivos, absorción y gobernanza.",
        ],
        evolucion=("Última pieza del aparato de convergencia: m30 (estructura) + m31 (historia y umbrales). Lo que "
                   "sigue ataca el otro flanco de Solow: ¿y si los rendimientos no decrecen? m32 (AK) los hace "
                   "constantes; m33 (capital humano) los suaviza."),
        fuentes=[Fuente(150, "74", 93, "stable steady state with low levels of per capita output and capital stock",
                        "qué es una trampa de pobreza y por qué es estable"),
                 Fuente(182, "312", 333, "queden estancados en situaciones de pobreza",
                        "la trampa de pobreza dentro del modelo de Solow")],
        graficos=[FuenteGrafica("reproduce", Fuente(182, "313", 334, "Trampa de la pobreza",
                                       "dos curvas por régimen y n + δ"),
                                "Figura 12.1",
                                ejes="k en abscisas; f(k)/k por el ahorro y δ + n en ordenadas",
                                como="La curva decreciente que salta en el umbral, sus dos cruces y la recta δ + n. La curva es "
                                     "el producto s·f(k)/k: en la figura salta s y aquí A (la variante de la p. 314), lo mismo en s·A.")],
    ),
    escenarios=[
        Escenario("sin_ayuda", "la economía parte más atrás, en k0 = 0.8, dentro de la cuenca de la trampa",
                  {"ayuda": 0.0, "k0": 0.8},
                  "converge a k*=2.8 y se queda: pobreza DE EQUILIBRIO — estable, "
                  "autosostenida, sin fuerza interna que la rompa.",
                  cadena=["k0 < umbral", "régimen A_baja", "gravita a k*_bajo",
                          "ingresos bajos → ahorro bajo en niveles", "pobreza autosostenida"],
                  fuente=Fuente(150, "77", 96, "natural tendency is to return to the development trap at",
                                "por debajo del umbral vuelve a la trampa")),
        Escenario("ayuda_timida", "inyección de capital de 1.0 (no cruza el umbral)",
                  {"ayuda": 1.0},
                  "k salta a 2.5, sigue bajo el umbral… y crece solo hasta 2.8, el mismo destino que sin ayuda: "
                  "llega antes, pero no sale de la trampa.",
                  cadena=["k0+ayuda = 2.5 < umbral", "sigue en régimen A_baja",
                          "la inversión iguala a la reposición antes del umbral", "se detiene en k*_bajo",
                          "mismo destino que sin ayuda"],
                  fuente=Fuente(182, "314", 335, "una cantidad insuficiente de capital puede ser que la ayuda no sirva para sacar",
                                "la ayuda insuficiente")),
        Escenario("gran_empuje", "big push de 2.0 (cruza el umbral)",
                  {"ayuda": 2.0},
                  "k0+ayuda = 3.5 ≥ umbral: cambia el régimen, la inversión supera a "
                  "la reposición y la economía despega SOLA hasta k*=7.9.",
                  cadena=["k0+ayuda ≥ umbral", "régimen A_alta", "inversión > reposición",
                          "despegue autosostenido", "k*_alto: prosperidad permanente"],
                  fuente=Fuente(150, "77", 96, "it tends to grow further to reach still higher levels of k",
                                "pasado el umbral, crece hasta k*_high")),
        Escenario("reforma_estructural", "subir A_baja a 0.9 elimina la trampa",
                  {"A_baja": 0.9},
                  "con A_baja=0.9, k*_bajo=5.2 > umbral: el equilibrio pobre deja de "
                  "existir y la economía despega SIN ayuda — la alternativa al big push.",
                  cadena=["↑A_baja (reforma)", "k*_bajo cruza el umbral", "la trampa deja de existir",
                          "un solo destino: prosperidad", "reforma > transferencia"],
                  fuente=Fuente(150, "43", 62, "economically equivalent to a poorer level of technology",
                                "instituciones como nivel de la tecnología: con A_baja mayor, k*_b pasa el umbral")),
    ],
    verificaciones=[
        Verificacion("dos equilibrios estables coexisten (puntos fijos exactos)", _v_dos_equilibrios),
        Verificacion("la ayuda tímida no cambia el destino (acaba en la trampa)", _v_ayuda_timida),
        Verificacion("el gran empuje escapa (despegue permanente)", _v_gran_empuje),
        Verificacion("histéresis: la historia decide el destino", _v_histeresis),
    ],
    notas="La primera vez que la HISTORIA (k0) decide el destino: adiós a la convergencia garantizada.",
)

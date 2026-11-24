"""simuladores/micro/modelos/nivel_11/u51_discriminacion.py — discriminación en el mercado de trabajo por el prejuicio de los clientes (sección XI).

Parkin, capítulo 19 (figura 19.8): dos grupos de trabajadores con la misma capacidad y la misma oferta, o·L. Su valor del producto
marginal es A − s·L; si los clientes tienen prejuicios, el que perciben es A − d − s·L para un grupo y A + f − s·L para el otro:
  salario y empleo de cada grupo   L = (A − d)/(s + o),  w = o·L        L = (A + f)/(s + o),  w = o·L
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _mercado(p, cambio):
    """(empleo, salario) donde la oferta corta al valor del producto marginal percibido."""
    L = (p["A"] + cambio) / (p["s"] + p["o"])
    return L, p["o"] * L


def _resultados(p):
    (L0, w0), (Ld, wd), (Lf, wf) = _mercado(p, 0.0), _mercado(p, -p["d"]), _mercado(p, p["f"])
    return {"salario del grupo discriminado": wd, "salario del grupo favorecido": wf, "salario sin discriminación": w0,
            "empleo del grupo discriminado": Ld, "empleo del grupo favorecido": Lf, "empleo de cada grupo sin discriminación": L0,
            "brecha de salarios": wf - wd, "salario del discriminado por cada 100 del favorecido": 100 * wd / wf,
            "lo que se paga de más por el mismo producto en el grupo favorecido": wf - (p["A"] - p["s"] * Lf)}


def _curvas(p):
    (L0, w0), (Ld, wd), (Lf, wf) = _mercado(p, 0.0), _mercado(p, -p["d"]), _mercado(p, p["f"])
    x = np.linspace(0, 1.35 * max(Lf, L0), 100)

    def recta(c):
        y = p["A"] + c - p["s"] * x
        return x[y >= 0], y[y >= 0]
    res = {"lineas": {"oferta de cada grupo": (x, p["o"] * x, config.AZUL2), "VPM: lo que de verdad valen": (*recta(0.0), config.GRIS),
                      "VPM percibido, con prejuicio en contra": (*recta(-p["d"]), config.ROJO), "VPM percibido, con prejuicio a favor": (*recta(p["f"]), config.VERDE)},
           "equilibrio": (L0, w0),
           "anotacion": f"salarios: {wd:.1f} y {wf:.1f};  sin discriminación, {w0:.1f}\npor cada 100 del favorecido, el discriminado gana {100 * wd / wf:.0f}"}
    if p["d"] > 0 or p["f"] > 0:
        res["puntos"] = [(Ld, wd, "discriminado"), (Lf, wf, "favorecido")]
    return res


def _ecuaciones_calibradas(p):
    (Ld, wd), (Lf, wf) = _mercado(p, -p["d"]), _mercado(p, p["f"])
    return [f"$VPM = {p['A']:.0f} - {p['s']:.0f}\\,L, \\qquad w = {p['o']:.0f}\\,L$",
            f"$L_d = \\frac{{{p['A']:.0f} - {p['d']:.0f}}}{{{p['s']:.0f} + {p['o']:.0f}}} = {Ld:.3f}, \\quad w_d = {wd:.2f}$",
            f"$L_f = \\frac{{{p['A']:.0f} + {p['f']:.0f}}}{{{p['s']:.0f} + {p['o']:.0f}}} = {Lf:.3f}, \\quad w_f = {wf:.2f}$"]


_P0 = {"A": 80.0, "s": 20.0, "o": 20.0, "d": 40.0, "f": 40.0}                      # la figura 19.8 de Parkin, en miles


def _v_parkin():
    """Las cifras de la figura: 40 000 y 2 000 personas sin prejuicios; 20 000 y 1 000 el grupo discriminado; 60 000 y 3 000 el otro."""
    v = [_mercado(_P0, c) for c in (0.0, -40.0, 40.0)]
    return np.allclose(v, [(2, 40), (1, 20), (3, 60)]), "(2; 40), (1; 20) y (3; 60), en miles de personas y de dólares"


def _v_cruce():
    """El equilibrio por barrido: el salario en que lo ofrecido iguala a lo que se quiere contratar, en 100 casos."""
    rng, peor = np.random.default_rng(21), 0.0
    for _ in range(100):
        p = {"A": rng.uniform(60, 120), "s": rng.uniform(10, 40), "o": rng.uniform(10, 40), "d": rng.uniform(0, 50), "f": rng.uniform(0, 50)}
        for c in (-p["d"], p["f"]):
            w = np.linspace(0, 200, 400001)
            exceso = (p["A"] + c - w) / p["s"] - w / p["o"]
            peor = max(peor, abs(w[int(np.argmin(np.abs(exceso)))] - _mercado(p, c)[1]))
    return peor < 5e-4, f"diferencia máxima {peor:.1e} (malla de 0,0005)"


def _v_sin_prejuicio():
    """Sin prejuicios los dos grupos ganan lo mismo y cada cual su producto marginal; con ellos, la brecha es o·(d + f)/(s + o)."""
    r = _resultados(dict(_P0, d=0.0, f=0.0))
    ok = r["brecha de salarios"] == 0 and r["salario del discriminado por cada 100 del favorecido"] == 100 and abs(r["lo que se paga de más por el mismo producto en el grupo favorecido"]) < 1e-12
    rng, peor = np.random.default_rng(22), 0.0
    for _ in range(100):
        p = {"A": rng.uniform(60, 120), "s": rng.uniform(10, 40), "o": rng.uniform(10, 40), "d": rng.uniform(0, 50), "f": rng.uniform(0, 50)}
        g = [np.linalg.solve(np.array([[1.0, p["s"]], [1.0, -p["o"]]]), np.array([p["A"] + c, 0.0]))[0] for c in (p["f"], -p["d"])]
        peor = max(peor, abs(g[0] - g[1] - p["o"] * (p["d"] + p["f"]) / (p["s"] + p["o"])))
    return ok and peor < 1e-9, f"brecha contra el sistema de dos ecuaciones: error máximo {peor:.1e}"


def _v_rigidez():
    """Con una oferta casi fija el prejuicio se va todo al salario; con una muy elástica, al empleo."""
    rig, ela = _resultados(dict(_P0, o=1e6)), _resultados(dict(_P0, o=1e-6))
    ok = abs(rig["brecha de salarios"] - 80) < 1e-2 and rig["empleo del grupo favorecido"] - rig["empleo del grupo discriminado"] < 1e-3 and ela["brecha de salarios"] < 1e-4
    return ok, f"brecha de {rig['brecha de salarios']:.2f} con oferta fija y {ela['brecha de salarios']:.1e} con oferta horizontal"


MODELO = Modelo(
    id="u51", nivel=11, nombre="Discriminación laboral por prejuicio",
    xlabel="Trabajadores contratados de cada grupo ($L$, miles)", ylabel="Salario (miles de dólares por año)",
    parametros=[
        Parametro("d", _P0["d"], 0, 50, 5, "Prejuicio en contra de un grupo (d)", grupo="prejuicios", unidad="miles de $ por año", definicion="lo que los clientes rebajan del valor de lo que hace ese grupo"),
        Parametro("f", _P0["f"], 0, 50, 5, "Prejuicio a favor del otro (f)", grupo="prejuicios", unidad="miles de $ por año", definicion="lo que los clientes añaden al valor de lo que hace el otro grupo"),
        Parametro("A", _P0["A"], 60, 120, 5, "Valor del primer trabajador (A)", grupo="productividad", unidad="miles de $ por año", definicion="valor del producto marginal cuando aún no hay nadie contratado"),
        Parametro("s", _P0["s"], 10, 40, 1, "Cuánto cae con cada mil más (s)", grupo="productividad", unidad="miles de $ por mil", definicion="pendiente del valor del producto marginal"),
        Parametro("o", _P0["o"], 10, 40, 1, "Pendiente de la oferta (o)", grupo="oferta", unidad="miles de $ por mil", definicion="cuánto debe subir el salario para que se ofrezcan mil personas más de un grupo"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo puede el prejuicio de los clientes hacer que dos personas igual de capaces ganen distinto?",
        contexto="Las diferencias de formación explican parte de la desigualdad de salarios, pero no toda. La economía trata la discriminación por prejuicio como un gusto: hay quien está "
                 "dispuesto a pagar más, o menos, según quién haga el trabajo.",
        autores="Becker (1957) para la discriminación por gusto; exposición de Parkin.",
        supuestos=["Dos grupos con la misma capacidad y la misma oferta de trabajo.", "Cada grupo tiene su mercado y su salario de equilibrio.",
                   "Los clientes con prejuicios perciben un valor menor del trabajo de un grupo y mayor del otro.", "Las empresas pagan el valor del producto marginal percibido."],
        variables=[("L, w", "empleo y salario de cada grupo — endógenos"), ("d, f", "prejuicios en contra y a favor — exógenos"), ("A, s, o", "productividad y oferta — exógenas")],
        ecuaciones=[Ecuacion("VPM = A - s\\,L", "valor del producto marginal", "es el mismo para los dos grupos: son igual de capaces",
                             Fuente(725, "451", 489, "lor del producto marginal de los asesores de inversión"), "s. n.", relacion="algebra",
                             pasos="la obra lo dibuja como una recta por (2, 40) y dice solo los puntos de equilibrio; la pendiente −20 se midió en el dibujo: 80 − 20L pasa por (2, 40)"),
                    Ecuacion("w = o\\,L", "oferta de cada grupo", "para que se ofrezcan más personas tiene que subir el salario",
                             Fuente(725, "451", 489, "muestra las curvas"), "s. n.", relacion="algebra",
                             pasos="la recta que pasa por los dos equilibrios de cada gráfica, (1, 20) y (2, 40) en una y (2, 40) y (3, 60) en la otra: w = 20L"),
                    Ecuacion("VPM_{DC} = A - d - s\\,L, \\quad VPM_{DF} = A + f - s\\,L", "valor percibido con prejuicios", "la misma recta, más abajo para un grupo y más arriba para el otro",
                             Fuente(725, "451", 489, "Imagine que cuando hay discriminación en su contra"), "s. n.", relacion="algebra",
                             pasos="las rectas paralelas de la figura que pasan por (1, 20) y (3, 60): 40 − 20L y 120 − 20L; d = f = 40"),
                    Ecuacion("L_d = \\frac{A - d}{s + o}, \\quad L_f = \\frac{A + f}{s + o}, \\quad w = o\\,L", "equilibrio de cada grupo", "el cruce de la oferta con el valor percibido",
                             Fuente(725, "451", 489, "ganan 20 000 dólares anuales y sólo 1 000 de"), "s. n.", relacion="algebra",
                             pasos="se iguala o·L con el valor percibido de cada grupo; con los datos de la figura da 1 000 personas a 20 000 dólares y 3 000 a 60 000")],
        derivacion=["o\\,L = A - s\\,L \\;\\Rightarrow\\; L = \\frac{A}{s+o}, \\; w = \\frac{o\\,A}{s+o}",
                    "o\\,L = A - d - s\\,L \\;\\Rightarrow\\; L_d = \\frac{A-d}{s+o}", "o\\,L = A + f - s\\,L \\;\\Rightarrow\\; L_f = \\frac{A+f}{s+o}",
                    "w_f - w_d = \\frac{o\\,(d + f)}{s + o}"],
        intuicion="El cliente con prejuicios paga de menos por lo mismo, y esa rebaja llega al salario del trabajador. Quien no los tiene puede comprar el mismo servicio más barato al grupo "
                  "discriminado, y por eso la competencia empuja contra la discriminación.",
        equilibrio="En cada mercado, la oferta corta al valor percibido. El punto marcado en el centro es el de los dos grupos si nadie tuviera prejuicios.",
        limitaciones=["Las personas de los dos grupos son idénticas: la brecha es toda discriminación, cosa que en los datos no se puede dar por supuesta.",
                      "El tamaño del prejuicio es fijo: no se ve cómo la competencia lo reduce.",
                      "Solo se trata el prejuicio de los clientes; cuando se juzga a una persona por el promedio de su grupo, la discriminación es estadística y este modelo no la cubre.",
                      "Las cifras son las del ejemplo de la obra; la pendiente del valor del producto marginal se midió en su figura."],
        evolucion="Otra causa de salarios distintos con la misma capacidad es el poder del empleador (u40). Las diferencias de formación son capital humano (u42), y la formación como "
                  "señal, u25.",
        fuentes=[Fuente(725, "451", 489, "Pero si los clientes tienen", "el modelo y sus cifras"),
                 Fuente(194, "4", 10, "Taste-based discrimination: employers may pay a lower wage to a worker", "la discriminación por gusto")],
        graficos=[FuenteGrafica("reproduce", Fuente(725, "451", 489, "Con discriminación en contra de las mujeres y de la gente", "las dos gráficas en una"),
                                "FIGURA 19.8", "trabajadores contratados en el horizontal y salario en el vertical",
                                "la oferta, el valor del producto marginal y el percibido con prejuicio en contra y a favor (en la obra, una gráfica para cada grupo, con la misma oferta)")],
    ),
    escenarios=[
        Escenario("sin_prejuicios", "nadie tiene prejuicios (d = f = 0)", {"d": 0.0, "f": 0.0},
                  "Los dos grupos ganan 40 000 dólares y se contratan 2 000 personas de cada uno.",
                  cadena=["d = f = 0", "el valor percibido es el verdadero", "misma oferta y mismo valor", "mismo salario"],
                  fuente=Fuente(725, "451", 489, "do determina una tasa salarial de 40 000 dólares anuales")),
        Escenario("la_competencia_reduce", "el prejuicio baja a la mitad (d = f = 20)", {"d": 20.0, "f": 20.0},
                  "Si parte de los clientes se va a quien cobra menos por lo mismo, la diferencia de valor percibido se acorta: la brecha baja de 40 a 20 mil dólares.",
                  cadena=["los servicios del favorecido son más caros", "clientes sin prejuicios se cambian", "↓d y ↓f", "↓ brecha de salarios"],
                  fuente=Fuente(725, "451", 489, "Esta diferencia en el precio funciona como un incentivo")),
        Escenario("solo_en_contra", "solo hay prejuicio en contra (f = 0)", {"f": 0.0},
                  "El grupo discriminado gana lo mismo que antes, 20 mil, y el otro vuelve a los 40 mil que vale su trabajo: la mitad de la brecha venía de pagar de más al favorecido.",
                  cadena=["f = 0", "el valor percibido del favorecido es el verdadero", "↓ su salario y su empleo", "↓ brecha, sin que cambie w_d"],
                  fuente=Fuente(725, "451", 489, "para quienes la discriminación opera a su favor")),
    ],
    verificaciones=[
        Verificacion("las cifras de la figura 19.8", _v_parkin),
        Verificacion("el equilibrio por barrido de salarios", _v_cruce),
        Verificacion("sin prejuicios no hay brecha; con ellos, su fórmula", _v_sin_prejuicio),
        Verificacion("la rigidez de la oferta reparte el golpe", _v_rigidez),
    ],
)

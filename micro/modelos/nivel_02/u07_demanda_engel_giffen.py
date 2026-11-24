"""simuladores/micro/modelos/nivel_02/u07_demanda_engel_giffen.py — demanda, curva de Engel, elasticidades y bien Giffen (sección II).

Problemas 8.10 y 8.11 del cuaderno de Varian: Agatha recorre K kilómetros con m euros; la primera clase (k1) cuesta más
que la segunda (k2) y viaja en primera siempre que puede permitírselo:
  p1·k1 + p2·k2 = m      k1 + k2 = K      →   k2 = (p1·K − m)/(p1 − p2),   k1 = (m − p2·K)/(p1 − p2)
La segunda clase es INFERIOR y GIFFEN; la primera, normal y ordinaria. Reúne demanda, curva de Engel, bien normal,
inferior y Giffen, y las elasticidades precio, ingreso y cruzada. Los rangos mantienen p2·K ≤ m ≤ p1·K.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _demanda(p1, p2, m, K):
    """(k1, k2): kilómetros en primera y en segunda clase."""
    return (m - p2 * K) / (p1 - p2), (p1 * K - m) / (p1 - p2)


def _resultados(p):
    p1, p2, m, K = p["p1"], p["p2"], p["m"], p["K"]
    k1, k2 = _demanda(p1, p2, m, K)
    d = p1 - p2
    return {"kilómetros en segunda clase": k2, "kilómetros en primera clase": k1, "parte del gasto en segunda clase": p2 * k2 / m,
            "elasticidad-precio de la segunda clase": p2 / d, "elasticidad-renta de la segunda clase": -m / (d * k2),
            "elasticidad cruzada (precio de la primera)": k1 / d * p1 / k2,
            "efecto sustitución ∂k2/∂p2": k2 / d - k2 / d, "efecto renta ∂k2/∂p2": k2 / d}


def _curvas(p):
    p1, p2, m, K = p["p1"], p["p2"], p["m"], p["K"]
    r = _resultados(p)
    k1, k2 = _demanda(p1, p2, m, K)
    nota = (f"elasticidad-precio {r['elasticidad-precio de la segunda clase']:+.2f} (Giffen),\n"
            f"renta {r['elasticidad-renta de la segunda clase']:+.2f} (inferior),\n"
            f"cruzada {r['elasticidad cruzada (precio de la primera)']:+.2f}")
    if p["vista"] < 0.5:                                     # figura 4.1(b): precio contra cantidad
        q = np.linspace(0.02, 0.98 * m / K, 200)
        a, b = _demanda(p1, q, m, K)
        return {"lineas": {"demanda de segunda clase": (b, q, config.ROJO)}, "puntos": [(k2, p2, "situación vigente")],
                "anotacion": nota}
    z = np.linspace(p2 * K, p1 * K, 200)                     # figura 4.4: renta contra cantidad
    a, b = _demanda(p1, p2, z, K)
    return {"lineas": {"curva de Engel de la segunda clase": (b, z, config.ROJO), "curva de Engel de la primera clase": (a, z, config.VERDE)},
            "puntos": [(k2, m, "segunda"), (k1, m, "primera")], "anotacion": nota}


def _ecuaciones_calibradas(p):
    k1, k2 = _demanda(p["p1"], p["p2"], p["m"], p["K"])
    return [f"${p['p1']:.2f}\\,k_1 + {p['p2']:.2f}\\,k_2 = {p['m']:.0f}, \\quad k_1 + k_2 = {p['K']:.0f}$",
            f"$k_2 = \\frac{{{p['p1']:.2f} \\cdot {p['K']:.0f} - {p['m']:.0f}}}{{{p['p1'] - p['p2']:.2f}}} = {k2:.1f}, \\quad k_1 = {k1:.1f}$",
            f"$E_I = \\frac{{{p['m']:.0f}}}{{{k2:.1f}}} \\cdot (-\\frac{{1}}{{{p['p1'] - p['p2']:.2f}}}) = {-p['m'] / ((p['p1'] - p['p2']) * k2):.2f}$",
            f"$E_{{k_2 p_1}} = \\frac{{{p['p1']:.2f}}}{{{k2:.1f}}} \\cdot \\frac{{{k1:.1f}}}{{{p['p1'] - p['p2']:.2f}}} = "
            f"{p['p1'] * k1 / ((p['p1'] - p['p2']) * k2):.2f}$"]


_P0 = {"p1": 0.20, "p2": 0.10, "m": 200.0, "K": 1500.0, "vista": 0.0}


def _v_agatha():
    """8.10 y 8.11: 1.000 km en segunda; con el billete a 0,05, 666,66; si además pierde 50 euros, otra vez 1.000."""
    a = [_demanda(0.2, q, m, 1500.0)[1] for q, m in ((0.10, 200.0), (0.05, 200.0), (0.05, 150.0))]
    return np.allclose(a, [1000, 2000 / 3, 1000]), f"{a[0]:.0f} → {a[1]:.2f} → {a[2]:.0f} km, como en la solución"


def _v_busqueda():
    """Entre los repartos que llegan a París y se pueden pagar, el de más primera clase (búsqueda en malla)."""
    rng, peor = np.random.default_rng(1), 0.0
    for _ in range(60):
        p1, p2, m, K = rng.uniform(.2, .4), rng.uniform(.04, .1), rng.uniform(150, 250), rng.uniform(1300, 1500)
        k1 = np.linspace(0, K, 150001)
        k1 = k1[p1 * k1 + p2 * (K - k1) <= m + 1e-9]
        peor = max(peor, abs(float(k1.max()) - _demanda(p1, p2, m, K)[0]))
    return peor < 0.011, f"60 viajes: diferencia máxima {peor:.4f} km (malla de 0,01)"


def _v_elasticidades():
    """Precio, cruzada y renta frente a derivadas numéricas; suman cero y la sustitución de Slutsky es nula."""
    rng, peor, h = np.random.default_rng(5), 0.0, 1e-6
    for _ in range(60):
        v = [rng.uniform(.2, .4), rng.uniform(.04, .1), rng.uniform(155, 250), rng.uniform(1300, 1500)]
        r = _resultados(dict(zip(("p1", "p2", "m", "K"), v)))
        el = lambda i: (np.log(_demanda(*[x * np.exp(h * (j == i)) for j, x in enumerate(v)])[1])
                        - np.log(_demanda(*[x * np.exp(-h * (j == i)) for j, x in enumerate(v)])[1])) / (2 * h)
        t = [r["elasticidad cruzada (precio de la primera)"], r["elasticidad-precio de la segunda clase"],
             r["elasticidad-renta de la segunda clase"]]
        k2 = _demanda(*v)[1]
        comp = _demanda(v[0], v[1] * .9, v[2] - .1 * v[1] * k2, v[3])[1]         # renta que deja comprar lo de antes
        peor = max(peor, *(abs(el(i) - t[i]) / (1 + abs(t[i])) for i in range(3)), abs(sum(t)), abs(comp / k2 - 1))
    return peor < 1e-6, f"60 viajes: error máximo {peor:.1e}"


def _v_giffen():
    """Teorema 1.13 de Jehle y Reny en los datos: precio y cantidad en el mismo sentido, y entonces el bien es inferior."""
    p2, m = np.linspace(.04, .1, 50), np.linspace(150, 250, 50)
    g = np.all(np.diff(_demanda(.25, p2, 200.0, 1500.0)[1]) > 0)
    i = np.all(np.diff(_demanda(.25, .08, m, 1500.0)[1]) < 0)
    n = np.all(np.diff(_demanda(.25, .08, m, 1500.0)[0]) > 0)
    return bool(g and i and n), "segunda clase: Giffen e inferior; primera clase: normal"


def _v_lineas():
    """Lo dibujado cumple las dos ecuaciones del problema: el presupuesto y el trayecto."""
    q = _curvas(_P0)["lineas"]["demanda de segunda clase"]
    e = float(np.max(np.abs(0.2 * (1500 - q[0]) + q[1] * q[0] - 200)))
    L = _curvas(dict(_P0, vista=1.0))["lineas"]
    (b, z, _c), (a, _z, _d) = L["curva de Engel de la segunda clase"], L["curva de Engel de la primera clase"]
    e = max(e, float(np.max(np.abs(a + b - 1500))), float(np.max(np.abs(0.2 * a + 0.1 * b - z))))
    return e < 1e-9, f"error máximo {e:.1e}"


MODELO = Modelo(
    id="u07", nivel=2, nombre="Demanda y curva de Engel: bien normal, inferior y Giffen",
    xlabel="Cantidad, kilómetros ($k$)", ylabel="Precio de la segunda clase (demanda) o renta (Engel), euros",
    parametros=[
        Parametro("p2", _P0["p2"], 0.04, 0.10, 0.01, "Precio de la segunda clase", grupo="precios y renta", unidad="euros por km",
                  definicion="lo que cuesta un kilómetro en segunda"),
        Parametro("p1", _P0["p1"], 0.20, 0.40, 0.01, "Precio de la primera clase", grupo="precios y renta", unidad="euros por km",
                  definicion="lo que cuesta un kilómetro en primera"),
        Parametro("m", _P0["m"], 150, 250, 5, "Renta m", grupo="precios y renta", unidad="euros",
                  definicion="lo que Agatha gasta en billetes"),
        Parametro("K", _P0["K"], 1300, 1500, 50, "Distancia K", grupo="viaje", unidad="km",
                  definicion="kilómetros que hay que recorrer"),
        Parametro("vista", _P0["vista"], 0, 1, 1, "Gráfico: 0 demanda, 1 curva de Engel", grupo="gráfico",
                  definicion="qué curva se dibuja: cantidad según el precio o según la renta; no cambia los resultados"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Puede subir el consumo de un bien cuando sube su precio? ¿Qué tiene que pasar para que ocurra?",
        contexto="Según cuenta Nicholson, Giffen habría observado en la Irlanda del siglo XIX que, al encarecerse las papas, se comían "
                 "más; la historia es dudosa, pero la posibilidad teórica no. El viaje de Agatha, del cuaderno de Varian, la "
                 "reproduce con dos ecuaciones.",
        autores="Giffen, según Nicholson, para la paradoja; Varian, para el ejemplo.",
        supuestos=["Hay que llegar a K: el requisito se cumple siempre.", "Prefiere la primera clase y viaja en ella cuanto puede.",
                   "Gasta toda su renta en billetes.", "La renta alcanza para ir en segunda, pero no para ir entera en primera."],
        variables=[("k_1, k_2", "kilómetros en primera y en segunda — endógenas"), ("p_1, p_2, m", "precios y renta — exógenas"),
                   ("K", "distancia — exógena")],
        ecuaciones=[
            Ecuacion("0.2\\,k_1 + 0.1\\,k_2 = 200", "presupuesto", "todo el dinero va a billetes",
                     Fuente(262, "217", 218, "Escribe dos ecuaciones que permitan determinar el número de kilómetros"), "s. n.", relacion="literal",
                     notacion="0,2 → p1; 0,1 → p2; 200 → m"),
            Ecuacion("k_1 + k_2 = 1\\,500", "trayecto", "los kilómetros en las dos clases llegan a París",
                     Fuente(262, "217", 218, "que son suficientes para cubrir el trayecto total de Estambul a París"), "s. n.", relacion="literal",
                     notacion="1.500 → K"),
            Ecuacion("E_I = \\frac{I}{Q}\\,\\frac{\\Delta Q}{\\Delta I}", "elasticidad-renta", "negativa en un bien inferior",
                     Fuente(727, "41", 77, "elasticidad-renta de la demanda es la variación porcentual que"), "(2.2)", relacion="literal",
                     notacion="I → m; Q → k2"),
            Ecuacion("E_{Q_b P_m} = \\frac{P_m}{Q_b}\\,\\frac{\\Delta Q_b}{\\Delta P_m}", "elasticidad-precio cruzada",
                     "positiva: si la primera se encarece, hay que ir más en segunda",
                     Fuente(727, "41", 77, "demanda de cada una depende del precio de la otra"), "(2.3)", relacion="literal",
                     notacion="mantequilla → segunda clase; margarina → primera clase")],
        derivacion=["p_1\\,(K - k_2) + p_2\\,k_2 = m",
                    "k_2 = \\frac{p_1 K - m}{p_1 - p_2}, \\quad k_1 = \\frac{m - p_2 K}{p_1 - p_2}",
                    "\\frac{\\partial k_2}{\\partial m} = -\\frac{1}{p_1 - p_2} < 0 \\quad (\\mathrm{inferior})",
                    "\\frac{\\partial k_2}{\\partial p_2} = \\frac{k_2}{p_1 - p_2} > 0 \\quad (\\mathrm{Giffen})",
                    "\\frac{\\partial k_2}{\\partial p_2} + k_2\\,\\frac{\\partial k_2}{\\partial m} = 0 \\quad (\\mathrm{sustituci\\acute{o}n\\ nula})"],
        intuicion="Abaratar la segunda clase enriquece a Agatha, y lo que hace con esa riqueza es ir más en primera. La segunda es el "
                  "recurso del pobre: cuanto más barata, menos la usa. Todo es efecto renta, porque con el dinero justo para el "
                  "viaje de antes no hay otro reparto que llegue a París.",
        equilibrio="El corte de las dos rectas, presupuesto y trayecto, es único. En el gráfico, la cantidad va en el eje horizontal: la "
                   "demanda de segunda sube con el precio y su curva de Engel tiene pendiente negativa; la de primera, positiva.",
        limitaciones=["El requisito es una preferencia extrema: la distancia no se negocia.",
                      "Es la demanda de una persona, no la del mercado.",
                      "Las cifras son las del problema; fuera de p2·K ≤ m ≤ p1·K el viaje no tiene solución interior."],
        evolucion="u05 y u06 usan preferencias sin bienes inferiores; aquí la descomposición de Slutsky de u06 queda en puro efecto "
                  "renta.",
        fuentes=[Fuente(262, "217", 218, "Viajará en primera clase siempre que pueda permitírselo", "el problema 8.10"),
                 Fuente(262, "218", 219, "un bien normal para Agatha? No. ¿Son un bien de Giffen para ella? Sí", "la solución"),
                 Fuente(263, "107", 133, "es posible encontrar preferencias regulares en las que la reducción del precio",
                        "definición del bien Giffen"),
                 Fuente(1654, "56", 73, "a decrease in quantity demanded, the good must be inferior", "todo Giffen es inferior"),
                 Fuente(794, "128", 146, "Las papas no sólo eran bienes inferiores, sino que también se llevaban una parte importante",
                        "la historia de las papas y su cautela")],
        graficos=[FuenteGrafica("deriva", Fuente(262, "217", 218, "Escribe dos ecuaciones que permitan determinar el número de kilómetros"), "problema 8.10",
                                ejes="cantidad en el horizontal y precio en el vertical, como la figura 4.1 de 727 (p. 127, panel b)",
                                como="la demanda que sale de las dos ecuaciones del problema al variar el precio (vista 0): aquí sube, porque es un bien de Giffen",
                                busqueda=[262, 263, 727, 794, 1654]),
                  FuenteGrafica("reproduce", Fuente(727, "131", 167, "Las curvas de Engel relacionan la cantidad consumida de un bien con la renta"),
                                "FIGURA 4.4", ejes="cantidad en el horizontal y renta en el vertical",
                                como="las curvas de Engel de un bien normal y de uno inferior (vista 1)")],
    ),
    escenarios=[
        Escenario("baja_precio", "el billete de segunda baja de 0,10 a 0,05", {"p2": 0.05},
                  "Agatha va menos en segunda, 666,66 km en vez de 1.000: el ahorro le permite ir más en primera.",
                  cadena=["↓p₂", "le sobra dinero para el mismo viaje", "↑k₁", "↓k₂", "bien Giffen"],
                  fuente=Fuente(262, "218", 219, "un bien normal para Agatha? No. ¿Son un bien de Giffen para ella? Sí")),
        Escenario("bolso_perdido", "baja a 0,05, pero pierde los 50 euros que había ganado", {"p2": 0.05, "m": 150.0},
                  "Con la renta que deja comprar exactamente lo de antes, vuelve a 1.000 km: la sustitución es nula.",
                  cadena=["↓p₂", "↓m en 50", "poder de compra de antes", "k₂ = 1.000", "efecto sustitución nulo"],
                  fuente=Fuente(262, "218", 219, "el dinero perdido era exactamente suficiente para que, a los nuevos precios")),
        Escenario("mas_renta", "la renta sube a 230, sobre la curva de Engel", {"m": 230.0, "vista": 1.0},
                  "Va más en primera y menos en segunda: la curva de Engel de la segunda tiene pendiente negativa, la de un bien inferior.",
                  cadena=["↑m", "↑k₁", "el trayecto es el mismo", "↓k₂", "bien inferior"],
                  fuente=Fuente(727, "132", 168, "de la curva de Engel que tiene pendiente negativa es el intervalo de renta")),
    ],
    verificaciones=[
        Verificacion("el viaje de Agatha (problemas 8.10 y 8.11)", _v_agatha),
        Verificacion("reparto óptimo = búsqueda en malla", _v_busqueda),
        Verificacion("elasticidades, suma nula y sustitución nula", _v_elasticidades),
        Verificacion("Giffen implica inferior", _v_giffen),
        Verificacion("las curvas dibujadas cumplen las dos ecuaciones", _v_lineas),
    ],
)

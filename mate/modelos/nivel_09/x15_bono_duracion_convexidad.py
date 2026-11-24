"""simuladores/mate/modelos/nivel_09/x15_bono_duracion_convexidad.py — bono: precio, duración y convexidad (sección IX).

Si la tasa de mercado sube, ¿cuánto pierde quien tiene un bono? Valor nominal 1000, cupón anual c, n años, rendimiento y:
  P(y) = Σ_{j=1..n} C/(1+y)^j + 1000/(1+y)^n
  duración de Macaulay  D = (1/P)·Σ j·F_j/(1+y)^j        modificada  D* = D/(1+y) = −(1/P)·dP/dy
  convexidad  K = (1/P)·d²P/dy² = (1/[P(1+y)²])·Σ j(j+1)·F_j/(1+y)^j
  ΔP/P ≈ −D*·Δy + ½·K·Δy²        (Taylor de segundo orden, x03)
Reúne: precio y rendimiento, duración como plazo medio y como sensibilidad, convexidad.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_N = 1000.0                                # valor nominal


def _bono(c, n, y):
    """(P, D, D*, K) de un bono de cupón c, n años y rendimiento y (fracciones)."""
    j = np.arange(1, int(round(n)) + 1)
    f = np.full(len(j), c * _N)
    f[-1] += _N
    vp = f / (1 + y) ** j
    P = vp.sum()
    D = float((j * vp).sum() / P)
    return float(P), D, D / (1 + y), float((j * (j + 1) * vp).sum() / P / (1 + y) ** 2)


def _precio(c, n, y):
    """Precio para un vector de rendimientos."""
    y = np.asarray(y, float)
    j = np.arange(1, int(round(n)) + 1)
    return (c * _N / (1 + y[..., None]) ** j).sum(-1) + _N / (1 + y) ** len(j)


def _resultados(p):
    c, n, y, dy = p["c"] / 100, p["n"], p["y"] / 100, p["dy"] / 100
    P, D, Dm, K = _bono(c, n, y)
    P1 = float(_precio(c, n, y + dy))
    lin, cua = -Dm * dy, -Dm * dy + 0.5 * K * dy ** 2
    return {"precio P": P, "duración de Macaulay (años)": D, "duración modificada": Dm, "convexidad": K,
            "cambio exacto del precio (%)": 100 * (P1 / P - 1), "según la duración (%)": 100 * lin,
            "según duración y convexidad (%)": 100 * cua, "error de la duración (puntos)": 100 * (lin - (P1 / P - 1)),
            "error con convexidad (puntos)": 100 * (cua - (P1 / P - 1))}


def _curvas(p):
    c, n, y, dy = p["c"] / 100, p["n"], p["y"] / 100, p["dy"] / 100
    P, D, Dm, K = _bono(c, n, y)
    z = np.linspace(max(0.002, y - 0.06), y + 0.08, 200)
    u = z - y
    r = _resultados(p)
    return {"lineas": {"precio exacto $P(y)$": (100 * z, _precio(c, n, z), config.AZUL2),
                       "solo duración (recta)": (100 * z, P * (1 - Dm * u), config.ROJO),
                       "duración y convexidad": (100 * z, P * (1 - Dm * u + 0.5 * K * u ** 2), config.VERDE)},
            "puntos": [(100 * y, P, "$y$"), (100 * (y + dy), float(_precio(c, n, y + dy)), "$y + \\Delta y$")],
            "anotacion": (f"$P = {P:.1f}$,  $D = {D:.2f}$ años,  $D^* = {Dm:.2f}$\n"
                          f"exacto {r['cambio exacto del precio (%)']:+.2f} %, duración {r['según la duración (%)']:+.2f} %\n"
                          f"con convexidad {r['según duración y convexidad (%)']:+.2f} %")}


def _ecuaciones_calibradas(p):
    P, D, Dm, K = _bono(p["c"] / 100, p["n"], p["y"] / 100)
    dy = p["dy"] / 100
    return [f"$P = \\sum_{{j=1}}^{{{p['n']:.0f}}} \\frac{{{10 * p['c']:.1f}}}{{{1 + p['y'] / 100:.4f}^j}} + "
            f"\\frac{{1000}}{{{1 + p['y'] / 100:.4f}^{{{p['n']:.0f}}}}} = {P:.2f}$",
            f"$D^* = \\frac{{{D:.3f}}}{{{1 + p['y'] / 100:.4f}}} = {Dm:.3f}, \\quad K = {K:.2f}$",
            f"$\\Delta P / P \\approx -{Dm:.3f}\\,({dy:.4f}) + \\frac{{1}}{{2}}\\,{K:.2f}\\,({dy:.4f})^2 = {-Dm * dy + 0.5 * K * dy ** 2:.5f}$"]


_P0 = {"c": 7.0, "n": 20.0, "y": 8.0, "dy": 3.0}


def _v_mascarenas_5():
    """Mascareñas, §§2-3: cupón 7 %, 5 años, rendimiento 8 %: precio 960,07, duración 4,373 y modificada 4,049."""
    P, D, Dm, _K = _bono(0.07, 5, 0.08)
    return abs(P - 960.07) < 5e-3 and abs(D - 4.373) < 5e-4 and abs(Dm - 4.049) < 6e-4, f"P = {P:.2f}, D = {D:.4f}, D* = {Dm:.4f}"


def _v_mascarenas_10():
    """Mascareñas, §7.1: cupón 7 %, 10 años, 8 %: duración 7,42, modificada 6,87; si baja 1,5 puntos, 10,31 % y 11,04 % exacto."""
    P, D, Dm, _K = _bono(0.07, 10, 0.08)
    ex = float(_precio(0.07, 10, 0.065)) / P - 1
    return abs(D - 7.42) < 6e-3 and abs(Dm - 6.87) < 6e-3 and abs(100 * ex - 11.04) < 0.01 and abs(1.5 * Dm - 10.31) < 0.01, \
        f"P = {P:.1f}, D = {D:.3f}, D* = {Dm:.3f}; exacto {100 * ex:.2f} %, duración {1.5 * Dm:.2f} %"


def _v_derivadas():
    """D* y K son las derivadas primera y segunda del precio (diferencias finitas) en 300 bonos."""
    rng, peor, h = np.random.default_rng(17), 0.0, 1e-4
    for _ in range(300):
        c, n, y = rng.uniform(0, .15), int(rng.integers(1, 31)), rng.uniform(.02, .18)
        P, _D, Dm, K = _bono(c, n, y)
        a, b = float(_precio(c, n, y + h)), float(_precio(c, n, y - h))
        peor = max(peor, abs(-(a - b) / (2 * h) / P - Dm) / Dm, abs((a - 2 * P + b) / h ** 2 / P - K) / K)
    return peor < 1e-4, f"diferencia relativa máxima {peor:.1e}"


def _v_formula():
    """La fórmula cerrada de Mascareñas para D coincide con la suma ponderada, y un bono sin cupón tiene D = n."""
    peor = 0.0
    for c, n, y in ((0.07, 5, 0.08), (0.03, 18, 0.05), (0.12, 25, 0.09)):
        f = (1 + y) / y - (n * (c - y) + (1 + y)) / (c * ((1 + y) ** n - 1) + y)
        peor = max(peor, abs(f - _bono(c, n, y)[1]))
    cero = _bono(0.0, 12, 0.07)[1]
    return peor < 1e-9 and abs(cero - 12) < 1e-12, f"fórmula estándar = suma (error {peor:.0e}); cupón cero: D = {cero:.1f} = n"


def _v_orden():
    """Al dividir Δy entre dos, el error de la duración cae a la cuarta parte y el de segundo orden a la octava."""
    r = [_resultados(dict(_P0, dy=d)) for d in (0.02, 0.01)]
    a = r[0]["error de la duración (puntos)"] / r[1]["error de la duración (puntos)"]
    b = r[0]["error con convexidad (puntos)"] / r[1]["error con convexidad (puntos)"]
    return abs(a - 4) < 0.02 and abs(b - 8) < 0.1, f"razones {a:.3f} (→ 4) y {b:.3f} (→ 8)"


def _v_figura():
    """Figura 5.7 de Tuckman: en el rendimiento vigente las tres líneas coinciden; la recta queda siempre por debajo del precio."""
    (x, P, _a), (_x, rec, _b), (_y, par, _c) = _curvas(_P0)["lineas"].values()
    e = float(np.max(np.abs(P - np.array([70 * (1 - (1 + y) ** -20) / y + 1000 * (1 + y) ** -20 for y in x / 100]))))
    k = int(np.argmin(np.abs(x - 8)))
    return e < 1e-8 and np.all(rec <= P + 1e-9) and abs(par[k] - P[k]) < 0.1, f"precio frente a la anualidad {e:.0e}; la recta no pasa de la curva"


MODELO = Modelo(
    id="x15", nivel=9, nombre="Bono: precio, duración y convexidad",
    xlabel="Rendimiento de mercado (%)", ylabel="Precio del bono ($P$)",
    parametros=[
        Parametro("c", _P0["c"], 0, 15, 0.5, "Cupón", grupo="bono", unidad="% anual",
                  definicion="interés anual que paga sobre el valor nominal de 1000"),
        Parametro("n", _P0["n"], 1, 30, 1, "Plazo n", grupo="bono", unidad="años", definicion="años que faltan para devolver el nominal"),
        Parametro("y", _P0["y"], 2, 18, 0.25, "Rendimiento y", grupo="mercado", unidad="%",
                  definicion="tasa que iguala el precio con los pagos: la TIR del bono"),
        Parametro("dy", _P0["dy"], -1.5, 5, 0.25, "Cambio del rendimiento Δy", grupo="mercado", unidad="puntos",
                  definicion="cuánto sube (o baja) la tasa de mercado"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Dos bonos rinden lo mismo. Si suben las tasas, ¿por qué uno pierde el doble que el otro, y cómo se sabe antes?",
        contexto="Macaulay (1938) midió el plazo de un bono que paga algo todos los años promediando los vencimientos. Resultó ser "
                 "también la sensibilidad del precio a la tasa: la misma fórmula, leída como derivada.",
        autores="Macaulay (1938); los ejemplos son de Mascareñas, y la figura, de Tuckman.",
        supuestos=["Cupón fijo anual, sin riesgo de impago ni opciones.", "Una sola tasa para todos los plazos (curva plana).",
                   "El cambio de tasa ocurre de golpe, recién pagado el cupón."],
        variables=[("P, D, D*, K", "precio y medidas de riesgo — endógenas"), ("c, n", "bono — exógenas"),
                   ("y, Δy", "mercado — exógenas")],
        ecuaciones=[Ecuacion(r"P_0 = \frac{70}{1.08} + \frac{70}{(1.08)^2} + \frac{70}{(1.08)^3} + \frac{70}{(1.08)^4} + \frac{1070}{(1.08)^5} = 960.07", "precio",
                             "valor presente de cupones y nominal (aquí, el bono del ejemplo)",
                             Fuente(3301, "9", 9, "El precio teórico si el rendimiento es del 8% será"), "s. n.", relacion="literal",
                             notacion="70 → cupón; 0,08 → y; 5 → n"),
                    Ecuacion(r"D = \frac{1}{P_0} \sum_{t=1}^{n} \frac{t\,Q_t}{(1+r)^t}", "duración de Macaulay",
                             "plazo medio de los pagos, ponderado por su valor presente",
                             Fuente(3301, "7", 7, "representa el precio de mercado del bono en la actualidad"), "s. n.", relacion="literal",
                             notacion="Q_t → flujo; r → y"),
                    Ecuacion(r"D^* = \frac{D}{1 + r} = \frac{1}{1+r}\,\frac{1}{P_0} \sum_{j=1}^{n} \frac{j\,Q_j}{(1+r)^j}", "duración modificada",
                             "porcentaje que cae el precio por cada punto que sube la tasa",
                             Fuente(3301, "11", 11, "la duración modificada es en realidad la de"), "s. n.", relacion="algebra",
                             pasos="de D* = −(dP/P₀)/dr, la primera línea impresa, y dP/dr = (1/(1+r))·Σ(−j·Q_j)/(1+r)^j: los dos signos menos se cancelan; la suma entre P₀ es D, la fórmula de la p. 7",
                             notacion="r → y"),
                    Ecuacion(r"\frac{\partial^2 P}{\partial r^2} = \frac{1}{(1+r)^2} \sum_{j=1}^{n} \frac{j\,(j+1)\,Q_j}{(1+r)^j}", "segunda derivada",
                             "dividida entre el precio es la convexidad K",
                             Fuente(3301, "22", 22, "muestra cómo varía la duración"), "s. n.", relacion="literal",
                             notacion="r → y"),
                    Ecuacion(r"\frac{dP}{P} = -D^*\,dr + \frac{1}{2}\,K\,(dr)^2", "con convexidad",
                             "el segundo término corrige la curvatura: siempre suma",
                             Fuente(3301, "23", 23, "lo que estamos haciendo es utilizar la fórmula de Taylor"), "s. n.", relacion="literal",
                             notacion="convexidad → K; dr → Δy")],
        derivacion=[r"\frac{dP}{dr} = \sum \frac{-j\,Q_j}{(1+r)^{j+1}} = -\frac{D\,P}{1+r}",
                    r"D^* = -\frac{1}{P}\,\frac{dP}{dr} = \frac{D}{1+r}",
                    r"K = \frac{1}{P}\,\frac{\partial^2 P}{\partial r^2}"],
        intuicion="Los pagos lejanos son los que más encoge una subida de tasa. La duración dice a qué distancia está, en promedio, el "
                  "dinero. La recta roja supone que esa distancia no cambia; pero al subir la tasa los pagos lejanos pesan menos y "
                  "el bono pierde menos de lo previsto. Esa diferencia es la convexidad.",
        equilibrio="El precio es el que hace que el bono rinda lo mismo que el mercado.",
        limitaciones=["Calibración ilustrativa.", "Las tasas cortas y largas no se mueven siempre lo mismo: la duración supone que sí.",
                      "Con opciones de rescate la convexidad puede ser negativa."],
        evolucion="Es la aproximación de Taylor (x03) aplicada a un valor presente (x13); el rendimiento al vencimiento es una TIR "
                  "(x14).",
        graficos=[FuenteGrafica("reproduce", Fuente(3615, "108", 118, "First and Second Order Approximations to Price of 5s of"), "FIGURE 5.7",
                                ejes="la obra: Yield y Price; aquí: rendimiento y precio",
                                como="el precio y sus aproximaciones de primer y segundo orden (allí, en el bono del 5 %)"),
                  FuenteGrafica("reproduce", Fuente(3301, "22", 22, "Curva precio/rendimiento, duración modificada y convexidad"), "Fig.7",
                                ejes="TIR y precio", como="la curva y la recta de la duración modificada; la distancia es la convexidad")],
        fuentes=[Fuente(3301, "10", 10, "la denominada duración modificada", "D* = D/(1 + r) y el ejemplo de 5 años"),
                 Fuente(3301, "22", 22, "el uso de la duración modificada produce un error", "por qué hace falta la convexidad"),
                 Fuente(3301, "23", 23, "lo que estamos haciendo es utilizar la fórmula de Taylor", "los dos términos y el ejemplo de 10 años"),
                 Fuente(3615, "121", 130, "fact that the Macaulay duration of zeros equals years to maturity",
                        "la duración de un bono sin cupón es su plazo")],
    ),
    escenarios=[
        Escenario("corto", "el ejemplo del texto: 5 años", {"n": 5.0},
                  "Es el bono de 960,07, con duración 4,373: se cobra antes y la misma subida de tasa mueve menos el precio.",
                  cadena=["↓n", "pagos cercanos", "↓D", "↓ pérdida", "recta ≈ curva"],
                  fuente=Fuente(3301, "9", 9, "se le estima un rendimiento anual del 8% has")),
        Escenario("cupon_cero", "un bono sin cupón", {"c": 0.0},
                  "Todo se cobra al final: la duración de Macaulay es el plazo entero y la pérdida es la mayor posible para 20 años.",
                  cadena=["c = 0", "D = n", "↑D*", "↑ pérdida", "↑ convexidad"],
                  fuente=Fuente(3615, "121", 130, "fact that the Macaulay duration of zeros equals years to maturity")),
        Escenario("baja_tasa", "el ejemplo 7.1: un bono a 10 años y la tasa baja 1,5 puntos", {"n": 10.0, "dy": -1.5},
                  "El precio sube 11,05 % y la duración decía 10,30 % (en el texto, con redondeos, 11,04 y 10,31 %): la convexidad "
                  "juega a favor del tenedor.",
                  cadena=["↓y", "↑P", "la curva sube más que la recta", "convexidad a favor"],
                  fuente=Fuente(3301, "23", 23, "estamos analizando una emisión de obligaciones a diez años")),
        Escenario("cambio_chico", "la tasa sube solo 0,25 puntos", {"dy": 0.25},
                  "La duración basta: el error es de segundo orden y casi no se ve.",
                  cadena=["↓Δy", "error ∝ Δy²", "duración ≈ exacto"],
                  fuente=Fuente(3301, "22", 22, "debidas a pequeños cambios en el rendimiento")),
    ],
    verificaciones=[
        Verificacion("Mascareñas: bono a 5 años (960,07; 4,373; 4,049)", _v_mascarenas_5),
        Verificacion("Mascareñas: bono a 10 años (7,42; 6,87; 11,04 %)", _v_mascarenas_10),
        Verificacion("duración y convexidad son derivadas del precio", _v_derivadas),
        Verificacion("fórmula cerrada de la duración; bono sin cupón", _v_formula),
        Verificacion("errores de segundo y tercer orden", _v_orden),
        Verificacion("la figura: la recta y la parábola tocan a la curva de precio", _v_figura),
    ],
)

"""simuladores/macro/modelos/nivel_01/m120_numeros_indice.py — IPC, deflactor y números índice (nivel 1).

El ejemplo de tres bienes (leche, carne y pan; 1999 a 2001) de la Universidad de la República (CECEA, «Números índices y precios constantes»):
  Laspeyres   IP^L = 100·Σ p_t·q_0 / Σ p_0·q_0      la canasta del año base: así se calcula un IPC
  Paasche     IP^P = 100·Σ p_t·q_t / Σ p_0·q_t      la canasta de cada año: así se calcula un deflactor
  Fisher      IP^F = (IP^L·IP^P)^½
y los de volumen, con los precios de ponderador. Valor = precio de Laspeyres × volumen de Paasche = precio de Paasche × volumen de Laspeyres.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

# leche, carne y pan en 1999 y en 2000 (p. 13 de la obra); los de 2001 son los parámetros
_P99, _P00 = np.array([24.0, 18.0, 2.0]), np.array([32.0, 12.0, 4.0])
_Q99, _Q00 = np.array([100.0, 40.0, 500.0]), np.array([80.0, 40.0, 700.0])


def _datos(p):
    return np.array([p["p1"], p["p2"], p["p3"]]), np.array([p["q1"], p["q2"], p["q3"]])


def _indices(pt, qt, p0=_P99, q0=_Q99):
    """(precio de Laspeyres, de Paasche, volumen de Laspeyres, de Paasche, valor), base 100."""
    return tuple(float(100 * a / b) for a, b in ((pt @ q0, p0 @ q0), (pt @ qt, p0 @ qt), (p0 @ qt, p0 @ q0), (pt @ qt, pt @ q0), (pt @ qt, p0 @ q0)))


def _resultados(p):
    pt, qt = _datos(p)
    L, P, VL, _VP, V = _indices(pt, qt)
    L0 = _indices(_P00, _Q00)[0]
    return {"índice de Laspeyres 2001 (IPC)": L, "índice de Paasche 2001 (deflactor)": P, "índice de Fisher 2001": float(np.sqrt(L * P)),
            "distancia Laspeyres menos Paasche": L - P, "inflación de 2001 según Laspeyres (%)": 100 * (L / L0 - 1),
            "producto nominal 2001": float(pt @ qt), "producto real 2001, a precios de 1999": float(_P99 @ qt),
            "índice de volumen de Laspeyres": VL, "índice de valor": V}


def _curvas(p):
    pt, qt = _datos(p)
    a, b = _indices(_P00, _Q00), _indices(pt, qt)
    x = np.array([1999.0, 2000.0, 2001.0])
    R = _resultados(p)
    return {"lineas": {"Laspeyres (canasta de 1999)": (x, np.array([100.0, a[0], b[0]]), config.ROJO),
                       "Paasche (canasta de cada año)": (x, np.array([100.0, a[1], b[1]]), config.AZUL2),
                       "Fisher": (x, np.array([100.0, np.sqrt(a[0] * a[1]), np.sqrt(b[0] * b[1])]), config.DORADO)},
            "anotacion": (f"2001: Laspeyres {b[0]:.1f}, Paasche {b[1]:.1f},\nFisher {R['índice de Fisher 2001']:.1f}\n"
                          f"nominal {R['producto nominal 2001']:.0f}, real {R['producto real 2001, a precios de 1999']:.0f}")}


def _ecuaciones_calibradas(p):
    pt, qt = _datos(p)
    s = lambda a, b: " + ".join(f"{u:g} \\cdot {v:g}" for u, v in zip(a, b))                           # noqa: E731
    return [f"$IP^L = 100 \\cdot \\frac{{{s(pt, _Q99)}}}{{{_P99 @ _Q99:.0f}}} = {100 * (pt @ _Q99) / (_P99 @ _Q99):.1f}$",
            f"$IP^P = 100 \\cdot \\frac{{{s(pt, qt)}}}{{{_P99 @ qt:.0f}}} = {100 * (pt @ qt) / (_P99 @ qt):.1f}$",
            f"$IP^F = \\sqrt{{{100 * (pt @ _Q99) / (_P99 @ _Q99):.1f} \\cdot {100 * (pt @ qt) / (_P99 @ qt):.1f}}} = {_resultados(p)['índice de Fisher 2001']:.1f}$"]


_P0 = {"p1": 35.0, "p2": 13.0, "p3": 5.0, "q1": 70.0, "q2": 50.0, "q3": 700.0}


def _v_cecea():
    """Las cifras de la obra: precios 137,9 y 158,3 (L), 144,6 y 165,8 (P); volumen 98,1 y 96,6 (L), 102,8 y 101,2 (P); valor 141,7 y 160,2."""
    a, b = _indices(_P00, _Q00), _indices(*_datos(_P0))
    v = [a[0], b[0], a[1], b[1], a[2], b[2], a[3], b[3], a[4], b[4]]
    return np.allclose(v, [137.9, 158.3, 144.6, 165.8, 98.1, 96.6, 102.8, 101.2, 141.7, 160.2], atol=0.06), " ".join(f"{x:.1f}" for x in v)


def _v_dos_bienes():
    """El ejemplo de dos bienes de las páginas 23 y 24: volumen 118,4 y 105,6; precios 94,7 y 84,4."""
    r = _indices(np.array([3.0, 4.0]), np.array([6.0, 5.0]), np.array([5.0, 3.0]), np.array([4.0, 6.0]))
    return np.allclose(r[:4], [94.7, 84.4, 118.4, 105.6], atol=0.06), " ".join(f"{x:.1f}" for x in r[:4])


def _v_valor():
    """Precio de Laspeyres × volumen de Paasche = valor = precio de Paasche × volumen de Laspeyres (500 casos al azar); L × L no lo es."""
    rng, peor, otra = np.random.default_rng(6), 0.0, 0.0
    for _ in range(500):
        L, P, VL, VP, V = _indices(rng.uniform(1, 60, 3), rng.uniform(1, 900, 3))
        peor, otra = max(peor, abs(L * VP / 100 / V - 1), abs(P * VL / 100 / V - 1), abs(np.sqrt(L * P * VL * VP) / 100 / V - 1)), max(otra, abs(L * VL / 100 / V - 1))
    return peor < 1e-12 and otra > 0.05, f"desvío {peor:.0e}; con Laspeyres × Laspeyres llega a {100 * otra:.0f} %"


def _v_signo():
    """L > P si los precios que más suben son los de los bienes que más bajan en cantidad: L − P tiene el signo opuesto a esa covarianza."""
    rng, ok = np.random.default_rng(9), True
    for _ in range(500):
        pt, qt = rng.uniform(1, 60, 3), rng.uniform(1, 900, 3)
        L, P = _indices(pt, qt)[:2]
        w = _P99 * _Q99 / (_P99 @ _Q99)                                      # covarianza de los relativos, con peso el gasto base
        a, b = pt / _P99, qt / _Q99
        cov = w @ (a * b) - (w @ a) * (w @ b)
        ok &= np.sign(round(L - P, 9)) == -np.sign(round(cov, 11))
    return bool(ok), "500 casos al azar: el signo de L − P es el opuesto al de la covarianza"


def _v_fisher():
    """Fisher queda entre los dos y, si se cambian los años (base 2001), da el inverso; Laspeyres y Paasche no."""
    pt, qt = _datos(_P0)
    ida, vuelta = _indices(pt, qt), _indices(_P99, _Q99, pt, qt)
    f = [np.sqrt(v[0] * v[1]) / 100 for v in (ida, vuelta)]
    return abs(f[0] * f[1] - 1) < 1e-12 and abs(ida[0] * vuelta[0] / 1e4 - 1) > 0.01, f"Fisher: {f[0]:.4f} × {f[1]:.4f} = 1; Laspeyres: {ida[0] * vuelta[0] / 1e4:.4f}"


def _par(n, v, a, b, paso, etq, u, d):
    return Parametro(n, v, a, b, paso, etq, grupo="precios de 2001" if n[0] == "p" else "cantidades de 2001", unidad=u, definicion=d)


MODELO = Modelo(
    id="m120", nivel=1, nombre="IPC, deflactor y números índice: Laspeyres, Paasche y Fisher",
    xlabel="Año", ylabel="Índice de precios, base 1999 = 100",
    parametros=[
        _par("p1", _P0["p1"], 12, 60, 1, "Precio de la leche", "por litro", "lo que cuesta un litro de leche en 2001 (en 1999, 24)"),
        _par("p2", _P0["p2"], 6, 60, 1, "Precio de la carne", "por kilo", "lo que cuesta un kilo de carne en 2001 (en 1999, 18)"),
        _par("p3", _P0["p3"], 1, 10, 0.5, "Precio del pan", "por pieza", "lo que cuesta un pan en 2001 (en 1999, 2)"),
        _par("q1", _P0["q1"], 10, 150, 5, "Cantidad de leche", "litros", "litros de leche comprados en 2001 (en 1999, 100)"),
        _par("q2", _P0["q2"], 0, 100, 5, "Cantidad de carne", "kilos", "kilos de carne comprados en 2001 (en 1999, 40)"),
        _par("q3", _P0["q3"], 100, 900, 25, "Cantidad de pan", "piezas", "panes comprados en 2001 (en 1999, 500)"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si todos miran los mismos precios, ¿por qué el IPC y el deflactor del PIB pueden dar inflaciones distintas?",
        contexto="Para resumir muchos precios en un número hay que decidir cuánto pesa cada uno. El IPC usa una canasta fija, la de un año base; "
                 "el deflactor, la de lo que se produce cada año. Cuando la gente cambia lo que compra, los dos se separan.",
        autores="Laspeyres, Paasche y Fisher dan nombre a los índices; el ejemplo es de la cátedra de Economía Descriptiva de la Universidad de la República.",
        supuestos=["Tres bienes iguales en los tres años: no hay bienes nuevos ni cambios de calidad.", "Los datos de 1999 y 2000 son los del ejemplo; los de 2001 se pueden mover.",
                   "Todo lo producido se compra: la misma canasta sirve de IPC y de PIB."],
        variables=[("p_t, q_t", "precios y cantidades de cada año — datos"), ("IP^L, IP^P, IP^F", "índices de precios — endógenos"), ("IVF, IV", "índices de volumen y de valor — endógenos")],
        ecuaciones=[
            Ecuacion(r"IP^L_{t,0} = \frac{\sum p_{it}\,q_{i0}}{\sum p_{i0}\,q_{i0}} \cdot 100", "Laspeyres", "cuánto cuesta hoy la canasta del año base",
                     Fuente(2048, "18", 18, "utiliza las cantidades del año base como ponderaciones fijas"), "s. n.", relacion="literal"),
            Ecuacion(r"IP^P_{t,0} = \frac{\sum p_{it}\,q_{it}}{\sum p_{i0}\,q_{it}} \cdot 100", "Paasche", "cuánto habría costado entonces la canasta de hoy",
                     Fuente(2048, "19", 19, "uno de los más conocidos índices ponderados"), "s. n.", relacion="literal"),
            Ecuacion(r"IP^F_{t,0} = (IP^L_{t,0} \cdot IP^P_{t,0})^{1/2}", "Fisher", "la media geométrica de los dos",
                     Fuente(2048, "25", 25, "es la media geométrica de los índices de Paasche y Laspeyres"), "s. n.", relacion="literal"),
            Ecuacion(r"IP^L \cdot IVF^P = IV = IP^P \cdot IVF^L", "precio por volumen", "un índice de precios y uno de volumen de distinta clase dan el valor",
                     Fuente(2048, "23", 23, "Demostramos a continuación esta propiedad"), "s. n.", relacion="literal"),
            Ecuacion(r"\mathrm{Deflactor\ del\ PIB} = \frac{\mathrm{PIB\ nominal}}{\mathrm{PIB\ real}}", "deflactor", "es un índice de Paasche: usa lo producido cada año",
                     Fuente(1052, "75", 76, "El deflactor del PIB"), "s. n.", relacion="literal")],
        derivacion=[r"\mathrm{PIB\ nominal} = \sum p_{it}\,q_{it}, \quad \mathrm{PIB\ real} = \sum p_{i0}\,q_{it}",
                    r"\frac{\mathrm{PIB\ nominal}}{\mathrm{PIB\ real}} = \frac{\sum p_{it} q_{it}}{\sum p_{i0} q_{it}} = IP^P",
                    r"IP^L \cdot IVF^P = \frac{\sum p_{it} q_{i0}}{\sum p_{i0} q_{i0}} \cdot \frac{\sum q_{it} p_{it}}{\sum q_{i0} p_{it}} = IV"],
        intuicion="La canasta fija no deja sustituir: cobra entero el encarecimiento de lo que la gente ya compra menos, y por eso suele exagerar. La canasta de hoy "
                  "olvida lo que se dejó de comprar, y por eso suele quedarse corta. Fisher parte la diferencia.",
        equilibrio="Los tres índices coinciden si todos los precios suben en la misma proporción o si las cantidades no cambian.",
        limitaciones=["En este ejemplo el pan sube y se compra más: ahí es Paasche el que da más.", "Los bienes importados entran en el IPC y no en el deflactor: aquí no hay.",
                      "Sin encadenar, la canasta del año base envejece."],
        evolucion="El índice de cantidades como medida de bienestar está en u08. El producto real es el de m02; la inflación medida alimenta m34 y las metas de m40. "
                  "La media geométrica es la de e21.",
        fuentes=[Fuente(2048, "24", 24, "exista una correlación negativa entre cantidades y precios", "por qué Laspeyres suele pasar a Paasche"),
                 Fuente(1052, "86", 87, "índice de Paasche", "IPC y deflactor"),
                 Fuente(896, "767", 801, "se conoce con el nombre de índice de Laspeyres", "la definición de Laspeyres")],
        graficos=[FuenteGrafica("reproduce", Fuente(2048, "20", 20, "IP, base 1999=100, Paasche"), "Indice de Precios, base 1999=100",
                                ejes="año (1999 a 2001) y el índice, base 1999 = 100 (la figura no lleva número)",
                                como="las líneas de Paasche y de Laspeyres; se añade la de Fisher, de su fórmula")],
    ),
    escenarios=[
        Escenario("helada", "se pierde la carne: no se vende y su precio pasa a 60", {"p2": 60.0, "q2": 0.0},
                  "El IPC, con su canasta fija, cobra entera la subida de la carne y da un salto enorme. En el deflactor ese precio no entra, sea cual sea: "
                  "solo cambia porque ahora todo el peso es de la leche y el pan. Es el caso de las naranjas de Mankiw.",
                  cadena=["↓q a cero, ↑p", "no pesa en la canasta de hoy", "pesa igual en la de 1999", "↑ Laspeyres", "Paasche no ve el precio de la carne"],
                  fuente=Fuente(1052, "86", 87, "la subida de su precio provoca una enorme subida del IPC")),
        Escenario("sustitucion", "el pan se compra menos (300) porque subió, y la leche más (120)", {"q3": 300.0, "q1": 120.0},
                  "Quien compra menos de lo que más sube hace que Laspeyres pase a Paasche: la canasta fija exagera.",
                  cadena=["precio del pan ×2,5", "↓q del pan, ↑q de la leche", "correlación negativa", "Laspeyres > Paasche"],
                  fuente=Fuente(2048, "24", 24, "reaccionan sustituyendo los bienes que se han encarecido")),
        Escenario("mas_pan", "se compran 900 panes", {"q3": 900.0},
                  "Los precios son los mismos, pero Paasche sube: mezcla lo que suben los precios con lo que cambia la canasta. Laspeyres no se mueve.",
                  cadena=["↑q del pan, el que más subió", "↑ su peso en la canasta de hoy", "↑ Paasche", "Laspeyres igual"],
                  fuente=Fuente(2048, "20", 20, "una mezcla inseparable de variaciones en precios")),
    ],
    verificaciones=[
        Verificacion("las diez cifras del ejemplo de tres bienes", _v_cecea),
        Verificacion("el ejemplo de dos bienes", _v_dos_bienes),
        Verificacion("precio por volumen = valor", _v_valor),
        Verificacion("el signo de Laspeyres menos Paasche", _v_signo),
        Verificacion("Fisher: entre los dos y reversible en el tiempo", _v_fisher),
    ],
)

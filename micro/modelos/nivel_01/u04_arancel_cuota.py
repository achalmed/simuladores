"""simuladores/micro/modelos/nivel_01/u04_arancel_cuota.py — arancel y cuota de importación en un país pequeño (sección I).

Demanda Qd = a − b·P y oferta interior Qs = d·P; el mundo vende todo lo que se quiera al precio Pm, que el país no mueve.
  arancel T:  P* = Pm + T  (si no supera el precio sin comercio);  importaciones = Qd(P*) − Qs(P*)
  cuota M:    P* tal que Qd − Qs = M;  su renta (P* − Pm − T)·M la retiene el país en la fracción λ
Pérdida neta: los triángulos B (producir de más) y C (consumir de menos), y la parte de la renta que se va fuera.
Reúne: ganancias del comercio, arancel, arancel prohibitivo, cuota, equivalencia y captura de la renta.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _equilibrio(p):
    """(P*, Qs, Qd, importaciones, precio sin comercio)."""
    a, b, d = p["a"], p["b"], p["d"]
    pa = a / (b + d)
    pc = max(p["Pm"], min(p["Pm"] + p["T"], pa))
    pc = max(pc, min(pa, (a - p["M"]) / (b + d)))                    # la cuota, si obliga, sube más el precio
    qs, qd = d * pc, a - b * pc
    return pc, qs, qd, max(0.0, qd - qs), pa


def _bienestar(p):
    """(EC, EP, recaudación, renta total de la cuota)."""
    pc, qs, qd, m, _ = _equilibrio(p)
    renta_u = pc - p["Pm"]
    arancel = min(p["T"], renta_u)
    return qd ** 2 / (2 * p["b"]), qs * pc / 2, arancel * m, (renta_u - arancel) * m


def _resultados(p):
    pc, qs, qd, m, pa = _equilibrio(p)
    ec, ep, rec, renta = _bienestar(p)
    libre = dict(p, T=0.0, M=1e9)
    ec0, ep0, _, _ = _bienestar(libre)
    _, qs0, qd0, _, _ = _equilibrio(libre)
    return {"precio interior P*": pc, "producción interior": qs, "consumo": qd, "importaciones": m,
            "cambio del excedente del consumidor": ec - ec0, "cambio del excedente del productor": ep - ep0,
            "recaudación del arancel": rec, "renta de la cuota": renta,
            "cambio del bienestar nacional": ec - ec0 + ep - ep0 + rec + p["lam"] * renta}


def _curvas(p):
    pc, qs, qd, m, pa = _equilibrio(p)
    alto = 1.45 * pa
    P = np.linspace(0, alto, 100)
    qm = p["a"] - p["b"] * 0.2 * pa
    r = _resultados(p)
    return {"lineas": {"demanda interior": (np.maximum(0, p["a"] - p["b"] * P), np.where(p["a"] - p["b"] * P >= 0, P, np.nan),
                                            config.AZUL2),
                       "oferta interior": (p["d"] * P, P, config.ROJO),
                       "precio mundial": (np.array([0, qm]), np.full(2, p["Pm"]), config.VERDE),
                       "precio interior": (np.array([0, qm]), np.full(2, pc), config.MORADO)},
            "puntos": [(qs, pc, "producción"), (qd, pc, "consumo")],
            "anotacion": (f"$P^* = {pc:.2f}$,  importaciones $= {m:.1f}$\n"
                          f"recaudación {r['recaudación del arancel']:.0f},  renta de la cuota {r['renta de la cuota']:.0f}\n"
                          f"bienestar nacional: {r['cambio del bienestar nacional']:+.1f}")}


def _ecuaciones_calibradas(p):
    pc, qs, qd, m, pa = _equilibrio(p)
    r = _resultados(p)
    return [f"$Q_d = {p['a']:.0f} - {p['b']:.1f}\\,P, \\quad Q_s = {p['d']:.1f}\\,P$",
            f"$P_m = {p['Pm']:.1f}, \\quad T = {p['T']:.1f}, \\quad M \\leq {p['M']:.0f}$",
            f"$P^* = {pc:.2f}, \\quad Q_d - Q_s = {qd:.1f} - {qs:.1f} = {m:.1f}$",
            f"$\\Delta EC = {r['cambio del excedente del consumidor']:.1f}, \\quad \\Delta EP = {r['cambio del excedente del productor']:.1f}, "
            f"\\quad \\Delta W = {r['cambio del bienestar nacional']:.1f}$"]


_P0 = {"a": 120.0, "b": 2.0, "d": 2.0, "Pm": 15.0, "T": 0.0, "M": 40.0, "lam": 0.0}
_ARANCEL = dict(_P0, T=5.0, M=150.0)                                   # el arancel que deja las mismas importaciones


def _v_areas():
    """Con arancel: ΔEC = −(A+B+C+D), ΔEP = A, recaudación D; el neto es −(B+C) (Pindyck y Rubinfeld, figura 9.15)."""
    r = _resultados(_ARANCEL)
    A, B, C, D = 5 * (30 + 40) / 2, 5 * 10 / 2, 5 * 10 / 2, 5 * 40.0
    ok = np.allclose([r["cambio del excedente del consumidor"], r["cambio del excedente del productor"],
                      r["recaudación del arancel"], r["cambio del bienestar nacional"]], [-(A + B + C + D), A, D, -(B + C)])
    return ok, f"A = {A:.0f}, B = {B:.0f}, C = {C:.0f}, D = {D:.0f}; neto {r['cambio del bienestar nacional']:.0f}"


def _v_integral():
    """El cambio de los excedentes frente a la integral numérica de la demanda y de la oferta entre los dos precios."""
    rng, peor = np.random.default_rng(4), 0.0
    for _ in range(50):
        p = {"a": rng.uniform(100, 160), "b": rng.uniform(1, 3), "d": rng.uniform(1, 3), "Pm": rng.uniform(5, 16),
             "T": rng.uniform(0, 15), "M": rng.uniform(5, 150), "lam": rng.uniform(0, 1)}
        r, pc = _resultados(p), _equilibrio(p)[0]
        n = 2000
        P = p["Pm"] + (np.arange(n) + 0.5) * (pc - p["Pm"]) / n
        h = (pc - p["Pm"]) / n
        peor = max(peor, abs(r["cambio del excedente del consumidor"] + np.sum(p["a"] - p["b"] * P) * h),
                   abs(r["cambio del excedente del productor"] - np.sum(p["d"] * P) * h))
    return peor < 1e-8, f"diferencia máxima en 50 mercados: {peor:.1e}"


def _v_equivalencia():
    """La cuota igual a las importaciones del arancel da el mismo precio; si la renta queda en casa, el mismo bienestar."""
    arancel = _resultados(_ARANCEL)
    cuota = _resultados(dict(_P0, T=0.0, M=arancel["importaciones"], lam=1.0))
    fuera = _resultados(dict(_P0, T=0.0, M=arancel["importaciones"], lam=0.0))
    ok = (abs(arancel["precio interior P*"] - cuota["precio interior P*"]) < 1e-10
          and abs(arancel["cambio del bienestar nacional"] - cuota["cambio del bienestar nacional"]) < 1e-9
          and abs(cuota["cambio del bienestar nacional"] - fuera["cambio del bienestar nacional"] - 200) < 1e-9)
    return ok, (f"bienestar: arancel {arancel['cambio del bienestar nacional']:.0f}, cuota con renta en casa "
                f"{cuota['cambio del bienestar nacional']:.0f}, con renta fuera {fuera['cambio del bienestar nacional']:.0f}")


def _v_optimo():
    """El arancel óptimo de un país pequeño es cero: búsqueda en malla del que maximiza el bienestar."""
    T = np.linspace(0, 15, 301)
    w = [_resultados(dict(_ARANCEL, T=float(t)))["cambio del bienestar nacional"] for t in T]
    return int(np.argmax(w)) == 0 and all(np.diff(w) <= 1e-12), f"T óptimo = {T[int(np.argmax(w))]:.2f}; el bienestar no sube nunca con T"


def _v_prohibitivo():
    r = _resultados(dict(_ARANCEL, T=15.0))
    return abs(r["importaciones"]) < 1e-12 and r["recaudación del arancel"] == 0 and abs(r["precio interior P*"] - 30) < 1e-12, \
        f"con T = Pa − Pm = 15: P* = {r['precio interior P*']:.1f}, importaciones y recaudación nulas"


def _v_lineas():
    """Las rectas dibujadas cumplen Qd = a − bP y Qs = dP, y los puntos están en ellas al precio interior."""
    c = _curvas(_P0)
    qd, pd, _ = c["lineas"]["demanda interior"]
    qs, ps, _ = c["lineas"]["oferta interior"]
    v = np.isfinite(pd)
    (x1, y1, _a), (x2, y2, _b) = c["puntos"]
    e = max(np.max(np.abs(120 - 2 * pd[v] - qd[v])), np.max(np.abs(2 * ps - qs)), abs(x1 - 2 * y1), abs(x2 - 120 + 2 * y2),
            abs(x2 - x1 - 40))
    return e < 1e-9, f"error máximo {e:.1e}; la distancia entre los puntos es la cuota: {x2 - x1:.0f}"


MODELO = Modelo(
    id="u04", nivel=1, nombre="Arancel y cuota de importación en un país pequeño",
    xlabel="Cantidad ($Q$)", ylabel="Precio ($P$)",
    parametros=[
        Parametro("T", _P0["T"], 0, 15, 0.5, "Arancel por unidad T", grupo="política comercial", unidad="S/ por unidad",
                  definicion="impuesto que se cobra por cada unidad importada"),
        Parametro("M", _P0["M"], 5, 150, 5, "Cuota de importación M", grupo="política comercial", unidad="unidades",
                  definicion="cantidad máxima que se deja importar; si es grande no obliga"),
        Parametro("lam", _P0["lam"], 0, 1, 0.1, "Parte de la renta de la cuota que queda en el país λ",
                  grupo="política comercial",
                  definicion="1 si las licencias las tienen importadores nacionales o se subastan; 0 si las tiene el exportador"),
        Parametro("Pm", _P0["Pm"], 5, 16, 0.5, "Precio mundial Pm", grupo="mercado", unidad="S/",
                  definicion="precio al que el país puede importar cuanto quiera"),
        Parametro("a", _P0["a"], 100, 160, 5, "Demanda autónoma a", grupo="mercado", unidad="unidades",
                  definicion="cantidad que se compraría con precio cero"),
        Parametro("b", _P0["b"], 1, 3, 0.1, "Pendiente de la demanda b", grupo="mercado", unidad="unidades por S/",
                  definicion="cuánto baja lo comprado por cada sol más de precio"),
        Parametro("d", _P0["d"], 1, 3, 0.1, "Pendiente de la oferta interior d", grupo="mercado", unidad="unidades por S/",
                  definicion="cuánto sube lo producido en el país por cada sol más de precio"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto cuesta proteger a los productores de un país pequeño, y por qué una cuota puede costar más que un "
                 "arancel que reduce lo mismo las importaciones?",
        contexto="Krugman, Obstfeld y Melitz cuentan que el arancel es la forma más antigua de política comercial, usada para dar "
                 "ingresos al Estado y para proteger sectores. La cuota y la restricción voluntaria, como la de los automóviles "
                 "japoneses en Estados Unidos, limitan la cantidad en vez de gravarla.",
        autores="Presentación de Pindyck y Rubinfeld (capítulo 9) y de Mankiw (capítulo 9).",
        supuestos=["El país es pequeño: compra cuanto quiere al precio mundial sin moverlo.",
                   "Competencia perfecta en el mercado interior y producto homogéneo.",
                   "Demanda y oferta lineales; el excedente mide el bienestar.",
                   "La recaudación del arancel se devuelve al país."],
        variables=[("P^*, Q_s, Q_d", "precio interior, producción y consumo — endógenas"),
                   ("T, M, λ", "arancel, cuota y reparto de su renta — política"),
                   ("P_m, a, b, d", "precio mundial y curvas interiores — exógenas")],
        ecuaciones=[
            Ecuacion("T = P^* - P_m", "precio interior con arancel", "el precio interior es el mundial más el arancel",
                     Fuente(727, "377", 413, "el precio interior sube a P* (el precio mundial más el arancel)"), "s. n.", relacion="algebra",
                     pasos="de la frase «el precio interior sube a P* (el precio mundial más el arancel)», P* = P_m + T: se despeja T"),
            Ecuacion("\\Delta EC = -A - B - C - D", "pérdida de los consumidores",
                     "pagan más por todo lo que compran y compran menos",
                     Fuente(727, "377", 413, "este arancel provoca una variación del excedente del consumidor"), "s. n.", relacion="literal"),
            Ecuacion("\\Delta EP = A", "ganancia de los productores", "venden más y más caro",
                     Fuente(727, "378", 414, "La variación del excedente del productor es, de nuevo"), "s. n.", relacion="literal"),
            Ecuacion("-A - B - C - D + A + D = -B - C", "cambio del bienestar con arancel",
                     "D se transfiere al Estado; B es producir de más y C consumir de menos. Con contingente, D se va fuera",
                     Fuente(727, "378", 414, "la variación total del bienestar, ΔEC más ΔEP más los ingresos del Estado"), "s. n.", relacion="literal")],
        derivacion=["\\Delta EC = -\\int_{P_m}^{P^*} Q_d\\,dP = -(A + B + C + D)",
                    "\\Delta EP = \\int_{P_m}^{P^*} Q_s\\,dP = A",
                    "T\\,(Q_d - Q_s) = D",
                    "B = \\frac{d\\,T^2}{2}, \\quad C = \\frac{b\\,T^2}{2} \\quad (\\mathrm{tri\\acute{a}ngulos\\ con\\ curvas\\ lineales})",
                    "\\Delta W = -B - C \\quad\\Rightarrow\\quad \\frac{\\partial \\Delta W}{\\partial T} = -(b + d)\\,T \\leq 0 \\quad\\Rightarrow\\quad T^* = 0"],
        intuicion="El arancel es a la vez un impuesto al consumidor y un subsidio al productor nacional. Lo que se transfiere no "
                  "se pierde; se pierde producir caro lo que afuera es barato y dejar de consumir. Con cuota pasa lo mismo, "
                  "pero lo que habría recaudado el Estado se lo queda quien tiene la licencia.",
        equilibrio="El precio interior es el mundial más el arancel, o el que reduce las importaciones a la cuota: el mayor de "
                   "los dos. Nunca supera el precio sin comercio, porque ahí ya no se importa nada (arancel prohibitivo).",
        limitaciones=["Un país grande puede bajar el precio mundial y ganar con un arancel moderado.",
                      "Sin monopolio interior: con él, la cuota y el arancel ya no son equivalentes.",
                      "No hay economías de escala, empleo ni distribución; calibración ilustrativa."],
        evolucion="u01 explica por qué hay comercio; u02 es el mismo cálculo sin importaciones; u14 estudia el poder de mercado "
                  "que una cuota puede proteger.",
        fuentes=[Fuente(727, "378", 414, "B representa la pérdida provocada por el exceso de producción interior",
                        "las áreas del arancel y la pérdida B + C"),
                 Fuente(727, "377", 413, "Si se utiliza un arancel, el Estado gana D", "diferencia entre arancel y contingente"),
                 Fuente(1053, "179", 211, "licencia de importación es la diferencia entre el precio nacional",
                        "la renta de la cuota es de quien tiene la licencia"),
                 Fuente(200, "204", 236, "desaparece, y está claro que el arancel reduce el bienestar",
                        "en un país pequeño no hay ganancia de relación de intercambio")],
        graficos=[FuenteGrafica("reproduce", Fuente(727, "377", 413, "Cuando se reducen las importaciones, el precio interior sube de Pm a P*"), "FIGURA 9.15",
                                ejes="cantidad en el horizontal y precio en el vertical",
                                como="S y D interiores, Pm y P*; los puntos son Q's y Q'd, las cantidades con la política")],
    ),
    escenarios=[
        Escenario("arancel_equivalente", "arancel de 5 en vez del contingente de 40", {"T": 5.0, "M": 150.0},
                  "Precio, producción, consumo e importaciones no cambian, pero ahora el Estado recauda el rectángulo D, de 200, que "
                  "se llevaban los productores extranjeros: la pérdida del país baja de 250 a 50.",
                  cadena=["contingente → arancel", "mismo P*", "mismas importaciones", "D pasa al Estado", "↓ pérdida del país"],
                  fuente=Fuente(727, "378", 414, "en lugar de recaudar el Estado los ingresos representados por el rectángulo D")),
        Escenario("derechos_vendidos", "el Estado vende los derechos de importación (λ = 1)", {"lam": 1.0},
                  "Nada cambia en el mercado, pero el valor de los derechos se queda en el país: el contingente equivale al arancel.",
                  cadena=["λ = 1", "mismo P* y mismas importaciones", "la renta se queda en casa", "la pérdida es la del arancel"],
                  fuente=Fuente(727, "378", 414, "Si el Estado vende los derechos por esta cantidad de dinero")),
        Escenario("libre_comercio", "ni arancel ni contingente", {"T": 0.0, "M": 150.0},
                  "El precio interior es el mundial: los consumidores ganan más de lo que pierden los productores.",
                  cadena=["sin contingente", "↓P* hasta Pm", "↑ consumo y ↓ producción", "↑ importaciones", "pérdida nula"],
                  fuente=Fuente(727, "377", 413, "En condiciones de libre comercio, el precio interior es igual al mundial")),
        Escenario("prohibitivo", "arancel de 15: igual a la diferencia con el precio sin comercio", {"T": 15.0},
                  "No hay importaciones ni ingresos: el efecto en consumidores y productores es el de un contingente de cero.",
                  cadena=["T = P₀ − Pm", "P* = precio sin comercio", "importaciones = 0", "recaudación = 0", "pérdida máxima"],
                  fuente=Fuente(727, "377", 413, "Con un arancel de esta magnitud, no habría importaciones")),
    ],
    verificaciones=[
        Verificacion("áreas A, B, C y D del arancel", _v_areas),
        Verificacion("excedentes = integral de las curvas entre los precios", _v_integral),
        Verificacion("equivalencia del arancel y la cuota, y captura de la renta", _v_equivalencia),
        Verificacion("el arancel óptimo de un país pequeño es cero", _v_optimo),
        Verificacion("arancel prohibitivo: autarquía y recaudación nula", _v_prohibitivo),
        Verificacion("las líneas y los puntos dibujados cumplen sus ecuaciones", _v_lineas),
    ],
)

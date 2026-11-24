"""simuladores/macro/modelos/nivel_07/m50_trilema.py — el trilema macroeconómico (nivel 7, cierre).

De los tres deseos — tipo de cambio FIJO, libre MOVILIDAD de capitales y política monetaria AUTÓNOMA (i propia) — solo
se pueden tener DOS. Con paridad fija y creíble, la entrada de capitales de Mendoza (2019, (11)) es a2·(r − r*): si la
tasa propia es menor que la mundial, las reservas caen cada período en
  fuga = a2·(i* − i)      y se agotan en      T* = RIN0/fuga
a2 es la movilidad de capitales. Las tres opciones de Mankiw (1052, pp. 532-533): movilidad + autonomía
(flotar), fijo + movilidad (renunciar a la tasa) y fijo + autonomía (con controles).

Procedencia: Mendoza Bellido (2019) y De Gregorio (2007), en la biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _fuga(p):
    if p["fijo"] < 0.5:
        return 0.0
    return p["movilidad"] * (p["i_star"] - p["i"])


def _rin(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    t = np.arange(T + 1)
    return t, np.maximum(0.0, p["RIN0"] - _fuga(p) * t)


def _vertices(p):
    eleccion = []
    eleccion.append("fijo" if p["fijo"] >= 0.5 else "FLOTA")
    eleccion.append("movilidad" if p["movilidad"] > 10 else "CONTROLES")
    eleccion.append("autonomía" if abs(p["i"] - p["i_star"]) > 1e-9 else "i = i*")
    return " + ".join(eleccion)


def _curvas(p):
    t, rin = _rin(p)
    f = _fuga(p)
    ts = (p["RIN0"] / f) if f > 1e-12 else float("inf")
    return {"lineas": {"reservas internacionales $RIN_t$": (t, rin, config.AZUL2),
                       "sin reservas (colapso de la paridad)": (t, np.zeros_like(rin), config.ROJO)},
            "anotacion": (f"elección: {_vertices(p)}\n"
                          f"fuga por período = $a_2\\,(i^*-i)$ = {f:,.1f}\n"
                          + (f"colapso en $T^* = {ts:,.1f}$ períodos" if np.isfinite(ts)
                             else "entra capital: las reservas crecen" if f < -1e-12
                             else "sin fuga: la elección es consistente"))}


def _resultados(p):
    f = _fuga(p)
    t, rin = _rin(p)
    return {"fuga de reservas por período": f,
            "reservas que se van por período (% de RIN0 = 100/T*)": 100 * f / p["RIN0"],
            "RIN en el último período": float(rin[-1]),
            "autonomía ejercida i−i* (pp)": p["i"] - p["i_star"],
            "vértices (1 = trío imposible)":
                1.0 if (p["fijo"] >= 0.5 and p["movilidad"] > 10
                        and abs(p["i"] - p["i_star"]) > 1e-9) else 0.0}


def _ecuaciones_calibradas(p):
    f = _fuga(p)
    return [f"$fuga = {p['movilidad']:.1f} \\times "
            f"({p['i_star']:.1f}-{p['i']:.1f}) = {f:,.1f}$",
            (f"$T^* = {p['RIN0']:.0f}/{f:,.1f} = {p['RIN0'] / f:,.1f}$" if f > 1e-12
             else "$T^* = \\infty$")]


_P0 = {"i": 5.0, "i_star": 3.0, "fijo": 1.0, "movilidad": 25.0,
       "RIN0": 200.0, "T": 12.0}


_P1 = dict(_P0, i=1.0)          # la tasa propia por DEBAJO de la mundial: la que sangra reservas


def _v_signo():
    """El arbitraje de m48: el capital va hacia donde rinde más."""
    entra, sale = -_fuga(_P0), _fuga(_P1)
    _, rin = _rin(_P0, T=4)
    ok = entra > 0 and sale > 0 and abs(rin[-1] - (_P0["RIN0"] + 4 * entra)) < 1e-9
    return ok, (f"i = {_P0['i']:.0f} > i* = {_P0['i_star']:.0f}: entran {entra:.0f} por período (las RIN crecen); "
                f"i = {_P1['i']:.0f} < i*: salen {sale:.0f}")


def _v_reloj_exacto():
    f = _fuga(_P1)
    ts_teo = _P1["RIN0"] / f
    t, rin = _rin(_P1, T=40)
    ts_sim = float(t[int(np.argmax(rin <= 0))])
    return abs(ts_sim - np.ceil(ts_teo)) < 1e-9, \
        (f"las RIN llegan a cero exactamente en ⌈T*⌉ = {ts_sim:.0f} períodos "
         f"(T* = RIN0/fuga = {ts_teo:.1f}): la paridad insostenible tiene reloj")


def _v_flotar_libera():
    p = dict(_P1, fijo=0.0)
    _, rin = _rin(p, T=40)
    return bool(np.all(np.abs(rin - _P0["RIN0"]) < 1e-12)), \
        ("al flotar, las RIN quedan intactas con i propia y movilidad plena: "
         "se sacrifica el fijo y se conservan los otros dos vértices")


def _v_controles_compran_tiempo():
    ts0 = _P1["RIN0"] / _fuga(_P1)
    ts1 = _P1["RIN0"] / _fuga(dict(_P1, movilidad=2.5))
    return abs(ts1 / ts0 - 10.0) < 1e-9, \
        (f"con controles (movilidad 25→2.5) el colapso se aleja exactamente ×10 "
         f"({ts0:.0f} → {ts1:.0f} períodos): los controles compran tiempo")


def _v_renunciar_autonomia():
    f = _fuga(dict(_P0, i=_P0["i_star"]))
    return abs(f) < 1e-12, ("con i = i* la fuga es cero y el fijo es sostenible: "
                            "renunciar a la autonomía (opción 2 de Mankiw)")


def _v_ritmo_finito():
    """El ritmo 100/T* es finito en los tres regímenes y su inverso es el T* que se ve en la senda de reservas."""
    clave = "reservas que se van por período (% de RIN0 = 100/T*)"
    sale = _resultados(_P1)[clave]
    cero = _resultados(dict(_P1, fijo=0.0))[clave]
    entra = _resultados(_P0)[clave]
    _, rin = _rin(_P1, T=40)
    t0 = int(np.argmax(rin <= 0))
    ok = cero == 0.0 and entra < 0 < sale and t0 == np.ceil(100 / sale - 1e-9)
    return ok, (f"con i < i* se va {sale:.0f}% de RIN0 por período y las reservas se agotan en t = {t0} = 100/{sale:.0f}; "
                f"flotando, {cero:.0f}%; con i > i*, {entra:.1f}% (entran)")


MODELO = Modelo(
    id="m50", nivel=7,
    nombre="Trilema macroeconómico",
    xlabel="Período $t$", ylabel="Reservas internacionales ($RIN$)",
    parametros=[
        Parametro("fijo", _P0["fijo"], 0, 1, 1, "¿Tipo de cambio fijo? (1 sí, 0 flota)",
                  grupo="elección", definicion="el primer vértice"),
        Parametro("movilidad", _P0["movilidad"], 0.0, 60.0, 0.5, "Movilidad de capitales a2",
                  grupo="elección", definicion="capital que se mueve por punto de diferencial; los controles la reducen", unidad="u.m. por pp"),
        Parametro("i", _P0["i"], 1, 9, 0.25, "Tasa propia i (%)", grupo="elección",
                  definicion="autonomía: i ≠ i* es querer política propia", unidad="%"),
        Parametro("i_star", _P0["i_star"], 1, 7, 0.25, "Tasa mundial i* (%)", grupo="mundo", unidad="%",
                  definicion="tasa de interés del resto del mundo"),
        Parametro("RIN0", _P0["RIN0"], 50, 500, 25, "Reservas iniciales RIN0", grupo="municiones", unidad="u.m.",
                  definicion="reservas internacionales en el período 0"),
        Parametro("T", _P0["T"], 6, 30, 1, "Períodos simulados", grupo="experimento", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Fijo, movilidad y tasa propia: ¿por qué solo se pueden tener dos — y cuál se descarta?",
        variables=[("RIN_t", "las reservas — el combustible del vértice de más"),
                   ("fijo, movilidad, i", "los tres deseos — elige dos"),
                   ("T*", "el reloj — cuándo la incoherencia pasa la factura")],
        derivacion=[
            "\\Delta RIN = BC + a_2(r - r^* - E^e + E) \\quad (11)",
            "E = E^e = \\bar E \\;(paridad\\;creíble),\\; BC = 0 \\Rightarrow fuga = a_2\\,(i^* - i)",
            "T^* = \\frac{RIN_0}{fuga}",
        ],
        contexto=("Es un corolario del Mundell-Fleming: la trinidad "
                  "imposible. Mankiw (1052, pp. 532-533) la dibuja como un "
                  "triángulo del que se elige un lado: Estados Unidos, movilidad y "
                  "política propia, deja flotar; Hong Kong, movilidad y cambio fijo, "
                  "renuncia a la política propia; China, cambio fijo y política "
                  "propia, limita los capitales. Mendoza (1149) estudia el caso "
                  "intermedio de un país que interviene mientras flota, el Perú."),
        autores=("La trinidad imposible, por Mankiw (1052, p. 532) y De Gregorio (182, "
                 "p. 549); la balanza de pagos con movilidad imperfecta, por Mendoza "
                 "(1149, (11))."),
        supuestos=[
            "El arbitraje de m48 opera con movilidad imperfecta, a2 finita: la fuga es un flujo por período, no un salto instantáneo.",
            "El BC defiende la paridad vendiendo RIN sin subir i (si la sube hasta i*, renuncia a la autonomía: otro vértice).",
            "Con i > i* el BC compra el capital que entra y esteriliza; el modelo no cuenta el costo de hacerlo, que es su límite.",
            "Las RIN no se piden prestadas ni hay rescates: el reloj corre solo.",
        ],
        ecuaciones=[
            Ecuacion("fuga = -\\Delta RIN = a_2\\,(i^* - i)",
                     "el costo del tercer deseo",
                     "con la paridad fija, cada punto que la tasa propia queda debajo de la mundial saca "
                     "a2 de capital por período, y el banco central lo paga con reservas.",
                     fuente=Fuente(1149, "8", 12, "The balance of payments equation is therefore given by",
                                   "ΔB* = … + a2(r − r* − Ee + E)"), numero="(11)",
                     relacion="algebra",
                     pasos="en (11), con tipo de cambio fijo y creíble (E = Ee) y la balanza comercial en "
                           "equilibrio, ΔB* = a2(r − r*); la fuga es −ΔB*",
                     notacion="r → i; r* → i*; B* → RIN; a2 → movilidad"),
            Ecuacion("T^* = \\frac{RIN_0}{fuga}",
                     "el reloj de la paridad",
                     "las reservas caen a ritmo constante y se agotan: la incoherencia tiene fecha.",
                     fuente=Fuente(182, "569", 590, "las reservas se agotarán y no se podrá sostener",
                                   "las reservas se agotan"), numero="s. n.",
                     relacion="algebra",
                     pasos="sumando ΔRIN = −fuga desde RIN0: RIN(t) = RIN0 − fuga·t, que es cero en t = "
                           "RIN0/fuga; sin el ataque que adelanta el momento (m74)"),
        ],
        intuicion=("El trilema es una ley de conservación institucional: la "
                   "incoherencia no se prohíbe, se FINANCIA — con reservas, y (si i < i*) por un "
                   "tiempo T* calculable. De ahí las tres salidas honestas: flotar "
                   "(que el precio absorba, m49-flexible), cerrar la cuenta "
                   "(que el capital no arbitre, con sus costos), o alinear la tasa "
                   "(que no haya nada que arbitrar). Todo lo demás es elegir la "
                   "fecha del colapso."),
        equilibrio=("Consistente en cualquier PAR de vértices (fuga = 0, verificado "
                    "en flotación y en i = i*; con fijo y autonomía, solo si a2 = 0); "
                    "inconsistente con los tres: si i < i*, RIN→0 en T* exacto "
                    "(verificado); si i > i*, las reservas crecen sin parar."),
        limitaciones=[
            "Lineal y determinista: el mercado real ANTICIPA T* y ataca antes (m74, primera generación) — este reloj es la cota optimista.",
            "Al flotar, la fuga es cero por construcción: lo que el diferencial le hace a E está en m48 y m49.",
            "Controles de capital sin costos: en la práctica filtran y distorsionan; aquí solo bajan a2.",
        ],
        evolucion=("Cierra el nivel 7 condensando m43-m49 en una sola restricción "
                   "institucional. El nivel 10 lo dramatiza: la crisis cambiaria "
                   "(m74) es este reloj con expectativas (el ataque llega ANTES de "
                   "T*), y el sudden stop (m75) es la movilidad cambiando de signo. "
                   "El Perú, con flotación administrada (Mendoza, 1149), "
                   "se mira con datos en m110-m111."),
        fuentes=[Fuente(1052, "532", 533, "Un país no puede tener libre movimiento de capitales, un tipo de cambio fijo",
                        "la trinidad imposible"),
                 Fuente(182, "549", 570, "se deshará la expansión del crédito con un movimiento igual en las",
                        "querer una tasa menor que la mundial con cambio fijo cuesta reservas")],
        graficos=[FuenteGrafica("deriva", Fuente(1149, "8", 12, "The balance of payments equation is therefore given by",
                                       "la balanza de pagos con movilidad imperfecta"),
                                "(11)",
                                ejes="tiempo en abscisas; reservas en ordenadas",
                                como="La senda de las reservas que resulta de sumar (11) período a período con la paridad "
                                     "fija: cae si i < i* y crece si i > i*.",
                                busqueda=[182, 746, 200, 1149])],
    ),
    escenarios=[
        Escenario("trio_imposible", "fijo + cuenta abierta + tasa propia más baja (i=1 vs i*=3)",
                  {"fijo": 1.0, "movilidad": 30.0, "i": 1.0},
                  "con a2 = 30, las RIN caen 60 por período y la paridad muere en T* = 3.3: el trío "
                  "completo no es una opción — es una cuenta regresiva.",
                  cadena=["i < i* con E fijo y cuenta abierta", "arbitraje de m48",
                          "salida de capital sostenida", "el BC vende RIN para defender Ē",
                          "RIN → 0 en T* = RIN0/fuga", "colapso o ajuste (m74)"],
                  fuente=Fuente(182, "549", 570, "tener los tres: control monetario, del tipo de cambio y perfecta movilidad de capitales",
                                "las tres a la vez no se puede")),
        Escenario("controles_de_capital", "controles de capital: la misma tasa baja (i=1) con movilidad de 25 a 2.5",
                  {"movilidad": 2.5, "i": 1.0},
                  "el colapso se aleja de 4 a 40 períodos: los controles COMPRAN "
                  "tiempo para tener fijo + autonomía.",
                  cadena=["controles a la cuenta de capitales", "el arbitraje se estrangula",
                          "fuga ×0.1", "T* ×10", "fijo y autonomía conviven… mientras los controles aguanten"],
                  fuente=Fuente(1052, "532", 533, "Debe elegir uno de los lados de este triángulo y renunciar al vértice contrario",
                                "la opción 3: fijo y política propia con controles")),
        Escenario("flotar", "se suelta la paridad con la tasa baja (i=1)",
                  {"fijo": 0.0, "i": 1.0},
                  "RIN intactas con tasa propia y cuenta abierta: E absorbe el "
                  "diferencial (m49-flexible).",
                  cadena=["se abandona el fijo", "E flota y absorbe el arbitraje",
                          "las RIN dejan de sangrar", "la tasa queda libre para m38",
                          "autonomía + movilidad"],
                  fuente=Fuente(1052, "533", 534, "La primera opción es permitir el libre movimiento de capitales y tener una po",
                                "la opción 1: movilidad y política propia")),
        Escenario("renunciar_a_la_tasa", "la tasa propia se alinea con i*",
                  {"i": 3.0},
                  "fuga cero con fijo y cuenta abierta: la paridad es eterna… al "
                  "precio de importar la política monetaria del mundo.",
                  cadena=["i = i*", "no hay diferencial que arbitrar", "fuga = 0",
                          "el fijo se sostiene solo", "la política monetaria es la del ancla (m86 en fijo)"],
                  fuente=Fuente(182, "549", 570, "fijo, deberá renunciar al manejo de la cantidad de dinero",
                                "la opción 2: fijo y movilidad")),
    ],
    verificaciones=[
        Verificacion("el capital entra si i > i* y sale si i < i*", _v_signo),
        Verificacion("el reloj: RIN=0 exactamente en ⌈T*⌉", _v_reloj_exacto),
        Verificacion("flotar libera: RIN constantes", _v_flotar_libera),
        Verificacion("controles escalan T* linealmente (×10)", _v_controles_compran_tiempo),
        Verificacion("i = i* ⇒ fuga cero (paridad sostenible)", _v_renunciar_autonomia),
        Verificacion("el ritmo de salida es finito y su inverso es T*", _v_ritmo_finito),
    ],
    notas="La trinidad imposible: la incoherencia no se prohíbe — se financia, y por T* períodos exactos.",
)

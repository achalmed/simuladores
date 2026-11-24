"""simuladores/macro/modelos/nivel_08/m53_nk_basico.py — el nuevo keynesianismo básico: rigidez de Calvo (nivel 8).

La reconciliación: expectativas RACIONALES (m42) + rigideces NOMINALES.
Con la lotería de Calvo, cada período solo (1−θ) de las firmas puede
reajustar su precio; una fracción θ queda anclada:
  duración esperada del precio = 1/(1−θ)
  tras un shock monetario dM, el nivel de precios ajusta gradualmente
  p_t = (1 − θ^{t+1})·dM   ⇒   y_t = dM − p_t = θ^{t+1}·dM
El dinero mueve al producto EXACTAMENTE mientras queden precios viejos —
aunque todos sean racionales y conozcan el shock desde que ocurre.

Procedencia: Calvo (1983), Romer (2011, pp. 329-330) y Galí (2008, cap. 3),
en la biblioteca (véase Ficha.fuentes); calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _sendas(p, T=None):
    T = int(round(T if T is not None else p["T"]))
    t = np.arange(T + 1)
    pth = p["theta"] ** (t + 1)
    precios = (1 - pth) * p["dM"]
    producto = pth * p["dM"]
    return t, precios, producto


def _curvas(p):
    t, precios, producto = _sendas(p)
    return {"lineas": {"efecto real $y_t = \\theta^{t+1}dM$": (t, producto, config.AZUL2),
                       "ajuste de precios $p_t$": (t, precios, config.ROJO),
                       "shock $dM$ (neutralidad final)": (t, np.full(len(t), p["dM"]), config.GRIS)},
            "anotacion": (f"$\\theta = {p['theta']:.2f}$: duración esperada del precio "
                          f"$= 1/(1-\\theta) = {1 / (1 - p['theta']):.1f}$ períodos\n"
                          f"efecto real acumulado $= \\theta/(1-\\theta) \\cdot dM = "
                          f"{p['theta'] / (1 - p['theta']) * p['dM']:.1f}$\n"
                          "racionales + precios de Calvo ⇒ el dinero trabaja")}


def _resultados(p):
    t, precios, producto = _sendas(p, T=200)
    return {"efecto real de impacto (θ·dM)": p["theta"] * p["dM"],
            "duración esperada del precio 1/(1−θ)": 1 / (1 - p["theta"]),
            "efecto real acumulado θ/(1−θ)·dM": p["theta"] / (1 - p["theta"]) * p["dM"],
            "precios al final (= dM)": float(precios[-1]),
            "producto al final (= 0)": float(producto[-1])}


def _ecuaciones_calibradas(p):
    return [f"$p_t = (1-{p['theta']:.2f}^{{\\,t+1}})\\,{p['dM']:.0f}$",
            f"$y_t = {p['theta']:.2f}^{{\\,t+1}} \\times {p['dM']:.0f}$",
            f"$duración = 1/(1-{p['theta']:.2f}) = {1 / (1 - p['theta']):.1f}$"]


_P0 = {"theta": 0.7, "dM": 10.0, "T": 12.0}


def _v_flexible_neutral():
    _, precios, producto = _sendas(dict(_P0, theta=0.0))
    ok = abs(float(producto[0])) < 1e-12 and abs(float(precios[0]) - _P0["dM"]) < 1e-12
    return ok, ("con θ=0 (precios flexibles) TODO va a precios desde t=0: el mundo de "
                "m42 es el caso particular sin rigidez")


def _v_reparto_exacto():
    t, precios, producto = _sendas(_P0)
    return bool(np.all(np.abs(precios + producto - _P0["dM"]) < 1e-12)), \
        "en cada t, precios + producto = dM exacto: el shock se reparte, nunca se pierde"


def _v_duracion_calvo():
    """La duración y el área de la ficha contra la suma de la geométrica, y la senda contra la recursión de Calvo."""
    theta = _P0["theta"]
    t = np.arange(4000)
    dur = float(np.sum((t + 1) * (1 - theta) * theta ** t))
    r = _resultados(_P0)
    _, precios, producto = _sendas(_P0, T=4000)
    rec = np.empty(4001)
    previo = 0.0
    for k in range(4001):                             # θ no reajusta y deja su precio; 1−θ pone dM
        rec[k] = previo = theta * previo + (1 - theta) * _P0["dM"]
    ok = (abs(dur - r["duración esperada del precio 1/(1−θ)"]) < 1e-6 and np.max(np.abs(rec - precios)) < 1e-9
          and abs(producto.sum() - r["efecto real acumulado θ/(1−θ)·dM"]) < 1e-6)
    return bool(ok), (f"la vida media del precio (suma de la geométrica) = {dur:.2f} = 1/(1−θ); la senda es la recursión "
                      f"p = θ·p(−1) + (1−θ)·dM y su área real suma {producto.sum():.1f}")


def _v_neutralidad_final():
    _, precios, producto = _sendas(_P0, T=400)
    ok = abs(float(precios[-1]) - _P0["dM"]) < 1e-9 and abs(float(producto[-1])) < 1e-9
    return ok, ("al final, precios = dM y producto = 0: la neutralidad de m35 se respeta — "
                "la rigidez compra TRÁNSITO, no destino")


MODELO = Modelo(
    id="m53", nivel=8,
    nombre="Nuevo keynesiano básico (rigidez de Calvo)",
    xlabel="Período $t$", ylabel="Respuesta al shock $dM$",
    parametros=[
        Parametro("theta", _P0["theta"], 0.0, 0.9, 0.05, "Rigidez de Calvo θ", grupo="estructura",
                  definicion="probabilidad de NO poder reajustar el precio este período"),
        Parametro("dM", _P0["dM"], 2, 25, 1, "Shock monetario dM", grupo="experimento", unidad="%",
                  definicion="aumento permanente del dinero, en porcentaje"),
        Parametro("T", _P0["T"], 6, 30, 1, "Períodos simulados", grupo="experimento", unidad="períodos",
                  definicion="cuántos períodos se simulan"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta=("Si todos son racionales y conocen el alza del dinero desde que ocurre, ¿por qué el dinero "
                  "sigue moviendo al producto?"),
        variables=[("θ", "la rigidez — probabilidad de quedarse con el precio viejo"),
                   ("y_t", "el efecto real — vive mientras haya precios viejos"),
                   ("1/(1−θ)", "la duración esperada del precio — el reloj de Calvo")],
        derivacion=[
            "p^*_t = \\phi\\,m_t + (1-\\phi)\\,p_t, \\quad \\phi = 1 \\Rightarrow x_t = dM",
            "p_t = (1-\\theta)\\,x_t + \\theta\\,p_{t-1} \\quad (7.53)",
            "y_t = m_t - p_t = \\theta^{t+1}\\,dM",
        ],
        contexto=("m42 dejó a la política monetaria sin oficio: con racionalidad y precios flexibles, lo "
                  "anticipado no hace nada. La salida nueva keynesiana no tocó las expectativas — tocó los "
                  "PRECIOS: las firmas con poder de mercado (competencia monopolística) no los reajustan todas"
                  " a la vez. Calvo (1983) lo volvió tratable con su señal aleatoria: cada período una "
                  "fracción (1−θ) puede cambiar precios. Resultado: racionales + rigidez ⇒ el dinero mueve al "
                  "producto aunque TODOS entiendan la política."),
        autores=("Calvo (1983), comprobado en la biblioteca; el experimento y el nivel de precios, de Romer "
                 "(2011); la duración, de Galí (2008). Competencia monopolística: Dixit y Stiglitz; costos de "
                 "menú: Mankiw (menciones)."),
        supuestos=[
            "Lotería de Calvo: la CHANCE de reajustar es independiente de cuánto necesites hacerlo (irrealista y confesado: simplifica la agregación).",
            "Competencia monopolística de fondo: las firmas PUEDEN dejar precios viejos sin quebrar (tienen margen).",
            "Sin rigidez real: φ = 1 en p* = φm + (1 − φ)p; con φ < 1 quienes reajustan suben menos y el efecto dura más (p. 329 de Romer).",
        ],
        ecuaciones=[
            Ecuacion("p_t = (1-\\theta)\\,x_t + \\theta\\,p_{t-1}",
                     "el nivel de precios de Calvo",
                     "el precio medio de hoy junta los precios de quienes pudieron reajustar y los de "
                     "quienes conservan el suyo, que en promedio es el de ayer.",
                     fuente=Fuente(378, "330", 352, "the average price charged by the",
                                   "precio medio: los que reajustan y los que no"), numero="(7.53)",
                     relacion="literal",
                     notacion="α → 1 − θ: la obra llama α a la fracción que reajusta"),
            Ecuacion("y_t = \\theta^{\\,t+1}\\,dM",
                     "el efecto real con reloj",
                     "el dinero trabaja mientras queden precios sin reajustar: cada período sobrevive una "
                     "fracción θ del efecto.",
                     fuente=Fuente(378, "329", 351, "increase in m. Firms that can adjust their prices will want to raise them in",
                                   "el experimento: un alza única y permanente de m"), numero="s. n.",
                     relacion="algebra",
                     pasos="de p* = φm + (1 − φ)p (p. 329) con φ = 1, quien reajusta pone x = dM; (7.53) da p(t) "
                           "− dM = θ[p(t−1) − dM] y, desde p(−1) = 0, p(t) = (1 − θ^(t+1))dM; con la demanda m = "
                           "p + y (p. 318), y(t) = θ^(t+1)·dM"),
            Ecuacion("E[duración] = \\frac{1}{1-\\theta}",
                     "el reloj de Calvo",
                     "con θ=0.7, el precio típico vive unos 3.3 períodos: ESA es la ventana real de la "
                     "política monetaria.",
                     fuente=Fuente(483, "3 (cap. 3)", 56, "the average duration of a price is given by",
                                   "1/(1 − θ)"), numero="s. n.",
                     relacion="literal",
                     notacion="(1 − θ)^(−1), escrito como fracción"),
        ],
        intuicion=("La rigidez no niega la racionalidad: la firma que no puede tocar su precio responde con "
                   "CANTIDADES. Por eso el reparto precios/producto ya no es un supuesto (como la pendiente λ "
                   "de m21) sino un resultado del reloj θ. Y la neutralidad final queda intacta (verificada): "
                   "la rigidez compra tránsito, no destino — el largo plazo de m35 sobrevive dentro del "
                   "modelo."),
        equilibrio=("Convergencia geométrica exacta a la neutralidad (verificada); "
                    "el estado final es el de m35 y el tránsito es la nueva "
                    "economía: TODO el contenido de política vive en θ."),
        limitaciones=[
            ("La lotería es una ficción estadística: no depende de cuánto necesita la firma su reajuste, y θ "
             "se toma como fijo aunque podría cambiar con la inflación."),
            "Sin mirar adelante: con φ = 1 el precio deseado no depende de lo que hagan los demás; la NKPC (m55) conecta θ con κ y mira al FUTURO.",
            "Sin capital ni economía abierta: el esqueleto mínimo.",
        ],
        evolucion=("Este es el fundamento micro del nivel: m54 (IS con Euler) y m55 (NKPC, donde θ se vuelve "
                   "κ) son sus dos ecuaciones canónicas y m56 el sistema completo. Qué hace el BCRP con su "
                   "tasa, con datos, está en m100-m101."),
        fuentes=[Fuente(138, "383", 1, "We assume that the probability that the signal will be emitted in the next",
                        "la señal aleatoria que deja reajustar el precio"),
                 Fuente(483, "3 (cap. 3)", 56, "the average duration of a price is given by",
                        "la duración esperada del precio, 1/(1 − θ)")],
        graficos=[FuenteGrafica("deriva", Fuente(378, "330", 352, "the average price charged by the", "precio medio: los que reajustan y los que no"),
                                "(7.53)", ejes="tiempo en abscisas; desviación de producción y precios en ordenadas",
                                como="Precios y producto que salen de iterar (7.53) tras el alza única de m de la p. 329, con φ = 1 e y = m − p.",
                                busqueda=[378, 483, 1093, 1052])],
    ),
    escenarios=[
        Escenario("rigidez_tipica", "θ = 0.7 (precios que viven ~3.3 períodos) ante un shock dM = 15",
                  {"theta": 0.7, "dM": 15.0},
                  ("el shock rinde 10.5 de producto al impacto y un acumulado de 35: el 70% del golpe va "
                   "primero a cantidades y los precios lo absorben después."),
                  cadena=["dM llega", "solo 30% de firmas reajusta", "el resto vende más al precio viejo",
                          "y = θ·dM al impacto", "cada período reajustan más", "neutralidad al final"],
                  fuente=Fuente(1093, "190", 223, "para los efectos que produce el dinero en la producción",
                                "el efecto real se apaga mientras suben los precios")),
        Escenario("precios_flexibles", "θ = 0: el mundo de m42",
                  {"theta": 0.0},
                  "todo a precios desde el primer día — el clásico/RBC como caso "
                  "particular del NK con la rigidez apagada.",
                  cadena=["dM llega", "TODAS las firmas reajustan ya",
                          "p = dM al instante", "y = 0: neutralidad inmediata (m42)"],
                  fuente=Fuente(483, "4 (cap. 1)", 5, "predicts neutrality (or near neutrality) of monetary policy with respect to real variables",
                                "sin rigidez, neutralidad")),
        Escenario("rigidez_extrema", "θ = 0.9: contratos larguísimos",
                  {"theta": 0.9},
                  ("duración esperada de 10 períodos y efecto acumulado de 90 con dM = 10: cuanto más duran "
                   "los precios, más producto mueve el mismo dinero."),
                  cadena=["θ altísimo",
                          "casi nadie reajusta",
                          "el efecto real sobrevive períodos",
                          "acumulado θ/(1−θ) enorme",
                          "mismo dinero, más producto"],
                  fuente=Fuente(483, "3 (cap. 3)", 56, "the average duration of a price is given by",
                                "θ mayor, precios que duran más")),
    ],
    verificaciones=[
        Verificacion("θ=0 ⇒ neutralidad instantánea (m42 como caso)", _v_flexible_neutral),
        Verificacion("reparto exacto: precios + producto = dM en todo t", _v_reparto_exacto),
        Verificacion("duración esperada del precio = 1/(1−θ)", _v_duracion_calvo),
        Verificacion("neutralidad final intacta (la rigidez compra tránsito)", _v_neutralidad_final),
    ],
    notas="Racionales + Calvo ⇒ el dinero trabaja. El artículo de Calvo (1983) está citado en Ficha.fuentes.",
)

"""simuladores/micro/modelos/nivel_12/u45_descuento_hiperbolico.py — descuento hiperbólico, incoherencia temporal y compromiso (sección XII).

Politser, capítulo 3, y Varian, 30.3: elegir entre x1 tras T años o x2 > x1 tras T + Δ.
  hiperbólico   V = x/(1 + kT)          exponencial   V = x·exp(−K·T)          híbrido   V = x si T = 0;  β·x·exp(−K·T) si T > 0
  cambio de preferencia (hiperbólico)   T* = [x1(1 + kΔ) − x2]/[k(x2 − x1)]
  compromiso   una multa por tomar x1 de al menos x1 − x2/(1 + kΔ) hace que se cumpla el plan
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

LEJOS = 10.0                                              # el retraso más largo de la figura de la obra, en años


def _hip(p, x, T):
    return x / (1 + p["k"] * T)


def _hib(p, x, T):
    T = np.asarray(T, float)
    return np.where(T > 0, p["beta"] * x * np.exp(-p["K"] * T), x)


def _x1(p):
    return p["x1"] - p["multa"]


def _cambio(p):
    """Retraso desde el que se prefiere esperar (0 si se espera desde el principio)."""
    x1 = _x1(p)
    return max(0.0, (x1 * (1 + p["k"] * p["D"]) - p["x2"]) / (p["k"] * (p["x2"] - x1)))


def _espera(p, valor, T):
    return float(valor(p, p["x2"], T + p["D"]) >= valor(p, _x1(p), T) - 1e-9)


def _resultados(p):
    return {"hoy: valor del premio pronto": float(_x1(p)), "hoy: valor hiperbólico del premio que espera": _hip(p, p["x2"], p["D"]),
            "hoy: valor híbrido del premio que espera": float(_hib(p, p["x2"], p["D"])),
            "hiperbólico: ¿espera hoy? (1 sí)": _espera(p, _hip, 0.0), "hiperbólico: ¿planea esperar dentro de 10 años? (1 sí)": _espera(p, _hip, LEJOS),
            "híbrido: ¿espera hoy? (1 sí)": _espera(p, _hib, 0.0), "híbrido: ¿planea esperar dentro de 10 años? (1 sí)": _espera(p, _hib, LEJOS),
            "retraso en que cambia el hiperbólico": _cambio(p), "multa que hace cumplir el plan": max(0.0, p["x1"] - _hip(p, p["x2"], p["D"]))}


def _curvas(p):
    T = np.linspace(0, 12, 241)
    x1 = _x1(p)
    t = _cambio(p)
    res = {"lineas": {"hiperbólico, premio pronto": (T, _hip(p, x1, T), config.AZUL2), "hiperbólico, premio que espera": (T, _hip(p, p["x2"], T + p["D"]), config.ROJO),
                      "híbrido, premio pronto": (T, _hib(p, x1, T), config.GRIS), "híbrido, premio que espera": (T, _hib(p, p["x2"], T + p["D"]), config.VERDE)}}
    if 0 < t <= 12:
        res["equilibrio"] = (t, float(_hip(p, x1, t)))
        res["anotacion"] = f"hiperbólico: hoy no espera,\npero planea esperar si faltan más de {t:.2f} años"
    else:
        res["anotacion"] = "hiperbólico: espera hoy y siempre" if t == 0 else f"hiperbólico: no espera si faltan menos de {t:.1f} años"
    return res


def _ecuaciones_calibradas(p):
    return [f"$V = \\frac{{x}}{{1 + {p['k']:.2f}\\,T}}, \\qquad V = {p['beta']:.2f}\\,x\\,e^{{-{p['K']:.2f}\\,T}} \\;\\; (T > 0)$",
            f"$T = 0: \\quad {_x1(p):.0f} \\;\\; \\mathrm{{y}} \\;\\; \\frac{{{p['x2']:.0f}}}{{1 + {p['k']:.2f}\\cdot {p['D']:.0f}}} = {_hip(p, p['x2'], p['D']):.1f}$",
            f"$T^* = {_cambio(p):.2f}, \\quad \\mathrm{{multa}} \\geq {max(0.0, p['x1'] - _hip(p, p['x2'], p['D'])):.1f}$"]


_P0 = {"x1": 1000.0, "x2": 1100.0, "D": 1.0, "k": 0.2, "beta": 1.0, "K": 0.05, "multa": 0.0}   # la figura 3–5 y el 5 % de las inversiones


def _v_figura():
    """Las seis barras de la figura 3–5: 1 000 y 917 hoy; 500 y 500 a cinco años; 333 y 344 a diez."""
    v = [(float(_hip(_P0, 1000, T)), float(_hip(_P0, 1100, T + 1))) for T in (0, 5, 10)]
    ok = all(abs(a - b) < .5 for f, g in zip(v, ((1000, 916.7), (500, 500), (333.3, 343.75))) for a, b in zip(f, g))
    return ok and abs(_cambio(_P0) - 5) < 1e-9, f"{v[0][0]:.0f}/{v[0][1]:.0f}, {v[1][0]:.0f}/{v[1][1]:.0f}, {v[2][0]:.0f}/{v[2][1]:.0f}; se cruzan a los {_cambio(_P0):.0f} años"


def _v_cambio():
    """El retraso T* por barrido fino de las preferencias, en 100 casos."""
    rng, peor = np.random.default_rng(8), 0.0
    T = np.linspace(0, 60, 60001)
    for _ in range(100):
        p = dict(_P0, x1=rng.uniform(500, 1000), x2=rng.uniform(1050, 2000), D=rng.uniform(1, 5), k=rng.uniform(.05, 1))
        pref = _hip(p, p["x2"], T + p["D"]) >= _hip(p, p["x1"], T)
        t = float(T[np.argmax(pref)]) if pref.any() else 99.0
        if t < 59:
            peor = max(peor, abs(t - _cambio(p)))
    return peor < 1.1e-3, f"diferencia máxima con la fórmula {peor:.1e} (malla de 0,001)"


def _v_exponencial():
    """Con β = 1 el híbrido es exponencial y no cambia de idea: la preferencia es la misma a cualquier retraso."""
    ok = True
    for K in (0.02, 0.05, 0.09, 0.1, 0.2, 0.3):
        p = dict(_P0, K=K)
        e = {_espera(p, _hib, T) for T in np.linspace(0, 30, 61)}
        ok = ok and len(e) == 1 and e == {float(K <= np.log(1.1))}
    return ok, "espera siempre si K ≤ ln(1100/1000) = 0,0953 y nunca si K es mayor"


def _v_hibrido():
    """Con β < 1 el híbrido se rinde solo cuando el premio pronto es inmediato."""
    p = dict(_P0, beta=0.8)
    hoy, luego = _espera(p, _hib, 0.0), [_espera(p, _hib, T) for T in (0.01, 1.0, 5.0, 10.0)]
    umbral = 1000 / (1100 * np.exp(-0.05))
    cerca = [_espera(dict(_P0, beta=umbral + d), _hib, 0.0) for d in (-1e-6, 1e-6)]
    return hoy == 0 and set(luego) == {1.0} and cerca == [0.0, 1.0], f"hoy no espera y a cualquier otro plazo sí; cambia en β = {umbral:.4f}"


def _v_multa():
    """La multa que se anuncia basta y una algo menor no."""
    m = _resultados(_P0)["multa que hace cumplir el plan"]
    return _espera(dict(_P0, multa=m + 1e-6), _hip, 0.0) == 1 and _espera(dict(_P0, multa=m - 1e-3), _hip, 0.0) == 0, f"multa de {m:.2f} = 1000 − 1100/1,2"


MODELO = Modelo(
    id="u45", nivel=12, nombre="Descuento hiperbólico: planes que no se cumplen y compromiso",
    xlabel="Retraso ($T$, años)", ylabel="Valor presente",
    parametros=[
        Parametro("x1", _P0["x1"], 500, 1000, 25, "Premio pronto (x₁)", grupo="premios", unidad="$", definicion="premio que se recibe tras T años"),
        Parametro("x2", _P0["x2"], 1050, 2000, 25, "Premio que espera (x₂)", grupo="premios", unidad="$", definicion="premio mayor, que se recibe Δ años después que el otro"),
        Parametro("D", _P0["D"], 1, 5, 0.5, "Espera adicional (Δ)", grupo="premios", unidad="años", definicion="cuánto más hay que esperar por el premio mayor"),
        Parametro("k", _P0["k"], 0.05, 1, 0.05, "Descuento hiperbólico (k)", grupo="impaciencia", unidad="por año", definicion="grado de descuento del modelo hiperbólico"),
        Parametro("K", _P0["K"], 0, 0.3, 0.01, "Tasa de descuento (K)", grupo="impaciencia", unidad="por año", definicion="tasa constante del modelo exponencial y del híbrido"),
        Parametro("beta", _P0["beta"], 0.5, 1, 0.05, "Peso de lo que no es inmediato (β)", grupo="impaciencia", unidad="fracción",
                  definicion="en el híbrido, lo que pierde un premio por no ser inmediato; con 1 queda el exponencial"),
        Parametro("multa", _P0["multa"], 0, 300, 10, "Multa por no esperar", grupo="compromiso", unidad="$", definicion="costo que uno se impone por tomar el premio pronto"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué planeamos esperar y, cuando llega el momento, no esperamos?",
        contexto="La economía suponía que se descuenta el futuro a una tasa constante. Los experimentos muestran que las preferencias cambian con la distancia: Ainslie (1975) "
                 "lo describió con una hipérbola y Laibson (1997) con un peso extra para lo inmediato.",
        autores="Ainslie (1975); Laibson (1997); exposición de Politser y de Varian.",
        supuestos=["Dos premios seguros en dinero, y se toma uno.", "El valor de un premio es su cantidad multiplicada por un descuento que solo depende del retraso.",
                   "Hiperbólico: cae mucho al principio y poco después.", "Híbrido: todo lo que no es inmediato pierde una fracción fija además del descuento constante."],
        variables=[("V", "valor presente de cada premio — endógena"), ("T*", "retraso en que cambia la preferencia — endógena"),
                   ("x₁, x₂, Δ, k, K, β, multa", "premios, espera, impaciencia y compromiso — exógenos")],
        ecuaciones=[Ecuacion("V = \\frac{x}{1 + kT}", "descuento hiperbólico", "el primer año de espera cuesta mucho más que el décimo",
                             Fuente(613, "50", 65, "The constant k reflects the degree of discounting"), "s. n.", relacion="algebra",
                             pasos="x·A/(1 + kT) de la obra con A = 1, que es lo que hace que un premio inmediato valga x"),
                    Ecuacion("V = x\\,e^{-KT}", "descuento exponencial", "cada año de espera cuesta la misma proporción",
                             Fuente(613, "48", 63, "where x is the value of the good obtained immediately"), "s. n.", relacion="literal", notacion="exp(−KT) → e^{−KT}"),
                    Ecuacion("V = \\beta\\,x\\,e^{-KT} \\;\\; (T > 0), \\quad V = x \\;\\; (T = 0)", "modelo híbrido", "un descuento constante y, aparte, una preferencia por lo inmediato",
                             Fuente(613, "51", 66, "the importance of deferred rewards is lessened"), "s. n.", relacion="literal"),
                    Ecuacion("T^* = \\frac{x_1(1 + k\\Delta) - x_2}{k\\,(x_2 - x_1)}", "cambio de preferencia", "con menos retraso se toma el premio pronto; con más, se prefiere esperar",
                             Fuente(613, "50", 65, "Note that the person places a higher value on the immediate"), "s. n.", relacion="algebra",
                             pasos="se iguala x₁/(1 + kT) con x₂/(1 + k(T + Δ)) y se despeja T; con los datos de la figura da 5 años, donde las barras son iguales"),
                    Ecuacion("\\mathrm{multa} \\geq x_1 - \\frac{x_2}{1 + k\\Delta}", "compromiso", "encarecer la tentación hasta que deje de serlo",
                             Fuente(263, "599", 625, "tratar de buscar la manera de que no hacerlo"), "s. n.", relacion="algebra",
                             pasos="con la multa, el premio pronto vale x₁ − multa hoy; se exige que no supere x₂/(1 + kΔ), de la ecuación hiperbólica")],
        derivacion=["\\frac{x_1}{1 + kT} = \\frac{x_2}{1 + k(T + \\Delta)} \\;\\Rightarrow\\; x_1(1 + kT + k\\Delta) = x_2(1 + kT)",
                    "1 + kT = \\frac{k\\Delta\\, x_1}{x_2 - x_1} \\;\\Rightarrow\\; T^* = \\frac{x_1(1 + k\\Delta) - x_2}{k(x_2 - x_1)}",
                    "\\mathrm{exponencial:}\\; x_1 e^{-KT} = x_2 e^{-K(T+\\Delta)} \\;\\Longleftrightarrow\\; x_1 = x_2 e^{-K\\Delta} \\mathrm{,\\ sin\\ } T",
                    "x_1 - \\mathrm{multa} \\leq \\frac{x_2}{1 + k\\Delta} \\;\\Rightarrow\\; \\mathrm{se\\ espera\\ hoy}"],
        intuicion="De lejos, un año más o menos casi no se nota y gana el premio mayor; de cerca, el premio pronto brilla. Quien descuenta así hace planes sensatos y los "
                  "rompe. Como lo sabe, puede atarse las manos: hacer que romperlos le cueste.",
        equilibrio="La curva del premio que espera pasa por encima de la del premio pronto en T*: a la izquierda se toma x₁, a la derecha se planea esperar. Con descuento "
                   "exponencial las dos curvas no se cruzan nunca.",
        limitaciones=["El valor de un premio es su cantidad de dinero: la utilidad es lineal.",
                      "El modelo dice qué se elige, no si la persona sabe que cambiará de idea.",
                      "La multa se supone segura y creíble, y solo se compara con el valor de hoy.",
                      "Los premios y k = 0,2 son los de la figura de la obra y K = 0,05 es la tasa que cita para las inversiones; el K = 0,041 que imprime es un logaritmo decimal: con "
                      "el natural es 0,095."],
        evolucion="Con una sola tasa constante la elección entre hoy y mañana es la intertemporal de Fisher (u09). Otra desviación medida en experimentos, la de las pérdidas, "
                  "es la teoría prospectiva (u43).",
        fuentes=[Fuente(613, "50", 65, "Illustration of temporal inconsistency and the hyperbolic discounting", "el ejemplo y sus cifras"),
                 Fuente(613, "49", 64, "He prefers a shorter delay to a larger reward", "el cambio de preferencia"),
                 Fuente(263, "599", 625, "cuando llegue ese momento, querrá hacer algo distin", "la incoherencia temporal y el compromiso")],
        graficos=[FuenteGrafica("deriva", Fuente(613, "50", 65, "a choice between $1,000 now and $1,100 a year later", "las alturas de las barras"),
                                "Figure 3–5", "retraso en años en el horizontal y valor presente en el vertical, los de la figura",
                                "la figura dibuja barras solo en los retrasos 0, 5 y 10; aquí se traza la misma ecuación de su pie para todos los retrasos, y la del modelo híbrido de la hoja siguiente",
                                busqueda=[613, 263, 262, 378, 358, 637])],
    ),
    escenarios=[
        Escenario("hibrido", "lo que no es inmediato pierde el 20 % (β = 0,8)", {"beta": 0.8},
                  "En el modelo híbrido el premio pronto cae en cuanto deja de ser inmediato: hoy se toma, pero para cualquier otra fecha se planea esperar.",
                  cadena=["β < 1", "lo inmediato no se recorta y lo demás sí", "hoy gana el premio pronto", "a cualquier plazo gana el mayor", "cambio de preferencia"],
                  fuente=Fuente(613, "51", 66, "lower, the importance of deferred rewards is lessened")),
        Escenario("mas_impaciente", "el doble de descuento (k = 0,4)", {"k": 0.4},
                  "El primer año de espera cuesta más y las curvas se cruzan más tarde, a los 7,5 años: hace falta más distancia para planear esperar, y una multa mayor para cumplirlo.",
                  cadena=["↑k", "↓ valor hoy del premio que espera", "↑ T*", "↑ multa necesaria"],
                  fuente=Fuente(613, "52", 67, "earlier and more frequent preference reversals as outcomes are increasingly")),
        Escenario("compromiso", "una multa de 100 por no esperar", {"multa": 100.0},
                  "La multa supera los 83 que separan a los dos premios hoy: el plan de esperar se cumple a cualquier retraso.",
                  cadena=["multa ≥ 83,3", "el premio pronto vale menos", "T* = 0", "se espera hoy", "el plan se cumple"],
                  fuente=Fuente(263, "599", 625, "puede contratar a otras personas para imponerse unos costes a sí mismos")),
    ],
    verificaciones=[
        Verificacion("las barras de la figura 3–5", _v_figura),
        Verificacion("el cambio de preferencia por barrido", _v_cambio),
        Verificacion("el exponencial nunca cambia de idea", _v_exponencial),
        Verificacion("el híbrido se rinde solo ante lo inmediato", _v_hibrido),
        Verificacion("la multa que hace cumplir el plan", _v_multa),
    ],
)

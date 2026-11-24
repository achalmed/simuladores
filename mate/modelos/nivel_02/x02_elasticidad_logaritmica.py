"""simuladores/mate/modelos/nivel_02/x02_elasticidad_logaritmica.py — la elasticidad como derivada logarítmica (sección II).

¿Le conviene a un vendedor subir el precio? La derivada D'(p) depende de las unidades; la elasticidad, no:
  El_p D(p) = [p/D(p)]·D'(p) = d(ln D)/d(ln p)
La demanda lineal q = a − b·p (Varian, figura 15.4) tiene pendiente constante y elasticidad distinta en cada punto: 0 en la
abscisa, −1 en la mitad e infinita en la ordenada. La de potencia A·p^ε es la de elasticidad constante: una recta en
logaritmos. El ingreso R = p·D(p) sube con el precio solo si ε > −1:  R'(p) = D(p)·(1 + ε).
La curva verde de la figura es la de elasticidad constante −1 (p·q constante).
Reúne: elasticidad puntual y media (de arco), elasticidad constante, regla del ingreso.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _demanda(p, precio):
    return p["a"] - p["b"] * precio


def _elasticidad(p, precio):
    return -p["b"] * precio / _demanda(p, precio)


def _resultados(p):
    p0, q0 = p["p0"], _demanda(p, p["p0"])
    p1 = p0 * (1 + p["dp"] / 100)
    q1 = _demanda(p, p1)
    eps = _elasticidad(p, p0)
    return {"elasticidad en p₀": eps, "elasticidad media en el tramo": (p0 / q0) * (q1 - q0) / (p1 - p0),
            "elasticidad del punto medio": ((q1 - q0) / (q1 + q0)) / ((p1 - p0) / (p1 + p0)),
            "cantidad demandada": q0, "cambio de la cantidad (%)": 100 * (q1 / q0 - 1), "ingreso R": p0 * q0,
            "ingreso marginal del precio R'(p₀)": q0 * (1 + eps), "cambio del ingreso (%)": 100 * (p1 * q1 / (p0 * q0) - 1),
            "precio de elasticidad unitaria": p["a"] / (2 * p["b"])}


def _curvas(p):
    p0, q0, eps = p["p0"], _demanda(p, p["p0"]), _elasticidad(p, p["p0"])
    tope = p["a"] / p["b"]
    z, R = np.linspace(0, p["a"], 100), p0 * q0
    qr = np.linspace(R / tope, p["a"], 200)
    r = _resultados(p)
    return {"lineas": {"demanda $q = a - bp$": (z, (p["a"] - z) / p["b"], config.AZUL2),
                       "elasticidad $-1$: $pq$ constante": (qr, R / qr, config.VERDE)},
            "puntos": [(q0, p0, "$p_0$"), (p["a"] / 2, tope / 2, "$|\\varepsilon| = 1$")],
            "anotacion": (f"$\\varepsilon(p_0) = {eps:.2f}$\n"
                          f"$p$ sube {p['dp']:.0f} %: $q$ cambia {r['cambio de la cantidad (%)']:.1f} %\n"
                          f"el ingreso cambia {r['cambio del ingreso (%)']:.1f} %")}


def _ecuaciones_calibradas(p):
    q0, eps = _demanda(p, p["p0"]), _elasticidad(p, p["p0"])
    return [f"$D(p) = {p['a']:.0f} - {p['b']:.2f}\\,p, \\quad D({p['p0']:.1f}) = {q0:.1f}$",
            f"$\\varepsilon = \\frac{{{p['p0']:.1f}}}{{{q0:.1f}}}\\,(-{p['b']:.2f}) = {eps:.3f}$",
            f"$\\mathrm{{El}}_p R = 1 {eps:+.3f} = {1 + eps:.3f}, \\quad R'(p_0) = {q0:.1f}\\,(1 {eps:+.3f}) = {q0 * (1 + eps):.2f}$"]


_P0 = {"a": 80.0, "b": 2.0, "p0": 12.0, "dp": 10.0}


def _v_pendiente_log():
    """La pendiente de ln D contra ln p, calculada por diferencias, es −b·p/D en todo el rango."""
    peor = 0.0
    for q in (3.0, 12.0, 20.0, 30.0):
        h = 1e-5
        num = (np.log(_demanda(_P0, q * np.exp(h))) - np.log(_demanda(_P0, q * np.exp(-h)))) / (2 * h)
        peor = max(peor, abs(num - _elasticidad(_P0, q)))
    return peor < 1e-7, f"d ln D / d ln p = −b·p/D en cuatro precios (error máximo {peor:.1e})"


def _v_sydsaeter():
    """Ejemplo 7.7.2 de Sydsæter et al.: D = 8000·p^(−1,5); de 4 a 4,04 la cantidad cae 1,481 % (la elasticidad dice 1,5)."""
    D = lambda q: 8000 * q ** -1.5                                                          # noqa: E731
    cambio = 100 * (D(4.04) / D(4.0) - 1)
    return abs(D(4.0) - 1000) < 1e-9 and abs(cambio + 1.481) < 5e-4, f"D(4) = {D(4.0):.0f}; cambio exacto {cambio:.3f} %"


def _v_ingreso():
    """El ingreso es máximo, por búsqueda en malla, donde la elasticidad vale −1 (con tres demandas distintas)."""
    peor = 0.0
    for a, b in ((80.0, 2.0), (120.0, 1.0), (60.0, 1.5)):
        p = dict(_P0, a=a, b=b)
        q = np.linspace(0.01, a / b - 0.01, 400001)
        peor = max(peor, abs(_elasticidad(p, q[np.argmax(q * _demanda(p, q))]) + 1))
    return peor < 1e-3, f"elasticidad en el máximo del ingreso: −1 (desvío máximo {peor:.1e})"


def _v_unidades():
    """Medir el precio en centavos y la cantidad en cientos no cambia la elasticidad, aunque sí la derivada."""
    p = _P0
    e1 = _elasticidad(p, 12.0)
    D2 = lambda cent: _demanda(p, cent / 100) / 100                                          # noqa: E731
    h = 1e-3
    der = (D2(1200 + h) - D2(1200 - h)) / (2 * h)
    e2 = 1200 / D2(1200) * der
    return abs(e1 - e2) < 1e-7 and abs(der + p["b"]) > 1, f"ε = {e1:.6f} en ambas unidades; la derivada pasa de −2 a {der:.4f}"


def _v_tangente():
    """La demanda de potencia A·p^ε con la misma elasticidad toca a la lineal en p₀ y es igual a ella en pendiente."""
    eps, q0 = _elasticidad(_P0, 12.0), _demanda(_P0, 12.0)
    A = q0 * 12.0 ** (-eps)
    h = 1e-6
    der = (A * (12 + h) ** eps - A * (12 - h) ** eps) / (2 * h)
    return abs(A * 12.0 ** eps - q0) < 1e-9 and abs(der + _P0["b"]) < 1e-6, f"mismo valor y misma derivada: {der:.5f} = −b"


def _v_figura():
    """Figuras 15.4 y 15.6 de Varian: la recta cumple q = a − bp, la curva p·q = R, y en (a/2, a/2b) la elasticidad es −1."""
    d = _curvas(_P0)
    (q, pr, _c), (qr, rr, _c2) = d["lineas"].values()
    m = d["puntos"][1]
    e = max(float(np.max(np.abs(q - _demanda(_P0, pr)))), float(np.max(np.abs(qr * rr - 12.0 * _demanda(_P0, 12.0)))))
    return e < 1e-9 and abs(_elasticidad(_P0, m[1]) + 1) < 1e-12 and abs(_demanda(_P0, m[1]) - m[0]) < 1e-12, \
        f"desvío máximo de las dos líneas {e:.0e}; elasticidad en el punto medio {_elasticidad(_P0, m[1]):.1f}"


MODELO = Modelo(
    id="x02", nivel=2, nombre="La elasticidad: una derivada entre logaritmos",
    xlabel="Cantidad ($q$)", ylabel="Precio ($p$)",
    parametros=[
        Parametro("p0", _P0["p0"], 2, 24, 0.5, "Precio p₀", grupo="punto", unidad="S/",
                  definicion="precio en que se mide la elasticidad"),
        Parametro("dp", _P0["dp"], 1, 20, 1, "Subida del precio", grupo="punto", unidad="%",
                  definicion="variación porcentual con que se calcula la elasticidad media"),
        Parametro("a", _P0["a"], 60, 150, 5, "Demanda máxima a", grupo="demanda", unidad="unidades",
                  definicion="cantidad demandada cuando el precio es cero"),
        Parametro("b", _P0["b"], 0.5, 2, 0.1, "Sensibilidad b", grupo="demanda", unidad="unidades por S/",
                  definicion="unidades que deja de vender por cada sol más: la derivada, que depende de las unidades"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si sube el precio, ¿sube o baja lo que se recauda? ¿Y cómo se compara la respuesta de bienes que se "
                 "miden en kilos, en litros y en pasajes?",
        contexto="La derivada de la demanda no sirve para comparar bienes: cambia con solo pasar de kilos a toneladas. La "
                 "elasticidad compara variaciones porcentuales y no depende de las unidades.",
        autores="Concepto de manual: aquí, en la versión de Sydsæter et al. (derivada logarítmica) y de Varian (demanda lineal).",
        supuestos=["Demanda derivable y positiva en el precio estudiado.", "Los demás determinantes no cambian.",
                   "Demanda lineal en la figura; la curva verde tiene elasticidad −1 en todos sus puntos."],
        variables=[("ε", "elasticidad precio de la demanda — endógena"), ("p₀, dp", "precio y su variación"),
                   ("a, b", "demanda — exógenas")],
        ecuaciones=[Ecuacion(r"\frac{p}{D(p)}\,\frac{dD(p)}{dp}", "elasticidad",
                             "variación porcentual de la cantidad por cada 1 % de variación del precio",
                             Fuente(9818, "260", 279, "The elasticity of the demand function D(p) with respect to the price p is"), "(7.7.2)", relacion="literal"),
                    Ecuacion(r"\mathrm{El}_x\, y = \frac{x}{y}\,\frac{dy}{dx} = \frac{d(\ln y)}{d(\ln x)}", "derivada logarítmica",
                             "la pendiente que tendría la demanda con los dos ejes en logaritmos",
                             Fuente(9818, "262", 281, "elasticities are equal to such logarithmic derivatives"), "(7.7.8)", relacion="literal",
                             notacion="x → p; y → D"),
                    Ecuacion(r"q = a - b p, \quad \varepsilon = \frac{-b p}{a - b p}", "demanda lineal",
                             "la pendiente es constante y la elasticidad no: depende del precio",
                             Fuente(263, "284", 310, "Consideremos la curva de demanda lineal"), "s. n.", relacion="literal"),
                    Ecuacion(r"\mathrm{El}_P R(P) = 1 + \mathrm{El}_P D(P)", "elasticidad del ingreso",
                             "el ingreso sube con el precio si la elasticidad de la demanda es mayor que −1",
                             Fuente(9818, "261", 280, "the producer earns revenue R(P)"), "s. n.", relacion="literal",
                             notacion="P → p")],
        derivacion=[r"\frac{\Delta D}{D} \div \frac{\Delta p}{p} = \frac{p}{D}\,\frac{\Delta D}{\Delta p}",
                    r"\Delta p \to 0: \quad \varepsilon = \frac{p}{D}\,\frac{dD}{dp}",
                    r"D = a - b\,p: \quad \varepsilon = \frac{-b\,p}{a - b\,p}, \quad \varepsilon = -1 \Rightarrow p = \frac{a}{2b}",
                    r"\mathrm{El}_p R = \frac{p}{R} R' = 1 + \varepsilon \Rightarrow R' = D\,(1 + \varepsilon)"],
        intuicion="La curva verde junta los puntos con el mismo ingreso p·q que hoy. Subir el precio a lo largo de la demanda la "
                  "cruza hacia fuera (más ingreso) si la demanda es inelástica y hacia dentro si es elástica. La recta tiene "
                  "siempre la misma derivada, pero el cociente p/q cambia: por eso recorre todas las elasticidades.",
        equilibrio="El ingreso es máximo en la mitad de la demanda lineal, donde la curva de ingreso constante le es tangente: ε = −1.",
        limitaciones=["Calibración ilustrativa.", "La elasticidad es local: para una subida grande, la variación exacta no "
                      "es ε por el porcentaje.", "Recaudar más no es ganar más: falta el costo (x04)."],
        evolucion="El índice de Lerner de u17 (Cournot) depende de 1/|ε|; la demanda que hay detrás sale de la elección "
                  "óptima (u05). Con dos variables, la derivada ordinaria se sustituye por las parciales (x07).",
        graficos=[FuenteGrafica("reproduce", Fuente(263, "285", 311, "La elasticidad de una curva de demanda lineal"), "Figura 15.4",
                                ejes="cantidad en el horizontal y precio en el vertical, como en la obra",
                                como="la demanda lineal y el punto de elasticidad −1 en (a/2, a/2b); se añade el punto de hoy"),
                  FuenteGrafica("reproduce", Fuente(263, "290", 316, "el precio multiplicado por la cantidad es constante"),
                                "Figura 15.6", ejes="cantidad y precio",
                                como="la curva de elasticidad unitaria p·q = constante, por el punto de hoy")],
        fuentes=[Fuente(9818, "260", 279, "the elasticity of D w.r.t. p as the limit of the ratio",
                        "la elasticidad como límite, sin unidades"),
                 Fuente(9818, "262", 281, "elasticities are equal to such logarithmic derivatives",
                        "elasticidad = derivada logarítmica"),
                 Fuente(9818, "261", 280, "it is the only type of function which has constant elasticity",
                        "la potencia es la demanda de elasticidad constante")],
    ),
    escenarios=[
        Escenario("elastica", "el precio pasa de 12 a 24", {"p0": 24.0},
                  "La misma demanda es ahora elástica (ε = −1,5): subir el precio recauda menos.",
                  cadena=["↑p₀", "↓D", "↑|ε| = b·p/D", "|ε| > 1", "subir p reduce el ingreso"],
                  fuente=Fuente(9818, "262", 281, "and negative if the elasticity is less than")),
        Escenario("unitaria", "el precio se fija en a/2b = 20", {"p0": 20.0},
                  "La curva de ingreso constante es tangente a la demanda: una subida pequeña no cambia la recaudación, "
                  "una de 10 % la baja apenas 1 %.",
                  cadena=["p₀ = a/2b", "ε = −1", "R'(p₀) = 0", "el ingreso está en su máximo"],
                  fuente=Fuente(263, "284", 310, "¿Qué valor debe tener el precio para que la elasticidad")),
        Escenario("subida_pequena", "la subida es de 1 % y no de 10 %", {"dp": 1.0},
                  "La elasticidad puntual (−0,429) y la del punto medio (−0,432) casi coinciden: la puntual es el límite de la del tramo.",
                  cadena=["↓Δp", "punto medio → puntual", "cambio de D = ε·1 %"],
                  fuente=Fuente(9818, "260", 279, "the elasticity of D w.r.t. p as the limit of the ratio")),
        Escenario("inelastica", "el precio baja a 4", {"p0": 4.0},
                  "Cerca de la abscisa la elasticidad se acerca a cero: subir el precio 10 % casi no reduce la cantidad y el "
                  "ingreso sube cerca de 9 %.",
                  cadena=["↓p₀", "↑D", "↓|ε| = b·p/D", "la cantidad casi no cae", "↑ ingreso"],
                  fuente=Fuente(263, "285", 311, "cero en la abscisa en el origen")),
    ],
    verificaciones=[
        Verificacion("pendiente en logaritmos = −b·p/D", _v_pendiente_log),
        Verificacion("Sydsæter et al., ejemplo 7.7.2: −1,481 % frente a −1,5 %", _v_sydsaeter),
        Verificacion("el ingreso es máximo con elasticidad −1 (malla)", _v_ingreso),
        Verificacion("la elasticidad no depende de las unidades", _v_unidades),
        Verificacion("la demanda de potencia es la tangente en logaritmos", _v_tangente),
        Verificacion("la figura: demanda, punto medio y curva de ingreso constante", _v_figura),
    ],
)

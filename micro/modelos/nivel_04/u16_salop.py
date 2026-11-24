"""simuladores/micro/modelos/nivel_04/u16_salop.py — competencia monopolística en la ciudad circular de Salop (sección IV).

Problema 14.6 de Nicholson (y su solucionario) y Freixas y Rochet, 3.3.1: n empresas a distancias iguales sobre un círculo de
longitud 1, D consumidores repartidos por igual que compran una unidad y pagan t por unidad de distancia; costo F + c·q.
  demanda de una empresa  q = D·[(p* − p)/t + 1/n]        equilibrio  p* = c + t/n
  beneficio               π = t·D/n² − F                   libre entrada  n_e = √(tD/F)
  costo social            n·F + t·D/(4n)                   óptimo  n° = ½·√(tD/F): la mitad
Se dibuja como la figura 12.1 de Pindyck y Rubinfeld: demanda, ingreso marginal, costo marginal y costo medio de una empresa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _n(p):
    return int(round(p["n"]))


def _precio(p):
    return p["c"] + p["t"] / _n(p)


def _beneficio(p):
    return p["t"] * p["D"] / _n(p) ** 2 - p["F"]


def _entrada(p):
    return float(np.sqrt(p["t"] * p["D"] / p["F"]))


def _costo_social(p, n):
    return n * p["F"] + p["t"] * p["D"] / (4 * n)


def _resultados(p):
    n, ne = _n(p), _entrada(p)
    return {"precio p*": _precio(p), "ventas de cada empresa": p["D"] / n, "margen p* − c": p["t"] / n,
            "costo medio de cada empresa": p["c"] + p["F"] * n / p["D"], "beneficio de cada empresa": _beneficio(p),
            "empresas con libre entrada": ne, "empresas que minimizan el costo social": ne / 2,
            "costo social con n empresas": _costo_social(p, n), "costo social de más frente al óptimo": _costo_social(p, n) - _costo_social(p, ne / 2)}


def _curvas(p):
    n, t, D, pe = _n(p), p["t"], p["D"], _precio(p)
    q = np.linspace(0, 2 * D / n, 200)
    qc = np.linspace(D / n / 40, 2 * D / n, 300)
    cme = p["c"] + p["F"] / qc
    ok = cme <= pe + 1.2 * t / n
    im = p["c"] + 2 * t / n - 2 * t * q / D
    b = _beneficio(p)
    que = "con beneficio: entrarán empresas" if b > 1e-9 else ("sin beneficio: nadie entra ni sale" if b > -1e-9 else "con pérdida: saldrán empresas")
    return {"lineas": {"demanda D": (q, pe + t / n - t * q / D, config.AZUL2),
                       "ingreso marginal IM": (q[im >= p["c"] - 0.6 * t / n], im[im >= p["c"] - 0.6 * t / n], config.ROJO),
                       "costo marginal CM": (q, np.full_like(q, p["c"]), config.GRIS),
                       "costo medio CMe": (qc[ok], cme[ok], config.VERDE)},
            "equilibrio": (D / n, pe),
            "anotacion": f"{n} empresas; {que}\nlibre entrada: {_entrada(p):.1f};  óptimo: {_entrada(p) / 2:.1f}"}


def _ecuaciones_calibradas(p):
    n = _n(p)
    return [f"$p^* = {p['c']:.2f} + \\frac{{{p['t']:.2f}}}{{{n}}} = {_precio(p):.3f}$",
            f"$\\pi = \\frac{{{p['t']:.2f}\\cdot {p['D']:.0f}}}{{{n}^2}} - {p['F']:.2f} = {_beneficio(p):.2f}$",
            f"$n_e = \\sqrt{{\\frac{{{p['t']:.2f}\\cdot {p['D']:.0f}}}{{{p['F']:.2f}}}}} = {_entrada(p):.2f}, \\quad n^o = {_entrada(p) / 2:.2f}$"]


# Ejercicio 12 del capítulo 11 de Church y Ware: 200 consumidores, F = 4, costo marginal 1, transporte 2; n = 5 es su óptimo social.
_P0 = {"n": 5.0, "t": 2.0, "D": 200.0, "F": 4.0, "c": 1.0}


def _ventas(p, precio, M=200000):
    """Ventas de la empresa 0 si cobra `precio` y las demás p*: cada consumidor va a donde le sale más barato, distancia incluida."""
    n, x = _n(p), (np.arange(M) + 0.5) / M
    total = np.array([(precio if j == 0 else _precio(p)) + p["t"] * np.minimum(abs(x - j / n), 1 - abs(x - j / n)) for j in range(n)])
    return p["D"] * np.mean(np.argmin(total, axis=0) == 0)


def _v_demanda():
    peor = 0.0
    for n in (3, 5, 8):
        p = dict(_P0, n=float(n))
        for d in (-0.6, -0.2, 0.3, 0.9):
            pr = _precio(p) + d * p["t"] / n
            peor = max(peor, abs(_ventas(p, pr) - p["D"] * ((_precio(p) - pr) / p["t"] + 1 / n)))
    return peor < 0.01, f"demanda contra 200 000 consumidores que eligen el destino más barato: error máximo {peor:.1e}"


def _v_nash():
    """Nadie gana con otro precio, tampoco con uno tan bajo que se quede con los clientes de las vecinas."""
    peor = -9.0
    for n in (3, 5, 10):
        p = dict(_P0, n=float(n))
        for pr in np.linspace(p["c"], _precio(p) + p["t"] / n, 41):
            peor = max(peor, (pr - p["c"]) * _ventas(p, pr, 20000) - p["F"] - _beneficio(p))
    return peor < 1e-6, f"ganancia máxima de desviarse: {peor:.1e}"


def _v_church():
    """Con los datos del ejercicio de Church y Ware: 10 empresas con libre entrada, 5 en el óptimo y precio de 1,2 con 10."""
    r, e = _resultados(_P0), _resultados(dict(_P0, n=10.0))
    ok = abs(r["empresas con libre entrada"] - 10) < 1e-12 and abs(r["empresas que minimizan el costo social"] - 5) < 1e-12 and \
        abs(e["precio p*"] - 1.2) < 1e-12 and abs(e["beneficio de cada empresa"]) < 1e-12
    return ok, "n_e = √(2·200/4) = 10; n° = 5; con 10 empresas p* = 1,2 y beneficio cero"


def _v_optimo():
    """El costo social se suma consumidor por consumidor y se minimiza probando cada número entero de empresas."""
    x = (np.arange(60000) + 0.5) / 60000
    mejor, ok = [], True
    for F in (1.0, 4.0):
        costo = [n * F + 2.0 * 200 * np.mean(np.min([np.minimum(abs(x - j / n), 1 - abs(x - j / n)) for j in range(n)], axis=0)) for n in range(1, 22)]
        mejor.append(int(np.argmin(costo)) + 1)
        ok = ok and abs(costo[6] - _costo_social(dict(_P0, F=F), 7)) < 1e-3
    return ok and mejor == [10, 5], f"mínimo del costo social con F = 1 y F = 4: {mejor} empresas; con libre entrada, 20 y 10"


def _v_tangencia():
    """Con libre entrada la demanda toca al costo medio en un solo punto: es la tangencia de la competencia monopolística."""
    p = dict(_P0, n=10.0)
    q = np.linspace(1, 40, 39001)
    d = p["c"] + p["F"] / q - (_precio(p) + p["t"] / 10 - p["t"] * q / p["D"])
    k = int(np.argmin(d))
    return abs(d[k]) < 1e-9 and abs(q[k] - 20) < 2e-3, f"distancia mínima entre costo medio y demanda: {d[k]:.1e}, en q = {q[k]:.2f} = D/n"


MODELO = Modelo(
    id="u16", nivel=4, nombre="Competencia monopolística: la ciudad circular de Salop",
    xlabel="Cantidad de una empresa ($q$)", ylabel="Precio y costo por unidad",
    parametros=[
        Parametro("n", _P0["n"], 3, 25, 1, "Número de empresas n", grupo="mercado", unidad="empresas",
                  definicion="empresas (o marcas) repartidas a distancias iguales sobre el círculo"),
        Parametro("t", _P0["t"], 0.5, 6, 0.5, "Costo de transporte t", grupo="consumidores", unidad="$ por unidad de distancia",
                  definicion="lo que le cuesta a un consumidor alejarse una unidad de la variedad que prefiere"),
        Parametro("D", _P0["D"], 50, 400, 10, "Consumidores D", grupo="consumidores", unidad="personas",
                  definicion="consumidores repartidos por igual sobre el círculo; cada uno compra una unidad"),
        Parametro("F", _P0["F"], 1, 16, 0.5, "Costo fijo F", grupo="costos", unidad="$",
                  definicion="lo que cuesta abrir una empresa, produzca lo que produzca"),
        Parametro("c", _P0["c"], 0, 3, 0.1, "Costo marginal c", grupo="costos", unidad="$ por unidad",
                  definicion="costo de producir una unidad más"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si cada empresa es la única que vende su variedad, ¿cuántas entran, cuánto cobran y son más o menos de las convenientes?",
        contexto="Chamberlin (1933) describió mercados donde cada marca tiene su clientela pero cualquiera puede abrir otra. Salop (1979) puso "
                 "esa idea sobre un círculo: los productos se distinguen por lo lejos que quedan de lo que cada consumidor prefiere.",
        autores="Chamberlin (1933); Salop (1979).",
        supuestos=["Consumidores repartidos por igual sobre un círculo de longitud 1; cada uno compra una unidad a quien le sale más barato.",
                   "El costo de alejarse es proporcional a la distancia.",
                   "Empresas iguales, a distancias iguales, que eligen el precio a la vez.",
                   "Todos compran: el precio máximo que aceptan es alto."],
        variables=[("p*, q, π", "precio, ventas y beneficio de cada empresa — endógenos"), ("n_e, n°", "empresas con libre entrada y en el óptimo — endógenas"),
                   ("n, t, D, F, c", "empresas presentes, transporte, consumidores y costos — exógenos")],
        ecuaciones=[Ecuacion("p + t\\,x = p^* + t\\left(\\frac{1}{n} - x\\right)", "el consumidor indiferente",
                             "a la distancia x de la empresa le da igual comprarle a ella o a la vecina",
                             Fuente(794, "437", 455, "cio que fija su vecina más próxima"), "s. n.", relacion="literal"),
                    Ecuacion("q = D\\left(\\frac{p^* - p}{t} + \\frac{1}{n}\\right)", "demanda de una empresa",
                             "vende a los dos lados hasta el consumidor indiferente: tiene pendiente negativa porque su variedad es única",
                             Fuente(1588, "75", 85, "any one firm’s sales are 2"), "s. n.", relacion="algebra",
                             pasos="2x = (p* − p)/t + 1/n con un consumidor en total; con D consumidores repartidos por igual se multiplica por D, como el volumen D_i de Freixas y Rochet"),
                    Ecuacion("p^* = c + \\frac{t}{n}", "precio de equilibrio", "costo marginal más un margen que crece con la distancia entre empresas",
                             Fuente(1588, "76", 86, "Each firm charges marginal cost plus a distance-related charge"), "s. n.", relacion="literal"),
                    Ecuacion("\\pi = \\frac{t\\,D}{n^2} - F", "beneficio de cada empresa", "margen por ventas, menos el costo fijo",
                             Fuente(1722, "84", 109, "which gives the same proﬁt to all the banks"), "s. n.", relacion="algebra",
                             pasos="el beneficio t·D/n² de la obra menos el costo de instalación F, que es la diferencia que la entrada lleva a cero"),
                    Ecuacion("n_e = \\sqrt{\\frac{t\\,D}{F}}", "empresas con libre entrada", "entran hasta que el beneficio solo paga el costo fijo",
                             Fuente(1722, "84", 109, "will be obtained when this proﬁt is equal to the setup cost"), "(3.24)", relacion="literal"),
                    Ecuacion("n^o = \\frac{1}{2}\\sqrt{\\frac{t\\,D}{F}}", "empresas en el óptimo", "minimizan costos fijos más costos de transporte: la mitad de las que entran",
                             Fuente(1722, "82", 107, "minimizing the sum of setup costs and transportation costs"), "(3.21)", relacion="literal", notacion="n* → n°")],
        derivacion=["x = \\frac{p^* - p}{2t} + \\frac{1}{2n}, \\qquad q = 2\\,x\\,D",
                    "\\frac{\\partial}{\\partial p}\\,(p - c)\\left(\\frac{p^* - p}{t} + \\frac{1}{n}\\right) = 0 \\;\\Rightarrow\\; p = \\frac{p^* + c + t/n}{2}",
                    "p = p^* \\;\\Rightarrow\\; p^* = c + \\frac{t}{n}, \\qquad \\pi = \\frac{t}{n}\\cdot\\frac{D}{n} - F",
                    "\\pi = 0 \\;\\Rightarrow\\; n_e = \\sqrt{\\frac{t\\,D}{F}}",
                    "\\frac{d}{dn}\\left(n\\,F + \\frac{t\\,D}{4n}\\right) = 0 \\;\\Rightarrow\\; n^o = \\frac{n_e}{2}"],
        intuicion="Cada empresa es un pequeño monopolio para los que tiene cerca, y por eso cobra más que el costo marginal. La que entra gana sobre todo "
                  "clientes que ya compraban a otra: cuenta esa ganancia como suya aunque para el conjunto no lo sea, y entran demasiadas.",
        equilibrio="Con n dada, el precio es el que iguala ingreso marginal y costo marginal. Con libre entrada la demanda de cada empresa queda tangente a su "
                   "costo medio: hay poder de mercado sin beneficio.",
        limitaciones=["El exceso de empresas depende del modelo: otros con productos diferenciados dan demasiado pocas.",
                      "Las empresas se reubican sin costo cuando entra otra.",
                      "Se trata n como un número cualquiera; en la realidad es entero.",
                      "La demanda es recta solo mientras la empresa no le quita a la vecina todos sus clientes.",
                      "Los datos de la base son los del ejercicio de Church y Ware; no son de un mercado real."],
        evolucion="Con producto homogéneo la competencia en precios lleva al costo marginal (u18); sin entrada y con una sola empresa es el monopolio (u14); "
                  "en cantidades, Cournot (u17).",
        fuentes=[Fuente(794, "437", 455, "S. Salop ofrece un modelo instructivo sobre la diferenciación de productos", "el modelo"),
                 Fuente(1722, "84", 109, "shows that free competition leads to too many banks", "el exceso de entrada"),
                 Fuente(1772, "418", 451, "Circle Model (Salop 1979) Consider firms locating on a circle", "los valores de la base"),
                 Fuente(727, "510", 546, "es exactamente tangente a la curva de coste medio", "la tangencia de largo plazo")],
        graficos=[FuenteGrafica("reproduce", Fuente(727, "510", 546, "Una empresa monopolísticamente competitiva a corto y largo plazo", "corto plazo con la n que haya; largo plazo con la de libre entrada"),
                                "FIGURA 12.1", "cantidad en el horizontal y dinero por unidad en el vertical",
                                "demanda, ingreso marginal, costo marginal y costo medio de una empresa; aquí la demanda es la recta de Salop y el costo marginal es constante")],
    ),
    escenarios=[
        Escenario("libre_entrada", "entran empresas hasta agotar el beneficio (n = 10)", {"n": 10.0},
                  "La demanda de cada empresa se desplaza hacia abajo hasta quedar tangente al costo medio: el precio baja de 1,4 a 1,2 y el beneficio se anula. "
                  "Hay el doble de empresas que en el óptimo.",
                  cadena=["beneficio > 0", "entran empresas", "↓ clientes de cada una", "↓ margen t/n", "demanda tangente al costo medio", "beneficio = 0"],
                  fuente=Fuente(727, "510", 546, "estos beneficios provocan la entrada de otras empresas")),
        Escenario("mas_distancia", "alejarse cuesta el doble (t = 4)", {"t": 4.0},
                  "Cada empresa queda más protegida de sus vecinas: con las mismas cinco, el margen se duplica y caben más con libre entrada.",
                  cadena=["↑t", "cambiar de empresa cuesta más", "demanda más inclinada", "↑ margen t/n", "↑ beneficio", "↑n_e"],
                  fuente=Fuente(1588, "76", 86, "c + t/n. Intuitively, each firm charges marginal cost plus a distance-related charge.")),
        Escenario("costo_fijo_bajo", "abrir una empresa cuesta 1 en vez de 4", {"F": 1.0},
                  "Con un costo fijo menor conviene más variedad —el óptimo pasa de 5 a 10— y la libre entrada va otra vez al doble, 20.",
                  cadena=["↓F", "↓ costo medio", "↑ beneficio con n dada", "↑n_e y ↑n° en la misma proporción", "sigue sobrando la mitad"],
                  fuente=Fuente(1772, "418", 451, "What is the role of F in determining the optimum number")),
    ],
    verificaciones=[
        Verificacion("la demanda contra consumidores que eligen", _v_demanda),
        Verificacion("equilibrio de Nash en precios (malla)", _v_nash),
        Verificacion("los datos de Church y Ware: 10 y 5 empresas", _v_church),
        Verificacion("el óptimo social, por búsqueda", _v_optimo),
        Verificacion("libre entrada: tangencia con el costo medio", _v_tangencia),
    ],
)

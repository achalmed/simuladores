"""simuladores/micro/modelos/nivel_09/u33_bienes_publicos.py — bienes públicos: condición de Samuelson y polizón (sección IX).

Ejemplo 20.3 de Nicholson: n personas iguales con ingreso I y utilidad U = x^α·y^(1−α); x (los cuadros de la habitación) lo
disfrutan todos, y lo consume cada una. TMS = [α/(1−α)]·y/x.
  eficiente (Samuelson)        Σ TMS = px/py   →  x* = α·n·I/px
  aportes voluntarios (Nash)   TMS = px/py     →  x_N = α·n·I/{px·[(1−α)·n + α]}
Con n = 2, α = 1/3, I = 300, px = 100 y py = 0,20: x* = 2 y x_N = 1,2. Con n = 1 las dos coinciden.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _n(p):
    return int(round(p["n"]))


def _eficiente(p):
    return p["alfa"] * _n(p) * p["I"] / p["px"]


def _nash(p):
    return _eficiente(p) / ((1 - p["alfa"]) * _n(p) + p["alfa"])


def _y(p, x):
    """Consumo privado de cada uno si el costo de x se reparte por igual."""
    return (p["I"] - p["px"] * x / _n(p)) / p["py"]


def _tms(p, x, y):
    return p["alfa"] / (1 - p["alfa"]) * y / x


def _util(p, x, y):
    return x ** p["alfa"] * y ** (1 - p["alfa"])


def _resultados(p):
    xn, xe, n = _nash(p), _eficiente(p), _n(p)
    return {"bien público con aportes voluntarios": xn, "bien público eficiente": xe, "parte de lo eficiente que se logra (%)": 100 * xn / xe,
            "aporte voluntario de cada uno (dinero)": p["px"] * xn / n, "aporte que haría falta de cada uno (dinero)": p["px"] * xe / n,
            "suma de las TMS con aportes voluntarios": n * _tms(p, xn, _y(p, xn)), "razón de precios px/py": p["px"] / p["py"],
            "utilidad de cada uno con aportes voluntarios": _util(p, xn, _y(p, xn)), "utilidad de cada uno en lo eficiente": _util(p, xe, _y(p, xe))}


def _curvas(p):
    n, xn, xe, r = _n(p), _nash(p), _eficiente(p), p["px"] / p["py"]
    fin = min(1.6 * xe, 0.98 * n * p["I"] / p["px"])
    x = np.linspace(0.25 * xn, max(fin, 1.2 * xe), 400)
    x = x[x < n * p["I"] / p["px"]]
    t = _tms(p, x, _y(p, x))
    suma = np.where(n * t <= 5 * r, n * t, np.nan)
    uno = np.where(t <= 5 * r, t, np.nan)
    lineas = {"RMS de cada persona": (x, uno, config.AZUL2)}
    if n > 1:
        lineas["suma de las RMS"] = (x, suma, config.ROJO)
    lineas["costo marginal $p_x/p_y$"] = (np.array([x[0], x[-1]]), np.array([r, r]), config.VERDE)
    return {"lineas": lineas, "puntos": [(xn, r, "aportes voluntarios")] if n > 1 else [], "equilibrio": (xe, r),
            "anotacion": f"eficiente: {xe:.2f};  voluntario: {xn:.2f} ({100 * xn / xe:.0f} %)\npersonas: {n}"}


def _ecuaciones_calibradas(p):
    n, a = _n(p), p["alfa"]
    return [f"$TMS_i = {a / (1 - a):.3f}\\,\\frac{{y_i}}{{x}}$",
            f"${n}\\, TMS = \\frac{{{p['px']:.0f}}}{{{p['py']:.2f}}} = {p['px'] / p['py']:.0f} \\;\\Rightarrow\\; x^* = {_eficiente(p):.3f}$",
            f"$TMS = {p['px'] / p['py']:.0f} \\;\\Rightarrow\\; x_N = {_nash(p):.3f}$"]


_P0 = {"n": 2.0, "alfa": 1 / 3, "I": 300.0, "px": 100.0, "py": 0.2}


def _v_ejemplo():
    """El ejemplo 20.3: eficiente x = 2 con utilidad 126; sola, x = 1; si solo una compra, 100 y 131; y con reparto 75-25, 104 y 146."""
    u = lambda x, y: _util(_P0, x, y)
    cifras = [u(2, 1000), u(1, 1000), u(1, 1500), u(2, 750), u(2, 1250)]
    ok = abs(_eficiente(_P0) - 2) < 1e-12 and abs(_nash(dict(_P0, n=1.0)) - 1) < 1e-12 and [round(c) for c in cifras] == [126, 100, 131, 104, 146]
    return ok, "utilidades " + ", ".join(f"{c:.1f}" for c in cifras) + " (126, 100, 131, 104 y 146 en la obra)"


def _v_nash():
    """Nadie gana cambiando su aporte: búsqueda en malla para n = 2, 5 y 12."""
    peor = 0.0
    for n in (2, 5, 12):
        p = dict(_P0, n=float(n))
        g = _nash(p) / n
        otros = (n - 1) * g
        m = np.linspace(0, p["I"] / p["px"], 60001)[:-1]
        peor = max(peor, _util(p, otros + m, (p["I"] - p["px"] * m) / p["py"]).max() - _util(p, otros + g, (p["I"] - p["px"] * g) / p["py"]))
    return peor < 1e-9, f"ganancia máxima de aportar otra cantidad: {peor:.1e}"


def _v_eficiente():
    """x* maximiza la utilidad común con reparto igual (malla), y ninguna otra asignación con Σ TMS distinta la mejora para todos."""
    peor = 0.0
    for n in (1, 2, 7, 20):
        p = dict(_P0, n=float(n))
        x = np.linspace(0.01, n * p["I"] / p["px"], 200001)[:-1]
        peor = max(peor, abs(x[_util(p, x, _y(p, x)).argmax()] - _eficiente(p)) / _eficiente(p))
    return peor < 1e-4, f"óptimo por malla frente a x* = αnI/px: error relativo {peor:.1e}"


def _v_samuelson():
    """Σ TMS = px/py en lo eficiente; con aportes voluntarios la suma es n veces la razón de precios."""
    r = _resultados(_P0)
    en = 2 * _tms(_P0, 2.0, 1000.0)
    return abs(en - 500) < 1e-9 and abs(r["suma de las TMS con aportes voluntarios"] - 1000) < 1e-9, f"en x = 2, Σ TMS = {en:.0f}; en x = 1,2, {r['suma de las TMS con aportes voluntarios']:.0f}"


def _v_muchos():
    """Con más personas lo voluntario es una parte cada vez menor de lo eficiente."""
    partes = [_nash(dict(_P0, n=float(n))) / _eficiente(dict(_P0, n=float(n))) for n in range(1, 21)]
    return abs(partes[0] - 1) < 1e-12 and np.all(np.diff(partes) < 0), f"parte lograda: {partes[0]:.0%} con 1, {partes[1]:.0%} con 2, {partes[-1]:.0%} con 20"


MODELO = Modelo(
    id="u33", nivel=9, nombre="Bienes públicos: condición de Samuelson y problema del polizón",
    xlabel="Cantidad del bien público, $G$ (cuadros)", ylabel="Relación marginal de sustitución",
    parametros=[
        Parametro("n", _P0["n"], 1, 20, 1, "Número de personas (n)", grupo="personas", unidad="personas",
                  definicion="cuántos disfrutan del mismo bien público y pueden aportar"),
        Parametro("alfa", _P0["alfa"], 0.1, 0.7, 0.05, "Gusto por el bien público (α)", grupo="personas", unidad="fracción",
                  definicion="fracción del ingreso que una persona sola gastaría en el bien público"),
        Parametro("I", _P0["I"], 100, 600, 10, "Ingreso de cada persona", grupo="personas", unidad="$",
                  definicion="lo que cada una tiene para gastar"),
        Parametro("px", _P0["px"], 20, 300, 10, "Precio del bien público", grupo="precios", unidad="$ por cuadro",
                  definicion="lo que cuesta una unidad del bien público"),
        Parametro("py", _P0["py"], 0.1, 1.0, 0.05, "Precio del bien privado", grupo="precios", unidad="$ por barra",
                  definicion="lo que cuesta una unidad del bien privado"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si un bien lo disfrutan todos aunque lo pague uno solo, ¿cuánto se compra por voluntad de cada cual y cuánto convendría?",
        contexto="Samuelson (1954) dio la condición para la cantidad eficiente de un bien que todos consumen a la vez: se suman las disposiciones "
                 "a pagar. Como cada uno se beneficia de lo que pagan los demás, tiende a dejar que paguen ellos.",
        autores="Samuelson (1954); Lindahl (1919); el ejemplo es de Nicholson.",
        supuestos=["Todos consumen la misma cantidad del bien público y nadie queda excluido.",
                   "Personas iguales, con utilidad Cobb-Douglas.",
                   "En la provisión voluntaria cada uno toma como dado lo que aportan los demás.",
                   "El bien público se puede comprar en cualquier cantidad."],
        variables=[("x, y_i", "bien público y consumo privado — endógenos"), ("n, I, α", "personas, ingreso y gusto — exógenos"),
                   ("p_x, p_y", "precios — exógenos")],
        ecuaciones=[Ecuacion("U_i = x^{\\alpha}\\, y_i^{1-\\alpha}", "utilidad",
                             "x es de todos; y_i, de cada uno",
                             Fuente(794, "599", 617, "derivan utilidad de la cantidad de cuadros que cuelgan de los muros de su habitación"), "(20.43)", relacion="algebra",
                             pasos="la obra la trae con cifras, x^{1/3}·y_i^{2/3}; se escriben α y 1 − α en el lugar de 1/3 y 2/3"),
                    Ecuacion("TMS_i = \\frac{\\alpha}{1-\\alpha}\\, \\frac{y_i}{x}", "relación marginal de sustitución",
                             "cuántas unidades del bien privado daría cada uno por una más del público",
                             Fuente(794, "600", 618, "y 20.45, así como con muchas otras posibles, es ineficiente si se calcula"), "(20.46)", relacion="algebra",
                             pasos="el cociente de utilidades marginales de x^α y^{1−α}; con α = 1/3 es y/(2x), la (20.46)"),
                    Ecuacion("\\sum_i TMS_i = \\frac{p_x}{p_y}", "condición de Samuelson",
                             "todos juntos valoran la última unidad en lo que cuesta",
                             Fuente(794, "600", 618, "se debe fijar la suma de la TMS de cada persona en igualdad"), "(20.48)", relacion="algebra",
                             pasos="la (20.48) es TMS₁ + TMS₂ = p_x/p_y, con dos personas; con n se suman las n"),
                    Ecuacion("x^* = \\frac{\\alpha\\, n\\, I}{p_x}", "cantidad eficiente",
                             "crece con el número de personas",
                             Fuente(794, "600", 618, "que podemos sustituir en la restricción presupuestaria combinada"), "(20.50)", relacion="algebra",
                             pasos="la (20.48) con n personas da Σy = [(1−α)/α](p_x/p_y)x; se sustituye en la restricción combinada p_yΣy + p_x x = nI (la 20.50 con 2 personas) y se despeja x"),
                    Ecuacion("TMS_i = \\frac{p_x}{p_y}", "aportes voluntarios",
                             "cada uno mira solo su propio beneficio",
                             Fuente(794, "598", 616, "La condición de primer orden para obtener un máximo es"), "(20.42)", relacion="literal",
                             notacion="1/f' → p_x/p_y, el costo de una unidad del bien público en unidades del privado"),
                    Ecuacion("x_N = \\frac{\\alpha\\, n\\, I}{p_x\\,[(1-\\alpha)\\,n + \\alpha]}", "cantidad con aportes voluntarios",
                             "apenas crece con el número de personas",
                             Fuente(794, "598", 616, "La condición de primer orden para obtener un máximo es"), "(20.42)", relacion="algebra",
                             pasos="de (20.42), y_i = [(1−α)/α](p_x/p_y)x para los n; se suma y se sustituye en la restricción combinada")],
        derivacion=["\\mathrm{eficiente:}\\; n\\,\\frac{\\alpha}{1-\\alpha}\\,\\frac{y}{x} = \\frac{p_x}{p_y}, \\quad n\\,p_y\\,y + p_x\\,x = n\\,I",
                    "\\Rightarrow\\; x^* = \\frac{\\alpha\\,n\\,I}{p_x}",
                    "\\mathrm{voluntario:}\\; \\frac{\\alpha}{1-\\alpha}\\,\\frac{y}{x} = \\frac{p_x}{p_y}, \\quad n\\,p_y\\,y + p_x\\,x = n\\,I",
                    "\\Rightarrow\\; x_N = \\frac{\\alpha\\,n\\,I}{p_x\\,[(1-\\alpha)\\,n + \\alpha]}",
                    "\\frac{x_N}{x^*} = \\frac{1}{(1-\\alpha)\\,n + \\alpha}"],
        intuicion="Al comprar una unidad del bien público, cada uno paga todo su costo y recibe solo su parte del beneficio; lo que ganan los demás "
                  "no entra en su cuenta. Cuantos más son, más pesa lo que no se cuenta, y más se confía en que paguen otros.",
        equilibrio="Donde la suma de las relaciones de sustitución corta al costo está lo eficiente; donde lo corta la de una sola persona, lo "
                   "que se logra con aportes voluntarios.",
        limitaciones=["La curva de cada persona está trazada con el costo repartido por igual; con otro reparto la cantidad eficiente de este ejemplo no cambia.",
                      "Personas iguales: con gustos distintos puede haber quien no aporte nada.",
                      "No hay repetición, normas ni impuestos que sostengan los aportes.",
                      "Las cifras de la base son las del ejemplo de la obra; no son datos."],
        evolucion="Es una externalidad positiva (u32). Cuando el bien de todos se agota con el uso, es un recurso común (u34).",
        fuentes=[Fuente(794, "601", 619, "Si suponemos que los compañeros de habitación se divi", "el ejemplo 20.3, resuelto"),
                 Fuente(263, "736", 762, "La suma de las relaciones marginales de sustitución debe", "suma vertical y cantidad eficiente")],
        graficos=[FuenteGrafica("reproduce", Fuente(263, "736", 762, "La suma de las relaciones marginales de sustitución debe", "la suma vertical"),
                                "Figura 36.1", "cantidad del bien público G en el horizontal y RMS en el vertical",
                                "la RMS de cada persona (la misma, porque son iguales), su suma vertical y el costo marginal; el cruce con la suma es G*")],
    ),
    escenarios=[
        Escenario("solo", "vive sola una persona", {"n": 1.0},
                  "Sin nadie con quien compartir no hay polizón: gasta un tercio de su ingreso en cuadros, compra uno, y es lo eficiente.",
                  cadena=["n = 1", "todo el beneficio es suyo", "TMS = razón de precios", "x = 1, lo eficiente"],
                  fuente=Fuente(794, "600", 618, "anteriores de la Cobb-Douglas, sabemos que si cada persona viviera sola, ella gastaría un")),
        Escenario("muchos", "viven juntas veinte personas", {"n": 20.0},
                  "Lo eficiente sube a 20 cuadros, pero de forma voluntaria se compran menos de 1,5: cada una aporta casi nada y espera que paguen las demás.",
                  cadena=["↑n", "el bien beneficia a más", "cada una ve solo su parte", "↓ aporte de cada una", "se logra el 7 % de lo eficiente"],
                  fuente=Fuente(794, "599", 617, "a los demás. Habiendo muchos consumidores, este beneficio directo puede ser, de hecho, muy")),
    ],
    verificaciones=[
        Verificacion("las cifras del ejemplo 20.3 de Nicholson", _v_ejemplo),
        Verificacion("equilibrio de Nash por malla (n = 2, 5, 12)", _v_nash),
        Verificacion("la cantidad eficiente por malla", _v_eficiente),
        Verificacion("condición de Samuelson", _v_samuelson),
        Verificacion("más personas, más polizón", _v_muchos),
    ],
)

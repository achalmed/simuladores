"""simuladores/micro/modelos/nivel_03/u10_produccion_rendimientos.py — producción a corto plazo y rendimientos (sección III).

  q = f(k, l) = A·k²·l² − B·k³·l³      (ejemplo 7.1 de Nicholson: A = 600, B = 1, k = 10)
A corto plazo k es fijo:  PMg = 2A·k²·l − 3B·k³·l²,   PMe = A·k²·l − B·k³·l²
  PMe máximo en l = A/(2Bk), donde PMg = PMe;   PT máximo en l = 2A/(3Bk), donde PMg = 0
A largo plazo varían los dos: la elasticidad de escala (4A − 6B·kl)/(A − B·kl) cae con el tamaño. Reúne producto total,
medio y marginal, rendimientos marginales decrecientes y rendimientos a escala.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _pt(p, l, k=None):
    """Producto total en miles de unidades."""
    k = p["k"] if k is None else k
    return (p["A"] * k ** 2 * l ** 2 - p["B"] * k ** 3 * l ** 3) / 1000


def _pmg(p, l):
    return (2 * p["A"] * p["k"] ** 2 * l - 3 * p["B"] * p["k"] ** 3 * l ** 2) / 1000


def _pme(p, l):
    return (p["A"] * p["k"] ** 2 * l - p["B"] * p["k"] ** 3 * l ** 2) / 1000


def _escala(p):
    z = p["k"] * p["l"]
    return (4 * p["A"] - 6 * p["B"] * z) / (p["A"] - p["B"] * z)


def _resultados(p):
    l = p["l"]
    return {"producto total (miles)": _pt(p, l), "producto medio (miles)": _pme(p, l),
            "producto marginal (miles)": _pmg(p, l), "elasticidad-producto del trabajo": _pmg(p, l) / _pme(p, l),
            "elasticidad de escala": _escala(p), "trabajo con PMg máximo": p["A"] / (3 * p["B"] * p["k"]),
            "trabajo con PMe máximo": p["A"] / (2 * p["B"] * p["k"]),
            "trabajo con PT máximo": 2 * p["A"] / (3 * p["B"] * p["k"])}


def _tramo(p):
    e = _pmg(p, p["l"]) / _pme(p, p["l"])
    if abs(e - 1) <= 1e-9:
        return "PMe máximo"
    return "PMe creciente" if e > 1 else ("PMe decreciente, PMg positivo" if e >= 0 else "PMg negativo")


def _curvas(p):
    l = np.linspace(0, max(0.7 * p["A"] / (p["B"] * p["k"]), 1.02 * p["l"]), 200)
    lm = p["A"] / (2 * p["B"] * p["k"])
    return {"lineas": {"producto marginal": (l, _pmg(p, l), config.ROJO), "producto medio": (l, _pme(p, l), config.AZUL2)},
            "puntos": [(p["l"], _pme(p, p["l"]), "empleo vigente"), (lm, _pme(p, lm), "PMe máximo")],
            "anotacion": (f"{_tramo(p)}\nPMe $= {_pme(p, p['l']):.0f}$,  PMg $= {_pmg(p, p['l']):.0f}$ (miles)\n"
                          f"elasticidad de escala: {_escala(p):.2f}")}


def _ecuaciones_calibradas(p):
    a, b = p["A"] * p["k"] ** 2 / 1000, p["B"] * p["k"] ** 3 / 1000
    return [f"$q = {a:.1f}\\,l^2 - {b:.3f}\\,l^3 \\quad (\\mathrm{{miles}},\\ k = {p['k']:.1f})$",
            f"$PMg = {2 * a:.1f}\\,l - {3 * b:.3f}\\,l^2$", f"$PMe = {a:.1f}\\,l - {b:.3f}\\,l^2$",
            f"$e_{{q,t}} = {_escala(p):.2f} \\quad (k\\,l = {p['k'] * p['l']:.0f})$"]


_P0 = {"l": 22.0, "k": 10.0, "A": 600.0, "B": 1.0}


def _v_nicholson():
    """Ejemplo 7.1: PMe máximo en l = 30 (900 mil), PT máximo en l = 40 (32 millones)."""
    r = _resultados(dict(_P0, l=30.0))
    ok = (abs(r["trabajo con PMe máximo"] - 30) < 1e-12 and abs(r["trabajo con PT máximo"] - 40) < 1e-12
          and np.allclose([_pme(_P0, 30), _pmg(_P0, 30), _pt(_P0, 30), _pt(_P0, 40), _pt(_P0, 50), _pme(_P0, 40)],
                          [900, 900, 27000, 32000, 25000, 800]))
    return ok, "l = 30: PMe = PMg = 900 mil; l = 40: 32 millones; l = 50: 25 millones, como en el libro"


def _v_maximos():
    """Los empleos de PMg, PMe y PT máximos, por búsqueda en malla con parámetros al azar."""
    rng, peor = np.random.default_rng(3), 0.0
    for _ in range(40):
        p = dict(_P0, k=rng.uniform(5, 12), A=rng.uniform(560, 800), B=rng.uniform(.7, 1))
        l = np.linspace(0, p["A"] / (p["B"] * p["k"]), 200001)
        r = _resultados(p)
        for f, n in ((_pmg, "PMg"), (_pme, "PMe"), (_pt, "PT")):
            peor = max(peor, abs(l[int(np.argmax(f(p, l)))] - r[f"trabajo con {n} máximo"]))
    return peor < 1e-3, f"distancia máxima {peor:.1e} trabajadores"


def _v_relacion():
    """PMe sube donde PMg > PMe y baja donde PMg < PMe, y PMg es la pendiente de PT (derivadas numéricas)."""
    l, h = np.linspace(1, 50, 400), 1e-4
    dpme = (_pme(_P0, l + h) - _pme(_P0, l - h)) / (2 * h)
    dpt = (_pt(_P0, l + h) - _pt(_P0, l - h)) / (2 * h)
    ok = np.all(np.sign(np.round(dpme, 6)) == np.sign(np.round(_pmg(_P0, l) - _pme(_P0, l), 6)))
    return bool(ok) and np.max(np.abs(dpt - _pmg(_P0, l))) < 1e-5, f"400 empleos; |dPT/dl − PMg| ≤ {np.max(np.abs(dpt - _pmg(_P0, l))):.1e}"


def _v_escala():
    """Elasticidad de escala: derivada numérica de f(tk, tl) y suma de elasticidades de los factores (Euler)."""
    peor, h = 0.0, 1e-5
    for l in (5.0, 20.0, 36.0, 44.0):
        p = dict(_P0, l=l)
        e = _escala(p)
        f = lambda k, n: _pt(p, n, k)
        num = (f(10 * (1 + h), l * (1 + h)) - f(10 * (1 - h), l * (1 - h))) / (2 * h) / f(10, l)
        suma = ((f(10 * (1 + h), l) - f(10 * (1 - h), l)) + (f(10, l * (1 + h)) - f(10, l * (1 - h)))) / (2 * h) / f(10, l)
        peor = max(peor, abs(num - e), abs(suma - e))
    unidad = _escala(dict(_P0, l=36.0))
    return peor < 1e-7 and abs(unidad - 1) < 1e-12, f"error {peor:.1e}; rendimientos constantes justo en k·l = 360 (e = {unidad:.2f})"


def _v_lineas():
    """Lo dibujado son las parábolas (7.8) y (7.12) del ejemplo, en miles, y se cortan en el punto del PMe máximo."""
    c = _curvas(_P0)
    l, g, _c = c["lineas"]["producto marginal"]
    _l, m, _c = c["lineas"]["producto medio"]
    e = max(np.max(np.abs(120 * l - 3 * l ** 2 - g)), np.max(np.abs(60 * l - l ** 2 - m)))
    k = int(np.argmin(np.abs(g - m)[5:])) + 5
    return e < 1e-9 and abs(l[k] - c["puntos"][1][0]) < 0.3, f"error {e:.1e}; se cortan en l = {l[k]:.1f}"


MODELO = Modelo(
    id="u10", nivel=3, nombre="Producción a corto plazo: producto total, medio y marginal, y rendimientos a escala",
    xlabel="Trabajo ($l$)", ylabel="Miles de unidades por trabajador",
    parametros=[
        Parametro("l", _P0["l"], 2, 45, 1, "Trabajo l", grupo="factores", unidad="trabajadores",
                  definicion="factor variable: los trabajadores que se emplean"),
        Parametro("k", _P0["k"], 5, 12, 0.5, "Capital k", grupo="factores", unidad="máquinas",
                  definicion="factor fijo a corto plazo: las máquinas de la planta"),
        Parametro("A", _P0["A"], 560, 800, 10, "Productividad A", grupo="tecnología",
                  definicion="empuje de los factores cuando trabajan juntos: rendimientos crecientes al principio"),
        Parametro("B", _P0["B"], 0.7, 1.0, 0.05, "Congestión B", grupo="tecnología",
                  definicion="cuánto estorban los trabajadores de más: hace caer el producto marginal"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Con las mismas máquinas, ¿cuánto añade cada trabajador, y cuándo empieza a estorbar? ¿Y si crece todo a la vez?",
        contexto="Según Nicholson, el primero en proponer la productividad marginal decreciente fue Malthus, en el siglo XIX, que temía que "
                 "el crecimiento de la población redujera la productividad del trabajo. Pindyck y Rubinfeld añaden que no contó con las "
                 "mejoras de la tecnología.",
        autores="Malthus, según Nicholson y Pindyck y Rubinfeld; ejemplo 7.1 de Nicholson.",
        supuestos=["A corto plazo el capital no cambia; el trabajo sí.",
                   "Trabajo homogéneo y tecnología dada.",
                   "La función es la del ejemplo 7.1 de Nicholson, con rendimientos crecientes al principio.",
                   "La empresa no desperdicia: produce lo máximo posible."],
        variables=[("q, PMe, PMg", "productos total, medio y marginal — endógenas"),
                   ("l, k", "trabajo y capital — decisiones"), ("A, B", "tecnología — exógenas")],
        ecuaciones=[
            Ecuacion("q = 600\\,k^2 l^2 - k^3 l^3", "función de producción",
                     "el primer término empuja y el segundo congestiona",
                     Fuente(794, "185", 203, "Suponga que podemos representar la función de producción de matamoscas"), "(7.6)", relacion="literal",
                     notacion="600 → A y el 1 que multiplica a k³l³ → B, para poder moverlos"),
            Ecuacion("PP_l = \\frac{q}{l} = \\frac{f(k, l)}{l}", "producto medio del trabajo",
                     "lo que produce cada uno en promedio",
                     Fuente(794, "185", 203, "El producto promedio del trabajo (PPl )se define como"), "(7.5)", relacion="literal",
                     notacion="PP → PMe"),
            Ecuacion("\\frac{\\partial q}{\\partial l} = 120\\,000\\,l - 3000\\,l^2", "producto marginal con k = 10",
                     "lo que añade el último trabajador",
                     Fuente(794, "185", 203, "La función de productividad marginal está determinada por"), "(7.8)", relacion="literal",
                     notacion="PMg_l → PMg"),
            Ecuacion("\\frac{\\partial PP_l}{\\partial l} = \\frac{l \\cdot PMg_l - q}{l^2}", "relación entre los dos",
                     "en el máximo del medio, l·PMg = q: medio y marginal se igualan",
                     Fuente(794, "186", 204, "Este resultado es bastante general"), "s. n.", relacion="literal"),
            Ecuacion("e_{q,t} = \\frac{\\partial f(tk, tl)}{\\partial t} \\cdot \\frac{t}{f(tk, tl)}", "elasticidad de escala",
                     "con t = 1: cuánto crece el producto, en porcentaje, si todos los factores crecen 1 %",
                     Fuente(794, "191", 209, "Una medida local de los rendimientos a escala sería la elasticidad de la escala"), "s. n.", relacion="literal")],
        derivacion=["PMg = 2A\\,k^2 l - 3B\\,k^3 l^2",
                    "PMe = A\\,k^2 l - B\\,k^3 l^2",
                    "\\frac{\\partial PMe}{\\partial l} = 0 \\quad\\Rightarrow\\quad l = \\frac{A}{2Bk}, \\quad PMg = PMe = \\frac{A^2 k}{4B}",
                    "PMg = 0 \\quad\\Rightarrow\\quad l = \\frac{2A}{3Bk}",
                    "e = \\frac{4A - 6B\\,kl}{A - B\\,kl}"],
        intuicion="Los primeros trabajadores se reparten las tareas y cada uno añade más que el anterior. Cuando las máquinas ya "
                  "están ocupadas, el siguiente añade menos: la causa no es que sea peor, sino que hay menos capital para cada "
                  "uno. Si creciera también el capital, la cuenta sería otra: eso miden los rendimientos a escala.",
        equilibrio="No hay equilibrio: la función dice lo posible. Después del PT máximo sobran trabajadores: con menos se produce más.",
        limitaciones=["Los tres máximos dependen de la forma funcional; con una Cobb-Douglas de exponentes menores que 1 el medio y el marginal solo caen.",
                      "No hay tiempo: la rotación y el aprendizaje quedan fuera.",
                      "El gráfico es el panel (b) de la figura: el producto total va en los resultados. Calibración del ejemplo."],
        evolucion="u11 elige la combinación más barata de factores y u12 traduce estos rendimientos a curvas de costos; el salario "
                  "que iguala el producto marginal está en la sección XI.",
        fuentes=[Fuente(794, "185", 203, "se divide q entre l, al tiempo que se mantiene k", "el ejemplo 7.1 y la definición de PMe"),
                 Fuente(794, "186", 204, "máximo, la productividad promedio y la productividad marginal del trabajo son iguales",
                        "PMe máximo en l = 30, donde se cruzan"),
                 Fuente(727, "226", 262, "La ley de los rendimientos marginales decrecientes se aplica normalmente al corto plazo",
                        "rendimientos marginales decrecientes con un factor fijo"),
                 Fuente(794, "191", 209, "Una medida local de los rendimientos a escala sería la elasticidad de la escala",
                        "definición de la elasticidad de escala")],
        graficos=[FuenteGrafica("reproduce", Fuente(727, "223", 259, "El producto medio y el marginal de (b) pueden obtenerse"), "FIGURA 6.1",
                                ejes="trabajo en el horizontal y producción por trabajador en el vertical (panel b)",
                                como="producto medio y marginal y el punto E, donde el medio es máximo")],
    ),
    escenarios=[
        Escenario("maximo_medio", "30 trabajadores: el producto medio máximo", {"l": 30.0},
                  "Producto medio y marginal son iguales, 900 mil: hasta aquí el medio subía y desde aquí baja.",
                  cadena=["↑l hasta 30", "PMg cae hasta PMe", "PMe deja de subir", "se cruzan en 900 mil"],
                  fuente=Fuente(794, "186", 204, "ocurre cuando l = 30. Para este valor del factor trabajo")),
        Escenario("demasiados", "44 trabajadores, más de los 40 que dan el máximo", {"l": 44.0},
                  "El último resta producción: con menos gente se produciría más.",
                  cadena=["↑l por encima de 40", "máquinas repletas", "PMg < 0", "↓ producto total"],
                  fuente=Fuente(794, "185", 203, "Un factor de trabajo por encima de 40 unidades por periodo reduce")),
        Escenario("pocos", "solo 10 trabajadores", {"l": 10.0},
                  "El marginal supera al medio: cada trabajador nuevo eleva la producción media.",
                  cadena=["↓l", "PMg > PMe", "cada contratado sube el promedio", "PMe creciente"],
                  fuente=Fuente(727, "224", 260, "Cuando el producto marginal es mayor que el producto medio, el producto medio es creciente")),
        Escenario("mejor_tecnologia", "la productividad A sube de 600 a 700", {"A": 700.0},
                  "Con los mismos factores se produce más: la curva de producción se desplaza en sentido ascendente.",
                  cadena=["↑A", "más producto con los mismos factores", "↑PMe y ↑PMg", "los máximos llegan más tarde"],
                  fuente=Fuente(727, "227", 263, "tecnología pueden permitir que esta se desplace en sentido ascendente")),
    ],
    verificaciones=[
        Verificacion("cifras del ejemplo 7.1 de Nicholson", _v_nicholson),
        Verificacion("empleos de los tres máximos (malla)", _v_maximos),
        Verificacion("relación entre PMe, PMg y PT", _v_relacion),
        Verificacion("elasticidad de escala: numérica y por Euler", _v_escala),
        Verificacion("las curvas dibujadas son las ecuaciones (7.8) y (7.12)", _v_lineas),
    ],
)

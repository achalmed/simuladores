"""simuladores/micro/modelos/nivel_11/u39_oferta_trabajo.py — oferta, demanda y equilibrio en el mercado de trabajo (sección XI).

Nicholson, capítulo 16. Cada trabajador reparte su tiempo (1) entre trabajo l y ocio h con utilidad CES, U = c^δ/δ + h^δ/δ, y
tiene un ingreso extra laboral n:  l(w, n) = (w^{1−κ} − n)/(w + w^{1−κ}),  κ = δ/(δ−1)   (δ = 0: l = 0,5 − n/2w).
Mercado: oferta, la suma de cien trabajadores iguales; demanda lD = C − d·w. Prestación obligatoria que cuesta t y que el
trabajador valora en k:  oferta(w + k) = C − d·(w + t).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_TRABAJADORES = 100


def _l(p, w):
    """Oferta de un trabajador al salario real w (0 si no le compensa trabajar)."""
    w = np.asarray(w, float)
    k = p["delta"] / (p["delta"] - 1)
    a = np.where(w > 0, np.maximum(w, 1e-12) ** (1 - k), 0.0)
    return np.where(w > 0, np.maximum(0.0, (a - p["n"]) / (np.maximum(w, 1e-12) + a)), 0.0)


def _oferta(p, w):
    return _TRABAJADORES * _l(p, np.asarray(w, float) + p["k"])


def _demanda(p, w):
    return p["C"] - p["d"] * (np.asarray(w, float) + p["t"])


def _equilibrio(p):
    """(salario que cobra el trabajador, empleo): primer cruce desde abajo; si nadie trabaja, empleo cero."""
    tope = p["C"] / p["d"] - p["t"]
    w = np.linspace(1e-6 - p["k"], tope, 2001)
    z = _demanda(p, w) - _oferta(p, w)
    i = int(np.argmax(z <= 0))
    if z[i] > 0 or i == 0 or float(_oferta(p, tope)) <= 0:
        return float(tope), 0.0
    a, b = w[i - 1], w[i]
    for _ in range(60):
        m = (a + b) / 2
        a, b = (m, b) if float(_demanda(p, m) - _oferta(p, m)) > 0 else (a, m)
    return float((a + b) / 2), float(_demanda(p, (a + b) / 2))


def _efectos(p, w, h=0.1):
    """(efecto total, sustitución, ingreso) de subir el salario en h sobre las horas de un trabajador (Slutsky con utilidad constante)."""
    l0, l1 = float(_l(p, w)), float(_l(p, w + h))
    U = lambda l, w, n: _util(p, w * l + n, 1 - l)
    u0 = U(l0, w, p["n"])
    a, b = p["n"] - h * 1.5, p["n"] + h * 1.5
    for _ in range(80):
        m = (a + b) / 2
        if U(float(_l(dict(p, n=m), w + h)), w + h, m) < u0:
            a = m
        else:
            b = m
    lc = float(_l(dict(p, n=(a + b) / 2), w + h))
    return l1 - l0, lc - l0, l1 - lc


def _util(p, c, h):
    d = p["delta"]
    return np.log(c) + np.log(h) if abs(d) < 1e-9 else c ** d / d + h ** d / d


def _resultados(p):
    w, l = _equilibrio(p)
    libre = dict(p, t=0.0, k=0.0)
    w0, l0 = _equilibrio(libre)
    tot, sus, ing = _efectos(libre, w0) if l0 > 0 else (0.0, 0.0, 0.0)
    return {"salario real": w, "empleo (jornadas)": l, "horas de cada trabajador (parte del tiempo)": l / _TRABAJADORES,
            "costo del trabajo para la empresa": w + p["t"], "salario más lo que vale la prestación": w + p["k"],
            "salario sin prestación": w0, "efecto sustitución de subir el salario 0,1": sus, "efecto ingreso de subir el salario 0,1": ing}


def _curvas(p):
    w, l = _equilibrio(p)
    alto = max(p["C"] / p["d"], 1.0)
    ws = np.linspace(0.01, alto, 400)
    D, O = _demanda(p, ws), _oferta(p, ws)
    lineas = {"oferta $O$": (O[O > 0], ws[O > 0], config.AZUL2), "demanda $D$": (D[D >= 0], ws[D >= 0], config.ROJO)}
    if p["t"] > 0 or p["k"] > 0:
        q = dict(p, t=0.0, k=0.0)
        O0, D0 = _oferta(q, ws), _demanda(q, ws)
        if p["k"] > 0:
            lineas["oferta sin la prestación"] = (O0[O0 > 0], ws[O0 > 0], config.GRIS)
        lineas["demanda sin la prestación"] = (D0[D0 >= 0], ws[D0 >= 0], config.DORADO)
    if not len(lineas["oferta $O$"][0]):
        lineas["oferta $O$"] = (np.zeros(2), np.array([0, alto]), config.AZUL2)
    if not len(lineas["demanda $D$"][0]):
        lineas["demanda $D$"] = (np.zeros(2), np.array([0, alto]), config.ROJO)
    return {"lineas": lineas, "equilibrio": (l, w),
            "anotacion": f"$w^* = {w:.2f}$,  empleo {l:.1f}\ncada uno trabaja {100 * l / _TRABAJADORES:.0f} % de su tiempo"}


def _ecuaciones_calibradas(p):
    w, l = _equilibrio(p)
    k = p["delta"] / (p["delta"] - 1)
    return [f"$l(w, n) = \\frac{{w^{{{1 - k:.2f}}} - {p['n']:.2f}}}{{w + w^{{{1 - k:.2f}}}}}$",
            f"$l^D = {p['C']:.0f} - {p['d']:.1f}\\,(w + {p['t']:.2f})$", f"$w^* = {w:.3f}, \\quad l^* = {l:.2f}$"]


_P0 = {"n": 1.0, "delta": 0.0, "C": 80.0, "d": 8.0, "t": 0.0, "k": 0.0}


def _v_publicadas():
    """Las tres formas publicadas: (16.29) con δ = 0,5, (16.30) con δ = −1 y la de la nota 5 con δ = 0."""
    w = np.linspace(1.5, 9, 40)
    n = 1.0
    err = max(np.abs(_l(dict(_P0, delta=0.5), w) - (w ** 2 - n) / (w ** 2 + w)).max(),
              np.abs(_l(dict(_P0, delta=-1.0), w) - (w ** 0.5 - n) / (w + w ** 0.5)).max(),
              np.abs(_l(_P0, w) - (0.5 - n / (2 * w))).max())
    return err < 1e-12, f"coinciden con (16.29), (16.30) y la nota 5 (error {err:.1e})"


def _v_optimo():
    """Las horas ofrecidas maximizan la utilidad: búsqueda en malla para varios δ, salarios e ingresos extra."""
    peor = 0.0
    l = np.linspace(0, 0.9999, 200001)
    for d in (-2.0, -1.0, 0.0, 0.5):
        for w in (1.5, 4.0, 8.0):
            for n in (0.2, 1.0):
                u = _util({"delta": d}, w * l + n, 1 - l)
                peor = max(peor, abs(l[u.argmax()] - float(_l({"delta": d, "n": n}, w))))
    return peor < 1e-4, f"diferencia máxima con la malla en 24 casos: {peor:.1e}"


def _v_slutsky():
    """(16.16): ∂l/∂w = efecto sustitución + l·∂l/∂n, con derivadas numéricas; sustitución positiva y ∂l/∂n negativa."""
    peor = 0.0
    for d in (-1.0, 0.0, 0.5):
        p, w, e = dict(_P0, delta=d), 5.0, 1e-3
        tot, sus, _ing = _efectos(p, w, e)
        dn = (float(_l(dict(p, n=1 + e), w)) - float(_l(dict(p, n=1 - e), w))) / (2 * e)
        peor = max(peor, abs(tot / e - (sus / e + float(_l(p, w)) * dn)))
        if sus <= 0 or dn >= 0:
            return False, "un efecto tiene el signo contrario"
    return peor < 2e-4, f"error máximo de la identidad de Slutsky: {peor:.1e}"


def _v_prestacion():
    """Ejemplo 16.2: si k = t, el salario baja justo t y el empleo no cambia; si k = 0 el empleo cae; si k > t, sube."""
    w0, l0 = _equilibrio(_P0)
    a, b, c = (_equilibrio(dict(_P0, t=1.0, k=k)) for k in (1.0, 0.0, 1.5))
    ok = abs(a[0] - (w0 - 1)) < 1e-9 and abs(a[1] - l0) < 1e-9 and b[1] < l0 < c[1] and abs(w0 - 5) < 1e-9 and abs(l0 - 40) < 1e-9
    return ok, f"sin prestación (5, 40); k = t: ({a[0]:.2f}, {a[1]:.1f}); k = 0: ({b[0]:.2f}, {b[1]:.1f}); k > t: ({c[0]:.2f}, {c[1]:.1f})"


_S, _D, _M = "trabajadores", "empresas", "prestación obligatoria"
MODELO = Modelo(
    id="u39", nivel=11, nombre="Oferta de trabajo y equilibrio en el mercado laboral",
    xlabel="Cantidad de trabajo ($l$)", ylabel="Salario real ($w$)",
    parametros=[
        Parametro("n", _P0["n"], 0, 2, 0.1, "Ingreso extra laboral (n)", grupo=_S, unidad="bienes",
                  definicion="lo que cada trabajador recibe aunque no trabaje"),
        Parametro("delta", _P0["delta"], -2, 0.6, 0.1, "Sustitución entre consumo y ocio (δ)", grupo=_S,
                  definicion="cuanto mayor, más fácil cambiar ocio por consumo; 0 es Cobb-Douglas"),
        Parametro("C", _P0["C"], 60, 120, 5, "Demanda de trabajo a salario cero", grupo=_D, unidad="jornadas",
                  definicion="ordenada de la demanda de trabajo de las empresas"),
        Parametro("d", _P0["d"], 4, 12, 0.5, "Respuesta de la demanda al salario (d)", grupo=_D, unidad="jornadas",
                  definicion="cuánto baja la demanda por cada unidad de salario"),
        Parametro("t", _P0["t"], 0, 2, 0.1, "Costo de la prestación para la empresa (t)", grupo=_M, unidad="bienes",
                  definicion="lo que cuesta por unidad de trabajo la prestación que la ley obliga a dar"),
        Parametro("k", _P0["k"], 0, 2, 0.1, "Valor de la prestación para el trabajador (k)", grupo=_M, unidad="bienes",
                  definicion="lo que vale para el trabajador, por unidad de trabajo, la prestación"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Un salario más alto hace trabajar más o menos? ¿Y quién paga de verdad lo que la ley obliga a dar al trabajador?",
        contexto="Decidir cuánto trabajar es decidir cuánto ocio consumir, y el salario es el precio del ocio. Por eso subirlo tira en dos "
                 "sentidos. Sumando lo que ofrece cada uno y lo que demandan las empresas se forma el salario.",
        autores="Robbins (1930), Becker (1965); exposición de Nicholson.",
        supuestos=["Cien trabajadores iguales que eligen sus horas libremente.",
                   "Utilidad CES entre consumo y ocio, con el tiempo total igual a uno.",
                   "La demanda de trabajo es lineal y las empresas son tomadoras del salario.",
                   "La prestación obligatoria cuesta y vale lo mismo por unidad de trabajo, sea quien sea."],
        variables=[("w, l", "salario real y trabajo — endógenos"), ("n, δ", "ingreso extra laboral y sustitución — exógenos"),
                   ("C, d", "demanda — exógenos"), ("t, k", "costo y valor de la prestación — exógenos")],
        ecuaciones=[Ecuacion("U(c, h) = \\frac{c^{\\delta}}{\\delta} + \\frac{h^{\\delta}}{\\delta}", "utilidad",
                             "el consumo y el ocio se sustituyen más o menos según δ",
                             Fuente(794, "484", 502, "para estudiar la demanda de trabajo CES. En concreto, si la utilidad está determinada por"), "(16.25)", relacion="literal"),
                    Ecuacion("l(w, n) = \\frac{w^{1-\\kappa} - n}{w + w^{1-\\kappa}}, \\quad \\kappa = \\frac{\\delta}{\\delta - 1}", "oferta de un trabajador",
                             "baja con el ingreso extra; con el salario puede subir o bajar",
                             Fuente(794, "484", 502, "Si resolvemos explícitamente para el ocio se obtendrá"), "(16.28)", relacion="literal"),
                    Ecuacion("\\frac{\\partial l}{\\partial w} = \\left.\\frac{\\partial l}{\\partial w}\\right|_{U = U_0} + l\\,\\frac{\\partial l}{\\partial n}", "efectos sustitución e ingreso",
                             "el primero siempre suma horas y el segundo las resta",
                             Fuente(794, "482", 500, "y al reorganizar los términos se obtiene la ecuación final de Slutsky de la oferta"), "(16.16)", relacion="literal"),
                    Ecuacion("l^D = C - d\\,w", "demanda de trabajo",
                             "las empresas contratan menos si el salario es mayor",
                             Fuente(794, "487", 505, "que antes de aplicar un mandato, la oferta y la demanda de trabajo están"), "(16.31)", relacion="literal",
                             notacion="c → C (c es el consumo)"),
                    Ecuacion("100\\, l(w + k,\\, n) = C - d\\,(w + t)", "equilibrio con la prestación",
                             "el trabajador mira el salario más lo que vale la prestación; la empresa, el salario más lo que cuesta",
                             Fuente(794, "487", 505, "ofertado; por lo tanto, el rendimiento neto del empleo aumenta a"), "(16.33)", relacion="algebra",
                             pasos="en (16.33) la oferta a + b(w + k) se cambia por la suma de la oferta (16.28) de cien trabajadores, como en la figura 16.2")],
        derivacion=["w\\,h = \\frac{w + n}{1 + w^{-\\kappa}} \\;\\Rightarrow\\; h = \\frac{w + n}{w + w^{1-\\kappa}}",
                    "l = 1 - h = \\frac{w^{1-\\kappa} - n}{w + w^{1-\\kappa}}",
                    "\\delta = 0:\\; l = \\frac{1}{2} - \\frac{n}{2w}",
                    "O(w + k) = D(w + t);\\; k = t \\;\\Rightarrow\\; w^{**} = w^* - t, \\; l^{**} = l^*"],
        intuicion="Un salario mayor encarece el ocio (y se trabaja más), pero también enriquece a quien trabaja (y quiere más ocio). Si es fácil "
                  "sustituir gana lo primero; si no, lo segundo, y la oferta se dobla hacia atrás. Con una prestación que vale lo que cuesta, el "
                  "salario baja justo en esa cantidad y nadie trabaja más ni menos: la paga el trabajador en su sueldo.",
        equilibrio="El salario en que la suma de lo que ofrecen los trabajadores es lo que demandan las empresas.",
        limitaciones=["Las horas se eligen libremente: no hay jornada fija ni desempleo involuntario.",
                      "Trabajadores iguales: la obra muestra que, si son distintos, al subir el salario además entran más personas.",
                      "Si la oferta se dobla hacia atrás puede haber más de un cruce; se muestra el de menor salario.",
                      "La calibración es ilustrativa: las formas son las de la obra y las cifras no son datos."],
        evolucion="Con una sola empresa que contrata es el monopsonio (u40). Las diferencias de productividad entre trabajadores, en capital "
                  "humano (u42). Los efectos sustitución e ingreso de un consumidor están en u06.",
        fuentes=[Fuente(794, "486", 504, "Un salario real de w* crea un equilibrio en el mercado de trabajo", "equilibrio"),
                 Fuente(263, "180", 206, "Cuando el salario es más alto, el efecto-renta puede ser superior al efecto-sus", "oferta que se vuelve hacia atrás")],
        graficos=[FuenteGrafica("reproduce", Fuente(794, "486", 504, "Un salario real de w* crea un equilibrio en el mercado de trabajo", "oferta y demanda de trabajo"),
                                "FIGURA 16.3", "cantidad de trabajo en el horizontal y salario real en el vertical",
                                "la oferta O, la demanda D y su cruce; con una prestación, las curvas de antes y de después")],
    ),
    escenarios=[
        Escenario("mas_ingreso", "cada trabajador recibe el doble de ingreso extra laboral", {"n": 2.0},
                  "Con más ingreso sin trabajar se compra más ocio: la oferta se desplaza a la izquierda, sube el salario y baja el empleo.",
                  cadena=["↑n", "↑ demanda de ocio", "oferta hacia la izquierda", "↑w", "↓ empleo"],
                  fuente=Fuente(794, "483", 501, "persona comprar más ocio, de modo que la oferta de trabajo disminuye.")),
        Escenario("poca_sustitucion", "cuesta más sustituir consumo por ocio (δ = −1)", {"delta": -1.0},
                  "El efecto ingreso pesa más: desde cierto salario, cuanto más se paga menos se trabaja y la oferta se dobla hacia atrás.",
                  cadena=["↓δ", "↓ sustitución", "el efecto ingreso domina", "la oferta se dobla hacia atrás", "↓ empleo, ↑w"],
                  fuente=Fuente(794, "484", 502, "ción de utilidad, o sea que el efecto ingreso pesa más que el efecto")),
        Escenario("prestacion_sin_valor", "una prestación que cuesta 1 y que el trabajador no valora", {"t": 1.0},
                  "Es como un impuesto sobre el empleo: cae la demanda, baja el salario menos que el costo y se contrata menos. El costo se reparte.",
                  cadena=["↑ costo del trabajo", "↓ demanda", "↓w, menos que t", "↓ empleo"],
                  fuente=Fuente(794, "487", 505, "Si los trabajadores no obtienen valor alguno de la prestación mandada")),
        Escenario("prestacion_valorada", "una prestación que cuesta 1 y vale 1 para el trabajador", {"t": 1.0, "k": 1.0},
                  "La demanda baja y la oferta sube en la misma medida: el salario cae exactamente 1 y el empleo queda igual.",
                  cadena=["↓ demanda y ↑ oferta", "w** = w* − 1", "el trabajador recibe lo mismo en otra forma", "mismo empleo"],
                  fuente=Fuente(794, "487", 505, "el nuevo salario reducirá precisamente la cantidad de su costo")),
    ],
    verificaciones=[
        Verificacion("las formas publicadas (16.29), (16.30) y nota 5", _v_publicadas),
        Verificacion("las horas maximizan la utilidad (malla)", _v_optimo),
        Verificacion("ecuación de Slutsky de la oferta de trabajo", _v_slutsky),
        Verificacion("quién paga la prestación (ejemplo 16.2)", _v_prestacion),
    ],
)

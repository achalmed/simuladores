"""simuladores/micro/modelos/nivel_06/u25_senalizacion_spence.py — la educación como señal (Spence), sección VI.

Exposición de Pindyck y Rubinfeld, 17.2: dos grupos de trabajadores de productividad 1 y 2; la educación no cambia lo que
producen, pero cuesta más al de baja productividad: C_I(y) = cI·y y C_II(y) = cII·y. Las empresas pagan como del grupo II a
quien tenga al menos y* años. Cada uno estudia y* si el aumento de ingresos B no es menor que el costo, y si no, nada:
  grupo I no estudia si  B < cI·y*;   grupo II estudia si  B ≥ cII·y*;   hay equilibrio separador si B/cI < y* ≤ B/cII
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _beneficio(p):
    """B: aumento de los ingresos, en miles de dólares, por pasar por trabajador del grupo II."""
    return p["anos"] * (p["wII"] - p["wI"])


def _estudia(p, costo):
    return p["y"] if _beneficio(p) >= costo * p["y"] - 1e-12 else 0.0


def _eleccion(p):
    return _estudia(p, p["cI"]), _estudia(p, p["cII"])


def _separador(p):
    yI, yII = _eleccion(p)
    return yI == 0 and yII > 0


def _neto(p, y, costo):
    """Ingresos de todos los años menos lo que costó la educación (la regla paga wII desde y*)."""
    return p["anos"] * (p["wII"] if y >= p["y"] else p["wI"]) - costo * y


def _medio(p):
    return (1 - p["b"]) * p["wI"] + p["b"] * p["wII"]


def _resultados(p):
    yI, yII = _eleccion(p)
    B = _beneficio(p)
    return {"años de estudio del grupo I": yI, "años de estudio del grupo II": yII,
            "¿la regla de las empresas acierta? (1 sí)": float(_separador(p)),
            "y* mínimo que deja fuera al grupo I": B / p["cI"], "y* máximo que el grupo II acepta": B / p["cII"],
            "ingreso neto del grupo I": _neto(p, yI, p["cI"]), "ingreso neto del grupo II": _neto(p, yII, p["cII"]),
            "ingreso de todos si no hubiera señal": p["anos"] * _medio(p),
            "gasto en educación por cada 100 trabajadores": 100 * ((1 - p["b"]) * p["cI"] * yI + p["b"] * p["cII"] * yII)}


def _curvas(p):
    B, yI, yII = _beneficio(p), *_eleccion(p)
    fin = max(6.0, p["y"] + 1.0)
    x = np.linspace(0, fin, 2)
    tope = 2.2 * B
    cI = np.linspace(0, min(fin, tope / p["cI"]), 2)
    if _separador(p):
        que = "equilibrio: solo estudia el grupo II"
    elif yII == 0 and yI == 0:
        que = "nadie estudia: la señal cuesta demasiado"
    elif yI > 0 and yII > 0:
        que = "estudian los dos: la señal no distingue a nadie"
    else:
        que = "solo estudia el grupo I: la regla se equivoca"
    return {"lineas": {"beneficio de la educación $B(y)$": (np.array([0, p["y"], p["y"], fin]), np.array([0, 0, B, B]), config.AZUL2),
                       "costo del grupo I": (cI, p["cI"] * cI, config.ROJO),
                       "costo del grupo II": (x, p["cII"] * x, config.VERDE)},
            "puntos": [(yI, p["cI"] * yI, "elige el grupo I"), (yII, p["cII"] * yII, "elige el grupo II")] if yI != yII or p["cI"] != p["cII"] and yI
            else [(yI, p["cI"] * yI, "eligen los dos")],
            "anotacion": f"{que}\nsepara si {B / p['cI']:.2f} < y* ≤ {B / p['cII']:.2f};  aquí y* = {p['y']:.2f}"}


def _ecuaciones_calibradas(p):
    B = _beneficio(p)
    return [f"$B = {p['anos']:.0f}\\,({p['wII']:.0f} - {p['wI']:.0f}) = {B:.0f}$",
            f"$C_I(y) = {p['cI']:.0f}\\,y, \\quad C_{{II}}(y) = {p['cII']:.0f}\\,y$",
            f"${B:.0f}/{p['cI']:.0f} = {B / p['cI']:.2f} < y^* \\leq {B / p['cII']:.2f} = {B:.0f}/{p['cII']:.0f}$"]


_P0 = {"y": 4.0, "wI": 10.0, "wII": 20.0, "anos": 10.0, "cI": 40.0, "cII": 20.0, "b": 0.5}


def _v_pindyck():
    """Las cifras de la obra: y* entre 2,5 y 5; con 4, el grupo I no estudia y el II sí; salario medio de 15."""
    r = _resultados(_P0)
    ok = r["y* mínimo que deja fuera al grupo I"] == 2.5 and r["y* máximo que el grupo II acepta"] == 5 and \
        r["años de estudio del grupo I"] == 0 and r["años de estudio del grupo II"] == 4 and _medio(_P0) == 15 and _beneficio(_P0) == 100
    return ok, "2,5 < y* ≤ 5; con y* = 4 eligen 0 y 4 años; salario medio sin señal, 15 mil"


def _v_eleccion():
    """La elección entre 0 e y* es la mejor de todas: se busca en una malla de años para costos y umbrales al azar."""
    rng, peor = np.random.default_rng(6), 0.0
    for _ in range(300):
        p = dict(_P0, y=rng.uniform(0.5, 7), cI=rng.uniform(5, 60), cII=rng.uniform(5, 60))
        malla = np.r_[np.linspace(0, 10, 2001), p["y"]]
        for costo, y in zip((p["cI"], p["cII"]), _eleccion(p)):
            mejor = max(p["anos"] * np.where(malla >= p["y"], p["wII"], p["wI"]) - costo * malla)
            peor = max(peor, mejor - _neto(p, y, costo))
    return peor < 1e-9, f"ganancia máxima de elegir otros años: {peor:.1e} en 300 casos"


def _v_nash():
    """Equilibrio separador: con la creencia de las empresas nadie gana cambiando y a cada grupo se le paga lo que produce."""
    umbrales = np.linspace(0.5, 7, 651)
    separa = np.array([_separador(dict(_P0, y=float(u))) for u in umbrales])
    lo, hi = umbrales[separa].min(), umbrales[separa].max()
    return abs(lo - 2.51) < 0.011 and abs(hi - 5) < 1e-9, f"separan los umbrales de {lo:.2f} a {hi:.2f} (malla de 0,01)"


def _v_desperdicio():
    """La producción es la misma con señal y sin ella: lo que ganan todos juntos baja justo lo gastado en educación."""
    r = _resultados(_P0)
    neto = 100 * ((1 - _P0["b"]) * r["ingreso neto del grupo I"] + _P0["b"] * r["ingreso neto del grupo II"])
    sin = 100 * r["ingreso de todos si no hubiera señal"]
    gasto = r["gasto en educación por cada 100 trabajadores"]
    return abs(sin - neto - gasto) < 1e-9 and gasto > 0, f"sin señal {sin:.0f}; con señal {neto:.0f}; diferencia = gasto en educación {gasto:.0f}"


MODELO = Modelo(
    id="u25", nivel=6, nombre="La educación como señal en el mercado de trabajo (Spence)",
    xlabel="Años de estudios universitarios ($y$)", ylabel="Valor de la educación (miles de dólares)",
    parametros=[
        Parametro("y", _P0["y"], 0.5, 7, 0.25, "Años que exigen las empresas (y*)", grupo="regla de las empresas", unidad="años",
                  definicion="estudios desde los que las empresas creen que alguien es del grupo II"),
        Parametro("wI", _P0["wI"], 2, 14, 1, "Salario del grupo I", grupo="productividad", unidad="miles de $ al año",
                  definicion="lo que produce al año un trabajador de baja productividad"),
        Parametro("wII", _P0["wII"], 15, 40, 1, "Salario del grupo II", grupo="productividad", unidad="miles de $ al año",
                  definicion="lo que produce al año un trabajador de alta productividad"),
        Parametro("anos", _P0["anos"], 2, 20, 1, "Años que se trabaja", grupo="productividad", unidad="años",
                  definicion="años en que se cobra el salario"),
        Parametro("cI", _P0["cI"], 10, 80, 5, "Costo de un año de estudio, grupo I", grupo="costo de la señal", unidad="miles de $ por año",
                  definicion="matrícula, salarios perdidos y esfuerzo para el grupo I"),
        Parametro("cII", _P0["cII"], 10, 80, 5, "Costo de un año de estudio, grupo II", grupo="costo de la señal", unidad="miles de $ por año",
                  definicion="matrícula, salarios perdidos y esfuerzo para el grupo II"),
        Parametro("b", _P0["b"], 0.05, 0.95, 0.05, "Proporción del grupo II (b)", grupo="productividad", unidad="fracción",
                  definicion="parte de los trabajadores que es de alta productividad; fija el salario medio sin señal"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué puede subir el salario por estudiar aunque estudiar no haga más productivo a nadie?",
        contexto="Spence (1973, 1974) mostró que, cuando la empresa no puede ver la productividad de quien contrata, una actividad costosa "
                 "puede informar de ella si cuesta menos a los más productivos.",
        autores="Spence (1973, 1974); exposición de Pindyck y Rubinfeld.",
        supuestos=["Dos grupos; cada trabajador sabe a cuál pertenece y la empresa no.",
                   "La educación no cambia la productividad: solo tiene valor como señal.",
                   "Las empresas compiten y pagan lo que creen que se produce.",
                   "La educación es más costosa para el grupo de baja productividad."],
        variables=[("y_I, y_II", "años de estudio de cada grupo — endógenas"), ("y*", "años que exigen las empresas — se comprueba si es equilibrio"),
                   ("w_I, w_II, b", "productividades y proporción de cada grupo — exógenas"), ("c_I, c_II", "costo de un año de estudio — exógenos")],
        ecuaciones=[Ecuacion("C_I(y) = c_I\\, y, \\quad C_{II}(y) = c_{II}\\, y", "costo de la educación",
                             "el mismo título cuesta más al grupo I",
                             Fuente(727, "722", 758, "zar el nivel de estudios y para las personas del grupo I viene dado por"), "s. n.", relacion="algebra",
                             pasos="la obra los trae con cifras, 40.000 y y 20.000 y dólares; se escriben c_I y c_II en su lugar"),
                    Ecuacion("B = T\\,(w_{II} - w_I)", "beneficio de la educación",
                             "lo que se gana de más, en todos los años de trabajo, por pasar por trabajador del grupo II",
                             Fuente(727, "724", 760, "supera, se ganan 200.000 dólares durante 10 años, por lo que"), "s. n.", relacion="algebra",
                             pasos="200.000 − 100.000 = 10 × (20.000 − 10.000): se escriben T, w_II y w_I en el lugar de 10, 20.000 y 10.000"),
                    Ecuacion("B < c_I\\, y^* \\;\\Longleftrightarrow\\; y^* > \\frac{B}{c_I}", "el grupo I no estudia",
                             "para él la señal cuesta más de lo que da",
                             Fuente(727, "724", 760, "sonas del grupo I no recibirán ninguna educación en la medida en que"), "s. n.", relacion="algebra",
                             pasos="la obra la trae con cifras, 100.000 < 40.000 y*, o sea y* > 2,5; se escriben B y c_I en su lugar"),
                    Ecuacion("B \\geq c_{II}\\, y^* \\;\\Longleftrightarrow\\; y^* \\leq \\frac{B}{c_{II}}", "el grupo II estudia",
                             "para él compensa",
                             Fuente(727, "724", 760, "y las del grupo II obtendrán un nivel de estudios y* en la medida"), "s. n.", relacion="algebra",
                             pasos="la obra la trae con cifras, 100.000 > 20.000 y*, o sea y* < 5; se escriben B y c_II en su lugar, y con igualdad también estudia, "
                                   "porque la obra pide beneficios «al menos, tan elevados» como el costo"),
                    Ecuacion("w = (1-b)\\, w_I + b\\, w_{II}", "salario sin señal",
                             "si no se distingue a nadie se paga la productividad media",
                             Fuente(263, "762", 788, "no puede distinguir entre los tipos de trabajadores, lo mejor es ofrecer el salario me"), "s. n.", relacion="literal",
                             notacion="a₁ → w_I; a₂ → w_II")],
        derivacion=["\\mathrm{elegir\\ } 0: \\; T\\,w_I, \\qquad \\mathrm{elegir\\ } y^*: \\; T\\,w_{II} - c\\,y^*",
                    "y^* \\;\\mathrm{conviene\\ si}\\; T\\,(w_{II} - w_I) = B \\geq c\\,y^*",
                    "y^* > \\frac{B}{c_I} \\;\\Rightarrow\\; y_I = 0, \\qquad y^* \\leq \\frac{B}{c_{II}} \\;\\Rightarrow\\; y_{II} = y^*",
                    "c_{II} < c_I \\;\\Rightarrow\\; \\frac{B}{c_I} < \\frac{B}{c_{II}}: \\;\\mathrm{hay\\ umbrales\\ que\\ separan}"],
        intuicion="Una señal informa si a quien no la merece le sale demasiado cara. El título no enseña nada en este modelo, pero solo le "
                  "compensa al grupo productivo, y por eso las empresas aciertan al fiarse de él.",
        equilibrio="Cualquier umbral entre B/c_I y B/c_II es un equilibrio separador: las empresas pagan según el título y aciertan. El más "
                   "bajo de ellos es el que menos gasta en educación.",
        limitaciones=["La educación real también enseña: aquí se supone que no para ver solo la señal.",
                      "Hay muchos umbrales de equilibrio y el modelo no elige entre ellos.",
                      "La señal puede ser un desperdicio: se produce lo mismo que sin ella.",
                      "Las cifras son las del ejemplo de la obra; no son datos."],
        evolucion="Sin señal posible queda la selección adversa (u24). Cuando la educación sí aumenta la productividad, es capital humano (u42).",
        fuentes=[Fuente(727, "722", 758, "Para comprender cómo actúan las señales, analizaremos un sencillo modelo", "el modelo y sus cifras"),
                 Fuente(263, "764", 790, "la señal es un absoluto despilfarro desde el punto de vista social", "ineficiencia del equilibrio separador")],
        graficos=[FuenteGrafica("reproduce", Fuente(727, "723", 759, "La educación puede ser una señal útil de la elevada productividad", "los dos paneles en uno"),
                                "Figura 17.2", "años de estudios en el horizontal y valor de la educación en el vertical",
                                "B(y), que salta en y*, y las rectas de costo de los dos grupos (en la obra, una en cada panel) con la elección de cada uno")],
    ),
    escenarios=[
        Escenario("umbral_bajo", "las empresas exigen solo 2 años", {"y": 2.0},
                  "Con un umbral por debajo de 2,5 también al grupo I le compensa estudiar. Las empresas pagan 20.000 a todos y se equivocan con la mitad: "
                  "cambiarían la regla, así que no es un equilibrio.",
                  cadena=["y* = 2 < 2,5", "40.000 × 2 < 100.000", "estudian los dos grupos", "el título no distingue", "la regla no se sostiene"],
                  fuente=Fuente(727, "724", 760, "Estos resultados generan un equilibrio en la medida en que y* se encuentre en")),
        Escenario("umbral_alto", "las empresas exigen 6 años", {"y": 6.0},
                  "Por encima de 5 años, ni siquiera al grupo II le compensa: nadie estudia, se paga a todos como del grupo I y la regla tampoco acierta.",
                  cadena=["y* = 6 > 5", "20.000 × 6 > 100.000", "nadie estudia", "no hay señal", "la regla no se sostiene"],
                  fuente=Fuente(727, "724", 760, "y las del grupo II obtendrán un nivel de estudios y* en la medida")),
        Escenario("mismo_costo", "estudiar cuesta igual a los dos grupos", {"cI": 20.0},
                  "Sin diferencia de costos, lo que compensa a uno compensa al otro: estudian los dos y la educación deja de informar.",
                  cadena=["c_I = c_II", "los dos hacen la misma cuenta", "o estudian los dos o ninguno", "ningún umbral separa"],
                  fuente=Fuente(727, "721", 757, "fácil de transmitir para las personas de elevada productividad que para las de baja pro")),
    ],
    verificaciones=[
        Verificacion("las cifras de Pindyck y Rubinfeld: 2,5 y 5", _v_pindyck),
        Verificacion("la elección de años es óptima (malla, 300 casos)", _v_eleccion),
        Verificacion("los umbrales que separan, por barrido", _v_nash),
        Verificacion("la señal solo redistribuye y gasta", _v_desperdicio),
    ],
)

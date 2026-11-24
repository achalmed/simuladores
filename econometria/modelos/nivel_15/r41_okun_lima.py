"""simuladores/econometria/modelos/nivel_15/r41_okun_lima.py — la ley de Okun en Lima Metropolitana, 1971-2016 (sección XV).

Réplica de Garavito (2019) con los datos que publica (cuadros 1 y 2; _okun_lima.py):
  en diferencias (9):  du_t = β0 + β1·dy_t + γ_t,   dy en miles de millones de soles de 2007
  en tasas (1):        du_t = −β(g_t − ḡ),          g: crecimiento porcentual del PIB no primario
con o sin constante, con el rezago de dy (13) y con coeficientes distintos en el auge y la recesión (anexo 5). Con los años 1971 a
2005 y sin constante se obtienen las cifras publicadas: R² = 0,1365, F = 5,38 y DW = 2,2718.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_15 import _okun_lima as datos
import config

_ANIOS = datos.ANIO[1:]
_DU = np.diff(datos.TD)
_DY = np.diff(datos.PIBNP) / 1000.0                      # miles de millones de soles de 2007
_G = 100 * np.diff(datos.PIBNP) / datos.PIBNP[:-1]
_CORTE = 1997                                            # cambia la encuesta: de la ENE a la ENAHO


def _datos(p):
    """(años, X, du, x): X con las columnas del modelo elegido y x = la variable del producto."""
    v = _DY if int(round(p["espec"])) == 1 else _G
    k = (_ANIOS >= p["desde"]) & (_ANIOS <= p["hasta"])
    col = [np.maximum(v, 0.0), np.minimum(v, 0.0)] if int(round(p["asim"])) else [v]
    if int(round(p["rezago"])):
        col.append(np.concatenate([[np.nan], v[:-1]]))
        k &= _ANIOS > _ANIOS[0]
    if int(round(p["cte"])):
        col.append(np.ones(len(v)))
    return _ANIOS[k], np.column_stack(col)[k], _DU[k], v[k]


def _mco(X, z):
    XX = np.linalg.inv(X.T @ X)
    b = XX @ (X.T @ z)
    e = z - X @ b
    n, k = X.shape
    s2 = float(e @ e) / (n - k)
    return b, np.sqrt(np.diag(XX) * s2), e, s2


def _ajuste(p):
    anios, X, z, x = _datos(p)
    b, ee, e, s2 = _mco(X, z)
    cte = int(round(p["cte"]))
    st = float(np.sum((z - z.mean()) ** 2)) if cte else float(z @ z)
    return anios, X, z, x, b, ee, e, 1 - float(e @ e) / st


def _chow(anios, X, z):
    """F de Chow con corte en 1997; 0 si algún tramo no alcanza."""
    a, b = anios < _CORTE, anios >= _CORTE
    k = X.shape[1]
    if min(a.sum(), b.sum()) <= k + 2 or np.linalg.matrix_rank(X[a]) < k or np.linalg.matrix_rank(X[b]) < k:
        return 0.0
    s = float(np.sum(_mco(X, z)[2] ** 2))
    s12 = sum(float(np.sum(_mco(X[i], z[i])[2] ** 2)) for i in (a, b))
    return (s - s12) / k / (s12 / (len(z) - 2 * k))


def _bg(X, e):
    """Breusch-Godfrey de orden 1: n·R² de los residuos sobre X y su rezago (cero antes de la muestra)."""
    Z = np.column_stack([X, np.concatenate([[0.0], e[:-1]])])
    r = e - Z @ np.linalg.lstsq(Z, e, rcond=None)[0]
    return len(e) * (1 - float(r @ r) / float(e @ e))


def _resultados(p):
    anios, X, z, x, b, ee, e, R2 = _ajuste(p)
    asim, cte = int(round(p["asim"])), int(round(p["cte"]))
    rec = b[1] if asim else b[0]
    return {"coeficiente de Okun (auge)": float(b[0]), "coeficiente de Okun (recesión)": float(rec), "t del coeficiente (recesión)": float(rec / ee[1 if asim else 0]),
            "crecimiento que no mueve el desempleo": float(-b[-1] / b[0]) if cte and abs(b[0]) > 1e-9 else 0.0,
            "R²": R2, "Durbin-Watson": float(np.sum(np.diff(e) ** 2) / (e @ e)), "Breusch-Godfrey (1)": _bg(X, e),
            "F de Chow en 1997": _chow(anios, X, z), "años usados": float(len(z))}


def _curvas(p):
    anios, X, z, x, b, ee, e, R2 = _ajuste(p)
    asim, rez, cte = (int(round(p[k])) for k in ("asim", "rezago", "cte"))
    g = np.linspace(x.min(), x.max(), 101)
    f = b[0] * np.maximum(g, 0) + b[1] * np.minimum(g, 0) if asim else b[0] * g
    if rez:
        f = f + b[1 + asim] * float(X[:, 1 + asim].mean())
    if cte:
        f = f + b[-1]
    i, j = int(np.argmax(z)), int(np.argmin(x))
    r = _resultados(p)
    txt = f"auge {b[0]:.3f}; recesión {b[1]:.3f}" if asim else f"coeficiente {b[0]:.4f} (t = {b[0] / ee[0]:.2f})"
    return {"lineas": {"recta estimada": (g, f, config.ROJO)},
            "puntos": [(float(a), float(c), "") for a, c in zip(x, z)] + [(float(x[k]), float(z[k]), str(anios[k])) for k in sorted({i, j})],
            "anotacion": (f"{txt}\n$R^2$ = {R2:.4f}; DW = {r['Durbin-Watson']:.2f}; n = {len(z)}\n"
                          f"{int(anios[0])}-{int(anios[-1])}")}


def _ecuaciones_calibradas(p):
    anios, X, z, x, b, ee, e, R2 = _ajuste(p)
    v = "dy" if int(round(p["espec"])) == 1 else "g"
    asim, rez, cte = (int(round(p[k])) for k in ("asim", "rezago", "cte"))
    t = f"{b[0]:.4f}\\,{v}_t^+ {b[1]:+.4f}\\,{v}_t^-" if asim else f"{b[0]:.4f}\\,{v}_t"
    if rez:
        t += f" {b[1 + asim]:+.4f}\\,{v}_{{t-1}}"
    if cte:
        t += f" {b[-1]:+.3f}"
    return [f"du_t = {t}", f"R^2 = {R2:.4f}, \\quad n = {len(z)}, \\quad t = {b[0] / ee[0]:.2f}"]


_P0 = {"desde": 1971.0, "hasta": 2005.0, "espec": 1.0, "cte": 0.0, "asim": 0.0, "rezago": 0.0}


def _v_cuadro5():
    """Cuadro 5, segunda columna: −0,00009 por millón de soles, R² = 0,1365, F = 5,38, DW = 2,2718, Breusch-Godfrey 1,176 y 35 años."""
    anios, X, z, x, b, ee, e, R2 = _ajuste(_P0)
    F, dw, bg = float((b[0] / ee[0]) ** 2), float(np.sum(np.diff(e) ** 2) / (e @ e)), _bg(X, e)
    ok = abs(b[0] / 1000 + 0.00009) < 5e-6 and abs(R2 - 0.1365) < 5e-5 and abs(F - 5.38) < 5e-3 and abs(dw - 2.2718) < 5e-5 and abs(bg - 1.176) < 5e-3 and len(z) == 35
    return ok, f"{b[0] / 1000:.6f} por millón; R² {R2:.4f}; F {F:.2f}; DW {dw:.4f}; BG {bg:.3f}; n = {len(z)}"


def _v_anexo5():
    """Anexo 5, columna I: −0,000037 en el auge y −0,00016 en la recesión, R² = 0,1837 y F = 4,95 con 46 años."""
    anios, X, z, x, b, ee, e, R2 = _ajuste(dict(_P0, hasta=2016.0, asim=1.0))
    F = R2 / 2 / ((1 - R2) / (len(z) - 2))
    return abs(b[0] / 1000 + 0.000037) < 5e-7 and abs(b[1] / 1000 + 0.00016) < 5e-6 and abs(R2 - 0.1837) < 5e-5 and abs(F - 4.95) < 5e-3 and len(z) == 46, \
        f"auge {b[0] / 1000:.6f}, recesión {b[1] / 1000:.6f}; R² {R2:.4f}; F {F:.2f}"


def _v_datos():
    """Los datos contra lo que el texto dice de ellos: correlaciones del anexo 1 y las crisis nombradas."""
    c = np.corrcoef([datos.PIBNP, datos.PEA, datos.TD])
    cae = [int(a) for a, v in zip(_ANIOS, _DY) if v < 0]
    return abs(c[0, 1] - 0.8715) < 2e-3 and abs(c[0, 2] + 0.534) < 2e-3 and {1977, 1978, 1988, 1990} <= set(cae), \
        f"PIBNP-PEA {c[0, 1]:.4f} (0,8715); PIBNP-TD {c[0, 2]:.4f} (−0,534); caídas: {', '.join(map(str, cae))}"


def _v_mco():
    """MCO por la inversa, contra lstsq, en las 16 combinaciones de especificación."""
    peor = 0.0
    for s in (1.0, 2.0):
        for c in (0.0, 1.0):
            for a in (0.0, 1.0):
                for r in (0.0, 1.0):
                    _an, X, z, _x = _datos(dict(_P0, espec=s, cte=c, asim=a, rezago=r, hasta=2016.0))
                    peor = max(peor, float(np.abs(_mco(X, z)[0] - np.linalg.lstsq(X, z, rcond=None)[0]).max()))
    return peor < 1e-8, f"16 regresiones, error máximo {peor:.1e}"


def _v_umbral():
    """En tasas y con constante, la recta pasa por cero en ḡ = −β0/β1 (1)."""
    p = dict(_P0, espec=2.0, cte=1.0, hasta=2016.0)
    _a, X, z, x, b, ee, e, R2 = _ajuste(p)
    g = _resultados(p)["crecimiento que no mueve el desempleo"]
    return abs(b[0] * g + b[1]) < 1e-12 and abs(float(e.sum())) < 1e-9 and 0 < g < 10, f"ḡ = {g:.2f} %; β = {-b[0]:.3f}"


_F9 = Fuente(1148, "18", 22, "es la tasa de crecimiento del producto y", "la ecuación en diferencias")

MODELO = Modelo(
    id="r41", nivel=15, nombre="La ley de Okun en Lima Metropolitana",
    xlabel="Cambio del PIB no primario (miles de millones de soles de 2007, o %)", ylabel="Cambio de la tasa de desempleo (puntos)",
    parametros=[
        Parametro("desde", _P0["desde"], 1971, 1998, 1, "Primer año", grupo="muestra", unidad="año", definicion="desde qué año se usan los datos"),
        Parametro("hasta", _P0["hasta"], 2005, 2016, 1, "Último año", grupo="muestra", unidad="año", definicion="hasta qué año se usan los datos"),
        Parametro("espec", _P0["espec"], 1, 2, 1, "Producto: 1 en soles, 2 en %", grupo="especificación", unidad="1 o 2",
                  definicion="1: cambio en miles de millones de soles de 2007; 2: tasa de crecimiento"),
        Parametro("cte", _P0["cte"], 0, 1, 1, "Con constante", grupo="especificación", unidad="0 o 1", definicion="1 la incluye; la autora la quita porque no resulta significativa"),
        Parametro("asim", _P0["asim"], 0, 1, 1, "Auge y recesión por separado", grupo="especificación", unidad="0 o 1",
                  definicion="1 deja un coeficiente para los años en que el producto crece y otro para los que cae"),
        Parametro("rezago", _P0["rezago"], 0, 1, 1, "Con el producto del año anterior", grupo="especificación", unidad="0 o 1", definicion="1 añade el cambio del producto rezagado un año"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="En Lima, cuando la economía crece, ¿cuánto baja el desempleo, y cuánto de la respuesta depende de los años y de la forma que elige quien estima?",
        contexto="Okun (1962) halló que en Estados Unidos el desempleo y el producto se mueven en sentido contrario. En el Perú el desempleo abierto es bastante "
                 "estable: quien pierde el empleo suele pasar a la inactividad, y en el auge entran a buscar trabajo quienes no lo hacían.",
        autores="Okun (1962); Garavito (2003, 2019).",
        supuestos=["Datos anuales de Lima Metropolitana tal como los publica la autora.", "Producto no primario: la actividad extractiva queda fuera.",
                   "Mínimos cuadrados con errores no autocorrelacionados (se contrasta)."],
        variables=[("du_t", "cambio de la tasa de desempleo abierto — endógena"), ("dy_t, g_t", "cambio y crecimiento del PIB no primario — exógenas"),
                   ("años, forma", "los elige quien estima")],
        ecuaciones=[
            Ecuacion("du_t = -\\beta\\,(gy_t - g\\bar y)", "ley de Okun", "el desempleo sube cuando el producto crece menos que su potencial",
                     Fuente(1148, "11", 15, "es el cambio en la tasa de desempleo entre"), "(1)", relacion="literal"),
            Ecuacion("du_t = \\beta_0 + \\beta_1\\,dy_t + \\gamma_t", "ecuación en diferencias", "la que se estima", _F9, "(9)", relacion="literal"),
            Ecuacion("g\\bar y = -\\beta_0/\\beta_1", "crecimiento que no mueve el desempleo", "por debajo de él, el desempleo sube",
                     Fuente(1148, "11", 15, "Es decir, la tasa de crecimiento del producto potencial es igual a"), "(1)", relacion="algebra",
                     pasos="de (1), du = −β·gy + β·ḡy; comparada con (9) en tasas, β₁ = −β y β₀ = β·ḡy: se divide"),
            Ecuacion("du_t = -0.00009\\,dy_t + 0.00005\\,dy_{t-1}", "con rezago", "la versión con el producto del año anterior, por millón de soles",
                     Fuente(1148, "21", 25, "Sin embargo, el coeficiente del rezago de la variación del producto es estadísticamente"), "(13)", relacion="literal"),
        ],
        derivacion=["u = \\frac{l - n}{l} = 1 - \\frac{y}{a\\,l}", "du = -\\frac{y}{a\\,l}\\left[\\frac{dy}{y} - \\left(\\frac{dl}{l} + \\frac{da}{a}\\right)\\right]",
                    "du = -\\beta\\,(gy - g\\bar y) \\Rightarrow g\\bar y = gl + ga", "du_t = \\beta_0 + \\beta_1\\,g_t \\Rightarrow \\beta = -\\beta_1, \\quad g\\bar y = -\\beta_0/\\beta_1"],
        intuicion="Cada aspa es un año: a la derecha, lo que creció el producto; arriba, lo que subió el desempleo. La recta baja, pero la nube es ancha: "
                  "el producto explica poco más de la décima parte de los cambios del desempleo.",
        equilibrio="No es una relación de equilibrio sino una regularidad: su pendiente cambia con los años elegidos y es mayor en las caídas que en los auges.",
        limitaciones=["Hasta 1996 los datos vienen de una encuesta y después de otra; el desempleo de 1985 y 1988 es un promedio de los años vecinos.",
                      "En soles, el mismo aumento pesa distinto en 1971 y en 2016: en porcentaje la pendiente es otra.",
                      "El desempleo abierto no mide el subempleo ni la informalidad.", "Las versiones en brechas y de corrección de errores de la autora no están aquí.",
                      "El cuadro de la obra rotula 1972-2005, pero sus 35 observaciones y sus cifras son las de 1971-2005."],
        evolucion="La versión teórica es la ley de Okun de macroeconomía (m15); la estabilidad de la relación se contrasta como en r29 y la autocorrelación, como en r14.",
        fuentes=[_F9, Fuente(1148, "4", 8, "Cuadro 1: Lima Metropolitana: PIB y PIBNP", "el producto no primario"),
                 Fuente(1148, "6", 10, "Cuadro 2: Lima Metropolitana: PEA y tasa de desempleo", "la tasa de desempleo"),
                 Fuente(1148, "20", 24, "Cuadro 5: Estimación de la ecuación de Okun", "los resultados publicados"),
                 Fuente(1148, "17", 21, "datos obtenidos tanto de las Cuentas Nacionales del Banco Central", "el origen de los datos")],
        graficos=[FuenteGrafica("deriva", _F9, "(9)", "el cambio del producto en el horizontal y el cambio de la tasa de desempleo en el vertical",
                                "los años de los cuadros 1 y 2 y la recta de (9) estimada con ellos; la obra dibuja las dos series contra el tiempo (gráficos 4a y 4b), no una contra "
                                "la otra", busqueda=[1148, 8993])],
    ),
    escenarios=[
        Escenario("hasta_2016", "se añaden los años 2006 a 2016", {"hasta": 2016.0},
                  "El coeficiente baja un tercio: hay años en que el desempleo y el producto se mueven en el mismo sentido, y los aumentos del producto en soles son cada vez mayores.",
                  cadena=["más años", "años con relación positiva", "coeficiente menor en valor absoluto", "la muestra importa"],
                  fuente=Fuente(1148, "19", 23, "existen periodos donde la variación de la tasa de desempleo y la variación del producto")),
        Escenario("auge_y_recesion", "un coeficiente para el auge y otro para la recesión, 1971-2016", {"hasta": 2016.0, "asim": 1.0},
                  "En la recesión el coeficiente es unas cuatro veces el del auge: caer un monto sube el desempleo más de lo que lo baja crecer lo mismo.",
                  cadena=["producto cae", "el desempleo reacciona más", "producto crece", "entran nuevos buscadores y el desempleo apenas baja"],
                  fuente=Fuente(1148, "22", 26, "coeficiente de Okun correspondiente al auge es menor en valor absoluto a aquél")),
        Escenario("en_tasas", "el producto en porcentaje y con constante", {"espec": 2.0, "cte": 1.0},
                  "Es la forma original de Okun: un punto más de crecimiento baja el desempleo 0,07 puntos, y el crecimiento que lo deja quieto está entre 3 y 4 %.",
                  cadena=["du = −β(g − ḡ)", "β pequeño", "ḡ = −β₀/β₁"],
                  fuente=Fuente(1148, "11", 15, "brecha entre la tasa de crecimiento del producto real y la")),
        Escenario("con_rezago", "se añade el producto del año anterior", {"rezago": 1.0},
                  "El rezago tiene signo positivo y es poco significativo: el coeficiente del año sube algo en valor absoluto y el resto cambia poco.",
                  cadena=["dy del año anterior", "coeficiente positivo y débil", "el del año se mantiene"],
                  fuente=Fuente(1148, "21", 25, "con un elemento adicional, la variación rezagada del producto, y obtenemos lo siguiente")),
        Escenario("encuesta_nueva", "solo los años de la encuesta nueva, 1998-2016", {"desde": 1998.0, "hasta": 2016.0},
                  "Con la encuesta nueva la relación es más débil: el coeficiente es menor y casi no se distingue de cero.",
                  cadena=["cambia la fuente de datos", "menos años", "relación menos clara"],
                  fuente=Fuente(1148, "8", 12, "estas variables parece ser más clara en el periodo 1971")),
    ],
    verificaciones=[
        Verificacion("cuadro 5 de la obra", _v_cuadro5),
        Verificacion("anexo 5: auge y recesión", _v_anexo5),
        Verificacion("los datos contra lo que dice el texto", _v_datos),
        Verificacion("MCO en las 16 especificaciones", _v_mco),
        Verificacion("crecimiento que no mueve el desempleo", _v_umbral),
    ],
)

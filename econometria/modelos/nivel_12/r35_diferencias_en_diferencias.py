"""simuladores/econometria/modelos/nivel_12/r35_diferencias_en_diferencias.py — diferencias en diferencias (sección XII).

El ejemplo de la reparación de carreteras de Gertler y otros (gráficos 7.1 y 7.2): tasa de empleo de distritos con programa
(A = 0,60 → B = 0,74) y de comparación (C = 0,78 → D = 0,81).
  DD = (B − A) − (D − C) = 0,11
Vale si, sin programa, los dos grupos habrían cambiado igual. Con una tendencia propia del grupo tratado (`brecha` por
año), DD = τ + brecha; los años previos la delatan (estudio de eventos) y un grupo no elegible de los mismos distritos puede
quitarla (triple diferencia, Wooldridge 6.55).
"""

import math

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_ANIOS = np.array([-2.0, -1.0, 0.0, 1.0])


def _niveles(p):
    """(comparación, tratamiento) en los años −2, −1, 0 y 1."""
    comp = p["C"] + p["g"] * _ANIOS
    trat = p["A"] + (p["g"] + p["brecha"]) * _ANIOS + p["tau"] * (_ANIOS == 1)
    return comp, trat


def _eventos(p):
    """Diferencia en diferencias de cada año respecto del año 0: −2, −1 y 1."""
    c, t = _niveles(p)
    return (t - t[2]) - (c - c[2])


def _triple(p):
    """DDD = DD de los elegibles − DD de los no elegibles, cuya tendencia propia es s·brecha."""
    return _eventos(p)[3] - p["s"] * p["brecha"]


def _ee(p):
    """Error estándar de DD con n personas por celda: cuatro proporciones independientes."""
    c, t = _niveles(p)
    q = np.clip(np.array([c[2], c[3], t[2], t[3]]), 0.0, 1.0)
    return math.sqrt(float(np.sum(q * (1 - q))) / p["n"])


def _resultados(p):
    c, t = _niveles(p)
    e = _eventos(p)
    return {"diferencias en diferencias": float(e[3]), "antes y después (B − A)": float(t[3] - t[2]), "con y sin programa (B − D)": float(t[3] - c[3]),
            "efecto verdadero τ": p["tau"], "estudio de eventos, año −2": float(e[0]), "estudio de eventos, año −1": float(e[1]),
            "triple diferencia": float(_triple(p)), "error estándar de DD": _ee(p), "contrafactual que supone DD (E)": float(t[2] + c[3] - c[2])}


def _curvas(p):
    c, t = _niveles(p)
    e = float(t[2] + c[3] - c[2])
    lineas = {"grupo de comparación": (_ANIOS, c, config.GRIS), "grupo de tratamiento": (_ANIOS, t, config.AZUL2),
              "tendencia del grupo de comparación": (np.array([0.0, 1.0]), np.array([t[2], e]), config.DORADO)}
    if abs(p["brecha"]) > 1e-12:
        lineas["contrafactual verdadero"] = (np.array([0.0, 1.0]), np.array([t[2], t[3] - p["tau"]]), config.ROJO)
    return {"lineas": lineas,
            "puntos": [(0.0, float(t[2]), f"A = {t[2]:.2f}"), (1.0, float(t[3]), f"B = {t[3]:.2f}"), (0.0, float(c[2]), f"C = {c[2]:.2f}"),
                       (1.0, float(c[3]), f"D = {c[3]:.2f}"), (1.0, e, f"E = {e:.2f}")],
            "anotacion": (f"DD = {_eventos(p)[3]:.3f} (verdadero {p['tau']:.3f})\n"
                          f"años previos: {_eventos(p)[0]:+.3f} y {_eventos(p)[1]:+.3f}\n"
                          f"triple diferencia = {_triple(p):.3f}")}


def _ecuaciones_calibradas(p):
    c, t = _niveles(p)
    e = _eventos(p)
    return [f"DD = ({t[3]:.2f} - {t[2]:.2f}) - ({c[3]:.2f} - {c[2]:.2f}) = {e[3]:.3f}",
            f"\\delta_1 = \\tau + brecha = {p['tau']:.3f} + {p['brecha']:.3f}",
            f"DDD = {e[3]:.3f} - {p['s']:.2f} \\times {p['brecha']:.3f} = {_triple(p):.3f}"]


_P0 = {"tau": 0.11, "brecha": 0.0, "s": 0.0, "A": 0.60, "C": 0.78, "g": 0.03, "n": 1000.0}


def _v_publicado():
    """Gertler (cuadro 7.1): 0,14 − 0,03 = 0,11; −0,07 y −0,18; Stock y Watson: (80 − 40) − (30 − 20) = 30."""
    r = _resultados(_P0)
    c, t = _niveles(_P0)
    ok = abs(r["diferencias en diferencias"] - 0.11) < 1e-12 and abs(r["antes y después (B − A)"] - 0.14) < 1e-12
    ok = ok and abs(r["con y sin programa (B − D)"] + 0.07) < 1e-12 and abs(t[2] - c[2] + 0.18) < 1e-12 and abs(r["contrafactual que supone DD (E)"] - 0.63) < 1e-12
    sw = _eventos({"C": 20.0, "A": 40.0, "g": 10.0, "brecha": 0.0, "tau": 30.0})[3]
    return ok and abs(sw - 30) < 1e-12, f"DD = {r['diferencias en diferencias']:.2f}; B − A = {r['antes y después (B − A)']:.2f}; B − D = {r['con y sin programa (B − D)']:.2f}; Stock y Watson: {sw:.0f}"


def _v_regresion():
    """δ̂₁ de MCO en (6.52) con datos individuales es exactamente la doble diferencia de medias (6.53)."""
    rng = np.random.default_rng(351)
    c, t = _niveles(dict(_P0, brecha=0.02))
    y, dB, d2 = [], [], []
    for b, serie in ((0, c), (1, t)):
        for a in (2, 3):
            m = 300 + 50 * a + 70 * b
            y.append((rng.random(m) < serie[a]).astype(float))
            dB.append(np.full(m, b))
            d2.append(np.full(m, a - 2))
    med = [v.mean() for v in y]
    y, dB, d2 = (np.concatenate(v).astype(float) for v in (y, dB, d2))
    X = np.column_stack([np.ones_like(y), dB, d2, d2 * dB])
    b = np.linalg.solve(X.T @ X, X.T @ y)
    dd = (med[3] - med[2]) - (med[1] - med[0])
    return abs(b[3] - dd) < 1e-12, f"δ̂₁ = {b[3]:.6f} = {dd:.6f}"


def _v_triple():
    """δ₃ de (6.55) con las ocho celdas es la diferencia entre las dos dobles diferencias (la de elegibles y la de no elegibles).

    La (6.56) impresa omite el cambio del cuarto grupo; de (6.55) sale δ₃ = ΔBE − ΔAE − (ΔBN − ΔAN)."""
    p = dict(_P0, tau=0.06, brecha=0.05, s=0.7)
    rng = np.random.default_rng(352)
    Y, X, celdas = [], [], {}
    for B in (0, 1):
        for E in (0, 1):
            for d in (0, 1):
                prop = p["s"] if E == 0 else 1.0
                mu = 0.5 - 0.1 * B + 0.15 * E + 0.04 * B * E + (p["g"] + 0.02 * E) * d + B * d * p["brecha"] * prop + p["tau"] * B * E * d
                y = mu + 0.1 * rng.standard_normal(80 + 10 * B + 5 * E)
                celdas[B, E, d] = y.mean()
                Y.append(y)
                X.append(np.tile([1, B, E, B * E, d, d * B, d * E, d * B * E], (len(y), 1)))
    X, Y = np.vstack(X).astype(float), np.concatenate(Y)
    b = np.linalg.solve(X.T @ X, X.T @ Y)
    D = lambda B, E: celdas[B, E, 1] - celdas[B, E, 0]                       # noqa: E731
    cuatro = D(1, 1) - D(0, 1) - (D(1, 0) - D(0, 0))
    return abs(b[7] - cuatro) < 1e-12 and abs(_triple(p) - (0.06 + 0.3 * 0.05)) < 1e-12, \
        f"δ̂₃ = {b[7]:.6f} = {cuatro:.6f} (cuatro cambios); sin el cuarto grupo saldría {D(1, 1) - D(0, 1) - D(1, 0):.6f}"


def _v_error_estandar():
    """El error estándar de DD contra 20 000 repeticiones de cuatro proporciones."""
    p = dict(_P0, n=400.0)
    c, t = _niveles(p)
    rng = np.random.default_rng(353)
    s = [rng.binomial(400, q, 20000) / 400 for q in (t[3], t[2], c[3], c[2])]
    d = (s[0] - s[1]) - (s[2] - s[3])
    return abs(d.std() / _ee(p) - 1) < 4 / math.sqrt(40000) and abs(d.mean() - 0.11) < 4 * d.std() / math.sqrt(20000), \
        f"desviación simulada {d.std():.5f}; fórmula {_ee(p):.5f}; media {d.mean():.4f}"


def _v_sesgo():
    """DD − τ = brecha, los dos años previos valen −2·brecha y −brecha, y sin brecha son cero en cualquier nivel."""
    peor = 0.0
    for b in (-0.04, 0.0, 0.03):
        p = dict(_P0, brecha=b, A=0.5, C=0.7, g=0.01)
        e = _eventos(p)
        peor = max(peor, abs(e[3] - p["tau"] - b), abs(e[0] + 2 * b), abs(e[1] + b), abs(e[2]))
    return peor < 1e-12, f"error máximo {peor:.1e}"


_G71 = Fuente(10540, "146", 175, "El gráfico 7.1 ilustra el método de diferencias en diferencias en el ejemplo", "la figura del método")

MODELO = Modelo(
    id="r35", nivel=12, nombre="Diferencias en diferencias: la tendencia que no se ve",
    xlabel="Año (0 = línea de base)", ylabel="Tasa de empleo",
    parametros=[
        Parametro("tau", _P0["tau"], -0.1, 0.15, 0.01, "Efecto verdadero τ", grupo="programa", unidad="proporción",
                  definicion="cuánto sube el programa la tasa de empleo del grupo tratado en el año 1"),
        Parametro("brecha", _P0["brecha"], -0.05, 0.05, 0.005, "Tendencia propia del grupo tratado", grupo="tendencias", unidad="proporción por año",
                  definicion="cuánto más crecería cada año el grupo tratado sin programa; con 0 las tendencias son paralelas"),
        Parametro("s", _P0["s"], 0.0, 1.0, 0.1, "Parte que comparte el grupo no elegible", grupo="tendencias", unidad="proporción",
                  definicion="qué parte de la tendencia propia tienen también los no elegibles de los mismos distritos (solo cuenta en la triple diferencia)"),
        Parametro("g", _P0["g"], -0.02, 0.04, 0.005, "Tendencia común", grupo="tendencias", unidad="proporción por año",
                  definicion="cambio anual que tendrían los dos grupos"),
        Parametro("A", _P0["A"], 0.4, 0.7, 0.01, "Nivel inicial de los tratados (A)", grupo="niveles", unidad="proporción", definicion="tasa de empleo del grupo tratado en el año 0"),
        Parametro("C", _P0["C"], 0.4, 0.85, 0.01, "Nivel inicial de la comparación (C)", grupo="niveles", unidad="proporción",
                  definicion="tasa de empleo del grupo de comparación en el año 0"),
        Parametro("n", _P0["n"], 100, 5000, 100, "Personas por grupo y año", grupo="muestra", unidad="personas", definicion="solo cambia el error estándar"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Un programa se aplica donde las cosas ya iban peor: si se compara el antes con el después, o a unos con otros, se mezcla "
                 "todo. ¿Qué queda al restar las dos diferencias, y de qué depende que eso sea el efecto?",
        contexto="Es uno de los métodos más usados para evaluar políticas: basta observar a dos grupos antes y después. Meyer, Viscusi y "
                 "Durbin (1995) lo usaron con las compensaciones laborales; Gruber (1994) añadió una tercera diferencia.",
        autores="Exposición y figuras de Gertler, Martínez, Premand, Rawlings y Vermeersch; regresión y triple diferencia de Wooldridge.",
        supuestos=["Sin programa, los dos grupos habrían cambiado lo mismo (tendencias iguales), salvo la brecha que se fije.",
                   "El programa no afecta al grupo de comparación.", "Las personas de cada celda son muestras independientes."],
        variables=[("A, B, C, D, E", "tasas de los dos grupos y contrafactual que supone el método"), ("DD, DDD", "estimaciones — endógenas"),
                   ("\\tau, brecha, s, g", "efecto y tendencias — exógenos")],
        ecuaciones=[
            Ecuacion("DD = (B - A) - (D - C)", "doble diferencia", "el cambio de los tratados menos el que habrían tenido de todos modos",
                     Fuente(10540, "147", 176, "En resumen, el impacto del programa se computa simplemente como la"), "s. n.", relacion="literal"),
            Ecuacion("y = \\beta_0 + \\beta_1 dB + \\delta_0 d2 + \\delta_1 d2 \\cdot dB + u", "como regresión", "δ₁, el coeficiente de la interacción, es la doble diferencia",
                     Fuente(1203, "148", 179, "where y is the outcome of interest"), "(6.52)", relacion="literal"),
            Ecuacion("\\hat\\delta_1 = (\\bar y_{B,2} - \\bar y_{B,1}) - (\\bar y_{A,2} - \\bar y_{A,1})", "δ₁ estimado", "aquí B es el grupo tratado y A el de control",
                     Fuente(1203, "148", 179, "has a very interesting interpretation"), "(6.53)", relacion="literal"),
            Ecuacion("DD = \\tau + (\\Delta_T - \\Delta_C), \\quad brecha = \\Delta_T - \\Delta_C", "si las tendencias difieren",
                     "Δ: el cambio que habría tenido cada grupo sin programa; la diferencia entra entera en la estimación",
                     Fuente(10540, "147", 176, "estimación del contrafactual se obtiene calculando el cambio en los resultados del grupo de comparación"), "s. n.", relacion="algebra",
                     pasos="B − A = τ + Δ_T, D − C = Δ_C; se resta: DD = τ + Δ_T − Δ_C, que es τ solo si las tendencias son iguales"),
            Ecuacion("y = \\beta_0 + \\beta_1dB + \\beta_2dE + \\beta_3dB \\cdot dE + \\delta_0d2 + \\delta_1d2 \\cdot dB + \\delta_2d2 \\cdot dE + \\delta_3d2 \\cdot dB \\cdot dE + u",
                     "triple diferencia", "E: elegibles; δ₃ quita además lo que cambió para los no elegibles de los mismos distritos",
                     Fuente(1203, "150", 181, "let B represent the state"), "(6.55)", relacion="literal"),
        ],
        derivacion=["B - A = \\tau + \\Delta_T, \\quad D - C = \\Delta_C",
                    "DD = \\tau + (\\Delta_T - \\Delta_C) = \\tau \\quad si \\quad \\Delta_T = \\Delta_C",
                    "E = A + (D - C), \\quad DD = B - E",
                    "año \\; k < 0: \\quad (T_k - T_0) - (C_k - C_0) = k \\cdot brecha",
                    "\\delta_3 = (\\Delta_{B,E} - \\Delta_{A,E}) - (\\Delta_{B,N} - \\Delta_{A,N}) = \\tau + (1-s)\\,brecha"],
        intuicion="El grupo de comparación hace de espejo: muestra qué habría pasado sin programa, no en nivel sino en cambio. Si los "
                  "tratados ya venían subiendo más deprisa, esa ventaja se le apunta al programa. Los años anteriores permiten ver si el "
                  "espejo está torcido.",
        equilibrio="DD = τ si y solo si la brecha es cero. La triple diferencia vale τ si los no elegibles comparten toda la "
                   "brecha (s = 1). Con tendencias paralelas, como en la base, s no cambia nada: la triple y la doble coinciden.",
        limitaciones=["El supuesto no se puede probar: se refiere a lo que no pasó. Que los años previos sean paralelos lo hace creíble, no seguro.",
                      "Si otra política llega al mismo tiempo al grupo tratado, se confunde con el programa.",
                      "Con adopción escalonada y efectos distintos, el promedio de varias DD puede engañar.",
                      "A, B, C y D son los de la obra; los años −2 y −1 no tienen cifra en ella y se dibujan rectos; n es ilustrativo."],
        evolucion="Es el panel de efectos fijos (r23) con dos grupos y dos periodos, y sus errores se agrupan (r24). Si falla el paralelismo, "
                  "control sintético (r37); si la asignación es por un umbral, r36.",
        fuentes=[_G71, Fuente(10540, "151", 180, "Una primera verificación de validez consiste en contrastar los cambios en los resultados", "los años previos"),
                 Fuente(1203, "151", 182, "The hope is that this controls for two kinds of potentially confounding trends", "la triple diferencia")],
        graficos=[FuenteGrafica("reproduce", _G71, "Gráfico 7.1", "tiempo en el horizontal y tasa de empleo en el vertical",
                                "las dos trayectorias, los puntos A a E y la tendencia del grupo de comparación trasladada"),
                  FuenteGrafica("reproduce", Fuente(10540, "151", 180, "Diferencias en diferencias cuando las tendencias de los resultados son diferentes", "tendencias distintas"),
                                "Gráfico 7.2", "tiempo en el horizontal y tasa de empleo en el vertical", "lo mismo con tendencias distintas y el contrafactual verdadero (escenario de ese nombre)")],
    ),
    escenarios=[
        Escenario("tendencias_distintas", "los tratados ya subían más deprisa (brecha = 0,05; efecto verdadero 0,06)", {"brecha": 0.05, "tau": 0.06},
                  "Los cuatro puntos del año 0 y del año 1 son los mismos y DD sigue dando 0,11, pero el impacto verdadero es menor: los años previos no son paralelos.",
                  cadena=["brecha > 0", "contrafactual verdadero por encima de E", "DD = τ + brecha", "DD sobrestima"],
                  fuente=Fuente(10540, "150", 179, "sería inválido o estaría sesgado")),
        Escenario("triple", "tendencia propia que también tienen los no elegibles (s = 1)", {"brecha": 0.05, "tau": 0.06, "s": 1.0},
                  "La doble diferencia se equivoca igual que antes, pero la triple quita lo que cambió para los no elegibles de los mismos distritos y devuelve 0,06.",
                  cadena=["no elegibles con la misma brecha", "su DD = brecha", "DDD = DD − brecha", "DDD = τ"],
                  fuente=Fuente(1203, "151", 182, "The hope is that this controls for two kinds of potentially confounding trends")),
        Escenario("sin_efecto", "el programa no hace nada, pero el grupo tratado mejora (τ = 0; brecha = 0,04)", {"tau": 0.0, "brecha": 0.04},
                  "DD atribuye 0,04 al programa: es la tendencia propia, por ejemplo un puerto nuevo en la misma zona.",
                  cadena=["τ = 0", "brecha > 0", "DD = brecha", "efecto aparente"],
                  fuente=Fuente(10540, "150", 179, "no ayudan a eliminar las diferencias entre los grupos de tratamiento y de comparación")),
        Escenario("otro_nivel", "la comparación parte del mismo nivel que los tratados (C = 0,60)", {"C": 0.60},
                  "La doble diferencia no cambia: lo que cuenta son los cambios y no los niveles. La comparación «con y sin» sí cambia de signo.",
                  cadena=["↓C", "B − D cambia de signo", "los cambios son los mismos", "DD igual"],
                  fuente=Fuente(10540, "145", 174, "Los grupos de tratamiento y comparación no tienen necesariamente que tener")),
    ],
    verificaciones=[
        Verificacion("cifras publicadas (Gertler; Stock y Watson)", _v_publicado),
        Verificacion("δ̂₁ de la regresión = doble diferencia", _v_regresion),
        Verificacion("δ̂₃ de (6.55) = diferencia de dos DD", _v_triple),
        Verificacion("error estándar por simulación", _v_error_estandar),
        Verificacion("sesgo y años previos", _v_sesgo),
    ],
)

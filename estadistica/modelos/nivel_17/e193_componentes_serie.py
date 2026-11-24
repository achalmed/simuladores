"""simuladores/estadistica/modelos/nivel_17/e193_componentes_serie.py — componentes de una serie y suavizado (sección XVII).

Las ventas trimestrales de televisores y las semanales de gasolina de Anderson, Sweeney y Williams, capítulo 18:
  Y_t = Tendencia_t × Estacional_t × Irregular_t     promedio móvil centrado → Y_t/PMC_t → índices estacionales → Y_t/índice → recta
  Y_t = Tendencia_t + Estacional_t + Irregular_t     (regresión con variables ficticias de trimestre y periodo)
  F_{t+1} = promedio de los k últimos valores        F_{t+1} = α Y_t + (1 − α) F_t
Reúne los temas e193, e194 (medias móviles y suavizado exponencial) y e195 (desestacionalización) del temario.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_TV = np.array([4.8, 4.1, 6.0, 6.5, 5.8, 5.2, 6.8, 7.4, 6.0, 5.6, 7.5, 7.8, 6.3, 5.9, 8.0, 8.4])
_GAS = np.array([17, 21, 19, 23, 18, 16, 20, 18, 22, 20, 15, 22], float)
_T = np.arange(1, 17)


def pm_centrado(y):
    """Promedio móvil de 4 trimestres, centrado: el primero corresponde al periodo 3."""
    m = np.convolve(y, np.ones(4) / 4, "valid")
    return (m[:-1] + m[1:]) / 2


def indices(y):
    """Índice de cada trimestre: la media de sus valores estacional-irregulares, a dos decimales, como la obra."""
    r = y[2:len(y) - 2] / pm_centrado(y)
    q = np.arange(2, len(y) - 2) % 4
    return np.array([r[q == k].mean() for k in range(4)]).round(2)


def recta(t, y):
    """(b0, b1) por mínimos cuadrados."""
    b1 = float(((t - t.mean()) * (y - y.mean())).sum() / ((t - t.mean()) ** 2).sum())
    return float(y.mean() - b1 * t.mean()), b1


_PMC, _IND = pm_centrado(_TV), indices(_TV)
_DES = _TV / _IND[(_T - 1) % 4]
_B0, _B1 = recta(_T, _DES)
_X = np.column_stack([np.ones(16)] + [((_T - 1) % 4 == k) * 1.0 for k in range(3)] + [_T])
_ADI = np.linalg.solve(_X.T @ _X, _X.T @ _TV)


def promedio_movil(y, k):
    """Pronósticos F_{k+1} … F_{n+1}."""
    return np.array([y[i - k:i].mean() for i in range(k, len(y) + 1)])


def exponencial(y, a):
    """Pronósticos F_2 … F_{n+1}, con F_1 = Y_1."""
    f = [y[0]]
    for v in y:
        f.append(a * v + (1 - a) * f[-1])
    return np.array(f[1:])


def _leer(p):
    return int(round(p["periodo"])), int(round(p["k"])), p["alfa"], int(round(p["vista"]))


def _resultados(p):
    t, k, a, _v = _leer(p)
    pm, se = promedio_movil(_GAS, k), exponencial(_GAS, a)
    T = _B0 + _B1 * t
    q = (t - 1) % 4
    return {"tendencia del periodo pronosticado": T, "índice de su trimestre": float(_IND[q]), "pronóstico multiplicativo": T * float(_IND[q]),
            "pronóstico aditivo": float(_ADI[0] + (_ADI[1 + q] if q < 3 else 0.0) + _ADI[4] * t),
            "CME del promedio móvil": float(((_GAS[k:] - pm[:-1]) ** 2).mean()), "pronóstico de la semana 13, promedio móvil": float(pm[-1]),
            "CME del suavizado exponencial": float(((_GAS[1:] - se[:-1]) ** 2).mean()), "pronóstico de la semana 13, exponencial": float(se[-1])}


def _curvas(p):
    t, k, a, v = _leer(p)
    r = _resultados(p)
    tt = _T.astype(float)
    if v == 0:
        return {"lineas": {"ventas de televisores": (tt, _TV, config.AZUL2), "promedio móvil centrado": (tt[2:14], _PMC, config.ROJO)},
                "anotacion": f"índices por trimestre: {', '.join(f'{i:.2f}' for i in _IND)}\npronóstico del periodo {t}: {r['pronóstico multiplicativo']:.2f}"}
    if v == 1:
        return {"lineas": {"ventas desestacionalizadas": (tt, _DES, config.AZUL2)},
                "puntos": [(float(t), r["tendencia del periodo pronosticado"], "tendencia"), (float(t), r["pronóstico multiplicativo"], "pronóstico")],
                "anotacion": f"tendencia: {_B0:.2f} + {_B1:.3f} t\nperiodo {t}: {r['tendencia del periodo pronosticado']:.2f} × {r['índice de su trimestre']:.2f} = {r['pronóstico multiplicativo']:.2f}"}
    s = np.arange(1, 13).astype(float)
    if v == 2:
        return {"lineas": {"ventas de gasolina": (s, _GAS, config.AZUL2), "promedio móvil": (np.arange(k + 1, 14).astype(float), promedio_movil(_GAS, k), config.ROJO)},
                "anotacion": f"k = {k}:  CME = {r['CME del promedio móvil']:.2f}\nsemana 13: {r['pronóstico de la semana 13, promedio móvil']:.2f}"}
    return {"lineas": {"ventas de gasolina": (s, _GAS, config.AZUL2), "suavizado exponencial": (np.arange(2, 14).astype(float), exponencial(_GAS, a), config.ROJO)},
            "anotacion": f"α = {a:g}:  CME = {r['CME del suavizado exponencial']:.2f}\nsemana 13: {r['pronóstico de la semana 13, exponencial']:.2f}"}


def _ecuaciones_calibradas(p):
    t, k, a, _v = _leer(p)
    r = _resultados(p)
    return [f"T_{{{t}}} = {_B0:.3f} + {_B1:.4f}\\,({t}) = {r['tendencia del periodo pronosticado']:.3f}, \\qquad \\hat Y_{{{t}}} = {r['tendencia del periodo pronosticado']:.3f}\\,({r['índice de su trimestre']:.2f}) = {r['pronóstico multiplicativo']:.3f}",
            f"\\hat Y_{{{t}}} = {_ADI[0]:.2f} {_ADI[1]:+.2f}\\,Qtr1 {_ADI[2]:+.2f}\\,Qtr2 {_ADI[3]:+.3f}\\,Qtr3 {_ADI[4]:+.3f}\\,({t}) = {r['pronóstico aditivo']:.2f}",
            f"F_{{13}} = \\frac{{1}}{{{k}}}\\,\\sum_{{i={13 - k}}}^{{12}} Y_i = {r['pronóstico de la semana 13, promedio móvil']:.3f}",
            f"F_{{t+1}} = {a:g}\\,Y_t + {1 - a:g}\\,F_t \\quad \\Rightarrow \\quad F_{{13}} = {r['pronóstico de la semana 13, exponencial']:.3f}"]


_P0 = {"vista": 0.0, "periodo": 17.0, "k": 3.0, "alfa": 0.2}


def _v_descomposicion():
    """Tablas 18.21 a 18.25: promedios centrados, índices 0,93, 0,84, 1,09 y 1,14, recta 5,105 + 0,1476 t y los cuatro pronósticos."""
    tab = [5.475, 5.738, 5.975, 6.188, 6.325, 6.4, 6.538, 6.675, 6.763, 6.838, 6.938, 7.075]
    des = [5.16, 4.88, 5.50, 5.70, 6.24, 6.19, 6.24, 6.49, 6.45, 6.67, 6.88, 6.84, 6.77, 7.02, 7.34, 7.37]
    f = [_resultados(dict(_P0, periodo=float(t)))["pronóstico multiplicativo"] for t in (17, 18, 19, 20)]
    ok = np.abs(_PMC - tab).max() < 6e-4 and np.array_equal(_IND, [.93, .84, 1.09, 1.14]) and np.abs(_DES - des).max() < 0.0051
    ok = ok and abs(_B0 - 5.1050) < 6e-5 and abs(_B1 - 0.14760) < 6e-6 and np.abs(np.array(f) - [7.083, 6.522, 8.624, 9.188]).max() < 0.005
    return bool(ok), f"recta {_B0:.4f} + {_B1:.5f} t y pronósticos {', '.join(f'{v:.3f}' for v in f)} (publicados 7,083, 6,522, 8,624 y 9,188)"


def _v_aditivo():
    """(18.12): 6,07 − 1,36 Qtr1 − 2,03 Qtr2 − 0,304 Qtr3 + 0,146 t, y pronósticos 7,19, 6,67, 8,54 y 8,99."""
    f = [_resultados(dict(_P0, periodo=float(t)))["pronóstico aditivo"] for t in (17, 18, 19, 20)]
    ok = np.abs(_ADI - [6.0688, -1.3631, -2.0337, -0.3044, 0.14562]).max() < 6e-5 and np.abs(np.array(f) - [7.19, 6.67, 8.54, 8.99]).max() < 0.02
    return bool(ok), f"coeficientes {', '.join(f'{v:.4f}' for v in _ADI)}; pronósticos {', '.join(f'{v:.2f}' for v in f)}"


def _v_gasolina():
    """Tablas 18.9 a 18.11: CME de 10,22 (k = 3), 16,27 (k = 1) y 6,79 (k = 6, el menor); 8,98 con α = 0,2 y 9,35 con 0,3; F₁₃ = 19 y 19,18."""
    c = {k: _resultados(dict(_P0, k=float(k)))["CME del promedio móvil"] for k in range(1, 7)}
    e = {a: _resultados(dict(_P0, alfa=a)) for a in (0.2, 0.3)}
    ok = abs(c[3] - 10.22) < 0.005 and abs(c[1] - 16.27) < 0.005 and abs(c[6] - 6.79) < 0.005 and min(c, key=c.get) == 6
    ok = ok and abs(e[0.2]["CME del suavizado exponencial"] - 8.98) < 0.005 and abs(e[0.3]["CME del suavizado exponencial"] - 9.35) < 0.005
    ok = ok and abs(e[0.2]["pronóstico de la semana 13, exponencial"] - 19.18) < 0.006 and _resultados(_P0)["pronóstico de la semana 13, promedio móvil"] == 19
    return bool(ok), f"CME {c[1]:.2f}, {c[3]:.2f} y {c[6]:.2f} con k = 1, 3 y 6; {e[0.2]['CME del suavizado exponencial']:.2f} y {e[0.3]['CME del suavizado exponencial']:.2f} con α = 0,2 y 0,3"


def _v_centrado():
    """El promedio centrado quita del todo una estacionalidad fija: sobre T·S con T lineal deja la tendencia salvo un término de orden b·S."""
    t = np.arange(1, 41).astype(float)
    S = np.array([0.93, 0.84, 1.09, 1.14])
    S = S / S.mean()
    plano = pm_centrado(6.0 * S[np.arange(40) % 4])
    tend = pm_centrado(5 + 0.15 * t)
    ind = indices((5 + 0.15 * t) * S[np.arange(40) % 4])
    return np.allclose(plano, 6.0, atol=1e-12) and np.allclose(tend, 5 + 0.15 * t[2:38], atol=1e-12) and np.abs(ind - S).max() < 0.02, \
        f"serie plana con estación: sale 6 exacto; recta: sale la recta; índices recuperados {', '.join(f'{v:.2f}' for v in ind)} (verdad {', '.join(f'{v:.3f}' for v in S)})"


def _v_pesos():
    """El suavizado exponencial es un promedio de todo el pasado con pesos α(1 − α)^j que suman 1; con α = 1 es repetir el último valor."""
    peor = 0.0
    for a in (0.1, 0.2, 0.7):
        n = 12
        w = [a * (1 - a) ** (n - 1 - i) for i in range(1, n)]
        w = np.array([(1 - a) ** (n - 1)] + w)                       # el peso de Y_1 incluye el arranque F_1 = Y_1
        peor = max(peor, abs(w.sum() - 1), abs(w @ _GAS - exponencial(_GAS, a)[-1]))
    uno = exponencial(_GAS, 1.0)
    return peor < 1e-12 and np.array_equal(uno, _GAS), f"pesos de suma 1 y mismo F₁₃ (error {peor:.0e}); con α = 1, F_(t+1) = Y_t"


MODELO = Modelo(
    id="e193", nivel=17, nombre="Componentes de una serie y suavizado",
    xlabel="Trimestre (o semana)", ylabel="Ventas (miles)",
    parametros=[
        Parametro("vista", _P0["vista"], 0, 3, 1, "Gráfico (0, 1 televisores; 2, 3 gasolina)", grupo="gráfico", unidad="",
                  definicion="0: serie y promedio centrado; 1: serie desestacionalizada y pronóstico; 2: promedio móvil; 3: suavizado exponencial"),
        Parametro("periodo", _P0["periodo"], 17, 20, 1, "Trimestre que se pronostica", grupo="televisores", unidad="trimestre", definicion="periodo del año 5: 17 es el primer trimestre y 20, el cuarto"),
        Parametro("k", _P0["k"], 1, 6, 1, "Orden del promedio móvil k", grupo="gasolina", unidad="semanas", definicion="cuántas semanas recientes se promedian"),
        Parametro("alfa", _P0["alfa"], 0.05, 1.0, 0.05, "Constante de suavizamiento α", grupo="gasolina", unidad="", definicion="peso de la última observación en el suavizado exponencial"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Una serie sube y baja cada año: ¿cuánto es tendencia, cuánto estación y cuánto azar, y cómo se pronostica lo que sigue?",
        contexto="Separar la serie en tendencia, estación e irregular permite comparar trimestres distintos y proyectar. Si la serie no tiene ni tendencia ni estación, basta con "
                 "suavizar el azar promediando los últimos valores.",
        autores="Exposición y datos de Anderson, Sweeney y Williams (2012), capítulo 18.",
        supuestos=["La estación se repite igual cada año (en proporción, en el modelo multiplicativo).", "La tendencia es una recta.", "La serie de gasolina no tiene tendencia ni estación."],
        variables=[("Y_t", "ventas del periodo t — dato"), ("Tendencia_t, Estacional_t, Irregular_t", "componentes — endógenos"), ("F_t", "pronóstico — endógeno"),
                   ("k, α", "orden del promedio y constante de suavizamiento — exógenos")],
        ecuaciones=[
            Ecuacion("Y_t = Tendencia_t \\times Estacional_t \\times Irregular_t", "modelo multiplicativo", "la estación y el azar se miden en proporción de la tendencia",
                     Fuente(896, "830", 864, "Un modelo de descomposición multiplicativa toma la siguiente forma", "modelo"), "(18.14)", relacion="literal"),
            Ecuacion("\\frac{Y_t}{Tendencia_t} = Estacional_t \\times Irregular_t", "valor sin tendencia", "dividir entre el promedio centrado deja estación y azar; la media por trimestre quita el azar",
                     Fuente(896, "831", 865, "Al dividir cada lado de esta ecuación", "valor sin tendencia"), "s. n.", relacion="literal"),
            Ecuacion("T_t = b_0 + b_1\\,t", "tendencia", "se ajusta a la serie desestacionalizada",
                     Fuente(896, "834", 868, "Recuerde que para una tendencia lineal la ecuación de regresión estimada puede expresarse", "tendencia"), "s. n.", relacion="literal"),
            Ecuacion("\\hat Y_t = b_0 + b_1\\,Qtr1 + b_2\\,Qtr2 + b_3\\,Qtr3 + b_4\\,t", "modelo aditivo por regresión", "cada trimestre suma o resta una cantidad fija a la tendencia",
                     Fuente(896, "823", 857, "La forma general de la ecuación de regresión múltiple estimada para modelar tanto los", "modelo aditivo"), "s. n.", relacion="literal"),
            Ecuacion("F_{t+1} = \\frac{Y_t + Y_{t-1} + \\dots + Y_{t-k+1}}{k}", "promedio móvil de orden k", "el pronóstico es la media de los k valores más recientes",
                     Fuente(896, "797", 831, "un pronóstico de promedio móvil de orden k es el siguiente", "promedio móvil"), "(18.1)", relacion="literal"),
            Ecuacion("F_{t+1} = \\alpha\\,Y_t + (1-\\alpha)\\,F_t", "suavizado exponencial", "el nuevo pronóstico mezcla lo último observado y lo que se pronosticaba",
                     Fuente(896, "800", 834, "La ecuación de suavizamiento exponencial es la", "suavizado"), "(18.2)", relacion="literal"),
            Ecuacion("F_{t+1} = F_t + \\alpha\\,(Y_t - F_t)", "corrección del error", "el pronóstico se ajusta una fracción del último error",
                     Fuente(896, "802", 836, "el nuevo pronóstico Ft", "corrección"), "(18.3)", relacion="literal")],
        derivacion=["PMC_t = \\frac{1}{2}\\left(\\frac{Y_{t-2} + Y_{t-1} + Y_t + Y_{t+1}}{4} + \\frac{Y_{t-1} + Y_t + Y_{t+1} + Y_{t+2}}{4}\\right) \\approx Tendencia_t",
                    "\\frac{Y_t}{PMC_t} \\approx Estacional_t \\times Irregular_t \\quad \\Rightarrow \\quad \\text{índice del trimestre} = \\text{media de sus valores}",
                    "\\frac{Y_t}{Estacional_t} = Tendencia_t \\times Irregular_t \\quad \\Rightarrow \\quad T_t = b_0 + b_1\\,t",
                    "\\hat Y_t = T_t \\times Estacional_t",
                    "F_4 = \\alpha\\,Y_3 + \\alpha\\,(1-\\alpha)\\,Y_2 + (1-\\alpha)^2\\,Y_1"],
        intuicion="El promedio de un año entero contiene una vez cada estación y por eso la cancela. Lo que queda al dividir es la estación. En la serie sin patrón, un k grande o un α "
                  "pequeño suaviza más y reacciona menos.",
        equilibrio="El mejor k o el mejor α es el que da el menor cuadrado medio del error con los datos pasados; nada asegura que lo sea con los futuros.",
        limitaciones=["Se supone que la estación no cambia de un año a otro.", "El promedio centrado pierde los dos primeros y los dos últimos trimestres.",
                      "Los índices van a dos decimales, como en la obra: con más cifras la recta cambia en el tercer decimal.", "Son pocos datos para comparar métodos."],
        evolucion="Cuando el azar de hoy depende del de ayer hacen falta los procesos autorregresivos (e199). La recta de tendencia es una regresión simple (e137 da su intervalo de "
                  "predicción).",
        fuentes=[Fuente(896, "832", 866, "Al número 1.09 se le conoce como índice estacional para el tercer trimestre", "índice"),
                 Fuente(896, "836", 870, "El último paso para obtener un pronóstico", "pronóstico"),
                 Fuente(896, "799", 833, "que el valor mínimo del CME corresponde a un promedio móvil de orden k", "el mejor k"),
                 Fuente(896, "830", 864, "Un modelo aditivo es apropiado en situaciones en las que", "aditivo o multiplicativo")],
        graficos=[FuenteGrafica("reproduce", Fuente(896, "833", 867, "Serie de tiempo de las ventas trimestrales de televisores y su promedio móvil", "serie y promedio centrado"),
                                "FIGURA 18.20", "trimestre en el horizontal y ventas en el vertical", "la serie y su promedio móvil centrado"),
                  FuenteGrafica("reproduce", Fuente(896, "835", 869, "Valores desestacionalizados de la serie de tiempo de ventas de televisores", "serie desestacionalizada"),
                                "FIGURA 18.21", "trimestre en el horizontal y ventas desestacionalizadas en el vertical", "la serie desestacionalizada; se añaden los puntos de la tendencia y del pronóstico del periodo elegido"),
                  FuenteGrafica("reproduce", Fuente(896, "799", 833, "Gráfica de series de tiempo de las ventas de gasolina y pronósticos del promedio", "promedio móvil"),
                                "FIGURA 18.7", "semana en el horizontal y ventas en el vertical", "la serie y los pronósticos del promedio móvil (la obra, con k = 3); se añade el de la semana 13"),
                  FuenteGrafica("reproduce", Fuente(896, "803", 837, "Series de tiempo real y pronosticada de las ventas de gasolina con constante", "suavizado exponencial"),
                                "FIGURA 18.8", "semana en el horizontal y ventas en el vertical", "la serie y los pronósticos del suavizado exponencial (la obra, con α = 0,2); se añade el de la semana 13")],
    ),
    escenarios=[
        Escenario("desestacionalizada", "la serie sin estación y el pronóstico del trimestre 20", {"vista": 1.0, "periodo": 20.0},
                  "Sin la estación se ve una recta que sube 148 televisores por trimestre. Para el cuarto trimestre del año 5 la tendencia es 8,06 y con el índice 1,14 el pronóstico es 9,18 (9,19 con la recta redondeada de la obra).",
                  cadena=["se divide entre el índice", "queda tendencia y azar", "recta 5,10 + 0,148 t", "se multiplica por el índice del trimestre"],
                  fuente=Fuente(896, "836", 870, "La pendiente de 0.148 indica que en los últimos 16 trimestres", "pronóstico")),
        Escenario("promedio_de_tres", "gasolina: promedio de las tres últimas semanas", {"vista": 2.0},
                  "El promedio de tres semanas sigue la serie con retraso y suaviza el azar: el CME es 10,22, mejor que repetir el último valor (16,27).",
                  cadena=["se promedian tres semanas", "el azar se compensa", "↓ CME", "el pronóstico va con retraso"],
                  fuente=Fuente(896, "798", 832, "Observe cómo la gráfica de los pronósticos por promedio móvil ha tendido a", "k = 3")),
        Escenario("promedio_de_seis", "gasolina: promedio de las seis últimas semanas", {"vista": 2.0, "k": 6.0},
                  "Con seis semanas el pronóstico es casi plano y el CME baja a 6,79, el menor de los que se comparan.",
                  cadena=["↑k", "más suave", "↓ CME con esta serie", "reaccionaría tarde a un cambio de nivel"],
                  fuente=Fuente(896, "799", 833, "que el valor mínimo del CME corresponde a un promedio móvil de orden k", "k = 6")),
        Escenario("exponencial", "gasolina: suavizado exponencial con α = 0,3", {"vista": 3.0, "alfa": 0.3},
                  "Dar más peso a lo último empeora un poco: el CME pasa de 8,98 (α = 0,2) a 9,35, porque lo último es sobre todo azar.",
                  cadena=["↑α", "el pronóstico persigue el último valor", "persigue también su azar", "↑ CME"],
                  fuente=Fuente(896, "803", 837, "Los resultados del suavizamiento exponencial con", "α = 0,3")),
    ],
    verificaciones=[
        Verificacion("televisores: índices, recta y pronósticos publicados", _v_descomposicion),
        Verificacion("modelo aditivo (18.12)", _v_aditivo),
        Verificacion("gasolina: CME y pronósticos publicados", _v_gasolina),
        Verificacion("el promedio centrado quita la estación", _v_centrado),
        Verificacion("pesos del suavizado exponencial", _v_pesos),
    ],
)

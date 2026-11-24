"""simuladores/estadistica/modelos/nivel_02/e21_media_geometrica.py — la media geométrica (sección II, tema 21).

El promedio correcto para tasas de crecimiento, factores y razones. La media
aritmética (e17) suma; la geométrica MULTIPLICA: GM = (∏xᵢ)^{1/n} = exp(media
de los logaritmos). Su caso estrella es el crecimiento compuesto: +50% seguido
de −50% NO deja igual (la media aritmética diría 0% de cambio), deja una
PÉRDIDA del 25%, 13.4% por período —y la media geométrica lo acierta—. El modelo
muestra el costo de la volatilidad: subir y bajar lo mismo deja siempre por
debajo (GM ≤ AM, la desigualdad de las medias), y el hueco crece con la
volatilidad.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _factores(r):
    return np.array([1.0 + r, 1.0 - r])              # +r y −r cada período


def _gm(x):
    return float(np.exp(np.mean(np.log(x))))         # exp(media de logs) = (∏x)^{1/n}


def _curvas(p):
    r = p["r"]
    grid = np.linspace(0.0, 0.9, 180)
    gm = np.array([_gm(_factores(rr)) for rr in grid])
    hay = "= 1 (sin volatilidad)" if r < 1e-9 else "< 1 (hay pérdida)"
    return {"lineas": {"media aritmética de los factores (= 1)": (grid, np.ones(len(grid)), config.GRIS),
                       "media geométrica (crecimiento real)": (grid, gm, config.AZUL2)},
            "puntos": [(r, _gm(_factores(r)), f"volatilidad ±{r*100:.0f}% → GM {_gm(_factores(r)):.3f}")],
            "anotacion": (f"factores [1+{r:.2f}, 1−{r:.2f}]: media aritmética = 1\n"
                          f"media geométrica = √((1+r)(1−r)) = {_gm(_factores(r)):.3f} {hay}\n"
                          "GM ≤ AM (desigualdad de medias); el hueco es el costo de la volatilidad")}


def _resultados(p):
    r = p["r"]
    x = _factores(r)
    gm = _gm(x)
    return {"volatilidad ±r": r,
            "media aritmética de factores": float(x.mean()),
            "media geométrica de factores": gm,
            "crecimiento compuesto real por período (%)": (gm - 1) * 100,
            "hueco AM − GM (volatility drag)": float(x.mean()) - gm,
            "resultado tras 2 períodos (∏ factores)": float(np.prod(x))}


def _ecuaciones_calibradas(p):
    r = p["r"]
    x = _factores(r)
    return [f"\\bar x_g = (x_1 x_2)^{{1/2}} = ({x[0]:.2f} \\times {x[1]:.2f})^{{1/2}} = {_gm(x):.3f}",
            f"\\frac{{{x[0]:.2f} + {x[1]:.2f}}}{{2}} = {float(x.mean()):.2f} \\geq {_gm(x):.3f}\\ \\text{{(igualdad solo si no hay volatilidad)}}"]


_P0 = {"r": 0.5}


def _v_formula_log():
    x = _factores(0.5)
    gm_prod = float(np.prod(x) ** (1 / len(x)))
    gm_log = _gm(x)
    return abs(gm_prod - gm_log) < 1e-12, \
        (f"la media geométrica = (∏xᵢ)^(1/n) = exp(media de los logs) = {gm_log:.3f}: multiplicar y sacar raíz "
         "n-ésima equivale a promediar en escala logarítmica — por eso es el promedio natural de razones y tasas")


def _v_am_mayor_gm():
    valores = [(float(_factores(r).mean()), _gm(_factores(r))) for r in (0.0, 0.3, 0.6, 0.9)]
    ok = all(am >= gm - 1e-12 for am, gm in valores) and valores[0][0] == valores[0][1]
    return ok, \
        (f"AM ≥ GM SIEMPRE (desigualdad de las medias), con igualdad solo si todos los valores son iguales "
         f"(r=0): {valores[-1][0]:.2f} ≥ {valores[-1][1]:.3f} — la volatilidad cuesta")


def _v_compuesto():
    r = 0.5
    x = _factores(r)
    return abs(_gm(x) ** len(x) - float(np.prod(x))) < 1e-12, \
        (f"la GM da el crecimiento COMPUESTO correcto: GM^n = ∏factores = {float(np.prod(x)):.3f}. Crecer al "
         "ritmo constante GM cada período llega al mismo lugar que la secuencia real — lo que la AM no cumple")


def _v_ejemplo_50():
    x = _factores(0.5)                                # +50% y −50%
    am, gm = float(x.mean()), _gm(x)
    return abs(am - 1.0) < 1e-9 and gm < 0.9, \
        (f"+50% y luego −50%: la media aritmética de los factores es {am:.2f} (¡parece 'sin cambio'!), pero la "
         f"geométrica es {gm:.3f} — una PÉRDIDA del {(1-gm)*100:.1f}% por período (25% en dos). Subir y bajar lo mismo deja abajo")


MODELO = Modelo(
    id="e21", nivel=2,
    nombre="La media geométrica",
    xlabel="volatilidad por período  (±r)", ylabel="factor de crecimiento",
    parametros=[
        Parametro("r", _P0["r"], 0.0, 0.9, 0.05, "Volatilidad por período (±r)",
                  grupo="descriptiva", definicion="subir y bajar ±r cada período; a más volatilidad, mayor la brecha AM−GM"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si algo sube 50% y luego baja 50%, ¿volviste al inicio? (No.) ¿Cuál es el promedio correcto de tasas de crecimiento?",
        variables=[("xᵢ", "factores de crecimiento (1+tasa), razones, índices"),
                   ("GM", "media geométrica = (∏xᵢ)^{1/n} = exp(media de logs)"),
                   ("AM − GM", "cuánto cuesta la volatilidad")],
        derivacion=["\\text{crecer } n \\text{ períodos multiplica: total} = \\prod x_i; \\text{ el factor constante equivalente } g \\text{ cumple } g^n = \\prod x_i",
                    "\\Rightarrow g = \\left(\\prod x_i\\right)^{1/n} = \\bar x_g = \\exp\\!\\left(\\tfrac{1}{n}\\sum \\ln x_i\\right)",
                    "(x-y)^2 \\geq 0 \\;\\Rightarrow\\; (x+y)^2 \\geq 4xy \\;\\Rightarrow\\; \\frac{x+y}{2} \\geq \\sqrt{xy}",
                    "x = 1+r,\\; y = 1-r: \\quad 1 \\geq \\sqrt{(1+r)(1-r)} = \\sqrt{1-r^2}"],
        contexto=("La media geométrica es el promedio que la aritmética no puede dar: el de las cosas que "
                  "se MULTIPLICAN en vez de sumarse —tasas de crecimiento, factores, razones, rendimientos "
                  "compuestos—. El ejemplo: si una inversión sube 50% un año y baja 50% al siguiente, la "
                  "media aritmética de '+50% y −50%' da 0% y sugiere que quedaste igual. Pero 100 sube a "
                  "150 y 150 baja a 75: perdiste el 25%. La media aritmética engaña porque el crecimiento "
                  "se COMPONE (multiplica), no se acumula (suma). La media geométrica es el factor "
                  "constante que, aplicado cada período, llega al mismo lugar que la secuencia real: aquí "
                  "0,866, una pérdida del 13,4% por período. Equivale a promediar en escala logarítmica (GM "
                  "= exp de la media de los logaritmos), porque el logaritmo convierte el producto en suma. "
                  "De aquí sale la DESIGUALDAD DE LAS MEDIAS: la geométrica nunca supera a la aritmética, "
                  "con igualdad solo si los valores son iguales. La diferencia AM − GM es el costo de la "
                  "VOLATILIDAD: cuanto más oscilan los dos factores alrededor de 1, más se aleja el "
                  "crecimiento real del promedio ingenuo. Por eso la tasa media de crecimiento se calcula "
                  "con la media geométrica."),
        autores=("Las obras citadas: Newbold, Carlson y Thorne (2008), para el crecimiento medio de varios "
                 "periodos; Blitzstein y Hwang (2019), para la desigualdad; Pérez López, para su uso con "
                 "tasas y números índices."),
        supuestos=[
            "Datos POSITIVOS (xᵢ > 0): con un cero la media geométrica se anula y con negativos puede quedar indeterminada (Pérez López).",
            "Apropiada para cantidades MULTIPLICATIVAS (tasas, factores, razones): para cantidades aditivas, la media correcta es la aritmética.",
            "Los factores son de la forma (1 + tasa): un crecimiento de +r es el factor 1+r, una caída de −r es 1−r.",
        ],
        ecuaciones=[
            Ecuacion("\\bar x_g = \\sqrt[n]{x_1 x_2 \\cdots x_n} = (x_1 x_2 \\cdots x_n)^{1/n}", "media geométrica",
                     "la raíz n-ésima del producto: el factor constante que lleva al mismo lugar",
                     Fuente(715, "81", 105, "La media geométrica se utiliza para hallar el crecimiento medio de varios periodos", "la media geométrica"), "(3.25)", relacion="literal"),
            Ecuacion("\\frac{x+y}{2} \\geq \\sqrt{x\\,y}", "desigualdad de las medias",
                     "la geométrica nunca supera a la aritmética; se sigue de (x−y)² ≥ 0, y solo se igualan si x = y",
                     Fuente(9802, "43", 60, "The famous arithmetic mean-geometric mean inequality says that for", "la desigualdad AM-GM"), "s. n.", relacion="literal")],
        intuicion=("La media geométrica es la que 've' la composición; la aritmética la ignora y por eso "
                   "engaña con tasas. Un fondo que gana 'en promedio 10% anual' (aritmético) con un año de "
                   "+40% y otro de −20% rinde, compuesto, 5,8% al año (√(1,4·0,8) = 1,058), menos que un "
                   "fondo estable al 8%. La oscilación no es solo un riesgo: baja el crecimiento compuesto. "
                   "La misma idea aparece cada vez que algo se multiplica período a período: poblaciones, "
                   "precios, deudas."),
        equilibrio=("La media geométrica es única (para datos positivos) y siempre "
                    "≤ la aritmética, con igualdad solo si todos los valores "
                    "coinciden. GM^n reproduce el producto total (crecimiento "
                    "compuesto exacto). Aquí el hueco AM − GM = 1 − √(1 − r²) crece con "
                    "r: es el costo de la volatilidad."),
        limitaciones=[
            "Solo para datos positivos: un cero la anula y los negativos pueden indeterminarla — no sirve para variables que pueden ser negativas.",
            "Menos intuitiva: la tentación es promediar las tasas con la aritmética, que da otra cosa (Newbold y otros, p. 82).",
            "Como todas las medias, resume: no dice nada de la trayectoria ni del riesgo por sí sola (aunque la brecha AM−GM ya informa de la volatilidad).",
        ],
        evolucion=("Completa la familia de promedios con la media aritmética (e17, "
                   "para sumar) y la armónica (e22, para razones inversas), unidas "
                   "por la desigualdad HM ≤ GM ≤ AM. Su escala logarítmica anticipa "
                   "la transformación log (e142, para linealizar y estabilizar "
                   "varianza) y la distribución lognormal (e59). En economía es el "
                   "promedio del crecimiento compuesto (macro/m26, macro/m64)."),
        fuentes=[Fuente(715, "82", 106, "es incorrecto porque no tiene en cuenta el efecto compuesto del crecimiento",
                        "la media aritmética de las tasas no es la tasa media"),
                 Fuente(608, "77", 85, "variables tales como porcentajes, tasas, números índices",
                        "cuándo se usa la media geométrica")],
        graficos=[FuenteGrafica("deriva", Fuente(715, "81", 105, "La media geométrica se utiliza para hallar el crecimiento medio de varios periodos",
                                           "la media geométrica"),
                                "(3.25)", ejes="volatilidad ±r (x) y media de los factores (y)",
                                como="la media geométrica de 1 + r y 1 − r por la ecuación 3.25 y su media aritmética, que es 1",
                                busqueda=[715, 896, 723, 11084, 11085, 608])],
    ),
    escenarios=[
        Escenario("estable", "sin volatilidad (r = 0): GM = AM",
                  {"r": 0.0},
                  "sin oscilación, todos los factores son iguales (1) y la "
                  "geométrica coincide con la aritmética: la desigualdad GM ≤ AM se "
                  "vuelve igualdad. La volatilidad cero no tiene costo.",
                  cadena=["volatilidad r = 0 (factores constantes)", "todos los factores iguales",
                          "GM = AM (igualdad en la desigualdad de medias)", "sin volatilidad, sin costo"],
                  fuente=Fuente(9802, "43", 60, "This inequality follows from adding 4xy to both sides of", "con x = y la diferencia (x − y)² es cero")),
        Escenario("volatil", "mucha volatilidad (r = 0.8): gran pérdida",
                  {"r": 0.8},
                  "con oscilaciones de ±80%, la media aritmética sigue diciendo 1 "
                  "('sin cambio'), pero la geométrica cae a 0.6: subir y bajar 80% "
                  "pierde el 40% del capital por período (el 64% en dos: 1,8 × 0,2 = 0,36).",
                  cadena=["volatilidad r = 0.8 (±80% por período)", "AM de factores = 1 (engaña)",
                          "GM = √(1−0.64) = 0.6 (pérdida del 40% por período)", "tras dos períodos queda el 36%"],
                  fuente=Fuente(715, "82", 106, "es incorrecto porque no tiene en cuenta el efecto compuesto del crecimiento", "el efecto compuesto que la media aritmética ignora")),
    ],
    verificaciones=[
        Verificacion("GM = (∏xᵢ)^(1/n) = exp(media de logs)", _v_formula_log),
        Verificacion("AM ≥ GM siempre (desigualdad de las medias)", _v_am_mayor_gm),
        Verificacion("GM^n reproduce el crecimiento compuesto", _v_compuesto),
        Verificacion("+50%/−50%: AM engaña (1), GM acierta (pérdida)", _v_ejemplo_50),
    ],
    notas="Media geométrica GM=(∏xᵢ)^(1/n)=exp(media de logs): el promedio de tasas/factores multiplicativos. +50%/−50% no vuelve al inicio (pierde 25%, 13.4% por período); la GM lo acierta, la AM no. GM≤AM (desigualdad de medias); la brecha es el costo de la volatilidad. Solo datos positivos.",
)

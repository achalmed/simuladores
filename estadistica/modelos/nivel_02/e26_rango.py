"""simuladores/estadistica/modelos/nivel_02/e26_rango.py — el rango (sección II, tema 26).

La medida de dispersión más simple: rango = máximo − mínimo. Se calcula de un
vistazo, pero tiene dos defectos graves que este modelo hace visibles. Primero,
NO es robusto: depende SOLO de los dos valores extremos, así que un único
atípico lo cambia por completo (punto de ruptura 0%). Segundo, y menos obvio,
CRECE con el tamaño de la muestra: cuantos más datos observas, más chances hay
de ver un valor muy alto o muy bajo, así que el rango se estira sin parar —a
diferencia del IQR (e23) o la desviación (e27), que se estabilizan—. Las dos curvas son
exactas (integrales de los estadísticos de orden), no simuladas. Por eso el
rango describe el peor caso observado, no la dispersión típica.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos import _distribuciones as D
import config

_MU, _SIGMA = 50.0, 10.0                             # población normal
_Z = np.linspace(-9.0, 9.0, 3601)                    # malla de integración, en desviaciones
_FZ, _CZ = D.cdf_normal(_Z), D.cdf_normal(-_Z)       # F y 1 − F, las dos precisas en su cola
_LFZ, _LCZ, _LPHI = np.log(_FZ), np.log(_CZ), np.log(D.normal(_Z))


def _integrar(y):
    return float(np.sum(y[1:] + y[:-1]) * (_Z[1] - _Z[0]) / 2)


@lru_cache(maxsize=512)
def _rango_esperado(n):
    """E[máx − mín] de n datos normales: σ ∫ [1 − F(z)ⁿ − (1 − F(z))ⁿ] dz (exacto, sin simular)."""
    return _SIGMA * _integrar(1 - np.exp(n * _LFZ) - np.exp(n * _LCZ))


def _orden_esperado(n, k):
    """E[Z₍ₖ₎], la esperanza del k-ésimo estadístico de orden de n normales estándar."""
    ln = math.lgamma(n + 1) - math.lgamma(k) - math.lgamma(n - k + 1)
    return _integrar(_Z * np.exp(ln + (k - 1) * _LFZ + (n - k) * _LCZ + _LPHI))


@lru_cache(maxsize=512)
def _iqr_esperado(n):
    """E[IQR] con la convención de cuartiles de e23: posición 1 + (n−1)·0,75, interpolada."""
    h = (n - 1) * 0.75
    k = int(math.floor(h))
    f = h - k
    q3 = (1 - f) * _orden_esperado(n, k + 1) + (f * _orden_esperado(n, k + 2) if f > 1e-12 else 0.0)
    return 2 * _SIGMA * q3                           # por simetría, E[Q1] = −E[Q3]


def _simulado(n, reps=4000, semilla=2024):
    """(rangos, IQR) de reps muestras de tamaño n: el contraste de las integrales (solo en las verificaciones)."""
    m = np.random.default_rng(semilla).normal(_MU, _SIGMA, size=(reps, int(n)))
    return m.max(axis=1) - m.min(axis=1), np.percentile(m, 75, axis=1) - np.percentile(m, 25, axis=1)


def _curvas(p):
    ns = np.array([2, 5, 10, 20, 50, 100, 200, 400])
    rangos = np.array([_rango_esperado(int(n)) for n in ns])
    iqrs = np.array([_iqr_esperado(int(n)) for n in ns])
    n0 = int(p["n"])
    r0, i0 = _rango_esperado(n0), _iqr_esperado(n0)
    return {"lineas": {"rango medio (máx − mín): CRECE con n": (ns, rangos, config.ROJO),
                       "IQR medio (50% central): se ESTABILIZA": (ns, iqrs, config.AZUL2)},
            "puntos": [(n0, r0, f"n={n0} → rango {r0:.1f}")],
            "anotacion": (f"población normal, σ = 10 (n = {n0})\n"
                          f"rango medio = {r0:.1f} (sigue subiendo con n)\n"
                          f"IQR medio = {i0:.1f} (tiende a 1.35·σ): el rango depende de n, el IQR casi no")}


def _resultados(p):
    n0 = int(p["n"])
    r0, i0 = _rango_esperado(n0), _iqr_esperado(n0)
    r_chico = _rango_esperado(10)
    r_grande = _rango_esperado(400)
    return {"tamaño de muestra n": float(n0),
            "rango medio (máx − mín)": r0,
            "IQR medio (comparación, estable)": i0,
            "rango medio / σ (constante d₂)": r0 / _SIGMA,
            "rango con n=10 (chico)": r_chico,
            "rango con n=400 (grande)": r_grande,
            "cuánto crece el rango de n=10 a n=400": r_grande - r_chico}


def _ecuaciones_calibradas(p):
    n0 = int(p["n"])
    r0, i0 = _rango_esperado(n0), _iqr_esperado(n0)
    return [f"x_{{\\max}} - x_{{\\min}}:\\quad E[\\mathrm{{rango}}] = \\sigma \\int [\\,1 - F(z)^{{{n0}}} - (1-F(z))^{{{n0}}}\\,]\\,dz = {r0:.1f}",
            f"\\frac{{E[\\mathrm{{rango}}]}}{{\\sigma}} = {r0/_SIGMA:.2f}\\ (n = {n0});\\quad \\text{{tabla 2.6: }} c(5) = 2.5,\\; c(10) = 3,\\; c(25) = 4",
            f"E[\\mathrm{{IQR}}] = {i0:.1f}\\ \\text{{(tiende a }} 2(0.6745)\\sigma = 13.5);\\quad \\mathrm{{rango}} \\geq \\mathrm{{IQR}}"]


_P0 = {"n": 20}


def _v_definicion():
    x = np.array([3, 7, 5, 12, 4, 9], float)
    return abs((x.max() - x.min()) - 9.0) < 1e-9, \
        (f"el rango es máximo − mínimo = {x.max():.0f} − {x.min():.0f} = {x.max()-x.min():.0f}: la medida de "
         "dispersión más simple, calculable de un vistazo — pero usa solo dos datos, ignora todos los del medio")


def _v_no_robusto():
    x = np.array([3, 7, 5, 12, 4, 9], float)
    r0 = x.max() - x.min()
    x2 = np.append(x, 200.0)
    r1 = x2.max() - x2.min()
    return r1 > 15 * r0, \
        (f"el rango NO es robusto: un solo atípico (200) lo lleva de {r0:.0f} a {r1:.0f} — punto de ruptura 0%, "
         "porque depende SOLO de los extremos; el IQR (e23), en cambio, ni se inmuta")


def _v_crece_con_n():
    # constantes d₂ = E[rango]/σ de las cartas de control, tabuladas: n = 2, 5, 10, 25; y n = 2 exacto: 2/√π
    tabla = {2: 1.128, 5: 2.326, 10: 3.078, 25: 3.931}
    peor = max(abs(_rango_esperado(n) / _SIGMA - d) for n, d in tabla.items())
    creciente = all(_rango_esperado(a) < _rango_esperado(a + 1) for a in range(2, 60))
    exacto = abs(_rango_esperado(2) / _SIGMA - 2 / math.sqrt(math.pi))
    return peor < 6e-4 and creciente and exacto < 1e-10, \
        (f"el rango CRECE con n: E[rango]/σ = {_rango_esperado(2)/10:.3f} (n=2), {_rango_esperado(10)/10:.3f} (n=10), "
         f"{_rango_esperado(400)/10:.3f} (n=400); coincide con las d₂ tabuladas (error {peor:.0e}) — no es comparable "
         "entre muestras de distinto tamaño")


def _v_simulacion():
    peor = 0.0
    for n in (5, 20, 100):
        r, i = _simulado(n)
        for v, teo in ((r, _rango_esperado(n)), (i, _iqr_esperado(n))):
            peor = max(peor, abs(v.mean() - teo) / (v.std() / math.sqrt(len(v))))
    return peor < 4, (f"las integrales coinciden con 4000 muestras simuladas de n = 5, 20 y 100: rango e IQR medios a "
                      f"{peor:.1f} errores estándar como mucho (tolerancia 4)")


def _v_rango_mayor_iqr():
    ok = all(np.all(np.subtract(*_simulado(n, 500)) >= 0) for n in (2, 10, 200))
    return ok and abs(_iqr_esperado(400) / _SIGMA - 2 * D.cuantil_normal(0.75)) < 0.02, \
        (f"en las 1500 muestras el rango es ≥ el IQR (100% frente a 50% central), y el IQR medio tiende a "
         f"2·0,6745·σ = 13,5 (n = 400: {_iqr_esperado(400):.2f})")


MODELO = Modelo(
    id="e26", nivel=2,
    nombre="El rango",
    xlabel="tamaño de muestra  n", ylabel="dispersión",
    parametros=[
        Parametro("n", _P0["n"], 2, 400, 2, "Tamaño de muestra n",
                  grupo="descriptiva", definicion="el rango medio crece con n (más chances de extremos); el IQR casi no cambia"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="La dispersión más fácil de calcular es máx − mín. ¿Por qué los estadísticos casi nunca la usan?",
        variables=[("rango", "máximo − mínimo"),
                   ("n", "tamaño de muestra"),
                   ("F, X₍₁₎, X₍ₙ₎", "distribución de la población; mínimo y máximo de la muestra"),
                   ("IQR", "rango intercuartílico (e23), la alternativa robusta y estable")],
        derivacion=["\\mathrm{rango} = x_{\\max} - x_{\\min} \\;\\Rightarrow\\; E[\\mathrm{rango}] = E[X_{(n)}] - E[X_{(1)}]",
                    "E[X_{(n)}] - E[X_{(1)}] = \\int \\big[P(X_{(n)} > x) - P(X_{(1)} > x)\\big]\\,dx",
                    "P(X_{(n)} > x) = 1 - F(x)^n, \\quad P(X_{(1)} > x) = (1-F(x))^n",
                    "E[\\mathrm{rango}] = \\int \\big[\\,1 - F(x)^n - (1-F(x))^n\\,\\big]\\,dx",
                    "F^{n+1} \\leq F^n, \\;\\; (1-F)^{n+1} \\leq (1-F)^n \\;\\Rightarrow\\; E[\\mathrm{rango}] \\text{ crece con } n"],
        contexto=("El rango es la medida de dispersión que cualquiera inventaría "
                  "primero: la distancia entre el valor más alto y el más bajo. Su "
                  "única virtud es la simplicidad —se calcula de un vistazo, sin "
                  "fórmulas— y por eso se usa en control de calidad rápido y en "
                  "reportes informales ('las temperaturas fueron de 12 a 28 "
                  "grados'). Pero tiene dos defectos que lo descalifican como medida "
                  "seria de dispersión, y este modelo los hace visibles. El primero "
                  "es que NO es robusto: el rango depende exclusivamente de los dos "
                  "valores extremos e ignora todos los demás, así que un solo "
                  "atípico —un error de tipeo, un caso raro— lo cambia por completo. "
                  "Su punto de ruptura es 0%, el peor posible, igual que el de la "
                  "media y la desviación (e32). El segundo defecto es más sutil y "
                  "más grave para comparar: el rango CRECE sistemáticamente con el "
                  "tamaño de la muestra. La razón es intuitiva una vez que se ve: "
                  "cuantas más observaciones tomas, más oportunidades hay de "
                  "toparte con un valor excepcionalmente alto o bajo, así que el "
                  "máximo tiende a subir y el mínimo a bajar (sin límite si la población no está acotada). Una muestra "
                  "de 10 tiene un rango típico; una de 1000 de la MISMA población "
                  "tiene un rango bastante mayor, aunque la población no cambió. "
                  "Esto significa que el rango NO es comparable entre muestras de "
                  "distinto tamaño —un defecto fatal—, mientras que el IQR (e23) y "
                  "la desviación estándar (e27) se estabilizan en un valor que "
                  "refleja la dispersión real de la población, sin importar n. La "
                  "lección: el rango describe el PEOR CASO observado (útil a veces: "
                  "el margen de un puente, el rango de temperaturas de diseño), pero "
                  "no la dispersión TÍPICA. Para eso, casi siempre, el IQR o la "
                  "desviación son las respuestas correctas."),
        autores=("Las obras citadas: Anderson, Sweeney y Williams (2012) y Newbold, Carlson y Thorne "
                 "(2008), para el rango; Blitzstein y Hwang (2019), para el máximo y el mínimo; Mendenhall "
                 "(2010), para su relación con s según n."),
        supuestos=[
            "Datos cuantitativos ordenables; el rango solo necesita el máximo y el mínimo.",
            "Su crecimiento con n vale para poblaciones sin cota (normales, etc.): en poblaciones acotadas el rango se satura al acercarse a los límites — pero igual crece con n hasta ahí.",
            "El rango informa del PEOR caso observado, no de la dispersión típica: útil cuando importan los extremos (tolerancias, márgenes), engañoso como resumen general.",
        ],
        ecuaciones=[
            Ecuacion("\\mathrm{rango} = x_{\\max} - x_{\\min}", "el rango",
                     "la diferencia entre la observación mayor y la menor",
                     Fuente(896, "96", 130, "valor mayor ⫺ valor menor"), "s. n.", relacion="literal",
                     notacion="valor mayor, valor menor → x_max, x_min"),
            Ecuacion("F_{X_{(n)}}(x) = F(x)^n, \\quad F_{X_{(1)}}(x) = 1 - (1-F(x))^n", "distribución del máximo y del mínimo",
                     "de ellas sale E[rango] = ∫[1 − Fⁿ − (1−F)ⁿ]dx, que crece con n",
                     Fuente(9802, "400", 417, "if all of the Xj are less than x, the CDF of X(n) is", "máximo y mínimo"), "s. n.", relacion="literal"),
            Ecuacion("s \\approx \\frac{R}{c(n)}, \\quad c(5) = 2.5,\\; c(10) = 3,\\; c(25) = 4", "el rango esperado en desviaciones",
                     "la razón esperada de rango a s depende del tamaño de la muestra",
                     Fuente(723, "71", 95, "El rango para una muestra de n mediciones dependerá del tamaño muestral", "la tabla 2.6"), "Tabla 2.6", relacion="literal")],
        intuicion=("El rango es la dispersión 'de titular': fácil de decir, fácil de "
                   "entender, y casi siempre engañosa. Su problema profundo —que "
                   "crece con n— es una de esas verdades estadísticas que, una vez "
                   "vistas, no se olvidan: si mides la altura de 10 personas al azar "
                   "y luego de 10.000, el rango de las 10.000 será mucho mayor, no "
                   "porque la gente sea más diversa, sino porque con más gente es "
                   "casi seguro que aparezca alguien muy alto y alguien muy bajito. "
                   "El rango, entonces, mide en parte cuántos datos tienes, no solo "
                   "cuán dispersos están —y por eso no sirve para comparar—. Es el "
                   "reflejo perfecto de por qué la estadística prefiere medidas que "
                   "convergen a una propiedad de la POBLACIÓN (como el IQR o la "
                   "desviación, que se estabilizan) sobre las que dependen de la "
                   "muestra. Dicho esto, el rango tiene su nicho honesto: cuando lo "
                   "que importa es literalmente el extremo —la tolerancia máxima de "
                   "una pieza, la temperatura de diseño de un material, la peor "
                   "pérdida posible—, el peor caso ES la pregunta, y el rango la "
                   "responde. La sabiduría está en no confundir 'el peor caso "
                   "observado' con 'la dispersión típica': son preguntas distintas, "
                   "y usar el rango para la segunda es el error."),
        equilibrio=("El rango es único (máx − mín), no robusto (ruptura 0%), y su "
                    "valor esperado CRECE monótonamente con n (sin límite en "
                    "poblaciones no acotadas), mientras el IQR y la desviación se "
                    "estabilizan. Siempre rango ≥ IQR. No 'converge' a un parámetro "
                    "poblacional: por eso no es una buena medida de dispersión."),
        limitaciones=[
            "No robusto (ruptura 0%): un atípico lo determina; usa solo 2 de los n datos, desperdiciando toda la información del centro.",
            "Depende del tamaño de muestra: crece con n, así que NO es comparable entre muestras de distinto tamaño.",
            "Solo informa de los extremos: no dice nada de cómo se distribuyen los datos en el medio (para eso, IQR e23, desviación e27, o la forma completa).",
        ],
        evolucion=("Es la dispersión más simple y la puerta a entender por qué se "
                   "necesitan medidas mejores: el IQR (e23, robusto y estable) y la "
                   "varianza/desviación (e27, que usa todos los datos). Su "
                   "dependencia de n es una primera lección de que un estadístico "
                   "muestral debe converger a una propiedad poblacional (idea que "
                   "madura en el muestreo, sección VI, y en la consistencia de "
                   "estimadores, e88). Con el IQR (e23) y la desviación (e27) "
                   "completa las medidas de dispersión; sigue la dispersión RELATIVA "
                   "(coeficiente de variación, e29) y la FORMA (e30-e31)."),
        fuentes=[Fuente(715, "56", 80, "puede estar muy distorsionado si hay una observación excepcionalmente extrema",
                        "el rango solo ve los dos extremos"),
                 Fuente(9802, "400", 417, "if all of the Xj are less than x, the CDF of X(n) is",
                        "F(x)ⁿ, la distribución del máximo, de donde sale E[rango]")],
        graficos=[FuenteGrafica("deriva", Fuente(9802, "400", 417, "if all of the Xj are less than x, the CDF of X(n) is",
                                           "la distribución del máximo y del mínimo"),
                                "Theorem 8.6.3", ejes="tamaño de muestra n (x) y dispersión esperada (y)",
                                como="E[rango] = ∫ [1 − Fⁿ − (1 − F)ⁿ] y E[IQR] de los estadísticos de orden",
                                busqueda=[715, 896, 723, 11084, 11085, 9802, 250, 542, 383, 733])],
    ),
    escenarios=[
        Escenario("muestra_chica", "muestra pequeña (n = 4)",
                  {"n": 4},
                  "con n=4 el rango medio es 2,06σ: pocas observaciones, pocas "
                  "chances de ver un extremo. Pero este número no es comparable con "
                  "el de una muestra mayor de la misma población.",
                  cadena=["muestra pequeña (n=4)", "pocas chances de valores extremos",
                          "rango moderado", "pero no comparable con otra n"],
                  fuente=Fuente(723, "71", 95, "puede ser de sólo 2.5s o menor", "muestras pequeñas")),
        Escenario("muestra_grande", "muestra grande (n = 400): el rango se estira",
                  {"n": 400},
                  "con n=400, el rango medio es bastante mayor que con n=10 —aunque "
                  "la población es idéntica—: más datos = más extremos. El IQR, en "
                  "cambio, va de 11,7 a 13,4. El rango medio va de 30,8 a 59,4: no sirve para comparar muestras de distinto n.",
                  cadena=["muestra grande (n=400)", "muchas chances de un máximo alto y un mínimo bajo",
                          "el rango medio crece (vs n=10)", "el IQR casi no cambia: el rango depende de n"],
                  fuente=Fuente(723, "71", 95, "puede ser hasta de 6s", "muestras grandes")),
    ],
    verificaciones=[
        Verificacion("rango = máximo − mínimo", _v_definicion),
        Verificacion("el rango NO es robusto (un atípico lo cambia)", _v_no_robusto),
        Verificacion("el rango crece con el tamaño de muestra n", _v_crece_con_n),
        Verificacion("el rango siempre es ≥ el IQR", _v_rango_mayor_iqr),
        Verificacion("las integrales coinciden con la simulación", _v_simulacion),
    ],
    notas="Rango = máx − mín: la dispersión más simple. Dos defectos: NO robusto (un atípico lo cambia, ruptura 0%) y CRECE con n (más datos → más extremos), así que no es comparable entre muestras. El IQR (e23) y la desviación (e27) se estabilizan. Útil solo para el peor caso.",
)

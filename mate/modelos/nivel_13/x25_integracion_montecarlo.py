"""simuladores/mate/modelos/nivel_13/x25_integracion_montecarlo.py — trapecio, Simpson y Monte Carlo (sección XIII).

Una misma integral, f(x) = 0,2 + 25x − 200x² + 675x³ − 900x⁴ + 400x⁵ entre 0 y b (Chapra y Canale, cap. 21 y 22), por tres caminos:
  trapecio      I ≈ (b − a)·[f₀ + 2·Σ f_i + f_n]/(2n)                          error ∝ 1/n²
  Simpson 1/3   I ≈ (b − a)·[f₀ + 4·Σ_impares f_i + 2·Σ_pares f_j + f_n]/(3n)   error ∝ 1/n⁴
  Monte Carlo   I ≈ (1/N)·Σ w(X_i), w(x) = f(x)(b − a), X_i uniforme           error estándar s/√N
Al crecer n el truncamiento desaparece y queda el redondeo: con precisión simple, las curvas tocan fondo.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_COEF = (0.2, 25.0, -200.0, 675.0, -900.0, 400.0)
_KMAX = 14                                             # 2¹⁴ = 16 384 segmentos: el último de la figura 22.2


def _f(x):
    """El polinomio, en la precisión de x (Horner)."""
    y = np.zeros_like(x)
    for c in _COEF[::-1]:
        y = y * x + x.dtype.type(c)
    return y


def _exacta(b):
    return float(sum(c * b ** (j + 1) / (j + 1) for j, c in enumerate(_COEF)))


def _suma(v):
    """Suma uno a uno, como un programa con un acumulador: es donde se junta el error de redondeo."""
    return np.add.accumulate(v)[-1] if v.size else v.dtype.type(0)


def _reglas(b, n, tipo):
    """(trapecio, Simpson 1/3) con n segmentos, n par, en precisión simple o doble."""
    x = np.arange(n + 1, dtype=tipo) * (tipo(b) / tipo(n))
    y = _f(x)
    extremos, impares, pares = y[0] + y[-1], _suma(y[1:-1:2]), _suma(y[2:-1:2])
    return (float(tipo(b) * (extremos + 2 * (impares + pares)) / tipo(2 * n)),
            float(tipo(b) * (extremos + 4 * impares + 2 * pares) / tipo(3 * n)))


def _sigma(b):
    """Desviación de w(X) = f(X)·b con X uniforme en (0, b): √(b·∫f² − I²), con ∫f² exacta por sus coeficientes."""
    c2 = np.convolve(_COEF, _COEF)
    return float(np.sqrt(b * sum(c * b ** (j + 1) / (j + 1) for j, c in enumerate(c2)) - _exacta(b) ** 2))


def _montecarlo(p):
    """Estimaciones con las primeras 2, 4, …, 2¹⁴ extracciones de una misma muestra, y la muestra de w."""
    u = np.random.default_rng(int(round(p["semilla"]))).random(2 ** _KMAX) * p["b"]
    w = _f(u) * p["b"]
    return np.cumsum(w)[2 ** np.arange(1, _KMAX + 1) - 1] / 2 ** np.arange(1, _KMAX + 1), w


def _tipo(p):
    return np.float32 if int(round(p["prec"])) == 1 else np.float64


def _tabla(p):
    """Errores relativos verdaderos (%) por k = 1…14: trapecio, Simpson, Monte Carlo y error estándar esperado."""
    I, b = _exacta(p["b"]), p["b"]
    r = np.array([_reglas(b, 2 ** k, _tipo(p)) for k in range(1, _KMAX + 1)])
    mc = _montecarlo(p)[0]
    n = 2.0 ** np.arange(1, _KMAX + 1)
    return (np.abs(r[:, 0] - I) / I * 100, np.abs(r[:, 1] - I) / I * 100, np.abs(mc - I) / I * 100,
            _sigma(b) / np.sqrt(n) / I * 100)


def _resultados(p):
    k = int(round(p["k"]))
    t, s = _reglas(p["b"], 2 ** k, _tipo(p))
    e = _tabla(p)
    return {"integral exacta": _exacta(p["b"]), "segmentos o extracciones n": float(2 ** k), "trapecio": t, "Simpson 1/3": s,
            "Monte Carlo": float(_montecarlo(p)[0][k - 1]), "error del trapecio (%)": float(e[0][k - 1]),
            "error de Simpson (%)": float(e[1][k - 1]), "error de Monte Carlo (%)": float(e[2][k - 1]),
            "error estándar de Monte Carlo (%)": float(e[3][k - 1])}


def _curvas(p):
    k, R = np.arange(1.0, _KMAX + 1), _resultados(p)
    log = [np.log10(np.maximum(e, 1e-13)) for e in _tabla(p)]
    return {"lineas": {"regla del trapecio": (k, log[0], config.AZUL2), "regla de Simpson 1/3": (k, log[1], config.ROJO),
                       "Monte Carlo (esta muestra)": (k, log[2], config.VERDE),
                       "Monte Carlo: error estándar": (k, log[3], config.DORADO)},
            "anotacion": (f"$n = {R['segmentos o extracciones n']:.0f}$, exacta {R['integral exacta']:.6f}\n"
                          f"trapecio {R['trapecio']:.6f}, Simpson {R['Simpson 1/3']:.6f}\nMonte Carlo {R['Monte Carlo']:.4f}")}


def _ecuaciones_calibradas(p):
    R, n = _resultados(p), 2 ** int(round(p["k"]))
    return [f"$h = (b - a)/n = {p['b']:.2f}/{n} = {p['b'] / n:.5f}$",
            f"trapecio: $I = {R['trapecio']:.6f}$ (error {R['error del trapecio (%)']:.3g} %)",
            f"Simpson 1/3: $I = {R['Simpson 1/3']:.6f}$ (error {R['error de Simpson (%)']:.3g} %)",
            f"Monte Carlo: $\\sigma_w/\\sqrt{{N}} = {_sigma(p['b']):.4f}/\\sqrt{{{n}}} = {_sigma(p['b']) / np.sqrt(n):.5f}$"]


_P0 = {"k": 2.0, "b": 0.8, "prec": 1.0, "semilla": 1.0}


def _v_chapra():
    """Tabla 21.1 (2, 4, 6, 8 y 10 segmentos) y ejemplo 21.5 (Simpson con 4: 1,623467)."""
    t = [_reglas(0.8, n, np.float64)[0] for n in (2, 4, 6, 8, 10)]
    s = _reglas(0.8, 4, np.float64)[1]
    return np.allclose(t, [1.0688, 1.4848, 1.5703, 1.6008, 1.6150], atol=6e-5) and abs(s - 1.623467) < 6e-7 \
        and abs(_exacta(0.8) - 1.640533) < 6e-7, f"trapecio {', '.join(f'{v:.4f}' for v in t)}; Simpson {s:.6f}"


def _v_orden():
    """Al duplicar n, en doble precisión, el error del trapecio se divide entre 4 y el de Simpson entre 16."""
    e = _tabla(dict(_P0, prec=2.0))
    q = e[0][6] / e[0][7], e[1][4] / e[1][5]
    return abs(q[0] - 4) < 0.01 and abs(q[1] - 16) < 0.1, f"cocientes {q[0]:.4f} y {q[1]:.4f}"


def _v_error_simpson():
    """(21.19): el error de Simpson con n segmentos es (b − a)⁵·2400/(180n⁴), con −2400 la media de la cuarta derivada."""
    peor = max(abs((_exacta(0.8) - _reglas(0.8, n, np.float64)[1]) / (0.8 ** 5 * 2400 / (180 * n ** 4)) - 1) for n in (2, 4, 8, 16))
    return peor < 1e-4, f"desvío relativo máximo {peor:.1e} con 2, 4, 8 y 16 segmentos"


def _v_redondeo():
    """Límite de precisión: en precisión simple el mínimo de cada curva queda lejos del de doble, y después crece."""
    s, d = _tabla(_P0), _tabla(dict(_P0, prec=2.0))
    ok = s[0].min() > 10 * d[0].min() and s[1].min() > 1e4 * d[1].min() and s[1][-1] > 5 * s[1].min()
    return ok, f"mínimos: trapecio {s[0].min():.1e} y {d[0].min():.1e} %; Simpson {s[1].min():.1e} y {d[1].min():.1e} %"


def _v_montecarlo():
    """400 muestras de 1024: la desviación del estimador es σ/√N con un error estándar relativo 1/√800 = 3,5 % (se aceptan 4)."""
    rng = np.random.default_rng(11)
    m = (_f(rng.random((400, 1024)) * 0.8) * 0.8).mean(axis=1)
    q = m.std(ddof=1) / (_sigma(0.8) / 32)
    z = (m.mean() - _exacta(0.8)) / (_sigma(0.8) / np.sqrt(400 * 1024))
    return abs(q - 1) < 4 / np.sqrt(800) and abs(z) < 4, f"desviación medida / teórica = {q:.3f}; sesgo en errores estándar z = {z:.2f}"


def _v_wasserman():
    """Ejemplo 24.1: ∫x³ en (0, 1) con 10 000 uniformes tiene error estándar 0,0028 y valor 1/4."""
    x = np.random.default_rng(5).random(10000) ** 3
    se = x.std(ddof=1) / 100
    return abs(se - 0.0028) < 8e-5 and abs(x.mean() - 0.25) < 4 * se, f"estimación {x.mean():.4f}, error estándar {se:.4f}"


MODELO = Modelo(
    id="x25", nivel=13, nombre="Integración numérica: trapecio, Simpson y Monte Carlo",
    xlabel="Segmentos o extracciones: $\\log_2 n$", ylabel="Error relativo verdadero: $\\log_{10}$ del porcentaje",
    parametros=[
        Parametro("k", _P0["k"], 1, 14, 1, "Segmentos: n = 2ᵏ, k", grupo="método", unidad="",
                  definicion="exponente del número de segmentos (o de extracciones) que se leen en los resultados"),
        Parametro("b", _P0["b"], 0.4, 1.0, 0.05, "Límite superior b", grupo="problema", unidad="",
                  definicion="hasta dónde se integra; el límite inferior es 0"),
        Parametro("prec", _P0["prec"], 1, 2, 1, "Precisión (1: simple; 2: doble)", grupo="método", unidad="",
                  definicion="con cuántas cifras guarda cada número la máquina: unas 7 o unas 16"),
        Parametro("semilla", _P0["semilla"], 1, 40, 1, "Muestra de Monte Carlo (semilla)", grupo="método", unidad="",
                  definicion="qué muestra aleatoria se usa; cambiarla es repetir el sorteo"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto más hay que calcular para ganar una cifra correcta con cada método, y por qué llega un momento en que calcular más "
                 "empeora el resultado?",
        contexto="La mayoría de las áreas y valores esperados no tienen fórmula. Las reglas del trapecio y de Simpson reemplazan la función "
                 "por rectas o parábolas; Monte Carlo promedia la función en puntos al azar y sirve sobre todo cuando hay muchas variables.",
        autores="Newton y Cotes dan nombre a las reglas de la familia; Simpson, a la de las parábolas. El ejemplo es de Chapra y Canale.",
        supuestos=["La función se puede evaluar en cualquier punto del intervalo.", "Las extracciones son uniformes e independientes.",
                   "La suma se hace término a término, con un solo acumulador."],
        variables=[("I", "integral — lo que se aproxima"), ("n, N", "segmentos o extracciones — exógenos"), ("h = (b−a)/n", "tamaño de paso")],
        ecuaciones=[
            Ecuacion(r"I = (b-a)\,\frac{f(x_0) + 2\sum_{i=1}^{n-1} f(x_i) + f(x_n)}{2n}", "trapecio de aplicación múltiple",
                     "área bajo rectas que unen puntos sucesivos", Fuente(9856, "555", 580, "a los puntos interiores se les da el doble de peso"), "(21.10)",
                     relacion="literal"),
            Ecuacion(r"I \cong (b-a)\,\frac{f(x_0) + 4\sum_{i\ impar} f(x_i) + 2\sum_{j\ par} f(x_j) + f(x_n)}{3n}",
                     "Simpson 1/3 de aplicación múltiple", "área bajo parábolas que pasan por tres puntos",
                     Fuente(9856, "561", 586, "o, combinando términos y usando la ecuación (21.17)"), "(21.18)", relacion="literal"),
            Ecuacion(r"E_a = -\frac{(b-a)^5}{180\,n^4}\,\bar{f}^{(4)}", "error de Simpson",
                     "se divide entre 16 al duplicar n", Fuente(9856, "562", 587, "es el promedio de la cuarta derivada en el intervalo"), "(21.19)",
                     relacion="literal"),
            Ecuacion(r"E \cong -\frac{b-a}{12}\,h^2\,\bar{f}''", "error del trapecio", "se divide entre 4 al duplicar n",
                     Fuente(9856, "577", 602, "la regla del trapecio de aplicación múltiple puede representarse en"), "(22.2)", relacion="literal"),
            Ecuacion(r"\hat{I} = \frac{1}{N}\sum_{i=1}^{N} w(X_i) \to I, \quad w(x) = h(x)(b-a)", "Monte Carlo básico",
                     "la media de w en puntos uniformes al azar", Fuente(250, "404", 420, "This is the basic Monte Carlo integration method"), "(24.2)",
                     relacion="literal", notacion="h → f; f (la densidad uniforme) no se escribe"),
            Ecuacion(r"\hat{se} = \frac{s}{\sqrt{N}}", "error estándar de Monte Carlo",
                     "para una cifra más hacen falta cien veces más extracciones",
                     Fuente(250, "404", 420, "the standard error of the estimate"), "s. n.", relacion="literal")],
        derivacion=[r"I = h\,\frac{f(x_0)+f(x_1)}{2} + h\,\frac{f(x_1)+f(x_2)}{2} + \dots + h\,\frac{f(x_{n-1})+f(x_n)}{2}",
                    r"\frac{E(h_1)}{E(h_2)} \cong \frac{h_1^2}{h_2^2} \quad \mathrm{(trapecio)}",
                    r"I = \int_a^b h(x)\,dx = \int_a^b w(x)\,f(x)\,dx = E_f(w(X)), \quad f(x) = \frac{1}{b-a}",
                    r"\sigma_w^2 = (b-a)\int_a^b h(x)^2\,dx - I^2"],
        intuicion="Las reglas explotan que la función es suave: una recta falla por la curvatura y una parábola falla por mucho menos. Monte "
                  "Carlo no explota nada: su error solo depende de cuánto varía la función y de la raíz de N, y por eso no empeora con "
                  "más dimensiones. Al sumar miles de números redondeados, los redondeos se acumulan y ponen un piso a la precisión.",
        equilibrio="El error total es truncamiento, que cae con n, más redondeo, que crece con n: hay un n a partir del cual seguir no ayuda.",
        limitaciones=["El eje horizontal es el logaritmo en base 2 de n y el vertical, el logaritmo del porcentaje, como las escalas de la figura.",
                      "Dónde se pone el piso del redondeo depende de la máquina y del orden en que se suma.",
                      "En una dimensión y con una función suave, Monte Carlo es el peor de los tres; su ventaja aparece con muchas variables."],
        evolucion="La integral como área está en x12; la ley de los grandes números que justifica Monte Carlo, en e64, y el error σ/√N, en e67. "
                  "Las parábolas de Simpson son interpolación (x26).",
        fuentes=[Fuente(9856, "556", 581, "duplicar el número de segmentos, el error se divide", "el trapecio y el cuadrado de n"),
                 Fuente(8606, "41", 52, "La simulación de Montecarlo es una forma alternativa de", "cuándo conviene Monte Carlo"),
                 Fuente(8606, "19", 23, "Duplicando el número de nodos reducirá el error de", "Simpson y el factor dieciséis")],
        graficos=[FuenteGrafica("reproduce", Fuente(9856, "577", 602, "un gran número de segmentos, los errores de"), "FIGURA 22.2",
                                ejes="segmentos (escala logarítmica en base 2) y error relativo porcentual verdadero (escala logarítmica)",
                                como="las dos curvas de la figura, calculadas en precisión simple, con su límite de precisión; se añaden el error de "
                                     "Monte Carlo (24.2) y su error estándar")],
    ),
    escenarios=[
        Escenario("doble_segmentos", "los segmentos pasan de 4 a 8", {"k": 3.0},
                  "El error del trapecio se divide entre cuatro y el de Simpson entre dieciséis; el de Monte Carlo, en promedio, solo entre 1,4.",
                  cadena=["↑n al doble", "h a la mitad", "error ∝ h² → entre 4", "error ∝ h⁴ → entre 16", "error ∝ 1/√N → entre 1,41"],
                  fuente=Fuente(9856, "555", 580, "si se duplica el número de segmentos, el error de truncamiento se divide entre cuatro")),
        Escenario("doble_precision", "la máquina guarda unas 16 cifras en vez de 7", {"prec": 2.0},
                  "Desaparece el piso: el redondeo no llega a notarse hasta errores de una billonésima, y las curvas siguen bajando rectas.",
                  cadena=["↑ cifras por número", "↓ redondeo por suma", "límite de precisión más abajo", "manda el truncamiento"],
                  fuente=Fuente(9856, "577", 602, "redondeo limitan la precisión")),
        Escenario("demasiados", "16 384 segmentos en precisión simple", {"k": 14.0},
                  "Se suman tantos números redondeados que, pasado el mínimo de su curva, Simpson pierde más por redondeo de lo que gana por "
                  "truncamiento: el error vuelve a subir.",
                  cadena=["↑n", "↓ truncamiento", "↑ redondeo acumulado", "se pasa el límite de precisión", "el error de Simpson vuelve a subir desde su mínimo"],
                  fuente=Fuente(9856, "577", 602, "un gran número de segmentos, los errores de")),
    ],
    verificaciones=[
        Verificacion("la tabla 21.1 y el ejemplo 21.5 de Chapra y Canale", _v_chapra),
        Verificacion("órdenes: 4 en el trapecio y 16 en Simpson", _v_orden),
        Verificacion("el error de Simpson es el de (21.19)", _v_error_simpson),
        Verificacion("límite de precisión: la precisión simple pone un piso", _v_redondeo),
        Verificacion("Monte Carlo: sin sesgo y con desviación σ/√N", _v_montecarlo),
        Verificacion("Monte Carlo: el ejemplo 24.1 de Wasserman", _v_wasserman),
    ],
)

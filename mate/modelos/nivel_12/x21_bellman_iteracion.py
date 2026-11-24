"""simuladores/mate/modelos/nivel_12/x21_bellman_iteracion.py — ecuación de Bellman e iteración de la función valor (sección XII).

El problema de ahorro de Krueger (§3.2.3): U(c) = ln c, f(k) = k^α, depreciación total.
  Bellman       v(k) = máx {ln(k^α − k') + β·v(k')}
  iteración     v_{n+1} = T v_n, desde v₀ = 0, con k y k' en una malla de N puntos entre 0,04 y 0,2
  exacta        v*(k) = A + B·ln k,  B = α/(1 − αβ),  política g(k) = αβ·k^α
T es una contracción de módulo β: el error se multiplica por β, a lo más, en cada vuelta. Reúne programación dinámica, principio de
optimalidad y ecuación de Bellman.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_KMIN, _KMAX, _TOPE = 0.04, 0.20, 400


def _malla(p):
    return np.linspace(_KMIN, _KMAX, int(round(p["N"])))


def _itera(p, n):
    """[v₀, …, v_n] y la última política (capital elegido en cada punto de la malla)."""
    k = _malla(p)
    c = k[:, None] ** p["alfa"] - k[None, :]                                  # consumo de cada par (k, k')
    u = np.where(c > 0, np.log(np.maximum(c, 1e-300)), -np.inf)
    v, g = [np.zeros_like(k)], k
    for _ in range(n):
        q = u + p["beta"] * v[-1][None, :]
        j = np.argmax(q, axis=1)
        v.append(q[np.arange(k.size), j])
        g = k[j]
    return v, g


def _exacta(p, k):
    """v* = A + B·ln k y g = αβ·k^α (Krueger, p. 34 y 35)."""
    a, b = p["alfa"], p["beta"]
    B = a / (1 - a * b)
    A = (a * b / (1 - a * b) * np.log(a * b) + np.log(1 - a * b)) / (1 - b)
    return A + B * np.log(k), a * b * np.asarray(k, float) ** a


def _resultados(p):
    n, k = int(round(p["n"])), _malla(p)
    v, g = _itera(p, n)
    ve, ge = _exacta(p, k)
    d = [float(np.max(np.abs(x - ve))) for x in (v[-2], v[-1])]
    en = lambda y: float(np.interp(p["k0"], k, y))                                                     # noqa: E731
    return {"v_n en k₀": en(v[-1]), "v* exacta en k₀": float(_exacta(p, p["k0"])[0]), "distancia máxima a v*": d[1],
            "cota βⁿ·d(v₀, v*) sin malla": float(p["beta"] ** n * np.max(np.abs(ve))),
            "cambio máximo en la última vuelta": float(np.max(np.abs(v[-1] - v[-2]))),
            "capital que se elige en k₀ (malla)": en(g), "capital óptimo exacto en k₀": float(_exacta(p, p["k0"])[1]),
            "fracción que se ahorra αβ": p["alfa"] * p["beta"],
            "capital estacionario (αβ)^(1/(1−α))": float((p["alfa"] * p["beta"]) ** (1 / (1 - p["alfa"])))}


def _curvas(p):
    n, k = int(round(p["n"])), _malla(p)
    v = _itera(p, max(n, 2))[0]
    ve, R = _exacta(p, k)[0], _resultados(p)
    return {"lineas": {"$V_1$": (k, v[1], config.GRIS), "$V_2$": (k, v[2], config.DORADO),
                       f"$V_{{{n}}}$" if n > 2 else f"$V_{{{n}}}$ (la última)": (k, v[n], config.AZUL2),
                       "función valor verdadera": (k, ve, config.ROJO)},
            "puntos": [(p["k0"], R["v* exacta en k₀"], "$k_0$")],
            "anotacion": (f"vuelta {n}: distancia a la verdadera {R['distancia máxima a v*']:.4f}\n"
                          f"en $k_0$ se elige $k' = {R['capital que se elige en k₀ (malla)']:.4f}$ (exacto {R['capital óptimo exacto en k₀']:.4f})")}


def _ecuaciones_calibradas(p):
    a, b, R = p["alfa"], p["beta"], _resultados(p)
    B = a / (1 - a * b)
    A = (a * b / (1 - a * b) * np.log(a * b) + np.log(1 - a * b)) / (1 - b)
    return [f"$v(k) = \\mathrm{{max}}_{{k'}} \\{{ \\ln(k^{{{a:.2f}}} - k') + {b:.2f}\\, v(k') \\}}$",
            f"$v^*(k) = {A:.4f} + {B:.4f}\\,\\ln k$",
            f"$g(k) = {a * b:.3f}\\,k^{{{a:.2f}}}, \\quad g({p['k0']:.2f}) = {R['capital óptimo exacto en k₀']:.4f}$",
            f"$d(v_n, v^*) \\leq {b:.2f}^n\\, d(v_0, v^*) = {R['cota βⁿ·d(v₀, v*) sin malla']:.4f}$ (si $k'$ no se limitara a la malla)"]


_P0 = {"alfa": 0.3, "beta": 0.6, "n": 10.0, "N": 5.0, "k0": 0.12}


def _v_krueger():
    """Tablas 1 y 2 de Krueger: v₁, v₂ y g₂ en la malla 0,04; 0,08; 0,12; 0,16; 0,2."""
    v, g = _itera(_P0, 2)
    ok = np.allclose(v[1], [-1.077, -0.847, -0.715, -0.622, -0.55], atol=0.006) \
        and np.allclose(v[2], [-1.7097, -1.4530, -1.3081, -1.2072, -1.1279], atol=6e-5) and np.allclose(g, [0.08, 0.08, 0.08, 0.08, 0.12])
    return ok, f"v₂ = {', '.join(f'{x:.4f}' for x in v[2])}; g₂ = {', '.join(f'{x:.2f}' for x in g)}"


def _v_bellman():
    """La solución exacta cumple la ecuación de Bellman: el máximo sobre una malla muy fina de k' reproduce v* y g."""
    peor_v = peor_g = 0.0
    for a, b in ((0.3, 0.6), (0.4, 0.9), (0.25, 0.4)):
        p = dict(_P0, alfa=a, beta=b)
        for k in (0.04, 0.12, 0.2):
            z = np.linspace(1e-6, k ** a - 1e-6, 400001)
            q = np.log(k ** a - z) + b * _exacta(p, z)[0]
            j = int(np.argmax(q))
            ve, ge = _exacta(p, k)
            peor_v, peor_g = max(peor_v, abs(q[j] - ve)), max(peor_g, abs(z[j] - ge))
    return peor_v < 1e-8 and peor_g < 5e-6, f"valor {peor_v:.0e}, política {peor_g:.0e} en nueve casos"


def _v_contraccion():
    """Teorema 33: cada vuelta encoge el cambio por un factor β o menor, y d(Tⁿv₀, v̂) ≤ βⁿ·d(v₀, v̂) con el punto fijo de la malla."""
    peor, cota = 0.0, True
    for b in (0.4, 0.6, 0.9):
        p = dict(_P0, beta=b, N=30.0)
        v = _itera(p, 300)[0]
        d = [np.max(np.abs(v[i + 1] - v[i])) for i in range(40)]
        peor = max(peor, max(d[i + 1] / d[i] / b for i in range(39) if d[i] > 1e-6))
        cota = cota and all(np.max(np.abs(v[i] - v[-1])) <= b ** i * np.max(np.abs(v[0] - v[-1])) + 1e-9 for i in range(40))
    return peor <= 1 + 1e-6 and cota, f"cociente de cambios sucesivos dividido entre β, como mucho {peor:.6f}"


def _v_arranque():
    """El punto fijo no depende de dónde se empieza: desde v₀ = 0 y desde v₀ = v* + 5 se llega a la misma función."""
    p, k = dict(_P0, N=25.0), _malla(dict(_P0, N=25.0))
    c = k[:, None] ** 0.3 - k[None, :]
    u = np.where(c > 0, np.log(np.maximum(c, 1e-300)), -np.inf)
    a, b = np.zeros(25), _exacta(p, k)[0] + 5
    for _ in range(80):
        a, b = np.max(u + 0.6 * a[None, :], axis=1), np.max(u + 0.6 * b[None, :], axis=1)
    return np.max(np.abs(a - b)) < 1e-12, f"diferencia tras 80 vueltas: {np.max(np.abs(a - b)):.0e}"


def _v_malla():
    """Con una malla más fina (25, 100, 400 puntos) el punto fijo y la política se acercan a los exactos."""
    e = []
    for N in (5.0, 25.0, 100.0, 400.0):
        p = dict(_P0, N=N)
        v, g = _itera(p, 60)
        ve, ge = _exacta(p, _malla(p))
        e.append((float(np.max(np.abs(v[-1] - ve))), float(np.max(np.abs(g - ge)))))
    ok = all(e[i + 1][0] < e[i][0] and e[i + 1][1] < e[i][1] for i in range(3)) and e[-1][0] < 1e-4
    return ok, "error de valor " + ", ".join(f"{x:.5f}" for x, _y in e) + "; de política " + ", ".join(f"{y:.4f}" for _x, y in e)


MODELO = Modelo(
    id="x21", nivel=12, nombre="Ecuación de Bellman: iterar la función valor",
    xlabel="Capital de hoy ($k$)", ylabel="Función valor ($V$)",
    parametros=[
        Parametro("n", _P0["n"], 1, 40, 1, "Vueltas de la iteración n", grupo="algoritmo", unidad="vueltas",
                  definicion="cuántas veces se aplica la ecuación de Bellman desde v₀ = 0"),
        Parametro("N", _P0["N"], 5, 60, 1, "Puntos de la malla N", grupo="algoritmo", unidad="puntos",
                  definicion="cuántos niveles de capital, hoy y mañana, se permiten entre 0,04 y 0,2"),
        Parametro("beta", _P0["beta"], 0.3, 0.95, 0.05, "Factor de descuento β", grupo="economía", unidad="",
                  definicion="cuánto vale la utilidad de mañana frente a la de hoy; mide la paciencia"),
        Parametro("alfa", _P0["alfa"], 0.2, 0.6, 0.05, "Exponente del capital α", grupo="economía", unidad="",
                  definicion="elasticidad de la producción respecto del capital"),
        Parametro("k0", _P0["k0"], 0.04, 0.2, 0.01, "Capital donde se lee k₀", grupo="lectura", unidad="",
                  definicion="nivel de capital en que se comparan el valor y la decisión"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Para decidir cuánto ahorrar hoy hay que saber cuánto valdrá el capital mañana, y eso depende de lo que se ahorre mañana: "
                 "¿por dónde se empieza?",
        contexto="Richard Bellman llamó principio de optimalidad a la idea de partir un problema de infinitas decisiones en dos: la de hoy y "
                 "el valor de todo lo que sigue. La función que da ese valor aparece a los dos lados de la ecuación, así que se la "
                 "adivina o se la construye por vueltas.",
        autores="Bellman, el principio de optimalidad; el ejemplo numérico es de Krueger.",
        supuestos=["Utilidad logarítmica del consumo y producción k^α.", "El capital se deprecia por completo en un periodo.",
                   "Horizonte infinito y descuento β menor que 1.", "En el cálculo, k y k' solo toman los valores de la malla."],
        variables=[("k", "capital de hoy — variable de estado"), ("k'", "capital de mañana — variable de control"),
                   ("v, g", "función valor y política — endógenas"), ("α, β", "tecnología y paciencia — exógenas")],
        ecuaciones=[
            Ecuacion(r"v(k) = \mathrm{max}_{0 \leq k' \leq f(k)} \{U(f(k) - k') + \beta\,v(k')\}", "ecuación de Bellman",
                     "lo que vale el capital es la utilidad de hoy más lo que vale, descontado, el capital que se deja",
                     Fuente(139, "32", 38, "is a functional equation (the so-called Bellman equation)"), "(3.2)", relacion="literal"),
            Ecuacion(r"v_{n+1}(k) = \mathrm{max}_{0 \leq k' \leq k^{\alpha}} \{\ln(k^{\alpha} - k') + \beta\,v_n(k')\}", "iteración de la función valor",
                     "se parte de una función cualquiera y se repite", Fuente(139, "36", 42, "By iterating on the recursion"), "s. n.",
                     relacion="literal"),
            Ecuacion(r"v^*(k) = A + B\,\ln k, \quad B = \frac{\alpha}{1 - \alpha\beta}", "solución exacta",
                     "se conjetura la forma y se hallan A y B igualando los dos lados",
                     Fuente(139, "34", 40, "must equal the right hand side, which we just found"), "s. n.", relacion="literal",
                     notacion="A = [αβ/(1−αβ)·ln(αβ) + ln(1−αβ)]/(1−β), en la misma página"),
            Ecuacion(r"g(k) = \alpha\beta\,k^{\alpha}", "política óptima", "se ahorra siempre la misma fracción αβ de lo producido",
                     Fuente(139, "35", 41, "We can also determine the optimal policy function"), "s. n.", relacion="literal"),
            Ecuacion(r"d(T^n v_0, v^*) \leq \beta^n\,d(v_0, v^*)", "contracción", "cada vuelta encoge el error por un factor β o menor",
                     Fuente(139, "66", 72, "is a contraction mapping with modulus"), "s. n.", relacion="literal")],
        derivacion=[r"\frac{1}{k^{\alpha} - k'} = \frac{\beta B}{k'} \Rightarrow k' = \frac{\beta B\,k^{\alpha}}{1 + \beta B}",
                    r"A + B \ln k = -\ln(1 + \beta B) + \alpha \ln k + \beta A + \beta B \ln\left(\frac{\beta B}{1 + \beta B}\right) + \alpha\beta B \ln k",
                    r"B - \alpha(1 + \beta B) = 0 \Rightarrow B = \frac{\alpha}{1 - \alpha\beta}",
                    r"g(k) = \frac{\beta B\,k^{\alpha}}{1 + \beta B} = \alpha\beta\,k^{\alpha}",
                    r"k_{t+1} = \alpha\beta\,k_t^{\alpha} \Rightarrow k_t \to (\alpha\beta)^{\frac{1}{1-\alpha}}"],
        intuicion="La primera vuelta supone que mañana no vale nada: se consume todo lo posible. La segunda ya sabe que mañana habrá una vuelta, "
                  "la tercera sabe que habrá dos. V_n es lo que vale el capital cuando quedan n decisiones; como el futuro lejano se "
                  "descuenta, añadir una más cambia cada vez menos.",
        equilibrio="La función valor es el único punto fijo del operador de Bellman; se llega a ella desde cualquier arranque, a un ritmo β.",
        limitaciones=["En una malla de pocos puntos el valor queda muy cerca del exacto, pero la política no: solo puede elegir capitales de la malla.",
                      "La solución exacta existe por la utilidad logarítmica y la depreciación total; en general hay que calcular.",
                      "Con muchas variables de estado la malla crece de forma explosiva.",
                      "Calibración del ejemplo de la obra (α = 0,3 y β = 0,6), no de un país."],
        evolucion="El mismo problema en tiempo continuo es el hamiltoniano de x22. Si la producción es k (sin rendimientos decrecientes) es el "
                  "problema de comerse un pastel. Con incertidumbre es el ciclo real (m57).",
        fuentes=[Fuente(139, "33", 39, "Richard Bellman called the Principle of Optimality", "el principio de optimalidad"),
                 Fuente(139, "38", 44, "converge rapidly to the true value function", "la convergencia de la figura 3.1"),
                 Fuente(108, "8", 8, "a cake of initial size", "el caso del pastel")],
        graficos=[FuenteGrafica("reproduce", Fuente(139, "39", 45, "that we we plot the true value and"), "Figure 3.1",
                                ejes="capital de hoy k (0,04 a 0,2) y función valor",
                                como="V1, V2, V10 y la función valor verdadera en la malla de cinco puntos, unidas por rectas (V0 es el eje cero)")],
    ),
    escenarios=[
        Escenario("veinte", "veinte vueltas en vez de diez", {"n": 20.0},
                  "La curva calculada ya no se distingue de la verdadera; la política no mejora, porque sigue atada a la malla.",
                  cadena=["↑n", "β²⁰ ya casi es cero", "V_n ≈ v*: el error que queda es el de la malla", "la política solo elige puntos de la malla"],
                  fuente=Fuente(139, "38", 44, "After 20 iterations the approxi")),
        Escenario("malla_fina", "la malla tiene 41 puntos y se dan treinta vueltas", {"N": 41.0, "n": 30.0},
                  "Con más capitales para elegir, la decisión se acerca a la exacta y el piso del error de valor baja.",
                  cadena=["↑N", "k' puede tomar más valores", "g se acerca a αβk^α", "↓ error que no curan las vueltas"],
                  fuente=Fuente(139, "38", 44, "to take any value in the real line, whereas for the approximations")),
        Escenario("paciente", "el hogar es más paciente (β = 0,9)", {"beta": 0.9},
                  "El futuro pesa más: se ahorra una fracción mayor y la iteración, que encoge el error solo por 0,9 en cada vuelta, "
                  "necesita muchas más.",
                  cadena=["↑β", "↑ fracción ahorrada αβ", "el futuro lejano importa", "contracción más lenta", "V₁₀ aún lejos"],
                  fuente=Fuente(139, "66", 72, "at a geometric rate of")),
    ],
    verificaciones=[
        Verificacion("las tablas 1 y 2 de Krueger", _v_krueger),
        Verificacion("la solución exacta cumple la ecuación de Bellman", _v_bellman),
        Verificacion("contracción de módulo β", _v_contraccion),
        Verificacion("el punto fijo no depende del arranque", _v_arranque),
        Verificacion("una malla más fina acerca el valor y la política", _v_malla),
    ],
)

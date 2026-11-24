"""simuladores/micro/modelos/nivel_02/u06_slutsky_hicks.py — efectos sustitución e ingreso, VC y VE (sección II).

El precio del bien 1 pasa de p1 a p1n. La variación de la demanda se separa en dos:
  Slutsky: se compensa hasta poder comprar la cesta inicial,   Δm = x1·Δp1                       (Varian, 8.1)
  Hicks:   se compensa hasta recuperar la utilidad inicial,    VC = E(p', U0) − E(p, U0)         (Nicholson, 5.57)
Utilidad CES de Jehle y Reny, u = (x1^ρ + x2^ρ)^(1/ρ), con e(p, u) = u·(p1^r + p2^r)^(1/r) y r = ρ/(ρ − 1). Reúne
Slutsky, Hicks, variación compensatoria y equivalente. El deslizador de ρ no pasa por 0, donde la forma no existe.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _demanda(p1, p2, m, rho):
    r = rho / (rho - 1)
    D = p1 ** r + p2 ** r
    return m * p1 ** (r - 1) / D, m * p2 ** (r - 1) / D


def _indice(p1, p2, rho):
    """e(p, 1): gasto mínimo para una unidad de utilidad."""
    r = rho / (rho - 1)
    return (p1 ** r + p2 ** r) ** (1 / r)


def _indiferencia(u, x1, rho):
    with np.errstate(all="ignore"):
        k = u ** rho - x1 ** rho
        return np.where(k > 0, np.abs(k) ** (1 / rho), np.nan)


def _cestas(p):
    """(inicial, compensada de Slutsky, compensada de Hicks, final) y las dos rentas compensadas."""
    p1, q, p2, m, rho = p["p1"], p["p1n"], p["p2"], p["m"], p["rho"]
    A = _demanda(p1, p2, m, rho)
    ms = m + A[0] * (q - p1)
    mh = m * _indice(q, p2, rho) / _indice(p1, p2, rho)
    return A, _demanda(q, p2, ms, rho), _demanda(q, p2, mh, rho), _demanda(q, p2, m, rho), ms, mh


def _ve(p):
    return p["m"] * (1 - _indice(p["p1"], p["p2"], p["rho"]) / _indice(p["p1n"], p["p2"], p["rho"]))


def _resultados(p):
    A, S, H, C, ms, mh = _cestas(p)
    return {"cambio total de x1": C[0] - A[0], "efecto sustitución (Hicks)": H[0] - A[0], "efecto ingreso (Hicks)": C[0] - H[0],
            "efecto sustitución (Slutsky)": S[0] - A[0], "efecto ingreso (Slutsky)": C[0] - S[0],
            "compensación de Slutsky Δm": ms - p["m"], "variación compensatoria": mh - p["m"], "variación equivalente": _ve(p)}


def _curvas(p):
    A, S, H, C, ms, mh = _cestas(p)
    p1, q, p2, m, rho = p["p1"], p["p1n"], p["p2"], p["m"], p["rho"]
    u0 = m / _indice(p1, p2, rho)
    ancho, alto = 1.15 * max(m / p1, m / q, mh / q), 1.15 * max(m, mh) / p2
    ancho = min(ancho, 3.2 * max(A[0], C[0], H[0]))
    x = np.linspace(0.004, 1, 400) * ancho
    recta = lambda r, pr: (np.array([0, min(ancho, r / pr)]), np.array([r, r - pr * min(ancho, r / pr)]) / p2)
    ind = _indiferencia(u0, x, rho)
    return {"lineas": {"recta inicial": (*recta(m, p1), config.AZUL2), "recta final": (*recta(m, q), config.ROJO),
                       "recta compensada (Hicks)": (*recta(mh, q), config.VERDE),
                       "indiferencia inicial $U_2$": (x, np.where(ind <= alto, ind, np.nan), config.MORADO)},
            "puntos": [(A[0], A[1], "A"), (H[0], H[1], "B"), (C[0], C[1], "C")],
            "anotacion": (f"A → B sustitución: {H[0] - A[0]:+.1f}\nB → C ingreso: {C[0] - H[0]:+.1f}\n"
                          f"VC $= {mh - m:.1f}$,  VE $= {_ve(p):.1f}$")}


def _ecuaciones_calibradas(p):
    A, S, H, C, ms, mh = _cestas(p)
    return [f"${p['p1']:.2f}\\,x_1 + {p['p2']:.2f}\\,x_2 = {p['m']:.0f} \\quad \\mathrm{{y}} \\quad {p['p1n']:.2f}\\,x_1 + {p['p2']:.2f}\\,x_2 = {p['m']:.0f}$",
            f"$x_1(p'_1, m) - x_1(p_1, m) = {C[0] - A[0]:.2f} = ({S[0] - A[0]:.2f}) + ({C[0] - S[0]:.2f})$",
            f"$\\Delta m = {A[0]:.2f} \\cdot ({p['p1n'] - p['p1']:.2f}) = {ms - p['m']:.2f}$",
            f"$E(p', U_0) = {mh:.2f}, \\quad VC = {mh - p['m']:.2f}$"]


_P0 = {"p1": 1.0, "p1n": 2.0, "p2": 1.0, "m": 100.0, "rho": 0.2}


def _v_varian():
    """Cuando ρ → 0 la CES es la Cobb-Douglas del ejemplo de Varian (capítulo 14): VC = 41, VE = 30."""
    r = [_resultados(dict(_P0, rho=e)) for e in (-5e-3, 5e-3)]
    vc, ve = np.mean([q["variación compensatoria"] for q in r]), np.mean([q["variación equivalente"] for q in r])
    return abs(vc - 100 * (2 ** .5 - 1)) < 1e-3 and abs(ve - (100 - 50 * 2 ** .5)) < 1e-3, \
        f"VC = {vc:.2f} (libro: 41); VE = {ve:.2f} (libro: 30)"


def _v_gasto():
    """E(p', U0) frente a la búsqueda del gasto mínimo a lo largo de la curva de indiferencia inicial."""
    peor = 0.0
    for rho in (-1.0, 0.2, 0.5):
        p = dict(_P0, rho=rho)
        A, S, H, C, ms, mh = _cestas(p)
        x = np.geomspace(H[0] / 8, H[0] * 8, 400001)
        g = p["p1n"] * x + p["p2"] * _indiferencia(p["m"] / _indice(1, 1, rho), x, rho)
        peor = max(peor, abs(float(np.nanmin(g)) / mh - 1), abs(float(x[int(np.nanargmin(g))]) / H[0] - 1) * 1e-3)
    return peor < 1e-7, f"error relativo máximo {peor:.1e}"


def _v_areas():
    """VC = área bajo la demanda compensada (Nicholson, figura 5.8b), por integración numérica; VE ≤ VC."""
    peor, orden = 0.0, True
    for rho, q in ((-1.0, 2.0), (0.2, 3.0), (0.5, 0.6)):
        r, u0 = _resultados(dict(_P0, rho=rho, p1n=q)), 100.0 / _indice(1, 1, rho)
        n = 20000
        P = 1 + (np.arange(n) + .5) * (q - 1) / n
        DH = _demanda(P, 1.0, u0 * _indice(P, 1.0, rho), rho)[0]
        peor = max(peor, abs(np.sum(DH) * (q - 1) / n - r["variación compensatoria"]))
        orden &= r["variación equivalente"] <= r["variación compensatoria"]
    return peor < 1e-5 and orden, f"diferencia máxima {peor:.1e}; VE ≤ VC en los tres casos"


def _v_slutsky():
    """Ecuación de Slutsky de Nicholson (5.22) con derivadas numéricas; Hicks y Slutsky coinciden en el límite."""
    peor, h = 0.0, 1e-5
    for rho in (-1.0, 0.2, 0.5):
        f = lambda q, m=100.0: _demanda(q, 1.0, m, rho)[0]
        u = 100.0 / _indice(1.0, 1.0, rho)
        hk = lambda q: f(q, u * _indice(q, 1.0, rho))
        izq = (f(1 + h) - f(1 - h)) / (2 * h)
        der = (hk(1 + h) - hk(1 - h)) / (2 * h) - f(1.0) * (f(1.0, 100 + h) - f(1.0, 100 - h)) / (2 * h)
        r = _resultados(dict(_P0, rho=rho, p1n=1 + 1e-4))
        peor = max(peor, abs(izq - der), abs(r["efecto sustitución (Hicks)"] / r["efecto sustitución (Slutsky)"] - 1))
    return peor < 2e-4, f"error máximo {peor:.1e}"


def _v_signo():
    """El efecto sustitución va siempre contra el precio (100 casos al azar, Hicks y Slutsky)."""
    rng, ok = np.random.default_rng(7), True
    for _ in range(100):
        p = {"p1": rng.uniform(.5, 4), "p1n": rng.uniform(.5, 4), "p2": rng.uniform(.5, 4), "m": 100.0,
             "rho": float(rng.choice([-4.9, -2.5, -1.0, -0.1, 0.2, 0.5, 0.8]))}
        r, d = _resultados(p), np.sign(p["p1n"] - p["p1"])
        ok &= r["efecto sustitución (Hicks)"] * d <= 1e-10 and r["efecto sustitución (Slutsky)"] * d <= 1e-10
    return ok, "100 cambios de precio: ninguna sustitución del signo del precio"


def _v_lineas():
    """La indiferencia dibujada tiene la utilidad inicial, A y B están en ella y cada cesta, en su recta."""
    peor = 0.0
    for rho in (-1.0, 0.2, 0.5):
        p = dict(_P0, rho=rho)
        c = _curvas(p)
        x, y, _c = c["lineas"]["indiferencia inicial $U_2$"]
        v = np.isfinite(y)
        u = lambda x, y: (x ** rho + y ** rho) ** (1 / rho)
        (ax, ay, _a), (bx, by, _b), (cx, cy, _d) = c["puntos"]
        u0 = u(ax, ay)
        peor = max(peor, float(np.max(np.abs(u(x[v], y[v]) / u0 - 1))), abs(u(bx, by) / u0 - 1),
                   abs(ax + ay - 100) / 100, abs(2 * cx + cy - 100) / 100, abs((2 * bx + by) / _cestas(p)[5] - 1))
    return peor < 1e-9, f"error relativo máximo {peor:.1e}"


MODELO = Modelo(
    id="u06", nivel=2, nombre="Efectos sustitución e ingreso; variación compensatoria y equivalente",
    xlabel="Cantidad del bien 1 ($x_1$)", ylabel="Cantidad del bien 2 ($x_2$)",
    parametros=[
        Parametro("p1n", _P0["p1n"], 0.5, 4, 0.1, "Precio nuevo del bien 1", grupo="precios", unidad="S/",
                  definicion="precio del bien 1 después del cambio"),
        Parametro("p1", _P0["p1"], 0.5, 4, 0.1, "Precio inicial del bien 1", grupo="precios", unidad="S/",
                  definicion="precio del bien 1 antes del cambio"),
        Parametro("p2", _P0["p2"], 0.5, 4, 0.1, "Precio del bien 2", grupo="precios", unidad="S/",
                  definicion="precio del bien 2, que no cambia"),
        Parametro("m", _P0["m"], 50, 200, 5, "Renta m", grupo="consumidor", unidad="S/",
                  definicion="lo que el consumidor gasta en los dos bienes"),
        Parametro("rho", _P0["rho"], -4.9, 0.8, 0.3, "Parámetro de sustitución ρ", grupo="consumidor",
                  definicion="cuanto mayor, más fácil es reemplazar un bien por otro sin cambiar de utilidad"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Cuando sube un precio, ¿cuánto de la caída del consumo es porque el bien se encareció frente a los otros y "
                 "cuánto porque uno es más pobre? ¿Cuánto dinero compensaría la subida?",
        contexto="Slutsky (1915) estudió por primera vez la demanda sin el concepto de una utilidad medible. Hicks (1939) compensa hasta "
                 "recuperar la utilidad inicial, y la variación compensatoria, según Jehle y Reny, la propuso también él.",
        autores="Slutsky (1915); Hicks (1939).",
        supuestos=["Utilidad CES de Jehle y Reny, conocida y estable.", "Solo cambia un precio.",
                   "El consumidor elige siempre lo mejor que puede pagar.",
                   "La compensación es en dinero y no cambia otros precios."],
        variables=[("x_1, x_2", "cestas A (inicial), B (compensada) y C (final) — endógenas"),
                   ("VC, VE", "medidas en dinero del cambio de bienestar — endógenas"),
                   ("p_1, p'_1, p_2, m", "precios y renta — exógenas")],
        ecuaciones=[
            Ecuacion("\\Delta m = x_1\\,\\Delta p_1", "compensación de Slutsky",
                     "la renta que deja comprar exactamente la cesta de antes",
                     Fuente(263, "141", 167, "la variación de la renta necesaria para que la antigua cesta sea asequible, tenemos que"), "[8.1]", relacion="literal"),
            Ecuacion("x_1(p'_1, m) - x_1(p_1, m) = [x_1(p'_1, m') - x_1(p_1, m)] + [x_1(p'_1, m) - x_1(p'_1, m')]", "identidad de Slutsky",
                     "efecto sustitución (precios relativos) más efecto renta (poder de compra)",
                     Fuente(263, "146", 172, "es igual al efecto-sustitución más el efecto-renta"), "s. n.", relacion="literal"),
            Ecuacion("e(p, u) = u\\,(p_1^r + p_2^r)^{1/r}", "función de gasto CES",
                     "con r = ρ/(ρ − 1): lo mínimo que cuesta llegar a u",
                     Fuente(1654, "44", 61, "for the expenditure function. A quick look back at Example 1.3 confirms"), "(E.5)", relacion="literal"),
            Ecuacion("VC = E(p_x^1, p_y, U_0) - E(p_x^0, p_y, U_0)", "variación compensatoria",
                     "lo que habría que dar, a los precios nuevos, para volver a la utilidad inicial",
                     Fuente(794, "145", 163, "para compensar el incremento de precio, requeriría una compensación"), "(5.57)", relacion="literal",
                     notacion="x → bien 1; y → bien 2; E → e; p_x^1 → p1n")],
        derivacion=["m' - m = x_1\\,(p'_1 - p_1) \\quad (\\mathrm{Slutsky})",
                    "u_0 = \\frac{m}{(p_1^r + p_2^r)^{1/r}}",
                    "VC = e(p', u_0) - m = m\\,[\\frac{(p_1'^r + p_2^r)^{1/r}}{(p_1^r + p_2^r)^{1/r}} - 1]",
                    "u_1 = \\frac{m}{(p_1'^r + p_2^r)^{1/r}}, \\quad VE = m - e(p, u_1) \\quad (\\mathrm{Varian,\\ p.\\ 267})"],
        intuicion="Subir un precio hace dos cosas a la vez: abarata relativamente lo demás y empobrece. De A a B el consumidor se "
                  "queda en su curva de indiferencia y solo cambia de bien; de B a C se le quita la compensación y compra menos "
                  "de todo. La VC es el tamaño de esa compensación.",
        equilibrio="Cada cesta es un óptimo: A y B tocan la misma curva de indiferencia; B y C son de rectas paralelas. La "
                   "sustitución nunca tiene el signo del precio; el efecto ingreso puede tenerlo si el bien es inferior (u07).",
        limitaciones=["La CES es homotética: aquí el efecto ingreso refuerza siempre a la sustitución.",
                      "VC y VE difieren porque usan precios distintos; con utilidad cuasilineal coinciden.",
                      "Calibración ilustrativa: los precios y la renta son los del ejemplo de Varian."],
        evolucion="u05 halla cada óptimo; u07 muestra un bien Giffen, donde el efecto ingreso gana; u02 usa el excedente como "
                  "aproximación de estas medidas.",
        fuentes=[Fuente(263, "143", 169, "se denomina algunas veces variación de la demanda compensada",
                        "definición del efecto sustitución de Slutsky"),
                 Fuente(263, "267", 293, "mina variación equivalente de la renta", "definición de la variación equivalente"),
                 Fuente(263, "269", 295, "el consumidor necesitaría alrededor de 141",
                        "el ejemplo Cobb-Douglas de VC y VE"),
                 Fuente(1654, "181", 198, "is called the compensating variation, and it was originally suggested by Hicks",
                        "definición de la variación compensatoria"),
                 Fuente(794, "146", 164, "mediante el área sombreada debajo de la curva de demanda compensada",
                        "la VC como área bajo la demanda compensada")],
        graficos=[FuenteGrafica("reproduce", Fuente(794, "127", 145, "el efecto sustitución como un movimiento al punto B sobre la curva inicial de indiferencia"), "FIGURA 5.4",
                                ejes="cantidad de x (aquí x1) en el horizontal y de y (aquí x2) en el vertical",
                                como="rectas inicial, final y paralela por B, y la indiferencia inicial U2; la final U1, sin trazar, pasa por C")],
    ),
    escenarios=[
        Escenario("baja_precio", "el precio baja de 1 a 0,6 en vez de subir", {"p1n": 0.6},
                  "Los dos efectos aumentan x1, porque el bien es normal. La VC es negativa: tras la rebaja "
                  "habría que quitarle dinero para devolverlo a la utilidad inicial. La VE, también: es lo que habría que darle en vez de rebajar.",
                  cadena=["↓p₁", "movimiento a lo largo de U₂ hasta B", "los ingresos reales aumentan", "los dos efectos: ↑x₁"],
                  fuente=Fuente(794, "126", 144, "el efecto ingreso y el efecto sustitución provocan que el individuo compre")),
        Escenario("complementarios", "casi complementarios perfectos (ρ = −4,9)", {"rho": -4.9},
                  "Al girar la recta la cesta casi no cambia: la sustitución es casi nula y casi toda la variación es efecto renta.",
                  cadena=["↓ρ", "curva en escuadra", "sustitución casi nula", "casi todo es efecto renta"],
                  fuente=Fuente(263, "150", 176, "La variación de la demanda se debe totalmente al efecto-renta")),
        Escenario("sustitutos", "casi sustitutos perfectos (ρ = 0,8)", {"rho": 0.8},
                  "Casi toda la variación es sustitución: el consumidor se pasa al otro bien y hace falta poca compensación.",
                  cadena=["↑ρ", "curva casi recta", "sustitución grande", "efecto renta pequeño", "↓VC"],
                  fuente=Fuente(263, "150", 176, "Toda la variación de la demanda se debe al efecto-sustitución")),
    ],
    verificaciones=[
        Verificacion("VC y VE del ejemplo de Varian", _v_varian),
        Verificacion("e(p', u0) = gasto mínimo sobre la curva (búsqueda)", _v_gasto),
        Verificacion("VC como área bajo la demanda compensada", _v_areas),
        Verificacion("ecuación de Slutsky y límite de los dos métodos", _v_slutsky),
        Verificacion("la sustitución va siempre contra el precio", _v_signo),
        Verificacion("la curva y los puntos dibujados cumplen sus ecuaciones", _v_lineas),
    ],
)

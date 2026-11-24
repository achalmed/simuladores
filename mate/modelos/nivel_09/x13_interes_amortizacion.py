"""simuladores/mate/modelos/nivel_09/x13_interes_amortizacion.py — interés compuesto, anualidades y amortización (sección IX).

¿Por qué los primeros años de un crédito casi no bajan la deuda? Préstamo K a tasa nominal j, con m cuotas al año durante n
años; tasa por período i = j/m, N = n·m cuotas iguales:
  K = A·[1 − (1+i)^(−N)]/i  ⇒  A = i·K/[1 − (1+i)^(−N)]
  saldo: b(t+1) = (1+i)·b(t) − A,   cuota = interés i·b(t) + amortización
Tasa efectiva anual (1 + j/m)^m − 1.
Reúne: capitalización, valor presente de una anualidad, cuota, tabla de amortización, tasa efectiva. La base es el crédito de Serrano (15 años, 180 cuotas).
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _cuota(K, i, N):
    return K * i / (1 - (1 + i) ** (-N))


def _tabla(K, i, N, A):
    """(saldos, intereses, amortizaciones): N+1 saldos y N períodos, por la recurrencia de la tabla."""
    b, s, it, am = K, [K], [], []
    for _ in range(N):
        x = i * b
        b = b - (A - x)
        s.append(b)
        it.append(x)
        am.append(A - x)
    return np.array(s), np.array(it), np.array(am)


def _datos(p):
    m, N = int(round(p["m"])), int(round(p["n"])) * int(round(p["m"]))
    i = p["j"] / 100 / m
    return m, N, i, _cuota(p["K"], i, N)


def _resultados(p):
    m, N, i, A = _datos(p)
    s, it, am = _tabla(p["K"], i, N, A)
    tea = (1 + i) ** m - 1
    mitad = int(np.argmax(s <= p["K"] / 2))
    return {"cuota por período": A, "interés total pagado": A * N - p["K"], "interés en la primera cuota (%)": 100 * it[0] / A,
            "años hasta deber la mitad": mitad / m, "tasa efectiva anual (%)": 100 * tea, "años en que se duplica un depósito": float(np.log(2) / np.log(1 + tea))}


def _curvas(p):
    m, N, i, A = _datos(p)
    _s, it, am = _tabla(p["K"], i, N, A)
    z = np.arange(1, N + 1.0)
    r = _resultados(p)
    return {"lineas": {"cuota": (z, np.full(N, A), config.GRIS), "interés": (z, it, config.ROJO),
                       "amortización": (z, am, config.AZUL2)},
            "anotacion": (f"cuota {A:,.3f} ({N} cuotas)\n"
                          f"interés total {r['interés total pagado']:,.1f}\n"
                          f"TEA {r['tasa efectiva anual (%)']:.2f} %")}


def _ecuaciones_calibradas(p):
    m, N, i, A = _datos(p)
    return [f"$i = {p['j'] / 100:.4f} / {m} = {i:.5f}, \\quad N = {N}$",
            f"$A = \\frac{{{i:.5f} \\times {p['K']:.0f}}}{{1 - (1 + {i:.5f})^{{-{N}}}}} = {A:.2f}$",
            f"$b_{{t+1}} = {1 + i:.5f}\\,b_t - {A:.3f}, \\quad b_0 = {p['K']:.0f}$",
            f"$TEA = (1 + {i:.5f})^{{{m}}} - 1 = {(1 + i) ** m - 1:.5f}$"]


_P0 = {"K": 100.0, "j": 17.5, "n": 15.0, "m": 12.0}


def _v_sydsaeter():
    """Ejemplo 11.6.1 de Sydsæter et al.: 50 000 a 15 % en cinco cuotas anuales de 14 915,78 y su tabla."""
    A = _cuota(50000, 0.15, 5)
    s, it, am = _tabla(50000.0, 0.15, 5, A)
    ok = abs(A - 14915.78) < 5e-3 and np.allclose(it, [7500, 6387.63, 5108.41, 3637.31, 1945.55], atol=6e-3) \
        and np.allclose(s[1:5], [42584.22, 34056.07, 24248.70, 12970.23], atol=6e-3) and abs(s[5]) < 1e-8
    return ok, f"cuota {A:.2f}; intereses y saldos de la tabla al céntimo; saldo final {abs(s[5]):.0e}"


def _v_ramirez():
    """Ejemplo 7.3 de Ramírez: 1 800 000 al 20 % nominal semestral en 6 pagos semestrales de 413 293,28."""
    A = _datos({"K": 1800000.0, "j": 20.0, "n": 3.0, "m": 2.0})[3]
    return abs(A - 413293.28) < 6e-3, f"cuota {A:.2f} con i = 20 %/2 = 10 % semestral"


def _v_saldo():
    """El saldo de la recurrencia es el valor presente de las cuotas que faltan (solución de la ecuación en diferencias)."""
    m, N, i, A = _datos(_P0)
    s = _tabla(_P0["K"], i, N, A)[0]
    vp = A * (1 - (1 + i) ** (-(N - np.arange(N + 1.0)))) / i
    return float(np.max(np.abs(s - vp))) < 1e-9, f"diferencia máxima {float(np.max(np.abs(s - vp))):.1e} en {N} períodos"


def _v_anualidad():
    """La fórmula de la anualidad es la suma descontada una por una; con N → ∞ tiende a A/i."""
    i, N = 0.06, 25
    suma = sum(1 / (1 + i) ** k for k in range(1, N + 1))
    inf = (1 - (1 + i) ** (-2000)) / i
    return abs(suma - (1 - (1 + i) ** (-N)) / i) < 1e-12 and abs(inf - 1 / i) < 1e-9, f"suma {suma:.6f} = fórmula; perpetuidad {inf:.4f} = 1/i"


def _v_serrano():
    """Serrano, cuadro 9.1: 100 millones a 1,46 % mensual en 180 cuotas: cuota 1 576 151; en la 120, interés 925 172."""
    i = 1.19 ** (1 / 12) - 1
    A = _cuota(100e6, i, 180)
    _s, it, am = _tabla(100e6, i, 180, A)
    return abs(A - 1576151) < 60 and abs(it[119] - 925172) < 60 and abs(am[119] - 650980) < 60, \
        f"cuota {A:,.0f}; cuota 120: interés {it[119]:,.0f} y amortización {am[119]:,.0f}"


def _v_continuo():
    """Capitalizar cada vez más seguido tiende a e^j: TEA → e^j − 1."""
    j = 0.12
    v = [(1 + j / m) ** m - 1 for m in (1, 12, 365, 10 ** 6)]
    return v == sorted(v) and abs(v[-1] - (np.exp(j) - 1)) < 1e-6, f"TEA con m = 1, 12, 365, 10⁶: {', '.join(f'{100 * x:.4f}' for x in v)} %"


def _v_figura():
    """Figura 9.3 de Serrano: las dos curvas suman la cuota, y la amortización crece a razón de 1 + i por período."""
    (_z, A, _a), (_z2, it, _b), (_z3, am, _c) = _curvas(_P0)["lineas"].values()
    i = _datos(_P0)[2]
    e1, e2 = float(np.max(np.abs(it + am - A))), float(np.max(np.abs(am[1:] - (1 + i) * am[:-1])))
    return e1 < 1e-12 and e2 < 1e-12 and abs(am.sum() - _P0["K"]) < 1e-9, f"suma {e1:.0e}; crecimiento {e2:.0e}; Σ amortización = K"


MODELO = Modelo(
    id="x13", nivel=9, nombre="Interés compuesto y amortización: por qué la deuda tarda en bajar",
    xlabel="Número de la cuota", ylabel="Miles de soles por cuota",
    parametros=[
        Parametro("K", _P0["K"], 10, 300, 10, "Préstamo K", grupo="crédito", unidad="miles de S/",
                  definicion="lo que se recibe hoy"),
        Parametro("j", _P0["j"], 1, 40, 0.5, "Tasa nominal anual j", grupo="crédito", unidad="%",
                  definicion="tasa anunciada; se reparte entre las cuotas del año"),
        Parametro("n", _P0["n"], 2, 30, 1, "Plazo", grupo="crédito", unidad="años", definicion="años en que se devuelve"),
        Parametro("m", _P0["m"], 1, 12, 1, "Cuotas por año m", grupo="crédito", unidad="cuotas",
                  definicion="cuántas veces al año se capitaliza y se paga"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="En una hipoteca a 15 años con cuota fija, ¿por qué la mitad de la deuda se paga recién en los últimos tres años y medio?",
        contexto="El interés compuesto es una progresión geométrica. La cuota fija del sistema francés reparte la misma suma todos "
                 "los meses entre un interés que baja y una devolución que sube: el reparto, no la cuota, es lo que cambia.",
        autores="Modelo de manual: aquí, Sydsæter et al. (anualidad y cuota), Ramírez (tabla) y Serrano (la figura).",
        supuestos=["Tasa fija y cuotas iguales al final de cada período.", "Sin comisiones ni pagos adelantados.",
                   "La tasa por período es la nominal dividida entre m."],
        variables=[("A, b(t)", "cuota y saldo — endógenas"), ("K, j, n, m", "condiciones del crédito — exógenas")],
        ecuaciones=[Ecuacion(r"P_n = \frac{a}{1+r} + \ldots + \frac{a}{(1+r)^n} = \frac{a}{r}\,\left[1 - \frac{1}{(1+r)^n}\right]", "anualidad",
                             "el préstamo es el valor presente de las cuotas",
                             Fuente(9818, "415", 434, "where each payment is at the end of the period"), "(11.5.2)", relacion="literal",
                             notacion="Pₙ → K; a → A; r → i; n → N"),
                    Ecuacion(r"a = \frac{r K}{1 - (1 + r)^{-n}}", "cuota", "despejando la cuota de la anualidad",
                             Fuente(9818, "420", 439, "Solving for a yields"), "(11.6.2)", relacion="literal",
                             notacion="a → A; r → i; n → N"),
                    Ecuacion(r"b_{t+1} = (1 + r)\,b_t - a, \quad b_0 = K, \quad b_n = 0", "saldo",
                             "una ecuación en diferencias de primer orden (x16)",
                             Fuente(9818, "428", 447, "Equation (11.8.4) gives the solution to this difference equation"), "s. n.", relacion="literal",
                             notacion="a → A; r → i; n → N"),
                    Ecuacion(r"R = \left(1 + \frac{r}{n}\right)^n - 1", "tasa efectiva anual",
                             "lo que de verdad crece la deuda en un año si se capitaliza n veces",
                             Fuente(9818, "401", 420, "the effective yearly rate, R, is"), "(11.1.2)", relacion="literal",
                             notacion="r → j; n → m")],
        derivacion=[r"S = v + v^2 + \ldots + v^N, \quad v = 1/(1+i)",
                    r"S - v S = v - v^{N+1} \Rightarrow S = \frac{1 - v^N}{i}",
                    r"K = A\,S \Rightarrow A = \frac{i K}{1 - (1+i)^{-N}}"],
        intuicion="Al principio se debe casi todo y el interés se come la cuota; lo poco que sobra baja el saldo. Con el saldo más "
                  "bajo, el mes siguiente sobra un poco más. La bola de nieve corre a favor del deudor, pero tarde.",
        equilibrio="El saldo llega a cero exactamente en la última cuota: es la condición que fija A.",
        limitaciones=["Calibración ilustrativa; la base es casi la de Serrano (1,46 % mensual).", "Aquí j es nominal y sin comisiones ni seguros: una tasa efectiva hay que "
                      "convertirla antes.", "Con tasa variable hay que recalcular la cuota en cada cambio."],
        evolucion="Igualar a cero el valor presente de un proyecto da la TIR (x14); descontar los pagos de un bono, su precio "
                  "(x15); el saldo es una ecuación en diferencias (x16).",
        graficos=[FuenteGrafica("reproduce", Fuente(341, "267", 269, "Descomposición de la cuota entre pago por interés y amortización a capital"),
                                "Figura 9.3", ejes="la obra: mes y pesos; aquí: número de la cuota y miles de soles",
                                como="la cuota constante, la parte de interés y la de amortización; con m = 1 es también la figura "
                                     "11.6.1 de Sydsæter et al., que la dibuja en barras")],
        fuentes=[Fuente(9818, "415", 434, "An annuity is a sequence of equal payments over some time span",
                        "valor presente de una anualidad (11.5.2)"),
                 Fuente(9818, "420", 439, "To illustrate how the interest part and the principal repayment part", "la tabla del ejemplo 11.6.1"),
                 Fuente(705, "222", 222, "se realiza una tabla de amortización, la cual, es un cuadro", "qué es la tabla de amortización"),
                 Fuente(705, "225", 225, "se va a cancelar en 6 pagos semestrales", "el ejemplo 7.3"),
                 Fuente(9818, "427", 446, "A particular case of the difference equation in", "el saldo como ecuación en diferencias")],
    ),
    escenarios=[
        Escenario("cinco_anuales", "50 al 15 % en cinco cuotas anuales (ejemplo 11.6.1)", {"K": 50.0, "j": 15.0, "n": 5.0, "m": 1.0},
                  "La cuota es 14,916: la primera paga 7,5 de interés y la última apenas 1,9.",
                  cadena=["cinco cuotas iguales", "el interés baja con el saldo", "la amortización sube", "saldo final 0"],
                  fuente=Fuente(9818, "419", 438, "A person borrows $50 000 at the beginning of a year")),
        Escenario("cinco_mensual", "el mismo préstamo en cuotas mensuales (ejemplo 11.6.2)", {"K": 50.0, "j": 15.0, "n": 5.0, "m": 12.0},
                  "Se paga un poco cada mes y el saldo baja antes: menos interés total, aunque la tasa efectiva es mayor.",
                  cadena=["↑m", "se amortiza desde el primer mes", "↓ interés total", "↑ TEA"],
                  fuente=Fuente(9818, "421", 440, "is being repaid by equal monthly payments")),
        Escenario("semestral", "180 al 20 % en seis pagos semestrales (ejemplo 7.3 de Ramírez)", {"K": 180.0, "j": 20.0, "n": 3.0, "m": 2.0},
                  "La cuota es 41,33 (en el texto, con 1 800 000, 413 293,28): al 10 % semestral.",
                  cadena=["i = 20 %/2", "seis cuotas", "A = iK/[1 − (1+i)⁻⁶]", "tabla de amortización"],
                  fuente=Fuente(705, "225", 225, "se va a cancelar en 6 pagos semestrales")),
    ],
    verificaciones=[
        Verificacion("Sydsæter et al., ejemplo 11.6.1: tabla completa", _v_sydsaeter),
        Verificacion("Ramírez, ejemplo 7.3: cuota semestral", _v_ramirez),
        Verificacion("saldo = valor presente de lo que falta", _v_saldo),
        Verificacion("anualidad = suma geométrica; perpetuidad", _v_anualidad),
        Verificacion("Serrano, cuadro 9.1: crédito a 180 meses", _v_serrano),
        Verificacion("capitalización continua como límite", _v_continuo),
        Verificacion("la figura: interés y amortización suman la cuota", _v_figura),
    ],
)

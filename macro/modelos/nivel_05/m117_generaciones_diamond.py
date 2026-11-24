"""simuladores/macro/modelos/nivel_05/m117_generaciones_diamond.py — generaciones traslapadas: el modelo de Diamond (nivel 5).

La exposición de Romer (§2.8 a 2.11). Cada persona vive dos periodos: trabaja y ahorra en el primero, consume lo ahorrado en el segundo.
  ahorro      s(r) = (1 + r)^((1−θ)/θ) / [(1 + ρ)^(1/θ) + (1 + r)^((1−θ)/θ)]            (2.55)
  movimiento  k_{t+1} = s(f'(k_{t+1}))·[f(k_t) − k_t f'(k_t)]/[(1 + n)(1 + g)]           (2.59)
  con θ = 1 y f(k) = k^α:  k_{t+1} = (1 − α)k_t^α/[(1 + n)(1 + g)(2 + ρ)]                (2.60)
Con g = 0, la regla de oro es f'(k) = n: si f'(k*) < n hay ineficiencia dinámica.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


def _ahorro(p, r):
    """Fracción del salario que ahorra el joven, (2.55)."""
    e = (1 + np.asarray(r, float)) ** ((1 - p["theta"]) / p["theta"])
    return e / ((1 + p["rho"]) ** (1 / p["theta"]) + e)


def _siguiente(p, k):
    """k_{t+1} para cada k_t: la raíz de (2.59) con g = 0, por bisección en ln k_{t+1}."""
    k = np.atleast_1d(np.asarray(k, float))
    w = (1 - p["alfa"]) * k ** p["alfa"]
    lo, hi = np.full(k.shape, -60.0), np.log(np.maximum(w, 1e-30))         # no se puede ahorrar más que el salario
    for _ in range(70):
        m = (lo + hi) / 2
        u = np.exp(m)
        menos = u * (1 + p["n"]) < _ahorro(p, p["alfa"] * u ** (p["alfa"] - 1)) * w
        lo, hi = np.where(menos, m, lo), np.where(menos, hi, m)
    return np.exp((lo + hi) / 2)


def _estacionario(p):
    """k* positivo: la recta de 45 grados corta a la curva (bisección en ln k)."""
    lo, hi = -40.0, 10.0
    for _ in range(80):
        m = (lo + hi) / 2
        u = np.exp(m)
        s = float(_ahorro(p, p["alfa"] * u ** (p["alfa"] - 1)))
        lo, hi = (m, hi) if s * (1 - p["alfa"]) * u ** p["alfa"] > u * (1 + p["n"]) else (lo, m)
    return float(np.exp((lo + hi) / 2))


def _oro(p):
    return (p["alfa"] / p["n"]) ** (1 / (1 - p["alfa"]))


def _senda(p, T=12):
    k = [p["k0"] * _estacionario(p)]
    for _ in range(T):
        k.append(float(_siguiente(p, k[-1])[0]))
    return np.array(k)


def _resultados(p):
    k, oro = _estacionario(p), _oro(p)
    r = p["alfa"] * k ** (p["alfa"] - 1)
    h = 1e-4 * k
    lam = float((_siguiente(p, k + h) - _siguiente(p, k - h))[0] / (2 * h))
    c = lambda z: z ** p["alfa"] - p["n"] * z                                                          # noqa: E731
    return {"capital estacionario k*": k, "producto estacionario y*": k ** p["alfa"], "capital de la regla de oro": oro,
            "rendimiento del capital r* por periodo": r, "fracción del salario que se ahorra": float(_ahorro(p, r)),
            "consumo total estacionario": c(k), "consumo que se gana con la regla de oro": c(oro) - c(k),
            "ineficiencia dinámica (1 sí)": float(r < p["n"]), "fracción de la brecha que queda tras un periodo λ": lam}


def _curvas(p):
    k, oro, s = _estacionario(p), _oro(p), _senda(p)
    tope = 1.25 * max(k, s[0], min(oro, 2.5 * k))
    z = np.linspace(0, tope, 240) ** 2 / tope                                # más puntos cerca de cero, donde la curva se empina
    x, y = [s[0]], [0.0]
    for a, b in zip(s[:-1], s[1:]):                                          # escalera: de (a, a) a (a, b) y a (b, b)
        x += [a, b]
        y += [b, b]
    R = _resultados(p)
    return {"lineas": {"$k_{t+1}$ en función de $k_t$": (z, np.where(z > 0, _siguiente(p, np.maximum(z, 1e-12)), 0.0), config.AZUL2),
                       "recta de 45 grados": (np.array([0, tope]), np.array([0, tope]), config.GRIS),
                       "camino de la economía": (np.array(x), np.array(y), config.ROJO)},
            "puntos": [(k, k, "$k^*$")] + ([(oro, oro, "regla de oro")] if oro <= tope and abs(oro - k) > 0.06 * tope else []),
            "anotacion": (f"$k^* = {k:.4g}$, regla de oro {oro:.4g}\n$r^* = {R['rendimiento del capital r* por periodo']:.2f}$ y "
                          f"$n = {p['n']:.2f}$: " + ("ineficiencia dinámica" if R["ineficiencia dinámica (1 sí)"] else "eficiente"))}


def _ecuaciones_calibradas(p):
    R = _resultados(p)
    lin = [f"$k_{{t+1}} = \\frac{{s(r_{{t+1}})}}{{{1 + p['n']:.2f}}}\\,{1 - p['alfa']:.3f}\\,k_t^{{{p['alfa']:.3f}}}$",
           f"$s(r^*) = {R['fracción del salario que se ahorra']:.4f}$, con $r^* = {R['rendimiento del capital r* por periodo']:.3f}$",
           f"$f'(k_{{GR}}) = n \\Rightarrow k_{{GR}} = ({p['alfa']:.3f}/{p['n']:.2f})^{{1/{1 - p['alfa']:.3f}}} = {_oro(p):.4g}$"]
    return lin


_P0 = {"alfa": 0.33, "rho": 1.0, "theta": 1.0, "n": 0.5, "k0": 0.25}


def _v_log():
    """Con θ = 1 la raíz numérica de (2.59) coincide con (2.60), y k* con (2.62)."""
    peor = 0.0
    for q in ({}, {"alfa": 0.1}, {"rho": 0.0, "n": 0.2}):
        p = dict(_P0, **q)
        z = np.array([0.001, 0.02, 0.1, 0.5])
        f = (1 - p["alfa"]) * z ** p["alfa"] / ((1 + p["n"]) * (2 + p["rho"]))
        ks = ((1 - p["alfa"]) / ((1 + p["n"]) * (2 + p["rho"]))) ** (1 / (1 - p["alfa"]))
        peor = max(peor, float(np.max(np.abs(_siguiente(p, z) / f - 1))), abs(_estacionario(p) / ks - 1))
    return peor < 1e-12, f"diferencia relativa máxima {peor:.0e}"


def _v_euler():
    """El ahorro (2.55) maximiza la utilidad (2.43): búsqueda en malla fina para cuatro θ y tres tasas."""
    peor = 0.0
    for th in (0.5, 1.0, 2.0, 3.0):
        for r in (0.2, 1.0, 4.0):
            p = dict(_P0, theta=th)
            s = np.linspace(1e-4, 1 - 1e-4, 200001)
            u = (lambda c: np.log(c)) if th == 1 else (lambda c: c ** (1 - th) / (1 - th))
            v = u(1 - s) + u((1 + r) * s) / (1 + p["rho"])
            peor = max(peor, abs(s[int(np.argmax(v))] - float(_ahorro(p, r))))
    return peor < 1e-5, f"diferencia máxima de la tasa de ahorro: {peor:.1e}"


def _v_lambda():
    """Con θ = 1, λ = α: cada periodo se cierra la fracción 1 − α de la brecha (2.64 a 2.66)."""
    e = max(abs(_resultados(dict(_P0, alfa=a))["fracción de la brecha que queda tras un periodo λ"] - a) for a in (0.1, 0.33, 0.45))
    return e < 1e-6, f"|λ − α| ≤ {e:.0e}"


def _v_ineficiencia():
    """Hay ineficiencia exactamente cuando [α/(1 − α)](1 + n)(2 + ρ) < n (2.69); y entonces bajar a la regla de oro da más en todo periodo."""
    ok, casos = True, 0
    for a in np.linspace(0.05, 0.45, 17):
        p = dict(_P0, alfa=float(a))
        R = _resultados(p)
        ok &= bool(R["ineficiencia dinámica (1 sí)"]) == (a / (1 - a) * 1.5 * 3 < 0.5) == (R["capital estacionario k*"] > R["capital de la regla de oro"])
        if R["ineficiencia dinámica (1 sí)"]:
            k, g = R["capital estacionario k*"], R["capital de la regla de oro"]
            antes = k ** a - p["n"] * k
            ok &= k ** a + (k - g) - p["n"] * g > antes and g ** a - p["n"] * g > antes
            casos += 1
    return ok and casos > 0, f"17 valores de α, {casos} ineficientes: la regla de oro da más consumo en el primer periodo y en los demás"


def _v_estable():
    """Desde cualquier capital inicial positivo se llega a k* sin pasarse (monótono)."""
    ok = True
    for k0 in (0.05, 0.5, 2.0):
        s = _senda(dict(_P0, k0=k0), 30)
        ok &= abs(s[-1] / _estacionario(_P0) - 1) < 1e-6 and np.all(np.diff(s) * (1 - k0) >= -1e-12)
    return bool(ok), "desde 0,05, 0,5 y 2 veces k*: convergencia monótona"


MODELO = Modelo(
    id="m117", nivel=5, nombre="Generaciones traslapadas (Diamond)",
    xlabel="Capital por trabajador efectivo hoy ($k_t$)", ylabel="Mañana ($k_{t+1}$)",
    parametros=[
        Parametro("rho", _P0["rho"], 0, 3, 0.1, "Impaciencia ρ", grupo="preferencias", unidad="por periodo",
                  definicion="cuánto pesa menos la vejez que la juventud; un periodo es media vida"),
        Parametro("theta", _P0["theta"], 0.5, 3, 0.1, "Aversión a variar el consumo θ", grupo="preferencias", unidad="",
                  definicion="con 1 el ahorro no depende del interés; con más, sube cuando el interés baja"),
        Parametro("alfa", _P0["alfa"], 0.05, 0.45, 0.01, "Participación del capital α", grupo="tecnología", unidad="",
                  definicion="exponente del capital en la producción; el resto es salario"),
        Parametro("n", _P0["n"], 0.1, 1, 0.05, "Crecimiento de la población n", grupo="tecnología", unidad="por periodo",
                  definicion="cuánto más numerosa es cada generación que la anterior"),
        Parametro("k0", _P0["k0"], 0.05, 2, 0.05, "Capital inicial (veces k*)", grupo="arranque", unidad="veces",
                  definicion="capital con que se empieza, como proporción del estacionario"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    notas="Un periodo es media vida; calibración ilustrativa.",
    ficha=Ficha(
        pregunta="Si todos deciden bien y los mercados son competitivos, ¿puede una economía ahorrar demasiado?",
        contexto="En Ramsey una familia vive para siempre. En el modelo de Diamond la gente nace y muere: cada generación ahorra para su propia "
                 "vejez y nadie pesa lo que eso significa para las que vienen. Por eso el mercado puede acumular más capital del que conviene.",
        autores="Diamond (1965). La exposición es de Romer.",
        supuestos=["Cada persona vive dos periodos y solo trabaja en el primero.", "Competencia perfecta, producción k^α, sin depreciación ni progreso técnico (g = 0).",
                   "El capital de mañana es lo que ahorran los jóvenes de hoy."],
        variables=[("k_t", "capital por trabajador — endógena"), ("s(r)", "fracción del salario ahorrada — endógena"),
                   ("ρ, θ", "preferencias"), ("α, n", "tecnología y población")],
        ecuaciones=[
            Ecuacion(r"U_t = \frac{C_{1t}^{1-\theta}}{1-\theta} + \frac{1}{1+\rho}\,\frac{C_{2t+1}^{1-\theta}}{1-\theta}", "utilidad de una vida",
                     "consumo de joven y, descontado, de viejo", Fuente(378, "78", 100, "We again assume constant-relative-risk-aversion utility"), "(2.43)",
                     relacion="literal"),
            Ecuacion(r"C_{1t} + \frac{1}{1 + r_{t+1}}\,C_{2t+1} = A_t w_t", "presupuesto de una vida", "el salario paga los dos consumos",
                     Fuente(378, "79", 101, "yields the individual"), "(2.45)", relacion="literal"),
            Ecuacion(r"s(r) = \frac{(1+r)^{(1-\theta)/\theta}}{(1+\rho)^{1/\theta} + (1+r)^{(1-\theta)/\theta}}", "tasa de ahorro",
                     "cuánto del salario se guarda según el interés", Fuente(378, "80", 102, "denote the fraction of"), "(2.55)", relacion="literal"),
            Ecuacion(r"k_{t+1} = \frac{1}{(1+n)(1+g)}\,s(f'(k_{t+1}))\,[f(k_t) - k_t f'(k_t)]", "movimiento del capital",
                     "lo que ahorran los jóvenes, repartido entre los trabajadores de mañana", Fuente(378, "81", 103, "implicitly deﬁnes"), "(2.59)",
                     relacion="literal", notacion="aquí g = 0"),
            Ecuacion(r"k_{t+1} = \frac{1}{(1+n)(1+g)}\,\frac{1}{2+\rho}\,(1-\alpha)\,k_t^{\alpha}", "caso logarítmico", "con θ = 1 el ahorro es 1/(2 + ρ) del salario",
                     Fuente(378, "82", 104, "the fraction of labor income saved is"), "(2.60)", relacion="literal"),
            Ecuacion(r"k^* = \left[\frac{1-\alpha}{(1+n)(1+g)(2+\rho)}\right]^{1/(1-\alpha)}", "senda de crecimiento equilibrado", "donde la curva corta a la recta de 45 grados",
                     Fuente(378, "84", 106, "Solving this expression for"), "(2.62)", relacion="literal"),
            Ecuacion(r"f'(k_{GR}) = n", "regla de oro", "el capital que da más consumo total por trabajador, con g = 0",
                     Fuente(378, "89", 111, "The golden-rule capital stock therefore"), "s. n.", relacion="literal"),
            Ecuacion(r"f'(k^*) = \frac{\alpha}{1-\alpha}\,(1+n)(2+\rho)", "rendimiento estacionario", "puede ser menor que n si α es pequeño",
                     Fuente(378, "88", 110, "Thus the marginal product of capital on the balanced growth path"), "(2.69)", relacion="literal",
                     notacion="con θ = 1, f(k) = k^α y g = 0")],
        derivacion=[r"\frac{C_{2t+1}}{C_{1t}} = \left(\frac{1 + r_{t+1}}{1+\rho}\right)^{1/\theta}",
                    r"C_{1t} + \frac{(1+r_{t+1})^{(1-\theta)/\theta}}{(1+\rho)^{1/\theta}}\,C_{1t} = A_t w_t",
                    r"C_{1t} = [1 - s(r_{t+1})]\,A_t w_t",
                    r"K_{t+1} = s(r_{t+1})\,L_t A_t w_t",
                    r"k^* = \frac{1}{(1+n)(1+g)}\,\frac{1}{2+\rho}\,(1-\alpha)\,k^{*\alpha}"],
        intuicion="Los jóvenes solo tienen una forma de consumir de viejos: guardar capital, aunque rinda poco. Si rinde menos que el crecimiento de la "
                  "población, más le valdría a cada generación dar algo a la anterior y recibirlo de la siguiente; pero ese trato no lo hace el mercado.",
        equilibrio="La curva corta a la recta de 45 grados en un solo k* positivo y estable: la escalera lleva a él desde cualquier capital.",
        limitaciones=["Se toma g = 0, como la obra al tratar la eficiencia.", "Con otras funciones puede haber varios equilibrios o ninguno (figura 2.13 de Romer).",
                      "El capital se usa un periodo entero: medir r y n por periodo exige pensar en décadas.", "Calibración ilustrativa."],
        evolucion="Es Solow (m26) con el ahorro decidido por vidas finitas; con familias eternas es Ramsey (x22). Aquí la deuda pública no es neutral: compárese con m67. "
                  "La regla de oro es la de m28.",
        fuentes=[Fuente(378, "82", 104, "There is thus a unique", "un solo estado estacionario"),
                 Fuente(378, "90", 112, "it is known as dynamic inefﬁciency", "la ineficiencia dinámica")],
        graficos=[FuenteGrafica("reproduce", Fuente(378, "82", 104, "The dynamics of k"), "FIGURE 2.11",
                                ejes="k en t en el horizontal y k en t+1 en el vertical",
                                como="la función, la recta de 45 grados y la escalera desde el capital inicial; se añade el punto de la regla de oro")],
    ),
    escenarios=[
        Escenario("paciencia", "la gente es más paciente (ρ baja a 0)", {"rho": 0.0},
                  "Los jóvenes ahorran una fracción mayor del salario: la curva sube y el capital va creciendo hasta un k* mayor.",
                  cadena=["↓ρ", "↑ fracción ahorrada 1/(2 + ρ)", "la curva sube", "↑k*", "↓ rendimiento del capital"],
                  fuente=Fuente(378, "83", 105, "The fall in the discount rate causes the young to save a greater")),
        Escenario("ineficiencia", "el capital pesa poco en la producción (α = 0,08)", {"alfa": 0.08},
                  "El salario es casi todo el producto y casi todo el ahorro va a un capital que rinde menos que n: se pasa de la regla de oro.",
                  cadena=["↓α", "↑ parte del salario", "mucho ahorro, poco rendimiento", "f'(k*) < n", "k* mayor que la regla de oro"],
                  fuente=Fuente(378, "89", 111, "the capital stock on the balanced growth path exceeds the golden-rule level")),
        Escenario("suavizar", "cuesta más variar el consumo (θ = 3)", {"theta": 3.0},
                  "Con un interés alto, domina el efecto ingreso: hace falta guardar menos para la misma vejez, y el ahorro baja.",
                  cadena=["↑θ", "domina el efecto ingreso", "↓ fracción ahorrada con r alto", "la curva baja", "↓k*"],
                  fuente=Fuente(378, "81", 103, "the income effect dominates")),
        Escenario("exceso", "se empieza con el doble del capital estacionario", {"k0": 2.0},
                  "El capital baja poco a poco: cada periodo cae una parte de la distancia y nunca se pasa de largo.",
                  cadena=["k₀ > k*", "k₁ < k₀", "k₁ > k*", "se repite", "convergencia suave"],
                  fuente=Fuente(378, "83", 105, "Suppose, for example, that the initial value of")),
    ],
    verificaciones=[
        Verificacion("caso logarítmico: (2.60) y (2.62)", _v_log),
        Verificacion("el ahorro (2.55) maximiza la utilidad", _v_euler),
        Verificacion("velocidad: λ = α", _v_lambda),
        Verificacion("ineficiencia dinámica: (2.69) y la regla de oro", _v_ineficiencia),
        Verificacion("convergencia monótona a k*", _v_estable),
    ],
)

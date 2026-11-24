"""simuladores/macro/modelos/nivel_05/m122_lewis_economia_dual.py — Lewis: trabajo excedente y economía dual (nivel 5).

El modelo que Acemoglu (§21.3.1) construye sobre Lewis (1954). Campo con salario B^A; ciudad con capital y salario competitivo:
  K̇ = s·F(K, L^U) − δK                                                              (21.24)
  L̇^R = −μ·L^R si w^U > w^R; entre 0 y −μ·L^R si w^U = w^R; 0 si w^U < w^R            (21.26)
  k̇ = s·f(k) − (δ + μν)·k,  ν = L^R/L^U, mientras w^U = f(k) − k·f'(k) > B^A          (21.27)
Al llegar a k̄, con f(k̄) − k̄f'(k̄) = B^A, la migración se ajusta para que el salario siga en B^A: la oferta de trabajo es elástica. Se
toma f(k) = k^α.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_ALFA, _DELTA, _T, _DT = 1 / 3, 0.05, 100.0, 0.1


def _w(k):
    return (1 - _ALFA) * k ** _ALFA


def _k_barra(p):
    """Capital por trabajador urbano al que el salario de la ciudad iguala al del campo."""
    return (p["BA"] / (1 - _ALFA)) ** (1 / _ALFA)


def _sendas(p, T=_T, dt=_DT):
    """(t, k, L^U) por pasos: se acumula capital y migra, a lo más a la tasa μ, lo que no hace caer el salario bajo B^A."""
    n = int(round(T / dt))
    k, L, kb = np.empty(n + 1), np.empty(n + 1), _k_barra(p)
    K, l, f = p["k0"] * p["L0"], p["L0"], 1 - np.exp(-p["mu"] * dt)
    for i in range(n + 1):
        k[i], L[i] = K / l, l
        u = K / l
        K *= np.exp(dt * (p["s"] * u ** (_ALFA - 1) - _DELTA))
        l = min(max(K / kb, l), l + (1 - l) * f)
    return np.arange(n + 1) * dt, k, L


def _resultados(p):
    t, k, L = _sendas(p)
    w = _w(k)
    plano = np.abs(w - p["BA"]) < 1e-9
    i50 = int(round(50 / _DT))
    y = L * k ** _ALFA + (1 - L) * p["BA"]
    return {"salario urbano inicial": float(w[0]), "salario urbano más bajo": float(w.min()), "año del salario más bajo": float(t[np.argmax(w < w.min() + 1e-9)]),
            "años con salario urbano = rural": float(plano.sum() * _DT), "salario urbano a los 50 años": float(w[i50]),
            "población urbana a los 50 años (%)": 100 * float(L[i50]), "producto por persona, inicial": float(y[0]), "producto por persona a los 50 años": float(y[i50]),
            "salario urbano a la larga": float(_w((p["s"] / _DELTA) ** (1 / (1 - _ALFA))))}


def _curvas(p):
    t, k, L = _sendas(p)
    R = _resultados(p)
    y = L * k ** _ALFA + (1 - L) * p["BA"]
    return {"lineas": {"salario urbano $w^U$": (t, _w(k), config.ROJO), "salario rural $w^R = B^A$": (t, np.full_like(t, p["BA"]), config.VERDE),
                       "producto por persona": (t, y, config.DORADO), "población urbana (parte del total)": (t, L, config.AZUL2)},
            "anotacion": (f"salario más bajo {R['salario urbano más bajo']:.2f} (año {R['año del salario más bajo']:.0f})\n"
                          f"años con salarios iguales: {R['años con salario urbano = rural']:.0f}\nurbana a los 50 años: {R['población urbana a los 50 años (%)']:.0f} %")}


def _ecuaciones_calibradas(p):
    nu = (1 - p["L0"]) / p["L0"]
    d = p["s"] * p["k0"] ** _ALFA - (_DELTA + p["mu"] * nu) * p["k0"]
    return [f"$\\dot{{k}}(0) = {p['s']:.2f} \\cdot {p['k0']:.2f}^{{1/3}} - ({_DELTA:.2f} + {p['mu']:.3f} \\cdot {nu:.2f}) \\cdot {p['k0']:.2f} = {d:.3f}$",
            f"$\\bar{{k}} = [{p['BA']:.2f}/(1 - 1/3)]^3 = {_k_barra(p):.3f}$",
            f"$\\hat{{k}} = ({p['s']:.2f}/{_DELTA:.2f})^{{3/2}} = {(p['s'] / _DELTA) ** 1.5:.3f}$"]


_P0 = {"mu": 0.06, "s": 0.2, "BA": 0.9, "L0": 0.1, "k0": 4.0}


def _v_ecuacion():
    """Mientras w^U > w^R la senda cumple (21.27): se compara con integrar (21.27) y ν̇ por Runge-Kutta, sin K ni L."""
    p = dict(_P0, BA=0.5)                                                    # el salario nunca baja al rural
    t, k, _L = _sendas(p, 60, 0.005)
    f = lambda z, v: (p["s"] * z ** _ALFA - (_DELTA + p["mu"] * v) * z, -p["mu"] * v * (1 + v))       # ν = L^R/L^U ⇒ ν̇ = −μν(1 + ν)   # noqa: E731
    z, v, h, s = 4.0, 9.0, 0.02, [4.0]
    for _ in range(3000):
        a = f(z, v)
        b = f(z + h / 2 * a[0], v + h / 2 * a[1])
        c = f(z + h / 2 * b[0], v + h / 2 * b[1])
        d = f(z + h * c[0], v + h * c[1])
        z, v = z + h * (a[0] + 2 * b[0] + 2 * c[0] + d[0]) / 6, v + h * (a[1] + 2 * b[1] + 2 * c[1] + d[1]) / 6
        s.append(z)
    e = float(np.max(np.abs(np.array(s) / k[::4] - 1)))
    return e < 2e-3, f"diferencia relativa máxima en 60 años: {e:.1e}"


def _v_lewis():
    """La fase de Lewis: mientras los salarios son iguales, k = k̄, la migración está entre 0 y el máximo y la ciudad crece al ritmo de su capital."""
    t, k, L = _sendas(_P0)
    plano = np.where(np.abs(_w(k) - 0.9) < 1e-9)[0]
    i = plano[1:-1]
    tasa = -(np.log(1 - L[i + 1]) - np.log(1 - L[i])) / _DT
    crece = (np.log(L[i + 1]) - np.log(L[i])) / _DT
    cap = _P0["s"] * k[i] ** (_ALFA - 1) - _DELTA
    ok = np.allclose(k[i], _k_barra(_P0)) and np.all(tasa >= -1e-12) and np.all(tasa <= _P0["mu"] + 1e-9) and np.allclose(crece, cap, atol=1e-9)
    return bool(ok) and len(plano) > 50, f"{len(plano) * _DT:.0f} años a salario {0.9}; migración entre {tasa.min():.3f} y {tasa.max():.3f} (máximo {_P0['mu']})"


def _v_nunca_bajo():
    """El salario urbano nunca baja del rural si empieza por encima, y la población urbana no retrocede (200 economías al azar)."""
    rng, peor, atras = np.random.default_rng(12), 0.0, 0.0
    for _ in range(200):
        p = {"mu": rng.uniform(0.01, 0.15), "s": rng.uniform(0.1, 0.35), "BA": rng.uniform(0.5, 1.0), "L0": rng.uniform(0.05, 0.6), "k0": rng.uniform(3.5, 8)}
        if p["k0"] < _k_barra(p) or p["s"] * p["k0"] ** (_ALFA - 1) < _DELTA:
            continue
        _t, k, L = _sendas(p)
        peor, atras = min(peor, float(np.min(_w(k) - p["BA"]))), min(atras, float(np.min(np.diff(L))))
    return peor > -1e-9 and atras > -1e-12, f"salario urbano menos rural, mínimo {peor:.0e}; retroceso urbano {atras:.0e}"


def _v_largo_plazo():
    """A la larga s·f(k)/k = δ (21.29), migre quien migre."""
    e = max(abs(_sendas(dict(_P0, **q), 600, 0.1)[1][-1] / ((q.get("s", 0.2)) / _DELTA) ** 1.5 - 1) for q in ({}, {"s": 0.25}, {"mu": 0.02}))
    return e < 1e-2, f"desvío a los 600 años: {e:.4f}"


def _v_solow():
    """Sin campo (L^U = 1) es Solow: k^(1−α) cierra la brecha al ritmo (1 − α)δ, solución exacta."""
    p = dict(_P0, L0=1.0, k0=2.0)
    t, k, _L = _sendas(p, 60, 0.005)
    x = 0.2 / _DELTA + (2.0 ** (1 - _ALFA) - 0.2 / _DELTA) * np.exp(-(1 - _ALFA) * _DELTA * t)
    e = float(np.max(np.abs(k / x ** (1 / (1 - _ALFA)) - 1)))
    return e < 1e-3, f"diferencia máxima {e:.1e}"


MODELO = Modelo(
    id="m122", nivel=5, nombre="Lewis: trabajo excedente, economía dual y cambio estructural",
    xlabel="Años ($t$)", ylabel="Salarios, producto y parte urbana",
    parametros=[
        Parametro("mu", _P0["mu"], 0.01, 0.15, 0.005, "Velocidad de la migración μ", grupo="migración", unidad="por año",
                  definicion="qué parte de los que quedan en el campo se va cada año cuando la ciudad paga más"),
        Parametro("BA", _P0["BA"], 0.5, 1.0, 0.02, "Productividad del campo B^A", grupo="campo", unidad="",
                  definicion="lo que produce, y gana, cada trabajador del campo"),
        Parametro("s", _P0["s"], 0.1, 0.35, 0.01, "Tasa de ahorro urbana s", grupo="ciudad", unidad="",
                  definicion="qué parte del producto de la ciudad se convierte en capital"),
        Parametro("L0", _P0["L0"], 0.05, 0.6, 0.05, "Población urbana inicial", grupo="arranque", unidad="parte del total",
                  definicion="qué parte de la gente vive en la ciudad al empezar"),
        Parametro("k0", _P0["k0"], 3.5, 8, 0.25, "Capital por trabajador urbano inicial", grupo="arranque", unidad="",
                  definicion="cuánto capital hay al empezar por cada trabajador de la ciudad"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    notas="Calibración ilustrativa (α = 1/3, δ = 0,05).",
    ficha=Ficha(
        pregunta="Si la industria se llena de capital, ¿por qué los salarios de la ciudad pueden pasar décadas sin subir?",
        contexto="Arthur Lewis vio en los países pobres dos economías en una: una moderna y otra tradicional con más gente de la que necesita. Mientras "
                 "quede gente por venir del campo, la ciudad crece sin tener que pagar más; cuando se acaba, los salarios empiezan a subir.",
        autores="Lewis (1954); el modelo es la versión de Acemoglu.",
        supuestos=["El campo produce lo mismo por persona, haya la gente que haya.", "Solo ahorra la ciudad; los bienes del campo y de la ciudad son sustitutos perfectos.",
                   "La migración tiene barreras: cada año se va, a lo más, una parte μ de los que quedan.", "La producción urbana es k^α por trabajador, sin progreso técnico."],
        variables=[("k", "capital por trabajador urbano — endógena"), ("L^U, L^R", "población urbana y rural — endógenas"), ("w^U, w^R", "salarios — endógenas"),
                   ("μ, B^A, s, δ", "migración, campo, ahorro y depreciación")],
        ecuaciones=[
            Ecuacion(r"\dot{K}(t) = s\,F(K(t), L^U(t)) - \delta\,K(t)", "acumulación", "solo lo que ahorra la ciudad se vuelve capital",
                     Fuente(1524, "867", 265, "capital accumulates only out of the savings of individuals in the urban area"), "(21.24)", relacion="literal"),
            Ecuacion(r"w^U(t) = f(k(t)) - k(t)\,f'(k(t)), \quad w^R(t) = B^A", "salarios", "el producto marginal en cada sector",
                     Fuente(1524, "868", 266, "Given competitive labor markets, the wage rates in the urban and rural areas"), "s. n.", relacion="literal"),
            Ecuacion(r"\dot{L}^R = -\mu L^R \;\mathrm{si}\; w^U > w^R; \quad \in [-\mu L^R, 0] \;\mathrm{si}\; w^U = w^R; \quad 0 \;\mathrm{si}\; w^U < w^R", "migración",
                     "se va una parte fija cada año mientras la ciudad pague más", Fuente(1524, "868", 266, "Migration dynamics are assumed to take the following simple form"), "(21.26)",
                     relacion="literal"),
            Ecuacion(r"\dot{k}(t) = s f(k(t)) - (\delta + \mu\,\nu(t))\,k(t), \quad \nu = L^R/L^U", "dinámica del capital por trabajador",
                     "la migración diluye el capital como en Solow la población", Fuente(1524, "868", 266, "plays the role of the rate of population growth in the basic Solow model"), "(21.27)",
                     relacion="literal", notacion="f(k) = k^α"),
            Ecuacion(r"f(\bar{k}) - \bar{k}\,f'(\bar{k}) = B^A", "salarios iguales", "donde la migración deja de convenir",
                     Fuente(1524, "868", 266, "Define the level of capital-labor ratio"), "(21.28)", relacion="literal"),
            Ecuacion(r"\frac{s f(\hat{k})}{\hat{k}} = \delta", "estado estacionario", "el mismo de Solow sin población que crezca",
                     Fuente(1524, "869", 267, "the steady state must always involve"), "(21.29)", relacion="literal")],
        derivacion=[r"\frac{\dot{k}}{k} = \frac{\dot{K}}{K} - \frac{\dot{L}^U}{L^U} = \frac{s f(k)}{k} - \delta - \mu\,\frac{L^R}{L^U}",
                    r"f(k) = k^{\alpha} \Rightarrow w^U = (1-\alpha)\,k^{\alpha}, \quad \bar{k} = \left[\frac{B^A}{1-\alpha}\right]^{1/\alpha}",
                    r"k = \bar{k} \Rightarrow \frac{\dot{L}^U}{L^U} = \frac{\dot{K}}{K} = \frac{s f(\bar{k})}{\bar{k}} - \delta",
                    r"\hat{k} = (s/\delta)^{1/(1-\alpha)}",
                    r"Y^M + Y^A = L^U f(k) + B^A L^R \quad \mathrm{(bienes\ sustitutos\ perfectos)}"],
        intuicion="Cada persona que llega a la ciudad reparte el capital entre más manos y baja el salario. Si el capital crece menos que la gente que llega, "
                  "el salario cae hasta el del campo; ahí solo migra la que el capital nuevo puede emplear a ese salario. Cuando el campo se vacía, "
                  "el capital gana la carrera y el salario sube.",
        equilibrio="A la larga el capital por trabajador urbano es el de Solow y casi todos viven en la ciudad; el camino no es monótono.",
        limitaciones=["La velocidad de la migración no depende de cuánto mayor sea el salario.", "Los salarios del campo no suben al vaciarse: no hay rendimientos decrecientes de la tierra.",
                      "Sin desempleo urbano (Harris y Todaro).",
                      "No se impone la condición (21.25) de la obra (que el salario urbano pase del rural aunque todos vivan ya en la ciudad): con ella la "
                      "fase de salario constante que la obra describe en la p. 869 no podría darse.", "Calibración ilustrativa."],
        evolucion="Sin campo es Solow (m26) y la migración hace de crecimiento de la población. Una trampa del desarrollo, con umbral, está en m31.",
        fuentes=[Fuente(1524, "866", 264, "The main emphasis of Lewis", "el trabajo excedente"),
                 Fuente(1524, "869", 267, "remain constant at", "la fase de salario constante"),
                 Fuente(336, "556", 575, "Arthur Lewis (1954)", "Lewis en la historia de las teorías del desarrollo")],
        graficos=[FuenteGrafica("deriva", Fuente(1524, "868", 266, "the dynamics of this capital-labor ratio will be given by"), "(21.27)",
                                ejes="tiempo en el horizontal; salarios, producto por persona y parte urbana en el vertical",
                                como="el salario urbano es f(k) − k·f'(k) con la k de (21.27) y, al llegar a k̄, la de (21.28); el rural es B^A; la parte urbana sale de (21.26) y el "
                                     "producto por persona, de las dos funciones de producción",
                                busqueda=[1524, 1523, 150, 378, 336, 995, 2341, 2343, 3955, 1742])],
    ),
    escenarios=[
        Escenario("migracion_lenta", "cuesta más migrar (μ = 0,02)", {"mu": 0.02},
                  "Llega menos gente: el salario urbano baja menos y nunca toca el del campo, pero la ciudad tarda mucho más en absorber a la población.",
                  cadena=["↓μ", "poca gente llega cada año", "↓ dilución del capital", "salario urbano más alto", "la brecha con el campo dura más"],
                  fuente=Fuente(1524, "868", 266, "We may want to think of")),
        Escenario("mas_ahorro", "la ciudad ahorra 30 %", {"s": 0.3},
                  "El capital crece más deprisa que la gente que llega: la fase de salario constante se acorta y el salario final es mayor.",
                  cadena=["↑s", "↑K̇", "el capital por trabajador cae más despacio", "fase de Lewis más corta", "↑ salario a la larga"],
                  fuente=Fuente(1524, "867", 265, "greater output in the modern sector leads to")),
        Escenario("campo_pobre", "el campo produce menos (B^A = 0,6)", {"BA": 0.6},
                  "El salario del campo queda siempre por debajo: se migra a la mayor velocidad posible y el salario urbano baja y después sube sin detenerse.",
                  cadena=["↓B^A", "k̄ muy bajo", "nunca se igualan los salarios", "migración máxima siempre", "salario en forma de U"],
                  fuente=Fuente(1524, "869", 267, "thus rural to urban migration takes place at")),
        Escenario("ya_urbana", "la mitad vive ya en la ciudad", {"L0": 0.5},
                  "Queda poca gente por venir en proporción: el capital por trabajador se diluye poco y el salario empieza a subir a los pocos años.",
                  cadena=["↓ν", "↓ dilución μν", "k sube pronto", "sin fase de salario constante"],
                  fuente=Fuente(1524, "869", 267, "declines with migration")),
    ],
    verificaciones=[
        Verificacion("(21.27) frente a integrarla con ν", _v_ecuacion),
        Verificacion("la fase de Lewis: salario constante", _v_lewis),
        Verificacion("el salario urbano no baja del rural", _v_nunca_bajo),
        Verificacion("estado estacionario (21.29)", _v_largo_plazo),
        Verificacion("sin campo es Solow", _v_solow),
    ],
)

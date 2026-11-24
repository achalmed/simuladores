"""simuladores/econometria/modelos/nivel_14/r40_bvar_minnesota.py — VAR bayesiano con la previa de Minnesota (sección XIV).

Datos: el VAR(1) de dos variables que simula Enders (figura 5.6, a): a11 = a22 = 0,7 y a12 = a21 = 0,2, con y0 = z0 = 0. Se estima,
ecuación por ecuación, un VAR con p rezagos y constante:
  MCO:   Â = (X′X)⁻¹X′y
  BVAR:  Â = (X′X + R′R)⁻¹(X′y + R′r)   (LeSage, 5.21)
con la previa de Minnesota (5.6): media 1 para el primer rezago propio y 0 para lo demás, y desviaciones θ·w(i, j)·k^(−φ) escaladas
por los errores de autorregresiones univariadas (5.7). La constante no lleva previa.
"""

import math
from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
import config

_A11 = 0.7


def _series(a, T, R, semilla):
    """R trayectorias (T + 1)×2 desde (0, 0)."""
    e = np.random.default_rng(semilla).standard_normal((R, T, 2))
    A = np.array([[_A11, a], [a, _A11]])
    x = np.zeros((R, T + 1, 2))
    for t in range(T):
        x[:, t + 1] = x[:, t] @ A.T + e[:, t]
    return x


def _regresores(x, p):
    """X (R × (T+1−p) × (2p+1)): rezagos propios y ajenos alternados por rezago (y, z) y la constante al final; y la última fila para pronosticar."""
    R, n, _ = x.shape
    X = np.concatenate([x[:, p - k:n - k] for k in range(1, p + 1)] + [np.ones((R, n - p, 1))], axis=2)
    xf = np.concatenate([x[:, n - k] for k in range(1, p + 1)] + [np.ones((R, 1))], axis=1)
    return X, x[:, p:], xf


def _error_univariado(x, p):
    """Desviación del error de la autorregresión univariada con p rezagos y constante de cada variable (R×2)."""
    R, n, _ = x.shape
    s = np.empty((R, 2))
    for i in range(2):
        Z = np.stack([x[:, p - k:n - k, i] for k in range(1, p + 1)] + [np.ones((R, n - p))], axis=2)
        y = x[:, p:, i]
        ZZ, Zy = Z.transpose(0, 2, 1) @ Z, np.einsum("rtk,rt->rk", Z, y)
        b = np.linalg.solve(ZZ, Zy[..., None])[..., 0]
        s[:, i] = np.sqrt((np.einsum("rt,rt->r", y, y) - np.einsum("rk,rk->r", b, Zy)) / (n - 2 * p - 1))
    return s


def _previa(i, p, theta, w, phi, s):
    """(medias, desviaciones) de los 2p coeficientes de la ecuación i; s = desviaciones univariadas (R×2)."""
    R = len(s)
    m = np.zeros(2 * p)
    m[i] = 1.0
    d = np.empty((R, 2 * p))
    for k in range(1, p + 1):
        for j in range(2):
            d[:, 2 * (k - 1) + j] = theta * (1.0 if j == i else w) * k ** (-phi) * s[:, i] / s[:, j]
    return m, d


def _estimar(x, p, theta, w, phi):
    """(MCO, BVAR): coeficientes R×2×(2p+1); y la fila de regresores para pronosticar."""
    X, Y, xf = _regresores(x, p)
    s = _error_univariado(x, p)
    XX, XY = X.transpose(0, 2, 1) @ X, X.transpose(0, 2, 1) @ Y
    mco = np.linalg.solve(XX, XY).transpose(0, 2, 1)
    bv = np.empty_like(mco)
    k = 2 * p
    i_ = np.arange(k)
    for i in range(2):
        m, d = _previa(i, p, theta, w, phi, s)
        P = (s[:, i][:, None] / d) ** 2                               # diagonal de R′R (5.19): (σ/σ_ijk)²
        A = XX.copy()
        A[:, i_, i_] += P
        b = XY[:, :, i].copy()
        b[:, :k] += P * m
        bv[:, i] = np.linalg.solve(A, b[..., None])[..., 0]
    return mco, bv, xf, s


def _verdad(a, p):
    V = np.zeros((2, 2 * p + 1))
    V[0, :2], V[1, :2] = (_A11, a), (a, _A11)
    return V


@lru_cache(maxsize=64)
def _riesgo(a, T, p, theta, w, phi, R=250):
    """Error cuadrático esperado del pronóstico de y a un paso (1 es la innovación): MCO, BVAR y paseo aleatorio; y media de a12 estimado."""
    x = _series(a, T, R, _mc.SEMILLA + 40)
    mco, bv, xf, _s = _estimar(x, p, theta, w, phi)
    V = _verdad(a, p)
    rw = np.zeros_like(V)
    rw[0, 0] = rw[1, 1] = 1.0
    f = lambda B: 1 + float(np.mean(np.sum((B - V)[..., 0, :] * xf, axis=-1) ** 2))                  # noqa: E731
    return f(mco), f(bv), f(np.broadcast_to(rw, mco.shape)), float(mco[:, 0, 1].mean()), float(bv[:, 0, 1].mean()), \
        float(mco[:, 0, 1].std()), float(bv[:, 0, 1].std())


def _de(p):
    return float(p["a"]), int(round(p["T"])), int(round(p["p"])), float(p["theta"]), float(p["w"]), float(p["phi"])


def _muestra(p):
    a, T, k, th, w, phi = _de(p)
    x = _series(a, T, 1, _mc.SEMILLA + 4000 + int(round(p["muestra"])))
    return _estimar(x, k, th, w, phi)


def _resultados(p):
    r = _riesgo(*_de(p))
    return {"error de pronóstico: MCO": r[0], "error de pronóstico: BVAR": r[1], "error de pronóstico: paseo aleatorio": r[2],
            "efecto de z rezagada: media de MCO": r[3], "efecto de z rezagada: media del BVAR": r[4],
            "efecto de z rezagada: desviación de MCO": r[5], "efecto de z rezagada: desviación del BVAR": r[6],
            "coeficientes por ecuación": float(2 * int(round(p["p"])) + 1)}


def _curvas(p):
    a, T, k, th, w, phi = _de(p)
    mco, bv, _xf, s = _muestra(p)
    d = _previa(0, k, th, w, phi, s)[1][0, 1::2]
    r, lag = _riesgo(a, T, k, th, w, phi), np.arange(1, k + 1.0)
    return {"lineas": {"MCO": (lag, mco[0, 0, 1:2 * k:2], config.ROJO), "BVAR (posterior)": (lag, bv[0, 0, 1:2 * k:2], config.AZUL2),
                       "previa: media + desviación": (lag, d, config.GRIS), "previa: media − desviación": (lag, -d, config.GRIS)},
            "anotacion": (f"error de pronóstico: MCO {r[0]:.2f}; BVAR {r[1]:.2f}\n"
                          f"paseo aleatorio {r[2]:.2f}; innovación 1\n"
                          f"{2 * k + 1} coeficientes por ecuación, {T - k + 1} datos")}


def _ecuaciones_calibradas(p):
    a, T, k, th, w, phi = _de(p)
    mco, bv, _xf, s = _muestra(p)
    m, d = _previa(0, k, th, w, phi, s)
    return [f"y_t = {_A11:.1f}\\,y_{{t-1}} + {a:.2f}\\,z_{{t-1}} + e_{{1t}}, \\quad z_t = {a:.2f}\\,y_{{t-1}} + {_A11:.1f}\\,z_{{t-1}} + e_{{2t}}",
            f"a_{{11}}^{{(1)}} \\sim N(1, {d[0, 0]:.3f}^2), \\quad a_{{12}}^{{(1)}} \\sim N(0, {d[0, 1]:.3f}^2)",
            f"MCO: \\; {mco[0, 0, 0]:.3f}, \\; {mco[0, 0, 1]:.3f} \\qquad BVAR: \\; {bv[0, 0, 0]:.3f}, \\; {bv[0, 0, 1]:.3f}"]


_P0 = {"theta": 0.2, "w": 0.5, "phi": 1.0, "p": 6.0, "T": 60.0, "a": 0.2, "muestra": 2.0}


def _v_formula():
    """(5.21) por sumas, contra mínimos cuadrados con las observaciones ficticias (5.18 y 5.19) y contra la media de la posterior normal."""
    x = _series(0.2, 50, 2, 401)
    p, th, w, phi = 3, 0.15, 0.4, 0.7
    mco, bv, _xf, s = _estimar(x, p, th, w, phi)
    X, Y, _ = _regresores(x, p)
    peor = 0.0
    for r in range(2):
        for i in range(2):
            m, d = _previa(i, p, th, w, phi, s)
            Rm = np.column_stack([np.diag(s[r, i] / d[r]), np.zeros(2 * p)])
            b1 = np.linalg.lstsq(np.vstack([X[r], Rm]), np.concatenate([Y[r, :, i], s[r, i] / d[r] * m]), rcond=None)[0]
            V0 = np.diag(np.append(1 / d[r] ** 2, 0.0))
            b2 = np.linalg.solve(V0 + X[r].T @ X[r] / s[r, i] ** 2, np.append(m, 0.0) @ V0 + X[r].T @ Y[r, :, i] / s[r, i] ** 2)
            peor = max(peor, np.abs(b1 - bv[r, i]).max(), np.abs(b2 - bv[r, i]).max(),
                       np.abs(np.linalg.lstsq(X[r], Y[r, :, i], rcond=None)[0] - mco[r, i]).max())
    return peor < 1e-8, f"cuatro ecuaciones, error máximo {peor:.1e}"


def _v_limites():
    """θ enorme: MCO; θ diminuto: paseo aleatorio; w diminuto: los rezagos ajenos desaparecen."""
    x = _series(0.2, 80, 3, 402)
    mco, a, _f, _s = _estimar(x, 4, 1e4, 1.0, 1.0)
    _m, b, _f, _s = _estimar(x, 4, 1e-6, 0.5, 1.0)
    _m, c, _f, _s = _estimar(x, 4, 0.2, 1e-6, 1.0)
    rw = np.zeros(8)
    rw[0] = 1.0
    e1, e2, e3 = float(np.abs(a - mco).max()), float(np.abs(b[:, 0, :8] - rw).max()), float(np.abs(c[:, 0, 1:8:2]).max())
    return e1 < 1e-6 and e2 < 1e-6 and e3 < 1e-6, f"MCO: {e1:.1e}; paseo aleatorio: {e2:.1e}; sin rezagos ajenos: {e3:.1e}"


def _v_luoto():
    """Varianzas π₁/k (propias) y π₂/k (ajenas) de Luoto con π₁ = 0,05 y π₂ = 0,005, dentro de la forma de LeSage: θ² = π₁, w² = π₂/π₁, φ = ½;
    y los extremos que dibuja la figura 5.3 de LeSage (0,0875 y 0,1875 en el primer rezago; un doceavo en el rezago 12)."""
    s = np.ones((1, 2))
    d = _previa(0, 4, math.sqrt(0.05), math.sqrt(0.1), 0.5, s)[1][0]
    e = max(abs(d[2 * (k - 1)] ** 2 - 0.05 / k) + abs(d[2 * k - 1] ** 2 - 0.005 / k) for k in range(1, 5))
    f = [_previa(0, 12, 0.25, t, 1.0, s)[1][0, 1::2] for t in (0.35, 0.75)]
    return e < 1e-12 and abs(f[0][0] - 0.0875) < 1e-12 and abs(f[1][0] - 0.1875) < 1e-12 and abs(f[1][11] - 0.1875 / 12) < 1e-12, \
        f"varianzas de Luoto: {e:.1e}; figura 5.3: {f[0][0]:.4f} y {f[1][0]:.4f} en el rezago 1"


def _v_riesgo():
    """Con seis rezagos y 60 datos el BVAR pronostica mejor que MCO (diferencia emparejada), y MCO, peor cuantos más rezagos."""
    x = _series(0.2, 60, 1500, 403)
    V = {p: _verdad(0.2, p) for p in (2, 6, 10)}
    d, med = {}, []
    for p in (2, 6, 10):
        mco, bv, xf, _s = _estimar(x, p, 0.2, 0.5, 1.0)
        l1 = np.sum((mco - V[p])[:, 0] * xf, axis=1) ** 2
        l2 = np.sum((bv - V[p])[:, 0] * xf, axis=1) ** 2
        d[p] = (l1 - l2).mean() / ((l1 - l2).std() / math.sqrt(1500))
        med.append(float(l1.mean()))
    return d[6] > 4 and med[0] < med[1] < med[2], f"|t| de la diferencia con p = 6: {d[6]:.1f}; exceso de MCO con 2, 6 y 10 rezagos: " + ", ".join(f"{v:.3f}" for v in med)


def _v_sesgo():
    """La previa encoge el efecto ajeno hacia cero y reduce su dispersión."""
    r = _riesgo(0.2, 60, 6, 0.2, 0.5, 1.0)
    return 0 < r[4] < r[3] and r[6] < r[5], f"a12: MCO {r[3]:.3f} ± {r[5]:.3f}; BVAR {r[4]:.3f} ± {r[6]:.3f} (verdadero 0,20)"


_F56 = Fuente(1635, "126", 141, "labeled the parameter θ as", "la previa de Minnesota y sus hiperparámetros")
_F21 = Fuente(1635, "139", 154, "the estimates for a typical equation are derived using", "la estimación mixta")
_FB = Fuente(1635, "137", 152, "Figure 5.3: Prior means and precision for unimportant", "la banda de la previa por rezago")

MODELO = Modelo(
    id="r40", nivel=14, nombre="VAR bayesiano: la previa de Minnesota",
    xlabel="Rezago $k$", ylabel="Coeficiente de $z_{t-k}$ en la ecuación de $y$",
    parametros=[
        Parametro("theta", _P0["theta"], 0.02, 2.0, 0.02, "Holgura general θ", grupo="previa", unidad="desviación",
                  definicion="desviación de la previa del primer rezago propio; pequeña: casi un paseo aleatorio; grande: casi MCO"),
        Parametro("w", _P0["w"], 0.05, 1.0, 0.05, "Peso de los rezagos ajenos w", grupo="previa", unidad="proporción",
                  definicion="cuánta holgura se da a los rezagos de la otra variable frente a los propios"),
        Parametro("phi", _P0["phi"], 0.0, 1.0, 0.1, "Decaimiento por rezago φ", grupo="previa", unidad="—",
                  definicion="con 1, la holgura del rezago k es la k-ésima parte de la del primero"),
        Parametro("p", _P0["p"], 2, 12, 1, "Rezagos del VAR p", grupo="modelo", unidad="rezagos", definicion="el proceso verdadero tiene uno; los demás sobran"),
        Parametro("T", _P0["T"], 40, 300, 10, "Observaciones T", grupo="muestra", unidad="periodos", definicion="longitud de las series"),
        Parametro("a", _P0["a"], 0.0, 0.3, 0.02, "Efecto cruzado a₁₂ = a₂₁", grupo="proceso generador", unidad="—",
                  definicion="cuánto influye cada variable en la otra un periodo después; con 0,3 el sistema tiene una raíz unitaria"),
        Parametro("muestra", _P0["muestra"], 1, 20, 1, "Muestra simulada", grupo="muestra", unidad="número", definicion="qué sorteo se dibuja; no cambia los errores de pronóstico"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Un VAR con muchos rezagos tiene casi tantos coeficientes como datos: ¿cómo se aprovecha lo que ya se sabe de las series "
                 "económicas para que no ajuste el ruido?",
        contexto="Los VAR de Sims (1980) pronosticaban mal por exceso de coeficientes. En Minnesota, Litterman (1980, 1986) y Doan, Litterman y "
                 "Sims (1984) partieron de una creencia sencilla: cada serie se parece a un paseo aleatorio, y los datos deben convencer de lo contrario.",
        autores="Litterman (1980, 1986); Doan, Litterman y Sims (1984); Theil y Goldberger (1961); exposición de LeSage.",
        supuestos=["Errores normales de varianza uno, independientes entre ecuaciones.", "Cada ecuación se estima por separado, con la varianza del error de una autorregresión univariada.",
                   "La constante no lleva información previa."],
        variables=[("\\hat A", "coeficientes estimados — endógenos"), ("\\theta, w, \\varphi", "la previa — los elige quien estima"), ("a, T, p", "proceso, muestra y modelo — exógenos")],
        ecuaciones=[
            Ecuacion("y_t = a_{10} + a_{11}y_{t-1} + a_{12}z_{t-1} + e_{1t}", "el proceso simulado", "cada variable depende de su pasado y del de la otra",
                     Fuente(9609, "286", 298, "Using this new notation, we can rewrite (5.19) in the equivalent form"), "(5.20)", relacion="literal"),
            Ecuacion("\\beta_i \\sim N(1, \\sigma_{\\beta_i}^2), \\quad \\beta_j \\sim N(0, \\sigma_{\\beta_j}^2)", "previa de Minnesota",
                     "cada serie es, de partida, un paseo aleatorio; lo demás, cero", _F56, "(5.6)", relacion="literal"),
            Ecuacion("\\sigma_{ijk} = \\theta\\,w(i,j)\\,k^{-\\varphi}\\,\\frac{\\hat\\sigma_{ui}}{\\hat\\sigma_{uj}}", "cuánta holgura",
                     "menos para los rezagos lejanos y los de otras variables; el cociente ajusta las unidades",
                     Fuente(677, "36", 38, "The prior variances of the parameters in the ith equation of a p-lag"), "s. n.", relacion="algebra",
                     pasos="la varianza de los rezagos ajenos de Luoto lleva la escala s_i²/s_j²; con la holgura θ·w(i, j)·k^(−φ) de LeSage (5.7), su raíz es esta. LeSage imprime el "
                           "cociente de escalas al revés; con dos series de igual varianza no cambia nada"),
            Ecuacion("\\hat A = (X'X + R'R)^{-1}(X'y_1 + R'r)", "estimación mixta", "las creencias entran como observaciones ficticias",
                     _F21, "(5.21)", relacion="literal"),
            Ecuacion("r = RA + u, \\quad R = diag(\\sigma/\\sigma_{ijk})", "restricciones estocásticas", "cada previa es una fila más de datos, con más peso si hay menos holgura",
                     Fuente(1635, "138", 153, "where it is assumed, var"), "(5.19)", relacion="literal", notacion="(5.19) y (5.20) juntas"),
        ],
        derivacion=["y = XA + \\varepsilon, \\quad r = RA + u, \\quad var(\\varepsilon) = \\sigma^2I, \\; var(u) = \\sigma^2I",
                    "\\min_A\\,(y - XA)'(y - XA) + (r - RA)'(r - RA)",
                    "(X'X + R'R)\\hat A = X'y + R'r",
                    "\\theta \\to \\infty \\Rightarrow R \\to 0, \\; \\hat A \\to MCO; \\qquad \\theta \\to 0 \\Rightarrow \\hat A \\to \\; paseo \\; aleatorio"],
        intuicion="Con pocos datos MCO da coeficientes grandes y de signos alternados a rezagos que no importan. La previa los encoge hacia cero "
                  "—más a los lejanos y a los ajenos— salvo que los datos insistan. Se acepta un poco de sesgo a cambio de mucha menos varianza.",
        equilibrio="El BVAR queda entre el paseo aleatorio y MCO. Con muchos datos por coeficiente la previa deja de pesar.",
        limitaciones=["Si la previa es muy estrecha y falsa, el sesgo domina.", "Los hiperparámetros se eligen; no salen de los datos de la ecuación.",
                      "Dos variables, y la varianza del error se toma como conocida: la posterior exacta es otra.",
                      "No se incluye la versión de panel jerárquico.",
                      "El proceso es el de Enders; p = 6 y T = 60 son ilustrativos. La holgura 0,2 es la que LeSage menciona como alternativa a la estándar de 0,1."],
        evolucion="Es la regresión bayesiana de r39 aplicada al VAR de r28; la parsimonia que aquí pone la previa, en r31 la ponía un modelo pequeño.",
        fuentes=[_F56, _F21, _FB,
                 Fuente(9609, "289", 301, "normally distributed random numbers representing the", "el proceso simulado, panel (a)"),
                 Fuente(9609, "291", 303, "proposed a sensible set of Bayesian priors that have become the standard", "por qué se usa en pronóstico"),
                 Fuente(1635, "129", 144, "in place of the value", "la holgura de 0,2")],
        graficos=[FuenteGrafica("deriva", _F21, "(5.21)", "el rezago en el horizontal y el coeficiente en el vertical",
                                "los coeficientes de z por rezago según MCO y según (5.21), y la banda de una desviación de la previa (5.7), que es la de la figura 5.3 "
                                "de la obra para una variable poco importante", busqueda=[1635, 677, 9609, 535, 11066])],
    ),
    escenarios=[
        Escenario("previa_suelta", "casi sin información previa (θ = 2, w = 1, φ = 0)", {"theta": 2.0, "w": 1.0, "phi": 0.0},
                  "El BVAR se confunde con MCO: la banda es tan ancha que no frena nada, y el error de pronóstico es el mismo.",
                  cadena=["↑θ", "R pequeña", "pesan los datos", "BVAR → MCO"],
                  fuente=Fuente(1635, "129", 144, "setting allows for more influence from other variables in the model")),
        Escenario("previa_estrecha", "holgura mínima (θ = 0,02)", {"theta": 0.02},
                  "El BVAR es casi un paseo aleatorio por serie: ignora que z ayuda a predecir y que las dos series vuelven a su media.",
                  cadena=["↓θ", "R grande", "pesa la previa", "BVAR → paseo aleatorio"],
                  fuente=Fuente(1635, "126", 141, "reflecting the")),
        Escenario("muchos_rezagos", "doce rezagos: 25 coeficientes por ecuación", {"p": 12.0},
                  "MCO ajusta el ruido y su error de pronóstico se dispara; el BVAR apenas cambia, porque los rezagos lejanos entran con muy poca holgura.",
                  cadena=["↑p", "↑ coeficientes", "MCO ajusta ruido", "la previa frena los rezagos lejanos"],
                  fuente=Fuente(9609, "291", 303, "Since unrestricted VARs are overparameterized, the forecasts may be unreliable")),
        Escenario("muchos_datos", "trescientas observaciones", {"T": 300.0},
                  "Con datos de sobra MCO y BVAR casi coinciden y los dos se acercan a la innovación: la previa solo importa cuando faltan datos.",
                  cadena=["↑T", "X′X domina a R′R", "BVAR → MCO", "error → 1"],
                  fuente=Fuente(1635, "126", 141, "coefficients to estimate. Large samples of observations involving time series")),
        Escenario("raiz_unitaria", "efecto cruzado de 0,3: el sistema tiene una raíz unitaria", {"a": 0.3},
                  "Las series vagan juntas. La previa acierta en la persistencia, pero encoge el efecto cruzado que las une.",
                  cadena=["a = 0,3", "raíz unitaria", "primer rezago propio menor que 1", "el efecto ajeno importa y se encoge"],
                  fuente=Fuente(9609, "290", 302, "shows a process possessing a unit root")),
    ],
    verificaciones=[
        Verificacion("(5.21) = observaciones ficticias = posterior", _v_formula),
        Verificacion("límites de la previa", _v_limites),
        Verificacion("previa de Luoto y figura 5.3", _v_luoto),
        Verificacion("riesgo de pronóstico", _v_riesgo),
        Verificacion("encogimiento del efecto ajeno", _v_sesgo),
    ],
)

"""simuladores/econometria/modelos/nivel_06/r18_momentos_generalizados.py — método generalizado de momentos (sección VI).

Ejemplo 13.5 de Greene: la gama de parámetros (P, λ) y el ingreso de 20 personas. Cuatro momentos y dos parámetros:
  E[y] = P/λ   E[y²] = P(P+1)/λ²   E[ln y] = ψ(P) − ln λ   E[1/y] = λ/(P−1)
Cada momento es una curva en el plano (P, λ); cada par se cruza en una estimación distinta. El MGM minimiza
q = m̄′W m̄ y las reconcilia; con W = Φ⁻¹, n·q es el contraste J de las restricciones sobrantes (Sargan y Hansen).
"""

from functools import lru_cache

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_01 import _mc
from modelos.nivel_06 import _gama as gm
import config

_MOM = ("m1", "m2", "ml", "mi")
_COL = (config.AZUL2, config.ROJO, config.VERDE, config.MORADO)
_NOM = ("$E[y] = P/\\lambda$", "$E[y^2] = P(P+1)/\\lambda^2$", "$E[\\ln y] = \\psi(P) - \\ln\\lambda$", "$E[1/y] = \\lambda/(P-1)$")


def _muestra(ymax):
    y = gm.INGRESO.copy()
    y[int(np.argmax(y))] = ymax
    return y


def _momentos(P, la):
    return np.array([P / la, P * (P + 1) / la ** 2, float(gm.digama(P)) - np.log(la), la / (P - 1)])


def _derivadas(P, la):
    """Ḡ = ∂m̄/∂(P, λ), con m̄ = momento muestral − momento poblacional."""
    return -np.array([[1 / la, -P / la ** 2], [(2 * P + 1) / la ** 2, -2 * P * (P + 1) / la ** 3],
                      [float(gm.trigama(P)), -1 / la], [-la / (P - 1) ** 2, 1 / (P - 1)]])


@lru_cache(maxsize=256)
def _mgm(act, tipo, ymax):
    """(P, λ, q, ee de P, ee de λ, m̄ de los cuatro) por Levenberg-Marquardt en (ln(P−1), ln λ) desde tres arranques."""
    y, a = _muestra(ymax), list(act)
    M = np.column_stack([y, y ** 2, np.log(y), 1 / y])
    mb, F, n = M.mean(axis=0), np.cov(M.T), len(y)                         # divisor n − 1, como en la obra
    Fa = F[np.ix_(a, a)]
    W = np.eye(len(a)) if tipo == 1 else np.diag(1 / np.diag(Fa)) if tipo == 2 else np.linalg.inv(Fa)

    def q(t):
        m = (mb - _momentos(1 + np.exp(t[0]), np.exp(t[1])))[a]
        return float(m @ W @ m)
    mejor = None
    for p0 in (1.5, 2.5, 5.0):
        t, f, amort = np.array([np.log(p0 - 1), np.log(p0 / y.mean())]), None, 1e-3
        f = q(t)
        for _ in range(300):
            P, la = 1 + np.exp(t[0]), np.exp(t[1])
            J = _derivadas(P, la)[a] * np.array([P - 1, la])
            A, b = J.T @ W @ J, J.T @ W @ (mb - _momentos(P, la))[a]
            s = np.linalg.solve(A + amort * np.diag(np.diag(A)), -b)
            s = np.clip(s, -1.0, 1.0)
            f2 = q(t + s)
            if f2 < f:
                t, f, amort = t + s, f2, max(amort / 5, 1e-12)
                if np.abs(s).max() < 1e-12:
                    break
            else:
                amort *= 4
                if amort > 1e12:
                    break
        if mejor is None or f < mejor[0] - 1e-14:
            mejor = (f, 1 + float(np.exp(t[0])), float(np.exp(t[1])))
    f, P, la = mejor
    G = _derivadas(P, la)[a]
    B = np.linalg.inv(G.T @ W @ G)
    V = B @ G.T @ W @ Fa @ W @ G @ B / n                                   # (13-11)
    return P, la, f, float(np.sqrt(V[0, 0])), float(np.sqrt(V[1, 1])), tuple(mb)


def _activos(p):
    """Los momentos encendidos; con menos de dos no se identifican (P, λ) y se usan la media y el logaritmo."""
    act = tuple(k for k, nom in enumerate(_MOM) if p[nom] >= 0.5)
    if len(act) < 2:
        act = tuple(sorted(act + tuple(k for k in (2, 0) if k not in act)[:2 - len(act)]))
    return act


def _est(p):
    act = _activos(p)
    return act, _mgm(act, int(round(p["tipo"])), float(p["ymax"]))


def _resultados(p):
    act, (P, la, q, eP, eL, mb) = _est(p)
    gl, n = len(act) - 2, 20
    jota = n * q if gl else 0.0
    crit = _mc.chi2_critico(gl) if gl else 0.0
    m = np.array(mb) - _momentos(P, la)
    return {"P estimado": P, "λ estimado": la, "error estándar de P": eP, "error estándar de λ": eL,
            "n·q en el mínimo": jota, "restricciones sobrantes L − K": float(gl), "valor crítico de J al 5 % (0 si L = K)": crit,
            "media muestral menos P/λ": float(m[0]), "media de ln y menos ψ(P) − ln λ": float(m[2])}


def _curvas(p):
    act, (P, la, q, eP, eL, mb) = _est(p)
    x = np.linspace(1.15, max(4.6, 1.1 * P), 200)
    todas = (x / mb[0], np.sqrt(x * (x + 1) / mb[1]), np.exp(gm.digama(x) - mb[2]), (x - 1) * mb[3])
    lineas = {_NOM[k]: (x, todas[k], _COL[k]) for k in act}
    cruces = []
    for i, a in enumerate(act):
        for b in act[i + 1:]:
            Pq, lq = _mgm((a, b), 3, float(p["ymax"]))[:2]
            if x[0] < Pq < x[-1]:
                cruces.append((Pq, lq, ""))
    gl = len(act) - 2
    nota = f"n·q = {20 * q:.2f},  J crítico ({gl} g. l.) = {_mc.chi2_critico(gl):.2f}" if gl else "exactamente identificado: q = 0"
    if gl and int(round(p["tipo"])) != 3:
        nota = f"n·q = {20 * q:.2f} (con esta W no es el J)"
    return {"lineas": lineas, "puntos": cruces + [(P, la, "MGM")],
            "anotacion": f"MGM: $P = {P:.3f}$,  $\\lambda = {la:.4f}$\n{nota}\n{len(cruces)} cruces de dos momentos: {len(cruces)} estimaciones"}


def _ecuaciones_calibradas(p):
    act, (P, la, q, eP, eL, mb) = _est(p)
    nombre = ("I", "diag(\\Phi)^{-1}", "\\Phi^{-1}")[int(round(p["tipo"])) - 1]
    return [f"\\bar m = ({mb[0]:.3f},\\, {mb[1]:.2f},\\, {mb[2]:.5f},\\, {mb[3]:.6f})",
            f"W = {nombre}, \\quad L = {len(act)}, \\quad K = 2",
            f"(\\hat P, \\hat\\lambda) = ({P:.4f},\\, {la:.5f}), \\quad n\\,q = {20 * q:.3f}"]


_P0 = {"tipo": 3.0, "m1": 1.0, "m2": 1.0, "ml": 1.0, "mi": 1.0, "ymax": 85.5}


def _v_momentos():
    y = gm.INGRESO
    m = np.array([y.mean(), (y ** 2).mean(), np.log(y).mean(), (1 / y).mean()])
    pub = np.array([31.278, 1453.96, 3.22139, 0.050014])
    return bool(np.all(np.abs(m - pub) < [1e-3, 1e-2, 1e-5, 1e-6])), f"{m[0]:.3f}; {m[1]:.2f}; {m[2]:.5f}; {m[3]:.6f}"


def _v_pares():
    """Las seis estimaciones por pares que publica Greene (p. 461)."""
    pub = {(0, 1): (2.05682, 0.065759), (0, 3): (2.77198, 0.0886239), (1, 3): (2.60905, 0.080475), (0, 2): (2.4106, 0.0770702),
           (1, 2): (2.26450, 0.071304), (2, 3): (3.03580, 0.1018202)}
    peor = max(max(abs(_mgm(k, 3, 85.5)[j] / v[j] - 1) for j in (0, 1)) for k, v in pub.items())
    return peor < 2e-5, f"seis pares (P, λ): mayor error relativo {peor:.1e}"


def _v_varianza():
    """Greene (p. 463): (1/n)[Ĝ′F⁻¹Ĝ]⁻¹ con la media y el logaritmo, y la inversa del hessiano de la gama."""
    P, la, _q, eP, eL, _m = _mgm((0, 2), 3, 85.5)
    H = np.linalg.inv(20 * np.array([[float(gm.trigama(P)), -1 / la], [-1 / la, P / la ** 2]]))
    ok = abs(eP ** 2 - 0.38978) < 3e-4 and abs(eL ** 2 - 0.00068747) < 1e-6 and abs(H[0, 0] - 0.51243) < 3e-4 and abs(H[1, 1] - 0.00064654) < 1e-6
    return ok, f"MGM: {eP ** 2:.5f} y {eL ** 2:.8f} (0,38978 y 0,00068747); MV: {H[0, 0]:.5f} y {H[1, 1]:.8f} (0,51243 y 0,00064654)"


def _v_cpo():
    """Condición de primer orden (13-8) y mínimo por búsqueda en malla, con los cuatro momentos."""
    peor = 0.0
    y = gm.INGRESO
    M = np.column_stack([y, y ** 2, np.log(y), 1 / y])
    for tipo, W in ((2, np.diag(1 / np.diag(np.cov(M.T)))), (3, np.linalg.inv(np.cov(M.T)))):
        P, la, q, *_ = _mgm((0, 1, 2, 3), tipo, 85.5)
        g = _derivadas(P, la).T @ W @ (M.mean(axis=0) - _momentos(P, la))
        peor = max(peor, float(np.abs(g * np.array([P, la])).max()))
        for dP in np.linspace(-0.5, 0.5, 41):
            for dl in np.linspace(-0.02, 0.02, 41):
                m = M.mean(axis=0) - _momentos(P + dP, la + dl)
                if m @ W @ m < q - 1e-12:
                    return False, f"W {tipo}: la malla halla un valor menor en ({P + dP:.3f}, {la + dl:.4f})"
    return peor < 1e-6, f"Ḡ′W m̄ = 0 (máximo {peor:.1e}) y ningún punto de 2 × 1681 mejora el criterio"


def _v_jota():
    """Monte Carlo: con datos de una gama y W = Φ⁻¹, J rechaza cerca del 5 % en muestras grandes (dos momentos y el logaritmo)."""
    rng = np.random.default_rng(_mc.SEMILLA)
    R, n, P0, l0 = 1500, 2000, 4.0, 0.1
    y = rng.gamma(P0, 1 / l0, size=(R, n))
    M = np.stack([y / 40, (y / 40) ** 2, np.log(y)], axis=2)
    mb = M.mean(axis=1)
    D = M - mb[:, None, :]
    W = np.linalg.inv(np.einsum("rij,rik->rjk", D, D) / (n - 1))
    P, la = np.full(R, P0), np.full(R, l0)
    for _ in range(12):
        mu = np.stack([P / la / 40, P * (P + 1) / la ** 2 / 1600, gm.digama(P) - np.log(la)], axis=1)
        G = -np.stack([np.stack([1 / la / 40, -P / la ** 2 / 40], 1), np.stack([(2 * P + 1) / la ** 2, -2 * P * (P + 1) / la ** 3], 1) / 1600,
                       np.stack([gm.trigama(P), -1 / la], 1)], axis=1)
        A = np.einsum("rji,rjk,rkl->ril", G, W, G)
        b = np.einsum("rji,rjk,rk->ri", G, W, mb - mu)
        s = -np.linalg.solve(A, b[:, :, None])[:, :, 0]
        P, la = P + s[:, 0], la + s[:, 1]
    mu = np.stack([P / la / 40, P * (P + 1) / la ** 2 / 1600, gm.digama(P) - np.log(la)], axis=1)
    J = n * np.einsum("ri,rij,rj->r", mb - mu, W, mb - mu)
    tasa, ee = float(np.mean(J > _mc.chi2_critico(1))), _mc.ee_prop(0.05, R)
    return abs(tasa - 0.05) < 4 * ee and abs(J.mean() - 1) < 4 * np.sqrt(2 / R), \
        f"rechazo {tasa:.4f} (0,05 ± {4 * ee:.4f}); media de J {J.mean():.3f} (1 ± {4 * np.sqrt(2 / R):.3f})"


_EJ = Fuente(955, "460", 502, "Any two of these can be used to estimate", "los cuatro momentos de la gama")


def _bin(nombre, etiqueta, que):
    return Parametro(nombre, 1.0, 0, 1, 1, etiqueta, grupo="momentos que se usan", unidad="0 o 1",
                     definicion=f"con 1 se usa {que}; con menos de dos momentos el modelo completa el par, porque no habría solución única")


MODELO = Modelo(
    id="r18", nivel=6, nombre="Método generalizado de momentos: más condiciones que parámetros",
    xlabel="Parámetro de forma ($P$)", ylabel="Parámetro de tasa ($\\lambda$)",
    parametros=[
        Parametro("tipo", _P0["tipo"], 1, 3, 1, "Matriz de ponderación W", grupo="ponderación", unidad="1, 2 o 3",
                  definicion="1: identidad (suma de cuadrados); 2: diagonal con las inversas de las varianzas; 3: inversa de la matriz de covarianzas, la óptima"),
        _bin("m1", "Usar la media de y", "el momento E[y]"), _bin("m2", "Usar la media de y²", "el momento E[y²]"),
        _bin("ml", "Usar la media de ln y", "el momento E[ln y]"), _bin("mi", "Usar la media de 1/y", "el momento E[1/y]"),
        Parametro("ymax", _P0["ymax"], 60, 150, 0.5, "Ingreso más alto de la muestra", grupo="muestra", unidad="miles",
                  definicion="la observación mayor; en los datos publicados es 85,5"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Si hay más condiciones que parámetros y cada par de condiciones da una estimación distinta, ¿cómo se combinan, y qué "
                 "dice sobre el modelo que no coincidan?",
        contexto="El método de los momentos iguala tantos promedios como parámetros. La teoría suele dar más condiciones de las "
                 "necesarias: instrumentos de sobra, ecuaciones de Euler. Sargan (1958) trató el caso lineal y Hansen (1982) el general.",
        autores="Sargan (1958) y L. P. Hansen (1982), según Greene y Bruce Hansen; el ejemplo y los datos son de Greene.",
        supuestos=["Observaciones independientes de una gama con P > 1 (para que exista E[1/y]).",
                   "Los momentos y sus varianzas existen; la muestra es grande para el contraste.",
                   "La matriz Φ se estima con la covarianza muestral de los momentos."],
        variables=[("P, \\lambda, q, J", "parámetros estimados, criterio y contraste — endógenos"),
                   ("W", "ponderación de los momentos — la elige quien estima"),
                   ("y", "ingreso de 20 personas — dato publicado")],
        ecuaciones=[
            Ecuacion("\\mathrm{plim}\\,\\frac{1}{n}\\sum (y_i,\\, y_i^2,\\, \\ln y_i,\\, 1/y_i) = \\left(\\frac{P}{\\lambda},\\, \\frac{P(P+1)}{\\lambda^2},\\, \\psi(P)-\\ln\\lambda,\\, \\frac{\\lambda}{P-1}\\right)",
                     "los cuatro momentos", "lo que la gama predice para cada promedio",
                     _EJ, "s. n.", relacion="literal", notacion="Ψ(P) → ψ(P)"),
            Ecuacion("E[m_l(y_i, \\theta)] = 0, \\quad \\bar m_l(\\theta) = \\frac{1}{n}\\sum m_{il}(\\theta)", "condiciones de ortogonalidad",
                     "L condiciones para K < L parámetros: en la muestra no se pueden cumplir todas",
                     Fuente(955, "470", 512, "and that the theory provides a set of"), "s. n.", relacion="literal",
                     notacion="m_l(y_i, x_i, z_i, θ) → m_l(y_i, θ): aquí no hay x ni z"),
            Ecuacion("q = \\bar m(\\theta)'\\, W_n\\, \\bar m(\\theta)", "criterio", "la distancia a cero que se minimiza; W dice cuánto pesa cada condición",
                     Fuente(955, "471", 513, "use as the criterion a weighted sum of squares"), "s. n.", relacion="literal"),
            Ecuacion("W = \\{Asy.Var[\\sqrt n\\,\\bar m]\\}^{-1} = \\Phi^{-1}", "ponderación óptima",
                     "pesa menos lo impreciso y descuenta lo repetido",
                     Fuente(955, "471", 513, "that ignores this correlation. To use generalized least squares, we would deﬁne the"), "(13-4)", relacion="literal"),
            Ecuacion("V_{GMM} = \\frac{1}{n} [\\Gamma'\\Phi^{-1}\\Gamma]^{-1}", "varianza con la ponderación óptima",
                     "Γ: cuánto se mueve cada condición con los parámetros",
                     Fuente(955, "472", 514, "The asymptotic covariance matrix of this generalized method of moments (GMM)"), "(13-5)", relacion="literal"),
            Ecuacion("V_{GMM} = \\frac{1}{n}[\\bar G'W\\bar G]^{-1}\\bar G'W\\Phi W\\bar G[\\bar G'W\\bar G]^{-1}", "varianza con cualquier ponderación",
                     "la que da los errores estándar cuando W no es la óptima",
                     Fuente(955, "478", 520, "We have also assumed that the weighting matrix"), "(13-11)", relacion="literal",
                     notacion="Ḡ(θ₀) → Ḡ, la derivada de los momentos respecto de los parámetros"),
            Ecuacion("n\\,q \\to \\chi^2[L-K]", "contraste de las restricciones sobrantes",
                     "si el modelo es correcto, lo que queda sin cumplir es solo azar",
                     Fuente(955, "479", 521, "is a Wald statistic. Therefore, under the hypothesis of the model"), "s. n.", relacion="literal"),
        ],
        derivacion=["\\bar m(\\theta) = \\frac{1}{n}\\sum(y_i,\\, y_i^2,\\, \\ln y_i,\\, 1/y_i)' - \\mu(P,\\lambda)",
                    "\\frac{\\partial q}{\\partial\\theta} = 2\\,\\bar G(\\theta)'\\,W\\,\\bar m(\\theta) = 0",
                    "L = K: \\quad \\bar m(\\hat\\theta) = 0 \\Rightarrow q = 0, \\, W \\, irrelevante",
                    "L > K: \\quad V = \\frac{1}{n}[\\bar G'W\\bar G]^{-1}\\bar G'W\\Phi W\\bar G[\\bar G'W\\bar G]^{-1}",
                    "W = \\Phi^{-1}: \\quad V = \\frac{1}{n}[\\bar G'\\Phi^{-1}\\bar G]^{-1}, \\quad J = n\\,q \\to \\chi^2[L-K]",
                    "\\bar m_1 = 0 \\Rightarrow \\lambda = P/\\bar m_1, \\quad \\bar m_2 = 0 \\Rightarrow \\lambda = \\sqrt{P(P+1)/\\bar m_2}"],
        intuicion="Cada condición es una curva de combinaciones (P, λ) que la cumplen. Dos curvas se cruzan en un punto: una estimación. "
                  "Con cuatro curvas hay seis cruces y ningún punto las cumple todas; el MGM busca el que menos las incumple, según lo que "
                  "pese cada una. Si ni el mejor punto se acerca a todas, sospecha el modelo.",
        equilibrio="Con dos momentos, el mínimo es cero y W da igual. Con más, el estimador depende de W, y solo con la óptima n·q es una "
                   "ji cuadrado.",
        limitaciones=["El contraste no dice qué condición falla; y con 20 observaciones la ji cuadrado es una aproximación gruesa.",
                      "Con la identidad manda el momento de mayor escala (aquí y²), no el más informativo.",
                      "La ponderación óptima estimada con pocas observaciones es imprecisa: puede sacar la estimación de entre los cruces.",
                      "Los datos son el ejemplo hipotético de Greene; cambiar el ingreso más alto es un ejercicio ilustrativo."],
        evolucion="Con momentos z·(y − xβ) es el mínimo cuadrado en dos etapas y su contraste de sobreidentificación (r16); el LIML está en r17. "
                  "Con la verosimilitud como fuente de los momentos es r19; en panel dinámico, Arellano-Bond (r25).",
        fuentes=[_EJ,
                 Fuente(955, "470", 512, "the six pairs produce six somewhat different estimates of", "el problema que el MGM resuelve"),
                 Fuente(1674, "283", 292, "is a quadratic form in", "el contraste de Sargan y Hansen, teorema 13.6.1")],
        graficos=[FuenteGrafica("deriva", Fuente(955, "461", 503, "The method of moments estimators of", "las seis estimaciones por pares"), "s. n., ejemplo 13.5",
                                "P en el horizontal y λ en el vertical",
                                "cada curva es una de las cuatro igualdades de momentos, despejada λ; los puntos son las seis estimaciones "
                                "publicadas y el mínimo de q", [955, 1674, 455, 726, 340, 513, 1203])],
    ),
    escenarios=[
        Escenario("dos_momentos", "solo la media y la media del logaritmo", {"m2": 0.0, "mi": 0.0},
                  "Dos condiciones para dos parámetros: se cumplen exactamente, q = 0 y la ponderación da igual. El cruce (2,4106; 0,0771) es además el de "
                  "máxima verosimilitud, porque esos dos promedios son los estadísticos suficientes de la gama.",
                  cadena=["L = K", "un solo cruce", "q = 0", "nada que contrastar"],
                  fuente=Fuente(955, "461", 503, "The maximum likelihood estimates are")),
        Escenario("otro_par", "solo la media del cuadrado y la del inverso", {"m1": 0.0, "ml": 0.0},
                  "Con otro par, la misma muestra da (2,609; 0,0805): cada par usa una parte distinta de la información.",
                  cadena=["otro par de momentos", "otro cruce", "otra estimación con los mismos datos"],
                  fuente=Fuente(955, "470", 512, "the six pairs produce six somewhat different estimates of")),
        Escenario("suma_de_cuadrados", "todos los momentos con W = I", {"tipo": 1.0},
                  "Manda la condición sobre y², cuya escala es miles de veces mayor: la estimación cae casi sobre el cruce de y e y². Es "
                  "consistente, pero no es la mejor.",
                  cadena=["W = I", "domina el momento de mayor escala", "estimación consistente e ineficiente"],
                  fuente=Fuente(955, "470", 512, "One possibility is to minimize a criterion function, such as the sum of squares")),
        Escenario("pesos_diagonales", "cada momento pesa según la inversa de su varianza", {"tipo": 2.0},
                  "Las escalas ya no importan y la estimación queda entre los seis cruces, pero se ignora que los momentos están correlacionados.",
                  cadena=["W diagonal", "pesa menos lo más variable", "se ignora la correlación entre momentos"],
                  fuente=Fuente(955, "471", 513, "weights are inversely proportional to the variances of the moments")),
    ],
    verificaciones=[
        Verificacion("los cuatro momentos publicados", _v_momentos),
        Verificacion("las seis estimaciones por pares de Greene", _v_pares),
        Verificacion("varianzas publicadas (MGM y MV)", _v_varianza),
        Verificacion("condición de primer orden y mínimo en malla", _v_cpo),
        Verificacion("tamaño del contraste J", _v_jota),
    ],
)

"""simuladores/mate/modelos/nivel_06/x10_valores_propios_markov.py — valores propios y cadena de Markov (sección VI).

Si cada mes unos pierden el empleo y otros lo encuentran, ¿a qué tasa de desempleo se llega, y cuánto se tarda? Los adultos
están ocupados (E), desocupados (U) o inactivos (I). Cada mes una proporción fija pasa de un estado a otro:
  π(t+1) = π(t)·Q,   π(t) = π(0)·Qᵗ,   Q = S·D·S⁻¹ ⇒ Qᵗ = S·Dᵗ·S⁻¹
Toda matriz de transición tiene un valor propio igual a 1; su vector propio por la izquierda es la distribución
estacionaria π* = π*·Q. El segundo mayor en módulo manda la velocidad: la distancia a π* se encoge como |λ₂|ᵗ.
Reúne: valores y vectores propios, potencias de una matriz, movilidad, distribución estacionaria. Base: Pemberton y Rau, §28.1.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_T = 60                                    # meses que se dibujan


def _transicion(p):
    """Q por filas: a dónde van, cada mes, los que hoy están en E, U, I (parámetros en %)."""
    eu, ei, ue, ui, ie, iu = (p[k] / 100 for k in ("eu", "ei", "ue", "ui", "ie", "iu"))
    return np.array([[1 - eu - ei, eu, ei], [ue, 1 - ue - ui, ui], [ie, iu, 1 - ie - iu]])


def _estacionaria(Q):
    """Vector propio por la izquierda asociado al valor propio 1, normalizado para que sume 1."""
    w, V = np.linalg.eig(Q.T)
    v = np.real(V[:, int(np.argmin(np.abs(w - 1)))])
    return v / v.sum()


def _segundo(Q):
    """Módulo del segundo mayor valor propio."""
    return float(np.sort(np.abs(np.linalg.eigvals(Q)))[-2])


def _inicial(p):
    u0 = 0.05
    e0 = p["e0"] / 100
    return np.array([e0, u0, 1 - e0 - u0])


def _senda(p, T=_T):
    Q, x = _transicion(p), _inicial(p)
    filas = [x]
    for _ in range(T):
        x = x @ Q
        filas.append(x)
    return np.array(filas)


def _resultados(p):
    Q = _transicion(p)
    s, l2, x12 = _estacionaria(Q), _segundo(Q), _senda(p, 12)[-1]
    return {"ocupados a largo plazo (%)": 100 * s[0], "desocupados a largo plazo (%)": 100 * s[1],
            "tasa de actividad a largo plazo (%)": 100 * (s[0] + s[1]),
            "tasa de desempleo a largo plazo (%)": 100 * s[1] / (s[0] + s[1]),
            "tasa de desempleo a los 12 meses (%)": 100 * x12[1] / (x12[0] + x12[1]), "segundo valor propio |λ₂|": l2,
            "meses para recorrer la mitad": float(np.log(0.5) / np.log(min(max(l2, 1e-6), 1 - 1e-9))),
            "duración media de un desempleo (meses)": 100 / (p["ue"] + p["ui"])}


def _curvas(p):
    s, z = 100 * _senda(p), np.arange(_T + 1.0)
    r = _resultados(p)
    return {"lineas": {"ocupados": (z, s[:, 0], config.AZUL2), "inactivos": (z, s[:, 2], config.VERDE),
                       "tasa de desempleo": (z, 100 * s[:, 1] / (s[:, 0] + s[:, 1]), config.ROJO)},
            "anotacion": (f"$\\pi^* = ({r['ocupados a largo plazo (%)']:.1f},\\, {r['desocupados a largo plazo (%)']:.1f},\\, "
                          f"{100 - r['tasa de actividad a largo plazo (%)']:.1f})$ %\n"
                          f"desempleo {r['tasa de desempleo a largo plazo (%)']:.1f} %,  $|\\lambda_2| = {r['segundo valor propio |λ₂|']:.3f}$\n"
                          f"mitad del camino: {r['meses para recorrer la mitad']:.1f} meses")}


def _ecuaciones_calibradas(p):
    Q, s = _transicion(p), _estacionaria(_transicion(p))
    f = lambda v: ",\\, ".join(f"{z:.3f}" for z in v)                                       # noqa: E731
    return [f"$q_E = ({f(Q[0])}), \\quad q_U = ({f(Q[1])})$", f"$q_I = ({f(Q[2])})$",
            f"$\\pi^* = ({f(s)}), \\quad |\\lambda_2| = {_segundo(Q):.4f}$"]


_P0 = {"eu": 2.0, "ei": 2.0, "ue": 25.0, "ui": 20.0, "ie": 4.0, "iu": 4.0, "e0": 45.0}


def _v_pemberton():
    """Pemberton y Rau, §28.1: valores propios 0,9095 y 0,5205; a largo plazo, 64,5 % ocupados y 5,5 % desocupados."""
    Q = _transicion(_P0)
    w, s = np.sort(np.real(np.linalg.eigvals(Q))), _estacionaria(Q)
    ok = np.allclose(w, [0.5205, 0.9095, 1], atol=5e-5) and np.allclose(s[:2], [0.645, 0.055], atol=6e-4)
    return ok, f"λ = 1; {w[1]:.4f}; {w[0]:.4f}; π* = ({s[0]:.4f}; {s[1]:.4f}; {s[2]:.4f}); actividad {s[0] + s[1]:.3f}"


def _v_chiang():
    """Chiang y Wainwright, ejercicio 4.7.1: de 1200 desocupados, 1008 ocupados en dos períodos, 1042 en tres y 1050 al final."""
    M, x = np.array([[0.9, 0.1], [0.7, 0.3]]), np.array([0.0, 1200.0])
    v = [(x @ np.linalg.matrix_power(M, k))[0] for k in (2, 3, 10)]
    lim = np.linalg.matrix_power(M, 60)
    return abs(v[0] - 1008) < 1e-9 and round(v[1]) == 1042 and round(v[2]) == 1050 and np.allclose(lim, [[0.875, 0.125]] * 2), \
        f"{v[0]:.0f}, {v[1]:.0f}, {v[2]:.0f}; filas del límite ({lim[0, 0]:.3f}; {lim[0, 1]:.3f})"


def _v_potencias():
    """Qᵗ por diagonalización (S·Dᵗ·S⁻¹) coincide con multiplicar t veces."""
    Q = _transicion(_P0)
    w, S = np.linalg.eig(Q)
    peor = max(float(np.max(np.abs(np.real(S @ np.diag(w ** t) @ np.linalg.inv(S)) - np.linalg.matrix_power(Q, t)))) for t in (2, 7, 30))
    return peor < 1e-12, f"diferencia máxima en t = 2, 7, 30: {peor:.1e}"


def _v_olvida():
    """En 300 economías al azar, la distribución final no depende de la inicial y cumple π* = π*Q."""
    rng, peor = np.random.default_rng(11), 0.0
    for _ in range(300):
        p = {k: rng.uniform(a, b) for k, a, b in (("eu", .5, 10), ("ei", .5, 10), ("ue", 5, 50), ("ui", 5, 40), ("ie", 1, 20), ("iu", 1, 20))}
        Q = _transicion(p)
        s = _estacionaria(Q)
        x = rng.dirichlet([1, 1, 1]) @ np.linalg.matrix_power(Q, 4000)
        peor = max(peor, float(np.max(np.abs(s @ Q - s))), float(np.max(np.abs(x - s))))
    return peor < 1e-9, f"desvío máximo {peor:.1e}"


def _v_mankiw():
    """Mankiw, ejemplo: con d = 0,01 y c = 0,20 la tasa de paro estacionaria es 0,0476."""
    u = _estacionaria(np.array([[0.99, 0.01], [0.20, 0.80]]))[1]
    return abs(u - 0.01 / 0.21) < 1e-12 and round(u, 4) == 0.0476, f"U/L = {u:.4f} = 0,01/0,21"


def _v_velocidad():
    """La distancia a π* se encoge por mes en |λ₂| (cociente de distancias consecutivas en meses avanzados)."""
    s = _estacionaria(_transicion(_P0))
    d = np.abs(_senda(_P0, 80) - s).sum(axis=1)
    return abs(d[60] / d[59] - _segundo(_transicion(_P0))) < 1e-6, f"d(60)/d(59) = {d[60] / d[59]:.6f} = |λ₂|"


def _v_figura():
    """Cada punto dibujado sale del anterior por la ecuación de Pemberton y Rau: e' = 0,96e + 0,25u + 0,04(1 − e − u)."""
    ln = _curvas(_P0)["lineas"]
    e, i = ln["ocupados"][1] / 100, ln["inactivos"][1] / 100
    u = 1 - e - i
    de = float(np.max(np.abs(e[1:] - (0.96 * e[:-1] + 0.25 * u[:-1] + 0.04 * i[:-1]))))
    du = float(np.max(np.abs(u[1:] - (0.02 * e[:-1] + 0.55 * u[:-1] + 0.04 * i[:-1]))))
    return max(de, du) < 1e-12, f"desvío de las dos ecuaciones impresas: {max(de, du):.0e}"


MODELO = Modelo(
    id="x10", nivel=6, nombre="Valores propios y cadena de Markov: el desempleo al que se llega",
    xlabel="Meses ($t$)", ylabel="Porcentaje",
    parametros=[
        Parametro("eu", _P0["eu"], 0.5, 10, 0.5, "Ocupado → desocupado", grupo="salidas del empleo", unidad="% al mes",
                  definicion="proporción de ocupados que cada mes pasa a buscar trabajo"),
        Parametro("ei", _P0["ei"], 0.5, 10, 0.5, "Ocupado → inactivo", grupo="salidas del empleo", unidad="% al mes",
                  definicion="proporción de ocupados que deja de trabajar y de buscar"),
        Parametro("ue", _P0["ue"], 5, 50, 1, "Desocupado → ocupado", grupo="salidas del desempleo", unidad="% al mes",
                  definicion="proporción de desocupados que encuentra trabajo"),
        Parametro("ui", _P0["ui"], 5, 40, 1, "Desocupado → inactivo", grupo="salidas del desempleo", unidad="% al mes",
                  definicion="proporción de desocupados que deja de buscar"),
        Parametro("ie", _P0["ie"], 1, 20, 1, "Inactivo → ocupado", grupo="entradas", unidad="% al mes",
                  definicion="proporción de inactivos que entra directamente a trabajar"),
        Parametro("iu", _P0["iu"], 1, 20, 1, "Inactivo → desocupado", grupo="entradas", unidad="% al mes",
                  definicion="proporción de inactivos que empieza a buscar"),
        Parametro("e0", _P0["e0"], 20, 90, 5, "Ocupados al inicio", grupo="punto de partida", unidad="%",
                  definicion="porcentaje de la población ocupada en el mes 0 (los desocupados parten de 5 %)"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Tras una crisis que deja a mucha gente sin empleo, ¿vuelve sola la tasa de desempleo, a qué valor y en cuánto "
                 "tiempo?",
        contexto="Markov introdujo en 1906 las cadenas en que cada estado depende solo del anterior. En el mercado de trabajo lo "
                 "que se fija son los flujos entre ocupación, desempleo e inactividad, y el estado de largo plazo se deduce.",
        autores="Markov (1906); el ejemplo laboral es de Pemberton y Rau, y el de dos estados, de Mankiw.",
        supuestos=["La población es constante.", "Las probabilidades de cambio no varían en el tiempo ni con la historia de "
                   "cada persona.", "Todas son positivas: de cualquier estado se llega a cualquier otro."],
        variables=[("π(t)", "distribución entre los tres estados — endógena"), ("Q", "matriz de transición — exógena"),
                   ("λ₂", "segundo valor propio: la persistencia")],
        ecuaciones=[Ecuacion(r"x_t' M = x_{t+1}'", "movimiento", "cada estado recibe a quienes llegan de los otros",
                             Fuente(632, "79", 100, "entonces la distribución de empleados en estos lugares en el siguiente periodo"), "s. n.", relacion="literal",
                             notacion="x → π; M → Q"),
                    Ecuacion(r"A x = \lambda x", "valor propio", "direcciones que la matriz solo estira o encoge",
                             Fuente(9818, "536", 555, "These satisfy the following deﬁnition"), "(13.10.1)", relacion="literal",
                             notacion="A → Q transpuesta"),
                    Ecuacion(r"S^{-1} A S = D \Rightarrow A^k = S\,D^k\,S^{-1}", "potencias",
                             "elevar la matriz es elevar sus valores propios",
                             Fuente(9821, "598", 618, "a neat formula relating"), "(27.2)", relacion="literal",
                             notacion="A → Q"),
                    Ecuacion(r"x^* = (I - A)^{-1} b", "estado estacionario",
                             "la distribución que los flujos ya no mueven, con e y u en x",
                             Fuente(9821, "622", 642, "the stationary solution is"), "s. n.", relacion="literal",
                             notacion="x* → los dos primeros elementos de π*"),
                    Ecuacion(r"\frac{U}{L} = \frac{d}{d + c}", "con dos estados",
                             "la tasa de paro sale de las tasas de destrucción y de creación de empleo",
                             Fuente(1052, "276", 277, "la tasa de paro correspondiente al estado estacionario"), "s. n.", relacion="literal",
                             notacion="d → ocupado a desocupado; c → desocupado a ocupado")],
        derivacion=[r"\pi_t = \pi_0\,Q^t = \pi_0\,S D^t S^{-1}",
                    r"\lambda_1 = 1: \quad \pi_t - \pi^* = c_2\,\lambda_2^t\,w_2 + c_3\,\lambda_3^t\,w_3",
                    r"|\lambda_2|, |\lambda_3| < 1 \Rightarrow \pi_t \rightarrow \pi^*",
                    r"|\lambda_2|^t = 0.5 \Rightarrow t = \frac{\ln 0.5}{\ln |\lambda_2|}"],
        intuicion="Multiplicar por Q mezcla: lo que parte alejado del reparto de largo plazo se acerca, pasados los primeros "
                  "meses, en la misma proporción cada mes. El destino lo fijan los flujos, no el punto de partida; el punto de partida solo decide el camino.",
        equilibrio="La distribución estacionaria es única y estable porque todas las transiciones son positivas.",
        limitaciones=["Las probabilidades de la base son las de un ejemplo de manual, no una estimación para el Perú.",
                      "Sin memoria: la probabilidad de hallar empleo no depende de cuánto se lleva desocupado.",
                      "Las transiciones son fijas: si una recesión las cambia, cambia también el destino (escenario «crisis»)."],
        evolucion="Los mismos valores propios deciden la estabilidad de las ecuaciones en diferencias (x16, x17) y de los sistemas "
                  "diferenciales (x19), y si las rondas de Leontief (x09) se apagan.",
        graficos=[FuenteGrafica("deriva", Fuente(9821, "617", 637, "is often referred to as a system of (scalar)"), "(28.2)",
                                ejes="meses en el horizontal y porcentaje de la población en el vertical",
                                como="las tres sendas iteran y(t+1) = A·y(t) con la matriz de transición del ejemplo laboral de §28.1",
                                busqueda=[9821, 9818, 634, 313, 9814, 9805, 9609])],
        fuentes=[Fuente(1052, "276", 277, "Las transiciones entre el empleo y el paro", "el caso de dos estados"),
                 Fuente(9821, "623", 643, "This kind of dynamic model is known as a Markov chain", "la cadena de ocupación y su límite"),
                 Fuente(9821, "598", 618, "how easy it is to calculate powers of a diagonal matrix", "potencias por diagonalización"),
                 Fuente(634, "21", 23, "As the original Markov transition matrix is raised to successively greater powers",
                        "el ejercicio 4.7.1 y la matriz límite"),
                 Fuente(9818, "536", 555, "is called an eigenvector of A", "definición de vector y valor propio")],
    ),
    escenarios=[
        Escenario("crisis", "la destrucción de empleo sube a 6 % al mes", {"eu": 6.0},
                  "Cambian los flujos y cambia el destino: más desempleo permanente, no solo transitorio.",
                  cadena=["↑ E → U", "↑ entradas al desempleo", "↑ tasa de desempleo estacionaria", "↓ ocupados"],
                  fuente=Fuente(1052, "276", 277, "la tasa de destrucción, más alta es la tasa de paro")),
        Escenario("otro_inicio", "se parte de 20 % de ocupados", {"e0": 20.0},
                  "El camino empieza más abajo y acaba en el mismo sitio: la distribución estacionaria no depende del inicio.",
                  cadena=["↓e₀", "= Q", "= π*", "solo cambia el camino"],
                  fuente=Fuente(9821, "623", 643, "that the proportions in each state tend to limits independent of the initial proportions")),
        Escenario("intermediacion", "los desocupados encuentran trabajo más rápido (40 %)", {"ue": 40.0},
                  "Baja la duración del desempleo y con ella la tasa de largo plazo, aunque se destruya el mismo empleo.",
                  cadena=["↑ U → E", "↓ duración", "↓ tasa de desempleo", "↑ ocupados"],
                  fuente=Fuente(1052, "276", 277, "creación, más baja es la tasa de paro")),
    ],
    verificaciones=[
        Verificacion("Pemberton y Rau, §28.1: dinámica de la fuerza laboral", _v_pemberton),
        Verificacion("Chiang y Wainwright, ejercicio 4.7.1", _v_chiang),
        Verificacion("potencias por diagonalización", _v_potencias),
        Verificacion("el límite no depende del punto de partida", _v_olvida),
        Verificacion("la velocidad la da el segundo valor propio", _v_velocidad),
        Verificacion("Mankiw: con dos estados, U/L = d/(d + c)", _v_mankiw),
        Verificacion("la figura: las sendas cumplen la recurrencia", _v_figura),
    ],
)

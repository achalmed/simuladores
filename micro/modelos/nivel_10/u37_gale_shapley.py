"""simuladores/micro/modelos/nivel_10/u37_gale_shapley.py — emparejamiento estable: aceptación diferida (Gale y Shapley) (sección X).

Varian, 17.7, y el ejercicio 17.14 de su manual: tres chicos y tres chicas que ordenan a sus parejas de baile. Un lado propone, cada
persona del otro retiene la mejor propuesta y rechaza las demás, y los rechazados proponen a la siguiente de su lista. El resultado
es estable (no hay dos personas que se prefieran a su pareja), es el mejor de los estables para quien propone, y al que recibe
propuestas le puede convenir declarar una lista falsa.
"""

from itertools import permutations

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

# Tabla del ejercicio 17.14: cada fila es una persona y da a las del otro lado en orden de preferencia.
CHICOS, CHICAS = ("Alberto", "Borja", "Carlos"), ("Alicia", "Berta", "Clara")
PREF_CHICOS = ((0, 1, 2), (1, 0, 2), (0, 2, 1))
PREF_CHICAS = ((1, 0, 2), (0, 1, 2), (0, 2, 1))
LISTAS = ((1, 0, 2), (1, 2, 0), (0, 1, 2), (0, 2, 1), (2, 0, 1), (2, 1, 0))        # las seis listas que Alicia puede declarar; la 1 es la suya


def _aceptacion(proponen, reciben, rondas=10 ** 6):
    """(pareja de cada uno de los que reciben o −1, propuestas hechas, rondas jugadas, ¿terminó?)."""
    n = len(proponen)
    siguiente, tiene, propuestas = [0] * n, [-1] * n, 0
    libres, r = list(range(n)), 0
    while libres and r < rondas:
        r += 1
        ofertas = {}
        for m in libres:
            ofertas.setdefault(proponen[m][siguiente[m]], []).append(m)
            siguiente[m] += 1
            propuestas += 1
        for w, ms in ofertas.items():
            tiene[w] = min(ms + ([tiene[w]] if tiene[w] >= 0 else []), key=reciben[w].index)
        libres = [m for m in range(n) if m not in tiene]
    return tiene, propuestas, r, not libres


def _estado(p, rondas=None):
    """(puesto de la pareja en la lista verdadera de cada chico y cada chica, propuestas, rondas, parejas que se irían)."""
    declaradas = (LISTAS[int(round(p["lista"])) - 1],) + PREF_CHICAS[1:]
    k = int(round(p["ronda"])) if rondas is None else rondas
    if round(p["proponen"]) == 1:
        tiene, props, r, _ = _aceptacion(PREF_CHICOS, declaradas, k)
        de_chica = tiene
    else:
        tiene, props, r, _ = _aceptacion(declaradas, PREF_CHICOS, k)
        de_chica = [tiene.index(w) if w in tiene else -1 for w in range(3)]
    pc = [PREF_CHICOS[m].index(de_chica.index(m)) + 1 if m in de_chica else 4 for m in range(3)]
    pa = [PREF_CHICAS[w].index(de_chica[w]) + 1 if de_chica[w] >= 0 else 4 for w in range(3)]
    huyen = sum(PREF_CHICOS[m].index(w) + 1 < pc[m] and PREF_CHICAS[w].index(m) + 1 < pa[w] for m in range(3) for w in range(3))
    return pc, pa, props, r, huyen, de_chica


def _resultados(p):
    pc, pa, props, _, huyen, _ = _estado(p)
    total = _estado(p, 99)[3]
    res = {f"puesto de su pareja para {c}": float(v) for c, v in zip(CHICOS + CHICAS, pc + pa)}
    res.update({"propuestas hechas": float(props), "parejas que se preferirían entre sí": float(huyen), "rondas que hacen falta": float(total)})
    return res


def _curvas(p):
    pc, pa, _, _, huyen, _ = _estado(p)
    azul, rojo = config.AZUL2, config.ROJO
    libres = (pc + pa).count(4)
    que = "estable: nadie se iría con otra persona" if not huyen else f"inestable: parejas que se irían juntas, {huyen}"
    return {"barras": (list(CHICOS + CHICAS), [float(v) for v in pc + pa], [azul] * 3 + [rojo] * 3),
            "anotacion": que + (f"\n4 = todavía sin pareja ({libres} personas)" if libres else "\n1 = la pareja que más le gusta")}


def _ecuaciones_calibradas(p):
    pc, pa, props, r, huyen, de = _estado(p)
    parejas = ", ".join(f"{CHICAS[w]}-{CHICOS[m]}" for w, m in enumerate(de) if m >= 0) or "nadie"
    return [f"$\\mathrm{{ronda\\ {r}:\\ {props}\\ propuestas}}$",
            "$\\mathrm{" + parejas.replace(" ", "\\ ") + "}$",
            f"$\\mathrm{{parejas\\ que\\ se\\ preferirían:\\ }} {huyen}$"]


_P0 = {"proponen": 1.0, "lista": 1.0, "ronda": 4.0}


def _v_ejercicio():
    """Las tres respuestas del ejercicio 17.14: proponen ellos, proponen ellas, y Alicia elige a Carlos frente a Alberto."""
    a, b, c = (_estado(q)[5] for q in (_P0, dict(_P0, proponen=2.0), dict(_P0, lista=2.0)))
    ok = a == [0, 1, 2] and b == [1, 0, 2] and c == [1, 0, 2] and _estado(dict(_P0, ronda=1.0))[5] == [0, 1, -1]
    return ok, "Alicia-Alberto, Berta-Borja, Clara-Carlos; y Alicia-Borja, Berta-Alberto, Clara-Carlos en los otros dos casos"


def _estable(ph, pm, mu):
    """mu[w] = pareja de w; ninguna pareja (m, w) se prefiere mutuamente."""
    n = len(ph)
    return not any(pm[w].index(m) < pm[w].index(mu[w]) and ph[m].index(w) < ph[m].index(mu.index(m)) for m in range(n) for w in range(n))


def _v_optimo():
    """El resultado es estable y el mejor de los estables para todos los que proponen: se comparan todos los emparejamientos."""
    rng, ok, varios = np.random.default_rng(11), True, 0
    for _ in range(300):
        ph = [list(map(int, rng.permutation(4))) for _ in range(4)]
        pm = [list(map(int, rng.permutation(4))) for _ in range(4)]
        mu = _aceptacion(ph, pm)[0]
        estables = [list(q) for q in permutations(range(4)) if _estable(ph, pm, list(q))]
        varios += len(estables) > 1
        ok = ok and mu in estables and all(ph[m].index(mu.index(m)) <= ph[m].index(e.index(m)) for e in estables for m in range(4))
        ok = ok and all(pm[w].index(mu[w]) >= pm[w].index(e[w]) for e in estables for w in range(4))
    return ok and varios > 20, f"300 mercados de 4 y 4 ({varios} con más de un emparejamiento estable)"


def _v_tabla():
    """En la tabla del ejercicio los emparejamientos estables son exactamente los dos que salen al cambiar quién propone."""
    est = [list(q) for q in permutations(range(3)) if _estable(PREF_CHICOS, PREF_CHICAS, list(q))]
    return sorted(est) == [[0, 1, 2], [1, 0, 2]], f"de 6 emparejamientos posibles, {len(est)} son estables"


def _v_residencia():
    """Ejercicio 17.15: cuando cualquiera puede emparejarse con cualquiera puede no haber ninguna asignación estable."""
    pref = {"A": "BCD", "B": "CAD", "C": "ABD", "D": "ABC"}
    estables = 0
    for mu in ({"A": "B", "B": "A", "C": "D", "D": "C"}, {"A": "C", "C": "A", "B": "D", "D": "B"}, {"A": "D", "D": "A", "B": "C", "C": "B"}):
        estables += not any(pref[i].index(j) < pref[i].index(mu[i]) and pref[j].index(i) < pref[j].index(mu[j]) for i in pref for j in pref if i != j)
    return estables == 0, "de las 3 formas de repartir cuatro estudiantes en dos habitaciones, ninguna es estable"


MODELO = Modelo(
    id="u37", nivel=10, nombre="Emparejamiento estable: la aceptación diferida de Gale y Shapley",
    xlabel="Persona", ylabel="Puesto de su pareja en su lista (1 = la preferida)",
    parametros=[
        Parametro("proponen", _P0["proponen"], 1, 2, 1, "Quién propone (1: ellos, 2: ellas)", grupo="reglas", unidad="lado",
                  definicion="qué lado hace las propuestas; el otro retiene la mejor y rechaza las demás"),
        Parametro("ronda", _P0["ronda"], 1, 4, 1, "Ronda que se muestra", grupo="reglas", unidad="ronda",
                  definicion="hasta qué ronda se ejecuta el algoritmo; con 4 ha terminado siempre"),
        Parametro("lista", _P0["lista"], 1, 6, 1, "Lista que declara Alicia", grupo="estrategia", unidad="lista",
                  definicion="1: Borja, Alberto, Carlos (la verdadera); 2: Borja, Carlos, Alberto; 3: Alberto, Borja, Carlos; "
                             "4: Alberto, Carlos, Borja; 5: Carlos, Alberto, Borja; 6: Carlos, Borja, Alberto"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cómo se forman parejas para que nadie quiera cambiar la suya, y a quién favorece el procedimiento?",
        contexto="Gale y Shapley (1962) demostraron que siempre hay un emparejamiento estable y dieron un procedimiento para hallarlo. Con variantes de él se "
                 "asignan estudiantes a escuelas, residentes a hospitales y donantes a receptores.",
        autores="Gale y Shapley (1962); exposición de Varian.",
        supuestos=["Dos lados con el mismo número de personas, que se emparejan de dos en dos.", "Cada persona ordena a todas las del otro lado, sin empates.",
                   "Todos prefieren tener pareja a no tenerla.", "Las propuestas se hacen por rondas y una aceptación es provisional hasta el final."],
        variables=[("μ", "el emparejamiento: quién va con quién — endógeno"), ("quién propone", "regla del procedimiento — exógena"),
                   ("lista de Alicia", "lo que declara, sea verdad o no — exógena")],
        ecuaciones=[Ecuacion("\\mathrm{no\\ hay\\ } (m, w): \\; w \\succ_m \\mu(m) \\mathrm{\\ y\\ } m \\succ_w \\mu(w)", "estabilidad",
                             "nadie encuentra a otra persona que le guste más y que también lo prefiera",
                             Fuente(263, "341", 367, "a nadie le gusta más otra pareja posible que su pareja actual"), "s. n.", relacion="algebra",
                             pasos="es la definición de la obra escrita con símbolos: μ(m) es la pareja de m y ≻ significa «prefiere»"),
                    Ecuacion("m \\mathrm{\\ propone\\ a\\ } \\max_{\\succ_m} \\{\\,w: w \\mathrm{\\ no\\ lo\\ ha\\ rechazado}\\,\\}", "propuesta",
                             "cada rechazado baja un puesto en su lista",
                             Fuente(263, "341", 367, "Los pretendientes rechazados proponen bailar a la siguiente mujer de su lista"), "s. n.", relacion="algebra",
                             pasos="pasos 1 y 4 de la obra escritos con símbolos"),
                    Ecuacion("w \\mathrm{\\ retiene\\ } \\max_{\\succ_w} \\{\\,\\mathrm{propuestas\\ recibidas}\\,\\}", "aceptación diferida",
                             "acepta por ahora a la mejor propuesta y rechaza las demás",
                             Fuente(263, "341", 367, "cada mujer rechaza (cortésmente) a todos los pretendientes"), "s. n.", relacion="algebra",
                             pasos="pasos 2 y 3 de la obra escritos con símbolos"),
                    Ecuacion("\\mu^{*}(m) \\succeq_m \\mu(m) \\quad \\forall\\, m, \\; \\forall\\, \\mu \\mathrm{\\ estable}", "óptimo para quien propone",
                             "entre los emparejamientos estables, ninguno les da una pareja mejor",
                             Fuente(263, "342", 368, "cada hombre prefiere el resultado de este"), "s. n.", relacion="algebra",
                             pasos="la afirmación de la obra escrita con símbolos: μ* es el resultado del algoritmo")],
        derivacion=["\\mathrm{supongamos\\ } w \\succ_m \\mu(m): \\; m \\mathrm{\\ le\\ propuso\\ antes\\ a\\ } w",
                    "w \\mathrm{\\ lo\\ rechazó\\ por\\ alguien\\ que\\ prefería,\\ y\\ lo\\ que\\ retiene\\ solo\\ mejora}",
                    "\\mu(w) \\succ_w m \\;\\Rightarrow\\; (m, w) \\mathrm{\\ no\\ se\\ van\\ juntos:\\ } \\mu \\mathrm{\\ es\\ estable}",
                    "\\mathrm{ellos\\ proponen:\\ Alicia{-}Alberto,\\ Berta{-}Borja,\\ Clara{-}Carlos}", "\\mathrm{ellas\\ proponen:\\ Alicia{-}Borja,\\ Berta{-}Alberto,\\ Clara{-}Carlos}"],
        intuicion="Quien propone empieza por lo que más le gusta y solo baja si lo rechazan; quien recibe solo puede elegir entre lo que le llega. Por eso proponer es una "
                  "ventaja, y por eso a quien recibe le puede convenir rechazar a alguien para que se desate una cadena que le traiga a otro.",
        equilibrio="El procedimiento termina cuando todos tienen pareja. Con la lista verdadera el resultado es estable; hay dos emparejamientos estables en esta tabla, y "
                   "quién propone decide cuál sale.",
        limitaciones=["Un solo ejemplo, el de la obra, con tres personas por lado.",
                      "Las preferencias son fijas y cada persona conoce las suyas.",
                      "Si cualquiera pudiera ir con cualquiera —como compañeros de habitación— podría no haber emparejamiento estable.",
                      "La estabilidad se mide con las preferencias verdaderas: una lista falsa puede dar un resultado estable o no."],
        evolucion="Otro mecanismo que también depende de que convenga decir la verdad son las subastas (u36).",
        fuentes=[Fuente(263, "341", 367, "El algoritmo más famoso, que se conoce con el nombre de algoritmo", "el procedimiento"),
                 Fuente(262, "312", 313, "Alicia se empareja con Alberto, Berta con", "el ejercicio resuelto: la tabla y los tres resultados"),
                 Fuente(262, "313", 314, "Pero cuando cualquiera puede emparejarse con cualquiera", "el contraejemplo de las habitaciones")],
        graficos=[FuenteGrafica("deriva", Fuente(262, "312", 313, "Por ejemplo, la pareja que más le gusta a Alberto es Alicia", "la tabla de preferencias"),
                                "17.14", "las seis personas en el horizontal; en el vertical, el puesto que ocupa su pareja en su lista",
                                "cada barra es la posición, en la tabla del ejercicio, de la pareja que asigna el algoritmo de la obra",
                                busqueda=[262, 263, 1654, 2055, 601])],
    ),
    escenarios=[
        Escenario("proponen_ellas", "proponen las chicas", {"proponen": 2.0},
                  "Alicia consigue a Borja y Berta a Alberto, sus preferidos; a ellos les toca su segunda opción. Los dos emparejamientos son estables, pero "
                  "cada uno es el mejor para quien propone.",
                  cadena=["proponen ellas", "cada una empieza por su preferido", "nadie las rechaza", "↑ ellas, ↓ ellos", "también es estable"],
                  fuente=Fuente(262, "312", 313, "qué grupo sale ganando en general")),
        Escenario("alicia_miente", "Alicia rechaza a Alberto y retiene a Carlos", {"lista": 2.0},
                  "Al preferir —de mentira— a Carlos, Alberto va a Berta, Berta deja a Borja y Borja acaba proponiéndole a Alicia: consigue a su preferido.",
                  cadena=["Alicia rechaza a Alberto", "Alberto propone a Berta", "Berta rechaza a Borja", "Borja propone a Alicia", "Alicia rechaza a Carlos y mejora"],
                  fuente=Fuente(262, "312", 313, "Supongamos que Alicia elige a Carlos frente a")),
        Escenario("primera_ronda", "tras la primera ronda", {"ronda": 1.0},
                  "Alberto y Carlos proponen a Alicia y Borja a Berta. Alicia rechaza a Carlos; a Clara no se lo ha pedido nadie. Las parejas son provisionales.",
                  cadena=["ronda 1", "tres propuestas", "Alicia retiene a Alberto", "Carlos queda libre", "falta una ronda"],
                  fuente=Fuente(262, "312", 313, "En la primera ronda, Alberto y Carlos")),
    ],
    verificaciones=[
        Verificacion("los tres resultados del ejercicio 17.14", _v_ejercicio),
        Verificacion("estable y óptimo para quien propone (300 mercados)", _v_optimo),
        Verificacion("los emparejamientos estables de la tabla", _v_tabla),
        Verificacion("sin dos lados puede no haber estabilidad (17.15)", _v_residencia),
    ],
)

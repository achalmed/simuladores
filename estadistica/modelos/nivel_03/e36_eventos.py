"""simuladores/estadistica/modelos/nivel_03/e36_eventos.py — los eventos y sus operaciones (sección III, tema 36).

Un EVENTO es un subconjunto del espacio muestral (e35): 'sacar par', 'suma ≥ 8',
'al menos un 6'. Sobre los eventos operan la teoría de conjuntos —unión (A o B),
intersección (A y B), complemento (no A)— y sus probabilidades siguen reglas
exactas. La central es la de INCLUSIÓN-EXCLUSIÓN: P(A∪B) = P(A)+P(B)−P(A∩B); si
uno suma P(A)+P(B) a secas, cuenta DOS VECES la parte común y sobrestima. El
modelo usa dos dados (Ω de 36 pares) con A='suma ≥ t' y B='al menos un b', y deja
mover el umbral t y la cara b: la brecha entre la unión y la suma ingenua es
exactamente P(A∩B), y se anula cuando los eventos son mutuamente excluyentes
(con b = 1 y t = 8: un dado con 1 no llega a 8).
"""

import numpy as np
from itertools import product

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_OMEGA = list(product(range(1, 7), range(1, 7)))     # 36 pares (d1, d2)
_N = len(_OMEGA)                                      # 36


def _P(cond):
    return sum(1 for d in _OMEGA if cond(d)) / _N


def _A(t):
    return lambda d: (d[0] + d[1]) >= t              # suma ≥ t


def _B(b=6):
    return lambda d: d[0] == b or d[1] == b           # al menos un b


def _tb(p):
    return int(round(p["t"])), int(round(p["b"]))


def _curvas(p):
    t, b = _tb(p)
    ts = np.arange(2, 13)
    B = _B(b)
    union = np.array([_P(lambda d, tt=tt: _A(tt)(d) or B(d)) for tt in ts])
    naive = np.array([_P(_A(tt)) + _P(B) for tt in ts])
    inter = np.array([_P(lambda d, tt=tt: _A(tt)(d) and B(d)) for tt in ts])
    pa, pb = _P(_A(t)), _P(B)
    pi, pu = _P(lambda d: _A(t)(d) and B(d)), _P(lambda d: _A(t)(d) or B(d))
    return {"lineas": {"P(A∪B), inclusión-exclusión": (ts, union, config.AZUL2),
                       "P(A)+P(B), ingenua": (ts, naive, config.ROJO),
                       "P(A∩B), contada dos veces": (ts, inter, config.DORADO)},
            "puntos": [(t, pu, f"t={t}: P(A∪B)={pu:.2f}")],
            "anotacion": (f"A = 'suma ≥ {t}', B = 'al menos un {b}' (dos dados)\n"
                          f"P(A∪B) = {pa:.2f}+{pb:.2f}−{pi:.2f} = {pu:.2f}\n"
                          + ("A y B son mutuamente excluyentes: nada que restar" if pi == 0 else
                             "la suma ingenua cuenta la intersección DOS veces"))}


def _resultados(p):
    t, b = _tb(p)
    pa, pb = _P(_A(t)), _P(_B(b))
    pinter = _P(lambda d: _A(t)(d) and _B(b)(d))
    punion = _P(lambda d: _A(t)(d) or _B(b)(d))
    return {"umbral t (A = suma ≥ t)": float(t),
            "P(A)": pa, "P(B)": pb,
            "P(A∩B) (A y B)": pinter,
            "P(A)·P(B) (sería P(A∩B) si fueran independientes)": pa * pb,
            "P(A∪B) correcta": punion,
            "P(A)+P(B) ingenua (sobrestima en P(A∩B))": pa + pb,
            "P(complemento de A) = 1−P(A)": 1 - pa}


def _ecuaciones_calibradas(p):
    t, b = _tb(p)
    pa, pb = _P(_A(t)), _P(_B(b))
    pinter = _P(lambda d: _A(t)(d) and _B(b)(d))
    return [f"P(A\\cup B) = P(A)+P(B)-P(A\\cap B) = {pa:.2f}+{pb:.2f}-{pinter:.2f} = {pa+pb-pinter:.2f}",
            f"P(A^c) = 1 - P(A) = 1 - {pa:.2f} = {1-pa:.2f}\\ \\text{{(complemento)}}"]


_P0 = {"t": 8, "b": 6}


def _v_inclusion_exclusion():
    peor = 0.0
    for t in range(2, 13):
        for b in range(1, 7):
            B = _B(b)
            pu = _P(lambda d: _A(t)(d) or B(d))
            peor = max(peor, abs(pu - (_P(_A(t)) + _P(B) - _P(lambda d: _A(t)(d) and B(d)))))
    r = np.random.default_rng(4).integers(1, 7, size=(200000, 2))
    f = float(np.mean((r.sum(1) >= 8) | (r == 6).any(1)))
    pu = _P(lambda d: _A(8)(d) or _B()(d))
    return peor < 1e-12 and abs(f - pu) < 4 * np.sqrt(pu * (1 - pu) / len(r)), \
        (f"P(A∪B) = P(A)+P(B)−P(A∩B) en las 66 parejas (t, b) (error {peor:.0e}); con t = 8 y b = 6 da {pu:.3f} y 200000 "
         f"tiradas, {f:.3f}")


def _v_sobrestima_naive():
    t = 8
    pa, pb = _P(_A(t)), _P(_B())
    punion = _P(lambda d: _A(t)(d) or _B()(d))
    return (pa + pb) > punion, \
        (f"la suma ingenua P(A)+P(B) = {pa+pb:.2f} SOBRESTIMA la unión real ({punion:.2f}): cuenta dos veces los "
         "resultados que están en A y en B a la vez (suma ≥8 CON un 6) — el error clásico de olvidar la intersección")


def _v_complemento():
    # P(al menos un 6 en n dados) = 1 − (5/6)ⁿ, contra el conteo de las 6ⁿ tiradas
    peor = 0.0
    for n in (1, 2, 3, 4):
        cuenta = sum(6 in w for w in product(range(1, 7), repeat=n)) / 6 ** n
        peor = max(peor, abs(cuenta - (1 - (5 / 6) ** n)))
    return peor < 1e-12, \
        (f"complemento: P(al menos un 6 en n dados) = 1 − (5/6)ⁿ, igual que contar las 6ⁿ tiradas (n = 1 a 4): con cuatro "
         f"dados es {1 - (5 / 6) ** 4:.3f} — 'al menos uno' es 1 menos 'ninguno'")


def _v_mutuamente_excluyentes():
    pi = _P(lambda d: _A(8)(d) and _B(1)(d))
    pu, pa, pb = _P(lambda d: _A(8)(d) or _B(1)(d)), _P(_A(8)), _P(_B(1))
    return pi == 0 and abs(pu - (pa + pb)) < 1e-12 and abs(pi - pa * pb) > 0.1, \
        (f"A = 'suma ≥ 8' y B = 'al menos un 1' son EXCLUYENTES: P(A∪B) = {pu:.3f} = {pa:.3f}+{pb:.3f}; y por eso mismo NO "
         f"son independientes: P(A∩B) = 0 ≠ P(A)P(B) = {pa * pb:.3f}")


MODELO = Modelo(
    id="e36", nivel=3,
    nombre="Los eventos y sus operaciones",
    xlabel="umbral t  (A = 'suma ≥ t')", ylabel="probabilidad",
    parametros=[
        Parametro("t", _P0["t"], 2, 12, 1, "Umbral del evento A (suma ≥ t)",
                  grupo="probabilidad", definicion="A='suma≥t'; la brecha entre P(A)+P(B) y P(A∪B) es la intersección P(A∩B)"),
        Parametro("b", _P0["b"], 1, 6, 1, "Cara del evento B (al menos un b)", grupo="probabilidad",
                  definicion="B='al menos un b'; con caras bajas y umbrales altos, A y B dejan de ocurrir juntos"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuál es la probabilidad de A o B? (No es P(A)+P(B) — a menos que no puedan pasar juntos.)",
        variables=[("A, B", "eventos: subconjuntos del espacio muestral"),
                   ("A∪B, A∩B, Aᶜ", "unión (A o B), intersección (A y B), complemento (no A)"),
                   ("inclusión-exclusión", "P(A∪B)=P(A)+P(B)−P(A∩B)")],
        derivacion=["\\text{evento} = \\text{subconjunto de } \\Omega \\;(e35)",
                    "\\text{unión } A\\cup B,\\ \\text{intersección } A\\cap B,\\ \\text{complemento } A^c",
                    "P(A\\cup B) = P(A) + P(B) - P(A\\cap B) \\;(\\text{inclusión-exclusión})",
                    "A\\cap B = \\varnothing \\;\\Rightarrow\\; P(A\\cup B)=P(A)+P(B)",
                    "A \\cup A^c = \\Omega,\\; A \\cap A^c = \\varnothing \\;\\Rightarrow\\; 1 = P(A) + P(A^c) \\;\\Rightarrow\\; P(A^c) = 1 - P(A)"],
        contexto=("Un evento es cualquier subconjunto del espacio muestral: una "
                  "colección de resultados que nos interesa agrupar bajo una "
                  "pregunta ('¿salió par?', '¿la suma pasa de 8?', '¿hubo al menos "
                  "un 6?'). Como los eventos son conjuntos, se combinan con las "
                  "operaciones de la teoría de conjuntos —la UNIÓN A∪B ('A o B, o "
                  "ambos'), la INTERSECCIÓN A∩B ('A y B a la vez') y el COMPLEMENTO "
                  "Aᶜ ('no A')— y sus probabilidades siguen reglas exactas que son "
                  "el álgebra básica de la incertidumbre. La regla más importante, y "
                  "la que más se equivoca la gente, es la de la unión: P(A∪B) NO es "
                  "P(A)+P(B). Sumar las dos probabilidades cuenta DOS VECES los "
                  "resultados que pertenecen a ambos eventos, así que sobrestima. La "
                  "corrección es la regla de INCLUSIÓN-EXCLUSIÓN: P(A∪B) = P(A) + "
                  "P(B) − P(A∩B), donde se resta una vez la parte común para "
                  "compensar el doble conteo. Solo cuando A y B son MUTUAMENTE "
                  "EXCLUYENTES —no pueden ocurrir juntos, su intersección es vacía— "
                  "la resta desaparece y P(A∪B) = P(A)+P(B). La otra regla "
                  "imprescindible es la del COMPLEMENTO: P(Aᶜ) = 1 − P(A), que "
                  "parece trivial pero es muy útil, porque muchas veces es "
                  "más fácil calcular la probabilidad de lo CONTRARIO. La pregunta "
                  "'¿probabilidad de al menos un 6 en varios lanzamientos?' es "
                  "engorrosa por inclusión-exclusión (hay muchos casos que se "
                  "solapan), pero trivial por complemento: P(al menos uno) = 1 − "
                  "P(ninguno), y 'ninguno' es un simple producto (e41). Dominar "
                  "estas operaciones —unión con su corrección, complemento como "
                  "atajo, intersección como 'y'— es saber traducir preguntas del "
                  "lenguaje ('o', 'y', 'al menos', 'ninguno') al álgebra de la "
                  "probabilidad."),
        autores="Los axiomas de los que salen estas reglas: Kolmogórov (1933), en Rincón; las propiedades: Blitzstein y Hwang.",
        supuestos=[
            "Los eventos son subconjuntos del mismo espacio muestral (e35); las operaciones (∪, ∩, ᶜ) son las de conjuntos.",
            "La inclusión-exclusión P(A∪B)=P(A)+P(B)−P(A∩B) vale SIEMPRE; se simplifica a P(A)+P(B) solo si A∩B=∅ (mutuamente excluyentes).",
            "Mutuamente excluyente (no ocurren juntos) NO es lo mismo que independiente (e41, no se influyen): son conceptos distintos que se confunden a menudo.",
        ],
        ecuaciones=[
            Ecuacion("P(A \\cup B) = P(A) + P(B) - P(A \\cap B)", "inclusión-exclusión",
                     "se resta la parte común, contada dos veces",
                     Fuente(9802, "23", 40, "Probability has the following properties, for any events A and B", "propiedad 3"), "Theorem 1.6.2", relacion="literal"),
            Ecuacion("P(A^c) = 1 - P(A)", "complemento", "A y su complemento son disjuntos y llenan Ω",
                     Fuente(9802, "23", 40, "are disjoint and their union is S, the second axiom gives", "propiedad 1"), "Theorem 1.6.2", relacion="literal"),
            Ecuacion("A \\cap B = \\varnothing \\;\\Rightarrow\\; P(A \\cup B) = P(A) + P(B)", "sucesos ajenos",
                     "si no pueden ocurrir juntos, la unión es la suma",
                     Fuente(9802, "23", 40, "Since A and B ∩ Ac are disjoint, we can apply the second axiom", "segundo axioma"), "s. n.", relacion="algebra",
                     pasos="de la propiedad 3, P(A∪B) = P(A) + P(B) − P(A∩B), con P(A∩B) = P(∅) = 0 (el segundo axioma, que la demostración usa en esta hoja)")],
        intuicion=("Los eventos son la gramática de la probabilidad: 'o' es unión, "
                   "'y' es intersección, 'no' es complemento, y traducir bien las "
                   "preguntas a esta gramática es la mitad del trabajo. El error "
                   "estrella —sumar P(A)+P(B) para la unión— nace de olvidar que las "
                   "cosas pueden solaparse: la probabilidad de 'que llueva o que "
                   "haga viento' no es la suma, porque los días de lluvia Y viento "
                   "se contarían dos veces. La imagen del diagrama de Venn lo hace "
                   "obvio: al sumar los dos círculos, la lente central va doble, y "
                   "hay que restarla una vez. El truco del complemento es la otra "
                   "gran arma: siempre que veas 'al menos uno', piensa en '1 menos "
                   "ninguno', porque 'ninguno' suele ser un caso único y limpio "
                   "mientras que 'al menos uno' es un enredo de casos solapados. Y "
                   "una distinción que salva de muchos errores: mutuamente "
                   "excluyente (no pueden pasar juntos) NO es independiente (saber uno "
                   "no cambia el otro; dos eventos excluyentes con probabilidad "
                   "positiva nunca lo son). Sacar un rey y sacar una reina en UNA carta son "
                   "mutuamente excluyentes (una carta no es ambas) pero no "
                   "independientes. Confundirlos es de los "
                   "errores comunes, y la probabilidad condicional (e39) es "
                   "quien los separa con precisión."),
        equilibrio=("Las operaciones de eventos obedecen: P(A∪B)=P(A)+P(B)−P(A∩B) "
                    "(siempre), P(Aᶜ)=1−P(A), y P(A∪B)=P(A)+P(B) solo si A∩B=∅. La "
                    "suma ingenua siempre sobrestima (o iguala) la unión real. No "
                    "hay 'equilibrio': es el álgebra de la incertidumbre."),
        limitaciones=[
            "La inclusión-exclusión se complica con muchos eventos: para tres, P(A∪B∪C) suma las tres, resta los pares y vuelve a sumar la triple — crece en complejidad (por eso el complemento suele ser mejor para 'al menos uno').",
            "Mutuamente excluyente vs independiente: confundirlos lleva a aplicar la fórmula equivocada; son propiedades distintas (e41).",
            "Estas reglas dan probabilidades de combinaciones, pero NO capturan cómo un evento cambia la probabilidad de otro: eso es la probabilidad condicional (e39).",
        ],
        evolucion=("Construye el álgebra de eventos sobre el espacio muestral (e35): "
                   "unión, intersección, complemento e inclusión-exclusión. La "
                   "distinción mutuamente-excluyente vs independiente prepara la "
                   "probabilidad condicional (e39) y la independencia (e41). El "
                   "cálculo de P(evento) por conteo lleva a la probabilidad clásica "
                   "(e37). Estas operaciones son la base para combinar "
                   "probabilidades en toda la sección y en la inferencia."),
        fuentes=[Fuente(9802, "24", 41, "because that would count the football-shaped region A ∩ B twice",
                        "inclusión-exclusión: por qué se resta la intersección"),
                 Fuente(383, "76", 82, "el hecho de que dos eventos sean independientes no implica necesariamente que sean ajenos",
                        "independientes no es lo mismo que ajenos")],
        graficos=[FuenteGrafica("deriva", Fuente(9802, "24", 41, "because that would count the football-shaped region A ∩ B twice",
                                           "por qué se resta la intersección"),
                                "Theorem 1.6.2", ejes="umbral t del evento A (x) y probabilidad (y)",
                                como="P(A∪B), P(A) + P(B) y P(A∩B) por la propiedad 3 del teorema, contando los 36 pares",
                                busqueda=[9802, 250, 542, 383, 733, 715, 896, 723])],
    ),
    escenarios=[
        Escenario("contenido", "un evento dentro del otro (suma ≥ 12 y un 6)",
                  {"t": 12},
                  "la suma 12 solo sale con dos seises: A está CONTENIDO en B, así que P(A∩B)=P(A) y la "
                  "unión es P(B) = 11/36 = 0,306. La suma ingenua (12/36) añade 1/36 que ya estaba contado.",
                  cadena=["↑t a 12", "A = {(6,6)} ⊂ B", "P(A∩B) = P(A) = 1/36", "P(A∪B) = P(B) = 11/36"],
                  fuente=Fuente(9802, "23", 40, "where B ∩ Ac is the part of B not also in A", "A ⊆ B")),
        Escenario("excluyentes", "eventos incompatibles (suma ≥ 8 y un 1)",
                  {"t": 8, "b": 1},
                  "con un 1 la suma no pasa de 7: 'suma≥8' y 'al menos un 1' no pueden ocurrir juntos y "
                  "ahí sí P(A∪B) = P(A)+P(B) = 15/36 + 11/36 = 26/36 = 0,722, sin restar nada.",
                  cadena=["B pasa a 'al menos un 1'", "1 + 6 = 7 < 8: no ocurren juntos",
                          "intersección vacía (A∩B=∅)", "P(A∪B) = 15/36 + 11/36 = 26/36"],
                  fuente=Fuente(9802, "23", 40, "Since A and B ∩ Ac are disjoint, we can apply the second axiom", "sucesos ajenos")),
    ],
    verificaciones=[
        Verificacion("inclusión-exclusión: P(A∪B)=P(A)+P(B)−P(A∩B)", _v_inclusion_exclusion),
        Verificacion("la suma ingenua P(A)+P(B) sobrestima la unión", _v_sobrestima_naive),
        Verificacion("complemento: P(Aᶜ)=1−P(A)", _v_complemento),
        Verificacion("mutuamente excluyentes: P(A∪B)=P(A)+P(B)", _v_mutuamente_excluyentes),
    ],
    notas="Evento = subconjunto de Ω. Operaciones: ∪(o), ∩(y), ᶜ(no). Inclusión-exclusión P(A∪B)=P(A)+P(B)−P(A∩B): sumar a secas cuenta dos veces la intersección. Complemento P(Aᶜ)=1−P(A): el atajo para 'al menos uno'=1−'ninguno'. Excluyente (no juntos) ≠ independiente (no se influyen, e41).",
)

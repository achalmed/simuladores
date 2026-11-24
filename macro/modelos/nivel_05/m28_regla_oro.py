"""simuladores/macro/modelos/nivel_05/m28_regla_oro.py — la regla de oro del capital (nivel 5).

¿Cuánto ahorro es DEMASIADO? El consumo de estado estacionario
  c*(s) = (1−s)·A·k*(s)^α = A·k*^α − (n+δ)·k*
se maximiza donde f'(k) = n+δ  →  en Cobb-Douglas:  s_oro = α.
Ahorrar MÁS que α es ineficiencia dinámica: toda la senda de consumo puede
mejorarse ahorrando menos (comer capital gratis).

Procedencia: Barro y Sala-i-Martin (pp. 35-37) y Mankiw, en la biblioteca
(las citas, en la ficha); calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
from modelos.nivel_05 import _solow
import config


def _ngd(p):
    return p["n"] + p["delta"]


def _c_ee(s, p):
    ks = _solow.k_estrella(s, p["A"], p["alpha"], _ngd(p))
    return (1 - s) * _solow.f(ks, p["A"], p["alpha"])


def _curvas(p):
    s_grid = np.linspace(0.02, 0.85, 300)
    c = np.array([_c_ee(s, p) for s in s_grid])
    s_oro = p["alpha"]
    return {"lineas": {"$c^*(s)$: consumo de estado estacionario": (s_grid, c, config.AZUL2)},
            "equilibrio": (s_oro, _c_ee(s_oro, p)),
            "puntos": [(p["s"], _c_ee(p["s"], p), f"tu economía ($s={p['s']:.2f}$)")],
            "anotacion": (f"$s_{{oro}} = \\alpha = {p['alpha']:.2f}$\n"
                          f"$c^*_{{oro}} = {_c_ee(s_oro, p):.3f}$\n"
                          f"a la derecha de $s_{{oro}}$: ineficiencia dinámica")}


def _resultados(p):
    s_oro = p["alpha"]
    ks = _solow.k_estrella(p["s"], p["A"], p["alpha"], _ngd(p))
    return {"c* con tu s": _c_ee(p["s"], p),
            "s de la regla de oro (= α)": s_oro,
            "c* en la regla de oro": _c_ee(s_oro, p),
            "consumo sacrificado (%)": 100 * (1 - _c_ee(p["s"], p) / _c_ee(s_oro, p)),
            "f'(k*) − (n+δ) (signo del lado)": p["alpha"] * p["A"] * ks ** (p["alpha"] - 1) - _ngd(p)}


def _ecuaciones_calibradas(p):
    ks = _solow.k_estrella(p["s"], p["A"], p["alpha"], _ngd(p))
    ko = _solow.k_estrella(p["alpha"], p["A"], p["alpha"], _ngd(p))
    return [f"$c^*({p['s']:.2f}) = (1-{p['s']:.2f}) \\times {p['A']:.2f} \\times {ks:.2f}^{{{p['alpha']:.2f}}} "
            f"= {_c_ee(p['s'], p):.3f}$",
            f"$f'(k_{{oro}}) = {p['alpha']:.2f} \\times {p['A']:.2f} \\times {ko:.2f}^{{{p['alpha'] - 1:.2f}}} "
            f"= {_ngd(p):.3f} = n+\\delta$",
            f"$s_{{oro}} = \\alpha = {p['alpha']:.2f}, \\quad c^*_{{oro}} = {_c_ee(p['alpha'], p):.3f}$"]


_P0 = {"s": 0.20, "A": 1.0, "alpha": 0.33, "n": 0.01, "delta": 0.05}


def _v_argmax():
    s_grid = np.linspace(0.02, 0.9, 4001)
    c = np.array([_c_ee(s, _P0) for s in s_grid])
    s_max = float(s_grid[int(np.argmax(c))])
    return abs(s_max - _P0["alpha"]) < 2e-3, (f"el máximo numérico de c*(s) cae en s={s_max:.3f} "
                                              f"= α: la regla de oro es s_oro = α (Cobb-Douglas)")


def _v_condicion_marginal():
    ks_oro = _solow.k_estrella(_P0["alpha"], _P0["A"], _P0["alpha"], _ngd(_P0))
    fp = _P0["alpha"] * _P0["A"] * ks_oro ** (_P0["alpha"] - 1)
    return abs(fp - _ngd(_P0)) < 1e-12, f"en k_oro: f'(k) = n+δ exacto ({fp:.4f}): PMg del capital = costo de sostenerlo"


def _v_sobreahorro_domina():
    # con s=0.5 > α: bajar s a α sube el consumo en el EE nuevo Y en el tránsito
    p_alto = dict(_P0, s=0.5)
    ngd = _ngd(_P0)
    k_inicial = _solow.k_estrella(0.5, _P0["A"], _P0["alpha"], ngd)
    k_tray = _solow.trayectoria(k_inicial, _P0["alpha"], _P0["A"], _P0["alpha"], ngd, 300)
    c_tray = (1 - _P0["alpha"]) * _solow.f(k_tray, _P0["A"], _P0["alpha"])
    c_viejo = _c_ee(0.5, _P0)
    ok = bool(np.all(c_tray > c_viejo - 1e-12))
    return ok, ("con s=0.5>α, bajar s a α sube el consumo HOY y en TODO el futuro: "
                "el sobreahorro es ineficiencia dinámica (almuerzo gratis)")


def _v_subahorro_no_domina():
    # con s=0.2 < α: subir s sacrifica consumo presente (no hay almuerzo gratis)
    ngd = _ngd(_P0)
    k_inicial = _solow.k_estrella(0.2, _P0["A"], _P0["alpha"], ngd)
    k_tray = _solow.trayectoria(k_inicial, _P0["alpha"], _P0["A"], _P0["alpha"], ngd, 300)
    c_tray = (1 - _P0["alpha"]) * _solow.f(k_tray, _P0["A"], _P0["alpha"])
    c_viejo = _c_ee(0.2, _P0)
    return bool(c_tray[1] < c_viejo), ("con s<α, subir el ahorro CUESTA consumo presente: "
                                       "llegar al oro exige sacrificio (decisión intergeneracional)")


MODELO = Modelo(
    id="m28", nivel=5,
    nombre="Regla de oro del capital",
    xlabel="Tasa de ahorro ($s$)", ylabel="Consumo de estado estacionario ($c^*$)",
    parametros=[
        Parametro("s", _P0["s"], 0.05, 0.8, 0.01, "Tasa de ahorro de tu economía", grupo="conducta",
                  definicion="fracción del ingreso que se ahorra e invierte"),
        Parametro("alpha", _P0["alpha"], 0.2, 0.5, 0.01, "Participación del capital α (= s_oro)",
                  grupo="tecnología",
                  definicion="elasticidad del producto respecto del capital"),
        Parametro("A", _P0["A"], 0.5, 2.0, 0.05, "Productividad A", grupo="tecnología",
                  definicion="eficiencia con que el capital produce"),
        Parametro("n", _P0["n"], 0.0, 0.04, 0.005, "Crecimiento poblacional n",
                  grupo="filtraciones", unidad="por período",
                  definicion="crecimiento de la población, que diluye el capital por trabajador"),
        Parametro("delta", _P0["delta"], 0.02, 0.10, 0.005, "Depreciación δ",
                  grupo="filtraciones", unidad="por período",
                  definicion="fracción del capital que se desgasta cada período"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Cuánto ahorro es demasiado — existe un nivel de capital que empobrece?",
        variables=[("c*(s)", "consumo de EE como función del ahorro — el objeto a maximizar"),
                   ("s_oro", "la tasa que lo maximiza — resultado: α"),
                   ("k_oro", "capital de la regla de oro — donde f'(k)=n+δ")],
        derivacion=["c^* = (1-s)\\,A\\,(k^*)^{\\alpha}, \\quad s\\,A\\,(k^*)^{\\alpha} = (n+\\delta)\\,k^* \\;\\Rightarrow\\; c^* = A\\,(k^*)^{\\alpha} - (n+\\delta)\\,k^*",
                    "\\frac{dc^*}{dk^*} = 0 \\;\\Rightarrow\\; f'(k_{oro}) = \\alpha A\\,k_{oro}^{\\alpha-1} = n+\\delta",
                    "n+\\delta = s\\,A\\,k_{oro}^{\\alpha-1} \\;\\Rightarrow\\; s_{oro} = \\alpha"],
        contexto=("Si m26 mostró que más ahorro da más ingreso, ¿por qué no ahorrar 80%? La regla de oro (Phelps) "
                  "busca la acumulación que maximiza el CONSUMO de estado estacionario — porque se vive de consumir, "
                  "no de acumular. Existe un punto más allá del cual el capital no paga ni su propio mantenimiento."),
        autores=("Phelps (1966, citado por Barro y Sala-i-Martin, p. 35). La condición f'(k)=n+δ separa el subahorro "
                 "del sobreahorro dinámicamente ineficiente."),
        supuestos=["Los de m26; el criterio es el consumo de ESTADO ESTACIONARIO (no descuenta el tránsito).",
                   "Sin preferencias explícitas: la 'optimalidad' es de largo plazo puro (no hay descuento del "
                   "futuro).",
                   "Cobb-Douglas hace s_oro = α exacto; con otra f(k) vale f'(k)=n+δ, no s=α."],
        ecuaciones=[
            Ecuacion("c^*(s) = (1-s)\\,A\\,k^*(s)^{\\alpha}", "el menú de estados estacionarios",
                     "cada s compra un k* distinto; consumir más HOY (s bajo) o tener más capital MAÑANA (s alto): "
                     "c*(s) es la frontera de esa elección.",
                     fuente=Fuente(150, "35", 54, "hence, we can write an expression for",
                                   "c*(s) = f[k*(s)] − (n + δ)k*(s), igual a (1 − s)f(k*)"), numero="(1.21)",
                     relacion="algebra",
                     pasos="de (1.21), c* = f(k*) − (n + δ)k*, con s·f(k*) = (n + δ)k* (1.20) y f(k) = Ak^α"),
            Ecuacion("f'(k_{oro}) = n + \\delta", "condición de la regla de oro",
                     "acumula mientras el producto marginal del capital supere su costo de mantenimiento; detente "
                     "cuando se igualan.",
                     fuente=Fuente(150, "35", 54, "is called the golden rule of capital accumulation",
                                   "f′(k_gold) = n + δ"), numero="(1.22)",
                     relacion="literal"),
        ],
        intuicion=("A la izquierda de s_oro, ahorrar más rinde: el capital extra "
                   "produce más de lo que cuesta reponerlo. A la derecha, el capital es "
                   "tan abundante que su producto marginal ya no paga ni su "
                   "depreciación+dilución: la economía trabaja para alimentar máquinas. "
                   "La asimetría es lo profundo: el sobreahorro se corrige GRATIS "
                   "(bajar s sube el consumo en toda la senda, verificado); el "
                   "subahorro no — subir s cuesta consumo presente, y decidirlo es un "
                   "conflicto entre generaciones que el modelo no puede resolver."),
        equilibrio=("Máximo interior único de c*(s) en s=α (verificado numéricamente); "
                    "s>α define la región dinámicamente INEFICIENTE."),
        limitaciones=[
            "El criterio ignora el tránsito y el descuento temporal: con hogares que optimizan (Ramsey) el capital "
            "queda por DEBAJO del de oro (Barro y Sala-i-Martin, p. 101).",
            "Mankiw (p. 360) calcula que Estados Unidos y otras economías están DEBAJO del oro: la ineficiencia "
            "dinámica es ante todo un caso conceptual.",
            "s como elección social única: en realidad la deciden muchos hogares y el sistema financiero.",
        ],
        evolucion=("Cierra la estática del ahorro: m26 (nivel), m27 (velocidad), m28 (óptimo). Lo que sigue es el "
                   "motor que falta: m29 enciende el progreso técnico y todo este análisis se relee 'por trabajador "
                   "efectivo'."),
        fuentes=[Fuente(995, "112", 108, "hay una tasa de ahorro que maximiza el consumo per cápita",
                        "f'(k) = n + δ y la tasa de ahorro de la regla de oro"),
                 Fuente(1052, "327", 328, "k* debe ser superior al nivel de la regla de oro",
                        "la ineficiencia de acumular por encima de la regla de oro")],
        graficos=[FuenteGrafica("reproduce", Fuente(150, "35", 54, "The golden rule of capital accumulation",
                                       "c* frente a s, con máximo en s_gold"),
                                "Figure 1.2",
                                ejes="s en abscisas; c* en ordenadas",
                                como="La curva c*(s) con su máximo en s = α (Cobb-Douglas).")],
    ),
    escenarios=[
        Escenario("subahorro", "economía en s = 0.15, muy por debajo de α",
                  {"s": 0.15},
                  "consume 14% menos que en el oro; subir s mejoraría el EE pero "
                  "cuesta consumo presente: no hay almuerzo gratis de este lado.",
                  cadena=["s < α", "f'(k*) > n+δ", "capital escaso rinde de sobra",
                          "subir s mejora el EE", "pero sacrifica consumo HOY",
                          "decisión intergeneracional"],
                  fuente=Fuente(150, "36", 55, "but lowers consumption per person along the transition",
                                "por debajo de la regla de oro")),
        Escenario("sobreahorro", "economía que sobreahorra: s = 0.55",
                  {"s": 0.55},
                  "el capital ya no se paga a sí mismo: bajar s hacia α sube el "
                  "consumo hoy Y siempre — ineficiencia dinámica pura.",
                  cadena=["s > α", "f'(k*) < n+δ", "el capital no paga su mantenimiento",
                          "bajar s libera consumo", "mejora HOY y SIEMPRE",
                          "almuerzo gratis (ineficiencia dinámica)"],
                  fuente=Fuente(150, "36", 55, "a saving rate above the golden rule is dynamically inefficient",
                                "por encima de la regla de oro")),
        Escenario("en_el_oro", "la economía justo en s = α = 0.33",
                  {"s": 0.33},
                  "la regla de oro: máximo consumo sostenible.",
                  cadena=["s = α", "f'(k*) = n+δ exacto", "PMg del capital = costo de sostenerlo",
                          "c* máximo sostenible"],
                  fuente=Fuente(150, "35", 54, "The saving rate that maximizes steady-state consumption per person",
                                "s = s_gold")),
    ],
    verificaciones=[
        Verificacion("argmax numérico de c*(s) = α", _v_argmax),
        Verificacion("condición marginal f'(k_oro) = n+δ exacta", _v_condicion_marginal),
        Verificacion("sobreahorro: bajar s domina en TODA la senda", _v_sobreahorro_domina),
        Verificacion("subahorro: subir s cuesta consumo presente", _v_subahorro_no_domina),
    ],
    notas="Se vive de consumir, no de acumular: el capital óptimo existe y ahorrar de más es tirar consumo.",
)

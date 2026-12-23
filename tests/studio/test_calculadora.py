"""tests/studio/test_calculadora.py — la calculadora gráfica, la de probabilidad y las medidas sobre las curvas, contra resultados exactos."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "studio"))
from sim_app.servicios import calculadora as C, herramientas as H, probabilidad as P  # noqa: E402


def hoja(*lineas):
    h = C.Hoja()
    for q in lineas:
        h.agregar(q)
    return h


def ex(texto):
    return hoja(texto).expresion(0)


@pytest.mark.parametrize("texto,clase", [("x^2 - 4", "funcion"), ("f(x) = 2x + 1", "funcion"), ("y = 3sin(x)", "funcion"), ("a = 2.5", "parametro"), ("x = 3", "vertical"), ("x^2 + y^2 = 4", "implicita"),
                                         ("y = x + y^3", "implicita"), ("(cos(t), sin(t))", "parametrica"), ("A = (1, -2)", "punto"), ("y' = x - y", "campo"), ("z = x^2 - y^2", "nivel"),
                                         ("Segmento((0,0), (1,2))", "segmento"), ("Circunferencia((0,0), 2)", "circulo"), ("Recta((0,0), (1,1))", "recta"), ("x < 2", "region"), ("{1, 2}", "lista"), ("g: y = 2x + 1", "funcion"), ("f(x) = si(x < 0, -x, x^2)", "funcion")])
def test_cada_clase_se_entiende_y_se_dibuja(texto, clase):
    h = hoja(texto)
    assert h.errores == [""] and h.objetos[0].clase == clase
    d = h.dibujo(-5, 5, -5, 5)
    assert h.errores == [""] and (clase in ("parametro", "lista") or d["lineas"] or d["puntos"] or d["campo"] or d["mapas"])


def test_notacion():
    f = lambda t, v: float(ex(t).subs(C.X, v))
    assert f("2x(x+1)", 3) == 24 and f("(x+1)(x-1)", 3) == 8 and f("3 x^2", 2) == 12 and f("2^3x", 1) == 8 and f("1.5e2 + x", 0) == 150
    assert hoja("2e").texto_de(0) == "5.4366" and hoja("5!").texto_de(0) == "120" and hoja("90°").texto_de(0) == "1.5708"


def test_parametros_automaticos_orden_y_deslizador():
    h = hoja("g(x) = f(x) + 1", "f(x) = a x^2")
    assert h.errores == ["", "", ""] and h.lineas[2]["texto"] == "a = 1" and "f" not in h.valores()
    h.fijar_parametro("a", 3)
    assert float(h.expresion(0).subs(C.X, 2)) == 13
    assert hoja("f(x) = x^3", "f'(x)", "f''(2)").errores == [""] * 3
    assert hoja("f(x) = g(x)", "g(x) = f(x)").errores[0] != ""
    assert "ya está definido" in " ".join(hoja("a = 1", "a = 2").errores)


@pytest.mark.parametrize("mala", ["__import__('os').system('ls')", "x.real", "[1,2]", "lambda: 1", "exp", "x +", "sin(x, 2, 3)", "'a'", "1/0", "9^9^9^9", "sin = 3", "Derivada()", "f(x) = 1 = 2", "x if x else 1"])
def test_lo_que_no_vale_se_dice_y_no_se_ejecuta(mala):
    assert hoja(mala).errores[0]


def test_asintota_no_se_une_y_no_es_raiz():
    h = hoja("1/x")
    assert None in h.dibujo(-5, 5, -5, 5)["lineas"][0]["y"]
    assert C.raices(ex("1/x"), -5, 5.1) == [] and C.raices(ex("tan(x)"), 1, 4) == [{"x": pytest.approx(math.pi), "y": 0.0, "que": "raíz"}]
    assert max(abs(x * y - 1) for q in hoja("x y = 1").dibujo(-5, 5, -5, 5)["lineas"] for x, y in zip(q["x"], q["y"]) if x is not None) < 0.05


def test_herramientas_exactas():
    f = ex("x^3 - 3x")
    assert [r["x"] for r in C.raices(f, -5, 5)] == pytest.approx([-math.sqrt(3), 0, math.sqrt(3)])
    assert [(e["x"], e["y"], e["que"]) for e in C.extremos(f, -5, 5)] == [(pytest.approx(-1), pytest.approx(2), "máximo"), (pytest.approx(1), pytest.approx(-2), "mínimo")]
    assert C.extremos(ex("x^3"), -5, 5) == [] and C.inflexiones(f, -5, 5)[0]["x"] == pytest.approx(0, abs=1e-9)
    assert [r["x"] for r in C.raices(ex("(x-1.2345)^2"), -5, 5)] == pytest.approx([1.2345])                 # raíz doble
    assert [(p["x"], p["y"]) for p in C.intersecciones(ex("x^2"), ex("x+2"), -5, 5)] == [(pytest.approx(-1), pytest.approx(1)), (pytest.approx(2), pytest.approx(4))]
    t = C.tangente(ex("x^2"), 3)
    assert (t["pendiente"], t["corte"]) == (pytest.approx(6), pytest.approx(-9))
    a = C.area(ex("sin(x)"), 0, 2 * math.pi)
    assert a["integral"] == pytest.approx(0, abs=1e-9) and a["area"] == pytest.approx(4)
    assert C.area(ex("x+2"), -1, 2, ex("x^2"))["area"] == pytest.approx(4.5)
    assert len(C.tabla(ex("x^2"), 0, 1, 0.1)) == 11
    with pytest.raises(C.ErrorHoja, match="no está definida"):
        C.area(ex("1/x"), -1, 1)


def test_simbolico():
    h = hoja("f(x) = a x^b")
    e = h.expresion(0, con_valores=False)
    assert C.simbolico(e, "elasticidad")["texto"] == "b"                                                     # la función potencia tiene elasticidad constante
    assert C.simbolico(ex("x^2 - 1"), "factorizar")["texto"] == "(x - 1)*(x + 1)" and C.simbolico(ex("sin(x)/x"), "limite", 0)["texto"] == "1"
    assert C.simbolico(ex("x^2 - 2"), "resolver")["latex"].count("sqrt") == 2 and C.simbolico(ex("exp(-x)"), "limite_inf")["texto"] == "0"
    assert C.simbolico(ex("exp(x)"), "taylor", 0)["texto"] == "x^3/6 + x^2/2 + x + 1"
    with pytest.raises(C.ErrorHoja, match="fórmula cerrada"):
        C.simbolico(ex("sin(x)^x"), "integral")


def test_trayectoria_de_una_ecuacion_diferencial():
    x, y = C.trayectoria(hoja("y' = -y").objetos[0].expr, 0, 1, -1, 3)
    assert y == pytest.approx(np.exp(-np.array(x)), abs=1e-8)


def test_guardar_y_abrir():
    h = hoja("f(x) = a x", "A = (1, 2)")
    h.rangos["a"] = [0, 2, 0.1]
    g = C.Hoja.de_json(h.a_json())
    assert g.lineas == h.lineas and g.rango("a") == [0, 2, 0.1]
    for malo in ("{}", "[]", '{"esquema": 1, "lineas": 3}'):
        with pytest.raises(C.ErrorHoja):
            C.Hoja.de_json(malo)


@pytest.mark.parametrize("nombre", list(C.EJEMPLOS))
def test_ejemplos(nombre):
    h = C.Hoja([{"texto": t, "visible": True, "rol": "azul"} for t in C.EJEMPLOS[nombre]])
    h.calcular()
    d = h.dibujo(0.01, 12, -1, 12)
    assert h.errores == [""] * len(C.EJEMPLOS[nombre]) and (d["lineas"] or d["campo"])


def test_oferta_y_demanda_con_impuesto():
    h = C.Hoja([{"texto": t, "visible": True, "rol": "azul"} for t in C.EJEMPLOS["Oferta y demanda con impuesto"]])
    h.calcular()
    assert C.intersecciones(h.expresion(0), h.expresion(2), 0, 60)[0] == {"x": pytest.approx(25), "y": pytest.approx(50), "que": "intersección"}


SCIPY = {"normal": ("norm", lambda m, s: (m, s)), "t": ("t", lambda v: (v,)), "ji2": ("chi2", lambda k: (k,)), "f": ("f", lambda a, b: (a, b)), "exponencial": ("expon", lambda r: (0, 1 / r)),
         "uniforme": ("uniform", lambda a, b: (a, b - a)), "gamma": ("gamma", lambda a, b: (a, 0, b)), "beta": ("beta", lambda a, b: (a, b)), "lognormal": ("lognorm", lambda m, s: (s, 0, math.exp(m))),
         "weibull": ("weibull_min", lambda k, b: (k, 0, b)), "logistica": ("logistic", lambda m, s: (m, s)), "binomial": ("binom", lambda n, p: (n, p)), "poisson": ("poisson", lambda r: (r,)),
         "geometrica": ("geom", lambda p: (p,)), "hipergeometrica": ("hypergeom", lambda N, K, n: (N, K, n))}


@pytest.mark.parametrize("ident", list(P.D))
def test_distribuciones_contra_scipy(ident):
    stats = pytest.importorskip("scipy.stats")
    v = [p["valor"] for p in P.D[ident][1]]
    d = getattr(stats, SCIPY[ident][0])(*SCIPY[ident][1](*v))
    for x in ([0.3, 0.7, 1.9] if not P.D[ident][2] else [1, 3, 6]):
        assert P.acumulada(ident, x, v) == pytest.approx(d.cdf(x), abs=1e-10)
        assert P.densidad(ident, x, v) == pytest.approx((d.pmf if P.D[ident][2] else d.pdf)(x), abs=1e-10)
    for p in (0.025, 0.5, 0.95):
        assert P.cuantil(ident, p, v) == pytest.approx(d.ppf(p), abs=1e-8)
    g = P.dibujo(ident, v, 1, 2)
    assert P.validar(ident, v) == "" and (g["lineas"] or g["barras"]) and g["limites"]["yMax"] > 0


def test_probabilidad_valores_de_tabla_y_bordes():
    assert P.intervalo("normal", -1.959964, 1.959964, [0, 1]) == pytest.approx(0.95, abs=1e-6) and P.intervalo("binomial", 2, 2, [4, 0.5]) == pytest.approx(6 / 16)
    assert P.intervalo("normal", -math.inf, math.inf, [0, 1]) == 1 and P.intervalo("normal", 2, 1, [0, 1]) == 0
    assert P.validar("normal", [0, 0]) and P.validar("binomial", [2.5, 0.5]) and P.validar("uniforme", [1, 1]) and P.validar("hipergeometrica", [5, 9, 2])


def test_medidas_sobre_las_curvas_de_un_modelo():
    x = np.linspace(0, 10, 101)
    d, s = {"nombre": "D", "x": x.tolist(), "y": (100 - 5 * x).tolist()}, {"nombre": "S", "x": x.tolist(), "y": (10 + 10 * x).tolist()}
    assert H.cruces(d, s) == [{"x": pytest.approx(6), "y": pytest.approx(70), "que": "cruce"}]
    assert H.area(d, 0, 6, s)["area"] == pytest.approx(270)                                                  # el excedente total: 90 · 6 / 2
    p = H.pendiente(d, 5)
    assert (p["pendiente"], p["elasticidad"]) == (pytest.approx(-5), pytest.approx(-1 / 3))
    par = {"nombre": "p", "x": x.tolist(), "y": ((x - 4) ** 2 - 1).tolist()}
    assert [q["x"] for q in H.ceros(par)] == pytest.approx([3, 5]) and H.extremos(par)[0] == {"x": pytest.approx(4), "y": pytest.approx(-1), "que": "mínimo"}
    t = H.tabla([d, {"nombre": "corta", "x": [0, 1], "y": [1, 2]}], 11)
    assert t["columnas"] == ["x", "D", "corta"] and t["filas"][5][2] is None
    with pytest.raises(ValueError, match="no es una función"):
        H.ceros({"nombre": "círculo", "x": [0, 1, 0], "y": [0, 1, 2]})


@pytest.mark.parametrize("valor,rango", [(1, (-5, 5)), (100, (0, 200)), (20, (0, 50)), (-30, (-50, 0)), (6, (0, 10)), (0.02, (-5, 5))])
def test_rango_del_deslizador(valor, rango):
    h = hoja(f"a = {valor}")
    assert tuple(h.rango("a")[:2]) == rango


def test_la_superficie_se_corta_en_el_borde_del_cubo():
    h = C.Hoja()
    h.agregar("f(x,y) = x^2 - y^2")
    zs = [p[2] for q in h.escena(5.0)["caras"] for p in q["v"]]
    assert max(zs) == pytest.approx(5) and min(zs) == pytest.approx(-5)
    assert h.escena(5.0)["caras"] and all(len(q["v"]) >= 3 for q in h.escena(5.0)["caras"])

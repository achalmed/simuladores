"""tests/studio/test_ordenes.py — las órdenes de la calculadora: el ejemplo de cada una corre, y las que tienen un valor conocido lo dan."""
import math
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "studio"))
from sim_app.servicios import calculadora as C  # noqa: E402
from sim_app.servicios import importar_ggb as G  # noqa: E402

BASE = ["f(x) = x^3 - x", "g(x) = x", "F(x) = 1/(x + 1)", "A = (1, 2)", "B = (4, 0)", "C = (3, 5)", "a = 0", "b = 2", "P = (a, 2a)"]


def hoja(*lineas):
    h = C.Hoja([{"texto": t, "visible": True, "rol": "azul"} for t in lineas])
    h.calcular()
    return h


def vale(texto, *antes):
    h = hoja(*antes, texto)
    assert not h.errores[len(antes)], (texto, h.errores[len(antes)])
    return h.texto_de(len(antes))


@pytest.mark.parametrize("uso", list(C.USOS.values()))
def test_el_ejemplo_de_cada_orden_corre_y_se_dibuja(uso):
    h = hoja(*BASE, *(["A1 = 3"] if "A1" in uso else []), uso)
    assert not any(h.errores), [e for e in h.errores if e]
    h.dibujo(-5, 5, -5, 5)
    if h.hay_espacio():
        h.escena()
    assert not any(h.errores), [e for e in h.errores if e]


# valores exactos o de tabla, no copiados de la salida
@pytest.mark.parametrize("texto,valor", [
    ("Integral(x^2, 0, 3)", 9), ("Derivada(x^3)(2)", 12), ("Límite((1 + 1/x)^x, infinito)", math.e), ("Determinante({{2, 1}, {5, 3}})", 1), ("Suma(k^2, k, 1, 10)", 385),
    ("Pago(0.01, 12, 1000)", -88.8488), ("ValorFuturo(0.01, 12, -100)", 1268.2503), ("ValorActual(0.01, 12, -100)", 1125.5077), ("TIR({-100, 60, 60})", 0.130662), ("VAN(0.1, {-100, 60, 60})", 4.1322),
    ("Períodos(0.01, -100, 1000)", 10.5886), ("Percentil({1, 2, 3, 4}, 0.5)", 2.5), ("DEmuestral({2, 4, 4, 4, 5, 5, 7, 9})", 2.13809), ("Normal(0, 1, 1.96)", 0.9750021), ("NormalInversa(0, 1, 0.975)", 1.959964),
    ("Elemento(TestMediaT({5.1, 4.9, 6.2, 5.8}, 5, \"≠\"), 1)", 0.1972146), ("Elemento(TestChiCuadrado({{10, 20}, {20, 10}}), 2)", 6.66667), ("Área(Polígono((0,0), (4,0), (4,3)))", 6), ("Distancia((0, 0), Recta((0, 5), (5, 0)))", 3.535534),
    ("Volumen(Cubo((0,0,0), (3,0,0)))", 27), ("Volumen(Tetraedro((0,0,0), (1,0,0)))", 0.1178511), ("Volumen(Octaedro((0,0,0), (1,0,0)))", 0.4714045), ("Volumen(Dodecaedro((0,0,0), (1,0,0)))", 7.663119),
    ("Volumen(Icosaedro((0,0,0), (1,0,0)))", 2.181695), ("Volumen(Cono((0,0,0), (0,0,3), 1))", math.pi), ("Volumen(Esfera((0,0,0), 1))", 4 * math.pi / 3), ("Área(x^2/9 + y^2/4 = 1)", 6 * math.pi),
    ("Excentricidad(x^2/25 + y^2/9 = 1)", 0.8), ("Perímetro(x^2/9 + y^2/4 = 1)", 15.86544), ("SumaTrapezoidal(x^2, 0, 1, 4)", 0.34375), ("SumaInferior(x, 0, 1, 4)", 0.375), ("Longitud(x^2, 0, 1)", 1.4789429),
    ("ExponenteModular(3, 100, 7)", 4), ("NúmeroCombinatorio(10, 3)", 120), ("Curvatura((0, 0), x^2)", 2), ("RazónSimple((0,0), (4,0), (1,0))", 0.25), ("CuentaSi(x > 2, {1, 2, 3, 4})", 2), ("90°", math.pi / 2), ("5! + 1", 121), ("2^(2)(3)", 12), ("Media({1, 3})(2)", 4), ("x((3, 4))^(2)(2)", 18),
    ("Pendiente(Tangente(3, x^2))", 6), ("RCuadrado({(1, 2), (2, 4), (3, 6)}, 2x)", 1), ("DistribuciónBinomial(4, 0.5, 2, false)", 0.375)])
def test_valores_conocidos(texto, valor):
    h = hoja(texto)
    assert not h.errores[0], h.errores[0]
    o = h.objetos[0]
    assert h.contexto().n(o.expr if o.expr is not None else o) == pytest.approx(valor, rel=2e-4)


@pytest.mark.parametrize("texto,valor", [
    ("Resuelve(x^2 = 4)", "{x = -2, x = 2}"), ("Resuelve({x + y = 3, x - y = 1}, {x, y})", "{x = 2, y = 1}"), ("Factoriza(360)", "2^3 · 3^2 · 5"), ("Inversa({{1, 2}, {3, 4}})", "{{-2, 1}, {1.5, -0.5}}"),
    ("Secuencia(k^2, k, 1, 4)", "{1, 4, 9, 16}"), ("{{1, 2}, {3, 4}} (1, 1)", "(3, 7)"), ("Foco(y = x^2/4)", "(0, 1)"), ("Foco(x^2/25 + y^2/9 = 1)", "{(-4, 0), (4, 0)}"), ("\"x = \" + 3", "x = 3"), ("ABase(255, 2)", "11111111"),
    ("Refleja((1, 2), Recta((0, 0), (1, 1)))", "(2, 1)"), ("Rota((1, 0), 90°)", "(0, 1)"), ("CentroTriángulo((0, 0), (4, 0), (0, 3), 1)", "(1, 1)"), ("CentroTriángulo((0, 0), (4, 0), (0, 3), 3)", "(2, 1.5)"), ("TextoFracción(0.125)", "1/8"), ("ResoluciónC(x^2 + 2x + 5 = 0)", "{x = -1 - 2 i, x = -1 + 2 i}"), ("Elipse((-1, 0), (1, 0), 2)", "x² + 1.3333y² − 4 = 0"),
    ("si(3 > 2, \"sí\", \"no\")", "sí"), ("3 > 2 ∧ ¬(1 > 2)", "verdadero"), ("x((4, 5))", "4"), ("Interseca((x - 1)^2 + y^2 = 1, x^2 + y^2 = 1)", "{(0.5, 0.86603), (0.5, -0.86603)}")])
def test_resultados_escritos(texto, valor):
    assert vale(texto) == valor


def test_conicas_por_su_definicion():
    """Cada punto de la elipse, la hipérbola y la parábola cumple la propiedad que la define."""
    import numpy as np
    h = hoja("u = Elipse((-1, 1), (3, 2), 4)", "p = Hipérbola((-1, 1), (3, 2), 1)", "q = Parábola((1, 2), Recta((0, -1), (3, 0)))")
    c, d = h.contexto(), lambda a, b: math.dist(a, b)
    for i, propiedad in enumerate((lambda P: d(P, (-1, 1)) + d(P, (3, 2)) - 8, lambda P: abs(d(P, (-1, 1)) - d(P, (3, 2))) - 2, lambda P: d(P, (1, 2)) - abs(P[0] - 3 * P[1] - 3) / math.sqrt(10))):
        g, a, b = C.fig.camino(c, h.objetos[i])
        for t in np.linspace(a, b, 23)[1:-1]:
            P = [float(v) for v in g(np.array([t]))[0]], [float(v) for v in g(np.array([t]))[1]]
            P = (P[0][0], P[1][0])
            if max(map(abs, P)) < 50:
                assert abs(propiedad(P)) < 1e-6


def test_lugar_demostracion_condicion_y_azar():
    h = hoja("a = 1", "P = (cos(a), sin(a))", "L = LugarGeométrico(P, a)")
    h.rangos["a"] = [0, 6.2831853, 0.1]
    h._leidas = {}
    h.calcular()
    assert not any(h.errores) and all(abs(math.hypot(*p) - 1) < 1e-9 for p in h.objetos[2].datos["v"])
    r = hoja("A = (0, 0)", "B = (4, 1)", "M = PuntoMedio(A, B)", "Demuestra(SonIguales(Segmento(A, M), Segmento(M, B)))", "Demuestra(SonPerpendiculares(Recta(A, B), EjeX))")
    assert r.texto_de(3).startswith("cierto en las 25") and r.texto_de(4).startswith("falso")
    v = hoja("a = 1", "x^2")
    v.lineas[1]["si"] = "a > 2"
    assert not v.se_ve(1)
    v.fijar_parametro("a", 3)
    assert v.se_ve(1)
    z = hoja("n = UniformeAleatorio(0, 1)", "m = UniformeAleatorio(0, 1)", "a = 1")
    antes = [z.texto_de(0), z.texto_de(1)]
    z.fijar_parametro("a", 2)
    assert antes == [z.texto_de(0), z.texto_de(1)] and antes[0] != antes[1]         # mover un deslizador no vuelve a tirar
    z.semilla += 1
    z.calcular()
    assert antes[0] != z.texto_de(0)


def test_una_solucion_en_otra_letra_no_se_dibuja():
    """El multiplicador de Lagrange k = 4 no es una curva del plano (dibujarla entraba en un bucle); y no se pierde la solución singular (0, 0)."""
    h = hoja("Resuelve({2x - k (2x - 2) = 0, 3y^2 - 2k y = 0, x^2 + y^2 - 2x = 0}, {k, x, y})")
    assert len(h.objetos[0].expr) == 3 and "x = 0, y = 0" in h.texto_de(0) and "x = 2, y = 0" in h.texto_de(0) and "0.576" in h.texto_de(0)
    h.dibujo(-5, 5, -5, 5)
    assert h.errores == [""]


def test_solo_se_relee_lo_que_cambia():
    h = hoja("a = 1", "b = 2", "u = Circunferencia((0, 0), a)", "v = Circunferencia((0, 0), b)")
    u, v = h.objetos[2:]
    h.fijar_parametro("a", 3)
    assert h.objetos[2] is not u and h.objetos[3] is v and h.objetos[2].datos["r"] == 3


@pytest.mark.parametrize("mala", ["Circunferencia((0, 0), -1)", "Determinante(3)", "Media({})", "Recta((1, 1), (1, 1))", "Inversa({{1, 2}, {2, 4}})", "Desconocida(3, 4)", "{1, 2}(5)", "Secuencia(k, k, 1, 10^9)", "A1:ZZ9999", "Polígono((0,0))"])
def test_los_errores_se_dicen(mala):
    e = hoja(mala).errores
    assert e[0] and "Traceback" not in e[0]


XML = """<?xml version="1.0"?><geogebra format="5.0"><euclidianView><size width="800" height="600"/><coordSystem xZero="400" yZero="300" scale="50" yscale="50"/></euclidianView><construction>
<element type="point" label="A"><show object="true"/><objColor r="200" g="0" b="0"/><coords x="0" y="0" z="1"/></element>
<element type="numeric" label="e"><value val="2"/><slider min="0" max="4"/><animation step="0.5"/><show object="true"/></element>
<command name="Circle"><input a0="A" a1="e"/><output a0="c"/></command><element type="conic" label="c"><show object="true"/><condition showObject="e &gt; 1"/><matrix A0="1" A1="1" A2="-4" A3="0" A4="0" A5="0"/></element>
<command name="Point"><input a0="c"/><output a0="B'"/></command><element type="point" label="B'"><show object="true"/><trace val="true"/><coords x="0" y="2" z="1"/></element>
<command name="Intersect"><input a0="c" a1="xAxis"/><output a0="C_{1}" a1="D"/></command><element type="point" label="C_{1}"><coords x="2" y="0" z="1"/></element><element type="point" label="D"><coords x="-2" y="0" z="1"/></element>
<expression label="f" exp="f(x) = If[-1 &lt; x &lt; 1, x²]" type="function"/><element type="function" label="f"><show object="false"/></element>
<command name="Textfield"><input a0="f"/><output a0="t1"/></command></construction></geogebra>"""


def test_importar_geogebra(tmp_path):
    ruta = tmp_path / "x.ggb"
    with zipfile.ZipFile(ruta, "w") as z:
        z.writestr("geogebra.xml", XML)
    h, r = G.importar(ruta)
    assert (r["comparados"], r["iguales"], r["errores"]) == (6, 6, []) and "casilla de entrada" in r["avisos"][0]
    por = {o.nombre: q for o, q in zip(h.objetos, h.lineas)}
    assert por["A"]["rol"] == "rojo" and por["c"]["si"] == "e_1 > 1" and por["B_p"]["rastro"] and not por["f"]["visible"]         # «e» es el número e: cambia de nombre
    assert h.rangos["e_1"] == [0, 4, 0.5] and h._vista == (-8, 8, -6, 6)
    h.fijar_parametro("e_1", 3)
    assert h.contexto().p(h._entorno["D"].expr) == pytest.approx((-3, 0))                                                         # la construcción sigue viva
    for malo in (b"no es un zip", None):
        q = tmp_path / "malo.ggb"
        if malo:
            q.write_bytes(malo)
        else:
            with zipfile.ZipFile(q, "w") as z:
                z.writestr("geogebra.xml", "<!DOCTYPE x [<!ENTITY a 'b'>]><geogebra/>")
        with pytest.raises(C.ErrorHoja):
            G.importar(q)

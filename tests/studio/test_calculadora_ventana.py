"""tests/studio/test_calculadora_ventana.py — los controladores de la calculadora y de las medidas, sin QML: lo que la ventana recibe tras cada gesto."""
import math

import pytest

from sim_app.controladores.calculadora import Calculadora


@pytest.fixture
def c():
    return Calculadora()


def test_hoja_medidas_y_deslizador(c):
    assert c.agregar("f(x) = a x^2 - 4")
    assert [q["texto"] for q in c.lineas] == ["f(x) = a x^2 - 4", "a = 1"] and c.lineas[1]["clase"] == "parametro"
    c.medir("raices", 0, -1, "", "")
    assert c.medidas[0]["texto"] == "-2; 2"
    c.fijarParametro("a", 4)
    assert c.medidas[0]["texto"] == "-1; 1"                                   # la medida sigue al deslizador
    c.medir("area", 0, -1, "0", "inf")
    assert c.medidas[1]["error"]
    c.quitarMedida(1)
    c.medir("tangente", 0, -1, "1", "")
    assert "pendiente 8" in c.medidas[1]["texto"] and any(q.get("punteada") for q in c.dibujo["lineas"])


def test_deshacer_error_y_punto(c):
    c.agregar("A = (1, 2)")
    c.agregar("x +")
    assert c.lineas[1]["error"]
    c.deshacer()
    assert len(c.lineas) == 1 and c.puedeRehacer
    c.rehacer()
    assert len(c.lineas) == 2
    c.moverPunto(0, 3.14159, -1)
    assert c.lineas[0]["texto"] == "A = (3.142, -1)" and c.dibujo["puntos"][0]["libre"]
    c.quitar(0)
    c.limpiar()
    assert c.lineas == []


def test_vista_animacion_y_campo(c):
    c.fijarVista(5, 5, 0, 1)
    assert c.dibujo["limites"]["xMin"] == -10                                  # una vista degenerada se ignora
    c.agregar("y' = -y")
    c.solucionPor(0, 1)
    assert any(q["nombre"] == "solución" for q in c.dibujo["lineas"])
    c.agregar("k = 1")
    c.animar("k")
    for _ in range(300):
        c._paso()
    lo, hi, _p = c._hoja.rango("k")
    assert lo <= c._hoja.valores()["k"] <= hi and c.animado == "k"
    c.animar("k")
    assert c.animado == ""


def test_archivos_y_exportar(c, tmp_path):
    c.ejemplo("Solow: inversión y depreciación")
    assert all(not q["error"] for q in c.lineas)
    assert c.guardar(str(tmp_path / "hoja")) == ""
    d = Calculadora()
    avisos = []
    d.aviso.connect(lambda t, k: avisos.append(k))
    d.abrir(str(tmp_path / "hoja.json"))
    assert [q["texto"] for q in d.lineas] == [q["texto"] for q in c.lineas] and not avisos
    (tmp_path / "mala.json").write_text("{", encoding="utf-8")
    d.abrir(str(tmp_path / "mala.json"))
    assert avisos == ["error"]
    pytest.importorskip("matplotlib")
    for ext in ("pdf", "svg", "png"):
        assert c.exportar(str(tmp_path / f"f.{ext}")) == "" and (tmp_path / f"f.{ext}").stat().st_size > 1000


def test_simbolico_tabla_y_probabilidad(c):
    c.agregar("g(x) = x^2")
    c.calcularSimbolico("integral", 0, "")
    assert c.simbolico["texto"] == "x^3/3"
    c.calcularSimbolico("limite", 0, "hola")
    assert "número" in c.simbolico["error"]
    c.calcularTabla(0, "0", "2", "0,5")
    assert [f["y"] for f in c.tabla["filas"]] == ["0", "0,25", "1", "2,25", "4"]
    c.fijarIntervalo("-1,96", "1,96")
    assert c.probabilidad["p"] == pytest.approx(0.95, abs=1e-4)
    c.fijarProbabilidad("0,95", "izquierda")
    assert c.probabilidad["a"] == -math.inf and c.probabilidad["b"] == pytest.approx(1.6448536)
    c.fijarParametroDistribucion(1, "-1")
    assert c.probabilidad["error"] and "p" not in c.probabilidad
    for q in c.distribuciones:
        c.fijarDistribucion(q["id"])
        assert c.probabilidad["error"] == "" and 0 < c.probabilidad["p"] <= 1


def test_el_arranque_no_carga_sympy():
    """SymPy tarda dos segundos: el studio lo importa al abrir la calculadora, no al arrancar."""
    import subprocess
    import sys

    from conftest import STUDIO
    codigo = (f"import sys; sys.path.insert(0, {str(STUDIO)!r}); import sim_app.aplicacion as a; from sim_app.controladores.calculadora import Calculadora as C; "
              "c = C(); assert c.ejemplos and c.operaciones and c.herramientas; assert 'sympy' not in sys.modules and 'mpmath' not in sys.modules; "
              "assert c.dibujo['limites']; assert 'sympy' in sys.modules")
    r = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]

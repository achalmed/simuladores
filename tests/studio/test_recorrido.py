"""tests/studio/test_recorrido.py — el recorrido guiado: la secuencia, qué se predice, el contraste y que no se puede
observar sin haber predicho. Sobre el laboratorio de muestra."""
from __future__ import annotations

import pytest

from conftest import requiere_binding
from sim_app.servicios import recorrido as rec

BASE, ESC = [["Y", 10.0], ["r", 5.0], ["G", 2.0], ["I", 3.0]], [["Y", 12.0], ["r", 5.0], ["G", 4.0], ["I", 2.0]]


def test_que_se_predice_incluye_algo_que_no_cambia_y_no_el_propio_parametro():
    assert rec.magnitudes(BASE, ESC, parametros=["G"]) == ["Y", "r", "I"]
    assert rec.magnitudes(BASE, BASE) == []


def test_el_contraste_compara_con_lo_que_dio_el_motor():
    c = rec.contrastar({"Y": "↑", "r": "↑", "I": "↓"}, BASE, ESC)
    assert [x["acierta"] for x in c] == [True, False, True]
    assert c[1]["observado"] == "="


@requiere_binding
class TestControlador:
    @pytest.fixture
    def piezas(self, app, muestra_sesion, ajustes_temporales):
        from gui_comun.consola import Consola
        from sim_app.controladores.ajustes import Ajustes
        from sim_app.controladores.espacio import Espacio
        from sim_app.controladores.modelos import Modelos
        from sim_app.controladores.recorrido import Recorrido
        consola = Consola()
        modelos = Modelos(Espacio(consola, Ajustes()), consola, cache=ajustes_temporales / "c", datos=ajustes_temporales / "d")
        r = Recorrido(modelos)
        modelos.irA("demo/d01")
        r.entrar()
        yield modelos, r
        modelos.apagar()

    def test_secuencia(self, piezas):
        _m, r = piezas
        tipos = [p["tipo"] for p in r.pasos]
        assert tipos[0] == "pregunta" and tipos[-1] == "cierre"
        orden = ["pregunta", "supuestos", "ecuacion", "curva", "equilibrio", "experimento", "cierre"]
        assert [t for t in orden if t in tipos] == sorted({t for t in tipos if t in orden}, key=lambda t: tipos.index(t))

    def test_predecir_antes_de_observar(self, piezas):
        _m, r = piezas
        i = next(k for k, p in enumerate(r.pasos) if p["tipo"] == "experimento")
        r.ir(i)
        assert r.predicciones and not r.puedeObservar and r.observar() is False and not r.observado
        assert r.graficoBase == {}                                       # el escenario no se ve antes de predecir
        for f in r.predicciones:
            r.predecir(f["magnitud"], "↑")
        assert r.observar() is True and r.observado and r.contraste and r.graficoBase
        assert all(c["observado"] in rec.SIGNOS for c in r.contraste)
        r.predecir(r.contraste[0]["magnitud"], "↓")                      # ya observado: no se cambia la predicción
        assert r.contraste[0]["predicho"] == "↑"
        r.repetir()
        assert not r.observado and not r.contraste

    def test_otro_modelo_empieza_de_cero(self, piezas):
        m, r = piezas
        r.ir(3)
        m.irA("demo/d03")
        assert r.indice == 0 and r.total == 0
        r.entrar()
        assert r.total > 0


def test_los_rotulos_de_los_puntos_no_se_pisan_en_la_ventana():
    from sim_app.servicios import simulacion as sim
    lineas = [{"etiqueta": "y", "x": [0, 10], "y": [0, 10], "color": "#2E5496"}]
    uno = sim.grafico({"lineas": lineas, "puntos": [{"x": 5, "y": 5, "etiqueta": "mínimo"}]})
    assert uno["puntos"][0]["nombre"] == "mínimo"                        # uno solo y corto: su nombre
    g = sim.grafico({"lineas": lineas, "equilibrio": {"x": 9, "y": 9},
                     "puntos": [{"x": 5, "y": 5, "etiqueta": "primer punto"}, {"x": 5.1, "y": 5.05, "etiqueta": "casi el mismo"},
                                {"x": 1, "y": 8, "etiqueta": "lejos"}, {"x": 9, "y": 9.1, "etiqueta": "óptimo"}]})
    assert [p["nombre"] for p in g["puntos"]] == ["①②", "", "③", ""]
    assert "① primer punto · ② casi el mismo · ③ lejos · E: óptimo" in g["anotacion"]


def test_los_subindices_se_leen():
    from sim_app.servicios.corridas import sin_mathtext
    assert sin_mathtext("$Q_{-1}$ y $x_0^2$") == "Q₋₁ y x₀²"


@requiere_binding
def test_todas_las_politicas_a_la_vez_y_las_ecuaciones_con_sus_valores(app, muestra_sesion, ajustes_temporales):
    from gui_comun.consola import Consola
    from sim_app.controladores.ajustes import Ajustes
    from sim_app.controladores.espacio import Espacio
    from sim_app.controladores.modelos import Modelos
    consola = Consola()
    m = Modelos(Espacio(consola, Ajustes()), consola, cache=ajustes_temporales / "c", datos=ajustes_temporales / "d")
    m.irA("demo/d01")
    if len(m.nombresEscenarios) >= 2:
        assert all(n.replace("_", " ") in m.politicas for n in m.nombresEscenarios)
    else:
        assert m.politicas == ""                       # con un solo escenario la comparación ya es la vista
    m._m.ecuaciones_calibradas = lambda p: [f"$a = {p['a']:.0f}$"]
    antes = m.ecuacionesVivas
    m.fijarValor("a", 130.0); m.correr()
    assert antes and "130" in m.ecuacionesVivas[0]["texto"] and antes != m.ecuacionesVivas
    m.apagar()

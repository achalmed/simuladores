"""tests/studio/test_modernizacion.py — la modernización del 2026-12-24 (programa de `meta`, oleada 3): lo roto (el
icono macizo de «Laboratorio», los atajos que no seguían el orden del selector, la cabecera de modelo sobre la
calculadora), la cabecera del modelo con sus cifras dichas una vez (`TiraIndicadores` de gui-comun 4.6), los parámetros
compactos y el teclado sobre el gráfico y los lienzos de la calculadora. Todo sobre la muestra."""
from __future__ import annotations

from pathlib import Path

from conftest import STUDIO

QML = STUDIO / "sim_app" / "qml"
BREEZE = Path("/usr/share/icons/breeze")


# ------------------------------------------------------------------ lo roto: iconos, orden y atajos de las vistas
def test_los_iconos_de_las_vistas_son_simbolicos_y_distintos():
    """El selector dibuja el icono como máscara del color del texto: uno de aplicación o de tipo de archivo (a todo
    color) sale como un cuadrado macizo, que es lo que pasaba con `utilities-terminal` en «Laboratorio»."""
    from sim_app import aplicacion
    iconos = [icono for _n, _t, icono in aplicacion.VISTAS]
    assert len(set(iconos)) == len(iconos), iconos                               # ninguno se repite
    assert not [i for i in iconos if i.startswith(("utilities-", "accessories-", "text-x-", "application-"))], iconos
    if not BREEZE.is_dir():
        pytest.skip("sin el tema Brisa para comprobar la categoría de cada icono")
    for icono in iconos:
        donde = {p.parent.parent.name for p in BREEZE.glob(f"*/*/{icono}.svg")}
        assert donde & {"actions", "status"} and not donde & {"apps", "mimetypes", "places", "devices", "categories", "preferences"}, f"{icono}: {sorted(donde)}"
    main = (QML / "Main.qml").read_text(encoding="utf-8")
    assert "utilities-terminal" not in main and "studio.interfaz.vistas" in main  # una sola fuente: aplicacion.VISTAS


def test_los_atajos_siguen_el_orden_del_selector():
    from sim_app import aplicacion
    vistas = aplicacion.vistas_en_orden()
    assert [v["nombre"] for v in vistas] == list(aplicacion.ORDEN_VISTAS)
    assert vistas[0]["nombre"] == "recorrido" and vistas[0]["atajo"] == "Ctrl+1"   # lo primero a la vista, el primer atajo
    assert [v["atajo"] for v in vistas] == [f"Ctrl+{i}" for i in range(1, 9)]
    assert sorted(v["indice"] for v in vistas) == list(range(8))                  # los índices internos no cambian
    assert {v["nombre"]: v["indice"] for v in vistas}["simulacion"] == 0 and vistas[-1] == dict(vistas[-1], nombre="calculadora", indice=7)
    main = (QML / "Main.qml").read_text(encoding="utf-8")
    assert '"Ctrl+" + (i + 1)' not in main and "ordenVistas" not in main          # el atajo ya no sale del índice interno


def test_la_calculadora_tiene_su_propia_cabecera():
    main = (QML / "Main.qml").read_text(encoding="utf-8")
    assert "readonly property bool enCalculadora: vista === 7" in main
    modelo = main[main.index('objectName: "accionesModelo"'):main.index('objectName: "accionesCalculadora"')]
    assert "visible: !ventana.enCalculadora" in modelo and '"modelo.correr"' in modelo and '"modelo.verificar"' in modelo
    calc = main[main.index('objectName: "accionesCalculadora"'):]
    assert "visible: ventana.enCalculadora" in calc[:400] and '"calc.ordenes"' in calc[:900] and '"calc.geogebra"' in calc[:900]

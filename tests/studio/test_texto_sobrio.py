"""tests/studio/test_texto_sobrio.py — la segunda ronda de la modernización (2026-12-24): menos letra en la ventana. Vigila
que los rótulos escritos en los QML sigan cortos, que no vuelvan los párrafos y las instrucciones retirados, que la barra
de estado no repita lo que ya dice la cabecera."""
from __future__ import annotations

import re

import pytest

from conftest import STUDIO, requiere_binding

QML = STUDIO / "sim_app" / "qml"
TOPE = 48          # caracteres de un rótulo, un título o un texto de relleno escrito en un QML
# lo que se ve: no lo que solo se lee con el puntero encima o con un lector de pantalla (`Accessible.*`, `ToolTip.*`)
VISIBLE = re.compile(r'(?<![.\w])(text|placeholderText|explanation|title|subtitle|titulo|texto|vacio|mensajeVacio|label|rotulo): *"((?:[^"\\]|\\.)*)"')
RETIRADOS = (
    "Elige un modelo del catálogo\"", "Sus curvas se mueven", "lo de aquí no es un modelo verificado\"", "Una hoja en blanco",
    "Arrastra para mover", "Clic: el ejemplo pasa", "Exacto y con los parámetros", "Al revés: el valor que encierra",
    "se marcan en el plano", "Sin verificar en este studio", "no se dan por buenos", "(opcional, para ti)",
    "text: \"Verificaciones contra la teoría", "Ctrl+G vuelve", "Para crearlo (sin sudo", "dice cómo crearlo",
)


def _qml():
    return sorted(QML.rglob("*.qml"))


def test_los_rotulos_escritos_en_la_ventana_son_cortos():
    largos = []
    for f in _qml():
        for n, linea in enumerate(f.read_text(encoding="utf-8").split("\n"), 1):
            if linea.strip().startswith("//"):
                continue
            largos += [f"{f.name}:{n} ({len(m.group(2))}) {m.group(2)}" for m in VISIBLE.finditer(linea) if len(m.group(2)) > TOPE]
    assert not largos, "\n".join(largos)


def test_no_vuelven_los_parrafos_ni_las_instrucciones_retirados():
    todo = "\n".join(f.read_text(encoding="utf-8") for f in _qml())
    assert [t for t in RETIRADOS if t in todo] == []
    for relleno in ("ten en cuenta", "recuerda que", "no te preocupes", "¡listo", "aquí puedes"):
        assert relleno not in todo.lower(), relleno
    # un estado vacío: una línea y, como mucho, una acción
    for f in _qml():
        codigo = f.read_text(encoding="utf-8")
        for bloque in re.findall(r"Kirigami\.PlaceholderMessage \{.*?\n {4,}\}", codigo, flags=re.S):
            explicacion = re.search(r'explanation: (.*)', bloque)
            assert explicacion is None or len(explicacion.group(1)) < 90, f.name


def test_el_catalogo_agrupa_y_ordena_desde_un_menu():
    catalogo = (QML / "componentes" / "CatalogoModelos.qml").read_text(encoding="utf-8")
    assert 'objectName: "ordenCatalogo"' in catalogo and catalogo.count("QQC2.ComboBox {") == 2      # disciplinas (si son muchas) y estados
    for orden in ("raiz.e.fijarAgrupar(modelData.clave)", "raiz.e.fijarOrden(modelData.clave)", "raiz.e.fijarEstado(", "raiz.e.fijarDisciplina("):
        assert orden in catalogo, orden                                                             # ninguna función se pierde
    assert "visible: raiz.m.visibles !== raiz.m.total" in catalogo                                  # la cuenta, solo si un filtro esconde algo


@pytest.fixture
def modelos(app, muestra_sesion, ajustes_temporales):
    from gui_comun.consola import Consola
    from sim_app.controladores.ajustes import Ajustes
    from sim_app.controladores.espacio import Espacio
    from sim_app.controladores.modelos import Modelos

    consola, ajustes = Consola(), Ajustes()
    m = Modelos(Espacio(consola, ajustes), consola, cache=ajustes_temporales / "cache" / "studio", datos=ajustes_temporales / "datos", raiz=muestra_sesion.raiz)
    m.verificar_al_abrir = False
    yield m
    m.apagar()


@requiere_binding
def test_la_barra_de_estado_no_repite_la_cabecera(modelos):
    m = modelos
    assert m.resumen == "3 modelos · 3 sin verificar"                       # sin cuentas en cero ni «1 disciplina»
    m.irA("demo/d01"); m.verificar()
    assert m.resumen == "3 modelos · 1 verificado · 2 sin verificar"
    assert re.fullmatch(r"3 de 3 superadas · \d{4}-\d\d-\d\d \d\d:\d\d", m.resumenVerificacion), m.resumenVerificacion
    armado = (STUDIO / "sim_app" / "aplicacion.py").read_text(encoding="utf-8")
    assert "espacio.fijarContexto(operaciones.titulo if operaciones.hayOperacion and operaciones.escribe else \"\")" in armado   # el modelo ya está arriba
    verif = next(i for i in m.indicadores if i["clave"] == "verificaciones")
    assert verif["rotulo"] == "Verificaciones"

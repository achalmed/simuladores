"""tests/studio/test_modernizacion.py — la modernización del 2026-12-24 (programa de `meta`, oleada 3): lo roto (el
icono macizo de «Laboratorio», los atajos que no seguían el orden del selector, la cabecera de modelo sobre la
calculadora), la cabecera del modelo con sus cifras dichas una vez (`TiraIndicadores` de gui-comun 4.6), los parámetros
compactos y el teclado sobre el gráfico y los lienzos de la calculadora. Todo sobre la muestra."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import STUDIO, correr_python, entorno_gui, requiere_binding, requiere_sistema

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


# ------------------------------------------------------------------ la cabecera del modelo: sus cifras, una vez
def test_indicadores_del_equilibrio_frente_a_la_base():
    from sim_app.servicios import simulacion as sim
    g = {"equilibrio": {"x": 27.5, "y": 75.0}, "etiquetaX": "Cantidad (Q)", "etiquetaY": "Precio (P)"}
    b = {"equilibrio": {"x": 20.0, "y": 60.0}}
    tira = sim.indicadores(g, b, "mas_demanda", [], {"texto": "Verificado"}, 3, 0, "verificado", 4.2)
    assert [i["clave"] for i in tira] == ["equilibrio_x", "equilibrio_y", "verificaciones", "tiempo"]
    assert tira[0]["valor"] == "27.5" and tira[0]["rotulo"] == "Cantidad (Q) · equilibrio E"
    assert tira[0]["detalle"] == "base 20.0 · ↑ +7.5 (+37.5 %)" and tira[0]["nivel"] == ""   # subir no es «bien»: sin color de estado
    assert tira[1]["detalle"] == "base 60.0 · ↑ +15 (+25.0 %)"
    assert tira[2]["valor"] == "3 de 3" and tira[2]["nivel"] == "positivo" and tira[2]["detalle"] == "todas pasan" and tira[2]["interactiva"]
    assert tira[3]["valor"] == "4 ms"
    en_base = sim.indicadores(g, b, "base", [], {}, 3, 0, "verificado", None)
    assert en_base[0]["detalle"] == "es la base" and [i["clave"] for i in en_base][-1] == "verificaciones"   # sin tiempo si no se midió


def test_indicadores_sin_equilibrio_y_con_fallos():
    from sim_app.servicios import simulacion as sim
    filas = [{"magnitud": "K*", "base": "9.00", "escenario": "12.5", "delta": "+3.5", "pct": "+38.9 %", "signo": "↑"},
             {"magnitud": "nota", "base": "—", "escenario": "texto", "delta": "", "pct": "", "signo": ""},
             {"magnitud": "Y*", "base": "3.00", "escenario": "3.00", "delta": "=", "pct": "=", "signo": "="},
             {"magnitud": "C*", "base": "2.00", "escenario": "1.50", "delta": "-0.5", "pct": "-25.0 %", "signo": "↓"}]
    tira = sim.indicadores({"equilibrio": None}, {}, "propio", filas, {"texto": "Fallan 2"}, 5, 2, "diferencias", 12.0)
    assert [i["rotulo"] for i in tira[:2]] == ["K*", "Y*"]                         # las dos primeras magnitudes numéricas
    assert tira[0]["detalle"] == "base 9.00 · ↑ +3.5 (+38.9 %)" and tira[1]["detalle"] == "= sin cambio"
    verif = next(i for i in tira if i["clave"] == "verificaciones")
    assert verif["valor"] == "3 de 5" and verif["nivel"] == "negativo" and verif["detalle"] == "2 no pasan"   # el estado, con texto además del color
    sin = sim.indicadores({"equilibrio": None}, {}, "base", filas, {}, 0, 0, "", None)
    assert sin[-1]["valor"] == "—" and sin[-1]["nivel"] == "neutro" and "sin verificar" in sin[-1]["detalle"]
    assert len(sim.indicadores({"equilibrio": {"x": 1, "y": 2}}, {}, "base", filas, {}, 1, 0, "verificado", 1.0)) <= 5   # R5
    assert sim.indicadores({}, {}, "base", [], {}, 0, 0, "", None) == []


def test_la_nota_que_solo_repite_el_equilibrio_no_se_vuelve_a_escribir():
    from sim_app.servicios import simulacion as sim
    eq = {"x": 27.5, "y": 75.0}
    assert sim.nota_repite_equilibrio("Q* = 27.5, P* = 75.0", eq) is True
    assert sim.nota_repite_equilibrio("Q* = 27,5 · P* = 75", eq) is True
    assert sim.nota_repite_equilibrio("Q* = 27.5, P* = 75.0, excedente = 140.6", eq) is False     # dice algo más: se conserva
    assert sim.nota_repite_equilibrio("① base  ② escenario", eq) is False and sim.nota_repite_equilibrio("", eq) is False
    assert sim.nota_repite_equilibrio("Q* = 27.5", None) is False


@pytest.fixture
def modelos(app, muestra_sesion, ajustes_temporales):
    from gui_comun.consola import Consola
    from sim_app.controladores.ajustes import Ajustes
    from sim_app.controladores.espacio import Espacio
    from sim_app.controladores.modelos import Modelos
    consola = Consola()
    m = Modelos(Espacio(consola, Ajustes()), consola, cache=ajustes_temporales / "cache" / "studio", datos=ajustes_temporales / "datos", raiz=muestra_sesion.raiz)
    m.verificar_al_abrir = False
    return m


@requiere_binding
def test_el_controlador_da_los_indicadores_del_modelo(modelos):
    m = modelos
    assert m.indicadores == []                                                    # sin modelo ni corrida
    m.irA("demo/d01")
    m.aplicarEscenarioPorIndice(1)                                                # mas_demanda: a = 130
    assert m.correr() is True
    tira = {i["clave"]: i for i in m.indicadores}
    assert tira["equilibrio_x"]["valor"] == "27.5" and "base 20.0" in tira["equilibrio_x"]["detalle"]
    assert tira["verificaciones"]["valor"] == "—" and tira["verificaciones"]["nivel"] == "neutro"   # aún sin verificar
    assert m.verificar() is True
    tira = {i["clave"]: i for i in m.indicadores}
    assert tira["verificaciones"]["valor"] == "3 de 3" and tira["verificaciones"]["nivel"] == "positivo"
    assert m.notaRepiteEquilibrio is True                                         # «Q* = 27.5, P* = 75.0» ya lo dice la tira
    m.irA("demo/d02")                                                             # barras: sin punto de equilibrio
    assert m.correr() is True
    claves = [i["clave"] for i in m.indicadores]
    assert not any(c.startswith("equilibrio_") for c in claves) and claves[0].startswith("magnitud_") and m.notaRepiteEquilibrio is False


def test_la_cifra_de_equilibrio_se_dice_una_vez_en_la_simulacion():
    espacio = (QML / "componentes" / "EspacioSimulacion.qml").read_text(encoding="utf-8")
    assert "TiraIndicadores {" in espacio and "raiz.m.indicadores" in espacio
    assert "Binding on indicadores" not in espacio                                # al ensancharse dejaba la tira vacía
    assert '"Equilibrio E: "' not in espacio                                      # la línea en negrita que la repetía
    assert "notaRepiteEquilibrio" in espacio                                      # ni la nota bajo el gráfico, si solo dice eso
    panel = (QML / "componentes" / "PanelParametros.qml").read_text(encoding="utf-8")
    assert "msCorrida" not in panel                                               # el tiempo va en la tira, no dos veces


# ------------------------------------------------------------------ la ventana: cabecera, calculadora, parámetros, teclado
VENTANA = """
import sys, json; sys.path.insert(0, sys.argv[1])
from sim_app import aplicacion
from gui_comun.nucleo import Aplicacion
from gui_comun.qt import QObject, Qt, QTimer
from PySide6.QtCore import QEvent
from PySide6.QtGui import QKeyEvent
SIN = Qt.KeyboardModifier.NoModifier
def tecla(k, texto=""):
    for tipo in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease): app.app.sendEvent(raiz, QKeyEvent(tipo, k, SIN, texto))
app = Aplicacion("simuladores-studio", "Simuladores Studio", version="prueba", organizacion="simuladores-pruebas", nombre_ajustes="Simuladores Studio pruebas")
piezas = aplicacion.construir(app)
errores = []
app.motor.warnings.connect(lambda avisos: errores.extend(a.toString() for a in avisos))
ok = app.cargar(aplicacion.QML_DIR / "Main.qml")
raiz = app.motor.rootObjects()[0]
raiz.setProperty("width", 1400); raiz.setProperty("height", 860)
a, m, i = piezas["acciones"], piezas["modelos"], piezas["interfaz"]
def pasar(ms=150):
    QTimer.singleShot(ms, app.app.quit); app.app.exec()
def hijo(nombre): return raiz.findChild(QObject, nombre)
def ve(nombre):
    o = hijo(nombre); return bool(o and o.property("visible"))
m.verificar_al_abrir = False
i.pedir.emit("vista", {"indice": 0})
m.irA("demo/d01"); m.aplicarEscenarioPorIndice(1); m.verificar(); m.correr(); pasar(400)
d = {"ok": ok}
tira = hijo("tiraModelo")
d["tira"] = bool(tira and tira.property("visible")); d["cuantos"] = tira.property("cuantos") if tira else -1
# la ventana se estrecha y se vuelve a ensanchar: la tira pierde el tiempo y lo recupera, nunca se queda vacía
raiz.setProperty("width", 760); pasar(250); d["cuantosEstrecha"] = tira.property("cuantos")
raiz.setProperty("width", 1400); pasar(250); d["cuantosDeVuelta"] = tira.property("cuantos"); d["tiraDeVuelta"] = bool(tira.property("visible"))
d["modelo"] = {"titulo": hijo("cabeceraTitulo").property("text"), "acciones": ve("accionesModelo"), "calc": ve("accionesCalculadora"), "validez": ve("validezModelo")}
# los parámetros compactos: la fila de cada uno y lo que mide
def visuales(item):   # lo que crea un Repeater cuelga del árbol visual, no del de objetos
    for h in item.childItems():
        yield h
        yield from visuales(h)
filas = [o for o in visuales(raiz.contentItem()) if o.objectName().startswith("parametro_")]
d["parametros"] = len(filas); d["altoFila"] = max((f.property("height") for f in filas), default=0); d["unidad"] = hijo("selectorVistas").property("height")
# el teclado sobre el gráfico: + acerca, 0 vuelve a la vista entera
espacio = hijo("espacioSimulacion"); grafico = hijo("graficoSimulacion")
grafico.forceActiveFocus(); pasar(80)
d["foco"] = bool(grafico.property("activeFocus"))
tecla(Qt.Key.Key_Plus, "+"); pasar(80)
vista = espacio.property("vista"); vista = vista.toVariant() if hasattr(vista, "toVariant") else vista
d["acercado"] = bool(vista)
tecla(Qt.Key.Key_Right); pasar(80)
v2 = espacio.property("vista"); v2 = v2.toVariant() if hasattr(v2, "toVariant") else v2
d["movido"] = bool(vista and v2 and v2["xMin"] > vista["xMin"])
tecla(Qt.Key.Key_0, "0"); pasar(80)
v3 = espacio.property("vista"); v3 = v3.toVariant() if hasattr(v3, "toVariant") else v3
d["entera"] = not v3
# la calculadora: su propia cabecera, sin Correr ni Verificar
i.pedir.emit("vista", {"indice": 7}); pasar(900)
d["calculadora"] = {"titulo": hijo("cabeceraTitulo").property("text"), "acciones": ve("accionesModelo"), "calc": ve("accionesCalculadora"), "validez": ve("validezModelo")}
i.pedir.emit("vista", {"indice": 0}); pasar(200)
d["vuelta"] = ve("accionesModelo")
d["atajos"] = {n: a.accion("ver.vista." + n).property("atajo") for n in aplicacion.ORDEN_VISTAS}
d["conflictos"] = a.conflictos()
d["errores"] = errores
app.cerrar()
print(json.dumps(d, default=str))
"""


@requiere_sistema
def test_la_ventana_modernizada(tmp_path, muestra):
    r = correr_python(VENTANA, entorno_gui(tmp_path, muestra))
    assert r.returncode == 0, r.stderr[-3000:]
    d = json.loads(r.stdout.strip().splitlines()[-1])
    assert d["ok"], r.stderr[-3000:]
    graves = [e for e in d["errores"] if "TypeError" in e or "ReferenceError" in e or "Cannot assign" in e or "is not a type" in e]
    assert not graves, "\n".join(graves)
    # la cabecera del modelo y su tira: equilibrio (x, y), verificaciones y, si la corrida se midió (no vino de la caché), el tiempo
    assert d["tira"] is True and d["cuantos"] in (3, 4)
    assert d["cuantosEstrecha"] == 3 and d["cuantosDeVuelta"] == d["cuantos"] and d["tiraDeVuelta"] is True, d
    assert d["modelo"] == {"titulo": "d01 · Mercado lineal", "acciones": True, "calc": False, "validez": True}
    # la calculadora no es de ningún modelo: cabecera propia, sin Correr, Verificar ni validez
    assert d["calculadora"] == {"titulo": "Calculadora gráfica", "acciones": False, "calc": True, "validez": False}
    assert d["vuelta"] is True
    # los parámetros, compactos: los cuatro de d01 y ninguna fila pasa de lo que ocupan dos renglones ceñidos
    assert d["parametros"] == 4 and 0 < d["altoFila"] <= 2.2 * d["unidad"], (d["altoFila"], d["unidad"])
    # el gráfico se maneja con el teclado
    assert d["foco"] and d["acercado"] and d["movido"] and d["entera"], d
    # Ctrl+1 es la primera vista a la vista
    assert d["atajos"]["recorrido"] == "Ctrl+1" and d["atajos"]["simulacion"] == "Ctrl+2" and d["atajos"]["calculadora"] == "Ctrl+8"
    assert d["conflictos"] in ({}, [])


def test_los_lienzos_se_manejan_con_el_teclado():
    for nombre in ("PlanoXY.qml", "Espacio3D.qml", "EspacioSimulacion.qml"):
        codigo = (QML / "componentes" / nombre).read_text(encoding="utf-8")
        assert "activeFocusOnTab: true" in codigo and "Keys.onPressed" in codigo, nombre
        assert "Kirigami.Theme.focusColor" in codigo, nombre                      # el foco se ve (R13)
    recorrido = (QML / "componentes" / "Recorrido.qml").read_text(encoding="utf-8")
    assert "foco.cursorPosition !== undefined" in recorrido                       # ← → no se le quitan a un campo de texto


def test_nada_se_corta_en_una_ventana_pequena():
    """A 1024 × 640 el grupo «Archivo» de la calculadora se metía bajo el panel derecho y de la tabla asomaba media cabecera."""
    calculadora = (QML / "componentes" / "Calculadora.qml").read_text(encoding="utf-8")
    assert "readonly property bool corta: width < Kirigami.Units.gridUnit * 36" in calculadora
    assert calculadora.count("display: barraPlano.modo") == 7                     # las siete órdenes de «Archivo», solo con icono
    espacio = (QML / "componentes" / "EspacioSimulacion.qml").read_text(encoding="utf-8")
    assert "visible: panelResultados.height >= Kirigami.Units.gridUnit * 5" in espacio   # la tabla, entera o nada

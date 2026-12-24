// Main.qml — Simuladores Studio (reingeniería del 2026-11-02, docs/reingenieria.md; forma propia aprobada el 2026-11-18,
// docs/decisiones.md): el laboratorio, sobre GuiComun.VentanaBase. Arriba, el modelo con su estado de validez, las
// acciones del experimento y las vistas. A la izquierda, el catálogo de modelos por disciplina (F9). En el centro, el
// espacio de simulación: Simulación (o Evolución temporal) con las curvas que se mueven al arrastrar los parámetros y
// el equilibrio marcado, Comparación, Sensibilidad, Ficha, Verificaciones y Laboratorio. A la derecha, los parámetros.
// Al pie, las verificaciones contra la teoría con su fuente (Ctrl+Mayús+T). Abajo, la barra de estado, que recibe
// también las pistas efímeras; los avisos van a las notificaciones de KDE por Mensajes de la base. Sin colores propios:
// Kirigami.Theme. Ninguna llamada al motor ni al disco aquí: todo lo hacen los controladores de Python (studio.*).
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import QtCore
import GuiComun
import "componentes"

VentanaBase {
    id: ventana

    readonly property var espacio: studio.espacio
    readonly property var registro: studio.acciones
    readonly property var modelos: studio.modelos
    readonly property var ops: studio.operaciones
    readonly property var validez: modelos.validez
    property int vista: 0
    property bool mostrarCatalogo: true
    property bool mostrarVerificaciones: true
    readonly property var vistas: [modelos.temporal ? "Evolución temporal" : "Simulación", "Comparación", "Sensibilidad", "Ficha", "Verificaciones", "Laboratorio", "Recorrido", "Calculadora"]
    // la calculadora no es de ningún modelo: sin catálogo, sin parámetros y con su propia cabecera
    readonly property bool enCalculadora: vista === 7

    title: (modelos.hayActual ? modelos.id + " · " + modelos.titulo : "Laboratorio") + " — Simuladores Studio"
    acciones: registro
    tareas: studio.tareas
    consola: studio.consola
    descripcion: descripcionStudio
    autor: "Edison Achalma (@achalmed)"
    claveAjustes: "ventana-3"
    width: 1400
    height: 880

    function accion(nombre) { return registro.accion(nombre) }
    function irAVista(i) { ventana.vista = Math.max(0, Math.min(ventana.vistas.length - 1, i)) }
    // lo efímero («elige primero un modelo»): la pista de Mensajes, 6 s en la barra de estado (gui-comun 4.1)
    function pista(texto) { avisar(texto, "pista") }
    // un aviso de los controladores, a Mensajes: la pista a la barra de estado; lo demás, sin acciones, a Plasma
    function avisar(texto, tipo) { ventana.mensajes.mostrar(texto, tipo || "informacion") }

    Settings {
        id: anchos
        category: "espacio"
        property real anchoCatalogo: 0           // 0 = el de partida; los divisores de los lados lo cambian
        property real anchoParametros: 0
        property alias vista: ventana.vista
        property alias catalogo: ventana.mostrarCatalogo
        property alias verificaciones: ventana.mostrarVerificaciones
    }

    Connections {
        target: studio.interfaz
        function onPedir(nombre, datos) {
            switch (nombre) {
            case "buscar": ventana.mostrarCatalogo = true; catalogo.enfocar(); break
            case "catalogo": ventana.mostrarCatalogo = !ventana.mostrarCatalogo; break
            case "verificaciones": ventana.mostrarVerificaciones = !ventana.mostrarVerificaciones; break
            case "calculadora": irAVista(7); calculadora.item.pestana = datos.pestana || "medir"; calculadora.item.enfocar(); if (datos.importar) calculadora.item.importar(); break
            case "aplicar": dialogoAplicar.abrir(); break
            case "venv": dialogoVenv.open(); break
            case "vista": irAVista(datos.indice); break
            case "salida": irAVista(5); laboratorio.pestana = 2; break
            case "paleta": ventana.paleta.abrir(datos.texto || ""); break
            case "aviso": avisar(datos.texto, datos.tipo); break
            }
        }
    }
    Connections { target: espacio; function onAviso(texto, tipo) { avisar(texto, tipo) } }
    Connections { target: studio.calculadora; function onAviso(texto, tipo) { avisar(texto, tipo) } }
    Connections {
        target: modelos
        function onAviso(texto, tipo) { avisar(texto, tipo) }
        function onActualCambiado() { modelos.fijarColorTexto(Kirigami.Theme.textColor.toString()) }
    }
    Connections {
        target: ops
        function onAviso(texto, tipo) { avisar(texto, tipo) }
        function onTerminada(id, aplicar, codigo) {
            if (id === "correr") irAVista(0)
            else if (id === "verificar") irAVista(4)
            else if (!(aplicar && (id === "datos" || id === "guardar_escenario"))) { irAVista(5); laboratorio.pestana = 0 }
        }
    }
    Component.onCompleted: modelos.fijarColorTexto(Kirigami.Theme.textColor.toString())
    // el cambio de claro a oscuro con la ventana abierta: las fórmulas de la ficha se vuelven a dibujar con el texto nuevo
    Connections { target: Kirigami.Theme; function onTextColorChanged() { modelos.fijarColorTexto(Kirigami.Theme.textColor.toString()) } }

    // ------------------------------------------------------------------ la cabecera: el modelo, su validez y las vistas
    header: QQC2.ToolBar {
        position: QQC2.ToolBar.Header
        contentItem: ColumnLayout {
            spacing: Kirigami.Units.smallSpacing
            RowLayout {
                Layout.fillWidth: true
                spacing: Kirigami.Units.smallSpacing
                BotonAccion { accion: ventana.accion("ver.catalogo"); conTexto: false; flat: true; visible: !ventana.enCalculadora }
                Kirigami.Icon {
                    // simbólico siempre: el matraz a todo color de «applications-science» desentonaba con las acciones
                    source: ventana.enCalculadora ? "office-chart-scatter" : "office-chart-line"
                    isMask: true
                    color: Kirigami.Theme.textColor
                    opacity: modelos.hayActual || ventana.enCalculadora ? 1 : 0.6
                    implicitWidth: Kirigami.Units.iconSizes.medium
                    implicitHeight: implicitWidth
                }
                ColumnLayout {
                    Layout.fillWidth: true
                    spacing: 0
                    Kirigami.Heading {
                        Layout.fillWidth: true
                        objectName: "cabeceraTitulo"
                        level: 3
                        text: ventana.enCalculadora ? "Calculadora gráfica"
                              : modelos.hayActual ? modelos.id + " · " + modelos.titulo : "Laboratorio de simulación"
                        elide: Text.ElideRight
                    }
                    QQC2.Label {
                        Layout.fillWidth: true
                        readonly property int lineasHoja: ventana.enCalculadora ? studio.calculadora.lineas.length : 0
                        text: ventana.enCalculadora ? (lineasHoja === 0 ? "Hoja vacía" : lineasHoja === 1 ? "1 línea en la hoja" : lineasHoja + " líneas en la hoja")
                                                      + " · funciones, ecuaciones, puntos y deslizadores; lo de aquí no es un modelo verificado"
                              : modelos.hayActual ? modelos.textoDisciplina + (modelos.seccion ? " · " + modelos.seccion : "") + (modelos.pregunta ? " · " + modelos.pregunta : "")
                                                : "Elige un modelo del catálogo: su simulación, su ficha y sus verificaciones"
                        color: Kirigami.Theme.disabledTextColor
                        elide: Text.ElideRight
                    }
                }
                // el estado de validez (L8): EtiquetaNivel de la base (sin radios ni colores propios)
                EtiquetaNivel {
                    id: chip
                    objectName: "validezModelo"
                    visible: modelos.hayActual && modelos.cargado && !ventana.enCalculadora
                    nivel: validez.valido === true ? "positivo" : (validez.nivel || "neutro")
                    icono: nivel === "positivo" ? "checkmark" : (nivel === "negativo" ? "data-error" : "data-warning")
                    text: validez.valido === true ? "VÁLIDO · " + modelos.textoEstado.toLowerCase() : (validez.titulo || modelos.textoEstado || "sin corrida")
                    QQC2.ToolTip.text: (validez.texto || "") + (modelos.hayActual ? "\n" + modelos.resumenVerificacion : "")
                    QQC2.ToolTip.visible: zonaChip.hovered
                    HoverHandler { id: zonaChip }
                    Accessible.name: "Validez: " + (validez.titulo || (validez.valido ? "válido" : "")) + ". " + (validez.texto || "")
                }
                Kirigami.Separator { Layout.fillHeight: true; Layout.margins: Kirigami.Units.smallSpacing }
                // las acciones del experimento; en la calculadora no hay modelo que correr ni verificar: van las suyas
                RowLayout {
                    objectName: "accionesModelo"
                    visible: !ventana.enCalculadora
                    spacing: Kirigami.Units.smallSpacing
                    BotonAccion { accion: ventana.accion("modelo.correr") }
                    BotonAccion { accion: ventana.accion("modelo.verificar") }
                    BotonAccion { accion: ventana.accion("ver.figura"); conTexto: false }
                    BotonAccion { accion: ventana.accion("archivo.abrir"); conTexto: false }
                }
                RowLayout {
                    objectName: "accionesCalculadora"
                    visible: ventana.enCalculadora
                    spacing: Kirigami.Units.smallSpacing
                    BotonAccion { accion: ventana.accion("calc.ordenes"); text: "Órdenes"; Accessible.name: "Órdenes de la calculadora" }
                    BotonAccion { accion: ventana.accion("calc.geogebra"); conTexto: false }
                }
                BotonAccion { accion: ventana.accion("ventana.paleta"); conTexto: false }
            }
            // las vistas: un selector segmentado (gui-comun 4.2) en vez de pestañas de Kvantum con la elegida en gris;
            // los iconos, todos simbólicos; los fallos de las verificaciones, como contador de su opción
            SelectorSegmentado {
                id: pestanas
                objectName: "selectorVistas"
                titulo: "Vistas"
                // el orden, el icono y el atajo de cada vista salen de una sola lista (aplicacion.VISTAS y ORDEN_VISTAS):
                // Ctrl+1 es la primera a la vista. La clave es el índice interno, el del StackLayout de abajo
                opciones: studio.interfaz.vistas.map(v => ({
                    clave: String(v.indice), texto: ventana.vistas[v.indice], icono: v.icono, atajo: v.atajo,
                    contador: v.indice === 4 && modelos.nFallos > 0 ? modelos.nFallos : "",
                    color: v.indice === 4 && modelos.nFallos > 0 ? Kirigami.Theme.negativeTextColor : "transparent",
                    descripcion: v.indice === 4 && modelos.nFallos > 0 ? "Verificaciones: " + modelos.nFallos + " con fallos" : ""
                }))
                actual: String(ventana.vista)
                onElegida: clave => ventana.irAVista(Number(clave))
            }
        }
    }

    // ------------------------------------------------------------------ el laboratorio: catálogo · curvas · parámetros / verificaciones
    // los dos lados se ensanchan arrastrando su divisor, y el ancho se recuerda
    QQC2.SplitView {
        id: divisorCatalogo
        objectName: "divisorCatalogo"
        anchors.fill: parent
        orientation: Qt.Horizontal
        onResizingChanged: if (!resizing) anchos.anchoCatalogo = catalogo.width
        CatalogoModelos {
            id: catalogo
            visible: ventana.mostrarCatalogo && !ventana.enCalculadora
            QQC2.SplitView.preferredWidth: anchos.anchoCatalogo || Kirigami.Units.gridUnit * 17
            QQC2.SplitView.minimumWidth: Kirigami.Units.gridUnit * 12
            QQC2.SplitView.maximumWidth: ventana.width * 0.45
        }
        QQC2.SplitView {
            QQC2.SplitView.fillWidth: true
            QQC2.SplitView.minimumWidth: Kirigami.Units.gridUnit * 24
            orientation: Qt.Vertical
            QQC2.SplitView {
                id: divisorParametros
                objectName: "divisorParametros"
                QQC2.SplitView.fillHeight: true
                QQC2.SplitView.minimumHeight: Kirigami.Units.gridUnit * 16
                orientation: Qt.Horizontal
                onResizingChanged: if (!resizing) anchos.anchoParametros = parametros.width
                Item {
                    QQC2.SplitView.fillWidth: true
                    QQC2.SplitView.minimumWidth: Kirigami.Units.gridUnit * 14
                    StackLayout {
                        anchors.fill: parent
                        visible: modelos.hayActual || ventana.vista === 5 || ventana.vista === 7
                        currentIndex: ventana.vista
                        EspacioSimulacion { onVerVerificaciones: ventana.irAVista(4) }
                        Comparacion {}
                        Sensibilidad {}
                        Ficha {}
                        Verificaciones {}
                        Laboratorio { id: laboratorio }
                        Recorrido { onExplorar: ventana.irAVista(0) }
                        Loader {          // se crea al abrirla: trae SymPy, que tarda en cargar
                            id: calculadora
                            active: ventana.vista === 7 || status === Loader.Ready
                            sourceComponent: Component { Calculadora {} }
                        }
                    }
                    Kirigami.PlaceholderMessage {
                        anchors.centerIn: parent
                        width: parent.width - Kirigami.Units.gridUnit * 6
                        visible: !modelos.hayActual && ventana.vista !== 5 && ventana.vista !== 7
                        icon.name: "office-chart-line"
                        text: "Elige un modelo del catálogo"
                        explanation: modelos.resumen + "\n\nSus curvas se mueven al arrastrar los parámetros; un resultado solo se da por válido si sus verificaciones contra la teoría pasan."
                    }
                }
                PanelParametros {
                    id: parametros
                    visible: modelos.cargado && ventana.vista <= 2
                    QQC2.SplitView.preferredWidth: anchos.anchoParametros || Kirigami.Units.gridUnit * 18
                    QQC2.SplitView.minimumWidth: Kirigami.Units.gridUnit * 13
                    QQC2.SplitView.maximumWidth: ventana.width * 0.45
                }
            }
            // al pie, las verificaciones contra la teoría con su fuente (en las vistas del experimento)
            BandaVerificaciones {
                id: pie
                objectName: "bandaVerificaciones"
                visible: ventana.mostrarVerificaciones && modelos.cargado && ventana.vista <= 2
                // en una ventana baja se recoge a su línea de resumen: el gráfico manda (el divisor la vuelve a abrir)
                QQC2.SplitView.preferredHeight: Kirigami.Units.gridUnit * (ventana.height < Kirigami.Units.gridUnit * 40 ? 2.4 : 7)
                QQC2.SplitView.minimumHeight: Kirigami.Units.gridUnit * 2.4
                onVerDetalle: irAVista(4)
            }
        }
    }

    footer: BarraEstado {
        resumen: espacio.resumen
        contexto: espacio.contexto                // la pista de Mensajes lo tapa mientras dura
        tareas: studio.tareas
        onProgresoPulsado: { irAVista(5); laboratorio.pestana = 2 }
    }

    // ------------------------------------------------------------------ diálogos
    Kirigami.PromptDialog {
        id: dialogoAplicar
        title: "Aplicar: " + ops.titulo + (modelos.hayActual && ops.sobreModelo ? " · " + modelos.id : "")
        subtitle: ops.textoConfirmacion
        standardButtons: Kirigami.Dialog.Cancel
        showCloseButton: false     // los botones ya están al pie (la × de la cabecera es roja en algunos temas de iconos)
        customFooterActions: [Kirigami.Action { text: "Aplicar"; icon.name: "dialog-ok-apply"; enabled: ops.puedeAplicar; onTriggered: { ops.aplicar(); dialogoAplicar.close() } }]
        function abrir() {
            if (!ops.puedeAplicar) { ventana.pista(ops.motivoNoAplicar); irAVista(5); laboratorio.pestana = 0; return }
            open()
        }
    }
    Kirigami.PromptDialog {
        id: dialogoVenv
        title: "El entorno del studio"
        subtitle: (studio.ajustes.hayVenv ? "Las CLI del laboratorio, la figura académica y las fórmulas corren con " + studio.ajustes.interprete + " (el .venv del repo: matplotlib)."
                                           : "No existe el .venv del repo: sin matplotlib no hay figura académica, fórmulas dibujadas, reportes ni CLI del laboratorio (correr y verificar un modelo sí funcionan).")
                  + "\n\nPara crearlo (sin sudo ni apt):\n" + studio.ajustes.ordenVenv
        standardButtons: Kirigami.Dialog.Close
        showCloseButton: false     // los botones ya están al pie (la × de la cabecera es roja en algunos temas de iconos)
        // «Cerrar» sin el círculo rojo de «dialog-close» (Colloid, Papirus): solo su texto
        Component.onCompleted: { const c = standardButton(Kirigami.Dialog.Close); if (c) c.icon.name = "" }
        customFooterActions: [Kirigami.Action { text: "Copiar la orden"; icon.name: "edit-copy"; onTriggered: { espacio.copiar(studio.ajustes.ordenVenv); dialogoVenv.close() } }]
    }
    dialogoAjustes: DialogoAjustesStudio {}
}

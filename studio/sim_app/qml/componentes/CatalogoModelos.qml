// CatalogoModelos — la entrada del laboratorio (reingeniería L1): los modelos por disciplina, buscables (Ctrl+F) y
// filtrables por disciplina y estado de verificación; se agrupan y ordenan a elección. El número («9.4») es el
// lugar en el temario; el código (u34), la identidad del modelo, va en la segunda línea. Cada modelo dice su estado
// con un icono; el actual queda resaltado. Elegir uno lo abre en el espacio de simulación.
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import GuiComun

QQC2.Control {
    id: raiz
    readonly property var m: studio.modelos
    readonly property var e: studio.espacio
    function enfocar() { campo.forceActiveFocus(); campo.selectAll() }

    padding: 0
    Kirigami.Theme.colorSet: Kirigami.Theme.View
    Kirigami.Theme.inherit: false
    background: Rectangle { color: Kirigami.Theme.backgroundColor }
    Accessible.name: "Catálogo de modelos"

    contentItem: ColumnLayout {
        spacing: 0
        ColumnLayout {
            Layout.fillWidth: true
            Layout.margins: Kirigami.Units.smallSpacing
            spacing: Kirigami.Units.smallSpacing
            RowLayout {
                Layout.fillWidth: true
                spacing: Kirigami.Units.smallSpacing
                Kirigami.SearchField {
                    id: campo
                    Layout.fillWidth: true
                    placeholderText: "Buscar (Ctrl+F)"
                    onTextChanged: raiz.m.buscar(text)
                    Keys.onEscapePressed: text = ""
                    Keys.onDownPressed: lista.forceActiveFocus()
                    Accessible.name: "Buscar un modelo"
                }
                // agrupar y ordenar: dos elecciones que se tocan poco, en un menú y no en dos listas siempre a la vista
                QQC2.ToolButton {
                    id: botonOrden
                    objectName: "ordenCatalogo"
                    icon.name: "view-sort"
                    display: QQC2.AbstractButton.IconOnly
                    text: "Agrupar y ordenar"
                    checked: menuOrden.visible
                    onClicked: menuOrden.visible ? menuOrden.close() : menuOrden.popup(botonOrden, 0, botonOrden.height)
                    QQC2.ToolTip.text: text
                    QQC2.ToolTip.visible: hovered && !menuOrden.visible
                    QQC2.ToolTip.delay: Kirigami.Units.toolTipDelay
                    Accessible.name: text
                    QQC2.Menu {
                        id: menuOrden
                        QQC2.MenuItem { text: "Agrupar"; enabled: false }
                        Repeater {
                            model: raiz.e.agrupaciones
                            delegate: QQC2.MenuItem {
                                required property var modelData
                                text: modelData.texto
                                checkable: true
                                autoExclusive: true
                                checked: raiz.e.agrupar === modelData.clave
                                onTriggered: raiz.e.fijarAgrupar(modelData.clave)
                            }
                        }
                        QQC2.MenuSeparator {}
                        QQC2.MenuItem { text: "Ordenar"; enabled: false }
                        Repeater {
                            model: raiz.e.ordenes
                            delegate: QQC2.MenuItem {
                                required property var modelData
                                text: modelData.texto
                                checkable: true
                                autoExclusive: true
                                checked: raiz.e.orden === modelData.clave
                                onTriggered: raiz.e.fijarOrden(modelData.clave)
                            }
                        }
                    }
                }
            }
            // las disciplinas: un selector segmentado (gui-comun 4.2), «Todas» primero; el acento sale del tema
            QQC2.ComboBox {
                // con cinco disciplinas el selector segmentado se salía del panel: una lista
                id: listaDisciplinas
                Layout.fillWidth: true
                visible: raiz.m.disciplinas.length > 3
                readonly property var claves: [""].concat(raiz.m.disciplinas.map(d => d.nombre))
                model: ["Todas las disciplinas"].concat(raiz.m.disciplinas.map(d => d.texto))
                currentIndex: Math.max(0, claves.indexOf(raiz.e.disciplina))
                onActivated: i => raiz.e.fijarDisciplina(claves[i])
                Accessible.name: "Disciplina"
            }
            SelectorSegmentado {
                id: disciplinas
                visible: !listaDisciplinas.visible
                Layout.maximumWidth: parent.width
                titulo: "Disciplina"
                compacto: raiz.m.disciplinas.length > 2
                opciones: [{ clave: "", texto: "Todas", descripcion: "Los modelos de todas las disciplinas" }].concat(
                              raiz.m.disciplinas.map(d => ({ clave: d.nombre, texto: d.texto, descripcion: "Solo " + d.texto })))
                actual: raiz.e.disciplina
                onElegida: clave => raiz.e.fijarDisciplina(clave)
            }
            QQC2.ComboBox {
                id: estados
                Layout.fillWidth: true
                readonly property var claves: ["", "verificado", "diferencias", "sin_verificar"]
                model: ["Todos los estados (" + raiz.m.totalDisciplina + ")",
                        "Verificados (" + (raiz.m.contadoresDisciplina.verificado || 0) + ")",
                        "Con diferencias (" + (raiz.m.contadoresDisciplina.diferencias || 0) + ")",
                        "Sin verificar (" + (raiz.m.contadoresDisciplina.sin_verificar || 0) + ")"]
                currentIndex: Math.max(0, claves.indexOf(raiz.e.estado))
                onActivated: index => raiz.e.fijarEstado(claves[index])
                Accessible.name: "Estado de verificación"
            }
        }
        Kirigami.Separator { Layout.fillWidth: true }
        QQC2.ScrollView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            ListView {
                id: lista
                clip: true
                model: raiz.m.catalogo
                keyNavigationEnabled: true
                activeFocusOnTab: true
                currentIndex: -1
                section.property: raiz.e.agrupar === "nada" ? "" : "grupo"
                section.criteria: ViewSection.FullString
                section.delegate: Kirigami.Heading {          // el de Kirigami corta los nombres largos: este los parte
                    required property string section
                    width: ListView.view.width
                    level: 5
                    type: Kirigami.Heading.Primary
                    opacity: 0.7
                    text: section
                    wrapMode: Text.WordWrap
                    leftPadding: Kirigami.Units.largeSpacing
                    rightPadding: Kirigami.Units.largeSpacing
                    topPadding: Kirigami.Units.largeSpacing + Kirigami.Units.smallSpacing
                    bottomPadding: Kirigami.Units.smallSpacing
                }
                delegate: QQC2.ItemDelegate {
                    id: fila
                    required property int index
                    required property var model
                    readonly property string ref: model.ref
                    readonly property string clave: model.clave
                    readonly property bool actual: ref === raiz.m.ref
                    width: ListView.view.width
                    leftPadding: Kirigami.Units.largeSpacing
                    // la elegida teñida con su marca (FondoSeleccion de la base), no el bloque lleno del acento: en Lliphi Oscuro el
                    // acento es el rojo de los errores y el modelo elegido parecía uno con fallos
                    background: FondoSeleccion { elegida: fila.actual; sobre: fila.hovered; pulsada: fila.pressed; foco: fila.visualFocus }
                    onClicked: { lista.currentIndex = index; raiz.m.irA(ref) }
                    Keys.onReturnPressed: raiz.m.irA(ref)
                    Accessible.name: model.numero + " " + model.titulo + " (" + model.id + ")" + ", " + model.estado + (actual ? ", elegido" : "")
                    contentItem: RowLayout {
                        spacing: Kirigami.Units.smallSpacing + Kirigami.Units.smallSpacing / 2
                        // el estado: una palomita verde, un aspa roja o, sin verificar, un círculo hueco neutro (no la «i»
                        // del tema, que en oscuro sale del color del acento y se confunde con un error)
                        Item {
                            Layout.alignment: Qt.AlignTop
                            Layout.topMargin: Kirigami.Units.smallSpacing / 2
                            implicitWidth: Kirigami.Units.iconSizes.small
                            implicitHeight: implicitWidth
                            Kirigami.Icon {
                                anchors.fill: parent
                                visible: fila.clave !== "sin_verificar"
                                source: fila.clave === "verificado" ? "checkmark" : "data-error"
                                color: fila.clave === "verificado" ? Kirigami.Theme.positiveTextColor : Kirigami.Theme.negativeTextColor
                            }
                            QQC2.Label {
                                visible: fila.clave === "sin_verificar"
                                anchors.centerIn: parent
                                text: "○"
                                color: Kirigami.Theme.disabledTextColor
                                Accessible.ignored: true
                            }
                        }
                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 0
                            QQC2.Label {
                                Layout.fillWidth: true
                                text: "<b>" + fila.model.numero + "</b> · " + fila.model.titulo
                                textFormat: Text.StyledText
                                wrapMode: Text.WordWrap          // el título entero, en las líneas que haga falta
                            }
                            QQC2.Label {
                                Layout.fillWidth: true
                                text: fila.model.id + " · " + (fila.model.seccion && raiz.e.agrupar !== "seccion" ? fila.model.seccion + " · " : "") + fila.model.estado
                                font: Kirigami.Theme.smallFont
                                wrapMode: Text.WordWrap
                                color: Kirigami.Theme.disabledTextColor
                            }
                        }
                    }
                }
                Kirigami.PlaceholderMessage {
                    anchors.centerIn: parent
                    width: parent.width - Kirigami.Units.gridUnit * 2
                    visible: lista.count === 0
                    icon.name: "office-chart-line"
                    text: raiz.m.total === 0 ? "Falta catalogo.json" : "Sin resultados"
                    explanation: raiz.m.total === 0 ? "main.py catalogo --aplicar" : ""
                }
            }
        }
        // la cuenta solo cuando un filtro esconde algo: el total ya está en la barra de estado
        Kirigami.Separator { Layout.fillWidth: true; visible: cuenta.visible }
        QQC2.Label {
            id: cuenta
            Layout.fillWidth: true
            Layout.margins: Kirigami.Units.smallSpacing
            visible: raiz.m.visibles !== raiz.m.total
            text: raiz.m.visibles + " de " + raiz.m.total
            font: Kirigami.Theme.smallFont
            color: Kirigami.Theme.disabledTextColor
        }
    }
}

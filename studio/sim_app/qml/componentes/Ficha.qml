// Ficha — la ficha pedagógica del modelo actual en bloques (servicios/fichas.py, `bloques`): la pregunta, el fundamento, cada
// ecuación en su tarjeta con su origen, la derivación numerada, las variables y los parámetros en tabla, los supuestos y
// los límites, la lectura de cada escenario y las obras. Una columna de lectura; colores del tema. Divulgación progresiva
// (2026-12-24): se abre con la pregunta, el fundamento y las ecuaciones; lo demás va plegado bajo su título y se despliega
// con un clic, Intro o Espacio. Nada se quita: el texto largo es contenido del modelo.
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import GuiComun.Diseno

QQC2.Control {
    id: raiz
    objectName: "fichaModelo"
    readonly property var m: studio.modelos
    readonly property var bloques: visible ? m.fichaBloques : []
    padding: 0
    Kirigami.Theme.colorSet: Kirigami.Theme.View
    Kirigami.Theme.inherit: false
    background: Rectangle { color: Kirigami.Theme.backgroundColor }
    Accessible.name: "Ficha de " + (m.id || "ningún modelo")
    onBloquesChanged: rollo.QQC2.ScrollBar.vertical.position = 0
    // lo que el lector abrió o plegó, por título: vale para el modelo siguiente (quien abre «Derivación» la quiere ver)
    property var elegido: ({})
    readonly property var plegables: bloques.filter(b => b.titulo !== "")
    readonly property bool todoAbierto: plegables.length > 0 && plegables.every(b => raiz.estaAbierto(b))
    function estaAbierto(b) { return b.titulo === "" || (elegido[b.titulo] !== undefined ? elegido[b.titulo] : b.abierto === true) }
    function fijar(titulo, abierto) { const e = Object.assign({}, elegido); e[titulo] = abierto; elegido = e }
    function fijarTodos(abierto) { const e = {}; plegables.forEach(b => e[b.titulo] = abierto); elegido = e }

    component Titulo: QQC2.AbstractButton {
        id: rotulo
        property string texto: ""
        property bool abierto: true
        property int cuenta: 0
        visible: texto !== ""
        text: texto
        activeFocusOnTab: true
        Accessible.role: Accessible.Button
        Accessible.name: texto + (abierto ? ", desplegado" : ", plegado")
        Accessible.onPressAction: clicked()
        Keys.onReturnPressed: clicked()
        Keys.onEnterPressed: clicked()
        padding: Kirigami.Units.smallSpacing
        background: Rectangle {
            color: rotulo.hovered ? Diseno.capa(0.06) : "transparent"
            border.width: rotulo.visualFocus ? Diseno.trazoGrueso : 0
            border.color: Kirigami.Theme.focusColor
        }
        contentItem: RowLayout {
            spacing: Kirigami.Units.smallSpacing
            Kirigami.Icon {
                source: rotulo.abierto ? "arrow-down" : "arrow-right"
                implicitWidth: Kirigami.Units.iconSizes.small
                implicitHeight: implicitWidth
                Accessible.ignored: true
            }
            Kirigami.Heading { Layout.fillWidth: true; level: 3; text: rotulo.texto; elide: Text.ElideRight }
            QQC2.Label { text: rotulo.cuenta; visible: rotulo.cuenta > 1 && !rotulo.abierto; color: Kirigami.Theme.disabledTextColor; Accessible.ignored: true }
        }
    }
    component Parrafo: QQC2.Label {
        Layout.fillWidth: true
        wrapMode: Text.WordWrap
        textFormat: Text.MarkdownText
        lineHeight: 1.2
        onLinkActivated: enlace => Qt.openUrlExternally(enlace)
    }
    component Vinetas: ColumnLayout {
        id: vinetas
        property var filas: []
        spacing: Kirigami.Units.smallSpacing
        Repeater {
            model: vinetas.filas
            delegate: RowLayout {
                id: vineta
                required property string modelData
                Layout.fillWidth: true
                spacing: Kirigami.Units.largeSpacing
                QQC2.Label { text: "•"; color: Kirigami.Theme.highlightColor; Layout.alignment: Qt.AlignTop; Accessible.ignored: true }
                Parrafo { text: vineta.modelData }
            }
        }
    }

    contentItem: QQC2.ScrollView {
        id: rollo
        contentWidth: availableWidth
        QQC2.ScrollBar.horizontal.policy: QQC2.ScrollBar.AlwaysOff
        Item {
            width: rollo.availableWidth
            implicitHeight: columna.implicitHeight + Kirigami.Units.gridUnit * 4
            ColumnLayout {
                id: columna
                anchors.horizontalCenter: parent.horizontalCenter
                y: Kirigami.Units.gridUnit * 1.5
                width: Math.min(parent.width - Kirigami.Units.gridUnit * 3, Kirigami.Units.gridUnit * 52)
                spacing: Kirigami.Units.largeSpacing
                Repeater {
                    model: raiz.bloques
                    delegate: ColumnLayout {
                        id: bloque
                        required property var modelData
                        readonly property bool abierto: raiz.estaAbierto(modelData)
                        objectName: "bloqueFicha"
                        Layout.fillWidth: true
                        Layout.bottomMargin: abierto ? Kirigami.Units.gridUnit : 0
                        spacing: Kirigami.Units.largeSpacing
                        Titulo {
                            Layout.fillWidth: true
                            texto: bloque.modelData.titulo || ""
                            abierto: bloque.abierto
                            cuenta: bloque.modelData.cuenta || 0
                            onClicked: raiz.fijar(bloque.modelData.titulo, !bloque.abierto)
                        }
                        Loader {
                            Layout.fillWidth: true
                            Layout.leftMargin: bloque.modelData.titulo ? Kirigami.Units.gridUnit : 0
                            active: bloque.abierto          // lo plegado ni se construye: la ficha abre antes
                            visible: bloque.abierto
                            readonly property var b: bloque.modelData
                            sourceComponent: ({ cabecera: cCabecera, texto: cTexto, ecuaciones: cEcuaciones, pasos: cPasos, tabla: cTabla,
                                                lista: cLista, dos: cDos, escenarios: cEscenarios })[bloque.modelData.tipo] || null
                        }
                    }
                }
            }
        }
    }

    Component {
        id: cCabecera
        ColumnLayout {
            spacing: Kirigami.Units.largeSpacing
            Kirigami.Heading { Layout.fillWidth: true; level: 1; text: b.nombre; wrapMode: Text.WordWrap }
            RowLayout {
                Layout.fillWidth: true
                QQC2.Label { Layout.fillWidth: true; text: b.datos; wrapMode: Text.WordWrap; color: Kirigami.Theme.disabledTextColor }
                QQC2.ToolButton {
                    objectName: "fichaTodo"
                    visible: raiz.plegables.length > 0
                    text: raiz.todoAbierto ? "Plegar todo" : "Desplegar todo"
                    icon.name: raiz.todoAbierto ? "collapse-all" : "expand-all"
                    onClicked: raiz.fijarTodos(!raiz.todoAbierto)
                }
            }
            Tarjeta {
                visible: b.pregunta !== ""
                acento: true
                rotulo: "La pregunta"
                Kirigami.Heading { Layout.fillWidth: true; level: 3; text: b.pregunta; wrapMode: Text.WordWrap; font.italic: true }
            }
        }
    }
    Component {
        id: cTexto
        ColumnLayout {
            id: textos
            readonly property var parrafos: b.parrafos
            spacing: Kirigami.Units.largeSpacing
            Repeater { model: textos.parrafos; delegate: Parrafo { required property string modelData; text: modelData } }
        }
    }
    Component {
        id: cEcuaciones
        ColumnLayout {
            id: lasEcuaciones
            readonly property var filas: b.filas
            spacing: Kirigami.Units.largeSpacing
            Repeater { model: lasEcuaciones.filas; delegate: EcuacionTarjeta { required property var modelData; ecuacion: modelData } }
        }
    }
    Component {
        id: cPasos
        Tarjeta {
            id: losPasos
            readonly property var filas: b.filas
            Repeater {
                model: losPasos.filas
                delegate: RowLayout {
                    id: paso
                    required property var modelData
                    required property int index
                    Layout.fillWidth: true
                    Layout.topMargin: index ? Kirigami.Units.smallSpacing : 0
                    spacing: Kirigami.Units.gridUnit
                    QQC2.Label { text: paso.index + 1; font.weight: Font.DemiBold; color: Kirigami.Theme.disabledTextColor; Layout.preferredWidth: Kirigami.Units.gridUnit * 1.5; horizontalAlignment: Text.AlignRight }
                    FormulaDibujada { imagen: paso.modelData.imagen; texto: paso.modelData.texto; tope: columna.width - Kirigami.Units.gridUnit * 6 }
                    Item { Layout.fillWidth: true }
                }
            }
        }
    }
    Component {
        id: cTabla
        Tarjeta {
            id: laTabla
            readonly property var columnas: b.columnas
            readonly property var celdas: [].concat.apply([], b.filas)
            aire: Kirigami.Units.largeSpacing * 1.5
            GridLayout {
                id: rejilla
                Layout.fillWidth: true
                columns: laTabla.columnas.length
                columnSpacing: Kirigami.Units.gridUnit
                rowSpacing: Kirigami.Units.smallSpacing * 2
                Repeater {
                    model: laTabla.columnas
                    delegate: QQC2.Label { required property string modelData; text: modelData; font.weight: Font.DemiBold; color: Kirigami.Theme.disabledTextColor }
                }
                Kirigami.Separator { Layout.columnSpan: rejilla.columns; Layout.fillWidth: true }
                Repeater {
                    model: laTabla.celdas
                    delegate: Loader {
                        id: celda
                        required property var modelData
                        required property int index
                        readonly property int lugar: index % rejilla.columns
                        readonly property bool ultima: lugar === rejilla.columns - 1
                        Layout.fillWidth: ultima
                        Layout.maximumWidth: ultima ? Number.POSITIVE_INFINITY : columna.width * 0.3
                        Layout.alignment: Qt.AlignTop
                        sourceComponent: modelData.imagen !== undefined && modelData.imagen !== "" ? celdaFormula : celdaTexto
                        Component { id: celdaFormula; FormulaDibujada { imagen: celda.modelData.imagen; texto: celda.modelData.texto } }
                        Component { id: celdaTexto; QQC2.Label { text: celda.modelData.texto; wrapMode: Text.WordWrap; font.weight: celda.modelData.fuerte ? Font.DemiBold : Font.Normal } }
                    }
                }
            }
        }
    }
    Component { id: cLista; Tarjeta { id: laLista; readonly property var filas: b.filas; Vinetas { Layout.fillWidth: true; filas: laLista.filas } } }
    Component {
        id: cDos          // dos listas lado a lado (supuestos y límites); en un panel angosto, una debajo de otra
        GridLayout {
            id: lasDos
            readonly property var listas: b.listas
            columns: columna.width > Kirigami.Units.gridUnit * 36 ? 2 : 1
            columnSpacing: Kirigami.Units.largeSpacing
            rowSpacing: Kirigami.Units.largeSpacing
            Repeater {
                model: lasDos.listas
                delegate: Tarjeta {
                    id: media
                    required property var modelData
                    Layout.fillHeight: true
                    Layout.preferredWidth: 1
                    Layout.alignment: Qt.AlignTop
                    rotulo: modelData.titulo
                    Vinetas { Layout.fillWidth: true; filas: media.modelData.filas }
                    Item { Layout.fillHeight: true }
                }
            }
        }
    }
    Component {
        id: cEscenarios
        ColumnLayout {
            id: losEscenarios
            readonly property var filas: b.filas
            spacing: Kirigami.Units.largeSpacing
            Repeater {
                model: losEscenarios.filas
                delegate: Tarjeta {
                    id: esc
                    required property var modelData
                    Kirigami.Heading { Layout.fillWidth: true; level: 4; type: Kirigami.Heading.Primary; text: esc.modelData.titulo; wrapMode: Text.WordWrap }
                    Parrafo { text: esc.modelData.lectura; visible: text !== "" }
                    QQC2.Label { Layout.fillWidth: true; visible: text !== ""; text: esc.modelData.cadena; wrapMode: Text.WordWrap; color: Kirigami.Theme.disabledTextColor }
                    QQC2.Label { Layout.fillWidth: true; visible: text !== ""; text: esc.modelData.origen; wrapMode: Text.WordWrap; font: Kirigami.Theme.smallFont; color: Kirigami.Theme.disabledTextColor }
                }
            }
        }
    }

    Kirigami.PlaceholderMessage {
        anchors.centerIn: parent
        width: parent.width - Kirigami.Units.gridUnit * 4
        visible: raiz.visible && raiz.bloques.length === 0
        icon.name: raiz.m.hayActual && !raiz.m.cargado ? "data-error" : "text-x-generic"
        text: !raiz.m.hayActual ? "Ningún modelo" : (raiz.m.cargado ? "Este modelo no trae ficha" : "No se pudo importar el modelo: " + raiz.m.motivoNoCargado)
    }
}

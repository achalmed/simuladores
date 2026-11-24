// Recorrido — el modelo paso a paso (docs/decisiones.md, 2026-11-23): la pregunta, los supuestos, cada ecuación, la
// derivación, las curvas una a una y, por escenario, predecir (↑ = ↓) antes de ver, observar y explicar. Los ejes no
// cambian dentro de un paso: lo que se mueve es lo que el modelo mueve. Sin colores propios (Kirigami.Theme).
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import GuiComun

ColumnLayout {
    id: raiz
    readonly property var r: studio.recorrido
    readonly property var p: r.paso
    readonly property bool conGrafico: ["curva", "equilibrio", "experimento", "lectura"].indexOf(p.tipo || "") >= 0
    readonly property bool experimento: p.tipo === "experimento"
    signal explorar()
    spacing: 0

    // el teclado: ← → (o Re Pág y Av Pág) cambian de paso; Inicio y Fin, al primero y al último. Al escribir, no
    readonly property var foco: raiz.Window.activeFocusItem
    readonly property bool teclas: raiz.visible && raiz.r.total > 0 && !(foco && (foco.cursorPosition !== undefined || foco.highlightedIndex !== undefined))
    Shortcut { sequences: ["Right", "PgDown"]; enabled: raiz.teclas; onActivated: raiz.r.siguiente() }
    Shortcut { sequences: ["Left", "PgUp"]; enabled: raiz.teclas; onActivated: raiz.r.anterior() }
    Shortcut { sequence: "Home"; enabled: raiz.teclas; onActivated: raiz.r.ir(0) }
    Shortcut { sequence: "End"; enabled: raiz.teclas; onActivated: raiz.r.ir(raiz.r.total - 1) }

    onVisibleChanged: if (visible) r.entrar()
    Connections { target: raiz.r; function onModeloCambiado() { if (raiz.visible) raiz.r.entrar() } }

    // ---- dónde estoy: la fase y los pasos
    ColumnLayout {
        Layout.fillWidth: true
        Layout.margins: Kirigami.Units.largeSpacing
        spacing: Kirigami.Units.smallSpacing
        RowLayout {
            Layout.fillWidth: true
            Kirigami.Heading { level: 3; type: Kirigami.Heading.Type.Primary; text: raiz.p.titulo || "Recorrido"; Layout.fillWidth: true; wrapMode: Text.WordWrap; maximumLineCount: 2; elide: Text.ElideRight }
            QQC2.Label { text: raiz.r.total > 0 ? (raiz.p.fase || "") + " · " + (raiz.r.indice + 1) + " de " + raiz.r.total : ""; color: Kirigami.Theme.disabledTextColor }
        }
        QQC2.ProgressBar { Layout.fillWidth: true; from: 0; to: Math.max(1, raiz.r.total - 1); value: raiz.r.indice; Accessible.name: "Avance del recorrido" }
    }
    Kirigami.Separator { Layout.fillWidth: true }

    GridLayout {
        id: cuerpo
        readonly property bool dos: raiz.conGrafico && raiz.width > Kirigami.Units.gridUnit * 44
        Layout.fillWidth: true
        Layout.fillHeight: true
        columns: dos ? 2 : 1
        columnSpacing: 0
        rowSpacing: 0

        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.preferredWidth: cuerpo.dos ? raiz.width * 0.6 : raiz.width
            Layout.minimumHeight: Kirigami.Units.gridUnit * 12
            visible: raiz.conGrafico
            GraficoModelo {
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.margins: Kirigami.Units.smallSpacing
                datos: Object.assign({}, raiz.r.grafico, { anotacion: "" })
                base: raiz.experimento && raiz.r.observado && raiz.r.graficoBase.limites ? raiz.r.graficoBase : null
                limites: raiz.r.limites
                mensajeVacio: "Sin gráfico en este paso"
                nombreAccesible: "Gráfico del paso " + (raiz.p.titulo || "")
            }
            NotaGrafico { datos: raiz.r.grafico; Layout.bottomMargin: Kirigami.Units.smallSpacing }
        }
        QQC2.ScrollView {
            id: rollo
            Layout.fillWidth: !cuerpo.dos
            Layout.fillHeight: true
            Layout.preferredWidth: cuerpo.dos ? raiz.width * 0.4 - Kirigami.Units.largeSpacing : raiz.width
            Layout.maximumWidth: cuerpo.dos ? raiz.width * 0.4 : raiz.width
            contentWidth: availableWidth
            Item {
              width: rollo.availableWidth
              implicitHeight: pagina.implicitHeight + Kirigami.Units.gridUnit * 2
              ColumnLayout {
                id: pagina
                anchors.horizontalCenter: parent.horizontalCenter
                y: raiz.conGrafico ? 0 : Kirigami.Units.gridUnit
                width: raiz.conGrafico ? parent.width : Math.min(parent.width - Kirigami.Units.gridUnit * 2, Kirigami.Units.gridUnit * 52)
                spacing: Kirigami.Units.largeSpacing
                // la pregunta
                Tarjeta {
                    visible: raiz.p.tipo === "pregunta" && (raiz.r.contexto.pregunta || "") !== ""
                    acento: true
                    aire: Kirigami.Units.gridUnit * 1.5
                    Kirigami.Heading { Layout.fillWidth: true; level: 1; text: raiz.r.contexto.pregunta || ""; wrapMode: Text.WordWrap }
                    QQC2.Label { Layout.fillWidth: true; text: raiz.r.contexto.contexto || ""; visible: text !== ""; wrapMode: Text.WordWrap; lineHeight: 1.2 }
                    QQC2.Label { Layout.fillWidth: true; text: raiz.r.contexto.autores || ""; visible: text !== ""; wrapMode: Text.WordWrap; color: Kirigami.Theme.disabledTextColor; font.italic: true }
                }
                // los supuestos y las variables
                GridLayout {
                    Layout.fillWidth: true
                    visible: raiz.p.tipo === "supuestos"
                    columns: pagina.width > Kirigami.Units.gridUnit * 36 ? 2 : 1
                    columnSpacing: Kirigami.Units.largeSpacing
                    rowSpacing: Kirigami.Units.largeSpacing
                    Tarjeta {
                        visible: (raiz.r.contexto.supuestos || []).length > 0
                        Layout.preferredWidth: 1
                        Layout.fillHeight: true
                        acento: true
                        rotulo: "Supone"
                        Repeater {
                            model: raiz.r.contexto.supuestos || []
                            delegate: RowLayout {
                                required property string modelData
                                Layout.fillWidth: true
                                spacing: Kirigami.Units.largeSpacing
                                QQC2.Label { text: "•"; color: Kirigami.Theme.highlightColor; Layout.alignment: Qt.AlignTop }
                                QQC2.Label { Layout.fillWidth: true; text: parent.modelData; wrapMode: Text.WordWrap; lineHeight: 1.15 }
                            }
                        }
                        Item { Layout.fillHeight: true }
                    }
                    Tarjeta {
                        visible: (raiz.r.contexto.variables || []).length > 0
                        Layout.preferredWidth: 1
                        Layout.fillHeight: true
                        acento: true
                        rotulo: "Variables"
                        Repeater {
                            model: raiz.r.contexto.variables || []
                            delegate: RowLayout {
                                required property var modelData
                                Layout.fillWidth: true
                                spacing: Kirigami.Units.largeSpacing
                                QQC2.Label { text: parent.modelData.simbolo; font.weight: Font.Bold; Layout.preferredWidth: Kirigami.Units.gridUnit * 5; Layout.alignment: Qt.AlignTop; wrapMode: Text.WordWrap }
                                QQC2.Label { Layout.fillWidth: true; text: parent.modelData.texto; wrapMode: Text.WordWrap; lineHeight: 1.15 }
                            }
                        }
                        Item { Layout.fillHeight: true }
                    }
                }
                // la ecuación que se construye, y las anteriores debajo
                Loader {
                    Layout.fillWidth: true
                    active: raiz.r.ecuacion.nombre !== undefined
                    visible: active
                    sourceComponent: EcuacionTarjeta { ecuacion: raiz.r.ecuacion; aire: Kirigami.Units.gridUnit * 1.5 }
                }
                Tarjeta {
                    visible: raiz.r.anteriores.length > 0
                    rotulo: "Construido hasta aquí"
                    Repeater {
                        model: raiz.r.anteriores
                        delegate: RowLayout {
                            id: previa
                            required property var modelData
                            Layout.fillWidth: true
                            spacing: Kirigami.Units.gridUnit
                            QQC2.Label { text: previa.modelData.n; color: Kirigami.Theme.disabledTextColor; font.weight: Font.DemiBold; Layout.preferredWidth: Kirigami.Units.gridUnit; horizontalAlignment: Text.AlignRight }
                            QQC2.Label { text: previa.modelData.nombre; wrapMode: Text.WordWrap; Layout.preferredWidth: Math.min(pagina.width * 0.32, Kirigami.Units.gridUnit * 16) }
                            FormulaDibujada { imagen: previa.modelData.imagen; texto: previa.modelData.texto; tope: pagina.width * 0.55; opacity: 0.85 }
                            Item { Layout.fillWidth: true }
                        }
                    }
                }
                // las fórmulas del paso: la derivación (numerada) o las ecuaciones con sus valores
                Tarjeta {
                    Layout.topMargin: raiz.conGrafico ? Kirigami.Units.largeSpacing : 0
                    Layout.leftMargin: raiz.conGrafico ? Kirigami.Units.largeSpacing : 0
                    Layout.rightMargin: raiz.conGrafico ? Kirigami.Units.largeSpacing : 0
                    visible: raiz.p.tipo !== "ecuacion" && raiz.r.formulas.length > 0
                    acento: true
                    aire: raiz.conGrafico ? Kirigami.Units.largeSpacing : Kirigami.Units.gridUnit * 1.5
                    rotulo: raiz.conGrafico ? "Con los valores vigentes" : "Derivación"
                    Repeater {
                        model: raiz.p.tipo !== "ecuacion" ? raiz.r.formulas : []
                        delegate: RowLayout {
                            id: linea
                            required property var modelData
                            required property int index
                            Layout.fillWidth: true
                            spacing: Kirigami.Units.gridUnit
                            QQC2.Label { visible: !raiz.conGrafico; text: linea.index + 1; color: Kirigami.Theme.disabledTextColor; font.weight: Font.DemiBold; Layout.preferredWidth: Kirigami.Units.gridUnit; horizontalAlignment: Text.AlignRight }
                            FormulaDibujada { imagen: linea.modelData.imagen; texto: linea.modelData.texto; tope: pagina.width - Kirigami.Units.gridUnit * (raiz.conGrafico ? 3 : 6) }
                            Item { Layout.fillWidth: true }
                        }
                    }
                }
                QQC2.Label {
                    Layout.fillWidth: true
                    Layout.margins: Kirigami.Units.largeSpacing
                    Layout.maximumWidth: Kirigami.Units.gridUnit * 42
                    text: raiz.r.texto
                    textFormat: Text.MarkdownText
                    wrapMode: Text.WordWrap
                    lineHeight: 1.15
                    visible: text !== "" && ["pregunta", "supuestos", "ecuacion"].indexOf(raiz.p.tipo) < 0 && (!raiz.experimento || !raiz.r.observado || raiz.r.contraste.length === 0)
                }
                // predecir: una fila por magnitud, tres respuestas
                Repeater {
                    model: raiz.experimento && !raiz.r.observado ? raiz.r.predicciones : []
                    delegate: ColumnLayout {
                        id: fila
                        required property var modelData
                        Layout.fillWidth: true
                        Layout.leftMargin: Kirigami.Units.largeSpacing
                        Layout.rightMargin: Kirigami.Units.largeSpacing
                        spacing: Kirigami.Units.smallSpacing
                        QQC2.Label { Layout.fillWidth: true; text: fila.modelData.magnitud; font.weight: Font.DemiBold; wrapMode: Text.WordWrap }
                        SelectorSegmentado {
                            titulo: "Predicción de " + fila.modelData.magnitud
                            opciones: [{ clave: "↑", texto: "Sube", icono: "go-up" }, { clave: "=", texto: "No cambia" }, { clave: "↓", texto: "Baja", icono: "go-down" }]
                            actual: fila.modelData.predicho
                            onElegida: clave => raiz.r.predecir(fila.modelData.magnitud, clave)
                        }
                    }
                }
                QQC2.TextField {
                    Layout.fillWidth: true
                    Layout.leftMargin: Kirigami.Units.largeSpacing
                    Layout.rightMargin: Kirigami.Units.largeSpacing
                    visible: raiz.experimento && !raiz.r.observado
                    placeholderText: "¿Por qué lo crees? (opcional, para ti)"
                    text: raiz.r.porque
                    onTextEdited: raiz.r.escribirPorque(text)
                    Accessible.name: "Razón de la predicción"
                }
                BotonPrincipal {
                    Layout.leftMargin: Kirigami.Units.largeSpacing
                    visible: raiz.experimento && !raiz.r.observado
                    enabled: raiz.r.puedeObservar
                    text: "Correr y comparar"
                    icon.name: "media-playback-start"
                    onClicked: raiz.r.observar()
                }
                // observar: lo predicho frente a lo que dio el modelo
                Repeater {
                    model: raiz.r.contraste
                    delegate: RowLayout {
                        id: con
                        required property var modelData
                        Layout.fillWidth: true
                        Layout.leftMargin: Kirigami.Units.largeSpacing
                        Layout.rightMargin: Kirigami.Units.largeSpacing
                        spacing: Kirigami.Units.smallSpacing
                        EtiquetaNivel {
                            nivel: con.modelData.acierta ? "positivo" : "negativo"
                            icono: con.modelData.acierta ? "checkmark" : "data-error"
                            text: con.modelData.acierta ? "coincide" : "dijiste " + con.modelData.predicho
                        }
                        QQC2.Label { Layout.fillWidth: true; text: con.modelData.magnitud; wrapMode: Text.WordWrap }
                        QQC2.Label { text: con.modelData.base + " → " + con.modelData.escenario + "  " + con.modelData.observado; font: Kirigami.Theme.fixedWidthFont }
                    }
                }
                QQC2.Label {
                    Layout.fillWidth: true
                    Layout.margins: Kirigami.Units.largeSpacing
                    text: (raiz.r.porque !== "" ? "**Tú dijiste:** " + raiz.r.porque + "\n\n" : "") + raiz.r.texto
                    textFormat: Text.MarkdownText
                    wrapMode: Text.WordWrap
                    lineHeight: 1.15
                    visible: raiz.experimento && raiz.r.observado && raiz.r.contraste.length > 0
                }
                RowLayout {
                    Layout.leftMargin: Kirigami.Units.largeSpacing
                    visible: raiz.experimento && raiz.r.observado
                    QQC2.Button { text: "Predecir otra vez"; icon.name: "edit-undo"; onClicked: raiz.r.repetir() }
                    QQC2.Button { text: "Explorarlo en Simulación"; icon.name: "office-chart-line"; onClicked: { raiz.r.explorar(); raiz.explorar() } }
                }
                Item { Layout.preferredHeight: Kirigami.Units.largeSpacing }
              }
            }
        }
    }
    Kirigami.Separator { Layout.fillWidth: true }
    RowLayout {
        Layout.fillWidth: true
        Layout.margins: Kirigami.Units.smallSpacing
        QQC2.Button { text: "Anterior"; QQC2.ToolTip.text: "← o Re Pág; Inicio, al primero"; QQC2.ToolTip.visible: hovered; QQC2.ToolTip.delay: Kirigami.Units.toolTipDelay; icon.name: "go-previous"; enabled: raiz.r.indice > 0; onClicked: raiz.r.anterior() }
        Item { Layout.fillWidth: true }
        QQC2.ComboBox {
            Layout.preferredWidth: Kirigami.Units.gridUnit * 20
            model: raiz.r.pasos
            textRole: "titulo"
            currentIndex: raiz.r.indice
            onActivated: i => raiz.r.ir(i)
            Accessible.name: "Ir a un paso"
        }
        Item { Layout.fillWidth: true }
        QQC2.Button { text: "Siguiente"; QQC2.ToolTip.text: "→ o Av Pág; Fin, al último"; QQC2.ToolTip.visible: hovered; QQC2.ToolTip.delay: Kirigami.Units.toolTipDelay; icon.name: "go-next"; enabled: raiz.r.indice < raiz.r.total - 1; onClicked: raiz.r.siguiente() }
    }
}

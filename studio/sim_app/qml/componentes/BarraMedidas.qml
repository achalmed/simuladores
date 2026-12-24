// BarraMedidas — las herramientas sobre el gráfico de un modelo (GeoGebra y LabPlot): medir sus curvas, dejar rastro, volver a la vista entera y
// ver los valores en una tabla. Las medidas se rehacen en cada corrida. Plegada, solo ocupa la línea de botones.
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import GuiComun

ColumnLayout {
    id: raiz
    readonly property var h: studio.medidas
    property bool ampliada: false                // ¿la vista está acercada?
    property bool abierta: false
    signal vistaEntera()
    spacing: Kirigami.Units.smallSpacing

    Flow {
        Layout.fillWidth: true
        spacing: Kirigami.Units.smallSpacing
        GrupoOpciones {
            titulo: "Sobre el gráfico"
            OpcionColor { text: "Medir"; icon.name: "measure"; elegida: raiz.abierta; onClicked: raiz.abierta = !raiz.abierta; descripcion: "Cruces, extremos, cortes, pendiente, elasticidad y área de las curvas" }
            OpcionColor { text: "Rastro"; icon.name: "draw-path"; elegida: raiz.h.rastro; onClicked: raiz.h.fijarRastro(!raiz.h.rastro); descripcion: "Deja en gris las curvas por donde pasó el escenario al mover un parámetro" }
            OpcionColor { text: "Tabla"; icon.name: "table"; onClicked: { dialogo.t = raiz.h.tabla(21); dialogo.open() } descripcion: "Los valores de cada curva, para copiarlos" }
            OpcionColor { text: "Vista entera"; icon.name: "zoom-original"; visible: raiz.ampliada; onClicked: raiz.vistaEntera(); descripcion: "Deshace el acercamiento (la rueda o + y − acercan; arrastrar o las flechas mueven; 0 vuelve)" }
        }
    }
    RowLayout {
        visible: raiz.abierta
        Layout.fillWidth: true
        QQC2.ComboBox { id: que; Layout.preferredWidth: Kirigami.Units.gridUnit * 13; model: raiz.h.herramientas; textRole: "texto"; valueRole: "id"; Accessible.name: "Qué medir" }
        QQC2.ComboBox { id: c1; Layout.fillWidth: true; model: raiz.h.curvas; Accessible.name: "Curva" }
        QQC2.ComboBox { id: c2; Layout.fillWidth: true; visible: raiz.h.herramientas[que.currentIndex].curvas === 2; model: raiz.h.curvas; currentIndex: Math.min(1, count - 1); Accessible.name: "Segunda curva" }
        QQC2.TextField { id: a; visible: ["pendiente", "area", "area_entre"].includes(que.currentValue); implicitWidth: Kirigami.Units.gridUnit * 4; placeholderText: que.currentValue === "pendiente" ? "en" : "de" }
        QQC2.TextField { id: b; visible: ["area", "area_entre"].includes(que.currentValue); implicitWidth: Kirigami.Units.gridUnit * 4; placeholderText: "a" }
        QQC2.Button { text: "Medir"; enabled: c1.count > 0; onClicked: raiz.h.medir(que.currentValue, c1.currentIndex, c2.currentIndex, a.text, b.text) }
    }
    ListaMedidas {
        visible: raiz.abierta && raiz.h.resultados.length > 0
        Layout.fillWidth: true
        Layout.preferredHeight: Math.min(raiz.h.resultados.length, 3) * Kirigami.Units.gridUnit * 2.6
        medidas: raiz.h.resultados
        onQuitar: k => raiz.h.quitar(k)
    }
    Kirigami.Dialog {
        id: dialogo
        property var t: ({ columnas: [], filas: [], texto: "", error: "" })
        title: "Valores de las curvas"
        preferredWidth: Kirigami.Units.gridUnit * Math.min(60, 8 * Math.max(3, t.columnas.length))
        preferredHeight: Kirigami.Units.gridUnit * 28
        standardButtons: Kirigami.Dialog.Close
        customFooterActions: [Kirigami.Action { text: "Copiar"; icon.name: "edit-copy"; enabled: dialogo.t.texto !== ""; onTriggered: studio.espacio.copiar(dialogo.t.texto) }]
        ColumnLayout {
            spacing: 0
            QQC2.Label { visible: dialogo.t.error !== ""; text: dialogo.t.error; Layout.margins: Kirigami.Units.largeSpacing }
            Repeater {
                model: dialogo.t.columnas.length ? [dialogo.t.columnas].concat(dialogo.t.filas) : []
                RowLayout {
                    required property var modelData
                    required property int index
                    Layout.fillWidth: true
                    Layout.leftMargin: Kirigami.Units.largeSpacing
                    Layout.rightMargin: Kirigami.Units.largeSpacing
                    Repeater {
                        model: parent.modelData
                        QQC2.Label { required property string modelData; Layout.fillWidth: true; Layout.preferredWidth: 1; text: modelData; horizontalAlignment: Text.AlignRight; elide: Text.ElideRight
                                     font.weight: parent.index === 0 ? Font.Bold : Font.Normal; padding: Kirigami.Units.smallSpacing / 2 }
                    }
                }
            }
        }
    }
}

// ListaMedidas — los resultados de medir (en la calculadora y sobre el gráfico de un modelo): qué se midió, cuánto da y cómo quitarlo.
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami

QQC2.ScrollView {
    id: raiz
    property var medidas: []
    property string vacio: ""
    signal quitar(int k)
    contentWidth: availableWidth
    ListView {
        id: lista
        clip: true
        model: raiz.medidas
        spacing: Kirigami.Units.smallSpacing
        delegate: RowLayout {
            required property var modelData
            required property int index
            width: ListView.view.width
            ColumnLayout {
                Layout.fillWidth: true
                spacing: 0
                QQC2.Label { Layout.fillWidth: true; text: modelData.titulo; color: Kirigami.Theme.disabledTextColor; font: Kirigami.Theme.smallFont; elide: Text.ElideRight }
                TextEdit { Layout.fillWidth: true; text: modelData.texto; readOnly: true; selectByMouse: true; wrapMode: TextEdit.Wrap; font: Kirigami.Theme.defaultFont
                           color: modelData.error ? Kirigami.Theme.negativeTextColor : Kirigami.Theme.textColor; selectionColor: Kirigami.Theme.highlightColor }
            }
            QQC2.ToolButton { icon.name: "edit-delete"; onClicked: raiz.quitar(index); Accessible.name: "Quitar la medida" }
        }
        QQC2.Label { anchors.fill: parent; visible: lista.count === 0; text: raiz.vacio; wrapMode: Text.WordWrap; color: Kirigami.Theme.disabledTextColor }
    }
}

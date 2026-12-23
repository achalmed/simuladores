// EspacioSimulacion — la vista principal (reingeniería L2, L7, L8; forma del laboratorio, 2026-11-18): las curvas del
// escenario (sólidas) sobre las de la base (punteadas), que se mueven al arrastrar los parámetros; el equilibrio, marcado
// en el gráfico y dicho con sus cifras arriba, frente al de la base; «Evolución temporal» cuando el eje x es el tiempo;
// debajo, los resultados numéricos frente a la base. Si la corrida no puede presentarse como válida (verificaciones
// fallidas, sin verificar, números no finitos), el gráfico lleva la marca, la tabla se atenúa y el motivo va arriba, en
// una línea con el color de estado del tema (es un estado, no un aviso: no va a Mensajes).
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import GuiComun

ColumnLayout {
    id: raiz
    readonly property var m: studio.modelos
    readonly property var v: m.validez
    readonly property bool valido: v.valido === true
    readonly property bool figura: studio.ajustes.figuraAcademica && m.figura !== ""
    readonly property var eq: m.hayCorrida && m.grafico ? (m.grafico.equilibrio || null) : null
    readonly property var eqBase: m.escenario !== "base" && m.graficoBase ? (m.graficoBase.equilibrio || null) : null
    readonly property color colorNivel: v.nivel === "negativo" ? Kirigami.Theme.negativeTextColor : Kirigami.Theme.neutralTextColor
    spacing: 0

    // acercar y mover el gráfico (rueda y arrastre, como en GeoGebra); null: los límites del modelo
    property var vista: null
    readonly property var limitesPlenos: m.escenario !== "base" && m.limitesComunes && m.limitesComunes.xMax !== undefined ? m.limitesComunes : (m.grafico ? m.grafico.limites : null)
    Connections { target: raiz.m; function onActualCambiado() { raiz.vista = null } }

    // una cifra del equilibrio, con los decimales que su tamaño pide
    function cifra(x) {
        const a = Math.abs(x)
        return Number(x).toLocaleString(Qt.locale(), "f", a >= 1000 ? 0 : (a >= 10 ? 1 : (a >= 1 ? 2 : 3)))
    }

    // el motivo, como línea de estado con el color del tema (decisiones 2026-11-18: es un estado, no un aviso; el gráfico
    // lleva además su etiqueta de esquina, gui-comun 4.2)
    RowLayout {
        Layout.fillWidth: true
        Layout.leftMargin: Kirigami.Units.largeSpacing
        Layout.rightMargin: Kirigami.Units.largeSpacing
        Layout.topMargin: Kirigami.Units.smallSpacing
        visible: raiz.m.hayCorrida && !raiz.valido && (raiz.v.titulo || "") !== ""
        spacing: Kirigami.Units.smallSpacing
        EtiquetaNivel {
            Layout.alignment: Qt.AlignTop
            nivel: raiz.v.nivel === "negativo" ? "negativo" : "neutro"
            icono: raiz.v.nivel === "negativo" ? "data-error" : "data-warning"
            text: raiz.v.titulo || ""
        }
        QQC2.Label {
            Layout.fillWidth: true
            text: raiz.v.texto || ""
            color: raiz.colorNivel
            wrapMode: Text.WordWrap
        }
    }
    QQC2.SplitView {
        Layout.fillWidth: true
        Layout.fillHeight: true
        orientation: Qt.Vertical

        ColumnLayout {
            QQC2.SplitView.fillHeight: true
            QQC2.SplitView.minimumHeight: Kirigami.Units.gridUnit * 18
            spacing: 0
            RowLayout {
                Layout.fillWidth: true
                Layout.leftMargin: Kirigami.Units.largeSpacing
                Layout.rightMargin: Kirigami.Units.largeSpacing
                Layout.topMargin: Kirigami.Units.smallSpacing
                Kirigami.Heading {
                    level: 4
                    type: Kirigami.Heading.Type.Primary
                    text: raiz.m.temporal ? "Evolución temporal" : "Simulación"
                }
                QQC2.Label {
                    Layout.fillWidth: true
                    text: raiz.m.hayCorrida ? "escenario «" + raiz.m.escenario + "»" + (raiz.m.escenario !== "base" ? " sobre la base (punteada)" : "")
                                              + (raiz.figura ? " · figura académica (matplotlib)" : "") : ""
                    color: Kirigami.Theme.disabledTextColor
                    elide: Text.ElideRight
                }
            }
            // el equilibrio con sus cifras: el mismo punto que marca el gráfico, y el de la base
            RowLayout {
                Layout.fillWidth: true
                Layout.leftMargin: Kirigami.Units.largeSpacing
                Layout.rightMargin: Kirigami.Units.largeSpacing
                visible: raiz.eq !== null && !raiz.figura
                spacing: Kirigami.Units.smallSpacing
                QQC2.Label { text: "●"; color: Kirigami.Theme.textColor; Accessible.ignored: true }     // el punto del gráfico (gui-comun 4.2: neutro)
                QQC2.Label {
                    text: raiz.eq ? "Equilibrio E: " + (raiz.m.grafico.etiquetaX || "x") + " = " + raiz.cifra(raiz.eq.x)
                                    + " · " + (raiz.m.grafico.etiquetaY || "y") + " = " + raiz.cifra(raiz.eq.y) : ""
                    font.weight: Font.DemiBold
                    elide: Text.ElideRight
                    Layout.maximumWidth: raiz.width * 0.7
                }
                QQC2.Label {
                    Layout.fillWidth: true
                    visible: raiz.eqBase !== null
                    text: raiz.eqBase ? "base: " + raiz.cifra(raiz.eqBase.x) + " · " + raiz.cifra(raiz.eqBase.y) : ""
                    color: Kirigami.Theme.disabledTextColor
                    elide: Text.ElideRight
                }
            }
            // parámetros → ecuaciones → curvas: las ecuaciones del modelo con los valores vigentes
            Flow {
                Layout.fillWidth: true
                Layout.leftMargin: Kirigami.Units.largeSpacing
                Layout.rightMargin: Kirigami.Units.largeSpacing
                Layout.topMargin: Kirigami.Units.smallSpacing
                visible: raiz.visible && raiz.m.ecuacionesVivas.length > 0
                spacing: Kirigami.Units.smallSpacing * 2
                Repeater {
                    model: raiz.visible ? raiz.m.ecuacionesVivas : []
                    delegate: Rectangle {          // cada ecuación en su placa: se distingue del fondo y de la de al lado
                        id: placa
                        required property var modelData
                        Kirigami.Theme.colorSet: Kirigami.Theme.View
                        Kirigami.Theme.inherit: false
                        color: Kirigami.Theme.alternateBackgroundColor
                        border.width: 1
                        border.color: Kirigami.ColorUtils.linearInterpolation(Kirigami.Theme.backgroundColor, Kirigami.Theme.textColor, 0.15)
                        width: formula.implicitWidth + Kirigami.Units.largeSpacing * 2
                        height: formula.implicitHeight + Kirigami.Units.smallSpacing * 3
                        FormulaDibujada { id: formula; anchors.centerIn: parent; width: implicitWidth; height: implicitHeight; imagen: placa.modelData.imagen; texto: placa.modelData.texto; tope: raiz.width - Kirigami.Units.gridUnit * 3 }
                    }
                }
            }
            BarraMedidas {
                Layout.fillWidth: true
                Layout.leftMargin: Kirigami.Units.largeSpacing
                Layout.rightMargin: Kirigami.Units.largeSpacing
                Layout.topMargin: Kirigami.Units.smallSpacing
                visible: raiz.m.hayCorrida && !raiz.figura && !!(raiz.m.grafico.lineas || []).length
                ampliada: raiz.vista !== null
                onVistaEntera: raiz.vista = null
            }
            GraficoModelo {
                id: grafico
                objectName: "graficoSimulacion"
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.margins: Kirigami.Units.smallSpacing
                visible: !raiz.figura
                datos: Object.assign({}, raiz.m.grafico, { anotacion: "", puntos: (raiz.m.grafico.puntos || []).concat(studio.medidas.capa.puntos || []),
                                                           tramos: (studio.medidas.capa.tramos || []).concat(raiz.m.grafico.tramos || []) })
                base: raiz.m.escenario !== "base" && raiz.m.hayCorrida && raiz.m.mismaVista ? raiz.m.graficoBase : null
                limites: raiz.vista || (raiz.m.escenario !== "base" ? raiz.m.limitesComunes : null)
                readonly property bool conBarras: !!(raiz.m.grafico.barras && raiz.m.grafico.barras.valores && raiz.m.grafico.barras.valores.length)
                function acercar(px, py, f) {
                    const l = raiz.vista || raiz.limitesPlenos, z = lienzoPropio
                    if (!l || !z || conBarras) return
                    const tx = Math.max(0, Math.min(1, (px - z.mIzq) / z.anchoUtil)), ty = Math.max(0, Math.min(1, 1 - (py - z.mSup) / z.altoUtil))
                    const x = l.xMin + tx * (l.xMax - l.xMin), y = l.yMin + ty * (l.yMax - l.yMin)
                    const n = { xMin: x + (l.xMin - x) * f, xMax: x + (l.xMax - x) * f, yMin: y + (l.yMin - y) * f, yMax: y + (l.yMax - y) * f }
                    const p = raiz.limitesPlenos
                    raiz.vista = n.xMax - n.xMin >= p.xMax - p.xMin ? null : n        // al alejar del todo vuelve la vista del modelo
                }
                WheelHandler { onWheel: e => { const q = grafico.mapToItem(grafico.lienzoPropio, e.x, e.y); grafico.acercar(q.x, q.y, Math.pow(0.85, e.angleDelta.y / 120)) } }
                DragHandler {
                    id: mover
                    target: null
                    enabled: raiz.vista !== null
                    property var inicial: null
                    onActiveChanged: inicial = active ? raiz.vista : null
                    onActiveTranslationChanged: if (inicial && grafico.lienzoPropio) {
                        const dx = -activeTranslation.x / grafico.lienzoPropio.anchoUtil * (inicial.xMax - inicial.xMin), dy = activeTranslation.y / grafico.lienzoPropio.altoUtil * (inicial.yMax - inicial.yMin)
                        raiz.vista = { xMin: inicial.xMin + dx, xMax: inicial.xMax + dx, yMin: inicial.yMin + dy, yMax: inicial.yMax + dy }
                    }
                }
                invalido: raiz.m.hayCorrida && !raiz.valido ? (raiz.v.titulo || "") : ""
                nivelInvalido: raiz.v.nivel || "negativo"
                motivoInvalido: raiz.v.texto || ""
                mensajeVacio: !raiz.m.hayActual ? "Elige un modelo del catálogo"
                              : (!raiz.m.cargado ? "No se pudo importar el modelo: " + raiz.m.motivoNoCargado : "Sin corrida: córrelo (F5)")
                nombreAccesible: "Gráfico de " + (raiz.m.id || "ningún modelo")
            }
            NotaGrafico { datos: raiz.figura ? null : raiz.m.grafico }
            Image {
                Layout.fillWidth: true
                Layout.fillHeight: true
                Layout.margins: Kirigami.Units.smallSpacing
                visible: raiz.figura
                source: raiz.figura ? raiz.m.figura : ""
                fillMode: Image.PreserveAspectFit
                asynchronous: true
                Accessible.name: "Figura académica de " + raiz.m.id
            }
        }
        ColumnLayout {
            // la tabla con sus filas enteras (hasta seis): antes se cortaba a media fila
            QQC2.SplitView.preferredHeight: Kirigami.Units.gridUnit * (3.5 + 1.75 * Math.min(6, Math.max(3, raiz.m.resultadosModelo ? raiz.m.resultadosModelo.filas : 3)))
            QQC2.SplitView.minimumHeight: Kirigami.Units.gridUnit * 4
            spacing: 0
            Kirigami.Separator { Layout.fillWidth: true }
            RowLayout {
                Layout.fillWidth: true
                Layout.margins: Kirigami.Units.smallSpacing
                Kirigami.Icon {
                    source: raiz.valido ? "checkmark" : (raiz.v.nivel === "negativo" ? "data-error" : "data-warning")
                    color: raiz.valido ? Kirigami.Theme.positiveTextColor : (raiz.v.nivel === "negativo" ? Kirigami.Theme.negativeTextColor : Kirigami.Theme.neutralTextColor)
                    implicitWidth: Kirigami.Units.iconSizes.small
                    implicitHeight: implicitWidth
                    visible: raiz.m.hayCorrida
                }
                Kirigami.Heading {
                    Layout.fillWidth: true
                    level: 5
                    type: Kirigami.Heading.Type.Primary
                    text: !raiz.m.hayCorrida ? "Resultados" : (raiz.valido ? "Resultados frente a la base · verificados"
                                                                          : "Resultados " + (raiz.v.titulo || "").toLowerCase() + ": no se dan por buenos")
                    elide: Text.ElideRight
                }
                QQC2.Label {
                    text: raiz.m.fechaCorrida
                    font: Kirigami.Theme.smallFont
                    color: Kirigami.Theme.disabledTextColor
                }
            }
            TablaDatos {
                Layout.fillWidth: true
                Layout.fillHeight: true
                opacity: raiz.m.hayCorrida && !raiz.valido ? 0.5 : 1
                modelo: raiz.m.resultadosModelo
                claveAjustes: "resultados"
                umbralEstrecho: 0
                mensajeVacio: raiz.m.hayCorrida ? "Este modelo no declara resultados" : "Sin corrida"
                iconoVacio: "view-list-details"
                columnas: [{ ancho: 0, minimo: 8 }, { ancho: 6, alinear: "derecha", mono: true }, { ancho: 6, alinear: "derecha", mono: true },
                           { ancho: 6, alinear: "derecha", mono: true, semantica: true }, { ancho: 5, alinear: "derecha", secundaria: true }]
            }
        }
    }
}

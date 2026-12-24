// EspacioSimulacion — la vista principal (reingeniería L2, L7, L8; forma del laboratorio, 2026-11-18; modernización del
// 2026-12-24): arriba, las cifras del modelo dichas una vez en una tira (el equilibrio E o sus dos primeras magnitudes
// con su variación frente a la base, las verificaciones y el tiempo de cálculo); debajo, el protagonista: las curvas del
// escenario (sólidas) sobre las de la base (punteadas), que se mueven al arrastrar los parámetros, con el equilibrio
// marcado; «Evolución temporal» cuando el eje x es el tiempo; al pie, los resultados numéricos frente a la base. Si la
// corrida no puede presentarse como válida (verificaciones fallidas, sin verificar, números no finitos), el gráfico
// lleva la marca, la tabla se atenúa y el motivo va arriba, en una línea con el color de estado del tema (es un estado,
// no un aviso: no va a Mensajes). El gráfico se maneja también con el teclado: + y − acercan, las flechas mueven y 0
// vuelve a la vista entera.
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import GuiComun
import GuiComun.Diseno

ColumnLayout {
    id: raiz
    objectName: "espacioSimulacion"
    signal verVerificaciones()
    readonly property var m: studio.modelos
    readonly property var v: m.validez
    readonly property bool valido: v.valido === true
    readonly property bool figura: studio.ajustes.figuraAcademica && m.figura !== ""
    // en una ventana pequeña el gráfico manda: la tira se queda con lo esencial en un renglón y la tabla, en su cabecera
    readonly property bool estrecho: width < Kirigami.Units.gridUnit * 30
    readonly property bool bajo: height < Kirigami.Units.gridUnit * 28
    readonly property color colorNivel: v.nivel === "negativo" ? Kirigami.Theme.negativeTextColor : Kirigami.Theme.neutralTextColor
    spacing: 0

    // acercar y mover el gráfico (rueda y arrastre, como en GeoGebra); null: los límites del modelo
    property var vista: null
    readonly property var limitesPlenos: m.escenario !== "base" && m.limitesComunes && m.limitesComunes.xMax !== undefined ? m.limitesComunes : (m.grafico ? m.grafico.limites : null)
    Connections { target: raiz.m; function onActualCambiado() { raiz.vista = null } }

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
            QQC2.SplitView.minimumHeight: Kirigami.Units.gridUnit * 14
            spacing: 0
            // las cifras del modelo, una vez: el equilibrio que marca el gráfico (o sus dos primeras magnitudes) con su
            // variación frente a la base, las verificaciones (lleva a su vista) y el tiempo de cálculo
            TiraIndicadores {
                objectName: "tiraModelo"
                Layout.fillWidth: true
                Layout.leftMargin: Diseno.separacion
                Layout.rightMargin: Diseno.separacion
                Layout.topMargin: Diseno.ajustado
                visible: raiz.m.hayCorrida && cuantos > 0
                // estrecha: sin el tiempo y con el detalle corto (solo la variación), para que quepa en un renglón. En una
                // sola expresión: un `Binding` condicional, al ensancharse una vista que nació estrecha, devolvía la lista
                // vacía del arranque en vez del enlace, y la tira desaparecía (se vio con el tema de plataforma de KDE)
                indicadores: raiz.estrecho ? raiz.m.indicadores.filter(i => i.clave !== "tiempo").map(i => Object.assign({}, i, { detalle: i.detalleCorto }))
                                           : raiz.m.indicadores
                anchoMinimo: Kirigami.Units.gridUnit * (raiz.estrecho ? 6 : 9)
                onPulsado: clave => { if (clave === "verificaciones") raiz.verVerificaciones() }
            }
            QQC2.Label {          // solo cuando lo que se ve no es el gráfico en vivo
                Layout.fillWidth: true
                Layout.leftMargin: Kirigami.Units.largeSpacing
                Layout.rightMargin: Kirigami.Units.largeSpacing
                visible: raiz.figura
                text: "Figura académica · " + raiz.m.escenario
                font: Kirigami.Theme.smallFont
                color: Kirigami.Theme.disabledTextColor
                elide: Text.ElideRight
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
                // el teclado (Tab llega al gráfico): + y − acercan desde el centro, las flechas mueven lo acercado y 0 (o
                // Inicio) vuelve a la vista entera; lo mismo que la rueda, el arrastre y «Vista entera»
                activeFocusOnTab: true
                Accessible.description: "Con el foco: más y menos acercan y alejan, las flechas mueven la vista acercada y cero vuelve a la vista entera"
                function acercarAlCentro(f) { const z = lienzoPropio; if (z) acercar(z.mIzq + z.anchoUtil / 2, z.mSup + z.altoUtil / 2, f) }
                function desplazar(fx, fy) {
                    const l = raiz.vista
                    if (!l) return
                    const dx = fx * (l.xMax - l.xMin), dy = fy * (l.yMax - l.yMin)
                    raiz.vista = { xMin: l.xMin + dx, xMax: l.xMax + dx, yMin: l.yMin + dy, yMax: l.yMax + dy }
                }
                Keys.onPressed: e => {
                    if (e.key === Qt.Key_Plus || e.key === Qt.Key_Equal) acercarAlCentro(0.8)
                    else if (e.key === Qt.Key_Minus) acercarAlCentro(1.25)
                    else if (e.key === Qt.Key_0 || e.key === Qt.Key_Home) raiz.vista = null
                    else if (e.key === Qt.Key_Left) desplazar(-0.1, 0)
                    else if (e.key === Qt.Key_Right) desplazar(0.1, 0)
                    else if (e.key === Qt.Key_Up) desplazar(0, 0.1)
                    else if (e.key === Qt.Key_Down) desplazar(0, -0.1)
                    else return
                    e.accepted = true
                }
                TapHandler { onTapped: grafico.forceActiveFocus() }
                Rectangle {          // el foco de teclado, a la vista (sobre el lienzo: el gráfico es una columna y no admite anclas)
                    parent: grafico.lienzoPropio
                    anchors.fill: parent ? parent : undefined
                    z: 10
                    visible: grafico.activeFocus && parent !== null
                    color: "transparent"
                    border.width: Diseno.trazoGrueso
                    border.color: Kirigami.Theme.focusColor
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
                mensajeVacio: !raiz.m.hayActual ? "Elige un modelo"
                              : (!raiz.m.cargado ? "No se pudo importar el modelo: " + raiz.m.motivoNoCargado : "Sin corrida: córrelo (F5)")
                nombreAccesible: "Gráfico de " + (raiz.m.id || "ningún modelo")
            }
            // la nota del modelo, salvo que solo repita el equilibrio que ya dice la tira
            NotaGrafico { datos: raiz.figura || raiz.m.notaRepiteEquilibrio ? null : raiz.m.grafico }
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
            id: panelResultados
            // la tabla con sus filas enteras (hasta seis): antes se cortaba a media fila
            // baja: solo su título (las cifras principales ya están en la tira); el divisor la abre
            QQC2.SplitView.preferredHeight: Kirigami.Units.gridUnit * (raiz.bajo ? 2 : 3.5 + 1.75 * Math.min(6, Math.max(3, raiz.m.resultadosModelo ? raiz.m.resultadosModelo.filas : 3)))
            QQC2.SplitView.minimumHeight: Kirigami.Units.gridUnit * 2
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
                    text: !raiz.m.hayCorrida || raiz.valido ? "Resultados" : "Resultados · " + (raiz.v.titulo || "").toLowerCase()
                    elide: Text.ElideRight
                }
                QQC2.Label {
                    text: raiz.m.fechaCorrida
                    font: Kirigami.Theme.smallFont
                    color: Kirigami.Theme.disabledTextColor
                }
            }
            TablaDatos {
                id: tablaResultados
                objectName: "tablaResultados"
                Layout.fillWidth: true
                Layout.fillHeight: true
                // sin sitio para la cabecera y una fila no se pinta: asomaba media cabecera bajo el título
                visible: panelResultados.height >= Kirigami.Units.gridUnit * 5
                opacity: raiz.m.hayCorrida && !raiz.valido ? 0.5 : 1
                modelo: raiz.m.resultadosModelo
                claveAjustes: "resultados"
                umbralEstrecho: 0
                mensajeVacio: raiz.m.hayCorrida ? "Este modelo no declara resultados" : "Sin corrida"
                iconoVacio: "view-list-details"
                columnas: [{ ancho: 0, minimo: 8 }, { ancho: 6, alinear: "derecha", mono: true }, { ancho: 6, alinear: "derecha", mono: true },
                           { ancho: 6, alinear: "derecha", mono: true, semantica: true }, { ancho: 5, alinear: "derecha", secundaria: true }]
            }
            Item { Layout.fillHeight: true; visible: !tablaResultados.visible }
        }
    }
}

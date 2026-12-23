// Calculadora — la calculadora gráfica del studio, al modo de GeoGebra: a la izquierda, la hoja (se escribe una función, una ecuación, un punto; los
// nombres sin definir se vuelven deslizadores); al centro, el plano; a la derecha, medir, cálculo simbólico, tabla y probabilidad.
// Explora: lo de aquí no es un modelo verificado del laboratorio. Todo lo calcula studio.calculadora.
import QtQuick
import QtQuick.Layouts
import QtQuick.Controls as QQC2
import org.kde.kirigami as Kirigami
import GuiComun

QQC2.SplitView {
    id: raiz
    readonly property var c: studio.calculadora
    property alias pestana: panel.actual
    readonly property bool enProbabilidad: panel.actual === "probabilidad"
    orientation: Qt.Horizontal
    // el plano, el espacio o los dos: la primera cosa en 3D que aparece abre los dos
    property string vistas: "plano"
    readonly property bool hayEspacio: c.hayEspacio
    onHayEspacioChanged: Qt.callLater(repartir)         // después de leer: cambiar la vista vuelve a pedir el dibujo
    function repartir() { if (hayEspacio && vistas === "plano") vistas = "ambos"; else if (!hayEspacio) vistas = "plano" }
    onVistasChanged: c.verEspacio(vistas !== "plano")
    function importar() { abrirGgb.abrir("") }
    function enfocar() { entrada.forceActiveFocus() }

    PaletaCategorica { id: paleta }
    GuardarComo { id: guardarHoja; titulo: "Guardar la hoja"; onElegido: r => { const e = raiz.c.guardar(r); if (e) raiz.c.aviso(e, "error") } }
    GuardarComo { id: exportarPlano; titulo: "Exportar el plano (PDF, SVG o PNG)"; onElegido: r => { const e = raiz.c.exportar(r); if (e) raiz.c.aviso(e, "error") } }
    ElegirArchivos { id: abrirGgb; titulo: "Importar un archivo de GeoGebra"; filtros: [{ nombre: "GeoGebra", patrones: ["*.ggb"] }]; onElegido: r => raiz.c.importarGgb(r) }
    ElegirArchivos { id: abrirHoja; titulo: "Abrir una hoja"; filtros: [{ nombre: "Hojas de la calculadora", patrones: ["*.json"] }]; onElegido: r => raiz.c.abrir(r) }

    // ------------------------------------------------------------------ la hoja
    ColumnLayout {
        QQC2.SplitView.preferredWidth: Kirigami.Units.gridUnit * 18
        QQC2.SplitView.minimumWidth: Kirigami.Units.gridUnit * 13
        spacing: Kirigami.Units.smallSpacing
        QQC2.TextField {
            id: entrada
            objectName: "entradaCalculadora"
            Layout.fillWidth: true
            Layout.margins: Kirigami.Units.smallSpacing
            placeholderText: "f(x) = a x^2 + 1   ·   x^2 + y^2 = 4   ·   A = (1, 2)"
            font.family: Kirigami.Theme.fixedWidthFont.family
            onAccepted: if (raiz.c.agregar(text)) clear()
            Accessible.name: "Escribe una función, una ecuación o un punto"
        }
        QQC2.ScrollView {
            Layout.fillWidth: true
            Layout.fillHeight: true
            contentWidth: availableWidth
            ListView {
                id: lista
                model: raiz.c.lineas
                clip: true
                reuseItems: false
                delegate: ColumnLayout {
                    id: fila
                    required property var modelData
                    readonly property bool parametro: modelData.clase === "parametro"
                    readonly property bool dibujable: !["parametro", "valor", "boton", "logico", "ecuacion"].includes(modelData.clase)
                    width: ListView.view.width
                    spacing: 0
                    RowLayout {
                        Layout.fillWidth: true
                        Layout.leftMargin: Kirigami.Units.smallSpacing
                        spacing: Kirigami.Units.smallSpacing
                        QQC2.Label {          // el color de la línea: lleno si se ve, hueco si está oculta
                            visible: fila.dibujable
                            text: fila.modelData.visible ? "●" : "○"
                            color: paleta.rol(fila.modelData.rol)
                            horizontalAlignment: Text.AlignHCenter
                            Layout.preferredWidth: Kirigami.Units.iconSizes.smallMedium
                            MouseArea { anchors.fill: parent; acceptedButtons: Qt.LeftButton | Qt.RightButton; cursorShape: Qt.PointingHandCursor
                                        onClicked: m => m.button === Qt.RightButton ? raiz.c.cambiarColor(fila.modelData.i) : raiz.c.alternar(fila.modelData.i) }
                            Accessible.role: Accessible.CheckBox
                            Accessible.name: "Mostrar " + fila.modelData.texto
                            QQC2.ToolTip.text: "Clic: mostrar u ocultar · clic derecho: otro color" + (fila.modelData.si ? "\nSe ve si " + fila.modelData.si : "")
                            QQC2.ToolTip.visible: sobre.hovered
                            HoverHandler { id: sobre }
                        }
                        QQC2.CheckBox { visible: fila.modelData.clase === "logico"; enabled: fila.modelData.libre === true; checked: fila.modelData.cierto === true
                                        onToggled: raiz.c.alternarLogico(fila.modelData.i); Accessible.name: fila.modelData.nombre }
                        QQC2.Button { visible: fila.modelData.clase === "boton"; text: fila.modelData.rotulo || ""; onClicked: raiz.c.pulsarBoton(fila.modelData.i) }
                        QQC2.TextField {
                            Layout.fillWidth: true
                            text: fila.modelData.texto
                            font.family: Kirigami.Theme.fixedWidthFont.family
                            onEditingFinished: raiz.c.editar(fila.modelData.i, text)
                            Accessible.name: "Línea " + (fila.modelData.i + 1)
                        }
                        QQC2.ToolButton { visible: fila.parametro; icon.name: raiz.c.animado === fila.modelData.nombre ? "media-playback-pause" : "media-playback-start"
                                          onClicked: raiz.c.animar(fila.modelData.nombre); Accessible.name: "Animar " + fila.modelData.nombre }
                        QQC2.ToolButton {
                            id: mas
                            icon.name: "overflow-menu"
                            onClicked: menuLinea.open()
                            Accessible.name: "Más sobre la línea"
                            QQC2.Menu {
                                id: menuLinea
                                y: mas.height
                                QQC2.MenuItem { text: "Dejar rastro"; checkable: true; checked: fila.modelData.rastro; onTriggered: raiz.c.alternarRastro(fila.modelData.i) }
                                QQC2.MenuItem { text: "Otro color"; onTriggered: raiz.c.cambiarColor(fila.modelData.i) }
                                QQC2.MenuItem { text: "Se ve si…"; onTriggered: condicion.visible = true }
                            }
                        }
                        QQC2.ToolButton { icon.name: "edit-delete"; onClicked: raiz.c.quitar(fila.modelData.i); Accessible.name: "Quitar la línea" }
                    }
                    RowLayout {
                        visible: fila.parametro
                        Layout.fillWidth: true
                        Layout.leftMargin: Kirigami.Units.smallSpacing
                        Layout.rightMargin: Kirigami.Units.smallSpacing
                        QQC2.TextField { id: minimo; implicitWidth: Kirigami.Units.gridUnit * 3; text: fila.parametro ? Number(fila.modelData.minimo.toPrecision(4)) : ""; font: Kirigami.Theme.smallFont
                                         onEditingFinished: raiz.c.fijarRango(fila.modelData.nombre, Number(text.replace(",", ".")), fila.modelData.maximo); Accessible.name: "Mínimo de " + fila.modelData.nombre }
                        QQC2.Slider {
                            Layout.fillWidth: true
                            from: fila.parametro ? fila.modelData.minimo : 0
                            to: fila.parametro ? fila.modelData.maximo : 1
                            stepSize: fila.parametro ? fila.modelData.paso : 0
                            value: fila.parametro ? fila.modelData.valor : 0
                            onMoved: raiz.c.fijarParametro(fila.modelData.nombre, Number(value.toPrecision(6)))
                            onPressedChanged: if (!pressed) raiz.c.soltarParametro()
                            Accessible.name: fila.modelData.nombre
                        }
                        QQC2.TextField { implicitWidth: Kirigami.Units.gridUnit * 3; text: fila.parametro ? Number(fila.modelData.maximo.toPrecision(4)) : ""; font: Kirigami.Theme.smallFont
                                         onEditingFinished: raiz.c.fijarRango(fila.modelData.nombre, fila.modelData.minimo, Number(text.replace(",", "."))); Accessible.name: "Máximo de " + fila.modelData.nombre }
                    }
                    TextEdit {          // lo que vale: se puede copiar
                        visible: fila.modelData.valor !== "" && fila.modelData.error === ""
                        Layout.fillWidth: true
                        Layout.leftMargin: Kirigami.Units.gridUnit * 2
                        text: "= " + fila.modelData.valor
                        readOnly: true
                        selectByMouse: true
                        wrapMode: TextEdit.Wrap
                        color: Kirigami.Theme.disabledTextColor
                        selectionColor: Kirigami.Theme.highlightColor
                        font: Kirigami.Theme.defaultFont
                    }
                    GridLayout {
                        visible: fila.modelData.clase === "tabla"
                        Layout.leftMargin: Kirigami.Units.gridUnit * 2
                        columns: fila.modelData.filas && fila.modelData.filas.length ? fila.modelData.filas[0].length : 1
                        columnSpacing: Kirigami.Units.largeSpacing * 1.5
                        Repeater { model: fila.modelData.filas ? fila.modelData.filas.reduce((a, b) => a.concat(b), []) : []; QQC2.Label { required property string modelData; text: modelData; font: Kirigami.Theme.smallFont } }
                    }
                    QQC2.TextField {
                        id: condicion
                        visible: fila.modelData.si !== ""
                        Layout.fillWidth: true
                        Layout.leftMargin: Kirigami.Units.gridUnit * 2
                        text: fila.modelData.si
                        placeholderText: "se ve si… (a > 2)"
                        font: Kirigami.Theme.smallFont
                        onEditingFinished: if (text !== fila.modelData.si) raiz.c.fijarCondicion(fila.modelData.i, text)
                        Accessible.name: "Condición para mostrar la línea"
                    }
                    QQC2.Label { visible: fila.modelData.error !== ""; Layout.fillWidth: true; Layout.leftMargin: Kirigami.Units.gridUnit * 2; text: fila.modelData.error; color: Kirigami.Theme.negativeTextColor
                                 font: Kirigami.Theme.smallFont; wrapMode: Text.WordWrap }
                }
                Kirigami.PlaceholderMessage {
                    anchors.centerIn: parent
                    width: parent.width - Kirigami.Units.gridUnit * 2
                    visible: lista.count === 0
                    icon.name: "accessories-calculator"
                    text: "Una hoja en blanco"
                    explanation: "Funciones: a x^2, si(x < 2, x, 4), f'(x). Ecuaciones: x^2 + y^2 = 4. Curvas de nivel: z = x y. Campo: y' = x - y. Paramétricas: (cos(t), sin(t)). "
                                 + "Construcciones: Segmento, Recta, Circunferencia, Poligono, Tangente, Taylor."
                    helpfulAction: Kirigami.Action { text: "Ver un ejemplo"; icon.name: "office-chart-line"; onTriggered: raiz.c.ejemplo(raiz.c.ejemplos[0]) }
                }
            }
        }
    }

    // ------------------------------------------------------------------ el plano
    ColumnLayout {
        QQC2.SplitView.fillWidth: true
        QQC2.SplitView.minimumWidth: Kirigami.Units.gridUnit * 18
        spacing: 0
        Flow {
            Layout.fillWidth: true
            Layout.margins: Kirigami.Units.smallSpacing
            spacing: Kirigami.Units.smallSpacing
            visible: !raiz.enProbabilidad
            GrupoOpciones {
                titulo: "Edición"
                OpcionColor { text: "Deshacer"; icon.name: "edit-undo"; enabled: raiz.c.puedeDeshacer; onClicked: raiz.c.deshacer() }
                OpcionColor { text: "Rehacer"; icon.name: "edit-redo"; enabled: raiz.c.puedeRehacer; onClicked: raiz.c.rehacer() }
            }
            GrupoOpciones {
                titulo: "Archivo"
                OpcionColor {
                    id: botonEjemplos
                    text: "Ejemplos"; icon.name: "help-hint"
                    onClicked: menuEjemplos.open()
                    QQC2.Menu {
                        id: menuEjemplos
                        y: botonEjemplos.height
                        width: Kirigami.Units.gridUnit * 18
                        Instantiator {
                            model: raiz.c.ejemplos
                            delegate: QQC2.MenuItem { required property string modelData; text: modelData; onTriggered: raiz.c.ejemplo(modelData) }
                            onObjectAdded: (i, o) => menuEjemplos.insertItem(i, o)
                            onObjectRemoved: (_i, o) => menuEjemplos.removeItem(o)
                        }
                    }
                }
                OpcionColor {
                    id: botonHojas
                    visible: raiz.c.hojas.length > 0
                    text: "Mis hojas"; icon.name: "folder-documents"
                    onClicked: dialogoHojas.open()
                }
                OpcionColor { text: "Abrir…"; icon.name: "document-open"; onClicked: abrirHoja.abrir("") }
                OpcionColor { text: "GeoGebra…"; icon.name: "document-import"; onClicked: raiz.importar(); descripcion: "Importa un .ggb y dice cuánto coincide con lo que GeoGebra guardó" }
                OpcionColor { text: "Guardar…"; icon.name: "document-save"; onClicked: guardarHoja.abrir("") }
                OpcionColor { text: "Exportar…"; icon.name: "document-export"; onClicked: exportarPlano.abrir("") }
                OpcionColor { text: "Vaciar"; icon.name: "edit-clear-all"; onClicked: raiz.c.limpiar(); descripcion: "Quita todas las líneas (se puede deshacer)" }
            }
            GrupoOpciones {
                titulo: "Vista"
                OpcionColor { text: "Encuadrar"; icon.name: "zoom-fit-best"; onClicked: raiz.c.encuadrar(); descripcion: "Ajusta el eje vertical a las curvas" }
                OpcionColor { text: "Inicial"; icon.name: "zoom-original"; onClicked: { raiz.c.vistaInicial(); plano.igualar() } }
                OpcionColor { text: "1:1"; icon.name: "transform-scale"; onClicked: plano.igualar(); descripcion: "La misma escala en los dos ejes: un círculo se ve redondo" }
                OpcionColor { text: "Borrar rastros"; icon.name: "edit-clear"; visible: raiz.c.lineas.some(q => q.rastro); onClicked: raiz.c.borrarRastros() }
                OpcionColor { text: "Otra tirada"; icon.name: "view-refresh"; visible: raiz.c.lineas.some(q => /leatori|Random|Muestra\(|Mezcla\(/.test(q.texto)); onClicked: raiz.c.otraTirada(); descripcion: "Números al azar nuevos" }
            }
            GrupoOpciones {
                titulo: "Qué se ve"
                visible: raiz.hayEspacio
                Repeater {
                    model: [["plano", "Plano"], ["ambos", "Los dos"], ["espacio", "Espacio"]]
                    OpcionColor { required property var modelData; text: modelData[1]; elegida: raiz.vistas === modelData[0]; onClicked: raiz.vistas = modelData[0] }
                }
            }
        }
        Espacio3D {
            objectName: "espacioCalculadora"
            visible: raiz.vistas !== "plano" && !raiz.enProbabilidad
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.preferredHeight: 1
            escena: raiz.c.escena
            onMedioPedido: m => raiz.c.fijarMedio(m)
        }
        PlanoXY {
            id: plano
            objectName: "planoCalculadora"
            visible: raiz.vistas !== "espacio" || raiz.enProbabilidad
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.preferredHeight: 1
            movible: !raiz.enProbabilidad
            dibujo: raiz.enProbabilidad ? (raiz.c.probabilidad.dibujo || ({})) : raiz.c.dibujo
            nombreAccesible: raiz.enProbabilidad ? "Densidad con el intervalo sombreado" : "Plano de la calculadora"
            onVistaPedida: (a, b, d, e) => raiz.c.fijarVista(a, b, d, e)
            onPuntoMovido: (i, x, y) => raiz.c.moverPunto(i, x, y)
            onPuntoSoltado: raiz.c.soltarParametro()
            onPulsado: (x, y) => raiz.c.solucionPor(x, y)
        }
        QQC2.Label {
            Layout.fillWidth: true
            Layout.margins: Kirigami.Units.smallSpacing
            text: raiz.enProbabilidad ? "" : (raiz.c.hayCampo ? "Clic en el plano: la solución que pasa por ese punto · " : "") + "Arrastra para mover, rueda para acercar (Mayús: solo x; Ctrl: solo y)"
            visible: text !== ""
            elide: Text.ElideRight
            color: Kirigami.Theme.disabledTextColor
            font: Kirigami.Theme.smallFont
        }
    }

    // ------------------------------------------------------------------ medir · simbólico · tabla · probabilidad
    ColumnLayout {
        id: panel
        property string actual: "medir"
        QQC2.SplitView.preferredWidth: Kirigami.Units.gridUnit * 19
        QQC2.SplitView.minimumWidth: Kirigami.Units.gridUnit * 14
        spacing: Kirigami.Units.smallSpacing
        Repeater {              // seis pestañas no caben en una fila del panel
            model: [[["medir", "Medir"], ["simbolico", "Simbólico"], ["tabla", "Tabla"]], [["celdas", "Celdas"], ["probabilidad", "Probabilidad"], ["ordenes", "Órdenes"]]]
            SelectorSegmentado {
                required property var modelData
                Layout.fillWidth: true
                Layout.leftMargin: Kirigami.Units.smallSpacing
                Layout.topMargin: Kirigami.Units.smallSpacing
                titulo: "Panel"
                opciones: modelData.map(q => ({ clave: q[0], texto: q[1] }))
                actual: panel.actual
                onElegida: k => panel.actual = k
            }
        }
        component Funcion: QQC2.ComboBox {
            Layout.fillWidth: true
            model: raiz.c.funciones
            textRole: "texto"
            valueRole: "i"
            readonly property int linea: currentIndex >= 0 && raiz.c.funciones[currentIndex] ? raiz.c.funciones[currentIndex].i : -1
        }
        StackLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            Layout.margins: Kirigami.Units.smallSpacing
            currentIndex: ["medir", "simbolico", "tabla", "probabilidad", "celdas", "ordenes"].indexOf(panel.actual)

            ColumnLayout {
                QQC2.ComboBox { id: herramienta; Layout.fillWidth: true; model: raiz.c.herramientas; textRole: "texto"; valueRole: "id"; Accessible.name: "Qué medir" }
                Funcion { id: f1; Accessible.name: "Función" }
                Funcion { id: f2; visible: raiz.c.herramientas[herramienta.currentIndex].curvas === 2; currentIndex: Math.min(1, count - 1); Accessible.name: "Segunda función" }
                RowLayout {
                    visible: ["tangente", "area", "area_entre"].includes(herramienta.currentValue)
                    QQC2.Label { text: herramienta.currentValue === "tangente" ? "en x =" : "de" }
                    QQC2.TextField { id: la; Layout.fillWidth: true; text: "1"; Accessible.name: "Primer límite" }
                    QQC2.Label { visible: lb.visible; text: "a" }
                    QQC2.TextField { id: lb; Layout.fillWidth: true; visible: herramienta.currentValue !== "tangente"; text: "3"; Accessible.name: "Segundo límite" }
                }
                QQC2.Button { Layout.fillWidth: true; text: "Medir"; icon.name: "measure"; enabled: f1.linea >= 0; onClicked: raiz.c.medir(herramienta.currentValue, f1.linea, f2.linea, la.text, lb.text) }
                ListaMedidas { Layout.fillWidth: true; Layout.fillHeight: true; medidas: raiz.c.medidas; onQuitar: k => raiz.c.quitarMedida(k)
                               vacio: "Raíces, extremos, cruces, tangente y área: se marcan en el plano y se rehacen al mover un deslizador." }
            }
            ColumnLayout {
                Funcion { id: fs; Accessible.name: "Función" }
                QQC2.ComboBox { id: operacion; Layout.fillWidth: true; model: raiz.c.operaciones; textRole: "texto"; valueRole: "id"; Accessible.name: "Operación" }
                QQC2.TextField { id: punto; Layout.fillWidth: true; visible: ["limite", "taylor"].includes(operacion.currentValue); text: "0"; placeholderText: "punto"; Accessible.name: "Punto" }
                QQC2.Button { Layout.fillWidth: true; text: "Calcular"; icon.name: "accessories-calculator"; enabled: fs.linea >= 0; onClicked: raiz.c.calcularSimbolico(operacion.currentValue, fs.linea, punto.text) }
                FormulaDibujada { Layout.topMargin: Kirigami.Units.largeSpacing; Layout.fillWidth: false; tope: panel.width - Kirigami.Units.gridUnit; visible: !!raiz.c.simbolico.latex
                                  imagen: raiz.c.simbolico.imagen || ""; texto: raiz.c.simbolico.texto || "" }
                QQC2.Label { Layout.fillWidth: true; visible: !!raiz.c.simbolico.error; text: raiz.c.simbolico.error || ""; color: Kirigami.Theme.negativeTextColor; wrapMode: Text.WordWrap }
                RowLayout {
                    visible: !!raiz.c.simbolico.texto
                    QQC2.Button { text: "A la hoja"; icon.name: "list-add"; visible: raiz.c.simbolico.funcion === true; onClicked: raiz.c.agregar(raiz.c.simbolico.texto) }
                    QQC2.Button { text: "Copiar LaTeX"; icon.name: "edit-copy"; onClicked: studio.espacio.copiar(raiz.c.simbolico.latex) }
                }
                QQC2.Label { Layout.fillWidth: true; text: "Exacto y con los parámetros como letras."; color: Kirigami.Theme.disabledTextColor; font: Kirigami.Theme.smallFont; wrapMode: Text.WordWrap }
                Item { Layout.fillHeight: true }
            }
            ColumnLayout {
                Funcion { id: ft; Accessible.name: "Función" }
                RowLayout {
                    QQC2.TextField { id: td; Layout.fillWidth: true; text: "0"; Accessible.name: "Desde" }
                    QQC2.Label { text: "a" }
                    QQC2.TextField { id: th; Layout.fillWidth: true; text: "10"; Accessible.name: "Hasta" }
                    QQC2.Label { text: "cada" }
                    QQC2.TextField { id: tp; Layout.fillWidth: true; text: "1"; Accessible.name: "Paso" }
                }
                RowLayout {
                    QQC2.Button { Layout.fillWidth: true; text: "Tabular"; icon.name: "table"; enabled: ft.linea >= 0; onClicked: raiz.c.calcularTabla(ft.linea, td.text, th.text, tp.text) }
                    QQC2.Button { text: "Copiar"; icon.name: "edit-copy"; enabled: !!raiz.c.tabla.texto; onClicked: studio.espacio.copiar(raiz.c.tabla.texto) }
                }
                QQC2.Label { Layout.fillWidth: true; visible: !!raiz.c.tabla.error; text: raiz.c.tabla.error || ""; color: Kirigami.Theme.negativeTextColor; wrapMode: Text.WordWrap }
                QQC2.ScrollView {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    ListView {
                        clip: true
                        model: raiz.c.tabla.filas || []
                        delegate: RowLayout {
                            required property var modelData
                            width: ListView.view.width
                            QQC2.Label { Layout.fillWidth: true; Layout.preferredWidth: 1; text: modelData.x; horizontalAlignment: Text.AlignRight; font: Kirigami.Theme.fixedWidthFont }
                            QQC2.Label { Layout.fillWidth: true; Layout.preferredWidth: 1; text: modelData.y; horizontalAlignment: Text.AlignRight; font: Kirigami.Theme.fixedWidthFont }
                        }
                    }
                }
            }
            ColumnLayout {
                readonly property var p: raiz.c.probabilidad
                id: pr
                QQC2.ComboBox { Layout.fillWidth: true; model: raiz.c.distribuciones; textRole: "titulo"; valueRole: "id"; currentIndex: raiz.c.distribuciones.findIndex(d => d.id === pr.p.id)
                                onActivated: raiz.c.fijarDistribucion(currentValue); Accessible.name: "Distribución" }
                Repeater {
                    model: pr.p.parametros.length
                    RowLayout {
                        required property int index
                        QQC2.Label { text: pr.p.parametros[index] ? pr.p.parametros[index].nombre + " =" : ""; Layout.preferredWidth: Kirigami.Units.gridUnit * 3 }
                        QQC2.TextField { Layout.fillWidth: true; text: pr.p.parametros[index] ? pr.p.parametros[index].valor : ""; onEditingFinished: raiz.c.fijarParametroDistribucion(index, text)
                                         Accessible.name: pr.p.parametros[index] ? pr.p.parametros[index].nombre : "" }
                    }
                }
                QQC2.Label { Layout.fillWidth: true; visible: pr.p.error !== ""; text: pr.p.error; color: Kirigami.Theme.negativeTextColor; wrapMode: Text.WordWrap }
                Kirigami.Separator { Layout.fillWidth: true }
                RowLayout {
                    QQC2.TextField { id: pa; Layout.fillWidth: true; text: pr.p.textoA || ""; placeholderText: "−∞"; onEditingFinished: raiz.c.fijarIntervalo(text, pb.text); Accessible.name: "Desde" }
                    QQC2.Label { text: "≤ X ≤" }
                    QQC2.TextField { id: pb; Layout.fillWidth: true; text: pr.p.textoB || ""; placeholderText: "∞"; onEditingFinished: raiz.c.fijarIntervalo(pa.text, text); Accessible.name: "Hasta" }
                }
                Kirigami.Heading { Layout.fillWidth: true; level: 3; text: pr.p.texto || ""; wrapMode: Text.WordWrap }
                QQC2.Label { text: pr.p.fuera || ""; color: Kirigami.Theme.disabledTextColor }
                Kirigami.Separator { Layout.fillWidth: true }
                QQC2.Label { text: "Al revés: el valor que encierra" }
                RowLayout {
                    QQC2.TextField { id: pp; Layout.fillWidth: true; text: "0,95"; Accessible.name: "Probabilidad" }
                    QQC2.ComboBox { id: lado; model: ["izquierda", "centro", "derecha"]; Accessible.name: "Lado" }
                }
                QQC2.Button { Layout.fillWidth: true; text: "Hallar"; icon.name: "go-jump"; onClicked: raiz.c.fijarProbabilidad(pp.text, lado.currentText) }
                Item { Layout.fillHeight: true }
            }
            HojaCeldas { objectName: "celdasCalculadora" }
            ColumnLayout {
                QQC2.TextField { id: busca; Layout.fillWidth: true; placeholderText: "Buscar una orden, en español o en inglés…"; Accessible.name: "Buscar una orden" }
                QQC2.ScrollView {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    contentWidth: availableWidth
                    ListView {
                        clip: true
                        model: panel.actual === "ordenes" ? raiz.c.ordenes(busca.text) : []
                        delegate: QQC2.ItemDelegate {
                            required property string modelData
                            width: ListView.view.width
                            contentItem: QQC2.Label { text: modelData; wrapMode: Text.WrapAnywhere; font: Kirigami.Theme.fixedWidthFont }
                            onClicked: { entrada.text = modelData; entrada.forceActiveFocus() }
                        }
                    }
                }
                QQC2.Label { Layout.fillWidth: true; text: "Clic: el ejemplo pasa a la línea de entrada."; color: Kirigami.Theme.disabledTextColor; font: Kirigami.Theme.smallFont; wrapMode: Text.WordWrap }
            }
        }
    }

    Kirigami.Dialog {
        id: dialogoHojas
        title: "Mis hojas"
        preferredWidth: Kirigami.Units.gridUnit * 30
        preferredHeight: Kirigami.Units.gridUnit * 32
        standardButtons: Kirigami.Dialog.Cancel
        showCloseButton: false
        ListView {
            clip: true
            model: raiz.c.hojas
            delegate: ColumnLayout {
                required property var modelData
                required property int index
                width: ListView.view.width
                spacing: 0
                Kirigami.ListSectionHeader { Layout.fillWidth: true; visible: index === 0 || raiz.c.hojas[index - 1].grupo !== modelData.grupo; text: modelData.grupo || "Sin carpeta" }
                QQC2.ItemDelegate { Layout.fillWidth: true; text: modelData.nombre; onClicked: { dialogoHojas.close(); raiz.c.abrir(modelData.ruta) } }
            }
        }
    }
}

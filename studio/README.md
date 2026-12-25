---
tipo: readme
estado: activo
---
# studio/ — Simuladores Studio, el laboratorio de simulación (QML + Kirigami sobre gui-comun 4.6)
<!-- suite:inicio -->
**Suite `simuladores_studio`** · objetivo *publicacion* · estado *activo* · python · interfaz gui

Laboratorio de simulación (QML + Kirigami sobre gui-comun 4.6, VentanaBase): el catálogo de modelos por disciplina, el espacio de simulación con el gráfico que se redibuja al mover los parámetros (deslizadores con el rango del modelo), el escenario frente a la base lado a lado, la evolución temporal, la sensibilidad de un parámetro, los resultados numéricos, la ficha pedagógica y, al pie, las verificaciones contra la teoría con su fuente; el equilibrio marcado; medir, acercar, dejar rastro y animar sobre las curvas; una calculadora gráfica, simbólica y de probabilidad; los colores del tema de KDE y los avisos en sus notificaciones; un resultado solo se presenta como válido si las verificaciones del modelo pasan. F5 corre, Ctrl+T verifica, Ctrl+Intro exporta, guarda un escenario o regenera el catálogo tras confirmar.

- Escribe en: archivos · simula por defecto: sí
- Depende de: /usr/bin/python3 con PySide6 del sistema (python3-pyside6.*) y Kirigami (qml6-module-org-kde-kirigami), gui-comun 4.6 o posterior (módulo QML GuiComun: VentanaBase, TiraIndicadores, escritorio, estados de operación), .venv del repo con matplotlib para la figura académica, las fórmulas, los reportes y las CLI (requirements.txt; opcional), el motor del repo (base.py, navegador.py) y los modelos de cada disciplina, sin copiarlos
- Nota: No edita ningún modelo: correr y verificar calculan en proceso y escriben solo la caché del studio; exportar (salidas/ de la disciplina), guardar un escenario propio (datos del studio) y regenerar catalogo.json o navegador.json piden confirmación con la orden exacta.

Comandos:

```bash
main.py
main.py --smoke
../install.sh
```

<sub>Bloque generado desde `suite.yml` por `core/suites.py generar` (2026-12-25); no se edita a mano.</sub>
<!-- suite:fin -->

## Qué es

Un laboratorio de simulación al modo de MATLAB, RStudio y JupyterLab (`../docs/reingenieria.md`), sobre `VentanaBase`
de `gui-comun` 3.0, con la forma propia aprobada el 2026-11-18 (`../docs/decisiones.md`): el catálogo a la izquierda,
las curvas al centro, los parámetros a la derecha y las verificaciones al pie. Sin colores propios: todo sale del
esquema de KDE activo y sigue el cambio de claro a oscuro con la ventana abierta.

![Simuladores Studio: el escenario sobre la base](../docs/figuras/simuladores-studio-claro.png)

- **El catálogo** (izquierda; F9 lo pliega; su ancho y el del panel de parámetros se arrastran y se recuerdan): los modelos de `catalogo.json` agrupados (sección, disciplina, curso, estado o nada) y ordenados (temario, título, código o estado) desde el menú del botón junto a la búsqueda, numerados por su lugar en el temario («9.4»; el código u34 va debajo: es su identidad y no cambia), con su estado de
  verificación; Ctrl+F busca, los botones filtran por disciplina y el combo por estado.
- **El espacio de simulación** (centro; Ctrl+1–8 en el orden del selector: Recorrido, Simulación, Comparación,
  Sensibilidad, Ficha, Verificaciones, Laboratorio y Calculadora): **Simulación** —o **Evolución temporal** cuando el eje x es el
  tiempo— con las curvas del escenario sobre las de la base punteadas, el **equilibrio** marcado en el gráfico y dicho
  una sola vez, en la tira de indicadores de arriba (cada cifra con la de la base y su variación, las verificaciones
  —un clic lleva a su vista— y el tiempo de cálculo; `TiraIndicadores` de gui-comun 4.6), y los resultados frente a la base; **Comparación**,
  base y escenario lado a lado con la misma escala, la lectura del escenario y las diferencias; **Sensibilidad**, el
  barrido de un parámetro sobre su rango declarado (`base.sensibilidad`) con el valor base y la derivada; **Ficha**, la
  ficha pedagógica (objetivo, fundamento, ecuaciones dibujadas con el `.venv`, variables, parámetros, supuestos,
  limitaciones, interpretación, referencias), que se abre con la pregunta, el fundamento y las ecuaciones y lleva lo demás
  plegado bajo su título («Desplegar todo» lo abre); **Verificaciones**; y **Laboratorio**, las demás operaciones con su orden
  exacta, el registro de la corrida y la salida del motor (F8).
- **Sobre el gráfico** (2026-12-23): la rueda acerca y arrastrar mueve («Vista entera» lo deshace); **Medir** da cruces, extremos, cortes, pendiente,
  elasticidad y área de las curvas, y los rehace al mover un parámetro; **Rastro** deja en gris por dónde pasó el escenario; **Tabla** copia los valores.
  El botón ▶ de cada parámetro lo anima por su rango. Con el foco en el gráfico (Tab o un clic), `+` y `−` acercan y alejan, las flechas lo mueven
  y `0` o Inicio vuelven a la vista entera; lo mismo en el plano y en la vista 3D de la calculadora (allí las flechas giran).
- **La calculadora** (Ctrl+8, menú Calculadora; no necesita un modelo, y por eso su cabecera no ofrece Correr ni Verificar sino «Órdenes» y «GeoGebra…»): se escribe `f(x) = a x^2`, `x^2 + y^2 = 4`, `z = x y` (curvas de nivel),
  `y' = r y` (campo de direcciones; un clic traza la solución), `(cos(t), sin(t))`, puntos que se arrastran y construcciones; los nombres sin definir se
  vuelven deslizadores. A la derecha: medir (raíces, extremos, intersección, tangente, área), cálculo simbólico (derivada, primitiva, límites, Taylor,
  elasticidad…), tabla y **probabilidad** (quince distribuciones, directas e inversas). La hoja se guarda en un `.json` y el plano sale en PDF, SVG o PNG.
  También geometría (rectas, polígonos, cónicas, transformaciones, lugares), desigualdades, matrices, complejos, listas, casillas y botones, una **hoja
  de celdas**, una vista **3D** que se gira con el ratón y un buscador de **órdenes** en español. «Mis hojas» abre las del repo (`hojas/`) y
  «GeoGebra…» importa un `.ggb`. Explora: lo de aquí no lleva el sello de un modelo verificado.

![La calculadora: oferta y demanda con un impuesto](../docs/figuras/simuladores-studio-calculadora.png)

- **Los parámetros** (derecha): el escenario (la base, los del modelo y los propios) y, en dos renglones por parámetro
  (símbolo y nombre; deslizador y valor), un deslizador con
  el rango, el paso y la unidad que el modelo declara; el valor se escribe también a mano. **Mover un deslizador
  recalcula en vivo** (150 ms tras el último cambio); si un modelo tarda más de 400 ms, su recálculo en vivo va a un
  hilo aparte (la ventana sigue atendiendo; solo el último valor pedido se pinta).
- **Las verificaciones contra la teoría** (al pie; Ctrl+Mayús+T la pliega): cuántas pasan y cuándo, la fuente contra la
  que se verifica (la procedencia del modelo o de su disciplina) y una fila por verificación con lo que el motor
  devolvió; en una cita, su propia fuente. Doble clic, o el botón de la derecha, lleva a la vista Verificaciones.
- **Validez**: una corrida solo se presenta como válida si el modelo está verificado con su archivo actual y sus
  números son finitos. Si no, el gráfico lleva «NO VÁLIDO» o «SIN VERIFICAR», los resultados se atenúan, el motivo va
  arriba y la etiqueta de la cabecera lo dice. Al abrir un modelo sin estado se verifica solo.
- **Avisos**: lo que no pide decisión («3 de 3 verificaciones superadas», el fin de una operación) va a las
  notificaciones de KDE; las pistas («elige primero un modelo»), a la barra de estado unos segundos.

![Un modelo con una verificación fallida: NO VÁLIDO](../docs/figuras/simuladores-studio-invalido.png)

**F5 corre, Ctrl+T verifica, Ctrl+Intro escribe tras confirmar.** Correr y verificar calculan en proceso con el motor
(`navegador.calcular`, `base.verificar`) y escriben solo la caché del studio; lo demás es la CLI del laboratorio
(`main.py` de la disciplina o de la raíz). Exportar el reporte y las figuras, exportar los datos del escenario,
guardar un escenario propio y regenerar `catalogo.json` o `navegador.json` muestran la orden exacta y lo que tocan, y
corren solo si se confirma. «Comprobar las citas» aparece solo en las disciplinas que tienen `main.py fuentes`. El
rigor es del motor: la ventana no edita ningún modelo.

## Uso

```bash
cd ~/Documents/simuladores
/usr/bin/python3 -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt   # una vez: matplotlib
/usr/bin/python3 studio/main.py            # (se relanza con .venv/bin/python si existe)
./install.sh                               # el acceso directo del menú (-n simula)
tests/run.sh                               # las pruebas del studio sobre el laboratorio de muestra (-m "not ventana": la pasada rápida)
/usr/bin/python3 studio/capturar.py salida.png --esquema ~/Documents/lliphi/generado/esquema/LliphiOscuro.colors --modelo demo/d03 --valor s=0.35 --vista 1
/usr/bin/python3 studio/capturar.py calculadora.png --modelo "" --vista 7 --ejemplo "Oferta" --medir interseccion:0:2 --medir area_entre:0:2:0:25
/usr/bin/python3 studio/capturar.py claro.png --esquema …/LliphiClaro.colors --vivo …/LliphiOscuro.colors   # el cambio en vivo, aislado (termina en 3 si el esquema no llega a la ventana)
/usr/bin/python3 studio/capturar.py salida.png --crono   # dice en qué se va el tiempo (importar, controladores, QML, corrida, captura)
```

Sin el `.venv` la ventana corre igual (correr y verificar un modelo: el motor registra un `matplotlib` vacío, como en
el navegador), pero no hay figura académica, fórmulas dibujadas, reportes ni CLI del laboratorio; avisa qué crear
(Herramientas › El entorno del studio…). PySide6 nunca va en el `.venv`: es el del sistema, el único que carga Kirigami.

## Estructura

```
studio/
├── main.py                 sin lógica: relanza con el .venv si existe y arranca sim_app.aplicacion
├── muestra.py · capturar.py   el laboratorio de muestra (motor real + disciplina demo) y las capturas sobre él
└── sim_app/
    ├── aplicacion.py       construir(): controladores y Acciones (menú, paleta, atajos, estados de operación); Main.qml
    ├── servicios/          sin Qt: rutas, laboratorio (disciplinas aisladas), corridas, simulacion (gráfico, sensibilidad,
    │                       validez, indicadores de la cabecera), recorrido, paleta (colores del modelo → roles del tema), verificaciones, fichas, formulas, operaciones,
    │                       calculadora (la hoja), lenguaje (texto → SymPy), ordenes, numerico, figuras (cónicas y sólidos),
    │                       importar_ggb, probabilidad (distribuciones), herramientas (medir curvas)
    ├── controladores/      espacio (filtros), modelos (catálogo, modelo actual, en vivo, base, sensibilidad, validez), operaciones, ajustes,
    │                       calculadora, medidas (medir, rastro, animar), recorrido
    └── qml/                Main.qml sobre GuiComun.VentanaBase y componentes/ (CatalogoModelos, PanelParametros,
                            EspacioSimulacion, BandaVerificaciones, Recorrido, Comparacion, Sensibilidad, Ficha, Verificaciones,
                            Laboratorio, Operacion, Registro, Calculadora con PlanoXY, Espacio3D y HojaCeldas…)
```

Los estados de verificación y las corridas viven en la caché del studio (`$XDG_CACHE_HOME/simuladores-studio/`); los
escenarios propios, en `$XDG_DATA_HOME/simuladores-studio/escenarios/`; nada de eso entra en el repo.

## Límite honesto

- **El modo en vivo**: un modelo rápido se calcula en el hilo de la ventana (el motor, en proceso); uno que pasa de
  400 ms por corrida, en un hilo aparte, de a uno. `studio/medir.py` mide los del repo (el 2026-11-03, 139 modelos:
  solo e26, con unos 410 ms, pasa del tope). El hilo no hace más rápido el cálculo: evita que la ventana se detenga.
- **La sensibilidad barre alrededor del escenario en edición** (los demás parámetros fijos en sus valores); sin cambios
  es la de la base, como `main.py sensibilidad`. Con el recálculo en vivo, mover un parámetro vuelve a barrer.
- **Azul, morado y cian salen del tema solo si el tema los trae** (Breeze: el enlace es azul); con un acento rojo
  (Lliphi) se derivan con la saturación y la luminosidad de los colores semánticos del tema.
- **Las capturas se parecen a la sesión real con `QT_QPA_PLATFORMTHEME=kde`** (la tipografía y los controles del escritorio); por omisión
  el capturador usa «generic», salvo con `--vivo`, que necesita el de KDE para oír el cambio de esquema.
- **El capturador guarda dos cachés fuera de su carpeta de inicio temporal** (`~/.cache/simuladores-studio/captura/`:
  la de tipografías de matplotlib y la del QML compilado; `SIMULADORES_STUDIO_CACHE_CAPTURA` la mueve): sin ellas cada
  captura rehacía el índice de las tipografías instaladas. `--espera` (1500 ms) cuenta desde que la vista queda puesta.
- **Una captura con esquema forzado** necesita el tema de Kvantum a juego (`capturar.py` lo escribe): con la
  `QApplication` de 3.0 los campos los pinta Kvantum con la paleta de su propio tema.
- **El recorrido guiado** (`main.py app`) se abre en su propia ventana matplotlib; no está dentro del studio.
- **La figura académica** (Ctrl+G) no sigue el tema: es la de matplotlib, con fondo blanco y la paleta del laboratorio,
  la misma que va al reporte (un dato que se exporta, no un color de la ventana).
- **El cambio de claro a oscuro en vivo** lo hace todo el studio; los campos y las pestañas que pinta Kvantum siguen a
  Kvantum, que no se recarga con el esquema (es del entorno).

---
tipo: decision
forma: explicacion
titulo: 'Decisiones de simuladores'
estado: activo
---
# Decisiones de simuladores

Registro único y acumulativo de por qué el repositorio es como es. Cada entrada lleva su fecha; una decisión revocada
no se borra: se marca «Superada por …». Lo que se hizo en una sesión va al mensaje de commit, no aquí; lo pendiente, a
[`estado.md`](../estado.md) §Por hacer. Las decisiones del motor y de cada disciplina siguen en sus documentos de
diseño (`macro/docs/laboratorio-macro.md`, `estadistica/docs/laboratorio-estadistica.md`); aquí, las del repo y las
de la ventana.

## El motor

- **2026-11-24 · La ficha pedagógica: resultados de aprendizaje y ejercicios del alumno, dentro de la ficha y
  comprobados contra el modelo** (fase 3.3 del plan «aprender y enseñar»; diseño completo y sustento en
  [`pedagogia.md`](pedagogia.md)).
  1. **Vive en el modelo** (`Ficha.pedagogia`, `base.Pedagogia` con `Resultado` y `Ejercicio`), no en un YAML al lado
     ni en docencia. Así hay una sola fuente por simulador, viaja con él a divulgacion y al navegador, y su clave se
     comprueba en la misma corrida que sus verificaciones. Alternativa descartada: un `pedagogia.yml` por modelo, que
     el autor o `05/03` podrían escribir sin Python, pero que se desfasaría del modelo sin que nada lo notara. El
     campo es opcional y `None` por omisión: los 136 modelos sin ficha pedagógica no cambian, y la interfaz que lee
     divulgacion tampoco.
  2. **El vocabulario es el de docencia**: el nivel del resultado, de la taxonomía SOLO (§10.1); la predicción
     cerrada, un ítem del banco §10.2 tal cual (`tipo`, `opciones`, `respuesta`, `errores` por distractor, `bloom`…).
     Como el motor no lee otros repos, `pedagogia.py` copia la regla del ítem; una prueba la compara con la de
     `docencia/scripts/alineamiento.py` cuando ese repo está, y pasa los ítems por su `quiz_aula`.
  3. **Un ejercicio, dos ítems**: la predicción cerrada (el aula la corrige sola y retroalimenta por distractor) y la
     explicación abierta (la puesta en común). Elegir una opción o mover un control solo es activo; predecir y
     explicar por escrito es constructivo (Chi y Wylie, 2014, pp. 222 y 224).
  4. **La clave es una aserción**: `espera` y `valores` dicen la respuesta esperada en direcciones y cifras de
     `resultados()`, y `base.verificar` suma «ficha pedagógica (resultados y ejercicios)», que falla si el modelo dice
     otra cosa. Como con las citas de `fuentes.py`, la afirmación del docente se vuelve comprobable.
  5. **Lo propuesto por la IA no sale al alumno** (C3.3): `catalogo.json` y `navegador.json` llevan
     `ficha.pedagogia` solo si `origen.verificacion` es `verificada`, y nunca las claves del docente (como la vitrina
     del aula deja fuera `respuesta` y `explicacion` del banco). Los dos contratos suben a `esquema` 2 aunque hoy su
     contenido no cambie.
  6. **El resultado es del simulador** («r1»): un mismo simulador sirve a varios cursos, y cada curso lo traduce a su
     `raN` al pegar los ítems en su banco (`main.py pedagogia REF --formato banco`). El simulador no escribe en
     docencia.

- **2026-11-23 · La campaña de los simuladores: sustento comprobado, auditoría de todo el rango y una matriz sin
  duplicados.** Encargo del autor: listas de 975 temas (macro 115, micro 138, estadística 239, econometría 263,
  matemática 220), como propuesta a evaluar.
  1. **Un modelo con escenarios, no un simulador por tema.** La matriz (`docs/matriz.md`, generada desde
     `docs/temas.yml` y los `temario.yml`; los 975 temas con el título y la numeración del autor) da a cada tema un solo destino: un modelo, un escenario o variante de otro, o el
     motivo por el que no se simula. `main.py matriz --verificar` falla si un tema queda sin destino o con dos. La
     regresión y la inferencia causal viven en econometría y no se repiten en estadística; la probabilidad, en
     estadística y no en matemática; la dinámica de crecimiento, en macro.
  2. **Ningún modelo nuevo entra sin citas comprobadas.** `config.EXIGIR_FUENTES = True` en micro, econometría y mate
     (por `estilo.py`): `verificar` falla si un modelo no trae citas que `fuentes.py` encuentre en su hoja.
     `main.py pasaje` busca la hoja en la biblioteca, en solo lectura.
  3. **Verificar la base no basta.** `auditoria.py` (`main.py auditar`) mueve cada parámetro a sus extremos y prueba 40
     combinaciones: halló fallos que las 572 verificaciones de macro no veían (m32, m71, m72, m96), nueve parámetros que
     no movían nada (m54, m73, m78, m101–m104, m109, m113), 33 fórmulas que no se dibujaban y 128 solapes de etiquetas.
  4. **Las etiquetas se colocan por medida, no por estimación.** `graficos.py` mide la caja real del texto y las curvas
     densificadas; si la leyenda o la anotación no caben, amplía el eje. `auditar --figuras` mide el resultado dibujado.
  5. **Una sola traducción de fórmulas** (`mathtexto.py`) para las láminas, la app y el studio; antes había dos que
     no coincidían.
  6. **`disciplina.py` y `estilo.py`** evitan copiar el CLI y la paleta en cada disciplina nueva. Sus ids: `u` micro,
     `r` econometría, `x` matemática.
  7. **Candidatos a fusión en macro** (no hechos: es un cambio estructural y los ids son contrato): los episodios que
     repiten un aparato con otra calibración (m93 de m24, m95 de m12, m96 de m76, m82 y m92 de m19) y los casos de otro
     modelo (m27 de m26, m63 de m64). Van señalados en `macro/temario.yml`.

- **2026-11-24 · Los gráficos no se inventan: cada uno reproduce una figura publicada o sale de una ecuación citada.**
  Corrección del autor: citar la ecuación no basta, el gráfico también debe estar en la bibliografía.
  1. `base.FuenteGrafica` (en `Ficha.graficos`): «reproduce» (mismas curvas y mismos ejes que la figura, con su rótulo
     impreso, hoja y pasaje) o «deriva» (ninguna obra consultada la trae; cada curva sale de una ecuación numerada y se
     dice dónde se buscó). `fuentes.comprobar_grafico` lo comprueba y `auditar` da error sin él en las cinco disciplinas.
  2. La hoja se mira antes de programar, y las curvas se comprueban contra su ecuación en una verificación.
  3. Lo primero que falló la regla fueron dos gráficos de este mismo lote: u19 dibujaba beneficio contra cantidad y u20,
     valor presente contra descuento, formas que no están en la obra. Se rehicieron como las figuras 13.6 y 8.8 de Church y Ware.
  4. **Sin excepción y para todo** (el autor, el mismo día): cada `Ecuacion` lleva su hoja y su número impreso, y cada
     `Escenario`, la hoja que respalda el experimento (`fuentes.origen`); es ERROR en las cinco disciplinas. Un experimento
     que ninguna obra analiza se quita: salieron «más demanda» de u17 y «mercado grande» de u19, y u18 pasó del modelo
     de γ, que no estaba desarrollado en ninguna obra leída, al de λ de Coloma (2002, pp. 48-50).
  5. **Respaldar la idea no es traer la ecuación**: al revisar macro, 164 de 262 ecuaciones no tenían número impreso y varias eran
     formas reducidas del laboratorio (`fuga = κ·mov·(i* − i)`) con un pasaje que solo afirma el signo. `Ecuacion.relacion`
     lo hace explícito («literal», «algebra» con sus pasos, «propia») y «propia» es error. Ocho gráficos de macro bajaron de «reproduce» a «deriva».
  6. **Cotejar es mirar**: `main.py cotejo` pone la hoja del libro junto a lo que dibuja el modelo (en las salidas de cada disciplina, fuera
     de git por derechos de autor). Cotejando apareció una errata de la obra: Coloma (p. 50) imprime (a + c) en la elasticidad cruzada
     de Bertrand y la derivada numérica da (a − c); se usa la correcta y se dice en la ficha.
  7. Un «deriva» no es una segunda categoría cómoda: la matriz lo lista para revisarlo con el autor.

## La ventana

- **2026-12-23 · La calculadora cubre lo que se hacía en GeoGebra, y las hojas del autor viven en el repo** (pedido del autor: migrar sus
  `.ggb` y retirar el programa). Supera la lista de lo que quedaba fuera en la entrada siguiente.
  1. **El lenguaje tiene su módulo** (`servicios/lenguaje.py`): el texto pasa por `ast` con lista blanca y da objetos de SymPy; las órdenes de
     GeoGebra (`servicios/ordenes.py`) son funciones con nombre en español.
  2. **Los sistemas se resuelven por dos caminos**: base de Groebner triangular si es polinómico (halla las soluciones singulares) y Newton desde
     240 puntos si no. En una hoja migrada aparecen nueve puntos críticos donde GeoGebra guardó siete.
  3. **El 3D se proyecta y se pinta en un Canvas**, sin Qt3D: basta para superficies, planos, esferas y sólidos, y no suma dependencias.
  4. **Un botón de la hoja no corre código**: solo muestra, oculta, anima, centra, tira de nuevo o asigna un valor. Los guiones de un `.ggb` que
     hacen otra cosa se avisan al importar.
  5. **Importar compara**: cada objeto se contrasta con el valor que GeoGebra guardó, y se dice lo que no coincide (`servicios/importar_ggb.py`).
     Las 31 hojas migradas están en `hojas/`; se abren en «Mis hojas».
  Fuera, a sabiendas: el modo examen, GeoGebra Classroom, la realidad aumentada, el trazo a mano alzada, la demostración simbólica (se
  comprueba numéricamente) y los guiones de JavaScript.

- **2026-12-23 · La ventana suma una calculadora gráfica y herramientas sobre las curvas, tomadas de GeoGebra y LabPlot** (pedido del
  autor; la comparación función por función, en `datafw/docs/datafw-studio.md` §2.1).
  1. **La calculadora es una vista, no una disciplina**: no necesita modelo, no entra a `catalogo.json` y no lleva sello de validez. Explora; un
     resultado que se quiera enseñar se escribe como modelo, con su fuente y sus verificaciones (`docs/modelo-nuevo.md`).
  2. **El texto se traduce a SymPy por lista blanca sobre `ast`** (`studio/sim_app/servicios/calculadora.py`). `sympify` se descarta: evalúa el texto.
  3. **Dos clases de respuesta, dichas**: medir es numérico y usa el valor de los deslizadores; «Simbólico» es exacto y deja los parámetros
     como letras. Un cálculo simbólico que pasa de cuatro segundos se abandona y se dice.
  4. **Las medidas son pedidos, no resultados guardados**: se rehacen en cada cambio, así que se ve moverse un cruce al arrastrar un parámetro.
     Sobre el gráfico de un modelo salen de sus puntos dibujados, por interpolación; el equilibrio que declara el modelo sigue siendo el exacto.
  5. **Animar mueve el mismo deslizador que la persona** (260 ms por paso, por encima de los 150 del recálculo en vivo) y espera a un modelo lento.
  6. **SymPy entra a `requirements.txt`; SciPy no**: las quince distribuciones se calculan con mpmath, que llega con SymPy, y se prueban contra
     SciPy donde está instalado.
  Fuera, a sabiendas: 3D, lugar geométrico, hoja de cálculo, demostración automática, desigualdades sombreadas y herramientas a mano alzada.

- **2026-11-23 · El recorrido guiado entra en la ventana y pide predecir antes de ver.** La propuesta del autor traía
  una secuencia de 20 apartados y una plantilla fija; se evaluó con la bibliografía y se cambió así:
  1. **El orden es pregunta → supuestos → ecuaciones → derivación → curvas una a una → equilibrio → experimentos →
     límites.** Cada experimento tiene tres tiempos: predecir (↑, =, ↓), observar y explicar. Predecir es constructivo
     y mover un control es apenas activo (Chi y Wylie, 2014, pp. 222 y 224); la guía del GAISE pide predicciones antes
     de analizar (2016, p. 19). Por eso **el escenario no se ve hasta predecir** y una de las magnitudes, si la hay, es
     de las que no cambian.
  2. **No son 20 pantallas obligatorias.** El GAISE advierte contra las actividades que llevan al alumno paso a paso por
     una lista de procedimientos (2016, p. 19): el selector del pie salta a cualquier paso, y los apartados que ya tienen
     vista propia (sensibilidad, comparación, diagnóstico) no se repiten. Los 20 apartados existen, repartidos entre
     Recorrido, Simulación, Comparación, Sensibilidad, Ficha y Verificaciones.
  3. **Los ejes no cambian dentro de un experimento** (base y escenario con los mismos límites): lo que se mueve en
     pantalla es lo que el modelo mueve.
  4. **Un solo punto de entrada**: `python3 main.py` abre el studio; «Recorrido» es la primera vista. La app de
     matplotlib (`main.py app` de cada disciplina) queda como herramienta técnica.
  5. **Parámetros → ecuaciones → curvas en la vista libre**: Simulación muestra las ecuaciones del modelo con los valores
     vigentes, dibujadas, y Comparación, todos los escenarios en una tabla. La propuesta de esconder los parámetros tras
     un «modo avanzado» se resuelve con las dos vistas: el recorrido plantea el experimento con solo lo que cambia;
     Simulación los muestra todos, por grupos.
  6. **Los rótulos de los puntos** van numerados (①②…) y su nombre en la línea de la leyenda cuando no caben:
     `GraficoXY` los dibuja siempre en el mismo sitio. La colocación automática dentro del componente es de
     `gui-comun` (pendiente, su repo).
  7. **Lo que queda por fundar**: el efecto de la simulación guiada (Rutten et al., 2012; D'Angelo et al., 2014; delMas
     et al., 1999) y los principios de diseño multimedia (Mayer, 2008) se vieron solo en fichas o resúmenes; las obras
     no tienen archivo en la biblioteca (`docs/pedagogia.md` §5). La decisión se apoya en lo leído.

- **2026-11-18 · Simuladores Studio toma su forma propia, el laboratorio, con los colores del tema y los avisos en
  Plasma.** El autor aprobó para los diez programas de la familia una forma propia cada uno, sin colores propios («el
  color que toman depende de mi tema personal de KDE») y con las notificaciones de KDE, no internas. La de este studio:
  1. **El catálogo por disciplina a la izquierda, las curvas en vivo al centro, los parámetros a la derecha** (ya
     estaban) y, **al pie, las verificaciones contra la teoría con su fuente** (`BandaVerificaciones.qml`): cuántas
     pasan y cuándo, la fuente contra la que se verifica (la procedencia que declara el modelo o, si no, su disciplina)
     y una fila por verificación con su resultado en color de estado; en una cita (`Ficha.fuentes`), su propia fuente.
     Va bajo el centro y los parámetros, no bajo el catálogo: es del modelo abierto. Se ve en las vistas del
     experimento (Simulación, Comparación, Sensibilidad); la lista completa sigue en Verificaciones (Ctrl+5) y
     Ctrl+Mayús+T la pliega. Antes las verificaciones eran solo una pestaña: el resultado se leía sin ver contra qué
     se validaba.
  2. **El equilibrio, marcado y dicho**: el punto del gráfico (el acento del tema, como antes) y, sobre él, «Equilibrio
     E» con las cifras de los dos ejes y las de la base. Solo cuando el modelo lo declara (`curvas()["equilibrio"]`): no
     se calcula un cruce que el modelo no afirma.
  3. **Cero colores, radios y tamaños propios**: la pastilla de validez de la cabecera pasa a `EtiquetaNivel` de
     gui-comun; la marca de la base en el deslizador pierde su radio y su ancho en píxeles. Las curvas siguen con los
     roles del tema (`PaletaCategorica.rol`, que conserva el sentido del color del modelo: la demanda azul, la oferta
     roja). La **figura académica** (Ctrl+G, matplotlib, fondo blanco, la paleta del laboratorio) **se conserva fija**:
     es el dato que se exporta al reporte y debe salir igual con cualquier tema, como resolvió Datafw en su §8.19.
  4. **Avisos**: los que no piden decisión ya iban a Plasma por `Mensajes` de la base; las **pistas** ante una acción
     imposible («Elige primero un modelo», por qué no se puede correr o aplicar, que un modelo lento se calcula en un
     hilo aparte) pasan a la barra de estado seis segundos (tipo `pista` en la señal `aviso`). El «NO VÁLIDO» de
     Simulación deja de ser un `InlineMessage`: es un estado, no un aviso, y va en una línea con el color de estado.
  5. **El cambio de claro a oscuro con la ventana abierta**: las fórmulas de la ficha se vuelven a dibujar con el color
     del texto nuevo (antes solo al abrir un modelo). `capturar.py --vivo` lo prueba aislado (`dbus-run-session`, HOME
     y kdeglobals temporales, `notifyChange` solo en ese bus) y detiene por su PID los servicios que ese bus activó.

- **2026-11-03 · La sensibilidad sigue al escenario y un modelo lento se calcula en un hilo, sin apagar el modo en vivo.**
  El barrido de la ventana mantiene los demás parámetros del escenario en edición y toma la derivada en su valor
  (`studio/sim_app/servicios/simulacion.py`); sin cambios es `base.sensibilidad` del motor, que no se tocó (contrato del
  CLI y de los pubs). Los 139 modelos del repo se midieron con `studio/medir.py` (la corrida del recálculo en vivo, con
  sus valores por omisión): solo e26 pasa de 400 ms (unos 410). En vez de apagarle el modo en vivo, su recálculo corre en
  un hilo aparte, de a uno, con un testigo por modelo: lo que llega de otro modelo o de valores ya cambiados no se
  pinta. Python no calcula más rápido en un hilo (el GIL): lo que se gana es que la ventana no se detenga.

- **2026-11-02 · Simuladores Studio es un laboratorio de simulación sobre `VentanaBase` de `gui-comun` 3.0
  (reingeniería de los diez studios, §3.8).** El diagnóstico, la distribución y sus doce decisiones (L1–L12) están en
  [`reingenieria.md`](reingenieria.md): el área central es el espacio de simulación y no una tabla; el gráfico es
  propio (Canvas) porque QuickCharts sitúa cada valor por su índice y obligaba a remuestrear las curvas; los colores
  del modelo se llevan a roles del tema; mover un parámetro recalcula en vivo cuando el modelo es rápido; y una corrida
  solo se presenta como válida si el modelo está verificado y sus números son finitos. Supera, en la distribución y en
  el gráfico, a la entrada siguiente (S1–S11 de `rediseno.md`); el resto de aquella sigue.

- **2026-11-02 · Simuladores Studio es un espacio de trabajo QML + Kirigami sobre `gui-comun` 2.6 (fase 5 de la
  modernización de la familia).** *Superada en la distribución y el gráfico por la entrada anterior.* El diseño y sus once decisiones (S1–S11) están en [`rediseno.md`](rediseno.md) §8:
  la tabla sale de `catalogo.json` y el modelo se importa al elegirlo; la navegación es por disciplina y por estado
  de verificación (un estado del studio, con la huella del archivo del modelo); F5 corre y lee con el motor en
  proceso y Ctrl+Intro escribe tras confirmar; un escenario propio es del studio, no del modelo; el gráfico en vivo es
  QuickCharts (`GuiComun.Grafico`, lo que el marco necesitó) y la figura académica sigue siendo la de matplotlib; las
  verificaciones dicen lo que el motor devuelve; un `.venv` del repo sobre el Python del sistema trae `matplotlib`
  (`requirements.txt`; PySide6 nunca); el laboratorio de muestra (`studio/muestra.py`) es lo que prueban y capturan.
  La ventana 1.x de Widgets (`ventana.py` y `pagina_modelo.py` de `studio/sim_app/`) se retira; se lee en la historia de git.

- **2026-11-02 · El motor registra un `matplotlib` vacío cuando no está (`navegador.preparar`), y el studio se apoya
  en eso.** Los `config.py` de las disciplinas importan `matplotlib` para el estilo de sus figuras; con el vacío
  cargan igual, así que correr y verificar un modelo funcionan con el Python del sistema. `graficos` (la figura
  académica) solo se importa cuando se pide, con el `.venv`.

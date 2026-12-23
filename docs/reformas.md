---
tipo: doc
estado: activo
forma: referencia
titulo: "Laboratorio de reformas: qué modelo y qué escenario sirven para comparar un régimen económico con sus reformas"
creado: 2026-12-23
---
# Laboratorio de reformas

Mapa de los modelos del catálogo que sirven para comparar, tema por tema, una situación de partida, una reforma
parcial y una alternativa más profunda. No añade un mecanismo nuevo al motor: un escenario sigue siendo otro valor de
los parámetros de un modelo (`Escenario` en `base.py`), y aquí solo se dice cuál mirar para cada pregunta.

## 1. Qué es y qué no es

- **Es una simulación.** Cada modelo calcula qué resulta de sus supuestos con los parámetros que se le dan. Los
  parámetros de base son los ejemplos de la obra que sustenta el modelo o valores ilustrativos; no describen al Perú
  ni a ningún sector, salvo donde la tabla dice de qué dato salen.
- **No es una estimación ni un pronóstico.** Ningún resultado de esta página puede citarse como «la reforma X
  recaudaría tanto» o «el bienestar subiría tanto». Lo que se puede citar es el sentido del efecto, la condición de la
  que depende y cuánto cambia el resultado al mover el parámetro de sensibilidad.
- **El dato real va por otro camino.** Si un escenario necesita una cifra del país (cuotas de mercado, recaudación,
  encuesta de hogares), primero se publica en datafw y después entra como valor de un parámetro, con su fuente.
- **Cada supuesto está en la ficha.** `main.py ficha <disciplina>/<id>` muestra supuestos, limitaciones y la obra de
  cada ecuación, con su página; `main.py verificar` comprueba las identidades y los ejemplos de la obra.

Cómo se corre un escenario y se mueve su sensibilidad:

```bash
cd micro && ../.venv/bin/python main.py simular u55 --escenario renta_del_recurso       # un escenario declarado
cd micro && ../.venv/bin/python main.py comparar u55 solo_regalia renta_del_recurso      # dos escenarios frente a la base
cd micro && ../.venv/bin/python main.py simular u55 --param p=160 --param psi=30         # otro valor de un parámetro
cd micro && ../.venv/bin/python main.py sensibilidad u55 --param p --magnitud "tasa efectiva media, AETR (%)"
```

## 2. Los escenarios, tema por tema

La columna «sensibilidad» nombra el parámetro que más cambia la conclusión y el rango en que el modelo lo admite.

### 2.1 Poder de mercado y defensa de la competencia

| situación | modelo | escenario | qué compara | sensibilidad |
|---|---|---|---|---|
| de partida | `micro/u52` | base (nueve empresas, HHI 2 087) | concentración de una industria con la forma de la banca | `r`, desigualdad de cuotas, 0,3 a 1 |
| de partida | `micro/u14` | base | monopolio sin regular: precio, Lerner y pérdida de eficiencia | `c`, costo marginal |
| reforma parcial | `micro/u52` | `fusion_lideres`, `fusion_pequenas` | control de fusiones: la misma operación sube el HHI en 1 542 o en 6 puntos según quién se fusiona | `k`, qué par se fusiona |
| reforma parcial | `micro/u14` | `precio_intermedio`, `coste_medio` | tope de precios por encima o en el costo medio | `theta`, 0 a 1 |
| reforma parcial | `micro/u40` | `minimo_competitivo` | salario mínimo frente a un empleador con poder de compra | `wmin` y `mono` |
| alternativa profunda | `micro/u17` | `entrada` | desconcentrar: de dos a diez empresas | `J`, 1 a 20 |
| alternativa profunda | `micro/u52` | `iguales`, `entrada` | la misma industria con empresas iguales o con cinco entrantes | `N` y `r` |

Dato disponible para calibrar: el estudio de datafw `concentracion-bancaria-y-previsional@v1` da las cuotas de la
banca y de las AFP; con ellas u52 calcula el HHI real, y su Lerner sigue siendo una simulación porque la elasticidad
`eps` no está estimada.

### 2.2 Rol empresarial del Estado y servicios en monopolio natural

| situación | modelo | escenario | qué compara | sensibilidad |
|---|---|---|---|---|
| de partida | `micro/u56` | base | concesión privada con regulador que deja una renta de 5 % frente a empresa pública con sobrecosto de 15 % | `theta` y `m` |
| reforma parcial | `micro/u56` | `regulador_debil` | la concesión cuando el regulador no logra acercar la tarifa al costo | `m`, 0 a 30 % |
| reforma parcial | `micro/u14` | `coste_medio` | regulación a costo medio sin fondos públicos | `f`, costo fijo |
| alternativa profunda | `micro/u56` | `publica_eficiente`, `publica_ineficiente` | empresa pública autofinanciada, sin sobrecosto o con 40 % | `theta`, 0 a 60 % |
| alternativa profunda | `micro/u56` | `tarifa_politica`, `costo_marginal_subsidiado`, `fondos_sin_costo` | empresa pública con tarifa por debajo del costo y déficit cubierto con impuestos | `lam`, 0 a 0,6, y `kappa` |

La conclusión de u56 es una condición, no un ganador: la empresa pública deja más bienestar que la concesión mientras
su sobrecosto no pase de un umbral que crece con la renta del concesionario (3,8 % de sobrecosto si la renta es 5 %;
8,9 % si es 10 %; 32,6 % si es 20 %, verificación «sobrecosto que empata»). El subsidio a una tarifa igual al costo
marginal solo conviene si el costo de los fondos públicos es menor que un umbral (0,167 con los parámetros de base).
Ni el sobrecosto ni la renta ni el costo de los fondos públicos están medidos: son los tres datos que harían falta.

### 2.3 Recursos naturales y reparto de su renta

| situación | modelo | escenario | qué compara | sensibilidad |
|---|---|---|---|---|
| de partida | `micro/u55` | base (regalía 3 %, renta 30 %) | reparto de la renta de un proyecto estilizado: el Estado recibe 43,0 % | `p`, precio, 60 a 250 |
| reforma parcial | `micro/u55` | `solo_regalia`, `regalia_precio_bajo` | subir la regalía sobre ventas: recauda desde el primer año, pesa más cuando el precio cae y sube el precio mínimo viable 13,6 % | `rho` y `p` |
| reforma parcial | `micro/u55` | `combinacion` | regalía moderada, impuesto a la renta y un impuesto a la renta del recurso de 20 % | `psi`, 0 a 60 % |
| alternativa profunda | `micro/u55` | `renta_del_recurso` | impuesto a la renta del recurso en vez de regalía: 56,6 % para el Estado y sube menos el precio mínimo viable | `psi` y `r` |
| alternativa profunda | `micro/u55` | `estado_socio` | participación estatal de 30 % en el proyecto | `s`, 0 a 60 % |
| contexto | `micro/u46` | `monopolio`, `interes_alto` | ritmo de extracción de un recurso agotable | `r` y `mono` |

El escenario `precio_alto` es la sensibilidad central: con el precio en 160 la regalía sola deja al Estado 21,7 % de
la renta y el impuesto a la renta del recurso, 52,8 %. El proyecto es inventado (diez unidades por año, quince años);
la carga efectiva de un régimen real depende de la ley de cada mina, que el modelo no tiene.

### 2.4 Tributación y distribución

| situación | modelo | escenario | qué compara | sensibilidad |
|---|---|---|---|---|
| de partida | `micro/u57` | base | mezcla con dos tercios de impuesto al consumo: carga por decil | `e`, caída de la proporción gastada, 0 a 0,4 |
| de partida | `micro/u57` | `solo_consumo` | toda la recaudación del consumo: la mezcla es regresiva respecto del ingreso | `e` |
| reforma parcial | `micro/u57` | `sube_el_consumo`, `sube_la_renta` | recaudar más por uno u otro impuesto | `v` y `t` |
| reforma parcial | `micro/u54` | `tasa_alta_45`, `exento_amplio` | cambiar la tabla del impuesto a la renta | `t2`, `exento` |
| alternativa profunda | `micro/u57` | `canje` | menos consumo y más renta con recaudación parecida | `v`, `t` y `E` |
| alternativa profunda | `micro/u54` | `tasa_plana`, `regresiva` | tasa única o tabla regresiva | `sigma`, desigualdad |
| contexto | `micro/u50` | `misma_elasticidad` | regla de Ramsey: cómo repartir la carga entre bienes | elasticidades |
| contexto | `micro/u02` | `subsidio`, `demanda_inelastica` | quién paga un impuesto en un mercado | `Ed`, `Es` |

La tasa efectiva de base del impuesto al consumo en u57 (7,3 % del gasto) es la que Haughton y Khandker dan para el
IGV del Perú en 2000; todo lo demás es sintético. La obra advierte, y el modelo lo reproduce, que el mismo impuesto es
proporcional si se mide contra el gasto y regresivo si se mide contra el ingreso.

### 2.5 Crecimiento, cambio estructural e inversión pública

| situación | modelo | escenario | qué compara | sensibilidad |
|---|---|---|---|---|
| de partida | `macro/m124` | `peru` | contabilidad del crecimiento del Perú de 1940 a 1990: el residuo es negativo | `alpha`, participación del capital |
| de partida | `macro/m122` | base | economía dual de Lewis: salario urbano atado al rural mientras hay trabajo excedente | `mu`, velocidad de la migración |
| reforma parcial | `macro/m29` | `mas_ahorro_mismo_destino` | más ahorro sube el nivel, no la tasa de crecimiento de largo plazo | `s` |
| reforma parcial | `macro/m122` | `mas_ahorro`, `migracion_lenta` | acumulación urbana más rápida o migración más costosa | `s`, `mu` |
| reforma parcial | `micro/u53` | `tasa_peru`, `sobrecosto`, `sin_externalidades` | un proyecto de inversión pública con la tasa social del Perú | `tsd`, 1 a 15 % |
| alternativa profunda | `macro/m31` | `gran_empuje`, `reforma_estructural` | salir de una trampa de pobreza con un empuje de capital o subiendo la productividad | `ayuda` frente a `umbral` |
| alternativa profunda | `mate/x29` | `transferencia`, `exportaciones_resto` | a quién llega una inyección de 100 según dónde entra | `c1`, `c2`, propensiones a gastar |
| contexto | `mate/x09` | `mas_alimentos` | encadenamientos de insumo-producto | coeficientes técnicos |

El cambio estructural con dos sectores ya estaba en el catálogo (m122, Lewis, con Acemoglu); no se añadió otro modelo.

### 2.6 Cómo se evaluaría después una reforma ya hecha

`econometria/r37` (control sintético) no simula una reforma: enseña con datos generados qué puede y qué no puede
concluir una evaluación de impacto (`sobreajuste`, `fuera_del_alcance`), y `econometria/r29` hace lo mismo con la
prueba de un quiebre en una regresión. Sirven para leer con cuidado los estudios empíricos que se citen.

## 3. Reglas para usar estas cifras en un documento

1. Se escribe «en la simulación» o «bajo estos supuestos», nunca «la reforma produciría».
2. Se cita el modelo por su id y el escenario por su nombre, con los parámetros que cambian.
3. Toda cifra va con su sensibilidad: el mismo resultado con el parámetro de la última columna en otro valor.
4. La obra que sustenta cada ecuación es la de la ficha del modelo, con su página; esta página no añade fuentes.
5. Una cifra del país entra solo si está publicada en datafw, y se dice cuál.

## 4. Lo que no se puede simular todavía

| tema | por qué | qué haría falta |
|---|---|---|
| regulador con información asimétrica (Laffont y Tirole) | Tirole está en la biblioteca solo como ficha | el archivo de la obra |
| privatización frente a empresa pública con evidencia | Megginson y Netter, solo como ficha | el archivo; y es evidencia empírica, no un modelo |
| maldición de los recursos | Sachs y Warner, solo como ficha | el archivo; el crecimiento con recursos naturales no está en el catálogo |
| descomposición del crecimiento de la productividad entre sectores | las obras de la CEPAL con archivo no traen la fórmula | una obra con la descomposición escrita |
| incidencia con respuesta de conducta, evasión e informalidad | Haughton y Khandker tratan solo el efecto de primera vuelta | una obra de imposición óptima con archivo |
| incidencia y concentración con datos del Perú | es un estudio de datos | la encuesta de hogares y las cuotas en datafw |
| equilibrio general computable | no hay obra con archivo ni matriz de contabilidad social del país | la matriz en datafw y un manual con archivo |

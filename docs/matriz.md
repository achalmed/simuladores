---
tipo: doc
estado: activo
forma: referencia
titulo: "Matriz de temas: el destino de cada tema del autor y de los temarios"
---
# Matriz de temas

<!-- GENERADO por main.py matriz --aplicar desde docs/temas.yml y los temario.yml; no editar -->

Cada tema de las listas del autor (2026-11-23, con su numeración) tiene un destino: un modelo, un escenario o variante de otro modelo, o el
motivo por el que no se simula. El estado lo dice el disco y el sustento, las citas del modelo, que `fuentes.py` comprueba contra la edición;
mientras no hay modelo, se listan las obras candidatas de Calibre.

| disciplina | temas del autor | no se simulan | cubiertos hoy | modelos previstos | hechos | con citas | con origen completo | pendientes |
|---|---|---|---|---|---|---|---|---|
| econometria | 263 | 19 | 239 | 43 | 42 | 42 | 42 | 1 |
| estadistica | 239 | 7 | 229 | 82 | 77 | 77 | 77 | 5 |
| macro | 115 | 0 | 115 | 124 | 124 | 124 | 124 | 0 |
| mate | 220 | 20 | 200 | 29 | 29 | 29 | 29 | 0 |
| micro | 138 | 4 | 134 | 54 | 54 | 54 | 54 | 0 |

## econometria

### I · Regresión lineal y geometría de MCO

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| r01 | MCO: ecuaciones normales, proyección y R² | hecho | estadistica 131–132, 135; econometria 13, 15–29; mate 211–213 | Greene (2011, p. 27); Greene (2011, p. 28); Davidson (2007, p. 61); Hansen (2015, p. 65); Hansen (2015, p. 61); Hansen (2015, p. 76) | reproduce Figure 2.4, Wooldridge (2016, p. 28) | 1 | econometria-i 1.2; econometria-i 1.3; econometria-i 1.4; econometria-i 3.1; econometria-ii 1.2; estadistica-para-economistas 6.2; estadistica 7.3 |
| r02 | Frisch-Waugh-Lovell y coeficiente parcial | hecho | estadistica 127, 133–134; econometria 56–57 | Greene (2011, p. 33); Greene (2011, p. 34); Wooldridge (2016, p. 69); Hansen (2015, p. 70) | se deriva de (3.22), Wooldridge (2016, p. 69) | 1 | econometria-i 1.4; estadistica-para-economistas 6.4 |

### II · Propiedades e inferencia

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| r03 | Gauss-Markov: MCO frente a otros estimadores lineales | hecho | econometria 12, 31, 37–39, 41–43 | Greene (2011, p. 60); Wooldridge (2016, p. 90); Hansen (2015, p. 91); Greene (2011, p. 71); Gujarati y Porter (2010, p. 71); Greene (2011, p. 265) | reproduce FIGURA 3.7, Gujarati y Porter (2010, p. 72) | 1 | econometria-i 2.1; econometria-i 2.3 |
| r04 | Consistencia y normalidad asintótica | hecho | econometria 36, 40, 45–46 | Wooldridge (2016, p. 156); Wooldridge (2016, p. 151); Greene (2011, p. 67) | reproduce Figure 5.1, Wooldridge (2016, p. 151) | 1 | econometria-i 2.2 |
| r05 | Inferencia: cobertura, tamaño y potencia de t y F | hecho | econometria 44, 47–55 | Wooldridge (2016, p. 110); Stock y Watson (2012, p. 56); Davidson (2007, p. 170); Hansen (2015, p. 109); Greene (2011, p. 111) | reproduce Figure 4.10, Davidson (2007, p. 171) | 1 | econometria-i 3.3 |

### III · Especificación

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| r06 | Variable omitida | hecho | econometria 33, 58, 69, 75, 108 | Greene (2011, p. 56); Wooldridge (2016, p. 79); Wooldridge (2016, p. 78) | se deriva de (3.45), Wooldridge (2016, p. 79) | 1 | econometria-i 4.4 |
| r07 | Error de medición y atenuación | hecho | econometria 74, 110 | Greene (2011, p. 99); Wooldridge (2016, p. 291); Wooldridge (2016, p. 480); Cameron y Trivedi (2005, p. 907) | se deriva de (9.33), Wooldridge (2016, p. 291) | 1 | — |
| r08 | Forma funcional y RESET | hecho | estadistica 142–143, 152; econometria 30, 62–68, 70, 76 | Gujarati y Porter (2010, p. 480); Wooldridge (2016, p. 277); Wooldridge (2016, p. 278); Davidson (2007, p. 643) | reproduce FIGURA 13.2, Gujarati y Porter (2010, p. 480) | 1 | econometria-i 4.4 |
| r09 | Selección de modelos: AIC y BIC | hecho | estadistica 136; econometria 71–73, 77–78 | Brooks (2008, p. 233); Greene (2011, p. 139); Greene (2011, p. 140); Brooks (2008, p. 232); Cameron y Trivedi (2005, p. 279) | se deriva de (5.125), Brooks (2008, p. 233) | 1 | econometria-i 2.3 |
| r10 | Multicolinealidad y VIF | hecho | estadistica 147; econometria 32, 79–85 | Wooldridge (2016, p. 86); Wooldridge (2016, p. 85); Gujarati y Porter (2010, p. 328); Gujarati y Porter (2010, p. 321) | reproduce Figure 3.1, Wooldridge (2016, p. 84) | 1 | econometria-i 3.2 |
| r11 | Variables binarias, interacciones y cambio estructural | hecho | estadistica 140–141; econometria 59–61 | Wooldridge (2016, p. 219); Wooldridge (2016, p. 208); Wooldridge (2016, p. 223); Gujarati y Porter (2010, p. 287) | reproduce Figure 7.2, Wooldridge (2016, p. 219) | 1 | econometria-i 3.4 |

### IV · Perturbaciones no esféricas

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| r12 | Heterocedasticidad: errores robustos, Breusch-Pagan y White | hecho | estadistica 145; econometria 34, 86–91 | Wooldridge (2016, p. 245); Wooldridge (2016, p. 251); Greene (2011, p. 272); Greene (2011, p. 268); Greene (2011, p. 275) | reproduce Figure 4.2, Brooks (2008, p. 132) | 1 | econometria-i 4.1 |
| r13 | MCG, mínimos cuadrados ponderados y factibles | hecho | econometria 92–94 | Wooldridge (2016, p. 256); Wooldridge (2016, p. 260); Greene (2011, p. 264); Greene (2011, p. 265); Hansen (2015, p. 218) | reproduce Figure C.2, Wooldridge (2016, p. 679) | 1 | econometria-i 4.3; econometria-ii 1.3 |
| r14 | Autocorrelación: Durbin-Watson, HAC y Cochrane-Orcutt | hecho | estadistica 146; econometria 35, 95–105 | Wooldridge (2016, p. 373); Wooldridge (2016, p. 389); Greene (2011, p. 923); Wooldridge (2016, p. 390) | reproduce Figure 4.4, Brooks (2008, p. 142); reproduce Figure 4.6, Brooks (2008, p. 143); reproduce Figure 4.8, Brooks (2008, p. 144) | 1 | econometria-i 4.3 |

### V · Endogeneidad e instrumentos

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| r15 | Simultaneidad: identificar oferta y demanda | hecho | econometria 11, 14, 106–107, 109, 111–113; mate 217 | Greene (2011, p. 316); Wooldridge (2016, p. 505); Stock y Watson (2012, p. 307); Stock y Watson (2012, p. 306); Greene (2011, p. 326); Wooldridge (2016, p. 504) | reproduce Figure 8.1, Greene (2011, p. 229) | 1 | econometria-i 1.1; econometria-i 4.2; microeconometria-aplicada 2.1 |
| r16 | Variables instrumentales, 2SLS y LATE | hecho | estadistica 222; econometria 114–119, 121–124, 226; mate 216 | Sheppard (2013, p. 189); Wooldridge (2016, p. 465); Stock y Watson (2012, p. 304); Wooldridge (2016, p. 470); Hansen (2015, p. 300); Cameron y Trivedi (2005, p. 113); Stock y Watson (2012, p. 306); Wooldridge (2016, p. 484) | reproduce Figure 3.5, Sheppard (2013, p. 190) | 1 | econometria-ii 1.6 |
| r17 | Instrumentos débiles y Anderson-Rubin | hecho | econometria 120, 125–127 | Stock y Watson (2012, p. 317); Stock y Watson (2012, p. 335); Greene (2011, p. 336); Wooldridge (2016, p. 478); Stock y Watson (2012, p. 319); Wooldridge (2016, p. 471); Cameron y Trivedi (2005, p. 105) | se deriva de (8.45), Davidson (2007, p. 326) | 1 | econometria-ii 1.6 |

### VI · Verosimilitud y momentos

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| r18 | Método generalizado de momentos, Sargan y Hansen | hecho | econometria 128–133; mate 215 | Greene (2011, p. 460); Greene (2011, p. 470); Hansen (2015, p. 283) | se deriva de s. n., ejemplo 13.5, Greene (2011, p. 461) | 1 | econometria-ii 1.5 |
| r19 | Máxima verosimilitud y la trinidad Wald, RV y LM | hecho | estadistica 160; econometria 134–142; mate 214 | Greene (2011, p. 526); Greene (2011, p. 532); Greene (2011, p. 529) | reproduce FIGURE 14.2, Greene (2011, p. 525) | 1 | econometria-ii 1.4 |

### VII · Variable dependiente limitada

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| r20 | Logit y probit: efectos marginales | hecho | econometria 143–147 | Greene (2011, p. 696); Greene (2011, p. 695); Greene (2011, p. 673); Greene (2011, p. 594) | reproduce FIGURE 17.2, Greene (2011, p. 696) | 1 | microeconometria-aplicada 1.1 |
| r21 | Tobit: censura y truncamiento | hecho | econometria 148–150 | Cameron y Trivedi (2005, p. 531); Cameron y Trivedi (2005, p. 538); Cameron y Trivedi (2005, p. 536) | reproduce Figure 16.1, Cameron y Trivedi (2005, p. 531) | 1 | microeconometria-aplicada 1.4 |
| r22 | Selección muestral: Heckman | hecho | econometria 151–152 | Cameron y Trivedi (2005, p. 549); Adams (2020, p. 143); Cameron y Trivedi (2005, p. 551) | se deriva de (16.37), Cameron y Trivedi (2005, p. 549) | 1 | microeconometria-aplicada 1.5 |
| r54 | Supervivencia y duración | hecho | — | Cameron y Trivedi (2005, p. 616); Cameron y Trivedi (2005, p. 585); Cameron y Trivedi (2005, p. 611); Cameron y Trivedi (2005, p. 583); Wooldridge (2010, p. 1003) | se deriva de (18.14), Cameron y Trivedi (2005, p. 616) | 2 | microeconometria-aplicada 4.1; microeconometria-aplicada 4.2 |
| r55 | Elección multinomial y ordenada | hecho | — | Cameron y Trivedi (2005, p. 500); Greene (2011, p. 788); Cameron y Trivedi (2005, p. 493); Greene (2011, p. 790) | se deriva de (15.11), Cameron y Trivedi (2005, p. 500) | 2 | microeconometria-aplicada 1.3 |

### VIII · Datos de panel

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| r23 | Panel: agrupado, entre, efectos fijos y aleatorios; Hausman | hecho | econometria 153–160; mate 220 | Croissant (2018, p. 43); Croissant (2018, p. 41); Croissant (2018, p. 44) | reproduce Figure 2.1, Croissant (2018, p. 43) | 1 | microeconometria-aplicada 2.2 |
| r24 | Errores agrupados (clúster) | hecho | econometria 161 | Cameron y Trivedi (2005, p. 836); Cameron y Trivedi (2005, p. 837); Wooldridge (2010, p. 886) | se deriva de s. n., Cameron y Trivedi (2005, p. 836) | 1 | — |
| r25 | Panel dinámico: sesgo de Nickell y Arellano-Bond | hecho | econometria 162–164 | Croissant (2018, p. 163); Croissant (2018, p. 165); Baltagi (2005, p. 141); Baltagi (2005, p. 142); Baltagi (2005, p. 136) | se deriva de s. n., Croissant (2018, p. 165) | 2 | microeconometria-aplicada 2.3 |

### IX · Series de tiempo

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| r26 | Raíz unitaria: Dickey-Fuller, PP y KPSS | hecho | econometria 165–169, 175–177, 186; mate 219 | Davidson (2007, p. 609); Enders (2015, p. 236); Greene (2011, p. 949) | reproduce Figure 14.2, Davidson (2007, p. 609) | 1 | econometria-ii 2.1 |
| r27 | Regresión espuria, cointegración y corrección de errores | hecho | estadistica 206; econometria 178–182 | Enders (2015, p. 349); Enders (2015, p. 196); Enders (2015, p. 362); Enders (2015, p. 392); Davidson (2007, p. 601) | reproduce FIGURE 6.1, Enders (2015, p. 349) | 1 | econometria-ii 2.2 |
| r28 | VAR, SVAR, impulso-respuesta y causalidad de Granger | hecho | estadistica 205; econometria 183–185 | Enders (2015, p. 297); Enders (2015, p. 296); Enders (2015, p. 305) | reproduce FIGURE 5.7, Enders (2015, p. 297) | 1 | econometria-ii 2.2 |
| r29 | Cambio estructural: Chow, Zivot-Andrews y Bai-Perron | hecho | econometria 187–189 | Stock y Watson (2012, p. 406); Enders (2015, p. 106); Enders (2015, p. 469); Romero Aguilar (2020, p. 34) | reproduce FIGURA 14.5, Stock y Watson (2012, p. 406) | 2 | — |

### X · Volatilidad y pronóstico

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| r30 | ARCH, GARCH y asimetría (EGARCH, TGARCH) | hecho | econometria 190–195 | Sheppard (2013, p. 432); Sheppard (2013, p. 444); Sheppard (2013, p. 424) | reproduce Figure 7.4, Sheppard (2013, p. 432) | 1 | econometria-ii 2.5; finanzas-iii 2.5 |
| r31 | Evaluación de pronósticos | hecho | estadistica 207; econometria 196–197 | Stock y Watson (2012, p. 410); Enders (2015, p. 62); Enders (2015, p. 83); Enders (2015, p. 95) | reproduce FIGURA 14.6, Stock y Watson (2012, p. 410) | 2 | — |

### XI · Econometría espacial

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| r32 | Modelos SAR, SEM y SDM: efectos directos e indirectos | hecho | estadistica 212; econometria 198, 201–206 | Quintana Romero (s.f., p. 360); Quintana Romero (2022, p. 140); Quintana Romero (2022, p. 141); Quintana Romero (s.f., p. 381); Croissant (2018, p. 256) | se deriva de s. n., Quintana Romero (2022, p. 140) | 2 | — |

### XII · Inferencia causal

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| r33 | Resultados potenciales: ATE, ATT y aleatorización | hecho | estadistica 215–216; econometria 207–209, 211–214 | Adams (2020, p. 78); Wooldridge (2010, p. 907); Lee (2007, p. 24) | reproduce FIGURE 4.1, Adams (2020, p. 78) | 1 | microeconometria-aplicada 3.1; microeconometria-aplicada 3.2; economia-del-desarrollo 6.2 |
| r34 | Emparejamiento, puntaje de propensión, IPW y doble robustez | hecho | estadistica 219–220; econometria 215–218 | Gertler et al. (2017, p. 162); Wooldridge (2010, p. 930); Wooldridge (2010, p. 911) | reproduce Gráfico 8.2, Gertler et al. (2017, p. 162) | 1 | microeconometria-aplicada 3.3 |
| r35 | Diferencias en diferencias, tendencias paralelas, estudio de eventos y triple diferencia | hecho | estadistica 221; econometria 219–222 | Gertler et al. (2017, p. 146); Gertler et al. (2017, p. 151); Wooldridge (2010, p. 151) | reproduce Gráfico 7.1, Gertler et al. (2017, p. 146); reproduce Gráfico 7.2, Gertler et al. (2017, p. 151) | 1 | microeconometria-aplicada 3.4; microeconometria-aplicada 3.9 |
| r36 | Regresión discontinua nítida y difusa | hecho | estadistica 223; econometria 223–225 | Cameron y Trivedi (2005, p. 880); Cameron y Trivedi (2005, p. 881); Wooldridge (2010, p. 958); INFOX (2020, p. 15) | reproduce Figure 25.1, Cameron y Trivedi (2005, p. 880) | 1 | microeconometria-aplicada 3.5; microeconometria-aplicada 3.6 |
| r37 | Control sintético | hecho | estadistica 224; econometria 227 | Daza (2020, p. 7); Adams (2020, p. 252); Daza (2020, p. 18); Cozzubo (2020, p. 53) | reproduce Ventas de cigarrillos per-capita: California vs. California Sintético, Daza (2020, p. 7) | 2 | microeconometria-aplicada 3.8 |

### XIII · Aprendizaje automático causal

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| r38 | Doble aprendizaje automático y ajuste cruzado; heterogeneidad | pendiente | econometria 228, 235–238 | candidatas: Calibre 9795 | — | 2 | economia-computacional 6.3 |

### XIV · Econometría bayesiana

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| r39 | Regresión bayesiana: previa, posterior y contracción | hecho | econometria 239–241, 244 | Koop (s.f., p. 29); Koop (s.f., p. 28); Koop (s.f., p. 21) | reproduce Figure 2.1, Koop (s.f., p. 29) | 1 | econometria-ii 3.1; econometria-ii 3.2; econometria-ii 3.3 |
| r40 | VAR bayesiano con previa de Minnesota | hecho | econometria 243 | LeSage (1999, p. 126); LeSage (1999, p. 139); LeSage (1999, p. 137); Enders (2015, p. 289); Enders (2015, p. 291); LeSage (1999, p. 129) | se deriva de (5.21), LeSage (1999, p. 139) | 2 | econometria-ii 3.5 |

### XV · Aplicaciones al Perú

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| r41 | La ley de Okun en Lima Metropolitana (datos de la obra; enlaza macro m15) | hecho | econometria 248 | Garavito Masalías (2019, p. 18); Garavito Masalías (2019, p. 4); Garavito Masalías (2019, p. 6); Garavito Masalías (2019, p. 20); Garavito Masalías (2019, p. 17) | se deriva de (9), Garavito Masalías (2019, p. 18) | 2 | — |

### Los 263 temas del autor, uno a uno

| n.º | tema | destino |
|---|---|---|
| 1 | ¿Qué es la econometría? | no se simula: historia o concepto: va en el contexto de las fichas, no es un simulador |
| 2 | Economía + matemática + estadística | no se simula: historia o concepto: va en el contexto de las fichas, no es un simulador |
| 3 | Evolución histórica de la econometría | no se simula: historia o concepto: va en el contexto de las fichas, no es un simulador |
| 4 | Tinbergen y los primeros modelos macroeconométricos | no se simula: historia o concepto: va en el contexto de las fichas, no es un simulador |
| 5 | Frisch y la formalización de la econometría | no se simula: historia o concepto: va en el contexto de las fichas, no es un simulador |
| 6 | Teoría económica vs. evidencia empírica | no se simula: historia o concepto: va en el contexto de las fichas, no es un simulador |
| 7 | Modelo económico | no se simula: historia o concepto: va en el contexto de las fichas, no es un simulador |
| 8 | Modelo matemático | no se simula: historia o concepto: va en el contexto de las fichas, no es un simulador |
| 9 | Modelo estadístico | no se simula: historia o concepto: va en el contexto de las fichas, no es un simulador |
| 10 | Modelo econométrico | no se simula: historia o concepto: va en el contexto de las fichas, no es un simulador |
| 11 | Variables endógenas y exógenas | econometria/r15 |
| 12 | Parámetros y estimadores | econometria/r03 |
| 13 | Error aleatorio | econometria/r01 |
| 14 | Identificación | econometria/r15 |
| 15 | Regresión lineal simple | econometria/r01 |
| 16 | Interpretación económica de β₁ | econometria/r01 |
| 17 | Regresión poblacional | econometria/r01 |
| 18 | Regresión muestral | econometria/r01 |
| 19 | Función de regresión poblacional | econometria/r01 |
| 20 | Función de regresión muestral | econometria/r01 |
| 21 | Método de Mínimos Cuadrados Ordinarios | econometria/r01 |
| 22 | Derivación matemática de MCO | econometria/r01 |
| 23 | Forma matricial | econometria/r01 |
| 24 | Solución MCO | econometria/r01 |
| 25 | Interpretación geométrica de MCO | econometria/r01 |
| 26 | Proyección ortogonal | econometria/r01 |
| 27 | Espacio columna de X | econometria/r01 |
| 28 | Residuos | econometria/r01 |
| 29 | Valores ajustados | econometria/r01 |
| 30 | Linealidad | econometria/r08 |
| 31 | Muestreo aleatorio | econometria/r03 |
| 32 | Ausencia de colinealidad perfecta | econometria/r10 |
| 33 | Media condicional cero | econometria/r06 |
| 34 | Homocedasticidad | econometria/r12 |
| 35 | No autocorrelación | econometria/r14 |
| 36 | Normalidad | econometria/r04 |
| 37 | Teorema de Gauss-Markov | econometria/r03 |
| 38 | BLUE | econometria/r03 |
| 39 | Insesgadez | econometria/r03 |
| 40 | Consistencia | econometria/r04 |
| 41 | Eficiencia | econometria/r03 |
| 42 | Varianza del estimador | econometria/r03 |
| 43 | Error estándar | econometria/r03 |
| 44 | Distribución de β̂ | econometria/r05 |
| 45 | Teorema central del límite | econometria/r04 |
| 46 | Inferencia asintótica | econometria/r04 |
| 47 | Intervalos de confianza | econometria/r05 |
| 48 | Pruebas de hipótesis | econometria/r05 |
| 49 | Prueba t | econometria/r05 |
| 50 | Prueba F | econometria/r05 |
| 51 | Pruebas de restricciones lineales | econometria/r05 |
| 52 | Pruebas de significancia individual | econometria/r05 |
| 53 | Significancia conjunta | econometria/r05 |
| 54 | Valor-p | econometria/r05 |
| 55 | Potencia estadística | econometria/r05 |
| 56 | Modelo multivariado | econometria/r02 |
| 57 | Interpretación ceteris paribus | econometria/r02 |
| 58 | Variables de control | econometria/r06 |
| 59 | Variables dummy | econometria/r11 |
| 60 | Variables categóricas | econometria/r11 |
| 61 | Interacciones | econometria/r11 |
| 62 | Efectos no lineales | econometria/r08 |
| 63 | Polinomios | econometria/r08 |
| 64 | Logaritmos | econometria/r08 |
| 65 | Elasticidades | econometria/r08 |
| 66 | Modelos log-log | econometria/r08 |
| 67 | Modelos log-level | econometria/r08 |
| 68 | Modelos level-log | econometria/r08 |
| 69 | Variables omitidas | econometria/r06 |
| 70 | Forma funcional incorrecta | econometria/r08 |
| 71 | Variables irrelevantes | econometria/r09 |
| 72 | Sobreajuste | econometria/r09 |
| 73 | Subajuste | econometria/r09 |
| 74 | Error de medición | econometria/r07 |
| 75 | Sesgo de especificación | econometria/r06 |
| 76 | Prueba RESET | econometria/r08 |
| 77 | Comparación de modelos | econometria/r09 |
| 78 | Criterios AIC/BIC | econometria/r09 |
| 79 | Multicolinealidad perfecta | econometria/r10 |
| 80 | Multicolinealidad imperfecta | econometria/r10 |
| 81 | Consecuencias | econometria/r10 |
| 82 | VIF | econometria/r10 |
| 83 | Condición numérica | econometria/r10 |
| 84 | Diagnóstico | econometria/r10 |
| 85 | Soluciones | econometria/r10 |
| 86 | Concepto | econometria/r12 |
| 87 | Consecuencias para MCO | econometria/r12 |
| 88 | Breusch-Pagan | econometria/r12 |
| 89 | White | econometria/r12 |
| 90 | Goldfeld-Quandt | econometria/r12 |
| 91 | Errores estándar robustos | econometria/r12 |
| 92 | GLS | econometria/r13 |
| 93 | WLS | econometria/r13 |
| 94 | FGLS | econometria/r13 |
| 95 | Concepto | econometria/r14 |
| 96 | AR(1) | econometria/r14 |
| 97 | MA(1) | econometria/r14 |
| 98 | ARMA | econometria/r14 |
| 99 | Durbin-Watson | econometria/r14 |
| 100 | Breusch-Godfrey | econometria/r14 |
| 101 | Consecuencias | econometria/r14 |
| 102 | Errores estándar HAC | econometria/r14 |
| 103 | Newey-West | econometria/r14 |
| 104 | GLS | econometria/r14 |
| 105 | Cochrane-Orcutt | econometria/r14 |
| 106 | Exogeneidad | econometria/r15 |
| 107 | Endogeneidad | econometria/r15 |
| 108 | Variables omitidas | econometria/r06 |
| 109 | Causalidad inversa | econometria/r15 |
| 110 | Error de medición | econometria/r07 |
| 111 | Simultaneidad | econometria/r15 |
| 112 | Consecuencias para MCO | econometria/r15 |
| 113 | Sesgo y inconsistencia | econometria/r15 |
| 114 | Instrumentos | econometria/r16 |
| 115 | Relevancia | econometria/r16 |
| 116 | Exogeneidad | econometria/r16 |
| 117 | Exclusión | econometria/r16 |
| 118 | IV | econometria/r16 |
| 119 | 2SLS | econometria/r16 |
| 120 | Weak instruments | econometria/r17 |
| 121 | Hausman | econometria/r16 |
| 122 | Durbin-Wu-Hausman | econometria/r16 |
| 123 | LATE | econometria/r16 |
| 124 | Interpretación causal | econometria/r16 |
| 125 | Instrumentos débiles | econometria/r17 |
| 126 | Anderson-Rubin | econometria/r17 |
| 127 | LIML | econometria/r17 |
| 128 | GMM | econometria/r18 |
| 129 | Momentos | econometria/r18 |
| 130 | Condiciones ortogonales | econometria/r18 |
| 131 | Sobreidentificación | econometria/r18 |
| 132 | Sargan | econometria/r18 |
| 133 | Hansen J | econometria/r18 |
| 134 | Verosimilitud | econometria/r19 |
| 135 | Log-verosimilitud | econometria/r19 |
| 136 | Score | econometria/r19 |
| 137 | Hessiano | econometria/r19 |
| 138 | Información de Fisher | econometria/r19 |
| 139 | MLE | econometria/r19 |
| 140 | Wald | econometria/r19 |
| 141 | Likelihood Ratio | econometria/r19 |
| 142 | Lagrange Multiplier | econometria/r19 |
| 143 | Modelo de probabilidad lineal | econometria/r20 |
| 144 | Logit | econometria/r20 |
| 145 | Probit | econometria/r20 |
| 146 | Odds ratio | econometria/r20 |
| 147 | Efectos marginales | econometria/r20 |
| 148 | Tobit | econometria/r21 |
| 149 | Censura | econometria/r21 |
| 150 | Truncamiento | econometria/r21 |
| 151 | Heckman | econometria/r22 |
| 152 | Selección muestral | econometria/r22 |
| 153 | Datos pooled | econometria/r23 |
| 154 | Panel balanceado | econometria/r23 |
| 155 | Panel no balanceado | econometria/r23 |
| 156 | Efectos fijos | econometria/r23 |
| 157 | Efectos aleatorios | econometria/r23 |
| 158 | Between estimator | econometria/r23 |
| 159 | Within estimator | econometria/r23 |
| 160 | Hausman | econometria/r23 |
| 161 | Clustered SE | econometria/r24 |
| 162 | Panel dinámico | econometria/r25 |
| 163 | Arellano-Bond | econometria/r25 |
| 164 | GMM para panel | econometria/r25 |
| 165 | Procesos estocásticos | econometria/r26 |
| 166 | Estacionariedad | econometria/r26 |
| 167 | Ruido blanco | econometria/r26 |
| 168 | Random walk | econometria/r26 |
| 169 | Tendencias | econometria/r26 |
| 170 | AR | estadistica/e199 |
| 171 | MA | estadistica/e199 |
| 172 | ARMA | estadistica/e199 |
| 173 | ARIMA | estadistica/e202 |
| 174 | SARIMA | estadistica/e202 |
| 175 | ADF | econometria/r26 |
| 176 | Phillips-Perron | econometria/r26 |
| 177 | KPSS | econometria/r26 |
| 178 | Cointegración | econometria/r27 |
| 179 | Engle-Granger | econometria/r27 |
| 180 | Johansen | econometria/r27 |
| 181 | ECM | econometria/r27 |
| 182 | VECM | econometria/r27 |
| 183 | VAR | econometria/r28 |
| 184 | SVAR | econometria/r28 |
| 185 | Causalidad de Granger | econometria/r28 |
| 186 | Raíces unitarias | econometria/r26 |
| 187 | Rupturas estructurales | econometria/r29 |
| 188 | Zivot-Andrews | econometria/r29 |
| 189 | Bai-Perron | econometria/r29 |
| 190 | Heterocedasticidad condicional | econometria/r30 |
| 191 | ARCH | econometria/r30 |
| 192 | GARCH | econometria/r30 |
| 193 | EGARCH | econometria/r30 |
| 194 | TGARCH | econometria/r30 |
| 195 | Volatilidad | econometria/r30 |
| 196 | Pronóstico | econometria/r31 |
| 197 | Forecast evaluation | econometria/r31 |
| 198 | Dependencia espacial | econometria/r32 |
| 199 | Autocorrelación espacial | estadistica/e209 |
| 200 | Moran's I | estadistica/e209 |
| 201 | SAR | econometria/r32 |
| 202 | SEM | econometria/r32 |
| 203 | SDM | econometria/r32 |
| 204 | Spatial Durbin | econometria/r32 |
| 205 | Spillovers | econometria/r32 |
| 206 | Efectos directos e indirectos | econometria/r32 |
| 207 | Contrafactual | econometria/r33 |
| 208 | Resultados potenciales | econometria/r33 |
| 209 | Rubin Causal Model | econometria/r33 |
| 210 | DAGs | estadistica/e217 |
| 211 | Tratamiento y control | econometria/r33 |
| 212 | ATT | econometria/r33 |
| 213 | ATE | econometria/r33 |
| 214 | ATU | econometria/r33 |
| 215 | Propensity Score | econometria/r34 |
| 216 | Matching | econometria/r34 |
| 217 | Inverse Probability Weighting | econometria/r34 |
| 218 | Doubly Robust Estimation | econometria/r34 |
| 219 | Diferencias en diferencias | econometria/r35 |
| 220 | Parallel trends | econometria/r35 |
| 221 | Event studies | econometria/r35 |
| 222 | Triple differences | econometria/r35 |
| 223 | Regression Discontinuity | econometria/r36 |
| 224 | Sharp RD | econometria/r36 |
| 225 | Fuzzy RD | econometria/r36 |
| 226 | Variables instrumentales | econometria/r16 |
| 227 | Synthetic Control | econometria/r37 |
| 228 | Predicción vs. causalidad | econometria/r38 (pendiente) |
| 229 | Regularización | estadistica/e229 |
| 230 | Ridge | estadistica/e229 |
| 231 | Lasso | estadistica/e229 |
| 232 | Elastic Net | estadistica/e229 |
| 233 | Random Forest | estadistica/e233 |
| 234 | Boosting | estadistica/e235 |
| 235 | Causal Forest | econometria/r38 (pendiente) |
| 236 | Double Machine Learning | econometria/r38 (pendiente) |
| 237 | Cross-fitting | econometria/r38 (pendiente) |
| 238 | Heterogeneous Treatment Effects | econometria/r38 (pendiente) |
| 239 | Modelos bayesianos | econometria/r39 |
| 240 | Priori económica | econometria/r39 |
| 241 | Posteriori | econometria/r39 |
| 242 | MCMC | estadistica/e170 |
| 243 | Bayesian VAR | econometria/r40 |
| 244 | Bayesian regression | econometria/r39 |
| 245 | Bayesian panel models | no se simula: falta obra con un panel jerárquico y sus ecuaciones; r40 cubre el VAR |
| 246 | PIB | macro/m97 |
| 247 | Inflación | macro/m99 |
| 248 | Desempleo | econometria/r41 |
| 249 | Pobreza | no se simula: falta obra: la biblioteca no trae para el Perú un ejercicio econométrico con sus datos que se pueda replicar; el de Okun en Lima es r41 |
| 250 | Educación | no se simula: falta obra: la biblioteca no trae para el Perú un ejercicio econométrico con sus datos que se pueda replicar; el de Okun en Lima es r41 |
| 251 | Inversión pública | macro/m106 |
| 252 | Empleo | no se simula: falta obra: la biblioteca no trae para el Perú un ejercicio econométrico con sus datos que se pueda replicar; el de Okun en Lima es r41 |
| 253 | Productividad | no se simula: falta obra: la biblioteca no trae para el Perú un ejercicio econométrico con sus datos que se pueda replicar; el de Okun en Lima es r41 |
| 254 | Tipo de cambio | macro/m102 |
| 255 | Tasas de interés | macro/m101 |
| 256 | Exportaciones | macro/m109 |
| 257 | Importaciones | no se simula: falta obra: la biblioteca no trae para el Perú un ejercicio econométrico con sus datos que se pueda replicar; el de Okun en Lima es r41 |
| 258 | Minería | macro/m112 |
| 259 | Agricultura | no se simula: falta obra: la biblioteca no trae para el Perú un ejercicio econométrico con sus datos que se pueda replicar; el de Okun en Lima es r41 |
| 260 | Gasto público | macro/m107 |
| 261 | Deuda pública | macro/m108 |
| 262 | Desigualdad | no se simula: falta obra: la biblioteca no trae para el Perú un ejercicio econométrico con sus datos que se pueda replicar; el de Okun en Lima es r41 |
| 263 | Desarrollo regional | no se simula: falta obra: la biblioteca no trae para el Perú un ejercicio econométrico con sus datos que se pueda replicar; el de Okun en Lima es r41 |

## estadistica

### I · Fundamentos: datos y medición

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e02 | Población y muestra | hecho | estadistica 2, 81 | Newbold et al. (2008, p. 50); Blitzstein y Hwang (2019, p. 467) | reproduce Figura 7.3, Newbold et al. (2008, p. 258) | — | estadistica 1.3 |
| e14 | Histograma y polígono de frecuencias (ancho de clase, Sturges) | hecho | estadistica 8–13 | Pérez López (s.f., p. 43); Pérez López (s.f., p. 44); Illowsky y Dean (2023, p. 76); Anderson y Sweeney (2012, p. 40) | reproduce Figure 2.5, Illowsky y Dean (2023, p. 77); reproduce Figura 2-11, Pérez López (s.f., p. 44); reproduce Figura 2-12, Pérez López (s.f., p. 45) | 1 | estadistica 2.3 |

### II · Estadística descriptiva

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e17 | Media aritmética | hecho | estadistica 17 | Newbold et al. (2008, p. 50); Blitzstein y Hwang (2019, p. 269) | se deriva de Theorem 6.1.4, Blitzstein y Hwang (2019, p. 269) | — | estadistica 2.5; estadistica 2.6; estadistica-para-economistas 2.1 |
| e18 | Mediana | hecho | estadistica 18 | Blitzstein y Hwang (2019, p. 269); Anderson y Sweeney (2012, p. 89) | se deriva de Theorem 6.1.4, Blitzstein y Hwang (2019, p. 269) | — | estadistica 2.7 |
| e19 | Moda | hecho | estadistica 19 | Anderson y Sweeney (2012, p. 89); Newbold et al. (2008, p. 51) | reproduce Figure 2.7, Diez et al. (2019, p. 52) | — | estadistica 2.8 |
| e20 | Media ponderada | hecho | estadistica 20 | Newbold et al. (2008, p. 64); Newbold et al. (2008, p. 66) | se deriva de (3.12), Newbold et al. (2008, p. 64) | — | — |
| e21 | Media geométrica | hecho | estadistica 21 | Newbold et al. (2008, p. 82); Pérez López (s.f., p. 77) | se deriva de (3.25), Newbold et al. (2008, p. 81) | — | — |
| e22 | Media armónica | hecho | estadistica 22 | Pérez López (s.f., p. 77); Pérez López (s.f., p. 80); Martínez Bencardino (2012, p. 116) | se deriva de fórmula de Foster, Pérez López (s.f., p. 80) | — | — |
| e23 | Cuartiles | hecho | estadistica 23 | Newbold et al. (2008, p. 56); Anderson y Sweeney (2012, p. 91) | reproduce FIGURA 3.5, Anderson y Sweeney (2012, p. 110) | — | estadistica 2.13 |
| e24 | Percentiles | hecho | estadistica 24 | Anderson y Sweeney (2012, p. 90); Spiegel et al. (2009, p. 84) | reproduce FIGURA 2.14, Mendenhall (2010, p. 77) | — | estadistica 2.13 |
| e25 | Deciles | hecho | estadistica 25 | Spiegel et al. (2009, p. 84); Haughton y Khandker (2009, p. 104) | reproduce Figure 6.2, Haughton y Khandker (2009, p. 109) | — | estadistica-para-economistas 2.6 |
| e26 | Rango | hecho | estadistica 26 | Newbold et al. (2008, p. 56); Blitzstein y Hwang (2019, p. 400) | se deriva de Theorem 8.6.3, Blitzstein y Hwang (2019, p. 400) | — | estadistica 2.9 |
| e27 | Varianza | hecho | estadistica 27 | Newbold et al. (2008, p. 58); Larsen y Marx (2011, p. 316) | se deriva de (3.6), Newbold et al. (2008, p. 57) | — | estadistica 2.10 |
| e28 | Desviación estándar | hecho | estadistica 28 | Newbold et al. (2008, p. 60); Anderson y Sweeney (2012, p. 104) | reproduce FIGURA 6.4, Anderson y Sweeney (2012, p. 241) | — | estadistica 2.11; estadistica-para-economistas 2.1 |
| e29 | Coeficiente de variación | hecho | estadistica 29 | Newbold et al. (2008, p. 61); Newbold et al. (2008, p. 61) | se deriva de (3.10), Newbold et al. (2008, p. 61) | — | estadistica 2.12 |
| e30 | Asimetría | hecho | estadistica 30 | Blitzstein y Hwang (2019, p. 273); Blitzstein y Hwang (2019, p. 275); Newbold et al. (2008, p. 53) | reproduce FIGURE 8.7, Blitzstein y Hwang (2019, p. 389) | — | estadistica 2.14 |
| e31 | Curtosis | hecho | estadistica 31 | Blitzstein y Hwang (2019, p. 275); Larsen y Marx (2011, p. 161) | reproduce FIGURE 6.4, Blitzstein y Hwang (2019, p. 272) | — | estadistica 2.14 |
| e32 | Medidas robustas | hecho | estadistica 32 | Diez et al. (2019, p. 59); Blitzstein y Hwang (2019, p. 269) | se deriva de Figure 2.12, Diez et al. (2019, p. 59) | — | — |
| e33 | Detección de atípicos | hecho | estadistica 15, 33 | Mendenhall (2010, p. 81); Diez et al. (2019, p. 58); Newbold et al. (2008, p. 52) | reproduce FIGURA 2.17, Mendenhall (2010, p. 81) | — | — |
| e242 | Tasas de crecimiento: simple, compuesta y logarítmica | hecho | mate 10–11 | Gujarati y Porter (2010, p. 163); Gujarati y Porter (2010, p. 161); Newbold et al. (2008, p. 82); Jiménez (2013, p. 36) | se deriva de (6.6.6), Gujarati y Porter (2010, p. 162); se deriva de (1.6), Tsay (2001, p. 5) | 2 | estadistica-para-economistas 2.4 |

### III · Probabilidad

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e34 | Experimentos aleatorios | hecho | estadistica 34 | Rincón (2013, p. 3); Rincón (2013, p. 29); Blitzstein y Hwang (2019, p. 469) | reproduce Figura 1.10, Rincón (2013, p. 29) | — | estadistica 3.1 |
| e35 | Espacio muestral | hecho | estadistica 35 | Rincón (2013, p. 5); Blitzstein y Hwang (2019, p. 8) | reproduce FIGURE 3.4, Blitzstein y Hwang (2019, p. 110) | — | estadistica 3.2 |
| e36 | Eventos | hecho | estadistica 36; mate 169 | Blitzstein y Hwang (2019, p. 24); Rincón (2013, p. 76) | se deriva de Theorem 1.6.2, Blitzstein y Hwang (2019, p. 24) | — | estadistica 3.2 |
| e37 | Probabilidad clásica | hecho | estadistica 37 | Blitzstein y Hwang (2019, p. 13); Rincón (2013, p. 18); Larsen y Marx (2011, p. 94) | reproduce FIGURE 1.5, Blitzstein y Hwang (2019, p. 13) | — | estadistica 3.1; estadistica-para-economistas 3.1 |
| e38 | Probabilidad frecuentista | hecho | estadistica 38 | Rincón (2013, p. 28); Larsen y Marx (2011, p. 100) | reproduce FIGURE 10.8, Blitzstein y Hwang (2019, p. 485) | — | estadistica 3.1 |
| e39 | Probabilidad condicional | hecho | estadistica 39–41; mate 176–177 | Blitzstein y Hwang (2019, p. 56); Blitzstein y Hwang (2019, p. 58); Wasserman (2003, p. 12) | se deriva de (1.5), Wasserman (2003, p. 12) | 1 | estadistica 3.4 |
| e42 | Técnicas de conteo: permutaciones y combinaciones | hecho | — | Blitzstein y Hwang (2019, p. 16); Blitzstein y Hwang (2019, p. 20); Larsen y Marx (2011, p. 74) | se deriva de Theorem 1.4.8, Blitzstein y Hwang (2019, p. 12) | 1 | estadistica 3.7 |
| e45 | Variable aleatoria | hecho | estadistica 42–48, 54; mate 120–121, 170–173 | Blitzstein y Hwang (2019, p. 121); Blitzstein y Hwang (2019, p. 215); Rincón (2013, p. 126) | reproduce FIGURE 3.8, Blitzstein y Hwang (2019, p. 121) | 1 | estadistica 4.1; estadistica-para-economistas 3.2 |

### IV · Distribuciones de probabilidad

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e50 | Bernoulli y binomial | hecho | estadistica 49–53 | Larsen y Marx (2011, p. 239); Larsen y Marx (2011, p. 242); Blitzstein y Hwang (2019, p. 182); Larsen y Marx (2011, p. 242); Larsen y Marx (2011, p. 226) | reproduce FIGURA 6.18, Mendenhall (2010, p. 237); se deriva de Theorem 4.8.3, Blitzstein y Hwang (2019, p. 182) | 1 | estadistica 5.1 |
| e55 | Exponencial | hecho | estadistica 55–57, 60 | Larsen y Marx (2011, p. 227); Blitzstein y Hwang (2019, p. 245); Blitzstein y Hwang (2019, p. 240); Larsen y Marx (2011, p. 271); Newbold et al. (2008, p. 232) | reproduce FIGURE 8.7, Blitzstein y Hwang (2019, p. 389); reproduce FIGURE 5.12, Blitzstein y Hwang (2019, p. 239) | 1 | — |
| e57 | Distribuciones conjuntas, marginales y covarianza | hecho | mate 116, 175 | Blitzstein y Hwang (2019, p. 339); Blitzstein y Hwang (2019, p. 309); Blitzstein y Hwang (2019, p. 308) | reproduce FIGURE 7.10, Blitzstein y Hwang (2019, p. 340) | 1 | estadistica-para-economistas 3.4; estadistica-para-economistas 3.5 |
| e58 | Normal | hecho | estadistica 58–59 | Larsen y Marx (2011, p. 239); Blitzstein y Hwang (2019, p. 236); Newbold et al. (2008, p. 215); Newbold et al. (2008, p. 217) | reproduce Figura 6.9, Newbold et al. (2008, p. 213) | 1 | estadistica 5.3; estadistica-para-economistas 4.1 |
| e61 | Chi-cuadrado | hecho | estadistica 61–63, 112 | Larsen y Marx (2011, p. 620); Blitzstein y Hwang (2019, p. 477); Blitzstein y Hwang (2019, p. 479); Larsen y Marx (2011, p. 390); Newbold et al. (2008, p. 417) | reproduce FIGURE 10.6, Blitzstein y Hwang (2019, p. 481); reproduce Figure 7.2.1, Larsen y Marx (2011, p. 387); reproduce FIGURA 11.1, Anderson y Sweeney (2012, p. 451); reproduce Figura 11.4, Newbold et al. (2008, p. 417) | 1 | estadistica 5.6 |

### V · Teoremas fundamentales

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e64 | Ley de los grandes números | hecho | estadistica 64–66, 68–71; mate 178 | Rincón (2013, p. 274); Wasserman (2003, p. 76); Blitzstein y Hwang (2019, p. 469); Blitzstein y Hwang (2019, p. 476) | reproduce FIGURE 10.2, Blitzstein y Hwang (2019, p. 468) | 1 | — |
| e67 | Teorema central del límite | hecho | estadistica 67, 90, 179; mate 179 | Wasserman (2003, p. 77); Blitzstein y Hwang (2019, p. 299); Larsen y Marx (2011, p. 246); Newbold et al. (2008, p. 258) | reproduce FIGURE 10.5, Blitzstein y Hwang (2019, p. 474) | — | estadistica 6.3; estadistica-para-economistas 4.3 |
| e71 | Método delta | hecho | — | Davidson (2007, p. 206); Davidson (2007, p. 206); Wasserman (2003, p. 79) | se deriva de (5.47), Davidson (2007, p. 205); se deriva de 5.14 Example, Wasserman (2003, p. 79) | 1 | — |

### VI · Muestreo

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e75 | Muestreo estratificado | hecho | estadistica 72–76 | Valdivieso Serrano (2021, p. 67); Valdivieso Serrano (2021, p. 105); Anderson y Sweeney (2012, p. 297); Fuller (2009, p. 21) | se deriva de (3.1), Valdivieso Serrano (2021, p. 64) | 1 | — |
| e79 | Sesgo de selección y no respuesta | hecho | estadistica 79–80 | Valdivieso Serrano (2021, p. 149); Cameron y Trivedi (2005, p. 46); Diez et al. (2019, p. 27) | se deriva de s. n., Valdivieso Serrano (2021, p. 148) | 1 | — |
| e80 | Error muestral y tamaño de muestra | hecho | estadistica 77–78, 89 | Anderson y Sweeney (2012, p. 331); Larsen y Marx (2011, p. 305); Newbold et al. (2008, p. 257) | se deriva de (8.7), Anderson y Sweeney (2012, p. 330) | 1 | — |

### VII · Inferencia estadística

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e86 | Insesgadez | hecho | estadistica 82–88, 91 | Wasserman (2003, p. 91); Larsen y Marx (2011, p. 331) | se deriva de ejemplo 5.7.1, Larsen y Marx (2011, p. 331) | 1 | estadistica 6.4 |
| e91 | Lógica del intervalo de confianza: qué cubre y qué no | hecho | estadistica 92–96 | Larsen y Marx (2011, p. 304); Wasserman (2003, p. 93) | reproduce FIGURA 8.9, Mendenhall (2010, p. 311) | 1 | estadistica 6.5 |

### VIII · Pruebas de hipótesis

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e99 | Errores tipo I y II | hecho | estadistica 97–108, 111 | Larsen y Marx (2011, p. 377); Larsen y Marx (2011, p. 367); Wasserman (2003, p. 157); Wasserman (2003, p. 158) | reproduce Figure 6.4.6, Larsen y Marx (2011, p. 371) | 1 | estadistica 6.7 |
| e103 | Pruebas múltiples y p-hacking | hecho | — | James et al. (2023, p. 559); James et al. (2023, p. 563); James et al. (2023, p. 564) | reproduce FIGURE 13.2, James et al. (2023, p. 561); reproduce FIGURE 13.6, James et al. (2023, p. 572) | 1 | — |
| e109 | Prueba t para dos muestras independientes (Welch) | hecho | estadistica 109–110 | Larsen y Marx (2011, p. 465); Larsen y Marx (2011, p. 467); Anderson y Sweeney (2012, p. 424) | reproduce Figure 9.2.1, Larsen y Marx (2011, p. 462) | 1 | estadistica 6.8 |
| e112 | ANOVA de un factor | hecho | estadistica 190 | Larsen y Marx (2011, p. 620); Anderson y Sweeney (2012, p. 527); Anderson y Sweeney (2012, p. 518); Larsen y Marx (2011, p. 602) | reproduce FIGURA 13.4, Anderson y Sweeney (2012, p. 517); se deriva de 12.A.3.2, Larsen y Marx (2011, p. 628) | 1 | estadistica 6.10 |

### IX · Pruebas no paramétricas

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e113 | Chi-cuadrado de bondad de ajuste | hecho | estadistica 113–115 | Anderson y Sweeney (2012, p. 475); Anderson y Sweeney (2012, p. 483) | reproduce FIGURE 10.5, Wasserman (2003, p. 160) | 1 | estadistica 6.9 |
| e117 | Mann-Whitney | hecho | estadistica 116–119 | Anderson y Sweeney (2012, p. 871); Anderson y Sweeney (2012, p. 875); Larsen y Marx (2011, p. 682) | reproduce FIGURA 19.5, Anderson y Sweeney (2012, p. 874); reproduce FIGURA 19.6, Anderson y Sweeney (2012, p. 878) | 1 | — |
| e121 | Kolmogórov-Smirnov y Lilliefors | hecho | estadistica 120–122, 144 | Wasserman (2003, p. 98); Knight (2002, sec. 9.3); Knight (2002, sec. 9.3) | reproduce FIGURE 7.1, Wasserman (2003, p. 98); reproduce Figure 9.2, Knight (2002, sec. 9.3); reproduce Figure 9.3, Knight (2002, sec. 9.3) | 1 | — |

### X · Correlación y asociación

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e125 | Correlación de Pearson | hecho | estadistica 16, 123–126, 128–129; mate 174 | Anderson y Sweeney (2012, p. 121); Blitzstein y Hwang (2019, p. 327) | reproduce FIGURE 7.9, Blitzstein y Hwang (2019, p. 328) | 1 | estadistica 7.1; estadistica 7.2; estadistica-para-economistas 6.1 |

### XI · Regresión estadística

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e137 | Predicción e intervalo de predicción | hecho | estadistica 137–139 | Anderson y Sweeney (2012, p. 598); Anderson y Sweeney (2012, p. 566) | reproduce FIGURA 14.9, Anderson y Sweeney (2012, p. 598) | 1 | — |

### XII · Diagnóstico de modelos

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e148 | Regresión robusta | hecho | — | Hastie et al. (2008, p. 349); Knight (2002, sec. 8.4); Knight (2002, sec. 8.4) | reproduce Figure 8.2, Knight (2002, sec. 8.4); reproduce FIGURE 10.5, Hastie et al. (2008, p. 350) | 1 | — |
| e150 | Apalancamiento | hecho | estadistica 148–151 | Davidson (2007, p. 78); Anderson y Sweeney (2012, p. 680); Anderson y Sweeney (2012, p. 678) | reproduce Figure 2.14, Davidson (2007, p. 77); reproduce FIGURA 15.11, Anderson y Sweeney (2012, p. 680) | 1 | — |

### XIII · Máxima verosimilitud

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e153 | Función de verosimilitud | hecho | estadistica 153–159 | Wasserman (2003, p. 122); Wasserman (2003, p. 131); Larsen y Marx (2011, p. 321) | reproduce FIGURE 9.1, Wasserman (2003, p. 123); reproduce Figure 7.3, Knight (2002, sec. 7.4) | 1 | — |

### XIV · Métodos bayesianos

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e163 | Beta-binomial | hecho | estadistica 161–169 | Greenberg (2007, p. 16); Gelman (2015, p. 35); Gelman (2015, p. 33); Gelman (2015, p. 37); Gelman (2015, p. 45); Gelman (2015, p. 40) | reproduce Figure 2.2, Greenberg (2007, p. 18) | 1 | — |
| e169 | Factor de Bayes | hecho | — | Greenberg (2007, p. 35); Gelman (2015, p. 183); Wasserman (2003, p. 192) | se deriva de (3.5), Greenberg (2007, p. 38) | 1 | — |
| e170 | MCMC: Metropolis-Hastings | hecho | estadistica 170–172; econometria 242 | Wasserman (2003, p. 411); Wasserman (2003, p. 413); Wasserman (2003, p. 415); Wasserman (2003, p. 415) | reproduce FIGURE 24.2, Wasserman (2003, p. 413); se deriva de 24.10 Example, Wasserman (2003, p. 412) | 1 | — |

### XV · Bootstrap y simulación

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e174 | Bootstrap no paramétrico | hecho | estadistica 173–175, 180, 235 | Wasserman (2003, p. 109); Wasserman (2003, p. 113); Wasserman (2003, p. 134); Wasserman (2003, p. 116) | reproduce FIGURE 8.1, Wasserman (2003, p. 114) | 1 | — |
| e177 | Método de la transformada inversa | hecho | — | Blitzstein y Hwang (2019, p. 225); Greenberg (2007, p. 67); Blitzstein y Hwang (2019, p. 30) | reproduce FIGURE 5.8, Blitzstein y Hwang (2019, p. 228); reproduce Figure 5.1, Greenberg (2007, p. 68) | 1 | — |
| e179 | Pruebas de permutación | hecho | estadistica 177–178 | Wasserman (2003, p. 161); Wasserman (2003, p. 171); Wasserman (2003, p. 164); Diez et al. (2019, p. 83) | reproduce FIGURE 13.7, James et al. (2023, p. 576); reproduce FIGURE 13.8, James et al. (2023, p. 577) | 1 | — |

### XVI · Multivariante

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e182 | Normal multivariante | hecho | estadistica 181–182, 188 | Deisenroth et al. (2020, p. 200); Gorgas y Cardiel (2007, p. 27); Gorgas y Cardiel (2007, p. 22); Wasserman (2003, p. 40) | reproduce Figure 6.9, Deisenroth et al. (2020, p. 200); reproduce Figure 6.9, Deisenroth et al. (2020, p. 200) | 2 | — |
| e183 | Componentes principales | hecho | estadistica 183 | James et al. (2023, p. 499); James et al. (2023, p. 501); James et al. (2023, p. 507); James et al. (2023, p. 507) | reproduce FIGURE 12.4, James et al. (2023, p. 506); reproduce FIGURE 12.3, James et al. (2023, p. 505) | 2 | — |
| e184 | Análisis factorial | pendiente | estadistica 184 | candidatas: Calibre 672 | — | 2 | — |
| e185 | Análisis de correspondencias | pendiente | estadistica 191 | candidatas: Calibre 672 | — | 2 | — |
| e186 | Clustering: k-medias | hecho | estadistica 185–187, 192 | James et al. (2023, p. 537); James et al. (2023, p. 517); James et al. (2023, p. 522); James et al. (2023, p. 547) | se deriva de Algorithm 12.2, James et al. (2023, p. 517); se deriva de Algorithm 12.3, James et al. (2023, p. 524) | 2 | — |
| e189 | Análisis discriminante | hecho | estadistica 189 | James et al. (2023, p. 142); James et al. (2023, p. 144); James et al. (2023, p. 145); James et al. (2023, p. 153) | reproduce FIGURE 4.4, James et al. (2023, p. 144); reproduce FIGURE 4.4, James et al. (2023, p. 144) | 2 | — |
| e191 | Escalamiento multidimensional | pendiente | — | candidatas: Calibre 672 | — | 2 | — |
| e192 | Correlación canónica | hecho | — | Hastie et al. (2008, p. 84); Hastie et al. (2008, p. 84); James et al. (2023, p. 499) | se deriva de (3.67), Hastie et al. (2008, p. 84); se deriva de (3.67), Hastie et al. (2008, p. 84) | 2 | — |

### XVII · Series temporales

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e193 | Componentes de una serie | hecho | estadistica 193–199 | Anderson y Sweeney (2012, p. 832); Anderson y Sweeney (2012, p. 836); Anderson y Sweeney (2012, p. 799); Anderson y Sweeney (2012, p. 830) | reproduce FIGURA 18.20, Anderson y Sweeney (2012, p. 833); reproduce FIGURA 18.21, Anderson y Sweeney (2012, p. 835); reproduce FIGURA 18.7, Anderson y Sweeney (2012, p. 799); reproduce FIGURA 18.8, Anderson y Sweeney (2012, p. 803) | 2 | estadistica-para-economistas 7.1 |
| e199 | Procesos AR | hecho | estadistica 200–202; econometria 170–172; mate 218 | Enders (2015, p. 54); Enders (2015, p. 66); Enders (2015, p. 67); Enders (2015, p. 71) | reproduce F I G U R E 2.2, Enders (2015, p. 61); reproduce F I G U R E 2.3, Enders (2015, p. 71) | 2 | — |
| e202 | ARIMA estacional y Box-Jenkins | hecho | estadistica 203–204; econometria 173–174 | Tsay (2001, p. 72); Tsay (2001, p. 76); Enders (2015, p. 102); Enders (2015, p. 190) | reproduce Figure 2.14, Tsay (2001, p. 74); reproduce Figure 2.15, Tsay (2001, p. 77) | 2 | — |

### XVIII · Estadística espacial

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e209 | I de Moran | hecho | estadistica 208–209, 211, 213; econometria 199–200 | Quintana Romero (s.f., p. 336); Quintana Romero (s.f., p. 334); Quintana Romero (s.f., p. 349); Greene (2011, p. 391) | se deriva de s. n., Quintana Romero (s.f., p. 345); se deriva de s. n., Quintana Romero (s.f., p. 349) | 2 | — |
| e211 | C de Geary | pendiente | estadistica 210 | por buscar | — | 2 | — |
| e213 | Interpolación espacial y krigeado | pendiente | — | por buscar | — | 2 | — |

### XIX · Estadística causal

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e217 | Confusión y criterio de la puerta trasera | hecho | estadistica 130, 214, 217–218; econometria 210 | Wasserman (2003, p. 260); Wasserman (2003, p. 274); Wasserman (2003, p. 275); Adams (2020, p. 27) | se deriva de (16.7), Wasserman (2003, p. 257) | 2 | — |

### XX · Computacional y ML

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| e226 | Compromiso sesgo-varianza | hecho | estadistica 234, 237–239 | Deisenroth et al. (2020, p. 299); Deisenroth et al. (2020, p. 299); James et al. (2023, p. 35); James et al. (2023, p. 36) | reproduce Figure 9.6, Deisenroth et al. (2020, p. 300); reproduce Figure 9.5, Deisenroth et al. (2020, p. 299); se deriva de (7.11), Hastie et al. (2008, p. 224) | 2 | — |
| e229 | Ridge | hecho | estadistica 227–230; econometria 229–232 | James et al. (2023, p. 245); James et al. (2023, p. 248); James et al. (2023, p. 250); Hastie et al. (2008, p. 73) | reproduce FIGURE 6.10, James et al. (2023, p. 248); reproduce FIGURE 6.7, James et al. (2023, p. 245) | 2 | — |
| e231 | k vecinos más cercanos | hecho | — | Hastie et al. (2008, p. 15); Hastie et al. (2008, p. 16); James et al. (2023, p. 54); Hastie et al. (2008, p. 468); James et al. (2023, p. 42) | reproduce FIGURE 2.4, Hastie et al. (2008, p. 17); reproduce FIGURE 2.2, Hastie et al. (2008, p. 15) | 2 | — |
| e233 | Árboles de decisión | hecho | estadistica 231–232; econometria 233 | Hastie et al. (2008, p. 310); Hastie et al. (2008, p. 308); Hastie et al. (2008, p. 285); Hastie et al. (2008, p. 589) | reproduce FIGURE 9.3, Hastie et al. (2008, p. 309); reproduce FIGURE 8.10, Hastie et al. (2008, p. 285) | 2 | — |
| e235 | Boosting | hecho | estadistica 233; econometria 234 | Hastie et al. (2008, p. 337); Hastie et al. (2008, p. 363); Hastie et al. (2008, p. 361); James et al. (2023, p. 345) | reproduce FIGURE 10.9, Hastie et al. (2008, p. 363); se deriva de (10.8), Hastie et al. (2008, p. 343) | 2 | — |
| e237 | Curva ROC y AUC | hecho | estadistica 236 | James et al. (2023, p. 148); James et al. (2023, p. 149); James et al. (2023, p. 150) | se deriva de (4.16), James et al. (2023, p. 143); se deriva de (4.17), James et al. (2023, p. 143) | 2 | — |
| e238 | Máquinas de vectores de soporte | hecho | — | James et al. (2023, p. 399); James et al. (2023, p. 377); James et al. (2023, p. 377); James et al. (2023, p. 387) | se deriva de (9.9), James et al. (2023, p. 372); reproduce FIGURE 9.12, James et al. (2023, p. 388) | 2 | — |
| e239 | Redes neuronales | hecho | — | Hastie et al. (2008, p. 394); Hastie et al. (2008, p. 400); Hastie et al. (2008, p. 395); James et al. (2023, p. 406) | se deriva de (11.13), Hastie et al. (2008, p. 396); reproduce FIGURE 11.3, Hastie et al. (2008, p. 394) | 2 | — |

### Los 239 temas del autor, uno a uno

| n.º | tema | destino |
|---|---|---|
| 1 | Qué es la estadística | no se simula: definición del campo |
| 2 | Población y muestra | estadistica/e02 |
| 3 | Variables y observaciones | no se simula: definición |
| 4 | Tipos de variables | no se simula: clasificación |
| 5 | Escalas de medición | no se simula: clasificación |
| 6 | Datos discretos y continuos | no se simula: clasificación |
| 7 | Datos cualitativos y cuantitativos | no se simula: clasificación |
| 8 | Organización de datos | estadistica/e14 |
| 9 | Tablas de frecuencia | estadistica/e14 |
| 10 | Frecuencias absolutas y relativas | estadistica/e14 |
| 11 | Distribuciones acumuladas | estadistica/e14 |
| 12 | Histogramas | estadistica/e14 |
| 13 | Polígonos de frecuencia | estadistica/e14 |
| 14 | Gráficos de barras | no se simula: un tipo de gráfico, no una relación que predecir |
| 15 | Diagramas de caja | estadistica/e33 |
| 16 | Diagramas de dispersión | estadistica/e125 |
| 17 | Media aritmética | estadistica/e17 |
| 18 | Mediana | estadistica/e18 |
| 19 | Moda | estadistica/e19 |
| 20 | Media ponderada | estadistica/e20 |
| 21 | Media geométrica | estadistica/e21 |
| 22 | Media armónica | estadistica/e22 |
| 23 | Cuartiles | estadistica/e23 |
| 24 | Percentiles | estadistica/e24 |
| 25 | Deciles | estadistica/e25 |
| 26 | Rango | estadistica/e26 |
| 27 | Varianza | estadistica/e27 |
| 28 | Desviación estándar | estadistica/e28 |
| 29 | Coeficiente de variación | estadistica/e29 |
| 30 | Asimetría | estadistica/e30 |
| 31 | Curtosis | estadistica/e31 |
| 32 | Medidas robustas | estadistica/e32 |
| 33 | Detección de valores atípicos | estadistica/e33 |
| 34 | Experimentos aleatorios | estadistica/e34 |
| 35 | Espacio muestral | estadistica/e35 |
| 36 | Eventos | estadistica/e36 |
| 37 | Probabilidad clásica | estadistica/e37 |
| 38 | Probabilidad frecuentista | estadistica/e38 |
| 39 | Probabilidad condicional | estadistica/e39 |
| 40 | Regla de Bayes | estadistica/e39 |
| 41 | Independencia | estadistica/e39 |
| 42 | Variables aleatorias | estadistica/e45 |
| 43 | Esperanza matemática | estadistica/e45 |
| 44 | Varianza de una variable aleatoria | estadistica/e45 |
| 45 | Momentos | estadistica/e45 |
| 46 | Función de masa | estadistica/e45 |
| 47 | Función de densidad | estadistica/e45 |
| 48 | Función de distribución acumulada | estadistica/e45 |
| 49 | Bernoulli | estadistica/e50 |
| 50 | Binomial | estadistica/e50 |
| 51 | Geométrica | estadistica/e50 |
| 52 | Binomial negativa | estadistica/e50 |
| 53 | Poisson | estadistica/e50 |
| 54 | Uniforme | estadistica/e45 |
| 55 | Exponencial | estadistica/e55 |
| 56 | Gamma | estadistica/e55 |
| 57 | Beta | estadistica/e55 |
| 58 | Normal | estadistica/e58 |
| 59 | Lognormal | estadistica/e58 |
| 60 | Weibull | estadistica/e55 |
| 61 | Chi-cuadrado | estadistica/e61 |
| 62 | t de Student | estadistica/e61 |
| 63 | F de Fisher-Snedecor | estadistica/e61 |
| 64 | Ley de los grandes números | estadistica/e64 |
| 65 | Ley débil de los grandes números | estadistica/e64 |
| 66 | Ley fuerte de los grandes números | estadistica/e64 |
| 67 | Teorema central del límite | estadistica/e67 |
| 68 | Ley de los promedios | estadistica/e64 |
| 69 | Convergencia en probabilidad | estadistica/e64 |
| 70 | Convergencia en distribución | estadistica/e64 |
| 71 | Convergencia casi segura | estadistica/e64 |
| 72 | Muestreo aleatorio simple | estadistica/e75 |
| 73 | Muestreo sistemático | estadistica/e75 |
| 74 | Muestreo estratificado | estadistica/e75 |
| 75 | Muestreo por conglomerados | estadistica/e75 |
| 76 | Muestreo multietápico | estadistica/e75 |
| 77 | Tamaño de muestra | estadistica/e80 |
| 78 | Error muestral | estadistica/e80 |
| 79 | Sesgo de selección | estadistica/e79 |
| 80 | No respuesta | estadistica/e79 |
| 81 | Representatividad | estadistica/e02 |
| 82 | Parámetros y estadísticos | estadistica/e86 |
| 83 | Estimadores | estadistica/e86 |
| 84 | Propiedades de los estimadores | estadistica/e86 |
| 85 | Insesgadez | estadistica/e86 |
| 86 | Consistencia | estadistica/e86 |
| 87 | Eficiencia | estadistica/e86 |
| 88 | Suficiencia | estadistica/e86 |
| 89 | Error estándar | estadistica/e80 |
| 90 | Distribución muestral | estadistica/e67 |
| 91 | Estimación puntual | estadistica/e86 |
| 92 | Intervalos de confianza | estadistica/e91 |
| 93 | Intervalo para la media | estadistica/e91 |
| 94 | Intervalo para proporciones | estadistica/e91 |
| 95 | Intervalo para varianzas | estadistica/e91 |
| 96 | Intervalos para diferencias de medias | estadistica/e91 |
| 97 | Hipótesis nula | estadistica/e99 |
| 98 | Hipótesis alternativa | estadistica/e99 |
| 99 | Error tipo I | estadistica/e99 |
| 100 | Error tipo II | estadistica/e99 |
| 101 | Nivel de significancia | estadistica/e99 |
| 102 | Potencia estadística | estadistica/e99 |
| 103 | Valor-p | estadistica/e99 |
| 104 | Prueba unilateral | estadistica/e99 |
| 105 | Prueba bilateral | estadistica/e99 |
| 106 | Prueba Z | estadistica/e99 |
| 107 | Prueba t | estadistica/e99 |
| 108 | Prueba de una media | estadistica/e99 |
| 109 | Diferencia de medias | estadistica/e109 |
| 110 | Datos pareados | estadistica/e109 |
| 111 | Prueba de proporciones | estadistica/e99 |
| 112 | Prueba de varianza | estadistica/e61 |
| 113 | Chi-cuadrado | estadistica/e113 |
| 114 | Independencia | estadistica/e113 |
| 115 | Bondad de ajuste | estadistica/e113 |
| 116 | Mann-Whitney | estadistica/e117 |
| 117 | Wilcoxon | estadistica/e117 |
| 118 | Kruskal-Wallis | estadistica/e117 |
| 119 | Friedman | estadistica/e117 |
| 120 | Kolmogorov-Smirnov | estadistica/e121 |
| 121 | Anderson-Darling | estadistica/e121 |
| 122 | Shapiro-Wilk | estadistica/e121 |
| 123 | Covarianza | estadistica/e125 |
| 124 | Correlación de Pearson | estadistica/e125 |
| 125 | Spearman | estadistica/e125 |
| 126 | Kendall | estadistica/e125 |
| 127 | Correlación parcial | econometria/r02 |
| 128 | Matrices de correlación | estadistica/e125 |
| 129 | Correlación espuria | estadistica/e125 |
| 130 | Causalidad vs. correlación | estadistica/e217 |
| 131 | Regresión lineal simple | econometria/r01 |
| 132 | Mínimos cuadrados ordinarios | econometria/r01 |
| 133 | Regresión múltiple | econometria/r02 |
| 134 | Interpretación de coeficientes | econometria/r02 |
| 135 | R^2 | econometria/r01 |
| 136 | R^2 ajustado | econometria/r09 |
| 137 | Predicción | estadistica/e137 |
| 138 | Intervalos de confianza | estadistica/e137 |
| 139 | Intervalos de predicción | estadistica/e137 |
| 140 | Variables dummy | econometria/r11 |
| 141 | Interacciones | econometria/r11 |
| 142 | Transformaciones | econometria/r08 |
| 143 | Polinomios | econometria/r08 |
| 144 | Normalidad de residuos | estadistica/e121 |
| 145 | Heterocedasticidad | econometria/r12 |
| 146 | Autocorrelación | econometria/r14 |
| 147 | Multicolinealidad | econometria/r10 |
| 148 | Valores atípicos | estadistica/e150 |
| 149 | Observaciones influyentes | estadistica/e150 |
| 150 | Leverage | estadistica/e150 |
| 151 | Distancia de Cook | estadistica/e150 |
| 152 | Especificación incorrecta | econometria/r08 |
| 153 | Función de verosimilitud | estadistica/e153 |
| 154 | Log-verosimilitud | estadistica/e153 |
| 155 | Estimación por máxima verosimilitud | estadistica/e153 |
| 156 | Score | estadistica/e153 |
| 157 | Información de Fisher | estadistica/e153 |
| 158 | Hessiano | estadistica/e153 |
| 159 | Propiedades asintóticas del MLE | estadistica/e153 |
| 160 | Razón de verosimilitudes | econometria/r19 |
| 161 | Probabilidad frecuentista vs. bayesiana | estadistica/e163 |
| 162 | Priori | estadistica/e163 |
| 163 | Verosimilitud | estadistica/e163 |
| 164 | Posteriori | estadistica/e163 |
| 165 | Teorema de Bayes | estadistica/e163 |
| 166 | Distribuciones conjugadas | estadistica/e163 |
| 167 | Inferencia bayesiana | estadistica/e163 |
| 168 | Intervalos creíbles | estadistica/e163 |
| 169 | Bayes empírico | estadistica/e163 |
| 170 | MCMC | estadistica/e170 |
| 171 | Metropolis-Hastings | estadistica/e170 |
| 172 | Gibbs Sampling | estadistica/e170 |
| 173 | Bootstrap paramétrico | estadistica/e174 |
| 174 | Bootstrap no paramétrico | estadistica/e174 |
| 175 | Jackknife | estadistica/e174 |
| 176 | Monte Carlo | mate/x25 |
| 177 | Permutaciones | estadistica/e179 |
| 178 | Randomization tests | estadistica/e179 |
| 179 | Simulación de distribuciones muestrales | estadistica/e67 |
| 180 | Métodos de remuestreo | estadistica/e174 |
| 181 | Distribución normal multivariante | estadistica/e182 |
| 182 | Covarianza multivariante | estadistica/e182 |
| 183 | PCA | estadistica/e183 |
| 184 | Análisis factorial | estadistica/e184 (pendiente) |
| 185 | Clustering | estadistica/e186 |
| 186 | K-means | estadistica/e186 |
| 187 | Clustering jerárquico | estadistica/e186 |
| 188 | Distancia de Mahalanobis | estadistica/e182 |
| 189 | Análisis discriminante | estadistica/e189 |
| 190 | MANOVA | estadistica/e112 |
| 191 | Correspondencias | estadistica/e185 (pendiente) |
| 192 | Análisis de conglomerados | estadistica/e186 |
| 193 | Componentes de una serie temporal | estadistica/e193 |
| 194 | Tendencia | estadistica/e193 |
| 195 | Estacionalidad | estadistica/e193 |
| 196 | Ciclos | estadistica/e193 |
| 197 | Ruido | estadistica/e193 |
| 198 | Media móvil | estadistica/e193 |
| 199 | Suavizamiento exponencial | estadistica/e193 |
| 200 | AR | estadistica/e199 |
| 201 | MA | estadistica/e199 |
| 202 | ARMA | estadistica/e199 |
| 203 | ARIMA | estadistica/e202 |
| 204 | SARIMA | estadistica/e202 |
| 205 | VAR | econometria/r28 |
| 206 | Cointegración | econometria/r27 |
| 207 | Pronóstico | econometria/r31 |
| 208 | Autocorrelación espacial | estadistica/e209 |
| 209 | Moran's I | estadistica/e209 |
| 210 | Geary's C | estadistica/e211 (pendiente) |
| 211 | LISA | estadistica/e209 |
| 212 | Modelos espaciales | econometria/r32 |
| 213 | Dependencia espacial | estadistica/e209 |
| 214 | Correlación vs causalidad | estadistica/e217 |
| 215 | Experimentos aleatorizados | econometria/r33 |
| 216 | Contrafactuales | econometria/r33 |
| 217 | DAGs | estadistica/e217 |
| 218 | Variables de confusión | estadistica/e217 |
| 219 | Matching | econometria/r34 |
| 220 | Propensity Score | econometria/r34 |
| 221 | Diferencias en diferencias | econometria/r35 |
| 222 | Variables instrumentales | econometria/r16 |
| 223 | Regression Discontinuity | econometria/r36 |
| 224 | Synthetic Control | econometria/r37 |
| 225 | Simulación Monte Carlo | mate/x25 |
| 226 | Optimización numérica | mate/x24 |
| 227 | Regularización | estadistica/e229 |
| 228 | Ridge | estadistica/e229 |
| 229 | Lasso | estadistica/e229 |
| 230 | Elastic Net | estadistica/e229 |
| 231 | Árboles de decisión | estadistica/e233 |
| 232 | Random Forest | estadistica/e233 |
| 233 | Boosting | estadistica/e235 |
| 234 | Validación cruzada | estadistica/e226 |
| 235 | Bootstrap | estadistica/e174 |
| 236 | Evaluación predictiva | estadistica/e237 |
| 237 | Sesgo-varianza | estadistica/e226 |
| 238 | Overfitting | estadistica/e226 |
| 239 | Underfitting | estadistica/e226 |

## macro

### Fundamentos macroeconómicos

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| m01 | Flujo circular de la renta | hecho | macro 1 | Mankiw (2014, p. 69); Dornbusch et al. (2010, p. 280) | reproduce Gráfico 1.15, Jiménez (1999, p. 42) | — | macroeconomia-i 1.2 |
| m02 | PIB y componentes de la demanda agregada | hecho | macro 2 | Mankiw (2014, p. 78); Mankiw (2014, p. 78) | se deriva de s. n. · identidad del gasto, Mankiw (2014, p. 78) | — | macroeconomia-i 1.3 |
| m03 | Función de consumo keynesiana | hecho | macro 3; mate 35, 62 | Blanchard et al. (2014, p. 47); De Gregorio (2012, p. 64) | reproduce Figura 16.1, Mankiw (2014, p. 639) | — | macroeconomia-i 3.3; macroeconomia-ii 1.2 |
| m04 | Multiplicador keynesiano | hecho | macro 4; mate 200 | Mankiw (2014, p. 441); Dornbusch et al. (2010, p. 207) | reproduce gráfico 1.7, Jiménez (1999, p. 23) | — | macroeconomia-i 3.2 |
| m05 | Paradoja del ahorro | hecho | macro 5 | De Gregorio (2012, p. 506); Mankiw (2014, p. 460) | reproduce Figura 19.2, De Gregorio (2012, p. 504) | — | — |
| m118 | Consumo: ciclo de vida e ingreso permanente | hecho | — | Mankiw (2014, p. 657); Mankiw (2014, p. 659); De Gregorio (2012, p. 85) | reproduce Figura 16.12, Mankiw (2014, p. 658) | 1 | macroeconomia-ii 1.2; macroeconomia-dinamica 2.3 |
| m120 | Deflactor, IPC y números índice (Laspeyres, Paasche, Fisher) | hecho | — | CECEA (2008, p. 24); Mankiw (2014, p. 86); Anderson y Sweeney (2012, p. 767) | reproduce Indice de Precios, base 1999=100, CECEA (2008, p. 20) | 2 | macroeconomia-i 1.5; macroeconomia-i 1.6; estadistica-para-economistas 2.2 |

### Mercado de bienes e IS-LM

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| m06 | Mercado de bienes (inversión sensible a la tasa) | hecho | macro 6; mate 36 | Mankiw (2014, p. 498); Mankiw (2014, p. 447) | reproduce Figura 11.3, Mankiw (2014, p. 438) | — | macroeconomia-i 2.1 |
| m07 | Curva IS | hecho | macro 7 | Mankiw (2014, p. 447); Mankiw (2014, p. 498); De Gregorio (2012, p. 508) | reproduce Figura 11.8, Mankiw (2014, p. 449) | — | — |
| m08 | Mercado monetario (preferencia por la liquidez) | hecho | macro 8 | Mankiw (2014, p. 190); Mankiw (2014, p. 498) | reproduce Figura 11.9, Mankiw (2014, p. 451) | — | macroeconomia-i 3.5; economia-monetaria 2.4; economia-monetaria 1.3 |
| m09 | Curva LM | hecho | macro 9 | Mankiw (2014, p. 455); Mankiw (2014, p. 498) | reproduce Figura 11.12, Mankiw (2014, p. 456) | — | — |
| m10 | Modelo IS-LM | hecho | macro 10; mate 201 | Mankiw (2014, p. 498); De Gregorio (2012, p. 515) | reproduce Figura 11.13, Mankiw (2014, p. 457) | — | macroeconomia-i 3.4 |
| m11 | Efecto expulsión (crowding out) | hecho | macro 11 | Dornbusch et al. (2010, p. 260); Dornbusch et al. (2010, p. 263) | reproduce FIGURA 11-4, Dornbusch et al. (2010, p. 260) | — | macroeconomia-i 3.6 |
| m12 | Trampa de liquidez | hecho | macro 12 | Blanchard et al. (2014, p. 73); Dornbusch et al. (2010, p. 253) | reproduce Figura 5.11, Blanchard et al. (2014, p. 103) | — | economia-monetaria 6.1 |
| m119 | Inversión: costo de uso y q de Tobin | hecho | — | Barro y Sala-I-Martin (2007, p. 158); Barro y Sala-I-Martin (2007, p. 155); Mankiw (2014, p. 688) | reproduce Figure 3.3, Barro y Sala-I-Martin (2007, p. 157) | 1 | macroeconomia-ii 1.3 |

### Inflación, desempleo y ciclo

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| m13 | Curva de Phillips (original) | hecho | macro 13 | Mankiw (2014, p. 564); Mankiw (2014, p. 562) | reproduce Figura 14.4, Mankiw (2014, p. 570) | — | economia-monetaria 5.5 |
| m14 | Phillips aumentada por expectativas | hecho | macro 14 | Mankiw (2014, p. 565); Mankiw (2014, p. 571) | reproduce Figura 14.5, Mankiw (2014, p. 570) | — | macroeconomia-ii 3.3 |
| m15 | Ley de Okun | hecho | macro 15 | Blanchard et al. (2014, p. 230); Mankiw (2014, p. 404) | reproduce Figura 10.1, Blanchard et al. (2014, p. 229) | — | macroeconomia-i 1.8 |
| m16 | Brecha del producto (output gap) | hecho | macro 16 | Snowdon y Vane (2005, p. 301); Dornbusch et al. (2010, p. 15); Dornbusch et al. (2010, p. 15) | se deriva de (4.54), Romer (2006, p. 207) | — | — |
| m17 | Ciclo económico (impulso-propagación) | hecho | macro 17 | Blanchard et al. (2014, p. 200); Romer (2006, p. 207) | se deriva de (4.54), Romer (2006, p. 207) | — | macroeconomia-ii 4.1 |
| m18 | Shock de demanda agregada | hecho | macro 18 | Mankiw (2014, p. 552); Mankiw (2014, p. 561) | reproduce Figura 14.2, Mankiw (2014, p. 561) | — | — |
| m19 | Shock de oferta (estanflación) | hecho | macro 19 | Mankiw (2014, p. 426); Mankiw (2014, p. 428) | reproduce FIGURA 6-10, Dornbusch et al. (2010, p. 138) | — | — |

### El aparato AD-AS

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| m20 | Demanda agregada (AD) derivada del IS-LM | hecho | macro 20 | Mankiw (2014, p. 477); Mankiw (2014, p. 498) | reproduce Figura 12.6, Mankiw (2014, p. 478) | — | macroeconomia-i 3.1; macroeconomia-i 4.1 |
| m21 | Oferta agregada de corto plazo (SRAS) | hecho | macro 21 | Mankiw (2014, p. 552); Mankiw (2014, p. 559) | reproduce Figura 14.1, Mankiw (2014, p. 560) | — | macroeconomia-i 4.2 |
| m22 | Oferta agregada de largo plazo (LRAS) | hecho | macro 22 | Mankiw (2014, p. 416); Mankiw (2014, p. 206); Romer (2011, p. 12) | reproduce Figura 10.8, Mankiw (2014, p. 417) | — | — |
| m23 | Modelo AD-AS completo | hecho | macro 23; mate 202 | Mankiw (2014, p. 561); Mankiw (2014, p. 426) | reproduce Figura 14.2, Mankiw (2014, p. 561) | — | macroeconomia-i 4.3 |
| m24 | Estanflación (episodio en el aparato completo) | hecho | macro 24 | Mankiw (2014, p. 427); Mankiw (2014, p. 428) | reproduce FIGURA 6-10, Dornbusch et al. (2010, p. 138) | — | — |
| m25 | Ajuste hacia el largo plazo | hecho | macro 25 | Mankiw (2014, p. 561); Mankiw (2014, p. 416) | reproduce Figura 14.2, Mankiw (2014, p. 561) | — | macroeconomia-i 4.4 |

### Crecimiento económico

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| m26 | Modelo de Solow | hecho | macro 26; mate 203 | Mankiw (2014, p. 334); Romer (2011, p. 17) | reproduce Figure 1.1, Barro y Sala-I-Martin (2007, p. 29) | — | crecimiento-economico 2.1; crecimiento-economico 2.2; macroeconomia-ii 4.3 |
| m27 | Estado estacionario y transición (transición de m26) | hecho | macro 27 | Romer (2011, p. 26) | se deriva de s. n. · Δk = sf(k) − (δ + n)k, Mankiw (2014, p. 335) | — | crecimiento-economico 2.3 |
| m28 | Regla de oro del capital | hecho | macro 28 | Jiménez (2013, p. 112); Mankiw (2014, p. 327) | reproduce Figure 1.2, Barro y Sala-I-Martin (2007, p. 35) | — | crecimiento-economico 2.4 |
| m29 | Solow con progreso tecnológico | hecho | macro 29 | Romer (2011, p. 18); Romer (2011, p. 19) | se deriva de s. n. · Δk = sf(k) − (δ + n + g)k, Mankiw (2014, p. 350) | — | crecimiento-economico 2.5; crecimiento-economico 1.3 |
| m30 | Convergencia (pobres y ricos) | hecho | macro 30 | Barro y Sala-I-Martin (2007, p. 45); De Gregorio (2012, p. 292) | reproduce Figure 1.10, Barro y Sala-I-Martin (2007, p. 48) | — | crecimiento-economico 1.4; crecimiento-economico 2.6 |
| m31 | Trampa de pobreza | hecho | macro 31 | Barro y Sala-I-Martin (2007, p. 74); De Gregorio (2012, p. 312) | reproduce Figura 12.1, De Gregorio (2012, p. 313) | — | economia-del-desarrollo 3.4 |
| m32 | Crecimiento endógeno (modelo AK) | hecho | macro 32; mate 205 | Barro y Sala-I-Martin (2007, p. 63); Jiménez (2013, p. 442) | reproduce Figure 1.12, Barro y Sala-I-Martin (2007, p. 64) | — | crecimiento-economico 3.1 |
| m33 | Capital humano y crecimiento (Solow aumentado) | hecho | macro 33 | Acemoglu (2007, p. 100); Barro y Sala-I-Martin (2007, p. 60) | reproduce Figure 3.2, Acemoglu (2007, p. 103) | — | crecimiento-economico 3.2 |
| m116 | Romer: ideas e investigación (I+D sin capital) | hecho | — | Romer (2011, p. 106); Romer (2011, p. 107); Romer (2011, p. 103) | reproduce FIGURE 3.2, Romer (2011, p. 106) | 1 | crecimiento-economico 3.3; crecimiento-economico 3.4; crecimiento-economico 3.5 |
| m117 | Generaciones traslapadas (Diamond) | hecho | — | Romer (2011, p. 82); Romer (2011, p. 90) | reproduce FIGURE 2.11, Romer (2011, p. 82) | 1 | crecimiento-economico 4.2; macroeconomia-dinamica 2.2 |
| m122 | Lewis: economía dual y cambio estructural | hecho | — | Acemoglu (2007, p. 866); Acemoglu (2007, p. 869); Snowdon y Vane (2005, p. 556) | se deriva de (21.27), Acemoglu (2007, p. 868) | 2 | economia-del-desarrollo 2.2; economia-del-desarrollo 2.3 |
| m124 | Contabilidad del crecimiento: aportes del capital, el trabajo y la productividad (residuo de Solow) | hecho | — | Barro y Sala-I-Martin (2007, p. 434); Barro y Sala-I-Martin (2007, p. 439); Acemoglu (2007, p. 88) | se deriva de (10.6), Barro y Sala-I-Martin (2007, p. 435) | 2 | crecimiento-economico 1.3 |

### Dinero y política monetaria

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| m34 | Teoría cuantitativa del dinero | hecho | macro 34 | Mankiw (2014, p. 177); Mankiw (2014, p. 206) | se deriva de s. n. · la aritmética de la inflación, Mankiw (2014, p. 179) | — | economia-monetaria 5.1 |
| m35 | Neutralidad del dinero | hecho | macro 35 | Mankiw (2014, p. 561); Mankiw (2014, p. 206) | se deriva de (9.26), Mendoza Bellido (2015, p. 334) | — | macroeconomia-i 2.5 |
| m36 | Señoreaje (impuesto inflación) | hecho | macro 36 | Romer (2011, p. 570); Romer (2011, p. 569) | reproduce FIGURE 11.7, Romer (2011, p. 570) | — | economia-monetaria 5.4 |
| m37 | Multiplicador monetario | hecho | macro 37 | Mankiw (2014, p. 162) | se deriva de Oferta monetaria total = [1 + (1 – rr) + (1 – rr)2 + …], Mankiw (2014, p. 158) | — | economia-monetaria 1.5; economia-monetaria 2.3 |
| m38 | Regla de Taylor | hecho | macro 38; mate 208 | Mankiw (2014, p. 600) | se deriva de s. n. · la regla, Mankiw (2014, p. 598) | — | economia-monetaria 4.3; macroeconomia-dinamica 4.4 |
| m39 | Banco central y tasa de interés (corredor) | hecho | macro 39 | Banco Central de Reserva del Perú (2000, p. 6); Mendoza Bellido (2015, p. 168) | reproduce Figure 12.2, Walsh (2017, p. 592) | — | economia-monetaria 3.4 |
| m40 | Inflación objetivo (metas) | hecho | macro 40 | Banco Central de Reserva del Perú (2016, p. 119); Mankiw (2014, p. 602) | se deriva de (21.6), De Gregorio (2012, p. 593) | — | economia-monetaria 4.2 |
| m41 | Credibilidad (inconsistencia temporal) | hecho | macro 41 | De Gregorio (2012, p. 715); De Gregorio (2012, p. 715) | reproduce Figura 25.1, De Gregorio (2012, p. 715) | — | economia-monetaria 4.4; economia-monetaria 4.5 |
| m42 | Expectativas racionales | hecho | macro 42; mate 207 | De Gregorio (2012, p. 596) | se deriva de (21.5), De Gregorio (2012, p. 591) | — | macroeconomia-dinamica 1.5 |

### Macroeconomía abierta

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| m43 | Balanza de pagos | hecho | macro 43 | De Gregorio (2012, p. 42); De Gregorio (2012, p. 43) | se deriva de (2), Dornbusch et al. (2010, p. 282) | — | macroeconomia-i 1.9; macroeconomia-ii 2.3; finanzas-iii 6.3 |
| m44 | Cuenta corriente (ahorro − inversión) | hecho | macro 44 | Schmitt-Grohé y Uribe (2007, p. 12); Mankiw (2014, p. 220) | se deriva de CC = Sp − I + (T − G − TR), De Gregorio (2012, p. 40) | — | — |
| m45 | Tipo de cambio nominal (mercado cambiario) | hecho | macro 45 | Parkin et al. (2008, p. 486); Dornbusch et al. (2010, p. 282) | reproduce FIGURA 18.8, Parkin et al. (2008, p. 487) | — | — |
| m46 | Tipo de cambio real | hecho | macro 46 | De Gregorio (2012, p. 215); Krugman et al. (2016, p. 415) | se deriva de (16.6), Krugman et al. (2016, p. 423) | — | macroeconomia-ii 2.1 |
| m47 | Paridad del poder adquisitivo (PPP) | hecho | macro 47 | Krugman et al. (2016, p. 398); De Gregorio (2012, p. 404) | reproduce Figura 16.2, Krugman et al. (2016, p. 406) | — | — |
| m48 | Paridad descubierta de intereses (UIP) | hecho | macro 48 | Krugman et al. (2016, p. 347); De Gregorio (2012, p. 230) | reproduce Figura 14.4, Krugman et al. (2016, p. 350) | — | — |
| m49 | Modelo Mundell-Fleming | hecho | macro 49 | Mankiw (2014, p. 539); De Gregorio (2012, p. 549) | reproduce Figura 20.1, De Gregorio (2012, p. 541) | — | macroeconomia-ii 2.2; economia-monetaria 6.3 |
| m50 | Trilema macroeconómico | hecho | macro 50 | Mankiw (2014, p. 532); De Gregorio (2012, p. 549) | se deriva de (11), Mendoza Bellido (2019, p. 8) | — | — |
| m123 | Dornbusch: sobrerreacción del tipo de cambio | hecho | — | Mendoza Bellido y Herrera Catalán (2006, p. 354); De Gregorio (2012, p. 558); Visser (2004, p. 20) | reproduce Figura 9.3, Mendoza Bellido y Herrera Catalán (2006, p. 354) | 2 | macroeconomia-ii 2.1 |

### Modelos modernos

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| m51 | Modelo IS-MP | hecho | macro 51 | Romer (2011, p. 262); De Gregorio (2012, p. 618) | reproduce Gráfico 5.5, Blanchard (2017, p. 96) | — | — |
| m52 | AD-AS dinámico con expectativas | hecho | macro 52 | Mankiw (2014, p. 605); Mankiw (2014, p. 626) | reproduce Figura 15.9, Mankiw (2014, p. 618) | — | — |
| m53 | Nuevo keynesiano básico (rigidez de Calvo) | hecho | macro 53 | Calvo (1983, p. 383); Galí (2008, p. 3 (cap. 3)) | se deriva de (7.53), Romer (2011, p. 330) | — | — |
| m54 | Curva IS dinámica (Euler) | hecho | macro 54 | Galí (2008, p. 10 (cap. 3)) | se deriva de (24), Galí (2008, p. 10 (cap. 3)) | — | macroeconomia-dinamica 1.3 |
| m55 | Curva de Phillips nuevo keynesiana (NKPC) | hecho | macro 55 | Galí (2008, p. 10 (cap. 3)) | se deriva de (16), Galí (2008, p. 8 (cap. 3)) | — | macroeconomia-dinamica 4.2; macroeconomia-dinamica 4.1 |
| m56 | El modelo de 3 ecuaciones (IS + NKPC + Taylor) | hecho | macro 56; mate 206, 209 | Galí (2008, p. 5 (cap. 5)); Galí (2008, p. 10 (cap. 3)) | se deriva de (25), Galí (2008, p. 11 (cap. 3)) | — | macroeconomia-dinamica 4.3 |
| m57 | Ciclos reales (RBC) | hecho | macro 57; mate 210 | Romer (2011, p. 206); Williamson (2017, p. 508) | se deriva de (5.43), Romer (2011, p. 207) | — | macroeconomia-dinamica 3.1; macroeconomia-ii 4.2 |
| m58 | Shock tecnológico (IRF del RBC) | hecho | macro 58 | Romer (2011, p. 215); Romer (2011, p. 199) | reproduce FIGURE 5.3, Romer (2011, p. 212) | — | macroeconomia-dinamica 3.2 |
| m59 | Shock monetario (RBC vs NK) | hecho | macro 59 | Galí (2008, p. 10 (cap. 1)); Galí (2008, p. 4 (cap. 1)) | se deriva de (7.53), Romer (2011, p. 330) | — | — |
| m60 | Shock fiscal (un multiplicador por régimen) | hecho | macro 60 | Mankiw (2014, p. 441); Mankiw (2014, p. 539) | se deriva de (20.3), De Gregorio (2012, p. 550) | — | — |
| m61 | Shocks de productividad (persistencia y propagación) | hecho | macro 61 | Romer (2011, p. 228) | reproduce FIGURE 5.2, Romer (2011, p. 212) | — | — |
| m121 | Política monetaria óptima: regla frente a discreción en el modelo nuevo keynesiano | hecho | — | Galí (2008, p. 11); Clarida et al. (1999, p. 1672); Galí (2008, p. 14) | reproduce Figure 5.1, Galí (2008, hoja 150 del PDF) | 2 | macroeconomia-dinamica 4.5 |

### Política fiscal

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| m62 | Restricción presupuestaria del gobierno | hecho | macro 62 | De Gregorio (2012, p. 140); De Gregorio (2012, p. 139) | se deriva de (22.2), Blanchard (2017, p. 457) | — | macroeconomia-dinamica 1.4 |
| m63 | Deuda pública (la bola de nieve) (caso de m64) | hecho | macro 63 | De Gregorio (2012, p. 140); Blanchard (2017, p. 459) | se deriva de [21.3], Blanchard et al. (2014, p. 486) | — | — |
| m64 | Dinámica deuda/PIB | hecho | macro 64 | Blanchard et al. (2014, p. 491); De Gregorio (2012, p. 146) | reproduce Figura 5.1, De Gregorio (2012, p. 147) | — | — |
| m65 | Sostenibilidad fiscal | hecho | macro 65 | De Gregorio (2012, p. 148); De Gregorio (2012, p. 146) | se deriva de (5.10), De Gregorio (2012, p. 145) | — | — |
| m66 | Déficit fiscal (estructural vs cíclico) | hecho | macro 66 | De Gregorio (2012, p. 151); Blanchard (2017, p. 464) | reproduce FIGURA 9-6, Dornbusch et al. (2010, p. 212) | — | — |
| m67 | Equivalencia ricardiana | hecho | macro 67 | De Gregorio (2012, p. 148); Blanchard (2017, p. 463); De Gregorio (2012, p. 77) | se deriva de (1 + r)t−1/(1 + r)t−1 = 1, Blanchard (2017, p. 463) | — | — |
| m68 | Política fiscal contracíclica | hecho | macro 68 | Mendoza Bellido y Herrera Catalán (2006, p. 48); De Gregorio (2012, p. 151) | se deriva de s. n. · el atenuador, Jiménez (2010, p. 86) | — | — |
| m69 | Austeridad (la aritmética del denominador) | hecho | macro 69 | Blanchard (2017, p. 471); Blanchard (2017, p. 343) | se deriva de [21.5], Blanchard et al. (2014, p. 489) | — | — |
| m70 | Multiplicadores fiscales (el juicio empírico) | hecho | macro 70 | Blanchard (2017, p. 343); Williamson (2017, p. 438) | reproduce Gráfico 2, Sánchez Tapia y Galindo Gil (2013, p. 13) | — | — |

### Crisis

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| m71 | Crisis financiera (apalancamiento) | hecho | macro 71 | Blanchard (2017, p. 118); Blanchard (2017, p. 119) | se deriva de 100/20 = 5, Blanchard (2017, p. 118) | — | — |
| m72 | Burbuja de activos | hecho | macro 72 | De Gregorio (2012, p. 471); De Gregorio (2012, p. 472) | se deriva de (17.24), De Gregorio (2012, p. 471) | — | — |
| m73 | Crisis bancaria (corrida, Diamond-Dybvig) | hecho | macro 73 | Freixas y Rochet (2008, p. 221); Freixas y Rochet (2008, p. 221) | se deriva de p1 C1 + (1 − p1 C1)l, Freixas y Rochet (2008, p. 221) | — | — |
| m74 | Crisis cambiaria (tres generaciones) | hecho | macro 74 | Costain (2002, p. 8); Krugman et al. (2016, p. 514) | reproduce Figura 18A2.1, Krugman et al. (2016, p. 515) | — | — |
| m75 | Sudden stop (freno de capitales) | hecho | macro 75 | Krugman et al. (2016, p. 521) | se deriva de (9.24), De Gregorio (2012, p. 42) | — | — |
| m76 | Crisis de deuda soberana (zona de crisis) | hecho | macro 76 | Romer (2011, p. 636); Romer (2011, p. 637) | se deriva de (12.43), Romer (2011, p. 634) | — | — |
| m77 | Crisis de balanza de pagos | hecho | macro 77 | Krugman et al. (2016, p. 514); De Gregorio (2012, p. 568) | reproduce Figura 20.15, De Gregorio (2012, p. 569) | — | — |
| m78 | Trampa de deuda | hecho | macro 78 | De Gregorio (2012, p. 146); Romer (2011, p. 637) | reproduce Figura 5.1, De Gregorio (2012, p. 147) | — | — |
| m79 | Recesión por shock financiero (acelerador) (extiende m71) | hecho | macro 79 | Romer (2011, p. 444); Kiyotaki y Moore (1997, p. 2) | se deriva de s. n. · solución, Kiyotaki y Moore (1997, p. 16) | — | — |
| m80 | Crisis sistémica (contagio en red) | hecho | macro 80 | Freixas y Rochet (2008, p. 239); Freixas y Rochet (2008, p. 241) | se deriva de Figure 7.3, Freixas y Rochet (2008, p. 240) | — | — |

### Escenarios aplicados

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| m81 | COVID-19 como shock macroeconómico | hecho | macro 81 | Mankiw (2014, p. 426); Mankiw (2014, p. 561) | reproduce Figura 15.7, Mankiw (2014, p. 613) | — | — |
| m82 | Shock petrolero (episodio de m19) | hecho | macro 82 | Mankiw (2014, p. 428); Mankiw (2014, p. 428) | reproduce Figura 15.7, Mankiw (2014, p. 613) | — | — |
| m83 | Shock de alimentos | hecho | macro 83 | Mankiw (2014, p. 426); Dancourt (2016, p. 8) | reproduce Figura 15.7, Mankiw (2014, p. 613) | — | — |
| m84 | Devaluación (expansiva o contractiva) | hecho | macro 84 | Dancourt (2016, p. 7); Dancourt y Mendoza Bellido (2016, p. 5) | se deriva de (12.13), Mendoza Bellido (2015, p. 448) | — | — |
| m85 | Inflación importada (passthrough) | hecho | macro 85 | Dancourt (2016, p. 11); Dancourt (2016, p. 9) | se deriva de 0.2 × 30% = 6, Dancourt (2016, p. 11) | — | — |
| m86 | Alza de tasas de la FED | hecho | macro 86 | Dancourt y Mendoza Bellido (2016, p. 17); Dancourt (2016, p. 5) | se deriva de (12.12), Mendoza Bellido (2015, p. 448) | — | — |
| m87 | Salida de capitales de un emergente | hecho | macro 87 | Dancourt (2016, p. 11); Krugman et al. (2016, p. 521) | se deriva de (7), Dancourt y Mendoza Bellido (2016, p. 9) | — | — |
| m88 | Boom de materias primas | hecho | macro 88 | De Gregorio (2012, p. 228); Dancourt (2016, p. 5) | se deriva de ti, De Gregorio (2012, p. 36) | — | — |
| m89 | Caída del precio del cobre | hecho | macro 89 | Dancourt (2016, p. 4); Dancourt (2016, p. 5) | se deriva de (5), Dancourt y Mendoza Bellido (2016, p. 6) | — | — |
| m90 | Shock de productividad | hecho | macro 90 | Romer (2011, p. 197); Mankiw (2014, p. 561) | reproduce FIGURE 5.3, Romer (2011, p. 212) | — | — |
| m91 | Aumento masivo del gasto público | hecho | macro 91 | Blanchard (2017, p. 343); Blanchard et al. (2014, p. 491) | se deriva de [21.6], Blanchard et al. (2014, p. 490) | — | — |
| m92 | Recesión con inflación (variante de m19) | hecho | macro 92 | Mankiw (2014, p. 426); Mankiw (2014, p. 565) | reproduce Figura 15.7, Mankiw (2014, p. 613) | — | — |
| m93 | Estanflación (episodio de los 70) (episodio de m24: mismo aparato, otra calibración) | hecho | macro 93 | Mankiw (2014, p. 429); Mankiw (2014, p. 428) | reproduce Figura 15.7, Mankiw (2014, p. 613) | — | — |
| m94 | Deflación (espiral de Fisher) | hecho | macro 94 | Mankiw (2014, p. 488); Mankiw (2014, p. 486); Blanchard (2017, p. 184); Blanchard (2017, p. 185) | reproduce Gráfico 9.3, Blanchard (2017, p. 184) | — | — |
| m95 | Trampa de liquidez (episodio) (episodio de m12) | hecho | macro 95 | Mankiw (2014, p. 493); Blanchard et al. (2014, p. 73); Blanchard (2017, p. 471) | se deriva de s. n. · solución, Lawrence (2012, p. 52) | — | — |
| m96 | Crisis de deuda soberana (episodio) (episodio de m76) | hecho | macro 96 | Romer (2011, p. 636); Williamson (2017, p. 364) | reproduce Figura 5.1, De Gregorio (2012, p. 147) | — | — |

### Laboratorio del Perú

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| m97 | Crecimiento del Perú (datos BCRP) | hecho | macro 97; econometria 246 | Dancourt (2016, p. 1); Dancourt (2016, p. 2) | reproduce Gráfico 3, Banco Central de Reserva del Perú (2025, p. 17) | — | — |
| m98 | PIB potencial vs observado del Perú | hecho | macro 98 | Dornbusch et al. (2010, p. 15); De Gregorio (2012, p. 153) | reproduce FIGURA 1-8, Dornbusch et al. (2010, p. 16) | — | — |
| m99 | Inflación peruana (datos BCRP) | hecho | macro 99; econometria 247 | Dancourt (2016, p. 8); Dancourt (2016, p. 9) | reproduce Gráfico 51, Banco Central de Reserva del Perú (2025, p. 110) | — | — |
| m100 | Regla de Taylor del BCRP (datos) | hecho | macro 100 | Mankiw (2014, p. 600); Mankiw (2014, p. 626) | reproduce Figure 12.1, Williamson (2017, p. 468) | — | — |
| m101 | Tasa de referencia → inflación (BCRP) | hecho | macro 101; econometria 255 | Banco Central de Reserva del Perú (2014, p. 112); Mankiw (2014, p. 710) | reproduce Gráfico 4.4, Mendoza Bellido (2012, p. 154) | — | — |
| m102 | Tipo de cambio PEN/USD (datos BCRP) | hecho | macro 102; econometria 254 | Dancourt (2016, p. 13); Dancourt (2016, p. 13) | reproduce Gráfico 5, Dancourt (2016, p. 7) | — | — |
| m103 | Precio del cobre → crecimiento (BCRP) | hecho | macro 103 | Dancourt (2016, p. 4); Dancourt (2016, p. 4) | se deriva de variación 12 meses, Dancourt (2016, p. 4) | — | — |
| m104 | Precio del cobre → tipo de cambio (BCRP) | hecho | macro 104 | Dancourt (2016, p. 11); Krugman et al. (2016, p. 347) | se deriva de variación 12 meses, Dancourt (2016, p. 11) | — | — |
| m105 | Términos de intercambio → PIB vs ingreso (BCRP) | hecho | macro 105 | De Gregorio (2012, p. 36) | se deriva de inb = pnb + ti, De Gregorio (2012, p. 36) | — | — |
| m106 | Inversión pública → crecimiento (BCRP) | hecho | macro 106; econometria 251 | Dancourt (2016, p. 5); Dancourt (2016, p. 12) | reproduce Gráfico 10, Dancourt (2016, p. 17) | — | — |
| m107 | Gasto público → multiplicador fiscal (BCRP) | hecho | macro 107; econometria 260 | Blanchard (2017, p. 343); Sánchez Tapia y Galindo Gil (2013, p. 9); Sánchez Tapia y Galindo Gil (2013, p. 26); Williamson (2017, p. 438) | reproduce Gráfico 46, Banco Central de Reserva del Perú (2025, p. 95) | — | — |
| m108 | Deuda pública → sostenibilidad (BCRP) | hecho | macro 108; econometria 261 | Blanchard et al. (2014, p. 491); De Gregorio (2012, p. 146); Banco Central de Reserva del Perú (2026, p. 98); Banco Central de Reserva del Perú (2026, p. 99) | reproduce SALDO DE DEUDA DEL SPNF, Banco Central de Reserva del Perú (2026, p. 98) | — | — |
| m109 | Exportaciones → crecimiento (BCRP) | hecho | macro 109; econometria 256 | Dancourt (2016, p. 3); Dancourt (2016, p. 11) | se deriva de variación 12 meses, Dancourt (2016, p. 3) | — | — |
| m110 | Shock externo sobre el Perú (síntesis BCRP) | hecho | macro 110 | Dancourt (2016, p. 11); Dancourt y Mendoza Bellido (2016, p. 17); Jiménez (2024, p. 31) | se deriva de z = (x − media)/desviación, Ganiko y Jiménez (2025, p. 1) | — | — |
| m111 | FED → flujo de capitales hacia el Perú (BCRP) | hecho | macro 111 | Dancourt (2016, p. 5); Mankiw (2014, p. 532); Banco Central de Reserva del Perú (2026, p. 133); Dancourt (2016, p. 6) | reproduce Gráfico 18, Banco Central de Reserva del Perú (2026, p. 28) | — | — |
| m112 | Minería → crecimiento y empleo (BCRP) | hecho | macro 112; econometria 258 | Dancourt (2016, p. 4); Jiménez (2013, p. 913) | se deriva de variación 12 meses, Dancourt (2016, p. 2) | — | — |
| m113 | Inflación importada: passthrough (BCRP) | hecho | macro 113 | Dancourt (2016, p. 11); Dancourt (2016, p. 9); Dancourt (2016, p. 9) | reproduce Gráfico 7, Dancourt (2016, p. 10) | — | — |
| m114 | Shock climático: El Niño (Perú) | hecho | macro 114 | Mankiw (2014, p. 426); Dancourt (2016, p. 10) | reproduce Figura 15.7, Mankiw (2014, p. 613) | — | — |
| m115 | Modelo macroeconómico simplificado del Perú (síntesis) | hecho | macro 115 | Sánchez Tapia y Galindo Gil (2013, p. 27); Dancourt (2016, p. 11); Dancourt y Mendoza Bellido (2016, p. 17) | se deriva de (IS), Dancourt y Mendoza Bellido (2016, p. 7) | — | — |

### Los 115 temas del autor, uno a uno

| n.º | tema | destino |
|---|---|---|
| 1 | Flujo circular de la renta | macro/m01 |
| 2 | PIB y componentes de la demanda agregada | macro/m02 |
| 3 | Función de consumo keynesiana | macro/m03 |
| 4 | Multiplicador keynesiano | macro/m04 |
| 5 | Paradoja del ahorro | macro/m05 |
| 6 | Mercado de bienes | macro/m06 |
| 7 | Curva IS | macro/m07 |
| 8 | Mercado monetario | macro/m08 |
| 9 | Curva LM | macro/m09 |
| 10 | Modelo IS-LM completo | macro/m10 |
| 11 | Efecto expulsión (crowding out) | macro/m11 |
| 12 | Trampa de liquidez | macro/m12 |
| 13 | Curva de Phillips | macro/m13 |
| 14 | Curva de Phillips aumentada por expectativas | macro/m14 |
| 15 | Ley de Okun | macro/m15 |
| 16 | Brecha del producto (output gap) | macro/m16 |
| 17 | Ciclo económico | macro/m17 |
| 18 | Shock de demanda agregada | macro/m18 |
| 19 | Shock de oferta | macro/m19 |
| 20 | Demanda agregada (AD) | macro/m20 |
| 21 | Oferta agregada de corto plazo (SRAS) | macro/m21 |
| 22 | Oferta agregada de largo plazo (LRAS) | macro/m22 |
| 23 | Modelo AD-AS completo | macro/m23 |
| 24 | Estanflación | macro/m24 |
| 25 | Ajuste hacia el largo plazo | macro/m25 |
| 26 | Modelo de Solow | macro/m26 |
| 27 | Estado estacionario de Solow | macro/m27 |
| 28 | Regla de oro del capital | macro/m28 |
| 29 | Modelo de Solow con progreso tecnológico | macro/m29 |
| 30 | Convergencia económica | macro/m30 |
| 31 | Trampa de pobreza | macro/m31 |
| 32 | Crecimiento endógeno | macro/m32 |
| 33 | Capital humano y crecimiento | macro/m33 |
| 34 | Teoría cuantitativa del dinero | macro/m34 |
| 35 | Neutralidad del dinero | macro/m35 |
| 36 | Señoreaje | macro/m36 |
| 37 | Creación de dinero y multiplicador monetario | macro/m37 |
| 38 | Regla de Taylor | macro/m38 |
| 39 | Banco central y tasa de interés | macro/m39 |
| 40 | Inflación objetivo | macro/m40 |
| 41 | Credibilidad del banco central | macro/m41 |
| 42 | Expectativas racionales | macro/m42 |
| 43 | Balanza de pagos | macro/m43 |
| 44 | Cuenta corriente | macro/m44 |
| 45 | Tipo de cambio nominal | macro/m45 |
| 46 | Tipo de cambio real | macro/m46 |
| 47 | Paridad del poder adquisitivo (PPP) | macro/m47 |
| 48 | Paridad descubierta de intereses (UIP) | macro/m48 |
| 49 | Modelo Mundell-Fleming | macro/m49 |
| 50 | Trilema macroeconómico | macro/m50 |
| 51 | Modelo IS-MP | macro/m51 |
| 52 | Modelo de oferta y demanda agregada con expectativas | macro/m52 |
| 53 | Modelo Nuevo Keynesiano básico | macro/m53 |
| 54 | Curva IS dinámica | macro/m54 |
| 55 | Curva de Phillips Nuevo Keynesiana | macro/m55 |
| 56 | Regla de Taylor + NKPC + IS | macro/m56 |
| 57 | Modelo de ciclos reales (RBC) | macro/m57 |
| 58 | Shock tecnológico | macro/m58 |
| 59 | Shock monetario | macro/m59 |
| 60 | Shock fiscal | macro/m60 |
| 61 | Shocks de productividad | macro/m61 |
| 62 | Restricción presupuestaria del gobierno | macro/m62 |
| 63 | Deuda pública | macro/m63 |
| 64 | Dinámica deuda/PIB | macro/m64 |
| 65 | Sostenibilidad fiscal | macro/m65 |
| 66 | Déficit fiscal | macro/m66 |
| 67 | Equivalencia ricardiana | macro/m67 |
| 68 | Política fiscal contracíclica | macro/m68 |
| 69 | Austeridad fiscal | macro/m69 |
| 70 | Multiplicadores fiscales | macro/m70 |
| 71 | Crisis financiera | macro/m71 |
| 72 | Burbuja de activos | macro/m72 |
| 73 | Crisis bancaria | macro/m73 |
| 74 | Crisis cambiaria | macro/m74 |
| 75 | Sudden stop | macro/m75 |
| 76 | Crisis de deuda | macro/m76 |
| 77 | Crisis de balanza de pagos | macro/m77 |
| 78 | Trampa de deuda | macro/m78 |
| 79 | Recesión causada por shock financiero | macro/m79 |
| 80 | Modelo de crisis sistémica | macro/m80 |
| 81 | COVID-19 como shock macroeconómico | macro/m81 |
| 82 | Shock petrolero | macro/m82 |
| 83 | Shock de alimentos | macro/m83 |
| 84 | Devaluación | macro/m84 |
| 85 | Inflación importada | macro/m85 |
| 86 | Aumento de tasas de la FED | macro/m86 |
| 87 | Salida de capitales de un país emergente | macro/m87 |
| 88 | Boom de materias primas | macro/m88 |
| 89 | Caída del precio del cobre | macro/m89 |
| 90 | Shock de productividad | macro/m90 |
| 91 | Aumento masivo del gasto público | macro/m91 |
| 92 | Recesión con inflación | macro/m92 |
| 93 | Estanflación | macro/m93 |
| 94 | Deflación | macro/m94 |
| 95 | Trampa de liquidez | macro/m95 |
| 96 | Crisis de deuda soberana | macro/m96 |
| 97 | Modelo de crecimiento del Perú | macro/m97 |
| 98 | PIB potencial vs. PIB observado del Perú | macro/m98 |
| 99 | Inflación peruana | macro/m99 |
| 100 | Regla de Taylor para el BCRP | macro/m100 |
| 101 | Tasa de referencia del BCRP → inflación | macro/m101 |
| 102 | Tipo de cambio PEN/USD | macro/m102 |
| 103 | Precio del cobre → crecimiento peruano | macro/m103 |
| 104 | Precio del cobre → tipo de cambio | macro/m104 |
| 105 | Términos de intercambio → PIB | macro/m105 |
| 106 | Inversión pública → crecimiento | macro/m106 |
| 107 | Gasto público → multiplicador fiscal | macro/m107 |
| 108 | Deuda pública peruana → sostenibilidad fiscal | macro/m108 |
| 109 | Exportaciones → crecimiento | macro/m109 |
| 110 | Shock externo sobre Perú | macro/m110 |
| 111 | FED → flujo de capitales hacia Perú | macro/m111 |
| 112 | Minería → empleo y crecimiento | macro/m112 |
| 113 | Inflación importada | macro/m113 |
| 114 | Shock climático → inflación y producción | macro/m114 |
| 115 | Modelo macroeconómico simplificado del Perú | macro/m115 |

## mate

### I · Funciones y sucesiones

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| x20 | Funciones en economía: lineal, potencia, exponencial, logarítmica y sus transformaciones | hecho | mate 6–7, 19–22, 24–26, 28–29, 37–42, 45–46 | Sydsæter et al. (2021, p. 151); Sydsæter et al. (2021, p. 135); Sydsæter et al. (2021, p. 144) | reproduce Figure 5.1.6, Sydsæter et al. (2021, p. 153) | 2 | matematicas-i 1.6 |

### II · Cálculo diferencial

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| x01 | La derivada como límite y tasa marginal | hecho | mate 47–51, 59–60 | Sydsæter et al. (2021, p. 184); Sydsæter et al. (2021, p. 194); Pemberton y Rau (2016, p. 115) | reproduce Figure 6.2.2, Sydsæter et al. (2021, p. 183) | 1 | matematicas-i 2.1; matematicas-i 3.1; matematicas-i 4.6 |
| x02 | Elasticidad como derivada logarítmica | hecho | mate 63 | Sydsæter et al. (2021, p. 260); Sydsæter et al. (2021, p. 262); Sydsæter et al. (2021, p. 261) | reproduce Figura 15.4, Varian (2012, p. 285); reproduce Figura 15.6, Varian (2012, p. 290) | 1 | matematicas-i 4.5 |
| x03 | Taylor: aproximación y error | hecho | mate 57, 180, 188 | Sydsæter et al. (2021, p. 253); Sydsæter et al. (2021, p. 257); Pemberton y Rau (2016, p. 190) | reproduce Figure 7.4.1, Sydsæter et al. (2021, p. 248); se deriva de (7.5.2), Sydsæter et al. (2021, p. 253) | 1 | — |

### III · Optimización

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| x04 | Óptimo de una variable: primer y segundo orden | hecho | mate 43–44, 64–70 | Pemberton y Rau (2016, p. 150); Pemberton y Rau (2016, p. 151); Sydsæter et al. (2021, p. 341); Sydsæter et al. (2021, p. 348) | reproduce Figure 8.9, Pemberton y Rau (2016, p. 151) | 1 | matematicas-i 4.2; matematicas-i 4.3; matematicas-i 4.4 |

### IV · Optimización con restricciones

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| x05 | Lagrange, precio sombra y envolvente | hecho | mate 76–78 | Sydsæter et al. (2021, p. 739); Pemberton y Rau (2016, p. 375); Sydsæter et al. (2021, p. 761); Pemberton y Rau (2016, p. 376) | reproduce Figure 18.1, Pemberton y Rau (2016, p. 374) | 1 | matematicas-ii 4.1; matematicas-ii 4.3 |
| x06 | Kuhn-Tucker y holgura complementaria | hecho | mate 79–81 | Pemberton y Rau (2016, p. 388); Sydsæter et al. (2021, p. 798); Sydsæter et al. (2021, p. 799) | reproduce Figure 18.4, Pemberton y Rau (2016, p. 389) | 1 | matematicas-ii 4.2 |

### V · Varias variables

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| x07 | Gradiente, curvas de nivel, hessiana y formas cuadráticas | hecho | mate 82–87, 89–90, 104 | Sydsæter et al. (2021, p. 577); Sydsæter et al. (2021, p. 701); Sydsæter et al. (2021, p. 551) | reproduce Figure 14.3.10, Sydsæter et al. (2021, p. 577); reproduce Figure 14.3.9, Sydsæter et al. (2021, p. 575) | 1 | matematicas-ii 2.1; matematicas-ii 2.3; matematicas-ii 2.7; matematicas-ii 3.1; matematicas-ii 3.4; matematicas-ii 3.5 |

### VI · Álgebra lineal

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| x08 | Sistemas lineales, determinante y Cramer | hecho | mate 18, 91–93, 96–101, 106 | Chiang (2006, p. 43); Sydsæter et al. (2021, p. 496); Sydsæter et al. (2021, p. 497); Chiang (2005, p. 11) | reproduce Figure 1.8, Pemberton y Rau (2016, p. 11) | 1 | matematicas-ii 1.5; matematicas-ii 1.7 |
| x09 | Insumo-producto de Leontief | hecho | mate 95 | Sydsæter et al. (2021, p. 534); Chiang (2005, p. 30); Pemberton y Rau (2016, p. 18) | se deriva de (13.9.6), Sydsæter et al. (2021, p. 534) | 1 | matematicas-ii 1.6 |
| x29 | Matriz de contabilidad social: multiplicadores de una inyección exógena | hecho | — | Banco Mundial (1993, sec. 20.131); Banco Mundial (1993, sec. 20.131); Lofgren et al. (2002, p. 3); Sydsæter et al. (2021, p. 534) | se deriva de (13.9.6), Sydsæter et al. (2021, p. 534) | 2 | — |
| x10 | Valores propios y cadenas de Markov | hecho | mate 102–103 | Mankiw (2014, p. 276); Pemberton y Rau (2016, p. 623); Pemberton y Rau (2016, p. 598); Chiang (2005, p. 21); Sydsæter et al. (2021, p. 536) | se deriva de (28.2), Pemberton y Rau (2016, p. 617) | 1 | matematicas-ii 1.10; economia-computacional 5.4 |

### VII · Estática comparativa

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| x11 | Función implícita y estática comparativa | hecho | mate 88, 105, 107–111 | Pemberton y Rau (2016, p. 303); Pemberton y Rau (2016, p. 304); Pemberton y Rau (2016, p. 308); Sydsæter et al. (2021, p. 626); Sydsæter et al. (2021, p. 613) | reproduce Figure 15.3, Pemberton y Rau (2016, p. 302) | 1 | matematicas-i 3.6; matematicas-ii 4.4 |

### VIII · Integración

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| x12 | Integral: área, excedentes, Lorenz y Gini | hecho | mate 112–114, 117–118, 122 | Sydsæter et al. (2021, p. 378); Sydsæter et al. (2021, p. 380); Pemberton y Rau (2016, p. 413); Pemberton y Rau (2016, p. 415) | reproduce Figure 10.4.3, Sydsæter et al. (2021, p. 378); reproduce Figure 19.7, Pemberton y Rau (2016, p. 410); reproduce Figure 19.10, Pemberton y Rau (2016, p. 414) | 1 | matematicas-i 5.3; matematicas-i 5.5; economia-del-desarrollo 3.2; economia-del-desarrollo 3.3 |

### IX · Matemática financiera

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| x13 | Interés compuesto, anualidades y amortización | hecho | mate 119, 123–131, 161 | Sydsæter et al. (2021, p. 415); Sydsæter et al. (2021, p. 420); Ramirez Molinares (s.f., p. 222); Ramirez Molinares (s.f., p. 225); Sydsæter et al. (2021, p. 427) | reproduce Figura 9.3, Serrano Rodríguez (2011, p. 267) | 1 | finanzas-i 1.1; finanzas-i 1.2; finanzas-i 1.3 |
| x14 | VAN y TIR | hecho | micro 110; mate 132–134 | Sydsæter et al. (2021, p. 424); Myers Allen (2010, p. 125); Serrano Rodríguez (2011, p. 104); Myers Allen (2010, p. 123) | reproduce F I g U R A 6.3, Myers Allen (2010, p. 123); reproduce F I g U R A 6.4, Myers Allen (2010, p. 125) | 1 | finanzas-i 2.2; evaluacion-social-de-proyectos 3.2; evaluacion-social-de-proyectos 3.3 |
| x15 | Bonos: precio, duración y convexidad | hecho | — | Mascareñas (2006, p. 10); Mascareñas (2006, p. 22); Mascareñas (2006, p. 23); Tuckman (2002, p. 121) | reproduce FIGURE 5.7, Tuckman (2002, p. 108); reproduce Fig.7, Mascareñas (2006, p. 22) | 1 | finanzas-i 3.1; finanzas-iii 4.1; finanzas-iii 4.2 |
| x27 | Cartera: frontera eficiente y CAPM | hecho | — | Myers Allen (2010, p. 191); Myers Allen (2010, p. 209); Gómez Biscarri (2022, p. 80) | reproduce FIGURA 9.3, Myers Allen (2010, p. 209); reproduce FIGURA 9.5, Myers Allen (2010, p. 212) | 1 | finanzas-i 4.1; finanzas-ii 1.3; finanzas-ii 1.5; finanzas-ii 2.1 |
| x28 | Opciones: binomial y Black-Scholes, griegas | hecho | — | Neftci (2010, p. 187); Kolb y Overdahl (1993, p. 143); Neftci (2010, p. 201); Kolb y Overdahl (1993, p. 116) | reproduce FIGURA 8-3, Neftci (2010, p. 200) | 2 | finanzas-iii 2.2; finanzas-iii 2.3; finanzas-iii 2.4 |

### X · Ecuaciones en diferencias

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| x16 | Primer orden y telaraña | hecho | mate 135–137, 139–142, 156 | Pemberton y Rau (2016, p. 523); Sydsæter et al. (2021, p. 427); Enders (2015, p. 19); Chiang (2005, p. 120) | reproduce F I G U R E 1.3, Enders (2015, p. 19); reproduce Figure 23.3, Pemberton y Rau (2016, p. 525) | 1 | matematicas-iii 2.1; matematicas-iii 2.4 |
| x17 | Segundo orden: multiplicador-acelerador | hecho | mate 138 | Pemberton y Rau (2016, p. 591); Pemberton y Rau (2016, p. 590); Sydsaeter (2006, p. 595) | reproduce Figure 26.3, Pemberton y Rau (2016, p. 592); se deriva de (26.19), Pemberton y Rau (2016, p. 591) | 1 | matematicas-iii 2.2; matematicas-iii 3.4 |

### XI · Ecuaciones diferenciales y fases

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| x18 | Primer orden y diagrama de fase | hecho | mate 143–146, 148–150 | Sydsaeter (2006, p. 627); Sydsæter et al. (2021, p. 432); Sydsæter et al. (2021, p. 436); De la Hoz Gándara y González Montesinos (2000, p. 376) | reproduce El equilibrio estacionario, Xabadia (2022, p. 10) | 1 | matematicas-iii 1.3; matematicas-iii 1.8 |
| x19 | Sistemas 2×2: nodo, foco y silla | hecho | mate 147, 151–155, 157–159 | Pemberton y Rau (2016, p. 630); Pemberton y Rau (2016, p. 634); Chiang (2005, p. 138); Sydsæter et al. (2021, p. 539); Pemberton y Rau (2016, p. 644) | reproduce Figure 28.5, Pemberton y Rau (2016, p. 634); reproduce Figure 28.3, Pemberton y Rau (2016, p. 633) | 1 | matematicas-iii 1.6; matematicas-iii 1.7 |

### XII · Optimización dinámica

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| x21 | Bellman: iteración de la función valor (el problema del pastel y el ahorro) | hecho | mate 162–164 | Krueger (2002, p. 33); Krueger (2002, p. 38); Pavoni (2007, p. 8) | reproduce Figure 3.1, Krueger (2002, p. 39) | 1 | matematicas-iii 4.4; matematicas-iii 4.5; macroeconomia-dinamica 5.1; macroeconomia-dinamica 5.2; economia-computacional 4.2 |
| x22 | Control óptimo y Hamiltoniano: Ramsey | hecho | mate 165–168, 204 | Barro y Sala-I-Martin (2007, p. 103); Barro y Sala-I-Martin (2007, p. 104); Barro y Sala-I-Martin (2007, p. 114) | reproduce Figure 2.1, Barro y Sala-I-Martin (2007, p. 100) | 1 | matematicas-iii 4.2; matematicas-iii 4.3; macroeconomia-dinamica 2.1; crecimiento-economico 4.1 |

### XIII · Métodos numéricos

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| x23 | Raíces: bisección, Newton y secante (convergencia) | hecho | mate 181–183 | Chapra y Canale (2013, p. 143); Chapra y Canale (2013, p. 123); Chapra y Canale (2013, p. 138) | reproduce FIGURA 6.9, Chapra y Canale (2013, p. 143) | 1 | economia-computacional 2.2 |
| x24 | Optimización numérica: gradiente y Newton | hecho | estadistica 226; mate 184–186 | Deisenroth et al. (2020, p. 229); Deisenroth et al. (2020, p. 230); Chapra y Canale (2013, p. 352); Chapra y Canale (2013, p. 353) | reproduce Figure 7.3, Deisenroth et al. (2020, p. 229) | 2 | economia-computacional 2.3 |
| x25 | Integración numérica y Monte Carlo | hecho | estadistica 176, 225; mate 187, 189 | Chapra y Canale (2013, p. 556); Romero Aguilar (2020, p. 41); Romero Aguilar (2020, p. 19) | reproduce FIGURA 22.2, Chapra y Canale (2013, p. 577) | 2 | economia-computacional 2.4; economia-computacional 5.1 |
| x26 | Interpolación, splines y polinomios (Runge) | hecho | mate 23, 27 | Chapra (2023, p. 406); Romero Aguilar (2020, p. 24); Romero Aguilar (2020, p. 54); Chapra (2023, p. 419) | reproduce FIGURA 17.13, Chapra (2023, p. 407) | 2 | economia-computacional 3.1; economia-computacional 3.3 |

### Los 220 temas del autor, uno a uno

| n.º | tema | destino |
|---|---|---|
| 1 | Números reales | no se simula: álgebra elemental: es ejercicio, no un modelo con algo que predecir |
| 2 | Intervalos | no se simula: álgebra elemental: es ejercicio, no un modelo con algo que predecir |
| 3 | Valor absoluto | no se simula: álgebra elemental: es ejercicio, no un modelo con algo que predecir |
| 4 | Potencias | no se simula: álgebra elemental: es ejercicio, no un modelo con algo que predecir |
| 5 | Radicales | no se simula: álgebra elemental: es ejercicio, no un modelo con algo que predecir |
| 6 | Logaritmos | mate/x20 |
| 7 | Exponenciales | mate/x20 |
| 8 | Razones y proporciones | no se simula: álgebra elemental: es ejercicio, no un modelo con algo que predecir |
| 9 | Porcentajes | no se simula: álgebra elemental: es ejercicio, no un modelo con algo que predecir |
| 10 | Tasas de crecimiento | estadistica/e242 |
| 11 | Tasas de variación | estadistica/e242 |
| 12 | Notación matemática | no se simula: álgebra elemental: es ejercicio, no un modelo con algo que predecir |
| 13 | Sumatorias | no se simula: álgebra elemental: es ejercicio, no un modelo con algo que predecir |
| 14 | Productorias | no se simula: álgebra elemental: es ejercicio, no un modelo con algo que predecir |
| 15 | Manipulación algebraica | no se simula: álgebra elemental: es ejercicio, no un modelo con algo que predecir |
| 16 | Ecuaciones | no se simula: álgebra elemental: es ejercicio, no un modelo con algo que predecir |
| 17 | Inecuaciones | no se simula: álgebra elemental: es ejercicio, no un modelo con algo que predecir |
| 18 | Sistemas de ecuaciones | mate/x08 |
| 19 | Concepto de función | mate/x20 |
| 20 | Dominio y rango | mate/x20 |
| 21 | Funciones lineales | mate/x20 |
| 22 | Funciones cuadráticas | mate/x20 |
| 23 | Polinómicas | mate/x26 |
| 24 | Racionales | mate/x20 |
| 25 | Exponenciales | mate/x20 |
| 26 | Logarítmicas | mate/x20 |
| 27 | Funciones por partes | mate/x26 |
| 28 | Funciones inversas | mate/x20 |
| 29 | Composición de funciones | mate/x20 |
| 30 | Función de demanda | micro/u02 |
| 31 | Función de oferta | micro/u02 |
| 32 | Función de costos | micro/u12 |
| 33 | Función de producción | micro/u10 |
| 34 | Función de utilidad | micro/u05 |
| 35 | Función de consumo | macro/m03 |
| 36 | Función de inversión | macro/m06 |
| 37 | Plano cartesiano | mate/x20 |
| 38 | Pendiente | mate/x20 |
| 39 | Rectas | mate/x20 |
| 40 | Intersecciones | mate/x20 |
| 41 | Distancias | mate/x20 |
| 42 | Curvas | mate/x20 |
| 43 | Convexidad | mate/x04 |
| 44 | Concavidad | mate/x04 |
| 45 | Transformaciones | mate/x20 |
| 46 | Desplazamientos | mate/x20 |
| 47 | Límite | mate/x01 |
| 48 | Continuidad | mate/x01 |
| 49 | Derivada | mate/x01 |
| 50 | Interpretación geométrica | mate/x01 |
| 51 | Interpretación económica | mate/x01 |
| 52 | Reglas de derivación | no se simula: técnica de cálculo: es ejercicio; su uso está en x01 a x04 |
| 53 | Derivadas de funciones exponenciales | no se simula: técnica de cálculo: es ejercicio; su uso está en x01 a x04 |
| 54 | Derivadas logarítmicas | no se simula: técnica de cálculo: es ejercicio; su uso está en x01 a x04 |
| 55 | Derivadas de productos | no se simula: técnica de cálculo: es ejercicio; su uso está en x01 a x04 |
| 56 | Regla de la cadena | no se simula: técnica de cálculo: es ejercicio; su uso está en x01 a x04 |
| 57 | Derivadas de orden superior | mate/x03 |
| 58 | Producto marginal | micro/u10 |
| 59 | Costo marginal | mate/x01 |
| 60 | Ingreso marginal | mate/x01 |
| 61 | Utilidad marginal | micro/u05 |
| 62 | Propensión marginal a consumir | macro/m03 |
| 63 | Elasticidad | mate/x02 |
| 64 | Máximos y mínimos | mate/x04 |
| 65 | Condiciones de primer orden | mate/x04 |
| 66 | Condiciones de segundo orden | mate/x04 |
| 67 | Optimización sin restricciones | mate/x04 |
| 68 | Convexidad | mate/x04 |
| 69 | Concavidad | mate/x04 |
| 70 | Optimización económica | mate/x04 |
| 71 | Maximización de beneficios | micro/u13 |
| 72 | Minimización de costos | micro/u11 |
| 73 | Maximización de utilidad | micro/u05 |
| 74 | Optimización de producción | micro/u10 |
| 75 | Elección intertemporal | micro/u09 |
| 76 | Restricciones de igualdad | mate/x05 |
| 77 | Multiplicadores de Lagrange | mate/x05 |
| 78 | Interpretación económica del multiplicador | mate/x05 |
| 79 | Condiciones de Kuhn-Tucker | mate/x06 |
| 80 | Restricciones de desigualdad | mate/x06 |
| 81 | Problemas de programación no lineal | mate/x06 |
| 82 | Funciones de varias variables | mate/x07 |
| 83 | Derivadas parciales | mate/x07 |
| 84 | Gradiente | mate/x07 |
| 85 | Derivada total | mate/x07 |
| 86 | Diferencial total | mate/x07 |
| 87 | Hessiano | mate/x07 |
| 88 | Jacobiano | mate/x11 |
| 89 | Convexidad multivariable | mate/x07 |
| 90 | Concavidad multivariable | mate/x07 |
| 91 | Vectores | mate/x08 |
| 92 | Matrices | mate/x08 |
| 93 | Operaciones matriciales | mate/x08 |
| 94 | Matriz identidad | no se simula: definición |
| 95 | Inversa | mate/x09 |
| 96 | Determinantes | mate/x08 |
| 97 | Rango | mate/x08 |
| 98 | Sistemas lineales | mate/x08 |
| 99 | Eliminación de Gauss | mate/x08 |
| 100 | Espacios vectoriales | mate/x08 |
| 101 | Independencia lineal | mate/x08 |
| 102 | Eigenvalores | mate/x10 |
| 103 | Eigenvectores | mate/x10 |
| 104 | Formas cuadráticas | mate/x07 |
| 105 | Equilibrio | mate/x11 |
| 106 | Sistemas de ecuaciones | mate/x08 |
| 107 | Cambios en parámetros | mate/x11 |
| 108 | Derivadas implícitas | mate/x11 |
| 109 | Teorema de la función implícita | mate/x11 |
| 110 | Teorema de la función inversa | mate/x11 |
| 111 | Estática comparativa | mate/x11 |
| 112 | Integral indefinida | mate/x12 |
| 113 | Integral definida | mate/x12 |
| 114 | Área bajo la curva | mate/x12 |
| 115 | Integración por partes | no se simula: técnica de cálculo: es ejercicio |
| 116 | Integrales múltiples | estadistica/e57 |
| 117 | Excedente del consumidor | mate/x12 |
| 118 | Excedente del productor | mate/x12 |
| 119 | Valor presente | mate/x13 |
| 120 | Probabilidad | estadistica/e45 |
| 121 | Funciones de densidad | estadistica/e45 |
| 122 | Bienestar económico | mate/x12 |
| 123 | Interés simple | mate/x13 |
| 124 | Interés compuesto | mate/x13 |
| 125 | Valor presente | mate/x13 |
| 126 | Valor futuro | mate/x13 |
| 127 | Anualidades | mate/x13 |
| 128 | Descuento | mate/x13 |
| 129 | Tasas efectivas | mate/x13 |
| 130 | Tasas nominales | mate/x13 |
| 131 | Capitalización | mate/x13 |
| 132 | Flujos de caja | mate/x14 |
| 133 | Valor presente neto | mate/x14 |
| 134 | Tasa interna de retorno | mate/x14 |
| 135 | Secuencias | mate/x16 |
| 136 | Recurrencias | mate/x16 |
| 137 | Ecuaciones en diferencias de primer orden | mate/x16 |
| 138 | Ecuaciones lineales | mate/x17 |
| 139 | Estabilidad | mate/x16 |
| 140 | Equilibrio dinámico | mate/x16 |
| 141 | Convergencia | mate/x16 |
| 142 | Divergencia | mate/x16 |
| 143 | Ecuaciones diferenciales | mate/x18 |
| 144 | Primer orden | mate/x18 |
| 145 | Separables | mate/x18 |
| 146 | Lineales | mate/x18 |
| 147 | Sistemas dinámicos | mate/x19 |
| 148 | Equilibrios | mate/x18 |
| 149 | Estabilidad | mate/x18 |
| 150 | Diagramas de fase | mate/x18 |
| 151 | Sistemas de ecuaciones | mate/x19 |
| 152 | Matrices dinámicas | mate/x19 |
| 153 | Eigenvalores | mate/x19 |
| 154 | Estabilidad local | mate/x19 |
| 155 | Estabilidad global | mate/x19 |
| 156 | Puntos fijos | mate/x16 |
| 157 | Saddle paths | mate/x19 |
| 158 | Diagramas de fase | mate/x19 |
| 159 | Dinámica no lineal | mate/x19 |
| 160 | Elección intertemporal | micro/u09 |
| 161 | Valor presente | mate/x13 |
| 162 | Programación dinámica | mate/x21 |
| 163 | Principio de optimalidad | mate/x21 |
| 164 | Ecuación de Bellman | mate/x21 |
| 165 | Hamiltoniano | mate/x22 |
| 166 | Control óptimo | mate/x22 |
| 167 | Condiciones de Euler | mate/x22 |
| 168 | Condiciones de transversalidad | mate/x22 |
| 169 | Espacios de probabilidad | estadistica/e36 |
| 170 | Variables aleatorias | estadistica/e45 |
| 171 | Distribuciones | estadistica/e45 |
| 172 | Esperanza | estadistica/e45 |
| 173 | Varianza | estadistica/e45 |
| 174 | Covarianza | estadistica/e125 |
| 175 | Distribuciones conjuntas | estadistica/e57 |
| 176 | Probabilidad condicional | estadistica/e39 |
| 177 | Teorema de Bayes | estadistica/e39 |
| 178 | Ley de los grandes números | estadistica/e64 |
| 179 | Teorema central del límite | estadistica/e67 |
| 180 | Aproximación numérica | mate/x03 |
| 181 | Bisección | mate/x23 |
| 182 | Newton-Raphson | mate/x23 |
| 183 | Iteración de punto fijo | mate/x23 |
| 184 | Optimización numérica | mate/x24 |
| 185 | Gradiente | mate/x24 |
| 186 | Descenso de gradiente | mate/x24 |
| 187 | Integración numérica | mate/x25 |
| 188 | Diferencias finitas | mate/x03 |
| 189 | Monte Carlo | mate/x25 |
| 190 | Consumidor | micro/u05 |
| 191 | Productor | micro/u11 |
| 192 | Equilibrio de mercado | micro/u02 |
| 193 | Monopolio | micro/u14 |
| 194 | Oligopolio | micro/u17 |
| 195 | Equilibrio general | micro/u30 |
| 196 | Juegos | micro/u21 |
| 197 | Bienestar | micro/u31 |
| 198 | Externalidades | micro/u32 |
| 199 | Bienes públicos | micro/u33 |
| 200 | Modelo keynesiano | macro/m04 |
| 201 | IS-LM | macro/m10 |
| 202 | AD-AS | macro/m23 |
| 203 | Solow | macro/m26 |
| 204 | Ramsey | mate/x22 |
| 205 | Modelos de crecimiento | macro/m32 |
| 206 | Modelos dinámicos | macro/m56 |
| 207 | Expectativas | macro/m42 |
| 208 | Regla de Taylor | macro/m38 |
| 209 | Modelos Nuevo Keynesianos | macro/m56 |
| 210 | RBC | macro/m57 |
| 211 | Regresión matricial | econometria/r01 |
| 212 | Proyección | econometria/r01 |
| 213 | Optimización de MCO | econometria/r01 |
| 214 | Máxima verosimilitud | econometria/r19 |
| 215 | GMM | econometria/r18 |
| 216 | Variables instrumentales | econometria/r16 |
| 217 | Sistemas de ecuaciones | econometria/r15 |
| 218 | Modelos dinámicos | estadistica/e199 |
| 219 | Series temporales | econometria/r26 |
| 220 | Panel | econometria/r23 |

## micro

### I · Fundamentos y mercado

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| u01 | Frontera de posibilidades, costo de oportunidad, ventaja absoluta y comparativa, intercambio | hecho | micro 1–4 | Mankiw (2012, p. 55); Mankiw (2012, p. 56); Mankiw (2012, p. 27); Mankiw (2012, p. 51) | reproduce Figura 2, Mankiw (2012, p. 53) | 1 | comercio-internacional 1.2; comercio-internacional 1.3; comercio-internacional 1.4; comercio-internacional 1.5 |
| u02 | Mercado competitivo: equilibrio, excedentes, elasticidades, impuestos, subsidios y controles | hecho | micro 5–8, 11–12; mate 30–31, 192 | Pindyck y Rubinfeld (2010, p. 384); Pindyck y Rubinfeld (2010, p. 387); Pindyck y Rubinfeld (2010, p. 352); Mankiw (2012, p. 158) | reproduce FIGURA 9.17, Pindyck y Rubinfeld (2010, p. 382); reproduce FIGURA 9.2, Pindyck y Rubinfeld (2010, p. 352); reproduce FIGURA 9.7, Pindyck y Rubinfeld (2010, p. 363) | 1 | microeconomia-i 2.1; economia-publica 4.1; economia-publica 4.2; economia-publica 4.3; organizacion-industrial 2.1 |
| u04 | Arancel y cuota en país pequeño | hecho | micro 13 | Pindyck y Rubinfeld (2010, p. 378); Pindyck y Rubinfeld (2010, p. 377); Mankiw (2012, p. 179); Krugman et al. (2016, p. 204) | reproduce FIGURA 9.15, Pindyck y Rubinfeld (2010, p. 377) | 1 | comercio-internacional 4.1; comercio-internacional 4.2; comercio-internacional 4.6 |

### II · Consumidor

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| u05 | Preferencias, utilidad, restricción y elección óptima (CES; Lagrange) | hecho | micro 14–22; mate 34, 61, 73, 190 | Jehle y Reny (2011, p. 25); Jehle y Reny (2011, p. 26); Nicholson (2012, p. 104); Nicholson (2012, p. 145) | reproduce FIGURA 4.2, Nicholson (2012, p. 97) | 1 | microeconomia-i 1.1 |
| u06 | Efectos sustitución e ingreso: Slutsky y Hicks; variación equivalente y compensatoria | hecho | micro 23–25 | Varian (2012, p. 143); Varian (2012, p. 267); Varian (2012, p. 269); Jehle y Reny (2011, p. 181); Nicholson (2012, p. 146) | reproduce FIGURA 5.4, Nicholson (2012, p. 127) | 1 | microeconomia-i 1.1 |
| u07 | Demanda individual y de mercado, Engel, bien normal, inferior y Giffen; sustitutos y complementarios | hecho | micro 9–10, 26–30 | Varian (2011, p. 217); Varian (2011, p. 218); Varian (2012, p. 107); Jehle y Reny (2011, p. 56); Nicholson (2012, p. 128) | se deriva de problema 8.10, Varian (2011, p. 217); reproduce FIGURA 4.4, Pindyck y Rubinfeld (2010, p. 131) | 1 | microeconomia-i 1.1 |
| u08 | Preferencia revelada: WARP, GARP e índice de Afriat | hecho | micro 31 | Varian (2012, p. 129); Varian (2012, p. 130); Jehle y Reny (2011, p. 96) | reproduce Figura 7.4, Varian (2012, p. 127) | 2 | — |
| u09 | Elección intertemporal en dos periodos (Fisher) | hecho | mate 75, 160 | Varian (2012, p. 190); Varian (2011, p. 234); Varian (2012, p. 191) | reproduce Figura 10.3, Varian (2012, p. 189) | 1 | microeconomia-i 1.3; macroeconomia-ii 1.2 |

### III · Empresa

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| u10 | Producción: producto total, medio y marginal, rendimientos y escala | hecho | micro 32–34, 43–45; mate 33, 58, 74 | Nicholson (2012, p. 185); Nicholson (2012, p. 186); Pindyck y Rubinfeld (2010, p. 226); Nicholson (2012, p. 191) | reproduce FIGURA 6.1, Pindyck y Rubinfeld (2010, p. 223) | 1 | microeconomia-i 1.2 |
| u11 | Minimización de costos: isocuantas e isocostos con CES | hecho | micro 35–37; mate 72, 191 | Nicholson (2012, p. 215); Nicholson (2012, p. 219); Nicholson (2012, p. 228); Jehle y Reny (2011, p. 137) | reproduce FIGURA 8.1, Nicholson (2012, p. 216); reproduce FIGURA 8.2, Nicholson (2012, p. 217) | 1 | microeconomia-i 1.2 |
| u12 | Costos de corto y largo plazo y economías de escala | hecho | micro 39–42; mate 32 | Jehle y Reny (2011, p. 143); Nicholson (2012, p. 238); Pindyck y Rubinfeld (2010, p. 276) | se deriva de (8.63), Nicholson (2012, p. 238) | 1 | microeconomia-i 1.2 |
| u13 | Empresa competitiva: oferta, cierre y entrada libre | hecho | micro 38, 46, 56; mate 71 | Pindyck y Rubinfeld (2010, p. 317); Galarza et al. (2015, p. 182); Jehle y Reny (2011, p. 168) | reproduce FIGURA 9.3, Nicholson (2012, p. 257) | 1 | microeconomia-i 2.1 |

### IV · Estructuras de mercado

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| u14 | Monopolio, Lerner, pérdida de eficiencia y regulación | hecho | micro 47, 58; mate 193 | Pindyck y Rubinfeld (2010, p. 422); Pindyck y Rubinfeld (2010, p. 423); Nicholson (2012, p. 405) | reproduce FIGURA 10.12, Pindyck y Rubinfeld (2010, p. 422) | 1 | microeconomia-i 2.2; organizacion-industrial 2.2; organizacion-industrial 5.5 |
| u56 | Monopolio natural: empresa pública, concesión regulada o monopolio sin regular; costo de los fondos públicos | hecho | — | Gallardo (1999, p. 15); Gallardo (1999, p. 16); Gallardo (1999, p. 17); Dammert Lira et al. (2013, p. 277); Church y Ware (1999, p. 788) | reproduce Figure 25.2, Church y Ware (1999, p. 787) | 2 | organizacion-industrial 5.5 |
| u15 | Discriminación de precios y tarifa en dos partes | hecho | micro 48 | Nicholson (2012, p. 400); Nicholson (2012, p. 403); Church y Ware (1999, p. 166) | reproduce FIGURA 13.5, Nicholson (2012, p. 400) | 1 | organizacion-industrial 2.3; organizacion-industrial 2.4 |
| u16 | Competencia monopolística y diferenciación espacial (Salop) | hecho | micro 49 | Nicholson (2012, p. 437); Freixas y Rochet (2008, p. 84); Church y Ware (1999, p. 418); Pindyck y Rubinfeld (2010, p. 510) | reproduce FIGURA 12.1, Pindyck y Rubinfeld (2010, p. 510) | 2 | microeconomia-ii 3.5; organizacion-industrial 3.4 |
| u17 | Cournot: del monopolio a la competencia; fusiones como escenario | hecho | micro 50, 55, 72; mate 194 | Jehle y Reny (2011, p. 174); Jehle y Reny (2011, p. 175); Church y Ware (1999, p. 237) | reproduce Figure 8.4, Church y Ware (1999, p. 237) | 1 | microeconomia-ii 3.1; microeconomia-ii 3.2; organizacion-industrial 1.6; organizacion-industrial 3.1; organizacion-industrial 3.2; organizacion-industrial 5.6 |
| u18 | Bertrand con producto homogéneo y diferenciado | hecho | micro 51 | Church y Ware (1999, p. 257); Coloma (2002, p. 50) | reproduce Figure 8.16, Church y Ware (1999, p. 261) | 1 | microeconomia-ii 3.3; organizacion-industrial 3.3 |
| u19 | Stackelberg, compromiso y disuasión de entrada | hecho | micro 52, 57, 68–69 | Church y Ware (1999, p. 477); Church y Ware (1999, p. 478); Church y Ware (1999, p. 470) | reproduce Figure 13.6, Church y Ware (1999, p. 477) | 1 | microeconomia-ii 3.4; organizacion-industrial 4.1; organizacion-industrial 4.2; organizacion-industrial 4.3 |
| u20 | Colusión y juego repetido: gatillo, castigo y factor de descuento crítico | hecho | micro 53–54, 66–67 | Gibbons (2006, p. 102); Church y Ware (1999, p. 333) | reproduce Figure 8.8, Church y Ware (1999, p. 245) | 1 | microeconomia-ii 3.6; organizacion-industrial 3.5; organizacion-industrial 3.6 |
| u52 | Concentración de mercado: HHI, CR4 y CR8, número equivalente y Lerner; fusión, entrada y empresa dominante como escenarios | hecho | — | Church y Ware (1999, p. 429); Church y Ware (1999, p. 240); Lipczynski (2009, p. 218); Lipczynski (2009, p. 215) | reproduce Figure 6.1, Lipczynski (2009, p. 224) | 2 | organizacion-industrial 1.6; organizacion-industrial 5.6 |

### V · Teoría de juegos

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| u21 | Juegos 2×2: dominancia, Nash en puras y mixtas; prisionero, coordinación, suma cero | hecho | micro 59–64, 71; mate 196 | Gibbons (2006, p. 40); Gibbons (2006, p. 42) | reproduce Figure 1.3.7, Gibbons (2006, p. 41) | 1 | microeconomia-ii 2.1; microeconomia-ii 2.2; microeconomia-ii 2.3 |
| u22 | Negociación: solución de Nash y ofertas alternadas (Rubinstein) | hecho | micro 65 | Bowles (2010, p. 14); Bowles (2010, p. 17); Osborne y Rubinstein (2006, p. 125); Osborne y Rubinstein (2006, p. 304) | reproduce Figure 304.1, Osborne y Rubinstein (2006, p. 304) | 2 | microeconomia-ii 2.5; microeconomia-ii 2.6 |
| u23 | Información imperfecta e incompleta: equilibrio bayesiano (Cournot con costo privado) | hecho | micro 70 | Pérez (2011, p. 312); Pérez (2011, p. 315); Zapata Lillo (2008, p. 172) | se deriva de (4.5.3a), Zapata Lillo (2008, p. 173) | 2 | microeconomia-ii 2.7; microeconomia-ii 2.8 |

### VI · Información asimétrica

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| u24 | Selección adversa: el mercado de limones | hecho | micro 74–75, 80 | Varian (2012, p. 754); Varian (2012, p. 758); Pindyck y Rubinfeld (2010, p. 716) | reproduce Figura 37.1, Varian (2012, p. 756) | 1 | microeconomia-ii 4.1; microeconomia-ii 5.3 |
| u25 | Señalización en el mercado de trabajo (Spence) | hecho | micro 78 | Pindyck y Rubinfeld (2010, p. 722); Varian (2012, p. 764) | reproduce Figura 17.2, Pindyck y Rubinfeld (2010, p. 723) | 1 | microeconomia-ii 4.3 |
| u26 | Cribado: seguros de Rothschild y Stiglitz | hecho | micro 79 | Nicholson (2012, p. 571); Nicholson (2012, p. 573); Jehle y Reny (2011, p. 412) | reproduce FIGURA 19.3, Nicholson (2012, p. 571) | 2 | microeconomia-ii 4.1 |
| u27 | Riesgo moral y contrato óptimo principal-agente | hecho | micro 76–77, 81 | Laffont y Martimort (2008, p. 160); Laffont y Martimort (2008, p. 161); Tian (2009, p. 423) | se deriva de (4.36), Laffont y Martimort (2008, p. 160) | 1 | microeconomia-ii 4.2; microeconomia-ii 4.4 |

### VII · Riesgo e incertidumbre

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| u28 | Utilidad esperada, aversión al riesgo y prima de riesgo (con Monte Carlo) | hecho | micro 82–87, 89–91 | Jehle y Reny (2011, p. 113); Nicholson (2012, p. 545); Pindyck y Rubinfeld (2010, p. 186) | reproduce Figure 2.6, Jehle y Reny (2011, p. 112) | 1 | — |
| u29 | Demanda de seguro | hecho | micro 88 | Nicholson (2012, p. 549); Jehle y Reny (2011, p. 122) | reproduce FIGURA 18.2, Nicholson (2012, p. 548) | 1 | — |

### VIII · Equilibrio general

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| u30 | Caja de Edgeworth: equilibrio walrasiano, núcleo, Pareto y los dos teoremas | hecho | micro 92–99, 101; mate 195 | Jehle y Reny (2011, p. 252); Jehle y Reny (2011, p. 217); Vial y Zurita (2006, p. 226) | reproduce Figure 5.4, Jehle y Reny (2011, p. 213) | 1 | microeconomia-i 3.1; microeconomia-ii 1.2; microeconomia-ii 1.3; microeconomia-ii 1.4; microeconomia-ii 1.5; microeconomia-ii 1.6; economia-publica 1.3 |

### IX · Bienestar y economía pública

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| u31 | Frontera de utilidad y funciones de bienestar | hecho | micro 102–103; mate 197 | Nicholson (2012, p. 612); Nicholson (2012, p. 614); Jehle y Reny (2011, p. 287) | reproduce FIGURA 21.3, Nicholson (2012, p. 613) | 2 | economia-publica 1.5 |
| u32 | Externalidades: Pigou, Coase y permisos | hecho | micro 100, 104, 108–109; mate 198 | Pindyck y Rubinfeld (2010, p. 749); Pindyck y Rubinfeld (2010, p. 777); Nicholson (2012, p. 592) | reproduce FIGURA 18.1, Pindyck y Rubinfeld (2010, p. 748) | 1 | microeconomia-i 3.2; microeconomia-ii 5.1; economia-publica 3.1; economia-publica 3.2; economia-publica 3.3; economia-publica 3.4; economia-recursos-naturales-ambientales 4.1; economia-recursos-naturales-ambientales 4.2 |
| u53 | Análisis costo-beneficio: VAN económico, tasa social de descuento, precios sombra y sensibilidad | hecho | — | Comisión Europea (2014, p. 55); Comisión Europea (2014, p. 65); Comisión Europea (2014, p. 67); Ministerio de Economía y Finanzas (2019, sec. 1.1) | reproduce Figure VII.3, Comisión Europea (2014, p. 334) | 2 | economia-publica 6.4; evaluacion-social-de-proyectos 3.4; evaluacion-social-de-proyectos 4.2; evaluacion-social-de-proyectos 5.1; evaluacion-social-de-proyectos 5.2 |
| u54 | Microsimulación de una reforma tributaria: recaudación, Gini, Kakwani y Reynolds-Smolensky | hecho | — | Haughton y Khandker (2009, p. 300); Haughton y Khandker (2009, p. 295); Haughton y Khandker (2009, p. 296); Haughton y Khandker (2009, p. 104) | reproduce Figure 15.2, Haughton y Khandker (2009, p. 298) | 2 | economia-publica 4.5; economia-publica 6.3 |
| u57 | Incidencia por deciles: impuesto al consumo e impuesto a la renta; Kakwani de cada impuesto y de la mezcla | hecho | — | Haughton y Khandker (2009, p. 293); Haughton y Khandker (2009, p. 301); Haughton y Khandker (2009, p. 302); Haughton y Khandker (2009, p. 302) | reproduce Figure 15.1, Haughton y Khandker (2009, p. 297) | 2 | economia-publica 4.2 |
| u33 | Bienes públicos: Samuelson y polizón | hecho | micro 105–106; mate 199 | Nicholson (2012, p. 601); Varian (2012, p. 736) | reproduce Figura 36.1, Varian (2012, p. 736) | 1 | microeconomia-ii 5.2; economia-publica 2.1; economia-publica 2.2; economia-publica 2.3; economia-publica 2.4 |
| u34 | Recursos comunes: la pesquería de Gordon y Schaefer | hecho | micro 107 | Xabadia (2022, p. 21); Labandeira y León (2011, p. 14) | reproduce La captura óptima bajo libre acceso, Xabadia (2022, p. 19) | 1 | economia-recursos-naturales-ambientales 3.1; economia-recursos-naturales-ambientales 3.3; economia-recursos-naturales-ambientales 3.4 |
| u50 | Imposición óptima: la regla de Ramsey | hecho | — | Church y Ware (1999, p. 790); Church y Ware (1999, p. 788); Barrantes (2018, p. 78) | reproduce Figure 25.3, Church y Ware (1999, p. 791) | 2 | economia-publica 4.4 |
| u49 | Votante mediano | hecho | — | Pindyck y Rubinfeld (2010, p. 789); Nicholson (2012, p. 618); Pindyck y Rubinfeld (2010, p. 790) | reproduce FIGURA 18.15, Pindyck y Rubinfeld (2010, p. 789) | 2 | economia-publica 5.1; economia-publica 5.2 |

### X · Subastas, mecanismos y emparejamiento

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| u36 | Subastas: primer y segundo precio, equivalencia de ingresos y precio de reserva (Myerson) | hecho | micro 111–118 | Jehle y Reny (2011, p. 432); Jehle y Reny (2011, p. 455) | se deriva de (9.5), Jehle y Reny (2011, p. 431) | 1 | — |
| u37 | Emparejamiento estable: aceptación diferida (Gale y Shapley) | hecho | micro 119 | Varian (2012, p. 341); Varian (2011, p. 312); Varian (2011, p. 313) | se deriva de 17.14, Varian (2011, p. 312) | 2 | — |

### XI · Economía laboral

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| u39 | Oferta de trabajo y equilibrio laboral | hecho | micro 120–122, 124 | Nicholson (2012, p. 486); Varian (2012, p. 180) | reproduce FIGURA 16.3, Nicholson (2012, p. 486) | 1 | macroeconomia-i 2.2 |
| u40 | Monopsonio y salario mínimo | hecho | micro 125–126 | Nicholson (2012, p. 490); Varian (2012, p. 511) | reproduce FIGURA 16.4, Nicholson (2012, p. 490) | 1 | — |
| u41 | Búsqueda y emparejamiento (Diamond, Mortensen y Pissarides) | hecho | micro 128 | Romer (2011, p. 487); Romer (2011, p. 492); Romer (2011, p. 493) | reproduce FIGURE 10.6, Romer (2011, p. 492) | 2 | macroeconomia-ii 3.2 |
| u42 | Capital humano y retorno a la educación (Becker y Mincer) | hecho | micro 123 | Acemoglu (2008, p. 11); Acemoglu (2008, p. 13); Romer (2011, p. 158) | se deriva de (1.10), Acemoglu (2008, p. 12) | 1 | economia-del-desarrollo 4.4 |
| u51 | Discriminación laboral por prejuicio | hecho | micro 127 | Parkin (2010, p. 451); Acemoglu (2008, p. 4) | reproduce FIGURA 19.8, Parkin (2010, p. 451) | 2 | — |

### XII · Economía conductual

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| u43 | Teoría prospectiva: aversión a la pérdida, referencia y probabilidades ponderadas (dotación) | hecho | micro 131–134 | Politser (2008, p. 75); Varian (2012, p. 596); Bowles (2010, p. 20); Varian (2012, p. 597) | reproduce FIGURA 3.1, Bowles (2010, p. 20) | 1 | finanzas-ii 3.4 |
| u44 | Preferencias sociales y cooperación: ultimátum y bien público (Fehr y Schmidt) | hecho | micro 135–136 | Bowles (2010, p. 35); Bowles (2010, p. 25); Bowles (2010, p. 31) | se deriva de TABLA 3.3, Bowles (2010, p. 36) | 2 | — |
| u45 | Descuento hiperbólico, racionalidad limitada y compromiso | hecho | micro 129 | Politser (2008, p. 50); Politser (2008, p. 49); Varian (2012, p. 599) | se deriva de Figure 3–5, Politser (2008, p. 50) | 2 | — |

### XIII · Recursos naturales y comercio

| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |
|---|---|---|---|---|---|---|---|
| u46 | Recurso agotable: regla de Hotelling | hecho | — | Xabadia (2022, p. 13); Xabadia (2022, p. 5); Xabadia (2022, p. 26) | reproduce Renta (R0), Xabadia (2022, p. 24) | 1 | economia-recursos-naturales-ambientales 2.1; economia-recursos-naturales-ambientales 2.2; economia-recursos-naturales-ambientales 2.4 |
| u55 | Renta de un recurso natural: regalía, impuesto a la renta, impuesto a la renta del recurso y participación estatal | hecho | — | International Monetary Fund (2012, p. 19); International Monetary Fund (2012, p. 18); International Monetary Fund (2012, p. 19); International Monetary Fund (2012, p. 52) | se deriva de s. n., International Monetary Fund (2012, p. 26) | 2 | economia-publica 4.1 |
| u47 | Heckscher-Ohlin: Stolper-Samuelson y Rybczynski | hecho | — | Krugman et al. (2016, p. 83); Feenstra (2005, p. 1‑26); Feenstra (2005, p. 1‑30) | reproduce Figura 5.1, Krugman et al. (2016, p. 84) | 2 | comercio-internacional 2.1; comercio-internacional 2.3; comercio-internacional 2.5 |
| u48 | Ecuación de gravedad | hecho | — | Feenstra (2005, p. 5‑21); Krugman et al. (2016, p. 14); Feenstra (2005, p. 5‑19) | se deriva de (5.14), Feenstra (2005, p. 5‑21) | 2 | comercio-internacional 3.5 |

### Los 138 temas del autor, uno a uno

| n.º | tema | destino |
|---|---|---|
| 1 | Escasez, elección y costo de oportunidad | micro/u01 |
| 2 | Frontera de posibilidades de producción | micro/u01 |
| 3 | Ventaja absoluta y ventaja comparativa | micro/u01 |
| 4 | Especialización e intercambio | micro/u01 |
| 5 | Oferta y demanda | micro/u02 |
| 6 | Equilibrio de mercado | micro/u02 |
| 7 | Excedente del consumidor y productor | micro/u02 |
| 8 | Elasticidad-precio de la demanda | micro/u02 |
| 9 | Elasticidad-ingreso | micro/u07 |
| 10 | Elasticidad cruzada | micro/u07 |
| 11 | Impuestos y subsidios | micro/u02 |
| 12 | Controles de precios | micro/u02 |
| 13 | Aranceles y comercio | micro/u04 |
| 14 | Preferencias y elección | micro/u05 |
| 15 | Utilidad | micro/u05 |
| 16 | Utilidad marginal | micro/u05 |
| 17 | Ley de utilidad marginal decreciente | micro/u05 |
| 18 | Curvas de indiferencia | micro/u05 |
| 19 | Restricción presupuestaria | micro/u05 |
| 20 | Elección óptima del consumidor | micro/u05 |
| 21 | Tasa marginal de sustitución | micro/u05 |
| 22 | Solución mediante optimización | micro/u05 |
| 23 | Efecto ingreso | micro/u06 |
| 24 | Efecto sustitución | micro/u06 |
| 25 | Ecuación de Slutsky | micro/u06 |
| 26 | Demanda individual | micro/u07 |
| 27 | Demanda de mercado | micro/u07 |
| 28 | Bienes normales e inferiores | micro/u07 |
| 29 | Bienes Giffen | micro/u07 |
| 30 | Bienes sustitutos y complementarios | micro/u07 |
| 31 | Preferencias reveladas | micro/u08 |
| 32 | Función de producción | micro/u10 |
| 33 | Producto total, medio y marginal | micro/u10 |
| 34 | Ley de rendimientos decrecientes | micro/u10 |
| 35 | Isocuantas | micro/u11 |
| 36 | Isocostos | micro/u11 |
| 37 | Minimización de costos | micro/u11 |
| 38 | Maximización de beneficios | micro/u13 |
| 39 | Costos fijos y variables | micro/u12 |
| 40 | Costo marginal | micro/u12 |
| 41 | Costo medio | micro/u12 |
| 42 | Economías y deseconomías de escala | micro/u12 |
| 43 | Elasticidad de producción | micro/u10 |
| 44 | Productividad | micro/u10 |
| 45 | Cambio tecnológico | micro/u10 |
| 46 | Competencia perfecta | micro/u13 |
| 47 | Monopolio | micro/u14 |
| 48 | Discriminación de precios | micro/u15 |
| 49 | Competencia monopolística | micro/u16 |
| 50 | Duopolio de Cournot | micro/u17 |
| 51 | Modelo de Bertrand | micro/u18 |
| 52 | Modelo de Stackelberg | micro/u19 |
| 53 | Colusión | micro/u20 |
| 54 | Carteles | micro/u20 |
| 55 | Oligopolios | micro/u17 |
| 56 | Entrada y salida de empresas | micro/u13 |
| 57 | Barreras de entrada | micro/u19 |
| 58 | Regulación de monopolios | micro/u14 |
| 59 | Juego estático | micro/u21 |
| 60 | Estrategias dominantes | micro/u21 |
| 61 | Equilibrio de Nash | micro/u21 |
| 62 | Dilema del prisionero | micro/u21 |
| 63 | Juegos de coordinación | micro/u21 |
| 64 | Juegos de suma cero | micro/u21 |
| 65 | Juegos de negociación | micro/u22 |
| 66 | Juegos repetidos | micro/u20 |
| 67 | Cooperación y castigo | micro/u20 |
| 68 | Juegos secuenciales | micro/u19 |
| 69 | Inducción hacia atrás | micro/u19 |
| 70 | Juegos con información imperfecta | micro/u23 |
| 71 | Equilibrios mixtos | micro/u21 |
| 72 | Aplicaciones a oligopolios | micro/u17 |
| 73 | Información perfecta e imperfecta | no se simula: definición: la diferencia se ve al comparar u24 con su caso de información perfecta |
| 74 | Información asimétrica | micro/u24 |
| 75 | Selección adversa | micro/u24 |
| 76 | Riesgo moral | micro/u27 |
| 77 | Problema principal-agente | micro/u27 |
| 78 | Señalización | micro/u25 |
| 79 | Screening | micro/u26 |
| 80 | Mercado de 'limones' | micro/u24 |
| 81 | Contratos e incentivos | micro/u27 |
| 82 | Elección bajo incertidumbre | micro/u28 |
| 83 | Valor esperado | micro/u28 |
| 84 | Utilidad esperada | micro/u28 |
| 85 | Aversión al riesgo | micro/u28 |
| 86 | Neutralidad frente al riesgo | micro/u28 |
| 87 | Propensión al riesgo | micro/u28 |
| 88 | Seguros | micro/u29 |
| 89 | Loterías | micro/u28 |
| 90 | Prima de riesgo | micro/u28 |
| 91 | Teoría de la utilidad esperada | micro/u28 |
| 92 | Economía de intercambio | micro/u30 |
| 93 | Caja de Edgeworth | micro/u30 |
| 94 | Equilibrio walrasiano | micro/u30 |
| 95 | Ley de Walras | micro/u30 |
| 96 | Equilibrio competitivo | micro/u30 |
| 97 | Eficiencia de Pareto | micro/u30 |
| 98 | Primer teorema del bienestar | micro/u30 |
| 99 | Segundo teorema del bienestar | micro/u30 |
| 100 | Fallas del mercado | micro/u32 |
| 101 | Óptimo de Pareto | micro/u30 |
| 102 | Frontera de posibilidades de utilidad | micro/u31 |
| 103 | Funciones de bienestar social | micro/u31 |
| 104 | Externalidades | micro/u32 |
| 105 | Bienes públicos | micro/u33 |
| 106 | Problema del free rider | micro/u33 |
| 107 | Tragedia de los comunes | micro/u34 |
| 108 | Impuestos pigouvianos | micro/u32 |
| 109 | Coase | micro/u32 |
| 110 | Análisis costo-beneficio | mate/x14 |
| 111 | Diseño de mecanismos | micro/u36 |
| 112 | Teorema de revelación | micro/u36 |
| 113 | Subastas | micro/u36 |
| 114 | Subasta inglesa | micro/u36 |
| 115 | Subasta holandesa | micro/u36 |
| 116 | Subasta de primer precio | micro/u36 |
| 117 | Subasta de segundo precio | micro/u36 |
| 118 | Teorema de Myerson | micro/u36 |
| 119 | Diseño de mercados | micro/u37 |
| 120 | Oferta de trabajo | micro/u39 |
| 121 | Demanda de trabajo | micro/u39 |
| 122 | Equilibrio laboral | micro/u39 |
| 123 | Capital humano | micro/u42 |
| 124 | Salarios | micro/u39 |
| 125 | Salario mínimo | micro/u40 |
| 126 | Monopsonio | micro/u40 |
| 127 | Discriminación laboral | micro/u51 |
| 128 | Búsqueda y emparejamiento laboral | micro/u41 |
| 129 | Racionalidad limitada | micro/u45 |
| 130 | Heurísticas | no se simula: la biblioteca no trae un modelo de las heurísticas en general; u43 simula los sesgos que la teoría prospectiva formaliza |
| 131 | Sesgos cognitivos | micro/u43 |
| 132 | Prospect Theory | micro/u43 |
| 133 | Aversión a las pérdidas | micro/u43 |
| 134 | Efecto dotación | micro/u43 |
| 135 | Preferencias sociales | micro/u44 |
| 136 | Cooperación | micro/u44 |
| 137 | Experimentos económicos | no se simula: es un método, no un modelo: u43 y u44 replican experimentos |
| 138 | Economía experimental | no se simula: es un campo, no un modelo |

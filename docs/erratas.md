---
tipo: doc
estado: activo
forma: referencia
titulo: "Erratas halladas en las obras al hacer los simuladores"
creado: 2026-11-24
---
# Erratas halladas en las obras

Salieron al comprobar cada ecuación y cada ejemplo con el cálculo. El número es el id de Calibre; la página, la impresa («h.» es la
hoja del PDF). El simulador usa la forma correcta y lo dice. Son lecturas del laboratorio: antes de citarlas, conviene mirar la hoja.

| obra | dónde | qué dice | qué sale | simulador |
|---|---|---|---|---|
| Coloma | p. 50 | a + c | a − c | u18 |
| Nicholson 794 | ec. 8.11 | 2220 | 1950 | u07 |
| Nicholson 794 | p. 404 | precio medio 9,75 | 10,5 con T = 9 + 9q y q = 6 | u15 |
| Nicholson 794 | p. 402 | P = 11 óptimo con mercados unidos | vender solo al mercado 1 a 15 da 81, más que 75 | u15 |
| Varian 263 | p. 596 | valor esperado 12 (ganar 14 o perder 10) | 2 | u43 |
| Gibbons 500 | figs. 1.3.9–1.3.10 | Left en q = 0 | el texto define q como la probabilidad de Left | u21 |
| Politser 613 | p. 79-80 | (1 − P^γ) y la forma de Prelec | (1 − P)^γ | u43 |
| Politser 613 | h. 65 | K = 0,041 | es logaritmo decimal; ln 1,1 = 0,095 | u45 |
| Bowles 358 | h. 247 | 0,76 | 0,79 con (5.3) | u22 |
| Zapata Lillo 2102 | h. 192 | α/6 y (1−α)/6 cambiados | los de la h. 191 | u23 |
| Feenstra 1728 | h. 33, (1.17) | falta el signo de ŷ₂ y L̂ | | u47 |
| Krugman 200 | fig. 5.1 | la recta −2/3 es «de trabajo» | es la de capital | u47 |
| Church y Ware 1772 | tabla 25.1 | «total surplus» | valoración bruta de los consumidores | u50 |
| Pindyck 727 | p. 789 | con D₃ = D₂ baja el gasto eficiente | con sus rectas sigue en 1 200 | u49 |
| Xabadia 2312 | h. 24, 26–27 | 466,66; agota S en monopolio | 476,19; la restricción es ≤ S | u46 |
| Wooldridge 1203 | p. 150, (6.56) | omite un cambio | + (ȳ_{A,N,2} − ȳ_{A,N,1}) | r35 |
| Sheppard 340 | p. 425, (7.28) | los dos casos al revés | α − γ si e < 0 | r30 |
| Greene 955 | p. 532 | Wald 7,3384 | 7,333 con su tabla 14.1 | r19 |
| Greene 955 | (11-59) | varianza de I | no coincide con las permutaciones | e209 |
| Cameron y Trivedi 726 | h. 612 | +Λ | −Λ | r54 |
| Croissant y Millo 2083 | h. 186 | −0,167 | −0,162 | r25 |
| Croissant y Millo 2083 | h. 275 | falta «I −» | | r32 |
| LeSage 1635 | h. 141, (5.7) | cociente de escalas | σ_i/σ_j | r40 |
| Enders 9609 | h. 480–482 | compara F sin escalar | cifras cruzadas | r29 |
| Enders 9609 | p. 56 | c₆ = 1,187 | −1,187 | e199 |
| Garavito 1148 | cuadro 5 | 1972–2005 | sus 35 datos son 1971–2005 | r41 |
| Gujarati 865 | tabla 10.1; p. 164 | 5,76; 0,746 % | 5,26; 0,708 % | r10, e242 |
| Anderson 896 | p. 887 | Spearman | | e125 |
| Newbold 715 | p. 298 | consistencia | describe el sesgo | e86 |
| Wasserman 250 | p. 113 | último GPA 3,96 | 2,96 | e174 |
| Greenberg 776 | p. 17-18; 68; 38 | α₀ = β₀ = 2; 1/c = 0,6577; falta dθ | 5 y 5; 0,7602 | e163, e170, e169 |
| Larsen y Marx 542 | p. 683 | 6,54 | 6,55 | e117 |
| Valdivieso 9884 | ej. 3.2 | 156 hogares, N = 311 | 155 y 310 | e75 |
| Hastie et al. 9796 | fig. 10.2 | 5,8 % con AdaBoost.M1 | cerca de 12 %, como su fig. 10.9 | e235 |
| Quintana y Mendoza 419 | p. 344 | varianza de I | no coincide con las permutaciones | e209 |
| Sydsæter 9818 | fig. 5.1.6 | vértice en 1 | 2 | x20 |
| Brealey 666 | p. 191 | (29,27)² | (29,7)² | x27 |
| Ramírez | ej. 7.1 | 8 % | 9 % | x13 |
| Romero 8606 | lám. 18 | pesos de Simpson invertidos | | x25 |
| Kolb 707 | p. 123 | descuenta con 1,12 | e^0,12 en la fórmula | x28 |
| Barro y Sala-i-Martin 150 | p. 158-159 | β 0,05 y 0,03 | 0,064 y 0,048 con sus ecuaciones | m119 |
| Galí 483 | cap. 5 | ρ_u = 0,5 | 0,8 en la figura | m121 |
| Mendoza y Herrera 9912 | p. 349 | dirección tras el choque | la contraria, por (9.28)–(9.31) | m123 |
| Acemoglu 1524 | §21.3.1 | L^R(0) | L^R(t) | m122 |
| Barro y Sala-i-Martin 150 | tabla 10.1, panel B (p. 439) | PBI = capital + trabajo + PTF | no suman en Francia (+0,15 pp), Alemania (−0,11), Italia (−0,13), Canadá (+0,03), Japón y Estados Unidos (−0,02); los paneles A, C y D sí, salvo redondeo | m124 |

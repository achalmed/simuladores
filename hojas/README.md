# hojas — las hojas guardadas de la calculadora

Cada `.json` es una hoja de la Calculadora de Simuladores Studio (Calculadora → **Mis hojas**), agrupada por tema. Se abren, se editan y se
guardan desde ahí; una hoja nueva guardada en una de estas carpetas aparece en el menú. Las imágenes que usa una hoja van a su lado.

Las primeras vienen de los archivos de GeoGebra del autor (docencia y matemática para economistas), migrados el 2026-12-23 con
`studio/sim_app/servicios/importar_ggb.py`, que compara cada objeto con el valor que GeoGebra había guardado: coinciden todos salvo uno, `n` en
`optimizacion/max_y_min_de_f_con_dos_variable.json`, donde la hoja halla los nueve puntos críticos y GeoGebra guardó siete.

`tests/studio/test_hojas.py` comprueba que todas se abren, se calculan y se dibujan sin errores.

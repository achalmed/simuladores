---
tipo: doc
estado: activo
forma: guia
titulo: "Cómo se escribe un simulador: contrato, sustento y control de calidad"
creado: 2026-11-23
---
# Cómo se escribe un simulador

El modelo de referencia es `micro/modelos/nivel_04/u17_cournot.py`: se copia su forma, no su contenido.

## 1. Antes de escribir código

1. **¿Merece un simulador?** Solo si hay algo que mover y algo que predecir. Un concepto, una definición o un episodio
   histórico no es un simulador; un tema que es otro modelo con otro valor de un parámetro es un **escenario** de ese
   modelo. `docs/temas.yml` dice el destino de cada tema del autor; `docs/matriz.md` lo reúne.
2. **El sustento primero.** Se busca en la biblioteca y se **lee la hoja** antes de escribir la ecuación:
   `python3 main.py pasaje <calibre_id> "<expresión>"` da hoja, folio y contexto; `--hoja N` la imprime entera. Cada
   modelo lleva al menos dos `Fuente` (una puede bastar si la obra es única), con pasaje literal de 15 palabras como
   mucho que **afirme lo que el modelo usa** (no un título de índice). La página es la impresa; la hoja, la del PDF.
   Si el tema no está en la biblioteca, se dice en `Ficha.referencias` como «pendiente: …» y no se inventa página ni DOI.
3. **El gráfico no se inventa.** Antes de programar `curvas` se busca la figura del tema en las obras
   (`main.py pasaje <id> "Figure .*tema"`) y se **mira la hoja** (`pdftoppm -f N -l N -r 80 -png`). Si existe, el modelo
   dibuja las mismas curvas en los mismos ejes y lo declara en `Ficha.graficos` con
   `FuenteGrafica("reproduce", Fuente(…), "Figure 13.3", ejes, como)`. Solo si ninguna obra consultada la trae se
   **deriva** de una ecuación publicada: `FuenteGrafica("deriva", Fuente(…), "(10.7)", ejes, como, busqueda=[ids])`.
   Se añade a la figura solo lo que sale de las ecuaciones citadas (el desplazamiento de un escenario, un punto con su
   cifra). `auditar` comprueba la hoja, el pasaje y el rótulo.
4. **Las ecuaciones tampoco.** Cada `Ecuacion` lleva `fuente=Fuente(…)` (la hoja donde está, con un pasaje del texto que
   la presenta), `numero="(4.15)"` como está impreso (`"s. n."` si la obra no la numera) y `notacion` si cambian los
   símbolos; y dice su `relacion` con la obra: `"literal"` (la misma, salvo símbolos), `"algebra"` (se deduce de una ecuación
   de la obra: `pasos` dice cuál y cómo) o `"propia"`. **«propia» es ERROR**: una forma que el laboratorio inventó, aunque
   la obra respalde la idea, no entra; se cambia por la de la obra. La derivación va de esas ecuaciones a la siguiente por álgebra, sin pasos propios que la obra no dé o que
   no se sigan de ella.
5. **Ni los experimentos.** Cada `Escenario` lleva `fuente=Fuente(…)`: la hoja donde la obra dice qué pasa en ese cambio.
   Un escenario que ninguna obra respalda se quita.
6. **Se coteja mirando**, no solo citando: `python3 main.py cotejo <disc>/<id>` pone la hoja del libro junto a lo que
   dibuja el modelo. Todo esto es ERROR en las cinco disciplinas, sin excepción.
7. **La notación es la de la fuente citada**, salvo choque con otro modelo del laboratorio; entonces se dice.

## 2. El archivo

`<disciplina>/modelos/nivel_NN/<id>_slug.py`, con `nivel` de `config.SECCIONES` y su `__init__.py`. Solo `numpy`, la
biblioteca estándar, `base` y `config` (así corre en el navegador): nada de scipy, pandas ni archivos. Aleatoriedad con
`np.random.default_rng(semilla)`; la simulación de Monte Carlo, vectorizada y por debajo de 0,15 s por cálculo.

| pieza | regla |
|---|---|
| cabecera | docstring con el modelo, sus ecuaciones y qué temas reúne |
| `_P0` y `Parametro` | 2 a 7 parámetros; `definicion`, `unidad` y `grupo` en todos; el rango entero debe dar cifras finitas (recorta con economía, no con `nan`) |
| `curvas` | 1 a 4 líneas, con nombre corto; `equilibrio` si lo hay; 0 a 3 `puntos`; `anotacion` de 2 o 3 líneas cortas; mathtext en ejes y etiquetas |
| `resultados` | 4 a 9 magnitudes con nombre y unidad; claves **constantes** (no dependen de los valores); números finitos |
| `ecuaciones_calibradas` | 2 a 4 líneas con los valores vigentes |
| `escenarios` | los que una obra respalde (dos bastan), **distintos de la base** y dentro de los rangos, con `lectura` (por qué) y `cadena` (4 a 6 pasos) |
| `verificaciones` | 3 o más y de las que pueden fallar: fórmula analítica contra cálculo numérico independiente, ejemplo resuelto de la obra citada, propiedad (Nash por búsqueda en malla, Euler, dualidad), límites. En Monte Carlo, la tolerancia se justifica con el error estándar |
| `Ficha` | `pregunta`, `contexto`, `autores`, `supuestos`, `variables`, `ecuaciones` con significado, `derivacion` paso a paso, `intuicion`, `equilibrio`, `limitaciones` (incluye «calibración ilustrativa» si lo es), `evolucion` (con qué modelo enlaza, por su id), `fuentes` y `graficos` (§1.3) |

Español con tildes y frases directas. Un resultado que depende de la calibración se dice como tal. Con datos reales, la
serie y su fuente van en la ficha.

## 3. El control de calidad (todo debe dar 0)

```bash
cd ~/Documents/simuladores/<disciplina> && python3 main.py verificar <id>      # teoremas y citas contra la edición
cd ~/Documents/simuladores && python3 main.py auditar <disciplina>/<id> --figuras --avisos   # todo el rango, fórmulas, solapes
```

`auditar` prueba los extremos de cada deslizador y 40 combinaciones, que ningún escenario sea igual a la base, que cada
fórmula se dibuje y que ninguna etiqueta pise a otra ni tape una curva. Un aviso «parámetro sin efecto desde la base»
solo se acepta si ese es el teorema, y entonces se dice en la ficha.

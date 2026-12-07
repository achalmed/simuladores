---
tipo: guia_ia
estado: activo
---
# CLAUDE.md — simuladores (el laboratorio computacional)

Guía para el asistente en este repo; solo dice lo que el `CLAUDE.md` raíz no dice. `AGENTS.md` es un enlace. Léase
antes: `README.md` (uso, estructura, consumidores), `estado.md` y `docs/README.md`.

Laboratorio pedagógico multi-disciplina, **repo propio desde el 2026-10-20** (`SIMULADORES_DIR` de `core/env.py`; antes
`docencia/simuladores` y antes `datafw/simuladores`, con la historia conservada). Es **currículo** —fichas pedagógicas,
verificaciones que son teoremas, animaciones— y lo consumen `docencia` (recursos `{tipo: simulador}` de `curso.yml`,
enlazados por `docencia/scripts/enlazar.py simuladores`), `divulgacion` (`divulgacion/lib/simuladores.py` importa el modelo) y,
desde la fase 4 de la plataforma educativa, los pubs (`catalogo.json`).

## Reglas del repo

- **La interfaz de `base.Modelo` es contrato**: `curvas`, `parametros`, `escenarios`, `verificaciones`,
  `ecuaciones_calibradas` y `ficha` los usa `divulgacion` directamente. No se renombran ni cambian de forma sin migrar
  antes a ese consumidor.
- **`catalogo.json` es GENERADO** (`python3 main.py catalogo --aplicar`) y es el contrato de los pubs: tras añadir o
  cambiar un modelo se regenera, y `main.py catalogo --verificar` debe dar 0. Si cambia un campo, sube `ESQUEMA` en
  `main.py`. Igual **`navegador.json`** (`main.py web --aplicar`, para Pyodide: solo numpy, stdlib, `modelos.*`).
- **Cada disciplina declara su `AREA`** en su `config.py` con el vocabulario cerrado de `docencia/config/areas.yml`
  (decide el pub que publica sus modelos); nunca en el motor.
- **Nada de rutas a otros repos**: `core/` se localiza subiendo carpetas (`_datos_bcrp.py`, `fuentes.py`) y desde ahí
  `DATAFW_DIR` y la biblioteca; ningún `docencia/…` ni `../` hacia fuera.
- **Simuladores Studio (`studio/`) es un laboratorio de simulación sobre `VentanaBase` de `gui-comun` 3.0**
  (`docs/reingenieria.md`): el centro es el gráfico, nunca una tabla, y un resultado no es válido si fallan sus
  verificaciones; F5 corre, Ctrl+T verifica, Ctrl+Intro escribe tras confirmar; `/usr/bin/python3` y el `.venv`.

## Estructura: un laboratorio, varias disciplinas hermanas

El MOTOR compartido (agnóstico a la disciplina) vive en la RAÍZ: `base.py` (dataclasses, cálculo, verificación; SIN
matplotlib), `graficos.py` (render matplotlib: colocación automática de etiquetas anti-solape, dibujo progresivo),
`laboratorio.py` (láminas de experimento), `app.py` (LA aplicación: `python3 main.py` sin argumentos abre el recorrido
pedagógico progresivo; los subcomandos CLI son herramientas técnicas) y `reporte.py` (MD). Cada disciplina es una
subcarpeta con su propio `config.py`/`main.py`/`modelos/`: `macro/`, `estadistica/`, `micro/` (ids `u`), `econometria/`
(`r`) y `mate/` (`x`). El CLI (`disciplina.py`) y la paleta (`estilo.py`) son del motor: una disciplina nueva no los copia.
El `main.py` de cada disciplina añade la raíz al `sys.path` (motor) y su carpeta
primero (su `config` y `modelos` ganan): así se comparte el motor sin copiarlo. Correr: `cd <disciplina> && python3
main.py …`. Los `docs/`, `salidas/` (regenerables, no se versionan) y la `matriz_trazabilidad.csv` de cada disciplina
viven en su subcarpeta. Código común de un nivel va en `modelos/nivel_NN/_*.py` (el guion bajo lo excluye del
descubrimiento).

## Reglas de un modelo

Un modelo = un archivo `modelos/nivel_NN/<id>_slug.py` con `Ficha` pedagógica completa (contexto histórico, autores,
supuestos, ecuaciones explicadas, intuición, limitaciones, evolución; derivación LaTeX en estadística), `escenarios`
con lectura y `verificaciones` numéricas (identidades exactas, convergencias con tolerancia; en estadística, los
TEOREMAS: $E[\bar X]=\mu$, TCL…; si un curso lo usa, `Ficha.pedagogia`, `docs/pedagogia.md`). Plantilla académica de 20 puntos en §2 del diseño de macro: modelos nuevos traen
`pregunta`, `cadena` de transmisión por escenario y, cuando aplique, `derivacion`/`variables`/`ecuaciones_calibradas`/`grupo`. Reglas duras: procedencia declarada (sin citas de página no
verificadas; regla 00a de datafw): en estadística, `Ficha.fuentes` con `base.Fuente(calibre_id, pagina, pagina_pdf,
pasaje)` que `fuentes.py` comprueba contra la hoja del PDF (`main.py fuentes`); la procedencia por defecto es de cada
disciplina (`config.PROCEDENCIA_POR_DEFECTO`), nunca del motor; calibraciones didácticas ≠ datos oficiales; `python3
main.py verificar` al 100 % y fila en la `matriz_trazabilidad.csv` de su disciplina antes de dar un modelo por bueno;
aleatoriedad con `np.random.default_rng(semilla)`. Figuras con tipografía académica (mathtext STIX, notación `$…$` en
ejes y leyendas; opción `USAR_TEX_COMPLETO` en config). Cada concepto se DERIVA, SIMULA y VISUALIZA: no es una fórmula
(regresión = derivar $\hat\beta=(X'X)^{-1}X'Y$, no llamar `lm()`).

**Un modelo nuevo se escribe con `docs/modelo-nuevo.md`** (referencia: `micro/…/u17_cournot.py`): la hoja se lee antes
que la ecuación (`main.py pasaje`), citas comprobadas (`EXIGIR_FUENTES` en micro, econometría y mate), **el gráfico reproduce una figura publicada o se
deriva de una ecuación citada** (`Ficha.graficos`, nunca inventado) y
`main.py auditar <disc>/<id> --figuras --avisos` en 0. El destino de cada tema del autor está en `docs/temas.yml` y los modelos
previstos, en el `temario.yml` de su disciplina (`docs/matriz.md` es GENERADO: `main.py matriz --aplicar`); un tema que es otro valor de un parámetro es un escenario.
LaTeX → mathtext solo por `mathtexto.py`.

## Disciplinas

- **`macro/`** (m01–m123): el nivel 12 es el Perú con datos del BCRP, leídos de `datafw/data/raw/bcrp/` **por nombre**
  (`macro/modelos/nivel_12/_datos_bcrp.py` localiza `DATAFW_DIR`; sin él, el snapshot anual de `_series_bcrp.py`). Se verifica
  contra el dato real, no contra una calibración. Diseño: `macro/docs/laboratorio-macro.md`.
- **`estadistica/`** (e): los números que citan los modelos son anclas, no se renumeran. Dos renderizadores: matplotlib y
  **Manim** (`estadistica/animaciones/`, env conda `manim-datafw` sobre Miniconda, receta versionada en
  `estadistica/animaciones/manim-datafw.yml`: `manimpango` no tiene wheel para el Python del sistema; comunes en `_comun.py`).
- **`micro/`** (u), **`econometria/`** (r; Monte Carlo con parámetros conocidos, no duplica `datafw/pipeline/`) y **`mate/`** (x).

## Relación con el resto del ecosistema

- Datos reales: de `datafw` por nombre (`core/env.py`), nunca por rutas relativas ni copias; aquí no se adquieren.
- Cursos: `curso.yml` enlaza `{tipo: simulador, archivo: simuladores/<disciplina>/modelos/…}` (`enlazar.py simuladores` propone, `enlazar.py verificar` comprueba).

## Cómo se verifica un cambio

El `.venv` del repo es el intérprete de la suite (`entorno: venv`): el Python del sistema no trae matplotlib.
Se crea con `/usr/bin/python3 -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt`.

```bash
cd ~/Documents/simuladores
.venv/bin/python main.py verificar && .venv/bin/python main.py catalogo --verificar && .venv/bin/python main.py web --verificar   # al 100 % y contratos al día
.venv/bin/python main.py auditar && .venv/bin/python main.py matriz --verificar   # todo el rango sin errores; cada tema con un destino
.venv/bin/python -m py_compile *.py */main.py */config.py
cd ~/Documents && python3 core/archivos.py validar simuladores --linea-base "$LINEA_BASE_VALIDADOR"
cd ~/Documents/divulgacion && .venv/bin/python main.py doctor   # «simuladores (N modelos en uso)» en verde
```

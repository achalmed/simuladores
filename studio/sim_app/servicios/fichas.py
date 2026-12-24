"""studio/sim_app/servicios/fichas.py — la ficha pedagógica de un modelo en Markdown (sin Qt), para `GuiComun.VistaTexto`,
en el orden del encargo (reingeniería L9): objetivo (la pregunta), fundamento teórico (contexto, autores, intuición),
ecuaciones (su LaTeX dibujado con mathtext si se le pasa la imagen, y su significado), derivación, variables,
parámetros (rango, unidad y definición), supuestos, limitaciones, interpretación de los resultados (equilibrio y la
lectura de cada escenario), resultados de aprendizaje y ejercicios del alumno (si el modelo los trae), evolución, procedencia, referencias y fuentes. La ficha es lo que el modelo declara (`base.Ficha`): aquí no se corrige ni se completa nada."""
from __future__ import annotations

import re
from pathlib import Path


def _lista(items) -> str:
    return "\n".join(f"- {str(i).strip()}" for i in items if str(i).strip())


def _alternativo(texto: str) -> str:
    """El texto alternativo de una ecuación dibujada, sin barras ni marcas de Markdown: el importador de Markdown de Qt
    parte el texto alternativo en cada escape (`\\,` en `b\\,Q`) e inserta la imagen una vez por trozo (la ecuación salía
    repetida tres veces)."""
    return " ".join(re.sub(r"[\\*_`\[\]<>{}]", " ", texto).split())


def cita_por_id(fuente) -> str:
    """La cita cuando no hay resolutor de la biblioteca: el libro por su id y la página impresa."""
    return f"Calibre {fuente.calibre_id}, p. {fuente.pagina}"


def origen_ecuacion(e, citar=cita_por_id) -> str:
    """De qué obra sale una ecuación, en una línea: su número impreso, si es literal o qué pasos llevan a ella y qué
    símbolos cambian. Vacío si la ecuación no declara su fuente (el motor lo da por error)."""
    fuente = getattr(e, "fuente", None)
    if fuente is None:
        return ""
    numero = f" {e.numero}" if e.numero and e.numero != "s. n." else " sin número"
    donde = f"{citar(fuente)}, ecuación{numero}"
    texto = f"Es la de {donde}." if e.relacion == "literal" else f"Sale de {donde}: {e.pasos.strip().rstrip('.')}."
    return texto + (f" Símbolos: {e.notacion.strip().rstrip('.')}." if e.notacion else "")


def origen_escenario(e, citar=cita_por_id) -> str:
    fuente = getattr(e, "fuente", None)
    return f"Experimento de {citar(fuente)}" + (f": {fuente.afirma.strip().rstrip('.')}." if fuente.afirma else ".") if fuente is not None else ""


def _latex(texto: str, imagen: Path | None) -> str:
    if imagen is not None:
        return f"![{_alternativo(texto)}]({Path(imagen).as_uri()})"
    return f"`{texto}`"


def markdown(modelo, fila: dict | None = None, procedencia_por_defecto: str = "", imagenes: dict | None = None,
             archivo: str = "", pedagogia: str = "", citar=cita_por_id) -> str:
    """El Markdown de la ficha del modelo. `imagenes` = {latex: ruta del PNG} para las ecuaciones ya dibujadas;
    `pedagogia`, los resultados de aprendizaje y los ejercicios con sus claves (`pedagogia.markdown` del motor, que
    el controlador pide al laboratorio activo), tras la interpretación de los resultados."""
    imagenes = imagenes or {}
    F = getattr(modelo, "ficha", None)
    fila = fila or {}
    titulo = f"# {modelo.id} · {modelo.nombre}" if modelo.id else f"# {modelo.nombre}"
    cabecera = [titulo]
    datos = []
    if fila.get("seccion"):
        datos.append(f"**Sección**: {fila['seccion']}" + (f" (nivel {fila['nivel']})" if fila.get("nivel") else ""))
    if fila.get("area"):
        datos.append(f"**Área**: {fila['area']}")
    if archivo:
        datos.append(f"**Archivo**: `{archivo}`")
    if fila.get("cursos"):
        datos.append("**Cursos**: " + "; ".join(f"{c['curso']} · tema {c['tema']}" for c in fila["cursos"]))
    if datos:
        cabecera.append(_lista(datos))
    if F is None:
        return "\n\n".join(cabecera + ["Este modelo no trae ficha pedagógica."])
    partes = cabecera
    if F.pregunta:
        partes.append(f"## Objetivo\n\n*{F.pregunta}*")
    fundamento = [t for t in (F.contexto, f"**Autores**: {F.autores}" if F.autores else "", F.intuicion) if t]
    if fundamento:
        partes.append("## Fundamento teórico\n\n" + "\n\n".join(fundamento))
    if F.ecuaciones:
        ecu = []
        for e in F.ecuaciones:
            ecu.append(f"**{e.nombre}**\n\n{_latex(e.latex, imagenes.get(e.latex))}\n\n{e.significado}"
                       + (f"\n\n*{o}*" if (o := origen_ecuacion(e, citar).replace("*", "∗")) else ""))
        partes.append("## Ecuaciones\n\n" + "\n\n".join(ecu))
    if F.derivacion:
        partes.append("## Derivación\n\n" + "\n\n".join(_latex(p, imagenes.get(p)) for p in F.derivacion))
    if F.variables:
        partes.append("## Variables\n\n" + "\n".join(f"- **{s}**: {d}" for s, d in F.variables))
    parametros = list(getattr(modelo, "parametros", []) or [])
    if parametros:
        filas = ["| parámetro | valor base | rango | unidad | qué significa |", "|---|---|---|---|---|"]
        for q in parametros:
            filas.append(f"| {q.etiqueta or q.nombre} (`{q.nombre}`) | {q.valor:g} | {q.minimo:g} – {q.maximo:g} | {q.unidad or '—'} | "
                         f"{(q.definicion or q.grupo or '—').replace('|', '/')} |")
        partes.append("## Parámetros\n\n" + "\n".join(filas))
    if F.supuestos:
        partes.append("## Supuestos\n\n" + _lista(F.supuestos))
    if F.limitaciones:
        partes.append("## Limitaciones\n\n" + _lista(F.limitaciones))
    interpretacion = []
    if F.equilibrio:
        interpretacion.append(F.equilibrio)
    for e in getattr(modelo, "escenarios", []) or []:
        if e.lectura:
            interpretacion.append(f"- **{e.descripcion}**: {e.lectura}" + (f" ({' → '.join(e.cadena)})" if e.cadena else "")
                                  + (f" {o}" if (o := origen_escenario(e, citar)) else ""))
    if interpretacion:
        partes.append("## Interpretación de los resultados\n\n" + "\n".join(interpretacion))
    if pedagogia.strip():
        partes.append(pedagogia.strip())
    if F.evolucion:
        partes.append(f"## Lo que viene después\n\n{F.evolucion}")
    procedencia = F.procedencia or procedencia_por_defecto
    if procedencia:
        partes.append(f"## Procedencia\n\n{procedencia}")
    if F.referencias:
        partes.append("## Referencias bibliográficas\n\n" + _lista(F.referencias))
    if F.fuentes:
        partes.append("## Fuentes verificables\n\n" + _lista(f"calibre {f.calibre_id}, p. {f.pagina} (hoja {f.pagina_pdf}): «{f.pasaje}»" + (f" — {f.afirma}" if f.afirma else "") for f in F.fuentes))
    if getattr(F, "graficos", None):
        verbo = {"reproduce": "reproduce", "deriva": "se deriva de"}
        partes.append("## De dónde sale el gráfico\n\n" + _lista(
            f"{verbo.get(g.modo, g.modo)} **{g.figura}** de {citar(g.fuente)}. Ejes: {g.ejes}. {g.como}" for g in F.graficos))
    if modelo.notas:
        partes.append(f"## Notas de la figura\n\n{modelo.notas}")
    return "\n\n".join(partes) + "\n"


def _frase(t: str) -> str:
    t = (t or "").strip()
    return t[:1].upper() + t[1:]


def ecuaciones(F, dibujar, citar=cita_por_id) -> list[dict]:
    """Las ecuaciones de la ficha listas para su tarjeta; `dibujar(latex, tam)` da la imagen (o «»)."""
    return [{"n": i, "total": len(F.ecuaciones), "nombre": _frase(e.nombre), "imagen": dibujar(e.latex, 20), "texto": e.latex,
             "significado": _frase(e.significado), "origen": origen_ecuacion(e, citar)} for i, e in enumerate(F.ecuaciones, 1)]


ABIERTOS = ("Fundamento", "Ecuaciones")          # los bloques de la ficha que se ven sin desplegar nada


def bloques(modelo, fila: dict | None = None, procedencia_por_defecto: str = "", pedagogia: str = "", citar=cita_por_id,
            dibujar=lambda latex, tam: "", separar=lambda etiqueta, nombre: (etiqueta, ""), simbolo=lambda s: s) -> list[dict]:
    """La ficha como bloques para la vista (`Ficha.qml`): lo mismo que `markdown`, en el mismo orden, con su forma."""
    F, fila = getattr(modelo, "ficha", None), fila or {}
    if F is None:
        return []
    datos = [x for x in (modelo.id, fila.get("seccion"), fila.get("area")) if x]
    from sim_app.servicios.indice import nombre_de_curso
    cursos = "; ".join(f"{nombre_de_curso(c['curso'])} {c['tema']}" for c in fila.get("cursos") or [])
    B = [{"tipo": "cabecera", "titulo": "", "nombre": modelo.nombre, "pregunta": F.pregunta or "",
          "datos": " · ".join(datos) + (f"\nCursos: {cursos}" if cursos else ""), "abierto": True, "cuenta": 0}]

    def agrega(tipo, titulo, **kw):
        # divulgación progresiva: se abre con lo que responde «qué dice el modelo»; lo demás, plegado bajo su título
        cuenta = len(kw.get("filas") or []) or sum(len(x["filas"]) for x in kw.get("listas") or [])
        B.append(dict(tipo=tipo, titulo=titulo, abierto=titulo in ABIERTOS, cuenta=cuenta, **kw))

    fundamento = [x for x in (F.contexto, F.intuicion, f"**Autores:** {F.autores}" if F.autores else "") if x]
    if fundamento:
        agrega("texto", "Fundamento", parrafos=fundamento)
    if F.ecuaciones:
        agrega("ecuaciones", "Ecuaciones", filas=ecuaciones(F, dibujar, citar))
    if F.derivacion:
        agrega("pasos", "Derivación", filas=[{"imagen": dibujar(x, 17), "texto": x} for x in F.derivacion])
    if getattr(F, "graficos", None):
        verbo = {"reproduce": "Reproduce", "deriva": "Se deriva de"}
        agrega("lista", "De dónde sale el gráfico", filas=[f"{verbo.get(g.modo, g.modo)} **{g.figura}**, de {citar(g.fuente)}. Ejes: {g.ejes.rstrip('.')}. {_frase(g.como)}" for g in F.graficos])
    if F.variables:
        agrega("tabla", "Variables", columnas=["Símbolo", "Qué es"], filas=[[{"texto": str(s), "fuerte": True}, {"texto": _frase(d)}] for s, d in F.variables])
    filas = []
    for q in list(getattr(modelo, "parametros", []) or []):
        texto, s = separar(q.etiqueta or q.nombre, q.nombre)
        celda = {"texto": s, "imagen": dibujar(simbolo(s), 15)} if s else {"texto": ""}
        if celda.get("imagen") == "":
            celda = {"texto": s, "fuerte": True}
        filas.append([celda, {"texto": texto + (f" ({q.unidad})" if q.unidad else ""), "fuerte": True}, {"texto": f"{q.valor:g}"},
                      {"texto": f"{q.minimo:g} a {q.maximo:g}"}, {"texto": _frase(q.definicion or q.grupo)}])
    if filas:
        agrega("tabla", "Parámetros", columnas=["", "Nombre", "Base", "Rango", "Qué significa"], filas=filas)
    listas = [{"titulo": n, "filas": [str(x).strip() for x in xs]} for n, xs in (("Supuestos", F.supuestos), ("Hasta dónde llega", F.limitaciones)) if xs]
    if listas:
        agrega("dos", "Supuestos y límites", listas=listas)
    if F.equilibrio:
        agrega("texto", "Interpretación de los resultados", parrafos=[F.equilibrio])
    esc = [{"titulo": _frase(e.descripcion), "lectura": e.lectura or "", "cadena": "  →  ".join(e.cadena or []), "origen": origen_escenario(e, citar)}
           for e in getattr(modelo, "escenarios", []) or []]
    if esc:
        agrega("escenarios", "Experimentos", filas=esc)
    if pedagogia.strip():
        agrega("texto", "En el aula", parrafos=[pedagogia.strip()])
    if F.evolucion:
        agrega("texto", "Lo que viene después", parrafos=[F.evolucion])
    if F.fuentes:
        agrega("lista", "Fuentes comprobadas", filas=[f"{citar(f)}" + (f": {f.afirma}" if f.afirma else "") + f" — «{f.pasaje}»" for f in F.fuentes])
    if F.referencias:
        agrega("lista", "Referencias", filas=[str(x).strip() for x in F.referencias])
    if modelo.notas:
        agrega("texto", "Notas de la figura", parrafos=[modelo.notas])
    procedencia = F.procedencia or procedencia_por_defecto
    if procedencia:
        agrega("texto", "Procedencia", parrafos=[_frase(procedencia.replace(" (Ficha.fuentes)", ""))])
    return B


def escenario_markdown(e, propio: bool = False) -> str:
    """La lectura de un escenario: la descripción, los cambios, la lectura y el mecanismo de transmisión."""
    cambios = ", ".join(f"{k} = {v:g}" if isinstance(v, (int, float)) else f"{k} = {v}" for k, v in (e.get("cambios") if isinstance(e, dict) else e.cambios).items())
    descripcion = e.get("descripcion") if isinstance(e, dict) else e.descripcion
    lectura = e.get("lectura", "") if isinstance(e, dict) else e.lectura
    cadena = e.get("cadena", []) if isinstance(e, dict) else e.cadena
    partes = [f"**{descripcion}**" + (" · escenario propio del studio" if propio else ""), f"Cambios: {cambios or 'ninguno (la base)'}"]
    if lectura:
        partes.append(lectura)
    if cadena:
        partes.append("Mecanismo:\n\n" + "\n".join(f"{i}. {p}" for i, p in enumerate(cadena, 1)))
    return "\n\n".join(partes)

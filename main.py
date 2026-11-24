#!/usr/bin/env python3
"""simuladores/main.py — el laboratorio entero: catálogo de modelos para los consumidores y verificación de todas las disciplinas.

Objetivo: dar a los pubs (y a quien no corre Python del laboratorio) un contrato estable, `catalogo.json`, con cada
  modelo de cada disciplina: id, título, área y nivel, parámetros, escenarios y la ficha resumida.
Método: cada disciplina (`<carpeta>/config.py` + `<carpeta>/modelos/`) se carga con `sys.path` y `sys.modules`
  aislados, como hace `divulgacion/lib/simuladores.py`: las disciplinas comparten nombres (`config`, `modelos`).
  El JSON es determinista (orden fijo, sin fecha) para que `catalogo --verificar` detecte un catálogo desfasado.
Uso:
  python3 main.py catalogo                 # imprime el catálogo (simula: no escribe nada)
  python3 main.py catalogo --aplicar       # escribe catalogo.json en la raíz del repo
  python3 main.py catalogo --verificar     # 0 si catalogo.json está al día · 1 si está desfasado o falta
  python3 main.py verificar                # `main.py verificar` de cada disciplina (salida 0 solo si todas pasan)
  python3 main.py web                      # qué modelos corren en el navegador (simula: no escribe nada)
  python3 main.py web --aplicar            # escribe navegador.json (archivos .py mínimos, metadatos y vista inicial)
  python3 main.py web --verificar          # 0 si navegador.json está al día · 1 si está desfasado o falta
  python3 main.py pedagogia                # las fichas pedagógicas: resultados, ejercicios, errores y avisos
  python3 main.py pedagogia --verificar    # 1 si alguna ficha pedagógica tiene errores
  python3 main.py pedagogia macro/m04 --formato alumno|docente|banco   # la hoja del alumno, la guía o los ítems
Límite: el catálogo describe los modelos, no los ejecuta; las cifras de un escenario se calculan con el modelo.
  navegador.json no duplica ecuaciones: lista los .py que el navegador ejecuta con Pyodide (navegador.py).
"""
from __future__ import annotations

import argparse
import ast
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")      # las disciplinas importan matplotlib en su config: sin pantalla

RAIZ = Path(__file__).resolve().parent
CATALOGO = RAIZ / "catalogo.json"
ESQUEMA = 2                                       # versión del contrato de catalogo.json (sube si cambia un campo)
                                                  # 2 (2026-11-24): ficha.pedagogia, solo si está verificada
NAVEGADOR = RAIZ / "navegador.json"
ESQUEMA_WEB = 2                                   # versión del contrato de navegador.json (sube si cambia un campo)
                                                  # 2 (2026-11-24): ficha.pedagogia, solo si está verificada
MOTOR_WEB = ("base.py", "navegador.py")           # el motor que el navegador necesita (sin graficos/app: matplotlib)
# Lo que un modelo puede importar para correr en Pyodide: biblioteca estándar sin archivos ni procesos, numpy y el
# motor. Cualquier otra cosa (pathlib, json, glob, importlib, sys…) delata que el modelo lee datos de disco (datafw).
_IMPORTS_WEB = {"__future__", "math", "cmath", "itertools", "functools", "collections", "dataclasses", "statistics",
                "random", "typing", "numpy", "base", "config"}
PUNTOS_INICIAL = 300                              # puntos por línea en la vista inicial guardada (la figura sin Pyodide)
LENTO_WEB = 0.3                                   # segundos en CPython por cálculo: más que esto no va al navegador
                                                  # (Pyodide es 2-4 veces más lento; el más lento admitido mide 0,15 s)
_AJENOS = ("config", "base", "graficos", "laboratorio", "reporte", "fuentes", "app", "modelos", "pedagogia", "estilo", "disciplina", "auditoria", "pasajes")


def disciplinas() -> list[Path]:
    """Carpetas con `config.py`, `main.py` y `modelos/`: cada una es una disciplina (macro, estadistica…)."""
    return sorted(d for d in RAIZ.iterdir()
                  if d.is_dir() and (d / "config.py").is_file() and (d / "main.py").is_file() and (d / "modelos").is_dir())


def _cargar(disc: Path, dentro=None):
    """(config, [Modelo]) de una disciplina, importados en un espacio de nombres aislado.

    Si se da `dentro(config, modelos)`, se llama ANTES de restaurar el espacio de nombres: los modelos que importan
    un auxiliar dentro de una función (m32 importa `modelos.nivel_05._solow` al calcular) solo calculan ahí."""
    guardados = {n: sys.modules.pop(n) for n in list(sys.modules) if n in _AJENOS or n.startswith("modelos.")}
    path_antes = list(sys.path)
    try:
        sys.path[:0] = [str(disc), str(RAIZ)]
        config = importlib.import_module("config")
        modelos = []
        for f in sorted((disc / "modelos").rglob("*.py")):
            if f.stem.startswith("_"):
                continue
            nombre = ".".join(("modelos",) + f.relative_to(disc / "modelos").with_suffix("").parts)
            m = getattr(importlib.import_module(nombre), "MODELO", None)
            if m is not None:
                modelos.append((m, f))
        if dentro is not None:
            dentro(config, modelos)
        return config, modelos
    finally:
        for n in [n for n in sys.modules if n in _AJENOS or n.startswith("modelos.")]:
            sys.modules.pop(n)
        sys.modules.update(guardados)
        sys.path[:] = path_antes


def _cursos(disc: Path) -> dict[str, list[dict]]:
    """{id del modelo: [{curso, tema}]} desde `<disciplina>/temario.yml`, si la disciplina lo tiene."""
    t = disc / "temario.yml"
    if not t.is_file():
        return {}
    import yaml
    datos = yaml.safe_load(t.read_text(encoding="utf-8")) or {}
    return {tema["id"]: [{"curso": c["curso"], "tema": str(c["tema"])} for c in tema.get("cursos", [])]
            for sec in datos.get("secciones", []) for tema in sec.get("temas", []) if tema.get("cursos")}


def _pedagogia(m) -> dict:
    """{"pedagogia": …} si el modelo trae ficha pedagógica verificada; si no, nada (el JSON no cambia)."""
    if m.ficha is None or getattr(m.ficha, "pedagogia", None) is None:
        return {}
    import pedagogia
    datos = pedagogia.para_contrato(m)
    return {"pedagogia": datos} if datos else {}


def _ficha(m, por_defecto: str) -> dict:
    f = m.ficha
    if f is None:
        return {}
    return {
        "pregunta": f.pregunta,
        "autores": f.autores,
        "intuicion": f.intuicion,
        "supuestos": list(f.supuestos),
        "ecuaciones": [{"nombre": e.nombre, "latex": e.latex} for e in f.ecuaciones],
        "procedencia": f.procedencia or por_defecto,
        "fuentes": [{"calibre_id": x.calibre_id, "pagina": x.pagina} for x in f.fuentes],
    } | _pedagogia(m)


def catalogo() -> dict:
    modelos = []
    for disc in disciplinas():
        config, lista = _cargar(disc)
        cursos = _cursos(disc)
        secciones = getattr(config, "SECCIONES", {})
        por_defecto = getattr(config, "PROCEDENCIA_POR_DEFECTO", "")
        for m, archivo in lista:
            modelos.append({
                "id": m.id,
                "disciplina": disc.name,
                "ref": f"{disc.name}/{m.id}",               # la referencia que usa divulgacion (`simuladores: [macro/m04]`)
                "titulo": m.nombre,
                "area": getattr(config, "AREA", None),
                "nivel": m.nivel,
                "seccion": secciones.get(m.nivel),
                "archivo": archivo.relative_to(RAIZ).as_posix(),
                "parametros": [{"nombre": p.nombre, "etiqueta": p.etiqueta, "valor": p.valor, "minimo": p.minimo,
                                "maximo": p.maximo, "paso": p.paso, "unidad": p.unidad, "grupo": p.grupo,
                                "definicion": p.definicion} for p in m.parametros],
                "escenarios": [{"nombre": e.nombre, "descripcion": e.descripcion} for e in m.escenarios],
                "verificaciones": len(m.verificaciones),
                "ficha": _ficha(m, por_defecto),
                "cursos": cursos.get(m.id, []),
            })
    modelos.sort(key=lambda x: (x["disciplina"], x["nivel"] or 99, x["id"]))
    return {
        "_generado": "GENERADO por simuladores/main.py catalogo --aplicar; no editar",
        "esquema": ESQUEMA,
        "disciplinas": sorted({x["disciplina"] for x in modelos}),
        "total": len(modelos),
        "modelos": modelos,
    }


def _texto(c: dict) -> str:
    return json.dumps(c, ensure_ascii=False, indent=1, allow_nan=False) + "\n"   # JSON estricto: un NaN fallaría aquí


def cmd_catalogo(a) -> int:
    texto = _texto(catalogo())
    if a.verificar:
        al_dia = CATALOGO.is_file() and CATALOGO.read_text(encoding="utf-8") == texto
        print(f"catalogo.json {'al día' if al_dia else 'desfasado o ausente (main.py catalogo --aplicar)'}")
        return 0 if al_dia else 1
    if a.aplicar:
        CATALOGO.write_text(texto, encoding="utf-8")
        n = json.loads(texto)["total"]
        print(f"[catalogo] {n} modelos → {CATALOGO.relative_to(RAIZ)}", file=sys.stderr)
        return 0
    sys.stdout.write(texto)
    print("[catalogo] SIMULACIÓN: no se escribió nada (usa --aplicar para escribir catalogo.json)", file=sys.stderr)
    return 0


def cmd_verificar(a) -> int:
    fallos = 0
    for disc in disciplinas():
        r = subprocess.run([sys.executable, "main.py", "verificar"], cwd=disc, capture_output=True, text=True)
        ultima = next((l for l in reversed(r.stdout.splitlines()) if "verificaciones superadas" in l), r.stdout.strip()[-200:])
        print(f"{'✔' if r.returncode == 0 else '✘'} {disc.name:<12} {ultima}")
        if r.returncode != 0:
            fallos += 1
            sys.stderr.write(r.stderr[-2000:])
    return 1 if fallos else 0


# ── web: los modelos que corren en el navegador (navegador.json) ──────────────────────────────────────────────────

def _modulo_a_archivo(disc: Path, modulo: str) -> Path | None:
    """`modelos.nivel_05._solow` → <disc>/modelos/nivel_05/_solow.py (o su __init__.py si es paquete)."""
    base_ = disc.joinpath(*modulo.split("."))
    if base_.with_suffix(".py").is_file():
        return base_.with_suffix(".py")
    if (base_ / "__init__.py").is_file():
        return base_ / "__init__.py"
    return None


def _archivos_web(disc: Path, archivo: Path) -> tuple[list[str], list[str]]:
    """(archivos .py relativos a la raíz que el modelo necesita, imports que impiden correrlo en el navegador).

    Análisis estático (ast) del módulo y de los auxiliares `modelos.*` que importa, con los __init__.py de cada
    paquete; el motor (MOTOR_WEB) y el config.py de la disciplina van siempre."""
    necesarios: set[Path] = set()
    vetados: set[str] = set()
    pendientes = [archivo]
    while pendientes:
        f = pendientes.pop()
        if f in necesarios:
            continue
        necesarios.add(f)
        rel = f.relative_to(disc)
        for i in range(1, len(rel.parts)):                         # __init__.py de cada paquete del camino
            ini = disc.joinpath(*rel.parts[:i]) / "__init__.py"
            if ini.is_file() and ini not in necesarios:
                pendientes.append(ini)
        for nodo in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(nodo, ast.Import):
                nombres = [a.name for a in nodo.names]
                subs = []
            elif isinstance(nodo, ast.ImportFrom) and nodo.module and not nodo.level:
                nombres = [nodo.module]
                subs = [f"{nodo.module}.{a.name}" for a in nodo.names]
            else:
                continue
            for nombre in nombres:
                raiz = nombre.split(".")[0]
                if raiz == "modelos":
                    for m in [nombre, *subs]:
                        destino = _modulo_a_archivo(disc, m)
                        if destino is not None:
                            pendientes.append(destino)
                elif raiz not in _IMPORTS_WEB:
                    vetados.add(nombre)
    archivos = [*MOTOR_WEB, f"{disc.name}/config.py"]
    if "from estilo import" in (disc / "config.py").read_text(encoding="utf-8"):
        archivos.insert(len(MOTOR_WEB), "estilo.py")               # la paleta común de las disciplinas nuevas
    archivos += sorted(p.relative_to(RAIZ).as_posix() for p in necesarios)
    return archivos, sorted(vetados)


def _ficha_web(m, por_defecto: str) -> dict:
    f = m.ficha
    if f is None:
        return {}
    return {
        "pregunta": f.pregunta, "contexto": f.contexto, "autores": f.autores, "supuestos": list(f.supuestos),
        "ecuaciones": [{"nombre": e.nombre, "latex": e.latex, "significado": e.significado} for e in f.ecuaciones],
        "intuicion": f.intuicion, "limitaciones": list(f.limitaciones), "evolucion": f.evolucion,
        "procedencia": f.procedencia or por_defecto,
        "fuentes": [{"calibre_id": x.calibre_id, "pagina": x.pagina, "afirma": x.afirma} for x in f.fuentes],
    } | _pedagogia(m)


def navegador() -> tuple[dict, list[dict]]:
    """(contenido de navegador.json, tiempos por modelo). Los tiempos no se escriben: el JSON es determinista."""
    import navegador as nav
    nav.preparar(forzar=True)                      # el mismo entorno que Pyodide: config.py con matplotlib vacío
    modelos, fuera, tiempos = [], [], []
    for disc in disciplinas():
        _cargar(disc, lambda config, lista: _web_disciplina(disc, config, lista, nav, modelos, fuera, tiempos))
    modelos.sort(key=lambda x: (x["disciplina"], x["nivel"] or 99, x["id"]))
    fuera.sort(key=lambda x: x["ref"])
    return {
        "_generado": "GENERADO por simuladores/main.py web --aplicar; no editar",
        "esquema": ESQUEMA_WEB,
        "motor": list(MOTOR_WEB),
        "requiere": ["numpy"],
        "total": len(modelos),
        "modelos": modelos,
        "fuera": fuera,
    }, tiempos


def _web_disciplina(disc: Path, config, lista, nav, modelos: list, fuera: list, tiempos: list) -> None:
    """Clasifica los modelos de una disciplina (corre / fuera, con motivo) y arma su entrada de navegador.json."""
    secciones = getattr(config, "SECCIONES", {})
    por_defecto = getattr(config, "PROCEDENCIA_POR_DEFECTO", "")
    for m, archivo in lista:
        ref = f"{disc.name}/{m.id}"
        archivos, vetados = _archivos_web(disc, archivo)
        if vetados:
            fuera.append({"ref": ref, "titulo": m.nombre,
                          "motivo": f"lee archivos o datos (datafw): importa {', '.join(vetados)}"})
            continue
        try:
            t_inicial = float("inf")
            for _ in range(3):                    # tiempo de CPU, el menor de tres: la carga de la máquina no decide
                t0 = time.process_time()
                inicial = nav.calcular(m, {}, cifras=4, max_puntos=PUNTOS_INICIAL)
                t_inicial = min(t_inicial, time.process_time() - t0)
                if t_inicial < LENTO_WEB / 3:
                    break
            for e in m.escenarios:
                nav.calcular(m, e.cambios, cifras=4)
            json.dumps(inicial, allow_nan=False)
        except Exception as exc:                # noqa: BLE001 — cualquier fallo deja el modelo fuera, con su motivo
            fuera.append({"ref": ref, "titulo": m.nombre, "motivo": f"el cálculo falla sin matplotlib: {exc}"})
            continue
        tiempos.append({"ref": ref, "segundos": t_inicial})
        if t_inicial > LENTO_WEB:
            fuera.append({"ref": ref, "titulo": m.nombre,
                          "motivo": f"cálculo lento para el navegador (más de {LENTO_WEB} s de CPU en CPython)"})
            continue
        rel = archivo.relative_to(disc).with_suffix("")
        modelos.append({
            "id": m.id, "ref": ref, "disciplina": disc.name, "titulo": m.nombre, "nivel": m.nivel,
            "seccion": secciones.get(m.nivel),
            "modulo": ".".join(rel.parts), "archivo": archivo.relative_to(RAIZ).as_posix(), "archivos": archivos,
            "xlabel": m.xlabel, "ylabel": m.ylabel, "notas": m.notas,
            "parametros": [{"nombre": p.nombre, "etiqueta": p.etiqueta, "valor": p.valor, "minimo": p.minimo,
                            "maximo": p.maximo, "paso": p.paso, "unidad": p.unidad, "grupo": p.grupo,
                            "definicion": p.definicion} for p in m.parametros],
            "escenarios": [{"nombre": e.nombre, "descripcion": e.descripcion, "cambios": e.cambios,
                            "lectura": e.lectura, "cadena": list(e.cadena)} for e in m.escenarios],
            "series": [x["etiqueta"] for x in inicial["curvas"].get("lineas", [])],
            "verificaciones": len(m.verificaciones),
            "ficha": _ficha_web(m, por_defecto),
            "inicial": inicial,
        })


def _texto_web(c: dict) -> str:
    """JSON estricto con un modelo por línea: compacto (las curvas de la vista inicial son largas) y con diffs legibles."""
    def uno(v):
        return json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    filas = []
    for k, v in c.items():
        if isinstance(v, list) and v and isinstance(v[0], dict):
            filas.append(f"{uno(k)}:[\n" + ",\n".join(uno(x) for x in v) + "\n]")
        else:
            filas.append(f"{uno(k)}:{uno(v)}")
    return "{\n" + ",\n".join(filas) + "\n}\n"


def cmd_web(a) -> int:
    contenido, tiempos = navegador()
    texto = _texto_web(contenido)
    if a.verificar:
        al_dia = NAVEGADOR.is_file() and NAVEGADOR.read_text(encoding="utf-8") == texto
        print(f"navegador.json {'al día' if al_dia else 'desfasado o ausente (main.py web --aplicar)'}")
        return 0 if al_dia else 1
    por_disc: dict[str, int] = {}
    for m in contenido["modelos"]:
        por_disc[m["disciplina"]] = por_disc.get(m["disciplina"], 0) + 1
    print(f"[web] {contenido['total']} modelos corren en el navegador "
          f"({', '.join(f'{d}: {n}' for d, n in sorted(por_disc.items()))}); {len(contenido['fuera'])} fuera:")
    for x in contenido["fuera"]:
        print(f"  ✘ {x['ref']:<16} {x['motivo']}")
    lentos = sorted(tiempos, key=lambda x: -x["segundos"])[:3]
    print("[web] cálculos más lentos en CPython: " + ", ".join(f"{x['ref']} {x['segundos'] * 1000:.0f} ms" for x in lentos))
    if a.aplicar:
        NAVEGADOR.write_text(texto, encoding="utf-8")
        print(f"[web] → {NAVEGADOR.relative_to(RAIZ)} ({len(texto.encode()) / 1024:.0f} KB)", file=sys.stderr)
    else:
        print("[web] SIMULACIÓN: no se escribió nada (usa --aplicar para escribir navegador.json)", file=sys.stderr)
    return 0


# ── pedagogia: la ficha pedagógica de cada simulador (pedagogia.py) ──────────────────────────────────────────────

def _con_pedagogia(ref: str | None, hacer) -> list:
    """[hacer(disciplina, modelo)] de los modelos con ficha pedagógica (o del pedido por `ref`, «macro/m04»), dentro
    del espacio de nombres de su disciplina: los ejercicios se comprueban corriendo el modelo."""
    salida = []
    for disc in disciplinas():
        if ref and disc.name != ref.split("/")[0]:
            continue
        def dentro(config, lista, disc=disc):
            for m, _ in lista:
                if ref and f"{disc.name}/{m.id}" != ref:
                    continue
                if ref or (m.ficha is not None and getattr(m.ficha, "pedagogia", None) is not None):
                    salida.append(hacer(disc.name, m))
        _cargar(disc, dentro)
    return salida


def cmd_pedagogia(a) -> int:
    import pedagogia
    if a.ref:
        textos = _con_pedagogia(a.ref, lambda d, m: (
            pedagogia.banco(m) if a.formato == "banco" else
            pedagogia.markdown(m, docente=a.formato == "docente") if a.formato in ("alumno", "docente") else
            "\n".join([f"{d}/{m.id} · {m.nombre}: {pedagogia.resumen(m)}"] +
                       [f"  ✘ {e}" for e in pedagogia.problemas(m)[0]] + [f"  · {x}" for x in pedagogia.problemas(m)[1]])))
        if not textos:
            print(f"no hay modelo «{a.ref}» (se escribe disciplina/id, p. ej. macro/m04)", file=sys.stderr)
            return 1
        if not textos[0].strip():
            print(f"{a.ref} no trae ficha pedagógica (Ficha.pedagogia)", file=sys.stderr)
            return 1
        sys.stdout.write(textos[0] if textos[0].endswith("\n") else textos[0] + "\n")
        return 0
    filas = _con_pedagogia(None, lambda d, m: (f"{d}/{m.id}", m.nombre, pedagogia.resumen(m), *pedagogia.problemas(m)))
    errores = 0
    for ref, nombre, resumen, err, av in filas:
        print(f"{'✘' if err else '✔'} {ref:<16} {nombre}: {resumen}")
        for e in err:
            print(f"    ✘ {e}")
        for x in av:
            print(f"    · {x}")
        errores += len(err)
    print(f"\n{len(filas)} simuladores con ficha pedagógica; {errores} errores")
    return 1 if (a.verificar and errores) else 0


def cmd_auditar(a) -> int:
    """Barrido de todo el rango de cada modelo (auditoria.py); con --figuras, los solapes de sus figuras."""
    import collections
    import warnings
    cuenta = collections.Counter()
    disc_ref, _, id_ref = (a.ref or "").partition("/")

    def dentro_de(disc):
        def dentro(config, lista):
            import auditoria
            exigir = getattr(config, "EXIGIR_FUENTES", False)
            for m, _f in lista:
                if id_ref and m.id != id_ref:
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    h = auditoria.modelo(m, exigir)
                    if a.figuras:
                        h += [(auditoria.ERROR if exigir else auditoria.AVISO, "solape en la figura", f"{e}: {s}")
                              for e, s in auditoria.figuras(m)]
                cuenta["modelos"] += 1
                for nivel, tipo, detalle in h:
                    cuenta[nivel] += 1
                    cuenta[f"  {nivel} · {tipo}"] += 1
                    if not a.resumen and (nivel == "error" or a.avisos):
                        print(f"{'✘' if nivel == 'error' else '~'} {disc.name}/{m.id} {tipo}: {detalle}")
        return dentro

    for disc in disciplinas():
        if not disc_ref or disc.name == disc_ref:
            _cargar(disc, dentro_de(disc))
    print(f"{cuenta['modelos']} modelos · {cuenta['error']} errores · {cuenta['aviso']} avisos")
    if a.resumen:
        for k, v in sorted(cuenta.items(), key=lambda kv: -kv[1]):
            if k.startswith("  "):
                print(f"{v:>6}{k}")
    return 1 if cuenta["error"] else 0


MATRIZ = RAIZ / "docs" / "matriz.md"


def _rangos(ns: list[int]) -> str:
    """[1, 2, 3, 8] → «1–3, 8»."""
    salida, i = [], 0
    ns = sorted(ns)
    while i < len(ns):
        k = i
        while k + 1 < len(ns) and ns[k + 1] == ns[k] + 1:
            k += 1
        salida.append(str(ns[i]) if k == i else f"{ns[i]}–{ns[k]}")
        i = k + 1
    return ", ".join(salida)


def matriz() -> tuple[str, list[str]]:
    """(docs/matriz.md, problemas): docs/temas.yml (cada tema del autor, un destino) + los temario.yml (los modelos
    previstos, con su prioridad, sus obras y sus cursos) + los modelos del disco (lo hecho y sus citas)."""
    import yaml
    modelos: dict[str, list[str]] = {}
    dibujo: dict[str, str] = {}
    completo: dict[str, bool] = {}              # ecuaciones, gráfico y experimentos con origen comprobado (fuentes.origen)

    def dentro_de(disc):
        def dentro(config, lista):
            import fuentes
            for m, _f in lista:
                gs = getattr(m.ficha, "graficos", None) or []
                dibujo[f"{disc.name}/{m.id}"] = "; ".join(
                    f"{'reproduce' if g.modo == 'reproduce' else 'se deriva de'} {g.figura}, {fuentes.cita(g.fuente)}" for g in gs)
                completo[f"{disc.name}/{m.id}"] = all(e in (fuentes.VERIFICADA, fuentes.AVISO) for _q, _f, e, _d in fuentes.origen(m))
                modelos[f"{disc.name}/{m.id}"] = [fuentes.cita(x) for x in getattr(m.ficha, "fuentes", None) or []]
        return dentro

    for disc in disciplinas():
        _cargar(disc, dentro_de(disc))
    temas = yaml.safe_load((RAIZ / "docs" / "temas.yml").read_text(encoding="utf-8"))
    temarios = {d.name: yaml.safe_load((d / "temario.yml").read_text(encoding="utf-8")) for d in disciplinas()}
    ref = lambda disc, destino: destino if "/" in destino else f"{disc}/{destino}"
    propios = {f"{d}/{x['id']}" for d, t in temarios.items() for s in t["secciones"] for x in s["temas"]
               if "destino" not in x and not x.get("no_simular")}
    reune: dict[str, list[str]] = {}
    problemas, partes, resumen = [], [], []
    for d, lista in temas.items():
        por: dict[str, list[int]] = {}
        if sorted(lista) != list(range(1, len(lista) + 1)):
            problemas.append(f"docs/temas.yml {d}: la numeración no es 1…{len(lista)}")
        for n, x in lista.items():
            if x.get("motivo"):
                continue
            r = ref(d, x.get("destino", ""))
            if r not in propios:
                problemas.append(f"docs/temas.yml {d} {n}: el destino «{r}» no es un modelo declarado en un temario.yml")
            por.setdefault(r, []).append(n)
        for r, ns in por.items():
            reune.setdefault(r, []).append(f"{d} {_rangos(ns)}")
    problemas += [f"{r}: el modelo existe y no está en su temario.yml" for r in sorted(set(modelos) - propios)]
    for d, t in temarios.items():
        filas = []
        for s in t["secciones"]:
            cuerpo = []
            for x in s["temas"]:
                r = f"{d}/{x['id']}"
                if r not in propios:
                    continue
                citas = modelos.get(r)
                sustento = "; ".join(citas) if citas else ("candidatas: Calibre " + ", ".join(map(str, x["obra"])) if x.get("obra") else "por buscar")
                cursos = "; ".join(f"{c['curso']} {c['tema']}" for c in x.get("cursos", [])) or "—"
                cuerpo.append(f"| {x['id']} | {x['titulo']}{' (' + x['nota'] + ')' if x.get('nota') else ''} | {'pendiente' if r not in modelos else 'hecho' if completo[r] else 'hecho, **origen incompleto**'} | "
                              f"{'; '.join(reune.get(r, [])) or '—'} | {sustento} | {dibujo.get(r) or ('**sin origen publicado**' if r in modelos else '—')} | {x.get('prioridad', '—')} | {cursos} |")
            if cuerpo:
                filas.append(f"\n### {s['nombre']}\n\n| modelo | qué simula | estado | temas del autor | sustento | gráfico | prioridad | cursos |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(cuerpo))
        filas.append(f"\n### Los {len(temas[d])} temas del autor, uno a uno\n\n| n.º | tema | destino |\n|---|---|---|")
        for n, x in temas[d].items():
            r = ref(d, x.get("destino", "")) if not x.get("motivo") else ""
            filas.append(f"| {n} | {x['tema']} | " + (f"no se simula: {x['motivo']}" if x.get("motivo") else f"{r}{'' if r in modelos else ' (pendiente)'}") + " |")
        suyos = [r for r in propios if r.startswith(d + "/")]
        hechos = [r for r in suyos if r in modelos]
        no = sum(1 for x in temas[d].values() if x.get("motivo"))
        cubiertos = sum(1 for x in temas[d].values() if not x.get("motivo") and ref(d, x["destino"]) in modelos)
        resumen.append(f"| {d} | {len(temas[d])} | {no} | {cubiertos} | {len(suyos)} | {len(hechos)} | {sum(1 for r in hechos if modelos[r])} | {sum(1 for r in hechos if completo[r])} | {len(suyos) - len(hechos)} |")
        partes.append(f"\n## {d}\n" + "\n".join(filas))
    cab = ("---\ntipo: doc\nestado: activo\nforma: referencia\ntitulo: \"Matriz de temas: el destino de cada tema del autor y de los temarios\"\n---\n"
           "# Matriz de temas\n\n<!-- GENERADO por main.py matriz --aplicar desde docs/temas.yml y los temario.yml; no editar -->\n\n"
           "Cada tema de las listas del autor (2026-11-23, con su numeración) tiene un destino: un modelo, un escenario o variante de otro modelo, o el\n"
           "motivo por el que no se simula. El estado lo dice el disco y el sustento, las citas del modelo, que `fuentes.py` comprueba contra la edición;\n"
           "mientras no hay modelo, se listan las obras candidatas de Calibre.\n\n"
           "| disciplina | temas del autor | no se simulan | cubiertos hoy | modelos previstos | hechos | con citas | con origen completo | pendientes |\n|---|---|---|---|---|---|---|---|---|\n" + "\n".join(resumen) + "\n")
    return cab + "\n".join(partes) + "\n", problemas


def cmd_matriz(a) -> int:
    texto, problemas = matriz()
    for p in problemas:
        print("✘", p)
    if a.aplicar:
        MATRIZ.write_text(texto, encoding="utf-8")
        print(f"escrito {MATRIZ.relative_to(RAIZ)}")
    elif a.verificar:
        al_dia = MATRIZ.is_file() and MATRIZ.read_text(encoding="utf-8") == texto
        print("matriz.md al día" if al_dia else "matriz.md NO está al día: main.py matriz --aplicar")
        return 0 if al_dia and not problemas else 1
    else:
        print(texto[:texto.index("\n## ")])
    return 1 if problemas else 0


def cmd_cotejo(a) -> int:
    """La hoja del libro junto a lo que dibuja el modelo, para cotejar mirando: <disciplina>/salidas/cotejo/ (fuera de git)."""
    import subprocess
    import tempfile
    disc_ref, _, id_ref = (a.ref or "").partition("/")
    hechos, sin = 0, []

    def dentro_de(disc):
        def dentro(config, lista):
            nonlocal hechos
            import fuentes
            import graficos
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure
            from matplotlib.image import imread
            destino = disc / "salidas" / "cotejo"
            for m, _f in lista:
                if id_ref and m.id != id_ref:
                    continue
                gs = getattr(m.ficha, "graficos", None) or []
                if not gs:
                    sin.append(f"{disc.name}/{m.id}")
                    continue
                destino.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=destino) as tmp:
                    propia = Path(tmp) / "modelo.png"
                    graficos.figura(m).savefig(propia, dpi=110)
                    g = gs[0]
                    pdf = fuentes._biblioteca().ruta(g.fuente.calibre_id)
                    subprocess.run(["pdftoppm", "-f", str(g.fuente.pagina_pdf), "-l", str(g.fuente.pagina_pdf), "-r", "110", "-png",
                                    "-singlefile", str(pdf), str(Path(tmp) / "hoja")], check=False)
                    fig = Figure(figsize=(18, 10))
                    FigureCanvasAgg(fig)
                    izq, der = fig.subplots(1, 2)
                    for ax, ruta, tit in ((izq, Path(tmp) / "hoja.png", f"{g.figura} · {fuentes.cita(g.fuente)}"),
                                          (der, propia, f"{disc.name}/{m.id} · {g.modo}: {g.como[:90]}")):
                        ax.axis("off")
                        ax.set_title(tit, fontsize=9, loc="left", wrap=True)
                        if ruta.is_file():
                            ax.imshow(imread(str(ruta)))
                    fig.tight_layout()
                    fig.savefig(destino / f"{m.id}.png", dpi=80)
                hechos += 1
        return dentro

    for disc in disciplinas():
        if not disc_ref or disc.name == disc_ref:
            _cargar(disc, dentro_de(disc))
    print(f"{hechos} cotejos en <disciplina>/salidas/cotejo/" + (f" · sin origen declarado: {len(sin)}" if sin else ""))
    return 1 if sin else 0


def cmd_studio(_a=None) -> int:
    """Sin argumentos: la aplicación única (Simuladores Studio)."""
    import subprocess
    interprete = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else sys.executable
    return subprocess.call([interprete, str(RAIZ / "studio" / "main.py")])


def cmd_pasaje(a) -> int:
    """Busca un pasaje en una obra de Calibre (solo lectura): hoja del PDF, folio probable y contexto."""
    import pasajes
    if a.hoja:
        print(pasajes.hoja(a.calibre_id, a.hoja))
        return 0
    filas = pasajes.buscar(a.calibre_id, a.patron or "", a.limite)
    for f in filas:
        print(f"hoja {f['hoja']:>4} · folio {f['folio'] or '?':>4} · …{f['texto']}…")
    print(f"{len(filas)} hojas" if filas else "sin resultados (¿PDF sin texto o patrón ausente?)")
    return 0 if filas else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="orden", required=True)
    p = sub.add_parser("catalogo", help="catálogo de modelos (catalogo.json); simula por defecto")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--aplicar", action="store_true", help="escribe catalogo.json")
    g.add_argument("--verificar", action="store_true", help="0 si catalogo.json está al día")
    sub.add_parser("verificar", help="verificar de cada disciplina")
    p = sub.add_parser("web", help="modelos que corren en el navegador (navegador.json); simula por defecto")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--aplicar", action="store_true", help="escribe navegador.json")
    g.add_argument("--verificar", action="store_true", help="0 si navegador.json está al día")
    p = sub.add_parser("pedagogia", help="fichas pedagógicas: resultados, ejercicios y su comprobación contra el modelo")
    p.add_argument("ref", nargs="?", help="disciplina/id del modelo (p. ej. macro/m04); sin él, todos los que la traen")
    p.add_argument("--formato", choices=("resumen", "alumno", "docente", "banco"), default="resumen",
                   help="con REF: resumen (por omisión), hoja del alumno, guía del docente o ítems del banco de docencia")
    p.add_argument("--verificar", action="store_true", help="salida 1 si alguna ficha pedagógica tiene errores")
    p = sub.add_parser("auditar", help="barrido de todo el rango de cada modelo: extremos, escenarios, fórmulas, ficha")
    p.add_argument("ref", nargs="?", help="disciplina o disciplina/id (p. ej. micro o micro/u01); sin él, todo")
    p.add_argument("--figuras", action="store_true", help="dibuja cada figura y mide los solapes de sus etiquetas")
    p.add_argument("--avisos", action="store_true", help="lista también los avisos")
    p.add_argument("--resumen", action="store_true", help="solo el recuento por tipo")
    p = sub.add_parser("cotejo", help="la hoja del libro junto a lo que dibuja el modelo (salidas/cotejo/)")
    p.add_argument("ref", nargs="?", help="disciplina o disciplina/id")
    p = sub.add_parser("matriz", help="matriz de temas (docs/matriz.md) desde los temario.yml; simula por defecto")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--aplicar", action="store_true", help="escribe docs/matriz.md")
    g.add_argument("--verificar", action="store_true", help="0 si está al día y cada tema tiene un destino")
    p = sub.add_parser("pasaje", help="buscar un pasaje en una obra de Calibre (solo lectura): hoja, folio y contexto")
    p.add_argument("calibre_id", type=int)
    p.add_argument("patron", nargs="?", help="expresión regular (espacios flexibles, sin distinguir mayúsculas)")
    p.add_argument("--hoja", type=int, help="imprime esa hoja entera")
    p.add_argument("--limite", type=int, default=12)
    if len(sys.argv) == 1:
        return cmd_studio()
    a = ap.parse_args()
    return {"catalogo": cmd_catalogo, "verificar": cmd_verificar, "web": cmd_web, "pedagogia": cmd_pedagogia,
            "auditar": cmd_auditar, "matriz": cmd_matriz, "cotejo": cmd_cotejo, "pasaje": cmd_pasaje}[a.orden](a)


if __name__ == "__main__":
    sys.exit(main())

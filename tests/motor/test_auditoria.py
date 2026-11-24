"""tests/motor/test_auditoria.py — el control de calidad del motor: la auditoría del rango, la traducción de fórmulas,
la colocación de etiquetas (medida tras dibujar) y que cada modelo real pase lo que se le exige."""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
pytest.importorskip("matplotlib")

import mathtexto  # noqa: E402

_spec = importlib.util.spec_from_file_location("simuladores_main", REPO / "main.py")     # el studio trae otro `main`
laboratorio_entero = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(laboratorio_entero)


@pytest.mark.parametrize("latex", [
    r"\tfrac{1}{2}\le x \implies y\ge 0", r"A = \begin{cases} a & x<0 \\ b & x\ge 0\end{cases}", r"\text{no \big anidado}",
    r"impulso $= 10\times1.0 = 10.0$", r"$E: 3.41 \to 3.75$ S//US$ (+10\% en 20 años)", r"\left.\frac{dr}{dY}\right|_{IS} = -1",
    r"bueno \iff b \in [0, 1] \land c", r"\sqrt n \xrightarrow{d} N(0,1)", r"defender 50%: tasa +2.0"])
def test_las_formulas_de_las_fichas_se_dibujan(latex):
    assert mathtexto.seguro(latex) is not None, mathtexto.preparar(latex)


def test_una_formula_mala_no_se_da_por_buena():
    assert mathtexto.seguro(r"\frac{a}{") is None


def _con_motor(hacer):
    """Corre `hacer(base, auditoria)` con el motor y la config de una disciplina activos."""
    fuera = []
    laboratorio_entero._cargar(REPO / "micro", lambda config, lista: fuera.append(hacer(config, lista)))
    return fuera[0]


def _modelo(base, config, curvas, resultados, parametros, escenarios=()):
    f = base.Ficha(contexto="c", autores="a", supuestos=["s"], ecuaciones=[], intuicion="i")
    return base.Modelo(nombre="prueba", id="z1", nivel=1, parametros=parametros, curvas=curvas, resultados=resultados,
                       ficha=f, escenarios=list(escenarios))


def test_la_auditoria_halla_lo_que_la_verificacion_base_no_ve():
    def hacer(config, _lista):
        import auditoria
        import base
        P, E = base.Parametro, base.Escenario
        x = np.linspace(0, 1, 5)
        m = _modelo(base, config, lambda p: {"lineas": {"y": (x, x / p["a"], "#000")}}, lambda p: {"r": 1 / p["a"] if p["a"] else float("inf")},
                    [P("a", 1.0, 0, 2, 0.5), P("muerto", 1.0, 0, 2, 1)],
                    [E("igual", "nada", {"a": 1.0}), E("lejos", "fuera", {"a": 9.0}), E("otro", "nada", {"b": 1.0})])
        return {(n, t) for n, t, _d in auditoria.modelo(m)}
    h = _con_motor(hacer)
    assert ("error", "no finito en un extremo") in h or ("error", "falla en un extremo") in h
    assert ("aviso", "parámetro sin efecto desde la base") in h and ("aviso", "escenario igual a la base") in h
    assert ("error", "escenario fuera del rango") in h and ("error", "escenario con parámetro inexistente") in h


def test_una_rotacion_de_la_curva_cuenta_como_efecto():
    def hacer(config, _lista):
        import auditoria
        import base
        x = np.linspace(-1, 1, 21)
        m = _modelo(base, config, lambda p: {"lineas": {"y": (x, p["b"] * x, "#000")}}, lambda p: {"r": 1.0},
                    [base.Parametro("b", 1.0, 0.5, 2, 0.5)])
        return [t for _n, t, _d in auditoria.modelo(m)]
    assert "parámetro sin efecto desde la base" not in _con_motor(hacer)


def test_las_etiquetas_no_se_pisan_ni_tapan_curvas():
    """Cuatro puntos amontonados, leyenda y anotación largas sobre dos curvas que cruzan todo el eje."""
    def hacer(config, _lista):
        import auditoria
        import base
        x = np.linspace(0, 10, 200)
        m = _modelo(base, config, lambda p: {
            "lineas": {"una curva con nombre largo": (x, x, config.AZUL2), "otra curva con nombre largo": (x, 10 - x, config.ROJO)},
            "puntos": [(5, 5, "primero"), (5.1, 5, "segundo"), (5, 5.2, "tercero"), (4.9, 4.9, "cuarto")],
            "equilibrio": (5.0, 5.0), "anotacion": "una anotación\nde tres líneas\nque ocupa sitio"},
            lambda p: {"r": 1.0}, [base.Parametro("a", 1.0, 0, 2, 0.5)])
        return auditoria.solapes(m)
    assert _con_motor(hacer) == []


def test_el_buscador_de_pasajes_tolera_comillas_y_espacios(monkeypatch):
    import fuentes
    import pasajes
    monkeypatch.setattr(fuentes, "_hojas", lambda _id: ("12\nRoy’s   identity\nholds", "nada 3"))
    f = pasajes.buscar(1, "Roy's identity")
    assert [x["hoja"] for x in f] == [1] and f[0]["folio"] == "12"
    assert pasajes.hoja(1, 2) == "nada 3" and pasajes.hoja(1, 9) == ""


@pytest.mark.parametrize("disciplina", [d.name for d in laboratorio_entero.disciplinas()])
def test_ningun_modelo_real_tiene_errores_en_su_rango(disciplina):
    r = subprocess.run([sys.executable, "main.py", "auditar", disciplina], cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]


def test_ningun_modelo_tiene_escapes_invalidos():
    """Una barra invertida sin doblar en una cadena es un SyntaxWarning hoy y un error en un Python futuro."""
    import warnings
    malos = []
    for f in sorted(REPO.glob("*/modelos/nivel_*/*.py")):
        with warnings.catch_warnings():
            warnings.simplefilter("error", SyntaxWarning)
            try:
                compile(f.read_text(encoding="utf-8"), str(f), "exec")
            except (SyntaxWarning, SyntaxError) as e:
                malos.append(f"{f.relative_to(REPO)}: {e}")
    assert not malos, "\n".join(malos)


def test_cada_tema_del_autor_tiene_un_solo_destino_declarado():
    """docs/temas.yml: las cinco listas completas (975), cada destino declarado en un temario.yml, y docs/matriz.md al día."""
    yaml = pytest.importorskip("yaml")
    temas = yaml.safe_load((REPO / "docs" / "temas.yml").read_text(encoding="utf-8"))
    assert {d: len(t) for d, t in temas.items()} == {"macro": 115, "micro": 138, "estadistica": 239, "econometria": 263, "mate": 220}
    for d, t in temas.items():
        for n, x in t.items():
            assert x["tema"] and ("destino" in x) != ("motivo" in x), (d, n)
    _texto, problemas = laboratorio_entero.matriz()
    assert problemas == []


def test_el_origen_del_grafico_se_comprueba(monkeypatch):
    import base
    import fuentes
    monkeypatch.setattr(fuentes, "_hojas", lambda _id: ("Figure 8.4 Cournot Equilibrium. The Nash equilibrium is at C",))
    cita = base.Fuente(1, "8", 1, "The Nash equilibrium is at C")
    bien = dict(figura="Figure 8.4", ejes="q1, q2", como="las dos respuestas")
    G = base.FuenteGrafica
    assert fuentes.comprobar_grafico(G("reproduce", cita, **bien))[0] in ("verificada", "aviso")
    assert fuentes.comprobar_grafico(G("reproduce", cita, **dict(bien, figura="Figure 9.9")))[0] == "falla"      # rótulo que no está
    assert fuentes.comprobar_grafico(G("reproduce", base.Fuente(1, "8", 1, "otra cosa"), **bien))[0] == "falla"
    assert fuentes.comprobar_grafico(G("inventa", cita, **bien))[0] == "falla"
    assert fuentes.comprobar_grafico(G("deriva", cita, **bien))[0] == "falla"                                      # sin decir dónde se buscó
    assert fuentes.comprobar_grafico(G("deriva", cita, busqueda=[1, 2], **bien))[0] in ("verificada", "aviso")


def test_una_ecuacion_propia_no_pasa_aunque_el_pasaje_exista(monkeypatch):
    import base
    import fuentes
    monkeypatch.setattr(fuentes, "_hojas", lambda _id: ("the reaction function for firm 2 is (13.7)",))
    f = base.Fuente(1, "8", 1, "the reaction function for firm 2 is")
    E = lambda **k: base.Ecuacion("q = 1", "reacción", "s", f, "(13.7)", **k)
    assert fuentes.comprobar_ecuacion(E(relacion="literal"))[0] in ("verificada", "aviso")
    assert fuentes.comprobar_ecuacion(E(relacion="algebra", pasos="de (13.6), derivando e igualando a cero"))[0] in ("verificada", "aviso")
    assert fuentes.comprobar_ecuacion(E())[0] == "falla"                         # no dice su relación con la obra
    assert fuentes.comprobar_ecuacion(E(relacion="algebra"))[0] == "falla"       # sin los pasos
    assert fuentes.comprobar_ecuacion(E(relacion="propia"))[0] == "falla"
    otra = base.Ecuacion("q = 1", "reacción", "s", f, "(99.9)", relacion="literal")
    assert fuentes.comprobar_ecuacion(otra)[0] == "falla"                        # número que no está impreso

"""simuladores/base.py — NÚCLEO del laboratorio (capa de modelo, sin matplotlib).

Separación de capas (observación de Edison, 2026-08-19):
  base.py        → el MODELO: dataclasses, cálculo, verificación, sensibilidad
  graficos.py    → el RENDER: dibujo matplotlib, figuras, demo de sensibilidad
  laboratorio.py → la EXPERIENCIA: lámina de experimento, modos interactivos
  reporte.py     → informe MD por modelo
Así el mismo modelo alimenta CLI, láminas, reportes y (futuro) web/notebook
sin duplicar ecuaciones.

Un modelo une tres capas (diseño: docs/laboratorio-macro.md):
  1. FICHA PEDAGÓGICA (Ficha): pregunta económica, contexto histórico,
     autores, supuestos, variables, ecuaciones explicadas, derivación,
     intuición, limitaciones y evolución; y, desde 2026-11-24, su parte para
     el aula (Pedagogia: resultados de aprendizaje y ejercicios predecir,
     observar, explicar; se valida en pedagogia.py).
  2. MOTOR NUMÉRICO: curvas(params) -> dict graficable, y
     resultados(params) -> dict de magnitudes de equilibrio.
  3. CONTRATOS DE CALIDAD: escenarios (experimentos con mecanismo de
     transmisión y lectura económica) y verificaciones (identidades exactas,
     convergencias con tolerancia).

curvas(params) devuelve un dict con claves opcionales:
  "lineas":     {etiqueta: (x, y, color)}
  "barras":     (categorias, valores, colores)
  "puntos":     [(x, y, etiqueta)]
  "equilibrio": (x, y)
  "anotacion":  str
"""

from dataclasses import dataclass, field


@dataclass
class Parametro:
    nombre: str
    valor: float
    minimo: float
    maximo: float
    paso: float = 0.1
    etiqueta: str = ""
    grupo: str = ""          # bloque temático ("mercado de bienes", "política fiscal", …)
    definicion: str = ""     # qué significa económicamente (para paneles/reportes)
    unidad: str = ""         # "%", "u.m.", "pp", …


@dataclass
class Ecuacion:
    latex: str          # p.ej. "C = C_0 + c \\, Y_d"
    nombre: str         # p.ej. "función de consumo"
    significado: str    # de dónde surge y qué representa cada término
    fuente: object = None   # Fuente — la hoja donde está ESTA ecuación (pasaje del texto que la presenta)
    numero: str = ""        # su número impreso en la obra, «(4.15)», o «s. n.» si la obra no la numera
    relacion: str = ""      # "literal" (es la de la obra, salvo símbolos) | "algebra" (se deduce de ella: `pasos`) | "propia"
    pasos: str = ""         # con "algebra": qué ecuación de la obra y qué pasos llevan a esta
    notacion: str = ""      # qué símbolo de la obra es cuál aquí, si difieren («J → n; q̄ → q*»)


@dataclass
class Ficha:
    """Ficha pedagógica estándar: el modelo como episodio de la historia del
    pensamiento macroeconómico, no solo como sistema de ecuaciones."""
    contexto: str                    # contexto histórico y problema que intentaba explicar
    autores: str                     # autores, años y escuelas de pensamiento
    supuestos: list                  # list[str] — supuestos teóricos explícitos
    ecuaciones: list                 # list[Ecuacion] — construcción paso a paso
    intuicion: str                   # la intuición económica detrás de las ecuaciones
    equilibrio: str = ""             # condición de equilibrio y estabilidad
    limitaciones: list = field(default_factory=list)   # críticas y problemas empíricos
    evolucion: str = ""              # qué modelo del currículo lo supera y por qué
    pregunta: str = ""               # la PREGUNTA ECONÓMICA que el modelo investiga
    variables: list = field(default_factory=list)      # [(símbolo, descripción endóg./exóg.)]
    derivacion: list = field(default_factory=list)     # pasos LaTeX de la derivación del equilibrio
    procedencia: str = ""            # vacío = la de la disciplina (config.PROCEDENCIA_POR_DEFECTO)
    referencias: list = field(default_factory=list)    # list[str] — menciones libres (heredado de macro)
    fuentes: list = field(default_factory=list)        # list[Fuente] — citas verificables (fuentes.py)
    graficos: list = field(default_factory=list)       # list[FuenteGrafica] — de qué figura publicada sale el gráfico
    pedagogia: object = None         # Pedagogia — resultados de aprendizaje y ejercicios del alumno (pedagogia.py)


@dataclass
class Resultado:
    """Un resultado de aprendizaje del simulador, con el vocabulario de docencia (estándar §10.1).

    `nivel` es de la taxonomía SOLO (uniestructural, multiestructural, relacional, abstracto_ampliado). El `id` es
    local al modelo («r1»); un curso lo traduce a su propio `raN` al llevar los ejercicios a su banco."""
    id: str
    nivel: str
    enunciado: str


@dataclass
class Ejercicio:
    """Un ejercicio para el alumno en el ciclo predecir, observar, explicar (y comparar con lo predicho).

    El alumno predice ANTES de mover el control; mueve (`cambios` sobre la base, o el `escenario` del modelo); observa
    lo que se le indica; explica lo que pasó y lo compara con su predicción. `respuesta` y `error_comun` son para el
    docente. `espera` ({magnitud de resultados(): '↑' | '↓' | '='}) y `valores` ({magnitud: cifra}) son la respuesta
    esperada dicha como aserción: `pedagogia.py` la comprueba contra el modelo, como una verificación más.
    `item`, si la predicción es una pregunta cerrada, es un ítem del banco de docencia (§10.2: `tipo`, `enunciado`,
    `opciones`, `respuesta`, `errores`, `bloom`…) sin `id` ni `resultado`, que se toman del ejercicio."""
    id: str                          # «e1», único en el modelo
    resultado: str                   # id de un Resultado de la misma ficha
    predecir: str                    # la pregunta que el alumno responde antes de mover nada
    explicar: str                    # la pregunta que responde después: por qué pasó lo que pasó
    respuesta: str                   # la respuesta esperada, para el docente (la puesta en común)
    error_comun: str                 # el error que el ejercicio anticipa
    cambios: dict = field(default_factory=dict)   # {parametro: valor} que el alumno fija
    escenario: str = ""              # o el nombre de un escenario del modelo (excluyente con cambios)
    observar: str = ""               # qué mirar en el gráfico o en los resultados («Observa …» + esto)
    comparar: str = ""               # la consigna de contraste con lo predicho (si falta, una genérica)
    espera: dict = field(default_factory=dict)    # {magnitud: '↑' | '↓' | '='} frente a la base
    valores: dict = field(default_factory=dict)   # {magnitud: cifra esperada tras mover}
    bloom: str = ""                  # nivel de Bloom de la explicación (taxonomía revisada)
    item: object = None              # dict: la predicción como ítem cerrado del banco de docencia


@dataclass
class Pedagogia:
    """La parte pedagógica de la ficha: lo que el alumno debe lograr y los ejercicios con que lo practica.

    `origen` tiene la forma de `core/py-common/ia_externa.py` ({autor, herramienta, fecha, verificacion}); lo que
    propuso una IA y sigue `verificacion: pendiente` no sale en catalogo.json ni en navegador.json (C3.3).
    `pendientes` dice lo que el autor tiene que confirmar."""
    resultados: list                                  # list[Resultado]
    ejercicios: list                                  # list[Ejercicio]
    origen: dict = None
    pendientes: list = field(default_factory=list)    # list[str]


@dataclass
class Fuente:
    """Cita verificable: el libro por su calibre_id y la página donde lo dice.

    `pagina` es la impresa (la que se cita en APA); `pagina_pdf` es la del archivo (1 = primera hoja
    del PDF), y `pasaje` un fragmento literal breve de esa hoja. `fuentes.py` comprueba que el pasaje
    esté en esa hoja: la cita deja de ser una afirmación y pasa a ser una aserción, como un teorema."""
    calibre_id: int
    pagina: str                      # página impresa: "214" o "214-216"
    pagina_pdf: int                  # hoja del PDF donde está el pasaje
    pasaje: str                      # fragmento literal (≤ 15 palabras) que prueba la cita
    afirma: str = ""                 # qué respalda en el modelo ("definición de mediana", "Bessel")


@dataclass
class FuenteGrafica:
    """De dónde sale el gráfico del modelo: no se inventa (encargo del autor, 2026-11-24).

    `modo` «reproduce»: la figura existe en la obra y el modelo dibuja las MISMAS curvas en los MISMOS ejes; `figura` es
    su rótulo impreso («Figure 13.3») y `fuente`, la hoja donde está, con un pasaje de su pie o del texto que la explica.
    `modo` «deriva»: ninguna obra consultada trae la figura; cada curva sale de una ecuación publicada (`fuente`, con su
    número en `figura`, p. ej. «(10.7)») y `busqueda` dice en qué obras se buscó la figura y no estaba.
    `fuentes.comprobar_grafico` comprueba la hoja, el pasaje y que el rótulo esté impreso en ella."""
    modo: str                        # "reproduce" | "deriva"
    fuente: object                   # Fuente
    figura: str = ""                 # rótulo impreso de la figura, o número de la ecuación
    ejes: str = ""                   # qué va en cada eje en la obra (y en el modelo, si el nombre cambia)
    como: str = ""                   # qué curvas de la figura se dibujan, o qué curva sale de qué ecuación
    busqueda: list = field(default_factory=list)   # modo «deriva»: [calibre_id…] donde se buscó la figura


@dataclass
class Escenario:
    nombre: str         # clave para la CLI (sin espacios)
    descripcion: str    # qué experimento es ("aumento del gasto público en 100")
    cambios: dict       # {parametro: nuevo_valor}
    lectura: str = ""   # interpretación económica del resultado ("¿por qué?")
    cadena: list = field(default_factory=list)  # mecanismo de transmisión paso a paso
                                                #   ["↑G", "↑DA", "IS→derecha", "↑Y", …]
    fuente: object = None   # Fuente — la hoja que respalda el experimento y su mecanismo


@dataclass
class Verificacion:
    nombre: str
    fn: object          # fn() -> (bool, str detalle)


@dataclass
class Modelo:
    nombre: str
    parametros: list                       # list[Parametro]
    curvas: object                         # fn(dict) -> dict (ver cabecera)
    xlabel: str = "Producto ($Y$)"
    ylabel: str = "Tasa de interés ($r$)"
    notas: str = ""
    # --- capas del laboratorio (todas opcionales para compatibilidad) ---
    id: str = ""                           # posición curricular ("m03")
    nivel: int = 0                         # nivel del currículo (1..12)
    ficha: object = None                   # Ficha
    escenarios: list = field(default_factory=list)      # list[Escenario]
    resultados: object = None              # fn(dict) -> dict[str, float]
    verificaciones: list = field(default_factory=list)  # list[Verificacion]
    ecuaciones_calibradas: object = None   # fn(dict) -> list[str] — ecuaciones CON los
                                           #   valores vigentes en LaTeX ("C = 100 + 0.80(Y-100)")

    def dict_params(self):
        return {p.nombre: p.valor for p in self.parametros}

    def parametro(self, nombre):
        for p in self.parametros:
            if p.nombre == nombre:
                return p
        raise KeyError(f"parámetro '{nombre}' no existe en {self.id or self.nombre}")

    def escenario(self, nombre):
        for e in self.escenarios:
            if e.nombre == nombre:
                return e
        raise KeyError(f"escenario '{nombre}' no existe en {self.id or self.nombre} "
                       f"(disponibles: {', '.join(e.nombre for e in self.escenarios) or 'ninguno'})")

    def calcular(self, **cambios):
        """Resultados del modelo con los parámetros por defecto más `cambios`."""
        params = dict(self.dict_params(), **cambios)
        if self.resultados:
            return self.resultados(params)
        eq = self.curvas(params).get("equilibrio")
        return {"x*": eq[0], "y*": eq[1]} if eq else {}


def fmt(v):
    """Formato legible para magnitudes económicas (miles con coma, decimales cortos)."""
    if not isinstance(v, (int, float)):
        return str(v)
    if abs(v) >= 1000:
        return f"{v:,.1f}"
    if abs(v) >= 10:
        return f"{v:.1f}"
    if abs(v) >= 1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def signo(delta, tolerancia=1e-9):
    """Dirección de un cambio: '↑', '↓' o '=' (para el modo experimento)."""
    if delta > tolerancia:
        return "↑"
    if delta < -tolerancia:
        return "↓"
    return "="


def comparar(modelo, nombres_escenarios):
    """Tabla de comparación de políticas: base vs cada escenario.
    Devuelve (magnitudes, {nombre_columna: dict_resultados})."""
    columnas = {"base": modelo.calcular()}
    for nombre in nombres_escenarios:
        esc = modelo.escenario(nombre)
        columnas[esc.nombre] = modelo.calcular(**esc.cambios)
    magnitudes = [k for k, v in columnas["base"].items() if isinstance(v, (int, float))]
    return magnitudes, columnas


def sensibilidad(modelo, nombre_param, magnitud=None, n=9):
    """Análisis de sensibilidad genérico: evalúa una magnitud de resultados()
    sobre una malla del parámetro (su rango declarado) y aproxima la derivada
    ∂magnitud/∂parámetro en el valor base (diferencia central con paso h=paso).

    Método: diferencias finitas centrales — (f(x+h)−f(x−h))/2h.
    Objetivo: estática comparativa numérica sin exigir derivadas analíticas
    por modelo. Fundamento: cálculo numérico elemental (conocimiento general).
    Alternativa: derivada analítica por modelo (más exacta; no generalizable).
    """
    par = modelo.parametro(nombre_param)
    res_base = modelo.calcular()
    if magnitud is None:
        magnitud = next(k for k, v in res_base.items() if isinstance(v, (int, float)))
    if magnitud not in res_base:
        raise KeyError(f"magnitud '{magnitud}' no está en resultados() "
                       f"(disponibles: {', '.join(res_base)})")
    malla, filas = [], []
    for i in range(n):
        v = par.minimo + i * (par.maximo - par.minimo) / (n - 1)
        malla.append(v)
        filas.append((v, modelo.calcular(**{nombre_param: v})[magnitud]))
    h = par.paso
    f_mas = modelo.calcular(**{nombre_param: par.valor + h})[magnitud]
    f_menos = modelo.calcular(**{nombre_param: par.valor - h})[magnitud]
    derivada = (f_mas - f_menos) / (2 * h)
    return {"magnitud": magnitud, "parametro": nombre_param, "base": par.valor,
            "filas": filas, "derivada": derivada}


def _verificar_coherencia(modelo):
    """Guardia estructural: los parámetros por defecto deben bastar para CALCULAR.
    Atrapa el bug de claves usadas en curvas/resultados pero no expuestas como
    Parametro (las verificaciones usan _P0 y no lo detectan; reportes y app sí
    fallan). Devuelve (ok, detalle)."""
    try:
        modelo.calcular()
        modelo.curvas(modelo.dict_params())
        return True, "los parámetros por defecto bastan para calcular y graficar"
    except KeyError as exc:
        return False, (f"parámetro huérfano {exc}: usado en el modelo pero no expuesto "
                       "como Parametro (dict_params no lo incluye)")
    except Exception as exc:
        return False, f"el cálculo base falla: {exc}"


def procedencia(ficha, por_defecto=""):
    """Procedencia declarada de la ficha o, si no la trae, la de su disciplina."""
    return (ficha.procedencia if ficha else "") or por_defecto


def verificar(modelo):
    """Corre las verificaciones del modelo; devuelve [(nombre, ok, detalle)].
    Antepone un chequeo de coherencia estructural (parámetros completos)."""
    salida = [("coherencia (params completos)",) + _verificar_coherencia(modelo)]
    for v in modelo.verificaciones:
        try:
            ok, detalle = v.fn()
        except Exception as exc:            # una verificación que revienta = fallo
            ok, detalle = False, f"excepción: {exc}"
        salida.append((v.nombre, bool(ok), detalle))
    if modelo.ficha is not None and getattr(modelo.ficha, "pedagogia", None) is not None:
        import pedagogia                    # el validador de la ficha pedagógica (motor, sin matplotlib)
        errores, _ = pedagogia.problemas(modelo)
        salida.append(("ficha pedagógica (resultados y ejercicios)", not errores,
                       "; ".join(errores) if errores else pedagogia.resumen(modelo)))
    return salida

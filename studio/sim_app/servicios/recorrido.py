"""studio/sim_app/servicios/recorrido.py — la secuencia guiada de un modelo, armada desde su ficha (sin Qt).

pregunta → supuestos y variables → cada ecuación → derivación → las curvas una a una → el equilibrio → por cada
escenario, un experimento en tres tiempos (predecir, observar, explicar) → límites y siguiente modelo. El porqué de este
orden, con su evidencia, en docs/decisiones.md (2026-11-23) y docs/pedagogia.md §2.

`magnitudes` elige qué se predice: magnitudes de `resultados()` que el escenario mueve y, si la hay, una que no mueve
(predecir «no cambia» también distingue a quien entiende el mecanismo). `contrastar` compara con lo que dio el motor.
"""
from __future__ import annotations

from sim_app.servicios.corridas import comparar

MAX_PREDICCIONES = 3
SIGNOS = ("↑", "=", "↓")


def magnitudes(base: list, escenario: list, parametros=(), maximo: int = MAX_PREDICCIONES) -> list[str]:
    """Qué magnitudes predecir: hasta `maximo`, en el orden del modelo, con una que no cambia si existe."""
    filas = [f for f in comparar(base, escenario) if f["signo"]]
    eco = {str(p).lower() for p in parametros}
    filas = [f for f in filas if f["magnitud"].lower() not in eco]
    mueven = [f["magnitud"] for f in filas if f["signo"] != "="]
    quietas = [f["magnitud"] for f in filas if f["signo"] == "="]
    if not mueven:
        return []
    elegidas = mueven[:maximo - 1] + quietas[:1] if quietas else mueven[:maximo]
    orden = [f["magnitud"] for f in filas]
    return sorted(elegidas, key=orden.index)


def contrastar(predicho: dict, base: list, escenario: list) -> list[dict]:
    """[{magnitud, predicho, observado, base, escenario, acierta}] de lo que se predijo."""
    por = {f["magnitud"]: f for f in comparar(base, escenario)}
    return [{"magnitud": k, "predicho": v, "observado": por[k]["signo"], "base": por[k]["base"],
             "escenario": por[k]["escenario"], "delta": por[k]["delta"], "acierta": v == por[k]["signo"]}
            for k, v in predicho.items() if k in por]


def pasos(modelo, n_lineas: int, inertes=frozenset()) -> list[dict]:
    """Los pasos del recorrido. `inertes`: los escenarios que dejan el modelo igual a la base (se leen, no se predicen)."""
    F = modelo.ficha
    salida = [{"tipo": "pregunta", "titulo": "La pregunta", "fase": "Contexto"}]
    if F is not None:
        if F.supuestos or F.variables:
            salida.append({"tipo": "supuestos", "titulo": "Qué supone y qué explica", "fase": "Contexto"})
        for i, e in enumerate(F.ecuaciones):
            salida.append({"tipo": "ecuacion", "titulo": e.nombre[:1].upper() + e.nombre[1:], "fase": "Construcción", "i": i})
        if F.derivacion:
            salida.append({"tipo": "derivacion", "titulo": "La derivación, paso a paso", "fase": "Construcción"})
    for i in range(1, n_lineas + 1):
        salida.append({"tipo": "curva", "titulo": f"El gráfico, curva {i} de {n_lineas}", "fase": "Gráfico", "i": i})
    salida.append({"tipo": "equilibrio", "titulo": "El resultado con los valores base", "fase": "Gráfico"})
    for e in modelo.escenarios:
        if e.nombre in inertes:
            salida.append({"tipo": "lectura", "titulo": "Caso base: " + e.descripcion, "fase": "Experimentos", "escenario": e.nombre})
        else:
            salida.append({"tipo": "experimento", "titulo": "Experimento: " + e.descripcion, "fase": "Experimentos", "escenario": e.nombre})
    salida.append({"tipo": "cierre", "titulo": "Límites y lo que sigue", "fase": "Cierre"})
    return salida

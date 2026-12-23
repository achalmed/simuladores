"""simuladores/micro/modelos/nivel_04/u56_empresa_publica.py — monopolio natural: empresa pública o concesión regulada (sección IV).

Una industria con costo fijo F y costo marginal c, y demanda P = 100 − Q: conviene que produzca una sola firma. Se
comparan tres maneras de organizarla:
  monopolio privado sin regular     precio de monopolio
  empresa pública                    costo marginal c(1 + θ) por incentivos débiles; su tarifa cubre la parte κ del costo
                                     fijo y el resto lo pone el fisco, a quien cada sol le cuesta 1 + λ
  concesión privada regulada         costo eficiente c; el regulador le reconoce el costo medio más una renta m
El bienestar es excedente del consumidor más beneficio menos λ por el déficit que cubre el fisco. El monopolio y su
regulación a costo marginal o medio, con una sola firma y sin fondos públicos, están en u14. Es una simulación con
parámetros ilustrativos: no mide ninguna empresa ni sector.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config

_A, _B = 100.0, 1.0


def _excedente(q):
    return 0.5 * _B * q * q


def _cantidad(c, objetivo, recargo=1.0):
    """La mayor cantidad con (P − recargo·c)·Q = objetivo; si ningún precio alcanza (el tope no ata), la de máximo beneficio."""
    k = _A - recargo * c
    disc = k * k - 4 * _B * objetivo
    return (k + np.sqrt(disc)) / (2 * _B) if disc >= 0 else (_A - c) / (2 * _B)


def _formas(p):
    """{forma: (precio, cantidad, beneficio de la firma, déficit que cubre el fisco, bienestar)}."""
    F, c, lam = p["F"], p["c"], p["lam"]
    out = {}
    q = (_A - c) / (2 * _B)                                            # monopolio privado sin regular
    out["monopolio"] = (_A - _B * q, q, (_A - _B * q - c) * q - F, 0.0)
    cp = c * (1 + p["theta"] / 100)                                    # empresa pública
    q = _cantidad(cp, p["kappa"] * F)
    resultado = (_A - _B * q - cp) * q - F
    out["publica"] = (_A - _B * q, q, 0.0, max(-resultado, 0.0)) if resultado < 0 else (_A - _B * q, q, resultado, 0.0)
    m = 1 + p["m"] / 100                                               # concesión regulada: ingreso = (1 + m)·costo
    q = _cantidad(c, m * F, m)
    out["regulada"] = (_A - _B * q, q, (_A - _B * q - c) * q - F, 0.0)
    return {k: v + (_excedente(v[1]) + v[2] - (1 + lam) * v[3],) for k, v in out.items()}


def _segundo_mejor(p):
    q = _cantidad(p["c"], p["F"])
    return _A - _B * q, q, _excedente(q) + (_A - _B * q - p["c"]) * q - p["F"]


def _resultados(p):
    f = _formas(p)
    pr, qr, wr = _segundo_mejor(p)
    q1 = (_A - p["c"]) / _B
    w1 = _excedente(q1) - (1 + p["lam"]) * p["F"]                      # costo marginal con costos eficientes y subsidio
    return {"precio de la empresa pública": f["publica"][0], "precio de la concesión regulada": f["regulada"][0],
            "precio del monopolio sin regular": f["monopolio"][0], "precio de segundo mejor (costo medio eficiente)": pr,
            "bienestar con empresa pública": f["publica"][4], "bienestar con concesión regulada": f["regulada"][4],
            "bienestar con monopolio sin regular": f["monopolio"][4], "bienestar de segundo mejor": wr,
            "bienestar a costo marginal con subsidio": w1,
            "ventaja de la empresa pública sobre la concesión": f["publica"][4] - f["regulada"][4],
            "déficit de la empresa pública": f["publica"][3], "renta del concesionario": f["regulada"][2]}


def _curvas(p):
    f = _formas(p)
    pr, qr, _w = _segundo_mejor(p)
    q = np.linspace(8, 95, 200)
    cp = p["c"] * (1 + p["theta"] / 100)
    lineas = {"demanda": (q, _A - _B * q, config.AZUL2),
              "costo medio eficiente": (q, p["c"] + p["F"] / q, config.ROJO),
              "costo medio de la empresa pública": (q, cp + p["F"] / q, config.DORADO),
              "costo marginal": (np.array([8.0, 95.0]), np.array([p["c"], p["c"]]), config.GRIS)}
    r = _resultados(p)
    return {"lineas": lineas,
            "puntos": [(qr, pr, "segundo mejor"), (f["publica"][1], f["publica"][0], "pública"),
                       (f["regulada"][1], f["regulada"][0], "regulada"), (f["monopolio"][1], f["monopolio"][0], "monopolio")],
            "anotacion": (f"bienestar: pública {r['bienestar con empresa pública']:.0f};  regulada {r['bienestar con concesión regulada']:.0f};  "
                          f"monopolio {r['bienestar con monopolio sin regular']:.0f}\n"
                          f"segundo mejor: {r['bienestar de segundo mejor']:.0f};  costo marginal con subsidio: {r['bienestar a costo marginal con subsidio']:.0f}\n"
                          f"déficit de la empresa pública: {r['déficit de la empresa pública']:.0f};  renta del concesionario: {r['renta del concesionario']:.0f}")}


def _ecuaciones_calibradas(p):
    r = _resultados(p)
    return [f"$P = {_A:.0f} - Q$,  $C = {p['F']:.0f} + {p['c']:.0f}\\,Q$",
            f"empresa pública: $c_E = {p['c'] * (1 + p['theta'] / 100):.1f}$, cubre ${100 * p['kappa']:.0f}\\%$ del costo fijo, $p = {r['precio de la empresa pública']:.1f}$",
            f"concesión: ingreso $= {1 + p['m'] / 100:.2f}$ veces el costo, $p = {r['precio de la concesión regulada']:.1f}$",
            f"costo de los fondos públicos: $\\lambda = {p['lam']:.2f}$"]


_P0 = {"F": 1200.0, "c": 20.0, "theta": 15.0, "kappa": 1.0, "lam": 0.3, "m": 5.0}


def _v_segundo_mejor():
    """El precio igual al costo medio deja beneficio cero y ningún precio sin pérdidas da más bienestar (malla de precios)."""
    peor, ok = 0.0, True
    for F, c in ((1200.0, 20.0), (600.0, 30.0), (1200.0, 10.0), (900.0, 25.0)):
        pr, qr, wr = _segundo_mejor({"F": F, "c": c})
        peor = max(peor, abs((pr - c) * qr - F), abs(pr - (c + F / qr)))
        for precio in np.linspace(c, _A, 2001):
            q = (_A - precio) / _B
            if (precio - c) * q - F >= -1e-9:
                ok = ok and _excedente(q) + (precio - c) * q - F <= wr + 1e-7
    return peor < 1e-9 and ok, f"beneficio y distancia al costo medio: {peor:.1e}; ningún precio viable lo supera en cuatro industrias"


def _v_coinciden():
    """Empresa pública sin ineficiencia y autofinanciada = concesión sin renta = segundo mejor."""
    rng, peor = np.random.default_rng(56), 0.0
    for _ in range(100):
        p = {"F": rng.uniform(400, 1200), "c": rng.uniform(10, 30), "theta": 0.0, "kappa": 1.0, "lam": rng.uniform(0, 0.6), "m": 0.0}
        r = MODELO.calcular(**p)
        peor = max(peor, abs(r["bienestar con empresa pública"] - r["bienestar de segundo mejor"]),
                   abs(r["bienestar con concesión regulada"] - r["bienestar de segundo mejor"]),
                   abs(r["ventaja de la empresa pública sobre la concesión"]))
    return peor < 1e-9, f"diferencia máxima {peor:.1e} en 100 industrias"


def _v_fondos():
    """El subsidio a costo marginal gana al costo medio solo si λ < (EC₁ − EC₂ − F)/F; el umbral se comprueba a ambos lados."""
    ok, umbrales = True, []
    for F, c in ((1200.0, 20.0), (700.0, 20.0), (1000.0, 30.0)):
        q1, (_pr, qr, _w) = (_A - c) / _B, _segundo_mejor({"F": F, "c": c})
        umbral = (_excedente(q1) - _excedente(qr) - F) / F
        umbrales.append(umbral)
        for lam, gana in ((umbral - 0.01, True), (umbral + 0.01, False)):
            r = MODELO.calcular(F=F, c=c, lam=lam)
            ok = ok and (r["bienestar a costo marginal con subsidio"] > r["bienestar de segundo mejor"]) == gana
    return ok, "umbrales de λ: " + ", ".join(f"{u:.3f}" for u in umbrales) + "; el orden cambia justo ahí"


def _v_areas():
    """La pérdida de eficiencia del costo medio, integrada bajo la demanda entre las dos cantidades, es la diferencia de bienestar con λ = 0."""
    peor = 0.0
    for F, c in ((1200.0, 20.0), (600.0, 30.0), (1200.0, 10.0)):
        _pr, qr, wr = _segundo_mejor({"F": F, "c": c})
        q = np.linspace(qr, (_A - c) / _B, 200001)
        alto = _A - _B * q - c
        area = float(np.sum((alto[1:] + alto[:-1]) / 2 * np.diff(q)))
        r = MODELO.calcular(F=F, c=c, lam=0.0)
        peor = max(peor, abs(area - (r["bienestar a costo marginal con subsidio"] - wr)))
    return peor < 1e-6, f"diferencia máxima {peor:.1e} entre el área y la diferencia de bienestar"


def _v_empate():
    """Hay una ineficiencia θ* que iguala a la empresa pública autofinanciada con la concesión que conserva una renta m."""
    textos, ok = [], True
    for m in (5.0, 10.0, 20.0):
        a, b = 0.0, 60.0
        f = lambda t: MODELO.calcular(theta=t, m=m)["ventaja de la empresa pública sobre la concesión"]      # noqa: E731
        ok = ok and f(a) > 0 > f(b)
        for _ in range(80):
            mid = (a + b) / 2
            a, b = (mid, b) if f(mid) > 0 else (a, mid)
        textos.append(f"m = {m:.0f} % → θ* = {a:.1f} %")
        ok = ok and abs(f(a)) < 1e-6
    return ok, "; ".join(textos) + ": por debajo gana la empresa pública, por encima la concesión"


def _v_monopolio():
    """El monopolio sin regular nunca supera al segundo mejor, y cobra el precio (a + c)/2."""
    rng, ok, peor = np.random.default_rng(57), True, 0.0
    for _ in range(200):
        F, c = rng.uniform(400, 1200), rng.uniform(10, 30)
        r = MODELO.calcular(F=F, c=c)
        ok = ok and r["bienestar con monopolio sin regular"] <= r["bienestar de segundo mejor"] + 1e-9
        peor = max(peor, abs(r["precio del monopolio sin regular"] - (_A + c) / 2))
    return ok and peor < 1e-9, f"en 200 industrias; error del precio de monopolio {peor:.1e}"


_GAL, _DAM, _CW = 1708, 458, 1772
_D141 = lambda pasaje, afirma="": Fuente(_DAM, "141", 141, pasaje, afirma)      # noqa: E731

MODELO = Modelo(
    id="u56", nivel=4, nombre="Monopolio natural: empresa pública, concesión regulada o monopolio sin regular",
    xlabel="Cantidad", ylabel="Precio y costo",
    parametros=[
        Parametro("F", _P0["F"], 400, 1200, 50, "Costo fijo", grupo="industria", unidad="u. m.",
                  definicion="costo de la red o la planta, que no depende de cuánto se produzca"),
        Parametro("c", _P0["c"], 10, 30, 1, "Costo marginal eficiente", grupo="industria", unidad="por unidad",
                  definicion="costo de una unidad más cuando la firma minimiza costos"),
        Parametro("theta", _P0["theta"], 0, 60, 1, "Sobrecosto de la empresa pública", grupo="empresa pública", unidad="% sobre c",
                  definicion="cuánto más alto es su costo marginal por incentivos débiles"),
        Parametro("kappa", _P0["kappa"], 0, 1, 0.05, "Parte del costo fijo que cubre la tarifa", grupo="empresa pública", unidad="fracción",
                  definicion="1 es autofinanciada; 0 es tarifa igual a su costo marginal; el resto del costo fijo lo cubre el fisco"),
        Parametro("lam", _P0["lam"], 0, 0.6, 0.05, "Costo de los fondos públicos", grupo="fisco", unidad="por sol",
                  definicion="lo que cuesta de más a la sociedad cada sol que el fisco recauda para cubrir un déficit"),
        Parametro("m", _P0["m"], 0, 30, 1, "Renta que conserva el concesionario", grupo="concesión regulada", unidad="% sobre su costo",
                  definicion="ingreso por encima del costo que el regulador le reconoce, por información incompleta o por captura"),
    ],
    curvas=_curvas, resultados=_resultados, ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="Cuando solo cabe una firma, ¿conviene más una empresa pública o una concesión privada con regulador, y de qué depende?",
        contexto="Agua, electricidad y redes fijas tienen costos fijos tan altos que una sola firma produce más barato que "
                 "dos. Hasta los años ochenta lo usual fue la empresa pública; con las privatizaciones se pasó a la concesión "
                 "privada con un regulador. Laffont y Tirole (1986, 1993) pusieron en el centro la información del regulador "
                 "y el costo de los fondos públicos.",
        autores="Hotelling (1938, tarifa a costo marginal); Boiteux (1956) y Ramsey (1927); Demsetz (1968); Laffont y Tirole (1986, 1993).",
        supuestos=["Monopolio natural de un solo producto: costo fijo y costo marginal constante, demanda lineal.",
                   "La empresa pública no usa su poder de mercado, pero produce con un sobrecosto θ por incentivos débiles.",
                   "El concesionario privado minimiza costos, y el regulador le reconoce una renta m que no puede eliminar.",
                   "El déficit de la empresa pública se cubre con impuestos que cuestan λ por sol recaudado.",
                   "θ, m y λ son parámetros: el modelo no explica de qué dependen, solo qué pasa con cada valor.",
                   "La renta del concesionario cuenta como bienestar; el modelo no pondera a quién va cada excedente."],
        variables=[("precio, cantidad y bienestar de cada forma de organización", "endógenos"),
                   ("F, c", "costo fijo y costo marginal eficiente — exógenos"),
                   ("θ, κ, λ, m", "sobrecosto y cobertura tarifaria de la empresa pública, costo de los fondos públicos y renta del concesionario — exógenos")],
        ecuaciones=[
            Ecuacion(r"p = CMg", "primer mejor", "la tarifa que maximiza el excedente total; con costo fijo, deja un déficit",
                     _D141("el precio igual al costo marginal"), "s. n.", relacion="literal"),
            Ecuacion(r"p = CMe", "segundo mejor de un solo producto",
                     "el precio más cercano al costo marginal con el que la empresa cubre sus costos",
                     _D141("igualar el precio al costo medio"), "s. n.", relacion="literal"),
            Ecuacion(r"W = EC + \pi - \lambda\,D", "bienestar con fondos públicos costosos",
                     "al excedente total se le resta lo que cuesta de más recaudar el déficit D que cubre el fisco",
                     _D141("en realidad se debe recaudar un monto mayor al déficit de la empresa"), "s. n.", relacion="algebra",
                     pasos="si por cada sol de déficit hay que recaudar 1 + λ, el subsidio cuesta a los contribuyentes (1 + λ)·D "
                           "y la empresa recibe D: la pérdida neta para la sociedad es λ·D"),
        ],
        derivacion=[r"(P(Q) - c)\,Q = F \;\Rightarrow\; Q_R = \frac{(a - c) + \sqrt{(a - c)^2 - 4bF}}{2b}",
                    r"W_{CMg} = EC(Q_S) - (1 + \lambda)\,F, \qquad W_{CMe} = EC(Q_R)",
                    r"W_{CMg} > W_{CMe} \iff \lambda < \frac{EC(Q_S) - EC(Q_R) - F}{F}",
                    r"\text{pública: } (P - c(1+\theta))\,Q = \kappa F, \qquad \text{concesión: } P\,Q = (1 + m)(F + cQ)"],
        intuicion="Las dos formas fallan por un lado distinto. La empresa pública no explota al usuario, pero nadie en ella "
                  "gana por bajar costos, y su tarifa se decide con criterio político. La concesión privada baja costos, pero "
                  "sabe más que su regulador y conserva una renta. Cuál conviene depende de qué falla es mayor en cada "
                  "sector y país: el sobrecosto de la empresa pública o la renta que el regulador no logra quitar.",
        equilibrio="No hay un equilibrio que resolver: cada forma de organización fija su precio con su regla y el modelo "
                   "compara el bienestar que resulta. El segundo mejor, precio igual al costo medio eficiente, es la vara.",
        limitaciones=["θ y m no se explican: dependen del gobierno corporativo de la empresa pública y de la capacidad del regulador, que están fuera del modelo.",
                      "Un solo producto y un solo periodo: sin inversión, calidad, cobertura ni subsidios cruzados entre usuarios.",
                      "Sin distribución: una tarifa baja financiada con impuestos puede preferirse por equidad aunque aquí pierda bienestar.",
                      "La subasta de la concesión y la liberalización, las otras dos alternativas de la obra, no se simulan.",
                      "Parámetros ilustrativos: la comparación indica de qué depende el resultado, no qué forma es mejor en un caso real."],
        evolucion="El monopolio y su regulación simple están en u14; los precios de Ramsey con varios bienes, en u50; la "
                  "medición de la concentración, en u52. El paso siguiente es el regulador con información asimétrica, "
                  "donde la renta del concesionario deja de ser un parámetro.",
        fuentes=[Fuente(_GAL, "15", 15, "crear una empresa pública que siendo monopólica no tiene los incentivos para utilizar su",
                        "la empresa pública como forma de organizar el monopolio natural"),
                 Fuente(_GAL, "16", 16, "públicas son inadecuadas en la provisión de incentivos", "las desventajas de la empresa pública"),
                 Fuente(_GAL, "17", 17, "puede servir de instrumento de protección de la firma concesionaria",
                        "las desventajas del regulador"),
                 Fuente(_DAM, "277", 277, "se tiene a la empresa pública como una alternativa a la regulación",
                        "la empresa pública entre las alternativas a la regulación"),
                 Fuente(_CW, "788", 821, "sets its price equal to average cost and produces to meet demand",
                        "el precio de Ramsey de una firma de un solo producto")],
        graficos=[FuenteGrafica("reproduce", Fuente(_CW, "787", 820, "Ramsey Pricing", "demanda, costo medio y costo marginal de un monopolio natural"),
                                "Figure 25.2", "cantidad en el horizontal y precio en el vertical",
                                "la demanda, el costo medio decreciente y el costo marginal, con el punto de Ramsey donde la "
                                "demanda corta al costo medio; se añaden el costo medio de la empresa pública y los puntos de "
                                "cada forma de organización")],
    ),
    escenarios=[
        Escenario("publica_eficiente", "la empresa pública produce al costo eficiente y se autofinancia", {"theta": 0.0},
                  "Sin sobrecosto, la empresa pública cobra el costo medio eficiente: es el segundo mejor, y supera a la "
                  "concesión, que conserva su renta.",
                  cadena=["θ = 0", "costo de la empresa pública = costo eficiente", "tarifa = costo medio", "bienestar de segundo mejor",
                          "ventaja sobre la concesión"],
                  fuente=Fuente(_GAL, "15", 15, "crear una empresa pública que siendo monopólica no tiene los incentivos para utilizar su")),
        Escenario("publica_ineficiente", "el sobrecosto de la empresa pública sube a 40 %", {"theta": 40.0},
                  "El costo más alto pasa a la tarifa: se vende menos y más caro, y la concesión regulada, aun con su renta, "
                  "deja más bienestar.",
                  cadena=["↑ θ", "↑ costo marginal de la empresa pública", "↑ tarifa", "↓ cantidad", "la concesión la supera"],
                  fuente=Fuente(_GAL, "16", 16, "públicas son inadecuadas en la provisión de incentivos")),
        Escenario("tarifa_politica", "la tarifa de la empresa pública cubre solo 30 % del costo fijo", {"kappa": 0.3},
                  "La tarifa baja acerca la cantidad al primer mejor, pero el déficit se paga con impuestos que cuestan más "
                  "de lo que recaudan. Con este costo de los fondos públicos, el bienestar cae respecto de la tarifa que "
                  "cubre costos.",
                  cadena=["↓ κ", "↓ tarifa", "↑ cantidad y excedente del consumidor", "↑ déficit que cubre el fisco", "↓ bienestar si λ es alto"],
                  fuente=Fuente(_GAL, "16", 16, "en lo referente al manejo político de las tarifas")),
        Escenario("regulador_debil", "el concesionario conserva una renta de 20 % sobre su costo", {"m": 20.0},
                  "El precio regulado sube hasta el de monopolio y el bienestar cae por debajo del de la empresa pública con su sobrecosto de 15 %. "
                  "Una concesión solo es mejor si el regulador puede acercar la tarifa al costo.",
                  cadena=["↑ m", "↑ precio regulado", "↓ cantidad", "↑ renta del concesionario", "la empresa pública la supera"],
                  fuente=Fuente(_GAL, "17", 17, "puede servir de instrumento de protección de la firma concesionaria")),
        Escenario("costo_marginal_subsidiado", "empresa pública eficiente con tarifa igual al costo marginal", {"theta": 0.0, "kappa": 0.0},
                  "Es el primer mejor del manual, pero todo el costo fijo lo paga el fisco. Con λ = 0,30 el bienestar queda "
                  "por debajo del segundo mejor: el subsidio cuesta más que la eficiencia que compra.",
                  cadena=["tarifa = costo marginal", "cantidad de primer mejor", "déficit = costo fijo", "costo λ·F para la sociedad",
                          "bienestar menor que con tarifa a costo medio"],
                  fuente=_D141("no es frecuente en la práctica que el gobierno otorgue un subsidio")),
        Escenario("fondos_sin_costo", "lo mismo, si recaudar no costara nada (λ = 0)", {"theta": 0.0, "kappa": 0.0, "lam": 0.0},
                  "Sin costo de recaudar, la tarifa a costo marginal con subsidio es lo mejor posible. Todo el argumento "
                  "contra el subsidio descansa en cuánto cuesta el sol público.",
                  cadena=["λ = 0", "el subsidio es una transferencia sin pérdida", "tarifa = costo marginal", "máximo excedente total",
                          "supera al segundo mejor"],
                  fuente=_D141("serán mayores mientras menor sea la eficiencia del aparato público")),
    ],
    verificaciones=[
        Verificacion("precio = costo medio es el segundo mejor", _v_segundo_mejor),
        Verificacion("pública sin sobrecosto = concesión sin renta = segundo mejor", _v_coinciden),
        Verificacion("umbral del costo de los fondos públicos", _v_fondos),
        Verificacion("pérdida de eficiencia del costo medio = área bajo la demanda", _v_areas),
        Verificacion("sobrecosto que empata a la empresa pública con la concesión", _v_empate),
        Verificacion("el monopolio sin regular no supera al segundo mejor", _v_monopolio),
    ],
)

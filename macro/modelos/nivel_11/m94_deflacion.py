"""simuladores/macro/modelos/nivel_11/m94_deflacion.py — deflación y la espiral de Fisher (nivel 11).

La espiral de deflación del límite inferior (Blanchard, cap. 9, gráfico 9.3). La demanda es débil: el tipo real que
lleva la producción a su nivel natural, rn, es negativo. El banco central baja el tipo oficial hacia rn, pero el nominal
no pasa de su piso, así que el real no baja de piso − πe; con la producción bajo la natural la inflación cae, el real
sube y la producción baja más.

  Y = 100 + shock − sensib·r;   rn = shock/sensib;   r = máx(rn, piso − πe)
  π = πe + λ·(Y − 100);         πe = π(−1) + promesa (mientras el piso ata)

La economía diverge, como en la obra: por eso se simulan pocos períodos y se dice cuándo la deflación supera la de 1932.

Procedencia: Blanchard, Mankiw y Dornbusch y otros, en la biblioteca; calibración ilustrativa.
"""

import numpy as np

from base import Ecuacion, Escenario, Ficha, Fuente, FuenteGrafica, Modelo, Parametro, Verificacion
import config


YN = 100.0
PEOR_DEFLACION = -10.8      # Blanchard (9910), p. 185, cuadro 1: Estados Unidos en 1932


def _rn(p):
    """El tipo real natural: el que con esta IS da Y = Yn."""
    return p["shock"] / p["sensib"]


def _sendas(p, T=None):
    """(t, inflación esperada, tipo real, Y, inflación) de los períodos 0..T; pi0 es la inflación del período anterior."""
    T = int(round(T if T is not None else p["T"]))
    t = np.arange(T + 1)
    pe, r, Y, pi = (np.empty(T + 1) for _ in range(4))
    previa = p["pi0"]
    for j in t:
        ata = p["i_zlb"] - previa > _rn(p)                          # sin promesa, el piso impediría llegar a rn
        pe[j] = previa + (p["expectativas"] if ata else 0.0)
        r[j] = max(_rn(p), p["i_zlb"] - pe[j])                      # hasta rn si el piso lo deja
        Y[j] = YN + p["shock"] - p["sensib"] * r[j]                 # IS
        pi[j] = previa = pe[j] + p["lam"] * (Y[j] - YN)             # Phillips (9.3)
    return t, pe, r, Y, pi


def _factor(p):
    return 1 + p["lam"] * p["sensib"]


def _curvas(p):
    t, pe, r, Y, pi = _sendas(p)
    rn = _rn(p)
    r0, r1 = min(float(r.min()), rn) - 1.0, max(float(r.max()), 0.0) + 1.0
    ry = np.array([r0, r1])
    estado = ("espiral: la deflación se agrava cada período" if pi[-1] < min(pi[0], 0.0) - 1e-9 else
              "sin espiral: la inflación no cae")
    if pi[-1] < PEOR_DEFLACION:
        estado += f"\nmás allá de {PEOR_DEFLACION:.1f}% (1932): fuera de lo observado"
    return {"lineas": {"IS": (YN + p["shock"] - p["sensib"] * ry, ry, config.AZUL2),
                       "producción natural $Y_n$": (np.full(2, YN), ry, config.GRIS),
                       "trayectoria $(Y_t, r_t)$": (Y, r, config.ROJO)},
            "puntos": [(float(Y[0]), float(r[0]), "inicio"), (float(Y[-1]), float(r[-1]), "final"),
                       (YN, rn, f"$r_n = {rn:.1f}$")],
            "anotacion": (f"piso nominal {p['i_zlb']:.1f}%, promesa {p['expectativas']:.2f}\n"
                          f"$\\pi$: de {float(pi[0]):.1f}% a {float(pi[-1]):.1f}%\n{estado}")}


def _resultados(p):
    t, pe, r, Y, pi = _sendas(p)
    return {"inflación del primer período (%)": float(pi[0]),
            "inflación final (%)": float(pi[-1]),
            "producción final (índice)": float(Y[-1]),
            "tipo real final (%)": float(r[-1]),
            "tipo real natural rn (%)": _rn(p),
            "variación de la inflación en la senda (pp)": float(pi[-1] - pi[0]),
            "factor de la espiral 1 + λ·sensib": _factor(p)}


def _ecuaciones_calibradas(p):
    return [f"$Y_t = 100 {p['shock']:+.1f} - {p['sensib']:.2f}\\,r_t$, $r_n = {_rn(p):.2f}$",
            f"$r_t = \\max({_rn(p):.2f},\\; {p['i_zlb']:.2f} - \\pi^e_t)$",
            f"$\\pi_t = \\pi^e_t + {p['lam']:.2f}\\,(Y_t - 100)$"]


_P0 = {"pi0": 0.0, "shock": -3.0, "i_zlb": 0.0, "sensib": 1.0, "lam": 0.2, "expectativas": 0.0, "T": 5.0}


def _cerrada(p, T):
    """La solución de la ecuación en diferencias del piso: π_t = π* + (π0 − π*)·(1+λ·sensib)^(t+1), π* = piso − rn."""
    est = p["i_zlb"] - _rn(p)
    return est + (p["pi0"] - est) * _factor(p) ** (np.arange(T + 1) + 1)


def _v_espiral_cerrada():
    malos, n = [], 0
    for shock in (-4.0, -3.0, -1.0):
        for sensib in (0.5, 1.0, 1.5):
            for lam in (0.05, 0.2, 0.3):
                for pi0 in (-2.0, 0.0):
                    for piso in (0.0, 1.0):
                        p = dict(_P0, shock=shock, sensib=sensib, lam=lam, pi0=pi0, i_zlb=piso)
                        n += 1
                        if np.max(np.abs(_sendas(p, 6)[4] - _cerrada(p, 6))) > 1e-9:
                            malos.append((shock, sensib, lam, pi0, piso))
    return not malos, (f"en {n} combinaciones con el piso atando, la senda período a período coincide con la solución "
                       "cerrada π* + (π0 − π*)(1+λ·sensib)^(t+1)" if not malos else f"difiere en {malos[:2]}")


def _v_blanchard():
    """El caso del libro: inflación cero, piso cero, rn < 0 ⇒ el real queda en 0, Y < Yn, y todo diverge a la vez."""
    t, pe, r, Y, pi = _sendas(_P0)
    ok = (r[0] == 0.0 and _rn(_P0) < 0 and Y[0] < YN and pi[0] < 0
          and np.all(np.diff(r) > 0) and np.all(np.diff(Y) < 0) and np.all(np.diff(pi) < 0))
    return bool(ok), (f"con inflación 0 el tipo real solo baja a 0 (rn = {_rn(_P0):.0f}): Y′ = {Y[0]:.0f}; después el real sube "
                      f"a {r[-1]:.1f}%, la producción cae a {Y[-1]:.1f} y la deflación llega a {-pi[-1]:.1f}% (p. 184)")


def _v_choque_gobierna():
    """El choque de demanda fija rn y con él la espiral: sin choque no hay espiral desde inflación cero."""
    fin = [float(_sendas(dict(_P0, shock=s))[4][-1]) for s in (0.0, -1.0, -2.0, -4.0)]
    ok = abs(fin[0]) < 1e-12 and all(b < a for a, b in zip(fin, fin[1:]))
    return ok, "inflación final con choque 0, −1, −2 y −4: " + ", ".join(f"{v:.1f}%" for v in fin)


def _v_promesa_umbral():
    """La promesa corta la espiral si supera λ·(rn mirado desde el piso)/(1+λ·sensib); se comprueba por bisección."""
    res = []
    for pi0 in (0.0, -1.0):
        p = dict(_P0, pi0=pi0)
        teo = -p["lam"] * (p["shock"] + p["sensib"] * (pi0 - p["i_zlb"])) / _factor(p)
        a, b = 0.0, 3.0
        for _ in range(60):
            m = (a + b) / 2
            cae = _sendas(dict(p, expectativas=m))[4][0] < pi0
            a, b = (m, b) if cae else (a, m)
        res.append((teo, b))
    ok = all(abs(t - b) < 1e-9 for t, b in res)
    return ok, "; ".join(f"umbral {t:.3f} (fórmula) y {b:.3f} (bisección)" for t, b in res) + " puntos de promesa creída"


def _v_tipo_real_gran_depresion():
    """El ejemplo del libro: los tipos reales de 1929-1933 del cuadro 1 son i − π con la deflación esperada igual a la efectiva."""
    i, pi, r = [5.3, 4.4, 3.1, 4.0, 2.6], [0.0, -2.5, -9.2, -10.8, -5.2], [5.3, 6.9, 12.3, 14.8, 7.8]
    nuestro = [_sendas(dict(_P0, shock=-60.0, i_zlb=a, pi0=b), 0)[2][0] for a, b in zip(i, pi)]
    return all(abs(x - y) < 0.051 for x, y in zip(nuestro, r)), \
        "tipo real del modelo con i y π de cada año: " + ", ".join(f"{x:.1f}" for x in nuestro) + " (cuadro 1, p. 185)"


MODELO = Modelo(
    id="m94", nivel=11,
    nombre="Deflación (espiral de Fisher)",
    xlabel="Producción $Y$ (índice)", ylabel="Tipo de interés real $r$ (%)",
    parametros=[
        Parametro("shock", _P0["shock"], -4, 0, 0.5, "Choque de demanda", grupo="detonante",
                  definicion="cuánto desplaza la IS: la producción, con tipo real cero, queda en 100 + choque", unidad="u. de índice"),
        Parametro("expectativas", _P0["expectativas"], 0, 3, 0.25, "Promesa de inflación creída",
                  grupo="salida", unidad="pp",
                  definicion="puntos de inflación futura que se creen mientras el piso ata: bajan el tipo real (m54)"),
        Parametro("i_zlb", _P0["i_zlb"], 0, 2, 0.25, "Piso del tipo nominal (%)", grupo="estructura",
                  definicion="el mínimo del tipo nominal; 0 es el límite inferior cero (m12)", unidad="%"),
        Parametro("pi0", _P0["pi0"], -2, 1, 0.25, "Inflación del período anterior (%)", grupo="inicial", unidad="%",
                  definicion="la inflación pasada con que empieza la senda: la que se espera en el período 0"),
        Parametro("sensib", _P0["sensib"], 0.5, 1.5, 0.25, "Sensibilidad de Y al tipo real",
                  grupo="estructura",
                  definicion="puntos de producción que cuesta cada punto de tipo real (la IS)"),
        Parametro("lam", _P0["lam"], 0.05, 0.3, 0.05, "Pendiente de Phillips λ", grupo="estructura",
                  definicion="puntos de inflación por cada punto de brecha (α/L de (9.3))"),
        Parametro("T", _P0["T"], 3, 6, 1, "Períodos simulados", grupo="experimento", unidad="períodos",
                  definicion="cuántos períodos se simulan: pocos, porque la senda diverge"),
    ],
    curvas=_curvas,
    resultados=_resultados,
    ecuaciones_calibradas=_ecuaciones_calibradas,
    ficha=Ficha(
        pregunta="¿Por qué la deflación se alimenta sola cuando la tasa nominal está en cero, y qué la corta?",
        variables=[
            ("r, rn", "el tipo real y el que da Y = Yn; con demanda débil, rn < 0"),
            ("πe", "la inflación esperada: la pasada más la promesa que se crea"),
            ("Y, Yn = 100", "la producción y su nivel natural"),
            ("π", "la inflación: cae con la producción bajo la natural (Phillips)"),
        ],
        derivacion=[
            "Y = 100 + shock - sensib\\cdot r = 100 \\Rightarrow r_n = shock/sensib",
            "i \\geq piso \\Rightarrow r = i - \\pi^e \\geq piso - \\pi^e \\Rightarrow r = \\max(r_n,\\, piso - \\pi^e)",
            "\\pi = \\pi^e + \\lambda\\,(Y-100), \\quad \\pi^e = \\pi_{-1}",
            "piso\\;ata: \\; \\pi_t = (1+\\lambda\\,sensib)\\,\\pi_{t-1} + \\lambda\\,(shock - sensib\\cdot piso)",
            "\\pi^* = piso - r_n, \\quad \\pi_t - \\pi^* = (1+\\lambda\\,sensib)\\,(\\pi_{t-1} - \\pi^*)",
        ],
        contexto=("Con la demanda débil, el banco central debería bajar el tipo real hasta rn, que puede ser "
         "negativo; el límite inferior del nominal se lo impide. Queda la producción bajo la natural, la "
         "inflación cae y, con el nominal en su piso, el real sube: la menor producción provoca más deflación y "
         "la mayor deflación, un tipo real más alto y una producción más baja. Blanchard la llama espiral de "
         "deflación y la compara con la Gran Depresión: en 1932, con el nominal en 4 % y la inflación en −10.8 %, "
         "el tipo real fue 14.8 % (p. 185, cuadro 1). Mankiw da dos razones por las que un descenso de los precios "
         "puede reducir la renta: la deflación esperada eleva el tipo real dado el nominal, y la imprevista "
         "enriquece a los acreedores y empobrece a los deudores. La salida que discute es que el banco central "
         "aumente las expectativas de inflación comprometiéndose a una expansión futura; la dificultad, en las "
         "láminas de Christiano, es que las autoridades pasaron años convenciendo al público de que no usarían la "
         "inflación para estabilizar."),
        autores=("Blanchard (la espiral de deflación), Mankiw (la deflación y el tipo real, la promesa de "
         "expansión) y Christiano (las láminas sobre el límite inferior)."),
        supuestos=[
            "El banco central lleva el tipo real a rn siempre que el piso del nominal se lo permite.",
            "La inflación esperada es la del período anterior; la promesa se suma mientras el piso ata.",
            "El choque de demanda dura toda la senda; la producción natural es 100.",
            "IS y Phillips lineales, sin prima de riesgo.",
        ],
        ecuaciones=[
            Ecuacion("r = i - \\pi^e",
                     "la tasa real",
                     "con la tasa nominal en el piso y precios que caen, la tasa real sube sola.",
                     fuente=Fuente(1052, "487", 488, "Ahora el tipo de interés real es más alto, dado cualquier tipo de interés nominal",
                                   "r = i − Eπ"), numero="s. n.",
                     relacion="literal",
                     notacion="Eπ → πe; con i = 0, r = −πe"),
            Ecuacion("Y = k\\,(A - b\\,r)",
                     "la IS",
                     "una tasa real más alta deprime el gasto y la producción; un choque de demanda mueve A.",
                     fuente=Fuente(746, "228", 256, "Por eso la curva IS se llama esquema de equilibrio del mercado de bienes",
                                   "Y = αG(A − bi)"), numero="(5)",
                     relacion="algebra",
                     notacion="αG → k; k·b → la sensibilidad de Y al tipo real; k·A → 100 más el choque de demanda",
                     pasos="(5) es Y = αG(A − bi); con el tipo real r en vez de i, porque la inversión depende del tipo real (Mankiw, p. 487), y αG·A igual a 100 más el choque, "
                           "Y es 100 más el choque menos la sensibilidad por r"),
            Ecuacion("r = \\max(r_n,\\; piso - \\pi^e)",
                     "el tipo oficial y su límite inferior",
                     "el banco central baja el tipo real hasta el natural si puede; si el nominal toca su piso, se queda "
                     "en piso − πe.",
                     fuente=Fuente(9910, "184", 208, "el banco central solo puede reducir el tipo oficial real al 0",
                                   "con inflación cero, el tipo real no puede bajar de 0"), numero="s. n.",
                     relacion="algebra",
                     pasos="el banco central bajaría el tipo real hasta rn, el que da Y = Yn en la IS; pero el nominal no baja "
                           "de su piso (0 en la obra) y r = i − πe, así que r no baja de piso − πe: 0 con piso e inflación cero"),
            Ecuacion("\\pi - \\pi^e = \\frac{\\alpha}{L}\\,(Y-Y_n)",
                     "la curva de Phillips",
                     "con la producción por debajo de la natural la inflación cae, y con el piso eso vuelve a "
                     "subir la tasa real.",
                     fuente=Fuente(9910, "179", 203, "Sustituyendo u − un en la ecuación (9.2), obtenemos",
                                   "la inflación inesperada depende de la brecha"), numero="(9.3)",
                     relacion="literal",
                     notacion="α/L → λ; Yn = 100"),
            Ecuacion("\\pi^e_t = \\pi_{t-1} + promesa",
                     "la inflación esperada y la salida por las expectativas",
                     "lo único que baja la tasa real en el piso es que se espere más inflación: la promesa "
                     "creída.",
                     fuente=Fuente(1052, "493", 494, "un aumento de la inflación espe",
                                   "más inflación esperada, menos tasa real"), numero="s. n.",
                     relacion="algebra",
                     pasos="expectativas iguales a la inflación pasada (Blanchard, 2017, p. 184) más lo que se "
                           "cree de la promesa; en r = i − πe, cada punto de promesa baja un punto la tasa real"),
        ],
        intuicion=("Con el piso atando, la distancia de la inflación a π* = piso − rn se multiplica por "
         "1 + λ·sensib cada período: 1.2 en la base, donde π* = 3 %. Con inflación cero la economía está tres "
         "puntos por debajo y se aleja: la deflación pasa de 0.6 % a 6 % en seis períodos, el tipo real sube a "
         "4.5 % y la producción baja a 92.5, sin que el banco central mueva nada. Una promesa creída de más de medio punto "
         "detiene la caída; con 2 puntos la inflación sube hasta que el piso deja de atar y la producción vuelve "
         "a 100. Por eso una inflación normal más alta da margen (Mankiw, p. 493): deja la inflación por encima de π*, donde el piso no ata."),
        equilibrio=("El de medio plazo es (Yn, rn). Si el piso impide llegar a él, π* = piso − rn es un equilibrio inestable: "
         "por debajo, la economía diverge (factor 1 + λ·sensib, comprobado con la solución cerrada); por encima, "
         "el piso no ata y la inflación se queda donde está."),
        limitaciones=[
            "Calibración ilustrativa: el tamaño de la espiral depende de ella; su dirección, no.",
            "La senda diverge (es la espiral de la obra): vale para pocos períodos, y pasada la deflación de 1932 (−10.8 %) se avisa.",
            "La credibilidad de la promesa se pone: por qué no se cree es lo que el modelo no explica.",
            "Sin balances: el efecto de la deflación en los deudores no está (m71).",
            "Sin política fiscal, que en el límite inferior rinde más (m95).",
        ],
        evolucion=("Combina m12 (límite inferior), m21 (Phillips) y m54 (expectativas), y es el problema "
         "opuesto al de m93. Prepara m95, el menú de respuestas en la trampa de liquidez."),
        fuentes=[Fuente(1052, "488", 489, "eleva el tipo de interés real dado un tipo de interés nominal cualquiera",
                        "la deflación esperada sube la tasa real"),
                 Fuente(1052, "486", 487, "una deflación imprevista enriquece a los acreedores y empobrece a los deudores",
                        "la teoría de la deflación y la deuda"),
                 Fuente(9910, "184", 208, "la menor producción provoca más deflación y la mayor deflación conlleva un tipo de",
                        "la espiral con la tasa en el piso"),
                 Fuente(9910, "185", 209, "El tipo de interés nominal, la inflación y el tipo de interés real, 1929-1933",
                        "los tipos reales de la Gran Depresión")],
        graficos=[FuenteGrafica("reproduce", Fuente(9910, "184", 208, "La espiral de deflación",
                                       "IS, Yn y la trayectoria que se aleja"),
                                "Gráfico 9.3",
                                ejes="producción en abscisas; tasa real en ordenadas",
                                como="El panel superior: la IS, la vertical de Yn, rn negativo y la trayectoria que sube por la "
                                     "IS (la flecha de la figura), período a período.")],
    ),
    escenarios=[
        Escenario("espiral_japonesa", "la misma demanda débil, con deflación de 1% de partida",
                  {"pi0": -1.0},
                  ("el tipo real empieza en 1 % en vez de 0 y la deflación final es 8.9 % en vez de 6.0 %: cuanto más abajo se "
                   "empieza, más lejos de π* y más rápida la espiral."),
                  cadena=["deflación de −1% esperada",
                          "tipo real de 1% con el nominal en cero",
                          "producción más lejos de la natural",
                          "más deflación (Phillips)",
                          "el real vuelve a subir"],
                  fuente=Fuente(9910, "184", 208, "la menor producción provoca más deflación y la mayor deflación conlleva un tipo de",
                                "la deflación y la baja producción se realimentan")),
        Escenario("forward_guidance", "prometer inflación futura: 2 puntos que se creen (m54)",
                  {"expectativas": 2.0},
                  ("la inflación esperada pasa a 2 %, el tipo real baja a −2 % y la producción sube a 99; al período "
                   "siguiente el piso ya no ata: el real llega a rn = −3 % y la producción, a 100."),
                  cadena=["promesa de 2 puntos",
                          "inflación esperada de 2%",
                          "tipo real de −2%",
                          "producción casi en la natural",
                          "el piso deja de atar: Y = Yn"],
                  fuente=Fuente(1052, "492", 493, "podría aumentar las expectativas sobre la inflación comprometiéndose a",
                                "una promesa de expansión futura sube la inflación esperada")),
        Escenario("paradoja_credibilidad", "con 1% de deflación, una promesa que casi no se cree (0.25)",
                  {"expectativas": 0.25, "pi0": -1.0},
                  ("la inflación esperada sigue negativa (−0.75 %) y la espiral solo se frena: la deflación final es 6.0 % en vez "
                   "de 8.9 %. Las autoridades que convencieron de que no usarían la inflación no logran que se les crea."),
                  cadena=["deflación de −1%",
                          "promesa creída: 0.25",
                          "inflación esperada −0.75%",
                          "tipo real todavía positivo",
                          "la espiral sigue, más lenta"],
                  fuente=Fuente(4349, "4", 4, "Real‐world monetary authorities spent years persuading people",
                                "las autoridades convencieron al público de que no usarían la inflación")),
    ],
    verificaciones=[
        Verificacion("la senda es la solución cerrada de la espiral", _v_espiral_cerrada),
        Verificacion("el caso de Blanchard: real en 0 > rn, y todo diverge", _v_blanchard),
        Verificacion("el choque de demanda gobierna la espiral", _v_choque_gobierna),
        Verificacion("la promesa que la corta: fórmula y bisección", _v_promesa_umbral),
        Verificacion("los tipos reales de 1929-1933 del cuadro 1", _v_tipo_real_gran_depresion),
    ],
    notas=("En el piso, la distancia de la inflación a piso − rn se multiplica por 1 + λ·sensib cada período: "
     "por debajo, la espiral sigue."),
)

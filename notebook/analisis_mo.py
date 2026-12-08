import marimo

__generated_with = "0.25.0"
app = marimo.App(width="medium", app_title="Análisis de una partida de Pong")

with app.setup:
    # Bibliotecas que puedes usar. No hace falta importar nada más.
    import json  # noqa: F401
    import math  # noqa: F401
    import tempfile  # noqa: F401
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    from pong import pong_engine as pe
    from pong.analisis import (
        Datos,
        apartado,
        cargar,
        figura_sin_datos,  # noqa: F401
        filas_vuelo,  # noqa: F401
        resumen,
    )
    from pong.registro import csv_desde_json  # noqa: F401

    # Constantes del motor
    R = pe.R  # radio de la bola (px)
    H = pe.H  # alto del campo (px)
    L = pe.L  # recorrido vertical del centro de la bola: H − 2R (px)
    X_IZQ = pe.X_L + pe.R  # plano del centro de la bola en el impacto, izquierda
    X_DER = pe.X_R - pe.R  # plano del centro de la bola en el impacto, derecha
    ALCANCE = pe.HALF_REACH  # semiancho de la franja de impacto: 46 px
    KAPPA = pe.KAPPA  # efecto: a = κ·c (px/tick²)
    LADOS = ("left", "right")
    CARPETA = Path(__file__).parent  # carpeta del notebook

    PARTIDA = CARPETA / "ejemplo.json"


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    # Análisis de una partida de Pong

    Este notebook analiza una partida a partir de su registro JSON.
    """)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Lectura y limpieza de datos (0,4 puntos)
    """)
    return


@app.function
def leer_registro(ruta: Path) -> tuple[dict, pd.DataFrame]:
    """L1. Lee un registro JSON de partida."""
    with Path(ruta).open(encoding="utf-8") as f:
        datos = json.load(f)

    meta = {
        "semilla": datos["seed"],
        "bots": datos["bots"],
        "sets": datos["sets"],
        "resultado": datos["result"],
        "abandono": datos.get("abandono"),
        "tiempo_excedido": datos.get("tiempo_excedido"),
    }

    columnas = ["intercambio", "start_tick", "end_tick", "hits", "outcome", "winner"]
    rallies = datos.get("rallies", [])
    if len(rallies) == 0:
        vacio = pd.DataFrame(columns=columnas)
        vacio["intercambio"] = vacio["intercambio"].astype("int64")
        vacio["start_tick"] = vacio["start_tick"].astype("int64")
        vacio["end_tick"] = vacio["end_tick"].astype("int64")
        vacio["hits"] = vacio["hits"].astype("int64")
        return meta, vacio

    intercambios = pd.DataFrame(rallies)
    intercambios.insert(0, "intercambio", range(1, len(intercambios) + 1))
    return meta, intercambios[columnas]


@app.function
def leer_ticks(ruta: Path) -> pd.DataFrame:
    """L2. Tabla de ticks de la partida (una fila por tick)."""
    ruta_path = Path(ruta)
    destino = Path(tempfile.gettempdir()) / f"{ruta_path.stem}.csv"
    csv_desde_json(ruta_path, destino)

    tipos = {
        "tick": "int64",
        "state": "category",
        "ball_x": "float64",
        "ball_y": "float64",
        "p_left": "float64",
        "p_right": "float64",
        "cmd_left": "category",
        "cmd_right": "category",
        "server": "category",
        "rally_hits": "int64",
    }
    return pd.read_csv(destino, dtype=tipos)


@app.function
def limpiar(ticks: pd.DataFrame, intercambios: pd.DataFrame) -> pd.DataFrame:
    """L3. Filas en juego, cada una con su intercambio."""
    juego = ticks[ticks["state"] == "playing"].copy()
    if juego.empty or intercambios.empty:
        vacio = ticks.iloc[0:0].copy()
        vacio["intercambio"] = pd.Series(dtype="int64")
        vacio["nulo"] = pd.Series(dtype="bool")
        return vacio

    # Asignamos el intercambio recorriendo la tabla corta de intercambios
    juego["intercambio"] = -1
    juego["nulo"] = False
    for fila in intercambios.itertuples():
        en_intervalo = (juego["tick"] >= fila.start_tick) & (
            juego["tick"] <= fila.end_tick
        )
        juego.loc[en_intervalo, "intercambio"] = fila.intercambio
        juego.loc[en_intervalo, "nulo"] = fila.outcome == "let"

    juego = juego[juego["intercambio"] != -1].reset_index(drop=True)
    return juego


@app.function
def vuelos(juego: pd.DataFrame) -> pd.DataFrame:
    """L4. Una fila por vuelo."""
    columnas = [
        "vuelo",
        "intercambio",
        "golpes",
        "tick_ini",
        "tick_fin",
        "n_ticks",
        "receptor",
        "final",
    ]
    if juego.empty:
        return pd.DataFrame(columns=columnas)

    agrupado = (
        juego.groupby(["intercambio", "rally_hits"], sort=False, as_index=False)
        .agg(
            tick_ini=("tick", "first"),
            tick_fin=("tick", "last"),
            n_ticks=("tick", "size"),
            x_ini=("ball_x", "first"),
            x_fin=("ball_x", "last"),
            nulo=("nulo", "first"),
        )
        .rename(columns={"rally_hits": "golpes"})
        .sort_values("tick_ini")
        .reset_index(drop=True)
    )

    centro_x = (X_IZQ + X_DER) / 2.0
    agrupado["receptor"] = np.where(
        agrupado["n_ticks"] > 1,
        np.where(agrupado["x_fin"] > agrupado["x_ini"], "right", "left"),
        np.where(agrupado["x_ini"] < centro_x, "right", "left"),
    )

    es_ultimo = agrupado["intercambio"] != agrupado["intercambio"].shift(-1)
    agrupado["final"] = np.where(
        ~es_ultimo,
        "golpe",
        np.where(agrupado["nulo"], "nulo", "fallo"),
    )
    agrupado.insert(0, "vuelo", range(len(agrupado)))
    return agrupado[columnas]


@app.cell
def _():
    d = cargar(PARTIDA, leer_registro, leer_ticks, limpiar, vuelos)
    resumen(d)
    return (d,)


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Análisis de la partida (1,6 puntos)
    """)
    return


@app.function
def v0_y_a(y: np.ndarray) -> tuple[float, float]:
    """Estima ``(v0, a)`` con las tres primeras observaciones de un vuelo."""
    if len(y) < 3:
        return math.nan, math.nan
    d1 = float(y[1] - y[0])
    d2 = float(y[2] - y[1])
    a = d2 - d1
    v0 = d1 - a
    return v0, a


@app.function
def ticks_validos(y0: float, v0: float, a: float, n_obs: int) -> np.ndarray:
    """Máscara booleana de longitud ``n_obs``: ``True`` en los ``n ≥ 1`` válidos."""
    valido = np.zeros(max(n_obs, 0), dtype=bool)
    if n_obs <= 1 or y0 < R or y0 > H - R:
        return valido

    for m in range(1, n_obs):
        ym = y0 + m * v0 + a * m * (m + 1) / 2.0
        if ym < R or ym > H - R:
            break
        valido[m] = True
    return valido


@app.function
def residuos_p1(d: Datos) -> pd.DataFrame:
    """Residuos de P1 en los ticks válidos de los vuelos con 3 o más ticks."""
    columnas = ["vuelo", "n", "dy", "modelo", "residuo", "rebote_inicial"]
    tablas = []
    ball_y = d.juego["ball_y"].to_numpy()

    for v in d.vuelos.itertuples():
        if v.n_ticks < 3:
            continue
        y = ball_y[filas_vuelo(d, v)]
        v0, a = v0_y_a(y)
        val = ticks_validos(float(y[0]), v0, a, len(y))
        ns = np.where(val)[0]
        if len(ns) == 0:
            continue
        dy = y[ns] - y[ns - 1]
        modelo = v0 + ns * a
        residuo = dy - modelo
        rebote_ini = bool(np.max(np.abs(residuo)) > 1e-6)
        tablas.append(
            pd.DataFrame(
                {
                    "vuelo": v.vuelo,
                    "n": ns,
                    "dy": dy,
                    "modelo": modelo,
                    "residuo": residuo,
                    "rebote_inicial": rebote_ini,
                }
            )
        )

    if not tablas:
        return pd.DataFrame(columns=columnas)
    return pd.concat(tablas, ignore_index=True)[columnas]


@app.function
def figura_p1(d: Datos) -> plt.Figure:
    """Figura P1 (dos paneles; ver el enunciado de P1)."""
    res = residuos_p1(d)
    p2 = comprobar_p2(d)
    if res.empty or p2.empty:
        return figura_sin_datos("P1. Movimiento entre golpes")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    cand = p2[(p2["rebotes"] > 0) & (~p2["rebote_inicial"])]
    if cand.empty:
        cand = p2[p2["rebotes"] > 0]
    if not cand.empty:
        con_efecto = cand[cand["a"].abs() > 1e-4]
        tabla = con_efecto if not con_efecto.empty else cand
        elegido = tabla.sort_values("n_ticks", ascending=False).iloc[0]
        v_row = d.vuelos[d.vuelos["vuelo"] == elegido["vuelo"]].iloc[0]
        y = d.juego["ball_y"].to_numpy()[filas_vuelo(d, v_row)]
        Y, v0, a = desplegar(y)
        ns = np.arange(1, len(y))
        ax1.plot(ns, np.diff(y), ".", label=r"$\Delta y_n$ medida", markersize=4)
        ax1.plot(ns, v0 + ns * a, "-", label=r"Modelo $v_{y,0} + n a_{y,0}$")
        k = np.floor((Y - R) / L)
        rebotes_n = np.where(np.diff(k) != 0)[0] + 1
        for i, rn in enumerate(rebotes_n):
            ax1.axvline(
                rn,
                color="gray",
                linestyle="--",
                label="Rebote" if i == 0 else None,
            )
        ax1.set_title(f"Vuelo {int(elegido['vuelo'])} (a = {a:.4f} px/tick²)")
        ax1.set_xlabel("n (ticks desde el golpe)")
        ax1.set_ylabel(r"$\Delta y_n$ (px/tick)")
        ax1.legend()
    else:
        ax1.set_title("Sin vuelos con rebotes")

    sin_reb = res[~res["rebote_inicial"]]
    if not sin_reb.empty:
        err = np.maximum(np.abs(sin_reb["residuo"].to_numpy()), 1e-16)
        ax2.scatter(sin_reb["n"], err, s=6, alpha=0.4)
        ax2.set_yscale("log")
        ax2.set_title("Residuos en ticks válidos (sin rebote inicial)")
        ax2.set_xlabel("n (ticks desde el golpe)")
        ax2.set_ylabel(r"$|\Delta y_n - (v_{y,0} + n a_{y,0})|$ (px/tick)")
    else:
        ax2.set_title("Sin ticks válidos")

    fig.suptitle("P1. Movimiento entre golpes")
    fig.tight_layout()
    return fig


@app.cell
def _(d):
    apartado("Figura P1", figura_p1, d)
    return


@app.function
def plegar(Y: np.ndarray) -> np.ndarray:
    """La onda triangular F de periodo 2L, aplicada elemento a elemento."""
    Y_arr = np.asarray(Y, dtype=float)
    m = (Y_arr - R) % (2.0 * L)
    return np.where(m <= L, R + m, R + 2.0 * L - m)


@app.function
def desplegar(y: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Ordenada desplegada ``Y`` de un vuelo y su ``(v0, a)``."""
    y_arr = np.asarray(y, dtype=float)
    n_obs = len(y_arr)
    if n_obs < 3:
        return np.full(n_obs, np.nan), math.nan, math.nan

    def reflejar(val: float) -> float:
        return 2.0 * R - val if val < H / 2.0 else 2.0 * (H - R) - val

    y0, y1, y2 = float(y_arr[0]), float(y_arr[1]), float(y_arr[2])
    candidatos = [
        np.array([y0, y1, y2]),
        np.array([y0, y1, reflejar(y2)]),
        np.array([y0, reflejar(y1), reflejar(y2)]),
    ]
    n = np.arange(n_obs, dtype=float)

    for tres in candidatos:
        v0, a = v0_y_a(tres)
        Y = y0 + n * v0 + a * n * (n + 1.0) / 2.0
        if np.max(np.abs(plegar(Y) - y_arr)) < 1e-6:
            return Y, v0, a

    return np.full(n_obs, np.nan), math.nan, math.nan


@app.function
def ajuste_mc(Y: np.ndarray) -> tuple[float, float, float]:
    """``(y0, v0, a)`` por mínimos cuadrados con el modelo de P1."""
    Y_arr = np.asarray(Y, dtype=float)
    n = np.arange(len(Y_arr), dtype=float)
    A = np.column_stack([np.ones(len(n)), n, n * (n + 1.0) / 2.0])
    coef = np.linalg.lstsq(A, Y_arr, rcond=None)[0]
    return float(coef[0]), float(coef[1]), float(coef[2])


@app.function
def comprobar_p2(d: Datos) -> pd.DataFrame:
    """Una fila por vuelo con 3 o más ticks que se puede desplegar."""
    columnas = [
        "vuelo",
        "n_ticks",
        "error_plegado",
        "v0",
        "a",
        "y0_mc",
        "v0_mc",
        "a_mc",
        "rebotes",
        "rebote_inicial",
    ]
    registros = []
    ball_y = d.juego["ball_y"].to_numpy()

    for v in d.vuelos.itertuples():
        if v.n_ticks < 3:
            continue
        y = ball_y[filas_vuelo(d, v)]
        Y, v0, a = desplegar(y)
        if math.isnan(v0):
            continue
        y0_mc, v0_mc, a_mc = ajuste_mc(Y)
        k = np.floor((Y - R) / L)
        rebotes = int(np.sum(np.diff(k) != 0))
        rebote_ini = not bool(np.allclose(Y[:3], y[:3], atol=1e-6))
        registros.append(
            {
                "vuelo": int(v.vuelo),
                "n_ticks": int(v.n_ticks),
                "error_plegado": float(np.max(np.abs(plegar(Y) - y))),
                "v0": v0,
                "a": a,
                "y0_mc": y0_mc,
                "v0_mc": v0_mc,
                "a_mc": a_mc,
                "rebotes": rebotes,
                "rebote_inicial": rebote_ini,
            }
        )

    if not registros:
        return pd.DataFrame(columns=columnas)
    return pd.DataFrame(registros)[columnas]


@app.function
def figura_p2(d: Datos) -> plt.Figure:
    """Figura P2 (ver el enunciado de P2)."""
    p2 = comprobar_p2(d)
    if p2.empty:
        return figura_sin_datos("P2. Plegado")

    cand = p2[(p2["rebotes"] >= 2) & (~p2["rebote_inicial"])]
    if cand.empty:
        cand = p2[p2["rebotes"] >= 1]
    if cand.empty:
        return figura_sin_datos("P2. Plegado (sin rebotes)")

    elegido = cand.sort_values("n_ticks", ascending=False).iloc[0]
    v_row = d.vuelos[d.vuelos["vuelo"] == elegido["vuelo"]].iloc[0]
    idx = filas_vuelo(d, v_row)
    ticks = d.juego["tick"].to_numpy()[idx]
    y = d.juego["ball_y"].to_numpy()[idx]
    Y, _, _ = desplegar(y)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(ticks, Y, label="Desplegada Y")
    ax.plot(ticks, y, label="Plegada y = F(Y)")

    k_min = int(math.floor((float(np.min(Y)) - R) / L))
    k_max = int(math.ceil((float(np.max(Y)) - R) / L))
    for k in range(k_min, k_max + 1):
        frontera = R + k * L
        estilo = "-" if k in (0, 1) else ":"
        color = "black" if k in (0, 1) else "gray"
        ax.axhline(frontera, color=color, linestyle=estilo, linewidth=1.0)

    ax.set_title(
        f"P2. Plegado — Vuelo {int(elegido['vuelo'])} ({int(elegido['rebotes'])} rebotes)"
    )
    ax.set_xlabel("Tick")
    ax.set_ylabel("Ordenada (px)")
    ax.legend()
    fig.tight_layout()
    return fig


@app.cell
def _(d):
    apartado("Figura P2", figura_p2, d)
    return


@app.function
def cruce(x0: float, vx: float, X: float) -> tuple[int, float]:
    """``(n*, τ)``: primer tick con cruce del plano ``X`` y fracción del tick."""
    n_star = int(math.floor((X - x0) / vx)) + 1
    x_prev = x0 + (n_star - 1) * vx
    tau = (X - x_prev) / vx
    return n_star, float(tau)


@app.function
def ordenada_impacto(y0: float, v0: float, a: float, n: int, tau: float) -> float:
    """``y*`` del cruce en el tick ``n`` con fracción ``tau`` (modelo de P1)."""
    y_prev = y0 + (n - 1) * v0 + a * (n - 1) * n / 2.0
    y_curr = y0 + n * v0 + a * n * (n + 1) / 2.0
    return float(plegar(y_prev + tau * (y_curr - y_prev)))


@app.function
def comprobar_p3(d: Datos) -> pd.DataFrame:
    """Predicción del cruce de cada vuelo que termina en golpe o fallo."""
    columnas = [
        "vuelo",
        "receptor",
        "final",
        "tick_cruce",
        "y_pred",
        "y_reg",
        "p",
        "golpe_pred",
        "s",
    ]
    if d.vuelos.empty:
        return pd.DataFrame(columns=columnas)

    ball_x = d.juego["ball_x"].to_numpy()
    ball_y = d.juego["ball_y"].to_numpy()
    ticks_idx = d.ticks.set_index("tick")
    vuelos_por_id = d.vuelos.set_index("vuelo")
    registros = []

    for v in d.vuelos.itertuples():
        if v.final not in ("golpe", "fallo") or v.n_ticks < 3:
            continue
        idx = filas_vuelo(d, v)
        x = ball_x[idx]
        y = ball_y[idx]
        _, v0, a = desplegar(y)
        if math.isnan(v0):
            continue
        vx = float(x[1] - x[0])
        if vx == 0.0:
            continue
        X = X_DER if v.receptor == "right" else X_IZQ
        n_star, tau = cruce(float(x[0]), vx, X)
        tick_cruce = int(v.tick_ini) + n_star
        y_pred = ordenada_impacto(float(y[0]), v0, a, n_star, tau)

        if v.final == "golpe" and (v.vuelo + 1) in vuelos_por_id.index:
            v_sig = vuelos_por_id.loc[v.vuelo + 1]
            y_reg = float(ball_y[filas_vuelo(d, v_sig)][0])
        else:
            y_reg = math.nan

        if tick_cruce in ticks_idx.index:
            col_p = "p_right" if v.receptor == "right" else "p_left"
            p_val = float(ticks_idx.loc[tick_cruce, col_p])
        else:
            p_val = math.nan

        golpe_pred = False if math.isnan(p_val) else abs(y_pred - p_val) <= ALCANCE
        registros.append(
            {
                "vuelo": int(v.vuelo),
                "receptor": v.receptor,
                "final": v.final,
                "tick_cruce": tick_cruce,
                "y_pred": y_pred,
                "y_reg": y_reg,
                "p": p_val,
                "golpe_pred": golpe_pred,
                "s": math.hypot(vx, v0),
            }
        )

    if not registros:
        return pd.DataFrame(columns=columnas)
    return pd.DataFrame(registros)[columnas]


@app.function
def figura_p3(d: Datos) -> plt.Figure:
    """Figura P3 (ver el enunciado de P3)."""
    p3 = comprobar_p3(d)
    golpes_df = p3[p3["final"] == "golpe"].dropna(subset=["y_reg"])
    if golpes_df.empty:
        return figura_sin_datos("P3. Cruce con la raqueta")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.scatter(golpes_df["y_reg"], golpes_df["y_pred"], s=10, alpha=0.6)
    ax1.plot([R, H - R], [R, H - R], "r--", label=r"$y^* = y$")
    ax1.set_title("Ordenada predicha frente a registrada")
    ax1.set_xlabel("y registrada (px)")
    ax1.set_ylabel(r"$y^*$ predicha (px)")
    ax1.legend()

    err = golpes_df["y_pred"] - golpes_df["y_reg"]
    ax2.hist(err, bins=30, edgecolor="black", alpha=0.75)
    ax2.set_title("Error de predicción en golpes")
    ax2.set_xlabel(r"$y^*$ predicha − registrada (px)")
    ax2.set_ylabel("Frecuencia")

    fallos_df = p3[p3["final"] == "fallo"]
    n_fallos = len(fallos_df)
    n_ok = int((~fallos_df["golpe_pred"]).sum()) if n_fallos > 0 else 0
    ax2.text(
        0.95,
        0.92,
        f"Fallos con |y* − p| > {int(ALCANCE)}: {n_ok}/{n_fallos}",
        transform=ax2.transAxes,
        ha="right",
        va="top",
    )

    fig.suptitle("P3. Cruce con la raqueta")
    fig.tight_layout()
    return fig


@app.cell
def _(d):
    apartado("Figura P3", figura_p3, d)
    return


@app.function
def velocidades(d: Datos) -> pd.DataFrame:
    """``vx``, ``vy`` y ``ay`` plegadas en cada tick de los vuelos desplegables."""
    columnas = ["tick", "vuelo", "n", "vx", "vy", "ay"]
    if d.vuelos.empty:
        return pd.DataFrame(columns=columnas)

    ticks_arr = d.juego["tick"].to_numpy()
    ball_x = d.juego["ball_x"].to_numpy()
    ball_y = d.juego["ball_y"].to_numpy()
    partes = []

    for v in d.vuelos.itertuples():
        if v.n_ticks < 3:
            continue
        idx = filas_vuelo(d, v)
        y = ball_y[idx]
        Y, v0, a = desplegar(y)
        if math.isnan(v0):
            continue
        n = np.arange(len(y))
        vx = float(ball_x[idx][1] - ball_x[idx][0])
        k = np.floor((Y - R) / L).astype(int) % 2
        signo = np.where(k == 0, 1.0, -1.0)
        partes.append(
            pd.DataFrame(
                {
                    "tick": ticks_arr[idx],
                    "vuelo": v.vuelo,
                    "n": n,
                    "vx": vx,
                    "vy": signo * (v0 + n * a),
                    "ay": signo * a,
                }
            )
        )

    if not partes:
        return pd.DataFrame(columns=columnas)
    return pd.concat(partes, ignore_index=True)[columnas]


@app.function
def estimar_ultimas(y: np.ndarray) -> tuple[float, float]:
    """``(vy, ay)`` plegadas en la última observación, con las últimas (≤ 3)."""
    y_arr = np.asarray(y, dtype=float)
    if len(y_arr) < 2:
        return math.nan, math.nan
    if len(y_arr) == 2:
        return float(y_arr[1] - y_arr[0]), 0.0

    def reflejar(val: float) -> float:
        return 2.0 * R - val if val < H / 2.0 else 2.0 * (H - R) - val

    y0, y1, y2 = float(y_arr[-3]), float(y_arr[-2]), float(y_arr[-1])
    candidatos = [
        (y0, y1, y2),
        (y0, y1, reflejar(y2)),
        (y0, reflejar(y1), reflejar(y2)),
    ]
    for c0, c1, c2 in candidatos:
        d1 = c1 - c0
        d2 = c2 - c1
        a = d2 - d1
        if (
            abs(a) < 1e-9
            or abs(a - KAPPA) < 1e-9
            or abs(a + KAPPA) < 1e-9
        ):
            k = int(math.floor((c2 - R) / L)) % 2
            signo = -1.0 if k == 1 else 1.0
            return signo * d2, signo * a

    return math.nan, math.nan


@app.function
def error_estimacion(d: Datos) -> pd.DataFrame:
    """Error de ``estimar_ultimas`` frente a ``d.verdad`` en cada tick."""
    columnas = ["tick", "n", "error_vy", "error_ay"]
    if d.vuelos.empty or d.verdad.empty:
        return pd.DataFrame(columns=columnas)

    ticks_arr = d.juego["tick"].to_numpy()
    ball_y = d.juego["ball_y"].to_numpy()
    v_vy = d.verdad["ball_vy"].to_numpy()
    v_ay = d.verdad["ball_ay"].to_numpy()
    registros = []

    for v in d.vuelos.itertuples():
        if v.n_ticks < 2:
            continue
        idx = filas_vuelo(d, v)
        y = ball_y[idx]
        t_vuelo = ticks_arr[idx]
        for n in range(1, len(y)):
            vy_est, ay_est = estimar_ultimas(y[: n + 1])
            t = int(t_vuelo[n])
            err_vy = abs(vy_est - float(v_vy[t])) if not math.isnan(vy_est) else math.nan
            err_ay = abs(ay_est - float(v_ay[t])) if not math.isnan(ay_est) else math.nan
            registros.append((t, n, err_vy, err_ay))

    if not registros:
        return pd.DataFrame(columns=columnas)
    return pd.DataFrame(registros, columns=columnas)


@app.function
def figura_p4(d: Datos) -> plt.Figure:
    """Figura P4 (ver el enunciado de P4)."""
    err = error_estimacion(d)
    err = err[(err["n"] >= 1) & (err["n"] <= 30)]
    if err.empty:
        return figura_sin_datos("P4. Error de estimación")

    max_err = err.groupby("n", as_index=False).agg(
        error_vy=("error_vy", "max"),
        error_ay=("error_ay", "max"),
    )
    evy = np.maximum(max_err["error_vy"].to_numpy(), 1e-16)
    eay = np.maximum(max_err["error_ay"].to_numpy(), 1e-16)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(max_err["n"], evy, "o-", label=r"Máx. error $|v_{y,n}|$")
    ax.plot(max_err["n"], eay, "s-", label=r"Máx. error $|a_{y,n}|$")
    ax.set_yscale("log")
    ax.set_title("P4. Error máximo de estimación frente a la verdad del motor")
    ax.set_xlabel("n (ticks desde el golpe)")
    ax.set_ylabel("Error absoluto máximo (px/tick, px/tick²)")
    ax.legend()
    fig.tight_layout()
    return fig


@app.cell
def _(d):
    apartado("Figura P4", figura_p4, d)
    return


@app.cell(hide_code=True)
def _():
    mo.md(r"""
    ## Análisis estadístico (base: S1, S2, S5 y S7)
    """)
    return


@app.function
def intervalo_wilson(
    k: np.ndarray, n: np.ndarray, z: float = 1.96
) -> tuple[np.ndarray, np.ndarray]:
    """Intervalo de Wilson: ``(inferior, superior)`` para ``k`` éxitos en ``n``."""
    es_escalar = np.ndim(k) == 0 and np.ndim(n) == 0
    k_arr = np.asarray(k, dtype=float)
    n_arr = np.asarray(n, dtype=float)

    n_seguro = np.where(n_arr > 0, n_arr, 1.0)
    p = k_arr / n_seguro
    z2 = z * z
    denom = 1.0 + z2 / n_seguro
    centro = (p + z2 / (2.0 * n_seguro)) / denom
    margen = (z / denom) * np.sqrt(
        p * (1.0 - p) / n_seguro + z2 / (4.0 * n_seguro * n_seguro)
    )

    inf = np.clip(centro - margen, 0.0, 1.0)
    sup = np.clip(centro + margen, 0.0, 1.0)
    inf = np.minimum(inf, p)
    sup = np.maximum(sup, p)

    inf = np.where(n_arr > 0, inf, np.nan)
    sup = np.where(n_arr > 0, sup, np.nan)

    if es_escalar:
        return float(inf), float(sup)
    return inf, sup


@app.function
def golpes(d: Datos) -> pd.DataFrame:
    """Una fila por golpe entre dos vuelos desplegables del mismo intercambio."""
    columnas = ["tick", "golpeador", "u", "c", "s_antes", "s_despues"]
    if d.vuelos.empty:
        return pd.DataFrame(columns=columnas)

    ball_x = d.juego["ball_x"].to_numpy()
    ball_y = d.juego["ball_y"].to_numpy()
    p_left = d.juego["p_left"].to_numpy()
    p_right = d.juego["p_right"].to_numpy()
    ticks_idx = d.ticks.set_index("tick")
    mapa_cmd = {"UP": -1, "STAY": 0, "DOWN": 1}

    vel_vuelo = {}
    for v in d.vuelos.itertuples():
        if v.n_ticks < 3:
            continue
        idx = filas_vuelo(d, v)
        _, v0, _ = desplegar(ball_y[idx])
        if math.isnan(v0):
            continue
        vx = float(ball_x[idx][1] - ball_x[idx][0])
        vel_vuelo[int(v.vuelo)] = math.hypot(vx, v0)

    vuelos_lista = list(d.vuelos.itertuples())
    registros = []
    for i in range(len(vuelos_lista) - 1):
        v_ant = vuelos_lista[i]
        v_sig = vuelos_lista[i + 1]
        if v_ant.intercambio != v_sig.intercambio:
            continue
        if v_ant.vuelo not in vel_vuelo or v_sig.vuelo not in vel_vuelo:
            continue
        primera = filas_vuelo(d, v_sig)[0]
        golpeador = v_ant.receptor
        y_star = float(ball_y[primera])
        p_val = float(p_right[primera] if golpeador == "right" else p_left[primera])
        u = (y_star - p_val) / ALCANCE

        tick_nuevo = int(v_sig.tick_ini)
        col_cmd = "cmd_right" if golpeador == "right" else "cmd_left"
        cmd_str = str(ticks_idx.loc[tick_nuevo - 1, col_cmd])
        c_val = mapa_cmd.get(cmd_str, 0)

        registros.append(
            {
                "tick": tick_nuevo,
                "golpeador": golpeador,
                "u": u,
                "c": c_val,
                "s_antes": vel_vuelo[int(v_ant.vuelo)],
                "s_despues": vel_vuelo[int(v_sig.vuelo)],
            }
        )

    if not registros:
        return pd.DataFrame(columns=columnas)
    return pd.DataFrame(registros)[columnas]


@app.function
def figura_s1(d: Datos) -> plt.Figure:
    """S1 (base). Golpes por intercambio según quién ganó el punto."""
    puntos = d.intercambios[d.intercambios["outcome"] == "point"]
    if puntos.empty:
        return figura_sin_datos("S1. Golpes por intercambio")

    datos_cajas = []
    etiquetas = []
    for lado in LADOS:
        sub = puntos[puntos["winner"] == lado]["hits"].to_numpy()
        if len(sub) > 0:
            datos_cajas.append(sub)
            etiquetas.append(f"{d.nombre(lado)} ({len(sub)} pts)")

    if not datos_cajas:
        return figura_sin_datos("S1. Golpes por intercambio")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot(datos_cajas, tick_labels=etiquetas)
    ax.set_title("S1. Golpes por intercambio según ganador del punto")
    ax.set_xlabel("Bot ganador")
    ax.set_ylabel("Golpes por intercambio")
    fig.tight_layout()
    return fig


@app.cell
def _(d):
    apartado("Figura S1", figura_s1, d)
    return


@app.function
def figura_s2(d: Datos) -> plt.Figure:
    """S2 (base). Punto de impacto u de cada bot."""
    g = golpes(d)
    if g.empty:
        return figura_sin_datos("S2. Punto de impacto")

    bins = np.linspace(-1.0, 1.0, 21)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)

    for i, lado in enumerate(LADOS):
        ax = axes[i]
        u_vals = g[g["golpeador"] == lado]["u"].to_numpy()
        if len(u_vals) > 0:
            ax.hist(u_vals, bins=bins, edgecolor="black", alpha=0.75)
            ax.set_title(
                f"{d.nombre(lado)} (media={np.mean(u_vals):.3f}, dt={np.std(u_vals):.3f})"
            )
        else:
            ax.set_title(f"{d.nombre(lado)} (sin golpes)")
        ax.set_xlabel("Punto de impacto u (adimensional)")
        ax.set_xlim(-1.0, 1.0)

    axes[0].set_ylabel("Frecuencia (golpes)")
    fig.suptitle("S2. Distribución del punto de impacto u")
    fig.tight_layout()
    return fig


@app.cell
def _(d):
    apartado("Figura S2", figura_s2, d)
    return


@app.function
def figura_s3(d: Datos) -> plt.Figure:
    """S3 (ampliación). Ley de aceleración por regresión lineal."""
    raise NotImplementedError("Por hacer")


@app.cell
def _(d):
    apartado("Figura S3", figura_s3, d)
    return


@app.function
def figura_s4(d: Datos) -> plt.Figure:
    """S4 (ampliación). Ordenada de llegada y* de golpes y fallos, por bot."""
    raise NotImplementedError("Por hacer")


@app.cell
def _(d):
    apartado("Figura S4", figura_s4, d)
    return


@app.function
def tasa_fallos(d: Datos, clases: int = 6) -> pd.DataFrame:
    """Proporción de fallos según la velocidad de intercambio (para S5)."""
    columnas = ["clase", "centro", "n", "fallos", "p", "inferior", "superior"]
    p3 = comprobar_p3(d)
    if p3.empty:
        return pd.DataFrame(columns=columnas)

    df = p3.copy()
    df["clase"] = pd.cut(df["s"], bins=clases)
    agrup = df.groupby("clase", observed=True, as_index=False).agg(
        n=("final", "size"),
        fallos=("final", lambda s: int((s == "fallo").sum())),
    )
    agrup = agrup[agrup["n"] > 0].reset_index(drop=True)
    if agrup.empty:
        return pd.DataFrame(columns=columnas)

    agrup["centro"] = agrup["clase"].apply(lambda iv: float(iv.mid))
    agrup["p"] = agrup["fallos"] / agrup["n"]
    inf, sup = intervalo_wilson(agrup["fallos"].to_numpy(), agrup["n"].to_numpy())
    agrup["inferior"] = inf
    agrup["superior"] = sup
    return agrup[columnas]


@app.function
def figura_s5(d: Datos) -> plt.Figure:
    """S5 (base). Proporción de fallos según la velocidad (barras con IC)."""
    tf = tasa_fallos(d)
    if tf.empty:
        return figura_sin_datos("S5. Fallos según la velocidad")

    x = np.arange(len(tf))
    p = tf["p"].to_numpy()
    yerr = np.vstack([p - tf["inferior"].to_numpy(), tf["superior"].to_numpy() - p])

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x, p, yerr=yerr, capsize=5, edgecolor="black", alpha=0.75)
    for i in range(len(tf)):
        sup_i = float(tf["superior"].iloc[i])
        ni = int(tf["n"].iloc[i])
        ax.text(i, min(sup_i + 0.03, 1.02), f"n={ni}", ha="center", va="bottom")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{c:.1f}" for c in tf["centro"]])
    ax.set_ylim(0.0, 1.1)
    ax.set_title("S5. Proporción de fallos según la velocidad de intercambio")
    ax.set_xlabel("Velocidad de intercambio s (px/tick, centro de clase)")
    ax.set_ylabel("Proporción de fallos (IC 95 %)")
    fig.tight_layout()
    return fig


@app.cell
def _(d):
    apartado("Figura S5", figura_s5, d)
    return


@app.function
def ventaja_saque(d: Datos) -> pd.DataFrame:
    """Proporción de puntos que gana el que saca (para S6)."""
    raise NotImplementedError("Por hacer")


@app.function
def figura_s6(d: Datos) -> plt.Figure:
    """S6 (ampliación). Ventaja del saque: barras con IC y referencia en 0,5."""
    raise NotImplementedError("Por hacer")


@app.cell
def _(d):
    apartado("Figura S6", figura_s6, d)
    return


@app.function
def recorrido(d: Datos) -> pd.DataFrame:
    """Distancia que recorre cada raqueta en cada vuelo (para S7)."""
    columnas = ["vuelo", "bot", "distancia"]
    if d.vuelos.empty:
        return pd.DataFrame(columns=columnas)

    p_cols = {
        "left": d.juego["p_left"].to_numpy(),
        "right": d.juego["p_right"].to_numpy(),
    }
    registros = []

    for lado in LADOS:
        nombre = d.nombre(lado)
        p_arr = p_cols[lado]
        for v in d.vuelos.itertuples():
            p_vuelo = p_arr[filas_vuelo(d, v)]
            dist = float(np.sum(np.abs(np.diff(p_vuelo)))) if len(p_vuelo) > 1 else 0.0
            registros.append({"vuelo": int(v.vuelo), "bot": nombre, "distancia": dist})

    return pd.DataFrame(registros)[columnas]


@app.function
def figura_s7(d: Datos) -> plt.Figure:
    """S7 (base). Comportamiento de cada bot."""
    if d.juego.empty:
        return figura_sin_datos("S7. Comportamiento de cada bot")

    cmds = ["UP", "STAY", "DOWN"]
    freq_izq = d.juego["cmd_left"].value_counts(normalize=True).reindex(cmds, fill_value=0.0)
    freq_der = d.juego["cmd_right"].value_counts(normalize=True).reindex(cmds, fill_value=0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(cmds))
    ancho = 0.35
    ax1.bar(x - ancho / 2, freq_izq.to_numpy(), ancho, label=d.nombre("left"), edgecolor="black")
    ax1.bar(x + ancho / 2, freq_der.to_numpy(), ancho, label=d.nombre("right"), edgecolor="black")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cmds)
    ax1.set_title("Frecuencia relativa de comandos")
    ax1.set_xlabel("Comando")
    ax1.set_ylabel("Frecuencia relativa")
    ax1.legend()

    rec = recorrido(d)
    d_izq = rec[rec["bot"] == d.nombre("left")]["distancia"].to_numpy()
    d_der = rec[rec["bot"] == d.nombre("right")]["distancia"].to_numpy()
    ax2.violinplot([d_izq, d_der], showmedians=True)
    ax2.set_xticks([1, 2])
    ax2.set_xticklabels([d.nombre("left"), d.nombre("right")])
    ax2.set_title("Distancia recorrida por vuelo")
    ax2.set_xlabel("Bot")
    ax2.set_ylabel("Distancia (px)")

    fig.suptitle("S7. Comportamiento de cada bot")
    fig.tight_layout()
    return fig


@app.cell
def _(d):
    apartado("Figura S7", figura_s7, d)
    return


@app.function
def marcador(d: Datos) -> pd.DataFrame:
    """Evolución del marcador (para S8): una fila por punto."""
    raise NotImplementedError("Por hacer")


@app.function
def figura_s8(d: Datos) -> plt.Figure:
    """S8 (ampliación). Diferencia de puntos frente al tick."""
    raise NotImplementedError("Por hacer")


@app.cell
def _(d):
    apartado("Figura S8", figura_s8, d)
    return


if __name__ == "__main__":
    app.run()

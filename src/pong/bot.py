"""Bot para la práctica de Pong: predicción física y selección de golpes.
Emplea exclusivamente funciones, estructuras nativas, matemáticas y clases.
No accede al motor ni a datos privados de los rivales.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

COMANDOS_ORDEN: dict[str, int] = {"UP": -1, "STAY": 0, "DOWN": 1}
OBJETIVOS_U: tuple[float, ...] = (
    -0.95,
    -0.8,
    -0.65,
    -0.5,
    -0.3,
    -0.15,
    0.15,
    0.3,
    0.5,
    0.65,
    0.8,
    0.95,
)


@dataclass
class Cinematica:
    """Almacena el estado físico estimado de la bola durante un intercambio."""

    vx: float = 0.0
    vy: float = 0.0
    ay: float = 0.0
    rapidez: float = 6.0
    valida: bool = False


def limitar(valor: float, minimo: float, maximo: float) -> float:
    """Restringe un valor al intervalo cerrado [minimo, maximo]."""
    return max(minimo, min(maximo, valor))


def plegar_ordenada(y: float, radio: float, altura: float) -> float:
    """Calcula la coordenada y real aplicando la onda triangular de rebotes."""
    recorrido = altura - 2.0 * radio
    resto = (y - radio) % (2.0 * recorrido)
    if resto <= recorrido:
        return radio + resto
    return radio + 2.0 * recorrido - resto


def predecir_impacto(
    x: float,
    y: float,
    cin: Cinematica,
    plano_x: float,
    radio: float,
    altura: float,
) -> tuple[float, int]:
    """Predice la ordenada de cruce y los ticks restantes hasta plano_x."""
    if cin.vx >= 0.0:
        return altura / 2.0, 1000

    pasos = max(1, math.floor(max(0.0, x - plano_x) / -cin.vx) + 1)
    previos = pasos - 1
    x_previo = x + previos * cin.vx
    fraccion = (x_previo - plano_x) / -cin.vx
    y_previa = y + previos * cin.vy + cin.ay * previos * pasos / 2.0
    y_cruce = y_previa + fraccion * (cin.vy + pasos * cin.ay)
    return plegar_ordenada(y_cruce, radio, altura), pasos


def ajustar_a_rejilla(
    actual: float,
    deseada: float,
    ticks: int,
    campo: dict[str, Any],
) -> float:
    """Ajusta una posición objetivo a los pasos discretos alcanzables."""
    paso = float(campo["paddle_speed"])
    alto = float(campo["height"])
    mitad = float(campo["paddle_height"]) / 2.0
    movimientos = round((deseada - actual) / paso)
    movimientos = int(limitar(movimientos, -ticks, ticks))
    return limitar(actual + paso * movimientos, mitad, alto - mitad)


class Bot:
    """Bot autónomo que estima la trayectoria de la bola y optimiza el retorno."""

    def __init__(self, seed: int) -> None:
        """Inicializa el estado interno del bot con la semilla de la partida."""
        self.seed: int = seed
        self.cin: Cinematica = Cinematica()
        self.previo: dict[str, Any] | None = None
        self.ultimo_comando: str = "STAY"
        self.depuracion: dict[str, Any] = {}

    def _actualizar_cinematica(self, estado: dict[str, Any]) -> None:
        """Actualiza la velocidad y aceleración estimadas a partir del estado."""
        if estado["state"] != "playing":
            self.cin.rapidez = float(estado["field"]["initial_speed"])
            self.cin.valida = False
        elif self.previo is not None and self.previo["state"] == "playing":
            if estado["rally_hits"] > self.previo["rally_hits"]:
                self._procesar_golpe(estado, self.previo)
            elif not self.cin.valida:
                self._estimar_saque(estado, self.previo)
            else:
                self._avanzar_vuelo(estado, self.previo)
        self.previo = estado

    def _procesar_golpe(self, estado: dict[str, Any], previo: dict[str, Any]) -> None:
        """Reconstruye el vector velocidad y el efecto tras un golpeo."""
        campo = estado["field"]
        propio = float(estado["ball_x"]) < float(campo["width"]) / 2.0
        clave = "my_paddle_y" if propio else "opp_paddle_y"
        centro = float(estado[clave])
        alcance = float(campo["paddle_height"]) / 2.0 + float(campo["ball_radius"])

        u = limitar((float(estado["ball_y"]) - centro) / alcance, -1.0, 1.0)
        pendiente = max(float(campo["slope_min"]), float(campo["slope_max"]) * abs(u))
        if u < 0.0:
            pendiente = -pendiente

        factor = float(campo["speedup"]) * (1.0 + float(campo["edge_speedup"]) * abs(u))
        self.cin.rapidez *= factor
        norma = math.hypot(1.0, pendiente)
        vx_abs = self.cin.rapidez / norma
        self.cin.vx = vx_abs if propio else -vx_abs
        self.cin.vy = (self.cin.rapidez * pendiente) / norma

        if propio:
            orden = COMANDOS_ORDEN[self.ultimo_comando]
        else:
            delta = centro - float(previo[clave])
            orden = 1 if delta > 0.0 else (-1 if delta < 0.0 else 0)

        self.cin.ay = float(campo["spin_kappa"]) * orden
        self.cin.valida = abs(u) > 1e-12

    def _estimar_saque(self, estado: dict[str, Any], previo: dict[str, Any]) -> None:
        """Estima la velocidad inicial por diferencias finitas tras el saque."""
        dx = float(estado["ball_x"]) - float(previo["ball_x"])
        if abs(dx) > 1e-8:
            self.cin.vx = dx
            self.cin.vy = float(estado["ball_y"]) - float(previo["ball_y"])
            self.cin.ay = 0.0
            self.cin.valida = True

    def _avanzar_vuelo(self, estado: dict[str, Any], previo: dict[str, Any]) -> None:
        """Aplica el efecto y refleja los signos si ocurre un rebote en pared."""
        campo = estado["field"]
        radio = float(campo["ball_radius"])
        longitud = float(campo["height"]) - 2.0 * radio
        siguiente_y = float(previo["ball_y"]) + self.cin.vy + self.cin.ay
        self.cin.vy += self.cin.ay
        if math.floor((siguiente_y - radio) / longitud) % 2:
            self.cin.vy = -self.cin.vy
            self.cin.ay = -self.cin.ay

    def _evaluar_retorno(
        self, y_impacto: float, p_raqueta: float, estado: dict[str, Any], ticks: int
    ) -> float:
        """Puntúa un golpe según la dificultad de devolución para el rival."""
        campo = estado["field"]
        radio = float(campo["ball_radius"])
        alcance = float(campo["paddle_height"]) / 2.0 + radio
        u = (y_impacto - p_raqueta) / alcance
        pendiente = max(float(campo["slope_min"]), float(campo["slope_max"]) * abs(u))
        if u < 0.0:
            pendiente = -pendiente

        rapidez = (
            self.cin.rapidez
            * float(campo["speedup"])
            * (1.0 + float(campo["edge_speedup"]) * abs(u))
        )
        vx = rapidez / math.hypot(1.0, pendiente)
        vy = vx * pendiente
        distancia = float(campo["opp_face_x"]) - float(campo["my_face_x"]) - 2.0 * radio
        pasos = math.ceil(distancia / vx)
        destino = plegar_ordenada(y_impacto + pasos * vy, radio, float(campo["height"]))
        esfuerzo = abs(destino - float(estado["opp_paddle_y"]))
        margen_rival = float(campo["paddle_speed"]) * (ticks + pasos) + alcance
        return esfuerzo - margen_rival

    def _seleccionar_objetivo(self, estado: dict[str, Any]) -> float:
        """Elige la mejor posición de impacto alcanzable para la raqueta."""
        campo = estado["field"]
        radio = float(campo["ball_radius"])
        plano_x = float(campo["my_face_x"]) + radio
        y_llegada, ticks = predecir_impacto(
            float(estado["ball_x"]),
            float(estado["ball_y"]),
            self.cin,
            plano_x,
            radio,
            float(campo["height"]),
        )
        p_actual = float(estado["my_paddle_y"])
        alcance = float(campo["paddle_height"]) / 2.0 + radio
        mejor_y = ajustar_a_rejilla(p_actual, y_llegada, ticks, campo)
        mejor_valor = -40.0

        for u in OBJETIVOS_U:
            candidato = ajustar_a_rejilla(
                p_actual, y_llegada - u * alcance, ticks, campo
            )
            if abs(y_llegada - candidato) > alcance - 2.0:
                continue
            if abs((y_llegada - candidato) / alcance - u) > 0.12:
                continue
            valor = self._evaluar_retorno(y_llegada, candidato, estado, ticks)
            if valor > mejor_valor:
                mejor_y, mejor_valor = candidato, valor

        return mejor_y

    def decide(self, state: dict[str, Any]) -> str:
        """Devuelve el comando de movimiento para el tick actual."""
        self._actualizar_cinematica(state)
        campo = state["field"]
        objetivo = float(campo["height"]) / 2.0

        if state["state"] == "playing" and self.cin.valida and self.cin.vx < 0.0:
            objetivo = self._seleccionar_objetivo(state)

        self.depuracion = {
            "objetivo_y": objetivo,
            "texto": f"vx={self.cin.vx:.1f} ay={self.cin.ay:.3f}",
        }

        diferencia = objetivo - float(state["my_paddle_y"])
        margen = float(campo["paddle_speed"]) / 2.0
        if diferencia > margen:
            self.ultimo_comando = "DOWN"
        elif diferencia < -margen:
            self.ultimo_comando = "UP"
        else:
            self.ultimo_comando = "STAY"

        return self.ultimo_comando

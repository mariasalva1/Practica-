"""Tu bot: la clase ``Bot``.

Es el fichero que juega las partidas. Se entrega junto con tus tests y el
notebook (enunciado de la práctica, «Qué entregas»).

El motor crea el bot una vez por partida con ``Bot(seed)`` y llama a
``decide(state)`` una vez por tick. ``state`` es un diccionario normalizado:
tu raqueta está siempre a la izquierda (cara frontal en x = 30) y la bola se acerca
cuando ``ball_x`` decrece. Las constantes del campo están en ``state["field"]``.

El estado no incluye la velocidad ni el efecto: tienes que estimarlos a partir
de posiciones sucesivas, guardándolas en atributos de la instancia (enunciado,
apartado 3.3, «Estimación cinemática»).

Este punto de partida solo sigue la ordenada de la bola, como el bot de
referencia Easy. Pierde contra Medium y Hard: tu trabajo es mejorarlo.
"""

from __future__ import annotations

import math


def _fold_y(y: float, radius: float, height: float) -> float:
    """Pliega una ordenada sobre los límites verticales de la pista."""
    length = height - 2.0 * radius
    m = (y - radius) % (2.0 * length)
    if m <= length:
        return radius + m
    return radius + 2.0 * length - m


def _project_y(
    y: float, vy: float, ay: float, ticks: float, radius: float, height: float
) -> float:
    """Predice la altura tras un vuelo con aceleración constante y rebotes."""
    n = int(ticks)
    fraction = ticks - n
    unfolded = y + vy * n + ay * n * (n + 1) / 2.0
    unfolded += fraction * (vy + ay * (n + 1))
    return _fold_y(unfolded, radius, height)


def _shot_score(
    y_hit: float,
    offset: float,
    speed: float,
    command: int,
    opponent_y: float,
    field: dict,
) -> float:
    """Puntúa cuánto cuesta al rival alcanzar un tiro candidato."""
    radius = field["ball_radius"]
    height = field["height"]
    half_reach = field["paddle_height"] / 2.0 + radius
    u = offset / half_reach

    if u == 0.0:
        return -10000.0

    slope = (1.0 if u > 0.0 else -1.0) * max(
        field["slope_min"], field["slope_max"] * abs(u)
    )
    shot_speed = (
        field["speedup"]
        * (1.0 + field["edge_speedup"] * abs(u))
        * speed
    )
    root = math.sqrt(1.0 + slope * slope)
    vx = shot_speed / root
    vy = shot_speed * slope / root
    ay = field["spin_kappa"] * command

    start_x = field["my_face_x"] + radius
    target_x = field["opp_face_x"] - radius
    flight = (target_x - start_x) / vx
    y_target = _project_y(y_hit, vy, ay, flight, radius, height)

    # El rival puede mover su raqueta antes del tick de impacto.
    ticks_to_opponent = int(flight) + 1
    paddle_min = field["paddle_height"] / 2.0
    paddle_max = height - paddle_min
    travel = field["paddle_speed"] * ticks_to_opponent
    reachable_min = max(paddle_min, opponent_y - travel)
    reachable_max = min(paddle_max, opponent_y + travel)

    reachable_center = (reachable_min + reachable_max) / 2.0
    reachable_half = (reachable_max - reachable_min) / 2.0 + half_reach

    # Positivo significa que la pelota queda fuera de su zona de alcance.
    return abs(y_target - reachable_center) - reachable_half


def _best_paddle_target(
    y_hit: float,
    speed: float,
    ticks_to_hit: int,
    paddle_y: float,
    opponent_y: float,
    field: dict,
) -> float:
    """Elige un contacto seguro que dificulte la devolución del rival."""
    radius = field["ball_radius"]
    height = field["height"]
    paddle_height = field["paddle_height"]
    half_reach = paddle_height / 2.0 + radius
    paddle_min = paddle_height / 2.0
    paddle_max = height - paddle_min

    # Reservamos el último tick para quedarse quieto y evitar efecto adicional.
    steps_before_hit = max(0, ticks_to_hit - 1)
    travel = field["paddle_speed"] * steps_before_hit
    reachable_min = max(paddle_min, paddle_y - travel)
    reachable_max = min(paddle_max, paddle_y + travel)

    best_target = max(reachable_min, min(reachable_max, y_hit))
    best_score = -10000.0
    best_offset = 10000.0

    # No usamos el borde de la zona de impacto: dejamos un margen de 8 px.
    for offset in range(-38, 39, 2):
        if offset == 0:
            continue

        target = y_hit - offset
        if target < paddle_min or target > paddle_max:
            continue
        if target < reachable_min - 4.0 or target > reachable_max + 4.0:
            continue

        score = _shot_score(
            y_hit, offset, speed, 0, opponent_y, field
        )
        if score > best_score or (
            score == best_score and abs(offset) < best_offset
        ):
            best_target = target
            best_score = score
            best_offset = abs(offset)

    return best_target


def _best_immediate_command(
    y_hit: float,
    speed: float,
    paddle_y: float,
    opponent_y: float,
    field: dict,
) -> str:
    """Elige el comando de este tick cuando el impacto es inmediato."""
    paddle_height = field["paddle_height"]
    paddle_min = paddle_height / 2.0
    paddle_max = field["height"] - paddle_min
    half_reach = paddle_height / 2.0 + field["ball_radius"]
    paddle_speed = field["paddle_speed"]
    choices = []

    for command, name in ((-1, "UP"), (0, "STAY"), (1, "DOWN")):
        next_y = max(
            paddle_min, min(paddle_max, paddle_y + paddle_speed * command)
        )
        offset = y_hit - next_y
        if abs(offset) <= half_reach:
            score = _shot_score(
                y_hit, offset, speed, command, opponent_y, field
            )
            choices.append((abs(offset) <= half_reach - 8.0, score, abs(offset), name))

    safe_choices = [choice for choice in choices if choice[0]]
    if safe_choices:
        return max(safe_choices, key=lambda choice: choice[1])[3]
    if choices:
        # Si no hay un contacto con margen, priorizamos el que mejor cubra la bola.
        return min(choices, key=lambda choice: choice[2])[3]

    # Si ningún comando llega, reducir al máximo el error del impacto.
    commands = ((-1, "UP"), (0, "STAY"), (1, "DOWN"))
    return min(
        commands,
        key=lambda item: abs(
            y_hit
            - max(
                paddle_min,
                min(paddle_max, paddle_y + paddle_speed * item[0]),
            )
        ),
    )[1]


class Bot:
    """Bot de Pong."""

    def __init__(self, seed: int) -> None:
        """Inicializa el bot.

        Args:
            seed: semilla para un ``random.Random`` propio, si tu bot usa azar.
        """
        self.seed = seed
        self.prev_x = None
        self.prev_y = None
        self.prev_vy = None
        self.prev_hits = None

    def decide(self, state: dict) -> str:
        """Devuelve ``"UP"``, ``"DOWN"`` o ``"STAY"`` para este tick.

        Args:
            state: estado normalizado de la partida (enunciado, apartado 3.2).

        Returns:
            El comando de la raqueta. Cualquier otro valor, o una excepción,
            cuenta como ``"STAY"``.
        """
        hits = state["rally_hits"]

        if state["state"] != "playing":
            self.prev_x = None
            self.prev_y = None
            self.prev_vy = None
            self.prev_hits = None

            diff = 300 - state["my_paddle_y"]

            if diff > 4.0:
                return "DOWN"
            if diff < -4.0:
                return "UP"
            return "STAY"

        if hits != self.prev_hits:
            self.prev_x = None
            self.prev_y = None
            self.prev_vy = None

        self.prev_hits = hits

        x = state["ball_x"]
        y = state["ball_y"]

        vx = 0.0
        vy = 0.0
        ay = 0.0

        if self.prev_x is not None and self.prev_y is not None:
            vx = x - self.prev_x
            vy = y - self.prev_y

            if self.prev_vy is not None:
                prevista_y = self.prev_y + self.prev_vy

                if prevista_y > 594:
                    vy = -(1188 - y - self.prev_y)
                    ay = vy + self.prev_vy

                elif prevista_y < 6:
                    vy = -(12 - y - self.prev_y)
                    ay = vy + self.prev_vy

                else:
                    ay = vy - self.prev_vy

                if abs(ay) > 0.0050001:
                    ay = 0.0

            self.prev_vy = vy
        self.prev_x = x
        self.prev_y = y
        objetivo_y = y

        if vx < 0:
            t = (36 - x) / vx

            if t >= 0:
                n = int(t)
                fraccion = t - n
                Y = y + vy * n + ay * n * (n + 1) / 2
                Y = Y + fraccion * (vy + ay * (n + 1))

                R = 6
                L = 588
                m = (Y - R) % (2 * L)

                if m <= L:
                    objetivo_y = R + m
                else:
                    objetivo_y = R + 2 * L - m

                ticks_to_hit = int(t) + 1
                field = state["field"]

                # La norma de las velocidades aproxima la velocidad del motor.
                speed = math.sqrt(vx * vx + vy * vy)
                if ticks_to_hit == 1:
                    return _best_immediate_command(
                        objetivo_y,
                        speed,
                        state["my_paddle_y"],
                        state["opp_paddle_y"],
                        field,
                    )

                objetivo_y = _best_paddle_target(
                    objetivo_y,
                    speed,
                    ticks_to_hit,
                    state["my_paddle_y"],
                    state["opp_paddle_y"],
                    field,
                )

        diff = objetivo_y - state["my_paddle_y"]
        if diff > 4.0:
            return "DOWN"
        if diff < -4.0:
            return "UP"
        return "STAY"

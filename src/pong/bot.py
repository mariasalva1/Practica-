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
                Y = y + vy * t + ay * t * (t + 1) / 2

                R = 6
                L = 588
                m = (Y - R) % (2 * L)

                if m <= L:
                    objetivo_y = R + m
                else:
                    objetivo_y = R + 2 * L - m
        if vx < 0:
            if state["opp_paddle_y"] > 300:
                objetivo_y = objetivo_y + 20
            else:
                objetivo_y = objetivo_y - 20

            objetivo_y = max(40, min(560, objetivo_y))
        diff = objetivo_y - state["my_paddle_y"]
        if diff > 4.0:
            return "DOWN"
        if diff < -4.0:
            return "UP"
        return "STAY"

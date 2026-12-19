"""Tu bot: la clase ``Bot``.

Estima la velocidad y el efecto de la bola a partir de posiciones sucesivas,
predice la ordenada de cruce mediante plegado de rebotes y elige el punto de
impacto alcanzable que dificulta al máximo la devolución del rival.
"""

from __future__ import annotations

import math
from typing import Any
# Puntos relativos de impacto en la pala u in [-1, 1] que vamos a probar como candidatos;
# 0.0 es el centro y los extremos (-0.8, 0.8) dan mayor velocidad de salida
PUNTOS_U: tuple[float, ...] = (
    -0.8,
    -0.65,
    -0.5,
    -0.3,
    -0.15,
    0.0,
    0.15,
    0.3,
    0.5,
    0.65,
    0.8,
)


def plegar(y: float, radio: float, alto: float) -> float:
    """Calcula la ordenada real tras cualquier número de rebotes en paredes."""
    recorrido = alto - 2.0 * radio # Distancia útil entre el borde superior e inferior del centro de la bola
    m = (y - radio) % (2.0 * recorrido) # Módulo para plegar la altura de la bola en el rango [radio, alto - radio]
    if m <= recorrido:
        return radio + m # Si está en la primera mitad del recorrido, no hay rebote
    return radio + 2.0 * recorrido - m # Si está en la segunda mitad, hay rebote y se refleja la altura


class Bot:
    """Bot de Pong basado en estimación cinemática por diferencias finitas."""

    def __init__(self, seed: int) -> None:
        """Inicializa el bot y la memoria de posiciones anteriores.

        Args:
            seed: semilla de la partida.
        """
        self.seed: int = seed #Guarda la semilla iniciall de la partida
        self.prev_x: float | None = None # Última posición X conocida de la bola (None si aún no hay dato)
        self.prev_y: float | None = None  # Última posición Y conocida de la bola (None si aún no hay dato)
        self.prev_vy: float | None = None # Última velocidad vertical estimada para detectar cambios/rebotes
        self.ay: float = 0.0 # Aceleración vertical (efecto/spin) actual de la bola
        self.prev_hits: int | None = None # Contador de golpes del intercambio anterior para saber si hubo un golpe nuevo

    def _reiniciar_vuelo(self) -> None:
        """Borra las observaciones previas de velocidad, posición y efecto."""
        self.prev_x = None # Limpia la X previa al empezar un vuelo nuevo
        self.prev_y = None # Limpia la Y previa al empezar un vuelo nuevo
        self.prev_vy = None # Limpia la velocidad Y previa
        self.ay = 0.0  # Resetea el efecto vertical a cero

    def _estimar_cinematica(self, x: float, y: float, field: dict[str, Any]) -> tuple[float, float, float]:
        """Estima (vx, vy, ay) a partir de las posiciones consecutivas."""
        vx = 0.0 # Velocidad horizontal por tick (por defecto 0 si no hay dato previo)
        vy = 0.0 # Velocidad vertical por tick (por defecto 0 si no hay dato previo)
        radio = float(field["ball_radius"]) # Radio de la bola en píxeles
        alto = float(field["height"]) # Altura del campo de juego en píxeles
        y_min = radio # Límite inferior que puede alcanzar el centro de la bola
        y_max = alto - radio # Límite superior que puede alcanzar el centro de la bola
        kappa = float(field["spin_kappa"]) # Magnitud máxima de aceleración por efecto (spin)

        if self.prev_x is not None and self.prev_y is not None:
            vx = x - self.prev_x # Lo que avanzó la bola en X desde el tick anterior
            vy = y - self.prev_y # Lo que avanzó la bola en Y desde el tick anterior

            if self.prev_vy is not None:
                prevista_y = self.prev_y + self.prev_vy + self.ay # Dónde esperábamos que estuviera la bola en Y
                if prevista_y > y_max:
                    vy = -(2.0 * y_max - y - self.prev_y) # Corrige la velocidad si hubo rebote arriba
                    self.ay = -self.ay # Invierte el signo del efecto al rebotar
                elif prevista_y < y_min:
                    vy = -(2.0 * y_min - y - self.prev_y) # Corrige la velocidad si hubo rebote abajo
                    self.ay = -self.ay # Invierte el signo del efecto al rebotar
                else:
                    ay_medida = vy - self.prev_vy # Cambio de velocidad vertical respecto al tick anterior
                    if abs(ay_medida) <= kappa + 1e-4:
                        self.ay = ay_medida # Actualiza el efecto si el cambio entra dentro de lo posible

            self.prev_vy = vy # Guarda la velocidad vertical actual para el próximo tick

        self.prev_x = x # Guarda la posición X actual como referencia para el siguiente tick
        self.prev_y = y # Guarda la posición Y actual como referencia para el siguiente tick
        return vx, vy, self.ay # Devuelve velocidad en X, velocidad en Y y aceleración/efecto en Y

    def _ajustar_paso(self, mi_y: float, deseada: float, ticks: float, field: dict[str, Any]) -> float:
        """Ajusta una posición objetivo a los pasos exactos de la raqueta."""
        vel_pala = float(field["paddle_speed"]) # Cuántos píxeles puede moverse la pala en un tick
        alto = float(field["height"]) # Altura del campo de juego
        mitad = float(field["paddle_height"]) / 2.0 # Mitad de la altura de la pala para mantener el centro dentro del campo
        max_pasos = max(0, int(ticks)) # Máximo de ticks disponibles para llegar
        pasos = round((deseada - mi_y) / vel_pala) # Calcula cuántos pasos de pala se necesitan para llegar a la posición deseada
        pasos = max(-max_pasos, min(max_pasos, pasos)) # Limita los pasos a lo que da tiempo a moverse
        return max(mitad, min(alto - mitad, mi_y + pasos * vel_pala)) # Devuelve la posición final sin salirse del campo

    def _elegir_golpe(self, y_cruce: float, ticks: float, rapidez_actual: float, state: dict[str, Any]) -> float:
        """Elige la posición de raqueta alcanzable más difícil para el rival."""
        field = state["field"] # Diccionario con los parámetros físicos del juego
        alto = float(field["height"]) # Altura del campo de juego
        radio = float(field["ball_radius"]) # Radio de la bola
        mitad_pala = float(field["paddle_height"]) / 2.0 # Mitad de la altura de la pala
        alcance = mitad_pala + radio # Distancia máxima desde el centro de la pala donde aún golpea la bola
        vel_pala = float(field["paddle_speed"]) # Velocidad máxima de movimiento de la pala por tick
        mi_y = float(state["my_paddle_y"]) # Posición vertical actual de nuestra pala
        opp_y = float(state["opp_paddle_y"]) # Posición vertical actual de la pala rival
        distancia = float(field["opp_face_x"]) - float(field["my_face_x"]) - 2.0 * radio # Distancia horizontal entre caras de palas
        slope_min = float(field["slope_min"]) # Pendiente mínima de salida tras golpear
        slope_max = float(field["slope_max"]) # Pendiente máxima de salida tras golpear
        speedup = float(field["speedup"]) # Factor por el que se multiplica la rapidez en cada golpe
        edge_speedup = float(field["edge_speedup"]) # Extra de velocidad si golpeamos cerca de los bordes de la pala

        mejor_y = self._ajustar_paso(mi_y, y_cruce, ticks, field) # Inicializa la mejor posición de golpe como la ajustada al cruce
        mejor_nota = -1e9 # Empieza con una puntuación muy baja para poder mejorarla en el bucle

        for u in PUNTOS_U: # Probamos cada punto relativo candidato en la pala
            candidato = self._ajustar_paso( mi_y, y_cruce - u * alcance, ticks, field) # Ajustamos la posición candidata según el paso de la pala
            if abs(y_cruce - candidato) > alcance - 4.0: # Si el candidato está demasiado lejos del cruce, no es alcanzable, así que lo ignoramos
                continue # Si la bola no llegaría a tocar bien la pala (dejando un margen de seguridad), descartamos

            u_real = (y_cruce - candidato) / alcance # Punto relativo real u in [-1, 1] que acabará tocando la bola
            pendiente = max(slope_min, slope_max * abs(u_real)) # Más lejos del centro = ángulo de salida más inclinado
            if u_real < 0.0:
                pendiente = -pendiente # Invierte el signo de la pendiente según hacia qué lado vaya la bola

            rapidez_salida = ( rapidez_actual * speedup * (1.0 + edge_speedup * abs(u_real))) # Nueva rapidez de la bola al salir de nuestra pala
            vx_salida = rapidez_salida / math.hypot(1.0, pendiente) # Componente horizontal de la velocidad de salida
            ticks_rival = distancia / vx_salida # Cuántos ticks tardará la bola en cruzar hasta el lado rival
            y_rival = plegar(y_cruce + distancia * pendiente, radio, alto) # Altura final de la bola al llegar al rival (con rebotes)

            nota = abs(y_rival - opp_y) - (ticks + ticks_rival) * vel_pala # Premia dejar lejos al rival y penaliza si tarda mucho
            if nota > mejor_nota:
                mejor_nota = nota # Guarda la mejor puntuación encontrada hasta ahora
                mejor_y = candidato # Guarda la posición de pala asociada a esa mejor opción

        return mejor_y # Devuelve la posición elegida para nuestra pala

    def _calcular_objetivo(self, state: dict[str, Any], vx: float, vy: float, ay: float) -> float:
        """Predice el cruce de la bola y devuelve la altura objetivo de la raqueta."""
        field = state["field"] # Parámetros físicos del campo y de la bola
        alto = float(field["height"]) # Altura del campo de juego
        radio = float(field["ball_radius"]) # Radio de la bola
        plano_x = float(field["my_face_x"]) + radio # Posición X del centro de la bola justo al tocar nuestra pala
        objetivo_y = alto / 2.0  # Si la bola no viene hacia nosotros, volvemos al centro del campo

        if vx < 0.0:
            x = float(state["ball_x"]) # Posición X actual de la bola
            y = float(state["ball_y"]) # Posición Y actual de la bola
            t = (plano_x - x) / vx # Ticks que faltan para que la bola llegue a nuestro plano X (vx < 0 => t > 0)
            if t >= 0.0:
                y_desplegada = y + vy * t + ay * t * (t + 1.0) / 2.0 # Altura de la bola en el tiempo t sin considerar rebotes
                y_cruce = plegar(y_desplegada, radio, alto) # Altura real de la bola en el plano X tras considerar rebotes
                rapidez_actual = math.hypot(vx, vy) # Rapidez actual de la bola (magnitud del vector velocidad)
                objetivo_y = self._elegir_golpe(y_cruce, t, rapidez_actual, state) # Calcula la posición de pala más difícil para el rival tras el cruce

        return objetivo_y # Altura Y final a la que queremos apuntar con nuestra pala

    def decide(self, state: dict[str, Any]) -> str:
        """Devuelve ``"UP"``, ``"DOWN"`` o ``"STAY"`` para este tick.

        Args:
            state: estado normalizado de la partida.

        Returns:
            Comando de movimiento de la raqueta.
        """
        field = state["field"] # Datos del campo de juego
        alto = float(field["height"]) # Altura del campo
        margen = float(field["paddle_speed"]) / 2.0 # Pequeño margen para no oscilar si ya estamos casi en el sitio

        if state["state"] != "playing":
            self._reiniciar_vuelo() # Limpia la memoria de trayectorias cuando no se está jugando activamente
            self.prev_hits = None # Reinicia también el contador de golpes del intercambio
            diff = (alto / 2.0) - float(state["my_paddle_y"]) # Distancia vertical hasta el centro del campo
            if diff > margen:
                return "DOWN" # Baja hacia el centro si estamos por encima
            if diff < -margen:
                return "UP" # Sube hacia el centro si estamos por debajo
            return "STAY" # Se queda quieto si ya está centrado

        hits = int(state["rally_hits"]) # Número actual de golpes del intercambio
        if hits != self.prev_hits:
            self._reiniciar_vuelo() # Reinicia la memoria de trayectorias si hubo un golpe nuevo en el intercambio
        self.prev_hits = hits # Guarda el contador de golpes actual para el siguiente tick

        vx, vy, ay = self._estimar_cinematica(float(state["ball_x"]), float(state["ball_y"]), field) # Estima velocidades y efecto de la bola en este tick
        objetivo_y = self._calcular_objetivo(state, vx, vy, ay) # Calcula a qué altura debe ir la pala
        diff = objetivo_y - float(state["my_paddle_y"]) # Diferencia entre donde queremos estar y donde estamos

        if diff > margen:
            return "DOWN" # Si el objetivo está más abajo (y crece hacia abajo), baja
        if diff < -margen:
            return "UP" # Si el objetivo está más arriba, sube
        return "STAY" # Si está dentro del margen, no se mueve


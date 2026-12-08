"""Tests de tu bot: punto de partida (1 punto de 10; enunciado, apartado 5).

Amplía este fichero con tests de tu predictor contra el motor: por ejemplo,
que la ordenada de cruce que predices coincide con la del motor en esquinas
y con varios rebotes en un mismo tick.
"""

import pytest

from pong import pong_engine as pe
from pong.bot import Bot, plegar
from pong.bots_ref import Easy

COMANDOS = {"UP", "DOWN", "STAY"}


def test_devuelve_comandos_validos_durante_una_partida():
    match = pe.Match(1)
    mi_bot, rival = Bot(3), Easy(4)
    for _ in range(2000):
        comando = mi_bot.decide(match.state_for(pe.LEFT))
        assert comando in COMANDOS
        match.step(comando, rival.decide(match.state_for(pe.RIGHT)))


def test_funciona_en_el_lado_derecho():
    match = pe.Match(2)
    mi_bot, rival = Bot(5), Easy(6)
    for _ in range(2000):
        comando = mi_bot.decide(match.state_for(pe.RIGHT))
        assert comando in COMANDOS
        match.step(rival.decide(match.state_for(pe.LEFT)), comando)


def test_plegar_sin_y_con_rebotes():
    radio, alto = 8.0, 600.0
    # Sin rebotes: se queda igual
    assert plegar(300.0, radio, alto) == pytest.approx(300.0)
    # Rebote en pared inferior (pasa de 592 por 20 px -> vuelve a 572)
    assert plegar(612.0, radio, alto) == pytest.approx(572.0)
    # Rebote en pared superior (baja de 8 por 20 px -> vuelve a 28)
    assert plegar(-12.0, radio, alto) == pytest.approx(28.0)
    # Varios rebotes (una vuelta completa = 2 * (600 - 16) = 1168)
    assert plegar(300.0 + 1168.0, radio, alto) == pytest.approx(300.0)


def test_saque_vuelve_al_centro():
    bot = Bot(seed=3)
    estado = pe.Match(1).state_for(pe.LEFT)
    estado["state"] = "serving"
    alto = float(estado["field"]["height"])

    # Si está arriba, debe bajar hacia el centro
    estado["my_paddle_y"] = 100.0
    assert bot.decide(estado) == "DOWN"
    # Si está abajo, debe subir hacia el centro
    estado["my_paddle_y"] = alto - 100.0
    assert bot.decide(estado) == "UP"
    # Si ya está en el centro, se queda quieto
    estado["my_paddle_y"] = alto / 2.0
    assert bot.decide(estado) == "STAY"


def test_prediccion_coincide_con_el_motor():
    match = pe.Match(10)
    mi_bot, rival = Bot(10), Easy(11)
    prediccion = None
    verificaciones = 0

    for _ in range(3000):
        estado = match.state_for(pe.LEFT)
        field = estado["field"]
        radio = float(field["ball_radius"])
        alto = float(field["height"])
        plano_x = float(field["my_face_x"]) + radio

        prev_x, prev_vy_antes = mi_bot.prev_x, mi_bot.prev_vy
        cmd = mi_bot.decide(estado)

        # Actualizamos la predicción mientras la bola esté a más de 80 px
        if (
            estado["state"] == "playing"
            and prev_x is not None
            and prev_vy_antes is not None
            and mi_bot.prev_vy is not None
        ):
            vx = float(estado["ball_x"]) - prev_x
            vy = mi_bot.prev_vy
            if vx < 0.0 and float(estado["ball_x"]) > plano_x + 80.0:
                t = (plano_x - float(estado["ball_x"])) / vx
                y_desp = (
                    float(estado["ball_y"]) + vy * t + mi_bot.ay * t * (t + 1.0) / 2.0
                )
                prediccion = plegar(y_desp, radio, alto)
        elif estado["state"] != "playing":
            prediccion = None

        match.step(cmd, rival.decide(match.state_for(pe.RIGHT)))
        siguiente = match.state_for(pe.LEFT)

        # Comparamos con la posición de impacto en nuestra raqueta
        if (
            prediccion is not None
            and siguiente["rally_hits"] > estado["rally_hits"]
            and float(siguiente["ball_x"]) == pytest.approx(plano_x)
        ):
            assert abs(float(siguiente["ball_y"]) - prediccion) < 15.0
            verificaciones += 1
            prediccion = None

    assert verificaciones >= 3

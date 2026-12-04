from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import pytest

from robotsim.configuration import ConfigLoader

from robotsim.core import (
    LifecycleError,
    SimulationEngine,
    SimulationMode,
    SimulationStatus,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():

    config = ConfigLoader(ROOT).load()

    config.simulation.mode = "fixed_step"
    config.simulation.start_paused = False
    config.simulation.max_steps = None

    return config


@pytest.fixture
def engine(config):

    with SimulationEngine(config) as engine:

        yield engine


def wait_for_steps(
    engine,
    minimum,
    timeout=5.0,
):

    deadline = perf_counter() + timeout

    while perf_counter() < deadline:

        if engine.step_count >= minimum:
            return

        sleep(0.005)

    pytest.fail(
        f"Simulation failed to reach {minimum} steps"
    )


def test_initial_status(engine):

    assert engine.status == SimulationStatus.READY


def test_fixed_step_start(engine):

    engine.start()

    assert engine.status == SimulationStatus.PAUSED


def test_manual_step(engine):

    engine.step(500)

    assert engine.step_count == 500

    assert engine.simulation_time == pytest.approx(
        1.0
    )


def test_physics_clock_consistency(engine):

    engine.step(1000)

    assert engine.get_state().time == pytest.approx(
        engine.simulation_time
    )


def test_reset(engine):

    engine.step(1000)

    engine.reset()

    assert engine.step_count == 0
    assert engine.simulation_time == 0.0
    assert engine.get_state().time == 0.0


def test_realtime_start(engine):

    engine.set_mode("realtime")

    engine.start()

    wait_for_steps(engine, 10)

    assert engine.status == SimulationStatus.RUNNING


def test_pause(engine):

    engine.set_mode("realtime")

    engine.start()

    wait_for_steps(engine, 10)

    engine.pause()

    steps = engine.step_count

    sleep(0.1)

    assert engine.status == SimulationStatus.PAUSED
    assert engine.step_count == steps


def test_resume(engine):

    engine.set_mode("realtime")

    engine.start()

    wait_for_steps(engine, 10)

    engine.pause()

    steps = engine.step_count

    engine.resume()

    wait_for_steps(
        engine,
        steps + 10,
    )

    assert engine.status == SimulationStatus.RUNNING


def test_stop(engine):

    engine.set_mode("accelerated")

    engine.start()

    wait_for_steps(engine, 100)

    engine.stop()

    steps = engine.step_count

    sleep(0.1)

    assert engine.status == SimulationStatus.STOPPED
    assert engine.step_count == steps


def test_restart(engine):

    engine.set_mode("accelerated")

    engine.start()

    wait_for_steps(engine, 100)

    engine.stop()

    previous = engine.step_count

    engine.start()

    wait_for_steps(
        engine,
        previous + 100,
    )


def test_accelerated_mode(engine):

    engine.set_mode("accelerated")

    engine.start()

    wait_for_steps(engine, 1000)

    engine.pause()

    assert engine.step_count >= 1000


def test_mode_switch(engine):

    engine.set_mode("realtime")

    engine.start()

    wait_for_steps(engine, 10)

    engine.set_mode("fixed_step")

    assert engine.mode == SimulationMode.FIXED_STEP
    assert engine.status == SimulationStatus.PAUSED


def test_fixed_step_resume_rejected(engine):

    engine.start()

    with pytest.raises(LifecycleError):
        engine.resume()


def test_running_manual_step_rejected(engine):

    engine.set_mode("realtime")

    engine.start()

    with pytest.raises(LifecycleError):
        engine.step()


def test_realtime_factor(engine):

    engine.set_realtime_factor(2.0)

    engine.set_mode("realtime")

    engine.start()

    sleep(0.5)

    engine.pause()

    stats = engine.get_statistics()

    assert stats.realtime_factor == pytest.approx(
        2.0,
        rel=0.20,
    )


def test_realtime_execution(engine):

    engine.set_mode("realtime")

    engine.start()

    sleep(0.5)

    engine.pause()

    stats = engine.get_statistics()

    assert stats.realtime_factor == pytest.approx(
        1.0,
        rel=0.20,
    )


def test_control(engine):

    info = engine.get_model_info()

    engine.set_control(
        np.zeros(info.actuator_count)
    )

    engine.step(100)

    state = engine.get_state()

    assert np.all(
        np.isfinite(state.qpos)
    )


def test_statistics(engine):

    engine.step(1000)

    stats = engine.get_statistics()

    assert stats.step_count == 1000
    assert stats.simulation_time == pytest.approx(2.0)
    assert stats.physics_wall_time > 0
    assert stats.active_wall_time > 0
    assert stats.steps_per_second > 0
    assert stats.mean_physics_step_us > 0


def test_maximum_steps(config):

    config.simulation.mode = "accelerated"

    config.simulation.max_steps = 1001

    with SimulationEngine(config) as engine:

        engine.start()

        assert engine.wait_until_stopped(
            timeout=5.0
        )

        assert engine.step_count == 1001

        assert engine.status == SimulationStatus.STOPPED


def test_manual_step_limit(config):

    config.simulation.max_steps = 100

    with SimulationEngine(config) as engine:

        with pytest.raises(LifecycleError):
            engine.step(101)

        engine.step(100)

        assert engine.step_count == 100

        assert engine.status == SimulationStatus.STOPPED


def test_start_paused(config):

    config.simulation.mode = "realtime"

    config.simulation.start_paused = True

    with SimulationEngine(config) as engine:

        engine.start()

        assert engine.status == SimulationStatus.PAUSED
        assert engine.step_count == 0


def test_close(engine):

    engine.close()

    assert engine.status == SimulationStatus.CLOSED

    with pytest.raises(LifecycleError):
        engine.start()


def test_close_while_running(engine):

    engine.set_mode("accelerated")

    engine.start()

    wait_for_steps(engine, 100)

    engine.close()

    assert engine.status == SimulationStatus.CLOSED

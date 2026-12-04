from pathlib import Path
from threading import Barrier
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from robotsim.configuration import ConfigLoader

from robotsim.core import (
    LifecycleError,
    SimulationEngine,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def engine():

    config = ConfigLoader(ROOT).load()

    config.simulation.mode = "fixed_step"

    with SimulationEngine(config) as engine:

        yield engine


def test_atomic_control_update(engine):

    control = engine.get_state().ctrl.copy()

    control[0] = 0.1
    control[1] = -0.2
    control[2] = 0.15
    control[3] = -1.5
    control[4] = 0.1
    control[5] = 1.5
    control[6] = -0.5
    control[7] = 128.0

    engine.update_control(
        lambda state: control
    )

    np.testing.assert_allclose(
        engine.get_state().ctrl,
        control,
    )
    
def test_atomic_control_saturation(engine):

    initial = engine.get_state().ctrl.copy()

    def update(state):

        control = state.ctrl.copy()

        # Panda actuator4: deliberately exceed upper limit.
        control[3] = 0.1

        return control

    engine.update_control(update)

    actual = engine.get_state().ctrl

    expected = initial.copy()

    expected[3] = -0.0698

    np.testing.assert_allclose(
        actual,
        expected,
        atol=1e-6,
    )

def test_partial_control_update(engine):

    initial = engine.get_state().ctrl.copy()

    def update(state):

        control = state.ctrl.copy()

        control[0] = 0.25

        return control

    engine.update_control(update)

    expected = initial.copy()

    expected[0] = 0.25

    np.testing.assert_allclose(
        engine.get_state().ctrl,
        expected,
    )


def test_invalid_callback(engine):

    with pytest.raises(TypeError):

        engine.update_control(None)


def test_callback_exception_preserves_control(engine):

    initial = engine.get_state().ctrl.copy()

    def update(state):

        raise ValueError(
            "Invalid command"
        )

    with pytest.raises(ValueError):

        engine.update_control(update)

    np.testing.assert_array_equal(
        engine.get_state().ctrl,
        initial,
    )


def test_invalid_control_preserves_state(engine):

    initial = engine.get_state().ctrl.copy()

    def update(state):

        control = state.ctrl.copy()

        control[0] = np.nan

        return control

    with pytest.raises(ValueError):

        engine.update_control(update)

    np.testing.assert_array_equal(
        engine.get_state().ctrl,
        initial,
    )


def test_concurrent_partial_updates(engine):

    initial = engine.get_state().ctrl.copy()

    barrier = Barrier(2)

    def command(index, value):

        barrier.wait(timeout=5.0)

        def update(state):

            control = state.ctrl.copy()

            control[index] = value

            return control

        engine.update_control(update)

    with ThreadPoolExecutor(
        max_workers=2
    ) as executor:

        first = executor.submit(
            command,
            0,
            0.25,
        )

        second = executor.submit(
            command,
            1,
            -0.35,
        )

        first.result(timeout=5.0)
        second.result(timeout=5.0)

    expected = initial.copy()

    expected[0] = 0.25
    expected[1] = -0.35

    np.testing.assert_allclose(
        engine.get_state().ctrl,
        expected,
    )


def test_update_while_running(engine):

    engine.set_mode("accelerated")

    engine.start()

    def update(state):

        control = state.ctrl.copy()

        control[0] = 0.2

        return control

    engine.update_control(update)

    engine.pause()

    assert engine.get_state().ctrl[0] == pytest.approx(
        0.2
    )


def test_update_after_close(engine):

    engine.close()

    with pytest.raises(LifecycleError):

        engine.update_control(
            lambda state: state.ctrl
        )

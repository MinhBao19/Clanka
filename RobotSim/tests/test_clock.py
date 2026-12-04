import pytest

from robotsim.core import SimulationClock


def test_initial_clock():

    clock = SimulationClock(0.002)

    assert clock.step_count == 0
    assert clock.simulation_time == 0.0


def test_clock_advance():

    clock = SimulationClock(0.002)

    clock.advance(500)

    assert clock.step_count == 500

    assert clock.simulation_time == pytest.approx(
        1.0
    )


def test_clock_reset():

    clock = SimulationClock(0.002)

    clock.advance(1000)

    clock.reset()

    assert clock.step_count == 0
    assert clock.simulation_time == 0.0


@pytest.mark.parametrize(
    "timestep",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_timestep(timestep):

    with pytest.raises(ValueError):
        SimulationClock(timestep)


@pytest.mark.parametrize(
    "steps",
    [0, -1, 1.5, True],
)
def test_invalid_steps(steps):

    clock = SimulationClock(0.002)

    with pytest.raises(ValueError):
        clock.advance(steps)


@pytest.mark.parametrize(
    "factor",
    [0, -1, float("nan"), float("inf")],
)
def test_invalid_realtime_factor(factor):

    clock = SimulationClock(0.002)

    with pytest.raises(ValueError):
        clock.set_realtime_factor(factor)


def test_realtime_factor():

    clock = SimulationClock(0.002)

    clock.set_realtime_factor(2.0)

    assert clock.realtime_factor == 2.0


def test_realtime_deadline():

    clock = SimulationClock(
        timestep=0.002,
        realtime_factor=2.0,
    )

    initial_deadline = clock.target_wall_time()

    clock.advance(1000)

    difference = (
        clock.target_wall_time()
        - initial_deadline
    )

    assert difference == pytest.approx(
        1.0,
        abs=1e-6,
    )

from pathlib import Path
from time import perf_counter, sleep

import pytest

from robotsim.configuration import ConfigLoader

from robotsim.core import (
    SimulationEngine,
    SimulationStatus,
)


ROOT = Path(__file__).resolve().parents[1]

MAX_RESPONSE_TIME = 0.1

ROBOT_NAMES = [
    "franka_emika_panda",
    "universal_robots_ur5e",
]


@pytest.fixture(params=ROBOT_NAMES)
def engine(request):

    config = ConfigLoader(ROOT).load()

    config.robot.name = request.param

    config.robot.model_path = (
        ROOT
        / "assets"
        / "robots"
        / request.param
        / "scene.xml"
    )

    config.simulation.mode = "accelerated"
    config.simulation.start_paused = False
    config.simulation.max_steps = None

    with SimulationEngine(config) as engine:

        yield engine


def measure_latency(operation):

    start = perf_counter()

    operation()

    return perf_counter() - start


def test_pause_responsiveness(engine):

    engine.start()

    sleep(0.1)

    latency = measure_latency(engine.pause)

    print(f"Pause latency: {latency * 1000:.3f} ms")

    assert engine.status == SimulationStatus.PAUSED

    assert latency < MAX_RESPONSE_TIME


def test_stop_responsiveness(engine):

    engine.start()

    sleep(0.1)

    latency = measure_latency(engine.stop)

    print(f"Stop latency: {latency * 1000:.3f} ms")

    assert engine.status == SimulationStatus.STOPPED

    assert latency < MAX_RESPONSE_TIME


def test_state_responsiveness(engine):

    engine.start()

    sleep(0.1)

    latencies = []

    for _ in range(20):

        latency = measure_latency(engine.get_state)

        latencies.append(latency)

        sleep(0.005)

    maximum = max(latencies)

    mean = sum(latencies) / len(latencies)

    print(f"Mean state latency: {mean * 1000:.3f} ms")

    print(f"Max state latency:  {maximum * 1000:.3f} ms")

    assert maximum < MAX_RESPONSE_TIME


def test_statistics_responsiveness(engine):

    engine.start()

    sleep(0.1)

    latencies = []

    for _ in range(20):

        latency = measure_latency(
            engine.get_statistics
        )

        latencies.append(latency)

        sleep(0.005)

    maximum = max(latencies)

    print(f"Max statistics latency: {maximum * 1000:.3f} ms")

    assert maximum < MAX_RESPONSE_TIME


def test_reset_responsiveness(engine):

    engine.start()

    sleep(0.1)

    latency = measure_latency(engine.reset)

    print(f"Reset latency: {latency * 1000:.3f} ms")

    assert latency < MAX_RESPONSE_TIME

    engine.pause()

    engine.reset()

    assert engine.step_count == 0

    assert engine.simulation_time == 0.0


def test_close_responsiveness(engine):

    engine.start()

    sleep(0.1)

    latency = measure_latency(engine.close)

    print(f"Close latency: {latency * 1000:.3f} ms")

    assert engine.status == SimulationStatus.CLOSED

    assert latency < MAX_RESPONSE_TIME


def test_accelerated_duration(engine):

    requested_duration = 0.5

    start = perf_counter()

    engine.start()

    sleep(requested_duration)

    engine.pause()

    actual_duration = perf_counter() - start

    excess = actual_duration - requested_duration

    print(f"Requested duration: {requested_duration:.3f} s")

    print(f"Actual duration:    {actual_duration:.3f} s")

    print(f"Excess duration:    {excess * 1000:.3f} ms")

    assert excess < MAX_RESPONSE_TIME
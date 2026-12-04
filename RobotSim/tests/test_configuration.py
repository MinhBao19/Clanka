from pathlib import Path

import pytest
from pydantic import ValidationError

from robotsim.configuration import (
    ConfigLoader,
    ConfigurationError,
)

from robotsim.configuration.schema import (
    SimulationConfig,
    PhysicsConfig,
    ControlConfig,
)


ROOT = Path(__file__).resolve().parents[1]


def test_load_default_configuration():

    config = ConfigLoader(ROOT).load()

    assert config.simulation.name == "RobotSim"
    assert config.physics.backend == "mujoco"
    assert config.robot.model_path.is_file()


def test_invalid_timestep():

    with pytest.raises(ValidationError):
        SimulationConfig(timestep=-0.001)


def test_zero_timestep():

    with pytest.raises(ValidationError):
        SimulationConfig(timestep=0)


def test_invalid_simulation_mode():

    with pytest.raises(ValidationError):
        SimulationConfig(mode="invalid")


def test_invalid_integrator():

    with pytest.raises(ValidationError):
        PhysicsConfig(integrator="invalid")


def test_invalid_control_frequency():

    with pytest.raises(ValidationError):
        ControlConfig(frequency=-100)


def test_unknown_configuration_field():

    with pytest.raises(ValidationError):
        SimulationConfig(unknown_field=True)


def test_missing_configuration_file():

    loader = ConfigLoader(ROOT)

    with pytest.raises(ConfigurationError):
        loader.load("configs/nonexistent.yaml")


def test_save_and_reload_configuration(tmp_path):

    loader = ConfigLoader(ROOT)

    original = loader.load()

    path = tmp_path / "simulation.yaml"

    loader.save(original, path)

    restored = loader.load(path)

    assert original == restored

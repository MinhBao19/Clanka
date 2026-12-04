from pathlib import Path

import numpy as np
import pytest

from robotsim.configuration import ConfigLoader
from robotsim.physics import create_physics_backend


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(
    params=[
        "franka_emika_panda",
        "universal_robots_ur5e",
    ]
)
def physics(request):

    config = ConfigLoader(ROOT).load()

    robot_name = request.param

    config.robot.name = robot_name

    config.robot.model_path = (
        ROOT
        / "assets"
        / "robots"
        / robot_name
        / "scene.xml"
    )

    backend = create_physics_backend(config)

    yield backend

    backend.close()


def test_model_loading(physics):

    info = physics.get_model_info()

    assert info.body_count > 0
    assert info.joint_count > 0
    assert info.dof_count > 0
    assert info.actuator_count > 0


def test_timestep(physics):

    assert physics.timestep == pytest.approx(0.002)


def test_initial_time(physics):

    assert physics.time == 0.0


def test_single_step(physics):

    physics.step()

    assert physics.time == pytest.approx(
        physics.timestep
    )


def test_multiple_steps(physics):

    physics.step(100)

    assert physics.time == pytest.approx(
        100 * physics.timestep
    )


@pytest.mark.parametrize("steps", [0, -1, 1.5, True])
def test_invalid_steps(physics, steps):

    with pytest.raises(ValueError):
        physics.step(steps)


def test_reset(physics):

    initial = physics.get_state()

    physics.step(100)

    physics.reset()

    restored = physics.get_state()

    assert restored.time == 0.0

    np.testing.assert_allclose(
        restored.qpos,
        initial.qpos,
    )

    np.testing.assert_allclose(
        restored.qvel,
        initial.qvel,
    )


def test_state_dimensions(physics):

    state = physics.get_state()
    info = physics.get_model_info()

    assert state.qpos.shape == (
        info.position_count,
    )

    assert state.qvel.shape == (
        info.dof_count,
    )

    assert state.qacc.shape == (
        info.dof_count,
    )

    assert state.ctrl.shape == (
        info.actuator_count,
    )

    assert state.body_positions.shape == (
        info.body_count,
        3,
    )

    assert state.body_orientations.shape == (
        info.body_count,
        4,
    )


def test_state_isolation(physics):

    state = physics.get_state()

    original = state.qpos.copy()

    state.qpos[:] = 999.0

    current = physics.get_state()

    np.testing.assert_allclose(
        current.qpos,
        original,
    )


def test_control_input(physics):

    info = physics.get_model_info()

    control = np.zeros(info.actuator_count)

    physics.set_control(control)

    state = physics.get_state()

    assert np.all(np.isfinite(state.ctrl))

    assert state.ctrl.shape == control.shape


def test_invalid_control_shape(physics):

    info = physics.get_model_info()

    with pytest.raises(ValueError):

        physics.set_control(
            np.zeros(info.actuator_count + 1)
        )


def test_invalid_control_values(physics):

    info = physics.get_model_info()

    control = np.full(
        info.actuator_count,
        np.nan,
    )

    with pytest.raises(ValueError):
        physics.set_control(control)


def test_finite_state_after_simulation(physics):

    physics.step(1000)

    state = physics.get_state()

    assert np.all(np.isfinite(state.qpos))
    assert np.all(np.isfinite(state.qvel))
    assert np.all(np.isfinite(state.qacc))


def test_quaternion_normalisation(physics):

    state = physics.get_state()

    norms = np.linalg.norm(
        state.body_orientations,
        axis=1,
    )

    np.testing.assert_allclose(
        norms,
        1.0,
        atol=1e-6,
    )


def test_repeatable_simulation(physics):

    physics.step(1000)

    first = physics.get_state()

    physics.reset()

    physics.step(1000)

    second = physics.get_state()

    np.testing.assert_allclose(
        first.qpos,
        second.qpos,
        atol=1e-10,
        rtol=0,
    )

    np.testing.assert_allclose(
        first.qvel,
        second.qvel,
        atol=1e-10,
        rtol=0,
    )


def test_close(physics):

    physics.close()
    physics.close()

    with pytest.raises(RuntimeError):
        physics.step()

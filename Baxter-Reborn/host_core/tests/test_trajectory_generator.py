import unittest
from types import SimpleNamespace

import numpy as np

from controller.trajectory_generator import MeasuredStateTrajectoryGenerator


JOINT_NAMES = [
    "s0", "s1", "e0", "e1", "w0", "w1", "w2"
]


class MockRobotModel:
    def joint_dict_to_vector(self, values):
        return np.array(
            [values[name] for name in JOINT_NAMES],
            dtype=float
        )

    def joint_vector_to_dict(self, values):
        return dict(zip(JOINT_NAMES, map(float, values)))

    def clamp_joint_values(self, values):
        return np.clip(values, -3.0, 3.0)


def make_command(value):
    return {name: float(value) for name in JOINT_NAMES}


def make_state(value):
    return SimpleNamespace(
        joint_positions=np.full(7, value, dtype=float)
    )


class TestTrajectoryGenerator(unittest.TestCase):

    def setUp(self):
        self.model = MockRobotModel()

        self.generator = MeasuredStateTrajectoryGenerator(
            maximum_step=[0.05] * 7,
            clamp=True,
            require_state=True
        )

    def generate(self, command, state, limb="left"):
        return self.generator.generate(
            limb=limb,
            joint_positions=command,
            measured_state=state,
            robot_model=self.model,
            joint_names=JOINT_NAMES
        )

    def test_command_within_limit(self):
        result = self.generate(
            make_command(0.03),
            make_state(0.0)
        )

        self.assertEqual(result.status, "passed")

        for value in result.command.values():
            self.assertAlmostEqual(value, 0.03)

    def test_command_clamped(self):
        result = self.generate(
            make_command(1.0),
            make_state(0.0)
        )

        self.assertEqual(result.status, "clamped")

        for value in result.command.values():
            self.assertAlmostEqual(value, 0.05)

    def test_command_rejected(self):
        generator = MeasuredStateTrajectoryGenerator(
            maximum_step=[0.05] * 7,
            clamp=False,
            require_state=True
        )

        result = generator.generate(
            limb="left",
            joint_positions=make_command(1.0),
            measured_state=make_state(0.0),
            robot_model=self.model,
            joint_names=JOINT_NAMES
        )

        self.assertEqual(result.status, "rejected")
        self.assertIsNone(result.command)

    def test_missing_robot_state(self):
        result = self.generate(
            make_command(0.5),
            None
        )

        self.assertEqual(result.status, "missing_state")
        self.assertIsNone(result.command)

    def test_independent_limbs(self):
        self.generate(
            make_command(0.02),
            make_state(0.0),
            limb="left"
        )

        self.generate(
            make_command(-0.02),
            make_state(0.0),
            limb="right"
        )

        self.assertAlmostEqual(
            self.generator.last_command["left"]["s0"],
            0.02
        )

        self.assertAlmostEqual(
            self.generator.last_command["right"]["s0"],
            -0.02
        )

    def test_reset(self):
        self.generate(
            make_command(0.02),
            make_state(0.0)
        )

        self.generator.reset("left")

        self.assertNotIn(
            "left",
            self.generator.last_command
        )


if __name__ == "__main__":
    unittest.main()
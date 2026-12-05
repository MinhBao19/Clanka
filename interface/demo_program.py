"""Prepare virtual tabletop motion for a reviewed Baxter joint-only run."""

from itertools import product

import numpy as np

from motion.kinematics import BaxterKinematics
from motion.tabletop import TOP_Z, X_LIMITS, Y_LIMITS
from motion.trajectory import compile_trajectory
from tools.digital_twin.core import MAX_JOINT_SPEED_RAD_S

from .hardware import MAX_DURATION, PERIOD, Program


# The physical grippers stay in place while the preview animates virtual props.
_GRIPPER_CONFIGURATIONS = tuple(dict(left=left, right=right)
                                for left, right in product((0., 1.), repeat=2))


def prepare_demo(plan, scene, model, snapshot):
    """Compile the virtual path from both measured arms and check the physical joint targets."""
    names = model.joint_names_by_arm
    measured = snapshot["positions"]
    initial = {side: [measured[name] for name in joints] for side, joints in names.items()}
    limits = {side: np.asarray([snapshot["limits"][name] for name in joints]) for side, joints in names.items()}
    checked_model = BaxterKinematics(model.arm)

    def collision(left, right):
        for grippers in _GRIPPER_CONFIGURATIONS:
            if contact := checked_model.self_contact(left, right, grippers):
                return contact
        return None

    def check_segment(arm, passive, start, end):
        lower, upper = limits[arm].T
        if np.any(end < lower) or np.any(end > upper):
            return False
        delta = end - start
        steps = max(2, int(np.ceil(np.max(np.abs(delta)) / 0.025)))
        for fraction in np.linspace(0., 1., steps + 1):
            active = start + delta * fraction
            left, right = (active, passive) if arm == "left" else (passive, active)
            if collision(left, right):
                return False
            x, y, z = checked_model.forward(active, arm=arm)[:3, 3]
            if X_LIMITS[0] < x < X_LIMITS[1] and Y_LIMITS[0] < y < Y_LIMITS[1] and z < TOP_Z:
                return False
        return True

    if contact := collision(initial["left"], initial["right"]):
        raise ValueError(f"The measured pose has a modeled Baxter collision between {contact[0]} and {contact[1]}.")
    trajectory = compile_trajectory(
        plan, scene, model, sample_hz=1 / PERIOD, joint_speed_limit_rad_s=MAX_JOINT_SPEED_RAD_S,
        initial_positions_rad=initial, check_arm_segment=check_segment, cruise=True, auto_pickup_arm=True,
    )
    samples = trajectory["samples"]
    if len(samples) < 2:
        raise ValueError("There are no demo actions to execute.")
    if samples[-1]["time_s"] > MAX_DURATION:
        raise ValueError("The demo plan exceeds the maximum run duration.")

    targets = []
    for sample in samples:
        left, right = (sample[side]["positions_rad"] for side in ("left", "right"))
        target = dict(zip(names["left"] + names["right"], left + right, strict=True))
        for name, value in target.items():
            low, high = snapshot["limits"][name]
            if not low <= value <= high:
                raise ValueError(f"The path exceeds Baxter's measured URDF limit for {name}.")
        if contact := collision(left, right):
            raise ValueError(f"The demo has a modeled Baxter collision between {contact[0]} and {contact[1]}.")
        targets.append(target)
    return Program(trajectory, snapshot, targets, {})

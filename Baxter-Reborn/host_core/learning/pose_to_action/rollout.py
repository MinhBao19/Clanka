"""Explicitly kinematic *surrogate* episodes for policy smoke tests.

q[t+1] = clip(q[t] + action[t]); no actuator lag, Gazebo contacts,
self-collision, sensor noise or ROS dynamics. NOT a Gazebo RL environment.
"""
from __future__ import annotations
import numpy as np
from controller.policy.features import observation


class KinematicEpisode:
    def __init__(self, model, cost_function, target, rotation, start_q,
                 *, maximum_action_rad=0.06, dt=1 / 15):
        self.model = model
        self.cost_function = cost_function
        self.target = np.asarray(target, dtype=np.float64)
        self.rotation = None if rotation is None else np.asarray(rotation, dtype=np.float64)
        self.q = model.clamp_joint_values(model.as_joint_vector(start_q))
        self.previous_q = None
        self.dt = float(dt)
        self.max_action = float(maximum_action_rad)
        self.steps = 0
        if self.target.shape != (3, 3) or self.max_action <= 0 or self.dt <= 0:
            raise ValueError('Invalid kinematic episode')

    def observe(self):
        velocity = (np.zeros(7) if self.previous_q is None
                    else (self.q - self.previous_q) / self.dt)
        return observation(self.target, self.rotation, self.q, velocity,
                           self.model.lower_bounds, self.model.upper_bounds)

    def cost(self):
        return float(self.cost_function.objective(self.q, self.target, self.q, self.rotation))

    def step(self, action):
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (7,) or not np.isfinite(action).all() or np.any(np.abs(action) > self.max_action + 1e-6):
            raise ValueError('Unsafe action proposed in kinematic surrogate')
        self.previous_q = self.q.copy()
        self.q = np.clip(self.q + action, self.model.lower_bounds, self.model.upper_bounds)
        self.steps += 1
        return self.cost()

    def metrics(self):
        fk = self.model.forward_kinematics(self.q)
        target_wrist = self.target[2] - self.target[0]
        wrist = fk.reduced_skeleton[2] - fk.reduced_skeleton[0]
        wrist_error = float(np.linalg.norm(wrist - target_wrist))
        return {'steps': self.steps, 'cost': self.cost(),
                'wrist_error_m': wrist_error,
                'wrist_success_5cm': wrist_error < 0.05}

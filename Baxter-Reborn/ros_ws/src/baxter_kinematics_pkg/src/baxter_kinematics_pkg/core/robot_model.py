# core/robot_model.py

import numpy as np

from baxter_kinematics_pkg.core.DH_data_structure import DHLink
from baxter_kinematics_pkg.core.transform import dh_transform


class RobotModel:
    def __init__(
        self,
        name,
        dh_links,
        joint_names,
        joint_limits=None,
        q_home=None,
        T_base=None,
        T_tool=None,
    ):
        self.name = name
        self.dh_links = dh_links
        self.joint_names = joint_names
        self.dof = len(dh_links)

        if len(joint_names) != self.dof:
            raise ValueError("joint_names must match number of DH links")

        self.joint_limits = joint_limits
        self.q_home = q_home if q_home is not None else np.zeros(self.dof)
        self.T_base = T_base if T_base is not None else np.eye(4)
        self.T_tool = T_tool if T_tool is not None else np.eye(4)

    def link_transform(self, link, q_i):
        if link.joint_type == "R":
            theta = link.theta + q_i
            d = link.d
        elif link.joint_type == "P":
            theta = link.theta
            d = link.d + q_i
        else:
            raise ValueError("Unsupported joint type: {}".format(link.joint_type))

        return dh_transform(link.a, link.alpha, d, theta)

    def fk(self, q, include_tool=True):
        q = np.asarray(q, dtype=float)

        if q.size != self.dof:
            raise ValueError("Expected {} joint values, got {}".format(self.dof, q.size))

        T = self.T_base.copy()

        for link, q_i in zip(self.dh_links, q):
            T = np.dot(T, self.link_transform(link, q_i))

        if include_tool:
            T = np.dot(T, self.T_tool)

        return T

    def all_frames(self, q, include_tool=True):
        q = np.asarray(q, dtype=float)

        if q.size != self.dof:
            raise ValueError("Expected {} joint values, got {}".format(self.dof, q.size))

        frames = []
        T = self.T_base.copy()
        frames.append(T.copy())

        for link, q_i in zip(self.dh_links, q):
            T = np.dot(T, self.link_transform(link, q_i))
            frames.append(T.copy())

        if include_tool:
            frames.append(np.dot(T, self.T_tool))

        return frames

    def clamp_to_limits(self, q):
        q = np.asarray(q, dtype=float)

        if self.joint_limits is None:
            return q

        q_clamped = q.copy()

        for i, (lower, upper) in enumerate(self.joint_limits):
            q_clamped[i] = np.clip(q_clamped[i], lower, upper)

        return q_clamped
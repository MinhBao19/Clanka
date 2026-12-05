# core/urdf_robot_model.py

import numpy as np

from baxter_kinematics_pkg.core.transform import axis_angle_homogeneous


class URDFRobotModel(object):
    def __init__(
        self,
        name,
        joints,
        joint_names,
        joint_limits=None,
        q_home=None,
        T_base=None,
        T_tool=None
    ):
        self.name = name
        self.joints = joints
        self.dh_links = joints  # compatibility with existing jacobian.py
        self.joint_names = joint_names
        self.dof = len(joints)

        self.joint_limits = joint_limits

        if q_home is None:
            self.q_home = np.zeros(self.dof)
        else:
            self.q_home = np.asarray(q_home, dtype=float)

        if T_base is None:
            self.T_base = np.eye(4)
        else:
            self.T_base = T_base

        if T_tool is None:
            self.T_tool = np.eye(4)
        else:
            self.T_tool = T_tool

    def fk(self, q, include_tool=True):
        q = np.asarray(q, dtype=float)

        if q.size != self.dof:
            raise ValueError("Expected {} joint values, got {}".format(self.dof, q.size))

        T = self.T_base.copy()

        for joint, q_i in zip(self.joints, q):
            # Parent link -> joint frame
            T = np.dot(T, joint.origin_transform())

            # Joint motion, normally RotZ(q_i) because Baxter URDF axes are [0, 0, 1]
            if joint.joint_type == "R":
                T = np.dot(T, axis_angle_homogeneous(joint.axis, q_i))
            else:
                raise ValueError("Only revolute joints are supported for Baxter arm FK.")

        if include_tool:
            T = np.dot(T, self.T_tool)

        return T

    def joint_frames(self, q):
        """
        Returns the transform of each joint axis frame before applying that joint's rotation.
        Also returns the local joint axes.
        """
        q = np.asarray(q, dtype=float)

        if q.size != self.dof:
            raise ValueError("Expected {} joint values, got {}".format(self.dof, q.size))

        T = self.T_base.copy()

        frames = []
        axes = []

        for joint, q_i in zip(self.joints, q):
            T = np.dot(T, joint.origin_transform())

            frames.append(T.copy())
            axes.append(joint.axis.copy())

            if joint.joint_type == "R":
                T = np.dot(T, axis_angle_homogeneous(joint.axis, q_i))
            else:
                raise ValueError("Only revolute joints are supported for Baxter arm FK.")

        return frames, axes

    def all_frames(self, q, include_tool=True):
        frames, axes = self.joint_frames(q)

        T = self.T_base.copy()

        for joint, q_i in zip(self.joints, q):
            T = np.dot(T, joint.origin_transform())
            T = np.dot(T, axis_angle_homogeneous(joint.axis, q_i))

        if include_tool:
            T = np.dot(T, self.T_tool)

        frames.append(T.copy())
        return frames

    def clamp_to_limits(self, q):
        q = np.asarray(q, dtype=float)

        if self.joint_limits is None:
            return q

        q_clamped = q.copy()

        for i, limits in enumerate(self.joint_limits):
            if limits is None:
                continue

            lower, upper = limits
            q_clamped[i] = np.clip(q_clamped[i], lower, upper)

        return q_clamped
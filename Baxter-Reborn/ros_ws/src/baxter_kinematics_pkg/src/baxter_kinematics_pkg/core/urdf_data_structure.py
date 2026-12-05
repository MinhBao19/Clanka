# core/urdf_data_structure.py

import numpy as np

from baxter_kinematics_pkg.core.transform import transform_from_xyz_rpy


class URDFJoint(object):
    def __init__(
        self,
        name,
        origin_xyz,
        origin_rpy,
        axis,
        joint_type="R",
        lower=None,
        upper=None
    ):
        self.name = name
        self.origin_xyz = np.asarray(origin_xyz, dtype=float)
        self.origin_rpy = np.asarray(origin_rpy, dtype=float)
        self.axis = np.asarray(axis, dtype=float)
        self.joint_type = joint_type
        self.lower = lower
        self.upper = upper

    def origin_transform(self):
        return transform_from_xyz_rpy(self.origin_xyz, self.origin_rpy)

    def limit_tuple(self):
        if self.lower is None or self.upper is None:
            return None
        return (self.lower, self.upper)
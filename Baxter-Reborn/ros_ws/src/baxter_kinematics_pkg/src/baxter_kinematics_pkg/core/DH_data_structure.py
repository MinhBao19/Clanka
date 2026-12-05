# core/DH_data_structure.py

class DHLink(object):
    def __init__(self, a, alpha, d, theta, joint_type="R", link_id=0, name=""):
        self.a = float(a)
        self.alpha = float(alpha)
        self.d = float(d)
        self.theta = float(theta)
        self.joint_type = joint_type
        self.link_id = link_id
        self.name = name

        if self.joint_type not in ("R", "P"):
            raise ValueError("joint_type must be 'R' or 'P'.")
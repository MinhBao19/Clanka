"""Send lease-checked joint positions through the Baxter SDK."""

from core import JOINTS, positions


class BaxterArm(object):
    """Adapt Baxter-Reborn's limb position controller to the Clanka ROS agent."""

    # Adapted from Minh Bao's Baxter-Reborn at 17973c3.
    # ros_ws/src/baxter_body_module_pkg/src/baxter_body_module/baxter_arm.py
    POSITION_SPEED = 0.20
    MAXIMUM_JOINT_STEP = 0.25
    COMMAND_TIMEOUT = 0.20

    def __init__(self, side, sdk_limb, limits):
        if side not in ('left', 'right'):
            raise ValueError('Choose left or right Baxter arm')
        self.joint_names = tuple(name for name in JOINTS if name.startswith(side + '_'))
        if set(sdk_limb.joint_names()) != set(self.joint_names):
            raise ValueError('The SDK limb must expose all seven %s Baxter joints' % side)
        self._limb = sdk_limb
        self._limits = {name: limits[name] for name in self.joint_names}
        self._configured = False

    def command_positions(self, requested, measured):
        """Send a complete limb target using the agent's fresh measured angles."""
        target = positions(requested, self._limits)
        if set(target) != set(self.joint_names) or any(name not in measured for name in self.joint_names):
            raise ValueError('A complete target and measured state are required for this limb')
        current = positions({name: measured[name] for name in self.joint_names}, self._limits)
        step = self.MAXIMUM_JOINT_STEP
        command = {name: min(current[name] + step, max(current[name] - step, target[name]))
                   for name in self.joint_names}
        if not self._configured:
            self._limb.set_joint_position_speed(self.POSITION_SPEED)
            self._limb.set_command_timeout(self.COMMAND_TIMEOUT)
            self._configured = True
        self._limb.set_joint_positions(command, raw=False)

#!/usr/bin/env python

import traceback

import rospy

from baxter_body_module.baxter_arm import BaxterArm
from baxter_body_module.joint_command_controller import (
    JointCommandController
)
from baxter_body_module.joint_command_receiver import (
    JointCommandReceiver
)


def _required_param(name):
    if not rospy.has_param(name):
        raise KeyError(
            "Missing required ROS parameter: {}".format(
                name
            )
        )

    return rospy.get_param(
        name
    )


def main():
    rospy.init_node(
        "baxter_joint_command_controller"
    )

    try:
        # =============================================================
        # Controlled limbs
        # =============================================================

        controlled_limbs = tuple(
            str(limb).strip().lower()
            for limb in _required_param(
                "/baxter_body_module/runtime/controlled_limbs"
            )
        )

        if not controlled_limbs:
            raise ValueError(
                "controlled_limbs must not be empty."
            )

        # =============================================================
        # Baxter arm interfaces
        # =============================================================

        arms = {}

        for limb in controlled_limbs:
            if limb not in (
                "left",
                "right"
            ):
                raise ValueError(
                    "Unsupported controlled limb '{}'."
                    .format(
                        limb
                    )
                )

            rospy.loginfo(
                "Creating Baxter arm interface | limb=%s",
                limb
            )

            arms[
                limb
            ] = BaxterArm(
                limb=limb
            )

        # =============================================================
        # Shared UDP command receiver
        # =============================================================

        receiver = (
            JointCommandReceiver()
        )

        # =============================================================
        # Dual-arm controller
        # =============================================================

        controller = JointCommandController(
            arms=arms,
            receiver=receiver
        )

        # =============================================================
        # Run
        # =============================================================

        controller.run()

    except Exception as error:
        rospy.logfatal(
            "Joint command controller failed: %s",
            str(error)
        )

        rospy.logfatal(
            traceback.format_exc()
        )

        raise


if __name__ == "__main__":
    main()
#!/usr/bin/env python

import traceback

import rospy

from baxter_body_module.baxter_arm import BaxterArm
from baxter_body_module.robot_state_publisher import (
    RobotStatePublisher
)
from baxter_body_module.safety_monitor import (
    SafetyMonitor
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
        "baxter_robot_state_publisher"
    )

    publisher = None
    safety_monitor = None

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

        if len(set(controlled_limbs)) != len(controlled_limbs):
            raise ValueError(
                "controlled_limbs must not contain duplicates."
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
        # Safety monitor
        # =============================================================

        safety_monitor = SafetyMonitor()

        # =============================================================
        # Robot-state publisher
        # =============================================================

        publisher = RobotStatePublisher(
            arms=arms,
            safety_monitor=safety_monitor
        )

        # =============================================================
        # Run
        # =============================================================

        publisher.run()

    except Exception as error:
        rospy.logfatal(
            "Robot state publisher failed: %s",
            str(error)
        )

        rospy.logfatal(
            traceback.format_exc()
        )

        raise

    finally:
        if publisher is not None:
            try:
                publisher.close()
            except Exception:
                pass

        if safety_monitor is not None:
            try:
                safety_monitor.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
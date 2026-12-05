#!/usr/bin/env python

import math
import threading
import time

import rospy

import math

def _is_finite(value):
    return not math.isnan(value) and not math.isinf(value)



class SafetyMonitor(object):

    SUPPORTED_SOURCES = (
        "baxter",
        "gazebo",
        "none"
    )

    def __init__(self):
        self.enabled = bool(
            self._required_param(
                "/baxter_body_module/collision/enabled"
            )
        )

        self.source = str(
            self._required_param(
                "/baxter_body_module/collision/source"
            )
        ).strip().lower()

        self.publish_contact_state = bool(
            self._required_param(
                "/baxter_body_module/collision/publish_contact_state"
            )
        )

        self.publish_self_collision_state = bool(
            self._required_param(
                "/baxter_body_module/collision/publish_self_collision_state"
            )
        )

        self.publish_environment_collision_state = bool(
            self._required_param(
                "/baxter_body_module/collision/publish_environment_collision_state"
            )
        )

        self.publish_minimum_clearance = bool(
            self._required_param(
                "/baxter_body_module/collision/publish_minimum_clearance"
            )
        )

        self._lock = threading.RLock()

        self._contacts = []
        self._self_collision = None
        self._environment_collision = None
        self._minimum_clearance_m = None

        self._contact_data_available = False
        self._self_collision_data_available = False
        self._environment_collision_data_available = False
        self._minimum_clearance_available = False

        self._last_update_monotonic = None
        self._running = False

        if self.source not in self.SUPPORTED_SOURCES:
            raise ValueError(
                "Unsupported collision source '{}'.".format(
                    self.source
                )
            )

    def start(self):
        self._running = True

        rospy.loginfo(
            "Safety monitor started | source=%s | enabled=%s",
            self.source,
            self.enabled
        )

    def close(self):
        self._running = False

    def state(self):
        with self._lock:
            available = any(
                (
                    self._contact_data_available,
                    self._self_collision_data_available,
                    self._environment_collision_data_available,
                    self._minimum_clearance_available
                )
            )

            return {
                "available": bool(
                    self.enabled
                    and available
                ),
                "source": self.source,
                "contacts": list(
                    self._contacts
                ),
                "self_collision": (
                    self._self_collision
                    if self._self_collision_data_available
                    else None
                ),
                "environment_collision": (
                    self._environment_collision
                    if self._environment_collision_data_available
                    else None
                ),
                "minimum_clearance_m": (
                    self._minimum_clearance_m
                    if self._minimum_clearance_available
                    else None
                )
            }

    def update_contacts(self, contacts):
        with self._lock:
            self._contacts = list(
                contacts
            )

            self._contact_data_available = True
            self._mark_updated()

    def update_self_collision(self, collision):
        with self._lock:
            self._self_collision = bool(
                collision
            )

            self._self_collision_data_available = True
            self._mark_updated()

    def update_environment_collision(self, collision):
        with self._lock:
            self._environment_collision = bool(
                collision
            )

            self._environment_collision_data_available = True
            self._mark_updated()

    def update_minimum_clearance(self, clearance_m):
        clearance = float(
            clearance_m
        )

        if (
            not _is_finite(clearance)
            or clearance < 0.0
        ):
            raise ValueError(
                "clearance_m must be finite and non-negative."
            )

        with self._lock:
            self._minimum_clearance_m = clearance
            self._minimum_clearance_available = True
            self._mark_updated()

    def _mark_updated(self):
        self._last_update_monotonic = (
            time.time()
        )

    @staticmethod
    def _required_param(name):
        if not rospy.has_param(name):
            raise KeyError(
                "Missing required ROS parameter: {}".format(
                    name
                )
            )

        return rospy.get_param(name)
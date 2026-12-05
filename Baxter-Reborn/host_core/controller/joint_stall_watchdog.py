"""Detect commanded joints that make no measured progress.

This is a safety watchdog, not a recovery controller.  It never commands a
joint away from a limit and never changes the OCRA target or the host clamp.
Only the command executor thread should call observe().
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional

import numpy as np


@dataclass(frozen=True)
class JointStallEvent:
    limb: str
    joint_name: str
    duration_seconds: float
    measured_progress_rad: float
    desired_error_rad: float
    command_error_rad: float
    measured_position_rad: float


@dataclass
class _JointWindow:
    start_time: float
    last_time: float
    start_position: float
    direction: int


class JointStallWatchdog:
    """Latches a limb after one joint persistently ignores a nontrivial P3.

    A window starts only when both P2-P4 and P3-P4 exceed configured
    thresholds. The window is reset if the command reverses, the joint
    makes measurable progress, or measurements are too far apart.
    The latched limb must be explicitly reset (normally by restarting the
    host controller after checking/resetting Gazebo).
    """

    def __init__(
        self, *, enabled: bool, duration_seconds: float,
        minimum_target_error_rad: float,
        minimum_command_error_rad: float,
        maximum_progress_rad: float,
        maximum_observation_gap_seconds: float,
    ) -> None:
        self.enabled = bool(enabled)
        self.duration_seconds = float(duration_seconds)
        self.minimum_target_error_rad = float(minimum_target_error_rad)
        self.minimum_command_error_rad = float(minimum_command_error_rad)
        self.maximum_progress_rad = float(maximum_progress_rad)
        self.maximum_observation_gap_seconds = float(maximum_observation_gap_seconds)
        values = (
            self.duration_seconds, self.minimum_target_error_rad,
            self.minimum_command_error_rad, self.maximum_progress_rad,
            self.maximum_observation_gap_seconds,
        )
        if not all(np.isfinite(v) and v > 0 for v in values):
            raise ValueError('Joint stall thresholds must be finite and positive')
        self._windows: Dict[str, Dict[str, _JointWindow]] = {}
        self._latched: Dict[str, JointStallEvent] = {}

    def reset(self, limb: Optional[str] = None) -> None:
        if limb is None:
            self._windows.clear()
            self._latched.clear()
        else:
            self._windows.pop(limb, None)
            self._latched.pop(limb, None)

    def latched_event(self, limb: str) -> Optional[JointStallEvent]:
        return self._latched.get(limb)

    def observe(
        self, *, limb: str, desired: Mapping[str, float],
        command: Mapping[str, float], measured: Mapping[str, float],
        now: float,
    ) -> Optional[JointStallEvent]:
        if not self.enabled:
            return None
        if limb in self._latched:
            return self._latched[limb]
        if not np.isfinite(now):
            raise ValueError('Watchdog observation time must be finite')
        windows = self._windows.setdefault(limb, {})
        for name in desired:
            q2 = float(desired[name])
            q3 = float(command[name])
            q4 = float(measured[name])
            if not all(np.isfinite(v) for v in (q2, q3, q4)):
                windows.pop(name, None)
                continue
            desired_error = q2 - q4
            command_error = q3 - q4
            if (abs(desired_error) < self.minimum_target_error_rad
                    or abs(command_error) < self.minimum_command_error_rad
                    or desired_error * command_error <= 0):
                windows.pop(name, None)
                continue
            direction = 1 if command_error > 0 else -1
            window = windows.get(name)
            if (window is None or direction != window.direction
                    or now < window.last_time
                    or now - window.last_time > self.maximum_observation_gap_seconds):
                windows[name] = _JointWindow(now, now, q4, direction)
                continue
            progress = abs(q4 - window.start_position)
            if progress > self.maximum_progress_rad:
                windows[name] = _JointWindow(now, now, q4, direction)
                continue
            window.last_time = now
            elapsed = now - window.start_time
            if elapsed >= self.duration_seconds:
                event = JointStallEvent(
                    limb=limb, joint_name=name,
                    duration_seconds=elapsed,
                    measured_progress_rad=progress,
                    desired_error_rad=abs(desired_error),
                    command_error_rad=abs(command_error),
                    measured_position_rad=q4,
                )
                self._latched[limb] = event
                return event
        return None

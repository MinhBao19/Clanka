from __future__ import annotations

import json
import math
import time

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from controller.controller_config import ControllerConfig
from controller.retargeting.human_arm_preprocessor import ProcessedHumanArm
from controller.retargeting.optimization_result import (
    OptimizationResult,
    make_json_serializable,
)
from communication.robot_state_receiver import BaxterMeasuredState

_EPSILON = 1.0e-12


class ControllerDiagnostics:
    """
    Controller diagnostics, terminal reporting, and JSONL recording.

    Responsibilities:

        build diagnostic records
        print controller status
        print optimisation diagnostics
        write controller JSONL
        control print frequency
        control recording flush frequency

    Configuration comes entirely from controller.yaml.

    This class does NOT modify controller behaviour.
    """

    def __init__(self, config: ControllerConfig) -> None:
        self.config = config.diagnostics
        self.recording_config = config.diagnostics.recording
        self.controlled_limbs = tuple(config.controlled_limbs)

        self.frame_count = 0
        self.record_count = 0
        self.last_runtime_state_print_time = 0.0

        self._file = None

        if self.config.enabled and self.recording_config.enabled:
            self._open_recording_file()

        self._validate_config()

    # =================================================================
    # Lifecycle
    # =================================================================

    def close(self) -> None:
        if self._file is None:
            return

        self._file.flush()
        self._file.close()
        self._file = None

    # =================================================================
    # Controller event recording
    # =================================================================

    def record_event(
        self,
        event: str,
        source_packet: Optional[Mapping[str, Any]] = None,
        processed_arm: Optional[ProcessedHumanArm] = None,
        optimization_result: Optional[OptimizationResult] = None,
        measured_state: Optional[BaxterMeasuredState] = None,
        command_published: bool = False,
        command: Optional[Mapping[str, float]] = None,
        error: Optional[str] = None,
        runtime_state: Optional[str] = None,
    ) -> None:
        """
        Record one controller event.

        This is the general JSONL interface used by the controller
        pipeline.
        """

        if not self.config.enabled:
            return

        record = self.build_event_record(
            event=event,
            source_packet=source_packet,
            processed_arm=processed_arm,
            optimization_result=optimization_result,
            measured_state=measured_state,
            command_published=command_published,
            command=command,
            error=error,
            runtime_state=runtime_state,
        )

        self._write_record(record)

    def build_event_record(
        self,
        event: str,
        source_packet: Optional[Mapping[str, Any]] = None,
        processed_arm: Optional[ProcessedHumanArm] = None,
        optimization_result: Optional[OptimizationResult] = None,
        measured_state: Optional[BaxterMeasuredState] = None,
        command_published: bool = False,
        command: Optional[Mapping[str, float]] = None,
        error: Optional[str] = None,
        runtime_state: Optional[str] = None,
    ) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "record_type": "controller_event",
            "timestamp": time.time(),
            "event": str(event),
            "controlled_limbs": list(self.controlled_limbs),
            "controlled_limb": self._resolve_limb(
                processed_arm=processed_arm,
                optimization_result=optimization_result,
                measured_state=measured_state,
            ),
            "runtime_state": runtime_state,
            "command_published": bool(command_published),
            "error": error,
        }

        if source_packet is not None:
            record["source"] = {
                "sequence_id": source_packet.get("sequence_id"),
                "timestamp": source_packet.get("timestamp"),
            }

        if processed_arm is not None:
            record["human_arm"] = self._processed_arm_dict(processed_arm)

        if optimization_result is not None:
            record["optimization"] = optimization_result.as_dict(
                include_joint_positions=True,
                include_cost_breakdown=True,
                include_metadata=True,
            )

        if measured_state is not None:
            record["robot_state"] = measured_state.as_dict()

        if command is not None:
            record["command"] = {
                str(name): float(value)
                for name, value in command.items()
            }

        return make_json_serializable(record)

    def _resolve_limb(
        self,
        processed_arm: Optional[ProcessedHumanArm] = None,
        optimization_result: Optional[OptimizationResult] = None,
        measured_state: Optional[BaxterMeasuredState] = None,
    ) -> Optional[str]:
        """
        Determine which limb a diagnostic record belongs to.

        Prefer objects that explicitly carry limb information. If this
        cannot be determined and only one limb is configured, return
        that limb. Otherwise return None.
        """

        for value in (
            processed_arm,
            optimization_result,
            measured_state,
        ):
            if value is None:
                continue

            limb = getattr(value, "limb", None)

            if limb in self.controlled_limbs:
                return str(limb)

        if len(self.controlled_limbs) == 1:
            return self.controlled_limbs[0]

        return None

    # =================================================================
    # Detailed frame diagnostics
    # =================================================================

    def emit_frame_diagnostic(
        self,
        processed_arm: ProcessedHumanArm,
        result: OptimizationResult,
        initial_joint_values: Sequence[float],
        candidate_joint_values: Sequence[float],
        initial_robot_points: Sequence[Sequence[float]],
        candidate_robot_points: Sequence[Sequence[float]],
    ) -> None:
        """
        Emit detailed human/robot geometry diagnostics for one frame.

        The final output state comes from OptimizationResult.
        """

        if not self.config.enabled:
            return

        self.frame_count += 1

        snapshot = self.build_frame_snapshot(
            processed_arm=processed_arm,
            result=result,
            initial_joint_values=initial_joint_values,
            candidate_joint_values=candidate_joint_values,
            initial_robot_points=initial_robot_points,
            candidate_robot_points=candidate_robot_points,
        )

        self._write_record(snapshot)

        if self._should_print_frame():
            self.print_frame_snapshot(snapshot)

    def build_frame_snapshot(
        self,
        processed_arm: ProcessedHumanArm,
        result: OptimizationResult,
        initial_joint_values: Sequence[float],
        candidate_joint_values: Sequence[float],
        initial_robot_points: Sequence[Sequence[float]],
        candidate_robot_points: Sequence[Sequence[float]],
    ) -> Dict[str, Any]:
        initial_q = self._as_vector(
            initial_joint_values,
            len(result.joint_values),
            "initial_joint_values",
        )

        candidate_q = self._as_vector(
            candidate_joint_values,
            len(result.joint_values),
            "candidate_joint_values",
        )

        output_q = np.asarray(
            result.joint_values,
            dtype=np.float64,
        )

        initial_robot = self._as_points(
            initial_robot_points,
            "initial_robot_points",
        )

        candidate_robot = self._as_points(
            candidate_robot_points,
            "candidate_robot_points",
        )

        output_robot = self._as_points(
            result.robot_skeleton,
            "output_robot_points",
        )

        human_points = self._as_points(
            processed_arm.points,
            "human_points",
        )

        human_geometry = self._arm_geometry(
            human_points[:3]
        )

        robot_geometry = self._arm_geometry(
            output_robot[:3]
        )

        comparison = self._comparison(
            human_geometry,
            robot_geometry,
        )

        return {
            "record_type": "ocra_frame_diagnostic",
            "timestamp": time.time(),
            "controlled_limb": self._resolve_limb(
                processed_arm=processed_arm,
                optimization_result=result,
            ),
            "sequence_id": processed_arm.sequence_id,
            "source_timestamp": processed_arm.timestamp,
            "human": {
                "raw": processed_arm.raw_points.tolist(),
                "shoulder_relative": processed_arm.shoulder_relative_points.tolist(),
                "scaled": processed_arm.scaled_points.tolist(),
                "smoothed": processed_arm.smoothed_points.tolist(),
                "final": processed_arm.points.tolist(),
                "geometry": self._serialise_geometry(human_geometry),
            },
            "robot": {
                "initial_points": initial_robot.tolist(),
                "candidate_points": candidate_robot.tolist(),
                "output_points": output_robot.tolist(),
                "geometry": self._serialise_geometry(robot_geometry),
            },
            "joints": {
                "initial": initial_q.tolist(),
                "candidate": candidate_q.tolist(),
                "output": output_q.tolist(),
            },
            "comparison": comparison,
            "optimization": result.as_dict(
                include_joint_positions=True,
                include_cost_breakdown=True,
                include_metadata=True,
            ),
        }

    # =================================================================
    # Runtime-state output
    # =================================================================

    def print_runtime_state(
        self,
        runtime_state: str,
        pose_statistics: Optional[Mapping[str, Any]] = None,
        robot_state_statistics: Optional[Mapping[str, Any]] = None,
        publisher_statistics: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """
        Print a throttled high-level controller status line.
        """

        if not self.config.enabled or not self.config.print_enabled:
            return

        now = time.monotonic()

        if (
            now - self.last_runtime_state_print_time
            < self.config.runtime_state_print_interval_seconds
        ):
            return

        self.last_runtime_state_print_time = now

        parts = [
            f"CONTROLLER | limbs={','.join(self.controlled_limbs)}",
            f"state={runtime_state}",
        ]

        if pose_statistics is not None:
            parts.append(
                f"pose={pose_statistics.get('accepted_packets', 0)}/"
                f"{pose_statistics.get('received_packets', 0)}"
            )

        if robot_state_statistics is not None:
            parts.append(
                f"robot_state={robot_state_statistics.get('accepted_packets', 0)}/"
                f"{robot_state_statistics.get('received_packets', 0)}"
            )

            state_age = robot_state_statistics.get(
                "latest_state_age_seconds"
            )

            if state_age is not None:
                parts.append(
                    f"state_age={float(state_age):.3f}s"
                )

        if publisher_statistics is not None:
            parts.append(
                f"commands={publisher_statistics.get('sent_packets', 0)}"
            )

        print(" | ".join(parts), flush=True)

    # =================================================================
    # Frame printing
    # =================================================================

    def print_frame_snapshot(
        self,
        snapshot: Mapping[str, Any],
    ) -> None:
        human = snapshot["human"]
        robot = snapshot["robot"]
        joints = snapshot["joints"]
        comparison = snapshot["comparison"]
        optimization = snapshot["optimization"]

        print()
        print("============================================================")
        print("OCRA FRAME DIAGNOSTIC")
        print("============================================================")
        print(f"Limb: {snapshot.get('controlled_limb')}")
        print(f"Sequence: {snapshot.get('sequence_id')}")
        print(f"Source timestamp: {snapshot.get('source_timestamp')}")

        self._print_points(
            "[1] RAW HUMAN POINTS",
            human["raw"],
            ("shoulder", "elbow", "wrist"),
        )

        self._print_points(
            "[2] SHOULDER-RELATIVE HUMAN POINTS",
            human["shoulder_relative"],
            ("shoulder", "elbow", "wrist"),
        )

        self._print_points(
            "[3] SCALED HUMAN POINTS",
            human["scaled"],
            ("shoulder", "elbow", "wrist"),
        )

        self._print_points(
            "[4] FINAL HUMAN TARGET",
            human["final"],
            ("shoulder", "elbow", "wrist"),
        )

        self._print_geometry(
            "HUMAN GEOMETRY",
            human["geometry"],
        )

        self._print_joint_vector(
            "[5] INITIAL Q",
            joints["initial"],
        )

        self._print_points(
            "[6] INITIAL ROBOT FK",
            robot["initial_points"],
        )

        self._print_joint_vector(
            "[7] CANDIDATE Q",
            joints["candidate"],
        )

        self._print_points(
            "[8] CANDIDATE ROBOT FK",
            robot["candidate_points"],
        )

        self._print_joint_vector(
            "[9] OUTPUT Q",
            joints["output"],
        )

        self._print_points(
            "[10] OUTPUT ROBOT FK",
            robot["output_points"],
        )

        self._print_geometry(
            "ROBOT GEOMETRY",
            robot["geometry"],
        )

        print()
        print("[11] HUMAN ↔ ROBOT COMPARISON")
        print(
            "upper direction error:   "
            f"{comparison['upper_direction_error_deg']:.2f} deg"
        )
        print(
            "forearm direction error: "
            f"{comparison['forearm_direction_error_deg']:.2f} deg"
        )
        print(
            "elbow angle error:       "
            f"{comparison['elbow_angle_error_deg']:.2f} deg"
        )

        print()
        print("[12] OPTIMIZATION")

        for key in (
            "accepted",
            "success",
            "used_fallback",
            "iterations",
            "function_evaluations",
            "elapsed_seconds",
            "initial_cost",
            "final_cost",
            "cost_reduction",
            "skeleton_error",
            "orientation_error",
            "message",
        ):
            if key in optimization:
                print(
                    f"{key + ':':24s} {optimization[key]}"
                )

        cost_breakdown = optimization.get(
            "cost_breakdown"
        )

        if isinstance(cost_breakdown, Mapping):
            print()
            print("Cost breakdown:")

            for key, value in cost_breakdown.items():
                print(
                    f"  {key + ':':32s} {value}"
                )

        metadata = optimization.get(
            "raw_metadata"
        )

        if isinstance(metadata, Mapping):
            rejection_reasons = metadata.get(
                "rejection_reasons"
            )

            if rejection_reasons:
                print(
                    f"Rejection reasons: {rejection_reasons}"
                )

        print("============================================================")

    # =================================================================
    # Warnings
    # =================================================================

    def warn_if_needed(
        self,
        result: OptimizationResult,
    ) -> None:
        if not self.config.enabled or not self.config.print_enabled:
            return

        if result.elapsed_seconds > self.config.runtime_warning_seconds:
            print(
                "OCRA WARNING | "
                f"runtime={result.elapsed_seconds:.4f}s exceeds "
                f"{self.config.runtime_warning_seconds:.4f}s",
                flush=True,
            )

        if result.skeleton_error > self.config.skeleton_error_warning:
            print(
                "OCRA WARNING | "
                f"skeleton_error={result.skeleton_error:.4f} exceeds "
                f"{self.config.skeleton_error_warning:.4f}",
                flush=True,
            )

    # =================================================================
    # Recording
    # =================================================================

    def _open_recording_file(self) -> None:
        path = Path(
            self.recording_config.path
        )

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._file = path.open(
            "w",
            encoding="utf-8",
        )

    def _write_record(
        self,
        record: Mapping[str, Any],
    ) -> None:
        if (
            not self.recording_config.enabled
            or self._file is None
        ):
            return

        json.dump(
            make_json_serializable(dict(record)),
            self._file,
            separators=(",", ":"),
            allow_nan=False,
        )

        self._file.write("\n")

        self.record_count += 1

        if (
            self.record_count
            % self.recording_config.flush_every_n_records
            == 0
        ):
            self._file.flush()

    # =================================================================
    # Print scheduling
    # =================================================================

    def _should_print_frame(self) -> bool:
        if not self.config.print_enabled:
            return False

        return (
            self.frame_count
            % self.config.print_every_n_frames
            == 0
        )

    # =================================================================
    # Human-arm serialisation
    # =================================================================

    @staticmethod
    def _processed_arm_dict(
        arm: ProcessedHumanArm,
    ) -> Dict[str, Any]:
        return {
            "points": arm.points.tolist(),
            "shoulder": arm.shoulder.tolist(),
            "elbow": arm.elbow.tolist(),
            "wrist": arm.wrist.tolist(),
            "original_upper_arm_length": arm.original_upper_arm_length,
            "original_forearm_length": arm.original_forearm_length,
            "original_total_length": arm.original_total_length,
            "processed_upper_arm_length": arm.processed_upper_arm_length,
            "processed_forearm_length": arm.processed_forearm_length,
            "processed_total_length": arm.processed_total_length,
            "scale_factor": arm.scale_factor,
            "confidence": arm.confidence,
            "timestamp": arm.timestamp,
            "sequence_id": arm.sequence_id,
        }

    # =================================================================
    # Geometry comparison
    # =================================================================

    @classmethod
    def _comparison(
        cls,
        human: Dict[str, Any],
        robot: Dict[str, Any],
    ) -> Dict[str, float]:
        upper_dot = cls._direction_dot(
            human["upper_vector"],
            robot["upper_vector"],
        )

        forearm_dot = cls._direction_dot(
            human["forearm_vector"],
            robot["forearm_vector"],
        )

        return {
            "upper_direction_dot": upper_dot,
            "forearm_direction_dot": forearm_dot,
            "upper_direction_error_deg": cls._dot_to_angle_deg(upper_dot),
            "forearm_direction_error_deg": cls._dot_to_angle_deg(forearm_dot),
            "elbow_angle_error_deg": abs(
                human["elbow_angle_deg"]
                - robot["elbow_angle_deg"]
            ),
        }

    @staticmethod
    def _arm_geometry(
        points: np.ndarray,
    ) -> Dict[str, Any]:
        shoulder = points[0]
        elbow = points[1]
        wrist = points[2]

        upper = elbow - shoulder
        forearm = wrist - elbow

        upper_length = float(
            np.linalg.norm(upper)
        )

        forearm_length = float(
            np.linalg.norm(forearm)
        )

        elbow_angle = ControllerDiagnostics._vector_angle_deg(
            shoulder - elbow,
            wrist - elbow,
        )

        return {
            "upper_vector": upper,
            "forearm_vector": forearm,
            "upper_length": upper_length,
            "forearm_length": forearm_length,
            "elbow_angle_deg": elbow_angle,
        }

    @staticmethod
    def _vector_angle_deg(
        first: np.ndarray,
        second: np.ndarray,
    ) -> float:
        first_norm = float(
            np.linalg.norm(first)
        )

        second_norm = float(
            np.linalg.norm(second)
        )

        if (
            first_norm <= _EPSILON
            or second_norm <= _EPSILON
        ):
            return float("nan")

        cosine = float(
            np.dot(first, second)
            / (first_norm * second_norm)
        )

        cosine = float(
            np.clip(
                cosine,
                -1.0,
                1.0,
            )
        )

        return float(
            math.degrees(
                math.acos(cosine)
            )
        )

    @staticmethod
    def _direction_dot(
        first: np.ndarray,
        second: np.ndarray,
    ) -> float:
        first = np.asarray(
            first,
            dtype=np.float64,
        )

        second = np.asarray(
            second,
            dtype=np.float64,
        )

        first_norm = float(
            np.linalg.norm(first)
        )

        second_norm = float(
            np.linalg.norm(second)
        )

        if (
            first_norm <= _EPSILON
            or second_norm <= _EPSILON
        ):
            return float("nan")

        return float(
            np.dot(
                first / first_norm,
                second / second_norm,
            )
        )

    @staticmethod
    def _dot_to_angle_deg(
        dot: float,
    ) -> float:
        if not np.isfinite(dot):
            return float("nan")

        return float(
            math.degrees(
                math.acos(
                    float(
                        np.clip(
                            dot,
                            -1.0,
                            1.0,
                        )
                    )
                )
            )
        )

    # =================================================================
    # Geometry serialisation
    # =================================================================

    @staticmethod
    def _serialise_geometry(
        geometry: Mapping[str, Any],
    ) -> Dict[str, Any]:
        return {
            "upper_vector": np.asarray(
                geometry["upper_vector"],
                dtype=np.float64,
            ).tolist(),
            "forearm_vector": np.asarray(
                geometry["forearm_vector"],
                dtype=np.float64,
            ).tolist(),
            "upper_length": float(
                geometry["upper_length"]
            ),
            "forearm_length": float(
                geometry["forearm_length"]
            ),
            "elbow_angle_deg": float(
                geometry["elbow_angle_deg"]
            ),
        }

    # =================================================================
    # Formatting
    # =================================================================

    @staticmethod
    def _format_point(
        point: Sequence[float],
    ) -> str:
        return (
            f"[{float(point[0]):+.4f}, "
            f"{float(point[1]):+.4f}, "
            f"{float(point[2]):+.4f}]"
        )

    @classmethod
    def _print_points(
        cls,
        title: str,
        points: Sequence[Sequence[float]],
        labels: Optional[Sequence[str]] = None,
    ) -> None:
        print()
        print(title)

        for index, point in enumerate(points):
            label = (
                f"point_{index}"
                if labels is None or index >= len(labels)
                else labels[index]
            )

            print(
                f"{label:12s} "
                f"{cls._format_point(point)}"
            )

    @classmethod
    def _print_geometry(
        cls,
        title: str,
        geometry: Mapping[str, Any],
    ) -> None:
        print()
        print(title)

        print(
            "upper vector:   "
            f"{cls._format_point(geometry['upper_vector'])}"
        )

        print(
            "forearm vector: "
            f"{cls._format_point(geometry['forearm_vector'])}"
        )

        print(
            "upper length:   "
            f"{float(geometry['upper_length']):.4f} m"
        )

        print(
            "forearm length: "
            f"{float(geometry['forearm_length']):.4f} m"
        )

        print(
            "elbow angle:    "
            f"{float(geometry['elbow_angle_deg']):.2f} deg"
        )

    @staticmethod
    def _print_joint_vector(
        title: str,
        q: Sequence[float],
    ) -> None:
        print()
        print(title)

        for index, value in enumerate(q):
            print(
                f"q{index}: {float(value):+.5f} rad"
            )

    # =================================================================
    # Validation
    # =================================================================

    def _validate_config(self) -> None:
        if self.config.print_every_n_frames <= 0:
            raise ValueError(
                "diagnostics.print_every_n_frames must be positive."
            )

        if self.config.runtime_warning_seconds <= 0.0:
            raise ValueError(
                "diagnostics.runtime_warning_seconds must be positive."
            )

        if self.config.skeleton_error_warning <= 0.0:
            raise ValueError(
                "diagnostics.skeleton_error_warning must be positive."
            )

        if self.config.runtime_state_print_interval_seconds <= 0.0:
            raise ValueError(
                "diagnostics.runtime_state_print_interval_seconds must be positive."
            )

        if self.recording_config.flush_every_n_records <= 0:
            raise ValueError(
                "diagnostics.recording.flush_every_n_records must be positive."
            )

        if (
            self.recording_config.enabled
            and not self.recording_config.path.strip()
        ):
            raise ValueError(
                "diagnostics.recording.path must not be empty."
            )

    # =================================================================
    # Array validation
    # =================================================================

    @staticmethod
    def _as_points(
        value: Sequence[Sequence[float]],
        name: str,
    ) -> np.ndarray:
        points = np.asarray(
            value,
            dtype=np.float64,
        )

        if (
            points.ndim != 2
            or points.shape[1] != 3
            or points.shape[0] < 3
        ):
            raise ValueError(
                f"{name} must have shape (N, 3), N >= 3. "
                f"Received {points.shape}."
            )

        if not np.all(np.isfinite(points)):
            raise ValueError(
                f"{name} contains non-finite values."
            )

        return points

    @staticmethod
    def _as_vector(
        value: Sequence[float],
        expected_length: int,
        name: str,
    ) -> np.ndarray:
        vector = np.asarray(
            value,
            dtype=np.float64,
        )

        if vector.shape != (expected_length,):
            raise ValueError(
                f"{name} must have shape ({expected_length},), "
                f"received {vector.shape}."
            )

        if not np.all(np.isfinite(vector)):
            raise ValueError(
                f"{name} contains non-finite values."
            )

        return vector

    # =================================================================
    # Context manager
    # =================================================================

    def __enter__(self) -> "ControllerDiagnostics":
        return self

    def __exit__(
        self,
        exception_type: Any,
        exception_value: Any,
        traceback: Any,
    ) -> None:
        self.close()
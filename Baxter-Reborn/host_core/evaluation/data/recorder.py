from __future__ import annotations

import json
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np


class ExperimentRecorder:
    """
    Controller-independent experiment recorder.

    Records four independent streams:

        perception.jsonl
            Raw/validated perception packets.

        controller_input.jsonl
            Exact processed reference presented to a controller.

        commands.jsonl
            Desired controller output and final command sent to the robot.

        robot_state.jsonl
            Measured robot state.

    The recorder performs no synchronisation, interpolation, FK,
    evaluation, filtering, or metric calculation.
    """

    SCHEMA_VERSION = "1.0"

    def __init__(
        self,
        output_root: str | Path,
        *,
        controller_name: str,
        robot_name: str,
        environment: str,
        controlled_limbs: tuple[str, ...],
        controller_config_path: Optional[str | Path] = None,
        controller_implementation: Optional[str] = None,
        notes: str = "",
        metadata: Optional[Mapping[str, Any]] = None,
        experiment_id: Optional[str] = None,
        flush_every_n_records: int = 30,
    ) -> None:

        if flush_every_n_records < 1:
            raise ValueError(
                "flush_every_n_records must be >= 1."
            )

        self._lock = threading.RLock()
        self._closed = False

        self._flush_every_n_records = int(
            flush_every_n_records
        )

        self._records_since_flush = 0

        # -------------------------------------------------------------
        # Validate limbs
        # -------------------------------------------------------------

        limbs = tuple(controlled_limbs)

        if not limbs:
            raise ValueError(
                "At least one controlled limb is required."
            )

        for limb in limbs:
            self._validate_limb(limb)

        # -------------------------------------------------------------
        # Experiment identity
        # -------------------------------------------------------------

        if experiment_id is None:
            experiment_id = datetime.now().strftime(
                "%Y-%m-%d_%H%M%S"
            )

        self.experiment_id = str(
            experiment_id
        )

        self.output_root = Path(
            output_root
        ).expanduser().resolve()

        self.directory = (
            self.output_root
            / self.experiment_id
        )

        if self.directory.exists():
            raise FileExistsError(
                "Experiment directory already exists: "
                f"{self.directory}"
            )

        self.directory.mkdir(
            parents=True,
            exist_ok=False,
        )

        # -------------------------------------------------------------
        # Shared experiment time origin
        # -------------------------------------------------------------

        self._start_monotonic = (
            time.monotonic()
        )

        self._start_unix = (
            time.time()
        )

        self._start_utc = datetime.now(
            timezone.utc
        ).isoformat()

        # -------------------------------------------------------------
        # Recorder sequence IDs
        # -------------------------------------------------------------

        self._controller_input_sequence = 0
        self._command_sequence = 0

        # -------------------------------------------------------------
        # Open streams
        # -------------------------------------------------------------

        self._perception_file = self._open_stream(
            "perception.jsonl"
        )

        self._controller_input_file = self._open_stream(
            "controller_input.jsonl"
        )

        self._commands_file = self._open_stream(
            "commands.jsonl"
        )

        self._robot_state_file = self._open_stream(
            "robot_state.jsonl"
        )

        # -------------------------------------------------------------
        # Preserve controller configuration
        # -------------------------------------------------------------

        copied_config_name = None

        if controller_config_path is not None:

            source = Path(
                controller_config_path
            ).expanduser().resolve()

            if not source.is_file():
                self.close()

                raise FileNotFoundError(
                    "Controller configuration does not exist: "
                    f"{source}"
                )

            copied_config_name = (
                "controller_config"
                + source.suffix
            )

            shutil.copy2(
                source,
                self.directory
                / copied_config_name,
            )

        # -------------------------------------------------------------
        # Metadata
        # -------------------------------------------------------------

        self._metadata = {
            "schema_version":
                self.SCHEMA_VERSION,

            "experiment_id":
                self.experiment_id,

            "controller": {
                "name":
                    str(controller_name),

                "implementation":
                    (
                        None
                        if controller_implementation is None
                        else str(controller_implementation)
                    ),
            },

            "robot": {
                "name":
                    str(robot_name),

                "environment":
                    str(environment),
            },

            "controlled_limbs":
                list(limbs),

            "start_timestamp":
                self._start_unix,

            "start_time_utc":
                self._start_utc,

            "end_timestamp":
                None,

            "end_time_utc":
                None,

            "duration_seconds":
                None,

            "controller_config":
                copied_config_name,

            "notes":
                str(notes),

            "metadata":
                self._json_safe(
                    dict(metadata or {})
                ),
        }

        self._write_metadata()

    # =================================================================
    # Public properties
    # =================================================================

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def experiment_directory(self) -> Path:
        return self.directory

    # =================================================================
    # Recorder-relative timestamp
    # =================================================================

    def timestamp(self) -> float:
        """
        Seconds since this experiment recorder started.

        Uses a monotonic clock so system clock changes cannot corrupt
        temporal evaluation.
        """

        return float(
            time.monotonic()
            - self._start_monotonic
        )

    # =================================================================
    # Perception
    # =================================================================

    def record_perception(
        self,
        packet: Mapping[str, Any],
    ) -> None:
        """
        Preserve one validated perception packet.

        The packet is intentionally stored without restructuring it.
        This preserves the original perception representation for future
        evaluation or machine-learning datasets.
        """

        self._check_open()

        if not isinstance(packet, Mapping):
            raise TypeError(
                "Perception packet must be a mapping."
            )

        record = {
            "timestamp": self.timestamp(),
            "packet": self._json_safe(
                dict(packet)
            ),
        }

        with self._lock:
            self._write_record(
                self._perception_file,
                record,
            )

    # =================================================================
    # Controller input
    # =================================================================

    def record_controller_input(
        self,
        *,
        limb: str,
        shoulder: Any,
        elbow: Any,
        wrist: Any,
        source_timestamp: Optional[float],
        source_sequence_id: Optional[int],
        hand_orientation: Optional[Any] = None,
        confidence: Optional[float] = None,
        valid: bool = True,
        metadata: Optional[Mapping[str, Any]] = None,
        timestamp: Optional[float] = None,
    ) -> int:
        """
        Record the exact processed reference presented to a controller.

        This representation is controller-independent. It describes the
        target rather than the algorithm used to produce a command.
        """

        self._check_open()
        self._validate_limb(limb)

        with self._lock:

            sequence_id = (
                self._controller_input_sequence
            )

            self._controller_input_sequence += 1

            record = {
                "sequence_id":
                    sequence_id,

                "timestamp":
                    self._resolve_timestamp(
                        timestamp
                    ),

                "source_timestamp":
                    self._optional_float(
                        source_timestamp
                    ),

                "source_sequence_id":
                    self._optional_int(
                        source_sequence_id
                    ),

                "limb":
                    limb,

                "target": {
                    "shoulder":
                        self._vector(
                            shoulder,
                            expected_length=3,
                            name="shoulder",
                        ),

                    "elbow":
                        self._vector(
                            elbow,
                            expected_length=3,
                            name="elbow",
                        ),

                    "wrist":
                        self._vector(
                            wrist,
                            expected_length=3,
                            name="wrist",
                        ),

                    "hand_orientation":
                        self._optional_matrix(
                            hand_orientation,
                            expected_shape=(3, 3),
                            name="hand_orientation",
                        ),
                },

                "confidence":
                    (
                        None
                        if confidence is None
                        else float(confidence)
                    ),

                "valid":
                    bool(valid),

                "metadata":
                    self._json_safe(
                        dict(metadata or {})
                    ),
            }

            self._write_record(
                self._controller_input_file,
                record,
            )

            return sequence_id

    # =================================================================
    # Commands
    # =================================================================

    def record_command(
        self,
        *,
        limb: str,
        desired_joint_positions: Any,
        sent_joint_positions: Any,
        source_timestamp: Optional[float],
        source_sequence_id: Optional[int],
        controller_input_sequence_id: Optional[int] = None,
        hold: bool = False,
        valid: bool = True,
        controller_metadata: Optional[
            Mapping[str, Any]
        ] = None,
        timestamp: Optional[float] = None,
    ) -> int:
        """
        Record one controller command.

        desired_joint_positions:
            Controller output before generic post-processing/safety.

        sent_joint_positions:
            Final values actually transmitted toward the robot.
        """

        self._check_open()
        self._validate_limb(limb)

        desired = self._joint_mapping(
            desired_joint_positions,
            "desired_joint_positions",
        )

        sent = self._joint_mapping(
            sent_joint_positions,
            "sent_joint_positions",
        )

        if set(desired) != set(sent):
            raise ValueError(
                "Desired and sent commands must contain "
                "the same joint names."
            )

        with self._lock:

            sequence_id = (
                self._command_sequence
            )

            self._command_sequence += 1

            record = {
                "sequence_id":
                    sequence_id,

                "timestamp":
                    self._resolve_timestamp(
                        timestamp
                    ),

                "source_timestamp":
                    self._optional_float(
                        source_timestamp
                    ),

                "source_sequence_id":
                    self._optional_int(
                        source_sequence_id
                    ),

                "controller_input_sequence_id":
                    self._optional_int(
                        controller_input_sequence_id
                    ),

                "limb":
                    limb,

                "desired_joint_positions":
                    desired,

                "sent_joint_positions":
                    sent,

                "hold":
                    bool(hold),

                "valid":
                    bool(valid),

                "controller_metadata":
                    self._json_safe(
                        dict(
                            controller_metadata
                            or {}
                        )
                    ),
            }

            self._write_record(
                self._commands_file,
                record,
            )

            return sequence_id

    # =================================================================
    # Robot state
    # =================================================================

    def record_robot_state(
        self,
        packet: Mapping[str, Any],
    ) -> None:
        """
        Preserve one measured robot-state packet.

        The complete packet is retained rather than reducing it to joint
        positions so TF semantic points, endpoint pose, collision state,
        session IDs and future fields remain available offline.
        """

        self._check_open()

        if not isinstance(packet, Mapping):
            raise TypeError(
                "Robot-state packet must be a mapping."
            )

        record = {
            "timestamp": self.timestamp(),
            "packet": self._json_safe(
                dict(packet)
            ),
        }

        with self._lock:
            self._write_record(
                self._robot_state_file,
                record,
            )

    # =================================================================
    # Lifecycle
    # =================================================================

    def flush(self) -> None:
        """
        Flush all streams to disk.
        """

        self._check_open()

        with self._lock:
            self._flush_all()

    def close(self) -> None:
        """
        Finalise metadata and close the experiment.

        Safe to call more than once.
        """

        with self._lock:

            if self._closed:
                return

            end_unix = time.time()

            duration = (
                time.monotonic()
                - self._start_monotonic
            )

            self._metadata[
                "end_timestamp"
            ] = float(end_unix)

            self._metadata[
                "end_time_utc"
            ] = datetime.now(
                timezone.utc
            ).isoformat()

            self._metadata[
                "duration_seconds"
            ] = float(duration)

            self._write_metadata()

            self._flush_all()

            self._perception_file.close()
            self._controller_input_file.close()
            self._commands_file.close()
            self._robot_state_file.close()

            self._closed = True

    def __enter__(
        self,
    ) -> "ExperimentRecorder":
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        self.close()

    # =================================================================
    # File handling
    # =================================================================

    def _open_stream(
        self,
        filename: str,
    ):
        return (
            self.directory
            / filename
        ).open(
            "a",
            encoding="utf-8",
            buffering=1,
        )

    def _write_record(
        self,
        file,
        record: Mapping[str, Any],
    ) -> None:

        file.write(
            json.dumps(
                self._json_safe(
                    dict(record)
                ),
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )

        self._records_since_flush += 1

        if (
            self._records_since_flush
            >= self._flush_every_n_records
        ):
            self._flush_all()

    def _flush_all(self) -> None:

        self._perception_file.flush()
        self._controller_input_file.flush()
        self._commands_file.flush()
        self._robot_state_file.flush()

        self._records_since_flush = 0

    def _write_metadata(self) -> None:

        path = (
            self.directory
            / "metadata.json"
        )

        with path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                self._metadata,
                file,
                indent=2,
                allow_nan=False,
            )

            file.write("\n")

    # =================================================================
    # Validation / conversion
    # =================================================================

    def _resolve_timestamp(
        self,
        timestamp: Optional[float],
    ) -> float:

        if timestamp is None:
            value = self.timestamp()
        else:
            value = float(timestamp)

        if not np.isfinite(value):
            raise ValueError(
                "timestamp must be finite."
            )

        return value

    def _check_open(self) -> None:

        if self._closed:
            raise RuntimeError(
                "ExperimentRecorder is closed."
            )

    @staticmethod
    def _validate_limb(
        limb: str,
    ) -> None:

        if limb not in {
            "left",
            "right",
        }:
            raise ValueError(
                f"Unsupported limb '{limb}'."
            )

    @staticmethod
    def _optional_float(
        value: Optional[float],
    ) -> Optional[float]:

        if value is None:
            return None

        result = float(value)

        if not np.isfinite(result):
            raise ValueError(
                "Float value must be finite."
            )

        return result

    @staticmethod
    def _optional_int(
        value: Optional[int],
    ) -> Optional[int]:

        if value is None:
            return None

        return int(value)

    @staticmethod
    def _vector(
        value: Any,
        *,
        expected_length: Optional[int],
        name: str,
    ) -> list[float]:

        array = np.asarray(
            value,
            dtype=np.float64,
        )

        if array.ndim != 1:
            raise ValueError(
                f"{name} must be a 1D vector."
            )

        if (
            expected_length is not None
            and len(array) != expected_length
        ):
            raise ValueError(
                f"{name} must contain "
                f"{expected_length} values."
            )

        if array.size == 0:
            raise ValueError(
                f"{name} cannot be empty."
            )

        if not np.all(
            np.isfinite(array)
        ):
            raise ValueError(
                f"{name} contains non-finite values."
            )

        return array.tolist()

    @classmethod
    def _optional_matrix(
        cls,
        value: Optional[Any],
        *,
        expected_shape: tuple[int, int],
        name: str,
    ) -> Optional[list[list[float]]]:

        if value is None:
            return None

        array = np.asarray(
            value,
            dtype=np.float64,
        )

        if array.shape != expected_shape:
            raise ValueError(
                f"{name} must have shape "
                f"{expected_shape}, received "
                f"{array.shape}."
            )

        if not np.all(
            np.isfinite(array)
        ):
            raise ValueError(
                f"{name} contains non-finite values."
            )

        return array.tolist()

    @classmethod
    def _joint_mapping(
        cls,
        value: Any,
        name: str,
    ) -> dict[str, float]:
        """
        Joint commands are deliberately stored by name rather than relying
        on an implicit array ordering.
        """

        if not isinstance(
            value,
            Mapping,
        ):
            raise TypeError(
                f"{name} must be a mapping of "
                "joint name -> position."
            )

        if not value:
            raise ValueError(
                f"{name} cannot be empty."
            )

        output: dict[str, float] = {}

        for joint_name, position in value.items():

            number = float(position)

            if not np.isfinite(number):
                raise ValueError(
                    f"{name}[{joint_name!r}] "
                    "is non-finite."
                )

            output[
                str(joint_name)
            ] = number

        return output

    @staticmethod
    def _json_safe(
        value: Any,
    ) -> Any:

        if isinstance(
            value,
            np.ndarray,
        ):
            return value.tolist()

        if isinstance(
            value,
            np.generic,
        ):
            return value.item()

        if isinstance(
            value,
            Mapping,
        ):
            return {
                str(key):
                    ExperimentRecorder._json_safe(
                        item
                    )
                for key, item in value.items()
            }

        if isinstance(
            value,
            (list, tuple),
        ):
            return [
                ExperimentRecorder._json_safe(
                    item
                )
                for item in value
            ]

        return value
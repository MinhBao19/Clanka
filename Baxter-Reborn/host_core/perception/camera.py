from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import yaml


# =====================================================================
# Exceptions
# =====================================================================


class CameraError(RuntimeError):
    """
    Base exception for camera-related failures.
    """


class CameraConfigurationError(CameraError):
    """
    Raised when camera.yaml is invalid or incomplete.
    """


class CameraCaptureError(CameraError):
    """
    Raised when the camera cannot provide a frame.
    """


# =====================================================================
# Configuration loading
# =====================================================================


def load_camera_config(
    config_path: str | Path,
) -> Dict[str, Any]:
    """
    Load and validate camera.yaml.

    No configuration defaults are supplied by Python.

    Every required setting must exist in the YAML file.
    """

    path = Path(
        config_path
    )

    if not path.exists():
        raise CameraConfigurationError(
            f"Camera configuration file does not exist: {path}"
        )

    if not path.is_file():
        raise CameraConfigurationError(
            f"Camera configuration path is not a file: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        config = yaml.safe_load(
            file
        )

    if not isinstance(
        config,
        dict,
    ):
        raise CameraConfigurationError(
            "Camera configuration must contain a YAML mapping."
        )

    _require_key(
        config,
        "schema_version",
        "camera configuration",
    )

    camera_config = _require_mapping(
        config,
        "camera",
        "camera configuration",
    )

    camera_type = _require_string(
        camera_config,
        "type",
        "camera",
    ).lower()

    if camera_type not in (
        "opencv",
        "realsense",
    ):
        raise CameraConfigurationError(
            "camera.type must be either "
            "'opencv' or 'realsense'."
        )

    capture_config = _require_mapping(
        camera_config,
        "capture",
        "camera",
    )

    _require_bool(
        capture_config,
        "mirror_image",
        "camera.capture",
    )

    diagnostics_config = _require_mapping(
        camera_config,
        "diagnostics",
        "camera",
    )

    _require_bool(
        diagnostics_config,
        "print_device_info",
        "camera.diagnostics",
    )

    _require_bool(
        diagnostics_config,
        "print_stream_info",
        "camera.diagnostics",
    )

    # Validate both sections, not only the currently selected one.
    #
    # This means switching camera.type later cannot reveal a hidden,
    # incomplete configuration.

    opencv_config = _require_mapping(
        camera_config,
        "opencv",
        "camera",
    )

    _validate_opencv_config(
        opencv_config
    )

    realsense_config = _require_mapping(
        camera_config,
        "realsense",
        "camera",
    )

    _validate_realsense_config(
        realsense_config
    )

    return config


def _validate_opencv_config(
    config: Dict[str, Any],
) -> None:
    device_index = _require_int(
        config,
        "device_index",
        "camera.opencv",
    )

    width = _require_int(
        config,
        "width",
        "camera.opencv",
    )

    height = _require_int(
        config,
        "height",
        "camera.opencv",
    )

    fps = _require_number(
        config,
        "fps",
        "camera.opencv",
    )

    if device_index < 0:
        raise CameraConfigurationError(
            "camera.opencv.device_index must be >= 0."
        )

    if width <= 0:
        raise CameraConfigurationError(
            "camera.opencv.width must be > 0."
        )

    if height <= 0:
        raise CameraConfigurationError(
            "camera.opencv.height must be > 0."
        )

    if fps <= 0.0:
        raise CameraConfigurationError(
            "camera.opencv.fps must be > 0."
        )


def _validate_realsense_config(
    config: Dict[str, Any],
) -> None:
    width = _require_int(
        config,
        "width",
        "camera.realsense",
    )

    height = _require_int(
        config,
        "height",
        "camera.realsense",
    )

    fps = _require_int(
        config,
        "fps",
        "camera.realsense",
    )

    warmup_frames = _require_int(
        config,
        "warmup_frames",
        "camera.realsense",
    )

    timeout_ms = _require_int(
        config,
        "timeout_ms",
        "camera.realsense",
    )

    _require_nullable_string(
        config,
        "serial_number",
        "camera.realsense",
    )

    if width <= 0:
        raise CameraConfigurationError(
            "camera.realsense.width must be > 0."
        )

    if height <= 0:
        raise CameraConfigurationError(
            "camera.realsense.height must be > 0."
        )

    if fps <= 0:
        raise CameraConfigurationError(
            "camera.realsense.fps must be > 0."
        )

    if warmup_frames < 0:
        raise CameraConfigurationError(
            "camera.realsense.warmup_frames must be >= 0."
        )

    if timeout_ms <= 0:
        raise CameraConfigurationError(
            "camera.realsense.timeout_ms must be > 0."
        )


# =====================================================================
# Generic configuration helpers
# =====================================================================


def _require_key(
    mapping: Dict[str, Any],
    key: str,
    context: str,
) -> Any:
    if key not in mapping:
        raise CameraConfigurationError(
            f"Missing required setting: {context}.{key}"
        )

    return mapping[
        key
    ]


def _require_mapping(
    mapping: Dict[str, Any],
    key: str,
    context: str,
) -> Dict[str, Any]:
    value = _require_key(
        mapping,
        key,
        context,
    )

    if not isinstance(
        value,
        dict,
    ):
        raise CameraConfigurationError(
            f"{context}.{key} must be a YAML mapping."
        )

    return value


def _require_string(
    mapping: Dict[str, Any],
    key: str,
    context: str,
) -> str:
    value = _require_key(
        mapping,
        key,
        context,
    )

    if not isinstance(
        value,
        str,
    ):
        raise CameraConfigurationError(
            f"{context}.{key} must be a string."
        )

    if not value.strip():
        raise CameraConfigurationError(
            f"{context}.{key} must not be empty."
        )

    return value


def _require_nullable_string(
    mapping: Dict[str, Any],
    key: str,
    context: str,
) -> Optional[str]:
    value = _require_key(
        mapping,
        key,
        context,
    )

    if value is None:
        return None

    if not isinstance(
        value,
        str,
    ):
        raise CameraConfigurationError(
            f"{context}.{key} must be a string or null."
        )

    if not value.strip():
        raise CameraConfigurationError(
            f"{context}.{key} must be null rather than an empty string."
        )

    return value


def _require_bool(
    mapping: Dict[str, Any],
    key: str,
    context: str,
) -> bool:
    value = _require_key(
        mapping,
        key,
        context,
    )

    if not isinstance(
        value,
        bool,
    ):
        raise CameraConfigurationError(
            f"{context}.{key} must be true or false."
        )

    return value


def _require_int(
    mapping: Dict[str, Any],
    key: str,
    context: str,
) -> int:
    value = _require_key(
        mapping,
        key,
        context,
    )

    if (
        isinstance(
            value,
            bool,
        )
        or not isinstance(
            value,
            int,
        )
    ):
        raise CameraConfigurationError(
            f"{context}.{key} must be an integer."
        )

    return value


def _require_number(
    mapping: Dict[str, Any],
    key: str,
    context: str,
) -> float:
    value = _require_key(
        mapping,
        key,
        context,
    )

    if (
        isinstance(
            value,
            bool,
        )
        or not isinstance(
            value,
            (
                int,
                float,
            ),
        )
    ):
        raise CameraConfigurationError(
            f"{context}.{key} must be numeric."
        )

    return float(
        value
    )


# =====================================================================
# Camera interface
# =====================================================================


class BaseCamera(ABC):
    """
    Common interface for all camera backends.

    read() returns a dictionary with the same structure regardless of
    whether OpenCV or RealSense is being used.

    Returned fields:

        color
            BGR uint8 image.

        depth
            Raw aligned depth image or None.

        intrinsics
            RealSense colour-camera intrinsics or None.

        depth_scale
            Metres per raw depth unit or None.

        source
            "opencv" or "realsense".
    """

    def __init__(
        self,
        mirror_image: bool,
    ) -> None:
        self._mirror_image = (
            mirror_image
        )

    @abstractmethod
    def start(
        self,
    ) -> None:
        """
        Start camera capture.
        """

    @abstractmethod
    def _read_raw(
        self,
    ) -> Dict[str, Any]:
        """
        Read an unmodified frame from the backend.
        """

    @abstractmethod
    def stop(
        self,
    ) -> None:
        """
        Stop camera capture and release resources.
        """

    def read(
        self,
    ) -> Dict[str, Any]:
        """
        Read one frame and apply common capture behaviour.
        """

        frame = self._read_raw()

        color = frame[
            "color"
        ]

        depth = frame[
            "depth"
        ]

        if self._mirror_image:
            color = cv2.flip(
                color,
                1,
            )

            if depth is not None:
                depth = cv2.flip(
                    depth,
                    1,
                )

        frame[
            "color"
        ] = color

        frame[
            "depth"
        ] = depth

        return frame

    def __enter__(
        self,
    ) -> BaseCamera:
        self.start()

        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_value: Any,
        traceback: Any,
    ) -> None:
        self.stop()


# =====================================================================
# OpenCV camera
# =====================================================================


class OpenCVCamera(
    BaseCamera
):
    def __init__(
        self,
        settings: Dict[str, Any],
        mirror_image: bool,
        diagnostics: Dict[str, Any],
    ) -> None:
        super().__init__(
            mirror_image=mirror_image
        )

        self._device_index = int(
            settings[
                "device_index"
            ]
        )

        self._width = int(
            settings[
                "width"
            ]
        )

        self._height = int(
            settings[
                "height"
            ]
        )

        self._fps = float(
            settings[
                "fps"
            ]
        )

        self._print_device_info = bool(
            diagnostics[
                "print_device_info"
            ]
        )

        self._print_stream_info = bool(
            diagnostics[
                "print_stream_info"
            ]
        )

        self._capture: Optional[
            cv2.VideoCapture
        ] = None

    def start(
        self,
    ) -> None:
        if self._capture is not None:
            return

        capture = cv2.VideoCapture(
            self._device_index
        )

        if not capture.isOpened():
            capture.release()

            raise CameraError(
                "Unable to open OpenCV camera "
                f"device {self._device_index}."
            )

        capture.set(
            cv2.CAP_PROP_FRAME_WIDTH,
            self._width,
        )

        capture.set(
            cv2.CAP_PROP_FRAME_HEIGHT,
            self._height,
        )

        capture.set(
            cv2.CAP_PROP_FPS,
            self._fps,
        )

        self._capture = capture

        if self._print_device_info:
            print(
                "[Camera] Backend: OpenCV"
            )

            print(
                "[Camera] Device index: "
                f"{self._device_index}"
            )

        if self._print_stream_info:
            actual_width = int(
                capture.get(
                    cv2.CAP_PROP_FRAME_WIDTH
                )
            )

            actual_height = int(
                capture.get(
                    cv2.CAP_PROP_FRAME_HEIGHT
                )
            )

            actual_fps = float(
                capture.get(
                    cv2.CAP_PROP_FPS
                )
            )

            print(
                "[Camera] Requested stream: "
                f"{self._width}x{self._height} "
                f"@ {self._fps:.2f} FPS"
            )

            print(
                "[Camera] Active stream: "
                f"{actual_width}x{actual_height} "
                f"@ {actual_fps:.2f} FPS"
            )

    def _read_raw(
        self,
    ) -> Dict[str, Any]:
        if self._capture is None:
            raise CameraError(
                "OpenCV camera has not been started."
            )

        success, color = (
            self._capture.read()
        )

        if (
            not success
            or color is None
        ):
            raise CameraCaptureError(
                "Failed to read frame from OpenCV camera."
            )

        return {
            "color": color,
            "depth": None,
            "intrinsics": None,
            "depth_scale": None,
            "source": "opencv",
        }

    def stop(
        self,
    ) -> None:
        if self._capture is None:
            return

        self._capture.release()

        self._capture = None


# =====================================================================
# Intel RealSense camera
# =====================================================================


class RealSenseCamera(
    BaseCamera
):
    def __init__(
        self,
        settings: Dict[str, Any],
        mirror_image: bool,
        diagnostics: Dict[str, Any],
    ) -> None:
        super().__init__(
            mirror_image=mirror_image
        )

        try:
            import pyrealsense2 as rs

        except ImportError as error:
            raise CameraError(
                "pyrealsense2 is required when "
                "camera.type is 'realsense'."
            ) from error

        self._rs = rs

        self._width = int(
            settings[
                "width"
            ]
        )

        self._height = int(
            settings[
                "height"
            ]
        )

        self._fps = int(
            settings[
                "fps"
            ]
        )

        self._warmup_frames = int(
            settings[
                "warmup_frames"
            ]
        )

        self._timeout_ms = int(
            settings[
                "timeout_ms"
            ]
        )

        serial_number = settings[
            "serial_number"
        ]

        self._serial_number = (
            None
            if serial_number is None
            else str(
                serial_number
            )
        )

        self._print_device_info = bool(
            diagnostics[
                "print_device_info"
            ]
        )

        self._print_stream_info = bool(
            diagnostics[
                "print_stream_info"
            ]
        )

        self._pipeline: Any = None
        self._align: Any = None
        self._pipeline_profile: Any = None

        self._depth_scale: Optional[
            float
        ] = None

        self._intrinsics: Any = None

    def start(
        self,
    ) -> None:
        if self._pipeline is not None:
            return

        rs = self._rs

        pipeline = rs.pipeline()

        config = rs.config()

        if self._serial_number is not None:
            config.enable_device(
                self._serial_number
            )

        config.enable_stream(
            rs.stream.color,
            self._width,
            self._height,
            rs.format.bgr8,
            self._fps,
        )

        config.enable_stream(
            rs.stream.depth,
            self._width,
            self._height,
            rs.format.z16,
            self._fps,
        )

        try:
            profile = pipeline.start(
                config
            )

        except Exception as error:
            raise CameraError(
                "Failed to start Intel RealSense camera."
            ) from error

        self._pipeline = pipeline

        self._pipeline_profile = (
            profile
        )

        self._align = rs.align(
            rs.stream.color
        )

        try:
            device = profile.get_device()

            depth_sensor = (
                device.first_depth_sensor()
            )

            self._depth_scale = float(
                depth_sensor.get_depth_scale()
            )

            color_stream = (
                profile
                .get_stream(
                    rs.stream.color
                )
                .as_video_stream_profile()
            )

            self._intrinsics = (
                color_stream.get_intrinsics()
            )

        except Exception:
            self.stop()

            raise

        if self._print_device_info:
            self._print_realsense_device_info(
                profile
            )

        if self._print_stream_info:
            print(
                "[Camera] Requested RealSense stream: "
                f"{self._width}x{self._height} "
                f"@ {self._fps} FPS"
            )

            print(
                "[Camera] Depth scale: "
                f"{self._depth_scale:.9f} m/unit"
            )

        self._run_warmup()

    def _run_warmup(
        self,
    ) -> None:
        if self._pipeline is None:
            raise CameraError(
                "RealSense camera has not been started."
            )

        for _ in range(
            self._warmup_frames
        ):
            try:
                self._pipeline.wait_for_frames(
                    self._timeout_ms
                )

            except Exception as error:
                self.stop()

                raise CameraCaptureError(
                    "RealSense warmup failed while "
                    "waiting for frames."
                ) from error

    def _read_raw(
        self,
    ) -> Dict[str, Any]:
        if (
            self._pipeline is None
            or self._align is None
        ):
            raise CameraError(
                "RealSense camera has not been started."
            )

        try:
            frames = (
                self._pipeline.wait_for_frames(
                    self._timeout_ms
                )
            )

            aligned_frames = (
                self._align.process(
                    frames
                )
            )

        except Exception as error:
            raise CameraCaptureError(
                "Failed to receive aligned "
                "RealSense frames."
            ) from error

        color_frame = (
            aligned_frames.get_color_frame()
        )

        depth_frame = (
            aligned_frames.get_depth_frame()
        )

        if not color_frame:
            raise CameraCaptureError(
                "RealSense colour frame is missing."
            )

        if not depth_frame:
            raise CameraCaptureError(
                "RealSense depth frame is missing."
            )

        color = np.asanyarray(
            color_frame.get_data()
        )

        depth = np.asanyarray(
            depth_frame.get_data()
        )

        return {
            "color": color,
            "depth": depth,
            "intrinsics": self._intrinsics,
            "depth_scale": self._depth_scale,
            "source": "realsense",
        }

    def _print_realsense_device_info(
        self,
        profile: Any,
    ) -> None:
        rs = self._rs

        device = profile.get_device()

        print(
            "[Camera] Backend: Intel RealSense"
        )

        if device.supports(
            rs.camera_info.name
        ):
            print(
                "[Camera] Device: "
                + device.get_info(
                    rs.camera_info.name
                )
            )

        if device.supports(
            rs.camera_info.serial_number
        ):
            print(
                "[Camera] Serial number: "
                + device.get_info(
                    rs.camera_info.serial_number
                )
            )

    def stop(
        self,
    ) -> None:
        if self._pipeline is None:
            return

        try:
            self._pipeline.stop()

        finally:
            self._pipeline = None
            self._align = None
            self._pipeline_profile = None
            self._depth_scale = None
            self._intrinsics = None


# =====================================================================
# Camera factory
# =====================================================================


def create_camera(
    config_path: str | Path,
) -> BaseCamera:
    """
    Construct the configured camera backend.

    camera.yaml is the only source of camera runtime settings.
    """

    config = load_camera_config(
        config_path
    )

    camera_config = config[
        "camera"
    ]

    camera_type = str(
        camera_config[
            "type"
        ]
    ).lower()

    mirror_image = bool(
        camera_config[
            "capture"
        ][
            "mirror_image"
        ]
    )

    diagnostics = camera_config[
        "diagnostics"
    ]

    if camera_type == "opencv":
        return OpenCVCamera(
            settings=camera_config[
                "opencv"
            ],
            mirror_image=mirror_image,
            diagnostics=diagnostics,
        )

    if camera_type == "realsense":
        return RealSenseCamera(
            settings=camera_config[
                "realsense"
            ],
            mirror_image=mirror_image,
            diagnostics=diagnostics,
        )

    # This should already have been caught during configuration
    # validation, but keep the factory exhaustive.
    raise CameraConfigurationError(
        f"Unsupported camera type: {camera_type}"
    )
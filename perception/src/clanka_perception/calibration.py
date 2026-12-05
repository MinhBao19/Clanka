"""Validate camera intrinsics and optical-to-base transforms."""

from pathlib import Path
from xmlrpc.client import ServerProxy, Transport

import numpy as np


def rigid_transform(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 4×4 camera-to-Baxter transform")
    rotation = matrix[:3, :3]
    if (not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5)):
        raise ValueError("Camera-to-Baxter transform must be rigid with a proper rotation")
    return matrix


def load_transform(path):
    return rigid_transform(np.loadtxt(Path(path))) if path is not None else None


class CalibrationTransport(Transport):
    def make_connection(self, host):
        connection = super().make_connection(host)
        connection.timeout = 0.6
        return connection


def lookup_ros_calibration(url, frame):
    with ServerProxy(url, transport=CalibrationTransport()) as server:
        seconds, nanoseconds = frame.source_stamp
        result = server.calibration(frame.optical_frame, seconds, nanoseconds)
    return result["camera"], rigid_transform(result["base_from_camera"])

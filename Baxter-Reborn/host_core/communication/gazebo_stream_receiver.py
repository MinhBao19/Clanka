from __future__ import annotations

import socket
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import cv2
import numpy as np
import yaml


class GazeboStreamReceiver:
    """Receive JPEG-compressed Gazebo frames over UDP."""

    def __init__(self, config_path: str | Path) -> None:
        self.config = self._load_config(config_path)

        self.enabled = bool(self.config["enabled"])
        self.host = str(self.config["host"])
        self.port = int(self.config["port"])
        self.buffer_size = int(self.config["buffer_size"])

        self.socket: Optional[socket.socket] = None
        self.thread: Optional[threading.Thread] = None
        self.running = False

        self.latest_frame: Optional[np.ndarray] = None
        self.lock = threading.Lock()

    @staticmethod
    def _load_config(config_path: str | Path) -> Dict[str, Any]:
        path = Path(config_path)

        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError("Perception configuration must contain a YAML mapping.")

        visualization = config.get("visualization")

        if not isinstance(visualization, dict):
            raise KeyError("Missing required configuration section: visualization")

        dashboard = visualization.get("dashboard")

        if not isinstance(dashboard, dict):
            raise KeyError("Missing required configuration section: visualization.dashboard")

        gazebo = dashboard.get("gazebo")

        if not isinstance(gazebo, dict):
            raise KeyError("Missing required configuration section: visualization.dashboard.gazebo")

        for key in ("enabled", "host", "port", "buffer_size"):
            if key not in gazebo:
                raise KeyError(f"Missing required configuration setting: visualization.dashboard.gazebo.{key}")

        return gazebo

    def start(self) -> None:
        if not self.enabled or self.running:
            return

        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind((self.host, self.port))
        self.socket.settimeout(0.2)

        self.running = True

        self.thread = threading.Thread(target=self._receive_loop, name="gazebo-stream", daemon=True)
        self.thread.start()

    def _receive_loop(self) -> None:
        while self.running:
            try:
                payload, _ = self.socket.recvfrom(self.buffer_size)
            except socket.timeout:
                continue
            except OSError:
                break

            encoded = np.frombuffer(payload, dtype=np.uint8)
            frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

            if frame is None:
                continue

            with self.lock:
                self.latest_frame = frame

    def get_frame(self) -> Optional[np.ndarray]:
        with self.lock:
            if self.latest_frame is None:
                return None

            return self.latest_frame.copy()

    def close(self) -> None:
        self.running = False

        if self.socket is not None:
            self.socket.close()
            self.socket = None

        if self.thread is not None:
            self.thread.join(timeout=1.0)
            self.thread = None
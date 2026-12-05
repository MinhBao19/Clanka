from __future__ import annotations

import socket
import time
from pathlib import Path
from typing import Any, Dict

import yaml


class UdpSender:
    """Generic UDP sender configured entirely from network.yaml."""

    def __init__(self, config_path: str | Path) -> None:
        self.config = self._load_config(config_path)

        self.host = str(self.config["host"])
        self.port = int(self.config["port"])
        self.max_fps = float(self.config["max_fps"])

        if self.max_fps <= 0.0:
            raise ValueError("network.udp.max_fps must be > 0.")

        self.minimum_interval = 1.0 / self.max_fps
        self.last_send_time = 0.0
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    @staticmethod
    def _load_config(config_path: str | Path) -> Dict[str, Any]:
        path = Path(config_path)

        if not path.exists():
            raise FileNotFoundError(f"Network configuration file does not exist: {path}")

        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError("Network configuration must contain a YAML mapping.")

        network = config.get("network")

        if not isinstance(network, dict):
            raise KeyError("Missing required configuration section: network")

        udp = network.get("udp")

        if not isinstance(udp, dict):
            raise KeyError("Missing required configuration section: network.udp")

        for key in ("host", "port", "max_fps"):
            if key not in udp:
                raise KeyError(f"Missing required configuration setting: network.udp.{key}")

        return udp

    def send(self, payload: str) -> bool:
        now = time.monotonic()

        if now - self.last_send_time < self.minimum_interval:
            return False

        self.socket.sendto(payload.encode("utf-8"), (self.host, self.port))
        self.last_send_time = now

        return True

    def close(self) -> None:
        self.socket.close()
"""Serve the local Baxter simulation controller."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import mkdtemp

from motion.__main__ import VIEWER
from reasoning.__main__ import HERE as REASONING_DIR, MAX_REQUEST_BYTES, load_provider_env

from .session import ControllerSession


HERE = Path(__file__).resolve().parent
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
RECORDING = re.compile(r"/recordings/(\d{6,})/(trajectory\.(?:rrd|rbl))", re.ASCII)


class ControllerHandler(BaseHTTPRequestHandler):
    def _headers(self, status, content_type, size):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(size))
        self.send_header("Cache-Control", "no-store")

    def _send_json(self, status, payload):
        data = json.dumps(payload, allow_nan=False).encode()
        self._headers(status, "application/json; charset=utf-8", len(data))
        self.end_headers()
        self.wfile.write(data)

    def _send_file(self, path, content_type, *, filename=None):
        try:
            source = path.open("rb")
        except FileNotFoundError:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found."})
            return
        with source:
            self._headers(HTTPStatus.OK, content_type, os.fstat(source.fileno()).st_size)
            if filename is not None:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            shutil.copyfileobj(source, self.wfile)

    def _local_request(self):
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in hosts and (origin is None or origin in {f"http://{h}" for h in hosts}):
            return True
        self._send_json(HTTPStatus.FORBIDDEN, {"error": "Use the local controller URL."})
        return False

    def do_GET(self):
        if not self._local_request():
            return
        controller = self.server.controller
        if self.path == "/api/state":
            self._send_json(HTTPStatus.OK, controller.state)
        elif self.path in ASSETS:
            name, content_type = ASSETS[self.path]
            self._send_file(HERE / name, content_type)
        elif match := RECORDING.fullmatch(self.path):
            revision, name = match.groups()
            self._send_file(controller.output_dir / revision / name, "application/octet-stream",
                            filename=f"clanka-{revision}-{name}")
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Route not found."})

    def _read_payload(self):
        if self.headers.get_content_type() != "application/json":
            raise ValueError("Send a JSON request.")
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ValueError("Invalid Content-Length.") from None
        if not 0 < size <= MAX_REQUEST_BYTES:
            raise ValueError(f"Request size must be between 1 and {MAX_REQUEST_BYTES} bytes.")
        try:
            data = json.loads(self.rfile.read(size))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise ValueError("The request body must be valid JSON.") from None
        if not isinstance(data, dict) or type(data.get("revision")) is not int:
            raise ValueError("Include the current scene revision.")
        return data

    def do_POST(self):
        if not self._local_request():
            return
        controller = self.server.controller
        operation = {"/api/scene": controller.edit, "/api/run": controller.run}.get(self.path)
        if operation is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Route not found."})
            return
        try:
            payload = self._read_payload()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        if not controller.operations.acquire(blocking=False):
            self._send_json(HTTPStatus.CONFLICT, {"error": "The controller is busy.", "state": controller.state})
            return
        try:
            if payload["revision"] != controller.state["revision"]:
                status = HTTPStatus.CONFLICT
                response = {"error": "The scene changed. Review it and retry.", "state": controller.state}
            else:
                status = HTTPStatus.OK
                response = operation(payload)
        except ValueError as exc:
            status, response = HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        except (OSError, RuntimeError) as exc:
            status, response = HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)}
        finally:
            controller.operations.release()
        self._send_json(status, response)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8775)
    parser.add_argument("--scene", type=Path, default=REASONING_DIR / "demo_scene.json")
    parser.add_argument("--output-dir", type=Path, default=Path("recordings/interface"))
    parser.add_argument("--arm", choices=("right", "left"), default="right")
    delivery = parser.add_mutually_exclusive_group()
    delivery.add_argument("--connect", help="stream to an existing Rerun proxy URL")
    delivery.add_argument("--record-only", action="store_true", help="write recordings without a viewer")
    args = parser.parse_args(argv)

    try:
        load_provider_env()
        scene = json.loads(args.scene.read_text(encoding="utf-8"))
        with ThreadingHTTPServer(("127.0.0.1", args.port), ControllerHandler) as server:
            connect = args.connect
            if not args.record_only and connect is None and (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
                connect = subprocess.check_output([VIEWER, "--ensure"], text=True, timeout=45).strip()
            args.output_dir.mkdir(parents=True, exist_ok=True)
            output_dir = Path(mkdtemp(prefix="session-", dir=args.output_dir))
            server.controller = ControllerSession(scene, arm=args.arm, output_dir=output_dir, connect_url=connect)
            print(f"Baxter controller at http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"interface: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

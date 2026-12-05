"""Serve the local Baxter simulation controller."""

import argparse
import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
from contextlib import closing
from http import HTTPStatus
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from reasoning.__main__ import HERE as REASONING_DIR, MAX_REQUEST_BYTES, load_provider_env

from . import BLUEPRINT_NAME, RECORDING_NAME
from .lifecycle import BackendProcess, watch_panel


HERE = Path(__file__).resolve().parent
VIEWER = HERE.parent / "tools" / "rerun" / "view.sh"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/window": ("window.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
RECORDING_ROUTE = re.compile(r"/recordings/(?:(?P<id>[1-9][0-9]{0,8})/)?(?P<name>controller\.(?:rrd|rbl))")
BACKEND_WRITES = {
    "/api/scene": "edit", "/api/run": "run", "/api/animate": "animate", "/api/recordings": "new_recording",
    "/api/hardware/preview": "hardware_preview", "/api/hardware/execute": "hardware_execute",
    "/api/hardware/stop": "hardware_stop", "/api/hardware/align": "align_simulation",
    "/api/scene/source": "select_source",
}
STOPPED_STATE = {
    "revision": -1, "running": False, "backend_running": False, "backend_pid": None,
    "simulation_running": False, "simulation_pid": None, "models": [], "primitives": [], "composed_actions": [],
    "scene": {"frame_id": "", "objects": []}, "rerun": {"live": False, "recordings": []},
    "last_event": {"kind": "backend", "status": "stopped", "message": "Backend stopped."},
}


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

    def _send_file(self, path, content_type, *, filename=None, fallback=None):
        try:
            source = path.open("rb")
        except FileNotFoundError:
            if fallback is not None:
                return self._send_file(fallback, content_type, filename=filename)
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found."})
            return
        with source:
            self._headers(HTTPStatus.OK, content_type, os.fstat(source.fileno()).st_size)
            if filename is not None:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            shutil.copyfileobj(source, self.wfile)

    def _send_asset(self):
        name, content_type = ASSETS[self.path]
        source = HERE / name
        if name in {"app.js", "style.css"}:
            built = HERE / "build" / name
            try:
                metadata = built.stat()
                if stat.S_ISREG(metadata.st_mode) and metadata.st_mtime_ns >= source.stat().st_mtime_ns:
                    return self._send_file(built, content_type, fallback=source)
            except FileNotFoundError:
                pass
        return self._send_file(source, content_type)

    def _send_recording(self, controller, recording_id):
        # The live file gets its manifest when the stream closes. Finalize a
        # downloadable copy while the viewer and file keep the same recording.
        with TemporaryDirectory(prefix="clanka-download-") as directory:
            prefix = Path(directory) / "snapshot.rrd"
            snapshot = Path(directory) / RECORDING_NAME
            env = os.environ.copy()
            cli = Path(sys.executable).with_name("rerun")
            if not env.get("RERUN_CLI") and os.access(cli, os.X_OK):
                env["RERUN_CLI"] = str(cli)
            try:
                with controller.recording_snapshot(recording_id) as (source, size), prefix.open("wb") as frozen:
                    number = Path(source.name).parent.name
                    while size:
                        chunk = source.read(min(size, 1024 * 1024))
                        if not chunk:
                            raise OSError("The recording ended before the snapshot was complete.")
                        frozen.write(chunk)
                        size -= len(chunk)
                viewer = [sys.executable, "-m", "rerun"] if sys.platform == "win32" else [VIEWER]
                subprocess.run(
                    [*viewer, "rrd", "merge", prefix, "-o", snapshot],
                    env=env, check=True, capture_output=True,
                )
            except FileNotFoundError:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Recording not found."})
                return
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                self.log_error("Rerun download failed: %s", exc)
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Could not prepare the Rerun recording."})
                return
            self._send_file(snapshot, "application/octet-stream", filename=f"clanka-{number}.rrd")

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
            self._send_json(HTTPStatus.OK, controller.view_state())
        elif self.path in ASSETS:
            self._send_asset()
        elif recording := RECORDING_ROUTE.fullmatch(self.path):
            recording_id = int(recording["id"]) if recording["id"] else None
            if recording["name"] == RECORDING_NAME:
                self._send_recording(controller, recording_id)
            else:
                try:
                    path = controller.recording_file(BLUEPRINT_NAME, recording_id)
                except FileNotFoundError:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Recording not found."})
                else:
                    self._send_file(path, "application/octet-stream", filename=f"clanka-{path.parent.name}.rbl")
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
        operation = BACKEND_WRITES.get(self.path)
        if operation is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Route not found."})
            return
        try:
            payload = self._read_payload()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        if operation == "hardware_stop":
            self._send_json(HTTPStatus.OK, controller.hardware_stop(payload))
            return
        if not controller.operations.acquire(blocking=False):
            self._send_json(HTTPStatus.CONFLICT, {"error": "The controller is busy.", "state": controller.state})
            return
        try:
            if controller.state["running"]:
                status = HTTPStatus.CONFLICT
                response = {"error": "A motion is running.", "state": controller.state}
            elif payload["revision"] != controller.state["revision"]:
                status = HTTPStatus.CONFLICT
                response = {"error": "The scene changed. Review it and retry.", "state": controller.state}
            elif (operation in ("run", "animate", "hardware_preview", "hardware_execute")
                  and not controller.state["simulation_running"]):
                status = HTTPStatus.CONFLICT
                response = {"error": "Restart the backend to run a command.", "state": controller.state}
            else:
                status = HTTPStatus.OK
                response = getattr(controller, operation)(payload)
        except ValueError as exc:
            status, response = HTTPStatus.BAD_REQUEST, {"error": str(exc), "state": controller.state}
        except (OSError, RuntimeError) as exc:
            status, response = HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc), "state": controller.state}
        finally:
            controller.operations.release()
        self._send_json(status, response)


class PanelHandler(ControllerHandler):
    """Serve the panel and route its requests to the current backend."""

    def _proxy(self, port, path, payload=None):
        with closing(HTTPConnection("127.0.0.1", port, timeout=65)) as connection:
            try:
                if payload is None:
                    connection.request("GET", path)
                else:
                    connection.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
                response = connection.getresponse()
            except (OSError, HTTPException):
                if self.server.backend.port != port:
                    self._send_json(HTTPStatus.CONFLICT, {"error": "Backend stopped.", "state": STOPPED_STATE})
                else:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": "Could not reach the backend."})
                return
            self._headers(response.status, response.headers["Content-Type"], response.headers["Content-Length"])
            if disposition := response.headers.get("Content-Disposition"):
                self.send_header("Content-Disposition", disposition)
            self.end_headers()
            try:
                shutil.copyfileobj(response, self.wfile)
            except (OSError, HTTPException):
                self.close_connection = True

    def do_GET(self):
        if not self._local_request():
            return
        if self.path in ASSETS:
            self._send_asset()
        elif self.path == "/api/state" or RECORDING_ROUTE.fullmatch(self.path):
            if port := self.server.backend.port:
                self._proxy(port, self.path)
            elif self.path == "/api/state":
                self._send_json(HTTPStatus.OK, STOPPED_STATE)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Recording not found."})
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Route not found."})

    def do_POST(self):
        if not self._local_request():
            return
        if self.path != "/api/backend" and self.path not in BACKEND_WRITES:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Route not found."})
            return
        try:
            payload = self._read_payload()
            if self.path == "/api/backend":
                running = payload.get("running")
                if type(running) is not bool:
                    raise ValueError("Specify whether to start or stop the backend.")
                port = self.server.backend.set_running(running)
                if port is None:
                    self._send_json(HTTPStatus.OK, STOPPED_STATE)
                else:
                    self._proxy(port, "/api/state")
            elif port := self.server.backend.port:
                self._proxy(port, self.path, payload)
            else:
                self._send_json(HTTPStatus.CONFLICT, {"error": "Start the backend first.", "state": STOPPED_STATE})
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except (OSError, RuntimeError) as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8775)
    parser.add_argument("--scene", type=Path, help="Starting scene (default: tabletop demo)")
    parser.add_argument("--output-dir", type=Path, default=Path("recordings/interface"))
    parser.add_argument("--arm", choices=("right", "left"), default="right")
    hardware_mode = parser.add_mutually_exclusive_group()
    hardware_mode.add_argument("--hardware-calibration", type=Path, help="Measured tabletop calibration JSON")
    hardware_mode.add_argument("--demo-arm-udp", action="store_true",
                               help="Enable explicit replay of a saved simulation on Baxter over UDP")
    hardware_mode.add_argument("--simulation-only", action="store_true", help="Show simulation controls only")
    parser.add_argument("--hardware-agent-port", type=int, default=8766, help="Local Baxter ROS agent tunnel port")
    parser.add_argument("--backend", type=int, metavar="PANEL_PID", help=argparse.SUPPRESS)
    parser.add_argument(
        "--window", action=argparse.BooleanOptionalAction, default=None,
        help="open a compact Firefox window (default on graphical desktops)",
    )
    delivery = parser.add_mutually_exclusive_group()
    delivery.add_argument("--connect", help="stream to an existing Rerun proxy URL")
    delivery.add_argument("--record-only", action="store_true", help="write recordings without a viewer")
    args = parser.parse_args(argv)
    args.demo_arm_udp = not (args.hardware_calibration or args.simulation_only)
    if args.hardware_calibration and args.scene is None:
        parser.error("--hardware-calibration requires a measured --scene file")
    if not 1 <= args.hardware_agent_port <= 65535:
        parser.error("--hardware-agent-port must be in 1–65535")
    args.scene = args.scene or REASONING_DIR / "demo_scene.json"

    try:
        if args.backend is not None or sys.platform == "win32":
            if args.backend is not None and sys.platform != "win32":
                watch_panel(args.backend)
            from .hardware import Calibration
            from .session import ControllerSession

            load_provider_env()
            scene = json.loads(args.scene.read_text(encoding="utf-8"))
            calibration = Calibration.load(args.hardware_calibration) if args.hardware_calibration else None
            args.output_dir.mkdir(parents=True, exist_ok=True)
            output_dir = Path(mkdtemp(prefix="session-", dir=args.output_dir))
            with (ThreadingHTTPServer(("127.0.0.1", args.port), ControllerHandler) as server,
                  closing(ControllerSession(scene, arm=args.arm, output_dir=output_dir,
                                            connect_url=args.connect, calibration=calibration,
                                            hardware_port=args.hardware_agent_port,
                                            demo_arm_udp=args.demo_arm_udp,
                                            backend_restartable=sys.platform != "win32")) as controller):
                server.controller = controller
                print(f"Baxter controller at http://127.0.0.1:{server.server_port}/", flush=True)
                server.serve_forever()
            return 0

        graphical = bool(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))
        connect = args.connect
        if not args.record_only and connect is None and graphical:
            connect = subprocess.check_output([VIEWER, "--ensure"], text=True, timeout=45).strip()
        with (ThreadingHTTPServer(("127.0.0.1", args.port), PanelHandler) as server,
              closing(BackendProcess(args, connect)) as backend):
            server.backend = backend
            backend.set_running(True)
            print(f"Baxter controller at http://127.0.0.1:{server.server_port}/", flush=True)
            open_window = args.window if args.window is not None else graphical and not args.record_only
            window = None
            try:
                if open_window:
                    try:
                        from .firefox import open_controller_window

                        window = open_controller_window(server.server_port)
                    except OSError as exc:
                        print(f"interface: could not open Firefox: {exc}", file=sys.stderr)
                server.serve_forever()
            finally:
                if window is not None and window.poll() is None:
                    window.terminate()
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"interface: {exc}", file=sys.stderr)
        return 1
    return 0


def _interrupt(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, _interrupt)
    raise SystemExit(main())

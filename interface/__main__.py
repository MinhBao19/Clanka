"""Serve the local Baxter simulation controller."""

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
from contextlib import closing
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

from motion.__main__ import VIEWER
from reasoning.__main__ import HERE as REASONING_DIR, MAX_REQUEST_BYTES, load_provider_env

from .firefox import open_controller_window
from .session import BLUEPRINT_NAME, RECORDING_NAME, ControllerSession


HERE = Path(__file__).resolve().parent
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/window": ("window.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
RECORDING_ROUTE = re.compile(r"/recordings/(?:(?P<id>[1-9][0-9]{0,8})/)?(?P<name>controller\.(?:rrd|rbl))")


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
                subprocess.run(
                    [VIEWER, "rrd", "merge", prefix, "-o", snapshot],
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
            self._send_json(HTTPStatus.OK, controller.state)
        elif self.path in ASSETS:
            name, content_type = ASSETS[self.path]
            self._send_file(HERE / name, content_type)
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
        operation = {
            "/api/scene": controller.edit, "/api/run": controller.run,
            "/api/recordings": controller.new_recording,
            "/api/simulation": controller.set_simulation,
        }.get(self.path)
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
            if controller.state["running"] and self.path != "/api/simulation":
                status = HTTPStatus.CONFLICT
                response = {"error": "A simulation is running.", "state": controller.state}
            elif payload["revision"] != controller.state["revision"]:
                status = HTTPStatus.CONFLICT
                response = {"error": "The scene changed. Review it and retry.", "state": controller.state}
            elif self.path == "/api/run" and not controller.state["simulation_running"]:
                status = HTTPStatus.CONFLICT
                response = {"error": "Start the simulator before running a command.", "state": controller.state}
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
    parser.add_argument(
        "--window", action=argparse.BooleanOptionalAction, default=None,
        help="open a compact Firefox window (default on graphical desktops)",
    )
    delivery = parser.add_mutually_exclusive_group()
    delivery.add_argument("--connect", help="stream to an existing Rerun proxy URL")
    delivery.add_argument("--record-only", action="store_true", help="write recordings without a viewer")
    args = parser.parse_args(argv)

    try:
        load_provider_env()
        scene = json.loads(args.scene.read_text(encoding="utf-8"))
        with ThreadingHTTPServer(("127.0.0.1", args.port), ControllerHandler) as server:
            graphical = bool(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"))
            connect = args.connect
            if not args.record_only and connect is None and graphical:
                connect = subprocess.check_output([VIEWER, "--ensure"], text=True, timeout=45).strip()
            args.output_dir.mkdir(parents=True, exist_ok=True)
            output_dir = Path(mkdtemp(prefix="session-", dir=args.output_dir))
            with closing(ControllerSession(scene, arm=args.arm, output_dir=output_dir, connect_url=connect)) as controller:
                server.controller = controller
                print(f"Baxter controller at http://127.0.0.1:{server.server_port}/", flush=True)
                open_window = args.window if args.window is not None else graphical and not args.record_only
                window = None
                try:
                    if open_window:
                        try:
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

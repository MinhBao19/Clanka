"""Run the Baxter task planner or its local tabletop demo."""

import argparse
import json
import os
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


HERE = Path(__file__).resolve().parent
DEMO_COMMAND = "Move the glass to the coffee coaster."
ENV_KEYS = {"TYPESAFE_API_KEY", "TYPESAFE_BASE_URL", "TYPESAFE_JEV_MODEL"}
MAX_REQUEST_BYTES = 64 * 1024


def load_jev_env() -> None:
    """Read only Jev settings from the checkout's dotenv file."""
    path = HERE.parent / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        name, separator, value = line.strip().removeprefix("export ").partition("=")
        name = name.strip()
        if not separator or name not in ENV_KEYS or name in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if value:
            os.environ[name] = value


def plan_request(scene, command, mode) -> dict:
    from .planner import plan

    if mode == "offline":
        from .offline import offline_choose

        choose = offline_choose
    elif mode == "jev":
        from .jev import JevChooser

        choose = JevChooser()
    else:
        raise ValueError("mode must be offline or jev")
    result = plan(scene, command, choose)
    result["command"] = command.strip()
    result["mode"] = mode
    return result


class DemoHandler(BaseHTTPRequestHandler):
    def send_payload(self, status: HTTPStatus, content_type: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status: HTTPStatus, data: dict) -> None:
        payload = json.dumps(data, allow_nan=False).encode()
        self.send_payload(status, "application/json; charset=utf-8", payload)

    def do_GET(self) -> None:
        if self.path == "/":
            self.send_payload(HTTPStatus.OK, "text/html; charset=utf-8", (HERE / "demo.html").read_bytes())
        elif self.path == "/api/demo":
            self.send_json(HTTPStatus.OK, {
                "scene": json.loads((HERE / "demo_scene.json").read_text()),
                "command": DEMO_COMMAND,
                "jev_available": bool(os.environ.get("TYPESAFE_API_KEY")),
            })
        else:
            self.send_json(HTTPStatus.NOT_FOUND, {"status": "error", "message": "Route not found."})

    def do_POST(self) -> None:
        if self.path != "/api/plan":
            self.send_json(HTTPStatus.NOT_FOUND, {"status": "error", "message": "Route not found."})
            return

        # The loopback server can use a local Jev credential. Accept only
        # same-origin browser calls with a JSON request body.
        port = self.server.server_port
        origins = {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if (self.headers.get("Host") not in hosts
                or self.headers.get("Origin") not in origins | {None}):
            self.send_json(HTTPStatus.FORBIDDEN, {"status": "error", "message": "Use the local demo URL."})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_REQUEST_BYTES:
                raise ValueError("request body must be between 1 and 65536 bytes")
            if self.headers.get_content_type() != "application/json":
                raise ValueError("request body must be JSON")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict) or "scene" not in payload or "command" not in payload:
                raise ValueError("expected a scene and command")
            result = plan_request(payload["scene"], payload["command"], payload.get("mode", "offline"))
        except ValueError as exc:
            self.send_json(HTTPStatus.BAD_REQUEST, {"status": "error", "message": str(exc)})
        except RuntimeError as exc:
            self.send_json(HTTPStatus.BAD_GATEWAY, {"status": "error", "message": str(exc)})
        else:
            self.send_json(HTTPStatus.OK, result)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    solve = commands.add_parser("plan", help="return a JSON action sequence")
    solve.add_argument("--scene", type=Path, default=HERE / "demo_scene.json")
    solve.add_argument("--command", default=DEMO_COMMAND)
    solve.add_argument("--mode", choices=("jev", "offline"), default="jev")
    serve = commands.add_parser("serve", help="serve the tabletop demo on loopback")
    serve.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    try:
        load_jev_env()
        if args.operation == "plan":
            scene = json.loads(args.scene.read_text())
            result = plan_request(scene, args.command, args.mode)
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0 if result["status"] == "success" else 1

        with ThreadingHTTPServer(("127.0.0.1", args.port), DemoHandler) as server:
            print(f"Tabletop demo available at http://127.0.0.1:{server.server_port}/", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"reasoning: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Open the compact controller from its desktop launcher."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, build_opener


ROOT = Path(__file__).resolve().parents[2]


def controller_ready(port, opener):
    try:
        with opener.open(f"http://127.0.0.1:{port}/api/state", timeout=0.5) as response:
            state = json.load(response)
    except HTTPError as exc:
        exc.close()
        raise RuntimeError(f"Port {port} did not respond as a Clanka controller.") from None
    except URLError as exc:
        if isinstance(exc.reason, ConnectionRefusedError):
            return False
        if isinstance(exc.reason, TimeoutError):
            return None
        raise OSError(f"Could not check the controller on port {port}.") from exc
    except TimeoutError:
        return None
    except (UnicodeDecodeError, ValueError):
        raise RuntimeError(f"Port {port} did not respond as a Clanka controller.") from None
    if not isinstance(state, dict) or not {"revision", "scene", "models", "rerun"} <= state.keys():
        raise RuntimeError(f"Port {port} did not respond as a Clanka controller.")
    return True


def ensure_controller(port, log_path):
    opener = build_opener(ProxyHandler({}))
    ready = controller_ready(port, opener)
    if ready:
        return
    process = None
    if ready is False:
        venv_python = ROOT / ".venv" / "bin" / "python"
        python = str(venv_python) if os.access(venv_python, os.X_OK) else sys.executable
        with log_path.open("ab") as output:
            process = subprocess.Popen(
                [python, "-m", "interface", "--port", str(port), "--no-window"],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    deadline = monotonic() + 55
    while monotonic() < deadline:
        if controller_ready(port, opener):
            return
        if process is not None and process.poll() is not None:
            raise RuntimeError(f"The controller exited during startup. See {log_path}.")
        sleep(0.15)
    raise RuntimeError(f"The controller did not become ready on port {port}. See {log_path}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8775)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    sys.path.insert(0, str(ROOT))
    from interface.firefox import open_controller_window

    state_home = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    directory = state_home / "clanka"
    try:
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (directory / f"controller-{args.port}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            ensure_controller(args.port, directory / f"controller-{args.port}.log")
            window = open_controller_window(args.port)
        return 0 if window is None else window.wait()
    except (OSError, RuntimeError) as exc:
        print(f"Clanka Controller: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

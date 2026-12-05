"""Manage the repository's shared Rerun Viewer."""

import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

HOST = "127.0.0.1"
PORT = 9877
PROXY = f"rerun+http://{HOST}:{PORT}/proxy"
START_TIMEOUT_S = 20
VIEWER_MEMORY_LIMIT = "2GiB"
LIVE_PROXY_LIMIT = "128MiB"
ROOT = Path(__file__).resolve().parents[2]
CLI_COMMANDS = frozenset({
    "-h", "--help", "-V", "--version", "analytics", "auth", "download",
    "dump-puffin", "help", "man", "mcap", "mcp", "reset", "rrd", "server", "servers",
})


def _listening() -> bool:
    try:
        with socket.create_connection((HOST, PORT), timeout=0.2):
            return True
    except OSError:
        return False


def _state_dir() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR") or os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "clanka" / "rerun"


def _native_bin() -> tuple[Path | None, bool]:
    requested = os.environ.get("RERUN_NATIVE_BIN")
    if requested:
        path = Path(requested).expanduser().resolve()
        if not os.access(path, os.X_OK) or not path.is_file():
            raise RuntimeError(f"Patched Rerun viewer is not executable: {path}")
        return path, True
    built = ROOT / "rerun/target/release/extend_viewer_ui"
    return (built if built.is_file() and os.access(built, os.X_OK) else None), False


def _running_native(metadata: Path, native: Path) -> bool:
    try:
        state = json.loads(metadata.read_text())
        if state["native"] != str(native):
            return False
        os.kill(state["pid"], 0)
        return True
    except (OSError, ValueError, TypeError, KeyError):
        return False


def ensure_viewer(cli: Path) -> str:
    state_dir = _state_dir()
    state_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    metadata = state_dir / "viewer.json"
    native, explicit_native = _native_bin()
    with (state_dir / "viewer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if _listening():
            if explicit_native and not _running_native(metadata, native):
                raise RuntimeError(
                    f"A viewer is already listening on {HOST}:{PORT}. "
                    "Close it before switching to the requested patched viewer."
                )
            return PROXY

        log_path = state_dir / "viewer.log"
        args = [str(native)] if native else [
            str(cli), "--bind", HOST, "--port", str(PORT),
            "--memory-limit", VIEWER_MEMORY_LIMIT, "--server-memory-limit", LIVE_PROXY_LIMIT, "--newest-first",
        ]
        # A detached viewer must not inherit the producer's desktop activation request.
        viewer_env = os.environ.copy()
        viewer_env.pop("DESKTOP_STARTUP_ID", None)
        viewer_env.pop("XDG_ACTIVATION_TOKEN", None)
        with log_path.open("w") as log:
            process = subprocess.Popen(
                args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, env=viewer_env,
            )
        deadline = time.monotonic() + START_TIMEOUT_S
        while time.monotonic() < deadline:
            if process.poll() is not None:
                break
            if _listening():
                metadata.write_text(json.dumps({
                    "pid": process.pid,
                    "native": str(native) if native else None,
                }))
                return PROXY
            time.sleep(0.05)

        if process.poll() is None:
            process.terminate()
        raise RuntimeError(f"Rerun viewer failed to open {HOST}:{PORT}. See {log_path}.")


def main(cli: Path, args: list[str]) -> int:
    if args and args[0] in CLI_COMMANDS:
        os.execv(cli, [str(cli), *args])

    if args == ["--ensure"] or not args:
        print(ensure_viewer(cli))
        return 0

    paths = args[1:] if args[0] == "--" else args
    if not paths or any(path.startswith("-") for path in paths):
        raise RuntimeError(
            "Use rerun [RECORDING ...] to stream files to the shared viewer, "
            "or use a Rerun CLI subcommand."
        )
    ensure_viewer(cli)
    # With an explicit port and no --new or --connect, Rerun sends recordings
    # to the viewer already bound to that address instead of opening a window.
    return subprocess.run([str(cli), "--bind", HOST, "--port", str(PORT), "--", *paths]).returncode


if __name__ == "__main__":
    try:
        raise SystemExit(main(Path(sys.argv[1]), sys.argv[2:]))
    except (OSError, RuntimeError) as exc:
        print(f"rerun: {exc}", file=sys.stderr)
        raise SystemExit(1)

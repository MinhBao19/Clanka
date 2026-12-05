"""Checks for the shared desktop Rerun launcher."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
from types import SimpleNamespace

import pytest

from tools.rerun import viewer


def test_parallel_launches_share_one_viewer(tmp_path, monkeypatch):
    with socket.socket() as listener:
        listener.bind((viewer.HOST, 0))
        port = listener.getsockname()[1]
        monkeypatch.setattr(viewer, "PORT", port)
        monkeypatch.setattr(viewer, "PROXY", f"rerun+http://{viewer.HOST}:{port}/proxy")
        monkeypatch.setattr(viewer, "_state_dir", lambda: tmp_path)
        monkeypatch.setattr(viewer, "_native_bin", lambda: (None, False))
        monkeypatch.setenv("DESKTOP_STARTUP_ID", "producer-startup")
        monkeypatch.setenv("XDG_ACTIVATION_TOKEN", "producer-activation")
        monkeypatch.setenv("RERUN_RENDERER", "gl")
        launches = []

        def launch(args, **options):
            launches.append(args)
            assert options["start_new_session"]
            assert "DESKTOP_STARTUP_ID" not in options["env"]
            assert "XDG_ACTIVATION_TOKEN" not in options["env"]
            assert options["env"]["RERUN_RENDERER"] == "gl"
            listener.listen(16)
            return SimpleNamespace(pid=1234, poll=lambda: None)

        monkeypatch.setattr(viewer.subprocess, "Popen", launch)
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(viewer.ensure_viewer, [Path("/viewer")] * 6))

    assert results == [viewer.PROXY] * 6
    assert launches == [["/viewer", "--bind", viewer.HOST, "--port", str(port),
                         "--memory-limit", "2GiB", "--server-memory-limit", "128MiB", "--newest-first"]]
    assert json.loads((tmp_path / "viewer.json").read_text())["pid"] == 1234


def test_requested_patched_viewer_reports_existing_stock_viewer(tmp_path, monkeypatch):
    monkeypatch.setattr(viewer, "_state_dir", lambda: tmp_path)
    monkeypatch.setattr(viewer, "_native_bin", lambda: (Path("/patched"), True))
    monkeypatch.setattr(viewer, "_listening", lambda: True)
    with pytest.raises(RuntimeError, match="Close it before switching"):
        viewer.ensure_viewer(Path("/viewer"))


def test_recording_streams_through_the_fixed_existing_port(monkeypatch):
    ensured = []
    streamed = []
    monkeypatch.setattr(viewer, "ensure_viewer", lambda cli: ensured.append(cli))
    monkeypatch.setattr(
        viewer.subprocess, "run",
        lambda args: streamed.append(args) or SimpleNamespace(returncode=0),
    )

    cli = Path("/viewer")
    assert viewer.main(cli, ["recording.rrd", "blueprint.rbl"]) == 0

    assert ensured == [cli]
    assert streamed == [
        [str(cli), "--bind", viewer.HOST, "--port", str(viewer.PORT), "--", "recording.rrd", "blueprint.rbl"],
    ]


def test_nonviewer_subcommand_bypasses_session(monkeypatch):
    args = []

    def execv(_cli, argv):
        args.extend(argv)
        raise SystemExit

    monkeypatch.setattr(viewer.os, "execv", execv)
    with pytest.raises(SystemExit):
        viewer.main(Path("/viewer"), ["rrd", "verify", "recording.rrd"])
    assert args == ["/viewer", "rrd", "verify", "recording.rrd"]

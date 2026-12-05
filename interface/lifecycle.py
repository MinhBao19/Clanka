"""Run the entire simulation backend as one restartable process group."""

import os
import re
import signal
import subprocess
import sys
from ctypes import CDLL
from selectors import EVENT_READ, DefaultSelector
from threading import Lock, Thread
from time import sleep


STOP_TIMEOUT_S = 4


def die_with_parent(parent_pid, signum):
    if sys.platform != "linux":
        return
    # The process may have been orphaned before it installed the signal.
    if CDLL(None, use_errno=True).prctl(1, int(signum), 0, 0, 0) != 0 or os.getppid() != parent_pid:
        os._exit(1)


def watch_panel(parent_pid):
    # A Start request can spawn the backend from an HTTP thread. Watch the
    # panel PID so returning from that request does not stop the backend.
    def watch():
        while os.getppid() == parent_pid:
            sleep(0.25)
        os.kill(os.getpid(), signal.SIGTERM)
        sleep(STOP_TIMEOUT_S)
        os._exit(1)

    Thread(target=watch, name="clanka-panel-watch", daemon=True).start()


class BackendProcess:
    def __init__(self, args, connect_url):
        self._args = [sys.executable, "-m", "interface", "--backend", str(os.getpid()), "--port", "0",
                      "--scene", str(args.scene), "--output-dir", str(args.output_dir), "--arm", args.arm]
        self._args += ["--connect", connect_url] if connect_url else ["--record-only"]
        if args.hardware_calibration:
            self._args += ["--hardware-calibration", str(args.hardware_calibration)]
        elif args.demo_arm_udp:
            self._args.append("--demo-arm-udp")
        else:
            self._args.append("--simulation-only")
        if args.hardware_calibration or args.demo_arm_udp:
            self._args += ["--hardware-agent-port", str(args.hardware_agent_port)]
        self._lock = Lock()
        self._process = None
        self._port = None

    @property
    def port(self):
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return self._port
        return None

    def set_running(self, running):
        with self._lock:
            if self._process is not None and self._process.poll() is not None:
                self._stop()
            if running and self._process is None:
                self._start()
            elif not running:
                self._stop()
            return self._port

    def _start(self):
        self._process = process = subprocess.Popen(
            self._args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True, start_new_session=True,
        )
        try:
            with process.stdout as output, DefaultSelector() as selector:
                selector.register(output, EVENT_READ)
                if not selector.select(timeout=45):
                    raise RuntimeError("The backend did not start in time.")
                line = output.readline()
            match = re.fullmatch(r"Baxter controller at http://127\.0\.0\.1:(\d+)/\n", line)
            if not match:
                raise RuntimeError("The backend exited during startup.")
            self._port = int(match[1])
        except BaseException:
            self._stop()
            raise

    def _stop(self):
        process, self._process = self._process, None
        self._port = None
        if process is None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()

    def close(self):
        self.set_running(False)

"""Run Baxter motion compilation and playback in a stoppable child process."""

from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite
from multiprocessing import get_context
from multiprocessing.connection import wait
from os import getpid
from queue import Empty, Full
from signal import SIGINT, SIGTERM, SIG_IGN, signal
from threading import Event, Lock
from time import monotonic

from motion.kinematics import BaxterKinematics, MotionIKError
from motion.trajectory import compile_trajectory

from .demo_program import prepare_demo
from .lifecycle import die_with_parent

IDLE_INTERVAL = 0.04
BACKPRESSURE_RETRY = 0.01
POLL_INTERVAL = 0.25
START_TIMEOUT = 30.0

_RPC_ERRORS = {cls.__name__: cls for cls in (MotionIKError, ValueError, RuntimeError)}


@dataclass
class _Playback:
    deadlines: tuple[float, ...]
    cursor: int

    def send_due(self, events, now):
        end = bisect_right(self.deadlines, now, lo=self.cursor)
        if end > self.cursor:
            events.put_nowait(("samples", now, self.cursor, end))
            self.cursor = end
        return end == len(self.deadlines)


def _send_error(control, exc):
    kind = next((name for name, cls in _RPC_ERRORS.items() if isinstance(exc, cls)), "RuntimeError")
    control.send((False, (kind, str(exc))))


def _serve(arm, control, events, stop_reader, parent_pid):
    die_with_parent(parent_pid, SIGTERM)
    signal(SIGINT, SIG_IGN)
    # Stop promptly even if the parent has stopped consuming playback events.
    events.cancel_join_thread()
    try:
        try:
            model = BaxterKinematics(arm)
        except Exception as exc:
            _send_error(control, exc)
            return
        control.send((True, None))

        playback = None
        next_emit = monotonic() + IDLE_INTERVAL
        while True:
            ready = wait((control, stop_reader), timeout=max(0., next_emit - monotonic()))
            if stop_reader in ready:
                break
            if control in ready:
                method, args = control.recv()
                try:
                    if playback is not None:
                        raise RuntimeError("The simulator is already playing motion.")
                    if method == "compile":
                        actions, scene, positions, gripper = args
                        result = compile_trajectory(
                            actions, scene, model,
                            initial_positions_rad=positions, initial_gripper_open=gripper,
                            animation_only=True, auto_pickup_arm=True,
                        )
                    elif method == "prepare_demo":
                        plan, scene, snapshot = args
                        result = prepare_demo(plan, scene, model, snapshot)
                    elif method == "play":
                        (times,) = args
                        start = monotonic()
                        playback = _Playback(tuple(start + (time_s - times[0]) for time_s in times), 0)
                        next_emit = playback.deadlines[0]
                        result = None
                    else:
                        raise ValueError(f"Unknown simulation request {method}.")
                    control.send((True, result))
                except Exception as exc:
                    _send_error(control, exc)
                continue

            now = monotonic()
            if now < next_emit:
                continue
            try:
                if playback is None:
                    events.put_nowait(("idle", now))
                elif playback.send_due(events, now):
                    playback = None
            except Full:
                # Idle updates can be skipped. A playback cursor only advances
                # once the event is queued, so the next tick covers the backlog.
                next_emit = now + (IDLE_INTERVAL if playback is None else BACKPRESSURE_RETRY)
            else:
                next_emit = now + IDLE_INTERVAL if playback is None else playback.deadlines[playback.cursor]
    except (EOFError, OSError):
        pass
    finally:
        control.close()
        stop_reader.close()


class SimulationProcess:
    """Start one simulator process and proxy its compilation and clock."""

    def __init__(self, arm: str):
        context = get_context("spawn")
        self._control, child_control = context.Pipe()
        stop_reader, self._stop_writer = context.Pipe(duplex=False)
        self._events = context.Queue(maxsize=16)
        self._closing = Event()
        self._lock = Lock()
        self._close_lock = Lock()
        self._process = context.Process(
            target=_serve, args=(arm, child_control, self._events, stop_reader, getpid()),
            name="clanka-simulator", daemon=True,
        )
        try:
            self._process.start()
        except BaseException:
            self._control.close()
            self._stop_writer.close()
            self._events.close()
            raise
        finally:
            child_control.close()
            stop_reader.close()
        self.pid = self._process.pid
        try:
            self._response(deadline=monotonic() + START_TIMEOUT)
        except BaseException:
            self.close()
            raise

    @property
    def alive(self) -> bool:
        try:
            return self._process.is_alive()
        except ValueError:
            return False

    def _response(self, *, deadline=None):
        while not self._closing.is_set():
            remaining = POLL_INTERVAL if deadline is None else deadline - monotonic()
            if remaining <= 0:
                raise RuntimeError("The simulator process did not start in time.")
            try:
                if self._control.poll(min(POLL_INTERVAL, remaining)):
                    succeeded, value = self._control.recv()
                    if succeeded:
                        return value
                    kind, message = value
                    raise _RPC_ERRORS[kind](message)
            except (EOFError, OSError):
                break
            if not self.alive:
                break
        raise RuntimeError("The simulator process stopped before responding.")

    def _request(self, method, args):
        with self._lock:
            if self._closing.is_set() or not self.alive:
                raise RuntimeError("The simulator process is stopped.")
            try:
                self._control.send((method, args))
            except (EOFError, OSError) as exc:
                raise RuntimeError("The simulator process stopped before receiving the request.") from exc
            return self._response()

    def compile(self, actions, scene, *, initial_positions_rad=None, initial_gripper_open=1.0) -> dict:
        return self._request("compile", (actions, scene, initial_positions_rad, initial_gripper_open))

    def prepare_demo(self, plan, scene, snapshot):
        return self._request("prepare_demo", (plan, scene, snapshot))

    def play(self, samples):
        times = tuple(float(sample["time_s"]) for sample in samples)
        if not times:
            raise ValueError("Playback needs at least one sample.")
        if times[0] < 0 or not all(map(isfinite, times)) or any(a >= b for a, b in zip(times, times[1:])):
            raise ValueError("Playback sample times must be finite, nonnegative and increasing.")
        self._request("play", (times,))

    def read(self, timeout: float = POLL_INTERVAL):
        if not self._closing.is_set():
            try:
                return self._events.get(timeout=timeout)
            except (Empty, EOFError, OSError, ValueError):
                pass
        return None

    def close(self):
        with self._close_lock:
            if self._closing.is_set():
                return
            self._closing.set()
            self._stop_writer.close()
            self._process.join(timeout=1)
            if self.alive:
                self._process.terminate()
                self._process.join(timeout=1)
            if self.alive:
                self._process.kill()
                self._process.join(timeout=1)
            self._control.close()
            self._events.close()
            self._process.close()

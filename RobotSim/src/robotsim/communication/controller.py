"""Single authority for network commands. Trusted local network only."""
from contextlib import contextmanager
from threading import RLock
from time import monotonic
from secrets import token_urlsafe
from math import isfinite

class ControllerManager:
    def __init__(self, engine):
        self.engine = engine
        self.lock = RLock()
        self.sessions = {}
        self.owners = {}

    def register(self, name, robot, timeout=2.0):
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not isfinite(timeout) or not .2 <= timeout <= 30:
            raise ValueError("Invalid timeout")
        with self.lock:
            self.expire()
            self.engine.get_robot(robot)
            if robot in self.owners:
                raise ValueError("Robot already owned")
            token = token_urlsafe(32)
            self.sessions[token] = dict(name=name, robot=robot, timeout=timeout,
                                        deadline=monotonic()+timeout, sequence=-1)
            self.owners[robot] = token
            return {"token": token, "robot": robot, "timeout": timeout}

    def expire(self):
        with self.lock:
            for token, session in list(self.sessions.items()):
                if session["deadline"] <= monotonic():
                    self.release(token)

    def release(self, token):
        with self.lock:
            session = self.sessions.pop(token, None)
            if session is None:
                return
            robot = session["robot"]
            self.owners.pop(robot, None)
            try:
                self.engine.get_robot(robot).hold_position()
            except Exception:
                # Do not allow another controller to continue an unsafe command.
                self.engine.pause() if self.engine.status.value == "running" else None

    def revoke(self, robot):
        with self.lock:
            token = self.owners.get(robot)
            if token:
                self.release(token)

    @contextmanager
    def manual(self, robot=None):
        with self.lock:
            self.expire()
            if (robot is None and self.owners) or robot in self.owners:
                raise ValueError("External controller owns command authority")
            yield

    def list(self):
        with self.lock:
            self.expire()
            return [{"name": s["name"], "robot": s["robot"],
                     "sequence": s["sequence"], "remaining": max(0,s["deadline"]-monotonic())}
                    for s in self.sessions.values()]

    def dispatch(self, token, sequence, operation, values=None, steps=1):
        if type(sequence) is not int or not 0 <= sequence <= 2**53-1:
            raise ValueError("Invalid sequence")
        if type(steps) is not int or not 1 <= steps <= 10000:
            raise ValueError("Invalid step count")
        if values is not None and (not isinstance(values, dict) or len(values) > 256 or any(not isinstance(k, str) or type(v) not in (int, float) or not isfinite(v) for k,v in values.items())):
            raise ValueError("Invalid command values")
        with self.lock:
            self.expire()
            s = self.sessions.get(token)
            if s is None:
                raise ValueError("Invalid or expired session")
            if sequence <= s["sequence"]:
                raise ValueError("Stale sequence")
            robot = self.engine.get_robot(s["robot"])
            with self.engine._lock:
                if operation == "step":
                    if len(self.owners) != 1 or self.engine.status.value == "running":
                        raise ValueError("Lockstep requires exclusive scene ownership and paused physics")
                    self.engine._ensure_healthy()
                    remaining = self.engine._remaining_steps()
                    if remaining is not None and steps > remaining:
                        raise ValueError("Step limit exceeded")
                    if values:
                        robot.set_joint_positions(values)
                    self.engine.step(steps)
                elif operation == "joints":
                    robot.set_joint_positions(values or {})
                elif operation == "actuators":
                    robot.set_actuator_controls(values or {})
                elif operation == "hold":
                    robot.hold_position()
                elif operation not in ("heartbeat", "state"):
                    raise ValueError("Unknown operation")
                state = robot.get_state()
            s["sequence"] = sequence
            s["deadline"] = monotonic()+s["timeout"]
            return {"accepted": True, "sequence": sequence, "robot": s["robot"], "state": state}

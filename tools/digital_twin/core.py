"""ROS-independent arm command validation. Angles are radians, times monotonic."""
import threading

if __package__:
    from .compat import finite
else:
    from compat import finite

JOINTS = tuple(side + '_' + suffix for side in ('left', 'right')
               for suffix in ('s0', 's1', 'e0', 'e1', 'w0', 'w1', 'w2'))
MAX_JOINT_SPEED_RAD_S = 0.2


def positions(values, limits, complete=False):
    if not isinstance(values, dict) or not values or set(values) - set(JOINTS):
        raise ValueError('Only named Baxter arm joints are supported')
    if complete and set(values) != set(JOINTS):
        raise ValueError('Expected all 14 Baxter arm joints')
    result = {}
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError('Joint values must be numbers')
        if not finite(value) or name not in limits:
            raise ValueError('Missing joint limit or non-finite joint value')
        low, high = limits[name]
        if not low <= value <= high:
            raise ValueError('Joint outside URDF limits: ' + name)
        result[name] = float(value)
    return result


class ArmGate:
    """One target, no command queue; faults require an explicit new drive session."""
    def __init__(self, limits, allow_motion=False):
        self.limits = limits
        self.allow_motion = allow_motion
        self.lock = threading.RLock()
        self.actual = {}
        self.feedback_at = self.assembly_at = float('-inf')
        self.cuff = {side: (False, float('-inf')) for side in ('left', 'right')}
        self.enabled = False
        self.assembly_inhibit = 'Baxter assembly is disabled or not ready'
        self.target = None
        self.deadline = float('-inf')
        self.last_output = None
        self.last_tick = None
        self.session = None
        self.arm = None
        self.transport = None
        self.sequence = -1
        self.fault = None

    def feedback(self, values, now):
        values = positions(values, self.limits, complete=True)
        with self.lock:
            self.actual, self.feedback_at = values, now

    def ready(self, now):
        return (bool(self.actual) and now - self.feedback_at < 0.3
                and self.enabled and now - self.assembly_at < 0.3
                and all(not pressed and now - at < 0.3
                        for pressed, at in self.cuff.values()))

    def readiness_issues(self, now):
        issues = []
        if not self.actual:
            issues.append('No valid feedback for all 14 arm joints')
        elif now - self.feedback_at >= 0.3:
            issues.append('/robot/joint_states feedback is stale')
        if now - self.assembly_at >= 0.3:
            issues.append('/robot/state feedback is missing or stale')
        elif not self.enabled:
            issues.append(self.assembly_inhibit)
        for side, (pressed, seen_at) in sorted(self.cuff.items()):
            if now - seen_at >= 0.3:
                issues.append('%s lower-cuff feedback is missing or stale' % side.capitalize())
            elif pressed:
                issues.append('%s lower cuff is pressed or reports an unknown state' % side.capitalize())
        return issues

    def begin(self, session, now, arm=None, transport='http'):
        with self.lock:
            if not self.allow_motion:
                raise ValueError('Agent is running in follow-only mode')
            if not self.ready(now):
                raise ValueError('; '.join(self.readiness_issues(now)))
            if arm not in (None, 'left', 'right'):
                raise ValueError('Choose left or right arm')
            if self.session and (arm is not None or self.arm is not None
                                 or transport == 'udp' or self.transport == 'udp'):
                raise ValueError('Another drive session is active')
            self.stop()
            self.session, self.arm, self.fault = session, arm, None
            self.transport = transport
            self.deadline = now + 0.25 if arm is not None or transport == 'udp' else float('inf')

    def stop(self):
        with self.lock:
            self.session = self.target = None
            self.arm = None
            self.transport = None
            self.sequence = -1
            self.last_output = self.last_tick = None

    def command(self, values, session, now, sequence=None):
        with self.lock:
            if (not session or session != self.session or self.fault or not self.ready(now)
                    or now >= self.deadline):
                raise ValueError('Drive session invalid or robot not ready')
            udp = self.transport == 'udp'
            if udp != (sequence is not None):
                raise ValueError('Command transport does not match the drive session')
            if udp and sequence <= self.sequence:
                raise ValueError('UDP sequence must increase')
            checked = positions(values, self.limits, complete=udp)
            if self.arm and any(not name.startswith(self.arm + '_') for name in checked):
                raise ValueError('Command is outside the armed limb')
            if any(abs(value - self.actual[name]) > 0.25 for name, value in checked.items()):
                raise ValueError('Target exceeds 0.25 rad from measured position; use smaller steps')
            # Partial edits preserve the other arm's current command within this session.
            target = dict(self.target or {n: p for n, p in self.actual.items()
                                         if self.arm is None or n.startswith(self.arm + '_')})
            target.update(checked)
            self.target, self.deadline = target, now + 0.25
            if udp:
                self.sequence = sequence

    def output(self, now):
        with self.lock:
            if not self.session:
                return None
            if not self.ready(now) or now >= self.deadline:
                self.fault = '; '.join(self.readiness_issues(now)) or 'Command watchdog expired'
                self.stop()
                return None
            if self.target is None:
                return None
            previous = self.last_output or self.actual
            if any(abs(previous[n] - self.actual[n]) > 0.2 for n in self.target):
                self.fault = 'Physical tracking error exceeded 0.2 rad'
                self.stop()
                return None
            dt = min(0.02, max(0, now - self.last_tick)) if self.last_tick is not None else 0.02
            step = MAX_JOINT_SPEED_RAD_S * dt
            output = {n: previous[n] + max(-step, min(step, self.target[n] - previous[n]))
                      for n in self.target}
            self.last_output, self.last_tick = output, now
            return output

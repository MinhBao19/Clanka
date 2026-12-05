#!/usr/bin/env python3
"""RobotSim HTTP gateway: explicit UI commands out, measured arm feedback in."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import signal
import threading
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request

if __package__:
    from .core import positions
    from .http_util import OPENER, authorized, call, read_json, reply, token
else:
    from core import positions
    from http_util import OPENER, authorized, call, read_json, reply, token

JOINT_PATH = '/api/v1/robots/baxter/joints'


def local_url(value):
    parsed = urlsplit(value)
    if (parsed.scheme != 'http' or parsed.hostname != '127.0.0.1'
            or parsed.path not in ('', '/') or parsed.query or parsed.fragment
            or parsed.username or parsed.password):
        raise argparse.ArgumentTypeError('Use http://127.0.0.1:PORT; use SSH for remote agents')
    return value.rstrip('/')


class Twin:
    def __init__(self, simulator, agent, secret, allow_motion=True):
        self.simulator, self.agent, self.secret = simulator, agent, secret
        self.allow_motion = allow_motion
        self.lock = threading.RLock()
        self.mode = 'follow'
        self.session = None
        self.target = None
        self.target_at = 0
        self.feedback = None
        self.feedback_at = float('-inf')
        self.error = 'Awaiting physical feedback'
        self.mirrored = 0
        self.instance = None
        self.sequence = None
        self.sequence_at = float('-inf')
        self.startup_pending = allow_motion

    def simulator_call(self, path, body=None):
        # No bearer token is forwarded to the simulator.
        return call(self.simulator, path, '', body)

    def disarm(self, reason=None):
        self.mode, self.session, self.target = 'follow', None, None
        if reason:
            self.error = reason
        try:
            call(self.agent, '/stop', self.secret, {})
        except Exception:
            # Agent's independent command watchdog expires within 250 ms.
            pass

    def set_mode(self, mode):
        with self.lock:
            self.startup_pending = False
            if mode not in ('follow', 'drive'):
                raise ValueError('Mode must be follow or drive')
            self.disarm()
            if mode == 'drive':
                if not self.allow_motion or not self.fresh() or self.error:
                    raise ValueError('Motion permission missing or twin not synchronized')
                response = call(self.agent, '/arm', self.secret, {})
                self.session = response['session']
                self.mode = mode

    def fresh(self):
        return self.feedback is not None and time.monotonic() - self.feedback_at < 0.3

    def command(self, values):
        with self.lock:
            if self.mode != 'drive' or not self.fresh() or self.error:
                raise ValueError('Select drive mode with fresh physical feedback to move hardware')
            values = positions(values, self.feedback['limits'])
            actual = self.feedback['positions']
            if any(abs(v - actual[n]) > 0.25 for n, v in values.items()):
                raise ValueError('Use steps of at most 0.25 rad from the measured pose')
            target = dict(self.target or actual)
            target.update(values)
            # Immediate agent acknowledgement; HTTP success is not a motion-complete signal.
            call(self.agent, '/command', self.secret,
                 {'positions': target, 'session': self.session})
            self.target, self.target_at = target, time.monotonic()

    def tick(self):
        # Keep mode changes, commands and feedback application serialized.
        with self.lock:
            started = time.monotonic()
            try:
                state = call(self.agent, '/state', self.secret)
                age = state.get('feedback_age')
                if age is None or not 0 <= age < 0.2 or time.monotonic() - started >= 0.2:
                    raise ValueError('Physical feedback is stale')
                actual = positions(state['positions'], state['limits'], complete=True)
                if self.instance is not None and state['instance'] != self.instance:
                    raise ValueError('ROS agent restarted; restart gateway before rearming')
                self.instance = state['instance']
                if self.sequence == state['sequence']:
                    if started - self.sequence_at >= 0.2:
                        raise ValueError('ROS feedback stopped updating')
                else:
                    self.sequence = state['sequence']
                    self.sequence_at = started - age
                # These requests go directly to RobotSim, never through command interception.
                # Physics remains active: RobotSim follows measured arm position targets.
                self.simulator_call(JOINT_PATH, {'positions': actual})
                self.feedback, self.feedback_at = state, min(started - age, self.sequence_at)
                self.mirrored += 1
                self.error = None
                if self.startup_pending and state['ready']:
                    # Initial connection may arm, but never rearm after a later fault.
                    self.startup_pending = False
                    response = call(self.agent, '/arm', self.secret, {})
                    self.session = response['session']
                    self.mode = 'drive'
                    state['session'] = self.session
                if self.mode == 'drive':
                    if not state['ready'] or state['session'] != self.session:
                        raise ValueError('Robot inhibited or hardware drive session expired')
                    if self.target is not None:
                        if time.monotonic() - self.target_at > 2:
                            # A slider edit is a short-lived intent, never an endless replay.
                            self.disarm('Digital command expired; select drive again')
                        else:
                            call(self.agent, '/command', self.secret,
                                 {'positions': self.target, 'session': self.session})
            except Exception as error:
                self.disarm(str(error))

    def status(self):
        with self.lock:
            return dict(mode=self.mode, fresh=self.fresh(), error=self.error,
                        mirrored_samples=self.mirrored, allow_motion=self.allow_motion,
                        physical=self.feedback)


def handler_for(twin):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(1)

        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == '/twin/status':
                return reply(self, 200, twin.status())
            if not self.path.startswith('/api/v1/') or '..' in self.path:
                return reply(self, 404, {'error': 'Unknown route'})
            if self.path.startswith('/api/v1/rendering/snapshot'):
                with twin.lock:
                    if not twin.fresh() or twin.error:
                        return reply(self, 503, {'error': twin.error or 'Stale physical feedback'})
            # Binary assets, metadata and rendering snapshots pass through unchanged.
            try:
                with OPENER.open(twin.simulator + self.path, timeout=0.5) as response:
                    data = response.read()
                    content_type = response.headers.get('Content-Type', 'application/octet-stream')
                    if self.path == '/api/v1/robots/baxter/state':
                        with twin.lock:
                            if not twin.fresh() or twin.error:
                                return reply(self, 503, {'error': twin.error or 'Stale physical feedback'})
                            value = json.loads(data)
                            for name, position in twin.feedback['positions'].items():
                                value['state']['joints'][name]['position'] = position
                            value['digital_twin'] = {'mode': twin.mode,
                                'source': 'physical_arm_positions',
                                'bodies_source': 'simulated_physics'}
                            data = json.dumps(value, allow_nan=False).encode()
                    self.send_response(response.status)
                    self.send_header('Content-Type', content_type)
                    self.send_header('Content-Length', str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            except HTTPError as error:
                reply(self, error.code, {'error': str(error)})
            except Exception as error:
                reply(self, 503, {'error': str(error)})

        def do_POST(self):
            try:
                if self.path == '/twin/mode':
                    if not authorized(self, twin.secret):
                        return reply(self, 401, {'error': 'Unauthorized'})
                    twin.set_mode(read_json(self)['mode'])
                    return reply(self, 200, twin.status())
                # Native viewer requests intentionally carry no agent credential.
                # Prevent browser cross-origin form/fetch requests from commanding arms.
                if self.headers.get('Origin') or self.headers.get('Sec-Fetch-Site'):
                    return reply(self, 403, {'error': 'Browser motion requests are disabled'})
                if self.headers.get_content_type() != 'application/json':
                    return reply(self, 415, {'error': 'application/json is required'})
                if self.path == JOINT_PATH:
                    twin.command(read_json(self)['positions'])
                    return reply(self, 200, {'accepted': True, 'source': 'digital',
                                             'feedback_source': 'physical'})
                if self.path == '/api/v1/robots/baxter/interface/command':
                    body = read_json(self)
                    if body.get('operation') == 'hold':
                        with twin.lock:
                            twin.disarm('Hold requested')
                        return reply(self, 200, {'accepted': True})
                # IK and Jacobian are calculations, not motion. Applying solutions
                # still goes through JOINT_PATH and its drive/limit/watchdog checks.
                if self.path in ('/api/v1/robots/baxter/kinematics/ik',
                                 '/api/v1/robots/baxter/kinematics/jacobian'):
                    return reply(self, 200, twin.simulator_call(self.path, read_json(self)))
                reply(self, 403, {'error': 'Operation blocked while connected to physical twin; '
                                   'only arm joints, IK/Jacobian and hold are supported'})
            except (ValueError, KeyError) as error:
                reply(self, 409, {'error': str(error)})
            except Exception as error:
                with twin.lock:
                    twin.disarm(str(error))
                reply(self, 503, {'error': str(error)})

        def do_PUT(self):
            reply(self, 403, {'error': 'Unsupported mutation'})

        do_DELETE = do_PATCH = do_PUT
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulator', type=local_url, default='http://127.0.0.1:8001')
    parser.add_argument('--agent', type=local_url, default='http://127.0.0.1:8766')
    parser.add_argument('--port', type=int, default=8002)
    parser.add_argument('--follow-only', action='store_true', help='Start without physical commands')
    parser.add_argument('--mode', choices=['follow', 'drive'])
    args = parser.parse_args()
    def terminate(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    secret = token()
    if args.mode:
        print(json.dumps(call('http://127.0.0.1:' + str(args.port), '/twin/mode', secret,
                              {'mode': args.mode}, timeout=1), indent=2))
        return
    twin = Twin(args.simulator, args.agent, secret, not args.follow_only)
    server = ThreadingHTTPServer(('127.0.0.1', args.port), handler_for(twin))
    stopped = threading.Event()

    def mirror():
        while not stopped.is_set():
            started = time.monotonic()
            twin.tick()
            stopped.wait(max(0, 0.05 - (time.monotonic() - started)))

    thread = threading.Thread(target=mirror, daemon=True)
    thread.start()
    print('Twin gateway on 127.0.0.1:%d; startup=%s; status: /twin/status' %
          (args.port, 'follow only' if args.follow_only else 'drive when feedback ready'),
          flush=True)
    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        stopped.set()
        thread.join(timeout=2)
        with twin.lock:
            twin.disarm('Gateway stopped')
        server.server_close()


if __name__ == '__main__':
    main()

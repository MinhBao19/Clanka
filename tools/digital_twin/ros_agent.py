#!/usr/bin/env python
"""Run with ROS's system Python (2.7/Kinetic or 3/Noetic), never Rerun's venv."""
import argparse
import signal
import sys
import threading
import time
import uuid
import xml.etree.ElementTree as ET

from core import ArmGate, JOINTS
from compat import BaseHTTPRequestHandler, ThreadingHTTPServer, finite, monotonic
from http_util import authorized, read_json, reply, token


def urdf_limits(xml):
    limits = {}
    for joint in ET.fromstring(xml).findall('joint'):
        if joint.get('name') in JOINTS:
            limit = joint.find('limit')
            limits[joint.get('name')] = (float(limit.get('lower')), float(limit.get('upper')))
    if set(limits) != set(JOINTS) or any(not (finite(a) and finite(b) and a < b)
                                      for a, b in limits.values()):
        raise ValueError('robot_description must provide limits for all 14 Baxter arm joints')
    return limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--follow-only', action='store_true', help='Disable physical commands')
    parser.add_argument('--port', type=int, default=8766)
    args = parser.parse_args()
    def terminate(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    secret = token()
    # Delayed imports let core tests run without ROS or hardware.
    import rospy
    from sensor_msgs.msg import JointState
    from baxter_core_msgs.msg import AssemblyState, DigitalIOState, JointCommand
    rospy.init_node('clanka_digital_twin', anonymous=False, disable_signals=True)
    if rospy.get_param('/use_sim_time', False):
        raise ValueError('Hardware agent requires /use_sim_time=false')
    gate = ArmGate(urdf_limits(rospy.get_param('/robot_description')), not args.follow_only)
    instance = uuid.uuid4().hex
    sequence = [0]

    def joints(msg):
        try:
            with gate.lock:
                gate.feedback({n: p for n, p in zip(msg.name, msg.position) if n in JOINTS},
                              monotonic())
                sequence[0] += 1
        except ValueError as error:
            rospy.logwarn_throttle(5, str(error))

    def assembly(msg):
        with gate.lock:
            gate.enabled = msg.enabled and msg.ready and not msg.stopped and not msg.error
            gate.assembly_at = monotonic()

    def cuff(msg, side):
        with gate.lock:
            # Unknown/non-zero states also inhibit motion.
            gate.cuff[side] = (msg.state != 0, monotonic())

    rospy.Subscriber('/robot/joint_states', JointState, joints, queue_size=1, tcp_nodelay=True)
    rospy.Subscriber('/robot/state', AssemblyState, assembly, queue_size=1, tcp_nodelay=True)
    publishers = {}
    for side in ('left', 'right'):
        rospy.Subscriber('/robot/digital_io/' + side + '_lower_cuff/state', DigitalIOState,
                         cuff, callback_args=side, queue_size=1, tcp_nodelay=True)
        publishers[side] = rospy.Publisher('/robot/limb/' + side + '/joint_command',
                                           JointCommand, queue_size=1, tcp_nodelay=True)

    def publish(values):
        for side, publisher in publishers.items():
            names = [n for n in JOINTS if n.startswith(side + '_')]
            publisher.publish(JointCommand(mode=JointCommand.POSITION_MODE,
                                            names=names, command=[values[n] for n in names]))

    stopped = threading.Event()

    def control():
        was_driving = False
        while not stopped.wait(0.02) and not rospy.is_shutdown():
            with gate.lock:
                now = monotonic()
                output = gate.output(now)
                if output is not None:
                    publish(output)
                elif was_driving and gate.ready(now):
                    # Stop pursuing the previous position target on timeout/disarm.
                    publish(gate.actual)
                was_driving = output is not None

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            BaseHTTPRequestHandler.setup(self)
            self.connection.settimeout(1)

        def log_message(self, *args):
            pass

        def do_GET(self):
            if not authorized(self, secret):
                return reply(self, 401, {'error': 'Unauthorized'})
            if self.path != '/state':
                return reply(self, 404, {'error': 'Unknown route'})
            with gate.lock:
                now = monotonic()
                reply(self, 200, dict(instance=instance, sequence=sequence[0],
                    positions=gate.actual, limits=gate.limits, ready=gate.ready(now),
                    feedback_age=now - gate.feedback_at if gate.actual else None,
                    allow_motion=gate.allow_motion, session=gate.session, fault=gate.fault))

        def do_POST(self):
            if not authorized(self, secret):
                return reply(self, 401, {'error': 'Unauthorized'})
            try:
                body = read_json(self)
                with gate.lock:
                    if self.path == '/arm':
                        session = uuid.uuid4().hex
                        gate.begin(session, monotonic())
                        return reply(self, 200, {'session': session})
                    if self.path == '/stop':
                        gate.stop()
                    elif self.path == '/command':
                        gate.command(body['positions'], body['session'], monotonic())
                    else:
                        return reply(self, 404, {'error': 'Unknown route'})
                reply(self, 200, {'accepted': True})
            except (ValueError, KeyError) as error:
                reply(self, 409, {'error': str(error)})

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    thread = threading.Thread(target=control)
    thread.daemon = True
    thread.start()
    sys.stdout.write('Baxter agent on 127.0.0.1:%d; motion permission=%s; never auto-enables motors\n' %
                     (args.port, not args.follow_only))
    sys.stdout.flush()
    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        with gate.lock:
            was_driving = gate.last_output is not None
            gate.stop()
            if was_driving and gate.ready(monotonic()):
                publish(gate.actual)
        stopped.set()
        thread.join(timeout=1)
        server.server_close()
        rospy.signal_shutdown('Digital twin stopped')


if __name__ == '__main__':
    main()

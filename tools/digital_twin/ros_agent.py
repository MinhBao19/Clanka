#!/usr/bin/env python
"""Run with ROS's system Python (2.7/Kinetic or 3/Noetic), never Rerun's venv."""
import argparse
import json
import signal
import sys
import threading
import uuid
import xml.etree.ElementTree as ET

from baxter_arm import BaxterArm
from core import ArmGate, JOINTS, positions
from compat import BaseHTTPRequestHandler, ThreadingHTTPServer, finite, monotonic
from http_util import authorized, read_json, reply, token
from joint_udp import command_server, port_number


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


class ElectricGripper(object):
    """Track fresh electric end-effector state and acknowledge each command."""
    def __init__(self, publisher, message_type):
        self.publisher = publisher
        self.message_type = message_type
        self.properties = None
        self.state = None
        self.received = float('-inf')
        self.sequence = 0

    def feedback(self, now):
        state, properties = self.state, self.properties
        if (state is None or properties is None or now - self.received >= 0.3
                or properties.ui_type != properties.ELECTRIC_GRIPPER or state.id != properties.id
                or not properties.controls_position or not properties.senses_grip
                or not finite(state.position) or not 0 <= state.position <= 100):
            return None
        return dict(opening=state.position / 100.0,
                    usable=(state.enabled == state.calibrated == state.STATE_TRUE
                            and state.error == state.reverse == state.STATE_FALSE),
                    ready=state.ready == state.STATE_TRUE,
                    moving=state.moving != state.STATE_FALSE,
                    gripping=state.gripping == state.STATE_TRUE,
                    released=state.gripping == state.STATE_FALSE,
                    command=state.command_sender)

    def issues(self, now):
        state, properties = self.state, self.properties
        if state is None or now - self.received >= 0.3:
            return ['End-effector state is missing or stale']
        if properties is None:
            return ['End-effector properties are missing']
        if properties.ui_type != properties.ELECTRIC_GRIPPER:
            return ['The end effector does not identify as an electric gripper']
        if state.id != properties.id:
            return ['Gripper properties and state report different device IDs']
        if not properties.controls_position or not properties.senses_grip:
            return ['The gripper did not report position control and grip sensing']
        if not finite(state.position) or not 0 <= state.position <= 100:
            return ['The gripper position is outside 0-100 percent']
        return ['Gripper %s=%s' % (field, getattr(state, field))
                for field, expected in (('enabled', state.STATE_TRUE), ('calibrated', state.STATE_TRUE),
                                        ('error', state.STATE_FALSE), ('reverse', state.STATE_FALSE))
                if getattr(state, field) != expected]

    def send(self, hardware_id, opening=None):
        self.sequence = self.sequence % 0x7fffffff + 1
        sender = 'clanka_' + uuid.uuid4().hex
        message = self.message_type(
            id=hardware_id, sender=sender, sequence=self.sequence,
            command=self.message_type.CMD_STOP if opening is None else self.message_type.CMD_GO,
            args='' if opening is None else json.dumps({'position': 100.0 * opening}),
        )
        self.publisher.publish(message)
        return sender


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--follow-only', action='store_true', help='Disable physical commands')
    parser.add_argument('--electric-gripper', choices=('left', 'right'), action='append', default=[],
                        help='Enable calibrated electric gripper support on this limb')
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--command-port', type=port_number, help='Enable the joint UDP receiver on this port')
    parser.add_argument('--command-bind', help='IPv4 address for the joint UDP listener (default 127.0.0.1)')
    args = parser.parse_args()
    if args.command_bind and args.command_port is None:
        parser.error('--command-bind requires --command-port')
    def terminate(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    secret = token()
    # Delayed imports let core tests run without ROS or hardware.
    import rospy
    from sensor_msgs.msg import JointState
    from baxter_core_msgs.msg import (AssemblyState, DigitalIOState, EndEffectorCommand,
                                      EndEffectorProperties, EndEffectorState)
    rospy.init_node('clanka_digital_twin', anonymous=False, disable_signals=True)
    if rospy.get_param('/use_sim_time', False):
        raise ValueError('Hardware agent requires /use_sim_time=false')
    gate = ArmGate(urdf_limits(rospy.get_param('/robot_description')), not args.follow_only)
    instance = uuid.uuid4().hex
    sequence = [0]
    grippers = {}
    gripper_command = [None]
    last_joints = [None]
    joint_rejection = [None]

    def joints(msg):
        try:
            with gate.lock:
                gate.feedback({n: p for n, p in zip(msg.name, msg.position) if n in JOINTS},
                              monotonic())
                joint_rejection[0] = None
                sequence[0] += 1
        except ValueError as error:
            with gate.lock:
                joint_rejection[0] = str(error)
            rospy.logwarn_throttle(5, str(error))

    def assembly(msg):
        with gate.lock:
            gate.enabled = msg.enabled and msg.ready and not msg.stopped and not msg.error
            if msg.stopped:
                gate.assembly_inhibit = 'Baxter assembly reports an asserted emergency stop'
            elif msg.error:
                gate.assembly_inhibit = 'Baxter assembly reports a hardware error'
            elif not msg.enabled:
                gate.assembly_inhibit = 'Baxter assembly is disabled'
            else:
                gate.assembly_inhibit = 'Baxter assembly is not ready'
            gate.assembly_at = monotonic()

    def cuff(msg, side):
        with gate.lock:
            # Unknown/non-zero states also inhibit motion.
            gate.cuff[side] = (msg.state != 0, monotonic())

    def gripper_state(msg, gripper):
        with gate.lock:
            gripper.state, gripper.received = msg, monotonic()

    def gripper_properties(msg, gripper):
        with gate.lock:
            gripper.properties = msg

    rospy.Subscriber('/robot/joint_states', JointState, joints, queue_size=1, tcp_nodelay=True)
    rospy.Subscriber('/robot/state', AssemblyState, assembly, queue_size=1, tcp_nodelay=True)
    arms = {}
    if not args.follow_only:
        from baxter_interface import Limb
        arms = {side: BaxterArm(side, Limb(side), gate.limits) for side in ('left', 'right')}
    for side in ('left', 'right'):
        rospy.Subscriber('/robot/digital_io/' + side + '_lower_cuff/state', DigitalIOState,
                         cuff, callback_args=side, queue_size=1, tcp_nodelay=True)
        if side in arms and side in args.electric_gripper:
            name = '/robot/end_effector/' + side + '_gripper/'
            gripper = ElectricGripper(rospy.Publisher(name + 'command', EndEffectorCommand, queue_size=1),
                                      EndEffectorCommand)
            grippers[side] = gripper
            rospy.Subscriber(name + 'state', EndEffectorState, gripper_state,
                             callback_args=gripper, queue_size=1, tcp_nodelay=True)
            rospy.Subscriber(name + 'properties', EndEffectorProperties, gripper_properties,
                             callback_args=gripper, queue_size=1, tcp_nodelay=True)

    def publish(values):
        for arm in arms.values():
            target = {name: values[name] for name in arm.joint_names if name in values}
            if target:
                arm.command_positions(target, gate.actual)

    def halt(now):
        gate.stop()
        output, last_joints[0] = last_joints[0], None
        pending, gripper_command[0] = gripper_command[0], None
        try:
            if output is not None and gate.ready(now):
                publish({name: gate.actual[name] for name in output})
        finally:
            if pending is not None:
                gripper, hardware_id = pending
                gripper.send(hardware_id)

    stopped = threading.Event()

    def control():
        while not stopped.wait(0.02) and not rospy.is_shutdown():
            with gate.lock:
                now = monotonic()
                try:
                    if gate.arm:
                        grip = grippers[gate.arm].feedback(now)
                        if not grip or not grip['usable']:
                            gate.fault = '%s gripper: %s' % (gate.arm, '; '.join(grippers[gate.arm].issues(now)))
                            halt(now)
                    output = gate.output(now)
                    if output is not None:
                        last_joints[0] = output
                        publish(output)
                    elif last_joints[0] is not None or gripper_command[0] is not None:
                        halt(now)
                except Exception as error:
                    gate.fault = 'ROS command failed: ' + str(error)
                    try:
                        halt(now)
                    except Exception as stop_error:
                        rospy.logerr(str(stop_error))

    def arm_drive(body, now):
        transport = body.get('transport', 'http')
        arm = body.get('arm')
        if transport not in ('http', 'udp'):
            raise ValueError('Unknown drive command transport')
        if transport == 'udp':
            if args.command_port is None or arm is not None:
                raise ValueError('UDP requires an enabled receiver and a both-arm lease')
        elif arm is not None:
            if arm not in ('left', 'right') or arm not in grippers or body.get('instance') != instance:
                raise ValueError('The requested Baxter instance and electric gripper are required')
            if not gate.ready(now):
                raise ValueError('; '.join(gate.readiness_issues(now)))
            expected = positions(body['positions'], gate.limits, complete=True)
            if any(abs(gate.actual[name] - value) > 0.02 for name, value in expected.items()):
                raise ValueError('Baxter moved since the preview')
            grip = grippers[arm].feedback(now)
            if (not grip or not grip['usable'] or not grip['ready'] or grip['moving']
                    or not grip['released'] or grip['opening'] < 0.95):
                raise ValueError('The electric gripper must be ready and open')
        elif (gate.session and gate.transport == 'http' and not gate.arm
              and gate.allow_motion and gate.ready(now)):
            halt(now)
        session = uuid.uuid4().hex
        gate.begin(session, now, arm=arm, transport=transport)
        return {'session': session}

    def stop_drive(body, now):
        if (gate.session and (gate.arm or gate.transport == 'udp' or 'session' in body)
                and body.get('session') != gate.session):
            raise ValueError('Drive session changed')
        halt(now)
        return {'accepted': True}

    def command_drive(body, now):
        opening = body.get('gripper_open')
        if opening is not None:
            if not gate.arm or type(opening) not in (int, float) or opening not in (0, 1):
                raise ValueError('Gripper command requires an armed limb and an open or close target')
            gripper = grippers[gate.arm]
            grip = gripper.feedback(now)
            if not grip or not grip['usable'] or not grip['ready'] or grip['moving']:
                raise ValueError('Electric gripper is unavailable or moving')
        gate.command(body['positions'], body['session'], now)
        result = {'accepted': True}
        if opening is not None:
            gripper_command[0] = (gripper, gripper.state.id)
            try:
                result['gripper_command'] = gripper.send(gripper.state.id, opening)
            except Exception:
                gate.fault = 'ROS gripper command failed'
                halt(now)
                raise
        return result

    actions = {'/arm': arm_drive, '/command': command_drive, '/stop': stop_drive}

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
                state = dict(instance=instance, sequence=sequence[0],
                    positions=gate.actual, limits=gate.limits, ready=gate.ready(now),
                    feedback_age=now - gate.feedback_at if gate.actual else None,
                    allow_motion=gate.allow_motion, session=gate.session, fault=gate.fault,
                    readiness_issues=gate.readiness_issues(now), last_joint_rejection=joint_rejection[0],
                    grippers={side: grip.feedback(now) for side, grip in grippers.items()},
                    gripper_issues={side: grip.issues(now) for side, grip in grippers.items()})
            reply(self, 200, state)

        def do_POST(self):
            if not authorized(self, secret):
                return reply(self, 401, {'error': 'Unauthorized'})
            operation = actions.get(self.path)
            if operation is None:
                return reply(self, 404, {'error': 'Unknown route'})
            try:
                body = read_json(self)
                with gate.lock:
                    result = operation(body, monotonic())
            except (ValueError, KeyError) as error:
                return reply(self, 409, {'error': str(error)})
            except Exception as error:
                rospy.logerr(str(error))
                return reply(self, 500, {'error': 'ROS command failed'})
            reply(self, 200, result)

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    thread = threading.Thread(target=control)
    thread.daemon = True
    udp_server = udp_thread = None
    try:
        if args.command_port is not None:
            udp_server = command_server((args.command_bind or '127.0.0.1', args.command_port), gate, secret)
            udp_thread = threading.Thread(target=udp_server.serve_forever, kwargs={'poll_interval': 0.05})
            udp_thread.daemon = True
            udp_thread.start()
            sys.stdout.write('Baxter joint UDP receiver on %s:%d\n' % udp_server.server_address)
        thread.start()
        sys.stdout.write('Baxter agent on 127.0.0.1:%d; motion permission=%s; never auto-enables motors\n' %
                         (server.server_port, not args.follow_only))
        sys.stdout.flush()
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        if udp_thread is not None and udp_thread.is_alive():
            udp_server.shutdown()
            udp_thread.join()
        if udp_server is not None:
            udp_server.server_close()
        stopped.set()
        with gate.lock:
            try:
                halt(monotonic())
            except Exception as error:
                rospy.logerr(str(error))
        if thread.is_alive():
            thread.join(timeout=1)
        server.server_close()
        rospy.signal_shutdown('Digital twin stopped')


if __name__ == '__main__':
    main()

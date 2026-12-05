"""Run agent transports and the watchdog with stubbed Baxter SDK and ROS feedback."""

from collections import defaultdict
from contextlib import contextmanager
import json
import os
import socket
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import ros_agent
from baxter_arm import BaxterArm
from core import JOINTS
from http_util import call
from joint_udp import MAX_PACKET_SIZE, decode, encode
from send_sim_pose import STATE_PATH, check_segment, stream


class LimbStub:
    def __init__(self, side):
        self.side = side
        self.positions = []
        self.speed = []
        self.timeout = []

    def joint_names(self):
        return [name for name in JOINTS if name.startswith(self.side + '_')]

    def set_joint_positions(self, positions, raw=False):
        self.positions.append((dict(positions), raw))

    def set_joint_position_speed(self, speed):
        self.speed.append(speed)

    def set_command_timeout(self, timeout):
        self.timeout.append(timeout)


class EndEffectorCommand(SimpleNamespace):
    CMD_GO = 'go'
    CMD_STOP = 'stop'


class AgentTests(unittest.TestCase):
    def test_limb_adapter_validates_complete_targets_and_bounds_steps(self):
        limb = LimbStub('right')
        current = dict.fromkeys(JOINTS, 0.)
        arm = BaxterArm('right', limb, dict.fromkeys(JOINTS, (-1., 1.)))
        target = dict.fromkeys(limb.joint_names(), 0.)
        for invalid in ({'right_s0': 0.5}, dict(target, left_s0=0.),
                        dict(target, right_s0=float('nan')), dict(target, right_s0=1.1)):
            with self.assertRaises(ValueError):
                arm.command_positions(invalid, current)
        self.assertFalse(limb.positions)
        self.assertFalse(limb.speed)
        self.assertFalse(limb.timeout)

        arm.command_positions(dict(target, right_s0=0.5, right_s1=-0.5), current)
        arm.command_positions(target, current)
        self.assertEqual(limb.positions, [(dict(target, right_s0=0.25, right_s1=-0.25), False),
                                          (target, False)])
        self.assertEqual(limb.speed, [0.20])
        self.assertEqual(limb.timeout, [0.20])

    @contextmanager
    def running_agent(self, *extra_args):
        subscribers = {}
        published = defaultdict(list)
        errors = []
        limbs = {}

        def make_limb(side):
            limbs[side] = LimbStub(side)
            return limbs[side]

        grip = SimpleNamespace(id=42, position=100., STATE_TRUE=1, STATE_FALSE=0,
                               enabled=1, calibrated=1, ready=1, error=0, reverse=0,
                               moving=0, gripping=0, command_sender='')
        props = SimpleNamespace(id=42, ui_type=2, ELECTRIC_GRIPPER=2, controls_position=True, senses_grip=True)

        def subscriber(topic, message_type, callback, callback_args=None, **_):
            subscribers[topic] = (callback, callback_args)

        def publisher(topic, message_type, **_):
            def publish(message):
                published[topic].append(message)
                if isinstance(message, EndEffectorCommand):
                    if message.command == 'go':
                        grip.position = json.loads(message.args)['position']
                        grip.gripping = int(grip.position == 0)
                    grip.command_sender = message.sender
            return SimpleNamespace(publish=publish)

        robot_description = '<robot>' + ''.join('<joint name="%s"><limit lower="-2" upper="2"/></joint>'
                                               % joint for joint in JOINTS) + '</robot>'
        rospy = SimpleNamespace(init_node=lambda *a, **kw: None, Subscriber=subscriber, Publisher=publisher,
                                get_param=lambda key, default=None: robot_description if key == '/robot_description' else default,
                                is_shutdown=lambda: False, signal_shutdown=lambda *_: None,
                                logwarn_throttle=lambda _, msg: errors.append(msg), logerr=errors.append)
        modules = {
            'rospy': rospy,
            'baxter_interface': SimpleNamespace(Limb=make_limb),
            'sensor_msgs.msg': SimpleNamespace(JointState=object),
            'baxter_core_msgs.msg': SimpleNamespace(AssemblyState=object, DigitalIOState=object,
                                                   EndEffectorProperties=object, EndEffectorState=object,
                                                   EndEffectorCommand=EndEffectorCommand),
        }
        server_ready = threading.Event()
        stopped = threading.Event()
        servers = []
        udp_addresses = []
        make_server = ros_agent.ThreadingHTTPServer
        make_udp_server = ros_agent.command_server

        def server_factory(address, handler):
            server = make_server(address, handler)
            servers.append(server)
            server_ready.set()
            return server

        def udp_server_factory(address, gate, secret):
            server = make_udp_server((address[0], 0), gate, secret)
            udp_addresses.append(server.server_address)
            return server

        def feedback():
            feed = {
                '/robot/joint_states': SimpleNamespace(name=JOINTS, position=[0.] * len(JOINTS)),
                '/robot/state': SimpleNamespace(enabled=True, ready=True, stopped=False, error=False),
                '/robot/digital_io/left_lower_cuff/state': SimpleNamespace(state=0),
                '/robot/digital_io/right_lower_cuff/state': SimpleNamespace(state=0),
                '/robot/end_effector/right_gripper/properties': props,
            }
            while not stopped.wait(0.01):
                for topic, value in {**feed, '/robot/end_effector/right_gripper/state': SimpleNamespace(**vars(grip))}.items():
                    if topic not in subscribers:
                        continue
                    callback, side = subscribers[topic]
                    callback(value) if side is None else callback(value, side)

        secret = 'mock-agent-transport-secret-1234567'
        argv = ['ros_agent.py', '--port', '0', '--electric-gripper', 'right', *extra_args]
        with (patch.dict(sys.modules, modules), patch.dict(os.environ, BAXTER_TWIN_TOKEN=secret),
              patch.object(sys, 'argv', argv),
              patch.object(ros_agent, 'signal', SimpleNamespace(signal=lambda *_: None, SIGTERM=15)),
              patch.object(ros_agent, 'ThreadingHTTPServer', server_factory),
              patch.object(ros_agent, 'command_server', udp_server_factory)):
            agent = threading.Thread(target=ros_agent.main, daemon=True)
            agent.start()
            self.assertTrue(server_ready.wait(5))
            server = servers[0]
            node = threading.Thread(target=feedback, daemon=True)
            node.start()
            try:
                base = 'http://127.0.0.1:%d' % server.server_port
                end = time.monotonic() + 2
                while time.monotonic() < end:
                    state = call(base, '/state', secret)
                    if state['ready'] and (not state['allow_motion'] or state['grippers']['right']):
                        break
                    time.sleep(0.02)
                else:
                    self.fail('ROS feedback did not become ready')
                self.assertTrue(all(not limb.positions and not limb.speed for limb in limbs.values()))
                yield SimpleNamespace(base=base, state=state, secret=secret, limbs=limbs,
                                      published=published, udp_addresses=udp_addresses)
                self.assertFalse(errors)
            finally:
                stopped.set()
                node.join()
                server.shutdown()
                agent.join(timeout=3)

    def test_scoped_commands_publish_and_watchdog_stops_electric_gripper(self):
        with self.running_agent() as robot:
            base, secret = robot.base, robot.secret
            state = robot.state
            lease = call(base, '/arm', secret, {'arm': 'right', 'instance': state['instance'],
                                               'positions': state['positions']})['session']
            command = call(base, '/command', secret, {'session': lease, 'positions': {'right_s0': 0.02},
                                                     'gripper_open': 0})['gripper_command']
            time.sleep(0.06)
            state = call(base, '/state', secret)
            self.assertEqual(state['grippers']['right']['command'], command)
            self.assertTrue(state['grippers']['right']['gripping'])
            time.sleep(0.26)
            self.assertIsNone(call(base, '/state', secret)['session'])
            self.assertFalse(robot.limbs['left'].positions)
            right = robot.limbs['right'].positions
            self.assertTrue(any(command['right_s0'] > 0 for command, _ in right))
            self.assertTrue(all(not raw and set(command) == set(robot.limbs['right'].joint_names())
                                for command, raw in right))
            self.assertEqual(right[-1][0], dict.fromkeys(robot.limbs['right'].joint_names(), 0.))
            gripper = robot.published['/robot/end_effector/right_gripper/command']
            self.assertEqual([(message.id, message.command) for message in gripper], [(42, 'go'), (42, 'stop')])
            with self.assertRaises(HTTPError) as rejected:
                call(base, '/command', secret, {'session': lease, 'positions': {'right_s0': 0.02}})
            self.assertEqual(rejected.exception.code, 409)

    def test_udp_rejects_unauthenticated_replayed_and_wrong_transport_commands(self):
        with self.running_agent('--command-port', '5007') as robot, socket.socket(type=socket.SOCK_DGRAM) as sock:
            sock.connect(robot.udp_addresses[0])
            sock.settimeout(0.05)
            base, secret = robot.base, robot.secret
            pose = dict(robot.state['positions'], right_s0=0.05, left_s0=-0.05)
            body = {'session': '0' * 32, 'sequence': 0, 'positions': pose}
            sock.send(encode('invalid secret', body))
            with self.assertRaises(TimeoutError):
                sock.recv(MAX_PACKET_SIZE)
            sock.settimeout(0.15)

            def send(**changes):
                sock.send(encode(secret, dict(body, **changes)))
                return decode(secret, sock.recv(MAX_PACKET_SIZE))

            self.assertFalse(send()['accepted'])
            self.assertTrue(all(not limb.positions for limb in robot.limbs.values()))
            body['session'] = call(base, '/arm', secret, {'transport': 'udp'})['session']
            self.assertTrue(send(sequence=2)['accepted'])
            self.assertIn('increase', send(sequence=2)['error'])
            self.assertIn('increase', send(sequence=1)['error'])
            self.assertIn('all 14', send(sequence=3, positions={'right_s0': 0.02})['error'])
            self.assertTrue(send(sequence=3)['accepted'])
            for path, payload in (('/arm', {}), ('/stop', {}),
                                  ('/command', {'session': body['session'], 'positions': pose})):
                with self.subTest(path=path), self.assertRaises(HTTPError) as rejected:
                    call(base, path, secret, payload)
                self.assertEqual(rejected.exception.code, 409)
                rejected.exception.close()

            time.sleep(0.29)
            self.assertIsNone(call(base, '/state', secret)['session'])
            self.assertFalse(send(sequence=4)['accepted'])
            for side, limb in robot.limbs.items():
                self.assertTrue(any(command[side + '_s0'] * pose[side + '_s0'] > 0
                                    for command, _ in limb.positions))
                self.assertEqual(limb.positions[-1][0], dict.fromkeys(limb.joint_names(), 0.))

    def test_simulator_sender_moves_stub_limbs_then_stops_on_api_failure(self):
        simulator = 'http://127.0.0.1:8001'
        with self.running_agent('--command-port', '5007') as robot:
            samples = iter([0., 0.02, 0.03])

            def read(base, path, secret, body=None):
                if base != simulator:
                    return call(base, path, secret, body)
                self.assertEqual(path, STATE_PATH)
                value = next(samples, None)
                if value is None:
                    raise OSError('Simulator disconnected')
                pose = dict(robot.state['positions'], right_s0=value, left_s0=-value, head_pan=1.)
                return {'source': 'simulation', 'state': {'joints': {
                    name: {'position': angle} for name, angle in pose.items()}}}

            with (patch('send_sim_pose.call', side_effect=read),
                  patch('send_sim_pose.load_model', return_value=self.model_stub()),
                  self.assertRaisesRegex(OSError, 'disconnected')):
                stream(simulator, robot.base, robot.udp_addresses[0], robot.secret)
            self.assertIsNone(call(robot.base, '/state', robot.secret)['session'])
            for side, sign in (('left', -1), ('right', 1)):
                limb = robot.limbs[side]
                self.assertTrue(any(sign * command[side + '_s0'] > 0 for command, _ in limb.positions))
                self.assertEqual(limb.positions[-1][0], dict.fromkeys(limb.joint_names(), 0.))

    def test_sender_releases_lease_when_udp_acknowledgement_is_missing(self):
        with (self.running_agent('--command-port', '5007') as robot,
              socket.socket(type=socket.SOCK_DGRAM) as silent):
            silent.bind(('127.0.0.1', 0))
            with (patch('send_sim_pose.read_pose', return_value=robot.state['positions']),
                  patch('send_sim_pose.load_model', return_value=self.model_stub()),
                  self.assertRaises(TimeoutError)):
                stream('http://127.0.0.1:8001', robot.base, silent.getsockname(), robot.secret)
            self.assertIsNone(call(robot.base, '/state', robot.secret)['session'])
            self.assertTrue(all(not limb.positions for limb in robot.limbs.values()))

    @staticmethod
    def model_stub():
        names = {side: [n for n in JOINTS if n.startswith(side)] for side in ('left', 'right')}
        return SimpleNamespace(joint_names_by_arm=names, self_contact=Mock(return_value=None))

    def test_pose_export_checks_start_alignment_and_intermediate_self_contact(self):
        model = self.model_stub()
        start = dict.fromkeys(JOINTS, 0.)
        target = dict(start, right_s0=0.1)
        with self.assertRaisesRegex(ValueError, 'Align RobotSim'):
            check_segment(model, start, target, starting=True)
        model.self_contact.side_effect = lambda left, right, jaws: (
            ('wrist', 'torso') if 0.04 < right[0] < 0.06 else None)
        with self.assertRaisesRegex(ValueError, 'wrist and torso'):
            check_segment(model, start, target, starting=False)

    def test_follow_only_udp_listener_accepts_no_drive_lease(self):
        with (self.running_agent('--follow-only', '--command-port', '5007') as robot,
              socket.socket(type=socket.SOCK_DGRAM) as sock):
            sock.connect(robot.udp_addresses[0])
            sock.settimeout(0.15)
            body = {'session': '0' * 32, 'sequence': 0, 'positions': robot.state['positions']}
            sock.send(encode(robot.secret, body))
            self.assertFalse(decode(robot.secret, sock.recv(MAX_PACKET_SIZE))['accepted'])
            with self.assertRaises(HTTPError) as rejected:
                call(robot.base, '/arm', robot.secret, {'transport': 'udp'})
            self.assertEqual(rejected.exception.code, 409)
            rejected.exception.close()
            self.assertFalse(robot.limbs)

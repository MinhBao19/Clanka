"""Run the real HTTP agent and watchdog with stubbed ROS publishers and feedback."""

from collections import defaultdict
import json
import os
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import ros_agent
from core import JOINTS
from http_util import call


class JointCommand(SimpleNamespace):
    POSITION_MODE = 1


class EndEffectorCommand(SimpleNamespace):
    CMD_GO = 'go'
    CMD_STOP = 'stop'


class AgentTests(unittest.TestCase):
    def test_scoped_commands_publish_and_watchdog_stops_electric_gripper(self):
        subscribers = {}
        published = defaultdict(list)
        errors = []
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
            'sensor_msgs.msg': SimpleNamespace(JointState=object),
            'baxter_core_msgs.msg': SimpleNamespace(AssemblyState=object, DigitalIOState=object,
                                                   EndEffectorProperties=object, EndEffectorState=object,
                                                   EndEffectorCommand=EndEffectorCommand, JointCommand=JointCommand),
        }
        server_ready = threading.Event()
        stopped = threading.Event()
        servers = []
        make_server = ros_agent.ThreadingHTTPServer

        def server_factory(address, handler):
            server = make_server(address, handler)
            servers.append(server)
            server_ready.set()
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
                    callback, side = subscribers[topic]
                    callback(value) if side is None else callback(value, side)

        secret = 'mock-agent-transport-secret-1234567'
        with (patch.dict(sys.modules, modules), patch.dict(os.environ, BAXTER_TWIN_TOKEN=secret),
              patch.object(sys, 'argv', ['ros_agent.py', '--port', '0', '--electric-gripper', 'right']),
              patch.object(ros_agent, 'signal', SimpleNamespace(signal=lambda *_: None, SIGTERM=15)),
              patch.object(ros_agent, 'ThreadingHTTPServer', server_factory)):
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
                    if state['ready'] and state['grippers']['right']:
                        break
                    time.sleep(0.02)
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
                self.assertFalse(published['/robot/limb/left/joint_command'])
                self.assertTrue(published['/robot/limb/right/joint_command'])
                gripper = published['/robot/end_effector/right_gripper/command']
                self.assertEqual([(message.id, message.command) for message in gripper], [(42, 'go'), (42, 'stop')])
                with self.assertRaises(HTTPError) as rejected:
                    call(base, '/command', secret, {'session': lease, 'positions': {'right_s0': 0.02}})
                self.assertEqual(rejected.exception.code, 409)
                self.assertFalse(errors)
            finally:
                stopped.set()
                node.join()
                server.shutdown()
                agent.join(timeout=3)

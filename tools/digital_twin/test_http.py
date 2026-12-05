"""Exercise native HTTP command routing using loopback servers, no hardware."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request
from unittest.mock import patch

from core import JOINTS
from gateway import Twin, handler_for, JOINT_PATH
from http_util import OPENER, call


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.secret = 'x' * 32
        self.events = []
        events = self.events
        class Simulator(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path.endswith('/binary'):
                    data = b'RSIM\x00\xff'
                else:
                    data = json.dumps({'state': {'joints': {
                        n: {'position': 0.0, 'velocity': 0.0} for n in JOINTS}}}).encode()
                self.send_response(200)
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.sim = ThreadingHTTPServer(('127.0.0.1', 0), Simulator)
        self.twin = Twin('http://127.0.0.1:' + str(self.sim.server_port),
                         'http://127.0.0.1:8766', self.secret)
        self.twin.feedback = dict(positions=dict.fromkeys(JOINTS, 0.1),
                                  limits={n: (-2, 2) for n in JOINTS})
        self.twin.feedback_at = time.monotonic()
        self.twin.error = None
        self.gateway = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(self.twin))
        self.base = 'http://127.0.0.1:' + str(self.gateway.server_port)
        self.threads = []
        for server in (self.sim, self.gateway):
            thread = threading.Thread(target=lambda s=server: s.serve_forever(poll_interval=0.01),
                                      daemon=True)
            thread.start()
            self.threads.append(thread)

    def tearDown(self):
        for server in (self.gateway, self.sim):
            server.shutdown()
            server.server_close()
        for thread in self.threads:
            thread.join(timeout=1)

    def fake_agent(self, base, path, secret, body=None):
        self.events.append((path, body))
        return {'session': 'session', 'accepted': True}

    def test_follow_blocks_motion_and_mode_requires_secret(self):
        for path, body in ((JOINT_PATH, {'positions': {'left_s0': 0.2}}),
                           ('/twin/mode', {'mode': 'drive'})):
            with self.assertRaises(HTTPError) as error:
                call(self.base, path, 'wrong', body)
            self.assertEqual(error.exception.code, 409 if path == JOINT_PATH else 401)

    def test_drive_delivers_one_digital_command_without_simulator_echo(self):
        with patch('gateway.call', side_effect=self.fake_agent):
            call(self.base, '/twin/mode', self.secret, {'mode': 'drive'})
            response = call(self.base, JOINT_PATH, '', {'positions': {'left_s0': 0.2}})
        self.assertTrue(response['accepted'])
        commands = [event for event in self.events if event[0] == '/command']
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0][1]['positions']['left_s0'], 0.2)

    def test_measured_positions_and_binary_payload_survive_proxy(self):
        value = call(self.base, '/api/v1/robots/baxter/state', '')
        self.assertEqual(value['state']['joints']['left_s0']['position'], 0.1)
        self.assertEqual(value['state']['joints']['left_s0']['velocity'], 0.0)
        with OPENER.open(self.base + '/api/v1/rendering/snapshot/binary') as response:
            self.assertEqual(response.read(), b'RSIM\x00\xff')

    def test_stale_rendering_and_browser_commands_are_blocked(self):
        request = Request(self.base + JOINT_PATH, data=b'{"positions":{"left_s0":0.2}}',
                          headers={'Origin': 'https://example.com',
                                   'Content-Type': 'application/json'})
        with self.assertRaises(HTTPError) as error:
            OPENER.open(request)
        self.assertEqual(error.exception.code, 403)
        self.twin.feedback_at = 0
        with self.assertRaises(HTTPError) as error:
            OPENER.open(self.base + '/api/v1/rendering/snapshot/binary')
        self.assertEqual(error.exception.code, 503)

    def test_unsupported_simulator_mutations_are_blocked(self):
        with self.assertRaises(HTTPError) as error:
            call(self.base, '/api/v1/simulation/reset', '', {})
        self.assertEqual(error.exception.code, 403)


if __name__ == '__main__':
    unittest.main()

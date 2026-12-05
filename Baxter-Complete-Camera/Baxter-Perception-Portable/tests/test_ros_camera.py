"""Exercise native camera discovery and image delivery against a local publisher."""

import os
import socketserver
import struct
import unittest
from threading import Thread
from unittest.mock import patch
from xmlrpc.server import SimpleXMLRPCServer

from clanka_perception.camera import Camera
from clanka_perception.ros_camera import decode_image


TOPIC = "/cameras/head_camera/image"
MD5 = b"060021388200f6f0f447d0fcd9c64743"


def field(data):
    return struct.pack("<I", len(data)) + data


def image_message(encoding=b"rgb8"):
    # 2 x 2 RGB, one padding byte on each row. Distinct corners reveal flip and channel order.
    pixels = bytes([255, 0, 0, 1, 2, 3, 9, 4, 5, 6, 0, 255, 0, 9])
    return (struct.pack("<III", 3, 100, 500_000_000) + field(b"head_camera")
            + struct.pack("<II", 2, 2) + field(encoding) + struct.pack("<BI", 0, 7) + field(pixels))


class Publisher(socketserver.StreamRequestHandler):
    def handle(self):
        length, = struct.unpack("<I", self.rfile.read(4))
        header = self.rfile.read(length)
        self.server.handshakes.append(header)
        reply = [b"callerid=/camera_node", b"type=sensor_msgs/Image", b"md5sum=" + MD5]
        self.wfile.write(field(b"".join(field(item) for item in reply)))
        self.wfile.write(field(image_message()))


class NativeCameraTests(unittest.TestCase):
    def start_server(self, server):
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)

    def test_decode_rgb_and_reject_truncated_image(self):
        stamp, image = decode_image(image_message())
        self.assertEqual(stamp, 100.5)
        self.assertEqual(image.tolist(), [[[0, 0, 255], [3, 2, 1]], [[6, 5, 4], [0, 255, 0]]])
        self.assertTrue(image.flags.writeable)
        with self.assertRaisesRegex(ValueError, "Truncated"):
            decode_image(image_message()[:-1])
        with self.assertRaisesRegex(ValueError, "Unsupported Baxter image encoding"):
            decode_image(image_message(b"16UC1"))

    def test_discovers_publisher_and_preserves_gateway_orientation(self):
        publisher = socketserver.TCPServer(("127.0.0.1", 0), Publisher)
        publisher.handshakes = []
        self.start_server(publisher)
        master = SimpleXMLRPCServer(("127.0.0.1", 0), logRequests=False)
        master.register_function(lambda caller: (1, "", [[(TOPIC, ["/camera_node"])], [], []]), "getSystemState")
        master.register_function(lambda caller, node: (1, "", f"http://robot-test:{master.server_address[1]}/"), "lookupNode")
        master.register_function(lambda caller, topic, protocols: (1, "", ["TCPROS", "robot-test", publisher.server_address[1]]), "requestTopic")
        self.start_server(master)

        with patch.dict(os.environ, {"BAXTER_IP": "127.0.0.1", "BAXTER_HOSTNAME": "robot-test",
                                     "BAXTER_ROS_PORT": str(master.server_address[1]), "BAXTER_CAMERA_TOPIC": TOPIC}):
            with Camera(TOPIC, "baxter", width=2, height=2, backend="ros1") as camera:
                frame = camera.read()
                self.assertEqual(frame.timestamp, 100.5)
                self.assertEqual(frame.frame_id, 1)
                self.assertEqual(frame.image.tolist(), [[[0, 255, 0], [6, 5, 4]], [[3, 2, 1], [0, 0, 255]]])
                with self.assertRaisesRegex(RuntimeError, "closed the camera stream"):
                    camera.read()

        self.assertEqual(len(publisher.handshakes), 1)
        self.assertIn(b"topic=" + TOPIC.encode(), publisher.handshakes[0])
        self.assertIn(b"md5sum=" + MD5, publisher.handshakes[0])

    def test_inactive_camera_reports_missing_publisher(self):
        master = SimpleXMLRPCServer(("127.0.0.1", 0), logRequests=False)
        master.register_function(lambda caller: (1, "", [[], [], []]), "getSystemState")
        self.start_server(master)
        with patch.dict(os.environ, {"BAXTER_IP": "127.0.0.1", "BAXTER_ROS_PORT": str(master.server_address[1]),
                                     "BAXTER_CAMERA_TOPIC": TOPIC}):
            with self.assertRaisesRegex(RuntimeError, "No publisher.*Open the head camera"):
                Camera(TOPIC, backend="ros1").start()

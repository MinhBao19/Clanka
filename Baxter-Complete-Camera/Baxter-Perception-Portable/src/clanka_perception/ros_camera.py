"""Read-only ROS 1 image transport for a camera already publishing on Baxter."""

import socket
import struct
from threading import Condition, Thread
from time import monotonic, time
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4
from xmlrpc.client import Error, ServerProxy, Transport

import cv2
import numpy as np


IMAGE_TYPE = "sensor_msgs/Image"
IMAGE_MD5 = "060021388200f6f0f447d0fcd9c64743"
TIMEOUT = 5.0
FRAME_LIMIT = 32 * 1024 * 1024
U32 = struct.Struct("<I")


class _TimedTransport(Transport):
    def make_connection(self, host):
        connection = super().make_connection(host)
        connection.timeout = TIMEOUT
        return connection


def _call(uri, method, *args):
    with ServerProxy(uri, transport=_TimedTransport()) as server:
        code, message, result = getattr(server, method)(*args)
    if code != 1:
        raise RuntimeError(f"ROS {method}: {message}")
    return result


def _field(data, offset):
    length, = U32.unpack_from(data, offset)
    offset += U32.size
    end = offset + length
    if end > len(data):
        raise ValueError("Truncated ROS field")
    return data[offset:end], end


def _read_exact(stream, length):
    data = bytearray(length)
    remaining = memoryview(data)
    while remaining:
        count = stream.recv_into(remaining)
        if count == 0:
            raise ConnectionError("Baxter closed the camera stream")
        remaining = remaining[count:]
    return data


def _packet(stream, limit):
    length, = U32.unpack(_read_exact(stream, U32.size))
    if not 0 < length <= limit:
        raise ValueError(f"Invalid ROS packet size: {length}")
    return _read_exact(stream, length)


def _handshake(stream, caller, topic):
    fields = (f"callerid={caller}", f"topic={topic}", f"type={IMAGE_TYPE}",
              f"md5sum={IMAGE_MD5}", "tcp_nodelay=1")
    encoded = [field.encode() for field in fields]
    data = b"".join(U32.pack(len(field)) + field for field in encoded)
    stream.sendall(U32.pack(len(data)) + data)
    response = _packet(stream, 64 * 1024)
    header = {}
    offset = 0
    while offset < len(response):
        field, offset = _field(response, offset)
        name, value = field.decode().split("=", 1)
        header[name] = value
    if "error" in header:
        raise RuntimeError(f"ROS camera publisher: {header['error']}")
    if header.get("type") != IMAGE_TYPE or header.get("md5sum") != IMAGE_MD5:
        raise ValueError(f"Expected {IMAGE_TYPE}, received {header.get('type')!r}")


def decode_image(message):
    """Decode sensor_msgs/Image, including per-row padding, to a writable BGR image."""
    message = memoryview(message)
    _, seconds, nanoseconds = struct.unpack_from("<III", message)
    _, offset = _field(message, 12)  # Header.frame_id
    height, width = struct.unpack_from("<II", message, offset)
    encoding, offset = _field(message, offset + 8)
    encoding = bytes(encoding)
    step, = U32.unpack_from(message, offset + 1)  # Skip is_bigendian (8-bit encodings).
    pixels, end = _field(message, offset + 5)
    conversions = {
        b"bgr8": (3, None), b"rgb8": (3, cv2.COLOR_RGB2BGR),
        b"bgra8": (4, cv2.COLOR_BGRA2BGR), b"rgba8": (4, cv2.COLOR_RGBA2BGR),
        b"mono8": (1, cv2.COLOR_GRAY2BGR),
    }
    if encoding not in conversions:
        raise ValueError(f"Unsupported Baxter image encoding: {encoding!r}")
    channels, conversion = conversions[encoding]
    row_bytes = width * channels
    if not width or not height or step < row_bytes or len(pixels) != height * step or end != len(message):
        raise ValueError("Invalid ROS image dimensions, stride or payload size")
    image = np.frombuffer(pixels, dtype=np.uint8).reshape(height, step)[:, :row_bytes]
    image = image.reshape(height, width, channels)
    image = image.copy() if conversion is None else cv2.cvtColor(image, conversion)
    stamp = seconds + nanoseconds * 1e-9 if seconds or nanoseconds else time()
    return stamp, image


def connect_image_stream(robot, hostname, port, topic):
    """Discover the active publisher and negotiate TCPROS without a local ROS daemon."""
    caller = f"/clanka_camera_{uuid4().hex}"
    master = f"http://{robot}:{port}"

    def address(host):
        return robot if host.lower().rstrip(".") == hostname.lower().rstrip(".") else host

    try:
        publishers, _, _ = _call(master, "getSystemState", caller)
    except (OSError, ValueError, RuntimeError, Error) as exc:
        raise RuntimeError(f"Cannot reach Baxter ROS master at {master}: {exc}. Check Ethernet and BAXTER_IP.") from exc
    nodes = next((nodes for name, nodes in publishers if name == topic), [])
    if not nodes:
        raise RuntimeError(f"No publisher for {topic} on {master}. Open the head camera from the Baxter SDK and retry.")
    errors = []
    for node in nodes:
        try:
            uri = urlsplit(_call(master, "lookupNode", caller, node))
            if uri.scheme != "http" or not uri.hostname or uri.port is None:
                raise ValueError(f"Invalid ROS publisher URI for {node}")
            endpoint = urlunsplit(("http", f"{address(uri.hostname)}:{uri.port}", uri.path, "", ""))
            protocol, host, data_port = _call(endpoint, "requestTopic", caller, topic, [["TCPROS"]])
            if protocol != "TCPROS":
                raise ValueError(f"Unexpected ROS transport: {protocol}")
            stream = socket.create_connection((address(host), data_port), timeout=TIMEOUT)
            try:
                _handshake(stream, caller, topic)
            except BaseException:
                stream.close()
                raise
            return RosImageStream(stream)
        except (OSError, ValueError, RuntimeError, EOFError, Error, struct.error) as exc:
            errors.append(f"{node}: {exc}")
    raise RuntimeError(f"Cannot subscribe to {topic}: {'; '.join(errors)}. Check BAXTER_HOSTNAME and the publisher network.")


class RosImageStream:
    """Drain TCPROS continuously and make only the newest unread frame available."""

    def __init__(self, stream):
        self._stream = stream
        self._ready = Condition()
        self._latest = None
        self._error = None
        self._closed = False
        self._reader = Thread(target=self._receive, name="baxter-camera", daemon=True)
        self._reader.start()

    def _receive(self):
        try:
            while True:
                frame = decode_image(_packet(self._stream, FRAME_LIMIT))
                with self._ready:
                    if self._closed:
                        return
                    self._latest = frame
                    self._ready.notify()
        except (OSError, ValueError, struct.error, cv2.error) as exc:
            with self._ready:
                self._error = exc
                self._ready.notify_all()

    def read(self):
        with self._ready:
            deadline = monotonic() + TIMEOUT
            while self._latest is None and self._error is None and not self._closed:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise RuntimeError("Timed out waiting for a frame from Baxter")
                self._ready.wait(remaining)
            if self._latest is not None:
                frame, self._latest = self._latest, None
                return frame
            if self._closed:
                raise RuntimeError("Baxter camera was closed")
            raise RuntimeError(f"Baxter camera stream stopped: {self._error}") from self._error

    def close(self):
        with self._ready:
            self._closed = True
            self._latest = None
            self._ready.notify_all()
        try:
            self._stream.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._stream.close()
        self._reader.join(TIMEOUT)

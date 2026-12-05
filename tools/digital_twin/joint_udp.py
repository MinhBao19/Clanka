"""Authenticated Baxter joint datagrams shared with the Python 2.7 ROS agent."""
import hashlib
import hmac
import json

try:
    from socketserver import BaseRequestHandler, UDPServer
except ImportError:
    from SocketServer import BaseRequestHandler, UDPServer

if __package__:
    from .compat import monotonic
else:
    from compat import monotonic

COMMAND_PORT = 5007
MAX_PACKET_SIZE = 1200
SIGNATURE_SIZE = hashlib.sha256().digest_size


def port_number(value):
    port = int(value)
    if not 1 <= port <= 65535:
        raise ValueError('Port must be between 1 and 65535')
    return port


def sign(secret, payload):
    return hmac.new(secret.encode('utf-8'), payload, hashlib.sha256).digest()


def encode(secret, value):
    payload = json.dumps(value, allow_nan=False, separators=(',', ':')).encode('utf-8')
    packet = sign(secret, payload) + payload
    if len(packet) > MAX_PACKET_SIZE:
        raise ValueError('Joint UDP packet too large')
    return packet


def decode(secret, packet):
    if not SIGNATURE_SIZE < len(packet) <= MAX_PACKET_SIZE:
        raise ValueError('Invalid joint UDP packet size')
    signature, payload = packet[:SIGNATURE_SIZE], packet[SIGNATURE_SIZE:]
    if not hmac.compare_digest(signature, sign(secret, payload)):
        raise ValueError('Invalid joint UDP signature')
    value = json.loads(payload.decode('utf-8'))
    if not isinstance(value, dict):
        raise ValueError('Expected a joint UDP JSON object')
    return value


def command_server(address, gate, secret):
    class Handler(BaseRequestHandler):
        def handle(self):
            packet, sock = self.request
            try:
                body = decode(secret, packet)
            except ValueError:
                return
            if set(body) != {'session', 'sequence', 'positions'}:
                return
            session, sequence = body['session'], body['sequence']
            if (not isinstance(session, (str, type(u''))) or len(session) != 32
                    or type(sequence) is not int or not 0 <= sequence <= 0x7fffffff):
                return
            # Check the receiver's monotonic clock after acquiring the control lock.
            result = dict(session=session, sequence=sequence, accepted=False)
            try:
                with gate.lock:
                    gate.command(body['positions'], session, monotonic(), sequence=sequence)
                result['accepted'] = True
            except (ValueError, OverflowError) as error:
                result['error'] = str(error)
            sock.sendto(encode(secret, result), self.client_address)

    return UDPServer(address, Handler)

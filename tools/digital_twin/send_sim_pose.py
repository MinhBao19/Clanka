#!/usr/bin/env python3
"""Stream RobotSim's Baxter arm poses to a motion-enabled ROS agent over UDP."""
import argparse
from itertools import count
from math import ceil
from pathlib import Path
import signal
import socket
import sys
import time

if __package__:
    from .core import JOINTS, positions
    from .gateway import local_url
    from .http_util import call, token
    from .joint_udp import COMMAND_PORT, MAX_PACKET_SIZE, decode, encode, port_number
else:
    from core import JOINTS, positions
    from gateway import local_url
    from http_util import call, token
    from joint_udp import COMMAND_PORT, MAX_PACKET_SIZE, decode, encode, port_number

INTERVAL = 0.05
STATE_PATH = '/api/v1/robots/baxter/state'


def read_pose(simulator, limits):
    state = call(simulator, STATE_PATH, '')
    if state.get('source') != 'simulation' or 'digital_twin' in state:
        raise ValueError('Use the direct RobotSim API for pose export')
    joints = state['state']['joints']
    return positions({name: joints[name]['position'] for name in JOINTS}, limits, complete=True)


def send_pose(sock, secret, session, sequence, pose):
    sock.send(encode(secret, dict(session=session, sequence=sequence, positions=pose)))
    reply = decode(secret, sock.recv(MAX_PACKET_SIZE + 1))
    if reply.get('session') != session or reply.get('sequence') != sequence:
        raise ValueError('Unexpected UDP acknowledgement')
    if reply.get('accepted') is not True:
        raise ValueError(reply.get('error', 'Baxter rejected the UDP joint command'))


def load_model():
    # Direct script invocation puts tools/digital_twin on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from motion.kinematics import BaxterKinematics
    return BaxterKinematics('right')


def check_joint_distance(measured, target, *, starting):
    distance = max(abs(target[name] - measured[name]) for name in JOINTS)
    if starting and distance > 0.01:
        raise ValueError('Align RobotSim to within 0.01 rad of measured Baxter joint positions')
    if distance > 0.25:
        raise ValueError('Target exceeds 0.25 rad from measured position')
    return distance


def check_segment(model, measured, target, *, starting):
    distance = check_joint_distance(measured, target, starting=starting)
    delta = {name: target[name] - measured[name] for name in JOINTS}
    steps = max(1, ceil(distance / 0.025))
    for index in range(steps + 1):
        q = {side: [measured[n] + delta[n] * index / steps for n in names]
             for side, names in model.joint_names_by_arm.items()}
        for left, right in ((0., 0.), (1., 1.), (1., 0.), (0., 1.)):
            contact = model.self_contact(q['left'], q['right'], {'left': left, 'right': right})
            if contact:
                raise ValueError('Modeled Baxter self-contact between %s and %s' % contact)
    return distance


def stream(simulator, agent, address, secret):
    model = load_model()
    initial = call(agent, '/state', secret)
    last_feedback = initial['sequence']
    last_advance = time.monotonic()
    session = None
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(0.15)
        sock.connect(address)
        try:
            for sequence in count():
                started = time.monotonic()
                state = call(agent, '/state', secret)
                if (state['instance'] != initial['instance'] or not state['ready'] or not state['allow_motion']
                        or state['session'] != session or state['feedback_age'] >= .2
                        or (session is not None and state['fault'])):
                    raise ValueError('Baxter feedback or drive session unavailable')
                if state['sequence'] > last_feedback:
                    last_feedback, last_advance = state['sequence'], started
                if started - last_advance >= .2:
                    raise ValueError('Baxter joint feedback stopped advancing')
                pose = read_pose(simulator, state['limits'])
                distance = check_segment(model, state['positions'], pose, starting=session is None)
                if session is None:
                    session = call(agent, '/arm', secret, {'transport': 'udp'})['session']
                send_pose(sock, secret, session, sequence, pose)
                if sequence == 0:
                    print('Streaming Baxter arm poses to %s:%d over UDP' % address, flush=True)
                if (sequence + 1) % 100 == 0:
                    print(f'{sequence + 1} UDP commands acknowledged, max joint difference {distance:.5f} rad',
                          flush=True)
                time.sleep(max(0., INTERVAL - (time.monotonic() - started)))
        finally:
            if session is not None:
                try:
                    call(agent, '/stop', secret, {'session': session})
                except OSError as error:
                    print('Could not reach the ROS agent to stop the UDP lease: %s' % error,
                          file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--simulator', type=local_url, default='http://127.0.0.1:8001')
    parser.add_argument('--agent', type=local_url, default='http://127.0.0.1:8766')
    parser.add_argument('--command-host', default='127.0.0.1', help='IPv4 address of the ROS agent')
    parser.add_argument('--command-port', type=port_number, default=COMMAND_PORT)
    args = parser.parse_args()

    def terminate(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        stream(args.simulator, args.agent, (args.command_host, args.command_port), token())
    except KeyboardInterrupt:
        pass
    except (OSError, ValueError, KeyError, TypeError, OverflowError, ImportError) as error:
        parser.exit(1, 'Baxter pose stream stopped: %s\n' % error)


if __name__ == '__main__':
    main()

"""Loopback-only authenticated JSON transport shared by agent and gateway."""
import hmac
import json
import os
try:
    from urllib.request import Request, build_opener, ProxyHandler
except ImportError:
    from urllib2 import Request, build_opener, ProxyHandler

OPENER = build_opener(ProxyHandler({}))


def token():
    value = os.environ.get('BAXTER_TWIN_TOKEN', '')
    if len(value) < 32:
        raise ValueError('Set BAXTER_TWIN_TOKEN to a random secret of at least 32 characters')
    return value


def call(base, path, secret, body=None, timeout=0.15):
    data = None if body is None else json.dumps(body, allow_nan=False).encode()
    request = Request(base + path, data=data, headers={
        'Authorization': 'Bearer ' + secret, 'Content-Type': 'application/json'})
    with OPENER.open(request, timeout=timeout) as response:
        return json.load(response)


def authorized(handler, secret):
    return hmac.compare_digest(handler.headers.get('Authorization', '').encode('utf-8'),
                               ('Bearer ' + secret).encode('utf-8'))


def read_json(handler):
    length = int(handler.headers.get('Content-Length', '0'))
    if not 0 < length <= 65536:
        raise ValueError('JSON body must be between 1 and 65536 bytes')
    value = json.loads(handler.rfile.read(length))
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object')
    return value


def reply(handler, status, value):
    data = json.dumps(value, allow_nan=False).encode()
    handler.send_response(status)
    handler.send_header('Content-Type', 'application/json')
    handler.send_header('Content-Length', str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)

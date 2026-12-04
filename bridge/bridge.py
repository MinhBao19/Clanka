import json
from collections import deque
import math
import urllib.request
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from control import Control, NAMES
control=Control()

lock = threading.Lock()
latest = None
received = None
count = 0
intervals = deque(maxlen=200)
events = deque(maxlen=100)
last_state = None

def callback(msg):
    global latest, received, count
    if set(msg.name)!=set(NAMES) or len(msg.name) != 14 or len(set(msg.name)) != 14 or len(msg.position) != 14 or not all(math.isfinite(v) for v in msg.position):
        return
    with lock:
        now = time.monotonic()
        if received is not None:
            if now-received < .5: intervals.append(now-received)
            else: intervals.clear()
        latest = dict(zip(msg.name, msg.position))
        received = time.monotonic()
        count += 1

class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path in ('/arm','/disarm','/target'):
            try:
                n=int(self.headers.get('Content-Length','0'))
                if not 0<n<=4096: raise ValueError()
                d=json.loads(self.rfile.read(n))
                with lock:
                    now=time.monotonic(); connected=received is not None and now-received<.5
                    if self.path=='/disarm': control.disarm('operator')
                    elif not connected: raise RuntimeError('feedback unavailable')
                    elif self.path=='/arm': control.arm(now)
                    else: control.command(d,now)
                    body=json.dumps(control.status()).encode()
                self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(body)
            except RuntimeError: self.send_error(409)
            except Exception: self.send_error(400)
            return
        if self.path != "/lab": self.send_error(404); return
        try:
            n=int(self.headers.get("Content-Length", "0"))
            if not 0<n<=1024: self.send_error(400); return
            req=urllib.request.Request("http://virtual-baxter:8091/config",data=self.rfile.read(n),headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(req,timeout=2) as r: body=r.read()
            self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers(); self.wfile.write(body)
        except urllib.error.HTTPError as e: self.send_error(e.code)
        except Exception: self.send_error(503)
    def do_GET(self):
        if self.path == '/health':
            # Readiness checks must still pass when a user deliberately
            # suppresses feedback in the lab. Verify the backend connections.
            try:
                if rospy.get_master().getPid()[0] != 1:
                    raise RuntimeError('ROS master unavailable')
                with urllib.request.urlopen('http://virtual-baxter:8091/config', timeout=2) as r:
                    r.read()
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(body)
            except Exception:
                self.send_error(503, 'Emulator is reconnecting')
            return
        if self.path == "/lab":
            try:
                with urllib.request.urlopen("http://virtual-baxter:8091/config",timeout=2) as r: body=r.read()
                self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers(); self.wfile.write(body)
            except Exception: self.send_error(503)
            return
        if self.path != '/status':
            self.send_error(404); return
        with lock:
            age = None if received is None else time.monotonic()-received
            data = {'mode':'emulator','connected':age is not None and age < 0.5,
                    'feedback_age_ms':None if age is None else round(age*1000,1),
                    'messages':count,'joints':latest if age is not None and age < .5 else {},'motion':'disabled'}
            data["rate_hz"] = round(len(intervals)/sum(intervals),2) if data["connected"] and intervals and sum(intervals)>0 else None
            data["events"] = list(events)
            data["control"] = control.status()
            data["motion"] = "emulator armed" if control.armed else "disabled"
        body = json.dumps(data).encode()
        self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(body)
    def log_message(self,*args): pass

rospy.init_node('baxter_connect_bridge')
sub = rospy.Subscriber('/robot/joint_states', JointState, callback, queue_size=1, tcp_nodelay=True)
pub=rospy.Publisher('/baxter_connect/emulator/command',String,queue_size=1)
def ack(msg):
    try:
        with lock: control.ack(json.loads(msg.data),time.monotonic())
    except (ValueError,TypeError,AttributeError): pass
ack_sub=rospy.Subscriber('/baxter_connect/emulator/ack',String,ack,queue_size=10,tcp_nodelay=True)
def tx():
    deadline=time.monotonic()
    while not rospy.is_shutdown():
        with lock:
            now=time.monotonic(); packet=control.tick(now,received is not None and now-received<.5)
        pub.publish(String(data=json.dumps(packet)))
        deadline=max(deadline+.05,time.monotonic()); time.sleep(max(0,deadline-time.monotonic()))
threading.Thread(target=tx,daemon=True).start()
def monitor():
    global last_state
    while not rospy.is_shutdown():
        with lock:
            state=received is not None and time.monotonic()-received<.5
            if state != last_state:
                events.append({"time":time.time(),"connected":state}); last_state=state
        time.sleep(.05)
threading.Thread(target=monitor,daemon=True).start()
ThreadingHTTPServer(('0.0.0.0',8090),Handler).serve_forever()

import math, time, threading, json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import rospy
from sensor_msgs.msg import JointState
from std_msgs.msg import String
lock=threading.Lock()
config={'enabled':True,'hz':20,'drop_percent':0}
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path!='/config': self.send_error(404); return
        with lock: body=json.dumps(config).encode()
        self.send_response(200); self.send_header('Content-Type','application/json'); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        if self.path!='/config': self.send_error(404); return
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=1024: raise ValueError()
            d=json.loads(self.rfile.read(n)); hz=d['hz']; drop=d['drop_percent']; enabled=d['enabled']
            if type(enabled)!=bool or type(hz)!=int or not 1<=hz<=200 or type(drop)!=int or not 0<=drop<=100: raise ValueError()
        except Exception: self.send_error(400); return
        with lock: config.update(enabled=enabled,hz=hz,drop_percent=drop)
        self.do_GET()
    def log_message(self,*args): pass
rospy.init_node('virtual_baxter')
pub=rospy.Publisher('/robot/joint_states',JointState,queue_size=1)
threading.Thread(target=ThreadingHTTPServer(('0.0.0.0',8091),Handler).serve_forever,daemon=True).start()
names=[s+'_'+j for s in ('left','right') for j in ('s0','s1','e0','e1','w0','w1','w2')]
import random
ackpub=rospy.Publisher('/baxter_connect/emulator/ack',String,queue_size=10)
command=None; command_time=0; session=None; seq=0
position=[0.0]*14
def receive(msg):
    global command,command_time,session,seq
    try:
        d=json.loads(msg.data); target=d['target']; sid=d['session']; number=d['seq']; armed=d['armed']
        if type(number)!=int or type(sid)!=str or type(armed)!=bool: return
        if target is not None and (set(target)!=set(names) or any(type(v) not in (int,float) or not math.isfinite(v) or abs(v)>.3 for v in target.values())): return
        with lock:
            if sid!=session: session=sid; seq=0
            if number<=seq: return
            seq=number; command=target if armed else None; command_time=time.monotonic()
        ackpub.publish(String(data=json.dumps(dict(session=sid,seq=number))))
    except (ValueError,TypeError,KeyError,AttributeError): pass
sub=rospy.Subscriber('/baxter_connect/emulator/command',String,receive,queue_size=1,tcp_nodelay=True)
last=time.monotonic()
start=time.monotonic(); deadline=start
while not rospy.is_shutdown():
    with lock:
        c=config.copy(); target=command if time.monotonic()-command_time<.3 else None
    now=time.monotonic(); dt=now-last; last=now
    old=position[:]
    if target is not None: position=[q+(target[n]-q)*(1-math.exp(-dt/.2)) for n,q in zip(names,position)]
    t=now-start
    if c['enabled'] and random.random()*100>=c['drop_percent']:
        msg=JointState(); msg.header.stamp=rospy.Time.now(); msg.name=names
        msg.position=position
        msg.velocity=[(q-p)/max(dt,1e-6) for q,p in zip(position,old)]
        pub.publish(msg)
    deadline=max(deadline+1/c['hz'],time.monotonic()); time.sleep(max(0,deadline-time.monotonic()))

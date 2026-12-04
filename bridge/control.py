import math, time, uuid
from collections import deque
NAMES=[s+'_'+j for s in ('left','right') for j in ('s0','s1','e0','e1','w0','w1','w2')]
class Control:
    def __init__(self):
        self.session=uuid.uuid4().hex; self.armed=False; self.target=None; self.seq=0; self.acked=0; self.pending={}; self.rtt=deque(maxlen=200); self.intervals=deque(maxlen=200); self.last_tx=None; self.reason='startup'; self.expires=0
    def disarm(self,reason):
        self.armed=False; self.target=None; self.pending.clear(); self.reason=reason
    def arm(self,now):
        self.armed=True; self.target=None; self.reason='armed'; self.expires=now+5
    def command(self,d,now):
        if not self.armed: raise RuntimeError('disarmed')
        if set(d)!=set(NAMES) or any(type(v) not in (int,float) or not math.isfinite(v) or abs(v)>.3 for v in d.values()): raise ValueError('invalid target')
        self.target=dict(d); self.expires=now+5
    def tick(self,now,connected):
        if self.armed and (not connected or now>=self.expires): self.disarm('feedback lost' if not connected else 'command expired')
        if self.last_tx is not None: self.intervals.append(now-self.last_tx)
        self.last_tx=now; self.seq+=1
        self.pending[self.seq]=now
        self.pending={k:v for k,v in self.pending.items() if now-v<2}
        return dict(session=self.session,seq=self.seq,armed=self.armed,target=self.target)
    def ack(self,d,now):
        if d.get('session')!=self.session or type(d.get('seq'))!=int: return
        seq=d['seq']; sent=self.pending.pop(seq,None)
        if sent is not None: self.rtt.append((now-sent)*1000); self.acked+=1
    def status(self):
        r=sorted(self.rtt); a=list(self.intervals)
        return dict(armed=self.armed,reason=self.reason,tx_messages=self.seq,ack_messages=self.acked,tx_hz=round(len(a)/sum(a),2) if a and sum(a)>0 else None,tx_jitter_ms=round((max(a)-min(a))*1000,3) if a else None,rtt_p95_ms=round(r[math.ceil(.95*len(r))-1],3) if r else None)

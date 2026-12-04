#!/usr/bin/env python3
"""Optional Linux host agent. Unix socket only. No Docker socket or shell execution.
Address/host-route changes require explicit CLI allowlist and timed GUI confirmation.
"""
import argparse, ipaddress, json, os, platform, socket, socketserver, subprocess, threading, time, xmlrpc.client, http.client, re
from pathlib import Path
import sys, signal
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'web'))
from configuration import validate

def run(args,timeout=4):
    return subprocess.run(args,check=True,capture_output=True,text=True,timeout=timeout).stdout

def ip(*args): return json.loads(run(['ip','-j',*args]))
class TimeoutTransport(xmlrpc.client.Transport):
    def make_connection(self,host): return http.client.HTTPConnection(host,timeout=2)

class Network:
    def __init__(self,allowed=(),journal=None):
        self.allowed=set(allowed); self.journal=Path(journal) if journal else None; self.lock=threading.RLock(); self.tx=None; self.expiry=0.
        if self.journal and self.journal.exists():
            self.tx=json.loads(self.journal.read_text()); self.rollback()
    def inventory(self):
        if platform.system()!='Linux': return {'platform':platform.system(),'interfaces':[{'ifname':n} for _,n in socket.if_nameindex()],'routes':[],'neighbors':[],'writable':False}
        return {'platform':'Linux','interfaces':ip('address','show'),'routes':ip('-4','route','show','table','all'),'neighbors':ip('-4','neigh','show'),'writable':bool(self.allowed),'allowed':sorted(self.allowed)}
    def probe(self,p):
        p=validate(p); robot=p['robot_ip']; port=p['ports']['ros_master']
        if not robot: raise ValueError('Enter Baxter IP first')
        route=ip('-4','route','get',robot) if platform.system()=='Linux' else []
        if p['interface'] and route and route[0].get('dev')!=p['interface']: return {'reachable':False,'route':route,'error':'Selected interface does not match route'}
        started=time.monotonic(); result={'route':route,'reachable':False,'ros':False}
        try:
            with socket.create_connection((robot,port),timeout=2): pass
            result.update(reachable=True,tcp_ms=round((time.monotonic()-started)*1000,2))
            with xmlrpc.client.ServerProxy('http://%s:%d'%(robot,port),transport=TimeoutTransport()) as master:
                code,msg,uri=master.getUri('/baxter_connect_probe'); result.update(ros=code==1,master_uri=str(uri)[:300],message=str(msg)[:300])
        except Exception as exc: result['error']=str(exc)
        return result
    def save(self):
        if self.journal:
            tmp=self.journal.with_suffix('.tmp'); tmp.write_text(json.dumps(self.tx)); os.chmod(tmp,0o600); os.replace(tmp,self.journal)
    def apply(self,p):
        p=validate(p)
        if platform.system()!='Linux' or p['method']!='static' or p['interface'] not in self.allowed or os.geteuid()!=0: raise ValueError('Static changes require root agent and explicit interface allowlist')
        with self.lock:
            if self.tx: raise ValueError('Rollback existing transaction first')
            iface=p['interface']; host=p['host_ip']; robot=p['robot_ip']; prefix=p['prefix']; cidr=host+'/'+str(prefix)
            if iface=='lo' or not re.fullmatch(r'[A-Za-z0-9_.-]+',iface): raise ValueError('Unsafe interface')
            inv=self.inventory(); devices={i['ifname']:i for i in inv['interfaces']}; device=devices.get(iface,{})
            if 'UP' not in device.get('flags',[]) or 'LOWER_UP' not in device.get('flags',[]) or device.get('link_type')!='ether': raise ValueError('Dedicated Ethernet link must be up')
            # Refuse any existing IPv4 address or any default route on this interface.
            if any(a.get('family')=='inet' for a in device.get('addr_info',[])) or any(r.get('dst')=='default' and r.get('dev')==iface for r in inv['routes']): raise ValueError('Interface already configured or carries default route; use existing mode')
            network=ipaddress.IPv4Network(cidr,strict=False)
            for i in inv['interfaces']:
                for a in i.get('addr_info',[]):
                    if a.get('family')=='inet' and network.overlaps(ipaddress.IPv4Network(a['local']+'/'+str(a['prefixlen']),strict=False)): raise ValueError('Subnet overlaps an existing host interface')
            for r in inv['routes']:
                dst=r.get('dst','default')
                if dst!='default' and r.get('dev')!=iface and network.overlaps(ipaddress.IPv4Network(dst,strict=False)): raise ValueError('Subnet overlaps existing route')
                if dst in (robot,robot+'/32'): raise ValueError('Robot host route already exists')
            # iputils arping duplicate-address detection; missing utility fails closed.
            run(['arping','-D','-I',iface,'-c','2','-w','3',host],timeout=5)
            self.tx={'interface':iface,'cidr':cidr,'robot':robot,'host':host,'deadline':time.time()+30,'confirmed':False,'address_added':False,'route_added':False}
            self.expiry=time.monotonic()+30; self.save()
            try:
                self.tx['address_added']=True; self.save(); run(['ip','address','add',cidr,'dev',iface,'noprefixroute'])
                self.tx['route_added']=True; self.save(); run(['ip','route','add',robot+'/32','dev',iface,'src',host])
                route=ip('-4','route','get',robot)[0]
                if route.get('dev')!=iface or route.get('prefsrc')!=host: raise ValueError('Route verification failed')
                return dict(self.tx)
            except Exception:
                self.rollback(); raise
    def confirm(self):
        with self.lock:
            if not self.tx or time.monotonic()>self.expiry and not self.tx['confirmed']: raise ValueError('No valid transaction')
            self.tx['confirmed']=True; self.save(); return dict(self.tx)
    def rollback(self):
        with self.lock:
            if not self.tx: return {'rolled_back':False}
            t=self.tx; errors=[]
            for key,args in [('route_added',['ip','route','del',t['robot']+'/32','dev',t['interface'],'src',t['host']]),('address_added',['ip','address','del',t['cidr'],'dev',t['interface']])]:
                if t.get(key):
                    try:
                        if key=='route_added':
                            existing=ip('-4','route','show','exact',t['robot']+'/32')
                            owned=any(r.get('dev')==t['interface'] and r.get('prefsrc')==t['host'] for r in existing)
                        else:
                            existing=ip('-4','address','show','dev',t['interface'])
                            owned=any(a.get('local')+'/'+str(a.get('prefixlen'))==t['cidr'] for i in existing for a in i.get('addr_info',[]) if a.get('family')=='inet')
                        if owned: run(args)
                        t[key]=False; self.save()
                    except Exception as exc: errors.append(str(exc))
            if errors: raise ValueError('Rollback incomplete: '+'; '.join(errors))
            self.tx=None
            if self.journal: self.journal.unlink(missing_ok=True)
            return {'rolled_back':True}
    def expire(self):
        while True:
            time.sleep(.5)
            with self.lock:
                if self.tx and not self.tx['confirmed'] and time.monotonic()>self.expiry:
                    try: self.rollback()
                    except Exception as exc: print('Rollback failed:',exc,flush=True)

class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(12)
        try:
            raw=self.rfile.readline(32769)
            if len(raw)>32768: raise ValueError('Request too large')
            d=json.loads(raw); n=self.server.network; op=d['op']
            if op=='inventory': out=n.inventory()
            elif op=='probe': out=n.probe(d['profile'])
            elif op=='apply': out=n.apply(d['profile'])
            elif op=='confirm': out=n.confirm()
            elif op=='rollback': out=n.rollback()
            elif op=='transaction':
                with n.lock: out={'transaction':n.tx}
            else: raise ValueError('Unknown operation')
            result={'ok':True,'data':out}
        except Exception as exc: result={'ok':False,'error':str(exc)}
        self.wfile.write(json.dumps(result).encode()+b'\n')
class Server(socketserver.ThreadingUnixStreamServer): daemon_threads=True

def main():
    p=argparse.ArgumentParser(); p.add_argument('--socket',default='/run/baxter-connect/agent.sock'); p.add_argument('--allow-interface',action='append',default=[]); p.add_argument('--web-uid',type=int,default=65534); p.add_argument('--journal',default='/var/lib/baxter-connect/network-transaction.json'); a=p.parse_args()
    path=Path(a.socket); path.parent.mkdir(mode=0o755,parents=True,exist_ok=True)
    if path.exists(): raise SystemExit('Socket exists: stop old agent and remove stale socket manually')
    journal=None
    if a.allow_interface:
        if os.geteuid()!=0: raise SystemExit('Root required for address changes')
        journal=Path(a.journal); journal.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    network=Network(a.allow_interface,journal)
    def terminate(signum,frame): raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,terminate)
    with Server(str(path),Handler) as s:
        s.network=network; os.chmod(path,0o600)
        if os.geteuid()==0: os.chown(path,a.web_uid,-1)
        threading.Thread(target=network.expire,daemon=True).start()
        try: s.serve_forever()
        except KeyboardInterrupt: pass
        finally:
            try: network.rollback()
            finally: path.unlink(missing_ok=True)
if __name__=='__main__': main()

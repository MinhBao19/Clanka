"""Loopback dashboard. Internal ROS endpoints are never user-selectable proxy destinations."""
import json, mimetypes, os, socket, urllib.request, urllib.error
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from configuration import Store, validate, deployment_env
ROOT=Path(__file__).resolve().parent
STORE=Store(os.environ.get('PROFILE_FILE','/data/profiles.json'))
AGENT=os.environ.get('AGENT_SOCKET','/run/baxter-connect/agent.sock')

def agent(op,data):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
        s.settimeout(18); s.connect(AGENT); s.sendall(json.dumps({'op':op,**data}).encode()+b'\n')
        with s.makefile('rb') as f: raw=f.readline(1048577)
    if len(raw)>1048576: raise ValueError('Agent response too large')
    result=json.loads(raw)
    if not result['ok']: raise ValueError(result['error'])
    return result['data']

class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup(); self.connection.settimeout(20)
    def response(self,body,code=200,mime='application/json'):
        self.send_response(code); self.send_header('Content-Type',mime); self.send_header('Content-Length',str(len(body))); self.send_header('Cache-Control','no-store'); self.send_header('X-Content-Type-Options','nosniff'); self.send_header('Referrer-Policy','no-referrer'); self.end_headers(); self.wfile.write(body)
    def reply(self,d,code=200): self.response(json.dumps(d,allow_nan=False).encode(),code)
    def error(self,code,message): self.reply({'error':message},code)
    def local(self):
        # Prevent ordinary cross-origin browser requests and DNS rebinding.
        try:
            host=self.headers.get('Host',''); authority=urlsplit('http://'+host)
            if authority.hostname not in ('localhost','127.0.0.1','::1') or authority.username or authority.path or authority.query or authority.fragment: return False
            origin=self.headers.get('Origin')
            if origin and origin!='http://'+host: return False
            if self.headers.get('Sec-Fetch-Site')=='cross-site': return False
            return True
        except ValueError: return False
    def read_body(self):
        n=int(self.headers.get('Content-Length','0'))
        if not 0<n<=16384 or self.headers.get('Content-Type','').split(';')[0]!='application/json': raise ValueError('Invalid JSON body')
        d=json.loads(self.rfile.read(n))
        if not isinstance(d,dict): raise ValueError('Expected JSON object')
        return d
    def proxy(self,url,data=None,timeout=4):
        try:
            req=urllib.request.Request(url,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
            try: r=urllib.request.urlopen(req,timeout=timeout)
            except urllib.error.HTTPError as exc: r=exc
            with r:
                body=r.read(1048577); code=r.code
            if len(body)>1048576: raise ValueError('Backend response too large')
            try: obj=json.loads(body)
            except ValueError: obj={'error':'Backend HTTP %s'%code}; code=code if code>=400 else 502
            self.reply(obj,code)
        except Exception as exc:
            if url.startswith('http://bridge:8090/'):
                self.error(503, 'Emulator is starting or reconnecting. If this persists, run ./start.sh and check ./logs.sh.')
            else:
                self.error(503,'Backend unavailable: '+str(exc))
    def do_POST(self):
        if not self.local(): self.error(403,'Local same-origin requests only'); return
        try:
            d=self.read_body(); path=self.path
            if path in ('/api/lab','/api/arm','/api/disarm','/api/target'):
                self.proxy('http://bridge:8090'+path[4:],d); return
            if path=='/api/profiles': self.reply(STORE.write(d['name'],d['profile'])); return
            if path=='/api/deployment': self.reply({'env':deployment_env(d['profile'])}); return
            if path.startswith('/api/network/'):
                op=path.rsplit('/',1)[1]
                if op not in ('inventory','probe','apply','confirm','rollback','transaction'): self.error(404,'Unknown network operation'); return
                args={'profile':validate(d['profile'])} if op in ('probe','apply') else {}
                self.reply(agent(op,args)); return
            self.error(404,'Unknown operation')
        except (FileNotFoundError,ConnectionRefusedError,PermissionError) as exc: self.error(503,'Host agent or profile storage unavailable: '+str(exc))
        except Exception as exc: self.error(400,str(exc))
    def do_GET(self):
        if not self.local(): self.error(403,'Local same-origin requests only'); return
        path=urlsplit(self.path).path
        try:
            if path=='/api/profiles': self.reply(STORE.read()); return
            if path=='/api/status': self.proxy('http://bridge:8090/status'); return
            if path=='/api/lab': self.proxy('http://bridge:8090/lab'); return
            pages={'/emulator':'index.html','/settings':'settings.html'}
            if path in pages: p=ROOT/pages[path]
            elif path.startswith('/static/'):
                p=(ROOT/path.lstrip('/')).resolve()
                if not p.is_relative_to(ROOT/'static'): self.error(403,'Invalid path'); return
            else: self.error(404,'Unknown path'); return
            if not p.is_file(): self.error(404,'Not found'); return
            self.response(p.read_bytes(),mime=mimetypes.guess_type(p)[0] or 'application/octet-stream')
        except Exception as exc: self.error(500,str(exc))
    def log_message(self,*args): pass
if __name__=='__main__': ThreadingHTTPServer(('0.0.0.0',8080),Handler).serve_forever()

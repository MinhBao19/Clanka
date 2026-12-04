"""Dependency-free REST client; UDP request/reply available on acquired sessions."""
import json
import socket
from urllib.parse import quote
from urllib.request import Request, urlopen

class RobotSimClient:
    def __init__(self,url):
        self.url=url.rstrip("/")+"/api/v1"
        self.sessions=[]
    def request(self,path,body=None):
        data=None if body is None else json.dumps(body,allow_nan=False).encode()
        with urlopen(Request(self.url+path,data=data,headers={"Content-Type":"application/json"}),timeout=5) as response:
            return json.load(response)
    def acquire(self,robot,name="python",timeout=2):
        session=Session(self,self.request("/controllers/register",dict(robot=robot,name=name,timeout=timeout)))
        self.sessions.append(session)
        return session
    def __enter__(self): return self
    def __exit__(self,*args):
        for session in self.sessions:
            session.close()

class Session:
    def __init__(self,client,registration):
        self.client=client
        self.token=registration["token"]
        self.robot=registration["robot"]
        self.sequence=0
    def message(self,operation,values=None,steps=1):
        self.sequence+=1
        return dict(token=self.token,sequence=self.sequence,operation=operation,values=values,steps=steps)
    def command(self,operation,values=None,steps=1):
        return self.client.request("/controllers/command",self.message(operation,values,steps))
    def get_state(self): return self.command("state")["state"]
    def set_joint_positions(self,positions): return self.command("joints",positions)
    def step(self,joint_positions=None,steps=1): return self.command("step",joint_positions,steps)
    def heartbeat(self): return self.command("heartbeat")
    def udp(self,address,operation,values=None):
        message=self.message(operation,values)
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
            sock.settimeout(1)
            sock.connect(address)
            sock.send(json.dumps(message,allow_nan=False).encode())
            result=json.loads(sock.recv(65535))
            if result["sequence"]!=message["sequence"]: raise RuntimeError("Sequence mismatch")
            return result
    def close(self):
        self.client.request("/controllers/release",self.message("heartbeat"))

    @property
    def interface_path(self):
        return "/robots/" + quote(self.robot,safe="") + "/interface"
    @property
    def capabilities(self):
        return self.client.request(self.interface_path)
    @property
    def groups(self):
        return self.capabilities["groups"]
    def semantic(self, operation, **kwargs):
        self.sequence += 1
        return self.client.request(self.interface_path+"/command",dict(operation=operation,token=self.token,sequence=self.sequence,**kwargs))
    def group(self,name):
        return JointGroup(self,name)
    def end_effector(self,name):
        return Tool(self,name)

class JointGroup:
    def __init__(self,session,name): self.session,self.name=session,name
    def get_state(self): return self.session.client.request(self.session.interface_path+"/groups/"+quote(self.name,safe="")+"/state")
    def set_positions(self,values): return self.session.semantic("positions",group=self.name,values=values)

class Tool:
    def __init__(self,session,name): self.session,self.name=session,name
    def set_pose(self,position,orientation): return self.session.semantic("pose",end_effector=self.name,target=dict(position=position,orientation=orientation))
    def set_opening(self,value): return self.session.semantic("gripper",end_effector=self.name,opening=value)
    def open(self): return self.set_opening(1.0)
    def close(self): return self.set_opening(0.0)

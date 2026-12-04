"""Validated, atomic local profile storage. Configuration is not activation."""
import ipaddress, json, os, re, tempfile, threading
from pathlib import Path

PORTS={'dashboard':8081,'viewer':6081,'robotsim_api':8000,'robotsim_udp':5550,'ros_master':11311,'pose':5005,'command':5007,'feedback':5010,'evaluation':5011}
DEFAULT={'backend':'robotsim','method':'existing','interface':'','host_ip':'','robot_ip':'','prefix':24,'ros_hostname':'','ports':PORTS,'auto_reconnect':True}

def ipv4(value,optional=True):
    if value=='' and optional: return ''
    if not isinstance(value,str): raise ValueError('Expected IPv4 string')
    a=ipaddress.IPv4Address(value)
    if a.is_multicast or a.is_unspecified or a.is_loopback or a.is_link_local or a.is_reserved: raise ValueError('Expected usable unicast IPv4 address')
    return str(a)

def profile_name(name):
    if not isinstance(name,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9 _.-]{0,63}',name): raise ValueError('Invalid profile name')
    return name

def validate(d):
    if not isinstance(d,dict) or set(d)-set(DEFAULT): raise ValueError('Unknown profile fields')
    x={**DEFAULT,**d}; x['ports']={**PORTS,**x['ports']}
    if x['backend'] not in ('emulator','gazebo','robotsim','physical'): raise ValueError('Unknown backend')
    if x['method'] not in ('existing','auto','static'): raise ValueError('Unknown network method')
    if not isinstance(x['interface'],str) or not re.fullmatch(r'[A-Za-z0-9_.:-]{0,32}',x['interface']): raise ValueError('Invalid interface name')
    for k in ('host_ip','robot_ip'): x[k]=ipv4(x[k])
    if type(x['prefix']) is not int or not 1<=x['prefix']<=32: raise ValueError('Invalid IPv4 prefix')
    if x['host_ip'] and x['robot_ip']:
        if x['host_ip']==x['robot_ip']: raise ValueError('Robot and host IPs must differ')
        if x['method']=='static':
            net=ipaddress.IPv4Network(x['host_ip']+'/'+str(x['prefix']),strict=False)
            if ipaddress.IPv4Address(x['robot_ip']) not in net: raise ValueError('Robot outside selected host subnet')
            if net.prefixlen<31 and any(ipaddress.IPv4Address(x[k]) in (net.network_address,net.broadcast_address) for k in ('host_ip','robot_ip')): raise ValueError('Network or broadcast address')
    if x['method']=='static' and not all(x[k] for k in ('host_ip','robot_ip','interface')): raise ValueError('Static mode needs host IP, robot IP and interface')
    if not isinstance(x['ros_hostname'],str) or not re.fullmatch(r'[A-Za-z0-9.-]{0,253}',x['ros_hostname']): raise ValueError('Invalid ROS hostname')
    if set(x['ports'])!=set(PORTS) or any(type(v) is not int or not 1<=v<=65535 for v in x['ports'].values()): raise ValueError('Invalid port')
    if x['ports']['dashboard'] in (x['ports']['viewer'],x['ports']['robotsim_api']): raise ValueError('Dashboard and viewer ports conflict')
    if len({x['ports'][k] for k in ('pose','command','feedback','evaluation')})!=4: raise ValueError('UDP ports must be distinct')
    if type(x['auto_reconnect']) is not bool: raise ValueError('Invalid reconnect setting')
    return x

class Store:
    def __init__(self,path): self.path=Path(path); self.lock=threading.RLock()
    def read(self):
        with self.lock:
            if not self.path.exists(): return {'profiles':{'Local RobotSim':validate({}),'Local Emulator':validate({'backend':'emulator'})},'selected':'Local RobotSim'}
            d=json.loads(self.path.read_text()); profiles={profile_name(k):validate(v) for k,v in d['profiles'].items()}
            if d['selected'] not in profiles: raise ValueError('Invalid selected profile')
            return {'profiles':profiles,'selected':d['selected']}
    def write(self,name,profile):
        name=profile_name(name); profile=validate(profile)
        with self.lock:
            d=self.read(); d['profiles'][name]=profile; d['selected']=name
            if len(d['profiles'])>100: raise ValueError('Maximum 100 profiles')
            self.path.parent.mkdir(parents=True,exist_ok=True)
            fd,tmp=tempfile.mkstemp(dir=str(self.path.parent))
            try:
                with os.fdopen(fd,'w') as f: json.dump(d,f,indent=2); f.flush(); os.fsync(f.fileno())
                os.replace(tmp,self.path)
            finally:
                if os.path.exists(tmp): os.unlink(tmp)
            return d

def deployment_env(p):
    p=validate(p)
    return 'WEB_PORT=%d\nROBOTSIM_API_PORT=%d\nROBOTSIM_UDP_HOST_PORT=%d\n'%(p['ports']['dashboard'],p['ports']['robotsim_api'],p['ports']['robotsim_udp'])

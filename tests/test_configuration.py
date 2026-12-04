import sys, tempfile, unittest, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'web')); sys.path.insert(0,str(ROOT/'networking'))
from configuration import validate,Store,deployment_env
from agent import Network
from unittest.mock import patch
class Config(unittest.TestCase):
    def test_persistence(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'profiles.json'; s=Store(path); self.assertEqual(s.read()['selected'],'Local RobotSim')
            s.write('Lab',{'backend':'physical','method':'static','interface':'eth9','host_ip':'192.168.10.100','robot_ip':'192.168.10.10'}); self.assertEqual(Store(path).read()['profiles']['Lab']['prefix'],24)
    def test_reject(self):
        for d in ({'interface':'eth0; whoami'},{'ports':{'dashboard':6081}},{'ports':{'dashboard':False}},{'host_ip':'127.0.0.1'},{'method':'static'},{'prefix':0},{'ports':{'pose':5007}},{'host_ip':'192.168.1.1','robot_ip':'192.168.1.1'}):
            with self.subTest(d=d),self.assertRaises((ValueError,TypeError)): validate(d)
    def test_ports(self): self.assertIn('WEB_PORT=9000',deployment_env({'ports':{'dashboard':9000}}))

class Agent(unittest.TestCase):
    def profile(self): return validate({'method':'static','interface':'eth9','host_ip':'192.168.10.100','robot_ip':'192.168.10.10'})
    def inventory(self): return {'interfaces':[{'ifname':'eth9','flags':['UP','LOWER_UP'],'link_type':'ether','addr_info':[]}],'routes':[],'neighbors':[]}
    def test_readonly_reject(self):
        with self.assertRaises(ValueError): Network().apply(self.profile())
    def test_default_route_protection(self):
        n=Network(['eth9']); inv=self.inventory(); inv['routes']=[{'dst':'default','dev':'eth9'}]
        with patch('agent.os.geteuid',return_value=0),patch('agent.platform.system',return_value='Linux'),patch.object(n,'inventory',return_value=inv),patch('agent.run') as run:
            with self.assertRaisesRegex(ValueError,'default'): n.apply(self.profile())
            run.assert_not_called()
    def test_overlap_protection(self):
        n=Network(['eth9']); inv=self.inventory(); inv['routes']=[{'dst':'192.168.10.0/24','dev':'eth0'}]
        with patch('agent.os.geteuid',return_value=0),patch('agent.platform.system',return_value='Linux'),patch.object(n,'inventory',return_value=inv),patch('agent.run') as run:
            with self.assertRaisesRegex(ValueError,'overlaps'): n.apply(self.profile())
            run.assert_not_called()
    def test_transaction_and_rollback(self):
        n=Network(['eth9']); inv=self.inventory(); calls=[]; state={'addr':False,'route':False}
        def run(args,**kwargs):
            calls.append(args)
            if args[:3]==['ip','address','add']: state['addr']=True
            if args[:3]==['ip','route','add']: state['route']=True
            if args[:3]==['ip','address','del']: state['addr']=False
            if args[:3]==['ip','route','del']: state['route']=False
        def ip(*args):
            if 'route' in args: return [{'dev':'eth9','prefsrc':'192.168.10.100'}] if state['route'] else []
            return [{'addr_info':[{'family':'inet','local':'192.168.10.100','prefixlen':24}]}] if state['addr'] else []
        with patch('agent.os.geteuid',return_value=0),patch('agent.platform.system',return_value='Linux'),patch.object(n,'inventory',return_value=inv),patch('agent.run',side_effect=run),patch('agent.ip',side_effect=ip):
            self.assertFalse(n.apply(self.profile())['confirmed']); self.assertTrue(n.confirm()['confirmed']); self.assertTrue(n.rollback()['rolled_back']); self.assertFalse(any(state.values())); self.assertEqual(calls[0][0],'arping')
    def test_failed_route_rolls_back(self):
        n=Network(['eth9']); inv=self.inventory(); calls=[]
        def run(args,**kwargs):
            calls.append(args)
            if args[:3]==['ip','route','add']: raise RuntimeError('conflict')
        def ip(*args):
            if 'route' in args: return []
            return [{'addr_info':[{'family':'inet','local':'192.168.10.100','prefixlen':24}]}]
        with patch('agent.os.geteuid',return_value=0),patch('agent.platform.system',return_value='Linux'),patch.object(n,'inventory',return_value=inv),patch('agent.run',side_effect=run),patch('agent.ip',side_effect=ip):
            with self.assertRaisesRegex(RuntimeError,'conflict'): n.apply(self.profile())
            self.assertIsNone(n.tx); self.assertTrue(any(x[:3]==['ip','address','del'] for x in calls))

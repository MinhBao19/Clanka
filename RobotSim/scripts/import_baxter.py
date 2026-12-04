import xml.etree.ElementTree as E, pathlib as P, shutil, numpy as np, trimesh, yaml
from scipy.spatial.transform import Rotation
out=P.Path(__file__).resolve().parents[1]; a=out/'assets/robots/baxter'; src=a/'source'
r=E.parse(src/'baxter_description/urdf/baxter_base/baxter_base.urdf.xacro').getroot(); p=E.parse(src/'baxter_description/urdf/pedestal/pedestal.xacro').getroot(); links={x.get('name'):x for x in list(r.findall('link'))+p.findall('link')}; joints=r.findall('joint')+p.findall('joint'); children={n:[] for n in links};
for j in joints: children[j.find('parent').get('link')].append(j)
m=E.Element('mujoco',model='baxter'); E.SubElement(m,'compiler',angle='radian',meshdir='meshes',fusestatic='false'); E.SubElement(m,'option',timestep='0.002'); assets=E.SubElement(m,'asset'); world=E.SubElement(m,'worldbody'); acts=E.SubElement(m,'actuator'); names=[]; meshes={}; (a/'meshes').mkdir(exist_ok=True)
def fmt(v): return ' '.join(str(float(x)) for x in v)
def origin(x):
 o=x.find('origin'); xyz='0 0 0' if o is None else o.get('xyz','0 0 0'); rpy='0 0 0' if o is None else o.get('rpy','0 0 0'); q=Rotation.from_euler('xyz',list(map(float,rpy.split()))).as_quat(); return {'pos':xyz,'quat':fmt(q[[3,0,1,2]])}
def body(n,parent,j=None):
 b=E.SubElement(parent,'body',name=n,**(origin(j) if j is not None else {})); l=links[n]; i=l.find('inertial');
 if i is not None:
  t=i.find('inertia'); mat=np.array([[float(t.get(k)) for k in row] for row in [('ixx','ixy','ixz'),('ixy','iyy','iyz'),('ixz','iyz','izz')]]); o=origin(i); q=list(map(float,o['quat'].split())); R=Rotation.from_quat(q[1:]+q[:1]).as_matrix(); mat=R@mat@R.T; ev,V=np.linalg.eigh(mat); 
  if np.linalg.det(V)<0: V[:,0]*=-1
  q=Rotation.from_matrix(V).as_quat(); E.SubElement(b,'inertial',pos=o['pos'],quat=fmt(q[[3,0,1,2]]),mass=i.find('mass').get('value'),diaginertia=fmt(ev))
 if j is not None and j.get('type')!='fixed':
  name=j.get('name'); lim=j.find('limit'); rng=lim.get('lower')+' '+lim.get('upper'); effort=min(float(lim.get('effort')),10 if name=='head_pan' else 100); E.SubElement(b,'joint',name=name,type='hinge',axis=j.find('axis').get('xyz'),range=rng,damping=j.find('dynamics').get('damping'),armature='0.02'); E.SubElement(acts,'position',name=name+'_position',joint=name,kp='80' if 'w' not in name else '30',kv='8' if 'w' not in name else '3',ctrlrange=rng,forcerange=f'{-effort} {effort}'); names.append(name)
 for kind in ['visual','collision']:
  for idx,g in enumerate(l.findall(kind)):
   geo=g.find('geometry')[0]; d=origin(g); d.update(name=f'{n}_{kind}_{idx}',group='2' if kind=='visual' else '3',contype='0' if kind=='visual' else '1',conaffinity='0' if kind=='visual' else '1',rgba='.65 .12 .10 1' if kind=='visual' else '.4 .4 .4 .25',mass='0');
   if geo.tag=='mesh':
    path=src/geo.get('filename').replace('package://',''); path=path.with_suffix('.STL'); scale=geo.get('scale','1 1 1'); key=(str(path),scale)
    if key not in meshes:
     mesh=trimesh.load_mesh(path); mesh.apply_scale(list(map(float,scale.split()))); mn=f'mesh_{len(meshes)}'; mesh.export(a/'meshes'/f'{mn}.stl'); E.SubElement(assets,'mesh',name=mn,file=f'{mn}.stl'); meshes[key]=mn
    d.update(type='mesh',mesh=meshes[key])
   elif geo.tag=='sphere': d.update(type='sphere',size=geo.get('radius'))
   elif geo.tag=='cylinder': d.update(type='cylinder',size=geo.get('radius')+' '+str(float(geo.get('length'))/2))
   elif geo.tag=='box': d.update(type='box',size=fmt(np.array(list(map(float,geo.get('size').split())))/2))
   else: raise ValueError(geo.tag)
   E.SubElement(b,'geom',**d)
 for c in children[n]: body(c.find('child').get('link'),b,c)
body('base',world)
# home: provisional bent elbows, symmetric arms
home=[0.0 if n=='head_pan' else {'s0':0.0,'s1':-0.6,'e0':0.0,'e1':1.2,'w0':0.0,'w1':0.4,'w2':0.0}[n.split('_')[1]] for n in names]; E.SubElement(E.SubElement(m,'keyframe'),'key',name='home',qpos=fmt(home),ctrl=fmt(home)); E.indent(m); E.ElementTree(m).write(a/'baxter.xml',encoding='unicode'); print(names, len(meshes));
c=yaml.safe_load(open('configs/multi_robot.yaml')); c['scene']['name']='baxter_workspace'; c['scene']['robots']=[dict(name='baxter',model_path='assets/robots/baxter/baxter.xml',model_format='mjcf',initial_keyframe='home',position=[0,0,0.925],orientation=[0,0,0,1])]; c['scene']['objects']=[]; (out/'configs/robot_profiles').mkdir(parents=True,exist_ok=True); (out/'configs/baxter.yaml').write_text(yaml.safe_dump(c,sort_keys=False)); groups={s+'_arm':[s+'_'+j for j in ['s0','s1','e0','e1','w0','w1','w2']] for s in ['left','right']}; groups['both_arms']=groups['left_arm']+groups['right_arm']; groups['head']=['head_pan']; (out/'configs/robot_profiles/baxter.yaml').write_text(yaml.safe_dump(dict(architecture='dual_arm',groups=groups,end_effectors={s+'_hand':dict(body=s+'_hand',group=s+'_arm') for s in ['left','right']}),sort_keys=False));

"""Kinematic tool adapter and evidence-based executor; no hardware commands."""
import copy
import hashlib
import json
import math
import threading
import time
import uuid
from pathlib import Path

import numpy as np
from reasoning.planner import validate_scene, _transform, RELATION_FIELDS


def pose_error(actual, target):
    a, b = np.array(actual), np.array(target)
    position = float(np.linalg.norm(a[:3, 3] - b[:3, 3]))
    angle = math.acos(float(np.clip((np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2, -1, 1)))
    return position, angle


def interpolate(a, b, fraction):
    a, b = np.array(a), np.array(b)
    result = np.eye(4)
    result[:3, 3] = a[:3, 3] * (1 - fraction) + b[:3, 3] * fraction
    rotation = a[:3, :3].T @ b[:3, :3]
    angle = math.acos(float(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
    if angle < 1e-8:
        result[:3, :3] = b[:3, :3]
    else:
        values, vectors = np.linalg.eig(rotation)
        axis = np.real(vectors[:, np.argmin(abs(values - 1))])
        axis /= np.linalg.norm(axis)
        skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        # Choose the sign consistent with the relative rotation.
        if np.sum(skew * (rotation - rotation.T)) < 0:
            skew = -skew
        theta = angle * fraction
        result[:3, :3] = a[:3, :3] @ (np.eye(3) + math.sin(theta) * skew + (1 - math.cos(theta)) * (skew @ skew))
    return result.tolist()


class KinematicBackend:
    """Replace this adapter with feedback-driven Baxter motion primitives later.

    Objects use a virtual top grasp. This is NOT IK, contact or liquid physics.
    """
    kind = 'kinematic_simulation'

    def reset(self, scene):
        self.objects = {o['object_id']: copy.deepcopy(o) for o in scene['objects']}
        self.tool = np.eye(4).tolist()
        self.tool[0][3], self.tool[2][3] = 0.4, 0.45
        self.held = None
        self.grasp = None
        self.open = True

    def tool_for_object(self, object_pose):
        # T_base_tool = T_base_object * inverse(T_tool_object).
        grasp = self.grasp if self.grasp is not None else np.linalg.inv(self.grasp_tool(object_pose)) @ np.array(object_pose)
        return (np.array(object_pose) @ np.linalg.inv(grasp)).tolist()

    @staticmethod
    def grasp_tool(object_pose):
        tool = np.array(object_pose).copy()
        tool[:3, 3] += tool[:3, :3] @ [0, 0, 0.08]
        return tool

    def observe(self):
        return dict(tool=copy.deepcopy(self.tool), held=self.held, gripper_open=self.open,
                    objects=copy.deepcopy(list(self.objects.values())),
                    attachment_transform=self.grasp.tolist() if self.grasp is not None else None)

    def move(self, pose):
        self.tool = copy.deepcopy(pose)
        if self.held:
            self.objects[self.held]['transform'] = (np.array(pose) @ self.grasp).tolist()


class Executor:
    def __init__(self, scene, output='recordings/tabletop', backend=None):
        self.lock = threading.RLock()
        self.output = Path(output)
        self.backend = backend or KinematicBackend()
        self.revision = 0
        self.reset(scene)

    def reset(self, scene):
        normalized = validate_scene(scene)
        if normalized['frame_id'] != 'base':
            raise ValueError('Calibrate scene into base first; frame labels alone do not transform poses')
        # A deliberately bounded demo workspace, not a Baxter reachability model.
        for obj in normalized['objects']:
            self.check_pose(obj['transform'])
        if hasattr(self, 'run_id'):
            self.stop('Scene reset')
        self.initial = copy.deepcopy(normalized)
        self.backend.reset(normalized)
        self.plan = None
        self.status = 'idle'
        self.index = 0
        self.active = None
        self.results = []
        self.sim_time = 0.0
        self.run_id = uuid.uuid4().hex
        self.error = None
        self.fault = 'none'
        self.run_dir = None
        self.sequence = 0
        self.tick_count = 0
        self.evidence_error = None
        self.revision += 1

    def current_scene(self):
        return dict(frame_id='base', objects=copy.deepcopy(list(self.backend.objects.values())))

    def prepare(self, result):
        if self.status in ('running','paused','ready'):
            raise ValueError('Finish or stop the current command before planning another')
        if self.backend.held:
            raise ValueError('An object is still held; resume the interrupted command first')
        if result.get('status') != 'success':
            raise ValueError(result.get('message','The requested action is not possible'))
        if not result.get('actions'):
            raise ValueError('This action is already done: the requested objects are already at the destination')
        # Moving occupied supports requires a carrier/contents model we do not have.
        picked={a['object_id']:i for i,a in enumerate(result['actions']) if a['action']=='pick_up'}
        for obj in self.backend.objects.values():
            parent=obj.get('on_target_id') or obj.get('inside_target_id')
            if parent in picked and (obj['object_id'] not in picked or picked[obj['object_id']]>picked[parent]):
                raise ValueError('Cannot move an occupied support/container; move its contents first')
        return None

    def start_command(self):
        # Retain poses, grasp state and monotonic session time; only command bookkeeping changes.
        self.initial = self.current_scene()
        self.run_id = uuid.uuid4().hex
        self.run_dir = None
        self.sequence = 0
        self.error = self.evidence_error = None
        self.command_start_time = self.sim_time

    def completed_action(self, action):
        obj=self.backend.objects[action['object_id']]
        if action['action']=='pick_up':
            obj['on_target_id']=obj['inside_target_id']=None
        elif action['action']=='tilt_wrist':
            field=RELATION_FIELDS[action['relation']]
            obj[field]=action['target_id']
        elif action['action']=='release' and action.get('purpose')=='return':
            origin=next(o for o in self.initial['objects'] if o['object_id']==action['object_id'])
            obj['on_target_id']=origin.get('on_target_id')
            obj['inside_target_id']=origin.get('inside_target_id')
        elif action['action']=='release':
            relation='inside_target_id' if action.get('purpose')=='drop' else 'on_target_id'
            obj[relation]=action['target_id']

    def save_session(self, path):
        state=dict(schema_version=1, backend=self.backend.kind, active_arm=getattr(getattr(self,'model',None),'arm',None), model_signature=getattr(self,'model_signature',None), trajectory_sha256=getattr(self,'trajectory_sha256',None), scene=self.current_scene(), command_initial=self.initial, observation=self.backend.observe(), plan=self.plan,
                   run_id=self.run_id, run_dir=str(self.run_dir) if self.run_dir else None,
                   status=self.status,index=self.index,results=self.results,sim_time=self.sim_time,
                   tick_count=self.tick_count,sequence=self.sequence,error=self.error,
                   command_start_time=getattr(self,'command_start_time',0),
                   cursor=getattr(self,'cursor',0),robot_sample=getattr(self,'sample',None))
        state['checkpoint_sha256']=hashlib.sha256(json.dumps(state,sort_keys=True,allow_nan=False).encode()).hexdigest()
        temporary=path.with_suffix('.tmp')
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary.write_text(json.dumps(state,allow_nan=False))
        temporary.replace(path)

    def restore_session(self, path):
        state=json.loads(path.read_text())
        digest=state.pop('checkpoint_sha256',None)
        if digest!=hashlib.sha256(json.dumps(state,sort_keys=True,allow_nan=False).encode()).hexdigest():
            raise ValueError('Session checkpoint integrity check failed; preserve the file for recovery')
        if state.get('model_signature')!=getattr(self,'model_signature',None):
            raise ValueError('Robot model/keyframes changed; saved state requires explicit reconciliation')
        if state.get('active_arm')!=getattr(getattr(self,'model',None),'arm',None):
            raise ValueError('Active robot arm changed; saved state requires explicit reconciliation')
        if state.get('schema_version')!=1 or state.get('backend')!=self.backend.kind:
            raise ValueError('Session checkpoint schema/backend does not match this simulator')
        scene=validate_scene(state['scene'])
        self.initial=state.get('command_initial',scene)
        self.backend.reset(scene)
        for key in ('run_id','index','results','sim_time','tick_count','sequence','error','plan','command_start_time'):
            setattr(self,key,state[key])
        self.run_dir=Path(state['run_dir']) if state['run_dir'] else None
        self.status='stopped' if state['status'] in ('running','paused','ready') else state['status']
        if hasattr(self,'model') and state['robot_sample']:
            self.apply_sample(state['robot_sample'])
            self.cursor=state['cursor']
            if self.run_dir and (self.run_dir/'trajectory.json').exists():
                trajectory_path=self.run_dir/'trajectory.json'
                self.trajectory_sha256=hashlib.sha256(trajectory_path.read_bytes()).hexdigest()
                if self.trajectory_sha256!=state.get('trajectory_sha256'):
                    raise ValueError('Saved trajectory identity mismatch; do not resume automatically')
                self.trajectory=json.loads(trajectory_path.read_text())
                if self.status=='stopped':
                    expected=self.trajectory['samples'][self.cursor]
                    for arm in ('left','right'):
                        if not np.allclose(expected[arm]['positions_rad'],state['robot_sample'][arm]['positions_rad'],atol=1e-9):
                            raise ValueError('Saved joints and trajectory cursor disagree; reconciliation required')
        observation=state['observation']
        self.backend.tool=observation['tool']
        self.backend.held=observation['held']
        self.backend.open=observation['gripper_open']
        self.backend.grasp=np.array(observation['attachment_transform']) if observation['attachment_transform'] else None
        self.revision+=1

    @staticmethod
    def check_pose(pose):
        pose = _transform(pose, 'target')
        x, y, z = [row[3] for row in pose[:3]]
        if not (0 <= x <= 1.1 and -0.65 <= y <= 0.65 and 0 <= z <= 0.8):
            raise ValueError('Pose outside demo workspace x=[0,1.1], y=[-.65,.65], z=[0,.8] m')
        return pose

    def load(self, result, prepared=None):
        if self.status in ('running', 'paused'):
            raise ValueError('Finish or stop the current command before loading a plan')
        if result.get('status') != 'success':
            raise ValueError(result.get('message', 'Planner did not produce a successful plan'))
        actions = result.get('actions')
        if not isinstance(actions, list) or len(actions) > 256:
            raise ValueError('Expected at most 256 actions')
        known = self.backend.objects
        allowed = {'pick_up', 'move_to', 'release', 'tilt_wrist', 'return_upright'}
        held = None
        for action in actions:
            if not isinstance(action, dict) or set(action) - {'action','object_id','target_id','target_transform','purpose','relation','angle_rad','axis_object'}:
                raise ValueError('Unknown action fields')
            if action.get('action') not in allowed or action.get('object_id') not in known:
                raise ValueError('Unknown action or object')
            if 'target_id' in action and action['target_id'] not in known:
                raise ValueError('Unknown destination')
            kind = action['action']
            if kind == 'pick_up':
                if held is not None:
                    raise ValueError('Cannot pick up while holding another object')
                held = action['object_id']
            elif held != action['object_id']:
                raise ValueError('Action requires its object to be held')
            if kind in ('move_to', 'tilt_wrist', 'return_upright'):
                self.check_pose(action.get('target_transform'))
            if 'target_transform' in action:
                self.check_pose(action['target_transform'])
            if kind == 'release':
                held = None
        if held:
            raise ValueError('Plan must end with the gripper empty')
        self.prepare(result)
        self.start_command()
        self.plan = copy.deepcopy(result)
        self.index, self.results, self.active = 0, [], None
        self.status = 'ready'
        self.run_dir = self.output / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.write('manifest.json', dict(schema_version=1, run_id=self.run_id,
                   plan_sha256=hashlib.sha256(json.dumps(self.plan, sort_keys=True, allow_nan=False).encode()).hexdigest(),
                   dt=.05, frame_id='base', units='metres/radians',
                   backend=self.backend.kind, scene=self.initial, plan=self.plan,
                   tolerances=dict(position_m=0.005, orientation_rad=0.03),
                   limitations=['No Baxter IK or collision/contact physics', 'Pouring is orientation only; liquid transfer unverifiable']))
        self.event('plan_loaded', actions=len(actions))
        self.revision += 1

    def write(self, name, value):
        if self.run_dir and not self.evidence_error:
            target = self.run_dir / name
            temporary = target.with_suffix(target.suffix + '.tmp')
            temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
            temporary.replace(target)

    def event(self, kind, **fields):
        if self.run_dir and not self.evidence_error:
            self.sequence += 1
            value = dict(sequence=self.sequence, tick=self.tick_count, monotonic_ns=time.monotonic_ns(), schema_version=1, run_id=self.run_id, step_id=(f'{self.run_id}:{self.index}' if kind in ('started','observed','completed','failed','object_lost') else None),
                         sim_time=self.sim_time, timestamp_ns=time.time_ns(), event=kind, **fields)
            with (self.run_dir / 'events.jsonl').open('a') as stream:
                stream.write(json.dumps(value, allow_nan=False) + '\n')

    def play(self):
        if self.status not in ('ready', 'paused'):
            raise ValueError('Generate a new plan or resume an interrupted command first')
        self.status = 'running'
        self.event('resumed')

    def pause(self):
        if self.status == 'running':
            self.status = 'paused'
            self.event('paused')

    def stop(self, reason='Operator stop'):
        if getattr(self, 'status', 'idle') in ('running', 'paused', 'ready'):
            self.status, self.active = 'stopped', None
            self.error = reason
            self.event('stopped', reason=reason)
            self.write('validation.json', self.validation())

    def begin(self):
        action = self.plan['actions'][self.index]
        obj = self.backend.objects[action['object_id']]
        kind = action['action']
        if kind == 'pick_up':
            if self.backend.held is not None:
                raise ValueError('Gripper not empty')
            target = self.backend.grasp_tool(obj['transform']).tolist()
        else:
            if self.backend.held != action['object_id']:
                raise ValueError('Held object feedback does not match plan')
            target = self.backend.tool_for_object(action.get('target_transform', obj['transform']))
        self.check_pose(target)
        if kind == 'tilt_wrist':
            angle = action.get('angle_rad')
            axis = action.get('axis_object')
            if type(angle) not in (int, float) or not math.isfinite(angle) or abs(angle) > math.pi:
                raise ValueError('Tilt requires a finite angle within pi radians')
            if not isinstance(axis, list) or len(axis) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) for x in axis):
                raise ValueError('Tilt requires a finite object-frame axis')
            axis = np.array(axis, dtype=float)
            if not math.isclose(float(np.linalg.norm(axis)), 1., abs_tol=1e-6):
                raise ValueError('Tilt axis must be a unit vector')
            x,y,z = axis
            skew = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
            expected = np.array(obj['transform'])[:3,:3] @ (np.eye(3) + math.sin(angle)*skew + (1-math.cos(angle))*(skew@skew))
            if not np.allclose(expected, np.array(action['target_transform'])[:3,:3], atol=1e-6):
                raise ValueError('Tilt angle/axis conflicts with target orientation')
        distance, angle = pose_error(self.backend.tool, target)
        duration = max(0.4, distance / 0.18, angle / 0.8)
        self.active = dict(action=action, start=copy.deepcopy(self.backend.tool), target=target,
                           elapsed=0., duration=duration)
        self.event('started', intended=action, tool_target=target, observation=self.backend.observe())

    def tick(self, dt=0.05):
        if not math.isfinite(dt) or not 0 < dt <= .05:
            raise ValueError('Tick must be positive and at most 0.05 seconds')
        if self.status != 'running':
            return
        self.revision += 1
        try:
            if self.index >= len(self.plan['actions']):
                self.finish()
                return
            if self.active is None:
                self.begin()
            task = self.active
            self.tick_count += 1
            self.sim_time += dt
            task['elapsed'] += dt
            if self.fault != 'stall':
                self.backend.move(interpolate(task['start'], task['target'], min(1., task['elapsed'] / task['duration'])))
            if self.fault == 'drop' and self.backend.held:
                self.backend.held, self.backend.grasp = None, None
                self.backend.open = True
                self.event('object_lost', observation=self.backend.observe())
            self.event('observed', observation=self.backend.observe())
            if task['action']['action'] != 'pick_up' and self.backend.held != task['action']['object_id']:
                raise ValueError('Object lost during action')
            if task['elapsed'] > task['duration'] + 1.0:
                raise ValueError('Motion timeout')
            if task['elapsed'] < task['duration']:
                return
            error_m, error_rad = pose_error(self.backend.tool, task['target'])
            if error_m > 0.005 or error_rad > 0.03:
                return
            action = task['action']
            kind, oid = action['action'], action['object_id']
            if kind == 'pick_up':
                self.backend.held, self.backend.open = oid, False
                self.backend.grasp = np.linalg.inv(np.array(self.backend.tool)) @ np.array(self.backend.objects[oid]['transform'])
            else:
                if self.backend.held != oid:
                    raise ValueError('Object lost during action')
                if 'target_transform' in action:
                    p, a = pose_error(self.backend.objects[oid]['transform'], action['target_transform'])
                    if p > 0.005 or a > 0.03:
                        raise ValueError('Observed object pose differs from intention')
                if kind == 'release':
                    self.backend.held, self.backend.grasp, self.backend.open = None, None, True
            result = dict(step=self.index, action=kind, position_error_m=error_m,
                          orientation_error_rad=error_rad, status='passed', evidence_source=self.backend.kind)
            self.completed_action(action)
            self.results.append(result)
            self.event('completed', result=result, observation=self.backend.observe())
            self.index += 1
            self.active = None
            if self.index == len(self.plan['actions']):
                self.finish()
        except (ValueError, KeyError, OSError) as exc:
            if isinstance(exc, OSError):
                self.evidence_error = str(exc)
            self.results.append(dict(step=self.index, status='failed', reason=str(exc),
                                     action=self.plan['actions'][self.index]['action']))
            self.error, self.status, self.active = str(exc), 'failed', None
            self.event('failed', reason=self.error, observation=self.backend.observe())
            self.write('validation.json', self.validation())
        self.revision += 1

    def finish(self):
        self.status = 'completed'
        self.event('finished', observation=self.backend.observe())
        self.write('validation.json', self.validation())

    def validation(self):
        expected = {o['object_id']: o for o in (self.plan or {}).get('final_scene', {}).get('objects', [])}
        checks = []
        for oid, goal in expected.items():
            p, a = pose_error(self.backend.objects[oid]['transform'], goal['transform'])
            checks.append(dict(object_id=oid, position_error_m=p, orientation_error_rad=a,
                               passed=p <= .005 and a <= .03))
        pouring = any(a['action'] == 'tilt_wrist' for a in (self.plan or {}).get('actions', []))
        return dict(run_id=self.run_id, backend=self.backend.kind, execution_status=self.status,
                    simulated_motion_passed=self.status == 'completed' and bool(checks) and not self.evidence_error and all(c['passed'] for c in checks),
                    physical_task_validated=False, liquid_transfer='unverifiable' if pouring else 'not_applicable',
                    steps=self.results, final_object_checks=checks, error=self.error)

    def snapshot(self):
        return dict(run_id=self.run_id, status=self.status, index=self.index,
                    sim_time=self.sim_time, plan=self.plan, fault=self.fault,
                    observation=self.backend.observe(), active=self.active,
                    validation=self.validation(), run_dir=str(self.run_dir) if self.run_dir else None)

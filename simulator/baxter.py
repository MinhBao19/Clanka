"""GUI-stepped playback of the branch's actual Baxter IK motion compiler."""
import copy
import hashlib
from motion.kinematics import MJCF, URDF
from motion.keyframes import KEYFRAMES
import json
import math

import numpy as np

from motion.kinematics import BaxterKinematics
from motion.trajectory import compile_trajectory
from .engine import Executor, pose_error


class BaxterExecutor(Executor):
    """Execute compiled joint samples; no physical ROS publishers are used."""
    def __init__(self, scene, output='recordings/tabletop', arm='right'):
        self.model_signature=hashlib.sha256(b''.join(p.read_bytes() for p in (MJCF,URDF,KEYFRAMES))).hexdigest()
        self.model = BaxterKinematics(arm)
        super().__init__(scene, output)

    def reset(self, scene):
        super().reset(scene)
        self.backend.kind = 'mujoco_baxter_kinematic'
        self.cursor = 0
        self.trajectory = None
        self.sample = dict(
            time_s=0., action_index=-1, phase='home', action='initial',
            held_object_id=None, tool_pose=self.model.forward(self.model.start_positions[self.model.arm]).tolist(),
            tool_target=self.model.forward(self.model.start_positions[self.model.arm]).tolist(),
            object_poses={o['object_id']:o['transform'] for o in self.initial['objects']},
            **{arm:dict(positions_rad=self.model.start_positions[arm].tolist(), velocities_rad_s=[0.]*7,
                         gripper_open=1.) for arm in ('left','right')})
        self.apply_sample(self.sample)

    def apply_sample(self, sample):
        self.sample = sample
        self.backend.tool = self.model.forward(sample[self.model.arm]['positions_rad']).tolist()
        self.backend.held = sample['held_object_id']
        self.backend.open = sample[self.model.arm]['gripper_open'] > .5
        for oid, pose in sample['object_poses'].items():
            self.backend.objects[oid]['transform'] = copy.deepcopy(pose)
        self.backend.grasp = (np.linalg.inv(np.array(self.backend.tool)) @
                              np.array(self.backend.objects[self.backend.held]['transform'])
                              if self.backend.held else None)
        self.links = {name:pose.tolist() for name,pose in self.model.links(
            sample['left']['positions_rad'], sample['right']['positions_rad'],
            grippers={arm:sample[arm]['gripper_open'] for arm in ('left','right')}).items()}

    def prepare(self, result):
        super().prepare(result)
        if getattr(self,'_loading_prepared',False):
            return None
        # A separate model keeps IK compilation off the live execution lock/model.
        return compile_trajectory(result, self.current_scene(), BaxterKinematics(self.model.arm),
                                  sample_hz=20,
                                  initial_positions_rad={
                                      arm: self.sample[arm]["positions_rad"]
                                      for arm in ("left", "right")
                                  },
                                  initial_gripper_open={
                                      arm: self.sample[arm]["gripper_open"]
                                      for arm in ("left", "right")
                                  })

    def load(self, result, prepared=None):
        trajectory = prepared if prepared is not None else self.prepare(result)
        if len(trajectory['samples']) > 50000:
            raise ValueError('Trajectory exceeds 50000 sample limit')
        # Parent validation must not compile twice.
        self._loading_prepared=True
        try:
            super().load(result)
        finally:
            self._loading_prepared=False
        self.trajectory = trajectory
        self.cursor = 0
        self.command_start_time = self.sim_time
        self.apply_sample(trajectory['samples'][0])
        self.write('trajectory.json', trajectory)
        self.trajectory_sha256=hashlib.sha256((self.run_dir/'trajectory.json').read_bytes()).hexdigest()
        manifest = json.loads((self.run_dir/'manifest.json').read_text())
        manifest.update(backend=self.backend.kind, active_arm=self.model.arm,
                        joint_names=trajectory['joint_names'], sample_hz=20,
                        initial_joint_state=trajectory['samples'][0],
                        limitations=['Kinematic IK and joint limits; no collision/contact or liquid physics',
                                     'Motion compiler snaps released props to the planned placement pose'])
        self.write('manifest.json', manifest)

    def play(self):
        if self.status=='stopped' and self.trajectory is not None and self.cursor<len(self.trajectory['samples'])-1:
            self.status='paused'
        super().play()

    def tick(self, dt=.05):
        if not math.isfinite(dt) or not 0 < dt <= .05:
            raise ValueError('Tick must be positive and at most 0.05 seconds')
        if self.status != 'running':
            return
        self.revision += 1
        try:
            if self.fault == 'stall':
                raise ValueError('Injected actuator stall; trajectory playback stopped')
            if self.cursor >= len(self.trajectory['samples'])-1:
                self.finish()
                return
            self.sim_time += dt
            self.tick_count += 1
            next_cursor = min(len(self.trajectory['samples'])-1, int(round((self.sim_time-self.command_start_time)*20)))
            for cursor in range(self.cursor+1, next_cursor+1):
                sample = self.trajectory['samples'][cursor]
                index = sample['action_index']
                action = self.plan['actions'][index]
                if self.active is None:
                    self.index = index
                    self.active = dict(action=action, start=copy.deepcopy(self.backend.tool),
                                       target=sample['tool_target'], elapsed=0., duration=0.)
                    self.event('started', intended=action, tool_target=sample['tool_target'],
                               observation=self.backend.observe())
                previously_held = self.backend.held
                before_release = copy.deepcopy(self.backend.objects[previously_held]['transform']) if previously_held else None
                self.apply_sample(sample)
                if previously_held is None and self.backend.held:
                    obj=self.backend.objects[self.backend.held]
                    obj['on_target_id']=obj['inside_target_id']=None
                    self.event('attached', object_id=self.backend.held, observation=self.backend.observe())
                if previously_held and self.backend.held is None:
                    after_release = self.backend.objects[previously_held]['transform']
                    snap_m, snap_rad = pose_error(before_release, after_release)
                    self.event('release_pose_snap', object_id=previously_held,
                               before=before_release, after=after_release,
                               position_change_m=snap_m, orientation_change_rad=snap_rad,
                               policy='compiler_planned_pose_snap')
                self.active['target'] = sample['tool_target']
                if self.fault == 'drop' and self.backend.held:
                    self.backend.held, self.backend.grasp = None, None
                    self.event('object_lost', observation=self.backend.observe())
                    raise ValueError('Injected loss of held object')
                self.cursor = cursor
                self.event('observed', observation=self.backend.observe(),
                           joints={arm:sample[arm] for arm in ('left','right')}, phase=sample['phase'])
                # Joint interpolation may have transient Cartesian error; validate IK knots.
                knot = any(k['sample_index']==cursor for k in self.trajectory['keyframes'])
                p,a = pose_error(self.backend.tool,sample['tool_target'])
                if knot and (p > self.model.position_tolerance_m or a > self.model.rotation_tolerance_rad):
                    raise ValueError('Baxter FK failed keyframe pose tolerance')
                final = cursor==len(self.trajectory['samples'])-1
                boundary = final or self.trajectory['samples'][cursor+1]['action_index']!=index
                if boundary:
                    result = dict(step=index, action=action['action'], status='passed',
                                  position_error_m=p, orientation_error_rad=a,
                                  evidence_source=self.backend.kind)
                    self.completed_action(action)
                    self.results.append(result)
                    self.event('completed', result=result, observation=self.backend.observe())
                    self.active = None
                    self.index = index+1
                if final:
                    self.finish()
        except (ValueError, KeyError, OSError) as exc:
            if isinstance(exc,OSError):
                self.evidence_error = str(exc)
            self.results.append(dict(step=self.index,action=self.plan['actions'][self.index]['action'],
                                     status='failed',reason=str(exc)))
            self.error,self.status,self.active=str(exc),'failed',None
            self.event('failed',reason=self.error,observation=self.backend.observe())
            self.write('validation.json',self.validation())

    def validation(self):
        result = super().validation()
        result.update(robot_ik_checked=self.trajectory is not None, collision_checked=False,
                      release_pose_policy='compiler_planned_pose_snap',
                      object_placement_evidence='planned pose imposed at release; not independent settling evidence',
                      physical_task_validated=False)
        return result

    def snapshot(self):
        snapshot = super().snapshot()
        snapshot['robot'] = dict(arm=self.model.arm,links=copy.deepcopy(self.links),
                                sample=copy.deepcopy(self.sample))
        return snapshot

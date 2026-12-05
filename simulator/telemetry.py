"""Rerun adapter: actual and intended poses, tool path and execution events."""
import json
import subprocess
from pathlib import Path
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from motion.voxels import voxel_mesh


class RerunSink:
    def __init__(self, connect=None, save=None):
        self.recording = rr.RecordingStream('baxter_tabletop_execution')
        if connect:
            self.recording.connect_grpc(connect)
        elif save:
            Path(save).parent.mkdir(parents=True, exist_ok=True)
            self.recording.save(save)
        else:
            viewer = Path(__file__).resolve().parents[1] / 'tools/rerun/view.sh'
            url = subprocess.check_output([str(viewer), '--ensure'], text=True, timeout=45).strip()
            self.recording.connect_grpc(url)
        self.recording.send_blueprint(rrb.Blueprint(rrb.Horizontal(
            rrb.Spatial3DView(origin='world', name='Tabletop execution'),
            rrb.TextLogView(origin='execution', name='Execution evidence'))))
        self.run = None
        self.display = None

    def log(self, snapshot):
        rec = self.recording
        rec.set_time('sim_time', duration=snapshot['sim_time'])
        display = snapshot.get('display', dict(show_labels=True, show_targets=True, show_path=True))
        if self.run != snapshot['run_id'] or self.display != display:
            self.display = display.copy()
            self.run = snapshot['run_id']
            self.meshes_logged = {}
            paths = getattr(self, 'entity_paths', set()) | {'world','world/table','world/tool','world/intention','world/intention/voxels','world/tool_path'}
            for path in paths:
                rec.log(path, rr.Clear())
            rec.log('world', rr.ViewCoordinates.RIGHT_HAND_Z_UP)
            rec.log('world/table', rr.Boxes3D(centers=[[.55, 0, -.025]], half_sizes=[[.55,.65,.025]], colors=[[95,105,115]]))
        rec.set_time('sim_time', duration=snapshot['sim_time'])
        self.entity_paths = {path for obj in snapshot['observation']['objects'] for path in ('world/objects/' + obj['object_id'], 'world/objects/' + obj['object_id'] + '/voxels')}
        robot = snapshot.get('robot')
        if robot:
            from motion.rerun_export import _static_robot, _link_path
            if not getattr(self, 'robot_geometry_ready', False):
                from motion.kinematics import BaxterKinematics
                self.robot_model = BaxterKinematics(robot['arm'])
                _static_robot(rec, self.robot_model, set(robot['links']))
                self.robot_geometry_ready = True
            for name, matrix in robot['links'].items():
                matrix = np.array(matrix)
                rec.log(_link_path(name), rr.Transform3D(translation=matrix[:3,3], mat3x3=matrix[:3,:3]))
            for arm in ('left','right'):
                rec.log(f'telemetry/baxter/{arm}/positions', rr.Scalars(robot['sample'][arm]['positions_rad']))
                rec.log(f'telemetry/baxter/{arm}/gripper', rr.Scalars(robot['sample'][arm]['gripper_open']))
        for obj in snapshot['observation']['objects']:
            self.object(rec, 'world/objects/' + obj['object_id'], obj['transform'], obj['tag'], [70,170,220], obj.get('size_m'), display['show_labels'])
        tool = np.array(snapshot['observation']['tool'])
        rec.log('world/tool', rr.Transform3D(translation=tool[:3,3], mat3x3=tool[:3,:3]))
        if not robot:
            rec.log('world/tool', rr.Boxes3D(half_sizes=[[.025,.025,.035]], colors=[[240,170,55]], labels=['legacy virtual gripper']))
        active = snapshot['active']
        if active:
            pose = active['action'].get('target_transform')
            if pose and display['show_targets']:
                source = next(o for o in snapshot['observation']['objects'] if o['object_id']==active['action']['object_id'])
                self.object(rec, 'world/intention', pose, 'intended object target', [100,240,100], source.get('size_m'), display['show_labels'], mesh_tag=source['tag'])
            else:
                rec.log('world/intention', rr.Clear())
                rec.log('world/intention/voxels', rr.Clear())
                getattr(self, 'meshes_logged', {}).pop('world/intention', None)
            if display['show_path']:
                rec.log('world/tool_path', rr.LineStrips3D([[np.array(active['start'])[:3,3], np.array(active['target'])[:3,3]]]))
            else:
                rec.log('world/tool_path', rr.Clear())
        else:
            rec.log('world/intention', rr.Clear())
            rec.log('world/intention/voxels', rr.Clear())
            getattr(self, 'meshes_logged', {}).pop('world/intention', None)
            rec.log('world/tool_path', rr.Clear())
        rec.log('execution/status', rr.TextLog(json.dumps(dict(status=snapshot['status'], step=snapshot['index'], validation=snapshot['validation']))))
        rec.flush(timeout_sec=0.1)

    def object(self, rec, path, pose, label, color, size=None, labels=True, mesh_tag=None):
        pose = np.array(pose)
        rec.log(path, rr.Transform3D(translation=pose[:3,3], mat3x3=pose[:3,:3]))
        signature = (label, mesh_tag, tuple(size) if size else None, labels)
        cache = getattr(self, 'meshes_logged', {})
        if cache.get(path) != signature:
            vertices, triangles, colors = voxel_mesh(mesh_tag or label, size_m=size)
            rec.log(path + '/voxels', rr.Mesh3D(vertex_positions=vertices, triangle_indices=triangles, vertex_colors=colors))
            rec.log(path, rr.Points3D([[0,0,0]], radii=.002, colors=[color], labels=[label] if labels else [], show_labels=labels))
            cache[path] = signature
            self.meshes_logged = cache

    def close(self):
        self.recording.flush(timeout_sec=2)
        self.recording.disconnect()

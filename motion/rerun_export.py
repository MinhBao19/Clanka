"""Columnar Rerun recording of a simulated Baxter motion plan."""

import json
from datetime import timedelta
from pathlib import Path
from threading import Event, Thread
from time import monotonic, time_ns
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from scipy.spatial.transform import Rotation

from .tabletop import table_boxes
from .voxels import object_size_m, voxel_mesh


APPLICATION_ID = "clanka"
TIMELINE = "sim_time"
CLOCK_PATH = "telemetry/sim/clock"
ROBOT_TRANSFORMS_PATH = "world/robot_transforms"
BATCH_SIZE = 256
LIVE_HISTORY_S = 30
LIVE_FLUSH_INTERVAL = timedelta(milliseconds=65)
LIVE_SAMPLE_WINDOW = 12
LIVE_BATCH_S = 0.055
VIEWER_POLL_S = 0.12
LIVE_ACK_TIMELINE = "live_sample"
ARM_NAMES = ("left", "right")
ARM_PALETTE = [(91, 155, 241), (250, 156, 76), (85, 202, 168), (194, 129, 238),
               (239, 103, 123), (223, 203, 81), (131, 191, 87)]
ACTION_LABELS = {"reach": "Reach", "reach_left": "Reach L", "tilt_right": "Tilt R",
                 "tilt_left": "Tilt L", "press_right": "Press R", "move_relative": "Move",
                 "pick_up": "Pick", "move_to": "Move", "tilt_wrist": "Tilt", "return_upright": "Upright",
                 "release": "Release", "wave_object": "Wave", "mix_wrist": "Mix"}
PHASE_LABELS = {"approach": "Prep", "capture": "Motion", "transport": "Carry",
                "pregrasp": "Prep", "hold_tilt": "Hold"}
JOINT_MODE_COLORS = {"IK": (94, 169, 236), "Recorded": (246, 172, 67),
                     "Gesture": (222, 143, 84), "Keyframe": (177, 134, 227), "Hold": (124, 135, 146),
                     "Measured": (85, 202, 168)}
HARDWARE_PATH = "telemetry/hardware"
OBJECT_TRAILS = "world/trails/objects"
TOOL_TRAILS = {
    "world/trails/tool_target": ("tool_target", (241, 165, 82)),
    "world/trails/tool_achieved": ("tool_pose", (88, 194, 226)),
}


def _tool_errors(samples):
    target = np.asarray([sample["tool_target"] for sample in samples])
    achieved = np.asarray([sample["tool_pose"] for sample in samples])
    distance = np.linalg.norm(target[:, :3, 3] - achieved[:, :3, 3], axis=1)
    rotation_delta = target[:, :3, :3] @ achieved[:, :3, :3].transpose(0, 2, 1)
    return distance, Rotation.from_matrix(rotation_delta).magnitude()


def _fixed_ranges(samples, model, object_styles):
    joint_peak = max(abs(angle) for sample in samples for arm in ARM_NAMES
                     for angle in sample[arm]["positions_rad"])
    velocity_peak = max(abs(rate) for sample in samples for arm in ARM_NAMES
                        for rate in sample[arm]["velocities_rad_s"])
    positions = 1.05 * max(1., joint_peak, np.max(np.abs(getattr(model, "limits", [0.]))))
    velocities = 1.05 * max(1., velocity_peak, np.max(getattr(model, "velocity_limits", [0.])))
    distance, rotation = _tool_errors(samples)
    plan_peak = max(max(sample["action_index"], len(sample["locked_joints_rad"])) for sample in samples)
    return {
        "positions": (-positions, positions),
        "velocities": (-velocities, velocities),
        "gripper": (-0.05, 1.05),
        "position_error": (0., 1.05 * max(0.004, float(distance.max()))),
        "orientation_error": (0., 1.05 * max(0.06, float(rotation.max()))),
        "plan": (-1.5, max(1.5, plan_peak + 0.5)),
        "object_size": (0., max(1., max((1.05 * max(size) for _, size in object_styles.values()), default=0.))),
        "hardware_error": (0., 0.1),
    }


def _blueprint(active_arm, ranges, object_poses, *, show_controller=False, show_hardware=False, show_camera=False):
    window_start = rrb.TimeRangeBoundary.cursor_relative(seconds=-LIVE_HISTORY_S)
    window_end = rrb.TimeRangeBoundary.cursor_relative()
    query = rrb.VisibleTimeRanges(timeline=TIMELINE, start=window_start, end=window_end)
    axis = rrb.TimeAxis(view_range=rrb.TimeRange(window_start, window_end))

    def plot(title, content, scale):
        return rrb.TimeSeriesView(
            name=title, origin="/telemetry", contents=content,
            axis_y=rrb.ScalarAxis(range=ranges[scale], zoom_lock=True),
            time_ranges=query if show_controller else None,
            axis_x=axis if show_controller else None,
        )

    arms = sorted(ARM_NAMES, key=lambda arm: arm != active_arm)
    hardware_plots = []
    if show_hardware:
        hardware_plots = [
            *(plot(f"{arm.title()} hardware angles (rad)",
                   [f"/{HARDWARE_PATH}/{arm}/{kind}" for kind in ("measured", "target")], "positions")
              for arm in arms),
            plot("Hardware tracking error (rad)", f"/{HARDWARE_PATH}/tracking_error_rad", "hardware_error"),
        ]
    speed_paths = [f"/telemetry/baxter/{arm}/velocities" for arm in arms]
    gripper_paths = [f"/telemetry/baxter/{arm}/gripper_open" for arm in arms]
    positions = [np.asarray(pose)[:3, 3] for pose in object_poses.values()]
    workspace = np.mean(positions, axis=0) if positions else np.zeros(3)
    side = 1 if active_arm == "left" else -1
    camera = rrb.EyeControls3D(
        position=workspace + [1.30, side * 1.55, 1.0],
        look_target=workspace + [-0.22, 0, 0.20],
        eye_up=[0, 0, 1],
    )
    logs = rrb.TextLogView(name="Action log", origin="/events")
    if show_controller:
        logs = rrb.Tabs(logs, rrb.TextDocumentView(name="Controller", origin="/metadata/controller"))
    if show_camera:
        logs = rrb.Tabs(rrb.Spatial2DView(name="Live camera", origin="/camera"),
                        rrb.TextDocumentView(name="Camera status", origin="/metadata/camera_image"), logs)
    recent_trails = rrb.VisibleTimeRanges(
        timeline=TIMELINE,
        start=rrb.TimeRangeBoundary.cursor_relative(seconds=-5),
        end=rrb.TimeRangeBoundary.cursor_relative(),
    )
    dashboard = rrb.Horizontal(
        rrb.Spatial3DView(
            name="Baxter", origin="/world", eye_controls=camera,
            background=rrb.Background(kind=rrb.components.BackgroundKind.GradientDark),
            overrides={f"/{path}": recent_trails for path in (OBJECT_TRAILS, *TOOL_TRAILS)},
        ),
        rrb.Vertical(
            rrb.Tabs(
                *hardware_plots,
                *(plot(f"{arm.title()} angles (rad)", f"/telemetry/baxter/{arm}/positions", "positions")
                  for arm in arms),
                plot("Joint speed (rad/s)", speed_paths, "velocities"),
                plot("Grippers", gripper_paths, "gripper"),
                plot("Position error (m)", "/telemetry/tool/position_error_m", "position_error"),
                plot("Angle error (rad)", "/telemetry/tool/orientation_error_rad", "orientation_error"),
                plot("Plan state", "/telemetry/plan/**", "plan"),
                plot("Joint locks (rad)", "/telemetry/locks/**", "positions"),
                plot("Object sizes (m)", "/telemetry/objects/**", "object_size"),
            ),
            logs,
            row_shares=[3, 2],
        ),
        column_shares=[3, 2],
    )
    return rrb.Blueprint(
        rrb.Vertical(
            dashboard,
            rrb.StateTimelineView(
                name="Timeline", origin="/events/timeline",
                time_ranges=query if show_controller else None,
                time_view=axis if show_controller else None,
            ),
            row_shares=[3, 1],
        ),
        rrb.TimePanel(timeline=TIMELINE),
        auto_layout=False,
        auto_views=False,
    )


def _time(seconds):
    return [rr.TimeColumn(TIMELINE, duration=np.rint(
        np.asarray(seconds, dtype=np.float64) * 1e9
    ).astype("timedelta64[ns]"))]


def _transforms(recording, path, indexes, matrices):
    transforms = np.asarray(matrices, dtype=np.float64)
    recording.send_columns(
        path,
        indexes=indexes,
        columns=rr.Transform3D.columns(
            translation=transforms[:, :3, 3],
            quaternion=Rotation.from_matrix(transforms[:, :3, :3]).as_quat(),
        ),
        strict=True,
    )


def _scalars(recording, path, indexes, values):
    array = np.asarray(values, dtype=np.float64)
    columns = rr.Scalars.columns(scalars=array.reshape(-1))
    if array.ndim == 2:
        columns = columns.partition([array.shape[1]] * len(array))
    recording.send_columns(path, indexes=indexes, columns=columns, strict=True)


def _entity_part(name):
    return rr.escape_entity_path_part(str(name))


def _axes(recording, path, length=0.06, *, static=True):
    recording.log(
        path,
        rr.Arrows3D(
            vectors=np.eye(3) * length,
            colors=[(243, 102, 97), (113, 218, 163), (107, 168, 248)],
            radii=0.0025,
        ),
        static=static,
    )


def _link_path(name):
    # This is the world/bodies namespace used by the native twin bridge.
    return f"world/bodies/{_entity_part(name)}"


def _robot_transform_columns(link_poses):
    names = tuple(link_poses[0])
    poses = np.asarray([[frame[name] for name in names] for frame in link_poses]).reshape(-1, 4, 4)
    children = [f"tf#/{_link_path(name)}" for name in names]
    columns = rr.Transform3D.columns(
        translation=poses[:, :3, 3], quaternion=Rotation.from_matrix(poses[:, :3, :3]).as_quat(),
        child_frame=children * len(link_poses), parent_frame=["tf#/world/bodies"] * len(poses),
    )
    return len(names), columns


def _write_robot_transforms(recording, times, transform_batch):
    link_count, columns = transform_batch
    sim_times = np.repeat(times, link_count)
    log_time = rr.TimeColumn("log_time", timestamp=np.full(len(sim_times), np.datetime64(time_ns(), "ns")))
    recording.send_columns(ROBOT_TRANSFORMS_PATH, indexes=[*_time(sim_times), log_time], columns=columns, strict=True)


def _geometry(mj_model, geom_id):
    import mujoco

    kind = mujoco.mjtGeom(mj_model.geom_type[geom_id])
    size = mj_model.geom_size[geom_id]
    rgba = mj_model.geom_rgba[geom_id]
    material_id = int(mj_model.geom_matid[geom_id])
    if material_id >= 0 and np.array_equal(rgba, np.array([0.5, 0.5, 0.5, 1.0])):
        rgba = mj_model.mat_rgba[material_id]
    color = np.rint(np.clip(rgba, 0, 1) * 255).astype(np.uint8)

    if kind == mujoco.mjtGeom.mjGEOM_MESH:
        mesh_id = int(mj_model.geom_dataid[geom_id])
        vertex_start = int(mj_model.mesh_vertadr[mesh_id])
        vertex_end = vertex_start + int(mj_model.mesh_vertnum[mesh_id])
        face_start = int(mj_model.mesh_faceadr[mesh_id])
        face_end = face_start + int(mj_model.mesh_facenum[mesh_id])
        return rr.Mesh3D(
            vertex_positions=mj_model.mesh_vert[vertex_start:vertex_end],
            triangle_indices=mj_model.mesh_face[face_start:face_end],
            albedo_factor=color,
        )
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return rr.Boxes3D(half_sizes=[size], colors=[color], fill_mode="solid")
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return rr.Ellipsoids3D(radii=[size[0]], colors=[color], fill_mode="solid")
    if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        return rr.Ellipsoids3D(half_sizes=[size], colors=[color], fill_mode="solid")
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return rr.Capsules3D(
            lengths=[2 * size[1]], radii=[size[0]], colors=[color],
            translations=[[0, 0, -size[1]]],
        )
    if kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return rr.Cylinders3D(lengths=[2 * size[1]], radii=[size[0]], colors=[color])
    return None


def _static_robot(recording, model, names):
    mj_model = getattr(model, "mj_model", None)
    logged = set()
    if mj_model is not None:
        visual_bodies = set(mj_model.geom_bodyid[mj_model.geom_group == 2].tolist())
        for geom_id, body_id in enumerate(mj_model.geom_bodyid.tolist()):
            body_name = mj_model.body(body_id).name
            link = body_id if body_id in names else body_name
            if link not in names:
                continue
            collision = mj_model.geom_group[geom_id] == 3 or (
                body_id in visual_bodies and mj_model.geom_group[geom_id] == 0
                and (mj_model.geom_contype[geom_id] or mj_model.geom_conaffinity[geom_id])
            )
            if collision or body_name.startswith("collision_"):
                continue
            visual = _geometry(mj_model, geom_id)
            if visual is None:
                continue
            path = f"{_link_path(link)}/geometry/{geom_id}"
            recording.log(
                path,
                rr.Transform3D(
                    translation=mj_model.geom_pos[geom_id],
                    quaternion=mj_model.geom_quat[geom_id][[1, 2, 3, 0]],
                ),
                visual,
                static=True,
            )
            logged.add(link)
    for name in names - logged:
        recording.log(
            _link_path(name),
            rr.Points3D([[0, 0, 0]], radii=0.004, colors=[(111, 130, 150)]),
            static=True,
        )


def _rendered_positions(sample, arm):
    if hardware := sample.get("hardware"):
        return hardware["positions_rad"][arm]
    return sample[arm]["positions_rad"]


def _rendered_opening(sample, arm):
    hardware = sample.get("hardware") or {}
    return hardware.get("gripper_open", {}).get(arm, sample[arm]["gripper_open"])


def _link_poses(model, samples):
    return [
        model.links(
            _rendered_positions(sample, "left"),
            _rendered_positions(sample, "right"),
            grippers={arm: _rendered_opening(sample, arm) for arm in ARM_NAMES},
        )
        for sample in samples
    ]


def _state_columns(recording, name, events):
    recording.send_columns(
        f"events/timeline/{name}",
        indexes=_time([time for time, _ in events]),
        columns=rr.StateChange.columns(state=[value for _, value in events]),
        strict=True,
    )


def _states(recording, samples, commands, previous=None):
    lanes = {
        "01_command": [],
        "02_action": [],
        "03_phase": [],
    }
    if previous is None:
        previous = {}
    command = "—"
    remaining = iter(commands)
    pending = next(remaining, None)
    for sample in samples:
        index = sample["action_index"]
        while pending is not None and pending["action_index"] <= max(index, 0):
            command = pending["command"]
            pending = next(remaining, None)
        action, phase = sample["action"], sample["phase"]
        action_label = ACTION_LABELS.get(action, action.replace("_", " ").capitalize())
        step = f"{index + 1} {action_label}" if index >= 0 else "Ready"
        states = (command, step, PHASE_LABELS.get(phase, phase.replace("_", " ").capitalize()))
        for (name, lane), state in zip(lanes.items(), states):
            if previous.get(name) != state:
                lane.append((sample["time_s"], state))
                previous[name] = state
    for name, events in lanes.items():
        if events:
            _state_columns(recording, name, events)


def _events(recording, samples, previous=None):
    transitions = []
    for sample in samples:
        event = (sample["action_index"], sample["action"], sample["phase"],
                 sample["object_id"], sample["target_id"])
        if event == previous:
            continue
        index, action, phase, object_id, target_id = event
        participants = " → ".join(str(item) for item in (object_id, target_id) if item is not None)
        label = f"{index + 1}. {action} / {phase}" if index >= 0 else f"{action} / {phase}"
        transitions.append((sample["time_s"], f"{label}  {participants}".strip()))
        previous = event
    if transitions:
        recording.send_columns(
            "events/actions",
            indexes=_time([time for time, _ in transitions]),
            columns=rr.TextLog.columns(text=[message for _, message in transitions]),
            strict=True,
        )
    return previous


def _controller_context(recording, controller, scene, time_s):
    decision = controller.get("decision", {})
    document = {
        "event": {key: value for key, value in controller.items() if key not in {"plan", "decision"}},
        "scene": scene,
    }
    if decision:
        document["decision"] = decision
    if "plan" in controller:
        document["plan"] = controller["plan"]
    recording.log(
        "metadata/controller",
        rr.TextDocument(json.dumps(document, indent=2, allow_nan=False), media_type="application/json"),
    )
    model = decision.get("model") or controller.get("mode") or "—"
    _state_columns(recording, "04_model", [(time_s, model)])


def _sample_data(samples, link_poses, objects):
    if link_poses is not None:
        for link in link_poses[0]:
            yield _link_path(link), [poses[link] for poses in link_poses], _transforms
    for object_id, (_, size) in objects.items():
        yield _object_path(object_id), [sample["object_poses"][object_id] for sample in samples], _transforms
        yield _object_size_path(object_id), [size] * len(samples), _scalars
    for item, field in (("target", "tool_target"), ("achieved", "tool_pose")):
        yield f"world/tool/{item}", [sample[field] for sample in samples], _transforms
    distance, orientation = _tool_errors(samples)
    yield "telemetry/tool/position_error_m", distance, _scalars
    yield "telemetry/tool/orientation_error_rad", orientation, _scalars

    for arm in ARM_NAMES:
        path = f"telemetry/baxter/{arm}"
        for name, field in (("positions", "positions_rad"), ("velocities", "velocities_rad_s"),
                            ("gripper_open", "gripper_open")):
            yield f"{path}/{name}", [sample[arm][field] for sample in samples], _scalars

    yield "telemetry/plan/action_index", [s["action_index"] for s in samples], _scalars
    yield "telemetry/plan/locked_joint_count", [len(s["locked_joints_rad"]) for s in samples], _scalars
    yield CLOCK_PATH, [s["time_s"] for s in samples], _scalars


def _sample_rows(sample, link_poses, objects):
    poses = [link_poses] if link_poses is not None else None
    for path, values, write in _sample_data([sample], poses, objects):
        if write is _transforms:
            pose = np.asarray(values[0], dtype=np.float64)
            row = rr.Transform3D(translation=pose[:3, 3], quaternion=Rotation.from_matrix(pose[:3, :3]).as_quat())
        else:
            row = rr.Scalars(values[0])
        yield path, row


def _log_rows(recording, time_s, rows):
    recording.set_time(TIMELINE, duration=np.timedelta64(round(time_s * 1e9), "ns"))
    for path, row in rows:
        recording.log(path, row, strict=True)


def _write_hardware_readings(recording, samples):
    readings = [sample for sample in samples if sample.get("hardware")]
    if not readings:
        return
    times = _time([sample["time_s"] for sample in readings])
    errors = [
        np.max(np.abs(np.asarray(sample["hardware"]["target_rad"])
                      - sample["hardware"]["positions_rad"][sample["active_arm"]]))
        for sample in readings
    ]
    _scalars(recording, f"{HARDWARE_PATH}/tracking_error_rad", times, errors)
    _scalars(recording, f"{HARDWARE_PATH}/feedback_age_s", times,
             [sample["hardware"]["feedback_age_s"] for sample in readings])
    for arm in ARM_NAMES:
        _scalars(recording, f"{HARDWARE_PATH}/{arm}/measured", times,
                 [sample["hardware"]["positions_rad"][arm] for sample in readings])
        targets = [sample for sample in readings if sample["active_arm"] == arm]
        if targets:
            _scalars(recording, f"{HARDWARE_PATH}/{arm}/target",
                     _time([sample["time_s"] for sample in targets]),
                     [sample["hardware"]["target_rad"] for sample in targets])


def _sample_batch(recording, samples, link_poses, objects, *, live=False, include_clock=True):
    times = [sample["time_s"] for sample in samples]
    if live and len(samples) == 1:
        poses = link_poses[0] if link_poses is not None else None
        _log_rows(recording, times[0], _sample_rows(samples[0], poses, objects))
    else:
        indexes = _time(times)
        for path, values, write in _sample_data(samples, link_poses, objects):
            if include_clock or path != CLOCK_PATH:
                write(recording, path, indexes, values)
    _write_hardware_readings(recording, samples)


def _joint_locks(recording, samples, previous):
    locks = [sample["locked_joints_rad"] for sample in samples]
    for name in sorted(previous.union(*locks)):
        path = f"telemetry/locks/{_entity_part(name)}"
        held = name in previous
        readings, cleared = [], []
        for sample, values in zip(samples, locks):
            time_s = sample["time_s"]
            if name in values:
                readings.append((time_s, values[name]))
            elif held:
                cleared.append(time_s)
            held = name in values
        if readings:
            times, values = zip(*readings)
            _scalars(recording, path, _time(times), values)
        if cleared:
            recording.send_columns(path, indexes=_time(cleared),
                                   columns=rr.Clear.columns(is_recursive=[False] * len(cleared)), strict=True)
    return set(locks[-1])


def _joint_anchors(model, joint_names):
    hardware = getattr(model, "mj_model", None)
    if hardware is None:
        return {}
    anchors = {}
    for arm, names in joint_names.items():
        anchors[arm] = []
        for name in names:
            joint = hardware.joint(name)
            body = hardware.body(int(joint.bodyid[0])).name
            anchors[arm].append((name, body, joint.pos.copy()))
    return anchors


def _joint_marker_frame(sample, poses, arm, anchors, active_arm):
    positions, colors, labels = [], [], []
    # Offset the markers toward the viewing side so the meshes do not hide them.
    callout = np.array([0.065, 0.045 if arm == "left" else -0.045, 0.028])
    for (name, body, anchor), angle in zip(anchors, _rendered_positions(sample, arm)):
        pose = poses[body]
        positions.append(tuple(pose[:3, :3] @ anchor + pose[:3, 3] + callout))
        if sample.get("hardware"):
            mode = "Measured"
        elif arm != sample.get("active_arm", active_arm) or sample["action_index"] < 0:
            mode = "Hold"
        elif sample.get("control_mode") == "recorded":
            mode = "Recorded" if name in sample["locked_joints_rad"] else "Hold"
        elif name not in sample["locked_joints_rad"]:
            mode = "IK"
        elif sample["action"] in ("wave_object", "mix_wrist"):
            mode = "Gesture"
        else:
            mode = "Keyframe"
        colors.append(JOINT_MODE_COLORS[mode])
        labels.append(f"{name.rsplit('_', 1)[-1].upper()} {angle:+.2f} rad · {mode}")
    return positions, colors, labels


def _joint_markers(recording, samples, link_poses, anchors, active_arm, *, live=False):
    times = [sample["time_s"] for sample in samples]
    if live and len(samples) == 1:
        _log_rows(recording, times[0], _joint_marker_rows(samples[0], link_poses[0], anchors, active_arm))
        return
    for arm, joints in anchors.items():
        positions, colors, labels = zip(*(_joint_marker_frame(sample, poses, arm, joints, active_arm)
                                          for sample, poses in zip(samples, link_poses)))
        columns = rr.Points3D.columns(
            positions=np.concatenate(positions), colors=np.concatenate(colors),
            labels=[label for frame in labels for label in frame],
        ).partition([len(joints)] * len(samples))
        recording.send_columns(f"world/joints/{arm}", indexes=_time(times), columns=columns, strict=True)


def _joint_marker_rows(sample, poses, anchors, active_arm):
    for arm, joints in anchors.items():
        positions, colors, labels = _joint_marker_frame(sample, poses, arm, joints, active_arm)
        yield f"world/joints/{arm}", rr.Points3D.from_fields(positions=positions, colors=colors, labels=labels)


def _open_recording(recording_path, blueprint_path, connect_url, recording_id=None, *, batcher_config=None):
    recording_path = Path(recording_path)
    blueprint_path = Path(blueprint_path)
    if recording_path.resolve() == blueprint_path.resolve():
        raise ValueError("Rerun recording and blueprint paths must be different")
    for destination in (recording_path, blueprint_path):
        destination.parent.mkdir(parents=True, exist_ok=True)

    stream = rr.RecordingStream(APPLICATION_ID, recording_id=recording_id, batcher_config=batcher_config)
    sinks = [rr.FileSink(recording_path)]
    if connect_url:
        sinks.append(rr.GrpcSink(connect_url))
    try:
        stream.set_sinks(*sinks)
    except Exception:
        stream.disconnect()
        raise
    return stream


class _ControllerOutput:
    """Send recording context to both sinks and keep archive and live telemetry independent."""

    def __init__(self, recording_path, blueprint_path, connect_url, recording_id):
        self.archive = _open_recording(
            recording_path, blueprint_path, None, recording_id,
            batcher_config=rr.ChunkBatcherConfig(flush_tick=timedelta(seconds=1)),
        )
        self.live = None
        if connect_url:
            try:
                self.live = rr.RecordingStream(
                    APPLICATION_ID, recording_id=recording_id,
                    batcher_config=rr.ChunkBatcherConfig(flush_tick=LIVE_FLUSH_INTERVAL),
                )
                self.live.set_sinks(rr.GrpcSink(connect_url))
            except BaseException:
                self.disconnect()
                raise
        self._streams = (self.archive, self.live) if self.live is not None else (self.archive,)

    def log(self, *args, **kwargs):
        for stream in self._streams:
            stream.log(*args, **kwargs)

    def set_time(self, *args, **kwargs):
        for stream in self._streams:
            stream.set_time(*args, **kwargs)

    def send_columns(self, *args, **kwargs):
        for stream in self._streams:
            stream.send_columns(*args, **kwargs)

    def send_blueprint(self, view, *, make_active=False, make_default=True):
        self.archive.send_blueprint(view, make_active=False, make_default=make_default)
        if self.live is not None:
            self.live.send_blueprint(view, make_active=make_active, make_default=make_default)

    def send_recording_name(self, name):
        for stream in self._streams:
            stream.send_recording_name(name)

    def flush(self, *, timeout_sec):
        # File snapshots must be durable even if the viewer is busy or disconnected.
        self.archive.flush(timeout_sec=timeout_sec)

    def disconnect(self):
        try:
            self.archive.disconnect()
        finally:
            if self.live is not None:
                self.live.disconnect()


class _ViewerProgress:
    """Read the viewer's ingested time range independently of the file writer."""

    def __init__(self, url, recording_id):
        self.acknowledged = 0
        self._stop = Event()
        self._thread = Thread(target=self._poll, args=(url, f"Recording:{APPLICATION_ID}:{recording_id}"),
                              daemon=True, name="clanka-viewer-progress")
        self._thread.start()

    def _poll(self, url, store_id):
        from rerun.experimental import ViewerClient

        client = None
        while not self._stop.is_set():
            try:
                if client is None:
                    client = ViewerClient.connect(url)
                state = client.get_state()
                for store in state.recordings:
                    if store.store_id == store_id:
                        for timeline in store.timelines:
                            if timeline.name == LIVE_ACK_TIMELINE and timeline.end is not None:
                                self.acknowledged = max(self.acknowledged, timeline.end)
            except (OSError, RuntimeError, ValueError):
                pass  # The live window stays bounded when the viewer cannot answer.
            self._stop.wait(VIEWER_POLL_S)

    def close(self):
        # get_state has a 15 s SDK deadline. Closing a session must not wait for it.
        self._stop.set()


class _LiveTelemetryWindow:
    """Bound unacknowledged samples and keep the latest unsent state during a stall."""

    def __init__(self, progress):
        self.progress = progress
        self.sent = 0
        self.pending = []
        self.last_send = None
        self.skipped = False

    def take(self, frames, *, force=False):
        self.pending.extend(frames)
        if not self.pending:
            return [], False
        outstanding = self.sent - self.progress.acknowledged if self.progress else 0
        available = max(0, LIVE_SAMPLE_WINDOW - outstanding) if self.progress else len(self.pending)
        if self.skipped or available == 0:
            self.pending[:] = self.pending[-1:]
            self.skipped = True
        elif len(self.pending) > available:
            self.pending[:] = self.pending[-available:]
            self.skipped = True
        now = monotonic()
        if available == 0 or (not force and not self.skipped and len(self.pending) < BATCH_SIZE
                              and self.last_send is not None
                              and now - self.last_send < LIVE_BATCH_S):
            return [], False
        batch, self.pending = self.pending, []
        self.sent += len(batch)
        gap, self.skipped = self.skipped, False
        self.last_send = now
        return batch, gap


def _static_recording(stream, trajectory, *, controller=False, show_table=True, show_hardware=False):
    stream.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    if show_table:
        centers, sizes = table_boxes()
        stream.log("world/table", rr.Boxes3D(
            centers=centers, sizes=sizes, colors=[(128, 106, 82)] + [(71, 79, 86)] * 4,
            fill_mode=rr.components.FillMode.Solid,
        ), static=True)
    metadata = {key: trajectory[key] for key in ("frame_id", "active_arm", "joint_names")}
    if not controller and "object_size_sources" in trajectory:
        metadata["object_size_sources"] = trajectory["object_size_sources"]
    stream.log(
        "metadata/trajectory",
        rr.TextDocument(json.dumps(metadata, indent=2), media_type="application/json"),
        static=True,
    )
    for name in ("target", "achieved"):
        _axes(stream, f"world/tool/{name}")
    style = {"interpolation_mode": rr.components.InterpolationMode.StepAfter} if controller else {}
    for arm in ARM_NAMES:
        names = trajectory["joint_names"][arm]
        stream.log(f"world/joints/{arm}", rr.Points3D.from_fields(
            radii=0.016, show_labels=arm == trajectory["active_arm"],
        ), static=True)
        for item in ("positions", "velocities"):
            stream.log(
                f"telemetry/baxter/{arm}/{item}",
                rr.SeriesLines(names=names, colors=ARM_PALETTE, **style),
                static=True,
            )
        if show_hardware:
            for item, alpha in (("measured", 255), ("target", 120)):
                stream.log(f"{HARDWARE_PATH}/{arm}/{item}", rr.SeriesLines(
                    names=[f"{name} {item}" for name in names],
                    colors=[(*color, alpha) for color in ARM_PALETTE], **style,
                ), static=True)
    if controller:
        for path in (
            *(f"baxter/{arm}/gripper_open" for arm in ARM_NAMES),
            "tool/position_error_m", "tool/orientation_error_rad",
            "plan/action_index", "plan/locked_joint_count",
        ):
            stream.log(f"telemetry/{path}", rr.SeriesLines(**style), static=True)


def _object_styles(trajectory, scene):
    sizes = trajectory.get("object_sizes_m", {})
    styles = {}
    for obj in scene["objects"]:
        object_id = obj["object_id"]
        size = sizes[object_id] if object_id in sizes else object_size_m(obj)[0]
        styles[object_id] = (obj["tag"], tuple(size))
    return styles


def _object_path(object_id):
    return f"world/objects/{_entity_part(object_id)}"


def _object_size_path(object_id):
    return f"telemetry/objects/{_entity_part(object_id)}/size_m"


def _log_object(stream, object_id, style, *, static):
    tag, size = style
    path = _object_path(object_id)
    stream.log(path, rr.Points3D(
        [[0, 0, 0]], radii=0.003, colors=[(232, 168, 82)],
        labels=[f"{tag} · {object_id}"], show_labels=True,
    ), static=static)
    stream.log(f"{path}/bounds", rr.Boxes3D(
        sizes=[size], centers=[[0, 0, 0]], colors=[(232, 168, 82, 185)],
        fill_mode=rr.components.FillMode.MajorWireframe, radii=0.001,
    ), static=static)
    stream.log(_object_size_path(object_id), rr.SeriesLines(
        names=["X", "Y", "Z"], interpolation_mode=rr.components.InterpolationMode.StepAfter,
    ), static=static)
    vertices, triangles, colors = voxel_mesh(tag, size_m=size)
    stream.log(
        f"{path}/voxels",
        rr.Mesh3D(vertex_positions=vertices, triangle_indices=triangles, vertex_colors=colors),
        static=static,
    )
    _axes(stream, path, length=0.035, static=static)


def _trail_segment(positions, key, pose):
    end = tuple(np.float32(row[3]) for row in pose[:3])
    start = positions.get(key)
    positions[key] = end
    return (start, end) if start is not None and start != end else None


def _trail_columns(stream, path, rows, color, *, label_objects=False):
    if not rows:
        return
    times, groups = zip(*rows)
    strips = [strip for group in groups for _, strip in group]
    labels = [object_id for group in groups for object_id, _ in group] if label_objects else None
    if len(rows) == 1:
        stream.set_time(TIMELINE, duration=np.timedelta64(round(times[0] * 1e9), "ns"))
        stream.log(path, rr.LineStrips3D(strips, colors=[color], radii=0.002, labels=labels, show_labels=False))
        return
    columns = rr.LineStrips3D.columns(
        strips=strips, colors=[color] * len(strips), radii=[0.002] * len(strips),
        labels=labels,
    ).partition([len(group) for group in groups])
    if label_objects:
        # Keep object IDs in the data without drawing a label at every segment.
        columns = [*columns, *rr.LineStrips3D.columns(show_labels=[False] * len(rows))]
    stream.send_columns(path, indexes=_time(times), columns=columns, strict=True)


def _write_trails(stream, samples, positions):
    object_rows = []
    tool_rows = {path: [] for path in TOOL_TRAILS}
    for sample in samples:
        time_s = sample["time_s"]
        strips = []
        for object_id, pose in sample["object_poses"].items():
            segment = _trail_segment(positions, (OBJECT_TRAILS, object_id), pose)
            if segment is not None:
                strips.append((object_id, segment))
        if strips:
            object_rows.append((time_s, strips))
        for path, (field, _) in TOOL_TRAILS.items():
            segment = _trail_segment(positions, (path, sample.get("active_arm")), sample[field])
            if segment is not None:
                tool_rows[path].append((time_s, [(None, segment)]))

    _trail_columns(stream, OBJECT_TRAILS, object_rows, (177, 125, 240), label_objects=True)
    for path, (_, color) in TOOL_TRAILS.items():
        _trail_columns(stream, path, tool_rows[path], color)


def _log_samples(stream, samples, model, object_ids, trajectory, *, initialize):
    _events(stream, samples)
    _states(stream, samples, trajectory.get("command_segments", []))
    anchors = _joint_anchors(model, trajectory["joint_names"])
    locks = set()
    trail_positions = {}
    for start in range(0, len(samples), BATCH_SIZE):
        batch = samples[start:start + BATCH_SIZE]
        poses = _link_poses(model, batch)
        if initialize and start == 0:
            _static_robot(stream, model, set(poses[0]))
        _sample_batch(stream, batch, poses, object_ids)
        locks = _joint_locks(stream, batch, locks)
        _joint_markers(stream, batch, poses, anchors, trajectory["active_arm"])
        _write_trails(stream, batch, trail_positions)


class ControllerRecording:
    """Append motion and scene revisions to one Rerun store and timeline."""

    def __init__(self, recording_path: Path, blueprint_path: Path, connect_url: str | None = None, *,
                 show_table=True, show_hardware=None):
        recording_id = uuid4()
        self._stream = _ControllerOutput(recording_path, blueprint_path, connect_url, recording_id)
        self._window = None
        if connect_url:
            endpoint = urlsplit(connect_url)
            # Custom sinks may be ordinary gRPC proxies without a viewer-control service.
            managed = endpoint.hostname in {"127.0.0.1", "localhost", "::1"} and endpoint.port == 9877
            progress = _ViewerProgress(connect_url, recording_id) if managed else None
            self._window = _LiveTelemetryWindow(progress)
        self._live_trails = {}
        self._live_locks = set()
        self._idle_sample = None
        self._blueprint_path = blueprint_path
        self._live = bool(connect_url)
        self._view_args = None
        self._show_camera = False
        self._show_table = show_table
        self._show_hardware = not show_table if show_hardware is None else show_hardware
        self._next_time = 0.0
        self._objects = None
        self._trail_positions = {}
        self._commands = []
        self._last_event = None
        self._last_states = {}
        self._joint_anchors = {}
        self._active_arm = None
        self._last_sample = None
        self._idle_rows = None
        self._idle_transforms = None
        self._locked_names = set()
        self._link_configuration = None
        self._last_link_poses = {}

    def begin(self, trajectory, scene, model, *, controller, time_s: float):
        """Log context and update the scene before live samples become due."""
        samples = trajectory["samples"]
        if not samples:
            raise ValueError("cannot begin a Rerun recording without trajectory samples")
        styles = _object_styles(trajectory, scene)
        first = self._objects is None
        previous = self._objects or {}
        stream = self._stream
        if not first and self._window is not None:
            self._send_live([], force=True)
            # A pending frame belongs to the old object set and must not be applied after this edit.
            if self._window.pending:
                self._window.pending.clear()
                self._window.skipped = True
        if first:
            ranges = _fixed_ranges(samples, model, styles)
            # Session axes stay fixed as motion clips and scene objects are added.
            ranges.update(position_error=(0., 0.6), orientation_error=(0., np.pi), plan=(-1.5, 64.5))
            self._view_args = trajectory["active_arm"], ranges, samples[0]["object_poses"]
            self._update_blueprint()
            stream.send_recording_name(APPLICATION_ID)
            _static_recording(stream, trajectory, controller=True, show_table=self._show_table,
                              show_hardware=self._show_hardware)
            _static_robot(stream, model, set(self._link_poses(samples[0], model)))

        stream.set_time(TIMELINE, duration=np.timedelta64(round(time_s * 1e9), "ns"))
        for object_id in previous.keys() - styles.keys():
            path = _object_path(object_id)
            stream.log(path, rr.Clear(recursive=True))
            stream.log(_object_size_path(object_id), rr.Clear())
            self._trail_positions.pop((OBJECT_TRAILS, object_id), None)
            self._live_trails.pop((OBJECT_TRAILS, object_id), None)
        for object_id, style in styles.items():
            if style != previous.get(object_id):
                _log_object(stream, object_id, style, static=False)
        _controller_context(stream, controller, scene, time_s)
        self.note(time_s, controller["message"])
        commands = trajectory.get("command_segments", [])
        if not commands and (command := controller.get("command")):
            commands = [{"action_index": 0, "command": command}]
        self._objects = styles
        self._commands = commands
        self._active_arm = trajectory["active_arm"]
        if first:
            self._joint_anchors = _joint_anchors(model, trajectory["joint_names"])
        self._last_event = None
        self._last_states = {}
        if controller.get("operation") == "shuffle":
            for object_id in styles:
                self._trail_positions.pop((OBJECT_TRAILS, object_id), None)
                self._live_trails.pop((OBJECT_TRAILS, object_id), None)

    def _update_blueprint(self):
        view = _blueprint(*self._view_args, show_controller=True, show_hardware=self._show_hardware,
                          show_camera=self._show_camera)
        view.save(APPLICATION_ID, self._blueprint_path)
        self._stream.send_blueprint(view, make_active=self._live, make_default=True)

    def show_camera(self, enabled, time_s=0.):
        self._show_camera = enabled
        if self._view_args is not None:
            if not enabled:
                self._stream.set_time(TIMELINE, duration=np.timedelta64(round(time_s * 1e9), "ns"))
                for path in ("world/perception", "camera", "metadata/camera_image", "metadata/perception"):
                    self._stream.log(path, rr.Clear(recursive=True))
            self._update_blueprint()

    def write_camera(self, time_s, overlay, snapshot, jpeg, error, image_changed):
        self._stream.set_time(TIMELINE, duration=np.timedelta64(round(time_s * 1e9), "ns"))
        overlay.update(self._stream.log, snapshot)
        if image_changed:
            frame = rr.EncodedImage(contents=jpeg, media_type="image/jpeg") if jpeg else rr.Clear()
            self._stream.log("camera/image", frame)
            self._stream.log("metadata/camera_image", rr.TextDocument(error or "Live camera"))

    def _link_poses(self, sample, model):
        positions = tuple(tuple(_rendered_positions(sample, arm)) for arm in ARM_NAMES)
        openings = tuple(_rendered_opening(sample, arm) for arm in ARM_NAMES)
        configuration = (model, positions, openings)
        if configuration != self._link_configuration:
            self._last_link_poses = model.links(*positions, grippers=dict(zip(ARM_NAMES, openings)))
            self._link_configuration = configuration
        return self._last_link_poses

    def _send_live(self, frames, *, force=False, replay=False):
        if self._window is None:
            return
        if replay:
            # An explicit finite replay must include its history, even when submitted faster than wall time.
            batch = [*self._window.pending, *frames]
            self._window.pending.clear()
            self._window.sent += len(batch)
            gap, self._window.skipped = self._window.skipped, False
        else:
            batch, gap = self._window.take(frames, force=force)
        if not batch:
            return
        if gap:
            self._live_trails.clear()  # Avoid drawing a straight line across a gap in reception.
        samples, links = zip(*batch)
        stream = self._stream.live
        times = [sample["time_s"] for sample in samples]
        _write_robot_transforms(stream, times, _robot_transform_columns(links))
        _sample_batch(stream, samples, None, self._objects, include_clock=False)
        self._live_locks = _joint_locks(stream, samples, self._live_locks)
        _joint_markers(stream, samples, links, self._joint_anchors, self._active_arm)
        _write_trails(stream, samples, self._live_trails)
        # This sequence advances only after the telemetry for these samples has been sent.
        # Later event timestamps cannot accidentally acknowledge a missing frame.
        indexes = _time(times)
        if self._window.progress is not None:
            sent = self._window.sent
            indexes.append(rr.TimeColumn(LIVE_ACK_TIMELINE, sequence=range(sent - len(batch) + 1, sent + 1)))
        _scalars(stream, CLOCK_PATH, indexes, times)

    def _write_batch(self, samples, model, *, replay=False):
        links = [self._link_poses(sample, model) for sample in samples]
        archive = self._stream.archive
        _write_robot_transforms(archive, [sample["time_s"] for sample in samples], _robot_transform_columns(links))
        _sample_batch(archive, samples, None, self._objects, live=True)
        self._locked_names = _joint_locks(archive, samples, self._locked_names)
        _joint_markers(archive, samples, links, self._joint_anchors, self._active_arm, live=True)
        _write_trails(archive, samples, self._trail_positions)
        self._send_live(zip(samples, links), replay=replay)
        self._last_sample = samples[-1]
        self._idle_rows = None

    def write_samples(self, samples, model, *, replay=False):
        """Write telemetry at every sample and log action transitions."""
        if self._objects is None:
            raise RuntimeError("begin must precede controller samples")
        for start in range(0, len(samples), BATCH_SIZE):
            batch = samples[start:start + BATCH_SIZE]
            self._last_event = _events(self._stream, batch, self._last_event)
            _states(self._stream, batch, self._commands, self._last_states)
            self._write_batch(batch, model, replay=replay)

    def write_hardware_readings(self, readings):
        """Log measured Baxter feedback alongside the corresponding simulated frames."""
        _write_hardware_readings(self._stream, readings)

    def write_idle(self, time_s, model):
        """Sample the resting scene at the next simulator tick."""
        if self._idle_rows is None:
            sample = {**self._last_sample, "time_s": time_s, "action_index": -1, "locked_joints_rad": {}}
            for arm in ARM_NAMES:
                positions = _rendered_positions(sample, arm)
                sample[arm] = {
                    **sample[arm], "positions_rad": positions, "gripper_open": _rendered_opening(sample, arm),
                    "velocities_rad_s": [0.] * len(positions),
                }
            sample.pop("hardware", None)
            poses = self._link_poses(sample, model)
            self._idle_transforms = _robot_transform_columns([poses])
            self._idle_rows = [(path, row) for path, row in _sample_rows(sample, None, self._objects)
                               if path != CLOCK_PATH]
            self._idle_rows.extend(_joint_marker_rows(sample, poses, self._joint_anchors, self._active_arm))
            self._locked_names = _joint_locks(self._stream.archive, [sample], self._locked_names)
            self._idle_sample = sample, poses
        archive = self._stream.archive
        _write_robot_transforms(archive, [time_s], self._idle_transforms)
        _log_rows(archive, time_s, self._idle_rows)
        archive.log(CLOCK_PATH, rr.Scalars(time_s), strict=True)
        if self._window is not None:
            sample, poses = self._idle_sample
            self._send_live([({**sample, "time_s": time_s}, poses)])

    def note(self, time_s, message, *, idle=False):
        """Log a status and optionally mark motion idle while keeping command/model lanes."""
        self._stream.send_columns(
            "events/controller", indexes=_time([time_s]), columns=rr.TextLog.columns(text=[message]), strict=True,
        )
        if idle:
            for name, state in (("02_action", "Ready"), ("03_phase", "Idle")):
                if self._last_states.get(name) != state:
                    _state_columns(self._stream, name, [(time_s, state)])
                    self._last_states[name] = state

    def flush(self, *, timeout_sec=15):
        self._send_live([], force=True)
        self._stream.flush(timeout_sec=timeout_sec)

    def append(self, trajectory, scene, model, *, controller):
        samples = [{**sample, "time_s": self._next_time + sample["time_s"]}
                   for sample in trajectory["samples"]]
        if not samples:
            raise ValueError("cannot append a Rerun recording without trajectory samples")
        self.begin(trajectory, scene, model, controller=controller, time_s=samples[0]["time_s"])
        self.write_samples(samples, model, replay=True)
        self.flush()
        self._next_time = samples[-1]["time_s"] + 1 / trajectory.get("sample_hz", 30)

    def close(self):
        try:
            self._send_live([], force=True)
        finally:
            if self._window is not None and self._window.progress is not None:
                self._window.progress.close()
            self._stream.disconnect()


def export_rerun(trajectory: dict, scene: dict, model, recording_path: Path,
                 blueprint_path: Path, connect_url: str | None = None, *, controller: dict | None = None):
    """Write the trajectory recording and its blueprint, optionally mirroring to a viewer."""
    samples = trajectory["samples"]
    if not samples:
        raise ValueError("cannot export a Rerun recording without trajectory samples")
    if controller is not None:
        recording = ControllerRecording(recording_path, blueprint_path, connect_url)
        try:
            recording.append(trajectory, scene, model, controller=controller)
        finally:
            recording.close()
        return

    stream = _open_recording(recording_path, blueprint_path, connect_url)
    try:
        stream.send_recording_name(APPLICATION_ID)
        styles = _object_styles(trajectory, scene)
        view = _blueprint(trajectory["active_arm"], _fixed_ranges(samples, model, styles), samples[0]["object_poses"])
        view.save(APPLICATION_ID, blueprint_path)
        stream.send_blueprint(view, make_active=bool(connect_url), make_default=True)
        _static_recording(stream, trajectory)
        for object_id, style in styles.items():
            _log_object(stream, object_id, style, static=True)
        _log_samples(stream, samples, model, styles, trajectory, initialize=True)
        stream.flush(timeout_sec=15)
    finally:
        stream.disconnect()

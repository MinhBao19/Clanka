"""Extract short, measured-joint primitive clips from Baxter-Reborn exports."""

import argparse
import json
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation

from .kinematics import BaxterKinematics
from .passive import CATALOG, PRIMITIVES


FRAME_STEP_S = 0.25
WINDOW_S = 2.0
LIMIT_TOLERANCE_RAD = 0.02


def _measurements(rows, model):
    names = model.joint_names
    samples = {}
    low, high = model.limits.T
    for row in rows:
        packet = row["packet"]
        if packet.get("limb") != model.arm or set(packet.get("joint_names", [])) != set(names):
            continue
        joint_map = dict(zip(packet["joint_names"], packet["joint_positions"], strict=True))
        positions = np.array([joint_map[name] for name in names], dtype=float)
        timestamp = row["episode_time_s"]
        if (np.isfinite(timestamp) and np.isfinite(positions).all()
                and np.all(positions >= low - LIMIT_TOLERANCE_RAD)
                and np.all(positions <= high + LIMIT_TOLERANCE_RAD)):
            samples[timestamp] = positions.clip(low, high)
    if len(samples) < 2:
        raise ValueError("Missing usable measured joint samples")
    times = sorted(samples)
    return np.asarray(times), np.asarray([samples[time] for time in times])


def _extract_clip(label, episode, rows, model):
    times, measured = _measurements(rows, model)
    grid = np.arange(times[0], times[-1], FRAME_STEP_S)
    joints = np.column_stack([np.interp(grid, times, column) for column in measured.T])
    poses = np.array([model.forward(q) for q in joints])
    span = round(WINDOW_S / FRAME_STEP_S)
    if len(grid) <= span:
        raise ValueError(f"{episode}: capture is shorter than {WINDOW_S} s")
    delta = poses[span:, :3, 3] - poses[:-span, :3, 3]
    rotations = Rotation.from_matrix(poses[:, :3, :3])
    rotation = (rotations[:-span].inv() * rotations[span:]).magnitude()
    travel = np.linalg.norm(delta, axis=1)
    if label.startswith("reach"):
        scores = delta[:, 0] + 0.25 * travel - 0.25 * abs(delta[:, 2])
    elif label.startswith("tilt"):
        scores = rotation - 2.5 * travel
    else:
        # A press goes out and comes back. Score peak travel inside the window
        # and favor a small residual at the end.
        peaks = [np.linalg.norm(poses[i:i + span + 1, :3, 3] - poses[i, :3, 3], axis=1).max()
                 for i in range(len(travel))]
        scores = peaks - 0.5 * travel
    start = int(np.argmax(scores))
    if scores[start] <= 0:
        raise ValueError(f"{episode}: no measurable {label} motion")
    frames = [[round(float(t - grid[start]), 6), np.round(q, 7).tolist()]
              for t, q in zip(grid[start:start + span + 1], joints[start:start + span + 1], strict=True)]
    return float(scores[start]), {
        "episode_id": episode, "start_s": round(float(grid[start]), 6), "frames": frames,
    }


def import_actions(source):
    models = {arm: BaxterKinematics(arm) for arm in ("left", "right")}
    collected = {name: [] for name in PRIMITIVES}
    configs = set()
    with (ZipFile(source) if source.is_file() else nullcontext()) as archive:
        if archive:
            paths = sorted(PurePosixPath(name) for name in archive.namelist() if name.endswith("/metadata.json"))
            read = lambda path: archive.read(str(path))
        else:
            paths = sorted(source.glob("*/metadata.json"))
            read = Path.read_bytes
        for path in paths:
            info = json.loads(read(path))
            label, status = info["label"], info["status"]
            if status != "saved" or label not in PRIMITIVES:
                continue
            export = path.parent / "export"
            config = read(export / "controller.yaml")
            configs.add(sha256(config).hexdigest())
            quality = json.loads(read(export / "quality.json"))
            lines = read(export / "robot_state.jsonl").splitlines()
            if len(lines) != quality["counts"]["robot_state.jsonl"]:
                raise ValueError(f"{path.parent.name}: robot state count does not match the quality report")
            model = models[PRIMITIVES[label][0]]
            collected[label].append(_extract_clip(label, path.parent.name, map(json.loads, lines), model))
    if any(not episodes for episodes in collected.values()):
        raise ValueError("The export is missing a captured primitive")
    return {
        "schema_version": 1, "controller_config_sha256": sorted(configs),
        "primitives": {label: [clip for _, clip in sorted(records, key=lambda item: -item[0])]
                       for label, records in collected.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="export folder or ZIP archive")
    parser.add_argument("--output", type=Path, default=CATALOG)
    args = parser.parse_args()
    catalog = import_actions(args.source)
    args.output.write_text(json.dumps(catalog, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

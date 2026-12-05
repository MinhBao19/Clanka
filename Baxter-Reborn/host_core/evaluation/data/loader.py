"""Load ExperimentRecorder schema 1.0 without altering raw stream timestamps."""

import json
from pathlib import Path

import numpy as np

from evaluation.data.experiment import (
    Experiment,
    ExperimentMetadata,
    ReferenceSample,
    CommandSample,
    RobotStateSample
)


def _rows(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{path}:{line_number}: {exc}"
                    ) from exc


def _point(value):
    if value is None:
        return None

    arr = np.asarray(value, dtype=float)

    return (
        arr
        if arr.shape == (3,) and np.isfinite(arr).all()
        else None
    )


def load_experiment(experiment_directory: str | Path) -> Experiment:
    root = Path(experiment_directory).expanduser().resolve()

    with (root / "metadata.json").open(encoding="utf-8") as f:
        info = json.load(f)

    meta = ExperimentMetadata(
        experiment_id=str(info["experiment_id"]),
        controller_name=str(
            info.get("controller", {}).get("name", "unknown")
        ),
        robot=str(
            info.get("robot", {}).get("name", "unknown")
        ),
        environment=str(
            info.get("robot", {}).get("environment", "unknown")
        ),
        controlled_limbs=tuple(
            info.get("controlled_limbs", ())
        ),
        duration_seconds=info.get("duration_seconds"),
        metadata=info
    )

    refs = []

    for r in _rows(root / "controller_input.jsonl"):
        target = r.get("target") or {}

        points = [
            _point(target.get(k))
            for k in ("shoulder", "elbow", "wrist")
        ]

        if any(p is None for p in points):
            continue

        refs.append(
            ReferenceSample(
                float(r["timestamp"]),
                int(r["sequence_id"]),
                str(r["limb"]),
                *points,
                valid=bool(r.get("valid", True)),
                metadata=r
            )
        )

    cmds = []

    for r in _rows(root / "commands.jsonl"):
        desired = r["desired_joint_positions"]
        sent = r["sent_joint_positions"]
        names = tuple(desired)

        if set(names) != set(sent):
            raise ValueError(
                "Command desired/sent joint names differ"
            )

        cmds.append(
            CommandSample(
                float(r["timestamp"]),
                int(r["sequence_id"]),
                str(r["limb"]),
                names,
                np.array(
                    [desired[k] for k in names],
                    dtype=float
                ),
                np.array(
                    [sent[k] for k in names],
                    dtype=float
                ),
                hold=bool(r.get("hold", False)),
                valid=bool(r.get("valid", True)),
                controller_input_sequence_id=r.get(
                    "controller_input_sequence_id"
                ),
                metadata=r
            )
        )

    states = []

    for r in _rows(root / "robot_state.jsonl"):
        p = r.get("packet", r)

        names = tuple(p.get("joint_names") or ())
        joints = np.asarray(
            p.get("joint_positions", []),
            dtype=float
        )

        if (
            not names
            or len(names) != len(joints)
            or not np.isfinite(joints).all()
        ):
            continue

        states.append(
            RobotStateSample(
                float(r["timestamp"]),
                int(p.get("sequence_id", -1)),
                str(p["limb"]),
                names,
                joints,
                _point(p.get("shoulder_position")),
                _point(p.get("elbow_position")),
                _point(p.get("wrist_position")),
                metadata=p
            )
        )

    perception = tuple(
        _rows(root / "perception.jsonl")
    )

    for name, stream in [
        ("controller_input", refs),
        ("commands", cmds),
        ("robot_state", states)
    ]:
        if any(
            b.timestamp < a.timestamp
            for a, b in zip(stream, stream[1:])
        ):
            raise ValueError(
                f"{name} stream is not timestamp-ordered"
            )

    return Experiment(
        meta,
        tuple(refs),
        tuple(cmds),
        tuple(states),
        perception
    )
"""Compile a reasoning plan to Baxter joint vectors and a Rerun replay."""

import argparse
import json
import sys
from pathlib import Path

from .kinematics import BaxterKinematics
from .rerun_export import export_rerun
from .trajectory import compile_trajectory


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions", required=True, type=Path, help="reasoning JSON plan or action array")
    parser.add_argument("--command", help="input command to use with a bare action array")
    parser.add_argument("--scene", required=True, type=Path, help="tagged scene with 4×4 object transforms")
    parser.add_argument("--output", required=True, type=Path, help="sampled joint trajectory JSON path")
    parser.add_argument("--arm", choices=("left", "right"), default="right")
    parser.add_argument("--sample-hz", type=float, default=30)
    parser.add_argument("--keyframes", type=Path, help="use a custom action keyframe JSON file")
    parser.add_argument("--recording", type=Path, help="Rerun recording path (default: output with .rrd)")
    parser.add_argument("--blueprint", type=Path, help="Rerun blueprint path (default: output with .rbl)")
    parser.add_argument("--connect", help="optional Rerun viewer URL, e.g. rerun+http://127.0.0.1:9876/proxy")
    args = parser.parse_args(argv)
    recording = args.recording or args.output.with_suffix(".rrd")
    blueprint = args.blueprint or args.output.with_suffix(".rbl")
    sources = {p.resolve() for p in (args.actions, args.scene, args.keyframes) if p is not None}
    destinations = {p.resolve() for p in (args.output, recording, blueprint)}
    if len(destinations) != 3 or sources & destinations:
        parser.error("trajectory, recording and blueprint need distinct paths outside the input files")

    try:
        plan = json.loads(args.actions.read_text())
        scene = json.loads(args.scene.read_text())
        profile = json.loads(args.keyframes.read_text()) if args.keyframes else None
        model = BaxterKinematics(args.arm)
        trajectory = compile_trajectory(
            plan, scene, model, sample_hz=args.sample_hz, profile=profile, command=args.command,
        )
        export_rerun(trajectory, scene, model, recording, blueprint, args.connect)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(trajectory, allow_nan=False, separators=(",", ":")) + "\n")
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        print(f"motion: {exc}", file=sys.stderr)
        return 1

    print(f"{len(trajectory['samples'])} samples, {trajectory['samples'][-1]['time_s']:.2f} s")
    print(f"Joint trajectory: {args.output}")
    print(f"Rerun recording:  {recording}")
    print(f"Rerun blueprint:  {blueprint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

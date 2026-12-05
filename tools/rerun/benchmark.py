"""Compare the previous row-per-scalar pipeline with grouped column batches.

Both modes use identical synthetic poses and full-precision scalar samples.
This measures SDK and recording cost, not GUI end-to-end latency.
"""
import argparse
import json
from pathlib import Path
import time
from uuid import UUID

import numpy as np
import rerun as rr

from streaming import BatchPublisher, Sample


def make_state(value, sim_time):
    return dict(time=sim_time,
                joints={f'joint_{i}': dict(position=value + i, velocity=value)
                        for i in range(24)},
                actuators={f'motor_{i}': dict(force=value, control=value)
                           for i in range(20)})


def benchmark(args):
    rr.init('clanka_latency_benchmark')
    rr.save(args.output)
    revision = UUID(int=1).hex
    poses = np.zeros((30, 7), dtype=np.float32)
    poses[:, 6] = 1
    publisher = None
    if args.mode in ('columns', 'grouped-rows'):
        publisher = BatchPublisher(range(30), {'baxter': make_state(0, 0)},
                                   revision, max_age=3600,
                                   log_api='rows' if args.mode == 'grouped-rows' else 'columns')
    started = time.perf_counter()
    for step in range(args.frames):
        sim_time = step / 30
        value = float(np.sin(sim_time))
        poses = poses.copy()
        poses[:, 0] = value
        state = make_state(value, sim_time)
        if publisher:
            sample = Sample(dict(revision=revision, step=step, sim_time=sim_time,
                                 transforms=poses), 1_000_000_000 + step * 33_333_333,
                            time.monotonic())
            publisher.add_render(sample)
            publisher.add_telemetry(Sample({'baxter': state}, sample.captured_ns,
                                           sample.captured_at))
            if (step + 1) % 2 == 0:
                publisher.flush()
        else:
            rr.set_time('sim_time', duration=sim_time)
            for body_id, pose in enumerate(poses):
                rr.log(f'world/bodies/{body_id}', rr.Transform3D(
                    translation=pose[:3], rotation=rr.Quaternion(xyzw=pose[3:])))
            for group, fields in (('joints', ('position', 'velocity')),
                                  ('actuators', ('force', 'control'))):
                for name, item in state[group].items():
                    for field in fields:
                        rr.log(f'telemetry/baxter/{group}/{name}/{field}',
                               rr.Scalars(item[field]))
    if publisher:
        publisher.flush()
    rr.get_global_data_recording().flush(timeout_sec=30)
    elapsed = time.perf_counter() - started
    print(json.dumps(dict(mode=args.mode, frames=args.frames, seconds=elapsed,
                          frames_per_second=args.frames / elapsed,
                          file_bytes=Path(args.output).stat().st_size)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['rows', 'columns', 'grouped-rows'], required=True)
    parser.add_argument('--frames', type=int, default=1200)
    parser.add_argument('--output', required=True)
    benchmark(parser.parse_args())

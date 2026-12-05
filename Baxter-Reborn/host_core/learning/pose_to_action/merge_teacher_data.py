"""Merge V9.1 teacher and DAgger-like datasets with strict provenance checks.

Inputs must share limb, FK fingerprint, action limit, experiment ordering and
recorded train split. Do not merge independent recording IDs accidentally.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np


def merge(inputs, output):
    if len(inputs) < 2:
        raise ValueError('Need >=2 teacher datasets to merge')
    fields = ('limb', 'fingerprint', 'maximum_action_rad', 'recorded_split', 'experiment_ids')
    arrays = []
    reference = None
    for path in inputs:
        with np.load(path, allow_pickle=False) as z:
            if str(z['teacher'].item()) != 'cem_kinematic_mpc_v91':
                raise ValueError('Only V9.1 CEM-teacher datasets can be merged')
            metadata = {key: z[key].copy() for key in fields}
            if str(metadata['recorded_split'].item()) != 'train':
                raise ValueError('Only train split teacher data may be merged')
            if reference is not None and any(not np.array_equal(metadata[k], reference[k]) for k in fields):
                raise ValueError('Incompatible teacher dataset provenance: ' + str(path))
            reference = metadata
            x, y, timestamp, group = (z[key].copy() for key in ('x', 'y', 'timestamp', 'group'))
            if x.shape != (len(y), 30) or y.shape[1:] != (7,) or timestamp.shape != (len(y),) or group.shape != (len(y),):
                raise ValueError('Malformed teacher dataset')
            arrays.append((x, y, timestamp, group))
    data = {key: np.concatenate([item[i] for item in arrays])
            for i, key in enumerate(('x', 'y', 'timestamp', 'group'))}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **data, **reference, teacher=np.array('cem_kinematic_mpc_v91'),
                        source=np.array('merged_teacher_and_student_rollouts'))
    report = {'output': str(output), 'inputs': list(map(str, inputs)), 'samples': len(data['x']),
              'limb': str(reference['limb'].item()),
              'recorded_split': str(reference['recorded_split'].item())}
    output.with_suffix('.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', action='append', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    print(json.dumps(merge(args.input, args.output), indent=2))


if __name__ == '__main__':
    main()

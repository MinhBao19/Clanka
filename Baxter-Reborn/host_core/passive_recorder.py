"""Offline episode extraction from existing Baxter experiment logs. No robot I/O."""
import argparse
import json
import math
import shutil
import time
import uuid
from pathlib import Path


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def rows(path):
    with path.open() as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def timestamp(row, offset):
    # Prefer host wall-clock fields; never offset an epoch timestamp.
    packet = row.get('packet') or {}
    candidates = [row.get(k) for k in (
        'timestamp', 'wall_timestamp', 'recorded_at', 'host_timestamp',
        'receive_timestamp', 'received_at', 'source_timestamp')]
    candidates += [packet.get(k) for k in (
        'timestamp', 'source_timestamp', 'receive_timestamp')]
    for value in candidates:
        try:
            t = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(t) and 1e9 <= t < 1e10:
            return t
    if offset:
        try:
            t = float(row['timestamp']) + offset
            if math.isfinite(t) and 1e9 <= t < 1e10:
                return t
        except (KeyError, TypeError, ValueError):
            pass
    return None


def select(path, start, stop, offset=0, errors=None):
    skipped = 0
    for row in rows(path):
        t = timestamp(row, offset)
        if t is None:
            skipped += 1
            continue
        if start <= t <= stop:
            yield dict(row, episode_time_s=t-start)
    if skipped:
        print('WARNING: {}: {} rows without usable epoch timestamps'.format(
            path.name, skipped))
        if errors is not None:
            errors[path.name + ':unresolved_timestamp'] = skipped


def features(row):
    import numpy as np
    target = row['target']
    p = np.asarray([target[k] for k in ('shoulder','elbow','wrist')], dtype=float)
    if p.shape != (3,3) or not np.isfinite(p).all():
        raise ValueError('Invalid landmarks')
    vectors = np.diff(p, axis=0)
    lengths = np.linalg.norm(vectors, axis=1)
    if min(lengths) <= 1e-9:
        raise ValueError('Degenerate arm')
    r = target.get('hand_orientation')
    rotation = None if r is None else np.asarray(r, dtype=float)
    if rotation is not None and (rotation.shape != (3,3) or not np.isfinite(rotation).all()):
        raise ValueError('Invalid orientation')
    return dict(position=p.reshape(-1).tolist(), directions=(vectors/lengths[:,None]).reshape(-1).tolist(),
                orientation_6d=None if rotation is None else rotation[:,:2].T.reshape(-1).tolist())


def fk(model, q, names=None):
    import numpy as np
    if isinstance(q, dict):
        q = [q[n] for n in model.joint_names]
    elif names is not None:
        q = [q[list(names).index(n)] for n in model.joint_names]
    else:
        raise ValueError('Missing joint names')
    q = np.asarray(q, dtype=float)
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError('Invalid joint angles')
    result = model.forward_kinematics(q)
    return dict(joint_names=list(model.joint_names), joint_positions_rad=q.tolist(),
                position_m=result.end_effector_position.tolist(), rotation_matrix=result.end_effector_rotation.tolist(),
                transform=result.end_effector_transform.tolist(), raw_transform=result.raw_end_effector_transform.tolist())


def export(episode, experiment, config, offset):
    from controller.controller_config import load_controller_config
    from evaluation.diagnose_fk_semantics import model_for_limb
    cfg = load_controller_config(str(config))
    if cfg.model_calibration.enabled:
        raise ValueError('Runtime calibration enabled: offline config alone cannot reproduce FK')
    models = {limb: model_for_limb(cfg, limb) for limb in cfg.controlled_limbs}
    meta = json.loads((episode/'metadata.json').read_text())
    if meta['status'] != 'stopped':
        raise ValueError('Stop episode before export')
    tmp = episode/'export.tmp'
    tmp.mkdir()
    counts, errors = {}, {}
    try:
        shutil.copy2(config, tmp/'controller.yaml')
        for path in sorted(experiment.glob('*.jsonl')):
            count = 0
            with (tmp/path.name).open('w') as out:
                for row in select(path, meta['start'], meta['stop'], offset, errors):
                    try:
                        if path.name == 'controller_input.jsonl' and row.get('valid'):
                            row['pose_features'] = features(row)
                        if path.name == 'commands.jsonl':
                            model = models[row['limb']]
                            for key in ('desired_joint_positions','sent_joint_positions'):
                                if row.get(key) is not None:
                                    try:
                                        row[key+'_fk'] = fk(model,row[key])
                                    except (ValueError, KeyError, TypeError) as e:
                                        row[key+'_fk_error'] = str(e)
                                        errors[key] = errors.get(key,0)+1
                        if path.name == 'robot_state.jsonl':
                            p = row['packet']
                            row['measured_fk'] = fk(models[p['limb']],p['joint_positions'],p['joint_names'])
                    except (ValueError, KeyError, TypeError) as e:
                        row['derived_error'] = str(e)
                        errors[path.name] = errors.get(path.name,0)+1
                    out.write(json.dumps(row, allow_nan=False)+'\n')
                    count += 1
            counts[path.name] = count
        required = ('controller_input.jsonl','commands.jsonl','robot_state.jsonl')
        if not all(counts.get(k,0) for k in required):
            raise ValueError('Missing samples in required streams: '+str(counts))
        write_json(tmp/'quality.json',dict(counts=counts,derived_errors=errors,source=str(experiment.resolve()),offset=offset,
                   fk_frame='configured calibrated model frame; not verified robot base',raw_landmarks_available=False))
        tmp.rename(episode/'export')
        meta['status']='saved'
        write_json(episode/'metadata.json',meta)
    except BaseException:
        shutil.rmtree(tmp,ignore_errors=True)
        raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('data/passive_actions'))
    sub=p.add_subparsers(dest='command',required=True)
    s=sub.add_parser('start'); s.add_argument('label'); s.add_argument('--experiment',type=Path)
    sub.add_parser('stop'); sub.add_parser('discard')
    s=sub.add_parser('event'); s.add_argument('label')
    s=sub.add_parser('save'); s.add_argument('--experiment',type=Path); s.add_argument('--config',type=Path,default=Path('config/controller.yaml')); s.add_argument('--offset',type=float,default=0)
    a=p.parse_args(); a.root.mkdir(parents=True,exist_ok=True)
    active=a.root/'active.json'
    if a.command=='start':
        if active.exists(): raise SystemExit('Finish current episode first')
        experiment=a.experiment
        if experiment is None:
            candidates=list(Path('data/experiments').glob('*/commands.jsonl'))
            if not candidates: raise SystemExit('No existing experiment logs; start controller first')
            experiment=max(candidates,key=lambda x:x.stat().st_mtime_ns).parent
        print('Selected experiment:',experiment)
        episode=a.root/uuid.uuid4().hex; episode.mkdir()
        write_json(episode/'metadata.json',dict(label=a.label,start=time.time(),status='recording',experiment=str(experiment.resolve())))
        write_json(active,dict(episode=episode.name)); print(episode); return
    episode=a.root/json.loads(active.read_text())['episode']; path=episode/'metadata.json'; meta=json.loads(path.read_text())
    if a.command=='stop':
        if meta['status']!='recording': raise SystemExit('Not recording')
        meta.update(stop=time.time(),status='stopped'); write_json(path,meta)
    elif a.command=='event':
        if meta['status']!='recording': raise SystemExit('Not recording')
        with (episode/'events.jsonl').open('a') as f: f.write(json.dumps(dict(label=a.label,timestamp=time.time()))+'\n')
    elif a.command=='discard':
        meta['status']='discarded'; write_json(path,meta); active.unlink()
    elif a.command=='save':
        export(episode,a.experiment or Path(meta['experiment']),a.config,a.offset); active.unlink()
    print(episode)

if __name__=='__main__': main()

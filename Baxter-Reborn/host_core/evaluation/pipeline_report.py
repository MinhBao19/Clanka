"""Stage-labelled, offline evaluation for recorded Baxter-Reborn experiments.

P0 = validated raw perception landmarks
P1 = preprocessed human target actually submitted to OCRA
P2 = OCRA desired robot joints (non-hold, accepted optimizer outputs only)
P3 = transmitted robot joint commands
P4 = measured robot state

The module never interpolates over large missing-input gaps. It is deliberately
independent of ROS, and retains the original evaluation outputs alongside these.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from evaluation.plot_style import STAGE_COLOURS, line_style, style_axes, bar_style, save_figure
import numpy as np
import yaml
from scipy.signal import welch, savgol_filter, correlate, correlation_lags

from controller.retargeting.baxter_arm_model import BaxterArmModel, DHParameter, JointLimit

STAGES = {
    'P0': 'Human perception (P0)',
    'P1': 'OCRA human input (P1)',
    'P2': 'OCRA desired (P2)',
    'P3': 'Controller transmitted (P3)',
    'P4': 'Baxter measured (P4)',
}
COLOURS = STAGE_COLOURS
CATEGORIES = (
    '01_human_robot_imitation', '02_ocra_target_execution',
    '03_ocra_retargeting_accuracy', '04_ocra_frequency',
    '05_velocity', '06_acceleration', '07_command_processing',
    '08_command_tracking', '09_response_delay', '10_controller_diagnostics',
)


def _num(x):
    return float(x) if x is not None and np.isfinite(x) else None


def _stats(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {'count': 0, 'rmse': None, 'mae': None, 'p95_absolute': None}
    return {'count': int(len(a)), 'rmse': float(np.sqrt(np.mean(a ** 2))),
            'mae': float(np.mean(np.abs(a))),
            'p95_absolute': float(np.percentile(np.abs(a), 95))}


def _angle(s, e, w):
    u, v = np.asarray(s, float)-e, np.asarray(w, float)-e
    denom = np.linalg.norm(u)*np.linalg.norm(v)
    if denom < 1e-10:
        return np.nan
    return float(np.rad2deg(np.arccos(np.clip(np.dot(u, v)/denom, -1, 1))))


def _series(t, x):
    t, x = np.asarray(t, float), np.asarray(x, float)
    if not len(t):
        return t, x
    indices = np.argsort(t, kind='stable')
    t, x = t[indices], x[indices]
    unique, ix = np.unique(t, return_index=True)
    return unique, x[ix]


def _sampling_grid(duration, fs):
    return np.arange(0, duration + 0.5 / fs, 1.0 / fs)


def _gap_interp(t, x, grid, maximum_gap):
    """Linear interpolation within contiguous spans only, NaN elsewhere.

    Both supporting samples must be close enough to be considered continuous.
    Exact source timestamps are allowed, but no extrapolation is performed.
    """
    t, x = _series(t, x)
    if x.ndim == 1:
        x = x[:, None]
    out = np.full((len(grid), x.shape[1]), np.nan)
    if len(t) < 2 or len(grid) == 0:
        return out
    valid_src = np.isfinite(t) & np.isfinite(x).all(axis=1)
    t, x = t[valid_src], x[valid_src]
    if len(t) < 2:
        return out
    right = np.searchsorted(t, grid, side='left')
    exact = (right < len(t)) & (grid >= t[0]) & (grid <= t[-1])
    if np.any(exact):
        i = np.flatnonzero(exact)
        m = np.isclose(t[right[i]], grid[i], atol=1e-8, rtol=0)
        out[i[m]] = x[right[i[m]]]
    interior = (right > 0) & (right < len(t))
    i = np.flatnonzero(interior)
    if len(i):
        left_idx, right_idx = right[i]-1, right[i]
        widths = t[right_idx]-t[left_idx]
        good = (widths > 0) & (widths <= maximum_gap)
        i, left_idx, right_idx, widths = i[good], left_idx[good], right_idx[good], widths[good]
        if len(i):
            fraction = ((grid[i]-t[left_idx])/widths)[:, None]
            out[i] = (1.0-fraction)*x[left_idx] + fraction*x[right_idx]
    return out


def _segments(mask, minimum=1):
    mask = np.asarray(mask, bool)
    boundaries = np.diff(np.r_[False, mask, False].astype(int))
    starts, stops = np.flatnonzero(boundaries == 1), np.flatnonzero(boundaries == -1)
    return [(s, e) for s, e in zip(starts, stops) if e-s >= minimum]


def _derivatives(x, fs, window=9, polynomial=2):
    """First and second derivatives of continuous, regularly sampled sections.

    Savitzky-Golay avoids directly differentiating high-frequency landmark noise.
    Long gaps and insufficient-length sections remain NaN.
    """
    x = np.asarray(x, float)
    if x.ndim == 1:
        x = x[:, None]
    velocity, acceleration = np.full_like(x, np.nan), np.full_like(x, np.nan)
    for start, stop in _segments(np.isfinite(x).all(axis=1), minimum=5):
        length = stop-start
        width = min(window, length if length % 2 else length-1)
        if width < 5:
            continue
        for j in range(x.shape[1]):
            velocity[start:stop, j] = savgol_filter(x[start:stop, j], width, polynomial,
                                                    deriv=1, delta=1 / fs, mode='interp')
            acceleration[start:stop, j] = savgol_filter(x[start:stop, j], width, polynomial,
                                                        deriv=2, delta=1 / fs, mode='interp')
    return velocity, acceleration


def _lag(a, b, fs, max_seconds):
    # Positive means b is delayed relative to a. Use only contiguous overlap.
    a, b = np.asarray(a, float), np.asarray(b, float)
    candidates = []
    for s, e in _segments(np.isfinite(a) & np.isfinite(b), minimum=20):
        x, y = np.diff(a[s:e]), np.diff(b[s:e])
        if np.std(x) < 1e-6 or np.std(y) < 1e-6:
            continue
        x, y = (x - x.mean())/x.std(), (y - y.mean())/y.std()
        corr = correlate(y, x, mode='full', method='fft')
        shifts = correlation_lags(len(y), len(x), mode='full')
        allowed = np.abs(shifts) <= round(max_seconds*fs)
        if allowed.any():
            candidates.append((float(shifts[allowed][np.argmax(corr[allowed])]/fs), e-s))
    return _num(np.average([v for v, _ in candidates], weights=[w for _, w in candidates])) if candidates else None


def _spectral(t, x, fs, maximum_gap, cutoff):
    """Welch PSD per contiguous observed span; no bridging through missing data."""
    if len(t) < 2:
        return None
    grid = np.arange(t[0], t[-1] + 0.5/fs, 1/fs)
    y = _gap_interp(t, np.asarray(x)[:, None], grid, maximum_gap)[:, 0]
    powers, weights = [], []
    freq_axis = np.fft.rfftfreq(64, d=1/fs)
    for s, e in _segments(np.isfinite(y), minimum=16):
        _, power = welch(y[s:e], fs=fs, nperseg=min(64, e-s), nfft=64, detrend='linear')
        powers.append(power)
        weights.append(e-s)
    if not powers:
        return None
    power = np.average(np.asarray(powers), axis=0, weights=weights)
    total = float(np.trapezoid(power, freq_axis))
    subset = freq_axis >= cutoff
    high = float(np.trapezoid(power[subset], freq_axis[subset])) if subset.sum() >= 2 else 0.0
    return freq_axis, power, {'total_power': total, 'above_cutoff_power': high,
                              'above_cutoff_fraction': high/total if total > 1e-12 else None,
                              'observed_segments': len(powers)}


def _plot(path, title, ylabel, x, lines, xlabel='Experiment time (s)', note=None):
    fig, ax = plt.subplots(figsize=(12, 4))
    for stage, label, y in lines:
        ax.plot(x, y, label=f'{label} ({stage})', **line_style(stage, len(x)))
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    style_axes(ax)
    ax.legend(loc='best', fontsize=12)
    if note:
        fig.text(.5, .01, note, ha='center', fontsize=12, color='#7A2E00')
    fig.tight_layout(rect=(0, .035 if note else 0, 1, 1))
    save_figure(fig, path, dpi=220)
    plt.close(fig)


def _joint_plot(path, limb, title, names, times, lines):
    fig, axes = plt.subplots(len(names), 1, figsize=(12, 2.8*len(names)), sharex=True)
    for j, name in enumerate(names):
        for stage, label, data in lines:
            axes[j].plot(times, data[:, j], label=f'{label} ({stage})', **line_style(stage, len(times)))
        axes[j].set_ylabel(f'{name}\n(rad)', fontsize=12)
        style_axes(axes[j])
    axes[0].legend(fontsize=12, ncol=min(3, len(lines)))
    axes[0].set_title(f'{title} | {limb.title()} Arm')
    axes[-1].set_xlabel('Experiment time (s)')
    fig.tight_layout()
    save_figure(fig, path, dpi=220)
    plt.close(fig)


def _bar(path, title, labels, values, ylabel):
    fig, ax = plt.subplots(figsize=(10, 4))
    bars = [ax.bar(label, value, **bar_style(i))[0] for i, (label, value) in enumerate(zip(labels, values))]
    for rect, val in zip(bars, values):
        ax.annotate(f'{val:.2f}', (rect.get_x()+rect.get_width()/2, rect.get_height()),
                    xytext=(0, 4 if val >= 0 else -4), textcoords='offset points',
                    ha='center', va='bottom' if val >= 0 else 'top', fontsize=12, color='#202020')
    ax.set(title=title, ylabel=ylabel)
    style_axes(ax, axis='y')
    ax.tick_params(axis='x', labelrotation=15)
    fig.tight_layout()
    save_figure(fig, path, dpi=220)
    plt.close(fig)


def _model_from_recording(directory, limb, report):
    path = directory/'controller_config.yaml'
    if not path.is_file():
        report['warnings'].append('P1→P2 geometry unavailable: recorded controller_config.yaml is missing')
        return None
    raw = yaml.safe_load(path.read_text(encoding='utf-8'))
    cfg = raw['robot_model']
    return BaxterArmModel(
        limb=limb,
        base_transform=cfg['limb_profiles'][limb]['base_transform'],
        dh_parameters=[DHParameter(**item) for item in cfg['dh_parameters']],
        joint_limits={f'{limb}_{key}': JointLimit(**values) for key, values in cfg['joint_limits'].items()},
        reduced_skeleton_indices=[cfg['reduced_skeleton_indices'][key] for key in ('shoulder', 'elbow', 'wrist', 'hand')],
        calibration_rotation=cfg['calibration_rotation'],
        calibration_translation=cfg['calibration_translation'],
    )


def _fk_positions(model, joint):
    try:
        skeleton = model.forward_kinematics(joint, clamp_to_limits=True).reduced_skeleton
        return skeleton[:3]
    except (ValueError, RuntimeError):
        return np.full((3, 3), np.nan)


def _raw_perception(experiment, limb):
    t, points = [], []
    for row in experiment.perception:
        packet = row.get('packet') or {}
        arm = (packet.get('arms') or {}).get(limb) or {}
        if not arm.get('valid', False):
            continue
        lm = packet.get('landmarks') or {}
        three = []
        for suffix in ('shoulder', 'elbow', 'wrist'):
            item = lm.get(f'{limb}_{suffix}') or {}
            pos = np.asarray(item.get('position') if item.get('position') is not None else [], dtype=float)
            if not item.get('valid', False) or pos.shape != (3,) or not np.isfinite(pos).all():
                break
            three.append(pos)
        if len(three) == 3:
            t.append(float(row['timestamp']))
            points.append(np.stack(three))
    return _series(t, np.asarray(points, float).reshape((-1, 3, 3)))


def _geometry_series(t, points):
    angles, wrists, lengths = [], [], []
    for p in points:
        angle = _angle(*p)
        shoulder_relative = p[2]-p[0]
        length = np.linalg.norm(p[1]-p[0])+np.linalg.norm(p[2]-p[1])
        angles.append(angle)
        wrists.append(shoulder_relative)
        lengths.append(length)
    return np.asarray(t), np.asarray(angles), np.asarray(wrists).reshape((-1, 3)), np.asarray(lengths)


def _sample_joint(samples, names, field):
    rows = [s for s in samples if set(names).issubset(s.joint_names)]
    times = [s.timestamp for s in rows]
    values = [[getattr(s, field)[s.joint_names.index(name)] for name in names] for s in rows]
    return _series(times, np.asarray(values, dtype=float).reshape((-1, len(names))))


def _paired_diff(x, y):
    diff = np.asarray(y)-np.asarray(x)
    return _stats(diff)


def _row_rms(error):
    """Per-sample multi-joint RMS, returning NaN for missing time bins."""
    error = np.asarray(error, float)
    valid = np.isfinite(error).all(axis=1)
    result = np.full(len(error), np.nan)
    result[valid] = np.sqrt(np.mean(error[valid]**2, axis=1))
    return result


def _common(grid, t, y, gap):
    return _gap_interp(t, np.asarray(y)[:, None], grid, gap)[:, 0]


def _combined_angle_report(cat, key, plot_path, title, ta, a, tb, b, grid, gap, stage_a, stage_b):
    xa, xb = _common(grid, ta, a, gap), _common(grid, tb, b, gap)
    cat[key] = _paired_diff(xa, xb)
    _plot(plot_path, title, 'Elbow flexion angle (°)', grid,
        [(stage_a, 'Human Demonstrator', xa),
        (stage_b, 'Baxter Robot', xb)])
    return xa, xb


def _speed_profiles(grid, elbow, wrists, lengths, fs, window):
    ea, acc = _derivatives(elbow, fs, window=window)
    wrist_velocity, wrist_acceleration = _derivatives(wrists, fs, window=window)
    safe_length = np.where(lengths > 1e-6, lengths, np.nan)
    return {'elbow_velocity': ea[:, 0], 'elbow_acceleration': acc[:, 0],
            'wrist_speed': np.linalg.norm(wrist_velocity, axis=1)/safe_length,
            'wrist_acceleration': np.linalg.norm(wrist_acceleration, axis=1)/safe_length}


def build_pipeline_report(experiment, directory: Path, output: Path, config: dict):
    """Write stage-labelled plots and pipeline_metrics.json, without replacing legacy outputs."""
    cfg = config.get('pipeline_evaluation', {})
    enabled = bool(cfg.get('enabled', True))
    if not enabled:
        return {}
    fs = float(config.get('analysis_rate_hz', 5.0))
    cutoff = float(config.get('high_frequency_cutoff_hz', 1.0))
    gap = float(cfg.get('maximum_interpolation_gap_seconds', .7))
    window = int(cfg.get('derivative_window_samples', 9))
    maximum_lag = float(config.get('maximum_lag_seconds', 1.0))
    model_tolerance = float(cfg.get('maximum_fk_wrist_residual_metres', .05))
    if fs <= 2*cutoff or gap <= 0 or window < 5 or window % 2 == 0:
        raise ValueError('Invalid pipeline evaluation sampling/gap/window configuration')
    plots = output/'plots'
    for category in CATEGORIES:
        (plots/category).mkdir(parents=True, exist_ok=True)
    report = {'experiment_id': experiment.metadata.experiment_id, 'pipeline_stage_legend': STAGES,
              'configuration': {'analysis_rate_hz': fs, 'maximum_interpolation_gap_seconds': gap,
                                'derivative_window_samples': window, 'maximum_fk_wrist_residual_metres': model_tolerance},
              'warnings': [], 'limbs': {}, 'limitations': [
                  'P0 raw landmarks and P1 preprocessed targets have different scaling and preprocessing.',
                  'Robot FK coordinates must be calibrated before interpreting Cartesian position/direction errors.',
                  'Relative elbow angle is frame-invariant. Human and robot link lengths differ.',
                  'Derivative estimates use Savitzky-Golay on observed intervals; gaps are never bridged.',
                  'PSD above the cutoff does not distinguish motion from noise.',
                  'Joint state comparisons are synchronised by timestamps, without fixed latency correction.',
                  'Hold commands are excluded from OCRA solution analyses; they are included in P3 command analyses.'
              ]}
    duration = float(experiment.metadata.duration_seconds or 0)
    if duration <= 0:
        timestamps = [r.timestamp for r in experiment.references] + [r.timestamp for r in experiment.robot_states]
        duration = max(timestamps) if timestamps else 0
    grid = _sampling_grid(duration, fs)

    for limb in experiment.metadata.controlled_limbs:
        limb_out = report['limbs'][limb] = {}
        commands = [c for c in experiment.commands if c.limb == limb and c.valid]
        nonholds = [c for c in commands if not c.hold and c.metadata.get('controller_metadata', {}).get('accepted', True)
                    and not c.metadata.get('controller_metadata', {}).get('fallback', False)]
        states = [s for s in experiment.robot_states if s.limb == limb and s.valid]
        refs = [r for r in experiment.references if r.limb == limb and r.valid]
        tp, raw = _raw_perception(experiment, limb)
        ti, preprocessed = _series([r.timestamp for r in refs],
                                   np.asarray([[r.shoulder, r.elbow, r.wrist] for r in refs], float).reshape((-1, 3, 3)))
        pose_states = [s for s in states if s.shoulder is not None and s.elbow is not None and s.wrist is not None]
        tr, state_geo = _series([s.timestamp for s in pose_states],
                                np.asarray([[s.shoulder, s.elbow, s.wrist] for s in pose_states], float).reshape((-1, 3, 3)))
        if len(tp):
            _, ap, wp, lp = _geometry_series(tp, raw)
        else:
            ap, wp, lp = np.empty(0), np.empty((0, 3)), np.empty(0)
        if len(ti):
            _, ai, wi, li = _geometry_series(ti, preprocessed)
        else:
            ai, wi, li = np.empty(0), np.empty((0, 3)), np.empty(0)
        if len(tr):
            _, ar, wr, lr = _geometry_series(tr, state_geo)
        else:
            ar, wr, lr = np.empty(0), np.empty((0, 3)), np.empty(0)
        limb_out['counts'] = {'valid_P0_perception': len(tp), 'valid_P1_ocra_inputs': len(ti),
                              'valid_P2_optimiser_solutions': len(nonholds), 'valid_P3_commands': len(commands),
                              'hold_commands': sum(c.hold for c in commands), 'P4_states': len(states)}
        if len(tp)>1 and len(tr)>1:
            section = limb_out['01_human_robot_imitation'] = {}
            hp, rp = _combined_angle_report(section, 'elbow_angle_error_deg',
                plots/CATEGORIES[0]/f'{limb}_elbow_angle.png',
                f'Human-to-Robot Imitation | {limb.title()} Arm | Elbow Flexion',
                tp, ap, tr, ar, grid, gap, 'P0', 'P4')
            _plot(plots/CATEGORIES[0]/f'{limb}_elbow_absolute_error.png',
                f'Human-to-Robot Imitation | {limb.title()} Arm | Elbow Error', 'Absolute elbow error (°)', grid,
                [('P4', 'Absolute human-to-robot error', np.abs(rp-hp))])
            if len(grid)>20:
                limb_out['09_response_delay'] = {'human_P0_to_robot_P4_elbow_lag_seconds': _lag(hp,rp,fs,maximum_lag)}

        names = tuple(f'{limb}_{suffix}' for suffix in ('s0','s1','e0','e1','w0','w1','w2'))
        tc, sent = _sample_joint(commands, names, 'sent_joint_positions')
        td, desired = _sample_joint(nonholds, names, 'desired_joint_positions')
        ts, measured = _sample_joint(states, names, 'joint_positions')
        if len(td)>1 and len(ts)>1:
            dgrid = _gap_interp(td, desired, grid, gap)
            mgrid = _gap_interp(ts, measured, grid, gap)
            limb_out['02_ocra_target_execution'] = {'joint_difference_rad': _paired_diff(dgrid, mgrid)}
            _joint_plot(plots/CATEGORIES[1]/f'{limb}_joint_positions.png',limb,
                        'OCRA Target Execution | Joint Positions',names,grid,
                        [('P2','OCRA desired',dgrid),('P4','Baxter measured',mgrid)])
            _plot(plots/CATEGORIES[1]/f'{limb}_joint_rms_difference.png',
                f'OCRA Target Execution | {limb.title()} Arm | Joint RMS Difference','Joint RMS difference (rad)',grid,
                [('P4','P2-to-P4 RMS',_row_rms(mgrid-dgrid))])
            limb_out.setdefault('09_response_delay',{})['OCRA_P2_to_robot_P4_joint_lag_seconds_by_joint'] = {
                name:_lag(dgrid[:,j],mgrid[:,j],fs,maximum_lag) for j,name in enumerate(names)}
        if len(td)>1 and len(tc)>1:
            dgrid = _gap_interp(td,desired,grid,gap)
            sgrid = _gap_interp(tc,sent,grid,gap)
            limb_out['07_command_processing'] = {'joint_difference_rad':_paired_diff(dgrid,sgrid)}
            _joint_plot(plots/CATEGORIES[6]/f'{limb}_joint_positions.png',limb,
                        'Command Processing | Joint Positions', names,grid,
                        [('P2','OCRA desired',dgrid),('P3','Controller transmitted',sgrid)])
            _plot(plots/CATEGORIES[6]/f'{limb}_joint_rms_difference.png',
                f'Command Processing | {limb.title()} Arm | RMS Difference','Joint RMS difference (rad)',grid,
                [('P3','P2-to-P3 RMS',_row_rms(sgrid-dgrid))])
        if len(tc)>1 and len(ts)>1:
            sgrid = _gap_interp(tc,sent,grid,gap)
            mgrid = _gap_interp(ts,measured,grid,gap)
            limb_out['08_command_tracking'] = {'joint_difference_rad':_paired_diff(sgrid,mgrid)}
            _joint_plot(plots/CATEGORIES[7]/f'{limb}_joint_positions.png',limb,
                        'Command Tracking | Joint Positions', names,grid,
                        [('P3','Controller transmitted',sgrid),('P4','Baxter measured',mgrid)])
            _plot(plots/CATEGORIES[7]/f'{limb}_joint_rms_difference.png',
                f'Command Tracking | {limb.title()} Arm | RMS Difference','Joint RMS difference (rad)',grid,
                [('P4','P3-to-P4 RMS',_row_rms(mgrid-sgrid))])

        if len(td)>1:
            fig,axes=plt.subplots(len(names),1,figsize=(12,2.05*len(names)),sharex=True)
            spectral_info={}
            for j,name in enumerate(names):
                info={}
                for stage,t,series in [('P2',td,desired),('P3',tc,sent),('P4',ts,measured)]:
                    z = _spectral(t,series[:,j],fs,gap,cutoff)
                    if z is not None:
                        f,psd,summary=z
                        axes[j].semilogy(f,np.maximum(psd,1e-12),label=STAGES[stage],**line_style(stage, len(f), markers=False))
                        info[stage]=summary
                axes[j].axvline(cutoff,color='#555555',ls=':',lw=1.2, zorder=2)
                axes[j].set_ylabel(f'{name}\n(rad²/Hz)',fontsize=12)
                style_axes(axes[j])
                spectral_info[name]=info
            axes[0].set_title(f'OCRA Frequency Analysis | {limb.title()} Arm | Joint PSD')
            axes[0].legend(fontsize=12,ncol=3)
            axes[-1].set_xlabel('Frequency (Hz)')
            fig.tight_layout()
            save_figure(fig, plots/CATEGORIES[3]/f'{limb}_joint_psd.png', dpi=220)
            plt.close(fig)
            limb_out['04_ocra_frequency']={'cutoff_hz':cutoff,'per_joint':spectral_info}

        if len(tp)>1 and len(tr)>1:
            # Kinematics from P0 and P4 measured geometry. Normalisation removes
            # human/robot arm-length differences, not coordinate-frame error.
            human_elbow = _common(grid,tp,ap,gap)
            robot_elbow = _common(grid,tr,ar,gap)
            human_wrist = _gap_interp(tp,wp,grid,gap)
            robot_wrist = _gap_interp(tr,wr,grid,gap)
            human_length = _common(grid,tp,lp,gap)
            robot_length = _common(grid,tr,lr,gap)
            ph = _speed_profiles(grid,human_elbow,human_wrist,human_length,fs,window)
            pr = _speed_profiles(grid,robot_elbow,robot_wrist,robot_length,fs,window)
            specs = [('05_velocity','elbow_velocity','Elbow Angular Velocity','Elbow angular velocity (°/s)'),
                     ('05_velocity','wrist_speed','Normalised Wrist Speed','Wrist speed (arm lengths/s)'),
                     ('06_acceleration','elbow_acceleration','Elbow Angular Acceleration','Elbow angular acceleration (°/s²)'),
                     ('06_acceleration','wrist_acceleration','Normalised Wrist Acceleration','Wrist acceleration (arm lengths/s²)')]
            for section,key,name,unit in specs:
                lhs,rhs=ph[key],pr[key]
                limb_out.setdefault(section,{})[key] = {'difference':_paired_diff(lhs,rhs),
                                                        'human_P0_rms':_stats(lhs)['rmse'],
                                                        'robot_P4_rms':_stats(rhs)['rmse']}
                _plot(plots/section/f'{limb}_{key}.png',
                      f'{name} | {limb.title()} Arm | Human vs Robot',unit,grid,
                      [('P0', 'Human demonstrator', lhs),('P4','Baxter measured',rhs)])

        # Stage P1/P2 pairing is by the exact recorded controller_input_sequence_id,
        # not by proximity to a different human pose.
        by_id = {r.sequence_id:r for r in refs}
        aligned = [(c,by_id[c.controller_input_sequence_id]) for c in nonholds
                   if c.controller_input_sequence_id in by_id and set(names).issubset(c.joint_names)]
        if aligned:
            model = _model_from_recording(directory,limb,report)
            if model is not None:
                sanity = []
                for state in pose_states[::max(1,len(pose_states)//100)]:
                    q = np.array([state.joint_positions[state.joint_names.index(n)] for n in names])
                    fk = _fk_positions(model,q)
                    actual = np.stack([state.shoulder,state.elbow,state.wrist])
                    actual = actual-actual[0]
                    sanity.append(np.linalg.norm(fk[2]-actual[2]))
                median_wrist = _num(np.nanmedian(sanity)) if sanity else None
                validated = median_wrist is not None and median_wrist <= model_tolerance
                if not validated:
                    report['warnings'].append(f'{limb}: P2 forward kinematics wrist differs from measured robot '
                                              f'by median {median_wrist} m; P1/P2 Cartesian accuracy is provisional')
                tmatch,human_angles,robot_angles,wrist_error=[],[],[],[]
                for command, ref in aligned:
                    q = np.array([command.desired_joint_positions[command.joint_names.index(n)] for n in names])
                    fk = _fk_positions(model,q)
                    raw_h=np.stack([ref.shoulder,ref.elbow,ref.wrist])
                    tmatch.append(command.timestamp)
                    human_angles.append(_angle(*raw_h))
                    robot_angles.append(_angle(*fk))
                    h_len=np.linalg.norm(raw_h[1]-raw_h[0])+np.linalg.norm(raw_h[2]-raw_h[1])
                    r_len=np.linalg.norm(fk[1]-fk[0])+np.linalg.norm(fk[2]-fk[1])
                    h_w=(raw_h[2]-raw_h[0])/h_len if h_len>1e-8 else np.full(3,np.nan)
                    r_w=(fk[2]-fk[0])/r_len if r_len>1e-8 else np.full(3,np.nan)
                    wrist_error.append(float(np.linalg.norm(h_w-r_w)))
                tmatch,human_angles=_series(tmatch,np.asarray(human_angles))
                _,robot_angles=_series([c.timestamp for c,_ in aligned],np.asarray(robot_angles))
                wrist_error=np.asarray(wrist_error)
                sec=limb_out['03_ocra_retargeting_accuracy']={
                    'fk_wrist_median_residual_vs_recorded_robot_metres':median_wrist,
                    'fk_cartesian_validated':bool(validated),
                    'paired_frames':len(tmatch),
                    'elbow_angle_error_deg':_paired_diff(human_angles,robot_angles),
                    'normalised_wrist_position_error_provisional':_stats(wrist_error)}
                note=None if validated else f'MODEL CAUTION: FK wrist mismatch median {median_wrist:.3f} m; provisional comparison'
                _plot(plots/CATEGORIES[2]/f'{limb}_elbow_angle.png',
                      f'OCRA Retargeting Accuracy | {limb.title()} Arm | Elbow Flexion',
                      'Elbow flexion angle (°)', tmatch,
                      [('P1','Preprocessed human target',human_angles),('P2','OCRA desired via FK',robot_angles)],note=note)

                # P2 desired robot pose vs P4 actual robot pose, in elbow-angle
                # space. This is model-dependent: P2 uses the recorded DH model,
                # while P4 uses the measured robot geometry directly.
                if len(tmatch)>1 and len(tr)>1:
                    target_angle, measured_angle = _combined_angle_report(
                        limb_out.setdefault('02_ocra_target_execution', {}),
                        'elbow_angle_error_deg_model_dependent',
                        plots/CATEGORIES[1]/f'{limb}_elbow_angle.png',
                        f'OCRA Target Execution | {limb.title()} Arm | Elbow Flexion',
                        tmatch,robot_angles,tr,ar,grid,gap,'P2','P4')
                    limb_out['02_ocra_target_execution']['fk_cartesian_validated'] = bool(validated)
                    if not validated:
                        # Add visible model warning to this plot as well.
                        _plot(plots/CATEGORIES[1]/f'{limb}_elbow_angle.png',
                              f'OCRA Target Execution | {limb.title()} Arm | Elbow Flexion',
                              'Elbow flexion angle (°)',grid,
                              [('P2','OCRA desired via FK',target_angle),
                               ('P4','Baxter measured',measured_angle)],note=note)

        holds=[c for c in commands if c.hold]
        reasons={}
        for c in commands:
            meta=c.metadata.get('controller_metadata') or {}
            if c.hold:
                label='Hold'
            elif meta.get('fallback',False):
                label='Fallback published'
            elif meta.get('accepted',True):
                label='Accepted target'
            else:
                label='Other published'
            reasons[label]=reasons.get(label,0)+1
        coverage = float(len(tp)/len(experiment.perception)) if experiment.perception else None
        gaps = np.diff(tp) if len(tp)>1 else np.array([])
        long_gaps = gaps[gaps>gap]
        limb_out['10_controller_diagnostics']={
            'published_command_types':reasons,'P0_valid_fraction_of_perception_packets':coverage,
            'P0_long_gap_count':int(len(long_gaps)),
            'P0_longest_gap_seconds':float(np.max(long_gaps)) if len(long_gaps) else 0.0,
            'optimiser_failure_events_unavailable':True,
            'note':'Unpublished optimiser rejections are not represented in commands.jsonl.'}
        if reasons:
            _bar(plots/CATEGORIES[9]/f'{limb}_command_types.png',
                 f'Controller Diagnostics | {limb.title()} Arm | Published Command Types',
                 list(reasons),list(reasons.values()),'Published commands')
        fig,ax=plt.subplots(figsize=(12,3))
        if len(tp):
            ax.scatter(tp,np.ones(len(tp)),s=15,label=STAGES['P0'],color=COLOURS['P0'],marker='o',zorder=3)
        if holds:
            ax.scatter([c.timestamp for c in holds],np.zeros(len(holds)),s=20,label='Hold commands (P3)',color=COLOURS['P3'],marker='x',zorder=3)
        ax.set(ylim=(-.4,1.4),yticks=[0,1],yticklabels=['Hold (P3)','Valid input (P0)'],
               xlim=(0,duration),xlabel='Experiment time (s)',
               title=f'Controller Diagnostics | {limb.title()} Arm | Input Availability / Holds')
        style_axes(ax)
        fig.tight_layout()
        save_figure(fig, plots/CATEGORIES[9]/f'{limb}_input_availability.png', dpi=220)
        plt.close(fig)

    lags=[]
    for limb,details in report['limbs'].items():
        lag = details.get('09_response_delay',{}).get('human_P0_to_robot_P4_elbow_lag_seconds')
        if lag is not None:
            lags.append((limb,lag))
    if lags:
        _bar(plots/CATEGORIES[8]/'elbow_response_delay.png','Response Delay | Human (P0) → Robot (P4) | Elbow',
             [name.title() for name,_ in lags],[value for _,value in lags],'Estimated time lag (s)')
    output_file=output/'pipeline_metrics.json'
    output_file.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return report

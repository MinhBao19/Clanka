"""Headless thesis plots (matplotlib Agg)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from evaluation.plot_style import line_style, style_axes, bar_style, save_figure


def _save(fig, path):
    fig.tight_layout()
    save_figure(fig, path, dpi=220)
    plt.close(fig)


def joint_plots(out, limb, names, t, desired, sent, measured):
    fig, axes = plt.subplots(len(names), 1, figsize=(12, 2.8 * len(names)), sharex=True)
    for j, (ax, name) in enumerate(zip(axes, names)):
        ax.plot(t, desired[:, j], label='Optimiser desired (P2)', **line_style('P2', len(t)))
        ax.plot(t, sent[:, j], label='Sent (P3)', **line_style('P3', len(t)))
        ax.plot(t, measured[:, j], label='Measured (P4)', **line_style('P4', len(t)))
        ax.set_ylabel(f'{name}\nrad'); style_axes(ax)
    axes[0].legend(ncol=3)
    axes[-1].set_xlabel('Experiment time (s)')
    fig.suptitle(f'{limb.title()} arm — joint positions')
    _save(fig, out / f'{limb}_joint_tracking.png')
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t, np.sqrt(np.mean((measured - sent)**2, axis=1)), label='Sent → measured RMS', **line_style('P4', len(t)))
    ax.plot(t, np.sqrt(np.mean((desired - sent)**2, axis=1)), label='Desired → sent RMS', **line_style('P2', len(t)))
    ax.set(xlabel='Experiment time (s)', ylabel='Per-frame joint RMS difference (rad)', title=f'{limb.title()} arm — joint differences')
    ax.legend(); style_axes(ax)
    _save(fig, out / f'{limb}_joint_errors.png')


def elbow_plot(out, limb, t, human, robot):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(t, human, label='Human target (P0)', **line_style('P0', len(t)))
    ax.plot(t, robot, label='Robot measured (P4)', **line_style('P4', len(t)))
    ax.set(xlabel='Experiment time (s)', ylabel='Internal elbow angle (deg)', title=f'{limb.title()} arm — elbow geometry')
    ax.legend(); style_axes(ax)
    _save(fig, out / f'{limb}_elbow_geometry.png')


def rates_plot(out, streams):
    fig, ax = plt.subplots(figsize=(9, 4))
    labels, rates = [], []
    for name, timestamps in streams.items():
        dt = np.diff(np.asarray(timestamps, dtype=float))
        dt = dt[dt > 0]
        if len(dt):
            labels.append(name); rates.append(1 / np.median(dt))
    if rates:
        for i, (label, rate) in enumerate(zip(labels, rates)):
            ax.bar(label, rate, **bar_style(i))
        style_axes(ax, axis='y')
        ax.set(ylabel='Median-interval frequency (Hz)', title='Recorded stream rates')
        ax.tick_params(axis='x', labelrotation=20)
    _save(fig, out / 'stream_rates.png')

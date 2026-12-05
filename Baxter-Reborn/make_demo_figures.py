#!/usr/bin/env python3
"""Export title-free Baxter Demo SVG figures with action markers on the plots.

Each time-series image has A1–A6 labels and dashed action boundaries
instead of a separate action-sequence timeline. Existing source plots are
PNG images embedded in the SVG; added markers and RMSE plots are vectors.

Run from Baxter-Reborn:
    python make_demo_figures.py
    python make_demo_figures.py --dataset PATH --output PATH
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

REPO = Path('/home/minhbao/ros_stuff/Baxter-Reborn')
DEMO = REPO / 'host_core/data/experiments/Demo'
OUT = Path('/home/minhbao/Downloads/ThesisFigures_Demo')

ACTIONS = [
    (5, 30, 'Single-arm raise'),
    (30, 62, 'Single-arm flexion'),
    (62, 92, 'Bilateral arm raise'),
    (92, 123, 'Bilateral extension'),
    (123, 149, 'Overhead motion'),
    (149, 184, 'Bilateral return'),
]
PLOT_TIME_RANGE = (0, 184)
# Source data axis in fractions of the original raster width/height.
# Calibrate these from the original PNG's actual chart area.
SOURCE_DATA_X_FRACTION = (0.06, 0.97)
SOURCE_DATA_Y_FRACTION = (0.15, 0.87)  # top, bottom; image origin at top
FOCUS_ARM = 'left'
FAILURE_INTERVAL = (123, 149)
PAIRED_FRAMES = [
    # {'time': 18, 'human': 'frames/human_018.png',
    #  'robot': 'frames/baxter_018.png', 'label': 'Single-arm raise'},
]

FIGURE_WIDTH = 13.0
SINGLE_FIGURE_HEIGHT = 5.5
FONT_SIZE = 14
TICK_LABEL_SIZE = 12
ACTION_LABEL_SIZE = 12
ANNOTATION_SIZE = 14
BLUE = '#0072B2'
ORANGE = '#D55E00'
DARK = '#202020'
MARKER_COLOUR = '#636363'
MARKER_ALPHA = 0.65
MARKER_LINEWIDTH = 1.15
SHOW_ACTION_MARKERS_ON_VELOCITY = True

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': FONT_SIZE,
    'axes.labelsize': 14,
    'xtick.labelsize': TICK_LABEL_SIZE,
    'ytick.labelsize': TICK_LABEL_SIZE,
    'legend.fontsize': 12,
    'svg.fonttype': 'none',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.facecolor': 'white',
    'savefig.facecolor': 'white',
})


def locate_plot(demo, folder, filename):
    candidates = [
        demo / 'evaluation' / 'plots' / folder / filename,
        demo / 'plots' / folder / filename,
        demo / folder / filename,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError('Missing Demo plot:\n' + '\n'.join(map(str, candidates)))


def read_pipeline_metrics(demo):
    for path in (demo / 'evaluation' / 'pipeline_metrics.json',
                 demo / 'pipeline_metrics.json'):
        if path.is_file():
            return json.loads(path.read_text(encoding='utf-8'))
    return {}


def export_figure(fig, output, filename):
    """Export SVG, removing all newly added titles."""
    output.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        ax.set_title('')
    if getattr(fig, '_suptitle', None) is not None:
        fig._suptitle.set_text('')
    destination = output / f'{filename}.svg'
    fig.savefig(destination, format='svg', bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)
    print(f'  {destination.name}')


def image_panel(ax, image_path):
    """Display an existing raster without an added title or axes."""
    with Image.open(image_path) as source:
        ax.imshow(source.convert('RGB'))
        width, height = source.size
    ax.set_axis_off()
    return width, height


def mark_actions_on_image(ax, width, height, selected=None):
    """Overlay action boundaries and labels in the source image's pixel space.

    This is an annotation, not a time-series reconstruction. Accurate markers
    require calibrating SOURCE_DATA_X_FRACTION to the original chart axes.
    """
    x_left, x_right = SOURCE_DATA_X_FRACTION
    y_top, y_bottom = SOURCE_DATA_Y_FRACTION
    if not (0 <= x_left < x_right <= 1 and 0 <= y_top < y_bottom <= 1):
        raise ValueError('Invalid source data axis fractions')
    x0, x1 = x_left * (width - 1), x_right * (width - 1)
    y0, y1 = y_top * (height - 1), y_bottom * (height - 1)
    t0, t1 = PLOT_TIME_RANGE

    def x_time(t):
        return x0 + (t - t0) / (t1 - t0) * (x1 - x0)

    # Subtle highlighted failure interval behind the vertical markers.
    if selected is not None:
        left, right = selected
        ax.add_patch(Rectangle(
            (x_time(left), y0), x_time(right) - x_time(left), y1 - y0,
            facecolor='#B14800', alpha=0.09, edgecolor='none', zorder=3,
        ))

    # Draw boundaries only once, including start/end of the labelled actions.
    boundaries = sorted(set(t for start, end, _ in ACTIONS for t in (start, end)))
    for t in boundaries:
        if not t0 <= t <= t1:
            continue
        x = x_time(t)
        ax.plot([x, x], [y0, y1], color=MARKER_COLOUR,
                linestyle=(0, (4, 4)), linewidth=MARKER_LINEWIDTH,
                alpha=MARKER_ALPHA, zorder=4)

    # Short labels identify intervals; no separate action band or legend.
    for index, (start, end, _) in enumerate(ACTIONS, start=1):
        middle = x_time((start + end) / 2)
        ax.text(middle, y0 + 0.045 * (y1 - y0), f'A{index}',
                ha='center', va='top', fontsize=ACTION_LABEL_SIZE,
                fontweight='bold', color=DARK, zorder=6,
                bbox={'boxstyle': 'round,pad=0.2',
                      'facecolor': 'white', 'edgecolor': 'none',
                      'alpha': 0.84})


def export_single_plot(demo, output, folder, filename, output_name,
                       mark_actions=True, selected=None):
    image_path = locate_plot(demo, folder, filename)
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, SINGLE_FIGURE_HEIGHT))
    width, height = image_panel(ax, image_path)
    if mark_actions:
        mark_actions_on_image(ax, width, height, selected=selected)
    fig.subplots_adjust(left=0.015, right=0.985, top=0.985, bottom=0.015)
    export_figure(fig, output, output_name)


def fig1(demo, output):
    """Optional demonstration screenshots; no standalone action timeline."""
    if not PAIRED_FRAMES:
        return
    frame = PAIRED_FRAMES[0]
    for key in ('human', 'robot'):
        path = Path(frame[key])
        if not path.is_absolute():
            path = demo / path
        if not path.is_file():
            raise FileNotFoundError(path)
        fig, ax = plt.subplots(figsize=(FIGURE_WIDTH, SINGLE_FIGURE_HEIGHT))
        image_panel(ax, path)
        export_figure(fig, output, f'fig01_{key}_frame')


def fig2(demo, output):
    for arm in ('left', 'right'):
        export_single_plot(demo, output, '01_human_robot_imitation',
                           f'{arm}_elbow_angle.png',
                           f'fig02_human_robot_elbow_{arm}')


def fig3(demo, output):
    for folder, name in (
        ('03_ocra_retargeting_accuracy', 'retargeting'),
        ('02_ocra_target_execution', 'execution'),
    ):
        export_single_plot(demo, output, folder,
                           f'{FOCUS_ARM}_elbow_angle.png',
                           f'fig03_{name}_{FOCUS_ARM}')


def collect_rmse(metrics, arm, stage):
    entry = metrics.get('limbs', {}).get(arm, {}).get(stage, {})
    if not isinstance(entry, dict):
        return None
    for key in ('elbow_angle_error_deg', 'elbow_error_deg'):
        item = entry.get(key)
        if isinstance(item, dict) and isinstance(item.get('rmse'), (int, float)):
            return float(item['rmse'])
    return None


def fig4(demo, output):
    metrics = read_pipeline_metrics(demo)
    stages = (
        ('03_ocra_retargeting_accuracy', 'retargeting'),
        ('01_human_robot_imitation', 'end_to_end'),
    )
    for stage, suffix in stages:
        fig, ax = plt.subplots(figsize=(9.5, 5.5))
        values = [collect_rmse(metrics, arm, stage) for arm in ('left', 'right')]
        if all(value is not None for value in values):
            bars = ax.bar(['Left arm', 'Right arm'], values,
                          color=[BLUE, ORANGE], edgecolor=DARK,
                          hatch=['///', 'xx'], width=0.55)
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, value,
                        f'{value:.2f}°', ha='center', va='bottom',
                        fontsize=ANNOTATION_SIZE)
            ax.set_ylim(0, max(values) * 1.25 if max(values) > 0 else 1)
        else:
            ax.text(0.5, 0.5, 'Metric not found in Demo pipeline_metrics.json',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_xticks([])
        ax.set_ylabel('Elbow-angle RMSE (degrees)')
        ax.grid(axis='y', alpha=0.2)
        fig.tight_layout()
        export_figure(fig, output, f'fig04_error_{suffix}')


def fig5(demo, output):
    for arm in ('left', 'right'):
        export_single_plot(demo, output, '05_velocity',
                           f'{arm}_elbow_velocity.png',
                           f'fig05_elbow_velocity_{arm}',
                           mark_actions=SHOW_ACTION_MARKERS_ON_VELOCITY)


def fig6(demo, output):
    for folder, name in (
        ('01_human_robot_imitation', 'human_robot'),
        ('02_ocra_target_execution', 'target_execution'),
    ):
        export_single_plot(demo, output, folder,
                           f'{FOCUS_ARM}_elbow_angle.png',
                           f'fig06_{name}_{FOCUS_ARM}',
                           selected=FAILURE_INTERVAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DEMO)
    parser.add_argument('--output', type=Path, default=OUT)
    args = parser.parse_args()
    dataset = args.dataset.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not dataset.is_dir():
        parser.error(f'Demo directory not found: {dataset}')
    print(f'Dataset: {dataset}\nOutput:  {output}\n')
    for function in (fig1, fig2, fig3, fig4, fig5, fig6):
        function(dataset, output)
    print('\nDone. SVG figures use in-plot A1–A6 markers, with no action timeline.')
    print('Source PNG pixels stay raster inside SVG; overlay lines/text are vectors.')


if __name__ == '__main__':
    main()
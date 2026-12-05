"""Accessible Matplotlib style for Baxter evaluation plots.

The evaluation pipeline still passes PNG paths; save_figure writes both PNG
(compatibility) and a fully vector SVG version of each Matplotlib plot.
"""
from __future__ import annotations

import os
from pathlib import Path
import matplotlib.pyplot as plt

STAGE_COLOURS = {
    'P0': '#6C3E98',
    'P1': '#9B235A',
    'P2': '#005A9C',
    'P3': '#B14800',
    'P4': '#222222',
}
STAGE_LINESTYLES = {'P0': '-', 'P1': ':', 'P2': '--', 'P3': '-.', 'P4': '-'}
STAGE_MARKERS = {'P0': 'o', 'P1': 'D', 'P2': 's', 'P3': '^', 'P4': None}
BAR_HATCHES = ('', '//', 'xx', '..', '++')


def apply_accessible_theme():
    """Configure font sizes and preserve SVG text as text."""
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 14,
        'axes.titlesize': 16,
        'axes.labelsize': 14,
        'axes.titleweight': 'semibold',
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'figure.titlesize': 18,
        'figure.labelsize': 14,
        'text.color': '#202020',
        'axes.labelcolor': '#202020',
        'xtick.color': '#202020',
        'ytick.color': '#202020',
        'axes.edgecolor': '#555555',
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'savefig.facecolor': 'white',
        'savefig.dpi': 220,
        'svg.fonttype': 'none',
        'pdf.fonttype': 42,
    })


def line_style(stage, point_count=0, markers=True):
    """Consistent stage line colours, dashes, and markers."""
    color = STAGE_COLOURS[stage]
    marker = STAGE_MARKERS[stage] if markers else None
    style = {
        'color': color,
        'linestyle': STAGE_LINESTYLES[stage],
        'linewidth': 2.05 if stage == 'P4' else 1.8,
        'zorder': 5 if stage == 'P4' else 3,
    }
    if marker is not None:
        style.update({
            'marker': marker,
            'markevery': max(1, int(point_count) // 16),
            'markersize': 3.7,
            'markerfacecolor': 'white',
            'markeredgecolor': color,
            'markeredgewidth': 1.0,
        })
    return style


def style_axes(ax, axis='both'):
    """Readable grayscale-friendly grid and spines."""
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, color='#D2D2D2', linewidth=0.65, alpha=0.85)
    for spine in ax.spines.values():
        spine.set_color('#555555')
        spine.set_linewidth(0.7)
    ax.tick_params(colors='#202020')


def bar_style(index):
    """Categorical colours with redundant hatch encoding."""
    colours = tuple(STAGE_COLOURS.values())
    return {
        'color': colours[index % len(colours)],
        'hatch': BAR_HATCHES[index % len(BAR_HATCHES)],
        'edgecolor': '#222222',
        'linewidth': 0.9,
        'zorder': 3,
    }


def save_figure(fig, path, dpi=220):
    """Save editable vector SVG and a compatibility PNG, without plot titles."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    for ax in fig.axes:
        ax.set_title('')
    if getattr(fig, '_suptitle', None) is not None:
        fig._suptitle.set_text('')

    fig.savefig(path.with_suffix('.svg'), format='svg', bbox_inches='tight')
    # Existing evaluation and Demo code locates PNGs, so retain this copy.
    fig.savefig(path.with_suffix('.png'), format='png', dpi=dpi, bbox_inches='tight')
    if os.environ.get('BAXTER_PLOT_PDF', '').strip().lower() in ('1', 'true', 'yes'):
        fig.savefig(path.with_suffix('.pdf'), format='pdf', bbox_inches='tight')


def contrast_on_white(hex_colour):
    """WCAG relative-luminance contrast ratio."""
    from matplotlib.colors import to_rgb

    def linear(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (linear(c) for c in to_rgb(hex_colour))
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return 1.05 / (luminance + 0.05)


apply_accessible_theme()
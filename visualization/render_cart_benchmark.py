"""Render the CART wide-perturbation benchmark comparison and confusion matrices."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


METHODS = (
    ('pca_kmeans', 'PCA + K-means', '#64818C'),
    ('pca_class_kmeans', 'PCA + class clusters', '#36906F'),
    ('diffusion_temporal', 'Diffusion · time domain', '#AA7952'),
    ('diffusion', 'Diffusion · spectral domain', '#8356A4'),
)
DOMAINS = ('recorded', 'single_finger_noise', 'multi_finger_noise')


def draw(source, output):
    result = json.loads(source.read_text())
    reports = result['metrics']
    methods = [entry for entry in METHODS if entry[0] in reports]
    ticks = [f'{kind.title()} {n}' if sep else kind.title()
             for kind, sep, n in (name.partition('_') for name in result['classes'])]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'text.color': '#23362F',
                         'axes.labelcolor': '#23362F', 'axes.titlecolor': '#23362F',
                         'xtick.color': '#344C43', 'ytick.color': '#344C43'})
    figure = plt.figure(figsize=(3.7 * len(methods) + .5, 7.4), layout='constrained', facecolor='#FCFDFB')
    grid = figure.add_gridspec(2, len(methods), height_ratios=[.75, 1.])
    comparison = figure.add_subplot(grid[0, :])
    comparison.set_facecolor('#F6F9F7')
    width = .72 / len(methods)
    for i, (method, label, color) in enumerate(methods):
        values = [reports[method][domain]['macro_f1'] for domain in DOMAINS]
        bars = comparison.bar(np.arange(3) + (i - (len(methods) - 1) / 2) * width,
                              values, width, label=label, color=color)
        comparison.bar_label(bars, labels=[f'{value:.1%}' for value in values], padding=4, fontsize=9)
    comparison.set_xticks(range(3), ['Recorded', 'Single-finger perturbation', 'Multi-finger perturbation'])
    comparison.set_ylabel('Macro F1')
    comparison.set_ylim(0, 1.15)
    comparison.set_yticks(np.linspace(0, 1, 6))
    comparison.yaxis.set_major_formatter(PercentFormatter(1))
    comparison.grid(axis='y', color='#DBE7E0', lw=.7)
    comparison.set_axisbelow(True)
    comparison.spines[['right', 'top', 'left']].set_visible(False)
    comparison.spines['bottom'].set_color('#A4B7AA')
    comparison.legend(loc='upper center', ncols=len(methods), frameon=False)
    comparison.set_title('Classification on held-out trajectory groups', loc='left', fontweight='bold', pad=8)

    heatmaps = []
    for i, (method, label, _) in enumerate(methods):
        panel = figure.add_subplot(grid[1, i])
        heatmaps.append(panel)
        counts = np.asarray(reports[method]['recorded']['confusion'])
        rates = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        heatmap = panel.imshow(rates, cmap='BuGn', vmin=0, vmax=1)
        for row, col in zip(*np.nonzero(counts), strict=True):
            panel.text(col, row, counts[row, col], ha='center', va='center',
                       color='white' if rates[row, col] > .68 else '#163C35', fontsize=8)
        panel.set_title(label, pad=9, fontweight='bold')
        panel.set_xticks(range(len(ticks)), ticks, rotation=48, ha='right')
        panel.set_yticks(range(len(ticks)), ticks if i == 0 else [])
        panel.set_xlabel('Predicted motion')
        if i == 0:
            panel.set_ylabel('Recorded motion')
        panel.tick_params(length=0)
        for spine in panel.spines.values():
            spine.set_color('#CBD9D0')
    colorbar = figure.colorbar(heatmap, ax=heatmaps, shrink=.8, pad=.02)
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(1))
    colorbar.set_label('Share of each recorded class')
    figure.suptitle('CART Wuji2 trajectory classification', fontsize=17, fontweight='bold')
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200)
    plt.close(figure)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('metrics', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    draw(args.metrics, args.output)

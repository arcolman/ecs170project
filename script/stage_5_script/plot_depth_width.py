"""Make the Stage 5 depth and width comparison plots from the saved run logs."""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from local_code.stage_5_code.Result_Report import SERIES_STYLES
from script.stage_5_script.script_gcn import DATASET_TITLES

DEPTH = {1: 'gcn_1_layer', 2: 'gcn', 3: 'gcn_3_layers',
         4: 'gcn_4_layers', 8: 'gcn_8_layers'}
WIDTH = {8: 'gcn_hidden_8', 16: 'gcn', 32: 'gcn_hidden_32',
         64: 'gcn_hidden_64', 128: 'gcn_hidden_128'}


def plot_sweep(logs, sweep, label, baseline, destination):
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.4), sharey=True, layout='constrained')
    for ax, field, title in zip(axes, ('validation', 'test'), ('Validation', 'Test')):
        for (dataset, runs), (color, marker) in zip(logs.items(), SERIES_STYLES):
            rows = [runs[name] for name in sweep.values()]
            values = [r['config']['val_accuracy'] if field == 'validation'
                      else r['scores']['accuracy'] for r in rows]
            ax.plot(range(len(sweep)), values, marker=marker, color=color,
                    label=DATASET_TITLES[dataset])
        ax.axvline(list(sweep).index(baseline), color='0.5', linestyle=':', label='Baseline')
        ax.set_xticks(range(len(sweep)), list(sweep))
        ax.set(title=title, xlabel=label)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis='y', alpha=.25)
    axes[0].set_ylabel('Accuracy')
    axes[1].legend(frameon=False, loc='best', fontsize=8)
    fig.savefig(destination, dpi=220)
    plt.close(fig)


def main():
    folder = Path(__file__).resolve().parents[2] / 'result/stage_5_result'
    logs = {}
    for dataset in DATASET_TITLES:
        entries = (json.loads(line) for line in (folder / dataset / 'results_log.jsonl')
                   .read_text().splitlines() if line.strip())
        logs[dataset] = {row['name']: row for row in entries
                         if row['config'].get('split_seed') == 42 and row['config'].get('seed') == 1}
    plot_sweep(logs, DEPTH, 'GCN layers', 2, folder / 'gcn_depth.png')
    plot_sweep(logs, WIDTH, 'Hidden units', 16, folder / 'gcn_width.png')


if __name__ == '__main__':
    main()

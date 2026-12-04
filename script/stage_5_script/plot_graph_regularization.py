"""Run from project root: python -m script.stage_5_script.plot_graph_regularization

Person 3's Stage 5 ablation figures, read from the saved run logs and histories (run script_gcn first):
  result/stage_5_result/<dataset>/<dataset>_graph_reg_comparison.png   test scores of every graph / regularization run
                                                                     against the baseline (Result_Report.plot_comparison)
  result/stage_5_result/gcn_graph_reg_accuracy.png                    validation and test accuracy per run, all datasets
  result/stage_5_result/gcn_regularization_curves.png                 training and validation loss per epoch on each
                                                                     dataset, baseline vs no dropout vs no weight decay
and prints a table of validation / test accuracy for the report.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from local_code.stage_5_code.Result_Report import SERIES_STYLES, plot_comparison
from script.stage_5_script.script_gcn import DATASET_TITLES

GRAPH_RUNS = ('no_graph', 'row_norm', 'no_self_loops', 'raw_features')
REG_RUNS = ('no_dropout', 'dropout_0.8', 'no_weight_decay', 'weight_decay_5e-3')
RUNS = ('gcn',) + GRAPH_RUNS + REG_RUNS
CURVE_RUNS = ('gcn', 'no_dropout', 'no_weight_decay')


def load_logs(folder):
    '''{dataset: {run: latest log entry}} for the shared split seed 42 and model seed 1.'''
    logs = {}
    for dataset in DATASET_TITLES:
        lines = (folder / dataset / 'results_log.jsonl').read_text().splitlines()
        entries = (json.loads(line) for line in lines if line.strip())
        logs[dataset] = {e['name']: e for e in entries
                         if e['config'].get('split_seed') == 42 and e['config'].get('seed') == 1}
        missing = [r for r in RUNS if r not in logs[dataset]]
        if missing:
            raise SystemExit(f'{dataset}: run these first with script_gcn: {", ".join(missing)}')
    return logs


def plot_accuracy(logs, destination):
    '''Validation and test accuracy of every run, one line per dataset, baseline marked.'''
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True, layout='constrained')
    for ax, field, title in zip(axes, ('val', 'test'), ('Validation', 'Test')):
        for (dataset, runs), (color, marker) in zip(logs.items(), SERIES_STYLES):
            values = [runs[r]['config']['val_accuracy'] if field == 'val' else runs[r]['scores']['accuracy']
                      for r in RUNS]
            ax.plot(range(len(RUNS)), values, marker=marker, color=color, linestyle='none', markersize=7,
                    markeredgecolor='white', label=DATASET_TITLES[dataset], zorder=3)
            ax.axhline(values[0], color=color, linewidth=0.8, linestyle=':', zorder=1)
        ax.axvline(len(GRAPH_RUNS) + 0.5, color='0.6', linewidth=0.8)
        ax.set_xticks(range(len(RUNS)), RUNS, rotation=45, ha='right', fontsize=8)
        ax.set_title(title)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis='y', alpha=.25)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel('Accuracy (dotted: baseline)')
    axes[1].legend(frameon=False, fontsize=8, loc='lower left')
    fig.savefig(destination, dpi=220)
    plt.close(fig)
    print(f'saved {destination}')


def plot_regularization_curves(folder, destination):
    '''Training (solid) and validation (dashed) loss per epoch, one column per dataset.'''
    fig, axes = plt.subplots(1, len(DATASET_TITLES), figsize=(10.5, 3.3), layout='constrained')
    for ax, (dataset, title) in zip(axes, DATASET_TITLES.items()):
        for run, (color, marker) in zip(CURVE_RUNS, SERIES_STYLES):
            history = json.loads((folder / dataset / f'{run}_history.json').read_text())
            every = max(1, len(history['epoch']) // 8)
            ax.plot(history['epoch'], history['train_loss'], color=color, linewidth=1.6, marker=marker,
                    markersize=4, markevery=every, label=f'{run} (train)')
            ax.plot(history['epoch'], history['val_loss'], color=color, linewidth=1.6, linestyle='--',
                    label=f'{run} (val)')
        ax.set(title=title, xlabel='Epoch')
        ax.grid(alpha=.25)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel('Cross-entropy loss')
    axes[-1].legend(frameon=False, fontsize=7)
    fig.savefig(destination, dpi=220)
    plt.close(fig)
    print(f'saved {destination}')


def main():
    folder = Path(__file__).resolve().parents[2] / 'result' / 'stage_5_result'
    logs = load_logs(folder)
    for dataset, runs in logs.items():
        plot_comparison({r: runs[r]['scores'] for r in RUNS},
                        folder / dataset / f'{dataset}_graph_reg_comparison.png')
    plot_accuracy(logs, folder / 'gcn_graph_reg_accuracy.png')
    plot_regularization_curves(folder, folder / 'gcn_regularization_curves.png')

    print(f'\n{"run":<20}' + ''.join(f'{DATASET_TITLES[d] + " val / test":>26}' for d in logs))
    for r in RUNS:
        cells = []
        for runs in logs.values():
            e = runs[r]
            cells.append(f'{100 * e["config"]["val_accuracy"]:6.2f} / {100 * e["scores"]["accuracy"]:6.2f}'
                         f' ({100 * (e["scores"]["accuracy"] - runs["gcn"]["scores"]["accuracy"]):+5.1f})')
        print(f'{r:<20}' + ''.join(f'{c:>26}' for c in cells))


if __name__ == '__main__':
    main()

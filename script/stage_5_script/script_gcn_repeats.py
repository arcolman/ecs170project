"""Run from project root: python -m script.stage_5_script.script_gcn_repeats

Repeats the baseline and the final configuration over 10 random splits (split seeds 42-51, model seed 1) on all three
datasets, and reports the mean and sample standard deviation of the test accuracy and F1.
Writes to result/stage_5_result/:
  repeats_all_runs.csv     one row per dataset, run and split seed
  repeats_summary.csv      mean and std per dataset and run
  gcn_repeats.png          test accuracy, mean +- std
"""
from pathlib import Path
import csv
import numpy as np
from local_code.stage_5_code.Result_Report import SERIES_STYLES, plt
from script.stage_5_script.script_gcn import DATASETS, DATASET_TITLES, RUNS, run_gcn

SPLIT_SEEDS = range(42, 52)
COMPARED = ('gcn', 'final')
LABELS = {'gcn': 'Baseline (16 hidden units)', 'final': 'Final (128 hidden units)'}
METRICS = ('accuracy', 'f1_weighted', 'f1_macro')


def main():
    out = Path(__file__).resolve().parents[2] / 'result' / 'stage_5_result'
    rows, summary = [], {}
    for dataset in DATASETS:
        for run in COMPARED:
            values = []
            for split_seed in SPLIT_SEEDS:
                outcome = run_gcn(dataset, run, RUNS[run], split_seed=split_seed, save=False, verbose=False)
                values.append([outcome['scores'][m] for m in METRICS] + [outcome['val_accuracy']])
                rows.append([dataset, run, split_seed, *(f'{v:.4f}' for v in values[-1])])
            values = np.array(values)
            summary[dataset, run] = values.mean(axis=0), values.std(axis=0, ddof=1)

    columns = [*METRICS, 'val_accuracy']
    with open(out / 'repeats_all_runs.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['dataset', 'run', 'split_seed', *columns])
        writer.writerows(rows)
    with open(out / 'repeats_summary.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['dataset', 'run', *(f'{c}_{s}' for c in columns for s in ('mean', 'std'))])
        for (dataset, run), (mean, std) in summary.items():
            writer.writerow([dataset, run, *(f'{v:.4f}' for pair in zip(mean, std) for v in pair)])

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = np.arange(len(DATASETS))
    for i, (run, (color, marker)) in enumerate(zip(COMPARED, SERIES_STYLES)):
        ax.errorbar(x + (i - 0.5) * 0.18, [summary[d, run][0][0] for d in DATASETS],
                    yerr=[summary[d, run][1][0] for d in DATASETS], color=color, marker=marker, markersize=7,
                    linestyle='none', capsize=4, label=LABELS[run])
    ax.set_xticks(x, [DATASET_TITLES[d] for d in DATASETS])
    ax.set_ylabel('Test accuracy')
    ax.set_title(f'Mean ± std over {len(SPLIT_SEEDS)} random splits', fontsize=10, loc='left')
    ax.grid(axis='y', color='#e4e3df', linewidth=0.8)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out / 'gcn_repeats.png', dpi=200)

    for (dataset, run), (mean, std) in summary.items():
        print(f'{dataset:>9} {run:>6}: ' + ', '.join(f'{m} {a:.4f} +- {s:.4f}' for m, a, s in zip(columns, mean, std)))


if __name__ == '__main__':
    main()

'''
Results log, comparison table, and comparison plot for the report

results is a dict {config_name: scores}, where scores is the dict returned by Evaluate_Metrics.evaluate()
'''

from pathlib import Path
import csv
import json
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRIC_LABELS = {
    'accuracy': 'Accuracy',
    'precision_weighted': 'Precision (weighted)', 'recall_weighted': 'Recall (weighted)', 'f1_weighted': 'F1 (weighted)',
    'precision_macro': 'Precision (macro)', 'recall_macro': 'Recall (macro)', 'f1_macro': 'F1 (macro)',
    'precision_micro': 'Precision (micro)', 'recall_micro': 'Recall (micro)', 'f1_micro': 'F1 (micro)',
}
# micro P/R/F1 equal accuracy for single-label multiclass, so they are left out of the default report view
REPORT_METRICS = ('accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted', 'f1_macro')
PLOT_METRICS = ('accuracy', 'f1_weighted', 'f1_macro')
# colorblind-checked categorical colors, paired with distinct marker shapes so color is never the only cue
SERIES_STYLES = (('#2a78d6', 'o'), ('#eb6834', 's'), ('#1baf7a', 'D'), ('#eda100', '^'))


def log_result(log_path, config_name, scores, config=None):
    '''Append one run to a JSON-lines log, so every tuning configuration and its scores is kept.'''
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    entry = {'name': config_name, 'config': config or {}, 'scores': {k: float(v) for k, v in scores.items()}}
    with open(log_path, 'a') as f:
        f.write(json.dumps(entry) + '\n')


def load_results(log_path):
    '''Read a log written by log_result into {config_name: scores}. A re-run config keeps its latest scores.'''
    results = {}
    with open(log_path) as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                results[entry['name']] = entry['scores']
    return results


def save_results_table(results, csv_path, metrics=REPORT_METRICS, sort_by='accuracy'):
    '''Write the comparison table as CSV and as a LaTeX tabular (same path, .tex), best config first.'''
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(results, key=lambda n: results[n][sort_by], reverse=True)

    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['config'] + list(metrics))
        for name in names:
            writer.writerow([name] + [f'{results[name][m]:.4f}' for m in metrics])

    # bold the best score in each column
    best = {m: max(results[n][m] for n in names) for m in metrics}
    lines = ['\\begin{tabular}{l' + 'c' * len(metrics) + '}', '\\hline',
             'Configuration & ' + ' & '.join(METRIC_LABELS[m] for m in metrics) + ' \\\\', '\\hline']
    for name in names:
        cells = []
        for m in metrics:
            cell = f'{results[name][m]:.4f}'
            cells.append(f'\\textbf{{{cell}}}' if results[name][m] == best[m] else cell)
        lines.append(name.replace('_', '\\_') + ' & ' + ' & '.join(cells) + ' \\\\')
    lines += ['\\hline', '\\end{tabular}']
    csv_path.with_suffix('.tex').write_text('\n'.join(lines) + '\n')
    print(f'saved results table to {csv_path} and {csv_path.with_suffix(".tex")}')


def plot_comparison(results, fig_path, metrics=PLOT_METRICS, sort_by='accuracy'):
    '''Dot plot of each config's scores, best config on top. Dots (not bars) so the x-axis can zoom
    into the narrow range where MNIST-style scores differ, without bars misrepresenting magnitude.'''
    assert len(metrics) <= len(SERIES_STYLES), f'plot at most {len(SERIES_STYLES)} metrics; put the rest in the table'
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    names = sorted(results, key=lambda n: results[n][sort_by])
    y = range(len(names))

    fig, ax = plt.subplots(figsize=(6.5, 0.35 * len(names) + 1.4))
    # offset each metric vertically so near-identical scores (common here) do not hide each other
    offsets = [(i - (len(metrics) - 1) / 2) * 0.22 for i in range(len(metrics))]
    for m, (color, marker), dy in zip(metrics, SERIES_STYLES, offsets):
        ax.scatter([results[n][m] for n in names], [i - dy for i in y], color=color, marker=marker, s=45,
                   edgecolors='white', linewidths=1, zorder=3, label=METRIC_LABELS[m])

    values = [results[n][m] for n in names for m in metrics]
    pad = max((max(values) - min(values)) * 0.1, 0.005)
    ax.set_xlim(min(values) - pad, min(max(values) + pad, 1.0 + pad / 2))
    ax.set_yticks(list(y), names)
    ax.set_xlabel('Score on test set')
    ax.grid(axis='x', color='#e4e3df', linewidth=0.8, zorder=0)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=len(metrics), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f'saved comparison plot to {fig_path}')


def save_history(history, json_path):
    '''Save a per-epoch training history (Method_GCN.history), so curves can be re-plotted without retraining.'''
    json_path = Path(json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(history))


def plot_learning_curves(histories, fig_path, key='train_loss', ylabel='Training loss', log_y=False, title=None):
    '''Line plot of a per-epoch history value against the training epoch.

    histories is {label: history}, where history is Method_GCN.history. Up to four curves per plot, each with its
    own color and marker shape so curves stay distinguishable in grayscale and for color-blind readers.'''
    assert len(histories) <= len(SERIES_STYLES), f'plot at most {len(SERIES_STYLES)} curves; split them into groups'
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for (label, history), (color, marker) in zip(histories.items(), SERIES_STYLES):
        epochs = history['epoch']
        # a marker every few epochs is enough to tell curves apart without cluttering the line
        ax.plot(epochs, history[key], color=color, linewidth=2, marker=marker, markersize=6,
                markevery=max(1, len(epochs) // 8), markeredgecolor='white', label=label, zorder=3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(ylabel)
    if log_y:
        ax.set_yscale('log')
    if title:
        ax.set_title(title, fontsize=10, loc='left')
    ax.grid(color='#e4e3df', linewidth=0.8, zorder=0)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    if len(histories) > 1:
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f'saved learning curve plot to {fig_path}')


def plot_train_val_curves(history, fig_path, title=None):
    '''Two panels, loss and accuracy per epoch, training vs validation, for one run (Method_GCN.history).
    Training values are averaged over the epoch while the weights change; validation is scored at the end of each epoch.'''
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = history['epoch']
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.0))
    for ax, key, ylabel in zip(axes, ('loss', 'accuracy'), ('Cross-entropy loss', 'Accuracy')):
        for split, label, (color, marker) in (('train', 'Training', SERIES_STYLES[0]), ('val', 'Validation', SERIES_STYLES[1])):
            values = history.get(f'{split}_{key}')
            if values:
                ax.plot(epochs, values, color=color, linewidth=2, marker=marker, markersize=5,
                        markevery=max(1, len(epochs) // 8), markeredgecolor='white', label=label, zorder=3)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.grid(color='#e4e3df', linewidth=0.8, zorder=0)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10, x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f'saved learning curve plot to {fig_path}')


def plot_confusion_matrix(true_y, pred_y, fig_path, class_names, title=None):
    '''Confusion matrix on the test set: rows = true class, columns = predicted class, each cell shows the count and
    the share of its row (so the diagonal reads as per-class recall).'''
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    to_np = lambda y: np.asarray(y.detach().cpu().numpy() if hasattr(y, 'detach') else y)
    matrix = confusion_matrix(to_np(true_y), to_np(pred_y), labels=range(len(class_names)))
    shares = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)

    # up to 7 classes with long names here (cora), so the figure grows with the class count and the x labels are slanted
    k = len(class_names)
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * k + 0.07 * max(map(len, class_names)), 0.9 + 0.55 * k))
    ax.imshow(shares, cmap='Blues', vmin=0, vmax=1)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f'{matrix[i, j]:,}\n{shares[i, j]:.0%}', ha='center', va='center', fontsize=8 if k > 4 else 9,
                    color='white' if shares[i, j] > 0.6 else '#1a1a1a')
    ax.set_xticks(range(k), class_names, rotation=35 if k > 3 else 0, ha='right' if k > 3 else 'center', fontsize=8)
    ax.set_yticks(range(k), class_names, fontsize=8)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    if title:
        ax.set_title(title, fontsize=10, loc='left')
    fig.tight_layout()
    fig.savefig(fig_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'saved confusion matrix to {fig_path}')
    return matrix

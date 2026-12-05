"""Run from project root: python -m script.stage_5_script.script_gcn [run_name] [dataset ...]

  python -m script.stage_5_script.script_gcn                        baseline GCN on cora, citeseer and pubmed
  python -m script.stage_5_script.script_gcn gcn_3_layers cora      one run from RUNS, on one dataset

Trains a GCN on each dataset's sampled training nodes (20 per class) and evaluates it once on its sampled test nodes,
following the template pipeline
(Dataset_Loader_Node_Classification -> Method_GCN -> Result_Saver -> Evaluate_Metrics via Setting_Predefined_Split).
The split comes from split_seed 42 for every run, so all runs on a dataset share the same train / validation / test nodes.

Runs are defined in RUNS below: method settings, plus loader settings under 'loader'. Change one setting at a time from
the baseline, give the run a name that says what changed, and add it to your own block (no merge conflicts that way).
Writes to result/stage_5_result/<dataset>/:
  <run>_prediction_result_None      pickled test predictions (template Result_Saver format)
  <run>_history.json                per-epoch training / validation loss and accuracy
  <dataset>_<run>_curves.png        learning curves (report Section 3.5)
  <dataset>_<run>_confusion.png     test confusion matrix
and logs the scores to results_log.jsonl / results_table.csv (one row per run). Once a run has been done on all three
datasets it also saves result/stage_5_result/<run>_train_loss_all_datasets.png (one convergence plot for the report) and
refreshes result/stage_5_result/results_all_datasets.csv (every run on every dataset, with its validation accuracy).
"""
from pathlib import Path
import csv
import json
import sys
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader_Node_Classification
from local_code.stage_5_code.Method_GCN import Method_GCN
from local_code.stage_5_code.Result_Saver import Result_Saver
from local_code.stage_5_code.Setting_Predefined_Split import Setting_Predefined_Split
from local_code.stage_5_code.Evaluate_Metrics import Evaluate_Metrics
from local_code.stage_5_code.Result_Report import (log_result, load_results, save_results_table, save_history,
                                                   plot_train_val_curves, plot_confusion_matrix, plot_learning_curves,
                                                   REPORT_METRICS)

DATASETS = ('cora', 'citeseer', 'pubmed')
DATASET_TITLES = {'cora': 'Cora', 'citeseer': 'Citeseer', 'pubmed': 'Pubmed'}

# shared baseline settings (Method_GCN and loader defaults, written out so the report can quote them), the GCN paper's
# (Kipf & Welling 2017) setup, the same for all three datasets:
# 2 GCN layers (input -> 16 -> classes), ReLU, dropout 0.5 on each layer's input, Glorot-initialized weights,
# Adam lr 0.01, weight decay 5e-4, 200 full-batch epochs, last epoch's weights kept,
# row-normalized features, symmetric normalized adjacency with self-loops D^-1/2 (A + I) D^-1/2
RUNS = {
    'gcn': {},

    # ---- Person 2: depth and width (one change at a time from 'gcn') ----
    'gcn_1_layer': {'hidden_dims': ()},
    'gcn_3_layers': {'hidden_dims': (16, 16)},
    'gcn_4_layers': {'hidden_dims': (16, 16, 16)},
    'gcn_8_layers': {'hidden_dims': (16,) * 7},
    'gcn_hidden_8': {'hidden_dims': (8,)},
    'gcn_hidden_32': {'hidden_dims': (32,)},
    'gcn_hidden_64': {'hidden_dims': (64,)},
    'gcn_hidden_128': {'hidden_dims': (128,)},

    # ---- Person 3: graph and regularization (one change at a time from 'gcn') ----
    # graph: what the links and the preprocessing contribute
    'no_graph': {'loader': {'adj_norm': 'identity'}},          # links removed: the same network becomes an MLP
    'row_norm': {'loader': {'adj_norm': 'row'}},               # D^-1 (A + I): plain mean over the neighbourhood
    'no_self_loops': {'loader': {'self_loops': False}},        # D^-1/2 A D^-1/2: a node's own features left out
    'raw_features': {'loader': {'normalize_features': False}}, # features not row-normalized
    # regularization: what dropout and weight decay contribute
    'no_dropout': {'dropout': 0.0},
    'dropout_0.8': {'dropout': 0.8},
    'no_weight_decay': {'weight_decay': 0.0},
    'weight_decay_5e-3': {'weight_decay': 5e-3},

    # ---- Person 4: final configuration (chosen on validation accuracy) ----
    # width 128 is the only Person 2 / 3 run that beats 'gcn' on validation accuracy on all three datasets
    'final': {'hidden_dims': (128,)},
}
SPLIT_SEED = 42
SEED = 1


def run_gcn(dataset_name, run_name, settings, split_seed=SPLIT_SEED, seed=SEED, save=True, verbose=True):
    '''Train and test one GCN run on one dataset. Returns the test scores, the final validation accuracy and the history.
    save=False skips every file (e.g. for repeats over many split seeds).'''
    root = Path(__file__).resolve().parents[2]
    result_folder = root / 'result' / 'stage_5_result' / dataset_name
    settings = dict(settings)
    loader_settings = settings.pop('loader', {})

    #---- objection initialization setction ---------------
    data_obj = Dataset_Loader_Node_Classification(dataset_name, 'citation graph node classification',
                                                  split_seed=split_seed, **loader_settings)
    data_obj.dataset_source_folder_path = root / 'data' / 'stage_5_data' / dataset_name

    # the feature and class counts are only known after loading, so load here and hand the data to the setting
    # (the setting's load() call then returns the same data without reading the files again)
    loaded = data_obj.load()
    data_obj.load = lambda: loaded
    method_obj = Method_GCN(run_name, '', input_dim=loaded['graph']['X'].shape[1], output_dim=len(loaded['classes']),
                            seed=seed, **settings)

    result_obj = Result_Saver('saver', '')
    result_obj.result_destination_folder_path = str(result_folder) + f'/{run_name}_'
    result_obj.result_destination_file_name = 'prediction_result'
    if save:
        result_folder.mkdir(parents=True, exist_ok=True)
    else:
        result_obj.save = lambda: None

    setting_obj = Setting_Predefined_Split('sampled train/test nodes', '')
    evaluate_obj = Evaluate_Metrics('multiclass metrics', '')
    #------------------------------------------------------

    #---- running section ---------------------------------
    if verbose:
        print('************ Start ************')
        print(method_obj)
    setting_obj.prepare(data_obj, method_obj, result_obj, evaluate_obj)
    setting_obj.print_setup_summary()
    scores, _ = setting_obj.load_run_save_evaluate()
    print(f'************ {dataset_name} {run_name}: Overall Performance ************')
    for metric, value in scores.items():
        print(f'{metric:>20}: {value:.4f}')
    print(f'training time: {method_obj.method_training_time:.1f}s, final training accuracy: {method_obj.final_train_accuracy:.4f}, '
          f'final validation accuracy: {method_obj.final_val_accuracy:.4f}')

    outcome = {'scores': scores, 'val_accuracy': method_obj.final_val_accuracy, 'history': method_obj.history,
               'training_time_s': method_obj.method_training_time, 'best_epoch': getattr(method_obj, 'best_epoch', None)}
    if not save:
        return outcome

    title = f'{DATASET_TITLES.get(dataset_name, dataset_name)} {run_name}'
    save_history(method_obj.history, result_folder / f'{run_name}_history.json')
    plot_train_val_curves(method_obj.history, result_folder / f'{dataset_name}_{run_name}_curves.png',
                          title=f'{title}: loss and accuracy per epoch')
    plot_confusion_matrix(result_obj.data['true_y'], result_obj.data['pred_y'],
                          result_folder / f'{dataset_name}_{run_name}_confusion.png',
                          class_names=loaded['classes'], title=f'{title}, test set')
    config = {**settings, **({'loader': loader_settings} if loader_settings else {}), 'split_seed': split_seed,
              'seed': seed, 'val_accuracy': round(method_obj.final_val_accuracy, 4), 'best_epoch': outcome['best_epoch'],
              'training_time_s': round(method_obj.method_training_time, 2)}
    log_path = result_folder / 'results_log.jsonl'
    log_result(log_path, run_name, scores, config)
    save_results_table(load_results(log_path), result_folder / 'results_table.csv')
    print('************ Finish ************')
    return outcome


def save_all_datasets_summary(root):
    '''One table of every run on every dataset (latest entry per run), with the validation accuracy used to choose
    settings next to the test scores.'''
    rows = []
    for dataset_name in DATASETS:
        log_path = root / 'result' / 'stage_5_result' / dataset_name / 'results_log.jsonl'
        if not log_path.exists():
            continue
        latest = {}
        for line in log_path.read_text().splitlines():
            if line.strip():
                entry = json.loads(line)
                latest[entry['name']] = entry
        for name, entry in latest.items():
            rows.append([dataset_name, name, f'{entry["config"].get("val_accuracy", float("nan")):.4f}',
                         *(f'{entry["scores"][m]:.4f}' for m in REPORT_METRICS)])
    out = root / 'result' / 'stage_5_result' / 'results_all_datasets.csv'
    with open(out, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['dataset', 'run', 'val_accuracy', *REPORT_METRICS])
        writer.writerows(rows)
    print(f'saved {len(rows)} runs to {out}')


def main():
    run_name = sys.argv[1] if len(sys.argv) > 1 else 'gcn'
    datasets = sys.argv[2:] or list(DATASETS)
    if run_name not in RUNS:
        raise SystemExit(f'unknown run {run_name}; add it to RUNS in {__file__}')
    root = Path(__file__).resolve().parents[2]
    for dataset_name in datasets:
        run_gcn(dataset_name, run_name, RUNS[run_name])

    histories = {}
    for dataset_name in DATASETS:
        path = root / 'result' / 'stage_5_result' / dataset_name / f'{run_name}_history.json'
        if path.exists():
            histories[DATASET_TITLES[dataset_name]] = json.loads(path.read_text())
    if len(histories) == len(DATASETS):
        plot_learning_curves(histories, root / 'result' / 'stage_5_result' / f'{run_name}_train_loss_all_datasets.png',
                             key='train_loss', ylabel='Training cross-entropy loss',
                             title=f'{run_name}: training loss per epoch (20 labelled nodes per class)')
    save_all_datasets_summary(root)


if __name__ == '__main__':
    main()

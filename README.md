# ECS 170 Course Project (Fall 2026)

Team course project for ECS 170 (Artificial Intelligence) at UC Davis. Each stage builds a classic AI model in PyTorch on top of the instructor's code template, evaluates it on the provided train/test split, and writes up the results in a report of 5 pages or less.

| Stage | Task | Status |
|---|---|---|
| 1 | Group formation and environment setup | Done |
| 2 | Handwritten digit classification with a multi-layer perceptron (MLP) | Done |
| 3 | Image classification with convolutional neural networks (CNN) on MNIST, ORL faces and CIFAR-10 | In progress |
| 4 | Text classification and generation with recurrent neural networks (RNN) | In progress |
| 5 | Node classification with graph convolutional networks (GCN) on Cora, Citeseer and Pubmed | In progress |

## Setup

Python 3.10 or newer. From the project root:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Every script runs as a module from the project root, e.g. `.venv/bin/python -m script.stage_3_script.check_data`. On Windows, use `.venv\Scripts\python` instead of `.venv/bin/python`.

The datasets are too large for GitHub and are git-ignored. Get them from the course page (or the group drive) and place them as described for each stage below.

## Repository layout

```
local_code/
  base_class/         template base classes: dataset, method, result, setting, evaluate
  stage_<n>_code/     concrete classes for stage n (loaders, models, metrics, report helpers)
script/
  stage_<n>_script/   runnable scripts and tests for stage n
data/
  stage_<n>_data/     instructor datasets (git-ignored)
result/
  stage_<n>_result/   saved predictions, metrics tables and plots used in the reports
```

Every experiment follows the template pipeline:
`Dataset_Loader` → `Method_*` → `Result_Saver` → `Evaluate_Metrics`, wired together by `Setting_Predefined_Split`, which trains on the given training set and tests once on the given test set, without re-splitting. `Evaluate_Metrics` reports accuracy plus weighted, macro and micro precision, recall and F1, since the tasks are multiclass.

## Stage 2: MLP

Put the instructor's `train.csv` and `test.csv` in `data/stage_2_data/`, then:

```bash
.venv/bin/python -m script.stage_2_script.check_data            # verify the data loads correctly
.venv/bin/python -m script.stage_2_script.script_mlp            # final model: scores, learning curve, saved predictions
.venv/bin/python -m script.stage_2_script.script_mlp_ablation   # every ablation config x 3 seeds (~20 min on CPU)
.venv/bin/python -m script.stage_2_script.script_mlp_select     # pick the final config on a validation split
.venv/bin/python -m script.stage_2_script.script_decision_tree  # non-neural reference point
.venv/bin/python -m script.stage_2_script.plot_architecture     # architecture diagram for the report
```

- `Method_MLP` takes every setting as a keyword (`hidden_dims`, `activation`, `dropout`, `optimizer_name`, `learning_rate`, `batch_size`, `max_epoch`, `loss_name`, `init_name`, ...). The configs live in `script/stage_2_script/mlp_configs.py`: `BASELINE`, the one-change-at-a-time `ABLATIONS`, and `FINAL`.
- The ablation script resumes where it stopped if interrupted. `--fresh` starts over, and group names (e.g. `depth optimizer`) run only those groups.
- **Result:** the final MLP (784 → 512 → 256 → 128 → 10, dropout 0.2, label smoothing 0.1) reaches **98.62%** test accuracy, compared with 87.50% for the decision tree. The full table is in `result/stage_2_result/results_table.csv`, and draft report text is in `result/stage_2_result/report_sections_draft.md`.

## Stage 3: CNN

Unzip the instructor's `stage_3_data.zip` so that the `MNIST`, `ORL` and `CIFAR` files sit directly in `data/stage_3_data/`, then:

```bash
.venv/bin/python -m script.stage_3_script.check_data        # shapes, label ranges and a sample image per dataset
.venv/bin/python -m script.stage_3_script.script_cnn_mnist  # train and test the MNIST CNN
.venv/bin/python -m script.stage_3_script.script_cnn_mnist_ablation  # three MNIST ablations, resume completed runs
.venv/bin/python -m script.stage_3_script.test_cnn          # quick check on synthetic data (no datasets needed)
```

| Dataset | Images | Train / test | Classes | Loader |
|---|---|---|---|---|
| MNIST | 1 × 28 × 28 grayscale digits | 60,000 / 10,000 | 10 | `Dataset_Loader_MNIST` |
| ORL | 1 × 112 × 92 grayscale faces | 360 / 40 | 40 | `Dataset_Loader_ORL` |
| CIFAR-10 | 3 × 32 × 32 color objects | 50,000 / 10,000 | 10 | `Dataset_Loader_CIFAR` |

- The loaders return `(N, C, H, W)` float32 pixels scaled to [0, 1] and int64 labels starting at 0. ORL is stored as three identical RGB channels, so its loader keeps one channel and shifts its labels from 1–40 to 0–39.
- `Method_CNN_MNIST` takes its architecture as settings: `conv_channels`, `kernel_size`, `padding`, `stride`, `pool` (`'max'` or `'avg'`), `batch_norm`, `fc_dims`, `dropout`, plus the same training options as the MLP. It uses an NVIDIA GPU (CUDA) or an Apple GPU (MPS) when one is available.
- **Config experiments:** in `script_cnn_mnist.py`, set `run_name` and `settings` (e.g. `settings = {'kernel_size': 3}`) and run the script again. Each run is added to `result/stage_3_result/mnist/results_table.csv`, along with its own learning curve.
- **MNIST ablations:** `script_cnn_mnist_ablation` runs 3x3 kernels, one convolution block, and average pooling, each changing one baseline setting. It uses seed 1, CPU with four threads, and 10 epochs. Run the baseline script first. Each experiment saves its own predictions, weights, history, summary and curve; the script also generates combined loss curves and a metric comparison. An existing `<run>_summary.json` marks a completed run. These test-set comparisons describe ablations; they do not perform validation-based model selection.
- **ORL / CIFAR models:** copy `Method_CNN_MNIST.py` and the MNIST script, then change `in_channels`, `input_size` and `output_dim`. Save their results to `result/stage_3_result/orl/` and `result/stage_3_result/cifar/`.
- **Baseline result:** 2 conv blocks (16 and 32 filters, 5 × 5 kernels, ReLU, max-pool) and one fully connected layer reach **98.94%** test accuracy on MNIST (weighted F1 0.9894) after 10 epochs, taking 33 s on an Apple M-chip.
- **Aron's MNIST reproduction and ablations:** the Windows CPU baseline reaches **98.91%** accuracy; 3x3 kernels reach **98.88%**, one conv block **98.50%**, and average pooling **98.86%**. All use seed 1 and 10 epochs. The current MNIST table, baseline history and plots use this CPU reproduction; the JSON-lines log also retains the earlier Apple run. Draft report text is in `result/stage_3_result/mnist/MNIST_report_text.md`.

## Stage 4: RNN

Unzip the instructor's `stage_4_data` so that `text_classification/` (with `train/` and `test/`) and `text_generation/` sit directly in `data/stage_4_data/`, then:

```bash
.venv/bin/python -m script.stage_4_script.check_data           # 4-1: dataset statistics, examples, review-length histogram
.venv/bin/python -m script.stage_4_script.test_rnn             # quick check on synthetic data (no datasets needed)
.venv/bin/python -m script.stage_4_script.script_rnn_cls       # vanilla RNN classifier: scores, curves, confusion matrix
.venv/bin/python -m script.stage_4_script.script_rnn_cls lstm  # any run defined in RUNS (rnn, lstm, gru, ...)
```

**Classification data (IMDB reviews):** 25,000 train / 25,000 test, positive vs negative, balanced. `Dataset_Loader_IMDB`:
- **Cleaning:** strips HTML line breaks, lowercases, removes punctuation, digits and stop words. Negations stay: "didn't" becomes "did not", and "not", "no" and "never" are kept.
- **Validation split:** a fixed, stratified 10% of the training set (seed 42), used for the per-epoch validation curves. The test set is scored once.
- **Vocabulary:** the 20,000 most frequent training words that appear at least twice. Every other word becomes `<unk>`.
- **Output:** each review is padded or cut to 200 tokens. Every split is `{'X', 'lengths', 'y'}`.

`Method_RNN_Classification`: embedding → recurrent layer(s) → linear, with sequences packed so padding is skipped.
- **Recurrent unit:** `rnn_type` is `'rnn'`, `'lstm'` or `'gru'`. Everything else is shared, so the three units are compared under identical settings.
- **Other settings:** `embedding_dim`, `embedding_weights` (e.g. GloVe via `load_glove`), `hidden_dim`, `num_layers`, `bidirectional`, `pooling` (`'last'`, `'mean'` or `'max'`), `dropout`, `grad_clip`, `restore_best`, plus the usual training options.
- **Device:** runs on the CPU unless CUDA is available. For these models the Apple GPU is not faster: the vanilla RNN takes about 9 s per epoch on the CPU and about 66 s on MPS.

**Shared rules (team guide):** use the same seed, split and preprocessing for every model. For RNN vs LSTM vs GRU, change only `rnn_type`. Name figures `<task>_<model>_<what>.png`. Results go to `result/stage_4_result/classification/`.

### Stage 4 LSTM and GRU classifiers (Person C)

```bash
.venv/bin/python -m script.stage_4_script.script_rnn_cls lstm
.venv/bin/python -m script.stage_4_script.script_rnn_cls gru
.venv/bin/python -m script.stage_4_script.plot_cls_comparison   # RNN / LSTM / GRU validation curves in one figure
```

The `lstm` and `gru` runs change only `rnn_type`; every other setting matches the vanilla RNN baseline (seed 1, 10 epochs, weights of the best validation-accuracy epoch kept). Test results:

| Run | Accuracy | F1 (weighted) | Selected epoch | Best val. accuracy |
|---|---|---|---|---|
| rnn | 0.8009 | 0.8009 | 10 | 0.8180 |
| lstm | 0.8430 | 0.8429 | 10 | 0.8688 |
| gru | **0.8565** | **0.8564** | 5 | 0.8744 |

Both gated units beat the vanilla RNN by 4–6 points; the GRU is best and learns fastest (86.2% validation accuracy after 2 epochs). Both overfit after a few epochs: validation loss is lowest at epoch 3 (GRU) and 5 (LSTM), then rises. Each model was trained once, so the 1.4-point GRU–LSTM gap is not a general ranking. On an Apple M1 CPU (4 threads) an LSTM epoch takes about 4 min alone; the two runs shared the CPU and took 51 min (LSTM) and 44 min (GRU). The data was the public Stanford IMDB set (aclImdb v1), and `check_data` reproduces the statistics above exactly. Figures are `cls_{lstm,gru}_curves.png`, `cls_{lstm,gru}_confusion.png` and `cls_rnn_lstm_gru_val_curves.png`. Report text is in `result/stage_4_result/classification/PERSON_C_report_text.txt`.

### Stage 4 text generation (Person B)

Put the instructor's CSV file named `data` in `data/stage_4_data/text_generation/`. It contains 1,622 short jokes. Generation preserves punctuation and stop words, uses a training-only vocabulary, and holds out 10% of normalized unique jokes for validation with split seed 42. Exact normalized duplicates stay in one split: 1,460 training and 162 validation examples. There is no provided generation test set.

```bash
python -m script.stage_4_script.test_generation
python -m script.stage_4_script.script_rnn_gen
python -m script.stage_4_script.sample_generation --prompt what did the
```

Use your virtual environment's Python (`.venv\Scripts\python.exe` on Windows). Outputs go to `result/stage_4_result/generation/`: checkpoint, vocabulary, split IDs, training/validation curves, nine generated samples, copying measurements, and `PERSON_B_report_text.txt` for the shared report. Completed runs are skipped unless `--fresh` is passed. Checkpoint sampling does not require the dataset.

The vanilla RNN baseline uses 100-d learned embeddings, one 128-unit tanh recurrent layer, a vocabulary projection, Adam at 0.001, batch size 64, clipping 1.0 and 10 epochs. Model seed is 1; split seed is 42. The vocabulary has 4,468 tokens. Validation loss reaches 5.4643 (perplexity 236.11) at epoch 10. Samples have joke-like phrases but weak grammar, repetition and no reliable punchline. Loss is still decreasing; this is a fixed-budget baseline rather than evidence of full convergence.

Person D can run `python -m script.stage_4_script.script_rnn_gen --unit lstm` and `--unit gru`; the model and helper support these units, but Person B has trained only the vanilla RNN. For the primary comparison, change only the unit. Reuse the exact prompts `what did the`, `why did the`, and `how do you`, sampling seeds 1/2/3, temperature 0.8, top-k 20, and at most 60 new tokens. Architecture experiments accept `--hidden-dim`, `--layers`, `--dropout`, and a distinct `--run-name`.

Copying checks exclude the three supplied words and punctuation. Across nine samples, 0 of 57 eligible continuation five-grams occur in training text, and the longest match is four words. A short sample with no five-grams has an undefined match fraction, not zero. These counts do not establish language quality or novelty.

## Stage 5: GCN

Put the instructor's `stage_5_data` folder contents in `data/stage_5_data/`, so that `cora/`, `citeseer/` and `pubmed/` (each with a `node` and a `link` file) sit directly inside it. The course report template is kept at the project root as `Stage_2-5_Report_Template.pdf`; like the datasets, it is git-ignored. Then:

```bash
.venv/bin/python -m script.stage_5_script.check_data            # dataset statistics for the report, split check, split node ids
.venv/bin/python -m script.stage_5_script.test_gcn              # quick check on synthetic graphs (no datasets needed)
.venv/bin/python -m script.stage_5_script.script_gcn            # baseline GCN on cora, citeseer and pubmed (~35 s on CPU)
.venv/bin/python -m script.stage_5_script.script_gcn <run> cora # any run defined in RUNS, on the datasets named (default: all three)
.venv/bin/python -m script.stage_5_script.plot_architecture     # architecture diagram for the report
```

| Dataset | Nodes | Features | Undirected edges | Classes | Train / test nodes (per class) |
|---|---|---|---|---|---|
| Cora | 2,708 | 1,433 binary | 5,278 | 7 | 140 / 1,050 (20 / 150) |
| Citeseer | 3,312 | 3,703 binary | 4,536 | 6 | 120 / 1,200 (20 / 200) |
| Pubmed | 19,717 | 500 TF-IDF | 44,324 | 3 | 60 / 600 (20 / 200) |

`Dataset_Loader_Node_Classification` is the instructor's loader with these fixes:
- **Split:** for each class, it samples 20 training nodes and 150 (Cora) or 200 test nodes at random, using `split_seed` 42. The instructor's version had placeholder ranges (the first nodes in file order).
- **Validation:** 500 random nodes outside train and test are held out for learning curves and for choosing settings. The test nodes are scored once.
- **Stable class ids:** classes are numbered in sorted-name order. The instructor's version used Python set order, which changes from run to run.
- **Graph:** links are undirected and binary, so pairs listed both ways and Citeseer's 124 links from a paper to itself count once. One self-loop is then added per node.
- **Preprocessing:** features are row-normalized, and the adjacency is `D^-1/2 (A + I) D^-1/2`, both as in the GCN paper. `normalize_features`, `adj_norm` (`'sym'`, `'row'` or `'identity'`, the last meaning no graph) and `self_loops` can be changed for ablations.
- **Output:** the same format as the instructor's: `{'graph': {'X', 'y', 'utility': {'A'}, ...}, 'train_test_val': {'idx_train', 'idx_val', 'idx_test'}, 'classes'}`. Each split's node ids are saved in `result/stage_5_result/data_check/<dataset>_split.json`.

`Method_GCN` is a full-batch GCN (Kipf & Welling 2017): every epoch runs the whole graph forward, and the loss uses only the training nodes' labels.
- **Settings:** `hidden_dims` (one entry per hidden layer; `(16,)` gives 2 GCN layers), `activation`, `dropout`, `learning_rate`, `weight_decay`, `optimizer_name`, `max_epoch`, `restore_best` (keep the epoch with the best validation accuracy) and `seed`.
- **Device:** runs on the CPU unless CUDA is available. PyTorch's sparse products are not supported on the Apple GPU.

**Baseline** (the GCN paper's settings, the same on all three datasets): 2 layers (F → 16 → C), ReLU, dropout 0.5, Adam with learning rate 0.01, weight decay 5e-4, 200 epochs, last epoch kept, split seed 42 and model seed 1. Test results:

| Dataset | Accuracy | F1 (macro) | Validation accuracy |
|---|---|---|---|
| Cora | 0.8076 | 0.8074 | 0.7980 |
| Citeseer | 0.6242 | 0.6118 | 0.6960 |
| Pubmed | 0.8483 | 0.8478 | 0.8360 |

Citeseer is lowest, for two reasons:
- **Weakest graph:** it has the fewest same-class links (73.8%, vs 81% for Cora and 80% for Pubmed), and 48 of its papers have no links at all.
- **Balanced test set:** the test set weights its two hardest classes as much as the others: AI (34% recall) and ML (44%). 200 of the 249 AI papers are in the test set.

Draft report text for Sections 1, 2 and 3.1–3.6 is in `result/stage_5_result/PERSON_1_report_text.txt`. The figures are `gcn_architecture.png`, `gcn_train_loss_all_datasets.png` and, per dataset, `<dataset>/<dataset>_gcn_{curves,confusion}.png`.

### Stage 5 split of work

| Person | Task | Report part | Branch |
|---|---|---|---|
| Person 1 | Shared setup, data check, GCN, baseline on all three datasets (**done**) | 1, 2, 3.1–3.6 | `<name>-stage5-setup` |
| Person 2 | Ablation: depth and width | 3.7, first half | `<name>-stage5-depth` |
| Person 3 | Ablation: what the graph and the regularization contribute | 3.7, second half | `<name>-stage5-graph` |
| Person 4 | Repeated random splits, final configuration, report assembly | 3.6 (mean ± std), whole report | `<name>-stage5-final` |

Persons 2, 3 and 4 can start at the same time; only Person 4's final configuration waits for Persons 2 and 3. Every run takes seconds (Pubmed about 13 s), so a full set of runs takes a few minutes.

**How to start your part (Persons 2–4):**
1. Get the latest code: in the project folder, run `git checkout main` and then `git pull`.
2. Copy the `stage_5_data` folder from the group drive so that `data/stage_5_data/cora/node` exists. The datasets are not on GitHub.
3. Make your branch from `main` (names in the table above), e.g. `git checkout -b gabriel-stage5-depth`.
4. Check the setup: run `check_data` and `test_gcn` (commands at the top of this section). Both must end with "passed".
5. Do your part, as described below for your person number:
   - add your runs to your block in `RUNS` and run them on all three datasets
   - make your figures
   - write `result/stage_5_result/PERSON_<n>_report_text.txt`
   - add a short section with your results to this README
6. Commit your code and result files (not the datasets), push your branch, and open a pull request on GitHub; the push output prints the link. Aaradhya reviews and merges it.

**Shared rules:**
- **Same split and seed:** keep split seed 42 and model seed 1, so every run on a dataset trains and tests on the same nodes.
- **One change per run:** change one setting from the baseline, run it on all three datasets, and give the run a name that says what changed.
- **Where runs go:** add runs to your own block in `RUNS` (`script/stage_5_script/script_gcn.py`), which avoids merge conflicts.
- **Choosing settings:** compare runs on `val_accuracy` (in `results_all_datasets.csv`), not on test accuracy. The test scores of every run are reported, but they are not used to pick settings.
- **Files:** name figures `<dataset>_<run>_<what>.png`, or `gcn_<what>.png` for a figure covering all datasets. Results go to `result/stage_5_result/`, and report text to `result/stage_5_result/PERSON_<n>_report_text.txt`.

**Person 2: depth and width.**
- **Runs:** in the Person 2 block, add `gcn_1_layer` (`'hidden_dims': ()`), `gcn_3_layers` (`(16, 16)`), `gcn_4_layers` (`(16, 16, 16)`) and `gcn_8_layers` (seven 16s). Add `gcn_hidden_8`, `gcn_hidden_32`, `gcn_hidden_64` and `gcn_hidden_128` (`'hidden_dims': (64,)` etc.). Run each with `script_gcn <run>`.
- **Plot:** write `script/stage_5_script/plot_depth_width.py`. It reads `results_log.jsonl` and plots test and validation accuracy against the number of layers, and against the hidden size, with one line per dataset (`Result_Report.SERIES_STYLES` for the styles). Save the result as `gcn_depth.png` and `gcn_width.png`.
- **Report text:** explain the trend. Deeper GCNs average over larger neighbourhoods until node representations become alike (over-smoothing) and are harder to train. Wider ones add parameters that 20 labels per class may not support.

**Person 3: what the graph and the regularization contribute.**
- **Graph runs:** `no_graph` (`{'loader': {'adj_norm': 'identity'}}`, the same network with the links removed, i.e. an MLP), `row_norm` (`{'loader': {'adj_norm': 'row'}}`), `no_self_loops` (`{'loader': {'self_loops': False}}`) and `raw_features` (`{'loader': {'normalize_features': False}}`).
- **Regularization runs:** `no_dropout` (`'dropout': 0.0`), `dropout_0.8`, `no_weight_decay` (`'weight_decay': 0.0`) and `weight_decay_5e-3`.
- **Plot:** one comparison figure per dataset against the baseline. `Result_Report.plot_comparison` works for this, or write your own. Use the learning curves to show what changes without dropout or weight decay.
- **Report text:** `no_graph` vs `gcn` is the key result: how much the links add on each dataset. Relate it to each dataset's edge homophily in `check_data_output.txt`.

**Person 4: robustness, final model, report.**
- **Repeated splits:** write `script/stage_5_script/script_gcn_repeats.py`. It calls `script_gcn.run_gcn(dataset, run, settings, split_seed=s, save=False)` for 10 split seeds (e.g. 42–51), on the baseline and on the final configuration, and saves the mean ± std of accuracy and F1 per dataset (CSV and a figure).
  - A quick check gave Citeseer test accuracies of 63.8–68.2% on split seeds 1–3, so differences of a few points between single runs can be noise.
- **Final configuration:** pick it by validation accuracy from Persons 2 and 3's runs (keep the baseline if nothing beats it). Add it as `final` in the Person 4 block. `restore_best=True`, early stopping on the validation nodes, can be one more candidate.
- **Report:** assemble the report from `PERSON_1`–`3_report_text.txt` plus your own results. Follow the course template: at most 5 pages, font size 10, team table, Section 3.6 with the mean ± std table, Section 3.7 from Persons 2 and 3. Check that every number matches the committed result files.

### Stage 5 Person 3 results: graph and regularization

```bash
.venv/bin/python -m script.stage_5_script.script_gcn no_graph          # likewise row_norm, no_self_loops, raw_features,
                                                                        # no_dropout, dropout_0.8, no_weight_decay, weight_decay_5e-3
.venv/bin/python -m script.stage_5_script.plot_graph_regularization    # figures and the val / test table
```

Validation / test accuracy (%), split seed 42, model seed 1, one change from the baseline per run:

| Run | Cora | Citeseer | Pubmed |
|---|---|---|---|
| `gcn` (baseline) | 79.80 / 80.76 | 69.60 / 62.42 | 83.60 / 84.83 |
| `no_graph` (MLP) | 58.60 / 59.14 | 56.00 / 53.17 | 73.00 / 74.17 |
| `row_norm` | 82.00 / 81.24 | 70.80 / 62.67 | 82.60 / 83.83 |
| `no_self_loops` | 79.00 / 80.67 | 68.20 / 60.42 | 77.40 / 77.83 |
| `raw_features` | 78.80 / 78.76 | 67.60 / 58.67 | 83.40 / 83.83 |
| `no_dropout` | 78.00 / 79.71 | 69.80 / 63.25 | 84.00 / 83.50 |
| `dropout_0.8` | 82.80 / 81.14 | 64.80 / 60.92 | 83.20 / 85.00 |
| `no_weight_decay` | 79.00 / 77.62 | 63.00 / 56.25 | 81.00 / 83.83 |
| `weight_decay_5e-3` | 69.20 / 72.57 | 47.40 / 40.25 | 84.00 / 83.33 |

- **The links matter most:** without them, test accuracy drops 21.6 (Cora), 9.3 (Citeseer) and 10.7 (Pubmed) points. Citeseer, with the fewest same-class links (73.8%), gains least; Pubmed gains less than Cora despite similar homophily because its features alone already reach 74%.
- **Normalization details matter less:** row vs symmetric normalization is within 1 point; self-loops matter on Pubmed (-7.0) where a node's own features are informative; row-normalizing features helps by 1–4 points.
- **Regularization:** without weight decay the model overfits (Citeseer -6.2); weight decay 5e-3 underfits Cora and Citeseer (Citeseer -22.2). Dropout changes accuracy by at most 1.5 points on test, but 0.8 costs Citeseer 4.8 validation points.
- **For the final configuration:** only `row_norm` (Cora, Citeseer) and `dropout_0.8` (Cora) beat the baseline on validation, by at most 3 points.

Report text is in `result/stage_5_result/PERSON_3_report_text.txt`. Figures: `gcn_graph_reg_accuracy.png`, `gcn_regularization_curves.png` and `<dataset>/<dataset>_graph_reg_comparison.png`.

## Contributing

Work on a branch, open a pull request into `main`, and get a teammate to look it over before merging. Commit code and the result files used in the report, but not the datasets.

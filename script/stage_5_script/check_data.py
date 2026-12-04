"""Run from project root: python -m script.stage_5_script.check_data

Loads the three citation graphs from data/stage_5_data/ and prints the numbers for the report's dataset section (nodes,
features, links, duplicates and self-links in the link file, degrees, connected components, class sizes, how often a link
joins two nodes of the same class) and checks the sampled train / validation / test nodes (sizes per class, no overlap).
Saves the printout to result/stage_5_result/data_check/check_data_output.txt and each split's node ids (as written in the
node file) to <dataset>_split.json, so everyone can confirm they train and test on the same nodes.
"""
from pathlib import Path
import io
import json
import contextlib
import numpy as np
from scipy.sparse.csgraph import connected_components
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader_Node_Classification, SPLIT_SIZES

DATASETS = ('cora', 'citeseer', 'pubmed')


def check(name, root, out_folder):
    loader = Dataset_Loader_Node_Classification(name, '')
    loader.dataset_source_folder_path = root / 'data' / 'stage_5_data' / name
    ids, features, label_names, links = loader.read_files()
    n, f = features.shape
    print(f'=== {name}')
    binary = np.isin(features, (0, 1)).all()
    nonzero = (features != 0).sum(1)
    print(f'nodes: {n:,}, features per node: {f:,} ({"binary 0/1" if binary else "real-valued (TF-IDF)"}), '
          f'non-zero features per node: mean {nonzero.mean():.1f}, min {nonzero.min()}, max {nonzero.max()}')

    pairs = [tuple(p) for p in links.tolist()]
    unique = set(pairs)
    undirected = {tuple(sorted(p)) for p in pairs if p[0] != p[1]}
    self_links = sum(a == b for a, b in pairs)
    both_ways = sum((b, a) in unique for a, b in unique if a != b) // 2
    print(f'links in the file: {len(pairs):,}; exact duplicates: {len(pairs) - len(unique):,}; '
          f'self-links: {self_links:,}; links also given in the other direction: {both_ways:,} pairs')
    print(f'undirected edges after removing duplicates and self-links: {len(undirected):,}')

    data = loader.load()
    classes = data['classes']
    y = data['graph']['y'].numpy()
    A = loader.build_adjacency(links, data['graph']['node'], n)[1]
    degree = np.asarray(A.sum(1)).flatten()
    n_components, component = connected_components(A, directed=False)
    print(f'degree: mean {degree.mean():.2f}, median {np.median(degree):.0f}, max {degree.max():.0f}; '
          f'isolated nodes (no links): {(degree == 0).sum():,}')
    print(f'connected components: {n_components:,}, largest has {np.bincount(component).max():,} nodes '
          f'({np.bincount(component).max() / n:.1%})')
    rows, cols = A.nonzero()  # each undirected edge once per direction, so the share is the same as over edges
    same = y[rows] == y[cols]
    print(f'links joining two nodes of the same class (edge homophily): {same.mean():.1%}')

    split = {k: v.numpy() for k, v in data['train_test_val'].items()}
    n_train, n_test = SPLIT_SIZES[name]
    print(f'classes ({len(classes)}), nodes per class and sampled train / val / test nodes:')
    for c, class_name in enumerate(classes):
        counts = [np.sum(y[split[k]] == c) for k in ('idx_train', 'idx_val', 'idx_test')]
        print(f'  {c} {class_name:<24} {np.sum(y == c):>6,}  train {counts[0]:>3}  val {counts[1]:>3}  test {counts[2]:>4}')
        assert counts[0] == n_train and counts[2] == n_test
    sizes = {k: len(v) for k, v in split.items()}
    print(f'split (split_seed {loader.split_seed}): train {sizes["idx_train"]}, val {sizes["idx_val"]}, test {sizes["idx_test"]}, '
          f'unused {n - sum(sizes.values()):,}')
    train, val, test = (set(split[k].tolist()) for k in ('idx_train', 'idx_val', 'idx_test'))
    assert not train & test and not val & (train | test), 'train, val and test nodes must not overlap'
    assert sizes['idx_train'] == n_train * len(classes) and sizes['idx_test'] == n_test * len(classes)

    X = data['graph']['X'].numpy()
    A_norm = data['graph']['utility']['A']
    assert X.shape == (n, f) and A_norm.shape == (n, n)
    assert np.allclose(X.sum(1)[nonzero > 0], 1.0, atol=1e-4), 'features are row-normalized'
    print(f'normalized adjacency ({loader.adj_norm}, self-loops {loader.self_loops}): {A_norm._nnz():,} non-zero entries; '
          f'nodes without features: {(nonzero == 0).sum()}')

    reverse = data['graph']['utility']['reverse_idx']
    (out_folder / f'{name}_split.json').write_text(json.dumps(
        {'split_seed': loader.split_seed, 'classes': classes,
         **{k.replace('idx_', ''): [reverse[i] for i in v.tolist()] for k, v in split.items()}}))
    print()


def main():
    root = Path(__file__).resolve().parents[2]
    out_folder = root / 'result' / 'stage_5_result' / 'data_check'
    out_folder.mkdir(parents=True, exist_ok=True)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        for name in DATASETS:
            check(name, root, out_folder)
        print('Dataset checks passed. Ready for GCN training.')
    print(log.getvalue(), end='')
    (out_folder / 'check_data_output.txt').write_text(log.getvalue())
    print(f'saved output and split node ids to {out_folder}')


if __name__ == '__main__':
    main()

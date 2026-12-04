"""Run from project root: python -m script.stage_5_script.test_gcn

Checks the Stage 5 node loader (file parsing, class ids, per-class sampling, adjacency) and Method_GCN on small synthetic
graphs, so it does not need the datasets.
"""
from pathlib import Path
import tempfile
import numpy as np
import scipy.sparse as sp
import torch
from local_code.stage_5_code import Dataset_Loader_Node_Classification as loader_module
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader_Node_Classification, normalize_adjacency
from local_code.stage_5_code.Method_GCN import Method_GCN


def check_normalization():
    # path graph 0 - 1 - 2 plus an isolated node 3
    adj = sp.csr_matrix(np.array([[0, 1, 0, 0], [1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]], dtype=np.float32))
    sym = normalize_adjacency(adj, 'sym').toarray()
    assert np.allclose(sym, sym.T)
    # D^-1/2 (A + I) D^-1/2 with degrees (2, 3, 2, 1): entry (0, 1) = 1 / sqrt(2 * 3)
    assert np.isclose(sym[0, 1], 1 / np.sqrt(6)) and np.isclose(sym[3, 3], 1.0)
    assert np.allclose(normalize_adjacency(adj, 'row').toarray().sum(1), 1.0)
    assert np.allclose(normalize_adjacency(adj, 'identity').toarray(), np.eye(4))
    no_loops = normalize_adjacency(adj, 'sym', self_loops=False).toarray()
    assert np.allclose(np.diag(no_loops), 0) and np.allclose(no_loops[3], 0)


def check_loader():
    rng = np.random.default_rng(0)
    names = ['Zeta', 'Alpha', 'Mid']  # ids must follow the sorted names: Alpha 0, Mid 1, Zeta 2
    n_per_class = 12
    ids = rng.permutation(np.arange(1000, 1000 + 3 * n_per_class) * 7)  # unordered, non-contiguous node ids
    labels = np.repeat(names, n_per_class)
    with tempfile.TemporaryDirectory() as folder:
        # same layout as the instructor files: <id> <features> <label> / <A> <B>, tab separated
        with open(Path(folder) / 'node', 'w') as f:
            for node_id, label in zip(ids, labels):
                features = rng.integers(0, 2, size=5)
                features[0] = 1  # no all-zero rows, so every row sums to 1 after normalization
                f.write('\t'.join([str(node_id), *map(str, features), label]) + '\n')
        links = [(ids[0], ids[1]), (ids[0], ids[1]), (ids[1], ids[0]), (ids[2], ids[2]), (ids[3], ids[4])]
        (Path(folder) / 'link').write_text(''.join(f'{a}\t{b}\n' for a, b in links))

        loader_module.SPLIT_SIZES['tiny'] = (2, 3)
        loader = Dataset_Loader_Node_Classification('tiny', '', val_size=4)
        loader.dataset_source_folder_path = folder
        data = loader.load()

    graph, split = data['graph'], data['train_test_val']
    assert data['classes'] == ['Alpha', 'Mid', 'Zeta']
    assert graph['y'][graph['node'][int(ids[0])]].item() == 2  # first node is a Zeta
    idx = {k: v.numpy() for k, v in split.items()}
    y = graph['y'].numpy()
    assert np.bincount(y[idx['idx_train']]).tolist() == [2, 2, 2] and np.bincount(y[idx['idx_test']]).tolist() == [3, 3, 3]
    assert len(idx['idx_val']) == 4
    assert not set(idx['idx_train']) & set(idx['idx_test']) and not set(idx['idx_val']) & (set(idx['idx_train']) | set(idx['idx_test']))
    assert torch.allclose(graph['X'].sum(1), torch.ones(len(ids)))
    A = graph['utility']['A'].to_dense().numpy()
    a, b, c = (graph['node'][int(ids[i])] for i in range(3))
    # the duplicated and reciprocal links count once; the self-link is replaced by the usual single self-loop
    assert np.isclose(A[a, b], 1 / np.sqrt(2 * 2)) and np.isclose(A[b, a], A[a, b]) and np.isclose(A[c, c], 1.0)
    assert np.allclose(A, A.T)

    # same split_seed -> same split; another seed -> another split
    again = Dataset_Loader_Node_Classification('tiny', '', val_size=4).sample_split(y, 3)
    other = Dataset_Loader_Node_Classification('tiny', '', val_size=4, split_seed=7).sample_split(y, 3)
    assert all(np.array_equal(p, q) for p, q in zip(again, (idx['idx_train'], idx['idx_val'], idx['idx_test'])))
    assert not np.array_equal(other[0], idx['idx_train'])
    del loader_module.SPLIT_SIZES['tiny']


def synthetic_graph(seed=0, n_classes=3, n_per_class=200, n_features=20, p_in=0.04, p_out=0.002, signal=0.3):
    '''Stochastic block model: links mostly join nodes of the same class, the features carry only a weak class signal.
    A GCN that uses the links should clearly beat the same network with the graph removed.'''
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(n_classes), n_per_class)
    n = len(y)
    same = y[:, None] == y[None, :]
    upper = np.triu(rng.random((n, n)) < np.where(same, p_in, p_out), 1)
    adj = sp.csr_matrix((upper | upper.T).astype(np.float32))
    means = rng.normal(size=(n_classes, n_features)) * signal
    X = (means[y] + rng.normal(size=(n, n_features))).astype(np.float32)
    idx_train = np.concatenate([np.flatnonzero(y == c)[:20] for c in range(n_classes)])
    rest = np.setdiff1d(np.arange(n), idx_train)
    idx_val, idx_test = rest[::3], np.setdiff1d(rest, rest[::3])

    def as_data(norm):
        A = normalize_adjacency(adj, norm).tocoo()
        A = torch.sparse_coo_tensor(np.vstack([A.row, A.col]), A.data, A.shape, dtype=torch.float32, check_invariants=True).coalesce()
        return {'graph': {'X': torch.tensor(X), 'y': torch.tensor(y), 'utility': {'A': A}},
                'train_test_val': {'idx_train': torch.tensor(idx_train), 'idx_val': torch.tensor(idx_val),
                                   'idx_test': torch.tensor(idx_test)}}
    return as_data


def check_gcn():
    x = torch.randn(10, 6)
    adj = torch.eye(10).to_sparse()
    # output portal: one row of output_dim logits per node, for every depth
    for hidden_dims in ((), (16,), (16, 16), (32, 16, 8)):
        model = Method_GCN('gcn', '', input_dim=6, output_dim=4, hidden_dims=hidden_dims)
        assert model.forward(x, adj).shape == (10, 4) and len(model.layers) == len(hidden_dims) + 1
    # same seed -> same initial weights
    a, b = (Method_GCN('gcn', '', input_dim=6, output_dim=4, seed=3) for _ in range(2))
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))

    as_data = synthetic_graph()
    accuracy = {}
    for name, norm in (('gcn', 'sym'), ('gcn_row', 'row'), ('no_graph', 'identity')):
        data = as_data(norm)
        model = Method_GCN(name, '', input_dim=20, output_dim=3, max_epoch=100)
        model.data = data
        result = model.run()
        accuracy[name] = (result['pred_y'] == result['true_y']).float().mean().item()
        print(f'{name}: loss {model.history["train_loss"][0]:.3f} -> {model.history["train_loss"][-1]:.3f}, '
              f'test accuracy {accuracy[name]:.3f}')
        assert model.history['train_loss'][-1] < model.history['train_loss'][0]
        assert len(model.history['val_accuracy']) == 100
    assert accuracy['gcn'] > 0.9 and accuracy['gcn_row'] > 0.9, accuracy
    assert accuracy['gcn'] > accuracy['no_graph'] + 0.15, accuracy

    model = Method_GCN('gcn', '', input_dim=20, output_dim=3, max_epoch=30, restore_best=True)
    model.data = as_data('sym')
    model.run()
    assert model.history['val_accuracy'][model.best_epoch - 1] == max(model.history['val_accuracy'])

    for bad in ({'activation': 'softmax'}, {'hiden_dims': (8,)}):
        try:
            Method_GCN('gcn', '', input_dim=6, output_dim=4, **bad)
            raise AssertionError(f'bad setting was accepted: {bad}')
        except ValueError:
            pass


def main():
    check_normalization()
    check_loader()
    check_gcn()
    print('Stage 5 checks passed.')


if __name__ == '__main__':
    main()

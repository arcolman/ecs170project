'''
Concrete IO class for a specific dataset

Loads one of the Stage 5 citation graphs (cora, citeseer, pubmed) from data/stage_5_data/<name>/{node, link} and samples the
train / test nodes the stage 5 ReadMe asks for. Adapted from the instructor's Dataset_Loader_Node_Classification.py; the
output format is unchanged, these parts are fixed or added:
  - train / test nodes are sampled at random per class (20 train per class; 150 (cora) or 200 test per class), from a fixed
    split_seed, instead of the instructor's placeholder ranges (the first nodes in file order)
  - class ids follow the sorted class names, so the same class gets the same id in every run (the instructor's version
    numbered them in Python set order, which changes from run to run)
  - a validation set (val_size random nodes outside train and test) for learning curves and choosing settings; the test
    nodes are scored only once, at the end
  - the graph is binary: duplicate links and the self-links in the file count once, before the self-loops are added
  - optional row normalization of the node features (Kipf & Welling 2017 preprocessing) and other adjacency normalizations
    for ablations

node file: <node_id> <features ...> <class label> per line; link file: <A> <B> per line (B points to A). The links are
treated as undirected, as in the instructor's code.

load() returns
  {'graph': {'node': {file node id: row}, 'edge': (E, 2) int array of the links as rows, 'X': (N, F) float tensor,
             'y': (N,) long tensor, 'utility': {'A': (N, N) sparse float tensor (normalized adjacency),
                                                'reverse_idx': {row: file node id}}},
   'train_test_val': {'idx_train', 'idx_test', 'idx_val': long tensors of rows},
   'classes': list of class names (index = class id)}
'''

# Copyright (c) 2017 Jiawei Zhang <jwzhanggy@gmail.com>
# License: TBD

from pathlib import Path
from local_code.base_class.dataset import dataset
import torch
import numpy as np
import scipy.sparse as sp

# (train nodes per class, test nodes per class), from the stage 5 ReadMe
SPLIT_SIZES = {'cora': (20, 150), 'citeseer': (20, 200), 'pubmed': (20, 200)}


def normalize_adjacency(adj, norm='sym', self_loops=True):
    '''adj: binary symmetric scipy sparse matrix without self-loops.
    sym:      D^-1/2 (A + I) D^-1/2   (the instructor's adj_normalize, the GCN propagation rule)
    row:      D^-1 (A + I)            (mean over the neighbours and the node itself)
    identity: I                       (graph ignored: the GCN becomes an MLP on the node features)
    self_loops=False leaves out the + I in sym / row.'''
    n = adj.shape[0]
    if norm == 'identity':
        return sp.identity(n, dtype=np.float32, format='csr')
    if self_loops:
        adj = adj + sp.identity(n, dtype=np.float32)
    degree = np.asarray(adj.sum(1)).flatten()
    with np.errstate(divide='ignore'):
        if norm == 'sym':
            d = np.power(degree, -0.5)
            d[np.isinf(d)] = 0.  # isolated node without a self-loop: its row stays zero
            return (sp.diags(d) @ adj @ sp.diags(d)).tocsr()
        if norm == 'row':
            d = 1.0 / degree
            d[np.isinf(d)] = 0.
            return (sp.diags(d) @ adj).tocsr()
    raise ValueError(f'unknown adjacency normalization: {norm} (use sym, row or identity)')


class Dataset_Loader_Node_Classification(dataset):
    data = None
    dataset_name = None
    dataset_source_folder_path = None
    # seed of the random train / val / test node sample; every person uses 42 so all results share the same split
    split_seed = 42
    # validation nodes, sampled at random from the nodes outside the train and test sets (not used for training)
    val_size = 500
    # divide each node's features by their sum (Kipf & Welling 2017); False keeps the raw 0/1 or TF-IDF values
    normalize_features = True
    # 'sym', 'row' or 'identity', see normalize_adjacency
    adj_norm = 'sym'
    self_loops = True

    def __init__(self, dName=None, dDescription=None, **settings):
        super().__init__(dName, dDescription)
        self.dataset_name = dName
        for key, value in settings.items():
            if not hasattr(type(self), key):
                raise ValueError(f'unknown loader setting: {key}')
            setattr(self, key, value)

    def sparse_mx_to_torch_sparse_tensor(self, sparse_mx):
        """Convert a sparse matrix to a torch sparse tensor."""
        sparse_mx = sparse_mx.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
        values = torch.from_numpy(sparse_mx.data)
        return torch.sparse_coo_tensor(indices, values, sparse_mx.shape, check_invariants=True).coalesce()

    def read_files(self):
        '''Raw contents of the two files: node ids, features, label strings, links as (A, B) node-id pairs.'''
        folder = Path(self.dataset_source_folder_path)
        # whitespace-separated columns, as np.genfromtxt(dtype=str) in the instructor's code reads them, but 5-8x faster
        rows = [line.split() for line in (folder / 'node').read_text().splitlines() if line.strip()]
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        features = np.array([r[1:-1] for r in rows], dtype=np.float32)
        label_names = np.array([r[-1] for r in rows])
        links = np.array((folder / 'link').read_text().split(), dtype=np.int64).reshape(-1, 2)
        return ids, features, label_names, links

    def build_adjacency(self, links, idx_map, n):
        '''Binary, symmetric adjacency matrix without self-loops.'''
        edges = np.array([[idx_map[a], idx_map[b]] for a, b in links], dtype=np.int64).reshape(-1, 2)
        adj = sp.coo_matrix((np.ones(len(edges), dtype=np.float32), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
        adj = ((adj + adj.T) > 0).astype(np.float32)
        # drop the self-links in the file (citeseer has 124); normalize_adjacency adds one self-loop per node
        adj = (adj - sp.diags(adj.diagonal())).tocsr()
        adj.eliminate_zeros()
        return edges, adj

    def sample_split(self, labels, n_classes):
        '''Per class: shuffle its nodes with split_seed, take the first n_train for training and the next n_test for
        testing. Then val_size random nodes from the rest. Returns sorted row indices.'''
        n_train, n_test = SPLIT_SIZES.get(self.dataset_name, (20, 150))
        rng = np.random.default_rng(self.split_seed)
        idx_train, idx_test = [], []
        for c in range(n_classes):
            members = rng.permutation(np.flatnonzero(labels == c))
            if len(members) < n_train + n_test:
                raise ValueError(f'class {c} has {len(members)} nodes, the split needs {n_train + n_test}')
            idx_train.extend(members[:n_train])
            idx_test.extend(members[n_train:n_train + n_test])
        rest = np.setdiff1d(np.arange(len(labels)), np.concatenate([idx_train, idx_test]))
        idx_val = rng.choice(rest, size=min(self.val_size, len(rest)), replace=False)
        return np.sort(idx_train), np.sort(idx_val), np.sort(idx_test)

    def load(self):
        """Load citation network dataset"""
        print('Loading {} dataset...'.format(self.dataset_name))
        ids, features, label_names, links = self.read_files()

        # class id = position in the sorted class names, the same in every run
        classes = sorted(set(label_names.tolist()))
        labels = np.searchsorted(classes, label_names)

        # load link data from file and build graph
        idx_map = {int(j): i for i, j in enumerate(ids)}
        reverse_idx_map = {i: int(j) for i, j in enumerate(ids)}
        edges, adj = self.build_adjacency(links, idx_map, len(ids))
        norm_adj = normalize_adjacency(adj, self.adj_norm, self.self_loops)

        if self.normalize_features:
            row_sum = features.sum(1, keepdims=True)
            features = features / np.where(row_sum == 0, 1, row_sum)

        idx_train, idx_val, idx_test = self.sample_split(labels, len(classes))

        # convert to pytorch tensors
        features = torch.FloatTensor(features)
        labels = torch.LongTensor(labels)
        adj = self.sparse_mx_to_torch_sparse_tensor(norm_adj)

        train_test_val = {'idx_train': torch.LongTensor(idx_train), 'idx_test': torch.LongTensor(idx_test),
                          'idx_val': torch.LongTensor(idx_val)}
        graph = {'node': idx_map, 'edge': edges, 'X': features, 'y': labels, 'utility': {'A': adj, 'reverse_idx': reverse_idx_map}}
        return {'graph': graph, 'train_test_val': train_test_val, 'classes': classes}

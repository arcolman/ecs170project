'''
Concrete MethodModule class for a specific learning MethodModule

Graph convolutional network (Kipf & Welling 2017) for node classification on the citation graphs: every node's features
in, class logits for every node out. One GCN layer computes H' = Â H W + b, where Â is the normalized adjacency matrix from
the loader, so each node's new representation mixes its own and its neighbours' representations. Training is full-batch
and semi-supervised: the whole graph (features and links of all nodes) goes through the network, the loss uses only the
labels of the training nodes, and the test nodes are scored once at the end. e.g.
  Method_GCN('gcn', '', input_dim=1433, output_dim=7)                         baseline: 2 layers, 16 hidden units
  Method_GCN('gcn_3_layers', '', input_dim=1433, output_dim=7, hidden_dims=(16, 16))
'''

# Copyright (c) 2017-Current Jiawei Zhang <jiawei@ifmlab.org>
# License: TBD

from local_code.base_class.method import method
from local_code.stage_5_code.Evaluate_Accuracy import Evaluate_Accuracy
import copy
import math
import time
import torch
from torch import nn
import numpy as np


ACTIVATIONS = {'relu': nn.ReLU, 'elu': nn.ELU, 'tanh': nn.Tanh, 'leaky_relu': nn.LeakyReLU}


class GraphConvolution(nn.Module):
    '''One GCN layer: Â X W + b, with W initialized as in the GCN paper (Glorot / Xavier uniform) and b = 0.'''

    def __init__(self, in_dim, out_dim, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None
        bound = math.sqrt(6.0 / (in_dim + out_dim))
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x, adj):
        # X W first: it shrinks the feature dimension (e.g. 1433 -> 16) before the N x N sparse product
        support = x @ self.weight
        out = torch.sparse.mm(adj, support) if adj.is_sparse else adj @ support
        return out + self.bias if self.bias is not None else out


class Method_GCN(method, nn.Module):
    data = None
    # size of the input/output portals, fixed by the data: features per node in, one logit per class out
    input_dim = None
    output_dim = None
    # one entry per hidden GCN layer, so the model has len(hidden_dims) + 1 GCN layers; () = a single GCN layer
    hidden_dims = (16,)
    activation = 'relu'
    # dropout on the input of every GCN layer (the node features and each hidden layer), as in the GCN paper
    dropout = 0.5
    # it defines the max rounds to train the model (full batch: one epoch = one gradient step on all training nodes)
    max_epoch = 200
    # it defines the learning rate for gradient descent based optimizer for model learning
    learning_rate = 0.01
    # L2 penalty on all weights (the GCN paper applies 5e-4 to the first layer)
    weight_decay = 5e-4
    # 'adam', 'adamw', 'sgd', 'sgd_momentum', 'rmsprop'
    optimizer_name = 'adam'
    # after training, go back to the weights of the epoch with the best validation accuracy
    # (off for the baseline: the 200 epochs are the GCN paper's fixed budget)
    restore_best = False
    # None picks CUDA if available, else CPU (torch's sparse products are not supported on the Apple GPU (MPS))
    device = None
    seed = 1

    # it defines the the GCN model architecture, e.g.,
    # how many layers, size of variables in each layer, etc.
    # the size of the input/output portal of the model architecture should be consistent with our data input and desired output
    def __init__(self, mName, mDescription, **settings):
        method.__init__(self, mName, mDescription)
        nn.Module.__init__(self)
        for key, value in settings.items():
            if not hasattr(type(self), key):
                raise ValueError(f'unknown GCN setting: {key}')
            setattr(self, key, value)
        if self.input_dim is None or self.output_dim is None:
            raise ValueError('input_dim and output_dim are required, e.g. input_dim=X.shape[1], output_dim=len(classes)')
        if self.activation not in ACTIVATIONS:
            raise ValueError(f'unknown activation: {self.activation} (use one of {list(ACTIVATIONS)})')
        # seed before the layers are built, so the initial weights are reproducible
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        dims = [self.input_dim, *self.hidden_dims, self.output_dim]
        self.layers = nn.ModuleList(GraphConvolution(d_in, d_out) for d_in, d_out in zip(dims[:-1], dims[1:]))
        self.act = ACTIVATIONS[self.activation]()
        self.drop = nn.Dropout(self.dropout)

        # filled in by train(), one entry per epoch, used for the learning convergence curves
        self.history = {'epoch': [], 'train_loss': [], 'train_accuracy': [], 'val_loss': [], 'val_accuracy': []}

    # it defines the forward propagation function for input x
    def forward(self, x, adj):
        '''Forward propagation'''
        # x is the N x input_dim feature matrix of all nodes, adj the N x N normalized adjacency matrix
        # the result is an N x output_dim tensor of unnormalized class scores (logits), one row per node
        for i, layer in enumerate(self.layers):
            x = layer(self.drop(x), adj)
            if i < len(self.layers) - 1:
                x = self.act(x)
        # no softmax here, nn.CrossEntropyLoss applies log-softmax itself
        return x

    # backward error propagation will be implemented by pytorch automatically
    # so we don't need to define the error backpropagation function here

    def get_device(self):
        if self.device is not None:
            return torch.device(self.device)
        if torch.cuda.is_available():
            return torch.device('cuda')
        return torch.device('cpu')

    def make_optimizer(self):
        # check here for the torch.optim doc: https://pytorch.org/docs/stable/optim.html
        lr, wd = self.learning_rate, self.weight_decay
        if self.optimizer_name == 'adam':
            return torch.optim.Adam(self.parameters(), lr=lr, weight_decay=wd)
        if self.optimizer_name == 'adamw':
            return torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=wd)
        if self.optimizer_name == 'sgd':
            return torch.optim.SGD(self.parameters(), lr=lr, weight_decay=wd)
        if self.optimizer_name == 'sgd_momentum':
            return torch.optim.SGD(self.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
        if self.optimizer_name == 'rmsprop':
            return torch.optim.RMSprop(self.parameters(), lr=lr, weight_decay=wd)
        raise ValueError(f'unknown optimizer: {self.optimizer_name}')

    def to_device(self, device):
        graph = self.data['graph']
        X = graph['X'].to(device)
        A = graph['utility']['A'].to(device)
        y = graph['y'].to(device)
        split = {k: v.to(device) for k, v in self.data['train_test_val'].items()}
        return X, A, y, split

    # note: nn.Module already has a train(mode) method, which this template method shadows,
    # so we switch between training and evaluation mode with nn.Module.train(self, ...) directly
    def train(self, X, A, y, idx_train, idx_val=None):
        '''Full-batch training: every epoch runs the whole graph forward and takes one step on the training nodes' loss.'''
        optimizer = self.make_optimizer()
        # check here for the nn.CrossEntropyLoss doc: https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html
        loss_function = nn.CrossEntropyLoss()
        # for training accuracy investigation purpose
        accuracy_evaluator = Evaluate_Accuracy('training evaluator', '')
        best_accuracy, best_state = -1.0, None
        has_val = idx_val is not None and len(idx_val) > 0

        start = time.time()
        for epoch in range(self.max_epoch):
            nn.Module.train(self, True)
            y_pred = self.forward(X, A)
            # calculate the training loss, on the labelled training nodes only
            train_loss = loss_function(y_pred[idx_train], y[idx_train])

            # check here for the gradient init doc: https://pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html
            optimizer.zero_grad()
            # do the error backpropagation to calculate the gradients
            train_loss.backward()
            # update the variables according to the optimizer and the gradients calculated by the above loss.backward function
            optimizer.step()

            # training loss / accuracy of this epoch's forward pass (with dropout, before the update)
            self.history['epoch'].append(epoch + 1)
            self.history['train_loss'].append(train_loss.item())
            self.history['train_accuracy'].append((y_pred[idx_train].argmax(1) == y[idx_train]).float().mean().item())
            if has_val:
                val_loss, val_accuracy = self.score(X, A, y, idx_val, loss_function)
                self.history['val_loss'].append(val_loss)
                self.history['val_accuracy'].append(val_accuracy)
                if self.restore_best and val_accuracy > best_accuracy:
                    best_accuracy, best_state = val_accuracy, copy.deepcopy(self.state_dict())
                    self.best_epoch = epoch + 1
            if epoch == 0 or (epoch + 1) % 20 == 0 or epoch + 1 == self.max_epoch:
                message = (f'Epoch: {epoch + 1:4d}  Loss: {self.history["train_loss"][-1]:.4f}  '
                           f'Accuracy: {self.history["train_accuracy"][-1]:.4f}')
                if has_val:
                    message += f'  Val loss: {self.history["val_loss"][-1]:.4f}  Val accuracy: {self.history["val_accuracy"][-1]:.4f}'
                print(message + f'  ({time.time() - start:.1f}s)')
        self.method_training_time = time.time() - start

        if best_state is not None:
            self.load_state_dict(best_state)
            print(f'restored the weights of epoch {self.best_epoch} (best validation accuracy {best_accuracy:.4f})')

        # accuracy of the final weights on the training nodes (dropout off), checked with the template's evaluator
        accuracy_evaluator.data = {'true_y': y[idx_train].cpu(), 'pred_y': self.predict(X, A)[idx_train].cpu()}
        self.final_train_accuracy = accuracy_evaluator.evaluate()
        print('Final training accuracy:', self.final_train_accuracy)
        if has_val:
            self.final_val_loss, self.final_val_accuracy = self.score(X, A, y, idx_val, loss_function)
            print(f'Final validation accuracy: {self.final_val_accuracy:.4f}')

    @torch.no_grad()
    def predict(self, X, A, return_logits=False):
        # evaluation mode: dropout off
        nn.Module.train(self, False)
        logits = self.forward(X, A)
        return logits if return_logits else logits.argmax(1)

    def score(self, X, A, y, idx, loss_function):
        '''(mean loss, accuracy) on a set of held-out nodes with the current weights'''
        logits = self.predict(X, A, return_logits=True)[idx]
        return loss_function(logits, y[idx]).item(), (logits.argmax(1) == y[idx]).float().mean().item()

    def test(self, X, A, idx_test):
        # do the testing, and result the result
        start = time.time()
        # nodes will get the labels corresponding to the largest logit (same as the largest softmax probability)
        pred_y = self.predict(X, A)[idx_test].cpu()
        self.method_testing_time = time.time() - start
        return pred_y

    def run(self):
        print('method running...')
        device = self.get_device()
        self.to(device)
        print(f'training on {device}')
        X, A, y, split = self.to_device(device)
        print('--start training...')
        self.train(X, A, y, split['idx_train'], split.get('idx_val'))
        print('--start testing...')
        pred_y = self.test(X, A, split['idx_test'])
        return {'pred_y': pred_y, 'true_y': y[split['idx_test']].cpu()}

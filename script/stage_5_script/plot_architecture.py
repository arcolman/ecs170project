"""Run from project root: python -m script.stage_5_script.plot_architecture

Draws the GCN for the report (Section 2) to result/stage_5_result/gcn_architecture.png: (a) the layer pipeline with the
baseline sizes and the normalized adjacency matrix shared by both layers, (b) what one GCN layer does on a small example
graph, and why two layers let a node's prediction use its 2-hop neighbourhood. Layer sizes are read from Method_GCN's
defaults and the feature / class counts from the data files, so the figure matches the trained baseline.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from local_code.stage_5_code.Method_GCN import Method_GCN as M
from local_code.stage_5_code.Dataset_Loader_Node_Classification import Dataset_Loader_Node_Classification as L

INK, MUTED, EDGE = '#1f1f1d', '#6b6a66', '#8a8984'
FILLS = {'input': '#e8f1fb', 'embed': '#7fb0ea', 'hidden': '#2a78d6', 'output': '#eb6834', 'loss': '#f4f3f0'}
BLUE, ORANGE, LIGHT = '#2a78d6', '#eb6834', '#d9d8d4'


def box(ax, x, y, w, h, kind, text, fontsize=10):
    dark = kind in ('hidden', 'output', 'embed')
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.05', facecolor=FILLS[kind],
                                linewidth=1, edgecolor='none' if dark else EDGE))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fontsize, fontweight='bold',
            color='white' if dark else INK)


def arrow(ax, start, end, color=EDGE, lw=1.4, style='-|>'):
    ax.annotate('', xy=end, xytext=start, arrowprops=dict(arrowstyle=style, color=color, lw=lw, shrinkA=0, shrinkB=0))


def dataset_sizes(root):
    sizes = []
    for name in ('cora', 'citeseer', 'pubmed'):
        loader = L(name, '')
        loader.dataset_source_folder_path = root / 'data' / 'stage_5_data' / name
        ids, features, labels, _ = loader.read_files()
        sizes.append((len(ids), features.shape[1], len(set(labels.tolist()))))
    return sizes


def main():
    root = Path(__file__).resolve().parents[2]
    fig_path = root / 'result' / 'stage_5_result' / 'gcn_architecture.png'
    (H,), p = M.hidden_dims, M.dropout
    sizes = dataset_sizes(root)
    F_text = ' / '.join(f'{f:,}' for _, f, _ in sizes)
    C_text = ' / '.join(str(c) for _, _, c in sizes)

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    ax.set_xlim(0, 6.3)
    ax.set_ylim(0, 5.0)
    ax.axis('off')

    # (a) pipeline: the whole graph goes through at once, one row per node
    ax.text(0.02, 4.92, '(a) Layers (every node at once, one row per node)', fontsize=10, fontweight='bold', color=INK, va='top')
    stages = [('input', 'Node features\nX', f'N × F, row-normalized\nF = {F_text}\n(cora / citeseer / pubmed)'),
              ('hidden', 'GCN layer 1', f'dropout {p}, then\nÂ X W₁ + b₁,  F → {H}\nReLU'),
              ('embed', f'H\nN × {H}', 'hidden representation\nof every node'),
              ('output', 'GCN layer 2', f'dropout {p}, then\nÂ H W₂ + b₂,  {H} → C\nC = {C_text}'),
              ('loss', 'Softmax', 'train: cross-entropy on the\n20 labelled nodes per class\ntest: argmax per test node')]
    bw, bh, by, step = 0.86, 0.72, 3.62, 1.26
    centers = []
    for i, (kind, title, detail) in enumerate(stages):
        x = 0.12 + i * step
        box(ax, x, by, bw, bh, kind, title)
        ax.text(x + bw / 2, by - 0.08, detail, ha='center', va='top', fontsize=8, color=MUTED, linespacing=1.4)
        centers.append(x + bw / 2)
        if i < len(stages) - 1:
            arrow(ax, (x + bw + 0.02, by + bh / 2), (x + step - 0.02, by + bh / 2))
    # the normalized adjacency matrix is fixed and shared by both GCN layers
    ay = 2.78
    ax.text(centers[2], ay, 'Â = D$^{-1/2}$ (A + I) D$^{-1/2}$    (N × N, the links plus a self-loop per node; fixed, not learned)',
            ha='center', va='center', fontsize=8.5, color=INK,
            bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor=EDGE, linewidth=1))
    for i in (1, 3):
        arrow(ax, (centers[i], ay + 0.16), (centers[i], by - 0.62), color=EDGE, lw=1.1)

    # (b) one GCN layer on a small graph: v's new vector mixes its own and its neighbours' vectors
    ax.text(0.02, 2.3, '(b) What a GCN layer does, for one node v', fontsize=10, fontweight='bold', color=INK, va='top')
    pos = {'v': (1.45, 1.05), 'a': (0.85, 1.55), 'b': (0.8, 0.55), 'c': (2.05, 1.5),
           'a2': (0.25, 1.85), 'b2': (0.2, 0.3), 'c2': (2.65, 1.85), 'far': (3.2, 1.35)}
    edges = [('v', 'a'), ('v', 'b'), ('v', 'c'), ('a', 'a2'), ('b', 'b2'), ('c', 'c2'), ('a', 'b'), ('c2', 'far')]
    for s, t in edges:
        (x1, y1), (x2, y2) = pos[s], pos[t]
        ax.plot([x1, x2], [y1, y2], color=LIGHT if 'far' in (s, t) else EDGE, linewidth=1.2, zorder=1)
    style = {'v': (ORANGE, 'white'), 'a': (BLUE, 'white'), 'b': (BLUE, 'white'), 'c': (BLUE, 'white'),
             'a2': (FILLS['embed'], INK), 'b2': (FILLS['embed'], INK), 'c2': (FILLS['embed'], INK), 'far': (LIGHT, MUTED)}
    # nodes as scatter markers (sized in points), so they stay round although x and y use different scales
    node_size, node_radius_pt = 520, 12
    # self-loop: a ring hanging under v
    ax.scatter([pos['v'][0]], [pos['v'][1] - 0.24], s=170, facecolors='none', edgecolors=ORANGE, linewidths=1.8, zorder=2)
    for node, (x, y) in pos.items():
        face, text_color = style[node]
        ax.scatter([x], [y], s=node_size, color=face, edgecolors='white', linewidths=1.5, zorder=3)
        if node in ('v', 'a', 'b', 'c'):
            ax.text(x, y, node, ha='center', va='center', fontsize=9, fontweight='bold', color=text_color, zorder=4)
    # messages into v (layer 2) from its neighbours
    for u in ('a', 'b', 'c'):
        ax.annotate('', xy=pos['v'], xytext=pos[u], arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=1.8,
                    shrinkA=node_radius_pt + 2, shrinkB=node_radius_pt + 2), zorder=2)
    ax.text(pos['v'][0], pos['v'][1] - 0.4, 'self-loop: v keeps\npart of its own vector', ha='center', va='top',
            fontsize=7.5, color=MUTED)
    ax.text(pos['far'][0], pos['far'][1] - 0.22, '3 hops away:\nnot used for v', ha='center', va='top', fontsize=7.5, color=MUTED)

    tx = 3.75
    ax.text(tx, 1.95, 'One layer, for every node v at the same time:', fontsize=9, color=INK, va='top', fontweight='bold')
    ax.text(tx, 1.62, r'$h_v^{\,\prime} = \mathrm{ReLU}\left(\sum_{u \,\in\, N(v)\,\cup\,\{v\}} \frac{1}{\sqrt{d_u d_v}}\, h_u W + b\right)$',
            fontsize=11, color=INK, va='top')
    ax.text(tx, 1.0, '• average of v\'s own and its neighbours\' vectors, weighted by\n'
                     '  degree ($d$ counts the self-loop), then the same W for every node\n'
                     '• layer 1 brings the neighbours\' features into a, b, c, ...;\n'
                     '  layer 2 brings those into v, so v\'s prediction uses its\n'
                     '  2-hop neighbourhood (light blue) and nothing further', fontsize=8, color=MUTED, va='top', linespacing=1.5)

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'saved architecture diagram to {fig_path}')


if __name__ == '__main__':
    main()

"""Run from project root: python -m script.stage_5_script.plot_architecture

Draws the GCN for the report (Section 2) to result/stage_5_result/gcn_architecture.png: (a) the layer pipeline with the
baseline sizes and the normalized adjacency matrix shared by both layers, (b) one GCN layer for a node v on a small example
graph. Drawn at page width (7 in) with few words, so the text stays readable when the figure is placed in the report; the
report text explains the details. Layer sizes come from Method_GCN's defaults.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from local_code.stage_5_code.Method_GCN import Method_GCN as M

INK, MUTED, EDGE = '#1f1f1d', '#6b6a66', '#8a8984'
BLUE, LIGHT_BLUE, ORANGE, PALE, NEUTRAL = '#2a78d6', '#7fb0ea', '#eb6834', '#e8f1fb', '#f4f3f0'


def box(ax, x, y, w, h, face, title, detail, dark=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.06', facecolor=face, linewidth=1,
                                edgecolor='none' if dark else EDGE))
    color = 'white' if dark else INK
    ax.text(x + w / 2, y + h * 0.64, title, ha='center', va='center', fontsize=10, fontweight='bold', color=color)
    ax.text(x + w / 2, y + h * 0.3, detail, ha='center', va='center', fontsize=9, color=color)


def arrow(ax, start, end, color=EDGE, lw=1.4):
    ax.annotate('', xy=end, xytext=start, arrowprops=dict(arrowstyle='-|>', color=color, lw=lw, shrinkA=0, shrinkB=0))


def main():
    root = Path(__file__).resolve().parents[2]
    fig_path = root / 'result' / 'stage_5_result' / 'gcn_architecture.png'
    (H,) = M.hidden_dims

    # axes in inches (1 data unit = 1 inch), so circles stay round and sizes match the page
    W_IN, H_IN = 7.0, 3.6
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_IN)
    ax.set_ylim(0, H_IN)
    ax.axis('off')

    # (a) layers
    ax.text(0.08, 3.5, '(a) Layers', fontsize=10, fontweight='bold', color=INK, va='top')
    bw, bh, by, gap = 1.3, 0.62, 2.55, 0.42
    xs = [0.1 + i * (bw + gap) for i in range(4)]
    boxes = [(PALE, 'Features X', 'N × F', False), (BLUE, 'GCN layer 1', f'F → {H}, ReLU', True),
             (ORANGE, 'GCN layer 2', f'{H} → C', True), (NEUTRAL, 'Softmax', 'class per node', False)]
    for x, (face, title, detail, dark) in zip(xs, boxes):
        box(ax, x, by, bw, bh, face, title, detail, dark)
    for x in xs[:-1]:
        arrow(ax, (x + bw + 0.04, by + bh / 2), (x + bw + gap - 0.04, by + bh / 2))
    # the normalized adjacency matrix, shared by both GCN layers
    ay = 1.98
    a_center = (xs[1] + xs[2] + bw) / 2
    ax.text(a_center, ay, r'$\hat{A} = D^{-1/2}(A + I)\,D^{-1/2}$  (links + self-loops, fixed)', ha='center', va='center',
            fontsize=9.5, color=INK, bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=EDGE, linewidth=1))
    for x in xs[1:3]:
        arrow(ax, (x + bw / 2, ay + 0.17), (x + bw / 2, by - 0.03), lw=1.1)

    # (b) one GCN layer for node v
    ax.text(0.08, 1.55, '(b) One GCN layer, for node v', fontsize=10, fontweight='bold', color=INK, va='top')
    pos = {'v': (1.45, 0.62), 'a': (0.9, 1.0), 'b': (0.85, 0.28), 'c': (2.05, 0.95),
           'a2': (0.3, 1.12), 'b2': (0.28, 0.2), 'c2': (2.6, 1.18)}
    for s, t in (('v', 'a'), ('v', 'b'), ('v', 'c'), ('a', 'b'), ('a', 'a2'), ('b', 'b2'), ('c', 'c2')):
        ax.plot(*zip(pos[s], pos[t]), color=EDGE, linewidth=1.1, zorder=1)
    ax.scatter([pos['v'][0]], [pos['v'][1] - 0.2], s=110, facecolors='none', edgecolors=ORANGE, linewidths=1.6, zorder=2)
    colors = {'v': ORANGE, 'a': BLUE, 'b': BLUE, 'c': BLUE, 'a2': LIGHT_BLUE, 'b2': LIGHT_BLUE, 'c2': LIGHT_BLUE}
    for node, (x, y) in pos.items():
        ax.scatter([x], [y], s=330, color=colors[node], edgecolors='white', linewidths=1.5, zorder=3)
        if len(node) == 1:
            ax.text(x, y, node, ha='center', va='center', fontsize=9, fontweight='bold', color='white', zorder=4)
    for u in ('a', 'b', 'c'):
        ax.annotate('', xy=pos['v'], xytext=pos[u], zorder=2,
                    arrowprops=dict(arrowstyle='-|>', color=ORANGE, lw=1.6, shrinkA=11, shrinkB=11))

    tx = 3.05
    ax.text(tx, 1.0, r'$h_v^{\prime} = \mathrm{ReLU}\left(\sum_{u\, \in\, N(v)\, \cup\, \{v\}} \frac{h_u W}{\sqrt{d_u d_v}} + b\right)$',
            fontsize=12, color=INK, va='center')
    ax.text(tx, 0.4, 'v averages its own and its neighbours\' vectors.\n'
                     'Two layers: v uses nodes up to 2 links away.', fontsize=9, color=MUTED, va='center', linespacing=1.5)

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f'saved architecture diagram to {fig_path}')


if __name__ == '__main__':
    main()

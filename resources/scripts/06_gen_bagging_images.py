#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.datasets import make_moons
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier
from sklearn.model_selection import train_test_split

OUT = '../images'

BG    = '#0f1117'
CARD  = '#171e2e'
GRID  = '#1e2433'
BLUE  = '#3b82f6'
RED   = '#ef4444'
GOLD  = '#f59e0b'
GREEN = '#22c55e'
MUTED = '#64748b'
TEXT  = '#cbd5e1'

plt.rcParams.update({
    'figure.facecolor': BG,
    'axes.facecolor':   CARD,
    'axes.edgecolor':   GRID,
    'axes.labelcolor':  MUTED,
    'xtick.color':      MUTED,
    'ytick.color':      MUTED,
    'text.color':       TEXT,
    'grid.color':       GRID,
    'font.family':      'sans-serif',
    'font.size':        9,
})

np.random.seed(42)
X, y = make_moons(n_samples=200, noise=0.28, random_state=42)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=42)

# ════════════════════════════════════════════
# IMAGE 1: Bootstrap sampling illustration
# ════════════════════════════════════════════
n_pts   = 10
orig_cls = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
rng = np.random.default_rng(77)
samples = []
for _ in range(4):
    cnt = np.zeros(n_pts, dtype=int)
    for _ in range(n_pts):
        cnt[rng.integers(n_pts)] += 1
    samples.append(cnt)

fig, ax = plt.subplots(figsize=(8.5, 3.2))
ax.set_xlim(0.0, 10.8)
ax.set_ylim(-0.75, 4.7)
ax.axis('off')
ax.set_facecolor(CARD)
fig.patch.set_facecolor(CARD)

R = 0.33
row_labels = ['Original', 'Sample 1', 'Sample 2', 'Sample 3', 'Sample 4']
for row in range(5):
    y_row = 4.2 - row
    ax.text(0.0, y_row, row_labels[row], color=TEXT, fontsize=8.5,
            ha='right', va='center', fontweight='bold' if row == 0 else 'normal')
    ax.axhline(y_row, color=GRID, linewidth=0.8, xmin=0.02, xmax=0.99, zorder=0)

    for i in range(n_pts):
        x_pt = float(i + 1)
        color = BLUE if orig_cls[i] == 0 else RED
        if row == 0:
            c = plt.Circle((x_pt, y_row), R, color=color, zorder=3, lw=0)
            ax.add_patch(c)
            ax.text(x_pt, y_row, str(i + 1), color='white', fontsize=7.5,
                    ha='center', va='center', zorder=4, fontweight='bold')
        else:
            cnt = samples[row - 1][i]
            if cnt == 0:
                c = plt.Circle((x_pt, y_row), R, facecolor='none',
                               edgecolor=MUTED, linewidth=1.3, zorder=3)
                ax.add_patch(c)
                ax.text(x_pt, y_row, 'OOB', color=MUTED, fontsize=6.0,
                        ha='center', va='center', zorder=4)
            else:
                ec = GOLD if cnt > 1 else '#0f1117'
                lw = 2.2 if cnt > 1 else 0
                c = plt.Circle((x_pt, y_row), R, color=color, ec=ec, linewidth=lw, zorder=3)
                ax.add_patch(c)
                label = f'×{cnt}' if cnt > 1 else str(i + 1)
                ax.text(x_pt, y_row, label, color='white', fontsize=7.5,
                        ha='center', va='center', zorder=4, fontweight='bold')

# Legend
legend_items = [
    (1.5,  BLUE,  None,  None,  'Class A'),
    (3.2,  RED,   None,  None,  'Class B'),
    (5.0,  BLUE,  GOLD,  2.2,   'Duplicated (×N)'),
    (7.5,  None,  MUTED, 1.3,   'OOB (not sampled)'),
]
for lx, fc, ec, lw, label in legend_items:
    if fc:
        c = plt.Circle((lx, -0.48), 0.22, color=fc, ec=ec or '#0f1117',
                       linewidth=lw or 0, zorder=3)
    else:
        c = plt.Circle((lx, -0.48), 0.22, facecolor='none', edgecolor=ec,
                       linewidth=lw, zorder=3)
    ax.add_patch(c)
    ax.text(lx + 0.38, -0.48, label, color=MUTED, fontsize=8.0, va='center')

plt.tight_layout(pad=0.4)
fig.savefig(f'{OUT}/bag_bootstrap.png', dpi=140, bbox_inches='tight', facecolor=CARD)
plt.close()
print('bag_bootstrap.png ✓')

# ════════════════════════════════════════════
# IMAGE 2: Decision boundaries T = 1, 5, 20, 100
# ════════════════════════════════════════════
h = 0.04
x0_min, x0_max = X[:, 0].min() - 0.4, X[:, 0].max() + 0.4
x1_min, x1_max = X[:, 1].min() - 0.4, X[:, 1].max() + 0.4
xx, yy = np.meshgrid(np.arange(x0_min, x0_max, h),
                     np.arange(x1_min, x1_max, h))

T_vals = [1, 5, 20, 100]
fig, axes = plt.subplots(1, 4, figsize=(11.5, 2.9))

cmap_bg = ListedColormap(['#0d2547', '#3d1212'])

for ax, T in zip(axes, T_vals):
    if T == 1:
        model = DecisionTreeClassifier(max_depth=None, random_state=42)
        label = 'Single tree'
    else:
        model = BaggingClassifier(
            estimator=DecisionTreeClassifier(max_depth=None),
            n_estimators=T, bootstrap=True, random_state=42,
        )
        label = f'{T} trees'
    model.fit(X_tr, y_tr)
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    acc = model.score(X_te, y_te)

    ax.contourf(xx, yy, Z, cmap=cmap_bg, alpha=0.5)
    ax.contour(xx, yy, Z, colors=[GOLD], linewidths=[1.2])
    ax.scatter(X_tr[y_tr == 0, 0], X_tr[y_tr == 0, 1], c=BLUE, s=12, alpha=0.8, lw=0)
    ax.scatter(X_tr[y_tr == 1, 0], X_tr[y_tr == 1, 1], c=RED,  s=12, alpha=0.8, lw=0)
    ax.set_title(f'{label}  —  {acc:.0%} test', color=TEXT, fontsize=9, pad=5)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor(CARD)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID)

fig.patch.set_facecolor(BG)
fig.suptitle(
    'More trees → smoother boundary → variance reduces  (gold line = decision boundary)',
    color=MUTED, fontsize=8.5, y=0.01,
)
plt.tight_layout()
fig.savefig(f'{OUT}/bag_boundary.png', dpi=140, bbox_inches='tight', facecolor=BG)
plt.close()
print('bag_boundary.png ✓')

# ════════════════════════════════════════════
# IMAGE 3: Accuracy vs number of trees
# ════════════════════════════════════════════
single_test = [
    DecisionTreeClassifier(max_depth=None, random_state=s).fit(X_tr, y_tr).score(X_te, y_te)
    for s in range(50)
]
single_mean = np.mean(single_test)
single_std  = np.std(single_test)

T_range = np.arange(1, 51)
train_accs, test_accs, oob_accs = [], [], []

for T in T_range:
    bag = BaggingClassifier(
        estimator=DecisionTreeClassifier(max_depth=None),
        n_estimators=int(T),
        bootstrap=True,
        oob_score=(T >= 5),
        random_state=42,
    )
    bag.fit(X_tr, y_tr)
    train_accs.append(bag.score(X_tr, y_tr))
    test_accs.append(bag.score(X_te, y_te))
    oob_accs.append(bag.oob_score_ if T >= 5 else np.nan)

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.set_facecolor(CARD)

ax.axhspan(single_mean - single_std, single_mean + single_std,
           color=RED, alpha=0.10, label='_nolegend_')
ax.axhline(single_mean, color=RED, linewidth=1.5, linestyle='--', alpha=0.75,
           label=f'Avg single tree  ({single_mean:.0%} ± {single_std:.0%})')
ax.fill_between(T_range, [single_mean - single_std] * len(T_range),
                [single_mean + single_std] * len(T_range),
                color=RED, alpha=0.08)

ax.plot(T_range, train_accs, color=BLUE, linewidth=1.5, alpha=0.5, label='Ensemble train acc')
ax.plot(T_range, test_accs,  color=GREEN, linewidth=2.5, label='Ensemble test acc')
ax.plot(T_range, oob_accs,   color=GOLD, linewidth=2.0, linestyle=':', label='OOB estimate')

ax.set_xlabel('Number of trees')
ax.set_ylabel('Accuracy')
ax.set_ylim(0.60, 1.02)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
ax.grid(True, color=GRID, linewidth=0.8, alpha=0.7)
ax.legend(fontsize=8.5, facecolor=CARD, edgecolor=GRID, labelcolor=TEXT, loc='lower right')
ax.tick_params(colors=MUTED, labelsize=8)
for sp in ax.spines.values():
    sp.set_edgecolor(GRID)

fig.patch.set_facecolor(BG)
plt.tight_layout()
fig.savefig(f'{OUT}/bag_accuracy.png', dpi=140, bbox_inches='tight', facecolor=BG)
plt.close()
print('bag_accuracy.png ✓')

#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from sklearn.naive_bayes import GaussianNB

OUT = '../images'

# Light theme for the inline figure
BG    = '#f7f7fb'
CARD  = '#ffffff'
GRID  = '#d7dbe6'
BLUE  = '#2563eb'
RED   = '#dc2626'
INK   = '#1f2937'
MUTED = '#6b7280'

plt.rcParams.update({
    'figure.facecolor': BG,
    'axes.facecolor':   CARD,
    'axes.edgecolor':   GRID,
    'axes.labelcolor':  INK,
    'xtick.color':      MUTED,
    'ytick.color':      MUTED,
    'text.color':       INK,
    'grid.color':       GRID,
    'font.family':      'sans-serif',
    'font.size':        9,
})

rng = np.random.default_rng(7)

# Two classes whose TRUE distribution is correlated (tilted clouds).
n = 60
cov_true = np.array([[1.0, 0.75], [0.75, 1.0]])
L = np.linalg.cholesky(cov_true)
A = rng.standard_normal((n, 2)) @ L.T + np.array([2.2, 2.2])
B = rng.standard_normal((n, 2)) @ L.T + np.array([-2.2, -2.2])

X = np.vstack([A, B])
y = np.array([1] * n + [0] * n)

clf = GaussianNB()
clf.fit(X, y)

XLIM = (-6.0, 6.0)
YLIM = (-6.0, 6.0)

fig, ax = plt.subplots(figsize=(7, 7))
fig.patch.set_facecolor(BG)
ax.set_facecolor(CARD)

# Decision boundary / regions from the fitted Gaussian NB
xx, yy = np.meshgrid(np.linspace(*XLIM, 500), np.linspace(*YLIM, 500))
Z = clf.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5],
            colors=[RED, BLUE], alpha=0.06)
ax.contour(xx, yy, Z, levels=[0.5], colors=[INK], linewidths=[1.8])

# Axis-aligned ellipses: Gaussian NB models each class with DIAGONAL covariance,
# so the contours of equal density are aligned with the axes (no tilt).
colors = {0: RED, 1: BLUE}
for c in [0, 1]:
    mu = clf.theta_[c]
    var = clf.var_[c]
    sx, sy = np.sqrt(var)
    for k in [1.0, 2.0]:
        e = Ellipse(xy=mu, width=2 * k * sx, height=2 * k * sy,
                    angle=0.0, fill=False, edgecolor=colors[c],
                    lw=1.4, ls='--', alpha=0.9)
        ax.add_patch(e)
    ax.plot(mu[0], mu[1], marker='+', color=colors[c], ms=14, mew=2.5)

# Data points
ax.scatter(A[:, 0], A[:, 1], c=BLUE, s=34, zorder=3,
           edgecolors='white', linewidths=0.4)
ax.scatter(B[:, 0], B[:, 1], c=RED, s=34, zorder=3, marker='s',
           edgecolors='white', linewidths=0.4)

legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor=BLUE, ms=9,
           label=r'Class $A$ (true data is tilted/correlated)'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor=RED, ms=9,
           label=r'Class $B$'),
    Line2D([0], [0], color=BLUE, lw=1.4, ls='--',
           label='Modelled density (axis-aligned ellipse)'),
    Line2D([0], [0], color=INK, lw=1.8,
           label='Naive Bayes decision boundary'),
]
ax.legend(handles=legend_elements, fontsize=9, loc='upper left',
          framealpha=0.95, edgecolor=GRID, facecolor=CARD)

ax.set_xlim(*XLIM)
ax.set_ylim(*YLIM)
ax.set_xlabel('$x_1$', fontsize=11)
ax.set_ylabel('$x_2$', fontsize=11)
ax.set_aspect('equal')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.grid(True, alpha=0.4, linestyle=':')

plt.tight_layout()
plt.savefig(f'{OUT}/04_naive_bayes_geometry.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print('Saved 04_naive_bayes_geometry.png')

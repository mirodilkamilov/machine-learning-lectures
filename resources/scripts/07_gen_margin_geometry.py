#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = '../images'

BG    = '#f7f7fb'
CARD  = '#ffffff'
GRID  = '#d7dbe6'
BLUE  = '#2563eb'
RED   = '#dc2626'
INK   = '#1f2937'
MUTED = '#6b7280'
GREEN = '#059669'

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

# Worked-example dataset (Section 5 of the chapter).
pos = np.array([[3.0, 1.0], [3.0, -1.0], [5.0, 0.0]])   # label +1
neg = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 0.0]])  # label -1
# Optimal solution: w = (1, 0), b = -2  ->  boundary x1 = 2, margins at x1 = 1 and 3.
sv  = np.array([[3.0, 1.0], [3.0, -1.0], [1.0, 1.0], [1.0, -1.0]])

XLIM = (-2.0, 6.5)
YLIM = (-3.0, 3.0)

fig, ax = plt.subplots(figsize=(8, 5.2))
fig.patch.set_facecolor(BG)
ax.set_facecolor(CARD)

# Margin band (between x1 = 1 and x1 = 3) shaded faint.
ax.axvspan(1.0, 3.0, color=GREEN, alpha=0.06)

# Decision boundary x1 = 2 (solid) and the two margin lines (dashed).
ax.axvline(2.0, color=INK, lw=2.0)
ax.axvline(1.0, color=MUTED, lw=1.3, ls='--')
ax.axvline(3.0, color=MUTED, lw=1.3, ls='--')

# Circle the support vectors.
ax.scatter(sv[:, 0], sv[:, 1], s=420, facecolors='none',
           edgecolors=GREEN, linewidths=2.2, zorder=2)

# Data points.
ax.scatter(pos[:, 0], pos[:, 1], c=BLUE, s=120, zorder=3,
           edgecolors='white', linewidths=0.8)
ax.scatter(neg[:, 0], neg[:, 1], c=RED, s=120, marker='s', zorder=3,
           edgecolors='white', linewidths=0.8)

# Margin-width annotation (double-headed arrow across the band, at y = -2.2).
ax.annotate('', xy=(3.0, -2.4), xytext=(1.0, -2.4),
            arrowprops=dict(arrowstyle='<->', color=INK, lw=1.4))
ax.text(2.0, -2.7, r'margin $= 2/\|w\| = 2$', ha='center', va='top',
        fontsize=10, color=INK)

# w vector (points from the boundary into the positive region), drawn at y = 1.7.
ax.annotate('', xy=(3.0, 1.9), xytext=(2.0, 1.9),
            arrowprops=dict(arrowstyle='-|>', color=GREEN, lw=2.0))
ax.text(2.55, 2.2, r'$\mathbf{w}=(1,0)$', ha='center', va='bottom',
        fontsize=10, color=GREEN)

# Line labels.
ax.text(2.0, 2.85, r'$\mathbf{w}^\top\mathbf{x}+b=0$', ha='center',
        va='top', fontsize=9, color=INK)
ax.text(3.0, -1.75, r'$=+1$', ha='center', va='top', fontsize=8.5, color=MUTED)
ax.text(1.0, -1.75, r'$=-1$', ha='center', va='top', fontsize=8.5, color=MUTED)

legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor=BLUE, ms=11,
           label=r'Class $+1$'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor=RED, ms=10,
           label=r'Class $-1$'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='none',
           markeredgecolor=GREEN, markeredgewidth=2.0, ms=14,
           label='Support vector'),
    Line2D([0], [0], color=INK, lw=2.0, label='Decision boundary'),
    Line2D([0], [0], color=MUTED, lw=1.3, ls='--', label='Margin'),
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
ax.grid(True, alpha=0.35, linestyle=':')

plt.tight_layout()
plt.savefig(f'{OUT}/07_margin_geometry.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print('Saved 07_margin_geometry.png')

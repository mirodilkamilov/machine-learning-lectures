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

rng = np.random.default_rng(3)

# Two concentric rings: inner ring = class -1, outer ring = class +1.
def ring(r, n, jitter):
    t = rng.uniform(0, 2 * np.pi, n)
    rr = r + rng.normal(0, jitter, n)
    return np.column_stack([rr * np.cos(t), rr * np.sin(t)])

inner = ring(1.0, 60, 0.18)   # class -1
outer = ring(2.4, 90, 0.20)   # class +1

fig = plt.figure(figsize=(11.5, 5.2))
fig.patch.set_facecolor(BG)

# ---- Left: original 2D input space (not linearly separable) ----
ax1 = fig.add_subplot(1, 2, 1)
ax1.set_facecolor(CARD)
ax1.scatter(outer[:, 0], outer[:, 1], c=BLUE, s=28, edgecolors='white',
            linewidths=0.4, zorder=3)
ax1.scatter(inner[:, 0], inner[:, 1], c=RED, s=28, marker='s',
            edgecolors='white', linewidths=0.4, zorder=3)
ax1.set_title('Input space  $\\mathbf{x}=(x_1,x_2)$\nno straight line separates them',
              fontsize=10)
ax1.set_xlabel('$x_1$', fontsize=11)
ax1.set_ylabel('$x_2$', fontsize=11)
ax1.set_aspect('equal')
ax1.set_xlim(-3.2, 3.2)
ax1.set_ylim(-3.2, 3.2)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.grid(True, alpha=0.35, linestyle=':')

# ---- Right: lifted 3D feature space with z = x1^2 + x2^2 ----
ax2 = fig.add_subplot(1, 2, 2, projection='3d')
ax2.set_facecolor(CARD)

def lift(P):
    z = P[:, 0] ** 2 + P[:, 1] ** 2
    return P[:, 0], P[:, 1], z

ox, oy, oz = lift(outer)
ix, iy, iz = lift(inner)
ax2.scatter(ox, oy, oz, c=BLUE, s=26, depthshade=True)
ax2.scatter(ix, iy, iz, c=RED, s=26, marker='s', depthshade=True)

# Separating plane z = const sits between the two rings' radii^2.
zsep = (1.0 ** 2 + 2.4 ** 2) / 2.0
gx, gy = np.meshgrid(np.linspace(-3, 3, 8), np.linspace(-3, 3, 8))
ax2.plot_surface(gx, gy, np.full_like(gx, zsep), color=INK, alpha=0.18)

ax2.set_title('Feature space  $\\phi(\\mathbf{x})=(x_1,x_2,\\,x_1^2+x_2^2)$\n'
              'a flat plane now separates them', fontsize=10)
ax2.set_xlabel('$x_1$', fontsize=10)
ax2.set_ylabel('$x_2$', fontsize=10)
ax2.set_zlabel('$x_1^2+x_2^2$', fontsize=10)
ax2.view_init(elev=14, azim=-62)
ax2.xaxis.pane.set_facecolor(CARD)
ax2.yaxis.pane.set_facecolor(CARD)
ax2.zaxis.pane.set_facecolor(CARD)

legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor=BLUE, ms=9,
           label=r'Class $+1$ (outer ring)'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor=RED, ms=9,
           label=r'Class $-1$ (inner ring)'),
    Line2D([0], [0], color=INK, lw=6, alpha=0.3,
           label='Separating hyperplane'),
]
fig.legend(handles=legend_elements, fontsize=9, loc='lower center',
           ncol=3, framealpha=0.95, edgecolor=GRID, facecolor=CARD,
           bbox_to_anchor=(0.5, -0.02))

plt.tight_layout(rect=(0, 0.05, 1, 1))
plt.savefig(f'{OUT}/07_kernel_lift.png', dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print('Saved 07_kernel_lift.png')

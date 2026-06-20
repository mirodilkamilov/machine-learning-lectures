#!/usr/bin/env python3
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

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
    'font.size':        10,
})

np.random.seed(42)

def make_roc(auc_target, n=500):
    """Generate a smooth ROC curve with approximately the given AUC."""
    fpr = np.linspace(0, 1, n)
    # Power curve: tpr = fpr^k, where k controls AUC
    # AUC of fpr^k = 1/(k+1), so k = 1/AUC - 1
    k = 1.0 / auc_target - 1
    tpr = fpr ** k
    return fpr, tpr

fpr_random = np.array([0, 1])
tpr_random = np.array([0, 1])

fpr_good, tpr_good = make_roc(0.85)
fpr_ours, tpr_ours = make_roc(0.9835)

fig, ax = plt.subplots(figsize=(6, 5))
fig.patch.set_facecolor(BG)
ax.set_facecolor(CARD)

ax.plot(fpr_random, tpr_random, color=MUTED,  linewidth=1.5, linestyle='--', label='Random classifier (AUC = 0.50)')
ax.plot(fpr_good,   tpr_good,   color=GOLD,   linewidth=2,   label='Good classifier  (AUC = 0.85)')
ax.plot(fpr_ours,   tpr_ours,   color=GREEN,  linewidth=2,   label='Our classifier   (AUC = 0.98)')

ax.fill_between(fpr_ours, tpr_ours, alpha=0.07, color=GREEN)

ax.set_xlabel('False Positive Rate (FPR)', fontsize=10, color=MUTED)
ax.set_ylabel('True Positive Rate (TPR)', fontsize=10, color=MUTED)
ax.set_title('ROC Curves', fontsize=12, color=TEXT, pad=12)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.grid(True, linewidth=0.5, alpha=0.4)

ax.annotate('Perfect classifier\n(top-left corner)', xy=(0, 1), xytext=(0.15, 0.88),
            color=TEXT, fontsize=8.5,
            arrowprops=dict(arrowstyle='->', color=MUTED, lw=1))

legend = ax.legend(loc='lower right', framealpha=0.15,
                   edgecolor=GRID, labelcolor=TEXT, fontsize=9)

plt.tight_layout()
os.makedirs(OUT, exist_ok=True)
plt.savefig(os.path.join(OUT, '05_roc_curves.png'), dpi=150, bbox_inches='tight')
print("Saved 05_roc_curves.png")

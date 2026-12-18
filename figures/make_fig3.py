"""Figure 3 of the ASAME-X paper: unit-level error ratios behind the primary hypotheses.

Reads only the supplementary data files written by make_supplement.py from the frozen
confirmatory run (no model is trained):
    TableS1_synthetic_per_scenario.csv   (72 synthetic scenarios, errors averaged over 30 seeds)
    TableS2_real_per_dataset.csv         (15 real datasets, errors averaged over 30 seeds)

Usage:
    python make_fig3.py [folder_with_TableS1_S2] [output_folder]
Defaults: ../supplement  and  the folder of this script.
Output: Fig3_confirmatory.pdf and Fig3_confirmatory.png (300 dpi).

Panels
    (a) H1  NN-ASAME-X / NN-ASAME,  MAE against f0, 24 strongly skewed scenarios
    (b) H3  NN-ASAME-X / NN-Huber,  MAE against f0, 42 symmetric scenarios (margin 1.05)
    (c) H4  NN-ASAME-X / NN-ASAME,  MAE against f0, 8 left-skewed scenarios
    (d) H5  residual hybrid ASAME-X / residual hybrid MSE, test MAE, 15 real datasets
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'supplement')
OUT = sys.argv[2] if len(sys.argv) > 2 else HERE
NI_MARGIN = 0.05

s1 = pd.read_csv(os.path.join(SRC, 'TableS1_synthetic_per_scenario.csv')).set_index('scenario')
s2 = pd.read_csv(os.path.join(SRC, 'TableS2_real_per_dataset.csv')).set_index('scenario')

def strip(idx, wrap=False):
    out = []
    for i in idx:
        i = i[2:] if i[:2] in ('C_', 'R_') else i
        if wrap and len(i) > 24:              # wrap long dataset names after an underscore
            k = i.rfind('_', 0, 24)
            i = i[:k + 1] + '\n' + i[k + 1:]
        out.append(i)
    return out

panels = [
    ('(a)', 'H1', s1.loc[s1.group.isin(['strong_right', 'strong_left']), 'ratio_X_vs_ASAME'],
     r'MAE$_{f_0}$ ratio, NN ASAME-X / NN ASAME', False),
    ('(b)', 'H3', s1.loc[s1.group == 'symmetric', 'ratio_X_vs_Huber'],
     r'MAE$_{f_0}$ ratio, NN ASAME-X / NN Huber', True),
    ('(c)', 'H4', s1.loc[s1.group == 'strong_left', 'ratio_X_vs_ASAME'],
     r'MAE$_{f_0}$ ratio, NN ASAME-X / NN ASAME', False),
    ('(d)', 'H5', s2['ratio_H5'],
     'MAE ratio, Hybrid ASAME-X / Hybrid MSE', False),
]
expected = {'H1': 24, 'H3': 42, 'H4': 8, 'H5': 15}
for _, h, r, _, _ in panels:
    assert len(r) == expected[h], f'{h}: {len(r)} units, expected {expected[h]}'

plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'savefig.bbox': 'tight'})
fig = plt.figure(figsize=(9.0, 11.5))
gs = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 0.8], hspace=0.22, wspace=0.6)
for k, (lab, h, r, xlabel, ni) in enumerate(panels):
    ax = fig.add_subplot(gs[k // 2, k % 2])
    r = r.sort_values()                    # smallest ratio at the bottom
    y = np.arange(len(r))
    ax.scatter(r.values, y, color='k', s=12, zorder=3)
    ax.axvline(1, color='0.5', ls='--', lw=1)
    if ni:
        ax.axvline(1 + NI_MARGIN, color='tab:red', ls=':', lw=1)
    ax.set_yticks(y); ax.set_yticklabels(strip(r.index, wrap=(h == 'H5')), fontsize=7)
    ax.set_ylim(-0.8, len(r) - 0.2)
    ax.set_xlabel(xlabel); ax.set_title(h)
    ax.text(-0.02, 1.01, lab, transform=ax.transAxes, ha='right', va='bottom', fontweight='bold', fontsize=11)

fig.savefig(os.path.join(OUT, 'Fig3_confirmatory.pdf'))
fig.savefig(os.path.join(OUT, 'Fig3_confirmatory.png'), dpi=300)

# consistency check with the manuscript (geometric-mean ratios R, Table 5)
for _, h, r, _, _ in panels:
    print(f'{h}: n = {len(r):2d}, R = {np.exp(np.log(r).mean()):.3f}, ASAME-X better in {(r < 1).sum()}/{len(r)}')

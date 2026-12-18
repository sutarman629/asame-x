"""Build the supplementary tables and Figure S1 for the ASAME-X paper.

Run from the folder that contains asame_v6_results_full/ (e.g. ~/ASAME_V5_p0):
    python make_supplement.py
Reads only files written by the confirmatory notebook; trains nothing.
Output: asame_v6_results_full/supplement/  and  supplement_asame_x.zip
"""
import os, re, shutil, sys
import numpy as np, pandas as pd

OUT = sys.argv[1] if len(sys.argv) > 1 else 'asame_v6_results_full'
TAB = os.path.join(OUT, 'tables')
SUP = os.path.join(OUT, 'supplement')
os.makedirs(SUP, exist_ok=True)

res = pd.read_csv(os.path.join(OUT, 'all_results.csv'))
nb = pd.read_csv(os.path.join(TAB, 'secondary_per_scenario_NB.csv'))

def nb_cols(H, tag):
    d = nb[nb.H == H].set_index('scenario')[['p_nb', 'p_nb_holm']]
    return d.rename(columns={'p_nb': f'p_NB_{tag}', 'p_nb_holm': f'p_NB_holm_{tag}'})

# ---------------- Table S1: synthetic scenarios (72) ----------------
NN = ['NN_ASAME_X', 'NN_ASAME', 'NN_ASAME_sym', 'NN_L1', 'NN_Huber', 'NN_Tukey', 'NN_MSE']
syn = res[res.kind == 'synthetic']
m = syn.groupby(['scenario', 'method'])['MAE_f0'].mean().unstack()[NN]
info = syn.groupby('scenario')[['group']].first()
parts = m.index.to_series().str.extract(r'^C_(?P<noise>.+)_(?P<hetero>hom|het)_n(?P<n_train>\d+)$')
S1 = info.join(parts)
for c in NN:
    S1['MAEf0_' + c.replace('NN_', '')] = m[c]
S1['ratio_X_vs_ASAME'] = m.NN_ASAME_X / m.NN_ASAME
S1['ratio_X_vs_ASAME_sym'] = m.NN_ASAME_X / m.NN_ASAME_sym
S1['ratio_X_vs_L1'] = m.NN_ASAME_X / m.NN_L1
S1['ratio_X_vs_Huber'] = m.NN_ASAME_X / m.NN_Huber
S1 = S1.join(nb_cols('H1', 'vs_ASAME')).join(nb_cols('H2', 'vs_L1')).join(nb_cols('H3', 'vs_Huber'))
order = {'strong_right': 0, 'strong_left': 1, 'moderate': 2, 'symmetric': 3, 'contam': 4}
S1 = S1.assign(_o=S1.group.map(order), n_train=S1.n_train.astype(int)) \
       .sort_values(['_o', 'noise', 'hetero', 'n_train']).drop(columns='_o')
S1.reset_index().to_csv(os.path.join(SUP, 'TableS1_synthetic_per_scenario.csv'), index=False, float_format='%.6g')

# ---------------- Table S2: real datasets (15) ----------------
RM = ['Hyb_Resid_ASAME_X', 'Hyb_Resid_MSE', 'Hyb_Resid_L1', 'GBM_L1', 'GBM_L2', 'NN_ASAME_X', 'NN_L1', 'NN_MSE']
real = res[res.kind == 'real']
r = real.groupby(['scenario', 'method'])['MAE'].mean().unstack()[RM]
S2 = pd.DataFrame(index=r.index)
for c in RM:
    S2['MAE_' + c] = r[c]
S2['ratio_H5'] = r.Hyb_Resid_ASAME_X / r.Hyb_Resid_MSE
S2['ratio_vs_ResidL1'] = r.Hyb_Resid_ASAME_X / r.Hyb_Resid_L1
S2['ratio_vs_GBM_L1'] = r.Hyb_Resid_ASAME_X / r.GBM_L1
S2 = S2.join(nb_cols('H5', 'H5')).sort_values('ratio_H5')
S2.reset_index().to_csv(os.path.join(SUP, 'TableS2_real_per_dataset.csv'), index=False, float_format='%.6g')

# ---------------- Table S3: all methods, all units ----------------
src = os.path.join(TAB, 'summary_all.csv')
if os.path.exists(src):
    shutil.copy(src, os.path.join(SUP, 'TableS3_all_methods_all_units.csv'))

# ---------------- Figure S2: H2, ASAME-X / L1 ----------------
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'savefig.bbox': 'tight'})
h2 = S1[S1.group.isin(['strong_right', 'strong_left'])]
lr = np.log(h2.ratio_X_vs_L1).sort_values()
lab = [s.replace('C_', '').replace('_', ' ') for s in lr.index]
fig, ax = plt.subplots(figsize=(4.6, 0.22 * len(lr) + 1))
ax.axvline(1, color='0.5', ls='--', lw=1)
ax.axvline(1.05, color='tab:red', ls=':', lw=1)
ax.scatter(np.exp(lr.values), range(len(lr)), color='k', s=14, zorder=3)
ax.set_yticks(range(len(lr))); ax.set_yticklabels(lab, fontsize=7)
ax.set_xlabel('MAE against $f_0$: NN-ASAME-X / NN-L1')
for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
fig.savefig(os.path.join(SUP, 'FigS2_H2.pdf')); fig.savefig(os.path.join(SUP, 'FigS2_H2.png'), dpi=300)
plt.close(fig)

# ---------------- Checks against the manuscript ----------------
def R(x): return float(np.exp(np.log(x).mean()))
chk = [('H1 R (0.790)', R(S1.loc[S1.group.isin(['strong_right', 'strong_left']), 'ratio_X_vs_ASAME'])),
       ('H2 R (0.995)', R(h2.ratio_X_vs_L1)), ('H2 n_better (18)', int((h2.ratio_X_vs_L1 < 1).sum())),
       ('H3 R (1.004)', R(S1.loc[S1.group == 'symmetric', 'ratio_X_vs_Huber'])),
       ('H5 R (0.981)', R(S2.ratio_H5)), ('n synthetic (72)', len(S1)), ('n real (15)', len(S2))]
print('\n'.join(f'{k:20s} {v:.4f}' if isinstance(v, float) else f'{k:20s} {v}' for k, v in chk))
print('\nH2 scenario ratios (worse than L1):')
print(h2.loc[h2.ratio_X_vs_L1 > 1, ['ratio_X_vs_L1', 'p_NB_vs_L1']].round(4).to_string())
print('\nTable S2 (real data):')
print(S2[['ratio_H5', 'p_NB_H5', 'p_NB_holm_H5', 'ratio_vs_ResidL1', 'ratio_vs_GBM_L1']].round(4).to_string())

zp = shutil.make_archive('supplement_asame_x', 'zip', SUP)
print('\nFiles:', sorted(os.listdir(SUP)))
print('ZIP  :', os.path.abspath(zp))

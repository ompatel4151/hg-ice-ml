"""Ridge regression coefficients over 1000 bootstrap resamples (Table S9) and the
Hg charge vs ΔG analysis within each family (new Fig. 3).

Run from the repository root:  python ridge_and_charge.py
Outputs: figures/"""
import json, os, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

nb = json.load(open('02_validation_and_robustness.ipynb'))
exec(next(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code' and 'STEP 0' in ''.join(c['source'])), globals())
OUT = 'figures'
os.makedirs(OUT, exist_ok=True)
n = len(y_dG)

# ---- 1) Ridge |coef| bootstrap ranks ----
GROUPS = {'Oxygen / halide-only': ['n_O', 'is_dihalide', 'has_halide_only'],
          'Halogen identity': ['n_Cl', 'n_Br', 'n_I', 'n_halogens'],
          'Nitrogen / isomer': ['n_N', 'has_NO2', 'has_ONO', 'is_syn', 'is_anti'],
          'Hydrogen': ['n_H', 'has_OH', 'has_O2H']}
fi = {f: i for i, f in enumerate(feat_names)}
rng = np.random.default_rng(42)
coefs, top3, grp_first = [], np.zeros(len(feat_names)), {g: 0 for g in GROUPS}
B = 1000
for b in range(B):
    idx = rng.integers(0, n, n)
    Xs = StandardScaler().fit_transform(X[idx]); Xs = np.nan_to_num(Xs)
    c = np.abs(Ridge(alpha=1.0).fit(Xs, y_dG[idx]).coef_)
    coefs.append(c)
    top3[np.argsort(-c)[:3]] += 1
    gs = {g: c[[fi[f] for f in fs]].sum() for g, fs in GROUPS.items()}
    grp_first[max(gs, key=gs.get)] += 1
coefs = np.array(coefs)
full = np.abs(Ridge(alpha=1.0).fit(np.nan_to_num(StandardScaler().fit_transform(X)), y_dG).coef_)
tab = pd.DataFrame({'Descriptor': feat_names, 'Full-data |coef| (eV)': full.round(3),
                    'Bootstrap mean |coef|': coefs.mean(0).round(3), 'Top-3 (%)': (100 * top3 / B).round(1)}
                   ).sort_values('Full-data |coef| (eV)', ascending=False)
tab.to_csv(f'{OUT}/table_ridge_coef_bootstrap.csv', index=False)
print(tab.to_string(index=False))
print('group ranked first (%):', {g: round(100 * v / B, 1) for g, v in grp_first.items()})

# ---- 2) Hg charge vs dG within families ----
q, g = df['Delta_C'].values, df['Delta_G'].values
fam = df['Family'].values
sub = np.array(['syn' if s.startswith('syn') else 'anti' if s.startswith('anti') else '' for s in df['Species']])
print('\nall species: r = %.3f, R2 = %.3f' % (pearsonr(q, g)[0], pearsonr(q, g)[0] ** 2))
rows = []
for f_ in pd.unique(fam):
    m = fam == f_
    groups = [('syn', m & (sub == 'syn')), ('anti', m & (sub == 'anti'))] if f_ == 'Nitrite isomers' else [('', m)]
    for tag, mm in groups:
        r, p = pearsonr(q[mm], g[mm])
        rows.append((f_ + (' (' + tag + ')' if tag else ''), mm.sum(), round(r, 2), round(p, 3)))
print(pd.DataFrame(rows, columns=['family', 'n', 'r', 'p']).to_string(index=False))
dq, dg = q.copy(), g.copy()
for f_ in pd.unique(fam):
    m = fam == f_
    dq[m] -= q[m].mean(); dg[m] -= g[m].mean()
r_all, p_all = pearsonr(dq, dg)
mo = fam != 'Oxyhalides'
r_no, p_no = pearsonr(dq[mo], dg[mo])
print('within-family pooled: all r=%.2f p=%.1e; without oxyhalides r=%.2f p=%.1e' % (r_all, p_all, r_no, p_no))

# new Fig. 3
plt.rcParams.update({'font.size': 14, 'axes.labelsize': 16, 'legend.fontsize': 12})
cols = dict(zip(pd.unique(fam), plt.cm.tab10.colors))
fig, ax = plt.subplots(figsize=(10.5, 6))
for f_ in pd.unique(fam):
    m = fam == f_
    ax.scatter(q[m], g[m], s=70, color=cols[f_], label=f_, edgecolor='k', lw=0.5, zorder=3)
    if f_ != 'Oxyhalides':
        for tag in (['syn', 'anti'] if f_ == 'Nitrite isomers' else ['']):
            mm = m & (sub == tag) if tag else m
            a, b0 = np.polyfit(q[mm], g[mm], 1); xx = np.linspace(q[mm].min(), q[mm].max(), 10)
            ax.plot(xx, a * xx + b0, color=cols[f_], lw=1.5)
a, b0 = np.polyfit(q, g, 1); xx = np.linspace(q.min(), q.max(), 10)
ax.plot(xx, a * xx + b0, 'k--', lw=1.2, label='All species (R² = %.3f)' % pearsonr(q, g)[0] ** 2)
ax.set_xlabel('Bader charge on Hg in the adsorbed species, $q_{Hg}$ (e)'); ax.set_ylabel('ΔG (eV)')
ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), frameon=False); fig.tight_layout()
fig.savefig(f'{OUT}/Fig3_charge_by_family.png', dpi=300); print('saved Fig3')

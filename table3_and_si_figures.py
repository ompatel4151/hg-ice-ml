"""Revised Table 3 (scaler fitted inside each LOO fold, bootstrap SDs, family-mean baseline,
GPR with isotropic and ARD kernels) and Figs S3 and S6.

Run from the repository root:  python table3_and_si_figures.py
Outputs: figures/"""
import json, os, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

nb = json.load(open('02_validation_and_robustness.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
exec(next(c for c in cells if 'STEP 0' in c), globals())
OUT = 'figures'
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 13, 'axes.labelsize': 15, 'xtick.labelsize': 13, 'ytick.labelsize': 13,
                     'legend.fontsize': 12})
from sklearn.base import clone
from sklearn.model_selection import LeaveOneOut
from scipy.stats import pearsonr, norm
n = len(y_dG)

def loo(model, XX, y):
    p = np.zeros(n)
    for tr, te in LeaveOneOut().split(XX):
        p[te] = make_pipeline(StandardScaler(), clone(model)).fit(XX[tr], y[tr]).predict(XX[te])
    return p
def boot_sd(y, p, n_boot=10000, seed=42):          # same as notebook Step 7
    idx = np.random.default_rng(seed).integers(0, n, (n_boot, n))
    r2 = np.array([r2_score(y[i], p[i]) for i in idx])
    rmse = np.array([np.sqrt(mean_squared_error(y[i], p[i])) for i in idx])
    return r2.std(), rmse.std()
def family_mean(y):
    return np.array([y[(families == families[i]) & (np.arange(n) != i)].mean() for i in range(n)])
def gpr(ard):
    kern = ConstantKernel(1.0) * RBF(np.ones(X.shape[1]) if ard else 1.0, length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(0.1)
    return GaussianProcessRegressor(kern, n_restarts_optimizer=5, normalize_y=True, random_state=0)

# ---- new Table 3: LOO with the scaler inside each fold, SD from 10,000 bootstrap resamples ----
models = [('Random Forest', RandomForestRegressor(n_estimators=500, random_state=42)),
          ('Gradient Boosting', GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=42)),
          ('Ridge Regression', Ridge(alpha=1.0)),
          ('GPR (isotropic kernel)', gpr(False)), ('GPR (ARD kernel)', gpr(True))]
rows, preds = [], {}
for name, m in models + [('Family-mean baseline', None)]:
    row = {'Model': name}
    for tgt, y in [('dG', y_dG), ('Eads', y_Eads)]:
        p = family_mean(y) if m is None else loo(m, X, y)
        preds[(name, tgt)] = p
        r2sd, rmsesd = boot_sd(y, p)
        row[f'R2 {tgt}'] = f'{r2_score(y, p):.3f} ± {r2sd:.3f}'
        row[f'RMSE {tgt}'] = f'{np.sqrt(mean_squared_error(y, p)):.3f} ± {rmsesd:.3f} eV'
    rows.append(row)
t3 = pd.DataFrame(rows); t3.to_csv(f'{OUT}/table3_new.csv', index=False); print(t3.to_string(index=False))

# largest Ridge LOO residuals (checks the residual sentence in Section 3.3)
res = pd.Series(np.abs(y_dG - preds[('Ridge Regression', 'dG')]), index=species).sort_values(ascending=False)
print('\nLargest Ridge LOO |residuals| (eV):'); print(res.head(6).round(2).to_string())
print(pd.DataFrame({'res': res, 'fam': [get_family(s) for s in res.index]}).groupby('fam')['res'].mean().round(3).sort_values())

# ---- Figure S6: GPR LOO prediction with 95% interval for every species ----
mu, sd = np.zeros(n), np.zeros(n)
for tr, te in LeaveOneOut().split(X):
    sc = StandardScaler().fit(X[tr]); g = gpr(False).fit(sc.transform(X[tr]), y_dG[tr])
    mu[te], sd[te] = g.predict(sc.transform(X[te]), return_std=True)
order = np.argsort(y_dG)
fig, ax = plt.subplots(figsize=(13, 6.5))
xs = np.arange(n)
for fam in FAMILIES:
    m = families[order] == fam
    ax.errorbar(xs[m], mu[order][m], yerr=1.96 * sd[order][m], fmt=FAM_MARKERS[fam], color=FAM_COLORS[fam],
                ms=9, mec='black', mew=0.6, capsize=3, lw=1.2, label=fam)
ax.scatter(xs, y_dG[order], marker='_', s=260, color='black', lw=2.5, zorder=5, label='DFT value')
ax.set_xticks(xs); ax.set_xticklabels(species[order], rotation=90)
ax.set_ylabel(r'$\Delta G$ (eV)'); ax.legend(ncol=4, loc='upper left', fontsize=11.5)
ax.set_title('GPR leave-one-out predictions with 95% intervals (isotropic kernel)', fontsize=14)
fig.tight_layout(); fig.savefig(f'{OUT}/FigS6_GPR_per_species.png', dpi=300, facecolor='white'); plt.close(fig)
print('\nGPR LOO sd range %.3f–%.3f eV' % (sd.min(), sd.max()))

# ---- Figure S3: ΔG − Eads correction vs molar mass ----
mass = {'Hg': 200.59, 'Cl': 35.45, 'Br': 79.90, 'I': 126.90, 'O': 16.00, 'N': 14.01, 'H': 1.008}
M = np.array([sum(mass[e] * k for e, k in count_atoms(s).items()) for s in species])
corr = y_dG - y_Eads
nH = feature_df['n_H'].values
fig, ax = plt.subplots(figsize=(7.5, 5.8))
for fam in FAMILIES:
    m = families == fam
    ax.scatter(M[m], corr[m], s=90, marker=FAM_MARKERS[fam], color=FAM_COLORS[fam], edgecolor='black', lw=0.6, label=fam)
r, pv = pearsonr(M, corr)
ax.set_xlabel('Molar mass (g mol$^{-1}$)'); ax.set_ylabel(r'$\Delta G - E_{ads}$ (eV)')
ax.set_title(f'r = {r:.2f} (p = {pv:.1g})', fontsize=14); ax.legend(fontsize=11)
fig.tight_layout(); fig.savefig(f'{OUT}/FigS3_correction_vs_mass.png', dpi=300, facecolor='white'); plt.close(fig)
for lab, v in [('molar mass', M), ('n_H', nH), ('E_ads', y_Eads)]:
    r, pv = pearsonr(v, corr); print(f'correction vs {lab}: r = {r:+.2f}, p = {pv:.2g}')
print('ΔG range %.2f to %.2f' % (y_dG.min(), y_dG.max()))

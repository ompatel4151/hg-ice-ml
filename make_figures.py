"""Main-text figures of the revised manuscript (Figs 1, 4, 5, 7, 9 and Fig. S1).
Reuses the data cell of 02_validation_and_robustness.ipynb and the bootstrap results it saves
(results/bootstrap_importances.npz), so run that notebook first.

Run from the repository root:  python make_figures.py
Outputs: figures/"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import seaborn as sns

# ---- data, descriptors, families: exactly the notebook's Step 0 cell ----
nb = json.load(open('02_validation_and_robustness.ipynb'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
exec(next(c for c in cells if 'STEP 0' in c), globals())

OUT = 'figures'
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 13, 'axes.labelsize': 15, 'axes.titlesize': 15,
                     'xtick.labelsize': 13, 'ytick.labelsize': 13, 'legend.fontsize': 12})
def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('saved', name)
def panel_label(ax, lab, x=-0.12):
    ax.text(x, 1.03, f'({lab})', transform=ax.transAxes, fontweight='bold', fontsize=16, ha='right')

# =====================================================================
# Figure 4: LOFO (stacked vertically)
# =====================================================================
from sklearn.base import clone
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import r2_score

def lofo_predict(model, y):
    p = np.zeros(len(y))
    for tr, te in LeaveOneGroupOut().split(X, y, families):
        p[te] = make_pipeline(StandardScaler(), clone(model)).fit(X[tr], y[tr]).predict(X[te])
    return p

preds = {'Ridge': lofo_predict(Ridge(alpha=1.0), y_dG),
         'Random Forest': lofo_predict(RandomForestRegressor(n_estimators=500, random_state=42), y_dG)}
lofo = pd.read_csv('results/table_LOFO_per_family.csv')

fig, axes = plt.subplots(3, 1, figsize=(6.5, 17), gridspec_kw={'height_ratios': [1, 1, 0.85]})
lims = [y_dG.min() - 0.25, y_dG.max() + 0.25]
for ax, name in zip(axes[:2], preds):
    p = preds[name]
    for fam in FAMILIES:
        m = families == fam
        ax.scatter(y_dG[m], p[m], s=90, marker=FAM_MARKERS[fam], color=FAM_COLORS[fam],
                   edgecolor='black', linewidth=0.6, label=fam, zorder=3)
    ax.plot(lims, lims, 'k--', lw=1)
    ax.set_xlim(lims); ax.set_ylim(lims); ax.set_aspect('equal')
    ax.set_xlabel(r'DFT $\Delta G$ (eV)'); ax.set_ylabel(r'LOFO predicted $\Delta G$ (eV)')
    ax.set_title(f'{name}  (LOFO $R^2$ = {r2_score(y_dG, p):.2f})')
axes[0].legend(loc='lower center', bbox_to_anchor=(0.5, 1.10), ncol=3, fontsize=11, columnspacing=0.8, handletextpad=0.3)
t = lofo[(lofo.Target == 'ΔG') & (lofo['Held-out family'] != 'All (pooled)')]
sns.barplot(data=t, x='Held-out family', y='MAE', hue='Model', ax=axes[2],
            palette=['#2E7D32', '#F9A825', '#1565C0', '#6A1B9A', '#9E9E9E'])
axes[2].set_xlabel(''); axes[2].set_ylabel('MAE on held-out family (eV)')
plt.setp(axes[2].get_xticklabels(), rotation=30, ha='right')
axes[2].legend(title=None, fontsize=11.5)
for ax, lab in zip(axes, 'abc'):
    panel_label(ax, lab, x=-0.16)
fig.tight_layout(h_pad=2.5)
save(fig, 'Fig4_LOFO.png')

# =====================================================================
# Figure 5 and Figure S1: bootstrap importance (stacked vertically)
# =====================================================================
d = np.load('results/bootstrap_importances.npz', allow_pickle=True)
shap_imp, perm_imp, mdi_imp, shap_full = d['shap'], d['perm'], d['mdi'], d['shap_full']
from scipy.stats import rankdata
k = X.shape[1]
OUT = 'results'   # stability_table writes its CSV here, as in the notebook
exec(next(c for c in cells if 'def stability_table' in c).split('# Overall agreement')[0], globals())
OUT = 'figures'

def importance_panels(imp, ranks, table, xlabel, fname, ref=None):
    order = table['Descriptor'].tolist()
    oi = [feat_names.index(x) for x in order]
    imp = imp[np.isfinite(imp[:, 0])]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.5, 15))
    long = pd.DataFrame(imp[:, oi], columns=order).melt(var_name='Descriptor', value_name='imp')
    sns.boxplot(data=long, y='Descriptor', x='imp', ax=a1, color='#9ECAE1', fliersize=2, linewidth=1)
    if ref is not None:
        a1.scatter(ref[oi], range(len(oi)), marker='D', color='#B22222', s=45, zorder=5,
                   label='Model on all 27 species')
        a1.legend(loc='lower right')
    a1.set_xlabel(xlabel); a1.set_ylabel('')
    freq = np.vstack([np.bincount(np.clip(np.round(ranks[:, i]).astype(int), 1, k), minlength=k + 1)[1:]
                      for i in oi]) / len(ranks) * 100
    sns.heatmap(freq, ax=a2, cmap='Blues', vmin=0, vmax=max(50, freq.max()),
                cbar_kws={'label': '% of resamples'}, xticklabels=range(1, k + 1), yticklabels=order,
                linewidths=0.3, linecolor='white')
    a2.set_xlabel('Rank (1 = most important)'); a2.set_ylabel('')
    a2.figure.axes[-1].yaxis.label.set_size(15)
    for ax, lab in zip((a1, a2), 'ab'):
        panel_label(ax, lab, x=-0.30)
    fig.tight_layout(h_pad=3)
    save(fig, fname)

importance_panels(shap_imp, rank_sets['SHAP'], tables['SHAP'], 'Mean |SHAP value| (eV)',
                  'Fig5_SHAP_bootstrap.png', ref=shap_full)
importance_panels(perm_imp, rank_sets['Permutation (OOB)'], tables['Permutation (OOB)'],
                  r'Decrease in out-of-bag $R^2$ when permuted', 'FigS1_permutation_bootstrap.png')

# =====================================================================
# Figure 9: Ward dendrogram (same as before, larger fonts)
# =====================================================================
from scipy.cluster.hierarchy import linkage, dendrogram
keep = [c for c in feat_names if feature_df[c].std() > 0]
Xd = StandardScaler().fit_transform(feature_df[keep].values)
Z = linkage(Xd, method='ward')
fig, ax = plt.subplots(figsize=(13, 6.5))
cut6 = (Z[-6, 2] + Z[-5, 2]) / 2          # height that gives six clusters (as discussed in the text)
from scipy.cluster.hierarchy import set_link_color_palette
set_link_color_palette(['#333333'])
dendrogram(Z, labels=species, ax=ax, leaf_rotation=90, leaf_font_size=13,
           color_threshold=cut6, above_threshold_color='#AAAAAA')
set_link_color_palette(None)
ax.axhline(cut6, color='#B22222', ls='--', lw=1.5)
ax.text(ax.get_xlim()[0] + 5, cut6 + 0.25, 'cut giving 6 clusters', color='#B22222', fontsize=13, va='bottom')
for lbl in ax.get_xticklabels():
    lbl.set_color(FAM_COLORS[get_family(lbl.get_text())])
ax.set_ylabel('Ward distance (descriptor space)'); ax.set_ylim(0, 18.5)
ax.grid(axis='x', visible=False)
ax.legend(handles=[plt.Line2D([], [], color=FAM_COLORS[f], marker='s', ms=11, ls='', label=f) for f in FAMILIES],
          ncol=3, loc='upper right', fontsize=12.5)
fig.tight_layout()
save(fig, 'Fig9_dendrogram.png')

# =====================================================================
# Figure 1: workflow (redrawn with the real descriptor names)
# =====================================================================
def box(ax, x, y, w, h, color, title, lines, tsize=15, lsize=12.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2',
                                fc=color, ec='none'))
    n = len(lines)
    ty = y + h - 2.6 if n else y + h / 2
    ax.text(x + w / 2, ty, title, ha='center', va='center', color='white', fontsize=tsize, fontweight='bold')
    for i, line in enumerate(lines):
        ax.text(x + w / 2, ty - 3.0 - i * 2.6, line, ha='center', va='center', color='white', fontsize=lsize)
def arrow(ax, x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='-|>', color='#444444', lw=1.8, mutation_scale=18))

fig, ax = plt.subplots(figsize=(13, 10.5))
ax.set_xlim(0, 103); ax.set_ylim(2, 100); ax.axis('off')
GREEN, PURPLE, BLUE, ORANGE, GOLD = '#1B7F4E', '#4B3A9C', '#1F5F8B', '#B5541C', '#A07D10'

box(ax, 30, 90, 40, 8, GREEN, 'DFT dataset (published)', [r'27 Hg(II) species on ice-Ih:  $\Delta G$,  $E_{ads}$,  $\Delta C$'])
arrow(ax, 50, 89.3, 50, 86.2)
box(ax, 8, 69, 84, 16.5, PURPLE, '15 molecular descriptors from species formulae',
    ['Counts:  n_Cl, n_Br, n_I, n_O, n_N, n_H, n_halogens',
     'Indicators:  has_OH, has_O2H, has_NO2, has_ONO, is_syn, is_anti,',
     'is_dihalide, has_halide_only',
     'Standardized (scaler fitted inside each training fold)'])
ax.text(50, 64.6, 'Supervised models', ha='center', fontsize=13.5, style='italic', color='#333333')
models = [('Random Forest', '500 trees'), ('Gradient Boosting', '200 trees, depth 3'),
          ('Ridge regression', r'L2 penalty, $\alpha$ = 1'), ('Gaussian process', 'const. × RBF + white noise')]
mx = [3, 27.5, 52, 76.5]
for x, (t_, s_) in zip(mx, models):
    arrow(ax, x + 10.5, 68.3, x + 10.5, 62.2)
    box(ax, x, 53.5, 21, 8, BLUE, t_, [s_], tsize=14, lsize=11.5)
# outputs
box(ax, 2, 25, 30, 17, ORANGE, 'Interpretability (RF)',
    ['1000 bootstrap resamples:', 'SHAP, out-of-bag permutation,', 'impurity importance;', 'grouped SHAP'])
box(ax, 35, 25, 30, 17, ORANGE, 'Prediction and generalization',
    ['All four models', 'Leave-one-out (27 folds)', 'Leave-one-family-out (6 families)', 'R², RMSE, MAE vs mean baseline'])
box(ax, 68, 25, 30, 17, ORANGE, 'Uncertainty (GPR)',
    ['95% prediction intervals', 'Calibration (LOO)', 'Isotropic vs ARD kernel', 'Descriptor degeneracy'])
arrow(ax, 13.5, 52.8, 13.5, 43.0)                       # RF -> interpretability
for x in mx:                                             # all models -> prediction
    arrow(ax, x + 10.5, 52.8, 50 + (x + 10.5 - 50) * 0.25, 43.0)
arrow(ax, 87, 52.8, 87, 43.0)                            # GPR -> uncertainty
box(ax, 18, 5, 64, 10, GOLD, 'Unsupervised analysis (descriptors only, no targets)',
    ['PCA, Ward clustering, adjusted Rand index vs families',
     r'$\Delta G$ used only afterwards for interpretation (Kruskal-Wallis)'])
ax.plot([92.4, 101.5, 101.5], [77, 77, 10], color='#444444', lw=1.8)   # descriptors -> unsupervised
arrow(ax, 101.5, 10, 82.5, 10)
save(fig, 'Fig1_workflow.png')

# =====================================================================
# Figure 7: descriptor degeneracy (real descriptor values from the notebook)
# =====================================================================
pairs = [('BrHgClO', 'BrHgOCl'), ('BrHgBrO', 'BrHgOBr'), ('BrHgIO', 'BrHgOI')]
names = [s for p in pairs for s in p]
dG = df.set_index('Species').loc[names, 'Delta_G'].values
F = feature_df.set_index(species).loc[names]
assert all((F.loc[a] == F.loc[b]).all() for a, b in pairs)
show = [c for c in feat_names if F[c].any()] + ['others (11)']
M = np.column_stack([F[[c for c in feat_names if F[c].any()]].values, np.zeros(len(names))])

fig = plt.figure(figsize=(13, 6))
gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.25)
a = fig.add_subplot(gs[0]); a.grid(False)
a.imshow(np.where(M > 0, 1, 0), cmap=matplotlib.colors.ListedColormap(['#F2F2F2', '#9ECAE1']), aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        a.text(j, i, '0' if j == M.shape[1] - 1 else f'{int(M[i, j])}', ha='center', va='center', fontsize=14)
    a.text(M.shape[1] - 0.2, i, f'   ΔG = {dG[i]:.2f} eV', ha='left', va='center', fontsize=14)
for i, (pa, pb) in enumerate(pairs):
    diff = abs(dG[2 * i] - dG[2 * i + 1])
    a.text(M.shape[1] + 2.6, 2 * i + 0.5, f'Δ = {diff:.2f} eV', ha='left', va='center', fontsize=14,
           color='#B22222' if diff > 0.5 else '#333333', fontweight='bold')
    if i: a.axhline(2 * i - 0.5, color='black', lw=1.5)
a.set_xticks(range(len(show))); a.set_xticklabels(show, rotation=40, ha='right')
a.set_yticks(range(len(names))); a.set_yticklabels(names, fontsize=14)
a.set_xlim(-0.5, M.shape[1] + 4.6)
for s in a.spines.values(): s.set_visible(False)
a.tick_params(length=0)
a.set_title('Identical descriptor vectors, different ΔG', fontsize=15, pad=12)
panel_label(a, 'A', x=-0.02)

b = fig.add_subplot(gs[1]); b.set_xlim(0, 100); b.set_ylim(0, 100); b.axis('off')
steps = [('Same descriptor vector', '#1F5F8B'), ('Any model (RF, Ridge, GPR, ...)', '#1B7F4E'),
         ('Same predicted ΔG for both', '#1F5F8B')]
for i, (txt, col) in enumerate(steps):
    yb = 82 - i * 20
    b.add_patch(FancyBboxPatch((2, yb), 96, 11, boxstyle='round,pad=0.3,rounding_size=2', fc=col, ec='none'))
    b.text(50, yb + 5.5, txt, ha='center', va='center', color='white', fontsize=14, fontweight='bold')
    if i < 2: arrow(b, 50, yb - 0.5, 50, yb - 8)
b.add_patch(FancyBboxPatch((2, 2), 96, 33, boxstyle='round,pad=0.3,rounding_size=2', fc='#FBE3E3', ec='#B22222', lw=1.5))
arrow(b, 50, 41.5, 50, 36)
b.text(50, 29.5, 'Not encoded in the descriptors', ha='center', fontsize=14, fontweight='bold')
for i, s in enumerate(['Hg–X–O vs Hg–O–X connectivity', 'Adsorption geometry', 'Hydrogen-bond network']):
    b.text(8, 21.5 - i * 7, '•  ' + s, ha='left', va='center', fontsize=13.5)
b.set_title('Why prediction errors occur', fontsize=15, pad=12)
panel_label(b, 'B', x=0.0)
save(fig, 'Fig7_descriptor_degeneracy.png')

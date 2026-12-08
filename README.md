# Hg(II) adsorption on ice: interpretable machine learning

Code and data for the paper

> P. Balachander, O. R. Patel, M. F. Kabir and A. Asaduzzaman, *Interpretable Machine Learning Reveals
> Descriptor-Property Relationships and Generalization Limits in Hg(II) Adsorption on Ice Surfaces* (submitted).

The DFT data (27 Hg(II) species on the basal (0001) surface of ice Ih) were published in
L. Vogelsong, J. D. Fuentes and A. Asaduzzaman, *J. Phys. Chem. C* **2023**, 127, 2657–2665,
[doi:10.1021/acs.jpcc.2c07879](https://doi.org/10.1021/acs.jpcc.2c07879). Details of the DFT calculations are given there.

## Contents

| Path | What it is |
|---|---|
| `data/Mercury_Ice-Surface.xlsx` | Original data file (charge on Hg, adsorption energy, adsorption free energy) read by the notebooks |
| `data/hg_ice_dataset.csv` | Same data as a tidy table: species, family, E_ads (eV), ΔG (eV), Bader charge on Hg (e) |
| `data/descriptors.csv` | The 15 composition descriptors for each species (definitions in Table S3 of the SI) |
| `01_adsorption_analysis.ipynb` | Descriptors, RF / GB / ridge models with leave-one-out validation, SHAP, permutation importance, GPR with calibration, clustering. Writes its figures and `mercury_ice_ML_results.csv` (GPR predictions and uncertainties per species) to `results/` |
| `02_validation_and_robustness.ipynb` | Leave-one-family-out validation, 1000-resample bootstrap of SHAP / permutation / impurity importance, descriptor-only PCA and clustering, correlated descriptors, y-randomization, E_ads vs descriptor-only prediction, GPR kernels, prospective predictions. Writes to `results/` |
| `table3_and_si_figures.py` | Table 3 (scaler fitted inside each LOO fold, bootstrap SDs, family-mean baseline, isotropic and ARD GPR) and Figs S3, S6. Writes to `figures/` |
| `ridge_and_charge.py` | Ridge coefficients over 1000 bootstrap resamples (Table S9) and Hg charge vs ΔG within each family (Fig. 3). Writes to `figures/` |
| `make_figures.py` | Figs 1, 4, 5, 7, 9 and S1 as they appear in the paper. Writes to `figures/` |
| `results/`, `figures/` | Outputs of the runs above, included so the numbers can be checked without re-running |

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

jupyter nbconvert --to notebook --execute --inplace 01_adsorption_analysis.ipynb
jupyter nbconvert --to notebook --execute --inplace 02_validation_and_robustness.ipynb
python table3_and_si_figures.py
python ridge_and_charge.py
python make_figures.py             # needs results/bootstrap_importances.npz from notebook 02
```

Run everything from the repository root. The notebooks find the data file in `data/` automatically.
The full run takes about 20 minutes on a laptop, most of it in the 1000-resample bootstrap of notebook 02.
All random seeds are fixed (42 unless stated otherwise), so the numbers are reproducible with the
package versions in `requirements.txt` (Python 3.14, scikit-learn 1.6.1).

## Where the numbers in the paper come from

| Paper | File |
|---|---|
| Table 2 (ΔG − E_ads by family), Fig. 2 | `01_adsorption_analysis.ipynb` |
| Fig. 3 (Hg charge vs ΔG by family), Table S9 | `ridge_and_charge.py` → `figures/Fig3_charge_by_family.png`, `figures/table_ridge_coef_bootstrap.csv` |
| Table 3 (LOO performance) | `table3_and_si_figures.py` → `figures/table3_new.csv` |
| Table 4, Table S4 (leave-one-family-out) | `results/table_LOO_vs_LOFO.csv`, `results/table_LOFO_per_family.csv` |
| Table S5, Table S6 (bootstrap importance) | `results/table_feature_stability.csv`, `results/table_grouped_SHAP.csv` |
| Table S8 (prospective predictions) | `results/table_prospective_predictions.csv` |
| Figs 1, 4, 5, 7, 9, S1 | `make_figures.py` → `figures/` |
| Fig. 6 (GPR calibration), Fig. 8 (PCA), Figs S4, S5, S7, S8 | `results/figR11_GPR_calibration.png`, `results/figR5_PCA_scores_descriptors_only.png`, `results/figR10_y_randomization.png`, `results/figR9_grouped_SHAP.png`, `results/figR6_PCA_loadings.png`, `results/figR8_clustered_heatmap.png` |
| Figs S3, S6 | `table3_and_si_figures.py` → `figures/` |

## Notes on the data

- The charge table in the Excel file spells eight species differently from the energy tables
  (`ClHgBr` = `BrHgCl`, `IHgCl` = `ClHgI`, `syn-/anti-XHgONO` = `syn-/anti-XHgNO2`). The notebooks map these
  names onto one spelling (`SPECIES_ALIASES` in notebook 02); the CSV files use the energy-table names.
- Because of that mapping, the `has_ONO` descriptor is 0 for every species, and two descriptor pairs are
  identical for these 27 species (`is_dihalide` = `has_halide_only`, `n_N` = `has_NO2`).
- Three oxyhalide pairs (BrHgClO/BrHgOCl, BrHgBrO/BrHgOBr, BrHgIO/BrHgOI) have identical descriptor vectors;
  see Section 3.5 of the paper.

## Licence and citation

Code: MIT licence (see `LICENSE`). Data: CC BY 4.0, citing the paper and the original DFT study above.
Citation metadata is in `CITATION.cff`; the archived version of this repository has the DOI
`10.5281/zenodo.XXXXXXX`.

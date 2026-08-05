# TM-Cluster-ML

A leakage-controlled machine-learning benchmark for the relative stability of
transition-metal nanoclusters (Fe, Co, Ni, Ru, Rh, Pd, Os, Ir, Pt; N ≤ 55), built on the
Quantum Cluster Database.

Everything in the paper — every table and every figure — is produced by **one notebook**:

```
tm-cluster-ml-full-pipeline.ipynb
```

---

## Run it in one click

1. Go to [kaggle.com](https://www.kaggle.com) → **Create → New Notebook** → **File → Import Notebook**, and upload `tm-cluster-ml-full-pipeline.ipynb`.
2. Click **+ Add Input → Datasets**, and add `Data9M.csv`. Any folder under `/kaggle/input/` works — the notebook searches for the file itself.
3. Open **Settings → Accelerator** and choose **GPU T4 × 1**.
4. Press **Run All**.

That's it. No paths to edit, no arguments to pass, no other files needed.

If you don't have `Data9M.csv` as a Kaggle dataset yet: **Datasets → New Dataset**, drag
the file in, publish it (private is fine), then add it in step 2.

### Try a 15-minute test run first

In the first cell, set:

```python
QUICK = True
```

This exercises every code path with reduced epochs and seeds. When it finishes cleanly,
set it back to `QUICK = False` for the reportable run.

---

## What comes out

Results are written to `/kaggle/working/RESULTS/` and zipped to
`/kaggle/working/RESULTS.zip`, which you can download from the **Output** tab.

```
RESULTS/
├── Tables/     26 CSV files
└── Figures/    12 figures, 300 dpi PNG + vector PDF
```

The last cell prints a manifest mapping every output file to the table or figure it
feeds in the manuscript.

**Runtime:** about 4 hours on a T4. The leave-one-element-out section writes its results
to disk after every fold and resumes from them, so if the session times out you just
re-run and it picks up where it stopped.

---

## What the pipeline does

| Section | What it computes |
|---|---|
| 1–3 | Data loading, 15 physical descriptors, validation against ideal geometries |
| 4–5 | Leakage quantification; isomer-similarity audit |
| 6–8 | Target triviality, feature ablation, permutation importance, LightGBM hyper-parameter search, repeated cross-validation |
| 9–11 | Three graph networks (SchNet with a learned Z embedding, SchNet with a fixed physical element vector, equivariant PaiNN-lite), hyper-parameter search, multi-seed evaluation |
| 12–13 | Leave-one-element-out for all five model variants, data-scaling curves, few-shot transfer |
| 14–16 | Optional pre-trained foundation MLIP baseline, computational cost, structural analysis |
| 17 | All figures and the output manifest |

Two switches in the first cell:

```python
RUN_GNN        = True    # sections 9-13 (needs the GPU)
RUN_FOUNDATION = False   # section 14; set True and turn Internet ON for MACE-MP-0
```

---

## Headline result

Leave-one-element-out, identical leakage controls, identical training protocol:

| Model | metals with R² > 0 |
|---|---|
| LightGBM + 15 descriptors | **7 of 9** |
| LightGBM, element-blind (geometry only) | 5 of 9 |
| SchNet, **learned** atom-type embedding | **1 of 9** |
| SchNet, **fixed physical element vector** | **6 of 9** |
| PaiNN-lite (equivariant, fixed vector) | 5 of 9 |

Under leave-one-element-out, a learned embedding row for the held-out element is never
updated during training, so the network is scored with that element at its random
initialisation. Replacing the embedding with tabulated element properties fixes most of
that — but hand-designed descriptors still transfer best, and a descriptor model given
no chemical information at all still beats the learned-embedding network.

---

## Requirements

Everything is pre-installed on Kaggle except `ruptures`, which the notebook installs
itself. To run locally you need Python 3.10+, `numpy`, `pandas`, `scipy`,
`scikit-learn`, `lightgbm`, `matplotlib`, `ruptures`, and `torch` (with CUDA for the
network sections).

## Data

Structures and DFT energies come from the
[Quantum Cluster Database](https://muellergroup.jhu.edu/qcd/) (Johns Hopkins
University). `Data9M.csv` is an export of the nine monometallic transition-metal
subsets with N ≤ 55; no structures were re-optimised in this work.

## Citation

Manuscript under review at *Computational and Theoretical Chemistry*
(COMPTC-D-26-01385). Citation details and a Zenodo DOI will be added on acceptance.

## Contact

Ali A. Khairbek — alikhairbek@gmail.com

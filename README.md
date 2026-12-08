# TM-Cluster-ML

Code and data for the article

> **Energy Prediction for Pre-Optimized Transition-Metal Nanocluster Isomers (N ≤ 55): Physical Descriptors, Not Learned Element Embeddings, Enable Cross-Chemistry Transfer in a Leakage-Controlled Benchmark**
> A. A. Khairbek, R. Thomas, A. Y. A. Alzahrani, M. Alkafafy and S. F. Mahmoud

**The whole study is produced by one notebook from one data file.** Nothing else is needed.

| File | What it is |
|---|---|
| `tm-cluster-ml-full-pipeline.ipynb` | the complete pipeline: 26 code cells, no manual steps |
| `Data9M.csv` | the input: 8,955 DFT-relaxed structures of bare Fe, Co, Ni, Ru, Rh, Pd, Os, Ir and Pt clusters (3–55 atoms), exported from the Quantum Cluster Database |
| `requirements.txt` | packages for a run outside Kaggle |
| `results/` | the result tables of the run reported in the article (CSV), for readers who do not want to wait for a GPU run |

Running the notebook recomputes everything from `Data9M.csv`: the fifteen structural descriptors, every table of the article and of its Supporting Information, the per-structure predictions, and every figure. The figures are written by the notebook and are not stored in this repository.

---

## Run it on Kaggle (no installation)

1. On [kaggle.com](https://www.kaggle.com): **Create → New Notebook → File → Import Notebook**, and upload `tm-cluster-ml-full-pipeline.ipynb`.
2. **+ Add Input**, and upload `Data9M.csv` as a new dataset (or create it first under **Datasets → New Dataset**). Any dataset name works; the notebook finds the file by itself.
3. **Settings → Accelerator → GPU T4 x1**.
4. **Run All**.

The results appear in `/kaggle/working/RESULTS/` and as `/kaggle/working/RESULTS.zip` (Output tab):

```
RESULTS/
├── Tables/        41 CSV tables + 2 JSON files
├── Figures/       14 figures, PNG (300 dpi) and PDF
└── Predictions/   per-structure predictions of every model (NPZ)
```

The last cell prints which table or figure of the article each file feeds.

**Run time:** 4 h 06 min on one Tesla T4 for the run reported in the article, of which 3 h 29 min are network training. The descriptor side alone (`RUN_GNN = False`) needs no GPU and takes roughly 40 minutes. The leave-one-element-out cell saves its results after every fold, so an interrupted session continues where it stopped when the notebook is run again.

Switches in the first cell:

```python
QUICK          = False   # True: a short test run with fewer repeats and epochs
RUN_GNN        = True    # False: descriptor models only (no GPU needed)
RUN_FOUNDATION = False   # True: optional zero-shot test of a pre-trained potential (needs Internet; not used in the article)
```

## Run it on your own machine

```bash
pip install -r requirements.txt
TMC_DATA=Data9M.csv TMC_OUT=RESULTS jupyter nbconvert --to notebook --execute --inplace tm-cluster-ml-full-pipeline.ipynb
```

`TMC_DATA` is the path of the data file and `TMC_OUT` the output folder. A CUDA GPU is used when PyTorch finds one.

---

## What the notebook does

| Cells | Content |
|---|---|
| 1–5 | settings, data loading, the 15 structural descriptors and their validation on ideal geometries |
| 6 | leakage control: variance decomposition, random against set-grouped splits, isomer-similarity audit |
| 7–8 | feature ablation with within-set and between-set R², two definitions of feature importance, isomer-pair ordering, LightGBM hyper-parameter search |
| 9–13 | three graph neural networks (SchNet with a learned element embedding, SchNet with a fixed physical element vector, equivariant PaiNN-lite) and their hyper-parameter search |
| 14–16 | all models on identical splits; leave-one-element-out for five model variants with transfer diagnostics, including the structurally similar clusters of different metals recorded by the database; data-scaling curves |
| 17–20 | few-shot transfer, structural analysis (planar-to-compact onset, structural families, magic sizes), computational cost, optional pre-trained potential |
| 21–26 | all figures and the list of outputs |

## Main results (`results/Tables`)

Target: energy of each isomer above the minimum of its (element, size) set, per atom. All splits keep whole (element, size) sets together.

- The total energy per atom is reproduced by a two-parameter fit without machine learning (R² = 0.993), so it is not used as a target.
- A random split inflates R² from 0.755 to 0.883; the inflation lies entirely in the variance between sets.
- Fifteen structural descriptors raise the geometry-only R² from 0.48 (coarse scalars) to 0.67, and the within-set R² from 0.07 to 0.51.

| Model | R², same three test splits | RMSE (eV/atom) | MAE (eV/atom) | Unseen metals with R² > 0 | Median R², unseen metal |
|---|---|---|---|---|---|
| LightGBM + descriptors, all features | 0.763 ± 0.037 | 0.052 | 0.032 | 7 of 9 | +0.55 |
| LightGBM + descriptors, geometry only (element-blind) | 0.685 ± 0.021 | 0.060 | 0.038 | 5 of 9 | +0.10 |
| SchNet-Zemb (learned element embedding) | 0.592 ± 0.139 | 0.068 | 0.037 | 0 of 9 | −1.63 |
| SchNet-chem (fixed physical element vector) | 0.629 ± 0.130 | 0.065 | 0.037 | 6 of 9 | +0.14 |
| PaiNN-lite (equivariant, fixed physical element vector) | 0.710 ± 0.040 | 0.057 | 0.033 | 6 of 9 | +0.45 |

Leave-one-element-out R² (model trained on the other eight metals):

| Held-out metal | Descriptors, all features | Descriptors, geometry only | SchNet-Zemb | SchNet-chem | PaiNN-lite |
|---|---|---|---|---|---|
| Fe | +0.21 | +0.10 | −0.78 | −0.06 | −0.07 |
| Co | −5.86 | −0.41 | −6.02 | −39.60 | −8.19 |
| Ni | +0.26 | −0.93 | −22.68 | +0.14 | +0.45 |
| Ru | +0.62 | +0.65 | −1.63 | +0.56 | +0.61 |
| Rh | +0.56 | +0.42 | −6.70 | +0.65 | +0.73 |
| Pd | +0.55 | −0.37 | −0.28 | +0.09 | −0.15 |
| Os | +0.67 | +0.64 | −0.01 | +0.68 | +0.69 |
| Ir | +0.61 | +0.59 | −0.38 | +0.52 | +0.62 |
| Pt | −0.52 | −0.51 | −2.66 | −0.32 | +0.12 |

Few-shot repair of the two failures of the descriptor model: Co recovers from R² = −2.83 to 0.57 with ten Co structures; Pt stays at 0.28 with 200.

## Reproducibility

- **Descriptor models** are deterministic (LightGBM in deterministic mode, fixed seeds). Their tables were identical in two executions on different machines.
- **Networks** use fixed seeds, but GPU training is not bit-reproducible, and the differences propagate into early stopping and into the hyper-parameter choice. Two independent executions reproduce the in-distribution means to within 0.01 and the number of unseen metals with R² > 0 to within one, while individual leave-one-element-out folds can change strongly. `results/earlier_execution/` holds the network tables of the earlier execution (5 August 2026, same GPU model) that is compared with the reported one in the Supporting Information.
- `results/run_info.json` records the hardware, the run time and the package versions of the reported run.
- `results/Tables/T_structural_counterparts.csv` was evaluated after the reported run, from the data file and the predictions that the run saved, with the block that now closes cell 15 of the notebook. The descriptor model is deterministic, so a new run writes the same table.

## Data

`Data9M.csv` is an export of the [Quantum Cluster Database](https://muellergroup.jhu.edu/qcd/) restricted to the nine metals and to N ≤ 55; no structure was re-optimised. Columns: `cluster_id`, `element_symbol`, `n_atoms`, `energy_dft` (eV), `energy_relative` (eV, above the lowest isomer of the same element and size), `homo_lumo_gap`, `magnetic_moment`, `n_val_electrons`, `energy_n_minus_one`, `energy_n_plus_one`, `similar_structures`, `references`, `structure_xyz`, `structure_poscar_format`.

If you use the data, please cite the database:
S. Manna, Y. Wang, A. Hernandez, P. Lile, S. Liu, T. Mueller, *A database of low-energy atomically precise nanoclusters*, Sci. Data 10 (2023) 308. https://doi.org/10.1038/s41597-023-02200-4

## Contact

Ali A. Khairbek (alikhairbek@gmail.com) · Renjith Thomas (renjith@sbcollege.ac.in)

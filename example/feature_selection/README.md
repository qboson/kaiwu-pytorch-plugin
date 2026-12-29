# Feature selection for PyTorch models (AIFS)

[简体中文](README_ZH.md)

`FeatureSelectionWrapper` maintains a binary mask over the input features. PyTorch trains the model weights. Every `mask_update_epochs` epochs, the solver updates the mask with a target of `cardinality_k` selected features (weighted by `cardinality_penalty`). It also supports optional AIFS stability options—a learned replacement vector (`learnable_replacement=True`), derivative EMA smoothing (`ema_decay`), per-update flip caps (`max_support_changes`), `"full"` / `"diagonal"` / `"first_order"` curvature modes, and finite-precision split SA (`solver="split_sa"`). Call `selected_indices()` after training to retrieve the selected indices.

Alternating Ising Feature Selection (AIFS) uses the gradient and Hessian of the task loss with respect to the mask to build a quadratic approximation. The solver updates the mask by solving a quadratic unconstrained binary optimization (QUBO) problem that includes a penalty for deviating from the target feature count.

![Training and QUBO mask-update sequence for FeatureSelectionWrapper](feature-selection-sequence.svg)

## Selection stability on CPU

Run `python example/feature_selection/selection_stability.py` after installing KPP.
This example uses `local_search` and synthetic observations. It needs no license
activation, hardware quota or additional packages.

Four channels compete for two slots. Probes 0 and 1 measure the same room
with independent noise. Channel 2 measures the outside temperature and
channel 3 is unrelated noise. The target depends on both temperatures.

Each of 32 bootstrap draws resamples the same 256 training rows. The script
fits a ridge readout on that draw. AIFS selects a pair on 64 fixed calibration rows.
The six-pair check scores every pair with the same frozen weights. The
correlation baseline ranks individual columns on the training draw alone.
It can spend both slots on the room. Count how often the pair covers both
signals, even if the room probe changes.

Only after selection, each distinct pair is refitted on the full training set.
The report averages its mean squared error on 512 new rows by selection
frequency. Keeping all four channels gives an unconstrained reference.

The last two lines replay a deliberately difficult case (seed 4056). Only
the calibration set changes, from all 64 rows to the first four. The script
counts exact matches with the six-pair check and reports signal coverage
separately. Two methods can disagree on the pair and both miss the outside
signal. Try another seed in `calibration_check` to see how the outcome varies.

## Run the CIM examples

From the repository root, install the dependencies with `python -m pip install . -r requirements/requirements_example.txt`. Both scripts submit jobs to a coherent Ising machine (CIM). Set `KAIWU_PROJECT_NO` in the script to a project number with available quota. To initialize the SDK license from the environment, set both `LICENSE_USER_ID` and `LICENSE_SDK_CODE`.

| Run from the repository root | Task |
| --- | --- |
| `python example/feature_selection/linear_regression_solvers.py` | Compare mean squared error and selected features for local search, simulated annealing (SA), and CIM on the same synthetic regression dataset. |
| `python example/feature_selection/neural_network_kaiwu_cim.py` | Select features with CIM for a CNN, an RNN, and an LSTM. Each run reports classification loss, accuracy, and selected indices. |

Compare `selected_features` with the known `signal_features` to see which inputs the mask recovered. Both scripts compute the reported metrics on the training data.

## AIFS results on single-cell omics

The AAAI-accepted paper *Large-Scale Feature Selection with a Coherent Ising Machine: Methods and Applications to Single-Cell Omics Data* introduces Alternating Ising Feature Selection (AIFS). AIFS fits the predictor with the mask fixed, then holds the weights fixed and updates the mask using SA or CIM. The benchmarks below come from the paper’s single-cell datasets, while the KPP scripts above use synthetic data. Full benchmark code and prepared data are available in the [AIFS repository](https://github.com/bingozhyr/AIFS) and on [Zenodo](https://doi.org/10.5281/zenodo.25151160).

### Prediction with approximately ten genes

| Task and metric (higher is better) | AIFS–SA | AIFS–CIM | Baseline |
| --- | --- | --- | --- |
| CBMC protein prediction from RNA, held-out R² averaged over 13 protein markers | 0.5105 ± 0.0066 (9.2 genes) | 0.5105 ± 0.0066 (9.2 genes) | Lasso scored 0.3131, rising to 0.4839 after refitting on its selected genes. |
| Baron pancreas cell typing, donor-held-out macro-F1 | 0.7249 ± 0.0182 (8.67 genes) | 0.7166 ± 0.0662 (9.33 genes) | Refitting on ten mRMR-selected genes gave 0.7211 ± 0.0763. |

Gene counts in parentheses are averages across folds. The two solvers achieved the same mean R² on CBMC. All three pancreas classifiers had mean macro-F1 scores near 0.72.

### QUBO solve time

![Median SA and CIM solve times for CBMC and pancreas on a logarithmic scale](qubo-solve-time.png)

| Task | Median SA time | Median CIM time | SA / CIM |
| --- | ---: | ---: | ---: |
| CBMC protein prediction | 117.17 ms | 1.029 ms | 113.9× |
| Pancreas cell typing | 400.51 ms | 2.637 ms | 151.9× |

**CIM’s measured advantage was in the QUBO solve that updates the feature mask.** SA used 32 reads per call and was timed from the start of the first read to the first visit to the best state found during that call. CIM returned 512 samples per call and reported device computation time. Both measurements exclude network transfer, queueing, curvature estimation, and postprocessing.

### Mouse-brain spatial expression reconstruction with approximately 200 genes

| Method | Mean gene count | MSE (lower is better) | R² (higher is better) |
| --- | ---: | ---: | ---: |
| AIFS–SA (full precision) | 201.0 | 0.8336 ± 0.0071 | 0.4241 ± 0.0049 |
| AIFS–SA (14-bit precision) | 200.8 | 0.8288 ± 0.0077 | 0.4275 ± 0.0053 |
| STG | 204.0 | 0.8494 ± 0.0025 | 0.4133 ± 0.0017 |
| ReconST | 204.2 | 0.8709 ± 0.0117 | 0.3984 ± 0.0081 |
| LassoNet | 214.6 | 1.2346 ± 0.0319 | 0.1472 ± 0.0220 |
| Highly variable genes (HVG) | 200.0 | 1.0814 ± 0.0105 | 0.2530 ± 0.0072 |

On the external MERFISH dataset (1,122 shared features), 14-bit AIFS–SA (precision adaptation and variable splitting, `--backend split_sa` in the AIFS repository) achieved the lowest mean reconstruction error. For full-precision AIFS–SA, the selected genes had a spatial autocorrelation (Moran’s I) of 0.1973, compared with 0.1918 for LassoNet and 0.1305 for HVG. Full-precision AIFS–SA explained the most variance at the subclass, supertype, and cluster levels. HVG led at the broader class level (Tables 1 and 2 of the paper).

### Differences in the AIFS repository

KPP’s `FeatureSelectionWrapper` is a general-purpose PyTorch wrapper that already includes the core AIFS mask-update mechanisms (`learnable_replacement`, `cardinality_penalty`, `ema_decay`, `max_support_changes`, chunked `"full"` / `"diagonal"` / `"first_order"` curvature, and `solver="split_sa"`). The standalone [AIFS repository](https://github.com/bingozhyr/AIFS) packages the full paper benchmarks and differs in three main ways:

- **Task-specific training pipelines**: Provides dedicated analytical-curvature solvers and best-objective checkpointing for generalized linear models (`aifs glm`), plus a three-stage pretrain–alternate–fixed-support training runner for neural reconstruction (`aifs neural`).
- **Bundled solver runtime**: Targets Linux x86-64 with Python 3.11 and bundles Kaiwu CPU FastSA, so local full-precision (`--backend sa`) and 14-bit split SA (`--backend split_sa`) run without separate Kaiwu SDK installation or activation; optional physical CIM for linear `aifs_l0` runs via `--backend cim --allow-cloud` (`KAIWU_PROJECT_NO`, plus `KAIWU_USER_ID` and `KAIWU_SDK_CODE` when authorizing).
- **Benchmarks, baselines, and worked runs**: Pairs the [Zenodo data archive](https://doi.org/10.5281/zenodo.25151160) (`aifs-paper-data-1.1.0.tar.gz`) with five 5-fold regression/classification benchmarks, a 5-fold neural reconstruction benchmark, baseline methods (Lasso, mRMR, HC, FAE, STG, ReconST, LassoNet, HVG), and three recorded single-fold examples with offline re-plotting (`aifs-example --render-only`).

## Related work

Wei et al. encoded feature–label association and feature redundancy as a QUBO, selected features with a CIM, and evaluated them with XGBoost. The examples in this directory update the mask during PyTorch training. [A versatile coherent Ising computing platform](https://www.nature.com/articles/s41377-025-02178-1)

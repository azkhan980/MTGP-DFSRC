# MTGP-DFSRC

**Multitask Genetic Programming for Dynamic Feature Selection and Rule Construction in Imbalanced Environments**

Reference implementation and experiment pipeline for the MTGP-DFSRC paper (Azeem Ahmed Khan, MSc Data Science, University of East London).

The method evolves, for several related imbalanced classification tasks at once, a *binary feature mask* and a *symbolic decision rule* (a GP syntax tree). Tasks exchange sub-trees through multifactorial evolution, controlled by the random mating probability `rmp`.

> No benchmark results are bundled with this repository. Every number is produced by running `experiments.py` on data you supply (see [Datasets](#datasets)).

---

## What is implemented (paper → code)

| Paper | Code |
|---|---|
| §3.1 bi-level chromosome: mask `m ∈ {0,1}^D` + variable-depth tree | `dual_chromosome.py` |
| §3.1 function set `{+, −, ×, ÷safe, If-Then-Else, log(\|·\|+ε), Sigmoid}`, ephemeral constants | `dual_chromosome.py` (vectorised NumPy primitives) |
| §3.2 factorial ranks, skill factor `τ = argmin rank`, scalar fitness `1/rank` | `mtgp.py` (`assign_ranks`, `run_mtgp`) |
| §3.2 assortative mating: same skill factor → crossover; different → crossover with prob. `rmp`, otherwise intra-task mutation; offspring imitate a parent's task | `operators.py`, `mtgp.py` |
| §3.3 fitness `J = w1·Fβ + w2·(1 − ‖m‖₁/D) − w3·Depth/Depth_max` (β = 2; 0.7/0.2/0.1; Depth_max = 10) | `fitness.py` |
| §6.2 baselines: LogReg-L1, RF+SHAP, XGBoost+SMOTE, single-task GP | `baselines.py`, `experiments.py` |
| §6.6 print the evolved rules (`python export_rules.py --dataset synthetic`) | `export_rules.py` |
| §7 30 runs, PR-AUC, F2, Wilcoxon signed-rank, feature reduction, rmp ablation, convergence | `experiments.py` |

The fitness is a **weighted sum** (a single scalar `J`), not a Pareto ranking. Pareto/NSGA-II selection is future work.

## Install

```bash
git clone https://github.com/azkhan980/MTGP-DFSRC-Multitask-Genetic-Programming.git
cd MTGP-DFSRC-Multitask-Genetic-Programming
pip install -r requirements.txt
python -m pytest tests          # 15 tests, a few seconds
```

Tested on Python 3.13 (DEAP 1.4, scikit-learn 1.9, XGBoost 3.4, SHAP 0.54).

## Quick demo

```bash
python main.py
```

Evolves rules on a small drifting synthetic stream and prints the rules with held-out PR-AUC / F2.

## Datasets

Real datasets are not redistributed. Download them and place the CSVs in `data/`:

| name | expected file | target | notes |
|---|---|---|---|
| `credit_card` | `data/creditcard.csv` | `Class` | ULB credit-card fraud data (Kaggle); rows ordered by `Time` |
| `bank_churn` | `data/Churn_Modelling.csv` | `Exited` | bank customer churn data (Kaggle); ID/name columns dropped, categoricals one-hot encoded; has no time column, so windows follow file order |
| `synthetic` | generated | – | drifting stream, 1:50 imbalance, 100 features, label noise (configurable) |

Any other CSV can be added in `data_generator.py` (`PRESETS`). A missing file raises a clear error; datasets are never silently substituted. The actual feature counts and imbalance ratios are written to `results/dataset_stats.csv` — use those numbers for the dataset table in the paper.

## Run the experiments

```bash
# everything on the synthetic stream, 30 runs, 4 worker processes
python experiments.py --datasets synthetic --runs 30 --jobs 4 --out results/

# real data + rmp ablation / convergence on the first dataset listed
python experiments.py --datasets credit_card bank_churn synthetic \
    --runs 30 --jobs 4 --ablation --out results/
```

Useful flags: `--pop 100 --gens 100 --tasks 3 --target-f2 0.80 --max-train-rows 20000`.

Outputs in `results/`:

| file | content |
|---|---|
| `dataset_stats.csv` | samples, features, positives, imbalance ratio |
| `runs.csv` | every (dataset, run, task, method) result |
| `summary.csv` | mean ± std over runs of PR-AUC, F2, feature reduction, runtime |
| `wilcoxon.csv` | paired Wilcoxon signed-rank test of MTGP-DFSRC vs each other method (per dataset, PR-AUC and F2) |
| `ablation.csv`, `ablation_runs.csv` | generations to the target F2 and final PR-AUC for `rmp ∈ {0, 0.15, 0.30, 0.60}` |
| `convergence.csv` | mean best training F2 per generation for each `rmp` |

## Evaluation protocol (read before quoting numbers)

* **Tasks.** Each dataset is cut into `--tasks` consecutive windows (default 3). Each window is one task with its own stratified 70/30 train/test split; features are standardised with training statistics. All methods see identical splits for a given run (paired design).
* **Held-out evaluation.** Fitness is computed on the training split only. All reported metrics are on the test split.
* **Metrics.** PR-AUC is threshold-free. F2 uses a fixed 0.5 probability threshold for every method (GP: `sigmoid(output) ≥ 0.5`), which is conservative for models whose probabilities are not calibrated for rare classes.
* **Reported numbers** are averaged over the tasks of a run; mean ± std is then taken over runs.
* **Feature reduction** = share of input features a model does not need: non-zero L1 coefficients (LogReg), 95 % cumulative mean-|SHAP| (RF+SHAP), non-zero gain (XGBoost), and mask-on ∧ used-in-tree (GP). `mask_feature_reduction` in `runs.csv` is the mask-only variant.
* **ST-GP** trains an independent single-task GP per window with the same population size and generations as MTGP-DFSRC (so it receives more total evaluations).
* **Large datasets.** Training windows are subsampled (class ratio preserved) to `--max-train-rows`; the test split is never subsampled.
* **Statistics.** With few runs the Wilcoxon p-value cannot reach 0.01 (3 pairs give p ≥ 0.25, 5 pairs p ≥ 0.0625); use the full 30 runs for significance claims.
* **Generations to target** is empty when the target F2 was not reached within the budget; check `reached_target` in `ablation.csv`.

## Repository layout

```
main.py              short demo
experiments.py       full benchmark runner
export_rules.py      train on one dataset and print the evolved symbolic rule per task
mtgp.py              multifactorial GP loop (MFEA-style)
dual_chromosome.py   mask + tree representation, primitive set
operators.py         multifactorial crossover, dual mutation
fitness.py           weighted fitness J
metrics.py           PR-AUC, precision/recall/F-beta
baselines.py         LogReg-L1, RF+SHAP, XGBoost+SMOTE
data_generator.py    synthetic stream, CSV loaders, window/task builder
tests/               unit and smoke tests
```

## Citation

If you use this code, please cite the paper (details to be added on publication).

## License

MIT — see [LICENSE](LICENSE).

## Author

Azeem Ahmed Khan — MSc Data Science, University of East London · azkhan980@gmail.com

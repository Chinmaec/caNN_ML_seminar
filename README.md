# CaNN: neural network calibration of the Heston and Bates models

PyTorch implementation of Liu, Borovykh, Grzelak, Oosterlee, "A neural network-based framework for financial model calibration" (2019). Page, table and figure numbers below refer to that paper.

Seminar "Machine Learning in Financial Mathematics", LMU Munich. Authors: Chinmae Chittybabu and Viktor.

## 1. Setup

Target environment: Python 3.12.12, NumPy 2.0.2, SciPy 1.16.3, Matplotlib 3.10.0, PyTorch 2.9.0. No other libraries are needed. A GPU is used if available; otherwise everything runs on the CPU.

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Linux or macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Google Colab (the course environment): upload the ZIP of this project, then in a cell

```
!unzip -o CaNN_code.zip -d cann
%cd cann
!python main.py
```

Run all commands from the project folder (paths are relative). In the commands below, `python` means the Python of this environment (on Windows: `.\.venv\Scripts\python.exe`).

## 2. Quick start

```bash
python main.py          # demo preset: whole pipeline from scratch
python main.py full     # paper-size settings; takes hours on a CPU
```

`main.py` runs data generation, training, the five calibration experiments and the figures, in that order. It stops at the first error and writes a log to `results/main_<preset>_<date_time>.txt`.

The `full` preset reuses any `full` data file, trained network or calibration run that already exists. The `demo` preset never reuses anything.

`main.py` runs the Heston test grids (Tables 7, 8) in parallel on all CPU cores but two (at least one). The results do not depend on the number of cores, because every Differential Evolution run has its own seed. `python calibrate.py` on its own runs the grid on one core.

With the `full` preset, training and the Heston test grids save their progress to `results/checkpoints/`. If a run is interrupted, the same command continues where it stopped. Delete `results/checkpoints/` before rerunning a finished `full` step, otherwise the saved state is reused instead of recomputed.

| Setting | demo (our choice) | full |
|---|---|---|
| Samples per model | 20,000 | 1,000,000 [p.17] |
| COS terms N, width L | 300, 20 | 1500, 50 [p.17] |
| Epochs, learning rate halved every | 200, 25 | 8000, 500 [p.18] |
| Heston test cases (Tables 7, 8) | 100 | all 3125 [p.19-20] |

## 3. Files

| File | Content |
|---|---|
| `main.py` | Single entry point for the whole pipeline |
| `pricing.py` | COS pricing (Heston, Bates) and Black-Scholes implied volatility by Brent |
| `data_gen.py` | Latin Hypercube Sampling, pricing, 80/10/10 split |
| `network.py` | Forward pass: network, training, testing |
| `calibrate.py` | Backward pass: calibration with Differential Evolution on the frozen network |
| `experiments.py` | Figures 3 to 5 and the table comparing our results with the paper |
| `tests/test_*.py` | Tests, one file per part |

Created when the code runs: `data/` (datasets), `results/` (reports, tables, figures, trained networks) and `results/checkpoints/` (progress of `full` runs).

## 4. Running single steps

```bash
python data_gen.py    [demo|full] [heston|bates]
python network.py     [demo|full] [heston|bates]
python calibrate.py   <experiment> [demo|full] [path/to/model.pt]
python experiments.py [demo|full] [all|fig3|landscapes|summary]
```

Experiments: `heston3`, `heston5`, `hessian`, `bates_on_heston`, `bates`.

Order matters: data, then network, then calibration, then experiments.

## 5. Reproducing the paper's tables and figures

Replace `<preset>` by `demo` or `full`. Each network, calibration and experiments run writes a new dated folder, so earlier runs are not overwritten. The data files and data generation reports have fixed names and are overwritten.

| Paper | Command | Output |
|---|---|---|
| Table 4 | `python network.py <preset> heston` | `results/network_heston_<preset>_*/report.txt` |
| Table 7 | `python calibrate.py heston3 <preset>` | `results/calibration_heston3_*/` |
| Table 8 | `python calibrate.py heston5 <preset>` | `results/calibration_heston5_*/` |
| Table 9 | `python calibrate.py hessian <preset>` | `results/calibration_hessian_*/hessian.csv` |
| Table 10, Fig. 8 | `python calibrate.py bates_on_heston <preset>` | `results/calibration_bates_on_heston_*/` |
| Table 11, Fig. 9 | `python calibrate.py bates <preset>` | `results/calibration_bates_*/` |
| Fig. 3 | `python experiments.py <preset> fig3` | `results/experiments_<preset>_*/fig3_smiles.png` |
| Figs. 4, 5 | `python experiments.py <preset> landscapes` | `results/experiments_<preset>_*/fig4*.png`, `fig5*.png` |
| Ours vs paper | `python experiments.py <preset> summary` | `results/experiments_<preset>_*/summary.md` |

## 6. Tests

Run from the project folder:

```bash
python tests/test_pricing.py
python tests/test_pricing_bates.py
python tests/test_data_gen.py
python tests/test_network.py
python tests/test_calibrate.py
python tests/test_experiments.py
python tests/test_main.py
```

`test_network.py`, `test_calibrate.py`, `test_experiments.py` and `test_main.py` also write a dated log to `results/tests/`. `test_pricing.py` prints PASS or FAIL per line, so read its output.

## 7. Reproducibility

Seeds are fixed in the config dictionary at the top of each module.

| Purpose | Seed |
|---|---|
| Global (data generation) and network initialisation | 42 |
| Latin Hypercube Sampling | 123 |
| Train/validation/test split | 456 |
| Mini-batch order | 789 |
| Differential Evolution | 0, 1, 2, 3, 4 |
| Choice of the 100 demo test cases | 2026 |

Tables 10 and 11 are compared using DE seed 2 [Table 11]. Run times depend on the machine. Results may differ slightly between CPU and GPU or between library versions.

## 8. Our choices and differences from the paper

These are not specified in the paper, or differ from it.

**Data**
- Lower end of kappa is 0.001 (the paper's range starts above 0).
- Rows where pricing or implied volatility inversion fails are dropped and counted.
- The Bates training ranges are the search spaces of Table 11; r, tau and m follow Table 3.
- Bates jump variance is the parameter `nuJ2`; the drift compensator follows Eq. (3a).

**Network**
- Initial learning rate 0.001, biases start at zero.
- Inputs are min-max scaled to the sampling box inside the network.

**Calibration**
- SciPy `differential_evolution` is used. Its crossover and stopping rule differ in detail from the paper's description. No final polishing step.
- The regularisation uses the L1 norm.
- Parallel calibration of the test grid (speed only, same results).
- In the 3-parameter case, kappa and v0 are fixed at their true values.
- The market grid is 7 moneyness levels by 5 maturities (Figs. 8, 9); the text of p.19 and Table 5 is inconsistent.
- The Hessian (Table 9) is evaluated at the centre of the Table 6 grid.

**Figures**
- Fig. 3 uses the COS method instead of a PDE solver, with N = 4000, checked against Heston's formula.
- Fig. 3, left panel, uses rho = -0.75, which matches the plotted curves (the text says 0).
- Figs. 4, 5: the parameters not varied are set to the centre of the Table 6 grid, on a 41 by 41 grid. The network panel is our addition.
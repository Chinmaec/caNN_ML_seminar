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

Afterwards, `python make_report.py <preset>` collects the figures and numbers of the newest runs into one PDF (it computes nothing new). Its default preset is `full`, so after a demo run use `python make_report.py demo`.

The `full` preset reuses any `full` data file, trained network or calibration run that already exists. The `demo` preset never reuses anything.

`main.py` runs the Heston test grids (Tables 7, 8) in parallel on all CPU cores but two (at least one). The results do not depend on the number of cores, because every Differential Evolution run has its own seed. `python calibrate.py` on its own runs the grid on one core.

With the `full` preset, training and the Heston test grids save their progress to `results/checkpoints/`. If a run is interrupted, the same command continues where it stopped. Delete `results/checkpoints/` before rerunning a finished `full` step, otherwise the saved state is reused instead of recomputed.

| Setting | demo (our choice) | full |
|---|---|---|
| Samples per model | 20,000 | 1,000,000 [p.17] |
| COS terms N, width L | 300, 20 | 1500, 50 [p.17] |
| Epochs, learning rate halved every | 200, 25 | 8000, 500 [p.18] |
| Heston test cases (Tables 7, 8) | 100 | all 3125 [p.19-20] |

Ways to run:

| Mode | Commands | What happens |
|---|---|---|
| Demo | `python main.py` then `python make_report.py demo` | Every step from scratch with the demo settings; no existing output is used. |
| Full, from scratch | `python main.py full` then `python make_report.py full` | Paper-size settings; takes hours on a CPU. Needs empty or absent `data/` and `results/` for the `full` preset. |
| Full, reusing the submitted results | `python experiments.py full` then `python make_report.py full` | Uses the trained networks and calibration runs in `results/`; only Figs. 3 to 5 and the summary are recomputed. |

`python main.py full` also reuses the submitted networks and calibrations, but it regenerates the `full` training data first if `data/heston_iv_full.npz` and `data/bates_iv_full.npz` are not present.

## 3. Files

| File | Content |
|---|---|
| `main.py` | Single entry point for the whole pipeline |
| `pricing.py` | COS pricing (Heston, Bates) and Black-Scholes implied volatility by Brent |
| `data_gen.py` | Latin Hypercube Sampling, pricing, 80/10/10 split |
| `network.py` | Forward pass: network, training, testing |
| `calibrate.py` | Backward pass: calibration with Differential Evolution on the frozen network |
| `experiments.py` | Figures 3 to 5 and the table comparing our results with the paper |
| `make_report.py` | One PDF with all figures and numbers, read from existing runs |
| `requirements.txt` | Library versions of the course environment |
| `tests/test_*.py` | Tests, one file per part |

Created when the code runs: `data/` (datasets), `results/` (reports, tables, figures, trained networks) and `results/checkpoints/` (progress of `full` runs).

## 4. Running single steps

```bash
python data_gen.py    [demo|full] [heston|bates]
python network.py     [demo|full] [heston|bates]
python calibrate.py   <experiment> [demo|full] [path/to/model.pt]
python experiments.py [demo|full] [all|fig3|landscapes|summary]
python make_report.py [demo|full]
```

Experiments: `heston3`, `heston5`, `hessian`, `bates_on_heston`, `bates`.

Order matters: data, then network, then calibration, then experiments, then the report.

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
| All results in one PDF | `python make_report.py <preset>` | `results/FINAL/REPORT.pdf` (full), `results/FINAL_demo/REPORT.pdf` (demo) |

What is in `results/`:

| Folder or file | Content | Paper |
|---|---|---|
| `data_gen_*_report.txt`, `data_gen_*_iv_overview.png` | Data generation checks | Table 3 |
| `network_<model>_<preset>_<date_time>/` | Trained network `model.pt`, training log, loss curve, test metrics | Table 2, Table 4 |
| `network_<model>_<preset>_LATEST.txt` | Path of the newest finished network run | |
| `calibration_heston3_<date_time>/` | 3-parameter Heston calibration over the test grid | Table 7 |
| `calibration_heston5_<date_time>/` | 5-parameter Heston calibration over the test grid | Table 8 |
| `calibration_hessian_<date_time>/` | Hessian of the MSE | Table 9 |
| `calibration_bates_on_heston_<date_time>/` | Bates quotes calibrated with the Heston network | Table 10, Fig. 8 |
| `calibration_bates_<date_time>/` | Bates quotes calibrated with the Bates network | Table 11, Fig. 9 |
| `experiments_<preset>_<date_time>/` | Smiles, loss landscapes, ours-vs-paper summary | Figs. 3 to 5 |
| `FINAL/`, `FINAL_demo/` | `REPORT.pdf`, numbered figures and tables | all of the above |
| `main_<preset>_<date_time>.txt` | Log of a `main.py` run | |
| `tests/` | Dated test logs | |

Each calibration folder holds `report.txt` (ours next to the paper's values) and `cases.csv` (one row per calibration).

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

## 8. Settings the paper leaves open

Where the paper does not fix a setting, or is inconsistent, we chose as follows. Each choice is also commented in the code next to the setting.

**Data**
- Lower end of kappa is 0.001 (the paper's range starts above 0).
- Rows where pricing or implied volatility inversion fails are dropped and counted.
- The Bates training ranges are the search spaces of Table 11; r, tau and m follow Table 3.
- Bates jump variance is the parameter `nuJ2`; the drift compensator follows Eq. (3a).

**Network**
- Initial learning rate 0.001, biases start at zero.
- Inputs are min-max scaled to the sampling box inside the network.

**Calibration**
- SciPy `differential_evolution` is used with the Table 1 settings. Its crossover and stopping rule differ in detail from the paper's description. No final polishing step; for what Table 1 does not fix we keep SciPy's defaults (Latin hypercube start, `atol` 0, at most 1000 generations).
- Five DE seeds per case [p.19-20]; the paper gives no seed values, we use 0 to 4.
- The demo preset calibrates 100 randomly chosen cases of the Table 6 grid (seed 2026) instead of all 3125.
- The regularisation uses the L1 norm.
- Parallel calibration of the test grid (speed only, same results).
- In the 3-parameter case, kappa and v0 are fixed at their true values.
- The market grid is 7 moneyness levels by 5 maturities (Figs. 8, 9); the text of p.19 and Table 5 is inconsistent.
- The Hessian (Table 9) is evaluated at the centre of the Table 6 grid.

**Figures**
- Fig. 3 uses the COS method instead of a PDE solver, with N = 4000, checked against Heston's formula.
- Fig. 3, left panel, uses rho = -0.75, which matches the plotted curves (the text says 0).
- Figs. 4, 5: the parameters not varied are set to the centre of the Table 6 grid, on a 41 by 41 grid over the Table 6 search spaces, plotted as log10 of the MSE. The network panel is our addition.
- Table 10 gives no DE seed; it is compared with the same seed 2 as Table 11.

## 9. Packaging the submission (Colab)

Run from the project folder. This leaves out files that are not part of the submission and the `full` progress files.

```
!zip -r ../CaNN_code.zip . -x "run_test.py" "network_fast.py" "overview.py" "patch_cann.py" ".git*" "*__pycache__*" "results/checkpoints/*" "data/*"
```

To ship the `full` training data as well (only if Moodle's size limit allows), drop `"data/*"` from the command.
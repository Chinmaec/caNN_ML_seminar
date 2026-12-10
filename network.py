"""network.py - Block C: the forward pass of the CaNN (training + prediction/testing).

What this file does (paper p.2, p.9-10, Sect. 3.2 and 4.2):
    1. TRAINING (offline, once): learn the weights of an MLP that maps
           Heston: (r, rho, kappa, vbar, gamma, v0, tau, m)                   -> Black-Scholes implied vol   [p.18]
           Bates : the same 8 + (lambdaJ, muJ, nuJ2)  (11 inputs, our order)   -> implied vol               [p.8, p.23]
       by supervised learning on the data set written by data_gen.py (MSE loss, Adam, LR halving).
    2. PREDICTION / TESTING: freeze the weights and evaluate the network on data it never saw (the test split),
       reported as in Table 4 (MSE, MAE, MAPE, R^2).
    3. CALIBRATION (NOT in this file, see calibrate.py): the frozen network from step 1 is reused, and the INPUT
       parameters become the unknowns [p.9-10, Fig. 2(b)]. This file provides load_model() / predict_iv() / freeze()
       for that.

Run:  python network.py                 (demo preset, Heston)
      python network.py demo bates      python network.py full heston      python network.py full bates
Needs the data file first:  python data_gen.py demo  /  python data_gen.py demo bates  (etc.)

Every run writes a NEW folder  results/network_<model>_<preset>_<YYYY-MM-DD_HH-MM-SS>/  with
      model.pt, training_log.csv, report.txt, loss_curve.png, test_pred_vs_true.png
and updates results/network_<model>_<preset>_LATEST.txt with the path of the newest run.
"""
import os
import sys
import json
import time
import random
import platform
import datetime
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")                                   # draw to files only, no window needed
import matplotlib.pyplot as plt

from data_gen import CONFIG as DATA_CONFIG, get_ranges  # the sampling box = the domain the network is trained on

# =============================== CONFIG (one place) ===============================
NET_CONFIG = {
    # ---- which model / preset (command line overrides these) ----
    "model": "heston",                                  # our choice: default Heston (Bates via "python network.py demo bates")
    "preset": "demo",                                   # our choice: quick demo first, full later
    "presets": {
        "demo": {"epochs": 200,  "lr_halve_every": 25,  "data_preset": "demo"},   # our choice (NOT IN PAPER): CPU-friendly
        "full": {"epochs": 8000, "lr_halve_every": 500, "data_preset": "full", "checkpoint": True},   # paper [p.18]: 8000 epochs, LR halved every 500
    },
    # ---- architecture: paper [Table 2, p.17] ----
    "hidden_layers": 4,                                 # paper [Table 2]: 4 hidden layers
    "neurons": 200,                                     # paper [Table 2]: 200 neurons each layer
    # activation ReLU [Table 2]; dropout 0.0 [Table 2, p.9]; no batch normalization [Table 2];
    # linear output layer [p.17]; Glorot uniform initialization [Table 2]. These are fixed in IVNet, not options.
    "bias_init": "zeros",                               # NOT IN PAPER: our choice (Keras default next to Glorot uniform)
    # ---- training: paper [Table 2, p.11, p.17-18] ----
    "batch_size": 1024,                                 # paper [Table 2]: 1024
    "lr_init": 1e-3,                                    # NOT IN PAPER: our choice (standard Adam default, Kingma & Ba = paper ref [23])
    "lr_factor": 0.5,                                   # paper [p.18]: "the learning rate is halved"
    "dtype": "float32",                                 # paper [Table 4 caption]: "default float type is float32 on the GPU"
    "input_scaling": "minmax_box",                      # NOT IN PAPER: our choice, (x - lo)/(hi - lo) with the data_gen sampling box
    # ---- seeds: weight init uses data_gen's global seed so the project keeps ONE seed for torch ----
    "seed_init": DATA_CONFIG["seeds"]["global"],        # our choice: 42 (same as data_gen)
    "seed_shuffle": 789,                                # our choice: order of mini-batches in each epoch
    # ---- bookkeeping (all our choice) ----
    "eval_batch": 65536,                                # rows per forward pass when predicting (memory only, no effect on numbers)
    "save_every": 100,                                   # our choice: epochs between saves
    "log_every": 10,                                    # print a progress line every 10 epochs
    "results_dir": "results",                           # project rule: figures/tables for Viktor go here
    # ---- reference numbers, only for the report (Heston, full paper setup) ----
    "paper_table4": {"train": {"MSE": 8.07e-8, "MAE": 2.15e-4, "MAPE": 5.83e-4, "R2": 0.9999936},   # paper [Table 4, p.18]
                     "test":  {"MSE": 1.23e-7, "MAE": 2.40e-4, "MAPE": 7.20e-4, "R2": 0.9999903}},
    "paper_n_params_heston": 122_601,                   # paper [p.17]: 122,601 trainable parameters
    "course_env": {"python": "3.12.12", "numpy": "2.0.2", "scipy": "1.16.3",   # seminar slides: the grading environment
                   "matplotlib": "3.10.0", "torch": "2.9.0"},
}
TORCH_DTYPE = torch.float32                             # paper [Table 4 caption]: float32


# ============================ seeds, device, time ============================
def set_seeds(seed):
    """Fix python, numpy and torch (CPU and every GPU) seeds."""
    random.seed(seed)                                   # python's random module
    np.random.seed(seed)                                # numpy legacy global generator
    torch.manual_seed(seed)                             # torch CPU generator, and CUDA generators too


def get_device():
    """GPU if one is available, otherwise CPU. No code change needed either way (project rule)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def now_stamp():
    """Local date and time, twice: for file names (no ':' allowed on Windows) and readable ISO with UTC offset."""
    t = datetime.datetime.now().astimezone()            # local time zone of the machine (Munich: +01:00)
    return t.strftime("%Y-%m-%d_%H-%M-%S"), t.isoformat(timespec="seconds")


def environment_line():
    """Library versions of THIS run, and whether they match the grading environment."""
    import scipy                                        # imported here only to read its version
    have = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__, "torch": torch.__version__.split("+")[0]}   # "2.9.0+cu126" -> "2.9.0"
    want = NET_CONFIG["course_env"]
    diff = [f"{k} {have[k]} (course {want[k]})" for k in want if have[k] != want[k]]
    text = " | ".join(f"{k} {v}" for k, v in have.items())
    return text, ("matches course environment" if not diff else "DIFFERS from course environment: " + ", ".join(diff))


# ============================ data ============================
def load_dataset(path, model):
    """Read the .npz written by data_gen.save_dataset. Returns dict with X_/y_ for train/val/test (float64),
    input names, and the data config. Checks that the file belongs to `model` and that the column order equals
    the sampling box order (= network input order, paper [p.18] for Heston)."""
    if not os.path.exists(path):                        # clear message instead of a numpy error
        raise FileNotFoundError(f"{path} not found. Run data_gen.py first (see the header of network.py).")
    z = np.load(path)                                   # arrays saved by np.savez_compressed
    names = [str(s) for s in z["input_names"]]          # numpy strings -> plain python strings
    data_cfg = json.loads(str(z["config_json"]))        # {"model", "preset", "N_cos", "L_cos", seeds}
    if data_cfg["model"] != model:                      # e.g. a Bates file given to a Heston run
        raise ValueError(f"{path} holds model '{data_cfg['model']}', but this run is for '{model}'")
    expected = list(get_ranges(DATA_CONFIG, model))     # input order defined in data_gen CONFIG
    if names != expected:                               # a column swap would silently train on wrong inputs
        raise ValueError(f"input order {names} != expected {expected}")
    d = {"names": names, "data_cfg": data_cfg}
    for s in ("train", "val", "test"):
        d[f"X_{s}"] = z[f"X_{s}"]                       # (n_s, d) inputs, d = 8 Heston / 11 Bates
        d[f"y_{s}"] = z[f"y_{s}"]                       # (n_s,)   target implied vol
    return d


def box_bounds(model):
    """Lower and upper ends of the sampling box, in input order. Used for the input scaling (our choice)."""
    ranges = get_ranges(DATA_CONFIG, model)             # same dict that data_gen sampled from
    lo = [float(ranges[k][0]) for k in ranges]          # plain floats: storable in model.pt with weights_only=True
    hi = [float(ranges[k][1]) for k in ranges]
    return lo, hi


# ============================ the network (paper Eq. (10), Table 2, Fig. 6) ============================
class IVNet(nn.Module):
    """MLP  F(x | theta) = f^(L)( ... f^(2)( f^(1)(x; theta^(1)); theta^(2)) ...; theta^(L))   [Eq. (10), p.7]
    Architecture [Table 2, p.17]: 4 hidden layers x 200 neurons, ReLU, dropout 0, no batch norm,
    Glorot uniform initialization, linear output layer [p.17].
    Input : raw x = (r, rho, kappa, vbar, gamma, v0, tau, m) [p.18] (+ lambdaJ, muJ, nuJ2 for Bates), shape (batch, d).
    Output: implied vol, shape (batch,).
    The input scaling (x - lo)/(hi - lo) is done INSIDE the network (NOT IN PAPER, our choice), so callers
    (training, testing, calibration) always pass raw parameters and the scaling is saved with the weights."""

    def __init__(self, lo, hi, hidden_layers=4, neurons=200):
        super().__init__()
        self.register_buffer("lo", torch.tensor(lo, dtype=TORCH_DTYPE))   # buffer: saved in state_dict, NOT trained
        self.register_buffer("hi", torch.tensor(hi, dtype=TORCH_DTYPE))
        layers, width_in = [], len(lo)                  # first layer reads d = 8 (Heston) or 11 (Bates) inputs
        for _ in range(hidden_layers):                  # paper [Table 2]: 4 hidden layers
            layers += [nn.Linear(width_in, neurons), nn.ReLU()]   # weighted sum + bias, then ReLU [Eq. (11), Table 2]
            width_in = neurons                          # paper [Table 2]: 200 neurons in each layer
        layers.append(nn.Linear(width_in, 1))           # paper [p.17]: linear output (regression) layer, 1 number = IV
        self.mlp = nn.Sequential(*layers)               # composite function of Eq. (10)
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)   # paper [Table 2]: Glorot_uniform, U(-a, a), a = sqrt(6/(fan_in+fan_out))
                nn.init.zeros_(layer.bias)              # NOT IN PAPER: our choice, biases start at 0

    def scale(self, x):
        """Map the sampling box to [0,1]^d (our choice). Works on any batch shape (..., d)."""
        return (x - self.lo) / (self.hi - self.lo)

    def forward(self, x):
        return self.mlp(self.scale(x)).squeeze(-1)      # (batch, 1) -> (batch,), so it matches y directly


def count_parameters(net):
    """Number of TRAINABLE weights and biases. Paper [p.17]: 122,601 for the 8-input Heston network."""
    return sum(p.numel() for p in net.parameters() if p.requires_grad)   # buffers lo, hi are not parameters


def build_network(model, cfg=NET_CONFIG):
    """IVNet for `model` with the sampling box of that model as input scaling."""
    lo, hi = box_bounds(model)
    return IVNet(lo, hi, cfg["hidden_layers"], cfg["neurons"])


# ============================ prediction phase (frozen network) ============================
def freeze(net):
    """Prediction / calibration phase [p.2, p.9]: hidden layers are 'kept unchanged (frozen)'."""
    for p in net.parameters():
        p.requires_grad_(False)                         # no gradients for the weights any more
    return net.eval()                                   # eval mode (no effect here: no dropout / batch norm, but correct)


def predict_iv(net, X, batch=None):
    """Forward pass without learning: implied vols for raw inputs X (n, d) numpy. Returns numpy float64 (n,).
    Used for validation, testing (Table 4) and as the fast pricer."""
    batch = batch or NET_CONFIG["eval_batch"]
    device = next(net.parameters()).device              # run where the network lives (CPU or GPU)
    was_training = net.training
    net.eval()
    out = []
    with torch.no_grad():                               # no graph is built: faster, less memory
        for i in range(0, len(X), batch):
            xb = torch.as_tensor(X[i:i + batch], dtype=TORCH_DTYPE, device=device)   # float64 -> float32
            out.append(net(xb).double().cpu().numpy())  # back to float64 numpy for the metrics
    net.train(was_training)                             # leave the mode as we found it
    return np.concatenate(out) if out else np.empty(0)


# ============================ metrics (Table 4 caption) ============================
def iv_metrics(y, yhat):
    """MSE, MAE, MAPE as defined in the Table 4 caption [p.18]; R^2 = 1 - SS_res/SS_tot
    (R^2 is reported in Table 4 but its formula is NOT IN PAPER: standard definition)."""
    y, yhat = np.asarray(y, dtype=np.float64), np.asarray(yhat, dtype=np.float64)
    err = y - yhat
    return {"MSE": float(np.mean(err**2)),                               # (1/n) sum (y - yhat)^2
            "MAE": float(np.mean(np.abs(err))),                          # (1/n) sum |y - yhat|
            "MAPE": float(np.mean(np.abs(err) / y)),                     # (1/n) sum |y - yhat| / y   (IV > 0 always)
            "R2": float(1.0 - np.sum(err**2) / np.sum((y - y.mean())**2))}


# ============================ training phase (offline, once) ============================
def train_network(net, X_train, y_train, X_val, y_val, epochs, lr_halve_every, cfg=NET_CONFIG,
                  csv_path=None, log=print, ckpt_path=None):
    """Supervised training, Eq. (13) p.7: MSE loss [p.11, p.17], Adam, batch 1024 [Table 2], learning rate halved
    every `lr_halve_every` epochs [p.18]. Returns history: list of dicts (epoch, lr, train_mse, val_mse, seconds).
    Every cfg["save_every"] epochs (our choice) the CSV log is written, and with ckpt_path the full training state
    is saved, so that calling again with the same ckpt_path continues where the last save stopped."""
    device = next(net.parameters()).device
    Xtr = torch.as_tensor(X_train, dtype=TORCH_DTYPE, device=device)     # whole training set on the device once
    ytr = torch.as_tensor(y_train, dtype=TORCH_DTYPE, device=device)
    Xva = torch.as_tensor(X_val, dtype=TORCH_DTYPE, device=device)       # validation stays on the device too
    yva = torch.as_tensor(y_val, dtype=torch.float64, device=device)     # float64 for the metric
    n, bs = len(Xtr), cfg["batch_size"]
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr_init"],          # paper [Table 2]: Adam; lr0 = our choice
                           fused=(device.type == "cuda"))                # same update, fewer GPU calls
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=lr_halve_every, gamma=cfg["lr_factor"])   # halving [p.18]
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(cfg["seed_shuffle"])             # own generator: batch order is reproducible
    setup = [n, bs, cfg["lr_init"], cfg["lr_factor"], lr_halve_every, cfg["seed_shuffle"]]
    history, done, seconds_before = [], 0, 0.0

    if ckpt_path and os.path.exists(ckpt_path):                          # ---- resume ----
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)   # generator state must be on the CPU
        if ck["setup"] != setup:                                         # never mix two different runs
            raise ValueError(f"checkpoint belongs to another setup: {ck['setup']} != {setup}")
        if ck["epoch"] > epochs:
            raise ValueError(f"checkpoint is already at epoch {ck['epoch']} > {epochs}")
        net.load_state_dict(ck["net"])                                   # weights
        opt.load_state_dict(ck["opt"])                                   # Adam's running averages
        sched.load_state_dict(ck["sched"])                               # position in the lr schedule
        gen.set_state(ck["gen"])                                         # same future batch orders
        history, done = ck["history"], ck["epoch"]
        seconds_before = history[-1]["seconds"]                          # keep the total training time
        log(f"  resumed after epoch {done}")

    def save(epoch):
        if csv_path:
            with open(csv_path, "w") as f:                               # whole history, including before a resume
                f.write("epoch,lr,train_mse,val_mse,seconds\n")
                for h in history:
                    f.write(f"{h['epoch']},{h['lr']:.6e},{h['train_mse']:.6e},{h['val_mse']:.6e},{h['seconds']:.2f}\n")
        if ckpt_path:
            os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
            torch.save({"setup": setup, "epoch": epoch, "net": net.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "gen": gen.get_state(), "history": history}, ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)                    # swap in only a completely written file

    t0 = time.perf_counter()
    for epoch in range(done + 1, epochs + 1):
        net.train()
        perm = torch.randperm(n, generator=gen).to(device)               # new random order of rows each epoch
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)   # summed on the device
        for start in range(0, n, bs):                                    # mini-batches [p.11]
            idx = perm[start:start + bs]
            opt.zero_grad(set_to_none=True)                              # forget the previous batch's gradients
            loss = loss_fn(net(Xtr[idx]), ytr[idx])                      # forward pass + MSE on this batch
            loss.backward()                                              # chain rule through Eq. (10) [p.8]
            opt.step()                                                   # Adam update
            loss_sum += loss.detach() * len(idx)                         # no .item() here: no wait per batch
        lr_used = opt.param_groups[0]["lr"]                              # learning rate used in THIS epoch
        sched.step()
        net.eval()
        with torch.no_grad():                                            # generalization check [p.10]
            val_mse = torch.mean((net(Xva).double() - yva) ** 2).item()
        row = {"epoch": epoch, "lr": float(lr_used), "train_mse": loss_sum.item() / n,
               "val_mse": val_mse, "seconds": seconds_before + time.perf_counter() - t0}
        history.append(row)
        if epoch == 1 or epoch % cfg["log_every"] == 0 or epoch == epochs:
            log(f"  epoch {epoch:5d}/{epochs}  lr {row['lr']:.2e}  train MSE {row['train_mse']:.3e}  "
                f"val MSE {val_mse:.3e}  ({row['seconds']:.0f} s)")
        if epoch % cfg["save_every"] == 0 or epoch == epochs:
            save(epoch)
    return history


# ============================ save / load ============================
def save_model(net, path, model, names, meta):
    """Weights + everything needed to rebuild the network (architecture, input order, scaling box)."""
    torch.save({"state_dict": net.state_dict(),                          # weights, biases, and the buffers lo, hi
                "model": model, "input_names": list(names),
                "lo": net.lo.tolist(), "hi": net.hi.tolist(),
                "hidden_layers": NET_CONFIG["hidden_layers"], "neurons": NET_CONFIG["neurons"],
                "meta_json": json.dumps(meta)}, path)                    # plain types only: loadable with weights_only=True


def load_model(path, device=None):
    """Rebuild a trained network from model.pt, FROZEN (ready for testing or calibration).
    Returns (net, checkpoint dict)."""
    device = device or get_device()
    ck = torch.load(path, map_location=device, weights_only=True)        # weights_only: safe loading (torch >= 2.6 default)
    net = IVNet(ck["lo"], ck["hi"], ck["hidden_layers"], ck["neurons"]).to(device)
    net.load_state_dict(ck["state_dict"])                                # exact trained weights
    return freeze(net), ck


# ============================ figures ============================
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e3e2de", "#fcfcfb"  # same chart style as data_gen.make_figure
C1, C2 = "#2a78d6", "#eb6834"                                          # categorical slots 1 and 2 (as in data_gen)


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)                             # recessive grid
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2)


def make_figures(history, y_test, yhat_test, run_dir, title):
    """loss_curve.png: train / val MSE per epoch (log scale). test_pred_vs_true.png: prediction vs truth + errors."""
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE)
    _style(ax)
    for key, c, lab in (("train_mse", C1, "train"), ("val_mse", C2, "validation")):
        v = [h[key] for h in history]
        ax.plot(ep, v, color=c, linewidth=2, label=lab)
        ax.text(ep[-1], v[-1], f"  {lab}", color=INK2, fontsize=8, va="center")   # direct label at the line end
    ax.set_yscale("log")
    ax.set_xlabel("epoch", color=INK)
    ax.set_ylabel("MSE of implied vol (log scale)", color=INK)
    ax.set_title(f"Training history, {title}", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, labelcolor=INK2, fontsize=8)
    fig.tight_layout()
    p1 = os.path.join(run_dir, "loss_curve.png")
    fig.savefig(p1, dpi=150, facecolor=SURFACE)
    plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    for a in (a1, a2):
        _style(a)
    a1.scatter(y_test, yhat_test, s=8, color=C1, alpha=0.5, linewidths=0)
    lim = [min(y_test.min(), yhat_test.min()), max(y_test.max(), yhat_test.max())]
    a1.plot(lim, lim, color=INK2, linestyle="--", linewidth=1)          # perfect prediction line y = yhat
    a1.set_xlabel("true IV (COS + Brent)", color=INK)
    a1.set_ylabel("network IV", color=INK)
    a1.set_title(f"Test set: network vs true ({len(y_test)} rows)", color=INK, fontsize=10, loc="left")
    a2.hist(yhat_test - y_test, bins=60, color=C1, edgecolor=SURFACE, linewidth=0.5)
    a2.set_xlabel("error  network IV - true IV", color=INK)
    a2.set_ylabel("number of test rows", color=INK)
    a2.set_title("Test set: distribution of errors", color=INK, fontsize=10, loc="left")
    fig.tight_layout()
    p2 = os.path.join(run_dir, "test_pred_vs_true.png")
    fig.savefig(p2, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return p1, p2


# ============================ report ============================
def write_report(path, info, metrics, worst):
    """Plain-text record of the run: times, environment, data, network, training settings, Table 4 style results."""
    L = [f"NETWORK REPORT (forward pass: training + prediction/testing)   run {info['run_id']}",
         f"started              : {info['start_iso']}",
         f"finished             : {info['end_iso']}",
         f"wall time            : {info['wall_s']:.1f} s   (training loop {info['train_s']:.1f} s)",
         f"environment          : {info['env']}   device {info['device']}",
         f"                       {info['env_check']}",
         f"data file            : {info['data_path']}   data config {json.dumps(info['data_cfg'])}",
         f"rows                 : train {info['n'][0]} | val {info['n'][1]} | test {info['n'][2]}",
         f"inputs ({len(info['names'])})           : {', '.join(info['names'])}",
         f"network              : {info['hidden_layers']} hidden x {info['neurons']}, ReLU, linear output, Glorot uniform, "
         f"no dropout, no batch norm  [Table 2]",
         f"trainable parameters : {info['n_params']:,}" +
         (f"   (paper p.17: {NET_CONFIG['paper_n_params_heston']:,})" if info["model"] == "heston" else
          "   (Bates network size NOT IN PAPER; same layers as Heston, our choice)"),
         f"training             : Adam, lr0 {info['lr_init']:g} (our choice), x{info['lr_factor']} every "
         f"{info['halve']} epochs, {info['epochs']} epochs, batch {info['batch']}, MSE loss, float32",
         f"final learning rate  : {info['lr_final']:.3e}",
         f"input scaling        : (x - lo)/(hi - lo) with the data_gen sampling box (NOT IN PAPER, our choice)",
         f"seeds                : init {info['seed_init']}, shuffle {info['seed_shuffle']}",
         "", "RESULTS (Table 4 measures, computed with the frozen network)",
         f"{'split':<6} {'MSE':>11} {'MAE':>11} {'MAPE':>11} {'R2':>11}"]
    for s in ("train", "val", "test"):
        m = metrics[s]
        L.append(f"{s:<6} {m['MSE']:11.3e} {m['MAE']:11.3e} {m['MAPE']:11.3e} {m['R2']:11.7f}")
    if info["model"] == "heston":
        L += ["", "paper, Table 4 (Heston, ~1M rows, 8000 epochs; only comparable to our FULL run):"]
        for s, m in NET_CONFIG["paper_table4"].items():
            L.append(f"{s:<6} {m['MSE']:11.3e} {m['MAE']:11.3e} {m['MAPE']:11.3e} {m['R2']:11.7f}")
    else:
        L += ["", "paper: no accuracy table for the Bates-IV-ANN (p.23-24 report only calibration results): NOT IN PAPER"]
    L += ["", f"test RMSE            : {np.sqrt(metrics['test']['MSE']):.3e}   (IV units; 0.01 = 1 vol point)",
          f"worst test row       : |error| {worst['abs_err']:.3e}  true {worst['y']:.5f}  network {worst['yhat']:.5f}",
          "                       inputs " + ", ".join(f"{k}={v:.4g}" for k, v in zip(info["names"], worst["x"])),
          "", "files:"] + [f"  {p}" for p in info["files"]]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    return "\n".join(L)


# ============================ main ============================
def run(cfg=NET_CONFIG, preset=None, model=None, data_path=None):
    """Full forward pass for one model and preset: load data, train, freeze, test, save. Returns (run_dir, metrics)."""
    model = model or cfg["model"]
    preset = preset or cfg["preset"]
    pr = cfg["presets"][preset]
    stamp, start_iso = now_stamp()
    t_start = time.perf_counter()
    data_path = data_path or os.path.join(DATA_CONFIG["data_dir"], f"{model}_iv_{pr['data_preset']}.npz")
    run_id = f"network_{model}_{preset}_{stamp}"
    run_dir = os.path.join(cfg["results_dir"], run_id)  # one new folder per run: nothing is ever overwritten
    os.makedirs(run_dir, exist_ok=True)

    set_seeds(cfg["seed_init"])                         # before building the net: fixes the Glorot draws
    device = get_device()
    d = load_dataset(data_path, model)
    net = build_network(model, cfg).to(device)
    n_params = count_parameters(net)                    # count now: after freeze() requires_grad is False everywhere
    env, env_check = environment_line()
    print(f"run {run_id}\n  {env}  device {device}\n  {env_check}\n  data {data_path}: "
          f"train {len(d['X_train'])}, val {len(d['X_val'])}, test {len(d['X_test'])}, inputs {len(d['names'])}\n"
          f"  trainable parameters {n_params:,}")

    # ---- 1. TRAINING (offline) ----
    csv_path = os.path.join(run_dir, "training_log.csv")
    ckpt = (os.path.join(cfg["results_dir"], "checkpoints", f"{model}_{preset}.pt")   # full preset only:
            if pr.get("checkpoint") else None)                       # demo always starts fresh
    history = train_network(net, d["X_train"], d["y_train"], d["X_val"], d["y_val"],
                            pr["epochs"], pr["lr_halve_every"], cfg, csv_path, ckpt_path=ckpt)
    train_s = history[-1]["seconds"]                  # includes time before a resume

    # ---- 2. PREDICTION / TESTING (frozen) ----
    freeze(net)
    yhat = {s: predict_iv(net, d[f"X_{s}"]) for s in ("train", "val", "test")}
    metrics = {s: iv_metrics(d[f"y_{s}"], yhat[s]) for s in ("train", "val", "test")}
    i = int(np.argmax(np.abs(yhat["test"] - d["y_test"])))           # the single worst test prediction
    worst = {"abs_err": float(abs(yhat["test"][i] - d["y_test"][i])), "y": float(d["y_test"][i]),
             "yhat": float(yhat["test"][i]), "x": d["X_test"][i]}

    # ---- 3. SAVE ----
    model_path = os.path.join(run_dir, "model.pt")
    save_model(net, model_path, model, d["names"],
               {"run_id": run_id, "preset": preset, "data_path": data_path, "data_cfg": d["data_cfg"],
                "test_metrics": metrics["test"]})
    figs = make_figures(history, d["y_test"], yhat["test"], run_dir, f"{model}, preset {preset}")
    _, end_iso = now_stamp()
    rep_path = os.path.join(run_dir, "report.txt")
    info = {"run_id": run_id, "start_iso": start_iso, "end_iso": end_iso, "wall_s": time.perf_counter() - t_start,
            "train_s": train_s, "env": env, "env_check": env_check, "device": str(device), "data_path": data_path,
            "data_cfg": d["data_cfg"], "n": [len(d[f"X_{s}"]) for s in ("train", "val", "test")],
            "names": d["names"], "model": model, "hidden_layers": cfg["hidden_layers"], "neurons": cfg["neurons"],
            "n_params": n_params, "lr_init": cfg["lr_init"],
            "lr_factor": cfg["lr_factor"], "halve": pr["lr_halve_every"], "epochs": pr["epochs"],
            "batch": cfg["batch_size"], "lr_final": history[-1]["lr"], "seed_init": cfg["seed_init"],
            "seed_shuffle": cfg["seed_shuffle"], "files": [model_path, csv_path, rep_path, *figs]}
    report = write_report(rep_path, info, metrics, worst)
    with open(os.path.join(cfg["results_dir"], f"network_{model}_{preset}_LATEST.txt"), "w") as f:
        f.write(run_dir + "\n")                         # calibrate.py can read the newest model path from here
    print(report)
    return run_dir, metrics


if __name__ == "__main__":
    run(NET_CONFIG, sys.argv[1] if len(sys.argv) > 1 else None, sys.argv[2] if len(sys.argv) > 2 else None)
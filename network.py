"""network.py - the forward pass: train the IV network, then test it frozen [Sect. 3.2, 4.2, Table 2, Table 4].

Heston: (r, rho, kappa, vbar, gamma, v0, tau, m) -> implied vol [p.18]. Bates: the same 8 + (lambdaJ, muJ, nuJ2).
calibrate.py reuses the frozen network through load_model() and predict_iv() [p.9-10, Fig. 2(b)].

Run:  python network.py [demo|full] [heston|bates]      (needs the data file from data_gen.py)
Each run writes results/network_<model>_<preset>_<date>/ and updates results/network_<model>_<preset>_LATEST.txt.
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
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_gen import CONFIG as DATA_CONFIG, get_ranges

# =============================== CONFIG ===============================
NET_CONFIG = {
    "model": "heston",                                  # default model
    "preset": "demo",                                   # default preset
    "presets": {
        "demo": {"epochs": 200,  "lr_halve_every": 25,  "data_preset": "demo"},   # quick run on a CPU
        "full": {"epochs": 8000, "lr_halve_every": 500, "data_preset": "full", "checkpoint": True},   # paper [p.18]: 8000 epochs, LR halved every 500
    },
    "hidden_layers": 4,                                 # paper [Table 2]: 4 hidden layers
    "neurons": 200,                                     # paper [Table 2]: 200 neurons each layer
    # fixed in IVNet: ReLU, dropout 0, no batch norm, Glorot uniform [Table 2]; linear output layer [p.17]
    "bias_init": "zeros",                               # zero biases (Keras default with Glorot uniform)
    "batch_size": 1024,                                 # paper [Table 2]: 1024
    "lr_init": 1e-3,                                    # Adam default (Kingma & Ba, paper ref [23])
    "lr_factor": 0.5,                                   # paper [p.18]: "the learning rate is halved"
    "dtype": "float32",                                 # paper [Table 4 caption]: float32 on the GPU
    "input_scaling": "minmax_box",                      # (x - lo)/(hi - lo) on the sampling box, inside IVNet
    "seed_init": DATA_CONFIG["seeds"]["global"],        # same seed as data_gen
    "seed_shuffle": 789,                                # mini-batch order
    "eval_batch": 65536,                                # rows per forward pass when predicting (memory only)
    "save_every": 100,                                  # epochs between checkpoint saves
    "log_every": 10,                                    # epochs between progress lines
    "results_dir": "results",
    "paper_table4": {"train": {"MSE": 8.07e-8, "MAE": 2.15e-4, "MAPE": 5.83e-4, "R2": 0.9999936},   # paper [Table 4, p.18]
                     "test":  {"MSE": 1.23e-7, "MAE": 2.40e-4, "MAPE": 7.20e-4, "R2": 0.9999903}},
    "paper_n_params_heston": 122_601,                   # paper [p.17]: trainable parameters
    "course_env": {"python": "3.12.12", "numpy": "2.0.2", "scipy": "1.16.3",   # seminar grading environment
                   "matplotlib": "3.10.0", "torch": "2.9.0"},
}
TORCH_DTYPE = torch.float32                             # paper [Table 4 caption]


# ---- seeds, device, time ----
def set_seeds(seed):
    """Fix the python, numpy and torch (CPU and GPU) seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    """GPU if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def now_stamp():
    """Local time for file names (no ':' on Windows) and as ISO text."""
    t = datetime.datetime.now().astimezone()
    return t.strftime("%Y-%m-%d_%H-%M-%S"), t.isoformat(timespec="seconds")


def environment_line():
    """Library versions of this run, and whether they match the grading environment."""
    import scipy
    have = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__, "torch": torch.__version__.split("+")[0]}
    want = NET_CONFIG["course_env"]
    diff = [f"{k} {have[k]} (course {want[k]})" for k in want if have[k] != want[k]]
    text = " | ".join(f"{k} {v}" for k, v in have.items())
    return text, ("matches course environment" if not diff else "DIFFERS from course environment: " + ", ".join(diff))


# ---- data ----
def load_dataset(path, model):
    """Read the .npz from data_gen.py; checks the model and the input column order."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run data_gen.py first (see the header of network.py).")
    z = np.load(path)
    names = [str(s) for s in z["input_names"]]
    data_cfg = json.loads(str(z["config_json"]))
    if data_cfg["model"] != model:
        raise ValueError(f"{path} holds model '{data_cfg['model']}', but this run is for '{model}'")
    expected = list(get_ranges(DATA_CONFIG, model))
    if names != expected:                               # a column swap would train on wrong inputs
        raise ValueError(f"input order {names} != expected {expected}")
    d = {"names": names, "data_cfg": data_cfg}
    for s in ("train", "val", "test"):
        d[f"X_{s}"] = z[f"X_{s}"]
        d[f"y_{s}"] = z[f"y_{s}"]
    return d


def box_bounds(model):
    """Lower and upper ends of the sampling box, in input order (for the input scaling)."""
    ranges = get_ranges(DATA_CONFIG, model)
    lo = [float(ranges[k][0]) for k in ranges]
    hi = [float(ranges[k][1]) for k in ranges]
    return lo, hi


# ---- the network, Eq. (10), Table 2 ----
class IVNet(nn.Module):
    """MLP of Eq. (10) [p.7]: 4 hidden layers x 200 neurons, ReLU, Glorot uniform, linear output [Table 2, p.17].
    Takes raw inputs (batch, d) and returns implied vols (batch,). The min-max input scaling is done
    inside the network, so it is saved with the weights."""

    def __init__(self, lo, hi, hidden_layers=4, neurons=200):
        super().__init__()
        self.register_buffer("lo", torch.tensor(lo, dtype=TORCH_DTYPE))   # saved with the weights, not trained
        self.register_buffer("hi", torch.tensor(hi, dtype=TORCH_DTYPE))
        layers, width_in = [], len(lo)
        for _ in range(hidden_layers):
            layers += [nn.Linear(width_in, neurons), nn.ReLU()]
            width_in = neurons
        layers.append(nn.Linear(width_in, 1))           # linear output layer [p.17]
        self.mlp = nn.Sequential(*layers)
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)   # Glorot uniform [Table 2]
                nn.init.zeros_(layer.bias)              # zero biases

    def scale(self, x):
        """Map the sampling box to [0, 1]^d."""
        return (x - self.lo) / (self.hi - self.lo)

    def forward(self, x):
        return self.mlp(self.scale(x)).squeeze(-1)


def count_parameters(net):
    """Number of trainable weights and biases. Paper [p.17]: 122,601 for Heston."""
    return sum(p.numel() for p in net.parameters() if p.requires_grad)


def build_network(model, cfg=NET_CONFIG):
    """IVNet with the sampling box of `model` as input scaling."""
    lo, hi = box_bounds(model)
    return IVNet(lo, hi, cfg["hidden_layers"], cfg["neurons"])


# ---- prediction with the frozen network ----
def freeze(net):
    """Prediction / calibration phase: weights are kept fixed [p.2, p.9]."""
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval()


def predict_iv(net, X, batch=None):
    """Implied vols for raw inputs X (n, d), no gradients. Returns numpy float64 (n,)."""
    batch = batch or NET_CONFIG["eval_batch"]
    device = next(net.parameters()).device
    was_training = net.training
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            xb = torch.as_tensor(X[i:i + batch], dtype=TORCH_DTYPE, device=device)
            out.append(net(xb).double().cpu().numpy())
    net.train(was_training)
    return np.concatenate(out) if out else np.empty(0)


def iv_metrics(y, yhat):
    """MSE, MAE, MAPE as in the Table 4 caption [p.18]; R^2 = 1 - SS_res/SS_tot (standard definition)."""
    y, yhat = np.asarray(y, dtype=np.float64), np.asarray(yhat, dtype=np.float64)
    err = y - yhat
    return {"MSE": float(np.mean(err**2)),
            "MAE": float(np.mean(np.abs(err))),
            "MAPE": float(np.mean(np.abs(err) / y)),
            "R2": float(1.0 - np.sum(err**2) / np.sum((y - y.mean())**2))}


# ---- training ----
def train_network(net, X_train, y_train, X_val, y_val, epochs, lr_halve_every, cfg=NET_CONFIG,
                  csv_path=None, log=print, ckpt_path=None):
    """Supervised training, Eq. (13) p.7: MSE loss, Adam, batch 1024 [Table 2], learning rate halved every
    `lr_halve_every` epochs [p.18]. With ckpt_path the full training state is saved every cfg["save_every"]
    epochs, and a second call with the same ckpt_path continues from there. Returns the per-epoch history."""
    device = next(net.parameters()).device
    Xtr = torch.as_tensor(X_train, dtype=TORCH_DTYPE, device=device)
    ytr = torch.as_tensor(y_train, dtype=TORCH_DTYPE, device=device)
    Xva = torch.as_tensor(X_val, dtype=TORCH_DTYPE, device=device)
    yva = torch.as_tensor(y_val, dtype=torch.float64, device=device)
    n, bs = len(Xtr), cfg["batch_size"]
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr_init"],
                           fused=(device.type == "cuda"))
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=lr_halve_every, gamma=cfg["lr_factor"])
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(cfg["seed_shuffle"])             # own generator: reproducible batch order
    setup = [n, bs, cfg["lr_init"], cfg["lr_factor"], lr_halve_every, cfg["seed_shuffle"]]
    history, done, seconds_before = [], 0, 0.0

    if ckpt_path and os.path.exists(ckpt_path):                          # resume
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ck["setup"] != setup:
            raise ValueError(f"checkpoint belongs to another setup: {ck['setup']} != {setup}")
        if ck["epoch"] > epochs:
            raise ValueError(f"checkpoint is already at epoch {ck['epoch']} > {epochs}")
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"])
        history, done = ck["history"], ck["epoch"]
        seconds_before = history[-1]["seconds"]
        log(f"  resumed after epoch {done}")

    def save(epoch):
        if csv_path:
            with open(csv_path, "w") as f:
                f.write("epoch,lr,train_mse,val_mse,seconds\n")
                for h in history:
                    f.write(f"{h['epoch']},{h['lr']:.6e},{h['train_mse']:.6e},{h['val_mse']:.6e},{h['seconds']:.2f}\n")
        if ckpt_path:
            os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
            torch.save({"setup": setup, "epoch": epoch, "net": net.state_dict(), "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "gen": gen.get_state(), "history": history}, ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)                    # never leave a half-written checkpoint

    t0 = time.perf_counter()
    for epoch in range(done + 1, epochs + 1):
        net.train()
        perm = torch.randperm(n, generator=gen).to(device)
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        for start in range(0, n, bs):
            idx = perm[start:start + bs]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
            loss_sum += loss.detach() * len(idx)
        lr_used = opt.param_groups[0]["lr"]
        sched.step()
        net.eval()
        with torch.no_grad():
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


# ---- save / load ----
def save_model(net, path, model, names, meta):
    """Weights plus everything needed to rebuild the network (architecture, input order, scaling box)."""
    torch.save({"state_dict": net.state_dict(),
                "model": model, "input_names": list(names),
                "lo": net.lo.tolist(), "hi": net.hi.tolist(),
                "hidden_layers": NET_CONFIG["hidden_layers"], "neurons": NET_CONFIG["neurons"],
                "meta_json": json.dumps(meta)}, path)


def load_model(path, device=None):
    """Rebuild a trained network from model.pt, frozen. Returns (net, checkpoint dict)."""
    device = device or get_device()
    ck = torch.load(path, map_location=device, weights_only=True)
    net = IVNet(ck["lo"], ck["hi"], ck["hidden_layers"], ck["neurons"]).to(device)
    net.load_state_dict(ck["state_dict"])
    return freeze(net), ck


# ---- figures ----
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e3e2de", "#fcfcfb"
C1, C2 = "#2a78d6", "#eb6834"


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2)


def make_figures(history, y_test, yhat_test, run_dir, title):
    """loss_curve.png (train / val MSE per epoch) and test_pred_vs_true.png (prediction vs truth, errors)."""
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE)
    _style(ax)
    for key, c, lab in (("train_mse", C1, "train"), ("val_mse", C2, "validation")):
        v = [h[key] for h in history]
        ax.plot(ep, v, color=c, linewidth=2, label=lab)
        ax.text(ep[-1], v[-1], f"  {lab}", color=INK2, fontsize=8, va="center")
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
    a1.plot(lim, lim, color=INK2, linestyle="--", linewidth=1)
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


# ---- report ----
def write_report(path, info, metrics, worst):
    """Plain-text record of the run, with the Table 4 measures."""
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


# ---- main ----
def run(cfg=NET_CONFIG, preset=None, model=None, data_path=None):
    """Load data, train, freeze, test, save, for one model and preset. Returns (run_dir, metrics)."""
    model = model or cfg["model"]
    preset = preset or cfg["preset"]
    pr = cfg["presets"][preset]
    stamp, start_iso = now_stamp()
    t_start = time.perf_counter()
    data_path = data_path or os.path.join(DATA_CONFIG["data_dir"], f"{model}_iv_{pr['data_preset']}.npz")
    run_id = f"network_{model}_{preset}_{stamp}"
    run_dir = os.path.join(cfg["results_dir"], run_id)  # new folder per run, nothing is overwritten
    os.makedirs(run_dir, exist_ok=True)

    set_seeds(cfg["seed_init"])                         # before building the net: fixes the Glorot draws
    device = get_device()
    d = load_dataset(data_path, model)
    net = build_network(model, cfg).to(device)
    n_params = count_parameters(net)                    # before freeze(), which turns requires_grad off
    env, env_check = environment_line()
    print(f"run {run_id}\n  {env}  device {device}\n  {env_check}\n  data {data_path}: "
          f"train {len(d['X_train'])}, val {len(d['X_val'])}, test {len(d['X_test'])}, inputs {len(d['names'])}\n"
          f"  trainable parameters {n_params:,}")

    # 1. training (offline)
    csv_path = os.path.join(run_dir, "training_log.csv")
    ckpt = (os.path.join(cfg["results_dir"], "checkpoints", f"{model}_{preset}.pt")
            if pr.get("checkpoint") else None)
    history = train_network(net, d["X_train"], d["y_train"], d["X_val"], d["y_val"],
                            pr["epochs"], pr["lr_halve_every"], cfg, csv_path, ckpt_path=ckpt)
    train_s = history[-1]["seconds"]

    # 2. testing with the frozen network
    freeze(net)
    yhat = {s: predict_iv(net, d[f"X_{s}"]) for s in ("train", "val", "test")}
    metrics = {s: iv_metrics(d[f"y_{s}"], yhat[s]) for s in ("train", "val", "test")}
    i = int(np.argmax(np.abs(yhat["test"] - d["y_test"])))
    worst = {"abs_err": float(abs(yhat["test"][i] - d["y_test"][i])), "y": float(d["y_test"][i]),
             "yhat": float(yhat["test"][i]), "x": d["X_test"][i]}

    # 3. save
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
        f.write(run_dir + "\n")                         # calibrate.py reads the newest model path from here
    print(report)
    return run_dir, metrics


if __name__ == "__main__":
    run(NET_CONFIG, sys.argv[1] if len(sys.argv) > 1 else None, sys.argv[2] if len(sys.argv) > 2 else None)
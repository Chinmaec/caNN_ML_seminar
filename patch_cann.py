"""patch_cann.py - run once in the project folder:  python patch_cann.py
Adds checkpoint/resume to network.py and parallel + resumable grid calibration to calibrate.py.
Backups: network.py.bak, calibrate.py.bak. Changes nothing unless every expected line is found exactly once."""
import ast
import shutil

NEW_TRAIN = r'''def train_network(net, X_train, y_train, X_val, y_val, epochs, lr_halve_every, cfg=NET_CONFIG,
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


'''

NEW_GRID = r'''_WORKER = {}                                                # one frozen network per worker process


def _init_worker(model_path):
    """Runs once in every worker: load the network on the CPU with one thread, so workers do not compete."""
    import torch
    import network as NET
    torch.set_num_threads(1)
    net, ck = NET.load_model(model_path, torch.device("cpu"))
    _WORKER["predict"] = make_predictor(net)


def _grid_case(task, predict=None):
    """All DE seeds for ONE grid case (independent of every other case). Returns (case id, rows or None)."""
    cid, true, exp, cfg, names, tau, m = task
    predict = _WORKER["predict"] if predict is None else predict
    free, mk = list(exp["free"]), cfg["market"]
    weights = quote_weights(m, exp["atm_weight"])
    try:
        sigma_star = market_quotes(true, tau, m, exp["market_model"], mk["N_cos"], mk["L_cos"])
    except ValueError:                                      # quote not invertible: counted as skipped
        return cid, None
    fixed = {"r": true["r"], **{p: true[p] for p in exp["from_case"]}}   # known inputs of this case
    rows = []
    for seed in cfg["seeds"]["de"]:                         # DE is seeded, so the order of cases does not matter
        res = calibrate_one(predict, sigma_star, weights, free, exp["bounds"], fixed, tau, m, names,
                            exp["popsize"], exp["lam"], seed, cfg["de"])
        rows.append({"case": cid, "seed": seed,
                     **{f"true_{p}": float(true[p]) for p in ("rho", "vbar", "gamma", "v0", "kappa")},
                     **{f"cal_{p}": res["theta"][p] for p in free},
                     **{f"absdev_{p}": float(abs(res["theta"][p] - true[p])) for p in free},
                     **{c: res[c] for c in ("J", "misfit", "penalty", "MJ", "nfev", "fe_quotes", "network_calls",
                                            "nit", "converged", "seconds")}})
    return cid, rows


def run_grid(exp, cfg, predict, names, case_ids, cases, tau, m, csv_path, log=print, model_path=None,
             partial_path=None):
    """Tables 7 / 8: calibrate every selected grid case with every DE seed.
    cfg["workers"] > 1: cases run in parallel processes (needs model_path; networks then run on the CPU).
    partial_path: every finished case is appended there, and a later call with the same network skips it."""
    free = list(exp["free"])
    cols = (["case", "seed"] + [f"true_{p}" for p in ("rho", "vbar", "gamma", "v0", "kappa")]
            + [f"cal_{p}" for p in free] + [f"absdev_{p}" for p in free]
            + ["J", "misfit", "penalty", "MJ", "nfev", "fe_quotes", "network_calls", "nit", "converged", "seconds"])
    done = {}                                               # case id -> rows (None = skipped)
    if partial_path and os.path.exists(partial_path):
        with open(partial_path) as fh:
            for line in fh:
                try:
                    item = json.loads(line)
                except ValueError:                          # a half-written last line after a disconnect
                    continue
                if item["model_path"] == model_path:        # results of another network are ignored
                    done[item["case"]] = item["rows"]
    todo = [c for c in case_ids if c not in done]
    log(f"  {len(case_ids) - len(todo)} cases already done, {len(todo)} to run")
    if partial_path:
        os.makedirs(os.path.dirname(partial_path) or ".", exist_ok=True)
        with open(partial_path, "a") as fh:
            fh.write("\n")                                  # start on a fresh line
    tasks = [(c, cases[c], exp, cfg, names, tau, m) for c in todo]
    workers, pool, t_start = cfg.get("workers", 1), None, time.perf_counter()
    if workers > 1 and tasks:
        if model_path is None:
            raise ValueError("workers > 1 needs model_path")
        pool = multiprocessing.get_context("spawn").Pool(workers, _init_worker, (model_path,))   # safe on every OS
        results = pool.imap_unordered(_grid_case, tasks)
    else:
        results = (_grid_case(t, predict) for t in tasks)
    try:
        for k, (cid, rows_c) in enumerate(results):
            done[cid] = rows_c
            if partial_path:                                # only the main process writes files
                with open(partial_path, "a") as fh:
                    fh.write(json.dumps({"model_path": model_path, "case": cid, "rows": rows_c}) + "\n")
            if (k + 1) % cfg["progress_every"] == 0 or k + 1 == len(tasks):
                el = time.perf_counter() - t_start
                log(f"  case {k + 1}/{len(tasks)}  ({el / 60:.1f} min, about "
                    f"{el / (k + 1) * (len(tasks) - k - 1) / 60:.1f} min left)")
    finally:
        if pool:
            pool.terminate()
            pool.join()
    rows = [r for c in case_ids for r in (done[c] or [])]   # grid order, whatever order the workers finished in
    with open(csv_path, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(_csv_line([r[c] for c in cols]))
    return rows, sum(done[c] is None for c in case_ids)


'''


def read(path):
    raw = open(path, "rb").read().decode("utf-8")
    return raw.replace("\r\n", "\n"), ("\r\n" if "\r\n" in raw else "\n")   # keep the file's line endings


def once(text, old, new):
    assert text.count(old) == 1, f"expected exactly once, found {text.count(old)}: {old!r}"
    return text.replace(old, new)


def block(text, start, end, new):
    assert text.count(start) == 1 and text.count(end) == 1, f"markers not found once: {start!r}, {end!r}"
    i, j = text.index(start), text.index(end)
    assert i < j
    return text[:i] + new + text[j:]


net, net_nl = read("network.py")
cal, cal_nl = read("calibrate.py")
if "ckpt_path" in net or "_grid_case" in cal:
    raise SystemExit("already patched, nothing to do")

net = block(net, "def train_network(", "# ============================ save / load", NEW_TRAIN)
net = once(net, '"data_preset": "full"}', '"data_preset": "full", "checkpoint": True}')
net = once(net, '"log_every": 10,', '"save_every": 100,                                   # our choice: epochs between saves\n    "log_every": 10,')
net = once(net, "    t0 = time.perf_counter()\n    history = train_network(",
           '    ckpt = (os.path.join(cfg["results_dir"], "checkpoints", f"{model}_{preset}.pt")   # full preset only:\n'
           '            if pr.get("checkpoint") else None)                       # demo always starts fresh\n'
           "    history = train_network(")
net = once(net, 'pr["lr_halve_every"], cfg, csv_path)', 'pr["lr_halve_every"], cfg, csv_path, ckpt_path=ckpt)')
net = once(net, "train_s = time.perf_counter() - t0", 'train_s = history[-1]["seconds"]                  # includes time before a resume')

cal = once(cal, "import itertools\n", "import itertools\nimport multiprocessing\n")
cal = once(cal, '    "progress_every": 20,', '    "workers": 1,                                           # our choice: processes for the grid (1 = serial)\n    "progress_every": 20,')
cal = block(cal, "def run_grid(", "def summarize_grid(", NEW_GRID)
cal = once(cal, "rows, skipped = run_grid(exp, cfg, predict, names, case_ids, cases, tau, m, csv_path, log)",
           'partial = (os.path.join(cfg["results_dir"], "checkpoints", f"grid_{experiment}_{preset}.jsonl")\n'
           '                   if preset == "full" else None)\n'
           "        rows, skipped = run_grid(exp, cfg, predict, names, case_ids, cases, tau, m, csv_path, log,\n"
           "                                 model_path=model_path, partial_path=partial)")

for path, text, nl in (("network.py", net, net_nl), ("calibrate.py", cal, cal_nl)):
    ast.parse(text)                                  # refuse to write a file with a syntax error
for path, text, nl in (("network.py", net, net_nl), ("calibrate.py", cal, cal_nl)):
    shutil.copy(path, path + ".bak")
    with open(path, "w", encoding="utf-8", newline=nl) as f:
        f.write(text)
    print("patched", path, "(backup:", path + ".bak)")
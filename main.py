"""main.py - single entry point: runs the whole CaNN pipeline in the paper's order.

    python main.py          demo preset: everything from scratch, CPU-friendly (minutes)
    python main.py demo     same
    python main.py full     paper settings [p.17-20]; REUSES every output that already exists (data file, trained
                            network, calibration run of the 'full' preset), because those take hours on a CPU

Order (each step is one existing module; main.py adds no maths of its own):
    1. data_gen.py      Heston and Bates training data       (COS + Brent, LHS, 80/10/10)   [p.17-18, Table 3]
    2. network.py       train + test the two IV networks      (forward pass)                 [Table 2, p.18, Table 4]
    3. calibrate.py     heston3, heston5, hessian, bates_on_heston, bates  (backward pass)    [Tables 7-11, Figs. 8-9]
    4. experiments.py   Figs. 3-5 and the ours-vs-paper summary for the report               [p.14-16]

Seeds are fixed inside each module's own config (one place per block); main.py does not change them.
A log of every step (time, status, output folder) is written to results/main_<preset>_<YYYY-MM-DD_HH-MM-SS>.txt.
"""
import os
import sys
import time
import traceback

import data_gen
import experiments
from calibrate import now_stamp

MODELS = ("heston", "bates")                                       # paper Sect. 4.2-4.3 (Heston), 4.4 (Bates)
EXPERIMENTS = ("heston3", "heston5", "hessian", "bates_on_heston", "bates")   # paper order (our decision)
RESULTS_DIR = "results"
PRESETS = ("demo", "full")


# ============================ what exists already (used only by 'full') ============================
def data_path(model, preset):
    """The .npz that data_gen.py writes for this model and preset."""
    return os.path.join(data_gen.CONFIG["data_dir"], f"{model}_iv_{preset}.npz")


def trained_model_path(model, preset, results_dir=RESULTS_DIR):
    """model.pt of the newest finished network run (network.py writes the LATEST file at the END of training)."""
    latest = os.path.join(results_dir, f"network_{model}_{preset}_LATEST.txt")
    if not os.path.exists(latest):
        return None
    path = os.path.join(open(latest).read().strip(), "model.pt")
    return path if os.path.exists(path) else None


def plan(preset, results_dir=RESULTS_DIR):
    """List of (step name, kind, args, reuse note). reuse note None = run it; text = skip and reuse that output.
    demo: never reuse (fast, and a fresh run shows the code works end to end). full: reuse what exists."""
    reuse = preset == "full"
    steps = []
    for model in MODELS:
        p = data_path(model, preset)
        steps.append((f"data {model}", "data", (model,), p if reuse and os.path.exists(p) else None))
    for model in MODELS:
        p = trained_model_path(model, preset, results_dir)
        steps.append((f"network {model}", "network", (model,), p if reuse and p else None))
    for exp in EXPERIMENTS:
        d = experiments.newest_run(results_dir, f"calibration_{exp}", preset)
        steps.append((f"calibrate {exp}", "calibrate", (exp,), d if reuse and d else None))
    steps.append(("experiments", "experiments", (), None))           # cheap (~2 min): always rerun, it reads the rest
    return steps


# ============================ running one step ============================
def run_step(kind, args, preset):
    """Call the module that does the work. Returns the output path/folder for the log.
    network.py and calibrate.run are imported here: torch is only needed from step 2 on."""
    if kind == "data":
        d = data_gen.generate(data_gen.CONFIG, preset, args[0])
        return data_path(d["model"], preset)
    if kind == "network":
        import network
        run_dir, _ = network.run(network.NET_CONFIG, preset, args[0], data_path(args[0], preset))
        return run_dir
    if kind == "calibrate":
        import calibrate
        workers = max(1, (os.cpu_count() or 1) - 2)                  # our choice: all cores but 2 (machine stays usable)
        cfg = {**calibrate.CAL_CONFIG, "workers": workers}           # grid cases in parallel; DE is seeded per case,
        run_dir, _ = calibrate.run(cfg, args[0], preset)            # so the results do not depend on the worker count
        return run_dir
    if kind == "experiments":
        run_dir, _ = experiments.run(experiments.EXP_CONFIG, preset, "all")
        return run_dir
    raise ValueError(f"unknown step kind '{kind}'")


def main(preset="demo", results_dir=RESULTS_DIR, runner=run_step):
    """Run the plan in order, stop at the first error (a broken step would only make later steps fail too).
    Returns 0 if everything ran or was reused, 1 otherwise."""
    if preset not in PRESETS:
        print(f"usage: python main.py [{'|'.join(PRESETS)}]")
        return 2
    os.makedirs(results_dir, exist_ok=True)
    stamp, start_iso = now_stamp()
    log_path = os.path.join(results_dir, f"main_{preset}_{stamp}.txt")

    def log(line):
        print(line, flush=True)
        with open(log_path, "a") as fh:
            fh.write(line + "\n")

    steps = plan(preset, results_dir)
    log(f"CaNN pipeline   preset {preset}   started {start_iso}")
    log("plan:")
    for name, _, _, reuse in steps:
        log(f"  {name:28s} {'REUSE ' + reuse if reuse else 'run'}")
    t_all, status = time.perf_counter(), 0
    for i, (name, kind, args, reuse) in enumerate(steps, 1):
        if reuse:
            log(f"[{i}/{len(steps)}] {name}: reused {reuse}")
            continue
        log(f"[{i}/{len(steps)}] {name}: running ...")
        t0 = time.perf_counter()
        try:
            out = runner(kind, args, preset)
        except Exception:
            log(f"[{i}/{len(steps)}] {name}: FAILED after {time.perf_counter() - t0:.0f} s\n{traceback.format_exc()}")
            status = 1
            break
        log(f"[{i}/{len(steps)}] {name}: done in {time.perf_counter() - t0:.0f} s -> {out}")
    _, end_iso = now_stamp()
    log(f"{'FINISHED' if status == 0 else 'STOPPED'} {end_iso}   total {time.perf_counter() - t_all:.0f} s   log {log_path}")
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "demo"))
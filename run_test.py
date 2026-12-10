"""run_test.py - rehearsal of the whole CaNN pipeline with small settings (1000 epochs instead of 8000).

Put this file next to the project .py files and run:   python run_test.py
It copies the .py files to a scratch folder and works only there, so the data, checkpoints and results of
the real run are never touched. Every setting changed below is OUR TEST CHOICE, not the paper's.
These numbers do NOT go into the report. This file is NOT part of the submission.
"""
import glob
import os
import shutil
import subprocess
import sys
import time

SCRATCH = "/content/cann_test"          # local Colab disk: fast, and deleted when the runtime ends
N_SAMPLES = 50_000                      # test choice (paper: ~1M, p.17)
EPOCHS, HALVE_EVERY = 1000, 125         # test choice (paper: 8000, halved every 500, p.18)
N_CASES = 10                            # test choice (paper: all 3125 grid cases, p.19-20)
TESTS = ("test_pricing", "test_pricing_bates", "test_data_gen", "test_network",
         "test_calibrate", "test_experiments", "test_main")


def setup_and_relaunch():
    """Copy the code to a fresh scratch folder, patch the copy if needed, and start again from there."""
    source = os.path.dirname(os.path.abspath(__file__))
    shutil.rmtree(SCRATCH, ignore_errors=True)          # only the scratch folder is ever deleted
    os.makedirs(SCRATCH)
    for path in glob.glob(os.path.join(source, "*.py")):
        shutil.copy(path, SCRATCH)
    with open(os.path.join(SCRATCH, "network.py"), encoding="utf-8") as fh:
        patched = "ckpt_path" in fh.read()
    print("network.py on Drive is", "already patched" if patched else "NOT patched: patching the scratch copy")
    if not patched:
        subprocess.run([sys.executable, "patch_cann.py"], cwd=SCRATCH, check=True)

    code = subprocess.run([sys.executable, "-u", "run_test.py", "--inside"], cwd=SCRATCH).returncode

    out = os.path.join(os.path.dirname(source), "cann_test_results_" + time.strftime("%Y-%m-%d_%H-%M"))
    if os.path.isdir(os.path.join(SCRATCH, "results")):   # keep logs and figures even if something failed
        shutil.copytree(os.path.join(SCRATCH, "results"), out, dirs_exist_ok=True)
        print("results copied to", out)
    return code


def run_unit_tests():
    """Run every test file with the normal settings. Returns the names of those that failed."""
    failed = []
    for name in TESTS:
        t0 = time.perf_counter()
        p = subprocess.run([sys.executable, f"{name}.py"], capture_output=True, text=True)
        text = p.stdout + p.stderr
        bad = p.returncode != 0
        if name.startswith("test_pricing"):               # these print FAIL lines instead of raising
            bad = bad or any(line.lstrip().startswith("FAIL") for line in text.splitlines())
        print(f"\n--- {name}: {'FAILED' if bad else 'ok'} ({time.perf_counter() - t0:.0f} s)")
        print("\n".join(text.strip().splitlines()[-(40 if bad else 3):]))
        if bad:
            failed.append(name)
    return failed


def resume_check():
    """200 epochs in one go must give the same weights as 100 epochs, stop, then resume to 200."""
    import torch
    import network as NET
    d = NET.load_dataset(os.path.join("data", "heston_iv_demo.npz"), "heston")
    data = (d["X_train"], d["y_train"], d["X_val"], d["y_val"])

    def train(epochs, ckpt=None):
        NET.set_seeds(NET.NET_CONFIG["seed_init"])        # same starting weights every time
        net = NET.build_network("heston").to(NET.get_device())
        NET.train_network(net, *data, epochs, HALVE_EVERY, log=lambda s: None, ckpt_path=ckpt)
        return torch.cat([p.detach().flatten() for p in net.parameters()])

    straight = train(200)
    train(100, "resume_check.pt")                         # "disconnect" after epoch 100
    resumed = train(200, "resume_check.pt")               # picks up the checkpoint
    return float((straight - resumed).abs().max())


def inside():
    import torch
    import calibrate
    import data_gen
    import main
    import network

    t_all = time.perf_counter()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE (change runtime type!)"
    print("GPU:", gpu)
    print(network.environment_line())

    print("\n========== 1. unit tests ==========")
    failed = run_unit_tests()

    print("\n========== 2. whole pipeline, small settings ==========")
    # main.py's "demo" preset, made bigger. Changed in memory only; no file is edited.
    data_gen.CONFIG["presets"]["demo"] = {"n_samples": N_SAMPLES, "N_cos": 1500, "L_cos": 50.0}
    network.NET_CONFIG["presets"]["demo"].update(epochs=EPOCHS, lr_halve_every=HALVE_EVERY)
    network.NET_CONFIG["log_every"] = 100
    calibrate.CAL_CONFIG["presets"]["demo"]["n_cases"] = N_CASES
    calibrate.CAL_CONFIG["workers"] = os.cpu_count()      # also exercises the parallel grid
    calibrate.CAL_CONFIG["progress_every"] = 5
    status = main.main("demo")

    print("\n========== 3. checkpoint / resume ==========")
    diff = None
    if status == 0:
        diff = resume_check()
        print(f"max weight difference straight vs resumed: {diff:.2e}")

    print("\n========== VERDICT ==========")
    print("unit tests :", "all ok" if not failed else "FAILED: " + ", ".join(failed))
    print("pipeline   :", "ok" if status == 0 else "FAILED (traceback above)")
    resume_ok = diff is not None and diff < 1e-5          # tolerance is our choice
    print("resume     :", "not run" if diff is None else "ok" if resume_ok else "CHECK, weights differ")
    print(f"total time : {(time.perf_counter() - t_all) / 60:.1f} min")
    return 0 if not failed and status == 0 and resume_ok else 1


if __name__ == "__main__":                                # required: the parallel workers import this file
    raise SystemExit(inside() if "--inside" in sys.argv else setup_and_relaunch())

"""test_main.py - checks of the step order and the run/reuse logic of main.py.
The real steps (data, training, calibration) are replaced by a recording stand-in, so this takes seconds and
needs no PyTorch. Writes results/tests/test_main_<YYYY-MM-DD_HH-MM-SS>.txt with PASS / FAIL for every test.
Run: python tests/test_main.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import tempfile
import traceback
import main as M
import data_gen


def _fake_outputs(tmp, preset):
    """Create the files a finished 'preset' pipeline leaves behind: data, network LATEST + model.pt, calibrations."""
    os.makedirs(os.path.join(tmp, "data"), exist_ok=True)
    for model in M.MODELS:
        open(os.path.join(tmp, "data", f"{model}_iv_{preset}.npz"), "w").close()
        run_dir = os.path.join(tmp, "results", f"network_{model}_{preset}_2026-01-01_00-00-00")
        os.makedirs(run_dir)
        open(os.path.join(run_dir, "model.pt"), "w").close()
        with open(os.path.join(tmp, "results", f"network_{model}_{preset}_LATEST.txt"), "w") as f:
            f.write(run_dir + "\n")
    for exp in M.EXPERIMENTS:
        d = os.path.join(tmp, "results", f"calibration_{exp}_2026-01-01_00-00-00")
        os.makedirs(d)
        with open(os.path.join(d, "report.txt"), "w") as f:
            f.write(f"experiment           : {exp}   preset {preset}\n")


def _in_tmp(fn):
    """Run fn(tmp) with data_gen writing into tmp/data (restored afterwards)."""
    old = data_gen.CONFIG["data_dir"]
    with tempfile.TemporaryDirectory() as tmp:
        data_gen.CONFIG["data_dir"] = os.path.join(tmp, "data")
        try:
            fn(tmp)
        finally:
            data_gen.CONFIG["data_dir"] = old


def test_order_is_paper_order():
    """Steps follow the paper's order: data, networks, the calibration experiments, then the summary."""
    def t(tmp):
        names = [s[0] for s in M.plan("demo", os.path.join(tmp, "results"))]
        assert names == ["data heston", "data bates", "network heston", "network bates", "calibrate heston3",
                         "calibrate heston5", "calibrate hessian", "calibrate bates_on_heston", "calibrate bates",
                         "experiments"]
    _in_tmp(t)


def test_demo_never_reuses():
    """The demo preset always reruns every step, even when old outputs exist."""
    def t(tmp):
        _fake_outputs(tmp, "demo")
        assert all(reuse is None for *_, reuse in M.plan("demo", os.path.join(tmp, "results")))
    _in_tmp(t)


def test_full_reuses_what_exists_only():
    """The full preset reuses finished outputs only, and the summary is always rebuilt."""
    def t(tmp):
        res = os.path.join(tmp, "results")
        assert all(reuse is None for *_, reuse in M.plan("full", res))           # nothing there -> run all
        _fake_outputs(tmp, "full")
        reuse = {name: r for name, _, _, r in M.plan("full", res)}
        assert all(reuse[n] for n in reuse if n != "experiments")
        assert reuse["experiments"] is None
        assert all(r is None for *_, r in M.plan("demo", res))                  # full outputs never feed demo
    _in_tmp(t)


def test_unfinished_training_is_not_reused():
    """A network run without model.pt (interrupted training) is not reused."""
    def t(tmp):
        _fake_outputs(tmp, "full")
        run_dir = open(os.path.join(tmp, "results", "network_heston_full_LATEST.txt")).read().strip()
        os.remove(os.path.join(run_dir, "model.pt"))
        reuse = {name: r for name, _, _, r in M.plan("full", os.path.join(tmp, "results"))}
        assert reuse["network heston"] is None and reuse["network bates"]
    _in_tmp(t)


def test_main_runs_steps_in_order_and_logs():
    """main() calls the 10 steps in order and writes one main_demo_ log that ends with FINISHED."""
    def t(tmp):
        calls = []
        res = os.path.join(tmp, "results")
        status = M.main("demo", res, runner=lambda kind, args, preset: calls.append((kind, args, preset)) or "ok")
        assert status == 0 and len(calls) == 10 and calls[0] == ("data", ("heston",), "demo")
        assert calls[-1] == ("experiments", (), "demo")
        logs = [f for f in os.listdir(res) if f.startswith("main_demo_")]
        assert len(logs) == 1 and "FINISHED" in open(os.path.join(res, logs[0])).read()
    _in_tmp(t)


def test_main_stops_at_first_failure():
    """main() stops at the first failing step and returns 1."""
    def t(tmp):
        calls = []

        def runner(kind, args, preset):
            calls.append(kind)
            if kind == "network":
                raise RuntimeError("boom")
            return "ok"
        assert M.main("demo", os.path.join(tmp, "results"), runner=runner) == 1
        assert calls == ["data", "data", "network"]
    _in_tmp(t)


def test_bad_preset():
    """An unknown preset returns exit code 2."""
    assert M.main("paper", runner=lambda *a: None) == 2


# ---- runner with dated log ----
if __name__ == "__main__":
    import experiments as E
    stamp, iso = M.now_stamp()
    out_dir = os.path.join(M.RESULTS_DIR, "tests")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"test_main_{stamp}.txt")
    lines = [f"test_main.py   started {iso}", f"environment: {E.environment_line()}", ""]
    tests = [(k, f) for k, f in list(globals().items()) if k.startswith("test_") and callable(f)]
    n_fail = 0
    for name, fn in tests:
        t0 = time.perf_counter()
        try:
            fn()
            res = "PASS"
        except Exception:
            res = "FAIL\n" + traceback.format_exc()
            n_fail += 1
        line = f"{res.splitlines()[0]:4s}  {name}  ({time.perf_counter() - t0:.1f} s)" + \
               ("\n" + "\n".join(res.splitlines()[1:]) if res != "PASS" else "")
        print(line)
        lines.append(line)
    _, end_iso = M.now_stamp()
    lines += ["", f"finished {end_iso}   {len(tests) - n_fail}/{len(tests)} passed"]
    with open(log_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n{len(tests) - n_fail}/{len(tests)} passed.  log: {log_path}")
    raise SystemExit(1 if n_fail else 0)
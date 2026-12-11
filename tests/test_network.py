"""test_network.py - checks for network.py: architecture [p.17, Table 2], initialisation, input scaling, metrics
[Table 4], learning-rate halving [p.18], training, the frozen prediction phase, save/load, data_gen -> network.
Needs PyTorch. Writes results/tests/test_network_<YYYY-MM-DD_HH-MM-SS>.txt with PASS / FAIL for every test.
Run: python tests/test_network.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import copy
import math
import tempfile
import traceback
import time
import numpy as np
import torch
import torch.nn as nn
import network as N
from network import (NET_CONFIG, IVNet, build_network, count_parameters, freeze, predict_iv, iv_metrics,
                     train_network, save_model, load_model, box_bounds, set_seeds)


def _small_cfg(**kw):
    """Copy of NET_CONFIG with test-only changes (the real config is never modified)."""
    cfg = copy.deepcopy(NET_CONFIG)
    cfg.update(kw)
    return cfg


def _toy_data(n, model="heston", seed=0):
    """Random points in the sampling box with a smooth known target in [0.2, 0.35] (not an option price)."""
    lo, hi = np.array(box_bounds(model)[0]), np.array(box_bounds(model)[1])
    u = np.random.default_rng(seed).random((n, len(lo)))
    X = lo + u * (hi - lo)
    y = 0.2 + 0.1 * u[:, 0]**2 + 0.05 * u[:, 1] * u[:, 2]
    return X, y


# ---- architecture [p.17, Table 2] ----
def test_param_count_heston_equals_paper():
    """4 x 200 ReLU + linear output with 8 inputs has 122,601 trainable parameters, as stated on p.17."""
    # by hand: (8*200+200) + 3*(200*200+200) + (200*1+1) = 1,800 + 120,600 + 201 = 122,601
    assert count_parameters(build_network("heston")) == 122_601


def test_param_count_bates():
    """Bates network, same hidden layers with 11 inputs: (11*200+200) + 120,600 + 201 = 123,201."""
    # the paper reports no Bates network size, so this count has no paper value to compare with
    assert count_parameters(build_network("bates")) == 123_201


def test_architecture_table2():
    """4 hidden layers of 200 with ReLU, linear output, no dropout or batch norm [p.17, Table 2]."""
    net = build_network("heston")
    mods = list(net.mlp)
    assert sum(isinstance(m, nn.Linear) for m in mods) == 5
    assert sum(isinstance(m, nn.ReLU) for m in mods) == 4          # ReLU after each hidden layer only
    assert isinstance(mods[-1], nn.Linear) and mods[-1].out_features == 1
    assert not any(isinstance(m, (nn.Dropout, nn.BatchNorm1d)) for m in net.modules())
    assert all(m.out_features == 200 for m in mods[:-1] if isinstance(m, nn.Linear))


def test_glorot_uniform_init():
    """Weights are Glorot uniform U(-a, a), a = sqrt(6 / (fan_in + fan_out)) [Table 2]; biases start at 0."""
    set_seeds(0)
    net = build_network("heston")
    for m in net.mlp:
        if isinstance(m, nn.Linear):
            a = math.sqrt(6.0 / (m.in_features + m.out_features))
            w = m.weight.detach()
            assert w.abs().max() <= a + 1e-7
            assert w.abs().max() > 0.9 * a                           # draws actually fill the range
            assert torch.all(m.bias == 0)                            # paper gives only the weight init; zero bias is standard
            if m.in_features == m.out_features == 200:               # many weights: std close to a/sqrt(3)
                assert abs(w.std().item() / (a / math.sqrt(3)) - 1) < 0.02


def test_input_scaling_maps_box_to_unit_cube():
    """Input scaling maps the sampling box to [0, 1]^d; lo / hi are saved with the weights but not trained."""
    for model in ("heston", "bates"):
        net = build_network(model)
        lo, hi = box_bounds(model)
        x = torch.tensor([lo, hi], dtype=torch.float32)
        s = net.scale(x)
        assert torch.allclose(s[0], torch.zeros(len(lo)), atol=1e-6)
        assert torch.allclose(s[1], torch.ones(len(lo)), atol=1e-6)
        assert "lo" in net.state_dict() and count_parameters(net) == sum(p.numel() for p in net.parameters())


def test_output_shape_and_dtype():
    """Output is one float32 implied vol per input row [Table 4 caption]."""
    net = build_network("bates")
    out = net(torch.zeros(7, 11))
    assert out.shape == (7,) and out.dtype == torch.float32


# ---- metrics [Table 4 caption] ----
def test_metrics_known_values():
    """MSE, MAE, MAPE and R2 on a hand-computed example [Table 4 caption]."""
    m = iv_metrics([0.2, 0.4], [0.1, 0.5])
    # errors 0.1 and -0.1: MSE 0.01, MAE 0.1, MAPE (0.1/0.2 + 0.1/0.4)/2 = 0.375,
    # R2 = 1 - 0.02 / ((0.2-0.3)^2 + (0.4-0.3)^2) = 1 - 0.02/0.02 = 0
    assert abs(m["MSE"] - 0.01) < 1e-15 and abs(m["MAE"] - 0.1) < 1e-15
    assert abs(m["MAPE"] - 0.375) < 1e-15 and abs(m["R2"]) < 1e-12
    assert iv_metrics([0.3, 0.5], [0.3, 0.5]) == {"MSE": 0.0, "MAE": 0.0, "MAPE": 0.0, "R2": 1.0}


# ---- training ----
def test_learning_rate_halving():
    """Learning rate is halved every k epochs [p.18]; with k = 2: lr0, lr0, lr0/2, lr0/2, lr0/4, lr0/4."""
    set_seeds(0)
    X, y = _toy_data(300)
    net = build_network("heston")
    h = train_network(net, X, y, X[:50], y[:50], epochs=6, lr_halve_every=2, log=lambda s: None)
    lr0 = NET_CONFIG["lr_init"]
    assert [r["lr"] for r in h] == [lr0, lr0, lr0 / 2, lr0 / 2, lr0 / 4, lr0 / 4]


def test_training_reduces_loss_on_known_function():
    """The network learns a smooth function of the 8 inputs: validation MSE drops 10x, R2 > 0.9 on unseen points."""
    set_seeds(0)
    X, y = _toy_data(3000, seed=1)
    Xv, yv = _toy_data(500, seed=2)
    net = build_network("heston")
    cfg = _small_cfg(batch_size=256)                              # small data -> smaller batches (test only)
    h = train_network(net, X, y, Xv, yv, epochs=60, lr_halve_every=20, cfg=cfg, log=lambda s: None)
    assert h[-1]["val_mse"] < 0.1 * h[0]["val_mse"]
    assert iv_metrics(yv, predict_iv(net, Xv))["R2"] > 0.9


def test_reproducible_with_same_seeds():
    """Same seeds give the same trained weights."""
    X, y = _toy_data(500)
    finals = []
    for _ in range(2):
        set_seeds(NET_CONFIG["seed_init"])
        net = build_network("heston")
        train_network(net, X, y, X[:50], y[:50], epochs=3, lr_halve_every=2, log=lambda s: None)
        finals.append(torch.cat([p.detach().flatten() for p in net.parameters()]))
    assert torch.allclose(finals[0], finals[1], rtol=0, atol=1e-6)


def test_training_log_csv_written_each_epoch():
    """training_log.csv has a header and one row per epoch."""
    X, y = _toy_data(200)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "log.csv")
        train_network(build_network("heston"), X, y, X[:20], y[:20], epochs=4, lr_halve_every=2,
                      csv_path=p, log=lambda s: None)
        lines = open(p).read().strip().splitlines()
        assert lines[0] == "epoch,lr,train_mse,val_mse,seconds" and len(lines) == 5


# ---- prediction phase (frozen network) ----
def test_freeze_and_predict_do_not_change_weights():
    """freeze() turns gradients off; predict_iv leaves the weights unchanged and does not depend on batch size."""
    X, _ = _toy_data(100)
    net = freeze(build_network("heston"))
    before = [p.clone() for p in net.parameters()]
    a, b = predict_iv(net, X), predict_iv(net, X, batch=7)
    assert all(not p.requires_grad for p in net.parameters())
    assert all(torch.equal(p, q) for p, q in zip(before, net.parameters()))
    assert a.dtype == np.float64 and a.shape == (100,) and np.allclose(a, b, rtol=0, atol=1e-7)


def test_save_load_roundtrip():
    """save_model then load_model gives identical predictions."""
    X, _ = _toy_data(50, "bates")
    net = build_network("bates")
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "model.pt")
        save_model(net, p, "bates", list(N.get_ranges(N.DATA_CONFIG, "bates")), {"note": "test"})
        net2, ck = load_model(p, torch.device("cpu"))
        assert ck["model"] == "bates" and len(ck["input_names"]) == 11
        assert np.array_equal(predict_iv(net, X), predict_iv(net2, X))


# ---- end to end (data_gen -> network) ----
def test_end_to_end_tiny_both_models():
    """Tiny data and 3-epoch training for both models: all files written, LATEST pointer set, loaded net frozen."""
    from data_gen import CONFIG as DCFG, generate
    with tempfile.TemporaryDirectory() as tmp:
        dcfg = copy.deepcopy(DCFG)
        dcfg["data_dir"], dcfg["results_dir"] = os.path.join(tmp, "data"), os.path.join(tmp, "results")
        dcfg["presets"]["tiny"] = {"n_samples": 100, "N_cos": 300, "L_cos": 20.0}
        cfg = _small_cfg(results_dir=os.path.join(tmp, "results"))
        cfg["presets"]["tiny"] = {"epochs": 3, "lr_halve_every": 2, "data_preset": "tiny"}
        for model in ("heston", "bates"):
            generate(dcfg, "tiny", model)
            run_dir, metrics = N.run(cfg, "tiny", model, os.path.join(tmp, "data", f"{model}_iv_tiny.npz"))
            for f in ("model.pt", "training_log.csv", "report.txt", "loss_curve.png", "test_pred_vs_true.png"):
                assert os.path.getsize(os.path.join(run_dir, f)) > 0, f
            assert os.path.basename(run_dir).startswith(f"network_{model}_tiny_20")
            assert set(metrics) == {"train", "val", "test"}
            latest = open(os.path.join(cfg["results_dir"], f"network_{model}_tiny_LATEST.txt")).read().strip()
            assert latest == run_dir
            net, _ = load_model(os.path.join(run_dir, "model.pt"), torch.device("cpu"))
            assert count_parameters(net) == 0


def test_wrong_model_file_is_rejected():
    """A Bates data file is rejected for a Heston run."""
    from data_gen import CONFIG as DCFG, generate
    with tempfile.TemporaryDirectory() as tmp:
        dcfg = copy.deepcopy(DCFG)
        dcfg["data_dir"], dcfg["results_dir"] = os.path.join(tmp, "data"), os.path.join(tmp, "results")
        dcfg["presets"]["tiny"] = {"n_samples": 50, "N_cos": 300, "L_cos": 20.0}
        generate(dcfg, "tiny", "bates")
        try:
            N.load_dataset(os.path.join(tmp, "data", "bates_iv_tiny.npz"), "heston")
        except ValueError:
            return
        raise AssertionError("a Bates file was accepted for a Heston run")


# ---- runner with dated log ----
if __name__ == "__main__":
    stamp, iso = N.now_stamp()
    env, env_check = N.environment_line()
    out_dir = os.path.join(NET_CONFIG["results_dir"], "tests")
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, f"test_network_{stamp}.txt")
    lines = [f"test_network.py   started {iso}", f"environment: {env}   device {N.get_device()}", env_check, ""]
    n_fail = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.perf_counter()
            try:
                fn()
                res = "PASS"
            except Exception:                                     # keep going, record the error
                res = "FAIL\n" + traceback.format_exc()
                n_fail += 1
            line = f"{res.splitlines()[0]:4s}  {name}  ({time.perf_counter() - t0:.1f} s)" + \
                   ("\n" + "\n".join(res.splitlines()[1:]) if res != "PASS" else "")
            print(line)
            lines.append(line)
    _, end_iso = N.now_stamp()
    n_tests = sum(1 for k in globals() if k.startswith("test_"))
    lines += ["", f"finished {end_iso}   {n_tests - n_fail}/{n_tests} passed"]
    with open(log_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n{n_tests - n_fail}/{n_tests} passed.  log: {log_path}")
    raise SystemExit(1 if n_fail else 0)